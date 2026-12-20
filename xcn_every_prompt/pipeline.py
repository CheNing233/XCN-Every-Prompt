"""Unified Q->Process->A Chat Session, Multi-Role Fan-out, Replay Pipeline, and Assembly."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import ConfigManager, DATA_DIR, get_config_manager, resolve_skill_entry
from .database import MessageUpdateConflict, PromptDatabase, get_database
from .engines.llm_engine import LLMEngine, get_llm_engine
from .engines.wd14_engine import WD14TaggerEngine, get_wd14_engine, normalize_to_pil
from .processors import (
    BaseProcessor,
    FnProcessor,
    OpenAIAPIProcessor,
    ProcessInput,
    ProcessOutput,
    ProcessorSpec,
    SpeakOnlyProcessor,
    resolve_processor,
)
from .prompt_ops import apply_rules, assemble_prompt, format_tag_for_insert, merge_llm_result
from .template_engine import (
    _ENV as _JINJA_ENV,
    _SKILL_SENTINEL,
    _strip_skill_sentinels,
    has_jinja_syntax,
    prepare_q_payload,
    render_prompt_template,
    template_uses_external,
)
from .wildcards import WildcardEngine, get_wildcard_engine

SAFE_ATTACHMENT_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,120}$")

_REFUSAL_OUTPUT_RE = re.compile(
    r"^\s*(?:"
    r"i(?:'m| am)\s+sorry,?\s+(?:but\s+)?i\s+(?:cannot|can't|am\s+unable\s+to)"
    r"|i\s+(?:cannot|can't)\s+(?:assist|comply|fulfill|generate|help\s+with)\s+(?:this|that)"
    r"|as\s+an\s+ai(?:\s+language\s+model)?,?\s+i\s+(?:cannot|can't)"
    r"|error\s*:\s*|"
    r"traceback\s*\(most\s+recent\s+call\s+last\)"
    r")",
    re.IGNORECASE,
)

_MSG_REF_RE = re.compile(r"\bmsg\s*\(\s*(\d+)\s*\)")
_TURN_REF_RE = re.compile(r"\bturn\s*\(\s*(\d+)\s*\)")
_LATEST_REF_RE = re.compile(r"\blatest\b")
_DYNAMIC_TEMPLATE_RE = re.compile(
    r"\{\{\s*(?:seed|wc|wildcard|pick|random_lib|lib)\b|__[^_]+__|\{[^|{}]+\|[^}]+\}"
)


class ReplayContractError(ValueError):
    """Structured contract/execution error raised on fail_fast during replay or node queue."""

    def __init__(self, diagnostic: Dict[str, Any]) -> None:
        self.diagnostic = dict(diagnostic)
        step = diagnostic.get("failed_step")
        code = diagnostic.get("code") or "REPLAY_ERROR"
        hint = diagnostic.get("hint") or ""
        msg = f"步骤 #{step} 执行失败 [{code}]: {hint}" if step is not None else f"重放失败 [{code}]: {hint}"
        super().__init__(msg)


def derive_seed(base_seed: int, seq: int) -> int:
    """Deterministic sub-seed derivation for step `seq` from workflow `base_seed`."""
    payload = f"{int(base_seed or 0)}:{int(seq)}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def parse_composer_state(raw_state: Any) -> Dict[str, Any]:
    if isinstance(raw_state, dict):
        return dict(raw_state)
    if isinstance(raw_state, str) and raw_state.strip():
        try:
            parsed = json.loads(raw_state)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {}


def load_comfy_image_tensor(path: Path) -> Any:
    """Load a local image file as a ComfyUI IMAGE tensor of shape (1, H, W, 3) float32 in [0, 1]."""
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        rgb = im.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)
    try:
        import torch

        return torch.from_numpy(arr)
    except Exception:
        return arr


def normalize_wired_image_to_tensor(wired_image: Any) -> Any:
    """Normalize a wired ComfyUI IMAGE tensor or PIL Image to a single-image (1, H, W, 3) float32 tensor."""
    if wired_image is None:
        return None
    if hasattr(wired_image, "ndim") and int(wired_image.ndim) == 4:
        return wired_image[:1] if int(wired_image.shape[0]) > 1 else wired_image
    import numpy as np

    pil_img = normalize_to_pil(wired_image)
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)
    try:
        import torch

        return torch.from_numpy(arr)
    except Exception:
        return arr


def _probe_image_dimensions(path: Path) -> tuple[Optional[int], Optional[int]]:
    try:
        from PIL import Image, ImageOps

        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            return int(im.width), int(im.height)
    except Exception:
        return None, None


def _is_transient_api_error(exc: Exception) -> bool:
    msg = str(exc or "").lower()
    if any(code in msg for code in ("http 500", "http 502", "http 503", "http 504", "http 429")):
        return True
    if any(tok in msg for tok in ("timed out", "timeout", "connection reset", "connection refused", "temporarily unavailable", "eof")):
        return True
    return isinstance(exc, TimeoutError)


class AttachmentStore:
    """Safe local storage for image attachments pasted/dropped into the Composer node.

    - Persistent sessions store attachments in `runtime/attachments/`.
    - Ephemeral in-memory temporary sessions store attachments in `runtime/tmp_sessions/`,
      which is wiped automatically on ComfyUI startup and promoted on `isPersisted=true`.
    """

    def __init__(self, base_dir: Optional[Path] = None, tmp_dir: Optional[Path] = None) -> None:
        cfg_mgr = get_config_manager()
        self.base_dir = Path(base_dir) if base_dir else cfg_mgr.attachments_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)
        if tmp_dir is not None:
            self.tmp_dir = Path(tmp_dir)
        elif base_dir is not None:
            self.tmp_dir = self.base_dir.parent / "tmp_sessions"
        else:
            self.tmp_dir = cfg_mgr.layout.tmp_sessions_dir
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

    def reset_tmp_dir(self) -> None:
        """Clear all ephemeral temporary session attachments (called on ComfyUI startup)."""
        import shutil

        try:
            if self.tmp_dir.exists():
                shutil.rmtree(self.tmp_dir, ignore_errors=True)
        except Exception:
            pass
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _resolve_in_root(root: Path, name: str) -> Optional[Path]:
        if not name or not SAFE_ATTACHMENT_NAME_RE.match(name):
            return None
        candidate = (root / name).resolve()
        try:
            candidate.relative_to(root.resolve())
        except ValueError:
            return None
        return candidate if candidate.is_file() else None

    def resolve_safe(self, filename: str) -> Optional[Path]:
        name = Path(str(filename or "")).name
        found = self._resolve_in_root(self.base_dir, name)
        if found is not None:
            return found
        return self._resolve_in_root(self.tmp_dir, name)

    def save_bytes(self, data: bytes, original_name: str = "image.png", *, temporary: bool = False) -> Dict[str, Any]:
        ext = Path(original_name).suffix.lower()
        if ext not in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            ext = ".png"
        prefix = "tmpatt_" if temporary else "att_"
        fname = f"{prefix}{uuid.uuid4().hex[:12]}{ext}"
        target_dir = self.tmp_dir if temporary else self.base_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        dest = target_dir / fname
        dest.write_bytes(data)
        w, h = _probe_image_dimensions(dest)
        meta: Dict[str, Any] = {
            "filename": fname,
            "name": Path(original_name).name[:64] or fname,
            "url": f"/xcn_every_prompt/attachments/{fname}",
            "size_kb": round(len(data) / 1024, 1),
        }
        if temporary:
            meta["temporary"] = True
        if w is not None and h is not None:
            meta["width"] = w
            meta["height"] = h
        return meta

    def save_pil(
        self,
        pil_img: Any,
        original_name: str = "wired_image.png",
        pnginfo: Any = None,
        *,
        temporary: bool = False,
    ) -> Dict[str, Any]:
        import io

        buf = io.BytesIO()
        if pnginfo is not None:
            pil_img.save(buf, format="PNG", pnginfo=pnginfo)
        else:
            pil_img.save(buf, format="PNG")
        return self.save_bytes(buf.getvalue(), original_name, temporary=temporary)

    def promote_attachment(self, filename: str) -> bool:
        """Move an ephemeral attachment from `tmp_sessions/` into persistent `attachments/`."""
        import shutil

        name = Path(str(filename or "")).name
        src = self._resolve_in_root(self.tmp_dir, name)
        if src is None:
            return False
        self.base_dir.mkdir(parents=True, exist_ok=True)
        dest = self.base_dir / name
        try:
            shutil.move(str(src), str(dest))
            return True
        except OSError:
            return False

    def delete(self, filename: str) -> bool:
        target = self.resolve_safe(filename)
        if target and target.is_file():
            target.unlink(missing_ok=True)
            return True
        return False


def compute_port_determinism(
    outputs: List[Dict[str, Any]],
    messages: List[Dict[str, Any]],
    turns: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Compute per-port determinism badge (`fixed` | `wired` | `replay`) for UI and MCP inspection."""
    msgs_by_id = {int(m["id"]): m for m in messages}
    msgs_by_seq = {int(m["seq"]): m for m in messages}
    turns_list = turns if turns is not None else PromptDatabase.project_turns_from_messages(messages)
    turns_by_id = {int(t["id"]): t for t in turns_list}
    turns_by_seq = {int(t["seq"]): t for t in turns_list}

    def _is_unlocked_replayable(m: Optional[Dict[str, Any]]) -> bool:
        if not m:
            return False
        meta = m.get("meta") or {}
        if meta.get("replayable") is False or meta.get("edited"):
            return False
        actor = m.get("actor") or {}
        if actor.get("origin") in ("mcp", "echo") or actor.get("protocol") in ("MCP", "ECHO"):
            return False
        return not bool(m.get("locked", True))

    non_empty_msgs = [
        m
        for m in messages
        if (m.get("meta") or {}).get("status") != "error"
        and str(m.get("text") or m.get("rendered_text") or "").strip()
    ]
    latest_msg = non_empty_msgs[-1] if non_empty_msgs else None
    primary_str_idx = PromptDatabase._first_string_output_index(outputs or [])

    results: List[Dict[str, Any]] = []
    for idx, out_spec in enumerate(outputs or []):
        if not isinstance(out_spec, dict):
            continue
        kind = str(out_spec.get("kind") or "string").lower()
        if kind == "image":
            src = str(out_spec.get("source") or "unbound").lower()
            if src == "wired":
                results.append({
                    "id": out_spec.get("id"),
                    "name": out_spec.get("name"),
                    "status": "wired",
                    "affected_seqs": [],
                    "uses_wired": True,
                    "label": "随连线变",
                })
            else:
                results.append({
                    "id": out_spec.get("id"),
                    "name": out_spec.get("name"),
                    "status": "fixed",
                    "affected_seqs": [],
                    "uses_wired": False,
                    "label": "固定输出",
                })
            continue

        items = out_spec.get("items") or []
        has_content = any(i.get("type") != "separator" for i in items)
        affected_seqs: List[int] = []
        uses_wired = False
        uses_dynamic_tpl = False

        def _check_msg_unlocked(m: Optional[Dict[str, Any]]) -> None:
            if m and _is_unlocked_replayable(m):
                s = int(m["seq"])
                if s not in affected_seqs:
                    affected_seqs.append(s)

        if items and has_content:
            for item in items:
                itype = str(item.get("type") or "").lower()
                if itype == "external":
                    uses_wired = True
                elif itype == "turn":
                    tid = int(item.get("turn_id"))
                    m = msgs_by_id.get(tid)
                    _check_msg_unlocked(m)
                    if m and item.get("source_role") == "request" and m.get("reply_to") is not None:
                        _check_msg_unlocked(msgs_by_id.get(int(m["reply_to"])))
                elif itype == "message":
                    mid = int(item.get("message_id"))
                    _check_msg_unlocked(msgs_by_id.get(mid))
                elif itype == "latest":
                    _check_msg_unlocked(latest_msg)
                elif itype == "text" and item.get("source_turn_id") is None and item.get("source_message_id") is None:
                    tpl = str(item.get("content") or "")
                    if template_uses_external(tpl):
                        uses_wired = True
                    if _DYNAMIC_TEMPLATE_RE.search(tpl):
                        uses_dynamic_tpl = True
                    for m_match in _MSG_REF_RE.finditer(tpl):
                        _check_msg_unlocked(msgs_by_seq.get(int(m_match.group(1))))
                    for t_match in _TURN_REF_RE.finditer(tpl):
                        t = turns_by_seq.get(int(t_match.group(1)))
                        if t:
                            _check_msg_unlocked(msgs_by_id.get(int(t["id"])))
                    if _LATEST_REF_RE.search(tpl) and has_jinja_syntax(tpl):
                        _check_msg_unlocked(latest_msg)
        elif idx == primary_str_idx:
            # Only primary port without explicit items falls back to latest
            _check_msg_unlocked(latest_msg)

        affected_seqs.sort()
        if affected_seqs:
            results.append({
                "id": out_spec.get("id"),
                "name": out_spec.get("name"),
                "status": "replay",
                "affected_seqs": affected_seqs,
                "uses_wired": uses_wired,
                "label": "每次重算",
            })
        elif uses_dynamic_tpl:
            results.append({
                "id": out_spec.get("id"),
                "name": out_spec.get("name"),
                "status": "replay",
                "affected_seqs": [],
                "uses_wired": uses_wired,
                "label": "每次重算",
            })
        elif uses_wired:
            results.append({
                "id": out_spec.get("id"),
                "name": out_spec.get("name"),
                "status": "wired",
                "affected_seqs": [],
                "uses_wired": True,
                "label": "随连线变",
            })
        else:
            results.append({
                "id": out_spec.get("id"),
                "name": out_spec.get("name"),
                "status": "fixed",
                "affected_seqs": [],
                "uses_wired": False,
                "label": "固定输出",
            })
    return results


class PromptPipeline:
    """Executes unified Q -> Render -> Process -> A, Multi-Role Fan-out, Replay, and Assembly."""

    def __init__(
        self,
        *,
        config_manager: Optional[ConfigManager] = None,
        db: Optional[PromptDatabase] = None,
        wildcards: Optional[WildcardEngine] = None,
        wd14: Optional[WD14TaggerEngine] = None,
        llm: Optional[LLMEngine] = None,
        attachments: Optional[AttachmentStore] = None,
    ) -> None:
        self.config_manager = config_manager or get_config_manager()
        self.db = db or get_database()
        self.wildcards = wildcards or get_wildcard_engine()
        self.wd14 = wd14 or get_wd14_engine()
        self.llm = llm or get_llm_engine()
        self.attachments = attachments or AttachmentStore(
            self.config_manager.attachments_dir,
            tmp_dir=self.config_manager.layout.tmp_sessions_dir,
        )
        if attachments is None:
            self.attachments.reset_tmp_dir()
        self._local_exec_lock = threading.Lock()
        self._diag_lock = threading.Lock()
        self._last_diagnostics: Dict[str, Dict[str, Any]] = {}

    def set_last_diagnostic(self, session_id: str, diagnostic: Optional[Dict[str, Any]]) -> None:
        sid = (session_id or "default").strip() or "default"
        with self._diag_lock:
            if diagnostic is None:
                self._last_diagnostics.pop(sid, None)
            else:
                self._last_diagnostics[sid] = dict(diagnostic)

    def get_last_diagnostic(self, session_id: str) -> Optional[Dict[str, Any]]:
        sid = (session_id or "default").strip() or "default"
        with self._diag_lock:
            d = self._last_diagnostics.get(sid)
            return dict(d) if d is not None else None

    # --- Render Layer (Pure CPU, supporting {{ msg(seq) }}, {{ turn(seq) }}, {{ latest }}, {{ external }}) ---

    def _render_q(
        self,
        text: str,
        *,
        seed: int = 0,
        external_text: str = "",
        session_messages: Optional[List[Dict[str, Any]]] = None,
        session_turns: Optional[List[Dict[str, Any]]] = None,
        structured_skills: bool = True,
    ) -> Dict[str, Any]:
        raw = text or ""
        if not raw.strip():
            return {
                "rendered_text": "",
                "full_rendered_text": "",
                "skill_instruction": "",
                "resolved_skills": [],
                "raw_template": raw,
            }

        if not has_jinja_syntax(raw) and "__" not in raw and "{" not in raw:
            clean_plain = raw.strip()
            return {
                "rendered_text": clean_plain,
                "full_rendered_text": clean_plain,
                "skill_instruction": "",
                "resolved_skills": [],
                "raw_template": raw,
            }

        cfg = self.config_manager.get()
        ac_cfg = cfg.get("autocomplete", {})
        replace_underscore = bool(ac_cfg.get("replace_underscore", True))
        escape_brackets = bool(ac_cfg.get("escape_brackets", True))

        import random

        rng = random.Random(int(seed or 0))
        call_idx = 0

        def next_seed() -> int:
            nonlocal call_idx
            call_idx += 1
            return (int(seed or 0) * 1000003 + call_idx * 9176) & 0x7FFFFFFF

        msgs = list(session_messages or [])
        turns = list(session_turns) if session_turns is not None else (
            self.db.project_turns_from_messages(msgs) if msgs else []
        )

        msgs_by_seq: Dict[int, str] = {}
        for m in msgs:
            if (m.get("meta") or {}).get("status") == "error":
                continue
            m_txt = str(m.get("text") or m.get("rendered_text") or "").strip()
            msgs_by_seq[int(m.get("seq") or 0)] = m_txt

        turns_by_seq: Dict[int, str] = {}
        for t in turns:
            if (t.get("response_meta") or {}).get("status") == "error":
                continue
            turns_by_seq[int(t.get("seq") or 0)] = str(t.get("response_text") or "").strip()

        # {{ latest }} supports SpeakOnly user.text and agent.text cleanly
        latest_text = ""
        if msgs:
            non_empty_msgs = [
                m
                for m in msgs
                if (m.get("meta") or {}).get("status") != "error"
                and str(m.get("text") or m.get("rendered_text") or "").strip()
            ]
            if non_empty_msgs:
                latest_text = str(
                    non_empty_msgs[-1].get("text") or non_empty_msgs[-1].get("rendered_text") or ""
                ).strip()
        elif turns:
            non_empty_turns = [t for t in turns if str(t.get("response_text") or "").strip()]
            if non_empty_turns:
                latest_text = str(non_empty_turns[-1]["response_text"]).strip()

        resolved_skills: List[Dict[str, str]] = []
        skill_call_instructions: List[str] = []
        seen_skill_ids = set()

        def fn_wildcard(name: str) -> str:
            clean = str(name or "").strip().strip("_")
            if not clean:
                return ""
            return self.wildcards.resolve_text(f"__{clean}__", seed=next_seed())

        def fn_random_lib(
            kind: str = "full",
            folder: str = "",
            favorite: bool = False,
            query: str = "",
        ) -> str:
            picked = self.db.roll_random_prompt(
                kind=str(kind or ""),
                folder=str(folder or ""),
                favorite_only=bool(favorite),
                query=str(query or ""),
                seed=next_seed(),
            )
            if not picked:
                return ""
            return self.wildcards.resolve_text(str(picked.get("content") or ""), seed=next_seed())

        def fn_preset(key: Any) -> str:
            if key is None:
                return ""
            s = str(key).strip()
            if not s:
                return ""
            if s.isdigit():
                row = self.db.get_prompt(int(s))
                if row:
                    return self.wildcards.resolve_text(str(row.get("content") or ""), seed=next_seed())
            candidates = self.db.search_prompts(query=s, limit=15)
            for c in candidates:
                if str(c.get("title") or "").strip().lower() == s.lower():
                    return self.wildcards.resolve_text(str(c.get("content") or ""), seed=next_seed())
            if candidates:
                return self.wildcards.resolve_text(str(candidates[0].get("content") or ""), seed=next_seed())
            return ""

        def fn_pick(*options: Any) -> str:
            flat: List[str] = []
            for opt in options:
                if isinstance(opt, (list, tuple)):
                    flat.extend(str(x) for x in opt if str(x).strip())
                elif str(opt).strip():
                    flat.append(str(opt))
            if not flat:
                return ""
            return rng.choice(flat)

        def fn_turn(seq: int) -> str:
            try:
                return turns_by_seq.get(int(seq), "")
            except (TypeError, ValueError):
                return ""

        def fn_msg(seq: int) -> str:
            try:
                return msgs_by_seq.get(int(seq), "")
            except (TypeError, ValueError):
                return ""

        def fn_tag(name: Any, artist: bool = False) -> str:
            raw_tag = str(name or "").strip()
            if not raw_tag:
                return ""
            return format_tag_for_insert(
                raw_tag,
                replace_underscore=replace_underscore,
                escape_brackets=escape_brackets,
                is_artist=bool(artist),
            )

        def fn_skill(name: Any) -> str:
            entry = resolve_skill_entry(str(name or ""), cfg)
            if not entry:
                return ""
            if structured_skills:
                if entry["id"] not in seen_skill_ids:
                    seen_skill_ids.add(entry["id"])
                    resolved_skills.append({
                        "id": entry["id"],
                        "label": entry["label"],
                        "instruction": entry["instruction"],
                    })
                skill_call_instructions.append(entry["instruction"])
                return _SKILL_SENTINEL
            return entry["instruction"]

        from jinja2 import TemplateError

        rendered = raw
        if has_jinja_syntax(raw):
            try:
                tpl = _JINJA_ENV.from_string(raw)
                rendered = tpl.render(
                    wc=fn_wildcard,
                    wildcard=fn_wildcard,
                    random_lib=fn_random_lib,
                    lib=fn_random_lib,
                    preset=fn_preset,
                    tpl=fn_preset,
                    template=fn_preset,
                    pick=fn_pick,
                    turn=fn_turn,
                    msg=fn_msg,
                    tag=fn_tag,
                    skill=fn_skill,
                    external=str(external_text or "").strip(),
                    latest=latest_text,
                    seed=int(seed or 0),
                )
            except TemplateError as e:
                raise ValueError(f"Jinja2 模板语法错误: {e}") from e

        if "__" in rendered or "{" in rendered:
            rendered = self.wildcards.resolve_text(rendered, seed=int(seed or 0))

        full_rendered = rendered
        if structured_skills:
            if skill_call_instructions:
                inst_iter = iter(skill_call_instructions)
                full_rendered = re.sub(
                    re.escape(_SKILL_SENTINEL),
                    lambda _m: next(inst_iter, ""),
                    rendered,
                    flags=re.IGNORECASE,
                )
            rendered = _strip_skill_sentinels(rendered)

        skill_instruction = "\n\n".join(s["instruction"] for s in resolved_skills if s.get("instruction"))
        return {
            "rendered_text": rendered.strip(),
            "full_rendered_text": full_rendered.strip(),
            "skill_instruction": skill_instruction,
            "resolved_skills": resolved_skills,
            "raw_template": raw,
        }

    def render_template(
        self,
        text: str,
        *,
        session_id: Optional[str] = None,
        seed: int = 0,
        external_text: str = "",
    ) -> str:
        """Render a Jinja2 template against an optional session's message/turn context."""
        msgs = self.db.list_messages(session_id) if session_id else []
        res = self._render_q(
            text,
            seed=seed,
            external_text=external_text,
            session_messages=msgs,
            structured_skills=False,
        )
        return str(res["rendered_text"])

    # --- Shared Helpers ---

    def _resolve_slot_text(self, state: Dict[str, Any], preset_key: str, override_key: str) -> str:
        override = str(state.get(override_key) or "").strip()
        if override:
            return override
        pid = state.get(preset_key)
        if pid:
            try:
                rec = self.db.get_prompt(int(pid))
                if rec:
                    return rec["content"]
            except (TypeError, ValueError):
                pass
        return ""

    def _resolve_attachment_items(self, raw_attachments: Any) -> List[Dict[str, Any]]:
        if not isinstance(raw_attachments, list):
            return []
        resolved_items: List[Dict[str, Any]] = []
        for item in raw_attachments:
            fname = item.get("filename") if isinstance(item, dict) else str(item)
            path = self.attachments.resolve_safe(str(fname or ""))
            if path is not None:
                resolved_items.append({
                    "filename": path.name,
                    "name": (item.get("name") if isinstance(item, dict) else path.name) or path.name,
                    "url": f"/xcn_every_prompt/attachments/{path.name}",
                    "_path": path,
                })
        return resolved_items

    def _apply_active_rules(self, text: str, state: Dict[str, Any]) -> str:
        if not text:
            return ""
        if not state.get("rules_enabled", False):
            return text
        rule_set_id = state.get("rule_set_id")
        rule_set = None
        if rule_set_id:
            try:
                rule_set = self.db.get_rule_set(int(rule_set_id))
            except (TypeError, ValueError):
                rule_set = None
        if rule_set is None:
            all_sets = self.db.list_rule_sets()
            rule_set = all_sets[0] if all_sets else None
        if not rule_set:
            return text
        return apply_rules(
            text,
            rule_set.get("rules", []),
            deduplicate=bool(rule_set.get("deduplicate", True)),
            normalize_commas=bool(rule_set.get("normalize_commas", True)),
        )

    def _collect_image_inputs(
        self,
        raw_attachments: Any,
        wired_image: Any,
        *,
        persist_wired_for_bubble: bool = False,
        temp_files: Optional[List[Path]] = None,
        wired_filenames_out: Optional[List[str]] = None,
    ) -> tuple[List[Path], List[Dict[str, Any]]]:
        """Return (local_paths, public_attachment_metas) from inline attachments + optional wired LoadImage."""
        items = self._resolve_attachment_items(raw_attachments)
        paths: List[Path] = [it["_path"] for it in items]
        public_atts: List[Dict[str, Any]] = [
            {"filename": it["filename"], "name": it["name"], "url": it["url"]} for it in items
        ]

        if wired_image is not None:
            imgs = []
            if hasattr(wired_image, "ndim") and wired_image.ndim == 4:
                for idx in range(int(wired_image.shape[0])):
                    imgs.append(normalize_to_pil(wired_image[idx]))
            else:
                imgs.append(normalize_to_pil(wired_image))

            for idx, pil_img in enumerate(imgs):
                if persist_wired_for_bubble:
                    saved = self.attachments.save_pil(pil_img, f"wired_{idx + 1}.png")
                    p = self.attachments.resolve_safe(saved["filename"])
                    if p is not None:
                        paths.append(p)
                        public_atts.append(
                            {"filename": saved["filename"], "name": saved["name"], "url": saved["url"]}
                        )
                        if wired_filenames_out is not None:
                            wired_filenames_out.append(saved["filename"])
                else:
                    tmp = Path(tempfile.mkstemp(prefix="xcn_wired_", suffix=".png")[1])
                    pil_img.save(tmp, format="PNG")
                    if temp_files is not None:
                        temp_files.append(tmp)
                    paths.append(tmp)
        return paths, public_atts

    def build_llm_context_messages(
        self,
        session_id: str,
        *,
        up_to_seq: Optional[int] = None,
        use_context: bool = True,
        context_turn_ids: Optional[List[int]] = None,
        context_message_ids: Optional[List[int]] = None,
        max_recent: Optional[int] = None,
        messages_override: Optional[List[Dict[str, Any]]] = None,
        context_policy: str = "multi_turn",
        context_explicit_empty: bool = False,
    ) -> tuple[List[Dict[str, str]], List[int]]:
        """Build multi-turn chat history with `[actor_name]` prefixes, skipping muted & error messages.

        Enforces `context_policy == "single_turn"` lock by always returning empty history.
        """
        if context_policy == "single_turn" or context_explicit_empty:
            return [], []
        if context_message_ids is not None and len(context_message_ids) == 0 and not context_turn_ids:
            return [], []
        if not use_context and not context_turn_ids and not context_message_ids:
            return [], []

        all_msgs = list(messages_override) if messages_override is not None else self.db.list_messages(session_id)
        if up_to_seq is not None:
            all_msgs = [m for m in all_msgs if int(m["seq"]) <= int(up_to_seq)]

        eligible = [
            m
            for m in all_msgs
            if not m.get("muted_from_ctx") and (m.get("meta") or {}).get("status") != "error"
        ]
        if not eligible:
            return [], []

        # Map user messages that are replied to by an agent so we can synthesize placeholder if text is empty
        msgs_with_agent_reply = {
            int(m["reply_to"])
            for m in eligible
            if m["kind"] == "agent" and m.get("reply_to") is not None
        }

        explicit_ids = context_message_ids or context_turn_ids
        if explicit_ids:
            wanted = {int(mid) for mid in explicit_ids}
            # Include paired user message if a turn/agent ID is requested
            for m in eligible:
                if int(m["id"]) in wanted and m.get("reply_to") is not None:
                    wanted.add(int(m["reply_to"]))
            selected = [m for m in eligible if int(m["id"]) in wanted]
        elif max_recent is not None and max_recent > 0:
            pinned_ids = {int(m["id"]) for m in eligible if m.get("pinned_order") is not None}
            recent_ids = {int(m["id"]) for m in eligible[-max_recent:]}
            keep = pinned_ids | recent_ids
            selected = [m for m in eligible if int(m["id"]) in keep]
        else:
            selected = eligible

        out_messages: List[Dict[str, str]] = []
        used_seqs: List[int] = []
        for m in selected:
            mseq = int(m["seq"])
            meta = m.get("meta") or {}
            if m["kind"] == "user":
                utxt = str(m.get("rendered_text") or m.get("text") or "").strip()
                if not utxt:
                    if int(m["id"]) not in msgs_with_agent_reply:
                        continue
                    eng = str(meta.get("engine") or "input")
                    if eng.startswith("tagger"):
                        utxt = f"[Message #{mseq} Image Tagger Input]"
                    else:
                        utxt = f"[Message #{mseq} ({eng})]"
                out_messages.append({"role": "user", "content": utxt})
                used_seqs.append(mseq)
            else:
                atxt = str(m.get("text") or "").strip()
                if not atxt:
                    continue
                actor = m.get("actor") or {}
                actor_name = str(actor.get("name") or meta.get("model_used") or "Assistant").strip() or "Assistant"
                out_messages.append({"role": "assistant", "content": f"[{actor_name}] {atxt}"})
                used_seqs.append(mseq)

        return out_messages, used_seqs

    # --- Layer 1 & Layer 2 Contract Enforcement Helpers ---

    @staticmethod
    def _adapt_images_for_processor(
        img_paths: List[Path],
        pub_atts: List[Dict[str, Any]],
        spec: ProcessorSpec,
        *,
        cardinality: str,
        max_images: int = 8,
        explicit_images_bound: bool = False,
    ) -> tuple[List[Path], List[Dict[str, Any]], str]:
        """Layer 1: Image cardinality adaptation and pre-call contract validation."""
        count = len(img_paths)
        if count == 0:
            if spec.image_input == "required" or explicit_images_bound:
                raise ReplayContractError({
                    "ok": False,
                    "code": "MISSING_IMAGE",
                    "expected": "at least 1 image",
                    "actual": 0,
                    "available_images": [],
                    "hint": "本步骤需要图片输入，但上游或附件未提供任何图片，请附带图片或绑定有效图片来源。",
                })
            return [], [], ""

        if spec.image_input == "none":
            return img_paths, pub_atts, ""

        if count == 1:
            return img_paths, pub_atts, ""

        # count > 1
        eff_card = cardinality or spec.image_cardinality
        if eff_card == "strict_one":
            raise ReplayContractError({
                "ok": False,
                "code": "IMAGE_CARDINALITY_MISMATCH",
                "expected": "1 image",
                "actual": count,
                "available_images": [p.name for p in img_paths],
                "hint": f"当前步骤策略为 strict_one（仅接受 1 张图），但收到 {count} 张图；请在绑定中指定单张图片或改为 merge_all / take_first。",
            })
        if eff_card == "take_first":
            first_p = [img_paths[0]]
            first_a = [pub_atts[0]] if pub_atts else []
            notice = f"已按 take_first 策略从 {count} 张候选中选取首张图片（{img_paths[0].name}）"
            return first_p, first_a, notice
        if eff_card == "take_last":
            last_p = [img_paths[-1]]
            last_a = [pub_atts[-1]] if pub_atts else []
            notice = f"已按 take_last 策略从 {count} 张候选中选取末张图片（{img_paths[-1].name}）"
            return last_p, last_a, notice

        # merge_all
        limit = max(1, int(max_images or 8))
        if count > limit:
            notice = f"输入图片共 {count} 张，已按 max_images={limit} 截断保留前 {limit} 张"
            return img_paths[:limit], pub_atts[:limit] if pub_atts else [], notice
        return img_paths, pub_atts, ""

    @staticmethod
    def _check_output_guard(
        spec: ProcessorSpec,
        output: ProcessOutput,
        *,
        requires_image_downstream: bool = False,
        max_images: int = 8,
        cardinality: str = "merge_all",
        is_image_only_user: bool = False,
    ) -> None:
        """Layer 2: 0ms post-step Output Guard validating modalities, cardinality, and non-refusal text."""
        out_atts = output.attachments or []
        if ("image" in spec.output_modalities or requires_image_downstream) and len(out_atts) == 0:
            raise ReplayContractError({
                "ok": False,
                "code": "MISSING_IMAGE",
                "expected": "at least 1 output image",
                "actual": 0,
                "available_images": [],
                "hint": "本步骤或直接下游要求产出图片，但本次输出附件为空。",
            })
        if len(out_atts) > 1 and cardinality == "strict_one":
            raise ReplayContractError({
                "ok": False,
                "code": "IMAGE_CARDINALITY_MISMATCH",
                "expected": "1 image",
                "actual": len(out_atts),
                "available_images": [str(a.get("filename") or "") for a in out_atts],
                "hint": f"产出图片数量 ({len(out_atts)}) 违反 strict_one 约束。",
            })
        if len(out_atts) > max(1, int(max_images or 8)):
            raise ReplayContractError({
                "ok": False,
                "code": "IMAGE_CARDINALITY_MISMATCH",
                "expected": f"<= {max_images} images",
                "actual": len(out_atts),
                "available_images": [str(a.get("filename") or "") for a in out_atts],
                "hint": f"产出图片数量 ({len(out_atts)}) 超过上限 {max_images}。",
            })

        if "text" in spec.output_modalities and not is_image_only_user:
            txt = str(output.text or "").strip()
            if not txt:
                raise ReplayContractError({
                    "ok": False,
                    "code": "INVALID_OUTPUT",
                    "expected": "non-empty prompt text",
                    "actual": "",
                    "available_images": [],
                    "hint": "步骤输出为空文本，已拦截以防污染下游工作流。",
                })
            if _REFUSAL_OUTPUT_RE.match(txt):
                raise ReplayContractError({
                    "ok": False,
                    "code": "INVALID_OUTPUT",
                    "expected": "valid prompt output (non-refusal)",
                    "actual": txt[:160],
                    "available_images": [],
                    "hint": "模型返回拒答或报错信息，已由 Output Guard 拦截。",
                })
            if spec.id == "fn:extract_tags" and ("{{" in txt or "}}" in txt):
                raise ReplayContractError({
                    "ok": False,
                    "code": "INVALID_OUTPUT",
                    "expected": "normalized comma-separated tags",
                    "actual": txt[:160],
                    "available_images": [],
                    "hint": "标签提取结果包含未展开模板语法。",
                })

    # --- Unified Multi-Output Mapping {O(String, j), O(Image, k)} (0ms, 0 VRAM) ---

    def _evaluate_string_output(
        self,
        *,
        items: List[Dict[str, Any]],
        turns: List[Dict[str, Any]],
        turns_by_id: Dict[int, Dict[str, Any]],
        messages: List[Dict[str, Any]],
        messages_by_id: Dict[int, Dict[str, Any]],
        latest_turn: Optional[Dict[str, Any]],
        join_mode: str,
        seed: int,
        ext_val: str,
        state: Dict[str, Any],
        is_primary: bool,
        draft_prompt: str,
        session_id: str,
    ) -> Dict[str, Any]:
        has_content_items = any(i.get("type") != "separator" for i in items)
        selected_turn_ids: List[int] = []
        selected_seqs: List[int] = []
        mode = "empty"
        label = "空输出" if not is_primary else "空会话"
        raw_core = ""

        if items and has_content_items:
            pin_labels: List[str] = []
            explicit_ref_ids = {
                int(i.get("turn_id") if i["type"] == "turn" else i.get("message_id"))
                for i in items
                if i["type"] in ("turn", "message")
            }

            def _resolve_item(item: Dict[str, Any]) -> str:
                itype = item["type"]
                if itype == "turn":
                    tid = int(item["turn_id"])
                    t = turns_by_id.get(tid)
                    if t and str(t.get("response_text") or "").strip():
                        selected_turn_ids.append(int(t["id"]))
                        selected_seqs.append(int(t["seq"]))
                        pin_labels.append(f"#{t['seq']}")
                        return str(t["response_text"]).strip()
                    m = messages_by_id.get(tid)
                    if m and str(m.get("text") or m.get("rendered_text") or "").strip():
                        selected_turn_ids.append(int(m["id"]))
                        selected_seqs.append(int(m["seq"]))
                        pin_labels.append(f"#{m['seq']}")
                        return str(m.get("text") or m.get("rendered_text") or "").strip()
                    return ""
                if itype == "message":
                    mid = int(item["message_id"])
                    m = messages_by_id.get(mid)
                    if m and str(m.get("text") or m.get("rendered_text") or "").strip():
                        selected_turn_ids.append(int(m["id"]))
                        selected_seqs.append(int(m["seq"]))
                        pin_labels.append(f"#{m['seq']}")
                        return str(m.get("text") or m.get("rendered_text") or "").strip()
                    return ""
                if itype == "latest":
                    if latest_turn is not None and int(latest_turn["id"]) not in explicit_ref_ids:
                        selected_turn_ids.append(int(latest_turn["id"]))
                        selected_seqs.append(int(latest_turn["seq"]))
                        pin_labels.append("⚡最新")
                        return str(latest_turn["response_text"]).strip()
                    return ""
                if itype == "text":
                    raw_tpl = str(item.get("content") or "")
                    is_snippet = item.get("source_turn_id") is not None or item.get("source_message_id") is not None
                    if is_snippet:
                        rendered = raw_tpl.strip()
                    else:
                        try:
                            rendered = str(
                                self._render_q(
                                    raw_tpl,
                                    seed=seed,
                                    external_text=ext_val,
                                    session_messages=messages,
                                    session_turns=turns,
                                    structured_skills=False,
                                )["rendered_text"]
                            )
                        except ValueError:
                            rendered = raw_tpl.strip()
                    prefix_icon = "✂" if is_snippet else "✏️"
                    pin_labels.append(f"{prefix_icon}{item.get('label') or '文本'}")
                    return rendered
                if itype == "external":
                    pin_labels.append("🔌连线")
                    return ext_val
                return ""

            raw_core = self.db.concatenate_assembly_items(
                items,
                join_mode=join_mode,
                resolve_content_fn=_resolve_item,
            )
            has_latest_added = (
                any(i["type"] == "latest" for i in items)
                and latest_turn is not None
                and int(latest_turn["id"]) not in explicit_ref_ids
            )
            mode = "pinned_plus_latest" if has_latest_added else "pinned"
            label = "📌 " + "+".join(pin_labels) if pin_labels else "📌 自定义拼接"
        elif is_primary:
            if latest_turn is not None:
                mode = "auto_latest"
                label = f"最新结果 (#{latest_turn['seq']})"
                selected_turn_ids = [int(latest_turn["id"])]
                selected_seqs = [int(latest_turn["seq"])]
                raw_core = str(latest_turn["response_text"]).strip()
            elif (draft_prompt or "").strip():
                mode = "draft"
                label = "草稿直出"
                raw_core = str(
                    self._render_q(
                        draft_prompt,
                        seed=seed,
                        external_text=ext_val,
                        session_messages=messages,
                        session_turns=turns,
                        structured_skills=False,
                    )["rendered_text"]
                )
            elif isinstance(state.get("cached_output_snapshot"), dict):
                snap = state["cached_output_snapshot"]
                snap_sid = str(snap.get("session_id") or "").strip()
                if (not snap_sid or snap_sid == session_id) and str(snap.get("prompt") or "").strip():
                    fp = str(snap.get("prompt") or "")
                    fr = str(snap["raw_prompt"]) if ("raw_prompt" in snap and snap["raw_prompt"] is not None) else fp
                    return {
                        "value": fp,
                        "raw_value": fr,
                        "prefix": "",
                        "artist": "",
                        "negative": str(snap.get("negative") or ""),
                        "mode": "snapshot",
                        "label": "快照复用",
                        "selected_turn_ids": [],
                        "selected_seqs": [],
                    }

        if is_primary:
            prefix = self._resolve_slot_text(state, "prefix_preset_id", "prefix_override")
            artist = self._resolve_slot_text(state, "artist_preset_id", "artist_override")
            negative = self._resolve_slot_text(state, "negative_preset_id", "negative_override")
            assembled_text = assemble_prompt(prefix=prefix, main=raw_core, suffix=artist)
        else:
            prefix = ""
            artist = ""
            negative = ""
            assembled_text = raw_core

        final_text = self._apply_active_rules(assembled_text, state)
        return {
            "value": final_text,
            "raw_value": raw_core,
            "prefix": prefix,
            "artist": artist,
            "negative": negative,
            "mode": mode,
            "label": label,
            "selected_turn_ids": selected_turn_ids,
            "selected_seqs": selected_seqs,
        }

    def assemble_session_output(
        self,
        session_id: str,
        *,
        composer_state: Any = None,
        draft_prompt: str = "",
        seed: int = 0,
        external_text: str = "",
        messages_override: Optional[List[Dict[str, Any]]] = None,
        use_trial_cache: bool = False,
        overlay_latest_snapshot: bool = False,
    ) -> Dict[str, Any]:
        """Evaluate all outputs O(String, j) = F_j(S) and O(Image, k) = F_k(S) for session S."""
        state = parse_composer_state(composer_state)

        # Tier-1 pure final_only snapshot: returns exact O with zero dependency on local SQLite sessions
        if (
            str(state.get("snapshot_mode") or "").strip().lower() == "final_only"
            and not str(state.get("session_id") or "").strip()
            and isinstance(state.get("final_snapshot"), dict)
        ):
            fs = state["final_snapshot"]
            fp = str(fs.get("prompt") or "")
            fn = str(fs.get("negative") or "")
            fr = str(fs["raw_prompt"]) if ("raw_prompt" in fs and fs["raw_prompt"] is not None) else fp
            raw_fs_outputs = fs.get("outputs")
            resolved_pure_outputs: List[Dict[str, Any]] = []
            if isinstance(raw_fs_outputs, list) and raw_fs_outputs:
                for idx, entry in enumerate(raw_fs_outputs):
                    if not isinstance(entry, dict):
                        continue
                    kind = "image" if str(entry.get("kind") or "").lower() == "image" else "string"
                    name = str(entry.get("name") or ("prompt" if idx == 0 else f"output_{idx + 1}"))
                    oid = str(entry.get("id") or f"out_{idx}")
                    if kind == "string":
                        val = str(entry.get("value") or "")
                        resolved_pure_outputs.append({
                            "id": oid,
                            "name": name,
                            "kind": "string",
                            "items": [],
                            "value": val,
                            "raw_value": val,
                            "mode": "final_snapshot",
                            "label": "纯净快照",
                            "selected_turn_ids": [],
                            "selected_seqs": [],
                            "char_count": len(val),
                        })
                    else:
                        resolved_pure_outputs.append({
                            "id": oid,
                            "name": name,
                            "kind": "image",
                            "source": "unbound",
                            "filename": "",
                            "image_name": "",
                            "url": "",
                            "exists": False,
                            "missing": True,
                            "unbound_final_only": True,
                            "label": "仅终稿不含图片",
                        })
                first_str = next((o for o in resolved_pure_outputs if o["kind"] == "string"), None)
                if first_str is not None and not fp:
                    fp = str(first_str["value"])
            else:
                resolved_pure_outputs.append({
                    "id": "out_prompt",
                    "name": "prompt",
                    "kind": "string",
                    "items": [],
                    "value": fp,
                    "raw_value": fr,
                    "mode": "final_snapshot",
                    "label": "纯净快照",
                    "selected_turn_ids": [],
                    "selected_seqs": [],
                    "char_count": len(fp),
                })

            return {
                "prompt": fp,
                "negative": fn,
                "raw_prompt": fr,
                "prefix": "",
                "artist": "",
                "mode": "final_snapshot",
                "label": "纯净快照",
                "selected_turn_ids": [],
                "selected_seqs": [],
                "assembly_items": [],
                "outputs": resolved_pure_outputs,
                "session": None,
            }

        if use_trial_cache and messages_override is None:
            rev = self.db.compute_session_revision(session_id)
            trial = self.db.get_session_trial(
                session_id,
                seed=seed,
                revision=rev,
                external_text=external_text or "",
                rules_enabled=bool(state.get("rules_enabled", True)),
            )
            if trial is not None and isinstance(trial.get("assembled"), dict):
                cached_asm = dict(trial["assembled"])
                cached_asm["session"] = self.db.get_session(session_id) or cached_asm.get("session")
                cached_asm["trial_cached"] = True
                cached_asm["trial_seed"] = int(seed)
                cached_asm["trial_replayed_messages"] = list(trial.get("replayed_messages") or [])
                cached_asm["trial_replayed_seqs"] = list(trial.get("replayed_seqs") or [])
                return cached_asm

        session = self.db.ensure_session(session_id)
        messages = list(messages_override) if messages_override is not None else self.db.list_messages(session_id)
        latest_snap_id: Optional[int] = None
        latest_snap_seed: Optional[int] = None
        if overlay_latest_snapshot and messages_override is None:
            latest_snap = self.db.get_latest_run_snapshot(session_id)
            if latest_snap is not None and latest_snap.get("status") in ("completed", "running"):
                latest_snap_id = int(latest_snap["id"])
                latest_snap_seed = int(latest_snap.get("seed") or 0)
                replayed_list = latest_snap.get("replayed_messages") or []
                if isinstance(replayed_list, list) and replayed_list:
                    snap_ts = max(
                        float(latest_snap.get("finished_at") or 0),
                        float(latest_snap.get("started_at") or 0),
                        float(latest_snap.get("created_at") or 0),
                    )
                    rm_by_id: Dict[int, Dict[str, Any]] = {}
                    rm_by_seq: Dict[int, Dict[str, Any]] = {}
                    for rm in replayed_list:
                        if not isinstance(rm, dict):
                            continue
                        if rm.get("id") is not None:
                            try:
                                rm_by_id[int(rm["id"])] = rm
                            except (TypeError, ValueError):
                                pass
                        if rm.get("seq") is not None:
                            try:
                                rm_by_seq[int(rm["seq"])] = rm
                            except (TypeError, ValueError):
                                pass
                    overlaid_messages: List[Dict[str, Any]] = []
                    for m in messages:
                        mmeta = m.get("meta") or {}
                        actor = m.get("actor") or {}
                        is_replayable = (
                            not m.get("locked", True)
                            and not mmeta.get("edited")
                            and mmeta.get("replayable", True) is not False
                            and str(actor.get("origin") or "").lower() not in ("mcp", "echo")
                            and str(actor.get("protocol") or "").upper() not in ("MCP", "ECHO")
                        )
                        rm = None
                        if is_replayable and float(m.get("updated_at") or 0) <= snap_ts + 0.001:
                            rm = rm_by_id.get(int(m["id"]))
                            if rm is None:
                                cand = rm_by_seq.get(int(m["seq"]))
                                if cand is not None and (not cand.get("kind") or cand.get("kind") == m.get("kind")):
                                    rm = cand
                        if rm is not None:
                            next_m = dict(m)
                            if rm.get("rendered_text") is not None:
                                next_m["rendered_text"] = str(rm["rendered_text"])
                            elif rm.get("text") is not None:
                                next_m["rendered_text"] = str(rm["text"])
                            if rm.get("text") is not None:
                                next_m["text"] = str(rm["text"])
                            elif rm.get("rendered_text") is not None:
                                next_m["text"] = str(rm["rendered_text"])
                            if isinstance(rm.get("attachments"), list) and rm["attachments"]:
                                next_m["attachments"] = [dict(a) for a in rm["attachments"] if isinstance(a, dict)]
                            overlaid_messages.append(next_m)
                        else:
                            overlaid_messages.append(m)
                    messages = overlaid_messages
        messages_by_id = {int(m["id"]): m for m in messages}
        turns = self.db.project_turns_from_messages(messages)
        turns_by_id = {int(t["id"]): t for t in turns}
        non_empty_turns = [
            t
            for t in turns
            if str(t.get("response_text") or "").strip()
            and (t.get("response_meta") or {}).get("status") != "error"
            and not (t.get("response_meta") or {}).get("is_echo")
        ]
        latest = non_empty_turns[-1] if non_empty_turns else None
        effective_outputs = self.db.get_effective_outputs(session_id, turns=turns, messages=messages)
        det_badges = compute_port_determinism(effective_outputs, messages, turns=turns)
        det_by_idx = {idx: d for idx, d in enumerate(det_badges)}
        primary_str_idx = self.db._first_string_output_index(effective_outputs)
        ext_val = str(external_text or "").strip()

        resolved_outputs: List[Dict[str, Any]] = []
        primary_res: Optional[Dict[str, Any]] = None
        primary_items: List[Dict[str, Any]] = []

        for idx, out_spec in enumerate(effective_outputs):
            det_info = det_by_idx.get(idx)
            if out_spec.get("kind") == "image":
                src = str(out_spec.get("source") or "unbound")
                fname = str(out_spec.get("filename") or "")
                img_name = str(out_spec.get("image_name") or fname)
                if src == "wired":
                    resolved_outputs.append({
                        "id": out_spec["id"],
                        "name": out_spec["name"],
                        "kind": "image",
                        "source": "wired",
                        "filename": "",
                        "image_name": "画布连线图",
                        "url": "",
                        "exists": True,
                        "missing": False,
                        "width": None,
                        "height": None,
                        "turn_seq": None,
                        "turn_role": "wired",
                        "label": "画布连线图",
                        **({"determinism": det_info} if det_info else {}),
                    })
                elif src == "attachment" and fname:
                    disk_path = self.attachments.resolve_safe(fname)
                    exists = disk_path is not None
                    w, h = _probe_image_dimensions(disk_path) if disk_path else (None, None)
                    tseq = out_spec.get("turn_seq")
                    trole = out_spec.get("turn_role")
                    if not exists:
                        img_label = "本地图片缺失"
                    elif tseq and trole == "response":
                        img_label = f"第 #{tseq} 轮产出"
                    elif tseq and trole == "request":
                        img_label = f"第 #{tseq} 轮附带"
                    else:
                        img_label = img_name or "已绑定图片"
                    resolved_outputs.append({
                        "id": out_spec["id"],
                        "name": out_spec["name"],
                        "kind": "image",
                        "source": "attachment",
                        "filename": fname,
                        "image_name": img_name,
                        "url": f"/xcn_every_prompt/attachments/{fname}" if exists else "",
                        "exists": exists,
                        "missing": not exists,
                        "width": w,
                        "height": h,
                        "turn_seq": tseq,
                        "turn_role": trole,
                        "label": img_label,
                        **({"determinism": det_info} if det_info else {}),
                    })
                else:
                    resolved_outputs.append({
                        "id": out_spec["id"],
                        "name": out_spec["name"],
                        "kind": "image",
                        "source": "unbound",
                        "filename": "",
                        "image_name": "",
                        "url": "",
                        "exists": False,
                        "missing": False,
                        "width": None,
                        "height": None,
                        "turn_seq": None,
                        "turn_role": None,
                        "label": "待选图",
                        **({"determinism": det_info} if det_info else {}),
                    })
                continue

            is_primary = idx == primary_str_idx
            slot_items = list(out_spec.get("items") or [])
            ev = self._evaluate_string_output(
                items=slot_items,
                turns=turns,
                turns_by_id=turns_by_id,
                messages=messages,
                messages_by_id=messages_by_id,
                latest_turn=latest,
                join_mode=session["join_mode"],
                seed=seed,
                ext_val=ext_val,
                state=state,
                is_primary=is_primary,
                draft_prompt=draft_prompt,
                session_id=session_id,
            )
            if is_primary:
                primary_res = ev
                primary_items = slot_items
            resolved_outputs.append({
                "id": out_spec["id"],
                "name": out_spec["name"],
                "kind": "string",
                "items": slot_items,
                "value": ev["value"],
                "raw_value": ev["raw_value"],
                "mode": ev["mode"],
                "label": ev["label"],
                "selected_turn_ids": ev["selected_turn_ids"],
                "selected_seqs": ev["selected_seqs"],
                "char_count": len(ev["value"]),
                **({"determinism": det_info} if det_info else {}),
            })

        if primary_res is None:
            primary_res = {
                "value": "",
                "raw_value": "",
                "prefix": "",
                "artist": "",
                "negative": "",
                "mode": "empty",
                "label": "空会话",
                "selected_turn_ids": [],
                "selected_seqs": [],
            }

        unlocked_seqs = [
            int(m["seq"])
            for m in messages
            if not m.get("locked", True)
            and (m.get("meta") or {}).get("replayable", True) is not False
            and not (m.get("meta") or {}).get("edited")
            and (m.get("actor") or {}).get("origin") not in ("mcp", "echo")
            and (m.get("actor") or {}).get("protocol") not in ("MCP", "ECHO")
        ]

        return {
            "prompt": primary_res["value"],
            "negative": primary_res["negative"],
            "raw_prompt": primary_res["raw_value"],
            "prefix": primary_res["prefix"],
            "artist": primary_res["artist"],
            "mode": primary_res["mode"],
            "label": primary_res["label"],
            "selected_turn_ids": primary_res["selected_turn_ids"],
            "selected_seqs": primary_res["selected_seqs"],
            "assembly_items": primary_items,
            "outputs": resolved_outputs,
            "replay_summary": {
                "unlocked_seqs": unlocked_seqs,
                "replay_count": len(unlocked_seqs),
                "total_messages": len(messages),
            },
            **({"latest_snapshot_id": latest_snap_id, "latest_snapshot_seed": latest_snap_seed} if latest_snap_id is not None else {}),
            "session": {**session, "assembly_items": primary_items, "outputs": effective_outputs},
        }

    def resolve_output_values(
        self,
        assembled: Dict[str, Any],
        *,
        wired_image: Any = None,
        connected_slots: Optional[set] = None,
    ) -> tuple:
        """Resolve runtime ComfyUI output tuple matching dynamic slots 0..N-1 (STRING & single IMAGE)."""
        outputs = assembled.get("outputs")
        if not isinstance(outputs, list) or not outputs:
            return (str(assembled.get("prompt") or ""),)

        values: List[Any] = []
        for idx, out in enumerate(outputs):
            if not isinstance(out, dict):
                values.append("")
                continue
            kind = str(out.get("kind") or "string").lower()
            name = str(out.get("name") or f"output_{idx + 1}")
            if kind == "string":
                values.append(str(out.get("value") or ""))
                continue

            is_required = connected_slots is None or idx in connected_slots
            if out.get("unbound_final_only"):
                if is_required:
                    raise ValueError(
                        f"图片输出端口「{name}」来自仅最终结果快照，不包含图片实体，请重新选图或导入 .xcn-session.zip 交接包。"
                    )
                values.append(None)
                continue

            src = str(out.get("source") or "unbound")
            if src == "wired":
                if wired_image is not None:
                    values.append(normalize_wired_image_to_tensor(wired_image))
                elif is_required:
                    raise ValueError(f"图片输出端口「{name}」配置为透传画布连线图，但节点 image 输入未连线。")
                else:
                    values.append(None)
            elif src == "attachment":
                fname = str(out.get("filename") or "")
                disk_path = self.attachments.resolve_safe(fname) if fname else None
                if disk_path is not None:
                    values.append(load_comfy_image_tensor(disk_path))
                elif is_required:
                    raise ValueError(
                        f"图片输出端口「{name}」引用的本地图片缺失（{fname or '未命名'}），请重新选图或导入 .xcn-session.zip 交接包。"
                    )
                else:
                    values.append(None)
            else:
                if is_required:
                    raise ValueError(f"图片输出端口「{name}」尚未绑定图片，请先在输出区选择图片后再运行。")
                values.append(None)

        return tuple(values) if values else (str(assembled.get("prompt") or ""),)

    # --- Unified Multi-Role Fan-out Execution (QAAAAAA) ---

    def _build_input_binding_for_send(
        self,
        *,
        explicit_binding: Optional[Dict[str, Any]],
        pub_atts: List[Dict[str, Any]],
        wired_image: Any,
        messages_before: List[Dict[str, Any]],
        user_message: Optional[Dict[str, Any]],
        cardinality: str,
        wired_saved_filenames: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        if isinstance(explicit_binding, dict):
            return dict(explicit_binding)

        images_from: List[Dict[str, Any]] = []
        prior_att_owner: Dict[str, Dict[str, Any]] = {}
        for m in messages_before:
            for a in m.get("attachments") or []:
                if isinstance(a, dict) and a.get("filename"):
                    prior_att_owner[str(a["filename"])] = m

        wired_saved_list = [str(f) for f in (wired_saved_filenames or []) if str(f)]
        wired_saved_set = set(wired_saved_list)
        if wired_image is not None:
            wired_entry: Dict[str, Any] = {"type": "wired"}
            if wired_saved_list:
                wired_entry["fallback_filenames"] = wired_saved_list
                if user_message is not None:
                    wired_entry["fallback_message_id"] = user_message["id"]
                    wired_entry["fallback_seq"] = user_message["seq"]
            images_from.append(wired_entry)
        for att in pub_atts:
            fn = str(att.get("filename") or "")
            if not fn or fn in wired_saved_set:
                continue
            owner = prior_att_owner.get(fn)
            if owner is not None:
                images_from.append({"type": "message", "message_id": owner["id"], "seq": owner["seq"], "filename": fn})
            elif user_message is not None:
                images_from.append({"type": "message", "message_id": user_message["id"], "seq": user_message["seq"], "filename": fn})
            else:
                images_from.append({"type": "attachment", "filename": fn})

        binding: Dict[str, Any] = {}
        if user_message is not None:
            binding["text_from"] = {"type": "message", "message_id": user_message["id"], "seq": user_message["seq"]}
        if images_from:
            binding["images_from"] = images_from
            binding["image_cardinality"] = cardinality
        return binding or None

    def execute_chat_messages(
        self,
        *,
        session_id: str = "default",
        engines: Optional[List[str]] = None,
        engine: str = "direct",
        text: str = "",
        attachments: Any = None,
        llm_task: str = "auto",
        use_context: bool = True,
        context_turn_ids: Optional[List[int]] = None,
        context_message_ids: Optional[List[int]] = None,
        input_binding: Optional[Dict[str, Any]] = None,
        seed: int = 0,
        composer_state: Any = None,
        wired_image: Any = None,
        external_text: Optional[str] = None,
        auto_archive: bool = False,
        pin_immediately: bool = False,
        raise_on_error: bool = False,
        actor: Optional[Dict[str, Any]] = None,
        on_stream: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        evict_after: bool = False,
    ) -> Dict[str, Any]:
        """Execute single Render + single/multi-role Fan-out Process, writing QAAAAAA atomic messages."""
        def _emit(payload: Dict[str, Any]) -> None:
            if on_stream is None:
                return
            try:
                on_stream(payload)
            except Exception:
                pass

        state = parse_composer_state(composer_state)
        sid = (session_id or state.get("session_id") or "default").strip() or "default"
        raw_engines = [str(e).strip() for e in (engines or []) if str(e).strip()]
        if not raw_engines:
            raw_engines = [(engine or "direct").strip() or "direct"]

        # Resolve processors
        resolved_procs: List[Tuple[str, BaseProcessor]] = []
        for eng_id in raw_engines:
            proc = resolve_processor(
                eng_id,
                self.config_manager,
                wd14=self.wd14,
                llm=self.llm,
                db=self.db,
            )
            if proc.spec.invocation == "passive":
                raise ValueError(f"角色「{proc.spec.display_name}」为被动外部角色，不能主动点名派发。")
            resolved_procs.append((eng_id, proc))

        non_speak = [(eid, p) for eid, p in resolved_procs if not isinstance(p, SpeakOnlyProcessor)]
        if non_speak:
            # If SpeakOnly is primary alongside secondary chips, only dispatch active non-SpeakOnly roles
            active_procs = non_speak
            is_speak_only = False
        else:
            active_procs = resolved_procs[:1]
            is_speak_only = True

        primary_eng = active_procs[0][0]
        user_text = (text or "").strip()
        raw_atts = attachments if attachments is not None else state.get("attachments")

        t0 = time.perf_counter()
        temp_files: List[Path] = []
        messages_before = self.db.list_messages(sid)
        turns_before = self.db.project_turns_from_messages(messages_before)

        # --- Stage 1: Q Normalization ---
        if primary_eng == "external":
            raw_q_text = (external_text or "").strip() or user_text
        elif primary_eng == "random_wildcard":
            raw_q_text = user_text or str(state.get("wildcard_template") or "").strip()
            if not raw_q_text:
                raise ValueError("请先在输入框输入提示词或随机抽词内容。")
        elif primary_eng == "random_library":
            raw_q_text = "{{ random_lib() }}"
        else:
            raw_q_text = user_text

        try:
            # --- Stage 2: Single Unified Deterministic Render BEFORE Process ---
            if primary_eng != "random_library":
                q_res = self._render_q(
                    raw_q_text,
                    seed=seed,
                    external_text=external_text or "",
                    session_messages=messages_before,
                    session_turns=turns_before,
                    structured_skills=True,
                )
            else:
                rf = state.get("random_filter") or {}
                picked = self.db.roll_random_prompt(
                    kind=str(rf.get("kind") or "full"),
                    folder=str(rf.get("folder") or ""),
                    favorite_only=bool(rf.get("favorite_only", False)),
                    query=str(rf.get("query") or ""),
                    seed=seed,
                )
                if not picked:
                    raise ValueError("提示词库中暂无符合条件的条目，请先收藏或导入提示词。")
                rolled = self.wildcards.resolve_text(picked["content"], seed=seed)
                self.db.increment_prompt_use(int(picked["id"]))
                q_res = {
                    "rendered_text": rolled,
                    "full_rendered_text": rolled,
                    "skill_instruction": "",
                    "resolved_skills": [],
                    "raw_template": raw_q_text,
                    "_picked_title": picked["title"],
                }

            resolved_skills = q_res["resolved_skills"]
            rendered_body = q_res["rendered_text"]
            rendered_full = q_res["full_rendered_text"]
            skill_inst = str(q_res.get("skill_instruction") or "").strip()
            rendered_from_template = bool(raw_q_text and rendered_full != raw_q_text)

            # Collect image inputs AFTER Jinja2 validation succeeds
            persist_wired = not is_speak_only
            wired_saved_filenames: List[str] = []
            has_explicit_images_binding = isinstance(input_binding, dict) and isinstance(input_binding.get("images_from"), list) and len(input_binding["images_from"]) > 0
            if has_explicit_images_binding:
                img_paths, pub_atts = self._resolve_images_from_binding(
                    input_binding["images_from"],
                    messages_before,
                    wired_image=wired_image if persist_wired else None,
                    persist_wired=persist_wired,
                    temp_files=temp_files,
                )
            else:
                img_paths, pub_atts = self._collect_image_inputs(
                    raw_atts,
                    wired_image if persist_wired else None,
                    persist_wired_for_bubble=persist_wired,
                    temp_files=temp_files,
                    wired_filenames_out=wired_saved_filenames,
                )

            # Honor input_binding.text_from during Send consistently with Replay
            eff_rendered_body = rendered_body
            eff_rendered_full = rendered_full
            has_explicit_text_binding = False
            if isinstance(input_binding, dict) and isinstance(input_binding.get("text_from"), dict):
                tf = input_binding["text_from"]
                ttype = str(tf.get("type") or "").lower()
                bound_txt = ""
                if ttype == "external":
                    bound_txt = str(external_text or "").strip()
                elif ttype == "message":
                    by_id = {int(m["id"]): m for m in messages_before}
                    by_seq = {int(m["seq"]): m for m in messages_before}
                    pm = (
                        by_id.get(int(tf["message_id"]))
                        if tf.get("message_id") is not None
                        else by_seq.get(int(tf.get("seq") or 0))
                    )
                    if pm:
                        bound_txt = str(pm.get("text") or pm.get("rendered_text") or "").strip()
                if bound_txt:
                    has_explicit_text_binding = True
                    eff_rendered_body = f"{bound_txt}\n{rendered_body}".strip() if rendered_body else bound_txt
                    eff_rendered_full = f"{bound_txt}\n{rendered_full}".strip() if rendered_full else bound_txt

            has_any_text = bool(raw_q_text or eff_rendered_full)
            has_any_imgs = bool(img_paths or pub_atts)
            can_relay = bool(messages_before) and not is_speak_only

            if is_speak_only and not has_any_text and not has_any_imgs:
                raise ValueError("请先输入提示词，或输入 / 插入指令与随机抽词后再发送。")
            if not has_any_text and not has_any_imgs and not can_relay:
                raise ValueError("请输入文本指令或附带图片后再发送。")

            cfg_replay = self.config_manager.get().get("replay", {})
            max_images = int(cfg_replay.get("max_images", 8))

            # --- Create User Message (unless empty-text relay or pure bound relay) ---
            user_msg: Optional[Dict[str, Any]] = None
            should_write_user = bool(raw_q_text) or (has_any_imgs and not has_explicit_images_binding) or is_speak_only
            if should_write_user:
                modality = (
                    "image+text"
                    if (pub_atts and eff_rendered_body)
                    else (
                        "image"
                        if pub_atts
                        else ("template" if ("{{" in raw_q_text or "{%" in raw_q_text or primary_eng.startswith("random")) else "direct")
                    )
                )
                params_summary = ""
                if primary_eng == "random_library":
                    params_summary = f"词库随机 · 种子 {seed}"
                elif primary_eng == "random_wildcard" or (is_speak_only and rendered_from_template):
                    params_summary = f"随机种子 {seed}"

                user_model_used = (
                    f"template ({q_res['_picked_title']})"
                    if "_picked_title" in q_res
                    else ("template" if modality == "template" else ("external" if primary_eng == "external" else "direct"))
                )
                user_meta: Dict[str, Any] = {
                    "engine": primary_eng,
                    "model_used": user_model_used,
                    "modality": modality,
                    "rendered_from_template": rendered_from_template,
                    "params_summary": params_summary,
                    "skills": [{"id": s["id"], "label": s["label"]} for s in resolved_skills],
                    "skill_instruction": skill_inst,
                    "task": llm_task,
                    "seed": int(seed),
                    "replayable": actor is None,
                    "speak_only": is_speak_only,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000) if is_speak_only else 0,
                    "vram_released": True,
                }
                if is_speak_only and eff_rendered_full:
                    user_meta["last_good_cache"] = {"text": eff_rendered_full, "attachments": pub_atts}

                user_msg = self.db.add_message(
                    session_id=sid,
                    kind="user",
                    actor=actor or self.db._default_user_actor(),
                    raw_text=raw_q_text,
                    rendered_text=eff_rendered_full if is_speak_only else rendered_full,
                    text=eff_rendered_full if is_speak_only else rendered_body,
                    attachments=pub_atts,
                    locked=True,
                    meta=user_meta,
                    pin_immediately=(pin_immediately and is_speak_only),
                )
                if user_msg is not None:
                    _emit({"type": "user_message", "message": user_msg})

            if is_speak_only:
                assembled = self.assemble_session_output(
                    sid,
                    composer_state=state,
                    draft_prompt="",
                    seed=seed,
                    external_text=external_text or "",
                )
                history_entry = None
                if auto_archive and assembled["prompt"]:
                    history_entry = self.db.record_history(
                        final_prompt=assembled["prompt"],
                        negative_prompt=assembled["negative"],
                        raw_prompt=assembled["raw_prompt"],
                        source_mode=primary_eng,
                        llm_mode="off",
                        llm_profile="",
                        seed=seed,
                    )
                return {
                    "user_message": user_msg,
                    "agent_messages": [],
                    "created_messages": [user_msg] if user_msg else [],
                    "messages": self.db.list_messages(sid),
                    "turn": self.db.get_turn(user_msg["id"]) if user_msg else None,
                    "assembled": assembled,
                    "prompt": assembled["prompt"],
                    "negative": assembled["negative"],
                    "raw_prompt": assembled["raw_prompt"],
                    "engine_used": primary_eng,
                    "model_used": user_msg["meta"]["model_used"] if user_msg else primary_eng,
                    "used_vision": False,
                    "notice": "",
                    "errors": [],
                    "history_id": history_entry["id"] if history_entry else None,
                }

            # --- Stage 3: Process Fan-out (shared R and S_before) ---
            def _run_one_processor(idx: int, eng_id: str, proc: BaseProcessor) -> Dict[str, Any]:
                pt0 = time.perf_counter()
                stream_id = f"s_{idx}_{uuid.uuid4().hex[:8]}"
                step_binding = self._build_input_binding_for_send(
                    explicit_binding=input_binding,
                    pub_atts=pub_atts,
                    wired_image=wired_image,
                    messages_before=messages_before,
                    user_message=user_msg,
                    cardinality=proc.spec.image_cardinality,
                    wired_saved_filenames=wired_saved_filenames,
                )
                hist_msgs, ctx_seqs = self.build_llm_context_messages(
                    sid,
                    use_context=bool(use_context),
                    context_turn_ids=context_turn_ids,
                    context_message_ids=context_message_ids,
                    messages_override=messages_before,
                    context_policy=proc.spec.context_policy,
                )
                if cancel_event is not None and cancel_event.is_set():
                    return {
                        "ok": False,
                        "cancelled_empty": True,
                        "stream_id": stream_id,
                        "index": idx,
                        "engine": eng_id,
                        "proc": proc,
                        "step_binding": step_binding,
                        "ctx_seqs": ctx_seqs,
                        "elapsed_ms": 0,
                    }

                _emit({
                    "type": "agent_start",
                    "stream_id": stream_id,
                    "index": idx,
                    "engine": eng_id,
                    "actor": proc.to_actor_dict(),
                    "reply_to": user_msg["id"] if user_msg else None,
                })

                def _step_stream(ev: Dict[str, Any]) -> None:
                    etype = ev.get("type")
                    if etype == "stage":
                        _emit({
                            "type": "agent_stage",
                            "stream_id": stream_id,
                            "index": idx,
                            "engine": eng_id,
                            "stage": str(ev.get("stage") or "generating"),
                            **{k: v for k, v in ev.items() if k not in ("type", "stage")},
                        })
                    elif etype == "delta":
                        _emit({
                            "type": "agent_delta",
                            "stream_id": stream_id,
                            "index": idx,
                            "engine": eng_id,
                            "content": str(ev.get("content") or ""),
                            "reasoning": str(ev.get("reasoning") or ""),
                        })

                try:
                    if proc.spec.text_input == "required" and not (eff_rendered_body or eff_rendered_full).strip():
                        raise ReplayContractError({
                            "ok": False,
                            "code": "INVALID_INPUT",
                            "expected": "non-empty text input",
                            "actual": "",
                            "available_images": [],
                            "hint": f"{proc.spec.display_name} 需要文本输入。",
                        })

                    eff_cardinality = str((step_binding or {}).get("image_cardinality") or proc.spec.image_cardinality)
                    adapted_paths, adapted_atts, card_notice = self._adapt_images_for_processor(
                        img_paths,
                        pub_atts,
                        proc.spec,
                        cardinality=eff_cardinality,
                        max_images=max_images,
                        explicit_images_bound=bool((step_binding or {}).get("images_from") and isinstance(input_binding, dict)),
                    )

                    # Text-only LLM shouldn't store ignored image attachments in its step meta
                    if proc.spec.image_input == "none" and adapted_paths:
                        used_atts_for_step: List[Dict[str, Any]] = []
                    else:
                        used_atts_for_step = adapted_atts

                    if (
                        not eff_rendered_body
                        and not adapted_paths
                        and not resolved_skills
                        and not hist_msgs
                    ):
                        raise ValueError("请输入文本指令或附带图片后再发送。")

                    inp = ProcessInput(
                        session_id=sid,
                        rendered_text=eff_rendered_body,
                        full_rendered_text=eff_rendered_full,
                        raw_text=raw_q_text,
                        skill_instruction=skill_inst,
                        resolved_skills=resolved_skills,
                        image_paths=adapted_paths,
                        attachments=used_atts_for_step,
                        history_messages=hist_msgs,
                        context_seqs=ctx_seqs,
                        seed=int(seed),
                        composer_state=state,
                        input_binding=step_binding,
                        extra_notice=card_notice,
                        llm_task=llm_task,
                        on_stream=_step_stream if on_stream is not None else None,
                        cancel_event=cancel_event,
                        evict_after=evict_after,
                    )

                    if proc.is_local_heavy():
                        with self._local_exec_lock:
                            out = proc.run(inp)
                    else:
                        out = proc.run(inp)

                    elapsed_ms = round((time.perf_counter() - pt0) * 1000)
                    is_cancelled = bool((out.meta or {}).get("cancelled")) or (
                        cancel_event is not None and cancel_event.is_set()
                    )
                    if is_cancelled:
                        if not str(out.text or "").strip() and not (out.attachments or []):
                            _emit({
                                "type": "agent_cancelled",
                                "stream_id": stream_id,
                                "index": idx,
                                "engine": eng_id,
                                "has_partial": False,
                            })
                            return {
                                "ok": False,
                                "cancelled_empty": True,
                                "stream_id": stream_id,
                                "index": idx,
                                "engine": eng_id,
                                "proc": proc,
                                "step_binding": step_binding,
                                "ctx_seqs": ctx_seqs,
                                "elapsed_ms": elapsed_ms,
                            }
                    else:
                        self._check_output_guard(
                            proc.spec,
                            out,
                            max_images=max_images,
                            cardinality=eff_cardinality,
                        )

                    # Compute params_summary matching existing conventions
                    if eng_id in ("tagger", "tagger_merge") or eng_id.startswith("tagger:"):
                        tcfg_eff = {**self.config_manager.get()["tagger"], **(state.get("tagger_override") or {})}
                        psummary = f"WD14 · gen={tcfg_eff.get('general_threshold', 0.35)} · char={tcfg_eff.get('character_threshold', 0.85)}"
                    elif proc.spec.context_policy == "single_turn":
                        psummary = f"{'+'.join(s['label'] for s in resolved_skills)} · 仅本次输入" if resolved_skills else "仅本次输入"
                    else:
                        ctx_note = f" · 附带历史 {len(ctx_seqs)}轮" if ctx_seqs else " · 仅本次输入"
                        psummary = (f"{'+'.join(s['label'] for s in resolved_skills)}{ctx_note}") if resolved_skills else f"对话{ctx_note}"

                    return {
                        "ok": True,
                        "stream_id": stream_id,
                        "index": idx,
                        "engine": eng_id,
                        "proc": proc,
                        "output": out,
                        "stopped": is_cancelled,
                        "step_binding": step_binding,
                        "ctx_seqs": ctx_seqs,
                        "params_summary": psummary,
                        "elapsed_ms": elapsed_ms,
                    }
                except Exception as exc:
                    elapsed_ms = round((time.perf_counter() - pt0) * 1000)
                    diag = getattr(exc, "diagnostic", None)
                    err_code = (diag or {}).get("code") or ("MISSING_IMAGE" if "MISSING_IMAGE" in str(exc) else "EXECUTION_ERROR")
                    return {
                        "ok": False,
                        "stream_id": stream_id,
                        "index": idx,
                        "engine": eng_id,
                        "proc": proc,
                        "error": exc,
                        "error_code": err_code,
                        "error_message": str(exc),
                        "diagnostic": diag,
                        "step_binding": step_binding,
                        "ctx_seqs": ctx_seqs,
                        "elapsed_ms": elapsed_ms,
                    }

            # Run local-heavy processors serially and API/Fn processors concurrently
            results_by_idx: Dict[int, Dict[str, Any]] = {}
            concurrent_tasks: List[Tuple[int, str, BaseProcessor]] = []
            serial_tasks: List[Tuple[int, str, BaseProcessor]] = []
            for idx, (eid, proc) in enumerate(active_procs):
                if proc.is_local_heavy() or len(active_procs) == 1:
                    serial_tasks.append((idx, eid, proc))
                else:
                    concurrent_tasks.append((idx, eid, proc))

            if concurrent_tasks:
                with ThreadPoolExecutor(max_workers=min(4, len(concurrent_tasks))) as pool:
                    fut_map = {pool.submit(_run_one_processor, idx, eid, proc): idx for idx, eid, proc in concurrent_tasks}
                    for fut, idx in fut_map.items():
                        results_by_idx[idx] = fut.result()

            for idx, eid, proc in serial_tasks:
                results_by_idx[idx] = _run_one_processor(idx, eid, proc)

            ordered_results = [results_by_idx[i] for i in range(len(active_procs))]

            if (
                raise_on_error
                and len(ordered_results) == 1
                and not ordered_results[0]["ok"]
                and not ordered_results[0].get("cancelled_empty")
            ):
                # Clean up user message if legacy single-turn execute_chat_turn failed
                if user_msg is not None:
                    self.db.delete_message(user_msg["id"])
                raise ordered_results[0]["error"]

            agent_msgs: List[Dict[str, Any]] = []
            errors: List[Dict[str, Any]] = []
            first_notice = ""
            first_model_used = primary_eng
            any_vision = False
            history_llm_mode = llm_task if primary_eng.startswith("llm") else "off"
            if resolved_skills and primary_eng.startswith("llm"):
                history_llm_mode = "+".join(s["id"] for s in resolved_skills)

            for r in ordered_results:
                if r.get("cancelled_empty"):
                    continue
                proc = r["proc"]
                eng_id = r["engine"]
                if r["ok"]:
                    out: ProcessOutput = r["output"]
                    out_meta = out.meta or {}
                    if not first_notice and out.notice:
                        first_notice = out.notice
                    if out.used_vision:
                        any_vision = True
                    first_model_used = out.model_used or eng_id
                    explicit_ctx_ids = context_message_ids or context_turn_ids
                    explicit_ctx_empty = (
                        context_message_ids is not None
                        and len(context_message_ids) == 0
                        and not context_turn_ids
                    )
                    vram_released_flag = (
                        bool(out_meta["vram_released"])
                        if "vram_released" in out_meta
                        else True
                    )
                    agent_meta: Dict[str, Any] = {
                        "engine": eng_id,
                        "model_used": out.model_used,
                        "elapsed_ms": r["elapsed_ms"],
                        "used_vision": out.used_vision,
                        "vram_released": vram_released_flag,
                        "replayable": proc.spec.replayable,
                        "status": "ok",
                        "skills": [{"id": s["id"], "label": s["label"]} for s in resolved_skills],
                        "skill_instruction": skill_inst,
                        "use_context": bool(use_context) and proc.spec.context_policy != "single_turn" and not explicit_ctx_empty,
                        "context_seqs": r["ctx_seqs"],
                        **({"context_message_ids": [int(x) for x in explicit_ctx_ids]} if explicit_ctx_ids else {}),
                        **({"context_explicit_empty": True} if explicit_ctx_empty else {}),
                        "params_summary": r["params_summary"],
                        "seed": int(seed),
                        "task": llm_task,
                        "last_good_cache": {"text": out.text, "attachments": out.attachments},
                        **({"notice": out.notice} if out.notice else {}),
                    }
                    if out_meta.get("reasoning"):
                        agent_meta["reasoning"] = str(out_meta["reasoning"])
                    if out_meta.get("load_ms") is not None:
                        agent_meta["load_ms"] = int(out_meta["load_ms"])
                    if out_meta.get("gen_ms") is not None:
                        agent_meta["gen_ms"] = int(out_meta["gen_ms"])
                    if out_meta.get("cached_in_vram"):
                        agent_meta["cached_in_vram"] = True
                    if r.get("stopped") or out_meta.get("cancelled"):
                        agent_meta["stopped"] = True

                    a_msg = self.db.add_message(
                        session_id=sid,
                        kind="agent",
                        actor=proc.to_actor_dict(),
                        raw_text=raw_q_text,
                        rendered_text=eff_rendered_full,
                        text=out.text,
                        attachments=out.attachments,
                        locked=True,
                        reply_to=user_msg["id"] if user_msg else None,
                        input_binding=r["step_binding"],
                        meta=agent_meta,
                        pin_immediately=pin_immediately and (len(ordered_results) == 1 or len(agent_msgs) == 0),
                    )
                    agent_msgs.append(a_msg)
                    _emit({
                        "type": "agent_done",
                        "stream_id": r["stream_id"],
                        "index": r["index"],
                        "engine": eng_id,
                        "message": a_msg,
                    })
                else:
                    explicit_ctx_ids = context_message_ids or context_turn_ids
                    err_meta = {
                        "engine": eng_id,
                        "model_used": proc.spec.display_name,
                        "elapsed_ms": r["elapsed_ms"],
                        "used_vision": False,
                        "vram_released": True,
                        "replayable": proc.spec.replayable,
                        "status": "error",
                        "fanout_error": True,
                        "error_code": r["error_code"],
                        "error_message": r["error_message"],
                        "skills": [{"id": s["id"], "label": s["label"]} for s in resolved_skills],
                        "skill_instruction": skill_inst,
                        "use_context": bool(use_context) and proc.spec.context_policy != "single_turn",
                        "context_seqs": r["ctx_seqs"],
                        **({"context_message_ids": [int(x) for x in explicit_ctx_ids]} if explicit_ctx_ids else {}),
                        "seed": int(seed),
                        "task": llm_task,
                    }
                    err_msg = self.db.add_message(
                        session_id=sid,
                        kind="agent",
                        actor=proc.to_actor_dict(),
                        raw_text=raw_q_text,
                        rendered_text=eff_rendered_full,
                        text="",
                        attachments=[],
                        locked=False,
                        reply_to=user_msg["id"] if user_msg else None,
                        input_binding=r["step_binding"],
                        meta=err_meta,
                    )
                    agent_msgs.append(err_msg)
                    errors.append({
                        "message_id": err_msg["id"],
                        "seq": err_msg["seq"],
                        "engine": eng_id,
                        "code": r["error_code"],
                        "message": r["error_message"],
                        "diagnostic": r["diagnostic"],
                    })
                    _emit({
                        "type": "agent_error",
                        "stream_id": r["stream_id"],
                        "index": r["index"],
                        "engine": eng_id,
                        "message": err_msg,
                        "code": r["error_code"],
                        "error": r["error_message"],
                    })

            all_cancelled_empty = bool(ordered_results) and all(r.get("cancelled_empty") for r in ordered_results)
            any_cancelled = all_cancelled_empty or any(
                bool(r.get("stopped")) or bool(r.get("cancelled_empty"))
                for r in ordered_results
            )
            # If every processor was cancelled before producing any body/attachment, remove the orphaned
            # user prompt bubble so `project_turns_from_messages()` / `auto_latest` never exposes raw input as output.
            if all_cancelled_empty and user_msg is not None and not agent_msgs:
                try:
                    self.db.delete_message(user_msg["id"])
                except Exception:
                    pass
                user_msg = None

            assembled = self.assemble_session_output(
                sid,
                composer_state=state,
                draft_prompt="",
                seed=seed,
                external_text=external_text or "",
            )

            history_entry = None
            if auto_archive and assembled["prompt"] and not all_cancelled_empty:
                history_entry = self.db.record_history(
                    final_prompt=assembled["prompt"],
                    negative_prompt=assembled["negative"],
                    raw_prompt=assembled["raw_prompt"],
                    source_mode=primary_eng,
                    llm_mode=history_llm_mode,
                    llm_profile=primary_eng.split(":", 1)[1] if primary_eng.startswith("llm:") else "",
                    seed=seed,
                )

            primary_turn = None
            if agent_msgs:
                primary_turn = self.db.get_turn(agent_msgs[0]["id"])
            elif user_msg:
                primary_turn = self.db.get_turn(user_msg["id"])

            created_msgs = ([user_msg] if user_msg else []) + agent_msgs
            return {
                "user_message": user_msg,
                "agent_messages": agent_msgs,
                "created_messages": created_msgs,
                "messages": self.db.list_messages(sid),
                "turn": primary_turn,
                "assembled": assembled,
                "prompt": assembled["prompt"],
                "negative": assembled["negative"],
                "raw_prompt": assembled["raw_prompt"],
                "engine_used": primary_eng,
                "model_used": first_model_used,
                "used_vision": any_vision,
                "notice": first_notice,
                "cancelled": any_cancelled,
                "errors": errors,
                "history_id": history_entry["id"] if history_entry else None,
            }
        finally:
            for tf in temp_files:
                try:
                    tf.unlink(missing_ok=True)
                except OSError:
                    pass

    def execute_chat_turn(
        self,
        *,
        session_id: str = "default",
        engine: str = "direct",
        text: str = "",
        attachments: Any = None,
        llm_task: str = "auto",
        use_context: bool = True,
        context_turn_ids: Optional[List[int]] = None,
        seed: int = 0,
        composer_state: Any = None,
        wired_image: Any = None,
        external_text: Optional[str] = None,
        auto_archive: bool = True,
        pin_immediately: bool = False,
        actor: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Backwards-compatible single-turn Q->Render->Process->A execution backed by chat_messages."""
        return self.execute_chat_messages(
            session_id=session_id,
            engines=[engine or "direct"],
            engine=engine,
            text=text,
            attachments=attachments,
            llm_task=llm_task,
            use_context=use_context,
            context_turn_ids=context_turn_ids,
            seed=seed,
            composer_state=composer_state,
            wired_image=wired_image,
            external_text=external_text,
            auto_archive=auto_archive,
            pin_immediately=pin_immediately,
            raise_on_error=True,
            actor=actor,
        )

    # --- Sequential #1..#N Replay Scheduler ---

    def _resolve_images_from_binding(
        self,
        images_from: List[Dict[str, Any]],
        prefix_messages: List[Dict[str, Any]],
        *,
        wired_image: Any = None,
        persist_wired: bool = False,
        temp_files: Optional[List[Path]] = None,
    ) -> tuple[List[Path], List[Dict[str, Any]]]:
        paths: List[Path] = []
        atts: List[Dict[str, Any]] = []
        seen_fnames = set()
        by_id = {int(m["id"]): m for m in prefix_messages}
        by_seq = {int(m["seq"]): m for m in prefix_messages}

        for src in images_from or []:
            if not isinstance(src, dict):
                continue
            stype = str(src.get("type") or "").lower()
            if stype == "wired":
                if wired_image is not None:
                    w_paths, w_atts = self._collect_image_inputs(
                        [], wired_image, persist_wired_for_bubble=persist_wired, temp_files=temp_files
                    )
                    paths.extend(w_paths)
                    atts.extend(w_atts)
                else:
                    fb_names = src.get("fallback_filenames")
                    if isinstance(fb_names, list):
                        for raw_fn in fb_names:
                            fn = Path(str(raw_fn or "")).name
                            p = self.attachments.resolve_safe(fn)
                            if p is not None and fn not in seen_fnames:
                                seen_fnames.add(fn)
                                paths.append(p)
                                atts.append({
                                    "filename": fn,
                                    "name": fn,
                                    "url": f"/xcn_every_prompt/attachments/{fn}",
                                })
            elif stype == "attachment":
                fn = Path(str(src.get("filename") or "")).name
                p = self.attachments.resolve_safe(fn)
                if p is not None and fn not in seen_fnames:
                    seen_fnames.add(fn)
                    paths.append(p)
                    atts.append({
                        "filename": fn,
                        "name": str(src.get("name") or fn),
                        "url": f"/xcn_every_prompt/attachments/{fn}",
                    })
            elif stype == "message":
                m = None
                if src.get("message_id") is not None:
                    m = by_id.get(int(src["message_id"]))
                if m is None and src.get("seq") is not None:
                    m = by_seq.get(int(src["seq"]))
                wanted_fn = Path(str(src.get("filename") or "")).name if src.get("filename") else ""
                if m is not None:
                    for att in m.get("attachments") or []:
                        if not isinstance(att, dict):
                            continue
                        fn = str(att.get("filename") or "")
                        if (
                            str(att.get("media_type") or "").strip().lower() == "video"
                            or str(att.get("mime") or "").strip().lower().startswith("video/")
                            or Path(fn).suffix.lower() in (".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v")
                        ):
                            continue
                        if wanted_fn and Path(fn).name != wanted_fn:
                            continue
                        p = self.attachments.resolve_safe(fn)
                        if p is not None and fn not in seen_fnames:
                            seen_fnames.add(fn)
                            paths.append(p)
                            atts.append({
                                "filename": fn,
                                "name": str(att.get("name") or fn),
                                "url": f"/xcn_every_prompt/attachments/{fn}",
                            })
        return paths, atts

    def resolve_agent_step_text_and_skills(
        self,
        msg: Dict[str, Any],
        prefix_messages: List[Dict[str, Any]],
        *,
        external_text: str = "",
    ) -> Tuple[str, str, List[Dict[str, Any]], str, Optional[Dict[str, Any]]]:
        """Resolve (user_body, skill_inst, resolved_skills, raw_for_step, parent) consistently for replay & single-step rerun."""
        prefix_by_id = {int(pm["id"]): pm for pm in prefix_messages}
        prefix_by_seq = {int(pm["seq"]): pm for pm in prefix_messages}
        meta = msg.get("meta") or {}
        ib = msg.get("input_binding") or {}
        tf = ib.get("text_from")

        parent = (
            prefix_by_id.get(int(msg["reply_to"]))
            if msg.get("reply_to") is not None
            else None
        )
        skill_inst = str(meta.get("skill_instruction") or "")
        resolved_skills = list(meta.get("skills") or [])
        raw_for_step = str(msg.get("raw_text") or "")

        if parent is not None:
            pmeta = parent.get("meta") or {}
            raw_for_step = str(parent.get("raw_text") or raw_for_step)
            skill_inst = str(pmeta.get("skill_instruction") or skill_inst)
            resolved_skills = list(pmeta.get("skills") or resolved_skills)
            q_text = str(parent.get("text") or parent.get("rendered_text") or "").strip()
        elif meta.get("text_from_deleted") or (isinstance(tf, dict) and str(tf.get("type") or "").lower() == "deleted"):
            q_text = ""
        elif isinstance(tf, dict) and tf:
            q_text = str(msg.get("raw_text") or "").strip()
        else:
            q_text = str(msg.get("rendered_text") or msg.get("raw_text") or "").strip()

        tf_points_to_parent = False
        if isinstance(tf, dict) and tf.get("type") == "message" and parent is not None:
            tf_mid = tf.get("message_id")
            tf_seq = tf.get("seq")
            if tf_mid is not None and int(tf_mid) == int(parent["id"]):
                tf_points_to_parent = True
            elif tf_mid is None and tf_seq is not None and int(tf_seq) == int(parent["seq"]):
                tf_points_to_parent = True

        user_body = q_text
        if isinstance(tf, dict) and tf and not tf_points_to_parent:
            ttype = str(tf.get("type") or "").lower()
            bound_txt = ""
            if ttype == "deleted":
                bound_txt = ""
            elif ttype == "external":
                bound_txt = str(external_text or "").strip()
            elif ttype == "message":
                pm = (
                    prefix_by_id.get(int(tf["message_id"]))
                    if tf.get("message_id") is not None
                    else prefix_by_seq.get(int(tf.get("seq") or 0))
                )
                if pm:
                    bound_txt = str(pm.get("text") or pm.get("rendered_text") or "").strip()
            if bound_txt:
                user_body = f"{bound_txt}\n{q_text}".strip() if q_text else bound_txt

        return user_body, skill_inst, resolved_skills, raw_for_step, parent

    def replay_session_pipeline(
        self,
        session_id: str,
        *,
        seed: int = 0,
        external_text: str = "",
        wired_image: Any = None,
        composer_state: Any = None,
        fallback_policy_default: Optional[str] = None,
        max_images_override: Optional[int] = None,
        commit_to_session: bool = True,
    ) -> Dict[str, Any]:
        """Sequentially replay unlocked messages #1..#N while respecting locked boundaries & 4-layer fallbacks."""
        state = parse_composer_state(composer_state)
        session = self.db.ensure_session(session_id)
        all_messages = self.db.list_messages(session_id)
        cfg_replay = self.config_manager.get().get("replay", {})
        sess_rcfg = session.get("replay_config") or {}

        default_fallback = (
            fallback_policy_default
            or sess_rcfg.get("default_fallback_policy")
            or cfg_replay.get("default_fallback_policy")
            or "fallback_to_cache"
        )
        max_images = int(
            max_images_override
            or sess_rcfg.get("max_images")
            or cfg_replay.get("max_images")
            or 8
        )
        default_max_retries = int(cfg_replay.get("default_max_retries", 0))

        # Collect IDs & seqs referenced by any downstream step or output port so muted-but-referenced steps stay in S_prefix
        effective_outputs = self.db.get_effective_outputs(session_id, messages=all_messages)
        all_turns = self.db.project_turns_from_messages(all_messages)
        turn_by_seq = {int(t["seq"]): t for t in all_turns}
        non_error_non_empty_turns = [
            t
            for t in all_turns
            if str(t.get("response_text") or "").strip()
            and (t.get("response_meta") or {}).get("status") != "error"
        ]
        if non_error_non_empty_turns:
            latest_turn = non_error_non_empty_turns[-1]
        else:
            non_error_turns = [
                t for t in all_turns if (t.get("response_meta") or {}).get("status") != "error"
            ]
            latest_turn = non_error_turns[-1] if non_error_turns else None
        msg_by_id_all = {int(m["id"]): m for m in all_messages}
        msg_by_seq_all = {int(m["seq"]): m for m in all_messages}

        referenced_ids = set()
        referenced_seqs = set()

        def _mark_latest_referenced() -> None:
            if latest_turn is not None:
                ltid = int(latest_turn["id"])
                referenced_ids.add(ltid)
                lmsg = msg_by_id_all.get(ltid)
                if lmsg and lmsg.get("reply_to") is not None:
                    referenced_ids.add(int(lmsg["reply_to"]))

        def _scan_tpl_refs(tpl_text: str) -> None:
            if not tpl_text:
                return
            for m_ref in _MSG_REF_RE.finditer(tpl_text):
                referenced_seqs.add(int(m_ref.group(1)))
            for t_ref in _TURN_REF_RE.finditer(tpl_text):
                t_obj = turn_by_seq.get(int(t_ref.group(1)))
                if t_obj is not None:
                    tid = int(t_obj["id"])
                    referenced_ids.add(tid)
                    tmsg = msg_by_id_all.get(tid)
                    if tmsg and tmsg.get("reply_to") is not None:
                        referenced_ids.add(int(tmsg["reply_to"]))
            if _LATEST_REF_RE.search(tpl_text):
                _mark_latest_referenced()

        for out_idx, out_spec in enumerate(effective_outputs):
            if out_spec.get("kind") == "string":
                out_items = out_spec.get("items") or []
                if out_idx == 0 and not out_items:
                    _mark_latest_referenced()
                for it in out_items:
                    if it.get("type") == "turn":
                        tid = int(it["turn_id"])
                        referenced_ids.add(tid)
                        tmsg = msg_by_id_all.get(tid)
                        if tmsg and tmsg.get("reply_to") is not None:
                            referenced_ids.add(int(tmsg["reply_to"]))
                    elif it.get("type") == "message":
                        referenced_ids.add(int(it["message_id"]))
                    elif it.get("type") == "latest":
                        _mark_latest_referenced()
                    elif it.get("type") == "text" and it.get("source_turn_id") is None and it.get("source_message_id") is None:
                        _scan_tpl_refs(str(it.get("content") or ""))
        for m in all_messages:
            if m.get("reply_to") is not None:
                referenced_ids.add(int(m["reply_to"]))
            ib = m.get("input_binding") or {}
            tf = ib.get("text_from")
            if isinstance(tf, dict) and tf.get("type") == "message":
                if tf.get("message_id") is not None:
                    referenced_ids.add(int(tf["message_id"]))
                if tf.get("seq") is not None:
                    referenced_seqs.add(int(tf["seq"]))
            for imf in ib.get("images_from") or []:
                if isinstance(imf, dict) and imf.get("type") == "message":
                    if imf.get("message_id") is not None:
                        referenced_ids.add(int(imf["message_id"]))
                    if imf.get("seq") is not None:
                        referenced_seqs.add(int(imf["seq"]))
            if m["kind"] == "user" and m.get("raw_text"):
                _scan_tpl_refs(str(m["raw_text"]))

        # Unlocked direct downstream bindings per message id (for Output Guard image existence & cardinality checks)
        unlocked_downstream_img_deps: set = set()
        downstream_img_constraints: Dict[int, Dict[str, Any]] = {}
        for m in all_messages:
            mmeta = m.get("meta") or {}
            m_unlocked = (
                not m.get("locked", True)
                and mmeta.get("replayable", True) is not False
                and not mmeta.get("edited")
                and not (mmeta.get("status") == "error" and mmeta.get("fanout_error"))
            )
            if not m_unlocked:
                continue
            ib_m = m.get("input_binding") or {}
            cons_card = str(ib_m.get("image_cardinality") or "").strip()
            if not cons_card and m.get("kind") == "agent":
                try:
                    c_eng = str(mmeta.get("engine") or (m.get("actor") or {}).get("id") or "llm:default")
                    c_proc = resolve_processor(
                        c_eng,
                        self.config_manager,
                        wd14=self.wd14,
                        llm=self.llm,
                        db=self.db,
                    )
                    cons_card = str(c_proc.spec.image_cardinality or "")
                except Exception:
                    cons_card = ""
            for imf in ib_m.get("images_from") or []:
                if not isinstance(imf, dict) or imf.get("type") != "message":
                    continue
                target_pm = None
                if imf.get("message_id") is not None:
                    target_pm = msg_by_id_all.get(int(imf["message_id"]))
                if target_pm is None and imf.get("seq") is not None:
                    target_pm = msg_by_seq_all.get(int(imf["seq"]))
                if target_pm is not None:
                    pid = int(target_pm["id"])
                    unlocked_downstream_img_deps.add(pid)
                    c = downstream_img_constraints.setdefault(
                        pid, {"strict_one": False, "max_images": max_images}
                    )
                    if cons_card == "strict_one" and not imf.get("filename"):
                        c["strict_one"] = True

        s_prefix: List[Dict[str, Any]] = []
        pending_updates: List[Tuple[int, int, Dict[str, Any], Any, bool]] = []
        replayed_seqs: List[int] = []
        replayed_ids: set = set()
        fallback_seqs: List[int] = []
        dependency_notices: Dict[int, List[int]] = {}
        temp_files: List[Path] = []

        try:
            for msg in all_messages:
                mid = int(msg["id"])
                mseq = int(msg["seq"])
                meta = dict(msg.get("meta") or {})
                actor = msg.get("actor") or {}

                # Skip historical fan-out error bubbles so chat failures don't corrupt or block replay
                if meta.get("status") == "error" and meta.get("fanout_error"):
                    continue

                # Muted & unreferenced messages are skipped cleanly during replay
                if msg.get("muted_from_ctx") and mid not in referenced_ids and mseq not in referenced_seqs:
                    continue

                is_replayable = meta.get("replayable", True) is not False and (
                    actor.get("origin") not in ("mcp", "echo")
                    and actor.get("protocol") not in ("MCP", "ECHO")
                )
                is_edited = bool(meta.get("edited", False))
                is_locked = bool(msg.get("locked", True)) or (not is_replayable) or is_edited

                # Collect upstream dependencies that were unlocked/replayed
                upstream_deps: List[int] = []
                prefix_by_id = {int(pm["id"]): pm for pm in s_prefix}
                prefix_by_seq = {int(pm["seq"]): pm for pm in s_prefix}
                if msg.get("reply_to") is not None:
                    pm = prefix_by_id.get(int(msg["reply_to"]))
                    if pm and (int(pm["id"]) in replayed_ids or not pm.get("locked", True)):
                        upstream_deps.append(int(pm["seq"]))
                ib = msg.get("input_binding") or {}
                tf = ib.get("text_from")
                if isinstance(tf, dict) and tf.get("type") == "message":
                    pm = prefix_by_id.get(int(tf["message_id"])) if tf.get("message_id") is not None else prefix_by_seq.get(int(tf.get("seq") or 0))
                    if pm and (int(pm["id"]) in replayed_ids or not pm.get("locked", True)):
                        upstream_deps.append(int(pm["seq"]))
                for imf in ib.get("images_from") or []:
                    if isinstance(imf, dict) and imf.get("type") == "message":
                        pm = prefix_by_id.get(int(imf["message_id"])) if imf.get("message_id") is not None else prefix_by_seq.get(int(imf.get("seq") or 0))
                        if pm and (int(pm["id"]) in replayed_ids or not pm.get("locked", True)):
                            upstream_deps.append(int(pm["seq"]))
                if msg["kind"] == "user" and msg.get("raw_text"):
                    for m_ref in _MSG_REF_RE.finditer(msg["raw_text"]):
                        pm = prefix_by_seq.get(int(m_ref.group(1)))
                        if pm and (int(pm["id"]) in replayed_ids or not pm.get("locked", True)):
                            upstream_deps.append(int(pm["seq"]))

                if is_locked:
                    if upstream_deps:
                        dependency_notices[mid] = sorted(set(upstream_deps))
                    s_prefix.append(msg)
                    continue

                # Unlocked & replayable step
                sub_seed = derive_seed(seed, mseq)
                proc: Optional[BaseProcessor] = None
                step_cardinality = str(ib.get("image_cardinality") or "merge_all")
                role_cfg: Dict[str, Any] = {}
                if msg["kind"] == "agent":
                    eng_hint = str(meta.get("engine") or actor.get("id") or "")
                    if eng_hint.startswith("llm:"):
                        pid_hint = eng_hint.split(":", 1)[1].strip()
                        if pid_hint and pid_hint != "default" and not pid_hint.startswith("file:"):
                            profiles = self.config_manager.get().get("llm", {}).get("profiles", [])
                            role_cfg = next((p for p in profiles if isinstance(p, dict) and p.get("id") == pid_hint), {}) or {}
                    elif eng_hint.startswith("tagger:role:"):
                        rid_hint = eng_hint.split(":", 2)[2].strip()
                        troles = self.config_manager.get().get("tagger", {}).get("roles", [])
                        role_cfg = next((r for r in troles if isinstance(r, dict) and r.get("id") == rid_hint), {}) or {}

                step_policy = str(
                    meta.get("fallback_policy")
                    or role_cfg.get("fallback_policy")
                    or default_fallback
                )
                if step_policy not in ("fail_fast", "fallback_to_cache"):
                    step_policy = "fallback_to_cache"

                try:
                    if msg["kind"] == "user":
                        rt_start = time.perf_counter()
                        q_res = self._render_q(
                            str(msg.get("raw_text") or ""),
                            seed=sub_seed,
                            external_text=external_text,
                            session_messages=s_prefix,
                            session_turns=self.db.project_turns_from_messages(s_prefix),
                            structured_skills=True,
                        )
                        new_text = q_res["full_rendered_text"]
                        out_obj = ProcessOutput(
                            text=new_text,
                            attachments=list(msg.get("attachments") or []),
                            model_used=str(meta.get("model_used") or "direct"),
                        )
                        user_out_card = (
                            "strict_one"
                            if downstream_img_constraints.get(mid, {}).get("strict_one")
                            else "merge_all"
                        )
                        self._check_output_guard(
                            SpeakOnlyProcessor().spec,
                            out_obj,
                            requires_image_downstream=(mid in unlocked_downstream_img_deps),
                            max_images=max_images,
                            cardinality=user_out_card,
                            is_image_only_user=(not str(msg.get("raw_text") or "").strip() and bool(msg.get("attachments"))),
                        )
                        meta["skills"] = [{"id": s["id"], "label": s["label"]} for s in q_res["resolved_skills"]]
                        meta["skill_instruction"] = q_res["skill_instruction"]
                        meta["seed"] = sub_seed
                        prev_ps = str(meta.get("params_summary") or "")
                        if "词库随机" in prev_ps:
                            meta["params_summary"] = f"词库随机 · 种子 {int(seed)}"
                        elif prev_ps or q_res.get("used_dynamic"):
                            meta["params_summary"] = f"随机种子 {int(seed)}"
                        meta["elapsed_ms"] = round((time.perf_counter() - rt_start) * 1000)
                        meta["status"] = "ok"
                        meta["fallback_used"] = False
                        meta.pop("error_code", None)
                        meta.pop("error_message", None)
                        meta["last_good_cache"] = {"text": new_text, "attachments": list(msg.get("attachments") or [])}
                        user_body_for_msg = new_text if meta.get("speak_only") else str(q_res.get("rendered_text") or new_text)
                        user_patch = {
                            "rendered_text": new_text,
                            "text": user_body_for_msg,
                            "meta": meta,
                            "clear_meta_keys": ["error_code", "error_message"],
                        }
                        staged_msg = {**msg, **user_patch}
                        s_prefix.append(staged_msg)
                        pending_updates.append((mid, mseq, user_patch, msg.get("updated_at"), False))
                        replayed_ids.add(mid)
                        continue

                    # kind == "agent"
                    pt_start = time.perf_counter()
                    eng_str = str(meta.get("engine") or actor.get("id") or "llm:default")
                    proc = resolve_processor(
                        eng_str,
                        self.config_manager,
                        wd14=self.wd14,
                        llm=self.llm,
                        db=self.db,
                    )

                    # Assemble text & skills from reply_to parent / msg in S_prefix without re-rendering locked parents
                    user_body, skill_inst, resolved_skills, raw_for_step, parent = (
                        self.resolve_agent_step_text_and_skills(
                            msg,
                            s_prefix,
                            external_text=external_text,
                        )
                    )

                    # Assemble input images
                    cand_paths: List[Path] = []
                    cand_atts: List[Dict[str, Any]] = []
                    explicit_imgs_bound = isinstance(ib.get("images_from"), list) and len(ib["images_from"]) > 0
                    if explicit_imgs_bound:
                        cand_paths, cand_atts = self._resolve_images_from_binding(
                            ib["images_from"],
                            s_prefix,
                            wired_image=wired_image,
                            persist_wired=False,
                            temp_files=temp_files,
                        )
                    elif msg.get("reply_to") is not None and int(msg["reply_to"]) in prefix_by_id:
                        parent = prefix_by_id[int(msg["reply_to"])]
                        cand_paths, cand_atts = self._collect_image_inputs(
                            parent.get("attachments") or [],
                            None,
                            persist_wired_for_bubble=False,
                            temp_files=temp_files,
                        )
                    elif wired_image is not None and proc.spec.image_input in ("required", "optional"):
                        cand_paths, cand_atts = self._collect_image_inputs(
                            [],
                            wired_image,
                            persist_wired_for_bubble=False,
                            temp_files=temp_files,
                        )

                    step_cardinality = str(ib.get("image_cardinality") or proc.spec.image_cardinality)
                    adapted_paths, adapted_atts, card_notice = self._adapt_images_for_processor(
                        cand_paths,
                        cand_atts,
                        proc.spec,
                        cardinality=step_cardinality,
                        max_images=max_images,
                        explicit_images_bound=explicit_imgs_bound,
                    )

                    ctx_up_to_seq = mseq - 1
                    if msg.get("reply_to") is not None and int(msg["reply_to"]) in prefix_by_id:
                        ctx_up_to_seq = min(ctx_up_to_seq, int(prefix_by_id[int(msg["reply_to"])]["seq"]) - 1)
                    hist_msgs, ctx_seqs = self.build_llm_context_messages(
                        session_id,
                        up_to_seq=max(0, ctx_up_to_seq),
                        use_context=bool(meta.get("use_context", True)),
                        context_message_ids=meta.get("context_message_ids"),
                        messages_override=s_prefix,
                        context_policy=proc.spec.context_policy,
                        context_explicit_empty=bool(meta.get("context_explicit_empty", False)),
                    )

                    inp = ProcessInput(
                        session_id=session_id,
                        rendered_text=user_body,
                        full_rendered_text=user_body,
                        raw_text=raw_for_step,
                        skill_instruction=skill_inst,
                        resolved_skills=resolved_skills,
                        image_paths=adapted_paths,
                        attachments=adapted_atts,
                        history_messages=hist_msgs,
                        context_seqs=ctx_seqs,
                        seed=sub_seed,
                        composer_state=state,
                        input_binding=ib or None,
                        extra_notice=card_notice,
                        llm_task=str(meta.get("task") or "auto"),
                    )

                    is_api_proc = isinstance(proc, OpenAIAPIProcessor) or proc.spec.badge_protocol == "API"
                    raw_max_ret = (
                        meta.get("max_retries")
                        if meta.get("max_retries") is not None
                        else role_cfg.get("max_retries", default_max_retries)
                    )
                    max_ret = (
                        max(0, min(2, int(raw_max_ret)))
                        if is_api_proc
                        else 0
                    )
                    retry_count = 0
                    last_exc: Optional[Exception] = None
                    out_res: Optional[ProcessOutput] = None
                    for attempt in range(max_ret + 1):
                        try:
                            if proc.is_local_heavy():
                                with self._local_exec_lock:
                                    out_res = proc.run(inp)
                            else:
                                out_res = proc.run(inp)
                            break
                        except Exception as exc:
                            last_exc = exc
                            if attempt < max_ret and is_api_proc and _is_transient_api_error(exc):
                                retry_count += 1
                                continue
                            raise
                    assert out_res is not None

                    eff_out_card = (
                        "strict_one"
                        if downstream_img_constraints.get(mid, {}).get("strict_one")
                        else step_cardinality
                    )
                    self._check_output_guard(
                        proc.spec,
                        out_res,
                        requires_image_downstream=(mid in unlocked_downstream_img_deps),
                        max_images=max_images,
                        cardinality=eff_out_card,
                    )

                    out_res_meta = out_res.meta or {}
                    meta["model_used"] = out_res.model_used or meta.get("model_used", "")
                    meta["used_vision"] = out_res.used_vision
                    meta["elapsed_ms"] = round((time.perf_counter() - pt_start) * 1000)
                    meta["seed"] = sub_seed
                    meta["context_seqs"] = ctx_seqs
                    meta["retry_count"] = retry_count
                    meta["status"] = "ok"
                    meta["fallback_used"] = False
                    clear_keys = ["error_code", "error_message", "fanout_error", "stopped"]
                    if out_res_meta.get("reasoning"):
                        meta["reasoning"] = str(out_res_meta["reasoning"])
                    else:
                        meta.pop("reasoning", None)
                        clear_keys.append("reasoning")
                    if out_res_meta.get("load_ms") is not None:
                        meta["load_ms"] = int(out_res_meta["load_ms"])
                    if out_res_meta.get("gen_ms") is not None:
                        meta["gen_ms"] = int(out_res_meta["gen_ms"])
                    for timing_key in ("first_token_ms", "free_vram_ms", "image_prepare_ms"):
                        if out_res_meta.get(timing_key) is not None:
                            meta[timing_key] = int(out_res_meta[timing_key])
                        else:
                            meta.pop(timing_key, None)
                            clear_keys.append(timing_key)
                    if out_res_meta.get("load_mode"):
                        meta["load_mode"] = str(out_res_meta["load_mode"])
                    if out_res_meta.get("device"):
                        meta["device"] = str(out_res_meta["device"])
                    else:
                        meta.pop("device", None)
                        clear_keys.append("device")
                    if "vram_released" in out_res_meta:
                        meta["vram_released"] = bool(out_res_meta["vram_released"])
                    else:
                        meta.pop("vram_released", None)
                        clear_keys.append("vram_released")
                    if out_res_meta.get("cached_in_vram"):
                        meta["cached_in_vram"] = True
                    else:
                        meta.pop("cached_in_vram", None)
                        clear_keys.append("cached_in_vram")
                    if out_res.notice:
                        meta["notice"] = out_res.notice
                    else:
                        meta.pop("notice", None)
                        clear_keys.append("notice")
                    meta.pop("error_code", None)
                    meta.pop("error_message", None)
                    meta["last_good_cache"] = {
                        "text": out_res.text,
                        "attachments": list(out_res.attachments or []),
                    }

                    agent_patch = {
                        "rendered_text": user_body,
                        "text": out_res.text,
                        "attachments": list(out_res.attachments or []),
                        "meta": meta,
                        "clear_meta_keys": clear_keys,
                    }
                    staged_msg = {**msg, **agent_patch}
                    s_prefix.append(staged_msg)
                    pending_updates.append((mid, mseq, agent_patch, msg.get("updated_at"), False))
                    replayed_ids.add(mid)

                except Exception as exc:
                    # A user interrupt must reach ComfyUI's interrupted path even
                    # for a step configured to fall back to its last good result.
                    if isinstance(exc, InterruptedError) or type(exc).__name__ == "InterruptProcessingException":
                        raise
                    diag = dict(getattr(exc, "diagnostic", None) or {})
                    code = str(diag.get("code") or ("MISSING_IMAGE" if "MISSING_IMAGE" in str(exc) else "EXECUTION_ERROR"))
                    diag.setdefault("ok", False)
                    diag["failed_step"] = mseq
                    diag["failed_message_id"] = mid
                    diag["code"] = code
                    diag.setdefault("expected", "valid step output")
                    diag.setdefault("actual", str(exc)[:200])
                    diag.setdefault(
                        "available_images",
                        [img["filename"] for img in self.db.list_session_images(session_id)],
                    )
                    diag.setdefault("hint", str(exc))

                    cache = meta.get("last_good_cache")
                    if step_policy == "fallback_to_cache" and isinstance(cache, dict):
                        cached_text = str(cache.get("text") or "")
                        raw_cached_atts = [dict(a) for a in (cache.get("attachments") or []) if isinstance(a, dict)]
                        valid_cached_atts = []
                        atts_ok = True
                        for ca in raw_cached_atts:
                            fn = str(ca.get("filename") or "")
                            if not fn or self.attachments.resolve_safe(fn) is None:
                                atts_ok = False
                                break
                            valid_cached_atts.append(ca)
                        if atts_ok and (bool(cached_text.strip()) or bool(valid_cached_atts)):
                            try:
                                if msg["kind"] == "user":
                                    fb_spec = SpeakOnlyProcessor().spec
                                elif proc is not None:
                                    fb_spec = proc.spec
                                else:
                                    fb_spec = ProcessorSpec(
                                        id=str(meta.get("engine") or actor.get("id") or "agent"),
                                        display_name=str(actor.get("name") or "Agent"),
                                        badge_protocol="LOCAL",
                                        text_input="optional",
                                        image_input="optional",
                                        image_cardinality="merge_all",
                                        context_policy="multi_turn",
                                        invocation="active",
                                        replayable=True,
                                        output_modalities=("text", "image") if valid_cached_atts else ("text",),
                                    )
                                fb_card = (
                                    "strict_one"
                                    if downstream_img_constraints.get(mid, {}).get("strict_one")
                                    else ("merge_all" if msg["kind"] == "user" else step_cardinality)
                                )
                                self._check_output_guard(
                                    fb_spec,
                                    ProcessOutput(text=cached_text, attachments=valid_cached_atts),
                                    requires_image_downstream=(mid in unlocked_downstream_img_deps),
                                    max_images=max_images,
                                    cardinality=fb_card,
                                    is_image_only_user=(
                                        msg["kind"] == "user"
                                        and not str(msg.get("raw_text") or "").strip()
                                        and bool(valid_cached_atts)
                                    ),
                                )
                                meta["fallback_used"] = True
                                meta["status"] = "fallback"
                                meta["error_code"] = code
                                meta["error_message"] = str(exc)
                                meta["notice"] = f"已回退缓存（{code}）"
                                fb_patch = {
                                    "text": cached_text,
                                    "attachments": valid_cached_atts,
                                    "meta": meta,
                                }
                                staged_msg = {**msg, **fb_patch}
                                s_prefix.append(staged_msg)
                                pending_updates.append((mid, mseq, fb_patch, msg.get("updated_at"), True))
                                continue
                            except Exception:
                                pass

                    # fail_fast (or fallback_to_cache with invalid/missing cache): preserve last_good_cache, mark error, abort!
                    meta["fallback_used"] = False
                    meta["status"] = "error"
                    meta["error_code"] = code
                    meta["error_message"] = str(exc)
                    if commit_to_session:
                        try:
                            self.db.update_message(
                                mid,
                                {"meta": meta},
                                mark_edited=False,
                                expected_updated_at=msg.get("updated_at"),
                            )
                        except MessageUpdateConflict:
                            # Preserve a concurrent edit when recording the replay error.
                            pass
                    self.set_last_diagnostic(session_id, diag)
                    raise ReplayContractError(diag) from exc

            # Build dynamic replayed message payloads (for snapshot recording and/or optional static commit)
            patch_by_id: Dict[int, Dict[str, Any]] = {}
            replayed_messages_delta: List[Dict[str, Any]] = []
            replayed_seqs: List[int] = []
            fallback_seqs: List[int] = []
            for p_mid, p_mseq, p_patch, _p_exp_ts, p_is_fb in pending_updates:
                orig_m = msg_by_id_all.get(int(p_mid)) or {}
                merged_meta = dict(orig_m.get("meta") or {})
                if isinstance(p_patch.get("meta"), dict):
                    merged_meta.update(p_patch["meta"])
                for ck in p_patch.get("clear_meta_keys") or []:
                    merged_meta.pop(str(ck), None)
                staged_copy = {
                    **orig_m,
                    "rendered_text": str(p_patch.get("rendered_text", orig_m.get("rendered_text", ""))),
                    "text": str(p_patch.get("text", orig_m.get("text", ""))),
                    "attachments": (
                        [dict(a) for a in p_patch["attachments"] if isinstance(a, dict)]
                        if isinstance(p_patch.get("attachments"), list)
                        else list(orig_m.get("attachments") or [])
                    ),
                    "meta": merged_meta,
                }
                patch_by_id[int(p_mid)] = staged_copy
                compact_replay_meta: Dict[str, Any] = {}
                for mk in (
                    "engine",
                    "model_used",
                    "seed",
                    "params_summary",
                    "elapsed_ms",
                    "load_ms",
                    "gen_ms",
                    "cached_in_vram",
                    "used_vision",
                    "vram_released",
                    "reasoning",
                    "notice",
                    "status",
                    "fallback_used",
                    "retry_count",
                    "skills",
                    "context_seqs",
                    "rendered_from_template",
                ):
                    if mk in merged_meta and merged_meta[mk] is not None:
                        compact_replay_meta[mk] = merged_meta[mk]
                replayed_messages_delta.append(
                    {
                        "id": int(p_mid),
                        "seq": int(p_mseq),
                        "kind": str(orig_m.get("kind") or "agent"),
                        "actor": dict(orig_m.get("actor") or {}),
                        "rendered_text": staged_copy["rendered_text"],
                        "text": staged_copy["text"],
                        "attachments": staged_copy["attachments"],
                        "meta": compact_replay_meta,
                        "fallback_used": bool(p_is_fb),
                    }
                )
                if p_is_fb:
                    fallback_seqs.append(int(p_mseq))
                else:
                    replayed_seqs.append(int(p_mseq))

            if commit_to_session:
                # Atomically verify no concurrent manual edits occurred and commit staged updates into static session
                try:
                    replayed_seqs, fallback_seqs = self.db.commit_replay_updates(pending_updates)
                except ValueError as exc:
                    diag = {
                        "ok": False,
                        "code": "CONCURRENT_EDIT_CONFLICT",
                        "expected": "unmodified messages during replay",
                        "actual": str(exc),
                        "hint": str(exc),
                    }
                    self.set_last_diagnostic(session_id, diag)
                    raise ReplayContractError(diag) from exc

                self.set_last_diagnostic(session_id, None)
                final_messages = self.db.list_messages(session_id)
                assembled = self.assemble_session_output(
                    session_id,
                    composer_state=state,
                    seed=seed,
                    external_text=external_text,
                )
            else:
                # Read-only replay (Session -> Snapshot): keep static chat_messages untouched!
                self.set_last_diagnostic(session_id, None)
                final_messages = [patch_by_id.get(int(m["id"]), m) for m in all_messages]
                assembled = self.assemble_session_output(
                    session_id,
                    composer_state=state,
                    seed=seed,
                    external_text=external_text,
                    messages_override=final_messages,
                )

            return {
                "ok": True,
                "session_id": session_id,
                "replayed_seqs": replayed_seqs,
                "fallback_seqs": fallback_seqs,
                "replayed_messages": replayed_messages_delta,
                "dependency_notices": dependency_notices,
                "messages": final_messages,
                "assembled": assembled,
                "prompt": assembled["prompt"],
                "negative": assembled["negative"],
                "raw_prompt": assembled["raw_prompt"],
                "seed": int(seed),
            }
        finally:
            for tf in temp_files:
                try:
                    tf.unlink(missing_ok=True)
                except OSError:
                    pass

    # --- Node Queue Entrypoint (4-Way Precedence per SPEC §4.1.3) ---

    def run_node_queue(
        self,
        *,
        prompt: str = "",
        engine: str = "direct",
        llm_task: str = "auto",
        queue_mode: str = "frozen",
        seed: int = 0,
        auto_archive: bool = True,
        composer_state: Any = None,
        wired_image: Any = None,
        external_text: Optional[str] = None,
        commit_to_session: bool = False,
    ) -> Dict[str, Any]:
        """ComfyUI Queue execution entrypoint honoring strict 4-way precedence."""
        state = parse_composer_state(composer_state)
        is_pure_final = (
            str(state.get("snapshot_mode") or "").strip().lower() == "final_only"
            and not str(state.get("session_id") or "").strip()
            and isinstance(state.get("final_snapshot"), dict)
        )
        sid = str(state.get("session_id") or "default").strip() or "default"
        qmode = (queue_mode or "frozen").strip().lower()

        # Priority 1: Pure final_only snapshot -> 0ms return final_snapshot
        if is_pure_final:
            assembled = self.assemble_session_output(
                sid,
                composer_state=state,
                draft_prompt=prompt,
                seed=seed,
                external_text=external_text or "",
            )
            return {
                "turn": None,
                "replayed_seqs": [],
                "fallback_seqs": [],
                "assembled": assembled,
                "prompt": assembled["prompt"],
                "negative": assembled["negative"],
                "raw_prompt": assembled["raw_prompt"],
                "engine_used": "final_only",
                "model_used": "final_snapshot",
                "used_vision": False,
                "history_id": None,
            }

        # Priority 2: Any unlocked & replayable message -> ignore queue_mode, run replay_session_pipeline
        # (First check WYSIWYG seed-keyed trial cache so previewed LLM/wildcard results execute verbatim!)
        messages = self.db.list_messages(sid)
        has_unlocked_replayable = any(
            not m.get("locked", True)
            and (m.get("meta") or {}).get("replayable", True) is not False
            and not (m.get("meta") or {}).get("edited")
            and not ((m.get("meta") or {}).get("status") == "error" and (m.get("meta") or {}).get("fanout_error"))
            and (m.get("actor") or {}).get("origin") not in ("mcp", "echo")
            and (m.get("actor") or {}).get("protocol") not in ("MCP", "ECHO")
            for m in messages
        )
        if has_unlocked_replayable:
            rev = self.db.compute_session_revision(sid)
            trial_hit = self.db.get_session_trial(
                sid,
                seed=seed,
                revision=rev,
                external_text=external_text or "",
                rules_enabled=bool(state.get("rules_enabled", True)),
            )
            if trial_hit is not None and (wired_image is None or not trial_hit.get("uses_wired_image")):
                assembled = dict(trial_hit.get("assembled") or {})
                assembled["trial_cached"] = True
                assembled["trial_seed"] = int(seed)
                history_entry = None
                if auto_archive and assembled.get("prompt"):
                    history_entry = self.db.record_history(
                        final_prompt=str(assembled.get("prompt") or ""),
                        negative_prompt=str(assembled.get("negative") or ""),
                        raw_prompt=str(assembled.get("raw_prompt") or ""),
                        source_mode=f"trial_hit:{','.join(str(s) for s in (trial_hit.get('replayed_seqs') or []))}",
                        llm_mode="off",
                        llm_profile="",
                        seed=seed,
                    )
                return {
                    "turn": None,
                    "replayed_seqs": list(trial_hit.get("replayed_seqs") or []),
                    "fallback_seqs": list(trial_hit.get("fallback_seqs") or []),
                    "replayed_messages": list(trial_hit.get("replayed_messages") or []),
                    "dependency_notices": dict(trial_hit.get("dependency_notices") or {}),
                    "assembled": assembled,
                    "prompt": str(trial_hit.get("prompt") or assembled.get("prompt") or ""),
                    "negative": str(trial_hit.get("negative") or assembled.get("negative") or ""),
                    "raw_prompt": str(trial_hit.get("raw_prompt") or assembled.get("raw_prompt") or ""),
                    "engine_used": "trial_cache",
                    "model_used": f"所见即所得复用 (seed {int(seed)})",
                    "used_vision": False,
                    "history_id": history_entry["id"] if history_entry else None,
                }
            replay_res = self.replay_session_pipeline(
                sid,
                seed=seed,
                external_text=external_text or "",
                wired_image=wired_image,
                composer_state=state,
                commit_to_session=commit_to_session,
            )
            assembled = replay_res["assembled"]
            history_entry = None
            if auto_archive and assembled["prompt"]:
                history_entry = self.db.record_history(
                    final_prompt=assembled["prompt"],
                    negative_prompt=assembled["negative"],
                    raw_prompt=assembled["raw_prompt"],
                    source_mode=f"replay:{','.join(str(s) for s in replay_res['replayed_seqs'])}",
                    llm_mode="off",
                    llm_profile="",
                    seed=seed,
                )
            return {
                "turn": None,
                "replayed_seqs": replay_res["replayed_seqs"],
                "fallback_seqs": replay_res["fallback_seqs"],
                "replayed_messages": replay_res.get("replayed_messages") or [],
                "dependency_notices": replay_res["dependency_notices"],
                "assembled": assembled,
                "prompt": assembled["prompt"],
                "negative": assembled["negative"],
                "raw_prompt": assembled["raw_prompt"],
                "engine_used": "replay",
                "model_used": f"replay ({len(replay_res['replayed_seqs'])} 步)",
                "used_vision": False,
                "history_id": history_entry["id"] if history_entry else None,
            }

        # Priority 3: 0 unlocked replayable & queue_mode == "live" -> legacy append one turn
        if qmode == "live":
            res = self.execute_chat_turn(
                session_id=sid,
                engine=engine,
                text=prompt,
                attachments=state.get("attachments"),
                llm_task=llm_task,
                use_context=bool(state.get("use_context", True)),
                context_turn_ids=state.get("context_turn_ids"),
                seed=seed,
                composer_state=state,
                wired_image=wired_image,
                external_text=external_text,
                auto_archive=auto_archive,
            )
            res.setdefault("replayed_seqs", [])
            res.setdefault("fallback_seqs", [])
            return res

        # Priority 4: 0 unlocked replayable & queue_mode == "frozen" -> 0ms assemble_session_output
        assembled = self.assemble_session_output(
            sid,
            composer_state=state,
            draft_prompt=prompt,
            seed=seed,
            external_text=external_text or "",
        )
        history_entry = None
        if auto_archive and assembled["prompt"]:
            history_entry = self.db.record_history(
                final_prompt=assembled["prompt"],
                negative_prompt=assembled["negative"],
                raw_prompt=assembled["raw_prompt"],
                source_mode=f"frozen:{assembled['mode']}",
                llm_mode="off",
                llm_profile="",
                seed=seed,
            )
        return {
            "turn": None,
            "replayed_seqs": [],
            "fallback_seqs": [],
            "assembled": assembled,
            "prompt": assembled["prompt"],
            "negative": assembled["negative"],
            "raw_prompt": assembled["raw_prompt"],
            "engine_used": "frozen",
            "model_used": f"cached ({assembled['label']})",
            "used_vision": False,
            "history_id": history_entry["id"] if history_entry else None,
        }

    # --- Backwards-Compatible Direct Pipeline API ---

    def preview_cpu_only(
        self,
        *,
        prompt: str = "",
        engine: str = "direct",
        seed: int = 0,
        composer_state: Any = None,
    ) -> Dict[str, Any]:
        state = parse_composer_state(composer_state)
        sid = str(state.get("session_id") or "").strip()
        if sid:
            return self.assemble_session_output(sid, composer_state=state, draft_prompt=prompt, seed=seed)

        main = (prompt or "").strip()
        if engine == "random_library":
            rf = state.get("random_filter") or {}
            picked = self.db.roll_random_prompt(
                kind=str(rf.get("kind") or "full"),
                folder=str(rf.get("folder") or ""),
                favorite_only=bool(rf.get("favorite_only", False)),
                query=str(rf.get("query") or ""),
                seed=seed,
            )
            if picked:
                main = picked["content"]
        elif engine == "random_wildcard":
            tpl = str(state.get("wildcard_template") or "").strip() or main
            main = str(self._render_q(tpl, seed=seed, structured_skills=False)["rendered_text"])
        else:
            main = str(self._render_q(main, seed=seed, structured_skills=False)["rendered_text"])

        prefix = self._resolve_slot_text(state, "prefix_preset_id", "prefix_override")
        artist = self._resolve_slot_text(state, "artist_preset_id", "artist_override")
        negative = self._resolve_slot_text(state, "negative_preset_id", "negative_override")
        assembled = assemble_prompt(prefix=prefix, main=main, suffix=artist)
        final_positive = self._apply_active_rules(assembled, state)
        return {
            "prompt": final_positive,
            "negative": negative,
            "raw_prompt": main,
            "prefix": prefix,
            "artist": artist,
            "mode": "preview",
            "label": "预览",
        }

    def run(
        self,
        *,
        prompt: str = "",
        engine: str = "direct",
        llm_task: str = "auto",
        seed: int = 0,
        auto_archive: bool = True,
        composer_state: Any = None,
        wired_image: Any = None,
        external_text: Optional[str] = None,
        record_history: bool = True,
        actor: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Direct single-shot execution (preserved for backwards compatibility & unit tests)."""
        state = parse_composer_state(composer_state)
        sid = str(state.get("session_id") or f"oneshot_{uuid.uuid4().hex[:8]}")
        res = self.execute_chat_turn(
            session_id=sid,
            engine=engine,
            text=prompt,
            attachments=state.get("attachments"),
            llm_task=llm_task,
            use_context=bool(state.get("use_context", False)),
            context_turn_ids=state.get("context_turn_ids"),
            seed=seed,
            composer_state=state,
            wired_image=wired_image,
            external_text=external_text,
            auto_archive=(auto_archive and record_history),
            actor=actor,
        )
        if (engine == "llm" or engine.startswith("llm:")) and str(state.get("llm_combine") or "") == "append":
            raw_turn = res["turn"]
            prior_base = str((raw_turn.get("request") or {}).get("text") or "").strip() if raw_turn else ""
            if not prior_base and (prompt or "").strip():
                prior_base = prepare_q_payload(
                    prompt,
                    wildcards=self.wildcards,
                    db=self.db,
                    config_manager=self.config_manager,
                    seed=seed,
                    external_text=external_text or "",
                )["rendered_text"]
            if raw_turn and prior_base and prior_base not in res["prompt"]:
                merged = merge_llm_result(prior_base, raw_turn["response_text"], "append")
                prefix = self._resolve_slot_text(state, "prefix_preset_id", "prefix_override")
                artist = self._resolve_slot_text(state, "artist_preset_id", "artist_override")
                final_pos = self._apply_active_rules(assemble_prompt(prefix=prefix, main=merged, suffix=artist), state)
                res["prompt"] = final_pos
        return res


_default_pipeline: Optional[PromptPipeline] = None


def get_pipeline() -> PromptPipeline:
    global _default_pipeline
    if _default_pipeline is None:
        _default_pipeline = PromptPipeline()
    return _default_pipeline
