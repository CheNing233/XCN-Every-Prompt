"""Session snapshot (S, F, O) serialization, conflict-safe restore, and .xcn-session.zip handoff packaging."""

from __future__ import annotations

import hashlib
import io
import json
import re
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .database import PromptDatabase, TEMP_SESSION_PREFIX, is_temp_project_id
from .pipeline import AttachmentStore, PromptPipeline

HANDOFF_FORMAT = "xcn-every-prompt-session"
HANDOFF_SCHEMA_VERSION = 1
MAX_ZIP_ENTRIES = 200
MAX_ZIP_UNCOMPRESSED_BYTES = 100 * 1024 * 1024  # 100 MB safety ceiling
ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
_TPL_SEQ_REF_RE = re.compile(r"\b(msg|turn)\s*\(\s*(\d+)\s*\)")


def _rewrite_template_seq_refs(
    text: str,
    msg_seq_map: Optional[Dict[int, int]] = None,
    turn_seq_map: Optional[Dict[int, int]] = None,
) -> str:
    if not text or (msg_seq_map is None and turn_seq_map is None):
        return text

    def _repl(match: re.Match) -> str:
        kind = match.group(1)
        old_seq = int(match.group(2))
        mapping = msg_seq_map if kind == "msg" else turn_seq_map
        if mapping is None:
            return match.group(0)
        if old_seq in mapping:
            return f"{kind}({mapping[old_seq]})"
        return f"{kind}(0)"

    return _TPL_SEQ_REF_RE.sub(_repl, text)


def _strip_v2_assembly_fields(items: Any) -> List[Dict[str, Any]]:
    if not isinstance(items, list):
        return []
    cleaned: List[Dict[str, Any]] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        c = dict(it)
        c.pop("msg_seq", None)
        c.pop("source_msg_seq", None)
        cleaned.append(c)
    return cleaned


def _now_ts() -> float:
    return round(time.time(), 3)


def _safe_filename_slug(text: str, fallback: str = "session") -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", (text or "").strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._")
    return cleaned[:48] or fallback


def _compute_legacy_snapshot_hash(
    *,
    title: str,
    join_mode: str,
    turns: List[Dict[str, Any]],
    assembly: List[Dict[str, Any]],
    output: Dict[str, Any],
) -> str:
    """Hash function matching pre-multi-output snapshots so identical local sessions do not spuriously fork."""
    canonical = {
        "title": title,
        "join_mode": join_mode,
        "turns": [
            {
                "seq": int(t.get("seq") or 0),
                "engine": str(t.get("engine") or ""),
                "model_used": str(t.get("model_used") or ""),
                "request": {
                    "text": str((t.get("request") or {}).get("text") or ""),
                    "raw_template": str((t.get("request") or {}).get("raw_template") or ""),
                    "rendered_text": str((t.get("request") or {}).get("rendered_text") or ""),
                    "skills": (t.get("request") or {}).get("skills") or [],
                },
                "response_text": str(t.get("response_text") or ""),
                "pinned_order": t.get("pinned_order"),
            }
            for t in turns
        ],
        "assembly": assembly,
        "output": {
            "prompt": str(output.get("prompt") or ""),
            "negative": str(output.get("negative") or ""),
            "raw_prompt": str(output.get("raw_prompt") or ""),
        },
    }
    raw = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _compute_snapshot_hash(
    *,
    title: str,
    join_mode: str,
    turns: List[Dict[str, Any]],
    assembly: List[Dict[str, Any]],
    outputs: Optional[List[Dict[str, Any]]] = None,
    output: Dict[str, Any],
) -> str:
    canonical = {
        "title": title,
        "join_mode": join_mode,
        "turns": [
            {
                "seq": int(t.get("seq") or 0),
                "engine": str(t.get("engine") or ""),
                "model_used": str(t.get("model_used") or ""),
                "request": {
                    "text": str((t.get("request") or {}).get("text") or ""),
                    "raw_template": str((t.get("request") or {}).get("raw_template") or ""),
                    "rendered_text": str((t.get("request") or {}).get("rendered_text") or ""),
                    "skills": (t.get("request") or {}).get("skills") or [],
                },
                "response_text": str(t.get("response_text") or ""),
                "response_attachments": [
                    str(a.get("filename") or "")
                    for a in ((t.get("response_meta") or {}).get("attachments") or [])
                    if isinstance(a, dict)
                ],
                "pinned_order": t.get("pinned_order"),
            }
            for t in turns
        ],
        "assembly": assembly,
        "outputs": outputs or [],
        "output": {
            "prompt": str(output.get("prompt") or ""),
            "negative": str(output.get("negative") or ""),
            "raw_prompt": str(output.get("raw_prompt") or ""),
        },
    }
    raw = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _compute_v2_snapshot_hash(
    *,
    title: str,
    alias: str,
    join_mode: str,
    replay_config: Dict[str, Any],
    messages: List[Dict[str, Any]],
    assembly: List[Dict[str, Any]],
    outputs: List[Dict[str, Any]],
    output: Dict[str, Any],
) -> str:
    canonical = {
        "title": title,
        "alias": alias,
        "join_mode": join_mode,
        "replay_config": replay_config,
        "messages": [
            {
                "seq": int(m.get("seq") or 0),
                "kind": str(m.get("kind") or "user"),
                "actor": m.get("actor") or {},
                "locked": bool(m.get("locked", True)),
                "reply_to_seq": m.get("reply_to_seq"),
                "input_binding": m.get("input_binding"),
                "raw_text": str(m.get("raw_text") or ""),
                "rendered_text": str(m.get("rendered_text") or ""),
                "text": str(m.get("text") or ""),
                "attachments": [str(a.get("filename") or "") for a in (m.get("attachments") or []) if isinstance(a, dict)],
                "muted_from_ctx": bool(m.get("muted_from_ctx", False)),
                "pinned_order": m.get("pinned_order"),
            }
            for m in messages
        ],
        "assembly": assembly,
        "outputs": outputs,
        "output": {
            "prompt": str(output.get("prompt") or ""),
            "negative": str(output.get("negative") or ""),
            "raw_prompt": str(output.get("raw_prompt") or ""),
        },
    }
    raw = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _serialize_assembly_portable(
    assembly_items: List[Dict[str, Any]],
    turns_by_id: Dict[int, Dict[str, Any]],
    msgs_by_id: Optional[Dict[int, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Convert local SQLite turn_id / message_id references into portable per-session seq references."""
    out: List[Dict[str, Any]] = []
    m_map = msgs_by_id or {}
    for item in assembly_items or []:
        if not isinstance(item, dict):
            continue
        itype = str(item.get("type") or "").strip().lower()
        if itype == "turn":
            try:
                tid = int(item.get("turn_id"))
            except (TypeError, ValueError):
                continue
            turn = turns_by_id.get(tid)
            if turn:
                seq = int(turn["seq"])
                entry: Dict[str, Any] = {"id": f"turn_seq_{seq}", "type": "turn", "turn_seq": seq}
                msg = m_map.get(tid)
                if msg:
                    entry["msg_seq"] = int(msg["seq"])
                out.append(entry)
            elif tid in m_map:
                mseq = int(m_map[tid]["seq"])
                out.append({"id": f"msg_seq_{mseq}", "type": "message", "msg_seq": mseq})
        elif itype == "message":
            try:
                mid = int(item.get("message_id"))
            except (TypeError, ValueError):
                continue
            msg = m_map.get(mid)
            if not msg:
                continue
            mseq = int(msg["seq"])
            out.append({"id": f"msg_seq_{mseq}", "type": "message", "msg_seq": mseq})
        elif itype == "latest":
            out.append({"id": "latest", "type": "latest"})
        elif itype == "external":
            out.append({
                "id": str(item.get("id") or "ext"),
                "type": "external",
                "label": str(item.get("label") or "连线文本"),
            })
        elif itype == "text":
            txt_entry: Dict[str, Any] = {
                "id": str(item.get("id") or "txt"),
                "type": "text",
                "label": str(item.get("label") or "固定文本"),
                "content": str(item.get("content") or ""),
            }
            if item.get("source_seq") is not None:
                try:
                    txt_entry["source_seq"] = int(item["source_seq"])
                except (TypeError, ValueError):
                    pass
            elif item.get("source_turn_id") is not None:
                try:
                    st = turns_by_id.get(int(item["source_turn_id"]))
                    if st:
                        txt_entry["source_seq"] = int(st["seq"])
                except (TypeError, ValueError):
                    pass
            if item.get("source_message_id") is not None:
                try:
                    sm = m_map.get(int(item["source_message_id"]))
                    if sm:
                        txt_entry["source_msg_seq"] = int(sm["seq"])
                except (TypeError, ValueError):
                    pass
            elif item.get("source_turn_id") is not None:
                try:
                    sm = m_map.get(int(item["source_turn_id"]))
                    if sm:
                        txt_entry["source_msg_seq"] = int(sm["seq"])
                except (TypeError, ValueError):
                    pass
            if item.get("source_role") in ("request", "response"):
                txt_entry["source_role"] = item["source_role"]
            out.append(txt_entry)
        elif itype == "separator":
            sep_kind = str(item.get("sep_kind") or "newline").strip().lower()
            out.append({
                "id": str(item.get("id") or "sep"),
                "type": "separator",
                "sep_kind": "comma" if sep_kind == "comma" else "newline",
            })
    return out


def _serialize_outputs_portable(
    outputs: List[Dict[str, Any]],
    turns_by_id: Dict[int, Dict[str, Any]],
    msgs_by_id: Optional[Dict[int, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    portable: List[Dict[str, Any]] = []
    for o in outputs or []:
        if not isinstance(o, dict):
            continue
        kind = str(o.get("kind") or "string").strip().lower()
        if kind == "image":
            entry: Dict[str, Any] = {
                "id": str(o.get("id") or "out_img"),
                "name": str(o.get("name") or "image"),
                "kind": "image",
                "source": str(o.get("source") or "unbound"),
                "filename": Path(str(o.get("filename") or "")).name if o.get("filename") else "",
                "image_name": str(o.get("image_name") or "")[:64],
            }
            if o.get("turn_seq") is not None:
                entry["turn_seq"] = int(o["turn_seq"])
            if o.get("turn_role"):
                entry["turn_role"] = str(o["turn_role"])
            portable.append(entry)
        else:
            portable.append({
                "id": str(o.get("id") or "out_prompt"),
                "name": str(o.get("name") or "prompt"),
                "kind": "string",
                "items": _serialize_assembly_portable(o.get("items") or [], turns_by_id, msgs_by_id),
            })
    return portable


def _sanitize_attachment_list(raw_atts: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw_atts, list):
        return []
    clean: List[Dict[str, Any]] = []
    for att in raw_atts:
        if not isinstance(att, dict):
            continue
        fname = Path(str(att.get("filename") or "")).name
        if not fname:
            continue
        entry: Dict[str, Any] = {
            "filename": fname,
            "name": str(att.get("name") or fname)[:64],
        }
        for opt_k in ("size_kb", "width", "height", "media_type", "mime", "comfy_type", "source_role"):
            if att.get(opt_k) is not None:
                entry[opt_k] = att[opt_k]
        if att.get("comfy_filename"):
            entry["comfy_filename"] = Path(str(att["comfy_filename"])).name
        if isinstance(att.get("subfolder"), str):
            sf = att["subfolder"].replace("\\", "/").strip("/")
            if sf and ".." not in sf.split("/") and not sf.startswith("/") and ":" not in sf:
                entry["subfolder"] = sf
        if isinstance(att.get("url"), str) and att["url"].startswith("/"):
            entry["url"] = att["url"]
        clean.append(entry)
    return clean


def _serialize_input_binding_portable(
    ib: Optional[Dict[str, Any]],
    msgs_by_id: Dict[int, Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not isinstance(ib, dict):
        return None
    out: Dict[str, Any] = {}
    tf = ib.get("text_from")
    if isinstance(tf, dict):
        tf_copy: Optional[Dict[str, Any]] = dict(tf)
        if tf_copy.get("type") == "message" and tf_copy.get("message_id") is not None:
            m = msgs_by_id.get(int(tf_copy["message_id"]))
            if m:
                tf_copy["seq"] = int(m["seq"])
                tf_copy.pop("message_id", None)
            else:
                tf_copy = {"type": "deleted"}
        else:
            tf_copy.pop("message_id", None)
        if tf_copy is not None:
            out["text_from"] = tf_copy
    if isinstance(ib.get("images_from"), list):
        imgs_out: List[Dict[str, Any]] = []
        for imf in ib["images_from"]:
            if not isinstance(imf, dict):
                continue
            im_copy = dict(imf)
            if im_copy.get("type") == "message" and im_copy.get("message_id") is not None:
                m = msgs_by_id.get(int(im_copy["message_id"]))
                if m:
                    im_copy["seq"] = int(m["seq"])
                else:
                    im_copy["seq"] = 0
            im_copy.pop("message_id", None)
            if im_copy.get("filename"):
                im_copy["filename"] = Path(str(im_copy["filename"])).name
            imgs_out.append(im_copy)
        out["images_from"] = imgs_out
    if ib.get("image_cardinality"):
        out["image_cardinality"] = str(ib["image_cardinality"])
    return out or None


def _sanitize_message_for_snapshot(
    msg: Dict[str, Any],
    msgs_by_id: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    meta = msg.get("meta") if isinstance(msg.get("meta"), dict) else {}
    safe_meta_keys = (
        "engine",
        "model_used",
        "elapsed_ms",
        "used_vision",
        "vram_released",
        "edited",
        "notice",
        "replayable",
        "skills",
        "skill_instruction",
        "use_context",
        "context_seqs",
        "context_explicit_empty",
        "text_from_deleted",
        "seed",
        "params_summary",
        "status",
        "fanout_error",
        "error_code",
        "error_message",
        "fallback_used",
        "retry_count",
        "fallback_policy",
        "max_retries",
        "task",
        "modality",
        "rendered_from_template",
        "speak_only",
    )
    clean_meta = {k: meta[k] for k in safe_meta_keys if k in meta}
    if isinstance(meta.get("context_message_ids"), list):
        ctx_mseqs: List[int] = []
        had_explicit_ctx = len(meta["context_message_ids"]) > 0
        for raw_cid in meta["context_message_ids"]:
            try:
                cm = msgs_by_id.get(int(raw_cid))
                if cm:
                    ctx_mseqs.append(int(cm["seq"]))
            except (TypeError, ValueError):
                pass
        clean_meta["context_message_seqs"] = ctx_mseqs
        if had_explicit_ctx and not ctx_mseqs:
            clean_meta["context_explicit_empty"] = True
            clean_meta["use_context"] = False
    if isinstance(meta.get("last_good_cache"), dict):
        lgc = meta["last_good_cache"]
        clean_meta["last_good_cache"] = {
            "text": str(lgc.get("text") or ""),
            "attachments": _sanitize_attachment_list(lgc.get("attachments")),
        }
    reply_seq = None
    if msg.get("reply_to") is not None:
        parent = msgs_by_id.get(int(msg["reply_to"]))
        if parent:
            reply_seq = int(parent["seq"])
    portable_ib = _serialize_input_binding_portable(msg.get("input_binding"), msgs_by_id)
    if isinstance(portable_ib, dict) and isinstance(portable_ib.get("text_from"), dict):
        if str(portable_ib["text_from"].get("type") or "").lower() == "deleted":
            portable_ib.pop("text_from", None)
            clean_meta["text_from_deleted"] = True
            if not portable_ib:
                portable_ib = None
    return {
        "seq": int(msg.get("seq") or 0),
        "kind": str(msg.get("kind") or "user"),
        "actor": dict(msg.get("actor") or {}),
        "locked": bool(msg.get("locked", True)),
        "reply_to_seq": reply_seq,
        "input_binding": portable_ib,
        "raw_text": str(msg.get("raw_text") or ""),
        "rendered_text": str(msg.get("rendered_text") or ""),
        "text": str(msg.get("text") or ""),
        "attachments": _sanitize_attachment_list(msg.get("attachments")),
        "muted_from_ctx": bool(msg.get("muted_from_ctx", False)),
        "starred": bool(msg.get("starred", False)),
        "pinned_order": msg.get("pinned_order"),
        "meta": clean_meta,
        "created_at": float(msg.get("created_at") or _now_ts()),
    }


def _sanitize_turn_for_snapshot(turn: Dict[str, Any]) -> Dict[str, Any]:
    req = turn.get("request") if isinstance(turn.get("request"), dict) else {}
    clean_atts = _sanitize_attachment_list(req.get("attachments"))

    clean_req: Dict[str, Any] = {
        "modality": str(req.get("modality") or "text"),
        "text": str(req.get("text") or ""),
        "raw_template": str(req.get("raw_template") or req.get("raw_text") or req.get("text") or ""),
        "rendered_text": str(req.get("rendered_text") or req.get("text") or ""),
        "rendered_from_template": bool(req.get("rendered_from_template", False)),
        "params_summary": str(req.get("params_summary") or ""),
        "skills": req.get("skills") if isinstance(req.get("skills"), list) else [],
        "skill_instruction": str(req.get("skill_instruction") or ""),
        "seed": int(req.get("seed") or 0),
        "use_context": bool(req.get("use_context", False)),
        "context_seqs": req.get("context_seqs") if isinstance(req.get("context_seqs"), list) else [],
        "attachments": clean_atts,
    }
    meta = turn.get("response_meta") if isinstance(turn.get("response_meta"), dict) else {}
    clean_resp_atts = _sanitize_attachment_list(meta.get("attachments"))
    clean_meta = {
        k: meta[k]
        for k in ("used_vision", "elapsed_ms", "vram_released", "edited", "notice")
        if k in meta
    }
    if clean_resp_atts:
        clean_meta["attachments"] = clean_resp_atts
    return {
        "seq": int(turn.get("seq") or 0),
        "engine": str(turn.get("engine") or "template"),
        "model_used": str(turn.get("model_used") or ""),
        "request": clean_req,
        "response_text": str(turn.get("response_text") or ""),
        "response_meta": clean_meta,
        "pinned_order": turn.get("pinned_order"),
        "starred": bool(turn.get("starred", False)),
        "muted_from_ctx": bool(turn.get("muted_from_ctx", False)),
        "created_at": float(turn.get("created_at") or _now_ts()),
    }


def build_session_snapshot(
    pipeline: PromptPipeline,
    session_id: str,
    *,
    composer_state: Any = None,
    draft_prompt: str = "",
    seed: int = 0,
    external_text: str = "",
    max_turns: Optional[int] = None,
) -> Dict[str, Any]:
    """Build portable (S, F, O) snapshot with both QAAAAAA `messages` and backwards-compatible `turns`."""
    db = pipeline.db
    session = db.ensure_session(session_id)
    all_messages = db.list_messages(session_id)
    all_turns = db.project_turns_from_messages(all_messages)
    if max_turns is not None and max_turns > 0 and len(all_turns) > max_turns:
        kept_turns = all_turns[-max_turns:]
        kept_turn_ids = {int(t["id"]) for t in kept_turns}
        # Keep messages belonging to kept_turns (plus their reply_to parents)
        kept_msg_ids = set(kept_turn_ids)
        msgs_map = {int(m["id"]): m for m in all_messages}
        for mid in list(kept_msg_ids):
            m = msgs_map.get(mid)
            if m and m.get("reply_to") is not None:
                kept_msg_ids.add(int(m["reply_to"]))
        kept_messages = [m for m in all_messages if int(m["id"]) in kept_msg_ids]
    else:
        kept_turns = all_turns
        kept_messages = all_messages

    turns_by_id = {int(t["id"]): t for t in kept_turns}
    msgs_by_id = {int(m["id"]): m for m in kept_messages}

    effective_outputs = db.get_effective_outputs(session_id, turns=all_turns, messages=all_messages)
    portable_outputs = _serialize_outputs_portable(effective_outputs, turns_by_id, msgs_by_id)
    effective_asm = db.get_effective_assembly_items(session_id, turns=all_turns, messages=all_messages)
    portable_asm = _serialize_assembly_portable(effective_asm, turns_by_id, msgs_by_id)
    assembled = pipeline.assemble_session_output(
        session_id,
        composer_state=composer_state,
        draft_prompt=draft_prompt,
        seed=seed,
        external_text=external_text,
    )

    serialized_turns = [_sanitize_turn_for_snapshot(t) for t in kept_turns]
    serialized_messages = [_sanitize_message_for_snapshot(m, msgs_by_id) for m in kept_messages]

    output_o = {
        "prompt": str(assembled.get("prompt") or ""),
        "negative": str(assembled.get("negative") or ""),
        "raw_prompt": str(assembled.get("raw_prompt") or ""),
        "label": str(assembled.get("label") or ""),
        "outputs": [
            {
                "id": o.get("id"),
                "name": o.get("name"),
                "kind": o.get("kind"),
                **(
                    {"value": str(o.get("value") or "")}
                    if o.get("kind") == "string"
                    else {"source": o.get("source"), "filename": o.get("filename") or ""}
                ),
            }
            for o in (assembled.get("outputs") or [])
            if isinstance(o, dict)
        ],
    }
    snap_hash = _compute_v2_snapshot_hash(
        title=session["title"],
        alias=session.get("alias") or "",
        join_mode=session["join_mode"],
        replay_config=session.get("replay_config") or {},
        messages=serialized_messages,
        assembly=portable_asm,
        outputs=portable_outputs,
        output=output_o,
    )
    return {
        "schema_version": HANDOFF_SCHEMA_VERSION,
        "snapshot_hash": snap_hash,
        "captured_at": _now_ts(),
        "truncated": bool(max_turns is not None and len(all_turns) > len(kept_turns)),
        "total_turns": len(all_turns),
        "total_messages": len(all_messages),
        "session": {
            "id": session["id"],
            "title": session["title"],
            "alias": session.get("alias") or "",
            "join_mode": session["join_mode"],
            "append_latest": bool(session.get("append_latest", False)),
            "replay_config": dict(session.get("replay_config") or {}),
        },
        "messages": serialized_messages,
        "turns": serialized_turns,
        "assembly": portable_asm,
        "outputs": portable_outputs,
        "output": output_o,
    }


def _remap_portable_assembly(
    portable_items: List[Dict[str, Any]],
    turn_seq_to_new_id: Dict[int, int],
    turn_seq_to_new_seq: Optional[Dict[int, int]] = None,
    msg_seq_to_new_id: Optional[Dict[int, int]] = None,
    msg_seq_to_new_seq: Optional[Dict[int, int]] = None,
) -> List[Dict[str, Any]]:
    remapped: List[Dict[str, Any]] = []
    tseq_map = turn_seq_to_new_seq or {}
    mid_map = msg_seq_to_new_id or {}
    mseq_map = msg_seq_to_new_seq or {}

    for item in portable_items or []:
        if not isinstance(item, dict):
            continue
        itype = str(item.get("type") or "").strip().lower()
        if itype == "turn":
            new_tid = None
            if item.get("turn_seq") is not None:
                try:
                    new_tid = turn_seq_to_new_id.get(int(item["turn_seq"]))
                except (TypeError, ValueError):
                    pass
            if new_tid is None and item.get("msg_seq") is not None:
                try:
                    new_tid = mid_map.get(int(item["msg_seq"]))
                except (TypeError, ValueError):
                    pass
            if new_tid is not None:
                remapped.append({"id": f"turn_{new_tid}", "type": "turn", "turn_id": new_tid})
        elif itype == "message":
            new_mid = None
            if item.get("msg_seq") is not None:
                try:
                    new_mid = mid_map.get(int(item["msg_seq"]))
                except (TypeError, ValueError):
                    pass
            if new_mid is not None:
                remapped.append({"id": f"msg_{new_mid}", "type": "message", "message_id": new_mid})
        elif itype == "text":
            copied = dict(item)
            if copied.get("source_seq") is not None:
                try:
                    sseq = int(copied["source_seq"])
                    if sseq in turn_seq_to_new_id:
                        copied["source_turn_id"] = turn_seq_to_new_id[sseq]
                    elif sseq in mid_map:
                        copied["source_turn_id"] = mid_map[sseq]
                    if sseq in tseq_map:
                        copied["source_seq"] = tseq_map[sseq]
                    elif sseq in mseq_map:
                        copied["source_seq"] = mseq_map[sseq]
                except (TypeError, ValueError):
                    pass
            if copied.get("source_msg_seq") is not None:
                try:
                    smseq = int(copied["source_msg_seq"])
                    if smseq in mid_map:
                        copied["source_message_id"] = mid_map[smseq]
                        copied.setdefault("source_turn_id", mid_map[smseq])
                    if smseq in mseq_map:
                        copied["source_msg_seq"] = mseq_map[smseq]
                except (TypeError, ValueError):
                    pass
            if copied.get("source_turn_id") is None and copied.get("source_message_id") is None and copied.get("content"):
                copied["content"] = _rewrite_template_seq_refs(
                    str(copied["content"]),
                    mseq_map,
                    tseq_map,
                )
            remapped.append(copied)
        elif itype in ("latest", "external", "separator"):
            remapped.append(dict(item))
    return remapped


def _remap_input_binding(
    ib: Optional[Dict[str, Any]],
    msg_seq_to_new_id: Dict[int, int],
    msg_seq_to_new_seq: Dict[int, int],
    remap_att_fn: Any,
    msg_orig_id_to_new_id: Optional[Dict[int, int]] = None,
    msg_orig_id_to_new_seq: Optional[Dict[int, int]] = None,
) -> Optional[Dict[str, Any]]:
    if not isinstance(ib, dict):
        return None
    orig_id_map = msg_orig_id_to_new_id or {}
    orig_seq_map = msg_orig_id_to_new_seq or {}
    out: Dict[str, Any] = {}
    tf = ib.get("text_from")
    if isinstance(tf, dict):
        tf_copy: Optional[Dict[str, Any]] = dict(tf)
        if tf_copy.get("type") == "deleted":
            tf_copy = None
        elif tf_copy.get("type") == "message":
            mapped = False
            if tf_copy.get("seq") is not None:
                try:
                    old_seq = int(tf_copy["seq"])
                    if old_seq in msg_seq_to_new_id:
                        tf_copy["message_id"] = msg_seq_to_new_id[old_seq]
                        tf_copy["seq"] = msg_seq_to_new_seq.get(old_seq, old_seq)
                        mapped = True
                except (TypeError, ValueError):
                    pass
            if not mapped and tf_copy.get("message_id") is not None:
                try:
                    old_mid = int(tf_copy["message_id"])
                    if old_mid in orig_id_map:
                        tf_copy["message_id"] = orig_id_map[old_mid]
                        if old_mid in orig_seq_map:
                            tf_copy["seq"] = orig_seq_map[old_mid]
                        mapped = True
                except (TypeError, ValueError):
                    pass
            if not mapped:
                tf_copy = None
        if tf_copy is not None:
            out["text_from"] = tf_copy
    if isinstance(ib.get("images_from"), list):
        imgs_out: List[Dict[str, Any]] = []
        for imf in ib["images_from"]:
            if not isinstance(imf, dict):
                continue
            im_copy = dict(imf)
            if im_copy.get("type") == "message":
                mapped_im = False
                if im_copy.get("seq") is not None:
                    try:
                        old_seq = int(im_copy["seq"])
                        if old_seq in msg_seq_to_new_id:
                            im_copy["message_id"] = msg_seq_to_new_id[old_seq]
                            im_copy["seq"] = msg_seq_to_new_seq.get(old_seq, old_seq)
                            mapped_im = True
                    except (TypeError, ValueError):
                        pass
                if not mapped_im and im_copy.get("message_id") is not None:
                    try:
                        old_mid = int(im_copy["message_id"])
                        if old_mid in orig_id_map:
                            im_copy["message_id"] = orig_id_map[old_mid]
                            if old_mid in orig_seq_map:
                                im_copy["seq"] = orig_seq_map[old_mid]
                            mapped_im = True
                    except (TypeError, ValueError):
                        pass
                if not mapped_im:
                    im_copy.pop("message_id", None)
                    im_copy["seq"] = 0
                if im_copy.get("filename"):
                    remapped_list = remap_att_fn([{"filename": im_copy["filename"]}])
                    if remapped_list:
                        im_copy["filename"] = remapped_list[0]["filename"]
            elif im_copy.get("type") == "attachment" and im_copy.get("filename"):
                remapped_list = remap_att_fn([{"filename": im_copy["filename"]}])
                if remapped_list:
                    im_copy["filename"] = remapped_list[0]["filename"]
            imgs_out.append(im_copy)
        out["images_from"] = imgs_out
    if ib.get("image_cardinality"):
        out["image_cardinality"] = str(ib["image_cardinality"])
    return out or None


def _populate_session_from_snapshot(
    db: PromptDatabase,
    *,
    target_session_id: str,
    title: str,
    alias: str = "",
    join_mode: str,
    append_latest: bool,
    replay_config: Optional[Dict[str, Any]] = None,
    messages_data: Optional[List[Dict[str, Any]]] = None,
    turns_data: List[Dict[str, Any]],
    portable_assembly: List[Dict[str, Any]],
    portable_outputs: Optional[List[Dict[str, Any]]] = None,
    attachment_remap: Optional[Dict[str, Dict[str, Any]]] = None,
    is_new_session: bool = False,
    project_id: str = "",
) -> Tuple[Dict[str, Any], int]:
    """Create or populate `target_session_id` from QAAAAAA `messages` (or fallback `turns`) and remap ports."""
    db.ensure_session(target_session_id, title=title, project_id=project_id)
    remap = attachment_remap or {}
    missing_filenames: set = set()

    def _remap_att_list(raw_atts: Any) -> List[Dict[str, Any]]:
        if not isinstance(raw_atts, list):
            return []
        res_atts: List[Dict[str, Any]] = []
        for att in raw_atts:
            if not isinstance(att, dict):
                continue
            old_fname = Path(str(att.get("filename") or "")).name
            if old_fname in remap:
                res_atts.append(dict(remap[old_fname]))
            elif old_fname:
                missing_filenames.add(old_fname)
                res_atts.append({
                    "filename": old_fname,
                    "name": str(att.get("name") or old_fname)[:64],
                    "url": "",
                    "missing": True,
                })
        return res_atts

    try:
        msg_seq_to_new_id: Dict[int, int] = {}
        msg_seq_to_new_seq: Dict[int, int] = {}
        msg_orig_id_to_new_id: Dict[int, int] = {}
        msg_orig_id_to_new_seq: Dict[int, int] = {}
        turn_seq_to_new_id: Dict[int, int] = {}
        turn_seq_to_new_seq: Dict[int, int] = {}

        if isinstance(messages_data, list) and len(messages_data) > 0:
            sorted_msgs = sorted(
                [m for m in messages_data if isinstance(m, dict)],
                key=lambda x: int(x.get("seq") or 0),
            )
            for idx, m in enumerate(sorted_msgs, start=1):
                orig_seq = int(m.get("seq") or idx)
                atts = _remap_att_list(m.get("attachments"))
                meta = dict(m.get("meta") or {}) if isinstance(m.get("meta"), dict) else {}
                if isinstance(meta.get("last_good_cache"), dict) and isinstance(meta["last_good_cache"].get("attachments"), list):
                    meta["last_good_cache"] = {
                        **meta["last_good_cache"],
                        "attachments": _remap_att_list(meta["last_good_cache"]["attachments"]),
                    }
                if isinstance(meta.get("context_message_seqs"), list):
                    raw_cseqs = meta.pop("context_message_seqs")
                    remapped_cids: List[int] = []
                    for cseq in raw_cseqs:
                        try:
                            nid = msg_seq_to_new_id.get(int(cseq))
                            if nid is not None:
                                remapped_cids.append(nid)
                        except (TypeError, ValueError):
                            pass
                    meta["context_message_ids"] = remapped_cids
                    if len(raw_cseqs) > 0 and not remapped_cids:
                        meta["context_explicit_empty"] = True
                        meta["use_context"] = False
                elif isinstance(meta.get("context_message_ids"), list):
                    raw_cids_list = list(meta["context_message_ids"])
                    remapped_cids = []
                    for raw_cid in raw_cids_list:
                        try:
                            nid = msg_orig_id_to_new_id.get(int(raw_cid))
                            if nid is not None:
                                remapped_cids.append(nid)
                        except (TypeError, ValueError):
                            pass
                    meta["context_message_ids"] = remapped_cids
                    if len(raw_cids_list) > 0 and not remapped_cids:
                        meta["context_explicit_empty"] = True
                        meta["use_context"] = False
                if meta.get("context_explicit_empty"):
                    meta["use_context"] = False
                reply_to_id = None
                if m.get("reply_to_seq") is not None:
                    try:
                        reply_to_id = msg_seq_to_new_id.get(int(m["reply_to_seq"]))
                    except (TypeError, ValueError):
                        reply_to_id = None
                raw_ib = m.get("input_binding")
                ib = _remap_input_binding(
                    raw_ib,
                    msg_seq_to_new_id,
                    msg_seq_to_new_seq,
                    _remap_att_list,
                    msg_orig_id_to_new_id,
                    msg_orig_id_to_new_seq,
                )
                if isinstance(raw_ib, dict) and isinstance(raw_ib.get("text_from"), dict):
                    if not isinstance(ib, dict) or "text_from" not in ib:
                        meta["text_from_deleted"] = True
                created = db.add_message(
                    session_id=target_session_id,
                    kind=str(m.get("kind") or "user"),
                    actor=dict(m.get("actor") or db._default_user_actor()),
                    raw_text=str(m.get("raw_text") or ""),
                    rendered_text=str(m.get("rendered_text") or ""),
                    text=str(m.get("text") or ""),
                    attachments=atts,
                    locked=bool(m.get("locked", True)),
                    reply_to=reply_to_id,
                    input_binding=ib,
                    muted_from_ctx=bool(m.get("muted_from_ctx", False)),
                    starred=bool(m.get("starred", False)),
                    pinned_order=m.get("pinned_order"),
                    meta=meta,
                    pin_immediately=False,
                )
                msg_seq_to_new_id[orig_seq] = int(created["id"])
                msg_seq_to_new_seq[orig_seq] = int(created["seq"])
                if m.get("id") is not None:
                    try:
                        msg_orig_id_to_new_id[int(m["id"])] = int(created["id"])
                        msg_orig_id_to_new_seq[int(m["id"])] = int(created["seq"])
                    except (TypeError, ValueError):
                        pass

            projected = db.list_turns(target_session_id)
            sorted_turns = sorted(
                [t for t in (turns_data or []) if isinstance(t, dict)],
                key=lambda x: int(x.get("seq") or 0),
            )
            for orig_t, proj_t in zip(sorted_turns, projected):
                orig_tseq = int(orig_t.get("seq") or proj_t["seq"])
                turn_seq_to_new_id[orig_tseq] = int(proj_t["id"])
                turn_seq_to_new_seq[orig_tseq] = int(proj_t["seq"])
        else:
            sorted_turns = sorted(
                [t for t in (turns_data or []) if isinstance(t, dict)],
                key=lambda x: int(x.get("seq") or 0),
            )
            for idx, t in enumerate(sorted_turns, start=1):
                orig_seq = int(t.get("seq") or idx)
                req = dict(t.get("request") or {}) if isinstance(t.get("request"), dict) else {}
                req["attachments"] = _remap_att_list(req.get("attachments"))

                resp_meta = dict(t.get("response_meta") or {}) if isinstance(t.get("response_meta"), dict) else {}
                if isinstance(resp_meta.get("attachments"), list):
                    resp_meta["attachments"] = _remap_att_list(resp_meta.get("attachments"))

                created = db.add_turn(
                    session_id=target_session_id,
                    engine=str(t.get("engine") or "template"),
                    model_used=str(t.get("model_used") or ""),
                    request_data=req,
                    response_text=str(t.get("response_text") or ""),
                    response_meta=resp_meta,
                    pin_immediately=False,
                )
                new_tid = int(created["id"])
                turn_seq_to_new_id[orig_seq] = new_tid
                turn_seq_to_new_seq[orig_seq] = int(created["seq"])
                msg_seq_to_new_id[orig_seq] = new_tid
                msg_seq_to_new_seq[orig_seq] = int(created["seq"])

                if t.get("starred") or t.get("muted_from_ctx"):
                    db.update_turn(
                        new_tid,
                        {
                            "starred": bool(t.get("starred", False)),
                            "muted_from_ctx": bool(t.get("muted_from_ctx", False)),
                        },
                    )

        # Rewrite {{ msg(N) }} / {{ turn(N) }} references (and clear dangling refs) inside restored message texts
        for new_mid in set(msg_seq_to_new_id.values()):
            restored_msg = db.get_message(new_mid)
            if not restored_msg:
                continue
            patch: Dict[str, Any] = {}
            for fld in ("raw_text", "rendered_text", "text"):
                old_val = str(restored_msg.get(fld) or "")
                new_val = _rewrite_template_seq_refs(old_val, msg_seq_to_new_seq, turn_seq_to_new_seq)
                if new_val != old_val:
                    patch[fld] = new_val
            if patch:
                db.update_message(new_mid, patch, mark_edited=False)

        remapped_asm = _remap_portable_assembly(
            portable_assembly or [],
            turn_seq_to_new_id,
            turn_seq_to_new_seq,
            msg_seq_to_new_id,
            msg_seq_to_new_seq,
        )
        if not remapped_asm:
            pinned_turns = sorted(
                [
                    (int(t["pinned_order"]), turn_seq_to_new_id[int(t.get("seq") or idx)])
                    for idx, t in enumerate(turns_data or [], start=1)
                    if isinstance(t, dict)
                    and t.get("pinned_order") is not None
                    and int(t.get("seq") or idx) in turn_seq_to_new_id
                ],
                key=lambda pair: pair[0],
            )
            for _order, new_tid in pinned_turns:
                remapped_asm.append({"id": f"turn_{new_tid}", "type": "turn", "turn_id": new_tid})
            if remapped_asm and append_latest:
                remapped_asm.append({"id": "latest", "type": "latest"})

        update_payload: Dict[str, Any] = {
            "title": title,
            "join_mode": join_mode if join_mode in ("newline", "comma") else "newline",
            "append_latest": bool(append_latest),
        }
        if isinstance(replay_config, dict) and replay_config:
            update_payload["replay_config"] = replay_config
        if alias and not db.resolve_session_id(alias):
            update_payload["alias"] = alias

        if isinstance(portable_outputs, list) and len(portable_outputs) > 0:
            remapped_outputs: List[Dict[str, Any]] = []
            for o in portable_outputs:
                if not isinstance(o, dict):
                    continue
                kind = str(o.get("kind") or "string").strip().lower()
                if kind == "image":
                    src = str(o.get("source") or "unbound").strip().lower()
                    old_fn = Path(str(o.get("filename") or "")).name if o.get("filename") else ""
                    new_fn = old_fn
                    new_img_name = str(o.get("image_name") or old_fn)[:64]
                    if src == "attachment" and old_fn:
                        if old_fn in remap:
                            new_fn = str(remap[old_fn]["filename"])
                            new_img_name = str(remap[old_fn].get("name") or new_img_name)[:64]
                        else:
                            missing_filenames.add(old_fn)
                    remapped_turn_seq = o.get("turn_seq")
                    if remapped_turn_seq is not None:
                        try:
                            old_tseq = int(remapped_turn_seq)
                            if old_tseq in turn_seq_to_new_seq:
                                remapped_turn_seq = turn_seq_to_new_seq[old_tseq]
                            elif old_tseq in msg_seq_to_new_seq:
                                remapped_turn_seq = msg_seq_to_new_seq[old_tseq]
                            else:
                                remapped_turn_seq = old_tseq
                        except (TypeError, ValueError):
                            pass
                    remapped_outputs.append({
                        "id": str(o.get("id") or ""),
                        "name": str(o.get("name") or "image"),
                        "kind": "image",
                        "source": src,
                        "filename": new_fn if src == "attachment" else "",
                        "image_name": new_img_name if src == "attachment" else "",
                        **({"turn_seq": remapped_turn_seq} if remapped_turn_seq is not None else {}),
                        **({"turn_role": o["turn_role"]} if o.get("turn_role") else {}),
                    })
                else:
                    remapped_outputs.append({
                        "id": str(o.get("id") or ""),
                        "name": str(o.get("name") or "prompt"),
                        "kind": "string",
                        "items": _remap_portable_assembly(
                            o.get("items") or [],
                            turn_seq_to_new_id,
                            turn_seq_to_new_seq,
                            msg_seq_to_new_id,
                            msg_seq_to_new_seq,
                        ),
                    })
            update_payload["outputs"] = remapped_outputs
        else:
            update_payload["assembly_items"] = remapped_asm

        sess = db.update_session(target_session_id, update_payload)
        return sess, len(missing_filenames)
    except Exception:
        if is_new_session and target_session_id != "default":
            try:
                db.delete_session(target_session_id)
            except Exception:
                pass
        raise


def restore_session_snapshot(
    pipeline: PromptPipeline,
    snapshot: Dict[str, Any],
    *,
    force_new_session: bool = False,
    attachment_remap: Optional[Dict[str, Dict[str, Any]]] = None,
    target_project_id: str = "",
) -> Dict[str, Any]:
    """Restore a portable (S, F, O) snapshot into local SQLite or an in-memory temporary project safely."""
    if not isinstance(snapshot, dict):
        raise ValueError("无效的会话快照格式。")

    sess_meta = snapshot.get("session") if isinstance(snapshot.get("session"), dict) else {}
    messages_data = snapshot.get("messages") if isinstance(snapshot.get("messages"), list) else None
    turns_data = snapshot.get("turns") if isinstance(snapshot.get("turns"), list) else []
    portable_asm = snapshot.get("assembly") if isinstance(snapshot.get("assembly"), list) else []
    portable_outputs = snapshot.get("outputs") if isinstance(snapshot.get("outputs"), list) else None
    output_o = snapshot.get("output") if isinstance(snapshot.get("output"), dict) else {}

    source_sid = str(sess_meta.get("id") or "").strip()
    orig_title = str(sess_meta.get("title") or "导入的会话").strip() or "导入的会话"
    orig_alias = str(sess_meta.get("alias") or "").strip()
    join_mode = str(sess_meta.get("join_mode") or "newline")
    append_latest = bool(sess_meta.get("append_latest", False))
    replay_config = sess_meta.get("replay_config") if isinstance(sess_meta.get("replay_config"), dict) else {}
    clean_target_pid = str(target_project_id or "").strip()
    is_temp_target = is_temp_project_id(clean_target_pid)

    db = pipeline.db
    missing_attachments = 0

    if is_temp_target:
        # Isolated restoration into an in-memory temporary project (never touches persistent SQLite sessions)
        target_sid = f"{TEMP_SESSION_PREFIX}{uuid.uuid4().hex[:10]}"
        sess, missing_attachments = _populate_session_from_snapshot(
            db,
            target_session_id=target_sid,
            title=orig_title,
            alias="",
            join_mode=join_mode,
            append_latest=append_latest,
            replay_config=replay_config,
            messages_data=messages_data,
            turns_data=turns_data,
            portable_assembly=portable_asm,
            portable_outputs=portable_outputs,
            attachment_remap=attachment_remap,
            is_new_session=True,
            project_id=clean_target_pid,
        )
        return {
            "action": "restored_temp",
            "session_id": target_sid,
            "project_id": clean_target_pid,
            "session": sess,
            "messages": db.list_messages(target_sid),
            "turns": db.list_turns(target_sid),
            "images": db.list_session_images(target_sid),
            "assembled": pipeline.assemble_session_output(target_sid),
            "snapshot": build_session_snapshot(pipeline, target_sid, max_turns=None),
            "missing_attachments": missing_attachments,
        }

    incoming_hash = str(snapshot.get("snapshot_hash") or "").strip()
    if not incoming_hash:
        if messages_data is not None:
            incoming_hash = _compute_v2_snapshot_hash(
                title=orig_title,
                alias=orig_alias,
                join_mode=join_mode,
                replay_config=replay_config,
                messages=messages_data,
                assembly=portable_asm,
                outputs=portable_outputs or [],
                output=output_o,
            )
        else:
            incoming_hash = _compute_snapshot_hash(
                title=orig_title,
                join_mode=join_mode,
                turns=turns_data,
                assembly=portable_asm,
                outputs=portable_outputs,
                output=output_o,
            )

    existing = db.get_session(source_sid) if (source_sid and not force_new_session) else None

    if existing is not None:
        existing_msgs = db.list_messages(source_sid)
        existing_turns = db.project_turns_from_messages(existing_msgs)
        existing_asm = db.get_effective_assembly_items(source_sid, turns=existing_turns, messages=existing_msgs)
        existing_has_custom_outputs = bool(existing.get("has_explicit_outputs") and len(existing.get("outputs") or []) > 1)
        has_incoming_data = bool(
            (messages_data and len(messages_data) > 0)
            or turns_data
            or portable_asm
            or (portable_outputs and len(portable_outputs) > 0)
        )
        if (
            len(existing_msgs) == 0
            and len(existing_asm) == 0
            and not existing_has_custom_outputs
            and has_incoming_data
        ):
            sess, missing_attachments = _populate_session_from_snapshot(
                db,
                target_session_id=source_sid,
                title=orig_title,
                alias=orig_alias,
                join_mode=join_mode,
                append_latest=append_latest,
                replay_config=replay_config,
                messages_data=messages_data,
                turns_data=turns_data,
                portable_assembly=portable_asm,
                portable_outputs=portable_outputs,
                attachment_remap=attachment_remap,
                is_new_session=False,
            )
            action = "restored"
            target_sid = source_sid
        else:
            local_snap = build_session_snapshot(pipeline, source_sid, max_turns=None)
            is_pre_v2_snap = "messages" not in snapshot
            is_legacy_snap = "outputs" not in snapshot
            local_matches = local_snap["snapshot_hash"] == incoming_hash
            if not local_matches and is_pre_v2_snap:
                stripped_asm = _strip_v2_assembly_fields(local_snap["assembly"])
                stripped_outputs = []
                for lo in local_snap["outputs"]:
                    if isinstance(lo, dict) and lo.get("kind") == "string":
                        stripped_outputs.append({**lo, "items": _strip_v2_assembly_fields(lo.get("items"))})
                    else:
                        stripped_outputs.append(lo)
                local_v1_hash = _compute_snapshot_hash(
                    title=local_snap["session"]["title"],
                    join_mode=local_snap["session"]["join_mode"],
                    turns=local_snap["turns"],
                    assembly=stripped_asm,
                    outputs=stripped_outputs,
                    output=local_snap["output"],
                )
                local_matches = local_v1_hash == incoming_hash
            if not local_matches and is_legacy_snap and not existing_has_custom_outputs:
                local_legacy_hash = _compute_legacy_snapshot_hash(
                    title=local_snap["session"]["title"],
                    join_mode=local_snap["session"]["join_mode"],
                    turns=local_snap["turns"],
                    assembly=_strip_v2_assembly_fields(local_snap["assembly"]),
                    output=local_snap["output"],
                )
                local_matches = local_legacy_hash == incoming_hash
            if local_matches:
                return {
                    "action": "matched",
                    "session_id": source_sid,
                    "session": existing,
                    "messages": existing_msgs,
                    "turns": existing_turns,
                    "images": db.list_session_images(source_sid),
                    "assembled": pipeline.assemble_session_output(source_sid),
                    "snapshot": local_snap,
                    "missing_attachments": 0,
                }
            target_sid = f"sess_{uuid.uuid4().hex[:10]}"
            copy_title = f"{orig_title} (快照还原)"
            sess, missing_attachments = _populate_session_from_snapshot(
                db,
                target_session_id=target_sid,
                title=copy_title,
                alias="",
                join_mode=join_mode,
                append_latest=append_latest,
                replay_config=replay_config,
                messages_data=messages_data,
                turns_data=turns_data,
                portable_assembly=portable_asm,
                portable_outputs=portable_outputs,
                attachment_remap=attachment_remap,
                is_new_session=True,
                project_id=clean_target_pid,
            )
            action = "forked_copy"
    else:
        if force_new_session or not source_sid:
            target_sid = f"sess_{uuid.uuid4().hex[:10]}"
            final_title = orig_title
        else:
            target_sid = source_sid
            final_title = orig_title
        sess, missing_attachments = _populate_session_from_snapshot(
            db,
            target_session_id=target_sid,
            title=final_title,
            alias="" if force_new_session else orig_alias,
            join_mode=join_mode,
            append_latest=append_latest,
            replay_config=replay_config,
            messages_data=messages_data,
            turns_data=turns_data,
            portable_assembly=portable_asm,
            portable_outputs=portable_outputs,
            attachment_remap=attachment_remap,
            is_new_session=True,
            project_id=clean_target_pid,
        )
        action = "restored"

    return {
        "action": action,
        "session_id": target_sid,
        "session": sess,
        "messages": db.list_messages(target_sid),
        "turns": db.list_turns(target_sid),
        "images": db.list_session_images(target_sid),
        "assembled": pipeline.assemble_session_output(target_sid),
        "snapshot": build_session_snapshot(pipeline, target_sid, max_turns=None),
        "missing_attachments": missing_attachments,
    }


def export_session_handoff_zip(
    pipeline: PromptPipeline,
    session_id: str,
    *,
    composer_state: Any = None,
    draft_prompt: str = "",
    seed: int = 0,
    external_text: str = "",
) -> Tuple[bytes, str]:
    """Export complete (S, F, O) + all referenced local image attachments as a portable .xcn-session.zip."""
    snapshot = build_session_snapshot(
        pipeline,
        session_id,
        composer_state=composer_state,
        draft_prompt=draft_prompt,
        seed=seed,
        external_text=external_text,
        max_turns=None,
    )

    referenced_files: Dict[str, Path] = {}

    def _collect_fname(raw_fn: Any) -> None:
        fname = Path(str(raw_fn or "")).name
        if not fname or fname in referenced_files:
            return
        resolved = pipeline.attachments.resolve_safe(fname)
        if resolved is not None:
            referenced_files[fname] = resolved

    for msg in snapshot.get("messages", []):
        for att in msg.get("attachments", []):
            if isinstance(att, dict):
                _collect_fname(att.get("filename"))
        ib = msg.get("input_binding") if isinstance(msg.get("input_binding"), dict) else {}
        for imf in ib.get("images_from") or []:
            if isinstance(imf, dict) and imf.get("filename"):
                _collect_fname(imf.get("filename"))
        m_meta = msg.get("meta") if isinstance(msg.get("meta"), dict) else {}
        lgc = m_meta.get("last_good_cache") if isinstance(m_meta.get("last_good_cache"), dict) else {}
        for att in lgc.get("attachments") or []:
            if isinstance(att, dict):
                _collect_fname(att.get("filename"))

    for turn in snapshot.get("turns", []):
        req = turn.get("request") if isinstance(turn.get("request"), dict) else {}
        for att in req.get("attachments", []):
            if isinstance(att, dict):
                _collect_fname(att.get("filename"))
        meta = turn.get("response_meta") if isinstance(turn.get("response_meta"), dict) else {}
        for att in meta.get("attachments", []):
            if isinstance(att, dict):
                _collect_fname(att.get("filename"))

    for out_spec in snapshot.get("outputs", []):
        if isinstance(out_spec, dict) and out_spec.get("kind") == "image" and out_spec.get("source") == "attachment":
            _collect_fname(out_spec.get("filename"))

    manifest = {
        "format": HANDOFF_FORMAT,
        "schema_version": HANDOFF_SCHEMA_VERSION,
        "exported_at": _now_ts(),
        "session_id": snapshot["session"]["id"],
        "title": snapshot["session"]["title"],
        "snapshot_hash": snapshot["snapshot_hash"],
        "turn_count": len(snapshot["turns"]),
        "message_count": len(snapshot.get("messages") or []),
        "attachment_count": len(referenced_files),
    }

    manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
    session_bytes = json.dumps(snapshot, ensure_ascii=False, indent=2).encode("utf-8")
    if len(referenced_files) + 2 > MAX_ZIP_ENTRIES:
        raise ValueError(f"会话附件数量超过交接包上限 ({MAX_ZIP_ENTRIES - 2})，请精简后再导出。")
    total_export_bytes = len(manifest_bytes) + len(session_bytes) + sum(
        p.stat().st_size for p in referenced_files.values() if p.is_file()
    )
    if total_export_bytes > MAX_ZIP_UNCOMPRESSED_BYTES:
        raise ValueError("会话及附件总体积超过 100MB 交接包上限，请精简附件后再导出。")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", manifest_bytes)
        zf.writestr("session.json", session_bytes)
        for fname, disk_path in referenced_files.items():
            zf.write(disk_path, arcname=f"attachments/{fname}")

    date_tag = time.strftime("%Y%m%d", time.localtime())
    slug = _safe_filename_slug(snapshot["session"]["title"], fallback=session_id)
    download_name = f"{slug}_{date_tag}.xcn-session.zip"
    return buf.getvalue(), download_name


def _validate_zip_member_name(name: str) -> str:
    norm = name.replace("\\", "/")
    if norm.startswith("/") or ".." in Path(norm).parts or re.match(r"^[a-zA-Z]:", norm):
        raise ValueError(f"不安全的压缩包路径: {name}")
    return norm


def import_session_handoff_zip(
    pipeline: PromptPipeline,
    zip_bytes: bytes,
) -> Dict[str, Any]:
    """Import a .xcn-session.zip handoff package, restoring (S, F, O) and all image attachments losslessly."""
    if not zip_bytes:
        raise ValueError("上传的交接包为空。")

    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes), mode="r")
    except zipfile.BadZipFile as exc:
        raise ValueError("无法解析交接包，请确认上传的是有效的 .xcn-session.zip 文件。") from exc

    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_ZIP_ENTRIES:
            raise ValueError(f"交接包文件数超过上限 ({MAX_ZIP_ENTRIES})。")

        total_size = 0
        safe_members: Dict[str, zipfile.ZipInfo] = {}
        for info in infos:
            norm_name = _validate_zip_member_name(info.filename)
            if info.is_dir():
                continue
            if norm_name in safe_members:
                raise ValueError(f"交接包包含重复文件条目: {norm_name}")
            total_size += int(info.file_size or 0)
            if total_size > MAX_ZIP_UNCOMPRESSED_BYTES:
                raise ValueError("交接包解压体积超过 100MB 安全限制。")
            safe_members[norm_name] = info

        if "manifest.json" not in safe_members or "session.json" not in safe_members:
            raise ValueError("交接包缺少 manifest.json 或 session.json。")

        try:
            manifest = json.loads(zf.read(safe_members["manifest.json"]).decode("utf-8"))
            snapshot = json.loads(zf.read(safe_members["session.json"]).decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"交接包 JSON 解析失败: {exc}") from exc

        if not isinstance(manifest, dict) or manifest.get("format") != HANDOFF_FORMAT:
            raise ValueError("不是有效的 XCN Every Prompt 会话交接包。")
        if int(manifest.get("schema_version") or 0) != HANDOFF_SCHEMA_VERSION:
            raise ValueError(f"不支持的交接包版本: {manifest.get('schema_version')}")

        orig_names: Dict[str, str] = {}
        for msg in snapshot.get("messages") or []:
            if isinstance(msg, dict):
                for att in msg.get("attachments") or []:
                    if isinstance(att, dict):
                        fn = Path(str(att.get("filename") or "")).name
                        if fn:
                            orig_names[fn] = str(att.get("name") or fn)
                ib = msg.get("input_binding") if isinstance(msg.get("input_binding"), dict) else {}
                for imf in ib.get("images_from") or []:
                    if isinstance(imf, dict) and imf.get("filename"):
                        fn = Path(str(imf.get("filename") or "")).name
                        if fn and fn not in orig_names:
                            orig_names[fn] = str(imf.get("name") or fn)
                m_meta = msg.get("meta") if isinstance(msg.get("meta"), dict) else {}
                lgc = m_meta.get("last_good_cache") if isinstance(m_meta.get("last_good_cache"), dict) else {}
                for att in lgc.get("attachments") or []:
                    if isinstance(att, dict):
                        fn = Path(str(att.get("filename") or "")).name
                        if fn and fn not in orig_names:
                            orig_names[fn] = str(att.get("name") or fn)
        for turn in snapshot.get("turns") or []:
            req = turn.get("request") if isinstance(turn.get("request"), dict) else {}
            for att in req.get("attachments") or []:
                if isinstance(att, dict):
                    fn = Path(str(att.get("filename") or "")).name
                    if fn:
                        orig_names[fn] = str(att.get("name") or fn)
            meta = turn.get("response_meta") if isinstance(turn.get("response_meta"), dict) else {}
            for att in meta.get("attachments") or []:
                if isinstance(att, dict):
                    fn = Path(str(att.get("filename") or "")).name
                    if fn:
                        orig_names[fn] = str(att.get("name") or fn)
        for out_spec in snapshot.get("outputs") or []:
            if isinstance(out_spec, dict) and out_spec.get("kind") == "image":
                fn = Path(str(out_spec.get("filename") or "")).name
                if fn and fn not in orig_names:
                    orig_names[fn] = str(out_spec.get("image_name") or fn)

        attachment_remap: Dict[str, Dict[str, Any]] = {}
        saved_filenames: List[str] = []
        try:
            for member_name, info in safe_members.items():
                if not member_name.startswith("attachments/"):
                    continue
                old_fname = Path(member_name).name
                if old_fname in attachment_remap:
                    raise ValueError(f"交接包包含重复附件名: {old_fname}")
                ext = Path(old_fname).suffix.lower()
                if ext not in ALLOWED_IMAGE_EXTS:
                    continue
                raw_img = zf.read(info)
                if not raw_img:
                    continue
                saved_meta = pipeline.attachments.save_bytes(raw_img, orig_names.get(old_fname, old_fname))
                saved_filenames.append(str(saved_meta["filename"]))
                attachment_remap[old_fname] = saved_meta

            restored = restore_session_snapshot(
                pipeline,
                snapshot,
                force_new_session=True,
                attachment_remap=attachment_remap,
            )
        except Exception:
            for saved_fn in saved_filenames:
                try:
                    pipeline.attachments.delete(saved_fn)
                except Exception:
                    pass
            raise

    restored["stats"] = {
        "turns_imported": len(restored.get("turns") or []),
        "messages_imported": len(restored.get("messages") or []),
        "attachments_imported": len(attachment_remap),
        "missing_attachments": int(restored.get("missing_attachments") or 0),
    }
    return restored
