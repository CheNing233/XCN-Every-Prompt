"""Unified Jinja2 prompt template renderer with deterministic seeded randomization.

Allows the Input Box (Q) and Output Assembly text capsules to embed dynamic
wildcards, SQLite Prompt Library rolls/presets, inline choices, wired ComfyUI
`external_text`, and earlier session turn references without needing separate
pseudo-model entries in the Model Picker.
"""

from __future__ import annotations

import random
import re
from typing import Any, Dict, List, Optional

from jinja2 import TemplateError, nodes as jnodes
from jinja2.sandbox import SandboxedEnvironment

from .config import ConfigManager, resolve_skill_entry
from .database import PromptDatabase
from .prompt_ops import format_tag_for_insert
from .wildcards import WildcardEngine

_JINJA_TAG_RE = re.compile(r"\{\{.*?\}\}|\{%.*?%\}", re.DOTALL)
_EXTERNAL_REF_RE = re.compile(r"\bexternal\b")
_SKILL_CALL_RE = re.compile(r"\bskill\s*\(\s*(['\"])(.*?)\1")
_SKILL_SENTINEL = "\x00XCN:SKILL\x00"

_ENV = SandboxedEnvironment(
    autoescape=False,
    trim_blocks=True,
    lstrip_blocks=True,
)


def has_jinja_syntax(text: str) -> bool:
    return bool(text and ("{{" in text or "{%" in text))


def validate_prompt_template(text: str) -> None:
    """Compile-check Jinja2 syntax without executing side effects; raises ValueError on syntax error."""
    if not has_jinja_syntax(text or ""):
        return
    try:
        _ENV.parse(text)
    except TemplateError as e:
        raise ValueError(f"Jinja2 模板语法错误: {e}") from e


def template_uses_external(text: str) -> bool:
    """Return True if a Jinja2 expression/block inside `text` references `external`."""
    if not text or not has_jinja_syntax(text):
        return False
    for m in _JINJA_TAG_RE.finditer(text):
        if _EXTERNAL_REF_RE.search(m.group(0)):
            return True
    return False


def template_uses_skill(text: str, skill_id: str) -> bool:
    """Return True if a Jinja2 expression/block inside `text` calls `skill(skill_id)` (or alias)."""
    raw_target = str(skill_id or "").strip()
    if not raw_target or not text or not has_jinja_syntax(text):
        return False
    target_entry = resolve_skill_entry(raw_target)
    target_id = (target_entry["id"] if target_entry else raw_target).casefold()

    def _matches_target(arg_str: str) -> bool:
        s = str(arg_str or "").strip()
        if not s:
            return False
        if s.casefold() == target_id or s.casefold() == raw_target.casefold():
            return True
        entry = resolve_skill_entry(s)
        return bool(entry and entry["id"].casefold() == target_id)

    try:
        ast = _ENV.parse(text)
        const_vars: Dict[str, str] = {}
        for assign in ast.find_all(jnodes.Assign):
            if (
                isinstance(assign.target, jnodes.Name)
                and isinstance(assign.node, jnodes.Const)
                and isinstance(assign.node.value, str)
            ):
                const_vars[assign.target.name] = assign.node.value

        for call in ast.find_all(jnodes.Call):
            if isinstance(call.node, jnodes.Name) and call.node.name == "skill" and call.args:
                arg0 = call.args[0]
                if isinstance(arg0, jnodes.Const) and isinstance(arg0.value, str):
                    if _matches_target(arg0.value):
                        return True
                elif isinstance(arg0, jnodes.Name) and arg0.name in const_vars:
                    if _matches_target(const_vars[arg0.name]):
                        return True
        return False
    except TemplateError:
        for m in _JINJA_TAG_RE.finditer(text):
            for sm in _SKILL_CALL_RE.finditer(m.group(0)):
                if _matches_target(sm.group(2)):
                    return True
        return False


def _strip_skill_sentinels(text: str) -> str:
    """Remove stripped skill sentinel markers (case-insensitive) and tidy surrounding seams."""
    sentinel_pat = re.escape(_SKILL_SENTINEL)
    if not re.search(sentinel_pat, text, flags=re.IGNORECASE):
        return text

    # First remove lines that contained only whitespace + skill sentinel(s) (+ optional trailing comma)
    cleaned = re.sub(
        r"^[ \t]*(?:" + sentinel_pat + r"[ \t]*)+,?[ \t]*(?:\r?\n|$)",
        "",
        text,
        flags=re.MULTILINE | re.IGNORECASE,
    )

    inline_re = re.compile(r"[ \t]*" + sentinel_pat + r"[ \t]*", flags=re.IGNORECASE)
    while True:
        m = inline_re.search(cleaned)
        if not m:
            break
        left = cleaned[: m.start()]
        right = cleaned[m.end() :]
        left_comma = re.search(r"[ \t]*,$", left)
        right_comma = re.match(r",[ \t]*", right)
        at_line_start = (not left) or (left[-1] in "\r\n")
        at_line_end = (not right) or (right[0] in "\r\n")

        if left_comma and right_comma:
            after = right[right_comma.end() :]
            joiner = ", " if (after and after[0] not in "\r\n") else ","
            cleaned = left[: left_comma.start()] + joiner + after
        elif at_line_start and right_comma:
            cleaned = left + right[right_comma.end() :]
        elif left_comma and at_line_end:
            cleaned = left[: left_comma.start()] + right
        else:
            repl = " " if (not at_line_start and not at_line_end and not right.startswith(",")) else ""
            cleaned = left + repl + right

    return cleaned


def _render_internal(
    text: str,
    *,
    wildcards: WildcardEngine,
    db: PromptDatabase,
    config_manager: Optional[ConfigManager] = None,
    seed: int = 0,
    external_text: str = "",
    session_turns: Optional[List[Dict[str, Any]]] = None,
    structured_skills: bool = False,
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

    cfg = config_manager.get() if config_manager is not None else None
    ac_cfg = (cfg or {}).get("autocomplete", {})
    replace_underscore = bool(ac_cfg.get("replace_underscore", True))
    escape_brackets = bool(ac_cfg.get("escape_brackets", True))

    # Ultra-fast path for plain prompt text
    if not has_jinja_syntax(raw) and "__" not in raw and "{" not in raw:
        clean_plain = raw.strip()
        return {
            "rendered_text": clean_plain,
            "full_rendered_text": clean_plain,
            "skill_instruction": "",
            "resolved_skills": [],
            "raw_template": raw,
        }

    rng = random.Random(int(seed or 0))
    call_idx = 0

    def next_seed() -> int:
        nonlocal call_idx
        call_idx += 1
        return (int(seed or 0) * 1000003 + call_idx * 9176) & 0x7FFFFFFF

    turns = list(session_turns or [])
    non_empty_turns = [t for t in turns if str(t.get("response_text") or "").strip()]
    latest_text = str(non_empty_turns[-1]["response_text"]).strip() if non_empty_turns else ""
    turns_by_seq = {int(t.get("seq") or 0): str(t.get("response_text") or "").strip() for t in turns}

    resolved_skills: List[Dict[str, str]] = []
    skill_call_instructions: List[str] = []
    seen_skill_ids = set()

    def fn_wildcard(name: str) -> str:
        clean = str(name or "").strip().strip("_")
        if not clean:
            return ""
        return wildcards.resolve_text(f"__{clean}__", seed=next_seed())

    def fn_random_lib(
        kind: str = "full",
        folder: str = "",
        favorite: bool = False,
        query: str = "",
    ) -> str:
        picked = db.roll_random_prompt(
            kind=str(kind or ""),
            folder=str(folder or ""),
            favorite_only=bool(favorite),
            query=str(query or ""),
            seed=next_seed(),
        )
        if not picked:
            return ""
        return wildcards.resolve_text(str(picked.get("content") or ""), seed=next_seed())

    def fn_preset(key: Any) -> str:
        if key is None:
            return ""
        s = str(key).strip()
        if not s:
            return ""
        if s.isdigit():
            row = db.get_prompt(int(s))
            if row:
                return wildcards.resolve_text(str(row.get("content") or ""), seed=next_seed())
        candidates = db.search_prompts(query=s, limit=15)
        for c in candidates:
            if str(c.get("title") or "").strip().lower() == s.lower():
                return wildcards.resolve_text(str(c.get("content") or ""), seed=next_seed())
        if candidates:
            return wildcards.resolve_text(str(candidates[0].get("content") or ""), seed=next_seed())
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

    rendered = raw
    if has_jinja_syntax(raw):
        try:
            tpl = _ENV.from_string(raw)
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
                tag=fn_tag,
                skill=fn_skill,
                external=str(external_text or "").strip(),
                latest=latest_text,
                seed=int(seed or 0),
            )
        except TemplateError as e:
            raise ValueError(f"Jinja2 模板语法错误: {e}") from e

    # Also resolve legacy __wildcard__ and {a|b|c} inline syntax seamlessly
    if "__" in rendered or "{" in rendered:
        rendered = wildcards.resolve_text(rendered, seed=int(seed or 0))

    full_rendered = rendered
    if structured_skills:
        # Build single-pass full_rendered_text (every skill() expanded in-place into deterministic text)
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


def render_prompt_template(
    text: str,
    *,
    wildcards: WildcardEngine,
    db: PromptDatabase,
    config_manager: Optional[ConfigManager] = None,
    seed: int = 0,
    external_text: str = "",
    session_turns: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Render Jinja2 expressions + legacy __wildcard__ / {a|b} tokens deterministically."""
    res = _render_internal(
        text,
        wildcards=wildcards,
        db=db,
        config_manager=config_manager,
        seed=seed,
        external_text=external_text,
        session_turns=session_turns,
        structured_skills=False,
    )
    return str(res["rendered_text"])


def prepare_q_payload(
    text: str,
    *,
    wildcards: WildcardEngine,
    db: PromptDatabase,
    config_manager: Optional[ConfigManager] = None,
    seed: int = 0,
    external_text: str = "",
    session_turns: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Render Q-layer Jinja2 prompt and extract resolved Skill instructions before Process."""
    return _render_internal(
        text,
        wildcards=wildcards,
        db=db,
        config_manager=config_manager,
        seed=seed,
        external_text=external_text,
        session_turns=session_turns,
        structured_skills=True,
    )
