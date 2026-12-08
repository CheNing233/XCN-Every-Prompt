"""Tag-aware Danbooru / Anima prompt parsing, cleanup, replacement, and assembly."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

_THINK_RE = re.compile(r"<(?:think|thought|reasoning)>.*?</(?:think|thought|reasoning)>", re.DOTALL | re.IGNORECASE)
_CAPTION_WRAP_RE = re.compile(r"</?caption>", re.IGNORECASE)
_WEIGHT_WRAP_RE = re.compile(r"^(\(+)([^()]+?)(:[0-9]+(?:\.[0-9]+)?)?(\)+)$")
_NATURAL_SENTENCE_HINT_RE = re.compile(r"[.!?。！？]\s+[A-Z]|^(?:A|An|The|She|He|They|This|In|On)\s+\w+\s+\w+")


def strip_thinking_tags(text: str) -> str:
    """Remove reasoning tags (<think>...</think>) and caption wrappers from LLM output."""
    if not text:
        return ""
    cleaned = _THINK_RE.sub("", text)
    # Also guard unclosed leading <think>
    if "<think>" in cleaned.lower() and "</think>" not in cleaned.lower():
        idx = cleaned.lower().find("<think>")
        cleaned = cleaned[:idx]
    cleaned = _CAPTION_WRAP_RE.sub("", cleaned)
    # Remove wrapping markdown code fences if a model emitted them
    stripped = cleaned.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3:
            stripped = "\n".join(lines[1:-1]).strip()
    return stripped


def split_top_level_tags(line: str) -> List[str]:
    """Split a comma-separated line into tags while respecting (), [], and escaped characters."""
    tokens: List[str] = []
    buf: List[str] = []
    paren_depth = 0
    bracket_depth = 0
    brace_depth = 0
    escaped = False

    for ch in line:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\":
            buf.append(ch)
            escaped = True
            continue
        if ch == "(":
            paren_depth += 1
            buf.append(ch)
        elif ch == ")":
            paren_depth = max(0, paren_depth - 1)
            buf.append(ch)
        elif ch == "[":
            bracket_depth += 1
            buf.append(ch)
        elif ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
            buf.append(ch)
        elif ch == "{":
            brace_depth += 1
            buf.append(ch)
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
            buf.append(ch)
        elif ch == "," and paren_depth == 0 and bracket_depth == 0 and brace_depth == 0:
            token = "".join(buf).strip()
            if token:
                tokens.append(token)
            buf = []
        else:
            buf.append(ch)

    tail = "".join(buf).strip()
    if tail:
        tokens.append(tail)
    return tokens


def extract_tag_core(token: str) -> Tuple[str, str, str]:
    """Extract (prefix_wrapper, core_tag, suffix_wrapper) from a tag like '(large breasts:1.2)'."""
    s = token.strip()
    m = _WEIGHT_WRAP_RE.match(s)
    if m and len(m.group(1)) == len(m.group(4)):
        return m.group(1), m.group(2).strip(), (m.group(3) or "") + m.group(4)
    return "", s, ""


def _canonical_tag(tag: str) -> str:
    """Normalize a tag for whole-tag equality checks (case-insensitive, space/underscore-insensitive)."""
    s = tag.strip().lower()
    # Unescape common Danbooru escaped brackets for matching
    s = s.replace("\\(", "(").replace("\\)", ")")
    s = re.sub(r"[\s_]+", " ", s)
    return s


def _looks_like_natural_paragraph(line: str) -> bool:
    """Heuristic to keep natural-language prose lines untouched by tag-splitting rules."""
    s = line.strip()
    if not s:
        return False
    # Prompt scheduling syntax `[a:b:12]` is tag syntax, not prose
    if s.startswith("[") or s.startswith("@"):
        return False
    if len(s) >= 80 and (", " not in s or s.count(".") >= 1):
        # Prose usually has sentence periods and fewer commas per word
        words = s.split()
        commas = s.count(",")
        if len(words) >= 12 and commas < len(words) / 5:
            return True
    if _NATURAL_SENTENCE_HINT_RE.search(s) and s.endswith((".", "!", "?", "。", "！", "？")):
        return True
    return False


def escape_danbooru_brackets(tag: str) -> str:
    """Escape unescaped parentheses in a raw Danbooru tag name (e.g. march_7th_(honkai))."""
    out = re.sub(r"(?<!\\)\(", r"\\(", tag)
    out = re.sub(r"(?<!\\)\)", r"\\)", out)
    return out


def format_tag_for_insert(
    tag: str,
    *,
    replace_underscore: bool = True,
    escape_brackets: bool = True,
    is_artist: bool = False,
) -> str:
    """Format a tag string for Danbooru / Anima prompts."""
    formatted = tag.strip()
    if replace_underscore:
        formatted = formatted.replace("_", " ")
    if escape_brackets:
        formatted = escape_danbooru_brackets(formatted)
    if is_artist and not formatted.startswith("@"):
        formatted = "@" + formatted
    return formatted


def apply_rules(
    text: str,
    rules: Optional[List[Dict[str, Any]]] = None,
    *,
    deduplicate: bool = False,
    normalize_commas: bool = True,
) -> str:
    """Apply tag-aware replacement, exclusion, regex, and deduplication rules safely.

    Crucially, `replace_tag` and `exclude_tag` match WHOLE canonical tags (including
    preserving outer weight wrappers like `(small breasts:1.1)` -> `(large breasts:1.1)`),
    preventing substring bugs like replacing `censored` inside `uncensored` -> `un`!
    """
    if not text:
        return ""

    active_rules = [r for r in (rules or []) if r.get("enabled", True) and str(r.get("find", "")).strip()]

    # Separate tag-level rules vs full-text/regex rules
    tag_rules = [r for r in active_rules if r.get("mode", "replace_tag") in ("replace_tag", "exclude_tag")]
    text_rules = [r for r in active_rules if r.get("mode") in ("replace_text", "regex")]

    # Pre-index tag rules
    compiled_tag_rules: List[Tuple[str, str, str]] = []
    for r in tag_rules:
        mode = r.get("mode", "replace_tag")
        find_norm = _canonical_tag(str(r.get("find", "")))
        repl = "" if mode == "exclude_tag" else str(r.get("replace", "")).strip()
        compiled_tag_rules.append((mode, find_norm, repl))

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out_lines: List[str] = []
    seen_tags = set()

    for line in lines:
        stripped = line.strip()
        if not stripped:
            # Preserve single paragraph breaks if we already have content
            if out_lines and out_lines[-1] != "":
                out_lines.append("")
            continue

        if _looks_like_natural_paragraph(stripped):
            para = stripped
            for r in text_rules:
                para = _apply_single_text_rule(para, r)
            out_lines.append(para)
            continue

        # Tag line: parse at top-level comma boundaries
        tokens = split_top_level_tags(stripped)
        processed_tokens: List[str] = []

        for tok in tokens:
            # Apply explicit text/regex rules first if present
            cur_tok = tok
            for r in text_rules:
                cur_tok = _apply_single_text_rule(cur_tok, r).strip()
            if not cur_tok:
                continue

            prefix_w, core, suffix_w = extract_tag_core(cur_tok)
            core_norm = _canonical_tag(core)
            dropped = False

            for mode, find_norm, repl in compiled_tag_rules:
                if core_norm == find_norm:
                    if mode == "exclude_tag" or repl == "":
                        dropped = True
                        break
                    core = repl
                    core_norm = _canonical_tag(core)

            if dropped:
                continue

            rebuilt = f"{prefix_w}{core}{suffix_w}" if prefix_w else core
            if deduplicate:
                dedup_key = _canonical_tag(core)
                # Do not deduplicate scheduling expressions `[a:b:12]` or empty
                if dedup_key and not rebuilt.startswith("["):
                    if dedup_key in seen_tags:
                        continue
                    seen_tags.add(dedup_key)

            processed_tokens.append(rebuilt)

        if processed_tokens:
            out_lines.append(", ".join(processed_tokens))

    # Trim trailing empty lines
    while out_lines and out_lines[-1] == "":
        out_lines.pop()

    result = "\n".join(out_lines)
    if normalize_commas:
        result = re.sub(r",\s*,+", ", ", result)
    return result.strip()


def _apply_single_text_rule(text: str, rule: Dict[str, Any]) -> str:
    mode = rule.get("mode")
    find = str(rule.get("find", ""))
    repl = str(rule.get("replace", ""))
    if not find:
        return text
    if mode == "regex":
        try:
            flags = 0 if rule.get("case_sensitive") else re.IGNORECASE
            return re.sub(find, repl, text, flags=flags)
        except re.error:
            return text
    if mode == "replace_text":
        if rule.get("case_sensitive"):
            return text.replace(find, repl)
        return re.sub(re.escape(find), lambda _: repl, text, flags=re.IGNORECASE)
    return text


def assemble_prompt(
    *,
    prefix: str = "",
    main: str = "",
    suffix: str = "",
    delimiter: str = "\n",
    ensure_trailing_comma_for_tags: bool = True,
) -> str:
    """Cleanly assemble prefix (styles/body), main prompt, and suffix (artists)."""
    parts: List[str] = []
    for raw in (prefix, main, suffix):
        cleaned = (raw or "").strip()
        if cleaned:
            parts.append(cleaned)

    if not parts:
        return ""

    if delimiter == ", ":
        return ", ".join(p.rstrip(", ") for p in parts)

    if ensure_trailing_comma_for_tags and "\n" in delimiter:
        adjusted: List[str] = []
        for idx, part in enumerate(parts):
            is_last = idx == len(parts) - 1
            if not is_last and not _looks_like_natural_paragraph(part) and not part.endswith((",", ".", "!", "?")):
                adjusted.append(part + ",")
            else:
                adjusted.append(part)
        return delimiter.join(adjusted)

    return delimiter.join(parts)


def merge_llm_result(base_prompt: str, llm_output: str, combine_mode: str = "replace") -> str:
    """Combine base prompt with LLM output according to combine_mode ('replace' | 'append' | 'prepend')."""
    llm_clean = (llm_output or "").strip()
    base_clean = (base_prompt or "").strip()
    if not llm_clean:
        return base_clean
    if combine_mode == "append":
        if not base_clean:
            return llm_clean
        return f"{base_clean}\n{llm_clean}"
    if combine_mode == "prepend":
        if not base_clean:
            return llm_clean
        return f"{llm_clean}\n{base_clean}"
    return llm_clean
