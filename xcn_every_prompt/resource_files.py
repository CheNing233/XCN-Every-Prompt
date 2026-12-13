"""Atomic file IO, safe resource slugs, and YAML-frontmatter Markdown helpers.

Used across all file-backed configurable resources (`skills`, `rules`, `prompts`, `custom_tags`)
with zero external YAML dependency.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_ILLEGAL_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]+')
_WHITESPACE_RE = re.compile(r"\s+")
_WINDOWS_RESERVED_NAMES = {
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}
_YAML_SPECIAL_KEYWORDS = {"true", "false", "null", "none", "yes", "no", "on", "off", "~"}
_YAML_UNSAFE_START_CHARS = set("!&*{}[]|>%@`?,-'\"#")


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    """Atomically write UTF-8 text via sibling temporary file + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".tmp",
            delete=False,
            newline="\n",
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(text)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write pretty-printed UTF-8 JSON."""
    raw = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    atomic_write_text(path, raw, encoding="utf-8")


def safe_resource_slug(text: str, fallback: str = "item", max_len: int = 48) -> str:
    """Convert arbitrary user text into a safe, cross-platform single-segment filename stem."""
    cleaned = _ILLEGAL_FILENAME_CHARS_RE.sub("_", str(text or "").strip())
    cleaned = _WHITESPACE_RE.sub("_", cleaned).strip("._-")
    cleaned = re.sub(r"_+", "_", cleaned)
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("._-")
    if not cleaned or cleaned.casefold() in _WINDOWS_RESERVED_NAMES or cleaned.split(".", 1)[0].casefold() in _WINDOWS_RESERVED_NAMES:
        cleaned = fallback
    return cleaned


def _needs_yaml_quoting(val: str) -> bool:
    if not val:
        return True
    if val != val.strip():
        return True
    if "\n" in val or "\r" in val or "\t" in val:
        return True
    if val[0] in _YAML_UNSAFE_START_CHARS:
        return True
    if ": " in val or val.endswith(":") or " #" in val:
        return True
    if val.casefold() in _YAML_SPECIAL_KEYWORDS:
        return True
    try:
        float(val)
        return True
    except ValueError:
        pass
    return False


def _format_yaml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, (list, dict)):
        return json.dumps(val, ensure_ascii=False)
    s = str(val if val is not None else "")
    if _needs_yaml_quoting(s):
        return json.dumps(s, ensure_ascii=False)
    return s


def _parse_yaml_scalar(raw: str) -> Any:
    s = raw.strip()
    if not s:
        return ""
    if s[0] in ('"', "[", "{") or s in ("true", "false", "null"):
        try:
            return json.loads(s)
        except Exception:
            pass
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")
    low = s.casefold()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none", "~"):
        return None
    if re.fullmatch(r"-?\d+", s):
        try:
            return int(s)
        except ValueError:
            pass
    if re.fullmatch(r"-?\d+\.\d+", s):
        try:
            return float(s)
        except ValueError:
            pass
    return s


def format_frontmatter_markdown(
    meta: Dict[str, Any],
    body: str,
    *,
    key_order: Optional[Sequence[str]] = None,
) -> str:
    """Serialize metadata + body into human-readable Markdown with YAML frontmatter."""
    keys: List[str] = []
    seen = set()
    if key_order:
        for k in key_order:
            if k in meta:
                keys.append(k)
                seen.add(k)
    for k in meta.keys():
        if k not in seen:
            keys.append(k)
            seen.add(k)

    lines = ["---"]
    for k in keys:
        lines.append(f"{k}: {_format_yaml_value(meta[k])}")
    lines.append("---")
    lines.append("")
    clean_body = (body or "").replace("\r\n", "\n").replace("\r", "\n")
    if clean_body and not clean_body.endswith("\n"):
        clean_body += "\n"
    return "\n".join(lines) + clean_body


def parse_frontmatter_markdown(raw: str) -> Tuple[Dict[str, Any], str]:
    """Parse optional `---` YAML frontmatter block and return `(metadata_dict, body_text)`."""
    text = (raw or "").replace("\r\n", "\n").replace("\r", "\n")
    if text.startswith("\ufeff"):
        text = text[1:]
    if not text.startswith("---\n") and text != "---":
        return {}, text.strip()

    lines = text.split("\n")
    end_idx = -1
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx == -1:
        return {}, text.strip()

    meta: Dict[str, Any] = {}
    fm_lines = lines[1:end_idx]
    idx = 0
    while idx < len(fm_lines):
        line = fm_lines[idx]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            idx += 1
            continue
        if ":" not in line:
            idx += 1
            continue
        key, raw_val = line.split(":", 1)
        k = key.strip()
        val_str = raw_val.strip()
        if not k:
            idx += 1
            continue
        if not val_str:
            # Check for indented `- item` YAML list on following lines
            list_items: List[Any] = []
            j = idx + 1
            while j < len(fm_lines):
                nxt = fm_lines[j]
                if re.match(r"^\s*-\s+", nxt):
                    item_raw = re.sub(r"^\s*-\s+", "", nxt, count=1)
                    list_items.append(_parse_yaml_scalar(item_raw))
                    j += 1
                elif not nxt.strip():
                    j += 1
                else:
                    break
            if list_items:
                meta[k] = list_items
                idx = j
                continue
            meta[k] = ""
            idx += 1
            continue
        meta[k] = _parse_yaml_scalar(val_str)
        idx += 1

    body = "\n".join(lines[end_idx + 1 :])
    if body.startswith("\n"):
        body = body[1:]
    if body.endswith("\n"):
        body = body[:-1]
    return meta, body


def compute_dir_signature(
    dirs: Sequence[Path],
    extensions: Tuple[str, ...],
    *,
    recursive: bool = False,
    ignore_names: Tuple[str, ...] = ("readme.md",),
) -> Tuple[Tuple[str, int, int], ...]:
    """Compute a fast stat-based signature of matching files across directories."""
    sig: List[Tuple[str, int, int]] = []
    ext_set = {e.lower() for e in extensions}
    skip_set = {n.casefold() for n in ignore_names}
    for root in dirs:
        if not root.is_dir():
            continue
        try:
            root_resolved = root.resolve()
        except OSError:
            continue
        iterator = root.rglob("*") if recursive else root.iterdir()
        for item in iterator:
            if item.name.startswith(".") or item.name.casefold() in skip_set:
                continue
            if item.suffix.lower() not in ext_set:
                continue
            try:
                resolved = item.resolve(strict=True)
                if not resolved.is_file() or not resolved.is_relative_to(root_resolved):
                    continue
                st = resolved.stat()
                sig.append((str(resolved), st.st_size, st.st_mtime_ns))
            except (OSError, RuntimeError):
                continue
    sig.sort()
    return tuple(sig)
