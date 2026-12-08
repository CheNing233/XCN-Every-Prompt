"""O(1) byte-offset indexed Wildcard & dynamic choice ({a|b|c}) engine.

Handles massive wildcard files (e.g., 90MB / 200k+ lines) without loading them into RAM
by caching a compact uint64 line-offset index alongside file (size, mtime_ns).
"""

from __future__ import annotations

import hashlib
import os
import random
import re
import stat
import struct
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import CACHE_DIR, ConfigManager, get_config_manager

MAX_EDITABLE_WILDCARD_BYTES = 1024 * 1024

_WILDCARD_RE = re.compile(r"__([^_\r\n][^|\r\n]*?)__")
_INDEX_MAGIC = b"XCNWIDX1"
_HEADER_FMT = "<8sQQQ"  # magic, file_size, mtime_ns, line_count
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)
_OFFSET_FMT = "<Q"
_OFFSET_SIZE = struct.calcsize(_OFFSET_FMT)
_INDEX_CHUNK_SIZE = 64 * 1024
_ILLEGAL_NAME_CHARS = set('<>:"|?*')
_WINDOWS_RESERVED_NAMES = {
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}


def _resolve_source_file(path: Path, source_dir: Path) -> Optional[Path]:
    try:
        resolved = path.resolve(strict=True)
        if resolved.suffix.lower() == ".txt" and resolved.is_relative_to(source_dir.resolve()) and resolved.is_file():
            return resolved
    except (OSError, RuntimeError):
        pass
    return None


class WildcardEngine:
    """Fast deterministic wildcard resolver with persistent byte-offset line indices."""

    def __init__(self, config_manager: Optional[ConfigManager] = None, index_dir: Optional[Path] = None):
        self.config_manager = config_manager or get_config_manager()
        self.index_dir = Path(index_dir) if index_dir else (CACHE_DIR / "wildcard_idx")
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._catalog_cache: Dict[str, Tuple[Path, Path]] = {}
        self._catalog_meta: List[Dict[str, object]] = []
        self._last_scan_dirs: Tuple[str, ...] = ()

    def get_writable_dir(self) -> Path:
        return self.config_manager.data_dir.resolve() / "wildcards"

    @staticmethod
    def _checked_local_target(target: Path, writable_dir: Path) -> Path:
        if not target.is_relative_to(writable_dir) or target == writable_dir:
            raise PermissionError("目标词表路径超出本地可写目录")
        for component in (target, *target.parents):
            try:
                info = component.lstat()
            except (FileNotFoundError, NotADirectoryError):
                pass
            else:
                if stat.S_ISLNK(info.st_mode) or (
                    getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                ):
                    raise PermissionError("词表目标及其父目录不能使用符号链接或重解析点")
            if component == writable_dir:
                break
        resolved = target.resolve()
        if resolved.suffix.lower() != ".txt" or not resolved.is_relative_to(writable_dir.resolve()):
            raise PermissionError("目标词表路径超出本地可写目录")
        return resolved

    def _is_writable(self, path: Path, writable_dir: Path) -> bool:
        try:
            self._checked_local_target(path, writable_dir)
        except OSError:
            return False
        return True

    def scan(self, force: bool = False) -> List[Dict[str, object]]:
        dirs = self.config_manager.get_wildcard_dirs()
        dir_key = tuple(str(d) for d in dirs)
        writable_dir = self.get_writable_dir()
        with self._lock:
            if not force and self._catalog_meta and dir_key == self._last_scan_dirs:
                return list(self._catalog_meta)

            mapping: Dict[str, Tuple[Path, Path]] = {}
            entries: List[Dict[str, object]] = []
            seen_rel = set()

            for root in dirs:
                if not root.is_dir():
                    continue
                for txt in sorted(root.rglob("*.txt"), key=lambda p: str(p).casefold()):
                    resolved = _resolve_source_file(txt, root)
                    if resolved is None:
                        continue
                    rel_posix = txt.relative_to(root).as_posix()
                    rel_stem = rel_posix[:-4] if rel_posix.lower().endswith(".txt") else rel_posix
                    key = rel_stem.casefold()
                    if key in seen_rel:
                        continue
                    seen_rel.add(key)
                    source = (txt, root)
                    mapping[key] = source
                    # Also index with .txt suffix and bare stem if non-colliding
                    mapping.setdefault(rel_posix.casefold(), source)
                    mapping.setdefault(txt.stem.casefold(), source)
                    # Handle double-extension files like `foo.txt.txt` referenced as `foo.txt`
                    if rel_stem.lower().endswith(".txt"):
                        mapping.setdefault(rel_stem[:-4].casefold(), source)

                    size_bytes = resolved.stat().st_size
                    writable = self._is_writable(txt, writable_dir)
                    entries.append({
                        "name": rel_stem,
                        "token": f"__{rel_stem}__",
                        "path": str(txt),
                        "size_bytes": size_bytes,
                        "size_kb": round(size_bytes / 1024, 1),
                        "source_dir": str(root),
                        "writable": writable,
                        "editable": bool(writable and size_bytes <= MAX_EDITABLE_WILDCARD_BYTES),
                    })

            self._catalog_cache = mapping
            self._catalog_meta = entries
            self._last_scan_dirs = dir_key
            return list(entries)

    def list_wildcards(
        self,
        query: str = "",
        limit: int = 200,
        include_line_counts: bool = False,
        writable_only: bool = False,
    ) -> List[Dict[str, object]]:
        entries = self.scan()
        if writable_only:
            entries = [e for e in entries if e.get("writable")]
        q = (query or "").strip().casefold()
        if q:
            entries = [e for e in entries if q in str(e["name"]).casefold()]
        sliced = entries[: int(limit)]
        if include_line_counts:
            out = []
            for e in sliced:
                copy_e = dict(e)
                try:
                    path = _resolve_source_file(Path(str(e["path"])), Path(str(e["source_dir"])))
                    copy_e["line_count"] = self.get_line_count(path) if path is not None else 0
                except Exception:
                    copy_e["line_count"] = 0
                out.append(copy_e)
            return out
        return sliced

    @staticmethod
    def _sanitize_local_name(name: str) -> str:
        raw = str(name or "").strip()
        if raw.startswith("__") and raw.endswith("__") and len(raw) > 4:
            raw = raw[2:-2].strip()
        if not raw:
            raise ValueError("词表名称不能为空")
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
            raise ValueError("词表名称包含非法控制字符")
        normalized = raw.replace("\\", "/")
        if normalized.startswith("/") or normalized.endswith("/"):
            raise ValueError("词表名称不能以路径分隔符开头或结尾")
        if any(ch in _ILLEGAL_NAME_CHARS for ch in normalized):
            raise ValueError("词表名称包含非法路径字符")
        if normalized.lower().endswith(".txt"):
            normalized = normalized[:-4]
        if not normalized or normalized.endswith("/"):
            raise ValueError("词表名称不能为空")

        segments = normalized.split("/")
        clean_segments: List[str] = []
        for seg in segments:
            if not seg or seg in (".", ".."):
                raise ValueError("词表名称包含非法相对路径段")
            if seg.startswith(".") or seg.endswith(".") or seg != seg.strip():
                raise ValueError("词表路径段不能以空格或点开头/结尾")
            base_seg = seg.split(".", 1)[0].casefold()
            if base_seg in _WINDOWS_RESERVED_NAMES:
                raise ValueError(f"词表名称不能使用保留设备名 '{seg}'")
            clean_segments.append(seg)
        return "/".join(clean_segments)

    def _invalidate_index(self, file_path: Path) -> None:
        idx_path = self._index_file_for(file_path)
        for cand in (idx_path, idx_path.with_suffix(".widx"), file_path.with_suffix(".widx")):
            try:
                if cand.is_file():
                    cand.unlink()
            except OSError:
                pass

    def _find_entry_for_path(self, path: Path) -> Optional[Dict[str, object]]:
        with self._lock:
            for e in self._catalog_meta:
                if Path(str(e["path"])) == path:
                    return dict(e)
        return None

    def read_wildcard_content(
        self,
        name: str,
        *,
        max_bytes: int = MAX_EDITABLE_WILDCARD_BYTES,
        preview_lines: int = 40,
    ) -> Dict[str, Any]:
        source = self._lookup_wildcard(name)
        resolved = _resolve_source_file(*source) if source is not None else None
        if resolved is None:
            raise FileNotFoundError(f"Wildcard not found: {name}")
        path, source_dir = source
        entry = self._find_entry_for_path(path)
        writable_dir = self.get_writable_dir()
        writable = self._is_writable(path, writable_dir)
        size_bytes = resolved.stat().st_size
        size_kb = round(size_bytes / 1024, 1)
        limit_bytes = max(1, int(max_bytes))
        editable = bool(writable and size_bytes <= limit_bytes)
        line_count = self.get_line_count(resolved)
        n_preview = max(1, int(preview_lines))

        if size_bytes <= limit_bytes:
            content = resolved.read_text(encoding="utf-8-sig", errors="replace")
            preview = "\n".join(content.splitlines()[:n_preview])
            truncated = False
        else:
            lines: List[str] = []
            with resolved.open("r", encoding="utf-8-sig", errors="replace") as f:
                for _ in range(n_preview):
                    raw_line = f.readline(8192)
                    if not raw_line:
                        break
                    lines.append(raw_line.rstrip("\r\n"))
            content = ""
            preview = "\n".join(lines)
            truncated = True
            editable = False

        entry_name = str(entry["name"]) if entry else resolved.stem
        return {
            "name": entry_name,
            "token": f"__{entry_name}__",
            "path": str(resolved),
            "source_dir": str(source_dir),
            "size_bytes": size_bytes,
            "size_kb": size_kb,
            "line_count": line_count,
            "writable": writable,
            "editable": editable,
            "truncated": truncated,
            "content": content,
            "preview": preview,
        }

    def save_local_wildcard(self, name: str, content: str, *, overwrite: bool = True) -> Dict[str, Any]:
        rel_stem = self._sanitize_local_name(name)
        writable_dir = self.get_writable_dir()

        text = "" if content is None else str(content)
        encoded = text.encode("utf-8")
        if len(encoded) > MAX_EDITABLE_WILDCARD_BYTES:
            raise ValueError(f"词表内容超过 {MAX_EDITABLE_WILDCARD_BYTES} 字节上限，不允许在线保存")

        with self._lock:
            target = self._checked_local_target(writable_dir / f"{rel_stem}.txt", writable_dir)
            if target.exists():
                if not overwrite:
                    raise FileExistsError(f"本地词表 '{rel_stem}' 已存在")
                if target.stat().st_size > MAX_EDITABLE_WILDCARD_BYTES:
                    raise ValueError("磁盘上的词表超过 1 MiB，不允许在线覆盖")
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as tmp:
                    tmp_path = Path(tmp.name)
                    tmp.write(encoded)
                os.replace(tmp_path, target)
            finally:
                if tmp_path is not None:
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except OSError:
                        pass
            self._invalidate_index(target)
            self.scan(force=True)
            line_count = self.get_line_count(target)
            entry = self._find_entry_for_path(target)
            if entry is None:
                size_bytes = target.stat().st_size
                entry = {
                    "name": rel_stem,
                    "token": f"__{rel_stem}__",
                    "path": str(target),
                    "size_bytes": size_bytes,
                    "size_kb": round(size_bytes / 1024, 1),
                    "source_dir": str(writable_dir),
                    "writable": True,
                    "editable": size_bytes <= MAX_EDITABLE_WILDCARD_BYTES,
                }
            entry["line_count"] = line_count
            return entry

    def clone_to_local(self, source_name: str, new_name: str = "") -> Dict[str, Any]:
        source = self._lookup_wildcard(source_name)
        resolved_src = _resolve_source_file(*source) if source is not None else None
        if resolved_src is None:
            raise FileNotFoundError(f"Wildcard not found: {source_name}")
        size_bytes = resolved_src.stat().st_size
        if size_bytes > MAX_EDITABLE_WILDCARD_BYTES:
            raise ValueError("词表超过 1 MB，不支持在线克隆编辑")

        try:
            text = resolved_src.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            try:
                text = resolved_src.read_text(encoding="gb18030")
            except UnicodeDecodeError:
                text = resolved_src.read_text(encoding="utf-8", errors="replace")

        if str(new_name or "").strip():
            return self.save_local_wildcard(new_name, text, overwrite=False)

        entry = self._find_entry_for_path(source[0])
        raw_base = str(entry["name"]) if entry else resolved_src.stem
        try:
            clean_base = self._sanitize_local_name(raw_base)
        except ValueError:
            clean_base = "wildcard"
        base_target = f"{clean_base}_local"
        writable_dir = self.get_writable_dir()
        cand = base_target
        suffix = 2
        while (writable_dir / f"{cand}.txt").exists():
            cand = f"{base_target}_{suffix}"
            suffix += 1
        return self.save_local_wildcard(cand, text, overwrite=False)

    def delete_local_wildcard(self, name: str) -> bool:
        writable_dir = self.get_writable_dir()
        with self._lock:
            source = self._lookup_wildcard(name)
            path = source[0] if source else writable_dir / f"{self._sanitize_local_name(name)}.txt"
            resolved = self._checked_local_target(path, writable_dir)
            if not resolved.is_file():
                return False
            resolved.unlink()
            self._invalidate_index(resolved)
            self.scan(force=True)
            return True

    def resolve_path(self, name: str) -> Optional[Path]:
        source = self._lookup_wildcard(name)
        return _resolve_source_file(*source) if source is not None else None

    def _lookup_wildcard(self, name: str) -> Optional[Tuple[Path, Path]]:
        self.scan()
        cleaned = name.strip().replace("\\", "/")
        if cleaned.startswith("__") and cleaned.endswith("__"):
            cleaned = cleaned[2:-2]
        candidates = [
            cleaned.casefold(),
            f"{cleaned}.txt".casefold(),
        ]
        if cleaned.lower().endswith(".txt"):
            candidates.append(cleaned[:-4].casefold())
        with self._lock:
            for c in candidates:
                if c in self._catalog_cache:
                    return self._catalog_cache[c]
            # Fallback: suffix match (e.g. basename inside nested subfolder)
            needle = "/" + cleaned.casefold()
            for k, p in self._catalog_cache.items():
                if k.endswith(needle):
                    return p
        return None

    def _index_file_for(self, file_path: Path) -> Path:
        digest = hashlib.sha1(str(file_path.resolve()).casefold().encode("utf-8")).hexdigest()[:20]
        return self.index_dir / f"{digest}.lineidx"

    def _ensure_index(self, file_path: Path) -> Tuple[Path, int]:
        with self._lock:
            st = file_path.stat()
            idx_path = self._index_file_for(file_path)
            if idx_path.is_file():
                try:
                    with idx_path.open("rb") as f:
                        header = f.read(_HEADER_SIZE)
                        if len(header) == _HEADER_SIZE:
                            magic, fsize, mtime_ns, line_count = struct.unpack(_HEADER_FMT, header)
                            if magic == _INDEX_MAGIC and fsize == st.st_size and mtime_ns == st.st_mtime_ns:
                                return idx_path, line_count
                except OSError:
                    pass

            tmp_idx = None
            line_count = 0
            try:
                with file_path.open("rb") as src, tempfile.NamedTemporaryFile(
                    dir=self.index_dir, suffix=".tmp", delete=False,
                ) as out:
                    tmp_idx = Path(out.name)
                    out.write(b"\0" * _HEADER_SIZE)
                    chunk_start = line_start = 0
                    seen_content = False
                    for chunk in iter(lambda: src.read(_INDEX_CHUNK_SIZE), b""):
                        start = 0
                        while start < len(chunk):
                            newline = chunk.find(b"\n", start)
                            if not seen_content:
                                end = len(chunk) if newline == -1 else newline
                                content = chunk[start:end].lstrip()
                                if content:
                                    seen_content = True
                                    if not content.startswith(b"#"):
                                        out.write(struct.pack(_OFFSET_FMT, line_start))
                                        line_count += 1
                            if newline == -1:
                                break
                            start = newline + 1
                            line_start = chunk_start + start
                            seen_content = False
                        chunk_start += len(chunk)
                    out.seek(0)
                    out.write(struct.pack(_HEADER_FMT, _INDEX_MAGIC, st.st_size, st.st_mtime_ns, line_count))
                os.replace(tmp_idx, idx_path)
            finally:
                if tmp_idx is not None:
                    tmp_idx.unlink(missing_ok=True)
            return idx_path, line_count

    def get_line_count(self, file_path: Path) -> int:
        _, count = self._ensure_index(file_path)
        return count

    def sample_line(self, file_path: Path, rng: random.Random) -> str:
        with self._lock:
            idx_path, count = self._ensure_index(file_path)
            if count <= 0:
                return ""
            chosen_idx = rng.randrange(count)
            with idx_path.open("rb") as idxf:
                idxf.seek(_HEADER_SIZE + chosen_idx * _OFFSET_SIZE)
                (offset,) = struct.unpack(_OFFSET_FMT, idxf.read(_OFFSET_SIZE))
            with file_path.open("rb") as src:
                src.seek(offset)
                raw = src.readline()
        # Handle UTF-8 with optional BOM, fallback to GBK/latin-1 cleanly
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                text = raw.decode("gb18030")
            except UnicodeDecodeError:
                text = raw.decode("latin-1", errors="ignore")
        return text.strip()

    def _expand_braces(self, text: str, rng: random.Random) -> str:
        """Expand dynamic prompt choice syntax: `{a|b|c}` and `{2$$, $$a|b|c}`."""
        # Resolve innermost `{...}` pairs iteratively so nested choices work cleanly
        pattern = re.compile(r"\{([^{}]+)\}")
        for _ in range(32):
            changed = False

            def _repl(match: re.Match) -> str:
                nonlocal changed
                inner = match.group(1)
                if "|" not in inner and "$$" not in inner:
                    return match.group(0)
                changed = True
                count_min = count_max = 1
                sep = ", "
                body = inner
                if "$$" in inner:
                    parts = inner.split("$$")
                    if len(parts) == 2:
                        count_spec, body = parts
                    elif len(parts) >= 3:
                        count_spec, sep, body = parts[0], parts[1], "$$".join(parts[2:])
                    else:
                        count_spec = "1"
                    count_spec = count_spec.strip()
                    if "-" in count_spec:
                        lo, hi = count_spec.split("-", 1)
                        try:
                            count_min, count_max = int(lo), int(hi)
                        except ValueError:
                            count_min = count_max = 1
                    else:
                        try:
                            count_min = count_max = int(count_spec)
                        except ValueError:
                            count_min = count_max = 1

                options = [opt.strip() for opt in body.split("|") if opt.strip()]
                if not options:
                    return ""
                k = rng.randint(max(1, min(count_min, len(options))), max(1, min(count_max, len(options))))
                if k == 1:
                    return rng.choice(options)
                return sep.join(rng.sample(options, k))

            new_text = pattern.sub(_repl, text)
            text = new_text
            if not changed:
                break
        return text

    def resolve_text(self, template: str, seed: Optional[int] = None, max_depth: int = 8) -> str:
        """Expand `__wildcard__` references and `{a|b|c}` choices deterministically."""
        if not template:
            return ""
        rng = random.Random(seed) if seed is not None else random.Random()
        current = template

        for _ in range(max_depth):
            # 1) Dynamic choices first
            after_braces = self._expand_braces(current, rng)

            # 2) Wildcard tokens
            replaced_any = False

            def _sub_wc(match: re.Match) -> str:
                nonlocal replaced_any
                wc_name = match.group(1)
                path = self.resolve_path(wc_name)
                if path is None:
                    return match.group(0)
                line = self.sample_line(path, rng)
                replaced_any = True
                return line

            after_wc = _WILDCARD_RE.sub(_sub_wc, after_braces)
            if after_wc == current and not replaced_any:
                break
            current = after_wc

        return current.strip()


_default_wildcards: Optional[WildcardEngine] = None


def get_wildcard_engine() -> WildcardEngine:
    global _default_wildcards
    if _default_wildcards is None:
        _default_wildcards = WildcardEngine()
    return _default_wildcards
