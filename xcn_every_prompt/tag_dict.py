"""High-speed SQLite Danbooru / e621 + Chinese translation tag search engine."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import logging
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .config import ConfigManager, get_config_manager
from .resource_files import atomic_write_text

logger = logging.getLogger(__name__)

_HANZI_RE = re.compile(r"[\u4e00-\u9fff]")
_NON_ZH_CJK_RE = re.compile(r"[\u3040-\u30ff\uac00-\ud7af]")
_SCHEMA_VERSION = "3"


def _prefix_upper_bound(prefix: str) -> str:
    """Return the exclusive upper bound string for a B-Tree prefix range scan."""
    if not prefix:
        return "\uffff"
    return prefix[:-1] + chr(ord(prefix[-1]) + 1)


def _fts5_trigram_query(raw: str) -> str:
    escaped = raw.replace('"', '""')
    return f'"{escaped}"'


def _find_col(headers: List[str], aliases: tuple[str, ...]) -> int:
    for alias in aliases:
        if alias in headers:
            return headers.index(alias)
    return -1


_TAG_ALIASES = ("tag", "title", "name", "en", "tag_name")
_CAT_ALIASES = ("category", "cat", "type")
_ALIAS_ALIASES = ("aliases", "alias")
_ZH_ALIASES = ("zh", "cn", "zh_cn", "zh-cn", "translation", "translations", "chinese")
_COUNT_ALIASES = ("count", "post_count", "posts")
_NOTES_ALIASES = ("notes", "note", "desc", "description")
_WIKI_TEXT_ALIASES = ("danbooru_text", "wiki", "wiki_text", "wiki_body", "body", "description")
_WIKI_URL_ALIASES = ("danbooru_url", "wiki_url", "url")
_WIKI_TR_ALIASES = ("danbooru_translation", "other_names", "translations", "zh")


_INVALID_WIKI_PREFIXES = (
    "none(404)",
    "none(no description",
    "none(http",
    "none(request error",
    "none(parse error",
    "none(unknown error",
)

CATEGORY_NAMES: Dict[int, str] = {
    0: "general",
    1: "artist",
    3: "copyright",
    4: "character",
    5: "meta",
    9: "rating",
}

CATEGORY_NAME_TO_ID: Dict[str, int] = {v: k for k, v in CATEGORY_NAMES.items()}


class TagDictionary:
    """Indexes local Danbooru CSVs + Chinese translations into a rebuildable SQLite cache.

    User custom tags live as the primary source of truth in `resources/tags/custom_tags.csv`,
    completely decoupled from the rebuildable `runtime/cache/tag_index.db` index cache.
    """

    _CUSTOM_CSV_HEADER = ("name", "category", "post_count", "aliases", "zh", "updated_at")

    def __init__(
        self,
        config_manager: Optional[ConfigManager] = None,
        index_db_path: Optional[Path] = None,
        custom_tags_path: Optional[Path] = None,
    ):
        self.config_manager = config_manager or get_config_manager()
        self.db_path = Path(index_db_path) if index_db_path else self.config_manager.tag_index_db_path
        self.custom_tags_path = Path(custom_tags_path) if custom_tags_path else self.config_manager.custom_tags_file
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.custom_tags_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._ready = False
        self._custom_file_sig: Optional[Tuple[int, int]] = None
        self._init_schema()
        self.ensure_custom_tags_file()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            existing_tables = {
                r["name"]
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            had_custom_without_override = (
                "custom_tags" in existing_tables and "overridden_base_tags" not in existing_tables
            )
            ver_row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
            needs_reset = not ver_row or ver_row["value"] != _SCHEMA_VERSION
            if needs_reset:
                conn.executescript(
                    """
                    DROP TABLE IF EXISTS tags_fts;
                    DROP TABLE IF EXISTS tags;
                    DROP TABLE IF EXISTS tag_details;
                    DROP TABLE IF EXISTS overridden_base_tags;
                    DELETE FROM meta WHERE key = 'sources_sig';
                    """
                )
            elif had_custom_without_override:
                # Legacy cache DB missing overridden_base_tags: force base rebuild before custom tag deletes
                conn.execute("DELETE FROM meta WHERE key = 'sources_sig'")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS tags (
                    name TEXT PRIMARY KEY,
                    name_spaced TEXT NOT NULL,
                    category INTEGER NOT NULL DEFAULT 0,
                    post_count INTEGER NOT NULL DEFAULT 0,
                    aliases TEXT NOT NULL DEFAULT '',
                    zh TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_tags_count ON tags(post_count DESC);
                CREATE INDEX IF NOT EXISTS idx_tags_cat_count ON tags(category, post_count DESC);
                CREATE INDEX IF NOT EXISTS idx_tags_spaced ON tags(name_spaced);
                CREATE INDEX IF NOT EXISTS idx_tags_zh ON tags(zh);
                CREATE TABLE IF NOT EXISTS tag_details (
                    name TEXT PRIMARY KEY,
                    notes TEXT NOT NULL DEFAULT '',
                    wiki_text TEXT NOT NULL DEFAULT '',
                    wiki_url TEXT NOT NULL DEFAULT ''
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS tags_fts USING fts5(
                    name,
                    aliases,
                    zh,
                    content='tags',
                    content_rowid='rowid',
                    tokenize='trigram'
                );
                CREATE TABLE IF NOT EXISTS custom_tags (
                    name TEXT PRIMARY KEY,
                    name_spaced TEXT NOT NULL,
                    category INTEGER NOT NULL DEFAULT 0,
                    post_count INTEGER NOT NULL DEFAULT 1000,
                    aliases TEXT NOT NULL DEFAULT '',
                    zh TEXT NOT NULL DEFAULT '',
                    updated_at REAL NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS overridden_base_tags (
                    name TEXT PRIMARY KEY,
                    name_spaced TEXT NOT NULL,
                    category INTEGER NOT NULL,
                    post_count INTEGER NOT NULL,
                    aliases TEXT NOT NULL,
                    zh TEXT NOT NULL
                );
                """
            )
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)", (_SCHEMA_VERSION,))

    def _custom_file_stat_sig(self) -> Optional[Tuple[int, int]]:
        try:
            st = self.custom_tags_path.stat()
            return (st.st_size, st.st_mtime_ns)
        except OSError:
            return None

    def _write_custom_tags_file_locked(self, conn: sqlite3.Connection, *, mark_overlay_applied: bool = False) -> None:
        rows = conn.execute(
            """
            SELECT name, category, post_count, aliases, zh, updated_at
            FROM custom_tags
            ORDER BY name ASC
            """
        ).fetchall()
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(self._CUSTOM_CSV_HEADER)
        for r in rows:
            writer.writerow([
                r["name"],
                int(r["category"]),
                int(r["post_count"]),
                str(r["aliases"] or ""),
                str(r["zh"] or ""),
                float(r["updated_at"] or 0.0),
            ])
        atomic_write_text(self.custom_tags_path, buf.getvalue(), encoding="utf-8-sig")
        self._custom_file_sig = self._custom_file_stat_sig()
        if mark_overlay_applied and self._custom_file_sig is not None:
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('custom_tags_overlay_sig', ?)",
                (f"{self._custom_file_sig[0]}:{self._custom_file_sig[1]}",),
            )

    def _read_custom_tags_csv(self) -> List[Tuple[str, str, int, int, str, str, float]]:
        if not self.custom_tags_path.is_file():
            return []
        encoding, errors = self._csv_encoding(self.custom_tags_path)
        items: Dict[str, Tuple[str, str, int, int, str, str, float]] = {}
        with self.custom_tags_path.open("r", encoding=encoding, errors=errors, newline="") as f:
            reader = csv.reader(f, strict=True)
            first_row = next(reader, None)
            if not first_row:
                return []
            headers = [c.strip().lower().replace(" ", "_") for c in first_row]
            name_idx = _find_col(headers, _TAG_ALIASES)
            if name_idx >= 0:
                cat_idx = _find_col(headers, _CAT_ALIASES)
                cnt_idx = _find_col(headers, _COUNT_ALIASES)
                ali_idx = _find_col(headers, _ALIAS_ALIASES)
                zh_idx = _find_col(headers, _ZH_ALIASES)
                upd_idx = headers.index("updated_at") if "updated_at" in headers else -1
                row_iter = reader
            else:
                name_idx, cat_idx, cnt_idx, ali_idx, zh_idx, upd_idx = 0, 1, 2, 3, 4, 5
                row_iter = [first_row, *reader]

            for row in row_iter:
                if not row or len(row) <= name_idx:
                    continue
                cname = self._canonical_tag_name(row[name_idx])
                if not cname:
                    continue
                cat = self._normalize_category(row[cat_idx]) if 0 <= cat_idx < len(row) else 0
                cnt = 1000
                if 0 <= cnt_idx < len(row) and str(row[cnt_idx]).strip():
                    try:
                        cnt = max(0, int(row[cnt_idx]))
                    except (TypeError, ValueError):
                        cnt = 1000
                aliases = str(row[ali_idx] or "").strip().lower() if 0 <= ali_idx < len(row) else ""
                zh = str(row[zh_idx] or "").strip() if 0 <= zh_idx < len(row) else ""
                upd = 0.0
                if 0 <= upd_idx < len(row) and str(row[upd_idx]).strip():
                    try:
                        upd = float(row[upd_idx])
                    except (TypeError, ValueError):
                        upd = 0.0
                items[cname] = (cname, cname.replace("_", " "), cat, cnt, aliases, zh, upd)
        return list(items.values())

    def ensure_custom_tags_file(self) -> Path:
        """Ensure `resources/tags/custom_tags.csv` exists and sync with SQLite custom_tags."""
        with self._lock, self._connect() as conn:
            if not self.custom_tags_path.is_file():
                # Lossless migration: export any existing SQLite custom_tags rows into custom_tags.csv
                self._write_custom_tags_file_locked(conn)
            else:
                has_tags = conn.execute("SELECT COUNT(*) FROM tags").fetchone()[0] > 0
                self._sync_custom_tags_from_file_locked(conn, apply_overlay=has_tags)
        return self.custom_tags_path

    def _sync_custom_tags_from_file_locked(
        self,
        conn: sqlite3.Connection,
        *,
        apply_overlay: bool = True,
        strict_read: bool = False,
    ) -> bool:
        sig = self._custom_file_stat_sig()
        if sig is None:
            return False
        sig_str = f"{sig[0]}:{sig[1]}"
        db_custom_cnt = conn.execute("SELECT COUNT(*) FROM custom_tags").fetchone()[0]
        overlay_row = conn.execute("SELECT value FROM meta WHERE key = 'custom_tags_overlay_sig'").fetchone()
        overlay_applied_for_sig = bool(overlay_row and overlay_row["value"] == sig_str)
        if (
            self._custom_file_sig == sig
            and (db_custom_cnt > 0 or sig[0] <= 64)
            and (not apply_overlay or overlay_applied_for_sig)
        ):
            return False

        try:
            records = self._read_custom_tags_csv()
        except Exception as exc:
            logger.warning("Keeping existing custom_tags mirror after CSV read error (%s): %s", self.custom_tags_path, exc)
            if strict_read:
                raise RuntimeError(f"无法读取 custom_tags.csv，已取消写入以避免覆盖原文件: {exc}") from exc
            return False

        existing_rows = {
            r["name"]: (
                r["name"],
                r["name_spaced"],
                int(r["category"]),
                int(r["post_count"]),
                str(r["aliases"] or ""),
                str(r["zh"] or ""),
                float(r["updated_at"] or 0.0),
            )
            for r in conn.execute("SELECT * FROM custom_tags").fetchall()
        }
        incoming_map = {rec[0]: rec for rec in records}
        data_changed = incoming_map != existing_rows
        if not data_changed and (not apply_overlay or overlay_applied_for_sig):
            self._custom_file_sig = sig
            return False

        removed = set(existing_rows.keys()) - set(incoming_map.keys())
        added = set(incoming_map.keys()) - set(existing_rows.keys())

        if apply_overlay and added:
            for cname in added:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO overridden_base_tags
                    SELECT * FROM tags WHERE name = ?
                    AND NOT EXISTS (SELECT 1 FROM custom_tags WHERE name = ?)
                    """,
                    (cname, cname),
                )

        if data_changed:
            conn.execute("DELETE FROM custom_tags")
            if records:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO custom_tags(name, name_spaced, category, post_count, aliases, zh, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    records,
                )

        if apply_overlay:
            has_tags = conn.execute("SELECT COUNT(*) FROM tags").fetchone()[0] > 0
            if removed:
                for cname in removed:
                    conn.execute("DELETE FROM tags WHERE name = ?", (cname,))
                    conn.execute("INSERT OR REPLACE INTO tags SELECT * FROM overridden_base_tags WHERE name = ?", (cname,))
                    conn.execute("DELETE FROM overridden_base_tags WHERE name = ?", (cname,))
            # Also restore any base tag whose custom entry was removed while overlay was deferred
            stale_overridden = conn.execute(
                """
                SELECT o.name FROM overridden_base_tags o
                LEFT JOIN custom_tags c ON c.name = o.name
                WHERE c.name IS NULL
                """
            ).fetchall()
            for r in stale_overridden:
                cname = r["name"]
                conn.execute("DELETE FROM tags WHERE name = ?", (cname,))
                conn.execute("INSERT OR REPLACE INTO tags SELECT * FROM overridden_base_tags WHERE name = ?", (cname,))
                conn.execute("DELETE FROM overridden_base_tags WHERE name = ?", (cname,))
            if records and (has_tags or added or not overlay_applied_for_sig):
                self._apply_custom_tag_overlay(conn, None)
            if removed or stale_overridden or records or not overlay_applied_for_sig:
                conn.execute("INSERT INTO tags_fts(tags_fts) VALUES ('rebuild')")
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('custom_tags_overlay_sig', ?)", (sig_str,))

        self._custom_file_sig = sig
        return True

    def _compute_sources_signature(self, sources: Dict[str, List[Path]]) -> str:
        sig_items = []
        for group in ("main", "translations", "rich", "wiki"):
            for p in sources.get(group, []):
                try:
                    st = p.stat()
                    sig_items.append([group, str(p), st.st_size, st.st_mtime_ns])
                except OSError:
                    continue
        raw = json.dumps(sig_items, sort_keys=True)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def ensure_built(self, force: bool = False) -> Dict[str, Any]:
        with self._lock:
            sources = self.config_manager.get_tag_csv_sources()
            sig = self._compute_sources_signature(sources)
            with self._connect() as conn:
                row = conn.execute("SELECT value FROM meta WHERE key = 'sources_sig'").fetchone()
                cnt = conn.execute("SELECT COUNT(*) FROM tags").fetchone()[0]
                if not force and row and row["value"] == sig and cnt > 0:
                    self._sync_custom_tags_from_file_locked(conn, apply_overlay=True)
                    cnt = conn.execute("SELECT COUNT(*) FROM tags").fetchone()[0]
                    self._ready = True
                    return {
                        "rebuilt": False,
                        "count": cnt,
                        "sources": {k: [str(p) for p in v] for k, v in sources.items()},
                    }

            try:
                return self.rebuild(sources=sources, signature=sig)
            except OSError:
                if not force and cnt > 0:
                    logger.warning("Keeping existing tag dictionary index (%d tags) after transient CSV read error", cnt)
                    return {
                        "rebuilt": False,
                        "count": cnt,
                        "sources": {k: [str(p) for p in v] for k, v in sources.items()},
                    }
                raise

    def rebuild(
        self,
        *,
        sources: Optional[Dict[str, List[Path]]] = None,
        signature: Optional[str] = None,
        min_tags_guard: int = 0,
    ) -> Dict[str, Any]:
        with self._lock:
            if sources is None:
                sources = self.config_manager.get_tag_csv_sources()
            if signature is None:
                signature = self._compute_sources_signature(sources)

            # 1) Load legacy 2-col translations into memory dict
            zh_map: Dict[str, str] = {}
            for tf in sources.get("translations", []):
                self._read_translation_csv(tf, zh_map)

            # 2) Accumulate tags by canonical underscore key from main EN CSVs (e.g., dbr-e621-lists-archive)
            tag_records: Dict[str, List[Any]] = {}
            for mf in sources.get("main", []):
                self._read_main_csv(mf, tag_records, zh_map)

            # 3) Ingest rich ZH+aliases+notes CSVs (e.g., amenorira/danbooru-tags-data-zh) with high zh priority
            for rf in sources.get("rich", []):
                self._read_rich_zh_csv(rf, tag_records)

            # 4) Ingest Wiki CSVs (e.g., datasets_danbooru_tag_wiki) for wiki_text, wiki_url, and fallback CJK aliases
            for wf in sources.get("wiki", []):
                self._read_wiki_csv(wf, tag_records)

            # 5) Ensure translation-only tags also exist in index if main/rich CSVs were absent
            for tag_key, zh_text in zh_map.items():
                if tag_key not in tag_records:
                    tag_records[tag_key] = [tag_key, tag_key.replace("_", " "), 0, 1, "", zh_text, "", "", ""]

            if min_tags_guard > 0 and len(tag_records) < min_tags_guard:
                raise ValueError(
                    f"新词库解析结果异常偏少（仅 {len(tag_records)} 条，低于安全阈值 {min_tags_guard} 条），已阻止写入并触发回退"
                )

            with self._connect() as conn:
                self._sync_custom_tags_from_file_locked(conn, apply_overlay=False)
                conn.execute("DELETE FROM overridden_base_tags")
                conn.execute("DELETE FROM tags")
                conn.execute("DELETE FROM tag_details")
                if tag_records:
                    conn.executemany(
                        """
                        INSERT OR REPLACE INTO tags(name, name_spaced, category, post_count, aliases, zh)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (rec[:6] for rec in tag_records.values()),
                    )
                    detail_rows = [
                        (rec[0], rec[6], rec[7], rec[8])
                        for rec in tag_records.values()
                        if rec[6] or rec[7] or rec[8]
                    ]
                    if detail_rows:
                        conn.executemany(
                            """
                            INSERT OR REPLACE INTO tag_details(name, notes, wiki_text, wiki_url)
                            VALUES (?, ?, ?, ?)
                            """,
                            detail_rows,
                        )
                conn.execute(
                    """
                    INSERT INTO overridden_base_tags
                    SELECT t.* FROM tags t JOIN custom_tags c ON c.name = t.name
                    """
                )
                self._apply_custom_tag_overlay(conn)
                conn.execute("INSERT INTO tags_fts(tags_fts) VALUES ('rebuild')")
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('sources_sig', ?)", (signature,))
                cur_custom_sig = self._custom_file_stat_sig()
                if cur_custom_sig is not None:
                    conn.execute(
                        "INSERT OR REPLACE INTO meta(key, value) VALUES ('custom_tags_overlay_sig', ?)",
                        (f"{cur_custom_sig[0]}:{cur_custom_sig[1]}",),
                    )
                conn.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES ('sources_json', ?)",
                    (json.dumps({k: [str(p) for p in v] for k, v in sources.items()}, ensure_ascii=False),),
                )
                cnt = conn.execute("SELECT COUNT(*) FROM tags").fetchone()[0]
                zh_cnt = conn.execute("SELECT COUNT(*) FROM tags WHERE zh != ''").fetchone()[0]
                custom_count = conn.execute("SELECT COUNT(*) FROM custom_tags").fetchone()[0]

            self._ready = True
            return {
                "rebuilt": True,
                "count": cnt,
                "zh_count": zh_cnt,
                "custom_tags_count": custom_count,
                "sources": {k: [str(p) for p in v] for k, v in sources.items()},
            }

    @staticmethod
    def _csv_encoding(path: Path) -> tuple[str, str]:
        # Check decoding before ingestion so a failed attempt cannot leave partially merged rows.
        for encoding in ("utf-8-sig", "gb18030"):
            try:
                with path.open("r", encoding=encoding) as f:
                    while f.read(64 * 1024):
                        pass
            except UnicodeDecodeError:
                continue
            if encoding != "utf-8-sig":
                logger.warning("Tag CSV %s is using GB18030 after UTF-8 decoding failed", path.name)
            return encoding, "strict"
        logger.warning("Tag CSV %s is using UTF-8 with replacement characters", path.name)
        return "utf-8", "replace"

    @staticmethod
    def _read_translation_csv(path: Path, zh_map: Dict[str, str]) -> None:
        try:
            encoding, errors = TagDictionary._csv_encoding(path)
            with path.open("r", encoding=encoding, errors=errors, newline="") as f:
                reader = csv.reader(f, strict=True)
                for row in reader:
                    if len(row) < 2:
                        continue
                    en = row[0].strip().lower().replace(" ", "_")
                    zh = row[1].strip()
                    if not en or not zh or en in ("tag", "name", "en"):
                        continue
                    if en in zh_map:
                        if zh not in zh_map[en]:
                            zh_map[en] = f"{zh_map[en]} / {zh}"
                    else:
                        zh_map[en] = zh
        except (csv.Error, UnicodeError) as exc:
            logger.warning("Skipping remaining rows in tag CSV %s: %s", path.name, exc)
        except OSError as exc:
            logger.warning("Failed reading translation CSV %s: %s", path, exc)
            raise OSError(f"无法读取翻译词典文件 {path.name}: {exc}") from exc

    @staticmethod
    def _read_main_csv(path: Path, tag_records: Dict[str, List[Any]], zh_map: Dict[str, str]) -> None:
        try:
            encoding, errors = TagDictionary._csv_encoding(path)
            with path.open("r", encoding=encoding, errors=errors, newline="") as f:
                reader = csv.reader(f, strict=True)
                first_row = next(reader, None)
                if not first_row:
                    return

                headers = [c.strip().lower().replace(" ", "_") for c in first_row]
                # Detect rich ZH format: tag,category,aliases,zh,count,notes (or column aliases)
                if _find_col(headers, _TAG_ALIASES) >= 0 and _find_col(headers, _ZH_ALIASES) >= 0 and (
                    _find_col(headers, _CAT_ALIASES) >= 0 or _find_col(headers, _NOTES_ALIASES) >= 0
                ):
                    TagDictionary._ingest_rich_zh_rows(headers, reader, tag_records)
                    return

                # Detect Wiki format: danbooru_text/wiki/wiki_body + tag/title
                if _find_col(headers, _TAG_ALIASES) >= 0 and (
                    _find_col(headers, _WIKI_TEXT_ALIASES) >= 0 or _find_col(headers, _WIKI_TR_ALIASES) >= 0
                ):
                    TagDictionary._ingest_wiki_rows(headers, reader, tag_records)
                    return

                # Detect WD14 CSV format: tag_id,name,category,count
                if "name" in headers and "category" in headers:
                    name_idx = headers.index("name")
                    cat_idx = headers.index("category")
                    cnt_idx = headers.index("count") if "count" in headers else -1
                    for row in reader:
                        if len(row) <= max(name_idx, cat_idx):
                            continue
                        name = row[name_idx].strip().lower().replace(" ", "_")
                        if not name:
                            continue
                        try:
                            cat = int(row[cat_idx])
                        except (ValueError, TypeError):
                            cat = 0
                        try:
                            cnt = int(row[cnt_idx]) if cnt_idx >= 0 and cnt_idx < len(row) else 10
                        except (ValueError, TypeError):
                            cnt = 10
                        _merge_tag_record(tag_records, name, cat, cnt, "", zh_map.get(name, ""))
                    return

                # Standard Danbooru CSV (no header): tag,category,post_count,aliases
                def _ingest_danbooru_row(row: List[str]):
                    if not row:
                        return
                    name = row[0].strip().lower().replace(" ", "_")
                    if not name:
                        return
                    cat = 0
                    cnt = 0
                    aliases = ""
                    if len(row) >= 2:
                        try:
                            cat = int(row[1])
                        except (ValueError, TypeError):
                            # Character list CSVs like wai_characters may have (name, zh/series)
                            cat = 4 if "character" in path.name.lower() else 0
                    if len(row) >= 3:
                        try:
                            cnt = int(row[2])
                        except (ValueError, TypeError):
                            cnt = 0
                    if len(row) >= 4:
                        aliases = row[3].strip().lower()
                    _merge_tag_record(tag_records, name, cat, cnt, aliases, zh_map.get(name, ""))

                _ingest_danbooru_row(first_row)
                for row in reader:
                    _ingest_danbooru_row(row)
        except (csv.Error, UnicodeError) as exc:
            logger.warning("Skipping remaining rows in tag CSV %s: %s", path.name, exc)
        except OSError as exc:
            logger.warning("Failed reading tag CSV %s: %s", path, exc)
            raise OSError(f"无法读取词典文件 {path.name}: {exc}") from exc

    @staticmethod
    def _ingest_rich_zh_rows(headers: List[str], reader: Any, tag_records: Dict[str, List[Any]]) -> None:
        tag_idx = _find_col(headers, _TAG_ALIASES)
        if tag_idx < 0:
            return
        cat_idx = _find_col(headers, _CAT_ALIASES)
        ali_idx = _find_col(headers, _ALIAS_ALIASES)
        zh_idx = _find_col(headers, _ZH_ALIASES)
        cnt_idx = _find_col(headers, _COUNT_ALIASES)
        notes_idx = _find_col(headers, _NOTES_ALIASES)

        for row in reader:
            if len(row) <= tag_idx:
                continue
            name = row[tag_idx].strip().lower().replace(" ", "_")
            if not name:
                continue
            cat = 0
            if 0 <= cat_idx < len(row):
                try:
                    cat = int(row[cat_idx])
                except (ValueError, TypeError):
                    cat = 0
            cnt = 0
            if 0 <= cnt_idx < len(row):
                try:
                    cnt = int(row[cnt_idx])
                except (ValueError, TypeError):
                    cnt = 0
            raw_aliases = row[ali_idx].strip() if 0 <= ali_idx < len(row) else ""
            # amenorira uses `|` as alias separator; normalize to comma-separated tokens
            aliases = ",".join(tok.strip().lower() for tok in raw_aliases.replace("|", ",").split(",") if tok.strip())
            zh = row[zh_idx].strip() if 0 <= zh_idx < len(row) else ""
            # Skip non-translated identity labels for artists (e.g., zh == tag name)
            if zh and zh.lower().replace(" ", "_") == name:
                zh = ""
            notes = row[notes_idx].strip() if 0 <= notes_idx < len(row) else ""
            _merge_tag_record(
                tag_records,
                name,
                cat,
                cnt,
                aliases,
                zh,
                notes=notes,
                prefer_zh=True,
            )

    @staticmethod
    def _read_rich_zh_csv(path: Path, tag_records: Dict[str, List[Any]]) -> None:
        try:
            encoding, errors = TagDictionary._csv_encoding(path)
            with path.open("r", encoding=encoding, errors=errors, newline="") as f:
                reader = csv.reader(f, strict=True)
                first_row = next(reader, None)
                if not first_row:
                    return
                headers = [c.strip().lower().replace(" ", "_") for c in first_row]
                if _find_col(headers, _TAG_ALIASES) >= 0 and _find_col(headers, _ZH_ALIASES) >= 0:
                    TagDictionary._ingest_rich_zh_rows(headers, reader, tag_records)
        except (csv.Error, UnicodeError) as exc:
            logger.warning("Skipping remaining rows in rich ZH CSV %s: %s", path.name, exc)
        except OSError as exc:
            logger.warning("Failed reading rich ZH CSV %s: %s", path, exc)
            raise OSError(f"无法读取中文词典文件 {path.name}: {exc}") from exc

    @staticmethod
    def _ingest_wiki_rows(headers: List[str], reader: Any, tag_records: Dict[str, List[Any]]) -> None:
        tag_idx = _find_col(headers, _TAG_ALIASES)
        if tag_idx < 0:
            return
        text_idx = _find_col(headers, _WIKI_TEXT_ALIASES)
        url_idx = _find_col(headers, _WIKI_URL_ALIASES)
        tr_idx = _find_col(headers, _WIKI_TR_ALIASES)

        for row in reader:
            if len(row) <= tag_idx:
                continue
            name = row[tag_idx].strip().lower().replace(" ", "_")
            if not name:
                continue

            wiki_text = ""
            if 0 <= text_idx < len(row):
                raw_text = row[text_idx].strip()
                low_text = raw_text.lower()
                if raw_text and not any(low_text.startswith(p) for p in _INVALID_WIKI_PREFIXES):
                    wiki_text = raw_text[:1200]

            wiki_url = ""
            if 0 <= url_idx < len(row):
                cand_url = row[url_idx].strip()
                if cand_url.startswith(("https://", "http://")):
                    wiki_url = cand_url

            zh_aliases: List[str] = []
            if 0 <= tr_idx < len(row):
                raw_tr = row[tr_idx].strip()
                if raw_tr and raw_tr.lower() != "none":
                    for tok in raw_tr.split(","):
                        t = tok.strip()
                        if t and _HANZI_RE.search(t) and not _NON_ZH_CJK_RE.search(t):
                            if t not in zh_aliases:
                                zh_aliases.append(t)
                                if len(zh_aliases) >= 6:
                                    break

            if not wiki_text and not wiki_url and not zh_aliases:
                continue
            # Only enrich existing tags or tags with valid wiki/alias info; never overwrite clean amenorira zh
            fallback_zh = " / ".join(zh_aliases[:2]) if zh_aliases else ""
            alias_str = ",".join(t.lower() for t in zh_aliases)
            if name in tag_records:
                _merge_tag_record(
                    tag_records,
                    name,
                    0,
                    0,
                    alias_str,
                    fallback_zh,
                    wiki_text=wiki_text,
                    wiki_url=wiki_url,
                    prefer_zh=False,
                )
            elif wiki_text or fallback_zh:
                _merge_tag_record(
                    tag_records,
                    name,
                    0,
                    1,
                    alias_str,
                    fallback_zh,
                    wiki_text=wiki_text,
                    wiki_url=wiki_url,
                    prefer_zh=False,
                )

    @staticmethod
    def _read_wiki_csv(path: Path, tag_records: Dict[str, List[Any]]) -> None:
        try:
            try:
                csv.field_size_limit(10 * 1024 * 1024)
            except Exception:
                pass
            encoding, errors = TagDictionary._csv_encoding(path)
            with path.open("r", encoding=encoding, errors=errors, newline="") as f:
                reader = csv.reader(f)
                first_row = next(reader, None)
                if not first_row:
                    return
                headers = [c.strip().lower().replace(" ", "_") for c in first_row]
                if _find_col(headers, _TAG_ALIASES) >= 0:
                    TagDictionary._ingest_wiki_rows(headers, reader, tag_records)
        except (csv.Error, UnicodeError) as exc:
            logger.warning("Skipping remaining rows in wiki CSV %s: %s", path.name, exc)
        except OSError as exc:
            logger.warning("Failed reading wiki CSV %s: %s", path, exc)
            raise OSError(f"无法读取 Wiki 词典文件 {path.name}: {exc}") from exc

    def search(
        self,
        query: str,
        *,
        category: str = "all",
        limit: int = 30,
    ) -> List[Dict[str, Any]]:
        if not self._ready:
            self.ensure_built()
        else:
            with self._lock, self._connect() as sync_conn:
                self._sync_custom_tags_from_file_locked(sync_conn, apply_overlay=True)

        q_raw = (query or "").strip()
        is_artist_trigger = q_raw.startswith("@")
        if is_artist_trigger:
            q_raw = q_raw[1:].strip()
            category = "artist"

        q_low = q_raw.lower()
        q_under = q_low.replace(" ", "_")
        q_space = q_low.replace("_", " ")
        cat_id = CATEGORY_NAME_TO_ID.get(category.lower()) if category and category != "all" else None

        with self._connect() as conn:
            params: List[Any] = []
            cat_sql = ""
            if cat_id is not None:
                cat_sql = "AND category = ?"
                params.append(cat_id)

            lim = int(limit)

            def _hydrate(raw_rows: List[sqlite3.Row]) -> List[Dict[str, Any]]:
                if not raw_rows:
                    return []
                names = [r["name"] for r in raw_rows]
                ph = ",".join("?" for _ in names)
                det_rows = conn.execute(
                    f"SELECT name, notes, wiki_text, wiki_url FROM tag_details WHERE name IN ({ph})",
                    names,
                ).fetchall()
                det_map = {d["name"]: d for d in det_rows}
                return [
                    self._format_row(r, detail=det_map.get(r["name"]), force_artist_prefix=is_artist_trigger)
                    for r in raw_rows
                ]

            if not q_low:
                rows = conn.execute(
                    f"SELECT * FROM tags WHERE 1=1 {cat_sql} ORDER BY post_count DESC LIMIT ?",
                    [*params, lim],
                ).fetchall()
                return _hydrate(rows)

            # Detect if query contains non-ASCII (e.g., Chinese translation reverse lookup)
            has_cjk = any(ord(ch) > 127 for ch in q_low)
            if has_cjk:
                zh_hi = _prefix_upper_bound(q_low)
                # 1) Fast B-Tree prefix lookup on idx_tags_zh (< 1ms)
                rows = list(
                    conn.execute(
                        f"""
                        SELECT * FROM tags
                        WHERE (zh >= ? AND zh < ?) {cat_sql}
                        ORDER BY CASE WHEN zh = ? THEN 0 ELSE 1 END, post_count DESC
                        LIMIT ?
                        """,
                        [q_low, zh_hi, *params, q_low, lim],
                    ).fetchall()
                )
                if len(rows) < lim:
                    existing = {r["name"] for r in rows}
                    if len(q_low) >= 3:
                        # 2a) Fast FTS5 trigram match on zh / aliases / name (< 3ms)
                        fts_q = _fts5_trigram_query(q_low)
                        cat_t_sql = "AND t.category = ?" if cat_id is not None else ""
                        more = conn.execute(
                            f"""
                            SELECT t.* FROM tags_fts f
                            JOIN tags t ON t.rowid = f.rowid
                            WHERE tags_fts MATCH ? {cat_t_sql}
                            ORDER BY CASE WHEN t.zh = ? THEN 0 WHEN t.zh LIKE ? THEN 1 ELSE 2 END, t.post_count DESC
                            LIMIT ?
                            """,
                            [fts_q, *params, q_low, f"{q_low}%", lim * 3],
                        ).fetchall()
                    else:
                        # 2b) Short 1-2 char CJK fallback on skinny tags table
                        like_zh = f"%{q_low}%"
                        more = conn.execute(
                            f"""
                            SELECT * FROM tags
                            WHERE (zh LIKE ? OR aliases LIKE ? OR name_spaced LIKE ?) {cat_sql}
                            ORDER BY CASE WHEN zh = ? THEN 0 WHEN zh LIKE ? THEN 1 ELSE 2 END, post_count DESC
                            LIMIT ?
                            """,
                            [like_zh, like_zh, like_zh, *params, q_low, f"{q_low}%", lim * 2],
                        ).fetchall()
                    for r in more:
                        if r["name"] not in existing:
                            rows.append(r)
                            existing.add(r["name"])
                            if len(rows) >= lim:
                                break
                return _hydrate(rows)

            # Fast B-Tree range prefix search on PRIMARY KEY (name) and idx_tags_spaced (< 1ms)
            hi_under = _prefix_upper_bound(q_under)
            hi_space = _prefix_upper_bound(q_space)
            p_rows = conn.execute(
                f"""
                SELECT * FROM tags
                WHERE (name >= ? AND name < ?) {cat_sql}
                ORDER BY CASE WHEN name = ? THEN 0 ELSE 1 END, post_count DESC
                LIMIT ?
                """,
                [q_under, hi_under, *params, q_under, lim],
            ).fetchall()
            rows = list(p_rows)
            existing_names = {r["name"] for r in rows}

            if q_space != q_under and len(rows) < lim:
                sp_rows = conn.execute(
                    f"""
                    SELECT * FROM tags
                    WHERE (name_spaced >= ? AND name_spaced < ?) {cat_sql}
                    ORDER BY CASE WHEN name_spaced = ? THEN 0 ELSE 1 END, post_count DESC
                    LIMIT ?
                    """,
                    [q_space, hi_space, *params, q_space, lim],
                ).fetchall()
                for r in sp_rows:
                    if r["name"] not in existing_names:
                        rows.append(r)
                        existing_names.add(r["name"])
                        if len(rows) >= lim:
                            break

            if len(rows) < lim and (len(q_under) >= 3 or not rows):
                if len(q_under) >= 3:
                    # Fast FTS5 trigram match on name / aliases (< 3ms)
                    fts_q = _fts5_trigram_query(q_under)
                    cat_t_sql = "AND t.category = ?" if cat_id is not None else ""
                    more = conn.execute(
                        f"""
                        SELECT t.* FROM tags_fts f
                        JOIN tags t ON t.rowid = f.rowid
                        WHERE tags_fts MATCH ? {cat_t_sql}
                        ORDER BY t.post_count DESC
                        LIMIT ?
                        """,
                        [fts_q, *params, lim * 3],
                    ).fetchall()
                else:
                    sub_pat = f"%{q_under}%"
                    sub_space = f"%{q_space}%"
                    more = conn.execute(
                        f"""
                        SELECT * FROM tags
                        WHERE (name LIKE ? OR name_spaced LIKE ? OR aliases LIKE ?) {cat_sql}
                        ORDER BY post_count DESC
                        LIMIT ?
                        """,
                        [sub_pat, sub_space, sub_pat, *params, lim * 2],
                    ).fetchall()
                for r in more:
                    if r["name"] not in existing_names:
                        rows.append(r)
                        existing_names.add(r["name"])
                        if len(rows) >= lim:
                            break

            return _hydrate(rows)

    @staticmethod
    def _canonical_tag_name(raw_name: str) -> str:
        s = str(raw_name or "").strip()
        if s.startswith("@"):
            s = s[1:].strip()
        return s.lower().replace(" ", "_")

    @staticmethod
    def _normalize_category(category: Any) -> int:
        if isinstance(category, str):
            low = category.strip().lower()
            if low in CATEGORY_NAME_TO_ID:
                return CATEGORY_NAME_TO_ID[low]
        try:
            return int(category)
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _format_row(
        row: sqlite3.Row,
        *,
        detail: Optional[sqlite3.Row] = None,
        force_artist_prefix: bool = False,
    ) -> Dict[str, Any]:
        cat = int(row["category"])
        notes = str(detail["notes"] or "") if detail is not None else ""
        wiki_text = str(detail["wiki_text"] or "") if detail is not None else ""
        wiki_url = str(detail["wiki_url"] or "") if detail is not None else ""
        return {
            "name": row["name"],
            "display": row["name_spaced"],
            "category": cat,
            "category_name": CATEGORY_NAMES.get(cat, "general"),
            "post_count": int(row["post_count"]),
            "aliases": row["aliases"],
            "zh": row["zh"],
            "notes": notes,
            "wiki_text": wiki_text[:600] if len(wiki_text) > 600 else wiki_text,
            "wiki_url": wiki_url,
            "artist_prefix": force_artist_prefix or cat == 1,
        }

    @classmethod
    def _format_custom_row(cls, row: sqlite3.Row) -> Dict[str, Any]:
        out = cls._format_row(row)
        out["updated_at"] = float(row["updated_at"] or 0.0)
        out["custom"] = True
        return out

    def list_custom_tags(self, query: str = "", limit: int = 200) -> List[Dict[str, Any]]:
        q = (query or "").strip().lower()
        with self._lock, self._connect() as conn:
            self._sync_custom_tags_from_file_locked(conn, apply_overlay=self._ready)
            if q:
                q_under = q.replace(" ", "_")
                q_space = q.replace("_", " ")
                rows = conn.execute(
                    """
                    SELECT * FROM custom_tags
                    WHERE name LIKE ? OR name_spaced LIKE ? OR zh LIKE ? OR aliases LIKE ?
                    ORDER BY updated_at DESC, post_count DESC, name ASC
                    LIMIT ?
                    """,
                    (f"%{q_under}%", f"%{q_space}%", f"%{q}%", f"%{q}%", int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM custom_tags ORDER BY updated_at DESC, post_count DESC, name ASC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            return [self._format_custom_row(r) for r in rows]

    @staticmethod
    def _apply_custom_tag_overlay(conn: sqlite3.Connection, name: Optional[str] = None) -> None:
        conn.execute(
            """
            INSERT OR REPLACE INTO tags(name, name_spaced, category, post_count, aliases, zh)
            SELECT c.name, c.name_spaced, c.category, MAX(c.post_count, COALESCE(b.post_count, 0)),
                   COALESCE(NULLIF(c.aliases, ''), b.aliases, ''), COALESCE(NULLIF(c.zh, ''), b.zh, '')
            FROM custom_tags c
            LEFT JOIN overridden_base_tags b ON b.name = c.name
            WHERE ? IS NULL OR c.name = ?
            """,
            (name, name),
        )
        if name is not None:
            conn.execute("INSERT INTO tags_fts(tags_fts) VALUES ('rebuild')")

    def upsert_custom_tag(
        self,
        *,
        name: str,
        category: int = 0,
        zh: str = "",
        aliases: str = "",
        post_count: int = 1000,
    ) -> Dict[str, Any]:
        """Upsert a custom tag into `custom_tags` and immediately reflect it in the live `tags` table."""
        cname = self._canonical_tag_name(name)
        if not cname:
            raise ValueError("Tag name cannot be empty")
        name_spaced = cname.replace("_", " ")
        cat = self._normalize_category(category)
        try:
            cnt = max(0, int(post_count))
        except (TypeError, ValueError):
            cnt = 1000
        clean_zh = str(zh or "").strip()
        clean_aliases = str(aliases or "").strip().lower()
        now = round(time.time(), 3)

        if not self._ready:
            self.ensure_built()
        with self._lock, self._connect() as conn:
            self._sync_custom_tags_from_file_locked(conn, apply_overlay=True, strict_read=True)
            conn.execute(
                """
                INSERT OR IGNORE INTO overridden_base_tags
                SELECT * FROM tags WHERE name = ?
                AND NOT EXISTS (SELECT 1 FROM custom_tags WHERE name = ?)
                """,
                (cname, cname),
            )
            conn.execute(
                """
                INSERT INTO custom_tags(name, name_spaced, category, post_count, aliases, zh, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    name_spaced = excluded.name_spaced,
                    category = excluded.category,
                    post_count = excluded.post_count,
                    aliases = excluded.aliases,
                    zh = excluded.zh,
                    updated_at = excluded.updated_at
                """,
                (cname, name_spaced, cat, cnt, clean_aliases, clean_zh, now),
            )
            self._apply_custom_tag_overlay(conn, cname)
            self._write_custom_tags_file_locked(conn, mark_overlay_applied=True)
            row = conn.execute("SELECT * FROM custom_tags WHERE name = ?", (cname,)).fetchone()
            return self._format_custom_row(row)

    def delete_custom_tag(self, name: str) -> bool:
        """Remove the custom overlay and restore its base tag if one exists."""
        cname = self._canonical_tag_name(name)
        if not cname:
            return False
        if not self._ready:
            self.ensure_built()
        with self._lock, self._connect() as conn:
            self._sync_custom_tags_from_file_locked(conn, apply_overlay=True, strict_read=True)
            cur = conn.execute("DELETE FROM custom_tags WHERE name = ?", (cname,))
            if cur.rowcount == 0:
                return False
            conn.execute("DELETE FROM tags WHERE name = ?", (cname,))
            conn.execute("INSERT INTO tags SELECT * FROM overridden_base_tags WHERE name = ?", (cname,))
            conn.execute("DELETE FROM overridden_base_tags WHERE name = ?", (cname,))
            conn.execute("INSERT INTO tags_fts(tags_fts) VALUES ('rebuild')")
            self._write_custom_tags_file_locked(conn, mark_overlay_applied=True)
            return True

    def stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM tags").fetchone()[0]
            zh_cnt = conn.execute("SELECT COUNT(*) FROM tags WHERE zh != ''").fetchone()[0]
            custom_cnt = conn.execute("SELECT COUNT(*) FROM custom_tags").fetchone()[0]
            src_row = conn.execute("SELECT value FROM meta WHERE key = 'sources_json'").fetchone()
            sources = json.loads(src_row["value"]) if src_row else {}
            return {
                "total_tags": cnt,
                "translated_tags": zh_cnt,
                "custom_tags_count": custom_cnt,
                "ready": self._ready or cnt > 0,
                "db_path": str(self.db_path),
                "tags_dir": str(self.config_manager.tags_dir),
                "custom_tags_file": str(self.custom_tags_path),
                "sources": sources,
            }


def _merge_aliases(existing: str, incoming: str, max_len: int = 240) -> str:
    if not incoming:
        return existing
    if not existing:
        return incoming[:max_len]
    seen = [tok.strip() for tok in existing.split(",") if tok.strip()]
    seen_set = set(seen)
    total = len(existing)
    for tok in incoming.split(","):
        t = tok.strip()
        if not t or t in seen_set:
            continue
        if total + len(t) + 1 > max_len:
            break
        seen.append(t)
        seen_set.add(t)
        total += len(t) + 1
    return ",".join(seen)


def _merge_tag_record(
    records: Dict[str, List[Any]],
    name: str,
    cat: int,
    cnt: int,
    aliases: str,
    zh: str,
    *,
    notes: str = "",
    wiki_text: str = "",
    wiki_url: str = "",
    prefer_zh: bool = False,
) -> None:
    if name in records:
        rec = records[name]
        if cnt > rec[3]:
            rec[3] = cnt
            if cat != 0:
                rec[2] = cat
        elif rec[2] == 0 and cat != 0:
            rec[2] = cat
        if aliases:
            rec[4] = _merge_aliases(rec[4], aliases)
        if zh and (prefer_zh or not rec[5]):
            rec[5] = zh
        if notes and not rec[6]:
            rec[6] = notes
        if wiki_text and not rec[7]:
            rec[7] = wiki_text
        if wiki_url and not rec[8]:
            rec[8] = wiki_url
    else:
        records[name] = [name, name.replace("_", " "), cat, cnt, aliases[:240], zh, notes, wiki_text, wiki_url]


_default_tag_dict: Optional[TagDictionary] = None


def get_tag_dictionary() -> TagDictionary:
    global _default_tag_dict
    if _default_tag_dict is None:
        _default_tag_dict = TagDictionary()
    return _default_tag_dict
