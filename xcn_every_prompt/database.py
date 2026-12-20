"""SQLite + FTS5 persistent storage for prompts library, auto-history, and rule sets."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import re
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

from .paths import DB_PATH, PROMPTS_DIR, RULES_DIR
from .resource_files import (
    atomic_write_json,
    atomic_write_text,
    compute_dir_signature,
    format_frontmatter_markdown,
    parse_frontmatter_markdown,
    safe_resource_slug,
)
from .workflows_fs import normalize_workflow_key, workflow_display_name

logger = logging.getLogger("xcn_every_prompt.database")


def sanitize_json_value(value: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for RFC 8259 JSON safety."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_json_value(v) for v in value]
    if isinstance(value, tuple):
        return [sanitize_json_value(v) for v in value]
    return value


def sanitize_api_prompt_graph(graph: Dict[str, Any]) -> Dict[str, Any]:
    """Return a clean deep-copied ComfyUI API prompt stripped of runtime-only keys like `is_changed`."""
    cleaned: Dict[str, Any] = {}
    for nid, spec in graph.items():
        if not isinstance(spec, dict):
            continue
        node_out: Dict[str, Any] = {}
        if "class_type" in spec:
            node_out["class_type"] = spec["class_type"]
        if "inputs" in spec:
            node_out["inputs"] = sanitize_json_value(spec["inputs"])
        if isinstance(spec.get("_meta"), dict):
            node_out["_meta"] = sanitize_json_value(spec["_meta"])
        cleaned[str(nid)] = node_out
    return cleaned

def normalize_active_snapshot_ref(val: Any) -> Optional[int]:
    """Normalize an active snapshot Fix reference: None | positive snapshot int ID."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val if val > 0 else None
    raw = str(val).strip()
    if not raw or raw.lower() in ("0", "none", "null", "live", "preview"):
        return None
    try:
        parsed = int(raw)
        return parsed if parsed > 0 else None
    except ValueError:
        return None


TEMP_PROJECT_PREFIX = "tmp_proj_"
TEMP_SESSION_PREFIX = "tmp_sess_"
TEMP_ROW_ID_BASE = 1_000_000_000
DEFAULT_SNAPSHOT_RETENTION_LIMIT = 20


def is_temp_project_id(project_id: Optional[str]) -> bool:
    return str(project_id or "").strip().startswith(TEMP_PROJECT_PREFIX)


def is_temp_session_id(session_id: Optional[str]) -> bool:
    return str(session_id or "").strip().startswith(TEMP_SESSION_PREFIX)


def is_temp_row_id(row_id: Any) -> bool:
    try:
        return int(row_id) >= TEMP_ROW_ID_BASE
    except (TypeError, ValueError):
        return False

VALID_KINDS = ("full", "prefix", "artist", "negative", "snippet")
_PROMPT_FILE_EXTS = (".md", ".json", ".txt")
_RULE_FILE_EXTS = (".json",)
_PROMPT_FRONTMATTER_ORDER = (
    "id",
    "title",
    "kind",
    "folder",
    "tags",
    "notes",
    "favorite",
    "use_count",
    "created_at",
    "updated_at",
)
_PUBLIC_SNAPSHOT_SESSION = """
    s.id IS NOT NULL AND COALESCE(
        CASE WHEN json_valid(s.replay_config_json)
             THEN LOWER(TRIM(json_extract(s.replay_config_json, '$.privacy_mode')))
        END, ''
    ) != 'final_only'
"""


class MessageUpdateConflict(ValueError):
    """An optimistic message update was rejected because its input is stale."""


def _now_ts() -> float:
    return round(time.time(), 3)


def _to_sqlite_i64(val: Any) -> int:
    try:
        u = int(val or 0) & 0xFFFFFFFFFFFFFFFF
    except (TypeError, ValueError):
        return 0
    return u - 0x10000000000000000 if u >= 0x8000000000000000 else u


def _from_sqlite_i64(val: Any) -> int:
    try:
        n = int(val or 0)
    except (TypeError, ValueError):
        return 0
    return (n & 0xFFFFFFFFFFFFFFFF) if n < 0 else n


def _content_hash(final_prompt: str, negative_prompt: str = "") -> str:
    payload = f"{(final_prompt or '').strip()}\x00{(negative_prompt or '').strip()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class PromptDatabase:
    """Thread-safe SQLite database with file-backed primary storage for prompts & rule sets.

    - `resources/prompts/` holds prompt library presets (`*.md` / `*.json` / `*.txt`), indexed in SQLite + FTS5.
    - `resources/rules/` holds cleaning rule sets (`*.json`), indexed in SQLite.
    - `runtime/db/every_prompt.db` persists chat sessions, messages, auto-history, run snapshots, and search indices.
    """

    def __init__(
        self,
        db_path: Optional[Path] = None,
        *,
        rules_dir: Optional[Path] = None,
        prompts_dir: Optional[Path] = None,
        config_manager: Optional[Any] = None,
    ):
        cfg_mgr = config_manager
        if db_path is not None:
            self.db_path = Path(db_path)
            try:
                is_default_db = self.db_path.resolve() == DB_PATH.resolve()
            except OSError:
                is_default_db = False
            if rules_dir is not None:
                self.rules_dir = Path(rules_dir)
            elif cfg_mgr is not None:
                self.rules_dir = cfg_mgr.rules_dir
            elif is_default_db:
                self.rules_dir = RULES_DIR
            else:
                self.rules_dir = self.db_path.parent / "rules"

            if prompts_dir is not None:
                self.prompts_dir = Path(prompts_dir)
            elif cfg_mgr is not None:
                self.prompts_dir = cfg_mgr.prompts_dir
            elif is_default_db:
                self.prompts_dir = PROMPTS_DIR
            else:
                self.prompts_dir = self.db_path.parent / "prompts"
        else:
            if cfg_mgr is None:
                from .config import get_config_manager

                cfg_mgr = get_config_manager()
            self.db_path = cfg_mgr.db_path
            self.rules_dir = Path(rules_dir) if rules_dir is not None else cfg_mgr.rules_dir
            self.prompts_dir = Path(prompts_dir) if prompts_dir is not None else cfg_mgr.prompts_dir

        self._config_manager = cfg_mgr
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.rules_dir.mkdir(parents=True, exist_ok=True)
        self.prompts_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._rules_dir_sig: Optional[Tuple[Tuple[str, int, int], ...]] = None
        self._prompts_dir_sig: Optional[Tuple[Tuple[str, int, int], ...]] = None
        self._mem_tx_depth = 0
        self._trial_cache: Dict[str, Dict[str, Any]] = {}
        self._mem_conn = sqlite3.connect(":memory:", timeout=30.0, check_same_thread=False)
        self._mem_conn.row_factory = sqlite3.Row
        self._mem_conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()
        self._init_temp_schema()
        self._settle_dangling_running_snapshots()
        self._ensure_defaults()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    @contextmanager
    def _tx(self, *, temp: bool = False) -> Iterator[sqlite3.Connection]:
        """Transaction context routing transparently between persistent SQLite and in-memory temporary SQLite."""
        if not temp:
            with self._lock, self._connect() as conn:
                yield conn
            return
        with self._lock:
            self._mem_tx_depth += 1
            try:
                yield self._mem_conn
                if self._mem_tx_depth == 1:
                    self._mem_conn.commit()
            except Exception:
                if self._mem_tx_depth == 1:
                    self._mem_conn.rollback()
                raise
            finally:
                self._mem_tx_depth -= 1

    @staticmethod
    def _workspace_tables_ddl() -> str:
        return """
                CREATE TABLE IF NOT EXISTS workflow_projects (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    workflow_key TEXT NOT NULL DEFAULT '',
                    source_type TEXT NOT NULL DEFAULT 'canvas',
                    tab_key TEXT NOT NULL DEFAULT '',
                    cached_api_prompt_json TEXT NOT NULL DEFAULT '',
                    pinned INTEGER NOT NULL DEFAULT 0,
                    archived INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    alias TEXT NOT NULL DEFAULT '',
                    project_id TEXT NOT NULL DEFAULT '',
                    parent_session_id TEXT NOT NULL DEFAULT '',
                    parent_snapshot_id INTEGER,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    archived INTEGER NOT NULL DEFAULT 0,
                    join_mode TEXT NOT NULL DEFAULT 'newline',
                    append_latest INTEGER NOT NULL DEFAULT 0,
                    assembly_json TEXT NOT NULL DEFAULT '[]',
                    outputs_json TEXT NOT NULL DEFAULT '[]',
                    focused_node_id TEXT NOT NULL DEFAULT '',
                    focused_node_title TEXT NOT NULL DEFAULT '',
                    focused_at REAL NOT NULL DEFAULT 0,
                    replay_config_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    engine TEXT NOT NULL DEFAULT 'direct',
                    model_used TEXT NOT NULL DEFAULT '',
                    request_json TEXT NOT NULL DEFAULT '{}',
                    response_text TEXT NOT NULL DEFAULT '',
                    response_meta_json TEXT NOT NULL DEFAULT '{}',
                    pinned_order INTEGER,
                    starred INTEGER NOT NULL DEFAULT 0,
                    muted_from_ctx INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chat_turns_session ON chat_turns(session_id, seq ASC);
                CREATE INDEX IF NOT EXISTS idx_chat_turns_pin ON chat_turns(session_id, pinned_order ASC);

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    actor_json TEXT NOT NULL DEFAULT '{}',
                    locked INTEGER NOT NULL DEFAULT 1,
                    reply_to INTEGER,
                    input_binding_json TEXT,
                    raw_text TEXT NOT NULL DEFAULT '',
                    rendered_text TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL DEFAULT '',
                    attachments_json TEXT NOT NULL DEFAULT '[]',
                    muted_from_ctx INTEGER NOT NULL DEFAULT 0,
                    starred INTEGER NOT NULL DEFAULT 0,
                    pinned_order INTEGER,
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chat_messages_session ON chat_messages(session_id, seq ASC);
                CREATE INDEX IF NOT EXISTS idx_chat_messages_reply ON chat_messages(reply_to);

                CREATE TABLE IF NOT EXISTS run_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    project_id TEXT NOT NULL DEFAULT '',
                    prompt_id TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'completed',
                    pinned INTEGER NOT NULL DEFAULT 0,
                    cached_from_prev INTEGER NOT NULL DEFAULT 0,
                    seed INTEGER NOT NULL DEFAULT 0,
                    trigger_source TEXT NOT NULL DEFAULT 'comfy_queue',
                    replayed_seqs_json TEXT NOT NULL DEFAULT '[]',
                    replayed_messages_json TEXT NOT NULL DEFAULT '[]',
                    outputs_json TEXT NOT NULL DEFAULT '[]',
                    echo_media_json TEXT NOT NULL DEFAULT '[]',
                    snapshot_json TEXT NOT NULL DEFAULT '{}',
                    error_node_id TEXT NOT NULL DEFAULT '',
                    error_message TEXT NOT NULL DEFAULT '',
                    started_at REAL NOT NULL DEFAULT 0,
                    finished_at REAL NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_run_snapshots_session ON run_snapshots(session_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_run_snapshots_prompt_session ON run_snapshots(prompt_id, session_id);
        """

    def _init_temp_schema(self) -> None:
        """Initialize pure in-memory workspace tables (ephemeral: lost on ComfyUI restart)."""
        with self._tx(temp=True) as conn:
            conn.executescript(self._workspace_tables_ddl())
            # Seed AUTOINCREMENT sequences above TEMP_ROW_ID_BASE so in-memory row IDs never collide with SQLite disk IDs
            for tbl in ("chat_messages", "chat_turns", "run_snapshots"):
                existing = conn.execute("SELECT seq FROM sqlite_sequence WHERE name = ?", (tbl,)).fetchone()
                if existing is None:
                    conn.execute(
                        "INSERT INTO sqlite_sequence(name, seq) VALUES (?, ?)",
                        (tbl, TEMP_ROW_ID_BASE),
                    )
                elif int(existing["seq"]) < TEMP_ROW_ID_BASE:
                    conn.execute(
                        "UPDATE sqlite_sequence SET seq = ? WHERE name = ?",
                        (TEMP_ROW_ID_BASE, tbl),
                    )

    def _settle_dangling_running_snapshots(self) -> int:
        """Finalize any 'running' snapshots left behind by an abrupt crash/kill as 'interrupted'."""
        now = _now_ts()
        with self._tx(temp=False) as conn:
            cur = conn.execute(
                """
                UPDATE run_snapshots
                SET status = 'interrupted',
                    finished_at = CASE WHEN finished_at <= 0 THEN ? ELSE finished_at END,
                    error_message = CASE WHEN error_message = '' THEN '上次运行未正常结束（进程重启或中断）' ELSE error_message END
                WHERE status = 'running'
                """,
                (now,),
            )
            return int(cur.rowcount or 0)

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS prompts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'full',
                    folder TEXT NOT NULL DEFAULT 'Default',
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    notes TEXT NOT NULL DEFAULT '',
                    favorite INTEGER NOT NULL DEFAULT 0,
                    use_count INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_prompts_kind ON prompts(kind);
                CREATE INDEX IF NOT EXISTS idx_prompts_folder ON prompts(folder);
                CREATE INDEX IF NOT EXISTS idx_prompts_fav ON prompts(favorite);

                CREATE VIRTUAL TABLE IF NOT EXISTS prompts_fts USING fts5(
                    title,
                    content,
                    notes,
                    tags_text,
                    folder,
                    content='prompts',
                    content_rowid='id',
                    tokenize='unicode61'
                );

                CREATE TRIGGER IF NOT EXISTS prompts_ai AFTER INSERT ON prompts BEGIN
                    INSERT INTO prompts_fts(rowid, title, content, notes, tags_text, folder)
                    VALUES (new.id, new.title, new.content, new.notes, new.tags_json, new.folder);
                END;

                CREATE TRIGGER IF NOT EXISTS prompts_ad AFTER DELETE ON prompts BEGIN
                    INSERT INTO prompts_fts(prompts_fts, rowid, title, content, notes, tags_text, folder)
                    VALUES ('delete', old.id, old.title, old.content, old.notes, old.tags_json, old.folder);
                END;

                CREATE TRIGGER IF NOT EXISTS prompts_au AFTER UPDATE ON prompts BEGIN
                    INSERT INTO prompts_fts(prompts_fts, rowid, title, content, notes, tags_text, folder)
                    VALUES ('delete', old.id, old.title, old.content, old.notes, old.tags_json, old.folder);
                    INSERT INTO prompts_fts(rowid, title, content, notes, tags_text, folder)
                    VALUES (new.id, new.title, new.content, new.notes, new.tags_json, new.folder);
                END;

                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    final_prompt TEXT NOT NULL,
                    negative_prompt TEXT NOT NULL DEFAULT '',
                    raw_prompt TEXT NOT NULL DEFAULT '',
                    source_mode TEXT NOT NULL DEFAULT 'manual',
                    llm_mode TEXT NOT NULL DEFAULT 'off',
                    llm_profile TEXT NOT NULL DEFAULT '',
                    seed INTEGER NOT NULL DEFAULT 0,
                    content_hash TEXT NOT NULL,
                    favorite INTEGER NOT NULL DEFAULT 0,
                    notes TEXT NOT NULL DEFAULT '',
                    use_count INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL,
                    last_used_at REAL NOT NULL
                );

                CREATE UNIQUE INDEX IF NOT EXISTS idx_history_hash ON history(content_hash);
                CREATE INDEX IF NOT EXISTS idx_history_last_used ON history(last_used_at DESC);
                CREATE INDEX IF NOT EXISTS idx_history_fav ON history(favorite);

                CREATE TABLE IF NOT EXISTS rule_sets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    description TEXT NOT NULL DEFAULT '',
                    deduplicate INTEGER NOT NULL DEFAULT 1,
                    normalize_commas INTEGER NOT NULL DEFAULT 1,
                    rules_json TEXT NOT NULL DEFAULT '[]',
                    expose_as_role INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    alias TEXT NOT NULL DEFAULT '',
                    join_mode TEXT NOT NULL DEFAULT 'newline',
                    append_latest INTEGER NOT NULL DEFAULT 0,
                    assembly_json TEXT NOT NULL DEFAULT '[]',
                    outputs_json TEXT NOT NULL DEFAULT '[]',
                    focused_node_id TEXT NOT NULL DEFAULT '',
                    focused_node_title TEXT NOT NULL DEFAULT '',
                    focused_at REAL NOT NULL DEFAULT 0,
                    replay_config_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    engine TEXT NOT NULL DEFAULT 'direct',
                    model_used TEXT NOT NULL DEFAULT '',
                    request_json TEXT NOT NULL DEFAULT '{}',
                    response_text TEXT NOT NULL DEFAULT '',
                    response_meta_json TEXT NOT NULL DEFAULT '{}',
                    pinned_order INTEGER,
                    starred INTEGER NOT NULL DEFAULT 0,
                    muted_from_ctx INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chat_turns_session ON chat_turns(session_id, seq ASC);
                CREATE INDEX IF NOT EXISTS idx_chat_turns_pin ON chat_turns(session_id, pinned_order ASC);

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    actor_json TEXT NOT NULL DEFAULT '{}',
                    locked INTEGER NOT NULL DEFAULT 1,
                    reply_to INTEGER,
                    input_binding_json TEXT,
                    raw_text TEXT NOT NULL DEFAULT '',
                    rendered_text TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL DEFAULT '',
                    attachments_json TEXT NOT NULL DEFAULT '[]',
                    muted_from_ctx INTEGER NOT NULL DEFAULT 0,
                    starred INTEGER NOT NULL DEFAULT 0,
                    pinned_order INTEGER,
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chat_messages_session ON chat_messages(session_id, seq ASC);
                CREATE INDEX IF NOT EXISTS idx_chat_messages_reply ON chat_messages(reply_to);

                CREATE TABLE IF NOT EXISTS workflow_projects (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    workflow_key TEXT NOT NULL DEFAULT '',
                    source_type TEXT NOT NULL DEFAULT 'canvas',
                    tab_key TEXT NOT NULL DEFAULT '',
                    cached_api_prompt_json TEXT NOT NULL DEFAULT '',
                    pinned INTEGER NOT NULL DEFAULT 0,
                    archived INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS run_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    project_id TEXT NOT NULL DEFAULT '',
                    prompt_id TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'completed',
                    pinned INTEGER NOT NULL DEFAULT 0,
                    cached_from_prev INTEGER NOT NULL DEFAULT 0,
                    seed INTEGER NOT NULL DEFAULT 0,
                    trigger_source TEXT NOT NULL DEFAULT 'comfy_queue',
                    replayed_seqs_json TEXT NOT NULL DEFAULT '[]',
                    replayed_messages_json TEXT NOT NULL DEFAULT '[]',
                    outputs_json TEXT NOT NULL DEFAULT '[]',
                    echo_media_json TEXT NOT NULL DEFAULT '[]',
                    snapshot_json TEXT NOT NULL DEFAULT '{}',
                    error_node_id TEXT NOT NULL DEFAULT '',
                    error_message TEXT NOT NULL DEFAULT '',
                    started_at REAL NOT NULL DEFAULT 0,
                    finished_at REAL NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_run_snapshots_session ON run_snapshots(session_id, created_at DESC);
                """
            )
            p_cols = {r["name"] for r in conn.execute("PRAGMA table_info(prompts)").fetchall()}
            if "source_file" not in p_cols:
                conn.execute("ALTER TABLE prompts ADD COLUMN source_file TEXT NOT NULL DEFAULT ''")
            rs_cols = {r["name"] for r in conn.execute("PRAGMA table_info(rule_sets)").fetchall()}
            if "expose_as_role" not in rs_cols:
                conn.execute("ALTER TABLE rule_sets ADD COLUMN expose_as_role INTEGER NOT NULL DEFAULT 0")
            if "source_file" not in rs_cols:
                conn.execute("ALTER TABLE rule_sets ADD COLUMN source_file TEXT NOT NULL DEFAULT ''")
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(chat_sessions)").fetchall()}
            if "assembly_json" not in cols:
                conn.execute("ALTER TABLE chat_sessions ADD COLUMN assembly_json TEXT NOT NULL DEFAULT '[]'")
            if "outputs_json" not in cols:
                conn.execute("ALTER TABLE chat_sessions ADD COLUMN outputs_json TEXT NOT NULL DEFAULT '[]'")
            if "alias" not in cols:
                conn.execute("ALTER TABLE chat_sessions ADD COLUMN alias TEXT NOT NULL DEFAULT ''")
            if "project_id" not in cols:
                conn.execute("ALTER TABLE chat_sessions ADD COLUMN project_id TEXT NOT NULL DEFAULT ''")
            if "parent_session_id" not in cols:
                conn.execute("ALTER TABLE chat_sessions ADD COLUMN parent_session_id TEXT NOT NULL DEFAULT ''")
            if "parent_snapshot_id" not in cols:
                conn.execute("ALTER TABLE chat_sessions ADD COLUMN parent_snapshot_id INTEGER")
            if "pinned" not in cols:
                conn.execute("ALTER TABLE chat_sessions ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0")
            if "archived" not in cols:
                conn.execute("ALTER TABLE chat_sessions ADD COLUMN archived INTEGER NOT NULL DEFAULT 0")
            if "focused_node_id" not in cols:
                conn.execute("ALTER TABLE chat_sessions ADD COLUMN focused_node_id TEXT NOT NULL DEFAULT ''")
            if "focused_node_title" not in cols:
                conn.execute("ALTER TABLE chat_sessions ADD COLUMN focused_node_title TEXT NOT NULL DEFAULT ''")
            if "focused_at" not in cols:
                conn.execute("ALTER TABLE chat_sessions ADD COLUMN focused_at REAL NOT NULL DEFAULT 0")
            if "replay_config_json" not in cols:
                conn.execute("ALTER TABLE chat_sessions ADD COLUMN replay_config_json TEXT NOT NULL DEFAULT '{}'")
            snap_cols = {r["name"] for r in conn.execute("PRAGMA table_info(run_snapshots)").fetchall()}
            if "project_id" not in snap_cols:
                conn.execute("ALTER TABLE run_snapshots ADD COLUMN project_id TEXT NOT NULL DEFAULT ''")
            if "prompt_id" not in snap_cols:
                conn.execute("ALTER TABLE run_snapshots ADD COLUMN prompt_id TEXT NOT NULL DEFAULT ''")
            if "status" not in snap_cols:
                conn.execute("ALTER TABLE run_snapshots ADD COLUMN status TEXT NOT NULL DEFAULT 'completed'")
            if "pinned" not in snap_cols:
                conn.execute("ALTER TABLE run_snapshots ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0")
            if "cached_from_prev" not in snap_cols:
                conn.execute("ALTER TABLE run_snapshots ADD COLUMN cached_from_prev INTEGER NOT NULL DEFAULT 0")
            if "replayed_messages_json" not in snap_cols:
                conn.execute("ALTER TABLE run_snapshots ADD COLUMN replayed_messages_json TEXT NOT NULL DEFAULT '[]'")
            if "echo_media_json" not in snap_cols:
                conn.execute("ALTER TABLE run_snapshots ADD COLUMN echo_media_json TEXT NOT NULL DEFAULT '[]'")
            if "error_node_id" not in snap_cols:
                conn.execute("ALTER TABLE run_snapshots ADD COLUMN error_node_id TEXT NOT NULL DEFAULT ''")
            if "error_message" not in snap_cols:
                conn.execute("ALTER TABLE run_snapshots ADD COLUMN error_message TEXT NOT NULL DEFAULT ''")
            if "started_at" not in snap_cols:
                conn.execute("ALTER TABLE run_snapshots ADD COLUMN started_at REAL NOT NULL DEFAULT 0")
            if "finished_at" not in snap_cols:
                conn.execute("ALTER TABLE run_snapshots ADD COLUMN finished_at REAL NOT NULL DEFAULT 0")
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_workflow_projects_key ON workflow_projects(LOWER(workflow_key)) WHERE workflow_key != ''"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chat_sessions_project ON chat_sessions(project_id, updated_at DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_run_snapshots_prompt_session ON run_snapshots(prompt_id, session_id)"
            )
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_chat_sessions_alias ON chat_sessions(LOWER(alias)) WHERE alias != ''"
            )
            self._migrate_chat_turns_to_messages_locked(conn)

    def _get_rule_scan_dirs(self) -> List[Path]:
        dirs: List[Path] = [self.rules_dir]
        if self._config_manager is not None and hasattr(self._config_manager, "get_rule_dirs"):
            for d in self._config_manager.get_rule_dirs():
                if d not in dirs:
                    dirs.append(d)
        return dirs

    def _get_prompt_scan_dirs(self) -> List[Path]:
        dirs: List[Path] = [self.prompts_dir]
        if self._config_manager is not None and hasattr(self._config_manager, "get_prompt_dirs"):
            for d in self._config_manager.get_prompt_dirs():
                if d not in dirs:
                    dirs.append(d)
        return dirs

    @staticmethod
    def _is_within_dir(path: Path, root: Path) -> bool:
        try:
            return path.resolve().is_relative_to(root.resolve())
        except (OSError, RuntimeError):
            return False

    def _rule_file_path_for(self, rule_id: int, name: str, existing_source: str = "") -> Path:
        slug = safe_resource_slug(name, fallback=f"rule_{rule_id}")
        old_resolved: Optional[Path] = None
        if existing_source:
            old_p = Path(existing_source)
            if self._is_within_dir(old_p, self.rules_dir):
                try:
                    old_resolved = old_p.resolve()
                except OSError:
                    old_resolved = None
                if old_p.stem.casefold() == slug.casefold():
                    return old_p
        cand = self.rules_dir / f"{slug}.json"
        if cand.exists():
            try:
                if old_resolved is not None and cand.resolve() == old_resolved:
                    return cand
            except OSError:
                pass
            cand = self.rules_dir / f"{slug}_{rule_id}.json"
            n = 2
            while cand.exists():
                try:
                    if old_resolved is not None and cand.resolve() == old_resolved:
                        break
                except OSError:
                    pass
                cand = self.rules_dir / f"{slug}_{rule_id}_{n}.json"
                n += 1
        return cand

    def _write_rule_set_file_locked(
        self,
        conn: sqlite3.Connection,
        row: sqlite3.Row,
        *,
        previous_source: str = "",
    ) -> Path:
        item = self._row_to_ruleset(row)
        target = self._rule_file_path_for(int(item["id"]), item["name"], existing_source=previous_source)
        payload = {
            "id": int(item["id"]),
            "name": item["name"],
            "description": item["description"],
            "deduplicate": bool(item["deduplicate"]),
            "normalize_commas": bool(item["normalize_commas"]),
            "expose_as_role": bool(item["expose_as_role"]),
            "rules": item["rules"],
            "created_at": item["created_at"],
            "updated_at": item["updated_at"],
        }
        atomic_write_json(target, payload)
        target_resolved = str(target.resolve())
        conn.execute("UPDATE rule_sets SET source_file = ? WHERE id = ?", (target_resolved, int(item["id"])))
        if previous_source:
            prev_p = Path(previous_source)
            try:
                if prev_p.is_file() and prev_p.resolve() != target.resolve() and self._is_within_dir(prev_p, self.rules_dir):
                    prev_p.unlink(missing_ok=True)
            except OSError:
                pass
        return target

    def _sync_rules_from_disk_locked(self, conn: sqlite3.Connection, *, force: bool = False) -> None:
        scan_dirs = self._get_rule_scan_dirs()
        sig = compute_dir_signature(scan_dirs, _RULE_FILE_EXTS, recursive=False)
        if not force and self._rules_dir_sig == sig:
            return

        present_files = {fpath_str for fpath_str, _size, _mtime in sig}
        parsed_entries: List[Tuple[str, Dict[str, Any], Optional[int], str]] = []
        id_claim_counts: Dict[int, int] = {}
        seen_names = set()
        for fpath_str, _size, _mtime in sig:
            fp = Path(fpath_str)
            try:
                raw = json.loads(fp.read_text(encoding="utf-8-sig"))
            except Exception as exc:
                logger.warning("Skipping invalid rule file %s: %s", fp, exc)
                continue
            if not isinstance(raw, dict):
                continue
            name = str(raw.get("name") or fp.stem).strip()
            if not name or name.casefold() in seen_names:
                continue
            seen_names.add(name.casefold())
            cand_id: Optional[int] = None
            if raw.get("id") is not None:
                try:
                    cid = int(raw["id"])
                    if cid > 0:
                        cand_id = cid
                        id_claim_counts[cid] = id_claim_counts.get(cid, 0) + 1
                except (TypeError, ValueError):
                    cand_id = None
            parsed_entries.append((fpath_str, raw, cand_id, name))

        for fpath_str, raw, cand_id, name in parsed_entries:
            desc = str(raw.get("description") or "")
            dedup = 1 if bool(raw.get("deduplicate", True)) else 0
            norm_c = 1 if bool(raw.get("normalize_commas", True)) else 0
            expose = 1 if bool(raw.get("expose_as_role", False)) else 0
            rules_val = raw.get("rules") if isinstance(raw.get("rules"), list) else []
            rules_json = json.dumps(rules_val, ensure_ascii=False)
            now = _now_ts()
            try:
                created_at = float(raw.get("created_at") or now)
            except (TypeError, ValueError):
                created_at = now
            try:
                updated_at = float(raw.get("updated_at") or now)
            except (TypeError, ValueError):
                updated_at = now

            existing = conn.execute("SELECT * FROM rule_sets WHERE source_file = ?", (fpath_str,)).fetchone()
            if existing is None and cand_id is not None:
                by_id = conn.execute("SELECT * FROM rule_sets WHERE id = ?", (cand_id,)).fetchone()
                if by_id is not None:
                    old_src = str(by_id["source_file"] or "")
                    if not old_src or old_src == fpath_str or (old_src not in present_files and id_claim_counts.get(cand_id, 0) == 1):
                        existing = by_id
            if existing is None:
                by_name = conn.execute("SELECT * FROM rule_sets WHERE name = ?", (name,)).fetchone()
                if by_name is not None:
                    old_src = str(by_name["source_file"] or "")
                    if not old_src or old_src == fpath_str or old_src not in present_files:
                        existing = by_name

            if existing is not None:
                # Avoid unique-name collision if another row already holds `name`
                conflict = conn.execute(
                    "SELECT id FROM rule_sets WHERE name = ? AND id != ?",
                    (name, existing["id"]),
                ).fetchone()
                if conflict is not None:
                    conn.execute("DELETE FROM rule_sets WHERE id = ?", (conflict["id"],))
                conn.execute(
                    """
                    UPDATE rule_sets
                    SET name = ?, description = ?, deduplicate = ?, normalize_commas = ?,
                        rules_json = ?, expose_as_role = ?, updated_at = ?, source_file = ?
                    WHERE id = ?
                    """,
                    (name, desc, dedup, norm_c, rules_json, expose, updated_at, fpath_str, existing["id"]),
                )
            else:
                explicit_id: Optional[int] = None
                if cand_id is not None and conn.execute("SELECT 1 FROM rule_sets WHERE id = ?", (cand_id,)).fetchone() is None:
                    explicit_id = cand_id
                if explicit_id is not None:
                    conn.execute(
                        """
                        INSERT INTO rule_sets(id, name, description, deduplicate, normalize_commas, rules_json, expose_as_role, created_at, updated_at, source_file)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (explicit_id, name, desc, dedup, norm_c, rules_json, expose, created_at, updated_at, fpath_str),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO rule_sets(name, description, deduplicate, normalize_commas, rules_json, expose_as_role, created_at, updated_at, source_file)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (name, desc, dedup, norm_c, rules_json, expose, created_at, updated_at, fpath_str),
                    )

        # Remove rows ONLY when their backing file no longer exists on disk (never on transient parse failure)
        tracked_rows = conn.execute("SELECT id, source_file FROM rule_sets WHERE source_file != ''").fetchall()
        for tr in tracked_rows:
            if tr["source_file"] not in present_files:
                conn.execute("DELETE FROM rule_sets WHERE id = ?", (tr["id"],))

        self._rules_dir_sig = sig

    def _prompt_file_path_for(self, prompt_id: int, title: str, folder: str, existing_source: str = "") -> Path:
        folder_slug = safe_resource_slug(folder or "Default", fallback="Default", max_len=40)
        title_slug = safe_resource_slug(title or "prompt", fallback="prompt", max_len=40)
        old_resolved: Optional[Path] = None
        if existing_source:
            old_p = Path(existing_source)
            if self._is_within_dir(old_p, self.prompts_dir):
                try:
                    old_resolved = old_p.resolve()
                except OSError:
                    old_resolved = None
        base_dir = self.prompts_dir / folder_slug
        cand = base_dir / f"{int(prompt_id):04d}_{title_slug}.md"
        if cand.exists():
            try:
                if old_resolved is not None and cand.resolve() == old_resolved:
                    return cand
            except OSError:
                pass
            n = 2
            while cand.exists():
                try:
                    if old_resolved is not None and cand.resolve() == old_resolved:
                        break
                except OSError:
                    pass
                cand = base_dir / f"{int(prompt_id):04d}_{title_slug}_{n}.md"
                n += 1
        return cand

    def _prune_empty_prompt_parent(self, parent: Path) -> None:
        try:
            root_res = self.prompts_dir.resolve()
            cur = parent.resolve()
            while cur != root_res and cur.is_relative_to(root_res):
                if any(cur.iterdir()):
                    break
                cur.rmdir()
                cur = cur.parent
        except OSError:
            pass

    def _write_prompt_file_locked(
        self,
        conn: sqlite3.Connection,
        row: sqlite3.Row,
        *,
        previous_source: str = "",
    ) -> Path:
        item = self._row_to_prompt(row)
        target = self._prompt_file_path_for(
            int(item["id"]), item["title"], item["folder"], existing_source=previous_source
        )
        md_text = format_frontmatter_markdown(
            {
                "id": int(item["id"]),
                "title": item["title"],
                "kind": item["kind"],
                "folder": item["folder"],
                "tags": item["tags"],
                "notes": item["notes"],
                "favorite": bool(item["favorite"]),
                "use_count": int(item["use_count"]),
                "created_at": item["created_at"],
                "updated_at": item["updated_at"],
            },
            item["content"],
            key_order=_PROMPT_FRONTMATTER_ORDER,
        )
        atomic_write_text(target, md_text, encoding="utf-8")
        target_resolved = str(target.resolve())
        conn.execute("UPDATE prompts SET source_file = ? WHERE id = ?", (target_resolved, int(item["id"])))
        if previous_source:
            prev_p = Path(previous_source)
            try:
                if prev_p.is_file() and prev_p.resolve() != target.resolve() and self._is_within_dir(prev_p, self.prompts_dir):
                    prev_parent = prev_p.parent
                    prev_p.unlink(missing_ok=True)
                    self._prune_empty_prompt_parent(prev_parent)
            except OSError:
                pass
        return target

    @staticmethod
    def _parse_prompt_file(path: Path, scan_root: Path) -> Optional[Dict[str, Any]]:
        try:
            raw = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            try:
                raw = path.read_text(encoding="gb18030")
            except Exception:
                return None
        except OSError:
            return None

        try:
            rel_parent = path.resolve().parent.relative_to(scan_root.resolve())
            inferred_folder = rel_parent.as_posix() if str(rel_parent) not in ("", ".") else "Default"
        except Exception:
            inferred_folder = "Default"

        ext = path.suffix.lower()
        now = _now_ts()
        if ext == ".json":
            try:
                data = json.loads(raw)
            except Exception:
                return None
            if not isinstance(data, dict):
                return None
            content = str(data.get("content") or "")
            if not content.strip():
                return None
            title = str(data.get("title") or path.stem).strip() or path.stem
            kind = str(data.get("kind") or "full").strip()
            if kind not in VALID_KINDS:
                kind = "full"
            folder = str(data.get("folder") or inferred_folder).strip() or "Default"
            tags_raw = data.get("tags")
            tags = [str(t).strip() for t in tags_raw if str(t).strip()] if isinstance(tags_raw, list) else []
            notes = str(data.get("notes") or "")
            favorite = bool(data.get("favorite", False))
            try:
                use_count = max(0, int(data.get("use_count", 0)))
            except (TypeError, ValueError):
                use_count = 0
            try:
                created_at = float(data.get("created_at") or now)
            except (TypeError, ValueError):
                created_at = now
            try:
                updated_at = float(data.get("updated_at") or now)
            except (TypeError, ValueError):
                updated_at = now
            raw_id = data.get("id")
        elif ext == ".md":
            meta, body = parse_frontmatter_markdown(raw)
            content = body
            if not content.strip():
                return None
            title = str(meta.get("title") or path.stem).strip() or path.stem
            kind = str(meta.get("kind") or "full").strip()
            if kind not in VALID_KINDS:
                kind = "full"
            folder = str(meta.get("folder") or inferred_folder).strip() or "Default"
            tags_raw = meta.get("tags")
            if isinstance(tags_raw, list):
                tags = [str(t).strip() for t in tags_raw if str(t).strip()]
            elif isinstance(tags_raw, str) and tags_raw.strip():
                tags = [t.strip() for t in tags_raw.split(",") if t.strip()]
            else:
                tags = []
            notes = str(meta.get("notes") or "")
            favorite = bool(meta.get("favorite", False))
            try:
                use_count = max(0, int(meta.get("use_count", 0)))
            except (TypeError, ValueError):
                use_count = 0
            try:
                created_at = float(meta.get("created_at") or now)
            except (TypeError, ValueError):
                created_at = now
            try:
                updated_at = float(meta.get("updated_at") or now)
            except (TypeError, ValueError):
                updated_at = now
            raw_id = meta.get("id")
        else:
            content = raw.strip()
            if not content:
                return None
            title = path.stem.strip() or "Untitled Prompt"
            kind = "full"
            folder = inferred_folder
            tags = []
            notes = ""
            favorite = False
            use_count = 0
            created_at = now
            updated_at = now
            raw_id = None

        explicit_id: Optional[int] = None
        if raw_id is not None:
            try:
                iv = int(raw_id)
                if iv > 0:
                    explicit_id = iv
            except (TypeError, ValueError):
                pass
        return {
            "id": explicit_id,
            "title": title,
            "content": content,
            "kind": kind,
            "folder": folder,
            "tags": tags,
            "notes": notes,
            "favorite": favorite,
            "use_count": use_count,
            "created_at": created_at,
            "updated_at": updated_at,
        }

    def _sync_prompts_from_disk_locked(self, conn: sqlite3.Connection, *, force: bool = False) -> None:
        scan_dirs = self._get_prompt_scan_dirs()
        sig = compute_dir_signature(scan_dirs, _PROMPT_FILE_EXTS, recursive=True)
        if not force and self._prompts_dir_sig == sig:
            return

        present_files = {fpath_str for fpath_str, _size, _mtime in sig}
        parsed_entries: List[Tuple[str, Dict[str, Any]]] = []
        id_claim_counts: Dict[int, int] = {}
        for fpath_str, _size, _mtime in sig:
            fp = Path(fpath_str)
            scan_root = self.prompts_dir
            for cand_root in scan_dirs:
                if self._is_within_dir(fp, cand_root):
                    scan_root = cand_root
                    break
            parsed = self._parse_prompt_file(fp, scan_root)
            if not parsed:
                continue
            pid = parsed.get("id")
            if isinstance(pid, int) and pid > 0:
                id_claim_counts[pid] = id_claim_counts.get(pid, 0) + 1
            parsed_entries.append((fpath_str, parsed))

        for fpath_str, parsed in parsed_entries:
            tags_json = json.dumps(parsed["tags"], ensure_ascii=False)
            fav_int = 1 if parsed["favorite"] else 0

            existing = conn.execute("SELECT * FROM prompts WHERE source_file = ?", (fpath_str,)).fetchone()
            if existing is None and parsed["id"] is not None:
                by_id = conn.execute("SELECT * FROM prompts WHERE id = ?", (parsed["id"],)).fetchone()
                if by_id is not None:
                    old_src = str(by_id["source_file"] or "")
                    if not old_src or old_src == fpath_str or (old_src not in present_files and id_claim_counts.get(int(parsed["id"]), 0) == 1):
                        existing = by_id

            if existing is not None:
                changed = (
                    existing["title"] != parsed["title"]
                    or existing["content"] != parsed["content"]
                    or existing["kind"] != parsed["kind"]
                    or existing["folder"] != parsed["folder"]
                    or existing["tags_json"] != tags_json
                    or existing["notes"] != parsed["notes"]
                    or int(existing["favorite"]) != fav_int
                    or existing["source_file"] != fpath_str
                )
                if changed:
                    conn.execute(
                        """
                        UPDATE prompts
                        SET title = ?, content = ?, kind = ?, folder = ?, tags_json = ?,
                            notes = ?, favorite = ?, use_count = MAX(use_count, ?),
                            updated_at = ?, source_file = ?
                        WHERE id = ?
                        """,
                        (
                            parsed["title"],
                            parsed["content"],
                            parsed["kind"],
                            parsed["folder"],
                            tags_json,
                            parsed["notes"],
                            fav_int,
                            parsed["use_count"],
                            parsed["updated_at"],
                            fpath_str,
                            existing["id"],
                        ),
                    )
            else:
                explicit_id = parsed["id"]
                if explicit_id is not None and conn.execute("SELECT 1 FROM prompts WHERE id = ?", (explicit_id,)).fetchone() is not None:
                    explicit_id = None
                if explicit_id is not None:
                    conn.execute(
                        """
                        INSERT INTO prompts(id, title, content, kind, folder, tags_json, notes, favorite, use_count, created_at, updated_at, source_file)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            explicit_id,
                            parsed["title"],
                            parsed["content"],
                            parsed["kind"],
                            parsed["folder"],
                            tags_json,
                            parsed["notes"],
                            fav_int,
                            parsed["use_count"],
                            parsed["created_at"],
                            parsed["updated_at"],
                            fpath_str,
                        ),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO prompts(title, content, kind, folder, tags_json, notes, favorite, use_count, created_at, updated_at, source_file)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            parsed["title"],
                            parsed["content"],
                            parsed["kind"],
                            parsed["folder"],
                            tags_json,
                            parsed["notes"],
                            fav_int,
                            parsed["use_count"],
                            parsed["created_at"],
                            parsed["updated_at"],
                            fpath_str,
                        ),
                    )

        # Delete DB mirror ONLY when the backing file truly no longer exists on disk
        tracked_rows = conn.execute("SELECT id, source_file FROM prompts WHERE source_file != ''").fetchall()
        for tr in tracked_rows:
            if tr["source_file"] not in present_files:
                conn.execute("DELETE FROM prompts WHERE id = ?", (tr["id"],))

        self._prompts_dir_sig = sig

    def _ensure_defaults(self) -> None:
        with self._lock, self._connect() as conn:
            # 1) Rules: export any legacy un-backed SQLite rows first (even if some files already exist),
            # materialize default rule JSON only when both disk and DB are empty, then sync disk -> DB.
            existing_rule_files = compute_dir_signature(self._get_rule_scan_dirs(), _RULE_FILE_EXTS, recursive=False)
            rule_rows = conn.execute("SELECT * FROM rule_sets ORDER BY id ASC").fetchall()
            unbacked_rules = [r for r in rule_rows if not str(r["source_file"] or "").strip()]
            if unbacked_rules:
                for r in unbacked_rules:
                    self._write_rule_set_file_locked(conn, r)
            elif not existing_rule_files and not rule_rows:
                now = _now_ts()
                default_rules = [
                    {"find": "censored", "replace": "", "mode": "exclude_tag", "enabled": True},
                    {"find": "bar censor", "replace": "", "mode": "exclude_tag", "enabled": True},
                    {"find": "mosaic censoring", "replace": "", "mode": "exclude_tag", "enabled": True},
                ]
                cur = conn.execute(
                    """
                    INSERT INTO rule_sets(name, description, deduplicate, normalize_commas, rules_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "Default Tag Cleanup",
                        "整词去重与安全屏蔽示例（整词匹配，绝不误伤 uncensored 等包含子串的标签）",
                        1,
                        1,
                        json.dumps(default_rules, ensure_ascii=False),
                        now,
                        now,
                    ),
                )
                row = conn.execute("SELECT * FROM rule_sets WHERE id = ?", (cur.lastrowid,)).fetchone()
                if row is not None:
                    self._write_rule_set_file_locked(conn, row)
            self._sync_rules_from_disk_locked(conn, force=True)

            # 2) Prompts: export any legacy un-backed SQLite rows first (never re-exporting already-backed deleted files)
            unbacked_prompts = conn.execute(
                "SELECT * FROM prompts WHERE source_file IS NULL OR source_file = '' ORDER BY id ASC"
            ).fetchall()
            for pr in unbacked_prompts:
                self._write_prompt_file_locked(conn, pr)
            self._sync_prompts_from_disk_locked(conn, force=True)

    @staticmethod
    def _row_to_prompt(row: sqlite3.Row) -> Dict[str, Any]:
        try:
            tags = json.loads(row["tags_json"] or "[]")
            if not isinstance(tags, list):
                tags = []
        except Exception:
            tags = []
        return {
            "id": row["id"],
            "title": row["title"],
            "content": row["content"],
            "kind": row["kind"],
            "folder": row["folder"],
            "tags": tags,
            "notes": row["notes"],
            "favorite": bool(row["favorite"]),
            "use_count": row["use_count"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _row_to_history(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "final_prompt": row["final_prompt"],
            "negative_prompt": row["negative_prompt"],
            "raw_prompt": row["raw_prompt"],
            "source_mode": row["source_mode"],
            "llm_mode": row["llm_mode"],
            "llm_profile": row["llm_profile"],
            "seed": _from_sqlite_i64(row["seed"]),
            "content_hash": row["content_hash"],
            "favorite": bool(row["favorite"]),
            "notes": row["notes"],
            "use_count": row["use_count"],
            "created_at": row["created_at"],
            "last_used_at": row["last_used_at"],
        }

    @staticmethod
    def _row_to_ruleset(row: sqlite3.Row) -> Dict[str, Any]:
        try:
            rules = json.loads(row["rules_json"] or "[]")
            if not isinstance(rules, list):
                rules = []
        except Exception:
            rules = []
        return {
            "id": row["id"],
            "name": row["name"],
            "description": row["description"],
            "deduplicate": bool(row["deduplicate"]),
            "normalize_commas": bool(row["normalize_commas"]),
            "rules": rules,
            "expose_as_role": bool(row["expose_as_role"]) if "expose_as_role" in row.keys() else False,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    # --- Prompt Library CRUD ---

    def create_prompt(
        self,
        *,
        title: str,
        content: str,
        kind: str = "full",
        folder: str = "Default",
        tags: Optional[List[str]] = None,
        notes: str = "",
        favorite: bool = False,
    ) -> Dict[str, Any]:
        kind = kind if kind in VALID_KINDS else "full"
        title = (title or "").strip() or (content.strip()[:40] or "Untitled Prompt")
        folder = (folder or "").strip() or "Default"
        clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]
        now = _now_ts()
        with self._lock, self._connect() as conn:
            self._sync_prompts_from_disk_locked(conn)
            cur = conn.execute(
                """
                INSERT INTO prompts(title, content, kind, folder, tags_json, notes, favorite, use_count, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    title,
                    content,
                    kind,
                    folder,
                    json.dumps(clean_tags, ensure_ascii=False),
                    notes or "",
                    1 if favorite else 0,
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM prompts WHERE id = ?", (cur.lastrowid,)).fetchone()
            if row is not None:
                self._write_prompt_file_locked(conn, row)
                self._prompts_dir_sig = compute_dir_signature(self._get_prompt_scan_dirs(), _PROMPT_FILE_EXTS, recursive=True)
                row = conn.execute("SELECT * FROM prompts WHERE id = ?", (cur.lastrowid,)).fetchone()
            return self._row_to_prompt(row)

    def get_prompt(self, prompt_id: int) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            self._sync_prompts_from_disk_locked(conn)
            row = conn.execute("SELECT * FROM prompts WHERE id = ?", (int(prompt_id),)).fetchone()
            return self._row_to_prompt(row) if row else None

    def update_prompt(self, prompt_id: int, patch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            self._sync_prompts_from_disk_locked(conn)
            existing = conn.execute("SELECT * FROM prompts WHERE id = ?", (int(prompt_id),)).fetchone()
            if not existing:
                return None
            prev_source = str(existing["source_file"] or "")
            title = str(patch.get("title", existing["title"])).strip() or existing["title"]
            content = str(patch.get("content", existing["content"]))
            kind = str(patch.get("kind", existing["kind"]))
            if kind not in VALID_KINDS:
                kind = existing["kind"]
            folder = str(patch.get("folder", existing["folder"])).strip() or "Default"
            notes = str(patch.get("notes", existing["notes"]))
            favorite = 1 if patch.get("favorite", bool(existing["favorite"])) else 0
            if "tags" in patch:
                clean_tags = [str(t).strip() for t in (patch["tags"] or []) if str(t).strip()]
                tags_json = json.dumps(clean_tags, ensure_ascii=False)
            else:
                tags_json = existing["tags_json"]
            now = _now_ts()
            conn.execute(
                """
                UPDATE prompts
                SET title = ?, content = ?, kind = ?, folder = ?, tags_json = ?, notes = ?, favorite = ?, updated_at = ?
                WHERE id = ?
                """,
                (title, content, kind, folder, tags_json, notes, favorite, now, int(prompt_id)),
            )
            row = conn.execute("SELECT * FROM prompts WHERE id = ?", (int(prompt_id),)).fetchone()
            if row is not None:
                self._write_prompt_file_locked(conn, row, previous_source=prev_source)
                self._prompts_dir_sig = compute_dir_signature(self._get_prompt_scan_dirs(), _PROMPT_FILE_EXTS, recursive=True)
                row = conn.execute("SELECT * FROM prompts WHERE id = ?", (int(prompt_id),)).fetchone()
            return self._row_to_prompt(row)

    def delete_prompt(self, prompt_id: int) -> bool:
        with self._lock, self._connect() as conn:
            self._sync_prompts_from_disk_locked(conn)
            existing = conn.execute("SELECT source_file FROM prompts WHERE id = ?", (int(prompt_id),)).fetchone()
            cur = conn.execute("DELETE FROM prompts WHERE id = ?", (int(prompt_id),))
            if cur.rowcount > 0:
                if existing and existing["source_file"]:
                    fp = Path(existing["source_file"])
                    try:
                        if fp.is_file() and self._is_within_dir(fp, self.prompts_dir):
                            parent = fp.parent
                            fp.unlink(missing_ok=True)
                            self._prune_empty_prompt_parent(parent)
                    except OSError:
                        pass
                self._prompts_dir_sig = compute_dir_signature(self._get_prompt_scan_dirs(), _PROMPT_FILE_EXTS, recursive=True)
                return True
            return False

    def increment_prompt_use(self, prompt_id: int) -> None:
        # Track usage frequency in SQLite only; read/random usage must never rewrite or convert user files on disk.
        with self._lock, self._connect() as conn:
            self._sync_prompts_from_disk_locked(conn)
            existing = conn.execute("SELECT id FROM prompts WHERE id = ?", (int(prompt_id),)).fetchone()
            if not existing:
                return
            conn.execute(
                "UPDATE prompts SET use_count = use_count + 1, updated_at = ? WHERE id = ?",
                (_now_ts(), int(prompt_id)),
            )

    def list_folders(self, kind: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            self._sync_prompts_from_disk_locked(conn)
            if kind and kind in VALID_KINDS:
                rows = conn.execute(
                    "SELECT folder, COUNT(*) AS cnt FROM prompts WHERE kind = ? GROUP BY folder ORDER BY folder",
                    (kind,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT folder, COUNT(*) AS cnt FROM prompts GROUP BY folder ORDER BY folder"
                ).fetchall()
            return [{"folder": r["folder"], "count": r["cnt"]} for r in rows]

    def search_prompts(
        self,
        *,
        query: str = "",
        kind: str = "",
        folder: str = "",
        favorite_only: bool = False,
        limit: int = 200,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        where_clauses: List[str] = []
        params: List[Any] = []

        if kind and kind in VALID_KINDS:
            where_clauses.append("p.kind = ?")
            params.append(kind)
        if folder and folder != "ALL":
            where_clauses.append("p.folder = ?")
            params.append(folder)
        if favorite_only:
            where_clauses.append("p.favorite = 1")

        q = (query or "").strip()
        with self._lock, self._connect() as conn:
            self._sync_prompts_from_disk_locked(conn)
            if q:
                # Combine FTS5 match + LIKE substring fallback for reliable CJK & partial tag search
                like_pat = f"%{q}%"
                fts_tokens = [tok.replace('"', "") for tok in q.split() if tok.strip()]
                fts_expr = " AND ".join(f'"{t}"*' for t in fts_tokens) if fts_tokens else ""
                fts_ids: List[int] = []
                if fts_expr:
                    try:
                        fts_rows = conn.execute(
                            "SELECT rowid FROM prompts_fts WHERE prompts_fts MATCH ? LIMIT 500",
                            (fts_expr,),
                        ).fetchall()
                        fts_ids = [int(r[0]) for r in fts_rows]
                    except sqlite3.OperationalError:
                        fts_ids = []

                like_clause = "(p.title LIKE ? OR p.content LIKE ? OR p.notes LIKE ? OR p.tags_json LIKE ? OR p.folder LIKE ?)"
                if fts_ids:
                    placeholders = ",".join("?" for _ in fts_ids)
                    where_clauses.append(f"(p.id IN ({placeholders}) OR {like_clause})")
                    params.extend(fts_ids)
                else:
                    where_clauses.append(like_clause)
                params.extend([like_pat, like_pat, like_pat, like_pat, like_pat])

            where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
            sql = f"""
                SELECT p.* FROM prompts p
                {where_sql}
                ORDER BY p.favorite DESC, p.updated_at DESC, p.id DESC
                LIMIT ? OFFSET ?
            """
            params.extend([int(limit), int(offset)])
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_prompt(r) for r in rows]

    def roll_random_prompt(
        self,
        *,
        kind: str = "full",
        folder: str = "",
        favorite_only: bool = False,
        query: str = "",
        seed: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        candidates = self.search_prompts(
            query=query,
            kind=kind,
            folder=folder,
            favorite_only=favorite_only,
            limit=5000,
            offset=0,
        )
        if not candidates:
            return None
        rng = random.Random(seed) if seed is not None else random.Random()
        chosen = rng.choice(candidates)
        return chosen

    def export_library(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "exported_at": _now_ts(),
            "prompts": self.search_prompts(limit=100000),
            "rule_sets": self.list_rule_sets(),
        }

    def import_library(self, payload: Dict[str, Any]) -> Dict[str, int]:
        prompts_in = payload.get("prompts", [])
        rules_in = payload.get("rule_sets", [])
        imported_prompts = 0
        skipped_prompts = 0
        imported_rules = 0

        existing_keys = set()
        for p in self.search_prompts(limit=100000):
            existing_keys.add((p["kind"], p["title"].strip(), p["content"].strip()))

        for item in prompts_in:
            if not isinstance(item, dict) or not str(item.get("content", "")).strip():
                continue
            kind = str(item.get("kind", "full"))
            if kind not in VALID_KINDS:
                kind = "full"
            title = str(item.get("title", "")).strip() or str(item["content"]).strip()[:40]
            content = str(item["content"]).strip()
            key = (kind, title, content)
            if key in existing_keys:
                skipped_prompts += 1
                continue
            existing_keys.add(key)
            self.create_prompt(
                title=title,
                content=content,
                kind=kind,
                folder=str(item.get("folder", "Imported")),
                tags=item.get("tags") if isinstance(item.get("tags"), list) else [],
                notes=str(item.get("notes", "")),
                favorite=bool(item.get("favorite", False)),
            )
            imported_prompts += 1

        for rs in rules_in:
            if not isinstance(rs, dict) or not str(rs.get("name", "")).strip():
                continue
            self.upsert_rule_set(
                name=str(rs["name"]).strip(),
                description=str(rs.get("description", "")),
                deduplicate=bool(rs.get("deduplicate", True)),
                normalize_commas=bool(rs.get("normalize_commas", True)),
                rules=rs.get("rules") if isinstance(rs.get("rules"), list) else [],
                expose_as_role=bool(rs["expose_as_role"]) if "expose_as_role" in rs else None,
            )
            imported_rules += 1

        return {
            "imported_prompts": imported_prompts,
            "skipped_prompts": skipped_prompts,
            "imported_rules": imported_rules,
        }

    # --- Auto-History Archive ---

    def record_history(
        self,
        *,
        final_prompt: str,
        negative_prompt: str = "",
        raw_prompt: str = "",
        source_mode: str = "manual",
        llm_mode: str = "off",
        llm_profile: str = "",
        seed: int = 0,
    ) -> Optional[Dict[str, Any]]:
        final_clean = (final_prompt or "").strip()
        if not final_clean:
            return None
        chash = _content_hash(final_clean, negative_prompt)
        now = _now_ts()
        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT * FROM history WHERE content_hash = ?", (chash,)).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE history
                    SET use_count = use_count + 1,
                        last_used_at = ?,
                        raw_prompt = ?,
                        source_mode = ?,
                        llm_mode = ?,
                        llm_profile = ?,
                        seed = ?
                    WHERE id = ?
                    """,
                    (
                        now,
                        raw_prompt or existing["raw_prompt"],
                        source_mode,
                        llm_mode,
                        llm_profile,
                        _to_sqlite_i64(seed),
                        existing["id"],
                    ),
                )
                row = conn.execute("SELECT * FROM history WHERE id = ?", (existing["id"],)).fetchone()
                return self._row_to_history(row)

            cur = conn.execute(
                """
                INSERT INTO history(
                    final_prompt, negative_prompt, raw_prompt, source_mode, llm_mode,
                    llm_profile, seed, content_hash, favorite, notes, use_count, created_at, last_used_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, '', 1, ?, ?)
                """,
                (
                    final_clean,
                    (negative_prompt or "").strip(),
                    (raw_prompt or "").strip(),
                    source_mode,
                    llm_mode,
                    llm_profile,
                    _to_sqlite_i64(seed),
                    chash,
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM history WHERE id = ?", (cur.lastrowid,)).fetchone()
            return self._row_to_history(row)

    def list_history(
        self,
        *,
        query: str = "",
        favorite_only: bool = False,
        source_mode: str = "",
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if favorite_only:
            clauses.append("favorite = 1")
        if source_mode:
            clauses.append("source_mode = ?")
            params.append(source_mode)
        q = (query or "").strip()
        if q:
            pat = f"%{q}%"
            clauses.append("(final_prompt LIKE ? OR raw_prompt LIKE ? OR negative_prompt LIKE ? OR notes LIKE ?)")
            params.extend([pat, pat, pat, pat])
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM history {where_sql} ORDER BY last_used_at DESC, id DESC LIMIT ? OFFSET ?"
        params.extend([int(limit), int(offset)])
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_history(r) for r in rows]

    def set_history_favorite(self, history_id: int, favorite: bool, notes: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM history WHERE id = ?", (int(history_id),)).fetchone()
            if not row:
                return None
            new_notes = row["notes"] if notes is None else str(notes)
            conn.execute(
                "UPDATE history SET favorite = ?, notes = ? WHERE id = ?",
                (1 if favorite else 0, new_notes, int(history_id)),
            )
            updated = conn.execute("SELECT * FROM history WHERE id = ?", (int(history_id),)).fetchone()
            return self._row_to_history(updated)

    def delete_history(self, history_id: int) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM history WHERE id = ?", (int(history_id),))
            return cur.rowcount > 0

    def clear_unstarred_history(self) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM history WHERE favorite = 0")
            return cur.rowcount

    def promote_history_to_library(
        self,
        history_id: int,
        *,
        title: str = "",
        kind: str = "full",
        folder: str = "From History",
        use_raw: bool = False,
    ) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM history WHERE id = ?", (int(history_id),)).fetchone()
            if not row:
                return None
            item = self._row_to_history(row)
        content = item["raw_prompt"] if (use_raw and item["raw_prompt"]) else item["final_prompt"]
        auto_title = (title or "").strip() or (content.splitlines()[0][:44].strip() if content else "Archived Prompt")
        return self.create_prompt(
            title=auto_title,
            content=content,
            kind=kind,
            folder=folder,
            notes=item["notes"],
            favorite=item["favorite"],
        )

    # --- Rule Sets ---

    def list_rule_sets(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            self._sync_rules_from_disk_locked(conn)
            rows = conn.execute("SELECT * FROM rule_sets ORDER BY id ASC").fetchall()
            return [self._row_to_ruleset(r) for r in rows]

    def get_rule_set(self, rule_set_id: int) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            self._sync_rules_from_disk_locked(conn)
            row = conn.execute("SELECT * FROM rule_sets WHERE id = ?", (int(rule_set_id),)).fetchone()
            return self._row_to_ruleset(row) if row else None

    def upsert_rule_set(
        self,
        *,
        rule_set_id: Optional[int] = None,
        name: Optional[str] = None,
        description: Optional[str] = None,
        deduplicate: Optional[bool] = None,
        normalize_commas: Optional[bool] = None,
        rules: Optional[List[Dict[str, Any]]] = None,
        expose_as_role: Optional[bool] = None,
    ) -> Dict[str, Any]:
        now = _now_ts()
        clean_name = name.strip() if name is not None else None
        if clean_name == "":
            raise ValueError("Rule set name is required")
        rules_json = json.dumps(rules, ensure_ascii=False) if isinstance(rules, list) else None
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self._sync_rules_from_disk_locked(conn)
            if rule_set_id:
                existing_by_id = conn.execute(
                    "SELECT id, source_file FROM rule_sets WHERE id = ?",
                    (int(rule_set_id),),
                ).fetchone()
                if existing_by_id:
                    prev_source = str(existing_by_id["source_file"] or "")
                    conn.execute(
                        """
                        UPDATE rule_sets
                        SET name = COALESCE(?, name), description = COALESCE(?, description),
                            deduplicate = COALESCE(?, deduplicate), normalize_commas = COALESCE(?, normalize_commas),
                            rules_json = COALESCE(?, rules_json), expose_as_role = COALESCE(?, expose_as_role),
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (clean_name, description, deduplicate, normalize_commas, rules_json,
                         expose_as_role, now, existing_by_id["id"]),
                    )
                    row = conn.execute("SELECT * FROM rule_sets WHERE id = ?", (int(rule_set_id),)).fetchone()
                    if row is not None:
                        self._write_rule_set_file_locked(conn, row, previous_source=prev_source)
                        self._rules_dir_sig = compute_dir_signature(self._get_rule_scan_dirs(), _RULE_FILE_EXTS, recursive=False)
                        row = conn.execute("SELECT * FROM rule_sets WHERE id = ?", (int(rule_set_id),)).fetchone()
                    return self._row_to_ruleset(row)

            if not clean_name:
                raise ValueError("Rule set name is required")
            description = description or ""
            deduplicate = True if deduplicate is None else deduplicate
            normalize_commas = True if normalize_commas is None else normalize_commas
            rules_json = rules_json or "[]"
            existing = conn.execute("SELECT id, expose_as_role, source_file FROM rule_sets WHERE name = ?", (clean_name,)).fetchone()
            if existing:
                prev_source = str(existing["source_file"] or "")
                eff_expose = (
                    int(existing["expose_as_role"])
                    if expose_as_role is None
                    else (1 if expose_as_role else 0)
                )
                conn.execute(
                    """
                    UPDATE rule_sets
                    SET description = ?, deduplicate = ?, normalize_commas = ?, rules_json = ?, expose_as_role = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        description,
                        1 if deduplicate else 0,
                        1 if normalize_commas else 0,
                        rules_json,
                        eff_expose,
                        now,
                        existing["id"],
                    ),
                )
                row = conn.execute("SELECT * FROM rule_sets WHERE id = ?", (existing["id"],)).fetchone()
                if row is not None:
                    self._write_rule_set_file_locked(conn, row, previous_source=prev_source)
                    self._rules_dir_sig = compute_dir_signature(self._get_rule_scan_dirs(), _RULE_FILE_EXTS, recursive=False)
                    row = conn.execute("SELECT * FROM rule_sets WHERE id = ?", (existing["id"],)).fetchone()
                return self._row_to_ruleset(row)

            eff_expose = 1 if expose_as_role else 0
            cur = conn.execute(
                """
                INSERT INTO rule_sets(name, description, deduplicate, normalize_commas, rules_json, expose_as_role, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_name,
                    description,
                    1 if deduplicate else 0,
                    1 if normalize_commas else 0,
                    rules_json,
                    eff_expose,
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM rule_sets WHERE id = ?", (cur.lastrowid,)).fetchone()
            if row is not None:
                self._write_rule_set_file_locked(conn, row)
                self._rules_dir_sig = compute_dir_signature(self._get_rule_scan_dirs(), _RULE_FILE_EXTS, recursive=False)
                row = conn.execute("SELECT * FROM rule_sets WHERE id = ?", (cur.lastrowid,)).fetchone()
            return self._row_to_ruleset(row)

    def delete_rule_set(self, rule_set_id: int) -> bool:
        with self._lock, self._connect() as conn:
            self._sync_rules_from_disk_locked(conn)
            existing = conn.execute("SELECT source_file FROM rule_sets WHERE id = ?", (int(rule_set_id),)).fetchone()
            cur = conn.execute("DELETE FROM rule_sets WHERE id = ?", (int(rule_set_id),))
            if cur.rowcount > 0:
                if existing and existing["source_file"]:
                    fp = Path(existing["source_file"])
                    try:
                        if fp.is_file() and self._is_within_dir(fp, self.rules_dir):
                            fp.unlink(missing_ok=True)
                    except OSError:
                        pass
                self._rules_dir_sig = compute_dir_signature(self._get_rule_scan_dirs(), _RULE_FILE_EXTS, recursive=False)
                return True
            return False

    @staticmethod
    def _default_user_actor() -> Dict[str, Any]:
        return {"id": "user", "name": "用户", "origin": "user", "protocol": "LOCAL"}

    @staticmethod
    def _infer_actor_from_engine(engine: str, model_used: str = "") -> Dict[str, Any]:
        eng = (engine or "direct").strip()
        mu = (model_used or "").strip()
        if eng in ("direct", "template", "speak_only", "external") or eng.startswith("random"):
            return PromptDatabase._default_user_actor()
        if eng.startswith("fn:"):
            return {"id": eng, "name": eng, "origin": "local", "protocol": "FN"}
        if eng in ("tagger", "tagger_merge") or eng.startswith("tagger:"):
            proto = "LOCAL" if (mu.lower().endswith(".onnx") or eng.lower().endswith(".onnx")) else "TORCH"
            return {"id": eng, "name": "WD14", "origin": "local", "protocol": proto}
        if eng == "mcp" or eng.startswith("mcp:"):
            return {"id": eng, "name": mu or "External AI", "origin": "mcp", "protocol": "MCP"}
        if eng == "llm" or eng.startswith("llm:"):
            if mu.startswith("openai_api:") or "api" in eng.lower():
                proto = "API"
                origin = "api"
            else:
                proto = "LOCAL" if mu.startswith("transformers") else "GGUF"
                origin = "local"
            display = mu.split(":", 1)[1] if ":" in mu else (mu or eng.split(":", 1)[-1] or "LLM")
            return {"id": eng, "name": display, "origin": origin, "protocol": proto}
        return {"id": eng, "name": mu or eng, "origin": "local", "protocol": "LOCAL"}

    def _migrate_chat_turns_to_messages_locked(self, conn: sqlite3.Connection) -> int:
        """Lossless, idempotent migration from legacy chat_turns -> chat_messages."""
        has_turns_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chat_turns'"
        ).fetchone()
        if not has_turns_tbl:
            return 0
        turn_rows = conn.execute(
            "SELECT * FROM chat_turns ORDER BY session_id ASC, seq ASC, id ASC"
        ).fetchall()
        if not turn_rows:
            return 0

        existing_msgs = conn.execute("SELECT id, session_id, meta_json FROM chat_messages").fetchall()
        migrated_turn_ids = set()
        used_msg_ids = set()
        for mr in existing_msgs:
            used_msg_ids.add(int(mr["id"]))
            try:
                mmeta = json.loads(mr["meta_json"] or "{}")
                if isinstance(mmeta, dict) and mmeta.get("legacy_turn_id") is not None:
                    migrated_turn_ids.add(int(mmeta["legacy_turn_id"]))
            except Exception:
                pass

        existing_sids = {
            str(r["id"]) for r in conn.execute("SELECT id FROM chat_sessions").fetchall()
        }
        pending = [
            r
            for r in turn_rows
            if int(r["id"]) not in migrated_turn_ids and str(r["session_id"]) in existing_sids
        ]
        if not pending:
            return 0

        max_turn_id = max(int(r["id"]) for r in turn_rows)
        max_msg_id = max(used_msg_ids) if used_msg_ids else 0
        next_extra_id = max(max_turn_id, max_msg_id) + 1
        touched_sessions = set()
        migrated_count = 0

        for old in pending:
            old_id = int(old["id"])
            sid = old["session_id"]
            touched_sessions.add(sid)
            eng = str(old["engine"] or "direct").strip()
            mu = str(old["model_used"] or "").strip()
            try:
                req = json.loads(old["request_json"] or "{}")
                if not isinstance(req, dict):
                    req = {}
            except Exception:
                req = {}
            try:
                resp_meta = json.loads(old["response_meta_json"] or "{}")
                if not isinstance(resp_meta, dict):
                    resp_meta = {}
            except Exception:
                resp_meta = {}

            raw_text = str(req.get("raw_template") or req.get("raw_text") or req.get("text") or "")
            rendered_text = str(req.get("rendered_text") or req.get("text") or "")
            resp_text = str(old["response_text"] or "")
            req_atts = req.get("attachments") if isinstance(req.get("attachments"), list) else []
            resp_atts = resp_meta.get("attachments") if isinstance(resp_meta.get("attachments"), list) else []
            is_speak_eng = eng in ("direct", "template", "external") or eng.startswith("random")
            same_text = (resp_text == rendered_text) or (resp_text == str(req.get("text") or ""))

            base_req_meta: Dict[str, Any] = {
                "engine": eng,
                "model_used": mu,
                "replayable": True,
                "legacy_turn_id": old_id,
                "modality": req.get("modality") or "text",
                "params_summary": req.get("params_summary") or "",
                "skills": req.get("skills") if isinstance(req.get("skills"), list) else [],
                "skill_instruction": req.get("skill_instruction") or "",
                "seed": int(req.get("seed") or 0),
                "use_context": bool(req.get("use_context", False)),
                "context_seqs": req.get("context_seqs") if isinstance(req.get("context_seqs"), list) else [],
                "task": req.get("task") or "auto",
            }
            if req.get("rendered_from_template"):
                base_req_meta["rendered_from_template"] = True

            if is_speak_eng and same_text and not resp_atts:
                user_meta = {**base_req_meta, **resp_meta, "speak_only": True, "legacy_turn_id": old_id}
                user_meta.pop("attachments", None)
                if resp_text:
                    user_meta.setdefault("last_good_cache", {"text": resp_text, "attachments": req_atts})
                conn.execute(
                    """
                    INSERT OR IGNORE INTO chat_messages(
                        id, session_id, seq, kind, actor_json, locked, reply_to, input_binding_json,
                        raw_text, rendered_text, text, attachments_json, muted_from_ctx, starred,
                        pinned_order, meta_json, created_at, updated_at
                    )
                    VALUES (?, ?, ?, 'user', ?, 1, NULL, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        old_id,
                        sid,
                        int(old["seq"]) * 2,
                        json.dumps(self._default_user_actor(), ensure_ascii=False),
                        raw_text,
                        rendered_text or resp_text,
                        resp_text or rendered_text,
                        json.dumps(req_atts, ensure_ascii=False),
                        int(old["muted_from_ctx"]),
                        int(old["starred"]),
                        old["pinned_order"],
                        json.dumps(user_meta, ensure_ascii=False),
                        float(old["created_at"]),
                        float(old["updated_at"]),
                    ),
                )
            else:
                new_user_id = next_extra_id
                next_extra_id += 1
                user_meta = {**base_req_meta, "legacy_role": "request"}
                conn.execute(
                    """
                    INSERT OR IGNORE INTO chat_messages(
                        id, session_id, seq, kind, actor_json, locked, reply_to, input_binding_json,
                        raw_text, rendered_text, text, attachments_json, muted_from_ctx, starred,
                        pinned_order, meta_json, created_at, updated_at
                    )
                    VALUES (?, ?, ?, 'user', ?, 1, NULL, NULL, ?, ?, ?, ?, ?, 0, NULL, ?, ?, ?)
                    """,
                    (
                        new_user_id,
                        sid,
                        int(old["seq"]) * 2 - 1,
                        json.dumps(self._default_user_actor(), ensure_ascii=False),
                        raw_text,
                        rendered_text,
                        rendered_text,
                        json.dumps(req_atts, ensure_ascii=False),
                        int(old["muted_from_ctx"]),
                        json.dumps(user_meta, ensure_ascii=False),
                        float(old["created_at"]),
                        float(old["updated_at"]),
                    ),
                )

                agent_actor = self._infer_actor_from_engine(eng, mu)
                agent_meta = {
                    **base_req_meta,
                    **resp_meta,
                    "replayable": agent_actor.get("protocol") != "MCP",
                    "legacy_turn_id": old_id,
                    "legacy_role": "response",
                    "status": resp_meta.get("status") or "ok",
                }
                agent_meta.pop("attachments", None)
                if resp_text or resp_atts:
                    agent_meta.setdefault("last_good_cache", {"text": resp_text, "attachments": resp_atts})
                conn.execute(
                    """
                    INSERT OR IGNORE INTO chat_messages(
                        id, session_id, seq, kind, actor_json, locked, reply_to, input_binding_json,
                        raw_text, rendered_text, text, attachments_json, muted_from_ctx, starred,
                        pinned_order, meta_json, created_at, updated_at
                    )
                    VALUES (?, ?, ?, 'agent', ?, 1, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        old_id,
                        sid,
                        int(old["seq"]) * 2,
                        json.dumps(agent_actor, ensure_ascii=False),
                        new_user_id,
                        raw_text,
                        rendered_text,
                        resp_text,
                        json.dumps(resp_atts, ensure_ascii=False),
                        int(old["muted_from_ctx"]),
                        int(old["starred"]),
                        old["pinned_order"],
                        json.dumps(agent_meta, ensure_ascii=False),
                        float(old["created_at"]),
                        float(old["updated_at"]),
                    ),
                )
            migrated_count += 1

        for sid in touched_sessions:
            rows = conn.execute(
                "SELECT id FROM chat_messages WHERE session_id = ? ORDER BY seq ASC, id ASC",
                (sid,),
            ).fetchall()
            for idx, r in enumerate(rows, start=1):
                conn.execute("UPDATE chat_messages SET seq = ? WHERE id = ?", (idx, r["id"]))

        # Ensure sqlite_sequence stays above all inserted IDs
        max_id_row = conn.execute("SELECT COALESCE(MAX(id), 0) FROM chat_messages").fetchone()
        max_id_val = int(max_id_row[0] or 0)
        seq_row = conn.execute("SELECT seq FROM sqlite_sequence WHERE name='chat_messages'").fetchone()
        if seq_row is None:
            conn.execute("INSERT INTO sqlite_sequence(name, seq) VALUES ('chat_messages', ?)", (max_id_val,))
        elif int(seq_row[0] or 0) < max_id_val:
            conn.execute("UPDATE sqlite_sequence SET seq = ? WHERE name='chat_messages'", (max_id_val,))
        return migrated_count

    def migrate_legacy_turns(self) -> int:
        with self._lock, self._connect() as conn:
            return self._migrate_chat_turns_to_messages_locked(conn)

    def stats(self) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            self._sync_prompts_from_disk_locked(conn)
            self._sync_rules_from_disk_locked(conn)
            prompts_cnt = conn.execute("SELECT COUNT(*) FROM prompts").fetchone()[0]
            history_cnt = conn.execute("SELECT COUNT(*) FROM history").fetchone()[0]
            rules_cnt = conn.execute("SELECT COUNT(*) FROM rule_sets").fetchone()[0]
            sessions_cnt = conn.execute("SELECT COUNT(*) FROM chat_sessions").fetchone()[0]
            messages_cnt = conn.execute("SELECT COUNT(*) FROM chat_messages").fetchone()[0]
            turns_cnt = conn.execute("SELECT COUNT(*) FROM chat_turns").fetchone()[0]
            by_kind = {
                r["kind"]: r["cnt"]
                for r in conn.execute("SELECT kind, COUNT(*) AS cnt FROM prompts GROUP BY kind").fetchall()
            }
            return {
                "prompts": prompts_cnt,
                "history": history_cnt,
                "rule_sets": rules_cnt,
                "sessions": sessions_cnt,
                "messages": messages_cnt,
                "turns": max(turns_cnt, messages_cnt),
                "by_kind": by_kind,
                "db_path": str(self.db_path),
                "rules_dir": str(self.rules_dir),
                "prompts_dir": str(self.prompts_dir),
            }

    # --- Chat Sessions & QAAAAAA Atomic Messages ---

    @staticmethod
    def _normalize_assembly_items(raw_items: Any, valid_turn_ids: Optional[set] = None) -> List[Dict[str, Any]]:
        if not isinstance(raw_items, list):
            return []
        # Pre-reserve canonical IDs for valid "turn", "message", and "latest" items so earlier
        # non-turn/non-latest items cannot hijack their deterministic IDs.
        reserved_ids = set()
        for raw in raw_items:
            if not isinstance(raw, dict):
                continue
            rt = str(raw.get("type") or "").strip().lower()
            if rt == "turn":
                try:
                    tid = int(raw.get("turn_id") if raw.get("turn_id") is not None else raw.get("message_id"))
                except (TypeError, ValueError):
                    continue
                if valid_turn_ids is None or tid in valid_turn_ids:
                    reserved_ids.add(f"turn_{tid}")
            elif rt == "message":
                try:
                    mid = int(raw.get("message_id") if raw.get("message_id") is not None else raw.get("turn_id"))
                except (TypeError, ValueError):
                    continue
                if valid_turn_ids is None or mid in valid_turn_ids:
                    reserved_ids.add(f"msg_{mid}")
            elif rt == "latest":
                reserved_ids.add("latest")

        out: List[Dict[str, Any]] = []
        seen_ids = set()
        seen_turns = set()
        seen_messages = set()
        seen_latest = False

        def _alloc_id(raw_id: Any, prefix: str) -> str:
            cand = str(raw_id or "").strip()
            if not cand or cand in seen_ids or cand in reserved_ids:
                cand = f"{prefix}_{uuid.uuid4().hex[:6]}"
                while cand in seen_ids or cand in reserved_ids:
                    cand = f"{prefix}_{uuid.uuid4().hex[:6]}"
            seen_ids.add(cand)
            return cand

        for raw in raw_items:
            if not isinstance(raw, dict):
                continue
            itype = str(raw.get("type") or "").strip().lower()
            if itype == "turn":
                try:
                    tid = int(raw.get("turn_id") if raw.get("turn_id") is not None else raw.get("message_id"))
                except (TypeError, ValueError):
                    continue
                if valid_turn_ids is not None and tid not in valid_turn_ids:
                    continue
                if tid in seen_turns:
                    continue
                seen_turns.add(tid)
                item_id = f"turn_{tid}"
                seen_ids.add(item_id)
                out.append({"id": item_id, "type": "turn", "turn_id": tid})
            elif itype == "message":
                try:
                    mid = int(raw.get("message_id") if raw.get("message_id") is not None else raw.get("turn_id"))
                except (TypeError, ValueError):
                    continue
                if valid_turn_ids is not None and mid not in valid_turn_ids:
                    continue
                if mid in seen_messages:
                    continue
                seen_messages.add(mid)
                item_id = f"msg_{mid}"
                seen_ids.add(item_id)
                out.append({"id": item_id, "type": "message", "message_id": mid})
            elif itype == "latest":
                if seen_latest:
                    continue
                seen_latest = True
                seen_ids.add("latest")
                out.append({"id": "latest", "type": "latest"})
            elif itype == "external":
                item_id = _alloc_id(raw.get("id"), "ext")
                out.append({"id": item_id, "type": "external", "label": str(raw.get("label") or "外部输入").strip() or "外部输入"})
            elif itype == "text":
                item_id = _alloc_id(raw.get("id"), "txt")
                content = str(raw.get("content") or "")
                label = str(raw.get("label") or "").strip() or (content.strip().splitlines()[0][:18] if content.strip() else "固定文本")
                entry: Dict[str, Any] = {"id": item_id, "type": "text", "label": label, "content": content}
                if raw.get("source_turn_id") is not None:
                    try:
                        entry["source_turn_id"] = int(raw.get("source_turn_id"))
                    except (TypeError, ValueError):
                        pass
                if raw.get("source_message_id") is not None:
                    try:
                        entry["source_message_id"] = int(raw.get("source_message_id"))
                    except (TypeError, ValueError):
                        pass
                if raw.get("source_seq") is not None:
                    try:
                        entry["source_seq"] = int(raw.get("source_seq"))
                    except (TypeError, ValueError):
                        pass
                srole = str(raw.get("source_role") or "").strip().lower()
                if srole in ("request", "response"):
                    entry["source_role"] = srole
                out.append(entry)
            elif itype == "separator":
                item_id = _alloc_id(raw.get("id"), "sep")
                sep_kind = str(raw.get("sep_kind") or "newline").strip().lower()
                if sep_kind not in ("newline", "comma"):
                    sep_kind = "newline"
                out.append({"id": item_id, "type": "separator", "sep_kind": sep_kind})
        return out

    @staticmethod
    def _sanitize_output_name(raw_name: Any, fallback: str, used_names: set) -> str:
        base = re.sub(r"[\r\n\t]+", " ", str(raw_name or "")).strip()[:40]
        if not base:
            base = fallback
        cand = base
        idx = 2
        while cand.casefold() in used_names:
            cand = f"{base}_{idx}"
            idx += 1
        used_names.add(cand.casefold())
        return cand

    @classmethod
    def _normalize_outputs(
        cls,
        raw_outputs: Any,
        *,
        fallback_assembly: Optional[List[Dict[str, Any]]] = None,
        valid_turn_ids: Optional[set] = None,
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        used_ids = set()
        used_names = set()

        def _alloc_out_id(raw_id: Any, prefix: str) -> str:
            cand = str(raw_id or "").strip()
            if not cand or cand in used_ids:
                cand = f"{prefix}_{uuid.uuid4().hex[:6]}"
                while cand in used_ids:
                    cand = f"{prefix}_{uuid.uuid4().hex[:6]}"
            used_ids.add(cand)
            return cand

        if isinstance(raw_outputs, list) and len(raw_outputs) > 0:
            for idx, raw in enumerate(raw_outputs):
                if not isinstance(raw, dict):
                    continue
                kind = str(raw.get("kind") or "string").strip().lower()
                if kind not in ("string", "image"):
                    kind = "string"
                if kind == "string":
                    default_name = "prompt" if idx == 0 else f"text_{idx + 1}"
                    oid = _alloc_out_id(raw.get("id") or ("out_prompt" if idx == 0 else ""), "out")
                    name = cls._sanitize_output_name(raw.get("name"), default_name, used_names)
                    items = cls._normalize_assembly_items(raw.get("items") or [], valid_turn_ids=valid_turn_ids)
                    out.append({
                        "id": oid,
                        "name": name,
                        "kind": "string",
                        "items": items,
                    })
                else:
                    default_name = f"image_{idx + 1}" if idx > 0 else "image"
                    oid = _alloc_out_id(raw.get("id"), "out_img")
                    name = cls._sanitize_output_name(raw.get("name"), default_name, used_names)
                    source = str(raw.get("source") or "unbound").strip().lower()
                    if source not in ("attachment", "wired", "unbound"):
                        source = "unbound"
                    fname = Path(str(raw.get("filename") or "")).name if raw.get("filename") else ""
                    if source == "attachment" and not fname:
                        source = "unbound"
                    if source == "unbound" and fname:
                        source = "attachment"
                    img_entry: Dict[str, Any] = {
                        "id": oid,
                        "name": name,
                        "kind": "image",
                        "source": source,
                        "filename": fname if source == "attachment" else "",
                        "image_name": str(raw.get("image_name") or fname)[:64] if source == "attachment" else "",
                    }
                    if raw.get("turn_seq") is not None:
                        try:
                            img_entry["turn_seq"] = int(raw.get("turn_seq"))
                        except (TypeError, ValueError):
                            pass
                    trole = str(raw.get("turn_role") or "").strip().lower()
                    if trole in ("request", "response", "upload", "wired"):
                        img_entry["turn_role"] = trole
                    out.append(img_entry)

        if not out:
            base_items = cls._normalize_assembly_items(fallback_assembly or [], valid_turn_ids=valid_turn_ids)
            out.append({
                "id": "out_prompt",
                "name": "prompt",
                "kind": "string",
                "items": base_items,
            })
        elif out[0].get("kind") != "string":
            # Slot 0 MUST remain STRING to match ComfyUI RETURN_TYPES[0] == "STRING"
            base_items = cls._normalize_assembly_items(fallback_assembly or [], valid_turn_ids=valid_turn_ids)
            out.insert(
                0,
                {
                    "id": _alloc_out_id("out_prompt", "out"),
                    "name": cls._sanitize_output_name("prompt", "prompt", used_names),
                    "kind": "string",
                    "items": base_items,
                },
            )
        return out

    @staticmethod
    def _first_string_output_index(outputs: List[Dict[str, Any]]) -> int:
        for idx, o in enumerate(outputs):
            if isinstance(o, dict) and o.get("kind") == "string":
                return idx
        return -1

    @staticmethod
    def _row_to_project(
        row: sqlite3.Row,
        *,
        is_temporary: Optional[bool] = None,
        session_count: Optional[int] = None,
    ) -> Dict[str, Any]:
        keys = row.keys()
        pid = str(row["id"])
        temp_flag = is_temp_project_id(pid) if is_temporary is None else bool(is_temporary)
        raw_api = str(row["cached_api_prompt_json"] or "") if "cached_api_prompt_json" in keys else ""
        has_cached_api = bool(raw_api.strip())
        out: Dict[str, Any] = {
            "id": pid,
            "name": str(row["name"] or ""),
            "workflow_key": str(row["workflow_key"] or "") if "workflow_key" in keys else "",
            "is_temporary": temp_flag,
            "source_type": str(row["source_type"] or "canvas") if "source_type" in keys else "canvas",
            "tab_key": str(row["tab_key"] or "") if "tab_key" in keys else "",
            "has_cached_api_prompt": has_cached_api,
            "pinned": bool(row["pinned"]) if "pinned" in keys else False,
            "archived": bool(row["archived"]) if "archived" in keys else False,
            "created_at": float(row["created_at"] or 0.0),
            "updated_at": float(row["updated_at"] or 0.0),
        }
        if session_count is not None:
            out["session_count"] = int(session_count)
        return out

    @staticmethod
    def _row_to_session(
        row: sqlite3.Row,
        turn_count: Optional[int] = None,
        message_count: Optional[int] = None,
        snapshot_count: Optional[int] = None,
        running_snapshot_count: Optional[int] = None,
    ) -> Dict[str, Any]:
        keys = row.keys()
        try:
            raw_asm = json.loads(row["assembly_json"] or "[]") if "assembly_json" in keys else []
        except Exception:
            raw_asm = []
        try:
            raw_outputs = json.loads(row["outputs_json"] or "[]") if "outputs_json" in keys else []
        except Exception:
            raw_outputs = []
        try:
            raw_rcfg = json.loads(row["replay_config_json"] or "{}") if "replay_config_json" in keys else {}
            if not isinstance(raw_rcfg, dict):
                raw_rcfg = {}
        except Exception:
            raw_rcfg = {}
        replay_config = {k: v for k, v in raw_rcfg.items()}
        if "privacy_mode" in replay_config and replay_config["privacy_mode"] not in ("session", "final_only"):
            replay_config["privacy_mode"] = "session"

        norm_asm = PromptDatabase._normalize_assembly_items(raw_asm)
        norm_outputs = PromptDatabase._normalize_outputs(raw_outputs, fallback_assembly=norm_asm)
        primary_idx = PromptDatabase._first_string_output_index(norm_outputs)
        primary_items = list(norm_outputs[primary_idx]["items"]) if primary_idx >= 0 else norm_asm
        sid = str(row["id"])
        pid = str(row["project_id"] or "") if "project_id" in keys else ""
        parent_snap = row["parent_snapshot_id"] if "parent_snapshot_id" in keys else None
        out = {
            "id": sid,
            "title": row["title"],
            "alias": str(row["alias"] or "") if "alias" in keys else "",
            "project_id": pid,
            "is_temporary": is_temp_session_id(sid) or is_temp_project_id(pid),
            "parent_session_id": str(row["parent_session_id"] or "") if "parent_session_id" in keys else "",
            "parent_snapshot_id": int(parent_snap) if parent_snap is not None else None,
            "pinned": bool(row["pinned"]) if "pinned" in keys else False,
            "archived": bool(row["archived"]) if "archived" in keys else False,
            "join_mode": row["join_mode"] or "newline",
            "append_latest": bool(row["append_latest"]),
            "assembly_items": primary_items,
            "outputs": norm_outputs,
            "has_explicit_outputs": bool(isinstance(raw_outputs, list) and len(raw_outputs) > 0),
            "focused_node_id": str(row["focused_node_id"] or "") if "focused_node_id" in keys else "",
            "focused_node_title": str(row["focused_node_title"] or "") if "focused_node_title" in keys else "",
            "focused_at": float(row["focused_at"] or 0.0) if "focused_at" in keys else 0.0,
            "replay_config": replay_config,
            "privacy_mode": str(replay_config.get("privacy_mode") or "session"),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
        if turn_count is not None:
            out["turn_count"] = turn_count
        if message_count is not None:
            out["message_count"] = message_count
        if snapshot_count is not None:
            out["snapshot_count"] = int(snapshot_count)
        if running_snapshot_count is not None:
            out["running_snapshot_count"] = int(running_snapshot_count)
        return out

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> Dict[str, Any]:
        try:
            actor = json.loads(row["actor_json"] or "{}")
            if not isinstance(actor, dict):
                actor = {}
        except Exception:
            actor = {}
        try:
            atts = json.loads(row["attachments_json"] or "[]")
            if not isinstance(atts, list):
                atts = []
        except Exception:
            atts = []
        try:
            meta = json.loads(row["meta_json"] or "{}")
            if not isinstance(meta, dict):
                meta = {}
        except Exception:
            meta = {}
        input_binding = None
        if row["input_binding_json"]:
            try:
                parsed_ib = json.loads(row["input_binding_json"])
                if isinstance(parsed_ib, dict):
                    input_binding = parsed_ib
            except Exception:
                input_binding = None
        return {
            "id": int(row["id"]),
            "session_id": row["session_id"],
            "seq": int(row["seq"]),
            "kind": row["kind"],
            "actor": actor,
            "locked": bool(row["locked"]),
            "reply_to": int(row["reply_to"]) if row["reply_to"] is not None else None,
            "input_binding": input_binding,
            "raw_text": row["raw_text"],
            "rendered_text": row["rendered_text"],
            "text": row["text"],
            "attachments": atts,
            "muted_from_ctx": bool(row["muted_from_ctx"]),
            "starred": bool(row["starred"]),
            "pinned_order": row["pinned_order"],
            "meta": meta,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _row_to_run_snapshot(row: sqlite3.Row) -> Dict[str, Any]:
        keys = row.keys()
        try:
            replayed_seqs = json.loads(row["replayed_seqs_json"] or "[]")
        except Exception:
            replayed_seqs = []
        try:
            replayed_messages = json.loads(row["replayed_messages_json"] or "[]") if "replayed_messages_json" in keys else []
        except Exception:
            replayed_messages = []
        try:
            outputs = json.loads(row["outputs_json"] or "[]")
        except Exception:
            outputs = []
        try:
            echo_media = json.loads(row["echo_media_json"] or "[]") if "echo_media_json" in keys else []
        except Exception:
            echo_media = []
        try:
            snapshot = json.loads(row["snapshot_json"] or "{}")
        except Exception:
            snapshot = {}
        sid = str(row["session_id"])
        snap_id = int(row["id"])
        snap_dict = snapshot if isinstance(snapshot, dict) else {}
        fix_meta = snap_dict.get("fix_meta") if isinstance(snap_dict.get("fix_meta"), dict) else {}
        return {
            "id": snap_id,
            "session_id": sid,
            "project_id": str(row["project_id"] or "") if "project_id" in keys else "",
            "prompt_id": str(row["prompt_id"] or "") if "prompt_id" in keys else "",
            "status": str(row["status"] or "completed") if "status" in keys else "completed",
            "pinned": bool(row["pinned"]) if "pinned" in keys else False,
            "cached_from_prev": bool(row["cached_from_prev"]) if "cached_from_prev" in keys else False,
            "is_temporary": is_temp_session_id(sid) or is_temp_row_id(snap_id),
            "seed": _from_sqlite_i64(row["seed"]),
            "trigger_source": row["trigger_source"],
            "source_snapshot_id": fix_meta.get("source_snapshot_id"),
            "seed_unlocked": bool(fix_meta.get("seed_unlocked", False)),
            "replayed_seqs": replayed_seqs if isinstance(replayed_seqs, list) else [],
            "replayed_messages": replayed_messages if isinstance(replayed_messages, list) else [],
            "outputs": outputs if isinstance(outputs, list) else [],
            "echo_media": echo_media if isinstance(echo_media, list) else [],
            "snapshot": snap_dict,
            "error_node_id": str(row["error_node_id"] or "") if "error_node_id" in keys else "",
            "error_message": str(row["error_message"] or "") if "error_message" in keys else "",
            "started_at": float(row["started_at"] or row["created_at"] or 0.0) if "started_at" in keys else float(row["created_at"] or 0.0),
            "finished_at": float(row["finished_at"] or 0.0) if "finished_at" in keys else 0.0,
            "created_at": row["created_at"],
        }

    @staticmethod
    def _row_to_turn(row: sqlite3.Row) -> Dict[str, Any]:
        try:
            req = json.loads(row["request_json"] or "{}")
            if not isinstance(req, dict):
                req = {}
        except Exception:
            req = {}
        try:
            meta = json.loads(row["response_meta_json"] or "{}")
            if not isinstance(meta, dict):
                meta = {}
        except Exception:
            meta = {}
        return {
            "id": row["id"],
            "session_id": row["session_id"],
            "seq": row["seq"],
            "engine": row["engine"],
            "model_used": row["model_used"],
            "request": req,
            "response_text": row["response_text"],
            "response_meta": meta,
            "pinned_order": row["pinned_order"],
            "starred": bool(row["starred"]),
            "muted_from_ctx": bool(row["muted_from_ctx"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    # --- Workflow Projects (Persistent ⊆ ComfyUI isPersisted workflows; Ephemeral in-memory) ---

    @staticmethod
    def _validate_cached_prompt(
        conn: sqlite3.Connection, graph: Dict[str, Any], pid: str, workflow_key: str, *, reading: bool = False,
    ) -> None:
        """Validate *every* node before a graph can replace the last good executable."""
        found = False
        for spec in graph.values():
            if not isinstance(spec, dict) or not spec.get("class_type") or not isinstance(spec.get("inputs"), dict):
                raise ValueError("工作流缓存必须是完整的 API Prompt。")
            if spec["class_type"] != "XCN_EveryPrompt":
                continue
            found = True
            raw = spec["inputs"].get("composer_state")
            state = json.loads(raw) if isinstance(raw, str) else raw
            if not isinstance(state, dict):
                raise ValueError("工作流节点缺少有效的会话绑定。")
            key = str(state.get("workflow_key") or "").strip()
            node_pid = str(state.get("project_id") or "").strip()
            if (not node_pid and not key) or (node_pid and node_pid != pid) or (
                key and (not workflow_key or normalize_workflow_key(key).casefold() != workflow_key.casefold())
            ):
                raise ValueError("工作流缓存与项目归属不一致，请重新同步画布。")
            sid = str(state.get("session_id") or "").strip()
            owner = conn.execute("SELECT project_id FROM chat_sessions WHERE id = ?", (sid,)).fetchone()
            # A validated template may outlive its original session. Its stored
            # session is never executed directly, but conflicting owners are unsafe.
            if not sid or (owner is None and not reading) or (owner is not None and owner[0] != pid):
                raise ValueError("工作流缓存包含已删除或属于其他项目的会话。")
        if not found:
            raise ValueError("工作流缓存中没有 XCN Every Prompt 节点。")

    def create_project(
        self,
        workflow_key: str,
        name: str = "",
        *,
        source_type: str = "canvas",
        cached_api_prompt: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Create a persistent XCN Project strongly bound to a persisted ComfyUI workflow key.

        Note: Callers MUST verify the workflow file exists on disk (`isPersisted === true`)
        before calling this method.
        """
        norm_key = normalize_workflow_key(workflow_key)
        if not norm_key:
            raise ValueError("持久项目必须绑定有效的已保存 ComfyUI 工作流路径 (workflow_key)。")
        final_name = (name or "").strip() or workflow_display_name(norm_key) or norm_key
        now = _now_ts()
        # A newly created project has no bound sessions yet. Sync after binding.
        if cached_api_prompt:
            logger.warning("Skipping unbound API prompt on project creation")
        cached_json = ""
        with self._tx(temp=False) as conn:
            existing = conn.execute(
                "SELECT * FROM workflow_projects WHERE LOWER(workflow_key) = LOWER(?)",
                (norm_key,),
            ).fetchone()
            if existing is not None:
                scnt = conn.execute(
                    "SELECT COUNT(*) FROM chat_sessions WHERE project_id = ?", (existing["id"],)
                ).fetchone()[0]
                return self._row_to_project(existing, is_temporary=False, session_count=scnt)
            pid = f"proj_{uuid.uuid4().hex[:10]}"
            conn.execute(
                """
                INSERT INTO workflow_projects(
                    id, name, workflow_key, source_type, tab_key, cached_api_prompt_json,
                    pinned, archived, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, '', ?, 0, 0, ?, ?)
                """,
                (pid, final_name, norm_key, str(source_type or "canvas"), cached_json, now, now),
            )
            row = conn.execute("SELECT * FROM workflow_projects WHERE id = ?", (pid,)).fetchone()
            return self._row_to_project(row, is_temporary=False, session_count=0)

    def create_temp_project(
        self,
        name: str = "",
        *,
        source_type: str = "canvas_draft",
        tab_key: str = "",
        cached_api_prompt: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Create a pure in-memory temporary project (never written to SQLite; lost on restart)."""
        clean_tab = str(tab_key or "").strip()[:160]
        now = _now_ts()
        # A newly created project has no bound sessions yet. Sync after binding.
        if cached_api_prompt:
            logger.warning("Skipping unbound API prompt on project creation")
        cached_json = ""
        with self._tx(temp=True) as conn:
            if clean_tab:
                existing = conn.execute(
                    "SELECT * FROM workflow_projects WHERE tab_key = ?", (clean_tab,)
                ).fetchone()
                if existing is not None:
                    scnt = conn.execute(
                        "SELECT COUNT(*) FROM chat_sessions WHERE project_id = ?", (existing["id"],)
                    ).fetchone()[0]
                    return self._row_to_project(existing, is_temporary=True, session_count=scnt)
            cnt = conn.execute("SELECT COUNT(*) FROM workflow_projects").fetchone()[0]
            final_name = (name or "").strip() or f"临时工作流 #{cnt + 1}"
            pid = f"{TEMP_PROJECT_PREFIX}{uuid.uuid4().hex[:10]}"
            conn.execute(
                """
                INSERT INTO workflow_projects(
                    id, name, workflow_key, source_type, tab_key, cached_api_prompt_json,
                    pinned, archived, created_at, updated_at
                )
                VALUES (?, ?, '', ?, ?, ?, 0, 0, ?, ?)
                """,
                (pid, final_name, str(source_type or "canvas_draft"), clean_tab, cached_json, now, now),
            )
            row = conn.execute("SELECT * FROM workflow_projects WHERE id = ?", (pid,)).fetchone()
            return self._row_to_project(row, is_temporary=True, session_count=0)

    def get_project(self, project_id: str) -> Optional[Dict[str, Any]]:
        pid = str(project_id or "").strip()
        if not pid:
            return None
        is_tmp = is_temp_project_id(pid)
        with self._tx(temp=is_tmp) as conn:
            row = conn.execute("SELECT * FROM workflow_projects WHERE id = ?", (pid,)).fetchone()
            if not row:
                return None
            scnt = conn.execute("SELECT COUNT(*) FROM chat_sessions WHERE project_id = ?", (pid,)).fetchone()[0]
            return self._row_to_project(row, is_temporary=is_tmp, session_count=scnt)

    def get_project_cached_api_prompt(self, project_id: str) -> Optional[Dict[str, Any]]:
        pid = str(project_id or "").strip()
        if not pid:
            return None
        with self._tx(temp=is_temp_project_id(pid)) as conn:
            row = conn.execute(
                "SELECT cached_api_prompt_json, workflow_key FROM workflow_projects WHERE id = ?", (pid,)
            ).fetchone()
            if not row or not str(row["cached_api_prompt_json"] or "").strip():
                return None
            try:
                parsed = json.loads(row["cached_api_prompt_json"])
                if not isinstance(parsed, dict):
                    return None
                self._validate_cached_prompt(conn, parsed, pid, str(row["workflow_key"] or ""), reading=True)
                return sanitize_api_prompt_graph(parsed)
            except (TypeError, ValueError):
                return None

    def get_project_by_workflow_key(self, workflow_key: str) -> Optional[Dict[str, Any]]:
        norm_key = normalize_workflow_key(workflow_key)
        if not norm_key:
            return None
        with self._tx(temp=False) as conn:
            row = conn.execute(
                "SELECT * FROM workflow_projects WHERE LOWER(workflow_key) = LOWER(?)",
                (norm_key,),
            ).fetchone()
            if not row:
                return None
            scnt = conn.execute(
                "SELECT COUNT(*) FROM chat_sessions WHERE project_id = ?", (row["id"],)
            ).fetchone()[0]
            return self._row_to_project(row, is_temporary=False, session_count=scnt)

    def get_temp_project_by_tab_key(self, tab_key: str) -> Optional[Dict[str, Any]]:
        clean_tab = str(tab_key or "").strip()
        if not clean_tab:
            return None
        with self._tx(temp=True) as conn:
            row = conn.execute("SELECT * FROM workflow_projects WHERE tab_key = ?", (clean_tab,)).fetchone()
            if not row:
                return None
            scnt = conn.execute(
                "SELECT COUNT(*) FROM chat_sessions WHERE project_id = ?", (row["id"],)
            ).fetchone()[0]
            return self._row_to_project(row, is_temporary=True, session_count=scnt)

    def list_projects(
        self,
        *,
        include_temporary: bool = True,
        include_archived: bool = True,
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        arch_clause = "" if include_archived else "WHERE p.archived = 0"
        with self._tx(temp=False) as conn:
            rows = conn.execute(
                f"""
                SELECT p.*, COUNT(s.id) AS session_count
                FROM workflow_projects p
                LEFT JOIN chat_sessions s ON s.project_id = p.id
                {arch_clause}
                GROUP BY p.id
                ORDER BY p.pinned DESC, p.archived ASC, p.updated_at DESC
                """
            ).fetchall()
            for r in rows:
                out.append(self._row_to_project(r, is_temporary=False, session_count=int(r["session_count"] or 0)))

        if include_temporary:
            with self._tx(temp=True) as conn:
                t_rows = conn.execute(
                    """
                    SELECT p.*, COUNT(s.id) AS session_count
                    FROM workflow_projects p
                    LEFT JOIN chat_sessions s ON s.project_id = p.id
                    GROUP BY p.id
                    ORDER BY p.updated_at DESC
                    """
                ).fetchall()
                for r in t_rows:
                    out.append(self._row_to_project(r, is_temporary=True, session_count=int(r["session_count"] or 0)))
        return out

    def update_project(self, project_id: str, patch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        pid = str(project_id or "").strip()
        if not pid:
            return None
        is_tmp = is_temp_project_id(pid)
        now = _now_ts()
        with self._tx(temp=is_tmp) as conn:
            row = conn.execute("SELECT * FROM workflow_projects WHERE id = ?", (pid,)).fetchone()
            if not row:
                return None
            name = str(patch.get("name", row["name"])).strip() or row["name"]
            wf_key = str(row["workflow_key"] or "")
            if "workflow_key" in patch and not is_tmp:
                norm_key = normalize_workflow_key(str(patch.get("workflow_key") or ""))
                if not norm_key:
                    raise ValueError("持久项目的 workflow_key 不能为空。")
                clash = conn.execute(
                    "SELECT id FROM workflow_projects WHERE LOWER(workflow_key) = LOWER(?) AND id != ?",
                    (norm_key, pid),
                ).fetchone()
                if clash:
                    raise ValueError(f"工作流 '{norm_key}' 已被其他项目绑定。")
                wf_key = norm_key
            tab_key = str(patch.get("tab_key", row["tab_key"]) or "")[:160]
            pinned = 1 if patch.get("pinned", bool(row["pinned"])) else 0
            archived = 1 if patch.get("archived", bool(row["archived"])) else 0
            cached_json = str(row["cached_api_prompt_json"] or "")
            if wf_key.casefold() != str(row["workflow_key"] or "").casefold():
                cached_json = ""
            if "cached_api_prompt" in patch:
                cap = patch.get("cached_api_prompt")
                if isinstance(cap, dict):
                    self._validate_cached_prompt(conn, cap, pid, wf_key)
                    cap = sanitize_api_prompt_graph(cap)
                    cached_json = json.dumps(cap, ensure_ascii=False, allow_nan=False)
                else:
                    cached_json = ""
            conn.execute(
                """
                UPDATE workflow_projects
                SET name = ?, workflow_key = ?, tab_key = ?, cached_api_prompt_json = ?,
                    pinned = ?, archived = ?, updated_at = ?
                WHERE id = ?
                """,
                (name, wf_key, tab_key, cached_json, pinned, archived, now, pid),
            )
            updated = conn.execute("SELECT * FROM workflow_projects WHERE id = ?", (pid,)).fetchone()
            scnt = conn.execute("SELECT COUNT(*) FROM chat_sessions WHERE project_id = ?", (pid,)).fetchone()[0]
            return self._row_to_project(updated, is_temporary=is_tmp, session_count=scnt)

    def delete_project(self, project_id: str) -> Dict[str, Any]:
        """Delete an XCN project and cascade-delete its sessions/messages/snapshots (never touches ComfyUI .json file)."""
        pid = str(project_id or "").strip()
        if not pid:
            return {"deleted": False, "deleted_session_ids": []}
        is_tmp = is_temp_project_id(pid)
        with self._tx(temp=is_tmp) as conn:
            sess_rows = conn.execute(
                "SELECT id FROM chat_sessions WHERE project_id = ?", (pid,)
            ).fetchall()
            deleted_sids = [str(r["id"]) for r in sess_rows]
            for sid in deleted_sids:
                self._trial_cache.pop(sid, None)
                conn.execute("DELETE FROM chat_messages WHERE session_id = ?", (sid,))
                conn.execute("DELETE FROM chat_turns WHERE session_id = ?", (sid,))
                conn.execute("DELETE FROM run_snapshots WHERE session_id = ?", (sid,))
                conn.execute("DELETE FROM chat_sessions WHERE id = ?", (sid,))
            cur = conn.execute("DELETE FROM workflow_projects WHERE id = ?", (pid,))
            return {"deleted": cur.rowcount > 0, "deleted_session_ids": deleted_sids}

    def clear_temp_projects(self) -> Dict[str, Any]:
        """Wipe all in-memory temporary projects, temporary sessions, and temporary snapshots."""
        with self._tx(temp=True) as conn:
            p_rows = conn.execute("SELECT id FROM workflow_projects").fetchall()
            s_rows = conn.execute("SELECT id FROM chat_sessions").fetchall()
            for r in s_rows:
                self._trial_cache.pop(str(r["id"]), None)
            conn.execute("DELETE FROM run_snapshots")
            conn.execute("DELETE FROM chat_messages")
            conn.execute("DELETE FROM chat_turns")
            conn.execute("DELETE FROM chat_sessions")
            conn.execute("DELETE FROM workflow_projects")
            return {
                "deleted_project_ids": [str(r["id"]) for r in p_rows],
                "deleted_session_ids": [str(r["id"]) for r in s_rows],
            }

    @staticmethod
    def _rewrite_message_id_refs(outputs: List[Dict[str, Any]], id_map: Dict[int, int]) -> List[Dict[str, Any]]:
        if not id_map:
            return outputs
        rewritten: List[Dict[str, Any]] = []
        for o in outputs:
            if not isinstance(o, dict):
                continue
            oc = dict(o)
            if oc.get("kind") == "string" and isinstance(oc.get("items"), list):
                new_items = []
                for it in oc["items"]:
                    if not isinstance(it, dict):
                        continue
                    ic = dict(it)
                    if ic.get("type") == "turn" and ic.get("turn_id") is not None:
                        old_id = int(ic["turn_id"])
                        if old_id in id_map:
                            ic["turn_id"] = id_map[old_id]
                            if ic.get("id") == f"turn_{old_id}":
                                ic["id"] = f"turn_{id_map[old_id]}"
                    elif ic.get("type") == "message" and ic.get("message_id") is not None:
                        old_id = int(ic["message_id"])
                        if old_id in id_map:
                            ic["message_id"] = id_map[old_id]
                            if ic.get("id") == f"msg_{old_id}":
                                ic["id"] = f"msg_{id_map[old_id]}"
                    if ic.get("source_turn_id") is not None and int(ic["source_turn_id"]) in id_map:
                        ic["source_turn_id"] = id_map[int(ic["source_turn_id"])]
                    if ic.get("source_message_id") is not None and int(ic["source_message_id"]) in id_map:
                        ic["source_message_id"] = id_map[int(ic["source_message_id"])]
                    new_items.append(ic)
                oc["items"] = new_items
            elif oc.get("kind") == "image" and oc.get("message_id") is not None:
                old_id = int(oc["message_id"])
                if old_id in id_map:
                    oc["message_id"] = id_map[old_id]
            rewritten.append(oc)
        return rewritten

    def promote_temp_project(
        self,
        temp_project_id: str,
        workflow_key: str,
        *,
        name: str = "",
        attachment_promoter: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Atomically promote an in-memory temporary project into SQLite once workflow is persisted (`isPersisted=true`).

        Caller MUST verify `workflow_key` exists on disk before calling.
        If a persistent project for `workflow_key` already exists, temporary sessions are merged into it.
        """
        tpid = str(temp_project_id or "").strip()
        if not is_temp_project_id(tpid):
            raise ValueError("只能对临时项目 (tmp_proj_*) 执行持久化提升。")
        norm_key = normalize_workflow_key(workflow_key)
        if not norm_key:
            raise ValueError("提升为持久项目必须提供已保存的 workflow_key。")

        now = _now_ts()
        with self._lock:
            # 1) Snapshot everything out of the in-memory DB
            with self._tx(temp=True) as tconn:
                prow = tconn.execute("SELECT * FROM workflow_projects WHERE id = ?", (tpid,)).fetchone()
                if not prow:
                    raise KeyError(f"临时项目不存在: {tpid}")
                temp_proj = self._row_to_project(prow, is_temporary=True)
                # Promotion changes both project and session IDs. Require a fresh export.
                cached_api_json = ""
                t_sessions = tconn.execute(
                    "SELECT * FROM chat_sessions WHERE project_id = ? ORDER BY created_at ASC",
                    (tpid,),
                ).fetchall()
                session_bundles: List[Dict[str, Any]] = []
                for srow in t_sessions:
                    tsid = str(srow["id"])
                    tmsgs = tconn.execute(
                        "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY seq ASC, id ASC",
                        (tsid,),
                    ).fetchall()
                    tsnaps = tconn.execute(
                        "SELECT * FROM run_snapshots WHERE session_id = ? ORDER BY id ASC",
                        (tsid,),
                    ).fetchall()
                    session_bundles.append(
                        {
                            "session": self._row_to_session(srow),
                            "messages": [self._row_to_message(m) for m in tmsgs],
                            "snapshots": [self._row_to_run_snapshot(sn) for sn in tsnaps],
                        }
                    )

            # 2) Promote any referenced temporary attachments on disk (tmp_sessions/ -> attachments/)
            if callable(attachment_promoter):
                seen_fnames = set()
                for b in session_bundles:
                    for m in b["messages"]:
                        for att in m.get("attachments") or []:
                            fn = str(att.get("filename") or "").strip()
                            if fn and fn not in seen_fnames:
                                seen_fnames.add(fn)
                                attachment_promoter(fn)
                    for o in (b["session"].get("outputs") or []):
                        if isinstance(o, dict) and o.get("kind") == "image":
                            fn = str(o.get("filename") or "").strip()
                            if fn and fn not in seen_fnames:
                                seen_fnames.add(fn)
                                attachment_promoter(fn)
                    for sn in b["snapshots"]:
                        for em in sn.get("echo_media") or []:
                            fn = str(em.get("filename") or "").strip()
                            if fn and fn not in seen_fnames:
                                seen_fnames.add(fn)
                                attachment_promoter(fn)

            # 3) Write atomically into persistent SQLite
            session_id_map: Dict[str, str] = {}
            promoted_sessions: List[Dict[str, Any]] = []
            merged = False
            with self._tx(temp=False) as dconn:
                existing_proj = dconn.execute(
                    "SELECT * FROM workflow_projects WHERE LOWER(workflow_key) = LOWER(?)",
                    (norm_key,),
                ).fetchone()
                if existing_proj is not None:
                    target_pid = str(existing_proj["id"])
                    merged = True
                else:
                    target_pid = f"proj_{uuid.uuid4().hex[:10]}"
                    final_proj_name = (
                        (name or "").strip()
                        or workflow_display_name(norm_key)
                        or temp_proj["name"]
                        or norm_key
                    )
                    dconn.execute(
                        """
                        INSERT INTO workflow_projects(
                            id, name, workflow_key, source_type, tab_key, cached_api_prompt_json,
                            pinned, archived, created_at, updated_at
                        )
                        VALUES (?, ?, ?, 'canvas', '', ?, 0, 0, ?, ?)
                        """,
                        (target_pid, final_proj_name, norm_key, cached_api_json, now, now),
                    )

                for b in session_bundles:
                    old_s = b["session"]
                    old_sid = old_s["id"]
                    new_sid = f"sess_{uuid.uuid4().hex[:10]}"
                    session_id_map[old_sid] = new_sid

                    alias_val = str(old_s.get("alias") or "").strip()
                    if alias_val:
                        clash = dconn.execute(
                            "SELECT id FROM chat_sessions WHERE LOWER(alias) = LOWER(?) AND alias != ''",
                            (alias_val,),
                        ).fetchone()
                        if clash:
                            alias_val = ""

                    dconn.execute(
                        """
                        INSERT INTO chat_sessions(
                            id, title, alias, project_id, parent_session_id, parent_snapshot_id,
                            pinned, archived, join_mode, append_latest, assembly_json, outputs_json,
                            focused_node_id, focused_node_title, focused_at, replay_config_json,
                            created_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, '', NULL, ?, ?, ?, ?, '[]', '[]', ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            new_sid,
                            old_s["title"],
                            alias_val,
                            target_pid,
                            1 if old_s.get("pinned") else 0,
                            1 if old_s.get("archived") else 0,
                            old_s.get("join_mode") or "newline",
                            1 if old_s.get("append_latest") else 0,
                            old_s.get("focused_node_id") or "",
                            old_s.get("focused_node_title") or "",
                            float(old_s.get("focused_at") or 0.0),
                            json.dumps(old_s.get("replay_config") or {}, ensure_ascii=False),
                            float(old_s.get("created_at") or now),
                            now,
                        ),
                    )

                    msg_id_map: Dict[int, int] = {}
                    for m in b["messages"]:
                        old_mid = int(m["id"])
                        mapped_reply = msg_id_map.get(int(m["reply_to"])) if m.get("reply_to") is not None else None
                        ib = m.get("input_binding")
                        if isinstance(ib, dict):
                            ib = dict(ib)
                            tf = ib.get("text_from")
                            if isinstance(tf, dict) and tf.get("message_id") is not None:
                                tf_old = int(tf["message_id"])
                                if tf_old in msg_id_map:
                                    ib["text_from"] = {**tf, "message_id": msg_id_map[tf_old]}
                            if isinstance(ib.get("images_from"), list):
                                new_imgs = []
                                for imf in ib["images_from"]:
                                    if isinstance(imf, dict) and imf.get("message_id") is not None:
                                        im_old = int(imf["message_id"])
                                        new_imgs.append(
                                            {**imf, "message_id": msg_id_map.get(im_old, im_old)}
                                        )
                                    else:
                                        new_imgs.append(imf)
                                ib["images_from"] = new_imgs

                        cur = dconn.execute(
                            """
                            INSERT INTO chat_messages(
                                session_id, seq, kind, actor_json, locked, reply_to, input_binding_json,
                                raw_text, rendered_text, text, attachments_json, muted_from_ctx, starred,
                                pinned_order, meta_json, created_at, updated_at
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                new_sid,
                                int(m["seq"]),
                                m["kind"],
                                json.dumps(m.get("actor") or {}, ensure_ascii=False),
                                1 if m.get("locked", True) else 0,
                                mapped_reply,
                                json.dumps(ib, ensure_ascii=False) if isinstance(ib, dict) else None,
                                str(m.get("raw_text") or ""),
                                str(m.get("rendered_text") or ""),
                                str(m.get("text") or ""),
                                json.dumps(m.get("attachments") or [], ensure_ascii=False),
                                1 if m.get("muted_from_ctx") else 0,
                                1 if m.get("starred") else 0,
                                m.get("pinned_order"),
                                json.dumps(m.get("meta") or {}, ensure_ascii=False),
                                float(m.get("created_at") or now),
                                float(m.get("updated_at") or now),
                            ),
                        )
                        msg_id_map[old_mid] = int(cur.lastrowid)

                    rewritten_outputs = self._rewrite_message_id_refs(old_s.get("outputs") or [], msg_id_map)
                    pidx = self._first_string_output_index(rewritten_outputs)
                    rewritten_asm = list(rewritten_outputs[pidx]["items"]) if pidx >= 0 else []
                    dconn.execute(
                        "UPDATE chat_sessions SET assembly_json = ?, outputs_json = ? WHERE id = ?",
                        (
                            json.dumps(rewritten_asm, ensure_ascii=False),
                            json.dumps(rewritten_outputs, ensure_ascii=False) if old_s.get("has_explicit_outputs") else "[]",
                            new_sid,
                        ),
                    )

                    snap_id_map: Dict[int, int] = {}
                    for sn in b["snapshots"]:
                        sn_cur = dconn.execute(
                            """
                            INSERT INTO run_snapshots(
                                session_id, project_id, prompt_id, status, pinned, cached_from_prev,
                                seed, trigger_source, replayed_seqs_json, replayed_messages_json,
                                outputs_json, echo_media_json, snapshot_json, error_node_id,
                                error_message, started_at, finished_at, created_at
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                new_sid,
                                target_pid,
                                str(sn.get("prompt_id") or ""),
                                str(sn.get("status") or "completed"),
                                1 if sn.get("pinned") else 0,
                                1 if sn.get("cached_from_prev") else 0,
                                _to_sqlite_i64(sn.get("seed", 0)),
                                str(sn.get("trigger_source") or "comfy_queue"),
                                json.dumps(sn.get("replayed_seqs") or [], ensure_ascii=False),
                                json.dumps(sn.get("replayed_messages") or [], ensure_ascii=False),
                                json.dumps(sn.get("outputs") or [], ensure_ascii=False),
                                json.dumps(sn.get("echo_media") or [], ensure_ascii=False),
                                json.dumps(sn.get("snapshot") or {}, ensure_ascii=False),
                                str(sn.get("error_node_id") or ""),
                                str(sn.get("error_message") or ""),
                                float(sn.get("started_at") or sn.get("created_at") or now),
                                float(sn.get("finished_at") or 0.0),
                                float(sn.get("created_at") or now),
                            ),
                        )
                        if sn.get("id") is not None:
                            snap_id_map[int(sn["id"])] = int(sn_cur.lastrowid)

                    # Remap active_snapshot_id if this session was fixed to a promoted snapshot
                    promoted_rcfg = dict(old_s.get("replay_config") or {})
                    old_active_ref = normalize_active_snapshot_ref(promoted_rcfg.get("active_snapshot_id"))
                    if isinstance(old_active_ref, int):
                        if old_active_ref in snap_id_map:
                            promoted_rcfg["active_snapshot_id"] = snap_id_map[old_active_ref]
                        else:
                            promoted_rcfg.pop("active_snapshot_id", None)
                            promoted_rcfg.pop("snapshot_unlock_seed", None)
                        dconn.execute(
                            "UPDATE chat_sessions SET replay_config_json = ? WHERE id = ?",
                            (json.dumps(promoted_rcfg, ensure_ascii=False), new_sid),
                        )

                    new_srow = dconn.execute("SELECT * FROM chat_sessions WHERE id = ?", (new_sid,)).fetchone()
                    promoted_sessions.append(
                        self._row_to_session(new_srow, message_count=len(b["messages"]), snapshot_count=len(b["snapshots"]))
                    )

                prow_final = dconn.execute("SELECT * FROM workflow_projects WHERE id = ?", (target_pid,)).fetchone()
                scnt_final = dconn.execute(
                    "SELECT COUNT(*) FROM chat_sessions WHERE project_id = ?", (target_pid,)
                ).fetchone()[0]
                final_project = self._row_to_project(prow_final, is_temporary=False, session_count=scnt_final)

            # 4) Migrate any in-memory seed trial cache to new promoted session IDs & remove temp project
            for old_sid, new_sid in session_id_map.items():
                trial_entry = self._trial_cache.pop(old_sid, None)
                if trial_entry is not None:
                    self._trial_cache[new_sid] = {
                        **trial_entry,
                        "session_id": new_sid,
                    }
            self.delete_project(tpid)
            return {
                "project": final_project,
                "merged": merged,
                "session_id_map": session_id_map,
                "sessions": promoted_sessions,
            }

    # --- Chat Sessions (Persistent & In-Memory Temporary) ---

    def resolve_session_id(self, id_or_alias: str) -> Optional[str]:
        """Resolve a session ID or case-insensitive alias across persistent and in-memory temporary stores."""
        key = (id_or_alias or "").strip()
        if not key:
            return None
        stores = (True, False) if is_temp_session_id(key) else (False, True)
        for is_tmp in stores:
            with self._tx(temp=is_tmp) as conn:
                row = conn.execute("SELECT id FROM chat_sessions WHERE id = ?", (key,)).fetchone()
                if row:
                    return str(row["id"])
                row = conn.execute(
                    "SELECT id FROM chat_sessions WHERE LOWER(alias) = LOWER(?) AND alias != ''",
                    (key,),
                ).fetchone()
                if row:
                    return str(row["id"])
        return None

    def _hydrate_session_row(self, conn: sqlite3.Connection, row: sqlite3.Row) -> Dict[str, Any]:
        sid = str(row["id"])
        msgs = [
            self._row_to_message(r)
            for r in conn.execute(
                "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY seq ASC, id ASC", (sid,)
            ).fetchall()
        ]
        turns_cnt = len(self.project_turns_from_messages(msgs))
        snap_row = conn.execute(
            """
            SELECT COUNT(*) AS total,
                   SUM(CASE WHEN status = 'running' THEN 1 ELSE 0 END) AS running_cnt
            FROM run_snapshots WHERE session_id = ?
            """,
            (sid,),
        ).fetchone()
        scnt = int(snap_row["total"] or 0) if snap_row else 0
        rcnt = int(snap_row["running_cnt"] or 0) if snap_row else 0
        out = self._row_to_session(
            row,
            turn_count=turns_cnt,
            message_count=len(msgs),
            snapshot_count=scnt,
            running_snapshot_count=rcnt,
        )
        return out

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Read-only lookup for an existing chat session without implicitly creating it."""
        sid = (session_id or "").strip()
        if not sid:
            return None
        with self._tx(temp=is_temp_session_id(sid)) as conn:
            row = conn.execute("SELECT * FROM chat_sessions WHERE id = ?", (sid,)).fetchone()
            if not row:
                return None
            return self._hydrate_session_row(conn, row)

    def ensure_session(
        self,
        session_id: Optional[str] = None,
        title: str = "默认会话",
        *,
        project_id: str = "",
    ) -> Dict[str, Any]:
        sid = (session_id or "").strip() or "default"
        is_tmp = is_temp_session_id(sid)
        pid = str(project_id or "").strip()
        now = _now_ts()
        with self._tx(temp=is_tmp) as conn:
            row = conn.execute("SELECT * FROM chat_sessions WHERE id = ?", (sid,)).fetchone()
            if row:
                return self._hydrate_session_row(conn, row)
            final_title = (title or "").strip()
            if not final_title or (sid != "default" and final_title == "默认会话"):
                if sid == "default":
                    final_title = "默认会话"
                else:
                    cnt = conn.execute("SELECT COUNT(*) FROM chat_sessions").fetchone()[0]
                    final_title = f"会话 #{cnt + 1}"
            conn.execute(
                """
                INSERT INTO chat_sessions(id, title, project_id, join_mode, append_latest, created_at, updated_at)
                VALUES (?, ?, ?, 'newline', 0, ?, ?)
                """,
                (sid, final_title, pid, now, now),
            )
            row = conn.execute("SELECT * FROM chat_sessions WHERE id = ?", (sid,)).fetchone()
            return self._row_to_session(row, turn_count=0, message_count=0, snapshot_count=0, running_snapshot_count=0)

    def create_session(
        self,
        title: str = "",
        *,
        alias: str = "",
        project_id: str = "",
        parent_session_id: str = "",
        parent_snapshot_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        pid = str(project_id or "").strip()
        is_tmp = is_temp_project_id(pid)
        sid = f"{TEMP_SESSION_PREFIX if is_tmp else 'sess_'}{uuid.uuid4().hex[:10]}"
        now = _now_ts()
        clean_alias = re.sub(r"[\r\n\t]+", " ", str(alias or "")).strip()[:64]
        with self._tx(temp=is_tmp) as conn:
            if pid:
                prow = conn.execute("SELECT id FROM workflow_projects WHERE id = ?", (pid,)).fetchone()
                if not prow:
                    raise ValueError(f"目标项目不存在: {pid}")
            if clean_alias:
                clash = conn.execute(
                    "SELECT id FROM chat_sessions WHERE LOWER(alias) = LOWER(?) AND alias != ''",
                    (clean_alias,),
                ).fetchone()
                if clash:
                    raise ValueError(f"会话别名 '{clean_alias}' 已被占用。")
            if pid:
                cnt = conn.execute(
                    "SELECT COUNT(*) FROM chat_sessions WHERE project_id = ?", (pid,)
                ).fetchone()[0]
            else:
                cnt = conn.execute("SELECT COUNT(*) FROM chat_sessions").fetchone()[0]
            final_title = (title or "").strip() or f"会话 #{cnt + 1}"
            conn.execute(
                """
                INSERT INTO chat_sessions(
                    id, title, alias, project_id, parent_session_id, parent_snapshot_id,
                    join_mode, append_latest, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 'newline', 0, ?, ?)
                """,
                (
                    sid,
                    final_title,
                    clean_alias,
                    pid,
                    str(parent_session_id or ""),
                    int(parent_snapshot_id) if parent_snapshot_id is not None else None,
                    now,
                    now,
                ),
            )
            if pid:
                conn.execute("UPDATE workflow_projects SET updated_at = ? WHERE id = ?", (now, pid))
            row = conn.execute("SELECT * FROM chat_sessions WHERE id = ?", (sid,)).fetchone()
            return self._row_to_session(row, turn_count=0, message_count=0, snapshot_count=0, running_snapshot_count=0)

    def _query_sessions_from_conn(
        self,
        conn: sqlite3.Connection,
        *,
        limit: int,
        project_id: Optional[str],
        include_archived: bool,
        orphan_only: bool,
        order_by_focus: bool,
    ) -> List[Dict[str, Any]]:
        conds: List[str] = []
        params: List[Any] = []
        if orphan_only:
            conds.append("COALESCE(s.project_id, '') = ''")
        elif project_id is not None:
            conds.append("s.project_id = ?")
            params.append(project_id)
        if not include_archived:
            conds.append("s.archived = 0")
        where = ("WHERE " + " AND ".join(conds)) if conds else ""
        order = (
            "ORDER BY s.focused_at DESC, s.pinned DESC, s.archived ASC, s.updated_at DESC"
            if order_by_focus
            else "ORDER BY s.pinned DESC, s.archived ASC, s.updated_at DESC"
        )
        rows = conn.execute(
            f"""
            SELECT s.*,
                   COALESCE(p.name, '') AS project_name,
                   COALESCE(p.workflow_key, '') AS workflow_key
            FROM chat_sessions s
            LEFT JOIN workflow_projects p ON p.id = s.project_id
            {where}
            {order}
            LIMIT ?
            """,
            (*params, int(limit)),
        ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            item = self._hydrate_session_row(conn, r)
            item["project_name"] = str(r["project_name"] or "")
            item["workflow_key"] = str(r["workflow_key"] or "")
            out.append(item)
        return out

    def list_sessions(
        self,
        limit: int = 100,
        *,
        project_id: Optional[str] = None,
        include_temporary: bool = True,
        include_archived: bool = True,
        orphan_only: bool = False,
        ensure_default: bool = False,
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        pid_clean = str(project_id).strip() if project_id is not None else None
        if pid_clean is not None and is_temp_project_id(pid_clean):
            with self._tx(temp=True) as conn:
                return self._query_sessions_from_conn(
                    conn,
                    limit=limit,
                    project_id=pid_clean,
                    include_archived=include_archived,
                    orphan_only=False,
                    order_by_focus=False,
                )

        with self._tx(temp=False) as conn:
            out.extend(
                self._query_sessions_from_conn(
                    conn,
                    limit=limit,
                    project_id=pid_clean,
                    include_archived=include_archived,
                    orphan_only=orphan_only,
                    order_by_focus=False,
                )
            )
        if include_temporary and pid_clean is None and not orphan_only:
            with self._tx(temp=True) as tconn:
                out.extend(
                    self._query_sessions_from_conn(
                        tconn,
                        limit=limit,
                        project_id=None,
                        include_archived=include_archived,
                        orphan_only=False,
                        order_by_focus=False,
                    )
                )
            out.sort(key=lambda s: (0 if s.get("pinned") else 1, 1 if s.get("archived") else 0, -float(s.get("updated_at") or 0.0)))
            out = out[: int(limit)]

        if not out and ensure_default and pid_clean is None and not orphan_only:
            return [self.ensure_session("default")]
        return out

    def list_sessions_with_focus(
        self,
        limit: int = 100,
        *,
        project_id: Optional[str] = None,
        include_temporary: bool = True,
        include_archived: bool = True,
        orphan_only: bool = False,
        ensure_default: bool = False,
    ) -> List[Dict[str, Any]]:
        """List sessions with the most recently focused canvas session sorted to the top."""
        out: List[Dict[str, Any]] = []
        pid_clean = str(project_id).strip() if project_id is not None else None
        if pid_clean is not None and is_temp_project_id(pid_clean):
            with self._tx(temp=True) as conn:
                out = self._query_sessions_from_conn(
                    conn,
                    limit=limit,
                    project_id=pid_clean,
                    include_archived=include_archived,
                    orphan_only=False,
                    order_by_focus=True,
                )
        else:
            with self._tx(temp=False) as conn:
                out.extend(
                    self._query_sessions_from_conn(
                        conn,
                        limit=limit,
                        project_id=pid_clean,
                        include_archived=include_archived,
                        orphan_only=orphan_only,
                        order_by_focus=True,
                    )
                )
            if include_temporary and pid_clean is None and not orphan_only:
                with self._tx(temp=True) as tconn:
                    out.extend(
                        self._query_sessions_from_conn(
                            tconn,
                            limit=limit,
                            project_id=None,
                            include_archived=include_archived,
                            orphan_only=False,
                            order_by_focus=True,
                        )
                    )
                out.sort(
                    key=lambda s: (
                        -float(s.get("focused_at") or 0.0),
                        0 if s.get("pinned") else 1,
                        1 if s.get("archived") else 0,
                        -float(s.get("updated_at") or 0.0),
                    )
                )
                out = out[: int(limit)]

        if not out and ensure_default and pid_clean is None and not orphan_only:
            sess = self.ensure_session("default")
            sess["focused"] = False
            return [sess]
        top_focused_id = out[0]["id"] if out and float(out[0].get("focused_at") or 0.0) > 0 else None
        for item in out:
            item["focused"] = bool(top_focused_id and item["id"] == top_focused_id)
        return out

    def set_session_alias(self, session_id: str, alias: str) -> Dict[str, Any]:
        self.ensure_session(session_id)
        clean_alias = re.sub(r"[\r\n\t]+", " ", str(alias or "")).strip()[:64]
        now = _now_ts()
        with self._tx(temp=is_temp_session_id(session_id)) as conn:
            if clean_alias:
                clash = conn.execute(
                    "SELECT id FROM chat_sessions WHERE LOWER(alias) = LOWER(?) AND alias != '' AND id != ?",
                    (clean_alias, session_id),
                ).fetchone()
                if clash:
                    raise ValueError(f"会话别名 '{clean_alias}' 已被其他会话占用。")
            conn.execute(
                "UPDATE chat_sessions SET alias = ?, updated_at = ? WHERE id = ?",
                (clean_alias, now, session_id),
            )
            row = conn.execute("SELECT * FROM chat_sessions WHERE id = ?", (session_id,)).fetchone()
            return self._hydrate_session_row(conn, row)

    def set_session_focus(
        self,
        session_id: str,
        *,
        node_id: str = "",
        node_title: str = "",
        snapshot_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.ensure_session(session_id)
        now = _now_ts()
        with self._tx(temp=is_temp_session_id(session_id)) as conn:
            row = conn.execute("SELECT * FROM chat_sessions WHERE id = ?", (session_id,)).fetchone()
            try:
                rcfg = json.loads(row["replay_config_json"] or "{}")
                if not isinstance(rcfg, dict):
                    rcfg = {}
            except Exception:
                rcfg = {}
            if snapshot_mode is not None:
                sm = str(snapshot_mode).strip().lower()
                if sm == "final_only":
                    rcfg["privacy_mode"] = "final_only"
                elif sm == "session" and rcfg.get("privacy_mode") != "final_only":
                    rcfg["privacy_mode"] = "session"
            conn.execute(
                """
                UPDATE chat_sessions
                SET focused_node_id = ?, focused_node_title = ?, focused_at = ?, replay_config_json = ?
                WHERE id = ?
                """,
                (
                    str(node_id or "")[:64],
                    str(node_title or "")[:120],
                    now,
                    json.dumps(rcfg, ensure_ascii=False),
                    session_id,
                ),
            )
            updated = conn.execute("SELECT * FROM chat_sessions WHERE id = ?", (session_id,)).fetchone()
            return self._hydrate_session_row(conn, updated)

    @staticmethod
    def validate_outputs_mutation(
        existing_outputs: List[Dict[str, Any]],
        proposed_outputs: List[Dict[str, Any]],
    ) -> Tuple[bool, str]:
        """Anti-disconnect guardrail: forbid deleting/reordering existing ports, changing kind, or non-string slot 0."""
        if not isinstance(proposed_outputs, list) or not proposed_outputs:
            return False, "ANTI_DISCONNECT: 输出端口列表不能为空。"
        first_output = proposed_outputs[0]
        if not isinstance(first_output, dict) or str(first_output.get("kind") or "string").lower() != "string":
            return False, "ANTI_DISCONNECT: 0 号输出端口必须保持为 STRING 类型。"
        if len(proposed_outputs) < len(existing_outputs):
            return False, "ANTI_DISCONNECT: 严禁删除既有输出端口，以免画布下游连线静默断线。"
        for idx, old_port in enumerate(existing_outputs):
            new_port = proposed_outputs[idx]
            if not isinstance(new_port, dict):
                return False, f"ANTI_DISCONNECT: 端口 #{idx + 1} 结构无效。"
            old_id = str(old_port.get("id") or "")
            new_id = str(new_port.get("id") or "")
            old_name = str(old_port.get("name") or "")
            new_name = str(new_port.get("name") or "")
            if old_id and new_id != old_id:
                return False, f"ANTI_DISCONNECT: 不能修改已存在端口「{old_name or idx + 1}」的 id（{old_id} -> {new_id}）。"
            if old_name and new_name and old_name.casefold() != new_name.casefold() and not old_id:
                return False, f"ANTI_DISCONNECT: 严禁重排或替换既有端口「{old_name}」(#{idx + 1})。"
            old_kind = str(old_port.get("kind") or "string").lower()
            new_kind = str(new_port.get("kind") or "string").lower()
            if old_kind != new_kind:
                return False, f"ANTI_DISCONNECT: 严禁变更既有端口「{old_name or idx + 1}」的类型（{old_kind} -> {new_kind}）。"
        return True, ""

    def bind_session_output(
        self,
        session_id: str,
        *,
        port_name: str = "prompt",
        kind: str = "string",
        items: Optional[List[Dict[str, Any]]] = None,
        image_filename: Optional[str] = None,
        image_source: Optional[str] = None,
        create_if_missing: bool = True,
        turn_seq: Optional[int] = None,
        turn_role: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Update an existing named output port or append a new one under anti-disconnect guardrails."""
        sess = self.ensure_session(session_id)
        if not sess.get("has_explicit_outputs"):
            existing_outputs = [dict(o) for o in self.get_effective_outputs(session_id)]
        else:
            existing_outputs = [dict(o) for o in (sess.get("outputs") or [])]
        target_name = str(port_name or "prompt").strip() or "prompt"
        target_kind = "image" if str(kind or "string").strip().lower() == "image" else "string"

        match_idx = -1
        for idx, o in enumerate(existing_outputs):
            if str(o.get("name") or "").strip().casefold() == target_name.casefold() or str(o.get("id") or "") == target_name:
                match_idx = idx
                break

        proposed = [dict(o) for o in existing_outputs]
        if match_idx >= 0:
            cur_port = dict(proposed[match_idx])
            cur_kind = str(cur_port.get("kind") or "string").lower()
            if cur_kind != target_kind:
                raise ValueError(
                    f"ANTI_DISCONNECT: 既有端口「{cur_port.get('name')}」类型为 {cur_kind}，严禁变更为 {target_kind}。"
                )
            if cur_kind == "string":
                cur_port["items"] = list(items) if items is not None else list(cur_port.get("items") or [])
            else:
                src = str(image_source or ("attachment" if image_filename else cur_port.get("source") or "unbound")).lower()
                if src not in ("attachment", "wired", "unbound"):
                    src = "unbound"
                cur_port["source"] = src
                if src == "attachment":
                    fn = Path(str(image_filename or cur_port.get("filename") or "")).name
                    cur_port["filename"] = fn
                    cur_port["image_name"] = fn[:64]
                else:
                    cur_port["filename"] = ""
                    cur_port["image_name"] = ""
                if turn_seq is not None:
                    cur_port["turn_seq"] = int(turn_seq)
                if turn_role:
                    cur_port["turn_role"] = str(turn_role)
            proposed[match_idx] = cur_port
        else:
            if not create_if_missing:
                raise ValueError(f"输出端口「{target_name}」不存在且 create_if_missing=False。")
            if target_kind == "string":
                proposed.append({
                    "id": f"out_{uuid.uuid4().hex[:6]}",
                    "name": target_name,
                    "kind": "string",
                    "items": list(items or []),
                })
            else:
                src = str(image_source or ("attachment" if image_filename else "unbound")).lower()
                if src not in ("attachment", "wired", "unbound"):
                    src = "unbound"
                fn = Path(str(image_filename or "")).name if src == "attachment" else ""
                new_port: Dict[str, Any] = {
                    "id": f"out_img_{uuid.uuid4().hex[:6]}",
                    "name": target_name,
                    "kind": "image",
                    "source": src,
                    "filename": fn,
                    "image_name": fn[:64] if fn else "",
                }
                if turn_seq is not None:
                    new_port["turn_seq"] = int(turn_seq)
                if turn_role:
                    new_port["turn_role"] = str(turn_role)
                proposed.append(new_port)

        ok, err = self.validate_outputs_mutation(existing_outputs, proposed)
        if not ok:
            raise ValueError(err)
        return self.update_session(session_id, {"outputs": proposed})

    def update_session(self, session_id: str, patch: Dict[str, Any]) -> Dict[str, Any]:
        self.ensure_session(session_id)
        is_tmp = is_temp_session_id(session_id)
        with self._tx(temp=is_tmp) as conn:
            row = conn.execute("SELECT * FROM chat_sessions WHERE id = ?", (session_id,)).fetchone()
            title = str(patch.get("title", row["title"])).strip() or row["title"]
            join_mode = str(patch.get("join_mode", row["join_mode"]))
            if join_mode not in ("newline", "comma"):
                join_mode = "newline"
            append_latest = 1 if patch.get("append_latest", bool(row["append_latest"])) else 0
            pinned_val = 1 if patch.get("pinned", bool(row["pinned"])) else 0
            archived_val = 1 if patch.get("archived", bool(row["archived"])) else 0
            project_id_val = str(row["project_id"] or "")
            if "project_id" in patch:
                new_pid = str(patch.get("project_id") or "").strip()
                if is_tmp and not is_temp_project_id(new_pid):
                    raise ValueError("临时会话不能直接归属持久项目，请先在 ComfyUI 中保存工作流 (isPersisted=true)。")
                if not is_tmp and is_temp_project_id(new_pid):
                    raise ValueError("持久会话不能移入临时项目。")
                if new_pid:
                    prow = conn.execute("SELECT id FROM workflow_projects WHERE id = ?", (new_pid,)).fetchone()
                    if not prow:
                        raise ValueError(f"目标项目不存在: {new_pid}")
                project_id_val = new_pid
            existing_sess = self._row_to_session(row)
            existing_asm = existing_sess["assembly_items"]
            existing_outputs = existing_sess["outputs"]
            now = _now_ts()

            alias_val = str(row["alias"] or "")
            if "alias" in patch:
                alias_val = re.sub(r"[\r\n\t]+", " ", str(patch.get("alias") or "")).strip()[:64]
                if alias_val:
                    clash = conn.execute(
                        "SELECT id FROM chat_sessions WHERE LOWER(alias) = LOWER(?) AND alias != '' AND id != ?",
                        (alias_val, session_id),
                    ).fetchone()
                    if clash:
                        raise ValueError(f"会话别名 '{alias_val}' 已被其他会话占用。")

            rcfg = dict(existing_sess.get("replay_config") or {})
            if isinstance(patch.get("replay_config"), dict):
                rcfg.update(patch["replay_config"])
            if "active_snapshot_id" in patch:
                rcfg["active_snapshot_id"] = patch.get("active_snapshot_id")
            if "snapshot_unlock_seed" in patch:
                rcfg["snapshot_unlock_seed"] = bool(patch.get("snapshot_unlock_seed"))
            if "active_snapshot_id" in rcfg:
                norm_ref = normalize_active_snapshot_ref(rcfg.get("active_snapshot_id"))
                if norm_ref is None:
                    rcfg.pop("active_snapshot_id", None)
                    rcfg.pop("snapshot_unlock_seed", None)
                else:
                    rcfg["active_snapshot_id"] = norm_ref
                    rcfg["snapshot_unlock_seed"] = bool(rcfg.get("snapshot_unlock_seed", False))
            elif "snapshot_unlock_seed" in rcfg:
                rcfg["snapshot_unlock_seed"] = bool(rcfg.get("snapshot_unlock_seed", False))
            sm_raw = patch.get("snapshot_mode") or patch.get("privacy_mode")
            if sm_raw is not None:
                sm = str(sm_raw).strip().lower()
                if sm in ("session", "final_only"):
                    rcfg["privacy_mode"] = sm

            valid_ids = {
                int(r["id"])
                for r in conn.execute("SELECT id FROM chat_messages WHERE session_id = ?", (session_id,)).fetchall()
            }

            if "outputs" in patch:
                outputs = self._normalize_outputs(
                    patch.get("outputs"),
                    fallback_assembly=existing_asm,
                    valid_turn_ids=valid_ids,
                )
                primary_idx = self._first_string_output_index(outputs)
                items = list(outputs[primary_idx]["items"]) if primary_idx >= 0 else []
                conn.execute("UPDATE chat_messages SET pinned_order = NULL WHERE session_id = ?", (session_id,))
                pin_idx = 1
                for item in items:
                    if item["type"] in ("turn", "message"):
                        ref_id = int(item.get("turn_id") if item["type"] == "turn" else item.get("message_id"))
                        conn.execute(
                            "UPDATE chat_messages SET pinned_order = ?, updated_at = ? WHERE session_id = ? AND id = ?",
                            (pin_idx, now, session_id, ref_id),
                        )
                        pin_idx += 1
                append_latest = 1 if any(i["type"] == "latest" for i in items) else 0
                assembly_json = json.dumps(items, ensure_ascii=False)
                outputs_json = json.dumps(outputs, ensure_ascii=False)
            elif "assembly_items" in patch:
                items = self._normalize_assembly_items(patch.get("assembly_items"), valid_turn_ids=valid_ids)
                conn.execute("UPDATE chat_messages SET pinned_order = NULL WHERE session_id = ?", (session_id,))
                pin_idx = 1
                for item in items:
                    if item["type"] in ("turn", "message"):
                        ref_id = int(item.get("turn_id") if item["type"] == "turn" else item.get("message_id"))
                        conn.execute(
                            "UPDATE chat_messages SET pinned_order = ?, updated_at = ? WHERE session_id = ? AND id = ?",
                            (pin_idx, now, session_id, ref_id),
                        )
                        pin_idx += 1
                append_latest = 1 if any(i["type"] == "latest" for i in items) else 0
                assembly_json = json.dumps(items, ensure_ascii=False)
                outputs = [dict(o) for o in existing_outputs]
                primary_idx = self._first_string_output_index(outputs)
                if primary_idx >= 0:
                    outputs[primary_idx] = {**outputs[primary_idx], "items": items}
                else:
                    outputs.insert(0, {"id": "out_prompt", "name": "prompt", "kind": "string", "items": items})
                outputs_json = json.dumps(outputs, ensure_ascii=False)
            else:
                items = list(existing_asm)
                outputs = [dict(o) for o in existing_outputs]
                if "append_latest" in patch and items:
                    has_latest = any(i["type"] == "latest" for i in items)
                    if append_latest and not has_latest:
                        items.append({"id": "latest", "type": "latest"})
                    elif not append_latest and has_latest:
                        items = [i for i in items if i["type"] != "latest"]
                    primary_idx = self._first_string_output_index(outputs)
                    if primary_idx >= 0:
                        outputs[primary_idx] = {**outputs[primary_idx], "items": items}
                assembly_json = json.dumps(items, ensure_ascii=False)
                outputs_json = (
                    json.dumps(outputs, ensure_ascii=False)
                    if existing_sess.get("has_explicit_outputs") or ("append_latest" in patch and items)
                    else (row["outputs_json"] or "[]")
                )

            conn.execute(
                """
                UPDATE chat_sessions
                SET title = ?, alias = ?, project_id = ?, pinned = ?, archived = ?,
                    join_mode = ?, append_latest = ?, assembly_json = ?,
                    outputs_json = ?, replay_config_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    title,
                    alias_val,
                    project_id_val,
                    pinned_val,
                    archived_val,
                    join_mode,
                    append_latest,
                    assembly_json,
                    outputs_json,
                    json.dumps(rcfg, ensure_ascii=False),
                    now,
                    session_id,
                ),
            )
            if "project_id" in patch:
                conn.execute(
                    "UPDATE run_snapshots SET project_id = ? WHERE session_id = ?",
                    (project_id_val, session_id),
                )
            updated = conn.execute("SELECT * FROM chat_sessions WHERE id = ?", (session_id,)).fetchone()
            return self._hydrate_session_row(conn, updated)

    def move_session_to_project(self, session_id: str, target_project_id: str) -> Dict[str, Any]:
        """Move a persistent session (including legacy orphan sessions) into a target persistent project."""
        sid = str(session_id or "").strip()
        pid = str(target_project_id or "").strip()
        if is_temp_session_id(sid):
            raise ValueError("临时会话不能手动移入持久项目，请在 ComfyUI 中保存工作流 (isPersisted=true)。")
        if not pid or is_temp_project_id(pid):
            raise ValueError("目标项目必须是已绑定工作流的持久项目。")
        if self.get_session(sid) is None:
            raise KeyError(f"会话不存在: {sid}")
        return self.update_session(sid, {"project_id": pid})

    def fork_session(
        self,
        source_session_id: str,
        *,
        title: str = "",
        up_to_message_id: Optional[int] = None,
        from_snapshot_id: Optional[int] = None,
        target_project_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Fork a session (optionally truncated to a message, or materialized from a run snapshot)."""
        src_sid = str(source_session_id or "").strip()
        src = self.get_session(src_sid)
        if src is None:
            raise KeyError(f"源会话不存在: {src_sid}")
        is_tmp = is_temp_session_id(src_sid)
        dest_pid = str(target_project_id if target_project_id is not None else src.get("project_id") or "").strip()
        if is_tmp and not is_temp_project_id(dest_pid):
            dest_pid = str(src.get("project_id") or "")
        if not is_tmp and is_temp_project_id(dest_pid):
            raise ValueError("持久会话不能 Fork 到临时工作流中。")

        src_msgs = self.list_messages(src_sid)
        snap_obj: Optional[Dict[str, Any]] = None
        if from_snapshot_id is not None:
            snap_obj = self.get_run_snapshot(int(from_snapshot_id))
            if snap_obj is None or snap_obj.get("session_id") != src_sid:
                raise KeyError(f"快照不存在或不属于该会话: {from_snapshot_id}")

        replayed_by_seq: Dict[int, Dict[str, Any]] = {}
        if snap_obj is not None:
            for rm in snap_obj.get("replayed_messages") or []:
                if isinstance(rm, dict) and rm.get("seq") is not None:
                    replayed_by_seq[int(rm["seq"])] = rm

        kept_msgs: List[Dict[str, Any]] = []
        for m in src_msgs:
            mc = dict(m)
            rm = replayed_by_seq.get(int(m["seq"]))
            if rm is not None:
                if "rendered_text" in rm:
                    mc["rendered_text"] = str(rm.get("rendered_text") or "")
                if "text" in rm:
                    mc["text"] = str(rm.get("text") or "")
                if isinstance(rm.get("attachments"), list):
                    mc["attachments"] = [dict(a) for a in rm["attachments"] if isinstance(a, dict)]
            kept_msgs.append(mc)
            if up_to_message_id is not None and int(m["id"]) == int(up_to_message_id):
                break

        base_title = str(src.get("title") or src_sid).strip()
        if title.strip():
            new_title = title.strip()
        elif snap_obj is not None:
            new_title = f"{base_title} (快照 #{snap_obj['id']} 分叉)"
        else:
            new_title = f"{base_title} (分叉)"

        created = self.create_session(
            title=new_title,
            project_id=dest_pid,
            parent_session_id=src_sid,
            parent_snapshot_id=(
                int(snap_obj["id"])
                if (snap_obj is not None and int(snap_obj["id"]) > 0)
                else None
            ),
        )
        new_sid = created["id"]
        now = _now_ts()

        with self._tx(temp=is_tmp) as conn:
            id_map: Dict[int, int] = {}
            for m in kept_msgs:
                old_mid = int(m["id"])
                mapped_reply = id_map.get(int(m["reply_to"])) if m.get("reply_to") is not None else None
                ib = m.get("input_binding")
                if isinstance(ib, dict):
                    ib = dict(ib)
                    tf = ib.get("text_from")
                    if isinstance(tf, dict) and tf.get("message_id") is not None:
                        tf_old = int(tf["message_id"])
                        if tf_old in id_map:
                            ib["text_from"] = {**tf, "message_id": id_map[tf_old]}
                    if isinstance(ib.get("images_from"), list):
                        ib["images_from"] = [
                            (
                                {**imf, "message_id": id_map[int(imf["message_id"])]}
                                if isinstance(imf, dict)
                                and imf.get("message_id") is not None
                                and int(imf["message_id"]) in id_map
                                else imf
                            )
                            for imf in ib["images_from"]
                        ]
                cur = conn.execute(
                    """
                    INSERT INTO chat_messages(
                        session_id, seq, kind, actor_json, locked, reply_to, input_binding_json,
                        raw_text, rendered_text, text, attachments_json, muted_from_ctx, starred,
                        pinned_order, meta_json, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_sid,
                        int(m["seq"]),
                        m["kind"],
                        json.dumps(m.get("actor") or {}, ensure_ascii=False),
                        1 if m.get("locked", True) else 0,
                        mapped_reply,
                        json.dumps(ib, ensure_ascii=False) if isinstance(ib, dict) else None,
                        str(m.get("raw_text") or ""),
                        str(m.get("rendered_text") or ""),
                        str(m.get("text") or ""),
                        json.dumps(m.get("attachments") or [], ensure_ascii=False),
                        1 if m.get("muted_from_ctx") else 0,
                        1 if m.get("starred") else 0,
                        m.get("pinned_order"),
                        json.dumps(m.get("meta") or {}, ensure_ascii=False),
                        now,
                        now,
                    ),
                )
                id_map[old_mid] = int(cur.lastrowid)

            rewritten_outputs = self._rewrite_message_id_refs(src.get("outputs") or [], id_map)
            pidx = self._first_string_output_index(rewritten_outputs)
            rewritten_asm = list(rewritten_outputs[pidx]["items"]) if pidx >= 0 else []
            fork_rcfg = dict(src.get("replay_config") or {})
            fork_rcfg.pop("active_snapshot_id", None)
            fork_rcfg.pop("snapshot_unlock_seed", None)
            conn.execute(
                """
                UPDATE chat_sessions
                SET join_mode = ?, append_latest = ?, assembly_json = ?, outputs_json = ?,
                    replay_config_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    src.get("join_mode") or "newline",
                    1 if src.get("append_latest") else 0,
                    json.dumps(rewritten_asm, ensure_ascii=False),
                    json.dumps(rewritten_outputs, ensure_ascii=False) if src.get("has_explicit_outputs") else "[]",
                    json.dumps(fork_rcfg, ensure_ascii=False),
                    now,
                    new_sid,
                ),
            )
            row = conn.execute("SELECT * FROM chat_sessions WHERE id = ?", (new_sid,)).fetchone()
            return self._hydrate_session_row(conn, row)

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            self._trial_cache.pop(session_id, None)
        with self._tx(temp=is_temp_session_id(session_id)) as conn:
            conn.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM chat_turns WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM run_snapshots WHERE session_id = ?", (session_id,))
            cur = conn.execute("DELETE FROM chat_sessions WHERE id = ?", (session_id,))
            return cur.rowcount > 0

    # --- Seed-Keyed In-Memory Trial Cache (WYSIWYG Studio Trial -> ComfyRun Reuse) ---

    def compute_session_revision(self, session_id: str) -> str:
        """Compute deterministic content revision hash for a session (ignores Echo messages & Snapshot Fix toggle)."""
        sid = str(session_id or "").strip()
        if not sid:
            return ""
        sess = self.get_session(sid)
        if sess is None:
            return ""
        rcfg = dict(sess.get("replay_config") or {})
        rcfg.pop("active_snapshot_id", None)
        rcfg.pop("snapshot_unlock_seed", None)
        msgs = self.list_messages(sid)
        msg_payload: List[Dict[str, Any]] = []
        for m in msgs:
            actor = m.get("actor") or {}
            if str(actor.get("origin") or "").lower() == "echo" or str(actor.get("protocol") or "").upper() == "ECHO":
                continue
            msg_payload.append(
                {
                    "id": m.get("id"),
                    "seq": m.get("seq"),
                    "locked": bool(m.get("locked", True)),
                    "muted": bool(m.get("muted_from_ctx", False)),
                    "pin": m.get("pinned_order"),
                    "raw": m.get("raw_text", ""),
                    "rendered": m.get("rendered_text", ""),
                    "text": m.get("text", ""),
                    "actor": actor,
                    "ib": m.get("input_binding"),
                    "meta": m.get("meta"),
                    "atts": m.get("attachments"),
                }
            )
        digest_src = json.dumps(
            {
                "join_mode": sess.get("join_mode", "newline"),
                "append_latest": bool(sess.get("append_latest", False)),
                "outputs": sess.get("outputs") or [],
                "rcfg": rcfg,
                "messages": msg_payload,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha1(digest_src.encode("utf-8", errors="ignore")).hexdigest()

    def set_session_trial(
        self,
        session_id: str,
        *,
        seed: int,
        revision: str,
        result: Dict[str, Any],
        external_text: str = "",
        rules_enabled: bool = True,
        uses_wired_image: bool = False,
    ) -> Dict[str, Any]:
        """Store the latest seed-keyed WYSIWYG trial computation for `session_id` (memory-only, auto-overwritten)."""
        sid = str(session_id or "").strip()
        assembled = dict(result.get("assembled") or {})
        entry: Dict[str, Any] = {
            "session_id": sid,
            "seed": int(seed),
            "revision": str(revision or ""),
            "external_text": str(external_text or ""),
            "rules_enabled": bool(rules_enabled),
            "uses_wired_image": bool(uses_wired_image),
            "prompt": str(result.get("prompt") or assembled.get("prompt") or ""),
            "negative": str(result.get("negative") or assembled.get("negative") or ""),
            "raw_prompt": str(result.get("raw_prompt") or assembled.get("raw_prompt") or ""),
            "assembled": assembled,
            "replayed_seqs": list(result.get("replayed_seqs") or []),
            "fallback_seqs": list(result.get("fallback_seqs") or []),
            "replayed_messages": list(result.get("replayed_messages") or []),
            "dependency_notices": dict(result.get("dependency_notices") or {}),
            "created_at": _now_ts(),
        }
        with self._lock:
            self._trial_cache[sid] = entry
            return dict(entry)

    def get_session_trial(
        self,
        session_id: str,
        *,
        seed: Optional[int] = None,
        revision: Optional[str] = None,
        external_text: Optional[str] = None,
        rules_enabled: Optional[bool] = None,
    ) -> Optional[Dict[str, Any]]:
        """Lookup cached WYSIWYG trial output; returns hit ONLY when seed, revision & inputs match."""
        sid = str(session_id or "").strip()
        if not sid:
            return None
        with self._lock:
            entry = self._trial_cache.get(sid)
            if entry is None:
                return None
            if seed is not None and int(entry.get("seed", 0)) != int(seed):
                return None
            if revision is not None and str(entry.get("revision") or "") != str(revision):
                return None
            if external_text is not None and str(entry.get("external_text") or "") != str(external_text):
                return None
            if rules_enabled is not None and bool(entry.get("rules_enabled", True)) != bool(rules_enabled):
                return None
            return dict(entry)

    def clear_session_trial(self, session_id: str) -> bool:
        sid = str(session_id or "").strip()
        if not sid:
            return False
        with self._lock:
            return self._trial_cache.pop(sid, None) is not None

    def _clear_dangling_active_snapshot_locked(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        removed_refs: set,
    ) -> None:
        """If a session's active Fix snapshot ref was deleted/cleared, reset it cleanly to live session mode."""
        row = conn.execute(
            "SELECT replay_config_json FROM chat_sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        if not row:
            return
        try:
            rcfg = json.loads(row["replay_config_json"] or "{}")
            if not isinstance(rcfg, dict):
                return
        except Exception:
            return
        cur_ref = normalize_active_snapshot_ref(rcfg.get("active_snapshot_id"))
        if cur_ref is not None and cur_ref in removed_refs:
            rcfg.pop("active_snapshot_id", None)
            rcfg.pop("snapshot_unlock_seed", None)
            conn.execute(
                "UPDATE chat_sessions SET replay_config_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(rcfg, ensure_ascii=False), _now_ts(), session_id),
            )

    def resolve_active_fixed_snapshot(
        self,
        session_id: str,
        composer_state: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[Dict[str, Any]], bool, Optional[int]]:
        """Resolve `(fixed_snapshot, unlock_seed, requested_ref)` for Snapshot Fix replay mode.

        Precedence:
          1. Explicit `active_snapshot_override` in `composer_state` (WebUI per-run injection)
          2. `session.replay_config.active_snapshot_id` (single source of truth across Node & WebUI)
          3. Fallback `composer_state.active_snapshot_id` (direct programmatic/offline invocation)
        """
        sid = str(session_id or "").strip()
        state = composer_state if isinstance(composer_state, dict) else {}
        sess = self.get_session(sid) if sid else None
        rcfg = (sess or {}).get("replay_config") if isinstance((sess or {}).get("replay_config"), dict) else {}

        requested_ref: Optional[int] = None
        unlock_seed = False

        if "active_snapshot_override" in state:
            requested_ref = normalize_active_snapshot_ref(state.get("active_snapshot_override"))
            unlock_seed = bool(state.get("snapshot_unlock_seed", False))
        elif "active_snapshot_id" in rcfg:
            requested_ref = normalize_active_snapshot_ref(rcfg.get("active_snapshot_id"))
            unlock_seed = bool(rcfg.get("snapshot_unlock_seed", False))
        elif "active_snapshot_id" in state:
            requested_ref = normalize_active_snapshot_ref(state.get("active_snapshot_id"))
            unlock_seed = bool(state.get("snapshot_unlock_seed", False))

        if requested_ref is None:
            return None, False, None
        snap = self.get_run_snapshot(int(requested_ref))
        if snap is not None and (
            snap.get("status") != "completed" or (sid and str(snap.get("session_id") or "") != sid)
        ):
            return None, unlock_seed, requested_ref
        return snap, unlock_seed, requested_ref

    # --- Run Snapshots (Bound to ComfyUI full run prompt_id; Option A: frozen + bounded retention) ---

    def _enforce_snapshot_retention_locked(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        retention_limit: int = DEFAULT_SNAPSHOT_RETENTION_LIMIT,
    ) -> int:
        """Option A retention policy: keep at most `retention_limit` unpinned finalized snapshots per session.

        Protects the session's currently selected Fix snapshot (`replay_config.active_snapshot_id`) from auto-pruning.
        """
        limit = max(1, int(retention_limit or DEFAULT_SNAPSHOT_RETENTION_LIMIT))
        protected_id: Optional[int] = None
        srow = conn.execute(
            "SELECT replay_config_json FROM chat_sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        if srow:
            try:
                rcfg = json.loads(srow["replay_config_json"] or "{}")
                ref = normalize_active_snapshot_ref(rcfg.get("active_snapshot_id") if isinstance(rcfg, dict) else None)
                if isinstance(ref, int):
                    protected_id = ref
            except Exception:
                pass
        rows = conn.execute(
            """
            SELECT id FROM run_snapshots
            WHERE session_id = ? AND pinned = 0 AND status != 'running'
            ORDER BY created_at DESC, id DESC
            """,
            (session_id,),
        ).fetchall()
        candidates = [int(r["id"]) for r in rows if int(r["id"]) != protected_id]
        if len(candidates) <= limit:
            return 0
        to_delete = candidates[limit:]
        placeholders = ",".join("?" for _ in to_delete)
        cur = conn.execute(f"DELETE FROM run_snapshots WHERE id IN ({placeholders})", to_delete)
        return int(cur.rowcount or 0)

    def begin_run_snapshot(
        self,
        *,
        prompt_id: str,
        session_id: str,
        project_id: str = "",
        seed: int = 0,
        trigger_source: str = "comfy_queue",
        cached_from_prev: bool = False,
        replayed_seqs: Optional[List[int]] = None,
        replayed_messages: Optional[List[Dict[str, Any]]] = None,
        outputs: Optional[List[Dict[str, Any]]] = None,
        snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Step 1 of ComfyUI run lifecycle: open (or reuse) a 'running' snapshot for `(prompt_id, session_id)`."""
        sid = str(session_id or "").strip()
        pid_run = str(prompt_id or "").strip()
        sess = self.get_session(sid)
        if sess is None:
            sess = self.ensure_session(sid, project_id=project_id)
        eff_project_id = str(sess.get("project_id") or "").strip()
        if project_id and project_id != eff_project_id:
            raise ValueError("运行快照与会话的项目归属不一致。")
        now = _now_ts()
        with self._tx(temp=is_temp_session_id(sid)) as conn:
            if pid_run:
                existing = conn.execute(
                    "SELECT * FROM run_snapshots WHERE prompt_id = ? AND session_id = ? ORDER BY id DESC LIMIT 1",
                    (pid_run, sid),
                ).fetchone()
                if existing is not None:
                    return self._row_to_run_snapshot(existing)
            cur = conn.execute(
                """
                INSERT INTO run_snapshots(
                    session_id, project_id, prompt_id, status, pinned, cached_from_prev,
                    seed, trigger_source, replayed_seqs_json, replayed_messages_json,
                    outputs_json, echo_media_json, snapshot_json, error_node_id,
                    error_message, started_at, finished_at, created_at
                )
                VALUES (?, ?, ?, 'running', 0, ?, ?, ?, ?, ?, ?, '[]', ?, '', '', ?, 0, ?)
                """,
                (
                    sid,
                    eff_project_id,
                    pid_run,
                    1 if cached_from_prev else 0,
                    _to_sqlite_i64(seed),
                    str(trigger_source or "comfy_queue"),
                    json.dumps(list(replayed_seqs or []), ensure_ascii=False),
                    json.dumps(list(replayed_messages or []), ensure_ascii=False),
                    json.dumps(list(outputs or []), ensure_ascii=False),
                    json.dumps(dict(snapshot or {}), ensure_ascii=False),
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM run_snapshots WHERE id = ?", (cur.lastrowid,)).fetchone()
            return self._row_to_run_snapshot(row)

    def update_run_snapshot_execution(
        self,
        *,
        prompt_id: str,
        session_id: str,
        project_id: str = "",
        seed: int = 0,
        trigger_source: str = "comfy_queue",
        replayed_seqs: Optional[List[int]] = None,
        replayed_messages: Optional[List[Dict[str, Any]]] = None,
        outputs: Optional[List[Dict[str, Any]]] = None,
        snapshot: Optional[Dict[str, Any]] = None,
        cached_from_prev: bool = False,
        finalize_immediately: bool = False,
        retention_limit: int = DEFAULT_SNAPSHOT_RETENTION_LIMIT,
    ) -> Dict[str, Any]:
        """Step 2 of ComfyUI run lifecycle: record XCN_EveryPrompt replay output into the active run snapshot."""
        sid = str(session_id or "").strip()
        pid_run = str(prompt_id or "").strip()
        sess = self.get_session(sid) or self.ensure_session(sid, project_id=project_id)
        eff_project_id = str(sess.get("project_id") or "").strip()
        if project_id and project_id != eff_project_id:
            raise ValueError("运行快照与会话的项目归属不一致。")
        now = _now_ts()
        with self._tx(temp=is_temp_session_id(sid)) as conn:
            existing = None
            if pid_run:
                existing = conn.execute(
                    "SELECT * FROM run_snapshots WHERE prompt_id = ? AND session_id = ? ORDER BY id DESC LIMIT 1",
                    (pid_run, sid),
                ).fetchone()
            status_val = "completed" if finalize_immediately else "running"
            fin_at = now if finalize_immediately else 0.0
            if existing is not None:
                if existing["status"] != "running":
                    return self._row_to_run_snapshot(existing)
                conn.execute(
                    """
                    UPDATE run_snapshots
                    SET project_id = CASE WHEN project_id = '' THEN ? ELSE project_id END,
                        seed = ?,
                        trigger_source = ?,
                        cached_from_prev = ?,
                        replayed_seqs_json = ?,
                        replayed_messages_json = ?,
                        outputs_json = ?,
                        snapshot_json = ?,
                        status = CASE WHEN status = 'running' THEN ? ELSE status END,
                        finished_at = CASE WHEN status = 'running' AND ? > 0 THEN ? ELSE finished_at END
                    WHERE id = ?
                    """,
                    (
                        eff_project_id,
                        _to_sqlite_i64(seed),
                        str(trigger_source or "comfy_queue"),
                        1 if cached_from_prev else 0,
                        json.dumps(list(replayed_seqs or []), ensure_ascii=False),
                        json.dumps(list(replayed_messages or []), ensure_ascii=False),
                        json.dumps(list(outputs or []), ensure_ascii=False),
                        json.dumps(dict(snapshot or {}), ensure_ascii=False),
                        status_val,
                        fin_at,
                        fin_at,
                        int(existing["id"]),
                    ),
                )
                snap_id = int(existing["id"])
            else:
                cur = conn.execute(
                    """
                    INSERT INTO run_snapshots(
                        session_id, project_id, prompt_id, status, pinned, cached_from_prev,
                        seed, trigger_source, replayed_seqs_json, replayed_messages_json,
                        outputs_json, echo_media_json, snapshot_json, error_node_id,
                        error_message, started_at, finished_at, created_at
                    )
                    VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, '[]', ?, '', '', ?, ?, ?)
                    """,
                    (
                        sid,
                        eff_project_id,
                        pid_run,
                        status_val,
                        1 if cached_from_prev else 0,
                        _to_sqlite_i64(seed),
                        str(trigger_source or "comfy_queue"),
                        json.dumps(list(replayed_seqs or []), ensure_ascii=False),
                        json.dumps(list(replayed_messages or []), ensure_ascii=False),
                        json.dumps(list(outputs or []), ensure_ascii=False),
                        json.dumps(dict(snapshot or {}), ensure_ascii=False),
                        now,
                        fin_at,
                        now,
                    ),
                )
                snap_id = int(cur.lastrowid)
            if finalize_immediately:
                self._enforce_snapshot_retention_locked(conn, sid, retention_limit)
            row = conn.execute("SELECT * FROM run_snapshots WHERE id = ?", (snap_id,)).fetchone()
            return self._row_to_run_snapshot(row)

    def append_run_snapshot_echo(
        self,
        *,
        session_id: str,
        media_items: List[Dict[str, Any]],
        prompt_id: str = "",
        role_name: str = "工作流回流",
        caption: str = "",
        node_id: str = "",
        retention_limit: int = DEFAULT_SNAPSHOT_RETENTION_LIMIT,
    ) -> Optional[Dict[str, Any]]:
        """Step 3 of ComfyUI run lifecycle: attach XCN_Echo media onto the active `(prompt_id, session_id)` snapshot."""
        sid = str(session_id or "").strip()
        if not sid or not media_items:
            return None
        pid_run = str(prompt_id or "").strip()
        sess = self.get_session(sid)
        if sess is None:
            return None
        now = _now_ts()
        enriched: List[Dict[str, Any]] = []
        for item in media_items:
            if not isinstance(item, dict):
                continue
            entry = dict(item)
            entry.setdefault("role_name", str(role_name or "工作流回流"))
            if caption:
                entry.setdefault("caption", str(caption))
            if node_id:
                entry.setdefault("node_id", str(node_id))
            if pid_run:
                entry.setdefault("prompt_id", pid_run)
            entry.setdefault("created_at", now)
            enriched.append(entry)
        if not enriched:
            return None

        with self._tx(temp=is_temp_session_id(sid)) as conn:
            target_row = None
            if pid_run:
                target_row = conn.execute(
                    "SELECT * FROM run_snapshots WHERE prompt_id = ? AND session_id = ? ORDER BY id DESC LIMIT 1",
                    (pid_run, sid),
                ).fetchone()
            # Never borrow another prompt's running snapshot or mutate a terminal run.
            if target_row is not None and target_row["status"] != "running":
                return None
            if target_row is None:
                eff_status = "running" if pid_run else "completed"
                cur = conn.execute(
                    """
                    INSERT INTO run_snapshots(
                        session_id, project_id, prompt_id, status, pinned, cached_from_prev,
                        seed, trigger_source, replayed_seqs_json, replayed_messages_json,
                        outputs_json, echo_media_json, snapshot_json, error_node_id,
                        error_message, started_at, finished_at, created_at
                    )
                    VALUES (?, ?, ?, ?, 0, 1, 0, 'comfy_echo', '[]', '[]', '[]', ?, '{}', '', '', ?, ?, ?)
                    """,
                    (
                        sid,
                        str(sess.get("project_id") or ""),
                        pid_run,
                        eff_status,
                        json.dumps(enriched, ensure_ascii=False),
                        now,
                        0.0 if eff_status == "running" else now,
                        now,
                    ),
                )
                snap_id = int(cur.lastrowid)
                if eff_status != "running":
                    self._enforce_snapshot_retention_locked(conn, sid, retention_limit)
            else:
                snap_id = int(target_row["id"])
                try:
                    existing_media = json.loads(target_row["echo_media_json"] or "[]")
                    if not isinstance(existing_media, list):
                        existing_media = []
                except Exception:
                    existing_media = []
                existing_media.extend(enriched)
                conn.execute(
                    "UPDATE run_snapshots SET echo_media_json = ? WHERE id = ?",
                    (json.dumps(existing_media, ensure_ascii=False), snap_id),
                )
            row = conn.execute("SELECT * FROM run_snapshots WHERE id = ?", (snap_id,)).fetchone()
            return self._row_to_run_snapshot(row)

    def finalize_run_snapshots_for_prompt(
        self,
        prompt_id: str,
        *,
        status: str = "completed",
        error_node_id: str = "",
        error_message: str = "",
        retention_limit: int = DEFAULT_SNAPSHOT_RETENTION_LIMIT,
    ) -> List[Dict[str, Any]]:
        """Steps 4 & 5 of ComfyUI run lifecycle: freeze all running snapshots for `prompt_id` and enforce Option A retention."""
        pid_run = str(prompt_id or "").strip()
        if not pid_run:
            return []
        eff_status = status if status in ("completed", "error", "interrupted") else "completed"
        now = _now_ts()
        finalized: List[Dict[str, Any]] = []
        for is_tmp in (False, True):
            with self._tx(temp=is_tmp) as conn:
                rows = conn.execute(
                    "SELECT * FROM run_snapshots WHERE prompt_id = ? AND status = 'running'",
                    (pid_run,),
                ).fetchall()
                touched_sids = set()
                for r in rows:
                    snap_id = int(r["id"])
                    sid = str(r["session_id"])
                    touched_sids.add(sid)
                    conn.execute(
                        """
                        UPDATE run_snapshots
                        SET status = ?, error_node_id = ?, error_message = ?, finished_at = ?
                        WHERE id = ?
                        """,
                        (eff_status, str(error_node_id or ""), str(error_message or ""), now, snap_id),
                    )
                    updated = conn.execute("SELECT * FROM run_snapshots WHERE id = ?", (snap_id,)).fetchone()
                    if updated:
                        finalized.append(self._row_to_run_snapshot(updated))
                for sid in touched_sids:
                    self._enforce_snapshot_retention_locked(conn, sid, retention_limit)
        return finalized

    def add_run_snapshot(
        self,
        *,
        session_id: str,
        seed: int = 0,
        trigger_source: str = "comfy_queue",
        replayed_seqs: Optional[List[int]] = None,
        replayed_messages: Optional[List[Dict[str, Any]]] = None,
        outputs: Optional[List[Dict[str, Any]]] = None,
        snapshot: Optional[Dict[str, Any]] = None,
        prompt_id: str = "",
        status: str = "completed",
        retention_limit: int = DEFAULT_SNAPSHOT_RETENTION_LIMIT,
    ) -> Dict[str, Any]:
        sess = self.ensure_session(session_id)
        now = _now_ts()
        eff_status = status if status in ("running", "completed", "error", "interrupted") else "completed"
        with self._tx(temp=is_temp_session_id(session_id)) as conn:
            cur = conn.execute(
                """
                INSERT INTO run_snapshots(
                    session_id, project_id, prompt_id, status, pinned, cached_from_prev,
                    seed, trigger_source, replayed_seqs_json, replayed_messages_json,
                    outputs_json, echo_media_json, snapshot_json, error_node_id,
                    error_message, started_at, finished_at, created_at
                )
                VALUES (?, ?, ?, ?, 0, 0, ?, ?, ?, ?, ?, '[]', ?, '', '', ?, ?, ?)
                """,
                (
                    session_id,
                    str(sess.get("project_id") or ""),
                    str(prompt_id or ""),
                    eff_status,
                    _to_sqlite_i64(seed),
                    str(trigger_source or "comfy_queue"),
                    json.dumps(list(replayed_seqs or []), ensure_ascii=False),
                    json.dumps(list(replayed_messages or []), ensure_ascii=False),
                    json.dumps(list(outputs or []), ensure_ascii=False),
                    json.dumps(dict(snapshot or {}), ensure_ascii=False),
                    now,
                    0.0 if eff_status == "running" else now,
                    now,
                ),
            )
            snap_id = int(cur.lastrowid)
            if eff_status != "running":
                self._enforce_snapshot_retention_locked(conn, session_id, retention_limit)
            row = conn.execute("SELECT * FROM run_snapshots WHERE id = ?", (snap_id,)).fetchone()
            return self._row_to_run_snapshot(row)

    def get_run_snapshot(self, snapshot_id: int) -> Optional[Dict[str, Any]]:
        sid_int = int(snapshot_id)
        with self._tx(temp=is_temp_row_id(sid_int)) as conn:
            row = conn.execute("SELECT * FROM run_snapshots WHERE id = ?", (sid_int,)).fetchone()
            return self._row_to_run_snapshot(row) if row else None

    def get_latest_run_snapshot(self, session_id: str, *, prompt_id: str = "") -> Optional[Dict[str, Any]]:
        sid = str(session_id or "").strip()
        if not sid:
            return None
        with self._tx(temp=is_temp_session_id(sid)) as conn:
            if prompt_id:
                row = conn.execute(
                    "SELECT * FROM run_snapshots WHERE session_id = ? AND prompt_id = ? ORDER BY id DESC LIMIT 1",
                    (sid, prompt_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM run_snapshots WHERE session_id = ? ORDER BY created_at DESC, id DESC LIMIT 1",
                    (sid,),
                ).fetchone()
            return self._row_to_run_snapshot(row) if row else None

    def list_run_snapshots(
        self, session_id: str, limit: int = 30, *, exclude_final_only: bool = False,
    ) -> List[Dict[str, Any]]:
        sid = str(session_id or "").strip()
        if not sid:
            return []
        privacy_filter = f"AND {_PUBLIC_SNAPSHOT_SESSION}" if exclude_final_only else ""
        with self._tx(temp=is_temp_session_id(sid)) as conn:
            rows = conn.execute(
                f"""
                SELECT rs.* FROM run_snapshots rs
                LEFT JOIN chat_sessions s ON s.id = rs.session_id
                WHERE rs.session_id = ? {privacy_filter}
                ORDER BY CASE WHEN rs.status = 'running' THEN 0 ELSE 1 END,
                         rs.pinned DESC, rs.created_at DESC, rs.id DESC
                LIMIT ?
                """,
                (sid, int(limit)),
            ).fetchall()
            return [self._row_to_run_snapshot(r) for r in rows]

    def set_run_snapshot_pinned(self, snapshot_id: int, pinned: bool) -> Optional[Dict[str, Any]]:
        sid_int = int(snapshot_id)
        with self._tx(temp=is_temp_row_id(sid_int)) as conn:
            cur = conn.execute(
                "UPDATE run_snapshots SET pinned = ? WHERE id = ?",
                (1 if pinned else 0, sid_int),
            )
            if cur.rowcount <= 0:
                return None
            row = conn.execute("SELECT * FROM run_snapshots WHERE id = ?", (sid_int,)).fetchone()
            return self._row_to_run_snapshot(row) if row else None

    def delete_run_snapshot(self, snapshot_id: int) -> bool:
        sid_int = int(snapshot_id)
        with self._tx(temp=is_temp_row_id(sid_int)) as conn:
            srow = conn.execute("SELECT session_id FROM run_snapshots WHERE id = ?", (sid_int,)).fetchone()
            cur = conn.execute("DELETE FROM run_snapshots WHERE id = ?", (sid_int,))
            if cur.rowcount > 0 and srow:
                self._clear_dangling_active_snapshot_locked(conn, str(srow["session_id"]), {sid_int})
            return cur.rowcount > 0

    def prune_unpinned_run_snapshots(self, session_id: str, *, keep_latest: int = 0) -> int:
        """Delete unpinned finalized snapshots for a session, optionally keeping the newest `keep_latest`."""
        sid = str(session_id or "").strip()
        if not sid:
            return 0
        with self._tx(temp=is_temp_session_id(sid)) as conn:
            rows = conn.execute(
                """
                SELECT id FROM run_snapshots
                WHERE session_id = ? AND pinned = 0 AND status != 'running'
                ORDER BY created_at DESC, id DESC
                """,
                (sid,),
            ).fetchall()
            keep = max(0, int(keep_latest))
            to_delete = [int(r["id"]) for r in rows[keep:]]
            if not to_delete:
                return 0
            placeholders = ",".join("?" for _ in to_delete)
            cur = conn.execute(f"DELETE FROM run_snapshots WHERE id IN ({placeholders})", to_delete)
            self._clear_dangling_active_snapshot_locked(conn, sid, set(to_delete))
            return int(cur.rowcount or 0)

    def apply_run_snapshot_to_session(self, snapshot_id: int) -> Dict[str, Any]:
        """Explicit user action: apply a snapshot's dynamic replayed message outputs back into its static session."""
        snap = self.get_run_snapshot(int(snapshot_id))
        if snap is None:
            raise KeyError(f"快照不存在: {snapshot_id}")
        if snap["status"] != "completed":
            raise ValueError("只能将已完成的运行快照写回会话。")
        sid = snap["session_id"]
        replayed_msgs = snap.get("replayed_messages") or []
        now = _now_ts()
        updated_seqs: List[int] = []
        with self._tx(temp=is_temp_session_id(sid)) as conn:
            for rm in replayed_msgs:
                if not isinstance(rm, dict) or rm.get("seq") is None:
                    continue
                seq = int(rm["seq"])
                row = conn.execute(
                    "SELECT * FROM chat_messages WHERE session_id = ? AND seq = ?",
                    (sid, seq),
                ).fetchone()
                if not row:
                    continue
                new_rendered = str(rm.get("rendered_text", row["rendered_text"]))
                new_text = str(rm.get("text", row["text"]))
                new_atts = (
                    json.dumps([dict(a) for a in rm["attachments"] if isinstance(a, dict)], ensure_ascii=False)
                    if isinstance(rm.get("attachments"), list)
                    else row["attachments_json"]
                )
                conn.execute(
                    """
                    UPDATE chat_messages
                    SET rendered_text = ?, text = ?, attachments_json = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (new_rendered, new_text, new_atts, now, int(row["id"])),
                )
                updated_seqs.append(seq)
            conn.execute("UPDATE chat_sessions SET updated_at = ? WHERE id = ?", (now, sid))
        return {"session_id": sid, "snapshot_id": int(snapshot_id), "updated_seqs": updated_seqs}

    def pin_snapshot_echo_to_session(
        self,
        snapshot_id: int,
        *,
        media_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Explicit user action: materialize Echo media from a run snapshot into a static session message."""
        snap = self.get_run_snapshot(int(snapshot_id))
        if snap is None:
            raise KeyError(f"快照不存在: {snapshot_id}")
        sid = snap["session_id"]
        media = list(snap.get("echo_media") or [])
        if not media:
            raise ValueError("该快照中没有可固定进会话的回流媒体。")
        if media_index is not None:
            idx = int(media_index)
            if idx < 0 or idx >= len(media):
                raise ValueError(f"媒体索引超出范围: {idx}")
            chosen = [media[idx]]
        else:
            chosen = media

        first = chosen[0] if isinstance(chosen[0], dict) else {}
        role_name = str(first.get("role_name") or "工作流回流").strip() or "工作流回流"
        caption = str(first.get("caption") or "").strip()
        if not caption:
            img_cnt = sum(1 for a in chosen if a.get("media_type") != "video")
            vid_cnt = sum(1 for a in chosen if a.get("media_type") == "video")
            parts = []
            if img_cnt:
                parts.append(f"{img_cnt} 张图片")
            if vid_cnt:
                parts.append(f"{vid_cnt} 个视频")
            caption = f"来自快照 #{snap['id']} 的固定回流产物（{' / '.join(parts) or '媒体'}）"

        actor = {
            "id": f"echo:{safe_resource_slug(role_name, fallback='echo')}",
            "name": role_name,
            "origin": "echo",
            "protocol": "ECHO",
        }
        msg = self.add_message(
            session_id=sid,
            kind="agent",
            actor=actor,
            raw_text=caption,
            rendered_text=caption,
            text=caption,
            attachments=chosen,
            locked=True,
            muted_from_ctx=True,
            meta={
                "replayable": False,
                "source": "snapshot_echo_pin",
                "snapshot_id": int(snap["id"]),
                "prompt_id": str(snap.get("prompt_id") or ""),
                "echo_role": role_name,
            },
        )
        return {"session_id": sid, "snapshot_id": int(snap["id"]), "message": msg}

    def list_all_run_snapshots(
        self, session_id: str = "", limit: int = 50, *, exclude_final_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """List recent run snapshots across sessions (or a single session/alias), enriched with session_title."""
        sid_raw = str(session_id or "").strip()
        target_sid = ""
        if sid_raw:
            resolved = self.resolve_session_id(sid_raw)
            target_sid = resolved if resolved else sid_raw
        stores = (True,) if (target_sid and is_temp_session_id(target_sid)) else (False, True)
        out: List[Dict[str, Any]] = []
        for is_tmp in stores:
            conditions = []
            params: List[Any] = []
            if target_sid:
                conditions.append("rs.session_id = ?")
                params.append(target_sid)
            if exclude_final_only:
                conditions.append(_PUBLIC_SNAPSHOT_SESSION)
            where = "WHERE " + " AND ".join(conditions) if conditions else ""
            with self._tx(temp=is_tmp) as conn:
                rows = conn.execute(
                    f"""
                    SELECT rs.*, COALESCE(s.title, '') AS session_title
                    FROM run_snapshots rs
                    LEFT JOIN chat_sessions s ON s.id = rs.session_id
                    {where}
                    ORDER BY rs.created_at DESC, rs.id DESC
                    LIMIT ?
                    """,
                    (*params, int(limit)),
                ).fetchall()
                for r in rows:
                    item = self._row_to_run_snapshot(r)
                    item["session_title"] = str(r["session_title"] or "")
                    out.append(item)
        out.sort(key=lambda x: (-float(x.get("created_at") or 0.0), -int(x.get("id") or 0)))
        return out[: int(limit)]

    def find_sessions_for_attachment(self, filename: str) -> List[Dict[str, Any]]:
        """Find sessions (persistent and temporary) referencing an attachment in messages, bindings, outputs, or snapshots."""
        fname = Path(str(filename or "")).name
        if not fname:
            return []
        results: List[Dict[str, Any]] = []
        for is_tmp in (False, True):
            matched_ids = set()
            with self._tx(temp=is_tmp) as conn:
                msg_rows = conn.execute(
                    """
                    SELECT session_id, attachments_json, input_binding_json FROM chat_messages
                    WHERE attachments_json LIKE ? OR input_binding_json LIKE ?
                    """,
                    (f"%{fname}%", f"%{fname}%"),
                ).fetchall()
                for r in msg_rows:
                    try:
                        atts = json.loads(r["attachments_json"] or "[]")
                        if any(isinstance(a, dict) and Path(str(a.get("filename") or "")).name == fname for a in atts):
                            matched_ids.add(r["session_id"])
                            continue
                    except Exception:
                        pass
                    try:
                        binding = json.loads(r["input_binding_json"] or "{}")
                        if any(
                            isinstance(src, dict)
                            and str(src.get("type") or "").lower() in ("attachment", "message")
                            and Path(str(src.get("filename") or "")).name == fname
                            for src in binding.get("images_from") or []
                        ):
                            matched_ids.add(r["session_id"])
                    except (AttributeError, TypeError, ValueError):
                        pass
                snap_rows = conn.execute(
                    "SELECT session_id, echo_media_json FROM run_snapshots WHERE echo_media_json LIKE ?",
                    (f"%{fname}%",),
                ).fetchall()
                for r in snap_rows:
                    try:
                        media = json.loads(r["echo_media_json"] or "[]")
                        if any(isinstance(a, dict) and Path(str(a.get("filename") or "")).name == fname for a in media):
                            matched_ids.add(r["session_id"])
                    except Exception:
                        pass
                sess_rows = conn.execute(
                    "SELECT * FROM chat_sessions WHERE outputs_json LIKE ?",
                    (f"%{fname}%",),
                ).fetchall()
                for r in sess_rows:
                    try:
                        outs = json.loads(r["outputs_json"] or "[]")
                        if any(
                            isinstance(o, dict)
                            and o.get("kind") == "image"
                            and Path(str(o.get("filename") or "")).name == fname
                            for o in outs
                        ):
                            matched_ids.add(r["id"])
                    except Exception:
                        pass
                if matched_ids:
                    placeholders = ",".join("?" for _ in matched_ids)
                    rows = conn.execute(
                        f"SELECT * FROM chat_sessions WHERE id IN ({placeholders})",
                        tuple(matched_ids),
                    ).fetchall()
                    results.extend(self._row_to_session(r) for r in rows)
        return results

    # --- Atomic Messages CRUD (QAAAAAA) ---

    def list_messages(self, session_id: str) -> List[Dict[str, Any]]:
        self.ensure_session(session_id)
        with self._tx(temp=is_temp_session_id(session_id)) as conn:
            rows = conn.execute(
                "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY seq ASC, id ASC",
                (session_id,),
            ).fetchall()
            return [self._row_to_message(r) for r in rows]

    def get_message(self, message_id: int) -> Optional[Dict[str, Any]]:
        with self._tx(temp=is_temp_row_id(message_id)) as conn:
            row = conn.execute("SELECT * FROM chat_messages WHERE id = ?", (int(message_id),)).fetchone()
            return self._row_to_message(row) if row else None

    def add_message(
        self,
        *,
        session_id: str,
        kind: str,
        actor: Dict[str, Any],
        raw_text: str = "",
        rendered_text: str = "",
        text: str = "",
        attachments: Optional[List[Dict[str, Any]]] = None,
        locked: bool = True,
        reply_to: Optional[int] = None,
        input_binding: Optional[Dict[str, Any]] = None,
        muted_from_ctx: bool = False,
        starred: bool = False,
        pinned_order: Optional[int] = None,
        meta: Optional[Dict[str, Any]] = None,
        pin_immediately: bool = False,
    ) -> Dict[str, Any]:
        self.ensure_session(session_id)
        norm_kind = "agent" if str(kind).strip().lower() == "agent" else "user"
        now = _now_ts()
        clean_atts = [dict(a) for a in (attachments or []) if isinstance(a, dict)]
        clean_meta = dict(meta or {})
        is_replayable = clean_meta.get("replayable", True) is not False and (
            (actor or {}).get("origin") not in ("mcp", "echo")
            and (actor or {}).get("protocol") not in ("MCP", "ECHO")
        )
        eff_locked = True if not is_replayable else bool(locked)

        with self._tx(temp=is_temp_session_id(session_id)) as conn:
            max_seq = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) FROM chat_messages WHERE session_id = ?",
                (session_id,),
            ).fetchone()[0]
            eff_pin = pinned_order
            if pin_immediately and eff_pin is None:
                max_pin = conn.execute(
                    "SELECT COALESCE(MAX(pinned_order), 0) FROM chat_messages WHERE session_id = ?",
                    (session_id,),
                ).fetchone()[0]
                eff_pin = int(max_pin) + 1

            cur = conn.execute(
                """
                INSERT INTO chat_messages(
                    session_id, seq, kind, actor_json, locked, reply_to, input_binding_json,
                    raw_text, rendered_text, text, attachments_json, muted_from_ctx, starred,
                    pinned_order, meta_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    int(max_seq) + 1,
                    norm_kind,
                    json.dumps(actor or self._default_user_actor(), ensure_ascii=False),
                    1 if eff_locked else 0,
                    int(reply_to) if reply_to is not None else None,
                    json.dumps(input_binding, ensure_ascii=False) if isinstance(input_binding, dict) else None,
                    str(raw_text or ""),
                    str(rendered_text or ""),
                    str(text or ""),
                    json.dumps(clean_atts, ensure_ascii=False),
                    1 if muted_from_ctx else 0,
                    1 if starred else 0,
                    eff_pin,
                    json.dumps(clean_meta, ensure_ascii=False),
                    now,
                    now,
                ),
            )
            new_msg_id = int(cur.lastrowid)
            if pin_immediately:
                srow = conn.execute("SELECT * FROM chat_sessions WHERE id = ?", (session_id,)).fetchone()
                if srow:
                    sess_obj = self._row_to_session(srow)
                    cur_asm = list(sess_obj["assembly_items"])
                    if not any(
                        (i.get("type") == "turn" and int(i.get("turn_id")) == new_msg_id)
                        or (i.get("type") == "message" and int(i.get("message_id")) == new_msg_id)
                        for i in cur_asm
                    ):
                        cur_asm.append({"id": f"turn_{new_msg_id}", "type": "turn", "turn_id": new_msg_id})
                    cur_outputs = [dict(o) for o in sess_obj["outputs"]]
                    pidx = self._first_string_output_index(cur_outputs)
                    if pidx >= 0:
                        cur_outputs[pidx] = {**cur_outputs[pidx], "items": cur_asm}
                    conn.execute(
                        "UPDATE chat_sessions SET assembly_json = ?, outputs_json = ?, updated_at = ? WHERE id = ?",
                        (
                            json.dumps(cur_asm, ensure_ascii=False),
                            json.dumps(cur_outputs, ensure_ascii=False)
                            if sess_obj.get("has_explicit_outputs")
                            else (srow["outputs_json"] or "[]"),
                            now,
                            session_id,
                        ),
                    )
            conn.execute("UPDATE chat_sessions SET updated_at = ? WHERE id = ?", (now, session_id))
            row = conn.execute("SELECT * FROM chat_messages WHERE id = ?", (new_msg_id,)).fetchone()
            return self._row_to_message(row)

    def _compact_pin_orders_locked(self, conn: sqlite3.Connection, session_id: str) -> None:
        pinned = conn.execute(
            "SELECT id FROM chat_messages WHERE session_id = ? AND pinned_order IS NOT NULL ORDER BY pinned_order ASC, id ASC",
            (session_id,),
        ).fetchall()
        for idx, r in enumerate(pinned, start=1):
            conn.execute("UPDATE chat_messages SET pinned_order = ? WHERE id = ?", (idx, r["id"]))

    def _cleanup_output_references_locked(
        self, conn: sqlite3.Connection, session_id: str, removed_ids: set, now: float
    ) -> None:
        if not removed_ids:
            return
        srow = conn.execute("SELECT * FROM chat_sessions WHERE id = ?", (session_id,)).fetchone()
        if not srow:
            return
        sess_obj = self._row_to_session(srow)

        def _keep_item(item: Dict[str, Any]) -> bool:
            t = item.get("type")
            if t == "turn" and int(item.get("turn_id", -1)) in removed_ids:
                return False
            if t == "message" and int(item.get("message_id", -1)) in removed_ids:
                return False
            return True

        cur_asm = list(sess_obj["assembly_items"])
        next_asm = [i for i in cur_asm if _keep_item(i)]
        next_outputs_json = srow["outputs_json"] or "[]"
        changed = len(next_asm) != len(cur_asm)
        if sess_obj.get("has_explicit_outputs"):
            cur_outputs = []
            for o in sess_obj["outputs"]:
                if o.get("kind") == "string":
                    filtered = [i for i in (o.get("items") or []) if _keep_item(i)]
                    if len(filtered) != len(o.get("items") or []):
                        changed = True
                    cur_outputs.append({**o, "items": filtered})
                else:
                    cur_outputs.append(o)
            next_outputs_json = json.dumps(cur_outputs, ensure_ascii=False)
        if changed:
            conn.execute(
                "UPDATE chat_sessions SET assembly_json = ?, outputs_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(next_asm, ensure_ascii=False), next_outputs_json, now, session_id),
            )

    def update_message(
        self,
        message_id: int,
        patch: Dict[str, Any],
        *,
        mark_edited: bool = True,
        expected_updated_at: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        is_tmp = is_temp_row_id(message_id)
        with self._tx(temp=is_tmp) as conn:
            if not is_tmp:
                conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM chat_messages WHERE id = ?", (int(message_id),)).fetchone()
            if not row:
                return None
            now = max(_now_ts(), float(row["updated_at"]) + 0.001)
            sid = row["session_id"]
            actor = json.loads(row["actor_json"] or "{}")
            meta = json.loads(row["meta_json"] or "{}")
            if not isinstance(meta, dict):
                meta = {}

            if expected_updated_at is not None:
                if abs(float(row["updated_at"]) - float(expected_updated_at)) > 1e-6 or bool(meta.get("edited", False)):
                    raise MessageUpdateConflict("Message was edited or updated during execution")

            raw_text = str(patch.get("raw_text", row["raw_text"]))
            rendered_text = str(patch.get("rendered_text", row["rendered_text"]))
            text = str(patch.get("text", row["text"]))

            text_edited = bool(mark_edited) and (
                ("text" in patch and str(patch["text"]) != row["text"])
                or ("raw_text" in patch and str(patch["raw_text"]) != row["raw_text"])
            )
            if text_edited:
                meta["edited"] = True
                if "raw_text" in patch and "rendered_text" not in patch and row["kind"] == "user":
                    rendered_text = raw_text
                if "text" not in patch and row["kind"] == "user":
                    text = rendered_text

            if isinstance(patch.get("meta"), dict):
                meta.update(patch["meta"])
            clear_keys = patch.get("clear_meta_keys")
            if isinstance(clear_keys, (list, tuple, set)):
                for ck in clear_keys:
                    meta.pop(str(ck), None)

            if "fallback_policy" in patch:
                fp = str(patch["fallback_policy"] or "").strip()
                if fp not in ("fail_fast", "fallback_to_cache"):
                    raise ValueError(f"不支持的 fallback_policy: {fp}")
                meta["fallback_policy"] = fp

            if "max_retries" in patch:
                try:
                    mr = int(patch["max_retries"])
                except (TypeError, ValueError) as exc:
                    raise ValueError("max_retries 必须为 0~2 的整数。") from exc
                meta["max_retries"] = max(0, min(2, mr))

            is_replayable = meta.get("replayable", True) is not False and (
                actor.get("origin") not in ("mcp", "echo")
                and actor.get("protocol") not in ("MCP", "ECHO")
            )
            is_edited = bool(meta.get("edited", False))

            locked = bool(row["locked"])
            if text_edited:
                if patch.get("locked") is False:
                    raise ValueError("人工编辑过的气泡恒定锁定，无法解锁。")
                locked = True
            elif "locked" in patch:
                want_locked = bool(patch["locked"])
                if not want_locked:
                    if not is_replayable:
                        raise ValueError("该消息为不可重放消息（外部 MCP / 固定资产），无法解锁参与重放。")
                    if is_edited:
                        raise ValueError("该消息已被人工编辑过，恒定锁定以防覆盖人工修改。")
                locked = want_locked
            if not is_replayable or is_edited:
                locked = True

            input_binding_json = row["input_binding_json"]
            if "input_binding" in patch:
                ib = patch.get("input_binding")
                input_binding_json = json.dumps(ib, ensure_ascii=False) if isinstance(ib, dict) else None

            attachments_json = row["attachments_json"]
            if "attachments" in patch and isinstance(patch["attachments"], list):
                attachments_json = json.dumps(
                    [dict(a) for a in patch["attachments"] if isinstance(a, dict)],
                    ensure_ascii=False,
                )

            muted = 1 if patch.get("muted_from_ctx", bool(row["muted_from_ctx"])) else 0
            starred = 1 if patch.get("starred", bool(row["starred"])) else 0

            pin_order = row["pinned_order"]
            if "pinned" in patch:
                want_pin = bool(patch["pinned"])
                if want_pin and pin_order is None:
                    max_pin = conn.execute(
                        "SELECT COALESCE(MAX(pinned_order), 0) FROM chat_messages WHERE session_id = ?",
                        (sid,),
                    ).fetchone()[0]
                    pin_order = int(max_pin) + 1
                elif not want_pin:
                    pin_order = None
            elif "pinned_order" in patch:
                pin_order = patch["pinned_order"]

            conn.execute(
                """
                UPDATE chat_messages
                SET locked = ?, input_binding_json = ?, raw_text = ?, rendered_text = ?, text = ?,
                    attachments_json = ?, muted_from_ctx = ?, starred = ?, pinned_order = ?,
                    meta_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    1 if locked else 0,
                    input_binding_json,
                    raw_text,
                    rendered_text,
                    text,
                    attachments_json,
                    muted,
                    starred,
                    pin_order,
                    json.dumps(meta, ensure_ascii=False),
                    now,
                    int(message_id),
                ),
            )
            self._compact_pin_orders_locked(conn, sid)

            if "pinned" in patch or "pinned_order" in patch:
                srow = conn.execute("SELECT * FROM chat_sessions WHERE id = ?", (sid,)).fetchone()
                if srow:
                    sess_obj = self._row_to_session(srow)
                    cur_asm = list(sess_obj["assembly_items"])
                    if cur_asm or sess_obj.get("has_explicit_outputs"):
                        mid_int = int(message_id)
                        if pin_order is not None:
                            if not any(
                                (i["type"] == "turn" and i["turn_id"] == mid_int)
                                or (i["type"] == "message" and i["message_id"] == mid_int)
                                for i in cur_asm
                            ):
                                cur_asm.append({"id": f"turn_{mid_int}", "type": "turn", "turn_id": mid_int})
                        else:
                            cur_asm = [
                                i
                                for i in cur_asm
                                if not (
                                    (i["type"] == "turn" and i["turn_id"] == mid_int)
                                    or (i["type"] == "message" and i["message_id"] == mid_int)
                                )
                            ]
                        cur_outputs = [dict(o) for o in sess_obj["outputs"]]
                        pidx = self._first_string_output_index(cur_outputs)
                        if pidx >= 0:
                            cur_outputs[pidx] = {**cur_outputs[pidx], "items": cur_asm}
                        conn.execute(
                            "UPDATE chat_sessions SET assembly_json = ?, outputs_json = ?, updated_at = ? WHERE id = ?",
                            (
                                json.dumps(cur_asm, ensure_ascii=False),
                                json.dumps(cur_outputs, ensure_ascii=False)
                                if sess_obj.get("has_explicit_outputs")
                                else (srow["outputs_json"] or "[]"),
                                now,
                                sid,
                            ),
                        )

            conn.execute("UPDATE chat_sessions SET updated_at = ? WHERE id = ?", (now, sid))
            updated = conn.execute("SELECT * FROM chat_messages WHERE id = ?", (int(message_id),)).fetchone()
            return self._row_to_message(updated)

    def commit_replay_updates(
        self,
        pending_updates: List[Tuple[int, int, Dict[str, Any], Any, bool]],
    ) -> Tuple[List[int], List[int]]:
        """Atomically verify no concurrent edits occurred and commit all staged replay updates."""
        if not pending_updates:
            return [], []
        now = _now_ts()
        is_tmp = is_temp_row_id(pending_updates[0][0])
        with self._tx(temp=is_tmp) as conn:
            if not is_tmp:
                conn.execute("BEGIN IMMEDIATE")
            prepared: List[Tuple[int, int, str, str, str, str, str, bool, Any]] = []
            for p_mid, p_mseq, p_patch, p_exp_ts, p_is_fb in pending_updates:
                row = conn.execute("SELECT * FROM chat_messages WHERE id = ?", (int(p_mid),)).fetchone()
                if not row:
                    raise ValueError(f"CONCURRENT_EDIT_CONFLICT: 消息 #{p_mseq} 在重放期间已被删除。")
                meta = json.loads(row["meta_json"] or "{}")
                if not isinstance(meta, dict):
                    meta = {}
                if bool(meta.get("edited", False)) or (
                    p_exp_ts is not None and abs(float(row["updated_at"]) - float(p_exp_ts)) > 1e-6
                ):
                    raise ValueError(
                        f"CONCURRENT_EDIT_CONFLICT: 检测到重放期间气泡 #{p_mseq} 已被人工编辑或更新，已中止提交以防写入过期下游结果。"
                    )
                if isinstance(p_patch.get("meta"), dict):
                    meta.update(p_patch["meta"])
                clear_keys = p_patch.get("clear_meta_keys")
                if isinstance(clear_keys, (list, tuple, set)):
                    for ck in clear_keys:
                        meta.pop(str(ck), None)
                rendered_text = str(p_patch.get("rendered_text", row["rendered_text"]))
                text = str(p_patch.get("text", row["text"]))
                attachments_json = row["attachments_json"]
                if "attachments" in p_patch and isinstance(p_patch["attachments"], list):
                    attachments_json = json.dumps(
                        [dict(a) for a in p_patch["attachments"] if isinstance(a, dict)],
                        ensure_ascii=False,
                    )
                prepared.append((
                    int(p_mid),
                    int(p_mseq),
                    rendered_text,
                    text,
                    attachments_json,
                    json.dumps(meta, ensure_ascii=False),
                    row["session_id"],
                    bool(p_is_fb),
                    p_exp_ts,
                ))

            replayed_seqs: List[int] = []
            fallback_seqs: List[int] = []
            touched_sids = set()
            for p_mid, p_mseq, rendered_text, text, attachments_json, meta_json, sid, p_is_fb, p_exp_ts in prepared:
                if p_exp_ts is not None:
                    cur = conn.execute(
                        """
                        UPDATE chat_messages
                        SET rendered_text = ?, text = ?, attachments_json = ?, meta_json = ?, updated_at = ?
                        WHERE id = ? AND ABS(updated_at - ?) <= 1e-6
                        """,
                        (rendered_text, text, attachments_json, meta_json, now, p_mid, float(p_exp_ts)),
                    )
                else:
                    cur = conn.execute(
                        """
                        UPDATE chat_messages
                        SET rendered_text = ?, text = ?, attachments_json = ?, meta_json = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (rendered_text, text, attachments_json, meta_json, now, p_mid),
                    )
                if cur.rowcount != 1:
                    raise ValueError(
                        f"CONCURRENT_EDIT_CONFLICT: 检测到重放期间气泡 #{p_mseq} 已被并发修改，已回滚本次重放。"
                    )
                touched_sids.add(sid)
                if p_is_fb:
                    fallback_seqs.append(p_mseq)
                else:
                    replayed_seqs.append(p_mseq)
            for sid in touched_sids:
                conn.execute("UPDATE chat_sessions SET updated_at = ? WHERE id = ?", (now, sid))
            return replayed_seqs, fallback_seqs

    def delete_message(self, message_id: int) -> bool:
        now = _now_ts()
        with self._tx(temp=is_temp_row_id(message_id)) as conn:
            row = conn.execute(
                "SELECT session_id, meta_json FROM chat_messages WHERE id = ?", (int(message_id),)
            ).fetchone()
            if not row:
                return False
            sid = row["session_id"]
            legacy_ids = {int(message_id)}
            try:
                mmeta = json.loads(row["meta_json"] or "{}")
                if isinstance(mmeta, dict) and mmeta.get("legacy_turn_id") is not None:
                    legacy_ids.add(int(mmeta["legacy_turn_id"]))
            except Exception:
                pass
            cur = conn.execute("DELETE FROM chat_messages WHERE id = ?", (int(message_id),))
            for lid in legacy_ids:
                conn.execute("DELETE FROM chat_turns WHERE session_id = ? AND id = ?", (sid, lid))
            # Clear dangling reply_to pointers without renumbering remaining messages' seq
            conn.execute(
                "UPDATE chat_messages SET reply_to = NULL WHERE session_id = ? AND reply_to = ?",
                (sid, int(message_id)),
            )
            self._compact_pin_orders_locked(conn, sid)
            self._cleanup_output_references_locked(conn, sid, {int(message_id)}, now)
            conn.execute("UPDATE chat_sessions SET updated_at = ? WHERE id = ?", (now, sid))
            return cur.rowcount > 0

    def lock_all_messages(self, session_id: str) -> List[Dict[str, Any]]:
        self.ensure_session(session_id)
        now = _now_ts()
        with self._tx(temp=is_temp_session_id(session_id)) as conn:
            conn.execute(
                "UPDATE chat_messages SET locked = 1, updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
            conn.execute("UPDATE chat_sessions SET updated_at = ? WHERE id = ?", (now, session_id))
            rows = conn.execute(
                "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY seq ASC, id ASC",
                (session_id,),
            ).fetchall()
            return [self._row_to_message(r) for r in rows]

    def star_message_to_library(
        self,
        message_id: int,
        *,
        title: str = "",
        kind: str = "full",
        folder: str = "From Chat",
    ) -> Optional[Dict[str, Any]]:
        msg = self.get_message(message_id)
        if not msg:
            return None
        content = (msg.get("text") or msg.get("rendered_text") or "").strip()
        if not content:
            return None
        actor_name = (msg.get("actor") or {}).get("name") or (msg.get("meta") or {}).get("engine") or msg["kind"]
        eng = str((msg.get("meta") or {}).get("engine") or msg["kind"])
        auto_title = (title or "").strip() or content.splitlines()[0][:40].strip().rstrip(",")
        created = self.create_prompt(
            title=auto_title,
            content=content,
            kind=kind,
            folder=folder,
            tags=[eng.split(":")[0]],
            notes=f"Starred from chat message #{msg['seq']} ({actor_name})",
            favorite=True,
        )
        updated_msg = self.update_message(
            message_id,
            {"starred": True, "meta": {"library_prompt_id": created["id"]}},
        )
        return {"message": updated_msg, "prompt": created}

    # --- Backwards-Compatible ChatTurns Projection Views ---

    @staticmethod
    def project_turns_from_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Project atomic QAAAAAA messages into folded ChatTurn views with 1-based logical turn_seq."""
        if not messages:
            return []
        # Map each non-MCP agent's reply_to -> first matching agent to pair (user, agent)
        paired_user_to_agent: Dict[int, int] = {}
        paired_agent_to_user: Dict[int, Dict[str, Any]] = {}
        msgs_by_id = {int(m["id"]): m for m in messages}

        for m in messages:
            if m["kind"] == "agent" and m.get("reply_to") is not None:
                uid = int(m["reply_to"])
                u = msgs_by_id.get(uid)
                actor = m.get("actor") or {}
                is_passive = (
                    actor.get("origin") in ("mcp", "echo")
                    or actor.get("protocol") in ("MCP", "ECHO")
                )
                if u is not None and u["kind"] == "user" and not is_passive and uid not in paired_user_to_agent:
                    paired_user_to_agent[uid] = int(m["id"])
                    paired_agent_to_user[int(m["id"])] = u

        turns: List[Dict[str, Any]] = []
        turn_seq = 0
        for m in messages:
            mid = int(m["id"])
            if m["kind"] == "user" and mid in paired_user_to_agent:
                # Will be emitted when we reach its paired primary agent message
                continue

            turn_seq += 1
            if m["kind"] == "user":
                meta = dict(m.get("meta") or {})
                resp_text = str(m.get("rendered_text") or m.get("text") or "")
                req = {
                    "modality": meta.get("modality") or "text",
                    "text": resp_text,
                    "raw_text": m.get("raw_text") or "",
                    "raw_template": m.get("raw_text") or "",
                    "rendered_text": m.get("rendered_text") or resp_text,
                    "rendered_from_template": bool(meta.get("rendered_from_template", False)),
                    "attachments": list(m.get("attachments") or []),
                    "params_summary": str(meta.get("params_summary") or ""),
                    "skills": meta.get("skills") if isinstance(meta.get("skills"), list) else [],
                    "skill_instruction": str(meta.get("skill_instruction") or ""),
                    "task": str(meta.get("task") or "auto"),
                    "seed": int(meta.get("seed") or 0),
                    "use_context": bool(meta.get("use_context", False)),
                    "context_seqs": meta.get("context_seqs") if isinstance(meta.get("context_seqs"), list) else [],
                }
                resp_meta = {
                    k: v
                    for k, v in meta.items()
                    if k
                    in (
                        "used_vision",
                        "elapsed_ms",
                        "vram_released",
                        "edited",
                        "notice",
                        "library_prompt_id",
                        "status",
                        "error_code",
                        "error_message",
                        "fallback_used",
                    )
                }
                turns.append({
                    "id": mid,
                    "session_id": m["session_id"],
                    "seq": turn_seq,
                    "engine": str(meta.get("engine") or "direct"),
                    "model_used": str(meta.get("model_used") or "direct"),
                    "request": req,
                    "response_text": resp_text,
                    "response_meta": resp_meta,
                    "pinned_order": m.get("pinned_order"),
                    "starred": bool(m.get("starred", False)),
                    "muted_from_ctx": bool(m.get("muted_from_ctx", False)),
                    "created_at": m["created_at"],
                    "updated_at": m["updated_at"],
                })
            else:
                # agent message (either paired with user or standalone MCP/relay/extra Fan-out)
                u = paired_agent_to_user.get(mid)
                a_meta = dict(m.get("meta") or {})
                u_meta = dict((u or {}).get("meta") or {})
                actor = m.get("actor") or {}
                req_src = u if u is not None else m
                req_text = str(u.get("text") or "" if u is not None else (m.get("raw_text") or ""))
                req = {
                    "modality": u_meta.get("modality") or a_meta.get("modality") or "text",
                    "text": req_text,
                    "raw_text": req_src.get("raw_text") or "",
                    "raw_template": req_src.get("raw_text") or "",
                    "rendered_text": str(req_src.get("rendered_text") or req_text),
                    "rendered_from_template": bool(
                        u_meta.get("rendered_from_template", a_meta.get("rendered_from_template", False))
                    ),
                    "attachments": list(u.get("attachments") or []) if u is not None else [],
                    "params_summary": str(u_meta.get("params_summary") or a_meta.get("params_summary") or ""),
                    "skills": (
                        u_meta.get("skills")
                        if isinstance(u_meta.get("skills"), list)
                        else (a_meta.get("skills") if isinstance(a_meta.get("skills"), list) else [])
                    ),
                    "skill_instruction": str(u_meta.get("skill_instruction") or a_meta.get("skill_instruction") or ""),
                    "task": str(u_meta.get("task") or a_meta.get("task") or "auto"),
                    "seed": int(u_meta.get("seed") or a_meta.get("seed") or 0),
                    "use_context": bool(u_meta.get("use_context", a_meta.get("use_context", False))),
                    "context_seqs": (
                        u_meta.get("context_seqs")
                        if isinstance(u_meta.get("context_seqs"), list)
                        else (a_meta.get("context_seqs") if isinstance(a_meta.get("context_seqs"), list) else [])
                    ),
                }
                resp_meta = {
                    k: v
                    for k, v in a_meta.items()
                    if k
                    in (
                        "used_vision",
                        "elapsed_ms",
                        "vram_released",
                        "edited",
                        "notice",
                        "library_prompt_id",
                        "status",
                        "error_code",
                        "error_message",
                        "fallback_used",
                    )
                }
                if actor.get("origin") == "echo" or actor.get("protocol") == "ECHO":
                    resp_meta["is_echo"] = True
                if m.get("attachments"):
                    resp_meta["attachments"] = list(m["attachments"])
                turns.append({
                    "id": mid,
                    "session_id": m["session_id"],
                    "seq": turn_seq,
                    "engine": str(a_meta.get("engine") or actor.get("id") or "llm"),
                    "model_used": str(a_meta.get("model_used") or actor.get("name") or ""),
                    "request": req,
                    "response_text": str(m.get("text") or ""),
                    "response_meta": resp_meta,
                    "pinned_order": m.get("pinned_order"),
                    "starred": bool(m.get("starred", False)),
                    "muted_from_ctx": bool(m.get("muted_from_ctx", False)),
                    "created_at": m["created_at"],
                    "updated_at": m["updated_at"],
                })
        return turns

    def list_turns(self, session_id: str) -> List[Dict[str, Any]]:
        msgs = self.list_messages(session_id)
        return self.project_turns_from_messages(msgs)

    def get_turn(self, turn_id: int) -> Optional[Dict[str, Any]]:
        msg = self.get_message(turn_id)
        if not msg:
            return None
        turns = self.list_turns(msg["session_id"])
        for t in turns:
            if int(t["id"]) == int(turn_id):
                return t
        return None

    def add_turn(
        self,
        *,
        session_id: str,
        engine: str,
        model_used: str,
        request_data: Dict[str, Any],
        response_text: str,
        response_meta: Optional[Dict[str, Any]] = None,
        pin_immediately: bool = False,
    ) -> Dict[str, Any]:
        self.ensure_session(session_id)
        eng = (engine or "direct").strip()
        req = dict(request_data or {})
        rmeta = dict(response_meta or {})
        raw_text = str(req.get("raw_template") or req.get("raw_text") or req.get("text") or "")
        req_text = str(req.get("text") or "")
        rendered_text = str(req.get("rendered_text") or req_text)
        req_atts = req.get("attachments") if isinstance(req.get("attachments"), list) else []
        resp_atts = rmeta.pop("attachments", []) if isinstance(rmeta.get("attachments"), list) else []

        is_speak_eng = eng in ("direct", "template", "external") or eng.startswith("random")
        same_text = (str(response_text or "") == rendered_text) or (str(response_text or "") == req_text)
        common_meta = {
            "engine": eng,
            "model_used": model_used or "",
            "modality": req.get("modality") or "text",
            "rendered_from_template": bool(req.get("rendered_from_template", False)),
            "params_summary": str(req.get("params_summary") or ""),
            "skills": req.get("skills") if isinstance(req.get("skills"), list) else [],
            "skill_instruction": str(req.get("skill_instruction") or ""),
            "task": str(req.get("task") or "auto"),
            "seed": int(req.get("seed") or 0),
            "use_context": bool(req.get("use_context", False)),
            "context_seqs": req.get("context_seqs") if isinstance(req.get("context_seqs"), list) else [],
        }

        if is_speak_eng and same_text and not resp_atts:
            u_msg = self.add_message(
                session_id=session_id,
                kind="user",
                actor=self._default_user_actor(),
                raw_text=raw_text,
                rendered_text=rendered_text or str(response_text or ""),
                text=str(response_text or "") or rendered_text,
                attachments=req_atts,
                locked=True,
                meta={
                    **common_meta,
                    **rmeta,
                    "speak_only": True,
                    "replayable": True,
                    "last_good_cache": {"text": str(response_text or "") or rendered_text, "attachments": req_atts},
                },
                pin_immediately=pin_immediately,
            )
            return self.get_turn(u_msg["id"]) or {}

        u_msg = self.add_message(
            session_id=session_id,
            kind="user",
            actor=self._default_user_actor(),
            raw_text=raw_text,
            rendered_text=rendered_text,
            text=req_text,
            attachments=req_atts,
            locked=True,
            meta={**common_meta, "replayable": True},
            pin_immediately=False,
        )
        actor = self._infer_actor_from_engine(eng, model_used)
        a_msg = self.add_message(
            session_id=session_id,
            kind="agent",
            actor=actor,
            raw_text=raw_text,
            rendered_text=rendered_text,
            text=str(response_text or ""),
            attachments=resp_atts,
            locked=True,
            reply_to=u_msg["id"],
            meta={
                **common_meta,
                **rmeta,
                "replayable": actor.get("protocol") != "MCP",
                "status": rmeta.get("status") or "ok",
                "last_good_cache": {"text": str(response_text or ""), "attachments": resp_atts},
            },
            pin_immediately=pin_immediately,
        )
        return self.get_turn(a_msg["id"]) or {}

    def update_turn(self, turn_id: int, patch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        msg = self.get_message(turn_id)
        if not msg:
            return None
        msg_patch: Dict[str, Any] = {}
        if "response_text" in patch:
            if msg["kind"] == "user":
                msg_patch["rendered_text"] = str(patch["response_text"])
                msg_patch["text"] = str(patch["response_text"])
            else:
                msg_patch["text"] = str(patch["response_text"])
        if isinstance(patch.get("response_meta"), dict):
            rm = dict(patch["response_meta"])
            if isinstance(rm.get("attachments"), list):
                msg_patch["attachments"] = rm.pop("attachments")
            msg_patch["meta"] = rm
        for key in ("muted_from_ctx", "starred", "pinned", "pinned_order"):
            if key in patch:
                msg_patch[key] = patch[key]

        updated = self.update_message(turn_id, msg_patch)
        if not updated:
            return None
        # If paired user+agent and muted_from_ctx changed, mirror to paired user if no unmuted sibling replies
        if "muted_from_ctx" in patch and updated["kind"] == "agent" and updated.get("reply_to") is not None:
            uid = int(updated["reply_to"])
            siblings = [
                m
                for m in self.list_messages(updated["session_id"])
                if m["kind"] == "agent" and m.get("reply_to") == uid and int(m["id"]) != int(updated["id"])
            ]
            if not any(not s.get("muted_from_ctx") for s in siblings):
                self.update_message(uid, {"muted_from_ctx": bool(patch["muted_from_ctx"])})
        return self.get_turn(turn_id)

    def clear_pins(self, session_id: str) -> None:
        now = _now_ts()
        with self._tx(temp=is_temp_session_id(session_id)) as conn:
            conn.execute("UPDATE chat_messages SET pinned_order = NULL WHERE session_id = ?", (session_id,))
            srow = conn.execute("SELECT * FROM chat_sessions WHERE id = ?", (session_id,)).fetchone()
            outputs_json = "[]"
            if srow:
                sess_obj = self._row_to_session(srow)
                if sess_obj.get("has_explicit_outputs"):
                    cur_outputs = [dict(o) for o in sess_obj["outputs"]]
                    pidx = self._first_string_output_index(cur_outputs)
                    if pidx >= 0:
                        cur_outputs[pidx] = {**cur_outputs[pidx], "items": []}
                    outputs_json = json.dumps(cur_outputs, ensure_ascii=False)
            conn.execute(
                "UPDATE chat_sessions SET assembly_json = '[]', outputs_json = ?, append_latest = 0, updated_at = ? WHERE id = ?",
                (outputs_json, now, session_id),
            )

    def reorder_pins(self, session_id: str, turn_ids: List[int]) -> List[Dict[str, Any]]:
        """Persist an explicit drag-reordered sequence for pinned turns/messages in a session."""
        now = _now_ts()
        ordered_ids: List[int] = []
        seen = set()
        for raw_id in turn_ids or []:
            try:
                tid = int(raw_id)
            except (TypeError, ValueError):
                continue
            if tid not in seen:
                seen.add(tid)
                ordered_ids.append(tid)

        with self._tx(temp=is_temp_session_id(session_id)) as conn:
            existing_pinned = [
                int(r["id"])
                for r in conn.execute(
                    "SELECT id FROM chat_messages WHERE session_id = ? AND pinned_order IS NOT NULL ORDER BY pinned_order ASC, id ASC",
                    (session_id,),
                ).fetchall()
            ]
            existing_set = set(existing_pinned)
            filtered_ids = [tid for tid in ordered_ids if tid in existing_set]
            filtered_set = set(filtered_ids)
            final_order = filtered_ids + [tid for tid in existing_pinned if tid not in filtered_set]
            for idx, tid in enumerate(final_order, start=1):
                conn.execute(
                    "UPDATE chat_messages SET pinned_order = ?, updated_at = ? WHERE session_id = ? AND id = ?",
                    (idx, now, session_id, tid),
                )
            srow = conn.execute("SELECT * FROM chat_sessions WHERE id = ?", (session_id,)).fetchone()
            sess_obj = self._row_to_session(srow) if srow else None
            cur_asm = list(sess_obj["assembly_items"]) if sess_obj else []
            if cur_asm:
                reordered_turn_items = [{"id": f"turn_{tid}", "type": "turn", "turn_id": tid} for tid in final_order]
                turn_iter = iter(reordered_turn_items)
                next_asm: List[Dict[str, Any]] = []
                for item in cur_asm:
                    if item["type"] in ("turn", "message"):
                        nxt = next(turn_iter, None)
                        if nxt is not None:
                            next_asm.append(nxt)
                    else:
                        next_asm.append(item)
                next_asm.extend(list(turn_iter))
                next_outputs_json = srow["outputs_json"] or "[]"
                if sess_obj and sess_obj.get("has_explicit_outputs"):
                    cur_outputs = [dict(o) for o in sess_obj["outputs"]]
                    pidx = self._first_string_output_index(cur_outputs)
                    if pidx >= 0:
                        cur_outputs[pidx] = {**cur_outputs[pidx], "items": next_asm}
                    next_outputs_json = json.dumps(cur_outputs, ensure_ascii=False)
                conn.execute(
                    "UPDATE chat_sessions SET assembly_json = ?, outputs_json = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(next_asm, ensure_ascii=False), next_outputs_json, now, session_id),
                )
            else:
                conn.execute("UPDATE chat_sessions SET updated_at = ? WHERE id = ?", (now, session_id))
        return self.list_turns(session_id)

    def delete_turn(self, turn_id: int) -> bool:
        now = _now_ts()
        with self._tx(temp=is_temp_row_id(turn_id)) as conn:
            row = conn.execute("SELECT * FROM chat_messages WHERE id = ?", (int(turn_id),)).fetchone()
            if not row:
                return False
            sid = row["session_id"]
            removed_ids = {int(turn_id)}
            legacy_ids = {int(turn_id)}
            try:
                row_meta = json.loads(row["meta_json"] or "{}")
                if isinstance(row_meta, dict) and row_meta.get("legacy_turn_id") is not None:
                    legacy_ids.add(int(row_meta["legacy_turn_id"]))
            except Exception:
                row_meta = {}
            try:
                row_actor = json.loads(row["actor_json"] or "{}")
                if not isinstance(row_actor, dict):
                    row_actor = {}
            except Exception:
                row_actor = {}

            parent_id = row["reply_to"]
            cur = conn.execute("DELETE FROM chat_messages WHERE id = ?", (int(turn_id),))
            # If this was a paired local/api (user, agent) turn in same session and user has no remaining agent replies, delete paired user too
            is_external_agent = (
                row_actor.get("origin") in ("external", "mcp")
                or row_actor.get("protocol") == "MCP"
            )
            if row["kind"] == "agent" and not is_external_agent and parent_id is not None:
                other = conn.execute(
                    "SELECT COUNT(*) FROM chat_messages WHERE session_id = ? AND reply_to = ? AND kind = 'agent'",
                    (sid, int(parent_id)),
                ).fetchone()[0]
                if int(other) == 0:
                    parent_row = conn.execute(
                        "SELECT id, meta_json FROM chat_messages WHERE id = ? AND session_id = ? AND kind = 'user'",
                        (int(parent_id), sid),
                    ).fetchone()
                    if parent_row:
                        try:
                            pmeta = json.loads(parent_row["meta_json"] or "{}")
                        except Exception:
                            pmeta = {}
                        if not pmeta.get("speak_only"):
                            conn.execute(
                                "DELETE FROM chat_messages WHERE id = ? AND session_id = ?",
                                (int(parent_id), sid),
                            )
                            removed_ids.add(int(parent_id))
                            legacy_ids.add(int(parent_id))
                            if isinstance(pmeta, dict) and pmeta.get("legacy_turn_id") is not None:
                                legacy_ids.add(int(pmeta["legacy_turn_id"]))

            for lid in legacy_ids:
                conn.execute("DELETE FROM chat_turns WHERE session_id = ? AND id = ?", (sid, lid))
            conn.execute(
                "UPDATE chat_messages SET reply_to = NULL WHERE session_id = ? AND reply_to = ?",
                (sid, int(turn_id)),
            )
            self._compact_pin_orders_locked(conn, sid)
            self._cleanup_output_references_locked(conn, sid, removed_ids, now)
            conn.execute("UPDATE chat_sessions SET updated_at = ? WHERE id = ?", (now, sid))
            return cur.rowcount > 0

    def star_turn_to_library(
        self,
        turn_id: int,
        *,
        title: str = "",
        kind: str = "full",
        folder: str = "From Chat",
    ) -> Optional[Dict[str, Any]]:
        turn = self.get_turn(turn_id)
        if not turn or not turn["response_text"].strip():
            return None
        res = self.star_message_to_library(turn_id, title=title, kind=kind, folder=folder)
        if not res:
            return None
        return {"turn": self.get_turn(turn_id), "prompt": res["prompt"]}

    def list_session_images(self, session_id: str) -> List[Dict[str, Any]]:
        """Collect all unique images in session S from atomic messages (request/response) and bound output ports."""
        session = self.ensure_session(session_id)
        messages = self.list_messages(session_id)
        turns = self.project_turns_from_messages(messages)
        # Map atomic message id -> projected turn (for backwards-compatible turn_seq/turn_id)
        msg_to_turn_info: Dict[int, Tuple[int, int]] = {}
        msgs_by_id = {int(m["id"]): m for m in messages}
        paired_user_to_turn: Dict[int, Tuple[int, int]] = {}
        for t in turns:
            tid = int(t["id"])
            tseq = int(t["seq"])
            msg_to_turn_info[tid] = (tid, tseq)
            m = msgs_by_id.get(tid)
            if m and m["kind"] == "agent" and m.get("reply_to") is not None:
                paired_user_to_turn[int(m["reply_to"])] = (tid, tseq)

        seen = set()
        images: List[Dict[str, Any]] = []

        def _append_img(
            att: Dict[str, Any],
            *,
            source_role: str,
            message_id: Optional[int] = None,
            message_seq: Optional[int] = None,
            turn_seq: Optional[int] = None,
            turn_id: Optional[int] = None,
        ) -> None:
            fname = str(att.get("filename") or "")
            if not fname or fname in seen or att.get("missing"):
                return
            if (
                str(att.get("media_type") or "").strip().lower() == "video"
                or str(att.get("mime") or "").strip().lower().startswith("video/")
                or Path(fname).suffix.lower() in (".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v")
            ):
                return
            seen.add(fname)
            entry: Dict[str, Any] = {
                "filename": fname,
                "name": att.get("name") or fname,
                "url": att.get("url") or f"/xcn_every_prompt/attachments/{fname}",
                "source_role": source_role,
            }
            if message_id is not None:
                entry["message_id"] = message_id
            if message_seq is not None:
                entry["message_seq"] = message_seq
            if turn_seq is not None:
                entry["turn_seq"] = turn_seq
            if turn_id is not None:
                entry["turn_id"] = turn_id
            if att.get("width") is not None:
                entry["width"] = att.get("width")
            if att.get("height") is not None:
                entry["height"] = att.get("height")
            images.append(entry)

        for m in reversed(messages):
            mid = int(m["id"])
            mseq = int(m["seq"])
            role = "response" if m["kind"] == "agent" else "request"
            t_info = msg_to_turn_info.get(mid) or paired_user_to_turn.get(mid)
            t_id, t_seq = t_info if t_info else (mid, mseq)
            for att in m.get("attachments") or []:
                if isinstance(att, dict):
                    _append_img(
                        att,
                        source_role=role,
                        message_id=mid,
                        message_seq=mseq,
                        turn_seq=t_seq,
                        turn_id=t_id,
                    )

        for out in session.get("outputs") or []:
            if isinstance(out, dict) and out.get("kind") == "image" and out.get("source") == "attachment":
                fname = str(out.get("filename") or "")
                if fname and fname not in seen:
                    _append_img(
                        {
                            "filename": fname,
                            "name": out.get("image_name") or fname,
                            "url": f"/xcn_every_prompt/attachments/{fname}",
                        },
                        source_role=str(out.get("turn_role") or "upload"),
                        turn_seq=out.get("turn_seq"),
                    )
        return images

    def get_effective_outputs(
        self,
        session_id: str,
        turns: Optional[List[Dict[str, Any]]] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Return canonical ordered multi-output mappings {O(String, j), O(Image, k)} for session S."""
        session = self.ensure_session(session_id)
        msgs_list = messages if messages is not None else self.list_messages(session_id)
        turns_list = turns if turns is not None else self.project_turns_from_messages(msgs_list)
        valid_ids = {int(m["id"]) for m in msgs_list} | {int(t["id"]) for t in turns_list}
        outputs = self._normalize_outputs(
            session.get("outputs") or [],
            fallback_assembly=session.get("assembly_items") or [],
            valid_turn_ids=valid_ids,
        )
        pidx = self._first_string_output_index(outputs)
        if pidx >= 0 and not outputs[pidx].get("items") and not session.get("has_explicit_outputs"):
            pinned = sorted(
                [t for t in turns_list if t["pinned_order"] is not None and str(t["response_text"] or "").strip()],
                key=lambda t: (int(t["pinned_order"]), int(t["id"])),
            )
            if pinned:
                migrated: List[Dict[str, Any]] = [
                    {"id": f"turn_{t['id']}", "type": "turn", "turn_id": int(t["id"])} for t in pinned
                ]
                if session.get("append_latest"):
                    migrated.append({"id": "latest", "type": "latest"})
                outputs[pidx] = {**outputs[pidx], "items": migrated}
        return outputs

    def get_effective_assembly_items(
        self,
        session_id: str,
        turns: Optional[List[Dict[str, Any]]] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Return canonical ordered assembly capsules (migrating legacy pinned_order seamlessly)."""
        session = self.ensure_session(session_id)
        msgs_list = messages if messages is not None else self.list_messages(session_id)
        turns_list = turns if turns is not None else self.project_turns_from_messages(msgs_list)
        valid_ids = {int(m["id"]) for m in msgs_list} | {int(t["id"]) for t in turns_list}
        explicit = self._normalize_assembly_items(session.get("assembly_items") or [], valid_turn_ids=valid_ids)
        if explicit:
            return explicit

        pinned = sorted(
            [t for t in turns_list if t["pinned_order"] is not None and str(t["response_text"] or "").strip()],
            key=lambda t: (int(t["pinned_order"]), int(t["id"])),
        )
        if not pinned:
            return []
        items: List[Dict[str, Any]] = [{"id": f"turn_{t['id']}", "type": "turn", "turn_id": int(t["id"])} for t in pinned]
        if session.get("append_latest"):
            items.append({"id": "latest", "type": "latest"})
        return items

    @staticmethod
    def concatenate_assembly_items(
        assembly_items: List[Dict[str, Any]],
        *,
        join_mode: str = "newline",
        resolve_content_fn: Any,
    ) -> str:
        """Deterministically concatenate ordered content & separator capsules per SPEC §6.2."""
        tokens: List[Tuple[str, str]] = []
        skipped_empty = False

        for item in assembly_items:
            itype = item.get("type")
            if itype == "separator":
                sep_str = "\n" if item.get("sep_kind") == "newline" else ", "
                if skipped_empty and tokens and tokens[-1][0] == "sep":
                    skipped_empty = False
                    continue
                tokens.append(("sep", sep_str))
                skipped_empty = False
            else:
                val = str(resolve_content_fn(item) or "").strip()
                if val:
                    tokens.append(("content", val))
                    skipped_empty = False
                else:
                    skipped_empty = True

        while tokens and tokens[0][0] == "sep":
            tokens.pop(0)
        while tokens and tokens[-1][0] == "sep":
            tokens.pop()

        has_explicit_sep = any(kind == "sep" for kind, _ in tokens)
        fallback_joiner = ", " if (not has_explicit_sep and join_mode == "comma") else "\n"

        out = ""
        pending_seps: List[str] = []
        for kind, val in tokens:
            if kind == "sep":
                pending_seps.append(val)
            else:
                if not out:
                    out = val
                else:
                    seps = pending_seps if pending_seps else [fallback_joiner]
                    if seps[0] == ", ":
                        out = re.sub(r"[ ,]*,[ ,]*$", "", out)
                    if not out:
                        out = val
                    else:
                        out += "".join(seps) + val
                pending_seps = []

        return out.strip()

    def assemble_session_core(
        self,
        session_id: str,
        *,
        draft_prompt: str = "",
    ) -> Dict[str, Any]:
        """Resolve core prompt segments from unified assembly_items, or auto-latest, or draft fallback."""
        session = self.ensure_session(session_id)
        messages = self.list_messages(session_id)
        messages_by_id = {int(m["id"]): m for m in messages}
        turns = self.project_turns_from_messages(messages)
        turns_by_id = {int(t["id"]): t for t in turns}
        non_empty = [
            t
            for t in turns
            if t["response_text"].strip() and not (t.get("response_meta") or {}).get("is_echo")
        ]
        latest = non_empty[-1] if non_empty else None
        assembly_items = self.get_effective_assembly_items(session_id, turns=turns, messages=messages)
        has_content_items = any(i["type"] != "separator" for i in assembly_items)

        if assembly_items and has_content_items:
            selected_turn_ids: List[int] = []
            selected_seqs: List[int] = []
            pin_labels: List[str] = []
            explicit_ref_ids = {
                int(i.get("turn_id") if i["type"] == "turn" else i.get("message_id"))
                for i in assembly_items
                if i["type"] in ("turn", "message")
            }

            def _resolve_item(item: Dict[str, Any]) -> str:
                itype = item["type"]
                if itype == "turn":
                    t = turns_by_id.get(int(item["turn_id"]))
                    if t and t["response_text"].strip():
                        selected_turn_ids.append(int(t["id"]))
                        selected_seqs.append(int(t["seq"]))
                        pin_labels.append(f"#{t['seq']}")
                        return t["response_text"].strip()
                    m = messages_by_id.get(int(item["turn_id"]))
                    if m and str(m.get("text") or "").strip():
                        selected_turn_ids.append(int(m["id"]))
                        selected_seqs.append(int(m["seq"]))
                        pin_labels.append(f"#{m['seq']}")
                        return str(m["text"]).strip()
                    return ""
                if itype == "message":
                    m = messages_by_id.get(int(item["message_id"]))
                    if m and str(m.get("text") or m.get("rendered_text") or "").strip():
                        txt = str(m.get("text") or m.get("rendered_text") or "").strip()
                        selected_turn_ids.append(int(m["id"]))
                        selected_seqs.append(int(m["seq"]))
                        pin_labels.append(f"#{m['seq']}")
                        return txt
                    return ""
                if itype == "latest":
                    if latest is not None and int(latest["id"]) not in explicit_ref_ids:
                        selected_turn_ids.append(int(latest["id"]))
                        selected_seqs.append(int(latest["seq"]))
                        pin_labels.append("⚡最新")
                        return latest["response_text"].strip()
                    return ""
                if itype == "text":
                    txt = str(item.get("content") or "").strip()
                    pin_labels.append(f"✏️{item.get('label') or '文本'}")
                    return txt
                if itype == "external":
                    pin_labels.append("🔌外部")
                    return ""
                return ""

            core_text = self.concatenate_assembly_items(
                assembly_items,
                join_mode=session["join_mode"],
                resolve_content_fn=_resolve_item,
            )
            has_latest_added = any(i["type"] == "latest" for i in assembly_items) and latest is not None and int(latest["id"]) not in explicit_ref_ids
            mode = "pinned_plus_latest" if has_latest_added else "pinned"
            label = "📌 " + "+".join(pin_labels) if pin_labels else "📌 自定义拼接"
            return {
                "session": {**session, "assembly_items": assembly_items},
                "mode": mode,
                "label": label,
                "selected_turn_ids": selected_turn_ids,
                "selected_seqs": selected_seqs,
                "assembly_items": assembly_items,
                "core_text": core_text,
            }

        if latest is not None:
            return {
                "session": {**session, "assembly_items": assembly_items},
                "mode": "auto_latest",
                "label": f"Auto · 最新 (#{latest['seq']})",
                "selected_turn_ids": [int(latest["id"])],
                "selected_seqs": [int(latest["seq"])],
                "assembly_items": assembly_items,
                "core_text": latest["response_text"].strip(),
            }

        if (draft_prompt or "").strip():
            return {
                "session": {**session, "assembly_items": assembly_items},
                "mode": "draft",
                "label": "草稿直出",
                "selected_turn_ids": [],
                "selected_seqs": [],
                "assembly_items": assembly_items,
                "core_text": draft_prompt.strip(),
            }

        return {
            "session": {**session, "assembly_items": assembly_items},
            "mode": "empty",
            "label": "空会话",
            "selected_turn_ids": [],
            "selected_seqs": [],
            "assembly_items": assembly_items,
            "core_text": "",
        }


_default_db: Optional[PromptDatabase] = None


def get_database() -> PromptDatabase:
    global _default_db
    if _default_db is None:
        _default_db = PromptDatabase()
    return _default_db
