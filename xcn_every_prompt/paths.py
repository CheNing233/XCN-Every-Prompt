"""Unified directory layout registry, initialization bootstrap, and legacy migration.

Plugin directory architecture:
  - `resources/` : All user-configurable resources at one unified hierarchy level
      - `resources/bin/llama.cpp/` Official `llama-server` executable & runtime DLLs
      - `resources/skills/`        Instruction templates (*.md / *.json / *.txt)
      - `resources/wildcards/`     Wildcard lists (*.txt)
      - `resources/tags/`          Tag CSV dictionaries, `custom_tags.csv`, and `repos/`
      - `resources/models/llm/`    Local GGUF / HuggingFace LLMs
      - `resources/models/tagger/` Local WD14 (.onnx / .safetensors + .csv) taggers
      - `resources/processors/`    Custom read-only Python pure-function processors (*.py)
      - `resources/rules/`         Tag cleanup rule sets (*.json)
      - `resources/prompts/`       Prompt library presets (*.md / *.json / *.txt)
  - `runtime/`   : All machine-local runtime state & rebuildable caches
      - `runtime/config.json`      Active configuration (roles, VRAM, paths, MCP tokens)
      - `runtime/db/every_prompt.db` Persistent sessions/history + FTS5 search mirror
      - `runtime/attachments/`     Image attachments uploaded/wired into sessions
      - `runtime/cache/tag_index.db` Rebuildable tag dictionary FTS5 cache
      - `runtime/cache/wildcard_idx/` Rebuildable O(1) wildcard line-offset caches
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("xcn_every_prompt.paths")

PLUGIN_ROOT = Path(__file__).resolve().parent.parent

# Canonical top-level roots
RESOURCES_DIR = PLUGIN_ROOT / "resources"
RUNTIME_DIR = PLUGIN_ROOT / "runtime"

# Configurable resource directories (all unified under `resources/`)
BIN_DIR = RESOURCES_DIR / "bin"
LLAMA_CPP_BIN_DIR = BIN_DIR / "llama.cpp"
SKILLS_DIR = RESOURCES_DIR / "skills"
WILDCARDS_DIR = RESOURCES_DIR / "wildcards"
TAGS_DIR = RESOURCES_DIR / "tags"
TAG_REPOS_DIR = TAGS_DIR / "repos"
CUSTOM_TAGS_FILE = TAGS_DIR / "custom_tags.csv"
MODELS_DIR = RESOURCES_DIR / "models"
LLM_MODELS_DIR = MODELS_DIR / "llm"
TAGGER_MODELS_DIR = MODELS_DIR / "tagger"
PROCESSORS_DIR = RESOURCES_DIR / "processors"
RULES_DIR = RESOURCES_DIR / "rules"
PROMPTS_DIR = RESOURCES_DIR / "prompts"

# Runtime directories & files (all unified under `runtime/`)
CONFIG_FILE = RUNTIME_DIR / "config.json"
DB_DIR = RUNTIME_DIR / "db"
DB_PATH = DB_DIR / "every_prompt.db"
ATTACHMENTS_DIR = RUNTIME_DIR / "attachments"
TMP_SESSIONS_DIR = RUNTIME_DIR / "tmp_sessions"
CACHE_DIR = RUNTIME_DIR / "cache"
TAG_INDEX_DB_PATH = CACHE_DIR / "tag_index.db"
WILDCARD_INDEX_DIR = CACHE_DIR / "wildcard_idx"

# Legacy paths kept for lossless one-time migration and read-only fallback
LEGACY_DATA_DIR = PLUGIN_ROOT / "data"
LEGACY_MODELS_DIR = PLUGIN_ROOT / "models"
DATA_DIR = RUNTIME_DIR  # Backwards-compatible alias


@dataclass(frozen=True)
class PluginLayout:
    """Resolved directory layout for either the default plugin tree or an isolated sandbox."""

    resources_dir: Path
    runtime_dir: Path
    is_default_plugin_layout: bool = True
    flat_db_path: bool = False

    # --- Configurable Resources ---

    @property
    def bin_dir(self) -> Path:
        return self.resources_dir / "bin"

    @property
    def llama_cpp_bin_dir(self) -> Path:
        return self.bin_dir / "llama.cpp"

    @property
    def skills_dir(self) -> Path:
        return self.resources_dir / "skills"

    @property
    def wildcards_dir(self) -> Path:
        return self.resources_dir / "wildcards"

    @property
    def tags_dir(self) -> Path:
        return self.resources_dir / "tags"

    @property
    def tag_repos_dir(self) -> Path:
        return self.tags_dir / "repos"

    @property
    def custom_tags_file(self) -> Path:
        return self.tags_dir / "custom_tags.csv"

    @property
    def models_dir(self) -> Path:
        return self.resources_dir / "models"

    @property
    def llm_models_dir(self) -> Path:
        return self.models_dir / "llm"

    @property
    def tagger_models_dir(self) -> Path:
        return self.models_dir / "tagger"

    @property
    def processors_dir(self) -> Path:
        return self.resources_dir / "processors"

    @property
    def rules_dir(self) -> Path:
        return self.resources_dir / "rules"

    @property
    def prompts_dir(self) -> Path:
        return self.resources_dir / "prompts"

    # --- Runtime State & Caches ---

    @property
    def config_path(self) -> Path:
        return self.runtime_dir / "config.json"

    @property
    def db_dir(self) -> Path:
        return self.runtime_dir if self.flat_db_path else (self.runtime_dir / "db")

    @property
    def db_path(self) -> Path:
        return self.db_dir / "every_prompt.db"

    @property
    def attachments_dir(self) -> Path:
        return self.runtime_dir / "attachments"

    @property
    def tmp_sessions_dir(self) -> Path:
        return self.runtime_dir / "tmp_sessions"

    @property
    def cache_dir(self) -> Path:
        return self.runtime_dir / "cache"

    @property
    def tag_index_db_path(self) -> Path:
        return self.cache_dir / "tag_index.db"

    @property
    def wildcard_index_dir(self) -> Path:
        return self.cache_dir / "wildcard_idx"

    def all_resource_directories(self) -> List[Path]:
        return [
            self.resources_dir,
            self.bin_dir,
            self.llama_cpp_bin_dir,
            self.skills_dir,
            self.wildcards_dir,
            self.tags_dir,
            self.tag_repos_dir,
            self.models_dir,
            self.llm_models_dir,
            self.tagger_models_dir,
            self.processors_dir,
            self.rules_dir,
            self.prompts_dir,
        ]

    def all_runtime_directories(self) -> List[Path]:
        return [
            self.runtime_dir,
            self.db_dir,
            self.attachments_dir,
            self.tmp_sessions_dir,
            self.cache_dir,
            self.wildcard_index_dir,
        ]

    def reset_tmp_sessions_dir(self) -> Path:
        """Clear and recreate ephemeral attachment directory for in-memory temporary projects."""
        tmp_dir = self.tmp_sessions_dir
        try:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
        except Exception:
            pass
        tmp_dir.mkdir(parents=True, exist_ok=True)
        return tmp_dir

    def ensure_directories(self) -> None:
        """Create every configurable resource directory and runtime directory idempotently."""
        for directory in (*self.all_resource_directories(), *self.all_runtime_directories()):
            directory.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "resources_root": str(self.resources_dir),
            "runtime_root": str(self.runtime_dir),
            "resources": {
                "llama_cpp_bin": str(self.llama_cpp_bin_dir),
                "skills": str(self.skills_dir),
                "wildcards": str(self.wildcards_dir),
                "tags": str(self.tags_dir),
                "tag_repos": str(self.tag_repos_dir),
                "custom_tags_file": str(self.custom_tags_file),
                "models": str(self.models_dir),
                "llm_models": str(self.llm_models_dir),
                "tagger_models": str(self.tagger_models_dir),
                "processors": str(self.processors_dir),
                "rules": str(self.rules_dir),
                "prompts": str(self.prompts_dir),
            },
            "runtime": {
                "config_file": str(self.config_path),
                "db_dir": str(self.db_dir),
                "db_file": str(self.db_path),
                "attachments": str(self.attachments_dir),
                "tmp_sessions": str(self.tmp_sessions_dir),
                "cache": str(self.cache_dir),
                "tag_index_db": str(self.tag_index_db_path),
                "wildcard_index": str(self.wildcard_index_dir),
            },
        }

    @classmethod
    def resolve(
        cls,
        *,
        data_dir: Optional[Path] = None,
        resources_dir: Optional[Path] = None,
        runtime_dir: Optional[Path] = None,
    ) -> "PluginLayout":
        if resources_dir is not None or runtime_dir is not None:
            res = Path(resources_dir) if resources_dir is not None else RESOURCES_DIR
            run = Path(runtime_dir) if runtime_dir is not None else (Path(data_dir) if data_dir is not None else RUNTIME_DIR)
            try:
                is_def = res.resolve() == RESOURCES_DIR.resolve() and run.resolve() == RUNTIME_DIR.resolve()
            except OSError:
                is_def = False
            return cls(resources_dir=res, runtime_dir=run, is_default_plugin_layout=is_def, flat_db_path=False)

        if data_dir is not None:
            d = Path(data_dir)
            try:
                dr = d.resolve()
                if dr in (RUNTIME_DIR.resolve(), LEGACY_DATA_DIR.resolve()):
                    return cls(
                        resources_dir=RESOURCES_DIR,
                        runtime_dir=RUNTIME_DIR,
                        is_default_plugin_layout=True,
                        flat_db_path=False,
                    )
            except OSError:
                pass
            return cls(
                resources_dir=d,
                runtime_dir=d,
                is_default_plugin_layout=False,
                flat_db_path=True,
            )

        return cls(
            resources_dir=RESOURCES_DIR,
            runtime_dir=RUNTIME_DIR,
            is_default_plugin_layout=True,
            flat_db_path=False,
        )


DEFAULT_LAYOUT = PluginLayout(
    resources_dir=RESOURCES_DIR,
    runtime_dir=RUNTIME_DIR,
    is_default_plugin_layout=True,
    flat_db_path=False,
)


_LEGACY_MIGRATION_MARKER = ".legacy_migrated_v1.json"


def _migration_marker_path(layout: PluginLayout) -> Path:
    return layout.runtime_dir / _LEGACY_MIGRATION_MARKER


def is_legacy_layout_migrated(layout: PluginLayout) -> bool:
    return _migration_marker_path(layout).is_file()


def copy_sqlite_db_safe(src: Path, dst: Path) -> bool:
    """Copy a SQLite database (including WAL changes) atomically via SQLite backup + quick_check."""
    if not src.is_file() or dst.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f"{dst.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.migrating"
    try:
        src_conn = sqlite3.connect(str(src), timeout=15.0)
        try:
            dst_conn = sqlite3.connect(str(tmp), timeout=15.0)
            try:
                src_conn.backup(dst_conn)
                check_row = dst_conn.execute("PRAGMA quick_check").fetchone()
                if not check_row or str(check_row[0]).strip().lower() != "ok":
                    raise RuntimeError(f"SQLite integrity check failed: {check_row}")
            finally:
                dst_conn.close()
        finally:
            src_conn.close()
        os.replace(tmp, dst)
        return True
    except Exception as exc:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise RuntimeError(f"SQLite safe backup failed for {src} -> {dst}: {exc}") from exc


_copy_sqlite_db_safe = copy_sqlite_db_safe


def _copy_tree_files_if_missing(
    src_dir: Path,
    dst_dir: Path,
    *,
    suffixes: Optional[tuple[str, ...]] = None,
    recursive: bool = False,
    skip_names: tuple[str, ...] = ("readme.md",),
) -> int:
    if not src_dir.is_dir():
        return 0
    try:
        if src_dir.resolve() == dst_dir.resolve():
            return 0
    except OSError:
        return 0
    copied = 0
    iterator = src_dir.rglob("*") if recursive else src_dir.iterdir()
    for item in iterator:
        if not item.is_file():
            continue
        if item.name.casefold() in skip_names:
            continue
        if suffixes and item.suffix.lower() not in suffixes:
            continue
        rel = item.relative_to(src_dir)
        target = dst_dir / rel
        if target.exists():
            continue
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)
            copied += 1
        except OSError as exc:
            logger.warning("Failed migrating legacy file %s -> %s: %s", item, target, exc)
    return copied


def migrate_legacy_layout(
    layout: PluginLayout,
    *,
    legacy_data_dir: Path = LEGACY_DATA_DIR,
) -> Dict[str, Any]:
    """Losslessly migrate existing legacy `data/` state into `resources/` and `runtime/` once.

    Never overwrites existing files at the target paths. Large model binaries in legacy `models/`
    are NOT duplicated on disk; they remain discoverable automatically as read-only fallback dirs.
    """
    summary: Dict[str, Any] = {
        "skipped": False,
        "migrated_config": False,
        "migrated_db": False,
        "migrated_tag_index": False,
        "copied_attachments": 0,
        "copied_wildcard_idx": 0,
        "copied_wildcards": 0,
        "copied_processors": 0,
        "copied_tag_csvs": 0,
        "errors": [],
    }
    if not legacy_data_dir.is_dir():
        return summary
    if is_legacy_layout_migrated(layout):
        summary["skipped"] = True
        return summary
    try:
        if legacy_data_dir.resolve() == layout.runtime_dir.resolve():
            return summary
    except OSError:
        return summary

    layout.ensure_directories()

    # 1) Runtime state & caches
    legacy_cfg = legacy_data_dir / "config.json"
    if legacy_cfg.is_file() and not layout.config_path.exists():
        try:
            shutil.copy2(legacy_cfg, layout.config_path)
            summary["migrated_config"] = True
        except OSError as exc:
            logger.warning("Failed migrating config.json: %s", exc)
            summary["errors"].append(f"config.json: {exc}")

    try:
        if copy_sqlite_db_safe(legacy_data_dir / "every_prompt.db", layout.db_path):
            summary["migrated_db"] = True
    except Exception as exc:
        logger.error("Failed migrating legacy every_prompt.db: %s", exc)
        summary["errors"].append(f"every_prompt.db: {exc}")

    try:
        if copy_sqlite_db_safe(legacy_data_dir / "tag_index.db", layout.tag_index_db_path):
            summary["migrated_tag_index"] = True
    except Exception as exc:
        logger.warning("Failed migrating legacy tag_index.db (will rebuild from CSV): %s", exc)

    summary["copied_attachments"] = _copy_tree_files_if_missing(
        legacy_data_dir / "attachments",
        layout.attachments_dir,
        recursive=False,
    )
    summary["copied_wildcard_idx"] = _copy_tree_files_if_missing(
        legacy_data_dir / "cache" / "wildcard_idx",
        layout.wildcard_index_dir,
        suffixes=(".lineidx",),
        recursive=False,
    )

    # 2) User-authored resource files in legacy data/
    summary["copied_wildcards"] = _copy_tree_files_if_missing(
        legacy_data_dir / "wildcards",
        layout.wildcards_dir,
        suffixes=(".txt",),
        recursive=True,
    )
    summary["copied_processors"] = _copy_tree_files_if_missing(
        legacy_data_dir / "processors",
        layout.processors_dir,
        suffixes=(".py",),
        recursive=False,
    )
    summary["copied_tag_csvs"] = _copy_tree_files_if_missing(
        legacy_data_dir / "tags",
        layout.tags_dir,
        suffixes=(".csv",),
        recursive=False,
    )
    if not summary["errors"]:
        marker = _migration_marker_path(layout)
        try:
            marker_tmp = marker.with_suffix(".json.tmp")
            marker_tmp.write_text(
                json.dumps({"version": 1, "migrated_at": time.time(), "summary": summary}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(marker_tmp, marker)
        except OSError as exc:
            logger.warning("Failed writing legacy migration marker %s: %s", marker, exc)
    return summary


def bootstrap_plugin_layout(layout: Optional[PluginLayout] = None) -> PluginLayout:
    """Initialize every plugin resource/runtime directory and baseline resource files at startup."""
    eff = layout or DEFAULT_LAYOUT
    eff.ensure_directories()
    if eff.is_default_plugin_layout:
        mig = migrate_legacy_layout(eff)
        if mig.get("errors"):
            logger.error("[XCN Every Prompt] Legacy migration completed with errors: %s", mig["errors"])
    # Materialize default config, skills, rules, prompts, and custom_tags.csv without heavy indexing.
    # Only touch process-wide singletons when bootstrapping the default plugin layout.
    try:
        if layout is None or eff == DEFAULT_LAYOUT:
            from .config import get_config_manager
            from .database import get_database
            from .tag_dict import get_tag_dictionary

            get_config_manager()
            get_database()
            get_tag_dictionary().ensure_custom_tags_file()
        else:
            from .config import ConfigManager
            from .database import PromptDatabase
            from .tag_dict import TagDictionary

            cm = ConfigManager(layout=eff)
            PromptDatabase(layout=eff, config_manager=cm)
            TagDictionary(config_manager=cm).ensure_custom_tags_file()
    except Exception as exc:
        logger.warning("[XCN Every Prompt] Bootstrap initialization warning: %s", exc)
    return eff
