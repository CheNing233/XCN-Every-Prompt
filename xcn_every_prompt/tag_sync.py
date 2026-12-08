"""Atomic Git synchronization and status inspection for upstream tag repositories.

All upstream repositories remain completely unmodified on disk under `data/tags/repos/`:
  1. `danbooru-tags-data-zh`      (MIT — 5-category ZH translations + aliases + notes)
  2. `datasets_danbooru_tag_wiki` (Danbooru Wiki descriptions + Other Names)
  3. `dbr-e621-lists-archive`     (Unlicense — sparse shallow checkout of latest merged EN tag CSV only)

Atomic update guarantee:
  - Before pulling, every existing repo records its current HEAD commit in a temporary
    local backup ref (`refs/xcn-backup/pre-sync`) plus sparse-checkout patterns.
  - Each repo is fetched, checked out, and content-sniffed to verify expected CSV schemas exist.
  - When a TagDictionary is supplied, the SQLite index is rebuilt inside a single transaction
    with an in-memory sanity guard (`min_tags_guard`).
  - If ANY repo fetch, schema validation, or SQLite rebuild fails, EVERY modified repo is
    rolled back to its exact pre-sync commit & sparse state and any partial fresh clone is removed.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import ConfigManager, TAGS_DIR, get_config_manager, sniff_tag_csv_kind

logger = logging.getLogger(__name__)

_BACKUP_REF = "refs/xcn-backup/pre-sync"
_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")
_SYNC_LOCK = threading.Lock()


@dataclass(frozen=True)
class UpstreamRepoSpec:
    id: str
    name: str
    role: str
    url: str
    expected_kinds: Tuple[str, ...]
    sparse: bool = False
    preferred_prefix: str = ""


UPSTREAM_TAG_REPOS: Tuple[UpstreamRepoSpec, ...] = (
    UpstreamRepoSpec(
        id="dbr-e621-lists-archive",
        name="dbr-e621-lists-archive",
        role="主词表",
        url="https://github.com/DraconicDragon/dbr-e621-lists-archive.git",
        expected_kinds=("main",),
        sparse=True,
        preferred_prefix="tag-lists/danbooru_e621_merged/",
    ),
    UpstreamRepoSpec(
        id="danbooru-tags-data-zh",
        name="danbooru-tags-data-zh",
        role="中文翻译与释义",
        url="https://github.com/amenorira/danbooru-tags-data-zh.git",
        expected_kinds=("rich", "translations"),
        sparse=False,
    ),
    UpstreamRepoSpec(
        id="datasets_danbooru_tag_wiki",
        name="datasets_danbooru_tag_wiki",
        role="Danbooru Wiki",
        url="https://github.com/CheNing233/datasets_danbooru_tag_wiki.git",
        expected_kinds=("wiki",),
        sparse=False,
    ),
)


@dataclass
class _RepoSnapshot:
    spec: UpstreamRepoSpec
    target: Path
    existed: bool
    prev_commit: str
    prev_sparse_patterns: Optional[List[str]]
    backup_ref_set: bool = False
    mutated: bool = False


def _git_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env.setdefault("LC_ALL", "C")
    return env


def is_git_available() -> bool:
    return shutil.which("git") is not None


def _run_git(args: Sequence[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess[str]:
    cmd = ["git", *args]
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=_git_env(),
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"git {' '.join(args)} 失败 (exit {proc.returncode}): {detail[:400]}")
    return proc


def _git_rev_parse(repo_dir: Path, rev: str = "HEAD") -> str:
    proc = _run_git(["rev-parse", rev], cwd=repo_dir, check=False)
    return proc.stdout.strip() if proc.returncode == 0 else ""


def _git_commit_meta(repo_dir: Path) -> Tuple[str, str]:
    proc = _run_git(["log", "-1", "--format=%h%x1f%cI"], cwd=repo_dir, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        return "", ""
    parts = proc.stdout.strip().split("\x1f", 1)
    short_sha = parts[0].strip() if parts else ""
    committed_at = parts[1].strip() if len(parts) > 1 else ""
    return short_sha, committed_at


def _read_sparse_patterns(repo_dir: Path) -> Optional[List[str]]:
    proc = _run_git(["sparse-checkout", "list"], cwd=repo_dir, check=False)
    if proc.returncode != 0:
        return None
    patterns = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return patterns or None


def pick_latest_dbr_csv(paths: Sequence[str], preferred_prefix: str = "tag-lists/danbooru_e621_merged/") -> Optional[str]:
    """Select the latest merged Danbooru/e621 CSV from a git tree, with rename-resilient fallbacks."""
    clean = [p.strip().lstrip("/") for p in paths if p.strip().lower().endswith(".csv") and "unrefined" not in p.lower()]
    if not clean:
        return None

    # Tier 1: Preferred canonical merged directory
    tier1 = [p for p in clean if preferred_prefix and p.startswith(preferred_prefix)]
    # Tier 2: Any merged/danbooru/e621 CSV anywhere in repo (resilient if upstream renames folder)
    tier2 = [
        p
        for p in clean
        if any(tok in p.lower() for tok in ("danbooru_e621", "danbooru", "e621", "merged"))
    ]
    pool = tier1 or tier2 or clean

    def _sort_key(path: str):
        m = _DATE_RE.search(path)
        date_str = m.group(1) if m else "0000-00-00"
        prefer_merged = 1 if "merged" in path.lower() else 0
        prefer_spc = 1 if "spc" in path.lower() else 0
        return (date_str, prefer_merged, prefer_spc, path.lower())

    pool.sort(key=_sort_key)
    return pool[-1]


def _iter_non_git_csvs(repo_dir: Path) -> List[Path]:
    if not repo_dir.is_dir():
        return []
    files: List[Path] = []
    for p in repo_dir.rglob("*.csv"):
        if any(part == ".git" for part in p.parts):
            continue
        if p.is_file():
            files.append(p)
    files.sort(key=lambda p: p.as_posix().casefold())
    return files


def _validate_repo_contents(spec: UpstreamRepoSpec, target: Path) -> List[Path]:
    csvs = _iter_non_git_csvs(target)
    matched: List[Path] = []
    for p in csvs:
        try:
            if p.stat().st_size <= 0:
                continue
        except OSError:
            continue
        if sniff_tag_csv_kind(p) in spec.expected_kinds:
            matched.append(p)
    if not matched:
        raise RuntimeError(
            f"仓库 {spec.name} 更新后未发现有效的 {'/'.join(spec.expected_kinds)} 格式 CSV（共扫描 {len(csvs)} 个文件）"
        )
    return matched


def _snapshot_repo(spec: UpstreamRepoSpec, repos_dir: Path) -> _RepoSnapshot:
    target = repos_dir / spec.id
    existed = (target / ".git").exists()
    prev_commit = _git_rev_parse(target, "HEAD") if existed else ""
    prev_sparse = _read_sparse_patterns(target) if (existed and spec.sparse) else None
    snap = _RepoSnapshot(
        spec=spec,
        target=target,
        existed=existed,
        prev_commit=prev_commit,
        prev_sparse_patterns=prev_sparse,
    )
    if existed and prev_commit:
        proc = _run_git(["update-ref", _BACKUP_REF, prev_commit], cwd=target, check=False)
        snap.backup_ref_set = proc.returncode == 0
    return snap


def _rollback_repo(snap: _RepoSnapshot) -> None:
    if not snap.mutated:
        if snap.backup_ref_set and (snap.target / ".git").exists():
            _run_git(["update-ref", "-d", _BACKUP_REF], cwd=snap.target, check=False)
        return

    try:
        if snap.existed and snap.prev_commit and (snap.target / ".git").exists():
            if snap.spec.sparse and snap.prev_sparse_patterns:
                norm_patterns = [p if p.startswith("/") else f"/{p}" for p in snap.prev_sparse_patterns]
                _run_git(["sparse-checkout", "set", "--no-cone", *norm_patterns], cwd=snap.target, check=False)
            _run_git(["reset", "--hard", snap.prev_commit], cwd=snap.target, check=False)
            if snap.backup_ref_set:
                _run_git(["update-ref", "-d", _BACKUP_REF], cwd=snap.target, check=False)
        elif not snap.existed and snap.target.exists():
            shutil.rmtree(snap.target, ignore_errors=True)
    except Exception as exc:
        logger.warning("Failed rolling back tag repo %s: %s", snap.spec.id, exc)


def _cleanup_backup_ref(snap: _RepoSnapshot) -> None:
    if snap.backup_ref_set and (snap.target / ".git").exists():
        _run_git(["update-ref", "-d", _BACKUP_REF], cwd=snap.target, check=False)


def _sync_single_repo(snap: _RepoSnapshot, repos_dir: Path) -> Dict[str, Any]:
    spec = snap.spec
    target = snap.target
    t0 = time.perf_counter()

    if spec.sparse:
        if not snap.existed:
            snap.mutated = True
            _run_git(
                [
                    "clone",
                    "--depth",
                    "1",
                    "--filter=blob:none",
                    "--no-checkout",
                    "--sparse",
                    spec.url,
                    str(target),
                ],
                cwd=repos_dir,
            )
            target_ref = "HEAD"
        else:
            _run_git(["fetch", "--depth", "1", "origin"], cwd=target)
            target_ref = "FETCH_HEAD"

        tree_proc = _run_git(["ls-tree", "-r", "--name-only", target_ref], cwd=target)
        latest = pick_latest_dbr_csv(tree_proc.stdout.splitlines(), preferred_prefix=spec.preferred_prefix)
        if not latest:
            raise RuntimeError(f"仓库 {spec.name} 中未找到可用的合并词表 CSV")

        new_commit = _git_rev_parse(target, target_ref)
        desired_patterns = [f"/{latest}", "/LICENSE", "/README.md"]
        current_csv_present = (target / latest).is_file()
        if (not snap.existed) or (new_commit != snap.prev_commit) or (not current_csv_present):
            snap.mutated = True
            _run_git(["sparse-checkout", "set", "--no-cone", *desired_patterns], cwd=target)
            if snap.existed:
                _run_git(["reset", "--hard", target_ref], cwd=target)
            else:
                _run_git(["checkout", "HEAD"], cwd=target)

        checked_file = target / latest
        if not checked_file.is_file() or checked_file.stat().st_size <= 0:
            raise RuntimeError(f"仓库 {spec.name} 稀疏检出文件缺失或为空: {latest}")
        matched = _validate_repo_contents(spec, target)
    else:
        if not snap.existed:
            snap.mutated = True
            _run_git(["clone", "--depth", "1", spec.url, str(target)], cwd=repos_dir)
        else:
            _run_git(["fetch", "--depth", "1", "origin"], cwd=target)
            fetched_commit = _git_rev_parse(target, "FETCH_HEAD")
            if fetched_commit and fetched_commit != snap.prev_commit:
                snap.mutated = True
                _run_git(["reset", "--hard", "FETCH_HEAD"], cwd=target)
        matched = _validate_repo_contents(spec, target)

    new_commit = _git_rev_parse(target, "HEAD")
    short_sha, committed_at = _git_commit_meta(target)
    changed = (not snap.existed) or (bool(new_commit) and new_commit != snap.prev_commit)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "id": spec.id,
        "name": spec.name,
        "role": spec.role,
        "url": spec.url,
        "prev_commit": snap.prev_commit[:7] if snap.prev_commit else "",
        "commit": short_sha or (new_commit[:7] if new_commit else ""),
        "committed_at": committed_at,
        "changed": changed,
        "matched_files": [p.name for p in matched],
        "duration_ms": elapsed_ms,
    }


def get_upstream_repos_status(
    config_manager: Optional[ConfigManager] = None,
    *,
    repos_dir: Optional[Path] = None,
    specs: Sequence[UpstreamRepoSpec] = UPSTREAM_TAG_REPOS,
) -> Dict[str, Any]:
    """Inspect local upstream tag repositories without making any network requests."""
    cm = config_manager or get_config_manager()
    root = Path(repos_dir) if repos_dir else (TAGS_DIR / "repos")
    sources = cm.get_tag_csv_sources()
    all_active = [p for group in ("main", "rich", "wiki", "translations") for p in sources.get(group, [])]

    items: List[Dict[str, Any]] = []
    for spec in specs:
        target = root / spec.id
        installed = (target / ".git").exists()
        short_sha, committed_at = _git_commit_meta(target) if installed else ("", "")

        try:
            target_res = target.resolve()
        except Exception:
            target_res = target

        repo_active: List[str] = []
        size_bytes = 0
        for p in all_active:
            try:
                p.resolve().relative_to(target_res)
            except ValueError:
                continue
            repo_active.append(p.name)
            try:
                size_bytes += p.stat().st_size
            except OSError:
                pass

        items.append(
            {
                "id": spec.id,
                "name": spec.name,
                "role": spec.role,
                "url": spec.url,
                "sparse": spec.sparse,
                "installed": installed,
                "commit": short_sha,
                "committed_at": committed_at,
                "active_files": repo_active,
                "size_bytes": size_bytes,
            }
        )

    return {
        "git_available": is_git_available(),
        "repos": items,
    }


def sync_upstream_tag_repos(
    *,
    config_manager: Optional[ConfigManager] = None,
    tag_dict: Optional[Any] = None,
    repos_dir: Optional[Path] = None,
    specs: Sequence[UpstreamRepoSpec] = UPSTREAM_TAG_REPOS,
    include_dbr: bool = True,
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    """Atomically sync upstream tag repos via git pull and rebuild SQLite index.

    If any repository pull, CSV schema validation, or SQLite index rebuild fails,
    every mutated repository is rolled back to its exact pre-sync commit & sparse state.
    """
    if not is_git_available():
        return {
            "ok": False,
            "rolled_back": False,
            "error": "未检测到系统 git 命令，请先安装 Git 并确保在 PATH 中可用",
            "repos": [],
        }

    if not _SYNC_LOCK.acquire(blocking=False):
        return {
            "ok": False,
            "rolled_back": False,
            "busy": True,
            "error": "词库同步正在进行中，请稍候",
            "repos": [],
        }

    t_start = time.perf_counter()
    cm = config_manager or get_config_manager()
    root = Path(repos_dir) if repos_dir else (TAGS_DIR / "repos")
    root.mkdir(parents=True, exist_ok=True)
    active_specs = [s for s in specs if include_dbr or not s.sparse]
    snapshots: List[_RepoSnapshot] = []
    repo_results: List[Dict[str, Any]] = []
    failed_repo = ""

    try:
        prev_total = 0
        if tag_dict is not None:
            try:
                prev_stats = tag_dict.stats()
                prev_total = int(prev_stats.get("total_tags", 0))
            except Exception:
                prev_total = 0

        for spec in active_specs:
            snapshots.append(_snapshot_repo(spec, root))

        for snap in snapshots:
            failed_repo = snap.spec.id
            res = _sync_single_repo(snap, root)
            repo_results.append(res)
        failed_repo = ""

        any_changed = any(r.get("changed") for r in repo_results)
        index_info: Optional[Dict[str, Any]] = None
        if tag_dict is not None:
            if any_changed or force_rebuild or prev_total == 0:
                min_guard = max(100, prev_total // 2) if prev_total >= 1000 else 0
                index_info = tag_dict.rebuild(min_tags_guard=min_guard)
            else:
                index_info = tag_dict.ensure_built()

        for snap in snapshots:
            _cleanup_backup_ref(snap)

        elapsed_ms = round((time.perf_counter() - t_start) * 1000, 1)
        status_after = get_upstream_repos_status(cm, repos_dir=root, specs=specs)
        return {
            "ok": True,
            "updated": any_changed,
            "rolled_back": False,
            "duration_ms": elapsed_ms,
            "sync_results": repo_results,
            "repos": status_after["repos"],
            "index": index_info,
        }
    except Exception as exc:
        logger.warning("Upstream tag sync failed (%s); rolling back all repositories: %s", failed_repo or "index", exc)
        for snap in reversed(snapshots):
            _rollback_repo(snap)

        elapsed_ms = round((time.perf_counter() - t_start) * 1000, 1)
        status_after = get_upstream_repos_status(cm, repos_dir=root, specs=specs)
        return {
            "ok": False,
            "updated": False,
            "rolled_back": True,
            "failed_repo": failed_repo,
            "error": str(exc),
            "duration_ms": elapsed_ms,
            "sync_results": repo_results,
            "repos": status_after["repos"],
        }
    finally:
        _SYNC_LOCK.release()
