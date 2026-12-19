"""Git-based plugin version inspection and fast-forward auto-updater for XCN Every Prompt."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import urlsplit, urlunsplit

from .paths import PLUGIN_ROOT

logger = logging.getLogger("xcn_every_prompt.plugin_updater")

_UPDATE_LOCK = threading.Lock()
_SSH_CRED_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*://)([^/@:\s]+):([^/@\s]+)@")


def _git_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env.setdefault("LC_ALL", "C")
    return env


def _redact_remote_url(raw_url: str) -> str:
    url = str(raw_url or "").strip()
    if not url:
        return ""
    if "://" in url:
        try:
            parts = urlsplit(url)
            if parts.username or parts.password:
                host = parts.hostname or ""
                if parts.port:
                    host = f"{host}:{parts.port}"
                netloc = f"***@{host}" if host else "***"
                return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
        except Exception:
            return _SSH_CRED_RE.sub(r"\1***:***@", url)
    return url


def _run_git(
    args: Sequence[str],
    cwd: Path,
    *,
    timeout: float = 45.0,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=_git_env(),
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"git {' '.join(args)} 失败 (exit {proc.returncode}): {detail[:400]}")
    return proc


def _read_commit_info(repo: Path, ref: str = "HEAD") -> Dict[str, str]:
    proc = _run_git(["log", "-1", "--format=%H%x1f%h%x1f%s%x1f%cI", ref], repo, timeout=15.0)
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"full": "", "short": "", "subject": "", "date": ""}
    parts = proc.stdout.strip().split("\x1f")
    return {
        "full": parts[0].strip() if len(parts) > 0 else "",
        "short": parts[1].strip() if len(parts) > 1 else "",
        "subject": parts[2].strip() if len(parts) > 2 else "",
        "date": parts[3].strip() if len(parts) > 3 else "",
    }


def _resolve_remote_and_upstream(repo: Path, branch: str) -> tuple[str, str, str]:
    """Return `(remote_name, remote_branch, upstream_ref)`."""
    up_proc = _run_git(["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"], repo, timeout=10.0)
    if up_proc.returncode == 0 and "/" in up_proc.stdout.strip():
        upstream = up_proc.stdout.strip()
        rname, rbranch = upstream.split("/", 1)
        return rname.strip(), rbranch.strip(), upstream

    # Fallback: prefer `origin`, else first configured remote
    remotes_proc = _run_git(["remote"], repo, timeout=10.0)
    remotes = [r.strip() for r in remotes_proc.stdout.splitlines() if r.strip()] if remotes_proc.returncode == 0 else []
    if not remotes:
        return "", "", ""
    rname = "origin" if "origin" in remotes else remotes[0]
    rbranch = branch if branch and branch != "HEAD" else "main"
    return rname, rbranch, f"{rname}/{rbranch}"


def _list_commits_between(repo: Path, base_ref: str, target_ref: str, limit: int = 15) -> List[Dict[str, str]]:
    proc = _run_git(
        ["log", f"{base_ref}..{target_ref}", f"-n{limit}", "--format=%h%x1f%s%x1f%cs"],
        repo,
        timeout=15.0,
    )
    if proc.returncode != 0:
        return []
    out: List[Dict[str, str]] = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        parts = line.split("\x1f")
        out.append({
            "sha": parts[0].strip() if len(parts) > 0 else "",
            "subject": parts[1].strip() if len(parts) > 1 else "",
            "date": parts[2].strip() if len(parts) > 2 else "",
        })
    return out


def get_plugin_git_status(
    *,
    repo_dir: Optional[Path] = None,
    check_remote: bool = False,
) -> Dict[str, Any]:
    """Inspect plugin Git repository state and optionally fetch upstream to check for updates."""
    repo = Path(repo_dir) if repo_dir is not None else PLUGIN_ROOT
    git_available = shutil.which("git") is not None
    base: Dict[str, Any] = {
        "ok": True,
        "git_available": git_available,
        "is_git_repo": False,
        "repo_path": str(repo),
        "branch": "",
        "detached": False,
        "remote_name": "",
        "remote_branch": "",
        "remote_url": "",
        "upstream": "",
        "local_commit": "",
        "local_short": "",
        "local_subject": "",
        "local_date": "",
        "remote_commit": "",
        "remote_short": "",
        "remote_subject": "",
        "remote_date": "",
        "dirty": False,
        "dirty_files": [],
        "behind_count": 0,
        "ahead_count": 0,
        "has_update": False,
        "can_fast_forward": False,
        "checked_remote": False,
        "fetch_error": "",
        "pending_commits": [],
    }
    if not git_available:
        base["ok"] = False
        base["error"] = "未检测到系统 git 命令，无法自动检测或同步插件更新。"
        return base

    inside = _run_git(["rev-parse", "--is-inside-work-tree"], repo, timeout=10.0)
    if inside.returncode != 0 or inside.stdout.strip().lower() != "true":
        base["ok"] = False
        base["error"] = "当前插件目录不是 Git 仓库（可能为压缩包手动解压安装），无法自动拉取更新。"
        return base

    base["is_git_repo"] = True
    br_proc = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], repo, timeout=10.0)
    branch = br_proc.stdout.strip() if br_proc.returncode == 0 else ""
    base["branch"] = branch
    base["detached"] = branch == "HEAD" or not branch

    local_info = _read_commit_info(repo, "HEAD")
    base["local_commit"] = local_info["full"]
    base["local_short"] = local_info["short"]
    base["local_subject"] = local_info["subject"]
    base["local_date"] = local_info["date"]

    # Tracked modifications only (untracked runtime/resources files do not block git pull)
    st_proc = _run_git(["status", "--porcelain", "--untracked-files=no"], repo, timeout=15.0)
    dirty_lines = [line.strip() for line in st_proc.stdout.splitlines() if line.strip()] if st_proc.returncode == 0 else []
    base["dirty"] = len(dirty_lines) > 0
    base["dirty_files"] = dirty_lines[:20]

    rname, rbranch, upstream = _resolve_remote_and_upstream(repo, branch)
    base["remote_name"] = rname
    base["remote_branch"] = rbranch
    base["upstream"] = upstream
    if rname:
        url_proc = _run_git(["remote", "get-url", rname], repo, timeout=10.0)
        if url_proc.returncode == 0:
            base["remote_url"] = _redact_remote_url(url_proc.stdout.strip())

    if check_remote and rname and rbranch:
        try:
            fetch_proc = _run_git(["fetch", "--quiet", rname, rbranch], repo, timeout=45.0)
            if fetch_proc.returncode == 0:
                base["checked_remote"] = True
            else:
                detail = (fetch_proc.stderr or fetch_proc.stdout or "").strip()
                base["fetch_error"] = detail[:300] or f"git fetch 失败 (exit {fetch_proc.returncode})"
        except subprocess.TimeoutExpired:
            base["fetch_error"] = "连接远端仓库超时（45s），请检查网络或代理设置。"
        except Exception as exc:
            base["fetch_error"] = str(exc)

    # Compare HEAD against upstream tracking ref (or FETCH_HEAD fallback)
    compare_ref = upstream
    if compare_ref:
        verify_up = _run_git(["rev-parse", "--verify", "--quiet", compare_ref], repo, timeout=10.0)
        if verify_up.returncode != 0:
            compare_ref = ""
    if not compare_ref and base["checked_remote"]:
        verify_fh = _run_git(["rev-parse", "--verify", "--quiet", "FETCH_HEAD"], repo, timeout=10.0)
        if verify_fh.returncode == 0:
            compare_ref = "FETCH_HEAD"

    if compare_ref:
        rem_info = _read_commit_info(repo, compare_ref)
        base["remote_commit"] = rem_info["full"]
        base["remote_short"] = rem_info["short"]
        base["remote_subject"] = rem_info["subject"]
        base["remote_date"] = rem_info["date"]

        lr = _run_git(["rev-list", "--left-right", "--count", f"HEAD...{compare_ref}"], repo, timeout=15.0)
        if lr.returncode == 0 and lr.stdout.strip():
            parts = lr.stdout.strip().split()
            if len(parts) >= 2:
                try:
                    ahead = int(parts[0])
                    behind = int(parts[1])
                except ValueError:
                    ahead, behind = 0, 0
                base["ahead_count"] = ahead
                base["behind_count"] = behind
                base["has_update"] = behind > 0
                base["can_fast_forward"] = (not base["detached"]) and (not base["dirty"]) and ahead == 0
                if behind > 0:
                    base["pending_commits"] = _list_commits_between(repo, "HEAD", compare_ref, limit=15)

    return base


def sync_plugin_update(*, repo_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Fetch and fast-forward pull latest plugin changes from Git, reporting whether ComfyUI restart is required."""
    repo = Path(repo_dir) if repo_dir is not None else PLUGIN_ROOT
    with _UPDATE_LOCK:
        status = get_plugin_git_status(repo_dir=repo, check_remote=True)
        if not status.get("ok"):
            return {
                "ok": False,
                "code": "GIT_UNAVAILABLE" if not status.get("git_available") else "NOT_GIT_REPO",
                "error": status.get("error") or "无法读取插件 Git 状态。",
                "updated": False,
                "restart_required": False,
                "status": status,
            }
        if status.get("fetch_error"):
            return {
                "ok": False,
                "code": "FETCH_FAILED",
                "error": f"拉取远端信息失败：{status['fetch_error']}",
                "updated": False,
                "restart_required": False,
                "status": status,
            }
        if status.get("detached"):
            return {
                "ok": False,
                "code": "DETACHED_HEAD",
                "error": "当前插件处于游离 HEAD 状态，请先切回 main 等分支后再同步更新。",
                "updated": False,
                "restart_required": False,
                "status": status,
            }
        if not status.get("remote_name") or not status.get("remote_branch"):
            return {
                "ok": False,
                "code": "NO_REMOTE",
                "error": "未配置 Git 远端仓库（remote），无法执行同步。",
                "updated": False,
                "restart_required": False,
                "status": status,
            }
        if status.get("dirty"):
            return {
                "ok": False,
                "code": "DIRTY_WORKTREE",
                "error": "检测到插件目录存在未提交的本地修改，为防覆盖已中止更新。请先提交或清理本地修改后再试。",
                "dirty_files": status.get("dirty_files") or [],
                "updated": False,
                "restart_required": False,
                "status": status,
            }
        if int(status.get("behind_count") or 0) == 0:
            return {
                "ok": True,
                "updated": False,
                "restart_required": False,
                "before_commit": status.get("local_short", ""),
                "after_commit": status.get("local_short", ""),
                "updated_commits": [],
                "message": "当前插件已是最新版本，无需更新。",
                "status": status,
            }
        if int(status.get("ahead_count") or 0) > 0:
            return {
                "ok": False,
                "code": "BRANCH_DIVERGED",
                "error": f"本地分支领先远端 {status['ahead_count']} 个提交且已分叉，无法安全快进更新，请手动合并。",
                "updated": False,
                "restart_required": False,
                "status": status,
            }

        before_full = str(status.get("local_commit") or "")
        before_short = str(status.get("local_short") or "")
        rname = str(status["remote_name"])
        rbranch = str(status["remote_branch"])

        try:
            pull_proc = _run_git(["pull", "--ff-only", rname, rbranch], repo, timeout=90.0)
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "code": "PULL_TIMEOUT",
                "error": "git pull 超时（90s），请检查网络后重试。",
                "updated": False,
                "restart_required": False,
                "status": get_plugin_git_status(repo_dir=repo, check_remote=False),
            }
        if pull_proc.returncode != 0:
            detail = (pull_proc.stderr or pull_proc.stdout or "").strip()
            return {
                "ok": False,
                "code": "PULL_FAILED",
                "error": f"git pull --ff-only 失败：{detail[:400]}",
                "updated": False,
                "restart_required": False,
                "status": get_plugin_git_status(repo_dir=repo, check_remote=False),
            }

        submodule_warning = ""
        try:
            _run_git(["submodule", "sync", "--recursive"], repo, timeout=30.0)
            sub_proc = _run_git(["submodule", "update", "--init", "--recursive"], repo, timeout=120.0)
            if sub_proc.returncode != 0:
                detail = (sub_proc.stderr or sub_proc.stdout or "").strip()
                submodule_warning = f"词表子模块同步出现提示：{detail[:240]}"
        except Exception as exc:
            submodule_warning = f"词表子模块同步跳过：{exc}"

        after_status = get_plugin_git_status(repo_dir=repo, check_remote=False)
        after_full = str(after_status.get("local_commit") or "")
        after_short = str(after_status.get("local_short") or "")
        updated = bool(after_full and after_full != before_full)
        updated_commits = (
            _list_commits_between(repo, before_full, after_full, limit=20)
            if updated and before_full
            else []
        )

        msg = (
            f"插件已成功更新至 {after_short}（新增 {len(updated_commits)} 个提交），请重启 ComfyUI 并强刷浏览器（Ctrl+F5）以启动新版本插件。"
            if updated
            else "当前插件已是最新版本，无需更新。"
        )
        return {
            "ok": True,
            "updated": updated,
            "restart_required": updated,
            "before_commit": before_short,
            "after_commit": after_short,
            "updated_commits": updated_commits,
            "submodule_warning": submodule_warning,
            "message": msg,
            "status": after_status,
        }
