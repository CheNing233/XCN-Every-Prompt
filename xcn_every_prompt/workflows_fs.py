"""ComfyUI persisted workflow filesystem discovery and strict verification.

Invariant:
    Every persistent XCN Project MUST be strongly bound to an existing
    ComfyUI persisted workflow file (`isPersisted === true`) under ComfyUI's
    `user/<user>/workflows/` directory.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def normalize_workflow_key(raw: str) -> str:
    """Normalize a ComfyUI workflow path/key to a safe relative POSIX path ending in `.json`.

    Examples:
        "workflows/anima-t2.json" -> "anima-t2.json"
        "sub\\\\foo.json"         -> "sub/foo.json"
        "anima-t2"                -> "anima-t2.json"
    Returns "" if invalid or contains path traversal.
    """
    text = str(raw or "").strip().replace("\\", "/")
    if not text:
        return ""
    while text.startswith("/"):
        text = text[1:]
    if text.lower().startswith("workflows/"):
        text = text[len("workflows/"):]
    while text.startswith("/"):
        text = text[1:]
    if not text:
        return ""
    parts = [p for p in text.split("/") if p and p != "."]
    if not parts or any(p == ".." or ":" in p or "\x00" in p for p in parts):
        return ""
    norm = "/".join(parts)
    if not norm.lower().endswith(".json"):
        norm = f"{norm}.json"
    return norm


def workflow_display_name(workflow_key: str) -> str:
    """Derive human-readable project name from normalized workflow key."""
    norm = normalize_workflow_key(workflow_key)
    if not norm:
        return ""
    name = norm.rsplit("/", 1)[-1]
    if name.lower().endswith(".json"):
        name = name[:-5]
    return name or norm


def resolve_comfy_workflows_dir(
    *,
    request: Any = None,
    override_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Resolve ComfyUI's real persisted `workflows/` directory for the active user."""
    if override_dir is not None:
        return Path(override_dir).resolve()

    env_override = str(os.environ.get("XCN_COMFY_WORKFLOWS_DIR") or "").strip()
    if env_override:
        return Path(env_override).resolve()

    # 1) Try ComfyUI PromptServer user_manager (multi-user aware when request is provided)
    if request is not None:
        try:
            from server import PromptServer  # type: ignore

            srv = getattr(PromptServer, "instance", None)
            um = getattr(srv, "user_manager", None) if srv is not None else None
            get_fp = getattr(um, "get_request_user_filepath", None)
            if callable(get_fp):
                wf_path = get_fp(request, "workflows", create_dir=False)
                if wf_path:
                    return Path(wf_path).resolve()
        except Exception:
            pass

    # 2) Try ComfyUI folder_paths public user directory
    try:
        import folder_paths  # type: ignore

        get_pub = getattr(folder_paths, "get_public_user_directory", None)
        if callable(get_pub):
            pub = get_pub("default")
            if pub:
                return (Path(pub) / "workflows").resolve()
        get_udir = getattr(folder_paths, "get_user_directory", None)
        if callable(get_udir):
            udir = get_udir()
            if udir:
                return (Path(udir) / "default" / "workflows").resolve()
    except Exception:
        pass

    return None


def resolve_workflow_file(
    workflow_key: str,
    *,
    request: Any = None,
    workflows_dir: Optional[Path] = None,
) -> Tuple[bool, str, Optional[Path]]:
    """Verify whether `workflow_key` points to an actual persisted `.json` file on disk.

    Returns:
        (exists, normalized_key, resolved_path)
    """
    norm = normalize_workflow_key(workflow_key)
    if not norm:
        return False, "", None

    wf_root = resolve_comfy_workflows_dir(request=request, override_dir=workflows_dir)
    if wf_root is None or not wf_root.exists() or not wf_root.is_dir():
        return False, norm, None

    try:
        candidate = (wf_root / norm).resolve()
        if not candidate.is_relative_to(wf_root.resolve()):
            return False, norm, None
        if candidate.is_file():
            return True, norm, candidate
    except OSError:
        return False, norm, None
    return False, norm, None


def list_persisted_workflows(
    *,
    request: Any = None,
    workflows_dir: Optional[Path] = None,
) -> Tuple[Optional[Path], List[Dict[str, Any]]]:
    """Scan ComfyUI's persisted `workflows/` directory for all `.json` workflow files."""
    wf_root = resolve_comfy_workflows_dir(request=request, override_dir=workflows_dir)
    if wf_root is None:
        return None, []
    if not wf_root.exists() or not wf_root.is_dir():
        return wf_root, []

    items: List[Dict[str, Any]] = []
    root_resolved = wf_root.resolve()
    try:
        for path in sorted(root_resolved.rglob("*.json")):
            if not path.is_file():
                continue
            try:
                rel = path.resolve().relative_to(root_resolved).as_posix()
                norm = normalize_workflow_key(rel)
                if not norm:
                    continue
                stat = path.stat()
                items.append(
                    {
                        "workflow_key": norm,
                        "name": workflow_display_name(norm),
                        "size": int(stat.st_size),
                        "modified_at": float(stat.st_mtime),
                        "exists": True,
                    }
                )
            except OSError:
                continue
    except OSError:
        return wf_root, []

    items.sort(key=lambda x: (-float(x.get("modified_at") or 0.0), str(x.get("workflow_key") or "").lower()))
    return wf_root, items
