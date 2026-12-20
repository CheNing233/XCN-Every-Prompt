"""Workflow media echo helpers (ECHO passive role) for XCN Every Prompt.

Keeps ComfyUI coupling minimal: `folder_paths` is imported lazily and optional,
so Echo works identically inside ComfyUI, the Dev HMR sandbox, REST calls, and tests.
"""

from __future__ import annotations

import logging
import mimetypes
import re
import shutil
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .database import PromptDatabase, get_database, is_temp_session_id
from .engines.wd14_engine import normalize_to_pil
from .image_meta import build_pnginfo
from .pipeline import AttachmentStore, PromptPipeline, get_pipeline, parse_composer_state
from .resource_files import safe_resource_slug
from .run_lifecycle import get_run_lifecycle_manager

logger = logging.getLogger("xcn_every_prompt.echo")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
VIDEO_EXTS = {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"}
ANIMATED_MEDIA_EXTS = VIDEO_EXTS | {".gif"}


def is_echo_actor(actor: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(actor, dict):
        return False
    return (
        str(actor.get("origin") or "").strip().lower() == "echo"
        or str(actor.get("protocol") or "").strip().upper() == "ECHO"
    )


def is_passive_actor(actor: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(actor, dict):
        return False
    origin = str(actor.get("origin") or "").strip().lower()
    proto = str(actor.get("protocol") or "").strip().upper()
    return origin in ("mcp", "echo") or proto in ("MCP", "ECHO")


def is_video_attachment(att: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(att, dict):
        return False
    if str(att.get("media_type") or "").strip().lower() == "video":
        return True
    mime = str(att.get("mime") or "").strip().lower()
    if mime.startswith("video/"):
        return True
    fname = str(att.get("filename") or att.get("name") or "")
    return Path(fname).suffix.lower() in VIDEO_EXTS


def _guess_mime(path_or_name: str, default: str = "application/octet-stream") -> str:
    ext = Path(str(path_or_name or "")).suffix.lower()
    if ext == ".mp4":
        return "video/mp4"
    if ext == ".webm":
        return "video/webm"
    if ext == ".mov":
        return "video/quicktime"
    if ext == ".mkv":
        return "video/x-matroska"
    if ext == ".gif":
        return "image/gif"
    if ext == ".webp":
        return "image/webp"
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    guessed, _ = mimetypes.guess_type(str(path_or_name or ""))
    return guessed or default


def _get_comfy_dirs() -> Dict[str, Path]:
    """Lazily resolve ComfyUI output/temp/input directories when running inside ComfyUI."""
    out: Dict[str, Path] = {}
    try:
        import folder_paths  # type: ignore

        for key, fn_name in (
            ("output", "get_output_directory"),
            ("temp", "get_temp_directory"),
            ("input", "get_input_directory"),
        ):
            fn = getattr(folder_paths, fn_name, None)
            if callable(fn):
                raw = fn()
                if raw:
                    out[key] = Path(raw).resolve()
    except Exception:
        pass
    return out


def _match_comfy_dir(file_path: Path, comfy_dirs: Dict[str, Path]) -> Optional[Tuple[str, str, str]]:
    """If `file_path` lies inside ComfyUI's output/temp/input dir, return `(comfy_type, subfolder, filename)`."""
    try:
        resolved = file_path.resolve()
    except OSError:
        return None
    for comfy_type in ("output", "temp", "input"):
        base = comfy_dirs.get(comfy_type)
        if base is None:
            continue
        try:
            rel = resolved.relative_to(base)
        except ValueError:
            continue
        subfolder = rel.parent.as_posix()
        if subfolder == ".":
            subfolder = ""
        return comfy_type, subfolder, rel.name
    return None


def _build_comfy_view_url(filename: str, *, comfy_type: str = "output", subfolder: str = "") -> str:
    from urllib.parse import quote

    q = f"filename={quote(filename)}&type={quote(comfy_type)}"
    if subfolder:
        q += f"&subfolder={quote(subfolder)}"
    return f"/view?{q}"


def resolve_echo_session_id(
    explicit_session_id: Optional[str] = "",
    *,
    prompt_graph: Any = None,
    extra_pnginfo: Any = None,
    db: Optional[PromptDatabase] = None,
) -> str:
    """Resolve target session ID for an Echo role message; empty string triggers automatic graph matching."""
    database = db if db is not None else get_database()

    raw_explicit = str(explicit_session_id or "").strip()
    if isinstance(extra_pnginfo, dict) and extra_pnginfo.get("xcn_project_id"):
        # A Studio run binds the whole graph, including stale literal Echo inputs.
        sid = str(extra_pnginfo.get("xcn_session_id") or "").strip()
        if sid and (database.get_session(sid) or {}).get("project_id") == extra_pnginfo["xcn_project_id"]:
            return sid
        raise ValueError("回流会话与本次工作流不匹配。")
    if raw_explicit:
        resolved = database.resolve_session_id(raw_explicit)
        return resolved or raw_explicit

    # 1) Explicit session binding injected via extra_pnginfo (e.g., standalone WebUI run)
    if isinstance(extra_pnginfo, dict):
        for key in ("xcn_session_id", "session_id"):
            val = str(extra_pnginfo.get(key) or "").strip()
            if val:
                resolved = database.resolve_session_id(val)
                return resolved or val

    # 2) Scan PROMPT graph for XCN_EveryPrompt node(s) and borrow their session_id
    if isinstance(prompt_graph, dict):
        found_sids: List[str] = []
        for _nid, spec in prompt_graph.items():
            if not isinstance(spec, dict) or spec.get("class_type") != "XCN_EveryPrompt":
                continue
            inputs = spec.get("inputs") or {}
            cstate = parse_composer_state(inputs.get("composer_state"))
            sid = str(cstate.get("session_id") or "").strip()
            if sid and sid not in found_sids:
                found_sids.append(sid)
        if len(found_sids) > 1:
            raise ValueError("存在多个会话，请将对应 XCN 节点的 session_id 输出连接到 Echo。")
        if found_sids:
            resolved = database.resolve_session_id(found_sids[0])
            return resolved or found_sids[0]

    # Never inherit focus from an unrelated workflow.
    if prompt_graph:
        raise ValueError("无法确定回流会话，请在本工作流中连接 XCN 的 session_id 输出。")
    return "default"


def _iter_pil_images(images: Any) -> List[Any]:
    """Convert a ComfyUI IMAGE tensor `(B,H,W,C)` / `(H,W,C)`, numpy array, PIL Image, or sequence to PIL list."""
    if images is None:
        return []
    # Single PIL Image
    if hasattr(images, "save") and hasattr(images, "convert"):
        return [images.convert("RGB")]
    # Torch tensor / numpy array
    if hasattr(images, "ndim"):
        ndim = int(images.ndim)
        if ndim == 4:
            batch = int(images.shape[0])
            return [normalize_to_pil(images[i]) for i in range(batch)]
        if ndim == 3:
            return [normalize_to_pil(images)]
    # Sequence of images/tensors
    if isinstance(images, (list, tuple)):
        out: List[Any] = []
        for item in images:
            out.extend(_iter_pil_images(item))
        return out
    return [normalize_to_pil(images)]


_FORBIDDEN_NAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_DATE_TOKEN_RE = re.compile(r"%(date|time)(?::([^%]+))?%", re.IGNORECASE)
_DRIVE_SEG_RE = re.compile(r"^[a-zA-Z]:")


def _expand_name_tokens(raw: str) -> str:
    """Expand lightweight `%date:yyyy-MM-dd%` / `%time:HH-mm-ss%` tokens in output path/filename."""
    text = str(raw or "")
    if "%" not in text:
        return text
    now = datetime.now()

    def _repl(match: re.Match[str]) -> str:
        kind = (match.group(1) or "").lower()
        fmt = match.group(2)
        if not fmt:
            return now.strftime("%Y-%m-%d" if kind == "date" else "%H-%M-%S")
        py_fmt = (
            fmt.replace("yyyy", "%Y")
            .replace("YYYY", "%Y")
            .replace("yy", "%y")
            .replace("MM", "%m")
            .replace("dd", "%d")
            .replace("DD", "%d")
            .replace("HH", "%H")
            .replace("hh", "%I")
            .replace("mm", "%M")
            .replace("ss", "%S")
        )
        try:
            return now.strftime(py_fmt)
        except Exception:
            return now.strftime("%Y-%m-%d")

    return _DATE_TOKEN_RE.sub(_repl, text)


def _sanitize_segment(raw: str) -> str:
    cleaned = _FORBIDDEN_NAME_CHARS_RE.sub("_", str(raw or "").strip())
    cleaned = cleaned.strip(". ")
    if not cleaned or cleaned in (".", ".."):
        return ""
    return cleaned[:96]


def _split_output_path_and_stem(
    output_path: str = "",
    filename: str = "XCN_Echo",
    fallback_stem: str = "XCN_Echo",
) -> Tuple[str, str]:
    """Return `(safe_posix_subpath, safe_filename_stem)` confined strictly within ComfyUI output dir."""
    raw_dir = _expand_name_tokens(output_path or "").replace("\\", "/").strip()
    raw_file = _expand_name_tokens(filename or "").replace("\\", "/").strip()

    dir_parts: List[str] = []
    for seg in raw_dir.split("/"):
        seg = seg.strip()
        if not seg or seg == "." or seg == ".." or _DRIVE_SEG_RE.match(seg):
            continue
        clean = _sanitize_segment(seg)
        if clean:
            dir_parts.append(clean)

    file_parts = [s.strip() for s in raw_file.split("/") if s.strip()]
    raw_stem = ""
    if file_parts:
        for seg in file_parts[:-1]:
            if seg in (".", "..") or _DRIVE_SEG_RE.match(seg):
                continue
            clean = _sanitize_segment(seg)
            if clean:
                dir_parts.append(clean)
        raw_stem = file_parts[-1]

    if raw_stem:
        lower_ext = Path(raw_stem).suffix.lower()
        if lower_ext in IMAGE_EXTS or lower_ext in VIDEO_EXTS:
            raw_stem = raw_stem[: -len(lower_ext)]
    stem = _sanitize_segment(raw_stem) or _sanitize_segment(fallback_stem) or "XCN_Echo"
    return "/".join(dir_parts), stem


def _next_sequential_output_path(target_dir: Path, stem: str, ext: str = ".png") -> Path:
    """Allocate the next non-colliding sequential file `<stem>_00001_<ext>` inside `target_dir`."""
    ext_norm = ext if ext.startswith(".") else f".{ext}"
    pat = re.compile(rf"^{re.escape(stem)}_(\d+)_?{re.escape(ext_norm)}$", re.IGNORECASE)
    max_num = 0
    try:
        for entry in target_dir.iterdir():
            if not entry.is_file():
                continue
            m = pat.match(entry.name)
            if m:
                try:
                    num = int(m.group(1))
                    if num > max_num:
                        max_num = num
                except ValueError:
                    pass
    except OSError:
        pass

    counter = max_num + 1
    while True:
        cand = target_dir / f"{stem}_{counter:05d}_{ext_norm}"
        if not cand.exists():
            return cand
        counter += 1


def _save_pil_to_comfy_output(
    pil_img: Any,
    *,
    output_path: str = "",
    filename: str = "XCN_Echo",
    output_dir: Optional[Path] = None,
    comfy_type: str = "output",
    save_metadata_to_output: bool = True,
    prompt_graph: Any = None,
    extra_pnginfo: Any = None,
) -> Optional[Dict[str, str]]:
    """Save a PNG copy under ComfyUI output/<path>/<filename>_00001_.png with optional ComfyUI metadata."""
    target_root = output_dir
    if target_root is None:
        comfy_dirs = _get_comfy_dirs()
        target_root = comfy_dirs.get(comfy_type)
    if target_root is None:
        return None
    try:
        root_resolved = target_root.resolve()
        subpath, stem = _split_output_path_and_stem(output_path, filename, fallback_stem="XCN_Echo")
        dest_dir = (root_resolved / subpath).resolve() if subpath else root_resolved
        dest_dir.relative_to(root_resolved)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = _next_sequential_output_path(dest_dir, stem, ".png")
        pnginfo = build_pnginfo(
            include_generation_metadata=bool(save_metadata_to_output),
            prompt_graph=prompt_graph if save_metadata_to_output else None,
            extra_pnginfo=extra_pnginfo if save_metadata_to_output else None,
        )
        pil_img.save(dest, format="PNG", pnginfo=pnginfo)
        return {"filename": dest.name, "subfolder": subpath, "type": comfy_type}
    except Exception as exc:
        logger.debug("Failed saving echo image copy to ComfyUI %s dir: %s", comfy_type, exc)
        return None


def _extract_video_candidates(
    video_obj: Any,
    *,
    output_path: str = "",
    filename: str = "XCN_Echo",
    store: AttachmentStore,
    comfy_output_dir: Optional[Path],
) -> List[Dict[str, Any]]:
    """Normalize ComfyUI VIDEO / VHS_FILENAMES / path / file-ref dict into Echo media attachment dicts."""
    if video_obj is None:
        return []

    comfy_dirs = _get_comfy_dirs()
    if comfy_output_dir is not None:
        comfy_dirs.setdefault("output", comfy_output_dir.resolve())
    subpath, stem = _split_output_path_and_stem(output_path, filename, fallback_stem="XCN_Echo")

    def _from_path(raw_path: Path) -> Optional[Dict[str, Any]]:
        try:
            p = raw_path.resolve()
        except OSError:
            return None
        if not p.is_file():
            return None
        ext = p.suffix.lower()
        if ext not in VIDEO_EXTS and ext not in IMAGE_EXTS:
            return None
        is_vid = ext in VIDEO_EXTS
        size_kb = round(p.stat().st_size / 1024, 1)

        matched = _match_comfy_dir(p, comfy_dirs)
        if matched is not None:
            ctype, matched_sub, fname = matched
            if not is_vid:
                # Copy image into AttachmentStore too so VLM / Image Output port works seamlessly
                att = store.save_bytes(p.read_bytes(), fname)
                att.update({
                    "media_type": "image",
                    "mime": _guess_mime(fname, "image/png"),
                    "comfy_type": ctype,
                    "subfolder": matched_sub,
                    "comfy_filename": fname,
                    "source": "echo",
                })
                return att
            return {
                "filename": fname,
                "name": fname,
                "media_type": "video",
                "mime": _guess_mime(fname, "video/mp4"),
                "comfy_type": ctype,
                "subfolder": matched_sub,
                "url": _build_comfy_view_url(fname, comfy_type=ctype, subfolder=matched_sub),
                "size_kb": size_kb,
                "source": "echo",
            }

        # Outside ComfyUI dirs: copy into AttachmentStore (for images or portable video playback)
        if not is_vid:
            att = store.save_bytes(p.read_bytes(), p.name)
            att.update({"media_type": "image", "mime": _guess_mime(p.name, "image/png"), "source": "echo"})
            return att

        if comfy_output_dir is not None:
            try:
                root_resolved = comfy_output_dir.resolve()
                dest_dir = (root_resolved / subpath).resolve() if subpath else root_resolved
                dest_dir.relative_to(root_resolved)
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest = _next_sequential_output_path(dest_dir, stem, ext)
                shutil.copy2(p, dest)
                return {
                    "filename": dest.name,
                    "name": p.name,
                    "media_type": "video",
                    "mime": _guess_mime(dest.name, "video/mp4"),
                    "comfy_type": "output",
                    "subfolder": subpath,
                    "url": _build_comfy_view_url(dest.name, comfy_type="output", subfolder=subpath),
                    "size_kb": size_kb,
                    "source": "echo",
                }
            except (OSError, ValueError):
                pass
        safe_prefix = safe_resource_slug(stem, fallback="echo_vid")
        dest_name = f"{safe_prefix}_{uuid.uuid4().hex[:10]}{ext}"
        dest = store.base_dir / dest_name
        shutil.copy2(p, dest)
        return {
            "filename": dest_name,
            "name": p.name,
            "media_type": "video",
            "mime": _guess_mime(dest_name, "video/mp4"),
            "url": f"/xcn_every_prompt/attachments/{dest_name}",
            "size_kb": size_kb,
            "source": "echo",
        }

    # 1) Dict file reference: {"filename": "...", "subfolder": "", "type": "output"}
    if isinstance(video_obj, dict) and video_obj.get("filename"):
        fname = Path(str(video_obj.get("filename") or "").strip()).name
        if not fname:
            return []
        raw_sub = str(video_obj.get("subfolder") or "").strip().replace("\\", "/")
        sub_parts = [p for p in raw_sub.split("/") if p and p != "."]
        if any(p == ".." for p in sub_parts):
            return []
        subfolder = "/".join(sub_parts)
        ctype = str(video_obj.get("type") or "output").strip().lower() or "output"
        if ctype not in ("output", "temp", "input"):
            ctype = "output"
        ext = Path(fname).suffix.lower()
        is_vid = ext in VIDEO_EXTS or str(video_obj.get("media_type") or "").lower() == "video"
        base = comfy_dirs.get(ctype)
        if base is not None:
            cand = ((base / subfolder / fname) if subfolder else (base / fname)).resolve()
            try:
                cand.relative_to(base.resolve())
                if cand.is_file():
                    resolved_att = _from_path(cand)
                    if resolved_att is not None:
                        return [resolved_att]
            except (ValueError, OSError):
                return []
        return [{
            "filename": fname,
            "name": str(video_obj.get("name") or fname)[:120],
            "media_type": "video" if is_vid else "image",
            "mime": str(video_obj.get("mime") or _guess_mime(fname, "video/mp4" if is_vid else "image/png")),
            "comfy_type": ctype,
            "subfolder": subfolder,
            "url": _build_comfy_view_url(fname, comfy_type=ctype, subfolder=subfolder),
            "source": "echo",
        }]

    # 2) VHS_FILENAMES tuple/list: (bool_save_output, [path1, path2, ...])
    if (
        isinstance(video_obj, (tuple, list))
        and len(video_obj) == 2
        and isinstance(video_obj[0], bool)
        and isinstance(video_obj[1], (list, tuple))
    ):
        raw_paths = [Path(str(x)) for x in video_obj[1] if isinstance(x, (str, Path)) and str(x).strip()]
        vid_paths = [p for p in raw_paths if p.suffix.lower() in ANIMATED_MEDIA_EXTS]
        selected = vid_paths if vid_paths else raw_paths
        out: List[Dict[str, Any]] = []
        for p in selected:
            att = _from_path(p)
            if att is not None:
                out.append(att)
        return out

    # 3) Plain path string or Path
    if isinstance(video_obj, (str, Path)):
        raw_s = str(video_obj).strip()
        if raw_s:
            att = _from_path(Path(raw_s))
            return [att] if att is not None else []
        return []

    # 4) ComfyUI native VIDEO / VideoInput / VideoFromFile object
    get_stream_src = getattr(video_obj, "get_stream_source", None)
    if callable(get_stream_src):
        try:
            src = get_stream_src()
            if isinstance(src, (str, Path)):
                att = _from_path(Path(src))
                if att is not None:
                    return [att]
        except Exception:
            pass
    for attr in ("file", "path", "video_path", "filename"):
        val = getattr(video_obj, attr, None)
        if isinstance(val, (str, Path)) and str(val).strip():
            att = _from_path(Path(val))
            if att is not None:
                return [att]
    save_to = getattr(video_obj, "save_to", None)
    if callable(save_to):
        target_root = comfy_output_dir or comfy_dirs.get("output") or store.base_dir
        try:
            root_resolved = target_root.resolve()
            dest_dir = (root_resolved / subpath).resolve() if (subpath and target_root != store.base_dir) else root_resolved
            dest_dir.relative_to(root_resolved)
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = _next_sequential_output_path(dest_dir, stem, ".mp4")
            save_to(str(dest))
            att = _from_path(dest)
            if att is not None:
                return [att]
        except Exception as exc:
            logger.warning("Failed saving ComfyUI VIDEO object via save_to(): %s", exc)

    # 5) Sequence of items (list of paths / dicts / video objects)
    if isinstance(video_obj, (list, tuple)):
        out = []
        for item in video_obj:
            out.extend(
                _extract_video_candidates(
                    item,
                    output_path=output_path,
                    filename=filename,
                    store=store,
                    comfy_output_dir=comfy_output_dir,
                )
            )
        return out

    return []


def record_echo_message(
    *,
    session_id: str,
    role_name: str = "工作流回流",
    images: Any = None,
    video: Any = None,
    attachments: Optional[List[Dict[str, Any]]] = None,
    caption: str = "",
    output_path: str = "",
    filename: Optional[str] = None,
    filename_prefix: Optional[str] = None,
    save_to_output: bool = True,
    save_metadata_to_output: bool = True,
    prompt_graph: Any = None,
    extra_pnginfo: Any = None,
    node_id: str = "",
    prompt_id: str = "",
    target_mode: str = "snapshot",
    pipeline: Optional[PromptPipeline] = None,
    comfy_output_dir: Optional[Path] = None,
    emit_event: bool = True,
) -> Dict[str, Any]:
    """Attach echoed images/videos onto the active run snapshot (`target_mode='snapshot'`)
    or explicitly materialize into a static session message (`target_mode='message'`)."""
    pipe = pipeline if pipeline is not None else get_pipeline()
    db = pipe.db
    store = pipe.attachments

    resolved_sid = db.resolve_session_id(session_id) or str(session_id or "default").strip() or "default"
    if db.get_session(resolved_sid) is None:
        db.ensure_session(resolved_sid)
    is_tmp_sess = is_temp_session_id(resolved_sid)

    eff_filename = str(filename if filename is not None else (filename_prefix or "XCN_Echo")).strip() or "XCN_Echo"
    _, safe_stem = _split_output_path_and_stem(output_path, eff_filename, fallback_stem="XCN_Echo")

    clean_role_name = str(role_name or "").strip() or "工作流回流"
    role_slug = safe_resource_slug(clean_role_name, fallback="echo")
    actor = {
        "id": f"echo:{role_slug}",
        "name": clean_role_name,
        "origin": "echo",
        "protocol": "ECHO",
    }

    collected_atts: List[Dict[str, Any]] = []
    ui_images: List[Dict[str, str]] = []
    ui_videos: List[Dict[str, str]] = []

    # 1) Direct pre-built attachment refs (e.g. from REST API / ComfyUI history 1-click import)
    comfy_dirs = _get_comfy_dirs()
    if comfy_output_dir is not None:
        comfy_dirs.setdefault("output", comfy_output_dir.resolve())
    for raw_att in attachments or []:
        if not isinstance(raw_att, dict):
            continue
        raw_url = str(raw_att.get("url") or "").strip()
        if raw_url.startswith("/xcn_every_prompt/attachments/"):
            fname = Path(str(raw_att.get("filename") or "")).name
            if not fname or store.resolve_safe(fname) is None:
                continue
            att_copy = dict(raw_att)
            att_copy["filename"] = fname
            att_copy["url"] = f"/xcn_every_prompt/attachments/{fname}"
            att_copy.setdefault("source", "echo")
            att_copy["media_type"] = "video" if is_video_attachment(att_copy) else "image"
            collected_atts.append(att_copy)
            continue
        if raw_att.get("filename"):
            extracted = _extract_video_candidates(
                raw_att,
                output_path=output_path,
                filename=eff_filename,
                store=store,
                comfy_output_dir=comfy_output_dir,
            )
            collected_atts.extend(extracted)

    # 2) IMAGE tensors / PIL images
    pil_list = _iter_pil_images(images)
    att_pnginfo = (
        build_pnginfo(
            include_generation_metadata=True,
            prompt_graph=prompt_graph,
            extra_pnginfo=extra_pnginfo,
        )
        if pil_list
        else None
    )
    for idx, pil_img in enumerate(pil_list, start=1):
        att = store.save_pil(
            pil_img,
            original_name=f"{safe_stem}_{idx:02d}.png",
            pnginfo=att_pnginfo,
            temporary=is_tmp_sess,
        )
        att["media_type"] = "image"
        att["mime"] = "image/png"
        att["source"] = "echo"
        if save_to_output:
            saved_ref = _save_pil_to_comfy_output(
                pil_img,
                output_path=output_path,
                filename=eff_filename,
                output_dir=comfy_output_dir,
                comfy_type="output",
                save_metadata_to_output=bool(save_metadata_to_output),
                prompt_graph=prompt_graph,
                extra_pnginfo=extra_pnginfo,
            )
            if saved_ref is not None:
                att["comfy_filename"] = saved_ref["filename"]
                att["comfy_type"] = saved_ref["type"]
                att["subfolder"] = saved_ref["subfolder"]
                ui_images.append(saved_ref)
        collected_atts.append(att)

    # 3) VIDEO / VHS_FILENAMES / file paths
    if video is not None:
        # Handle edge case where a 4D IMAGE tensor is passed into video input
        if hasattr(video, "ndim") and int(video.ndim) in (3, 4):
            vid_pnginfo = build_pnginfo(
                include_generation_metadata=True,
                prompt_graph=prompt_graph,
                extra_pnginfo=extra_pnginfo,
            )
            for idx, pil_img in enumerate(_iter_pil_images(video), start=1):
                att = store.save_pil(
                    pil_img,
                    original_name=f"{safe_stem}_frame_{idx:02d}.png",
                    pnginfo=vid_pnginfo,
                    temporary=is_tmp_sess,
                )
                att["media_type"] = "image"
                att["mime"] = "image/png"
                att["source"] = "echo"
                collected_atts.append(att)
        else:
            vid_atts = _extract_video_candidates(
                video,
                output_path=output_path,
                filename=eff_filename,
                store=store,
                comfy_output_dir=comfy_output_dir if save_to_output else None,
            )
            for att in vid_atts:
                collected_atts.append(att)
                if att.get("comfy_type") and att.get("filename"):
                    ref = {
                        "filename": str(att["filename"]),
                        "subfolder": str(att.get("subfolder") or ""),
                        "type": str(att["comfy_type"]),
                    }
                    if is_video_attachment(att):
                        ui_videos.append(ref)
                    else:
                        ui_images.append(ref)

    img_count = sum(1 for a in collected_atts if not is_video_attachment(a))
    vid_count = sum(1 for a in collected_atts if is_video_attachment(a))
    if img_count > 0 and vid_count > 0:
        media_kind = "mixed"
    elif vid_count > 0:
        media_kind = "video"
    elif img_count > 0:
        media_kind = "image"
    else:
        media_kind = "text"

    eff_mode = str(target_mode or "snapshot").strip().lower()
    if eff_mode == "snapshot":
        lifecycle = get_run_lifecycle_manager()
        eff_prompt_id = str(prompt_id or "").strip() or lifecycle.get_active_prompt_id(prompt_graph, resolved_sid)
        snap = lifecycle.on_echo_received(
            session_id=resolved_sid,
            media_items=collected_atts,
            prompt_id=eff_prompt_id,
            role_name=clean_role_name,
            caption=(caption or "").strip(),
            node_id=str(node_id or ""),
            pipeline=pipe,
        )
        return {
            "session_id": resolved_sid,
            "snapshot": snap,
            "message": None,
            "actor": actor,
            "attachments": collected_atts,
            "ui_images": ui_images,
            "ui_videos": ui_videos,
        }

    meta: Dict[str, Any] = {
        "engine": actor["id"],
        "model_used": clean_role_name,
        "replayable": False,
        "source": "comfy_echo",
        "media_kind": media_kind,
        "image_count": img_count,
        "video_count": vid_count,
    }
    if node_id:
        meta["node_id"] = str(node_id)
    if prompt_id:
        meta["prompt_id"] = str(prompt_id)

    msg = db.add_message(
        session_id=resolved_sid,
        kind="agent",
        actor=actor,
        text=(caption or "").strip(),
        attachments=collected_atts,
        locked=True,
        meta=meta,
    )

    if emit_event:
        try:
            from .routes import emit_realtime_event

            emit_realtime_event(
                "xcn.session_updated",
                {
                    "session_id": resolved_sid,
                    "reason": "echo",
                    "message_id": msg["id"],
                    "actor": actor,
                    "media_kind": media_kind,
                    "media_count": len(collected_atts),
                },
            )
        except Exception as exc:
            logger.debug("emit_realtime_event(echo) skipped: %s", exc)

    return {
        "session_id": resolved_sid,
        "snapshot": None,
        "message": msg,
        "actor": actor,
        "attachments": collected_atts,
        "ui_images": ui_images,
        "ui_videos": ui_videos,
    }
