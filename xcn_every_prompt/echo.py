"""Workflow media echo helpers (ECHO passive role) for XCN Every Prompt.

Keeps ComfyUI coupling minimal: `folder_paths` is imported lazily and optional,
so Echo works identically inside ComfyUI, the Dev HMR sandbox, REST calls, and tests.
"""

from __future__ import annotations

import logging
import mimetypes
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .database import PromptDatabase, get_database
from .engines.wd14_engine import normalize_to_pil
from .pipeline import AttachmentStore, PromptPipeline, get_pipeline, parse_composer_state
from .resource_files import safe_resource_slug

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
    explicit_session_id: str = "auto",
    *,
    prompt_graph: Any = None,
    extra_pnginfo: Any = None,
    db: Optional[PromptDatabase] = None,
) -> str:
    """Resolve target session ID for an Echo role message with zero-config graph detection."""
    database = db if db is not None else get_database()

    raw_explicit = str(explicit_session_id or "").strip()
    if raw_explicit and raw_explicit.lower() != "auto":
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
        if found_sids:
            resolved = database.resolve_session_id(found_sids[0])
            return resolved or found_sids[0]

    # 3) Fallback to most recently focused session if available, else "default"
    try:
        sessions = database.list_sessions()
        focused = [s for s in sessions if float(s.get("focused_at") or 0) > 0]
        if focused:
            focused.sort(key=lambda s: float(s.get("focused_at") or 0), reverse=True)
            return str(focused[0]["id"])
    except Exception:
        pass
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


def _save_pil_to_comfy_output(
    pil_img: Any,
    *,
    prefix: str,
    index: int,
    output_dir: Optional[Path] = None,
    comfy_type: str = "output",
) -> Optional[Dict[str, str]]:
    """Save a PNG copy to ComfyUI output/temp directory so native /history and previews see it."""
    target_dir = output_dir
    if target_dir is None:
        comfy_dirs = _get_comfy_dirs()
        target_dir = comfy_dirs.get(comfy_type)
    if target_dir is None:
        return None
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        safe_prefix = safe_resource_slug(prefix, fallback="XCN_Echo")
        fname = f"{safe_prefix}_{int(time.time())}_{uuid.uuid4().hex[:6]}_{index:02d}.png"
        dest = target_dir / fname
        pil_img.save(dest, format="PNG")
        return {"filename": fname, "subfolder": "", "type": comfy_type}
    except Exception as exc:
        logger.debug("Failed saving echo image copy to ComfyUI %s dir: %s", comfy_type, exc)
        return None


def _extract_video_candidates(video_obj: Any, *, prefix: str, store: AttachmentStore, comfy_output_dir: Optional[Path]) -> List[Dict[str, Any]]:
    """Normalize ComfyUI VIDEO / VHS_FILENAMES / path / file-ref dict into Echo media attachment dicts."""
    if video_obj is None:
        return []

    comfy_dirs = _get_comfy_dirs()
    if comfy_output_dir is not None:
        comfy_dirs.setdefault("output", comfy_output_dir.resolve())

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
            ctype, subfolder, fname = matched
            if not is_vid:
                # Copy image into AttachmentStore too so VLM / Image Output port works seamlessly
                att = store.save_bytes(p.read_bytes(), fname)
                att.update({
                    "media_type": "image",
                    "mime": _guess_mime(fname, "image/png"),
                    "comfy_type": ctype,
                    "subfolder": subfolder,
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
                "subfolder": subfolder,
                "url": _build_comfy_view_url(fname, comfy_type=ctype, subfolder=subfolder),
                "size_kb": size_kb,
                "source": "echo",
            }

        # Outside ComfyUI dirs: copy into AttachmentStore (for images or portable video playback)
        if not is_vid:
            att = store.save_bytes(p.read_bytes(), p.name)
            att.update({"media_type": "image", "mime": _guess_mime(p.name, "image/png"), "source": "echo"})
            return att

        safe_prefix = safe_resource_slug(prefix, fallback="echo_vid")
        dest_name = f"{safe_prefix}_{uuid.uuid4().hex[:10]}{ext}"
        if comfy_output_dir is not None:
            try:
                comfy_output_dir.mkdir(parents=True, exist_ok=True)
                dest = comfy_output_dir / dest_name
                shutil.copy2(p, dest)
                return {
                    "filename": dest_name,
                    "name": p.name,
                    "media_type": "video",
                    "mime": _guess_mime(dest_name, "video/mp4"),
                    "comfy_type": "output",
                    "subfolder": "",
                    "url": _build_comfy_view_url(dest_name, comfy_type="output"),
                    "size_kb": size_kb,
                    "source": "echo",
                }
            except OSError:
                pass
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
        # Prefer actual video/animated files if VHS emitted both preview PNG and MP4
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
        safe_prefix = safe_resource_slug(prefix, fallback="XCN_Echo")
        fname = f"{safe_prefix}_{int(time.time())}_{uuid.uuid4().hex[:6]}.mp4"
        target_dir = comfy_output_dir or comfy_dirs.get("output") or store.base_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        dest = target_dir / fname
        try:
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
            out.extend(_extract_video_candidates(item, prefix=prefix, store=store, comfy_output_dir=comfy_output_dir))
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
    filename_prefix: str = "XCN_Echo",
    save_to_output: bool = True,
    node_id: str = "",
    prompt_id: str = "",
    pipeline: Optional[PromptPipeline] = None,
    comfy_output_dir: Optional[Path] = None,
    emit_event: bool = True,
) -> Dict[str, Any]:
    """Persist echoed images/videos into a session as a passive ECHO Role message and broadcast live update."""
    pipe = pipeline if pipeline is not None else get_pipeline()
    db = pipe.db
    store = pipe.attachments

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
                prefix=filename_prefix,
                store=store,
                comfy_output_dir=comfy_output_dir,
            )
            collected_atts.extend(extracted)

    # 2) IMAGE tensors / PIL images
    pil_list = _iter_pil_images(images)
    for idx, pil_img in enumerate(pil_list, start=1):
        att = store.save_pil(pil_img, original_name=f"{filename_prefix}_{idx:02d}.png")
        att["media_type"] = "image"
        att["mime"] = "image/png"
        att["source"] = "echo"
        if save_to_output:
            saved_ref = _save_pil_to_comfy_output(
                pil_img,
                prefix=filename_prefix,
                index=idx,
                output_dir=comfy_output_dir,
                comfy_type="output",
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
            for idx, pil_img in enumerate(_iter_pil_images(video), start=1):
                att = store.save_pil(pil_img, original_name=f"{filename_prefix}_frame_{idx:02d}.png")
                att["media_type"] = "image"
                att["mime"] = "image/png"
                att["source"] = "echo"
                collected_atts.append(att)
        else:
            vid_atts = _extract_video_candidates(
                video,
                prefix=filename_prefix,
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

    resolved_sid = db.resolve_session_id(session_id) or str(session_id or "default").strip() or "default"
    db.ensure_session(resolved_sid)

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
        "message": msg,
        "actor": actor,
        "attachments": collected_atts,
        "ui_images": ui_images,
        "ui_videos": ui_videos,
    }
