"""PNG metadata embedding (XCN_Every_Prompt attribution + ComfyUI generation metadata) and native clipboard copy."""

from __future__ import annotations

import ctypes
import io
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from . import __version__
from .paths import PLUGIN_ROOT

logger = logging.getLogger("xcn_every_prompt.image_meta")

PLUGIN_NAME = "XCN Every Prompt"
PLUGIN_ID = "xcn-every-prompt"
PLUGIN_GITHUB_URL = "https://github.com/CheNing233/XCN-Every-Prompt"
PLUGIN_META_KEY = "XCN_Every_Prompt"

_GENERATION_META_KEYS = {"prompt", "workflow", "parameters", "Comment", "Description", "Software"}
_NON_TEXT_PIL_KEYS = {
    "icc_profile",
    "dpi",
    "gamma",
    "transparency",
    "chromaticity",
    "srgb",
    "exif",
    "aspect",
    "jfif",
    "jfif_version",
    "jfif_unit",
    "jfif_density",
    "progressive",
    "compression",
    "photoshop",
    "adobe",
    "adobe_transform",
}

_CACHED_GIT_COMMIT: Optional[str] = None


def get_plugin_git_commit_short() -> str:
    """Read and cache the current plugin Git short commit SHA (best-effort, non-blocking)."""
    global _CACHED_GIT_COMMIT
    if _CACHED_GIT_COMMIT is not None:
        return _CACHED_GIT_COMMIT
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(PLUGIN_ROOT),
            text=True,
            capture_output=True,
            timeout=3.0,
            check=False,
        )
        sha = proc.stdout.strip() if proc.returncode == 0 else ""
        _CACHED_GIT_COMMIT = sha
    except Exception:
        _CACHED_GIT_COMMIT = ""
    return _CACHED_GIT_COMMIT


def build_plugin_metadata_dict() -> Dict[str, str]:
    """Return the canonical public attribution metadata embedded in every PNG produced or copied by this plugin."""
    payload: Dict[str, str] = {
        "plugin": PLUGIN_NAME,
        "id": PLUGIN_ID,
        "version": str(__version__ or "0.1.0"),
        "github": PLUGIN_GITHUB_URL,
        "download": PLUGIN_GITHUB_URL,
    }
    commit = get_plugin_git_commit_short()
    if commit:
        payload["commit"] = commit
    return payload


def _add_png_text_safe(pnginfo: PngInfo, key: str, value: str) -> None:
    clean_key = str(key or "").strip()[:79]
    if not clean_key:
        return
    text_val = str(value)
    try:
        text_val.encode("latin-1")
        pnginfo.add_text(clean_key, text_val)
    except UnicodeEncodeError:
        pnginfo.add_itxt(clean_key, text_val)


def build_pnginfo(
    *,
    include_generation_metadata: bool = False,
    prompt_graph: Any = None,
    extra_pnginfo: Any = None,
    source_info: Optional[Dict[str, Any]] = None,
) -> PngInfo:
    """Build a Pillow PngInfo object that ALWAYS embeds `XCN_Every_Prompt` plugin metadata.

    When `include_generation_metadata=True`, also preserves ComfyUI `prompt`, `extra_pnginfo`,
    and text metadata chunks from `source_info`. When `False`, strips all generation/extra
    metadata and writes ONLY `XCN_Every_Prompt`.
    """
    pnginfo = PngInfo()
    if include_generation_metadata:
        if isinstance(source_info, dict):
            for raw_k, raw_v in source_info.items():
                k = str(raw_k or "").strip()
                if not k or k == PLUGIN_META_KEY or k.lower() in _NON_TEXT_PIL_KEYS:
                    continue
                if isinstance(raw_v, str):
                    _add_png_text_safe(pnginfo, k, raw_v)
                elif isinstance(raw_v, (dict, list)):
                    _add_png_text_safe(pnginfo, k, json.dumps(raw_v, ensure_ascii=True))
        if prompt_graph is not None:
            _add_png_text_safe(pnginfo, "prompt", json.dumps(prompt_graph, ensure_ascii=True))
        if isinstance(extra_pnginfo, dict):
            for k, v in extra_pnginfo.items():
                key_s = str(k or "").strip()
                if not key_s or key_s == PLUGIN_META_KEY:
                    continue
                if isinstance(v, str):
                    _add_png_text_safe(pnginfo, key_s, v)
                else:
                    _add_png_text_safe(pnginfo, key_s, json.dumps(v, ensure_ascii=True))

    _add_png_text_safe(
        pnginfo,
        PLUGIN_META_KEY,
        json.dumps(build_plugin_metadata_dict(), ensure_ascii=True),
    )
    return pnginfo


def image_has_generation_metadata(info: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(info, dict):
        return False
    for key in _GENERATION_META_KEYS:
        val = info.get(key)
        if isinstance(val, str) and val.strip():
            return True
    return False


def encode_image_for_copy(
    source_path: Path,
    *,
    include_generation_metadata: bool = False,
    fallback_metadata_path: Optional[Path] = None,
) -> Tuple[bytes, Dict[str, Any]]:
    """Encode an image file to PNG bytes for clipboard copy/export with guaranteed `XCN_Every_Prompt` metadata."""
    with Image.open(source_path) as img:
        img.load()
        src_info: Dict[str, Any] = dict(img.info or {})
        has_gen = image_has_generation_metadata(src_info)

        # If copying with generation metadata and the primary attachment file has none, check linked ComfyUI output file
        if include_generation_metadata and not has_gen and fallback_metadata_path is not None:
            try:
                if fallback_metadata_path.is_file():
                    with Image.open(fallback_metadata_path) as fb_img:
                        fb_info = dict(fb_img.info or {})
                        if image_has_generation_metadata(fb_info):
                            src_info = fb_info
                            has_gen = True
            except Exception:
                pass

        has_alpha = img.mode in ("RGBA", "LA", "PA") or (
            img.mode == "P" and "transparency" in (img.info or {})
        )
        out_img = img.convert("RGBA" if has_alpha else "RGB")
        width, height = out_img.size

    pnginfo = build_pnginfo(
        include_generation_metadata=bool(include_generation_metadata),
        source_info=src_info if include_generation_metadata else None,
    )
    buf = io.BytesIO()
    out_img.save(buf, format="PNG", pnginfo=pnginfo, compress_level=4)
    png_bytes = buf.getvalue()

    return png_bytes, {
        "width": width,
        "height": height,
        "include_metadata": bool(include_generation_metadata),
        "has_generation_metadata": bool(has_gen),
        "plugin_metadata": build_plugin_metadata_dict(),
    }


def _png_bytes_to_dib(png_bytes: bytes) -> bytes:
    """Convert PNG bytes into a Windows CF_DIB payload (BITMAPINFOHEADER + pixel bytes, no 14-byte BMP file header)."""
    with Image.open(io.BytesIO(png_bytes)) as img:
        rgb = img.convert("RGB")
        bmp_buf = io.BytesIO()
        rgb.save(bmp_buf, format="BMP")
        raw_bmp = bmp_buf.getvalue()
        return raw_bmp[14:] if len(raw_bmp) > 14 else b""


def copy_png_bytes_to_windows_clipboard(png_bytes: bytes) -> Tuple[bool, str]:
    """Write raw PNG bytes (under Windows 'PNG' clipboard format) + CF_DIB fallback directly to OS clipboard.

    Using the registered Windows 'PNG' clipboard format preserves ALL PNG tEXt/iTXt chunks verbatim
    (unlike Chromium's `navigator.clipboard.write`, which decodes & re-encodes PNGs and strips metadata).
    """
    if sys.platform != "win32":
        return False, "not_win32"
    if not png_bytes:
        return False, "empty_png"

    dib_bytes = _png_bytes_to_dib(png_bytes)

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    GMEM_MOVEABLE = 0x0002
    CF_DIB = 8

    user32.RegisterClipboardFormatW.argtypes = [ctypes.c_wchar_p]
    user32.RegisterClipboardFormatW.restype = ctypes.c_uint
    user32.OpenClipboard.argtypes = [ctypes.c_void_p]
    user32.OpenClipboard.restype = ctypes.c_int
    user32.CloseClipboard.argtypes = []
    user32.CloseClipboard.restype = ctypes.c_int
    user32.EmptyClipboard.argtypes = []
    user32.EmptyClipboard.restype = ctypes.c_int
    user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
    user32.SetClipboardData.restype = ctypes.c_void_p

    kernel32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalUnlock.restype = ctypes.c_int
    kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
    kernel32.GlobalFree.restype = ctypes.c_void_p

    cf_png = int(user32.RegisterClipboardFormatW("PNG") or 0)
    if not cf_png:
        return False, "register_png_format_failed"

    def _alloc_global(data: bytes) -> Optional[int]:
        h_mem = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
        if not h_mem:
            return None
        ptr = kernel32.GlobalLock(h_mem)
        if not ptr:
            kernel32.GlobalFree(h_mem)
            return None
        try:
            ctypes.memmove(ptr, data, len(data))
        finally:
            kernel32.GlobalUnlock(h_mem)
        return int(h_mem)

    opened = False
    for _ in range(6):
        if user32.OpenClipboard(None):
            opened = True
            break
        time.sleep(0.03)
    if not opened:
        return False, "open_clipboard_failed"

    try:
        if not user32.EmptyClipboard():
            return False, "empty_clipboard_failed"

        h_png = _alloc_global(png_bytes)
        if not h_png:
            return False, "alloc_png_failed"
        if not user32.SetClipboardData(cf_png, ctypes.c_void_p(h_png)):
            kernel32.GlobalFree(ctypes.c_void_p(h_png))
            return False, "set_png_clipboard_failed"

        if dib_bytes:
            h_dib = _alloc_global(dib_bytes)
            if h_dib:
                if not user32.SetClipboardData(CF_DIB, ctypes.c_void_p(h_dib)):
                    kernel32.GlobalFree(ctypes.c_void_p(h_dib))
        return True, "ok"
    finally:
        user32.CloseClipboard()


def read_png_bytes_from_windows_clipboard() -> Optional[bytes]:
    """Read raw PNG bytes back from the Windows 'PNG' clipboard format (used for verification & tests)."""
    if sys.platform != "win32":
        return None
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    user32.RegisterClipboardFormatW.argtypes = [ctypes.c_wchar_p]
    user32.RegisterClipboardFormatW.restype = ctypes.c_uint
    user32.OpenClipboard.argtypes = [ctypes.c_void_p]
    user32.OpenClipboard.restype = ctypes.c_int
    user32.CloseClipboard.argtypes = []
    user32.CloseClipboard.restype = ctypes.c_int
    user32.GetClipboardData.argtypes = [ctypes.c_uint]
    user32.GetClipboardData.restype = ctypes.c_void_p

    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalUnlock.restype = ctypes.c_int
    kernel32.GlobalSize.argtypes = [ctypes.c_void_p]
    kernel32.GlobalSize.restype = ctypes.c_size_t

    cf_png = int(user32.RegisterClipboardFormatW("PNG") or 0)
    if not cf_png:
        return None
    if not user32.OpenClipboard(None):
        return None
    try:
        h_mem = user32.GetClipboardData(cf_png)
        if not h_mem:
            return None
        size = int(kernel32.GlobalSize(ctypes.c_void_p(h_mem)) or 0)
        if size <= 0:
            return None
        ptr = kernel32.GlobalLock(ctypes.c_void_p(h_mem))
        if not ptr:
            return None
        try:
            return ctypes.string_at(ptr, size)
        finally:
            kernel32.GlobalUnlock(ctypes.c_void_p(h_mem))
    finally:
        user32.CloseClipboard()
