"""Automatic platform- & GPU-aware installer for official `ggml-org/llama.cpp` `llama-server`.

Provides zero-manual-download provisioning into `resources/bin/llama.cpp/`:
- Detects OS, CPU architecture, NVIDIA driver max CUDA version (`nvidia-smi`), and ComfyUI PyTorch CUDA libs.
- Queries official `ggml-org/llama.cpp` releases and picks the best compatible GPU backend
  (highest CUDA version <= driver CUDA ceiling, or Vulkan/Metal/CPU).
- Extracts ONLY `llama-server(.exe)` and shared runtime libraries (`*.dll` / `*.so*` / `*.dylib`),
  skipping 25+ unrelated CLI binaries and rejecting path traversal entries.
- Verifies `llama-server --version` after extraction; if a CUDA build needs its paired `cudart` runtime
  DLL bundle, automatically fetches and extracts it into the same directory.
- Atomically swaps staging into `resources/bin/llama.cpp/` and persists `manifest.json`.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("xcn_every_prompt.llama_installer")

RELEASES_API_URL = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=12"
_USER_AGENT = "xcn-every-prompt/llama-server-installer"
_MANIFEST_NAME = "manifest.json"
_DOWNLOAD_CHUNK_BYTES = 256 * 1024

_INSTALL_LOCK = threading.Lock()
_STATE_LOCK = threading.Lock()
_INSTALL_STATE: Dict[str, Any] = {
    "installing": False,
    "stage": "idle",
    "percent": 0,
    "downloaded_mb": 0.0,
    "total_mb": 0.0,
    "tag": "",
    "backend": "",
    "asset": "",
    "message": "",
    "error": "",
    "updated_at": 0.0,
}

_CUDA_VER_RE = re.compile(r"CUDA(?:\s+UMD)?\s+Version:\s*(\d+)\.(\d+)", re.IGNORECASE)
_WIN_CUDA_ASSET_RE = re.compile(r"^llama-.+-bin-win-cuda-(\d+)\.(\d+)-(x64|arm64)\.zip$", re.IGNORECASE)
_WIN_CUDART_ASSET_RE = re.compile(r"^cudart-llama(?:-.+)?-bin-win-cuda-(\d+)\.(\d+)-(x64|arm64)\.zip$", re.IGNORECASE)
_LINUX_CUDA_ASSET_RE = re.compile(
    r"^llama-.+-bin-ubuntu-cuda-(\d+)\.(\d+)-(x64|arm64)\.(?:tar\.gz|zip)$", re.IGNORECASE
)
_LINUX_CUDART_ASSET_RE = re.compile(
    r"^cudart-llama(?:-.+)?-bin-ubuntu-cuda-(\d+)\.(\d+)-(x64|arm64)\.(?:tar\.gz|zip)$", re.IGNORECASE
)


def _update_state(**fields: Any) -> Dict[str, Any]:
    with _STATE_LOCK:
        _INSTALL_STATE.update(fields)
        _INSTALL_STATE["updated_at"] = round(time.time(), 2)
        return dict(_INSTALL_STATE)


def get_install_state() -> Dict[str, Any]:
    with _STATE_LOCK:
        return dict(_INSTALL_STATE)


def read_installed_manifest(bin_dir: Path) -> Dict[str, Any]:
    mf = bin_dir / _MANIFEST_NAME
    if not mf.is_file():
        return {}
    try:
        data = json.loads(mf.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def detect_nvidia_driver_cuda() -> Optional[Tuple[int, int]]:
    """Query `nvidia-smi` for the maximum CUDA version supported by the installed GPU driver."""
    exe = shutil.which("nvidia-smi")
    if not exe and os.name == "nt":
        sys_cand = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        if sys_cand.is_file():
            exe = str(sys_cand)
    if not exe:
        return None
    try:
        kwargs: Dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "timeout": 5,
            "check": False,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        res = subprocess.run([exe], **kwargs)
        combined = f"{res.stdout or ''}\n{res.stderr or ''}"
        match = _CUDA_VER_RE.search(combined)
        if match:
            return int(match.group(1)), int(match.group(2))
    except Exception:
        pass
    return None


def detect_torch_cuda_lib() -> Tuple[Optional[Tuple[int, int]], Optional[str]]:
    """Inspect ComfyUI's PyTorch installation for CUDA version and its `torch/lib` directory."""
    try:
        import torch  # type: ignore

        raw_ver = str(getattr(getattr(torch, "version", None), "cuda", "") or "").strip()
        lib_dir = Path(torch.__file__).resolve().parent / "lib"
        if raw_ver and lib_dir.is_dir():
            parts = raw_ver.split(".")
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                return (int(parts[0]), int(parts[1])), str(lib_dir)
    except Exception:
        pass
    return None, None


def detect_runtime_environment() -> Dict[str, Any]:
    if sys.platform.startswith("win"):
        os_name = "windows"
    elif sys.platform == "darwin":
        os_name = "macos"
    else:
        os_name = "linux"

    mach = platform.machine().lower()
    arch = "arm64" if mach in ("arm64", "aarch64") else "x64"
    driver_cuda = detect_nvidia_driver_cuda() if os_name in ("windows", "linux") else None
    torch_cuda, torch_lib_dir = detect_torch_cuda_lib()
    return {
        "os": os_name,
        "arch": arch,
        "driver_cuda": driver_cuda,
        "torch_cuda": torch_cuda,
        "torch_lib_dir": torch_lib_dir,
    }


def _find_matching_asset(assets: Sequence[Dict[str, Any]], pattern: str) -> Optional[Dict[str, Any]]:
    rx = re.compile(pattern, re.IGNORECASE)
    for asset in assets:
        name = str(asset.get("name") or "")
        if rx.match(name) and asset.get("browser_download_url"):
            return asset
    return None


def select_release_assets(
    releases: Sequence[Dict[str, Any]],
    env: Dict[str, Any],
    *,
    backend: str = "auto",
) -> Dict[str, Any]:
    """Select the official llama-server release asset (and optional paired cudart asset) for `env`."""
    req_backend = str(backend or "auto").strip().lower()
    if req_backend not in ("auto", "cuda", "vulkan", "cpu"):
        req_backend = "auto"

    os_name = str(env.get("os") or "windows")
    arch = str(env.get("arch") or "x64")
    driver_cuda: Optional[Tuple[int, int]] = env.get("driver_cuda")

    for rel in releases:
        if not isinstance(rel, dict) or rel.get("draft"):
            continue
        assets = [a for a in (rel.get("assets") or []) if isinstance(a, dict) and a.get("browser_download_url")]
        if not assets:
            continue
        tag = str(rel.get("tag_name") or "").strip()

        if os_name == "macos":
            asset = _find_matching_asset(assets, rf"^llama-.+-bin-macos-{arch}\.(?:tar\.gz|zip)$")
            if asset:
                return {
                    "tag": tag,
                    "backend": "metal" if arch == "arm64" else "macos",
                    "backend_label": "Metal" if arch == "arm64" else "macOS",
                    "asset": asset,
                    "cudart_asset": None,
                    "cuda_version": None,
                }
            continue

        if os_name == "windows":
            if req_backend in ("auto", "cuda") and (driver_cuda is not None or req_backend == "cuda"):
                cuda_candidates: List[Tuple[Tuple[int, int], Dict[str, Any]]] = []
                for a in assets:
                    m = _WIN_CUDA_ASSET_RE.match(str(a.get("name") or ""))
                    if not m or m.group(3).lower() != arch:
                        continue
                    ver = (int(m.group(1)), int(m.group(2)))
                    if driver_cuda is not None and ver > driver_cuda:
                        continue
                    cuda_candidates.append((ver, a))
                if cuda_candidates:
                    cuda_candidates.sort(key=lambda pair: pair[0], reverse=True)
                    best_ver, best_asset = cuda_candidates[0]
                    cudart_asset = None
                    for a in assets:
                        cm = _WIN_CUDART_ASSET_RE.match(str(a.get("name") or ""))
                        if cm and (int(cm.group(1)), int(cm.group(2))) == best_ver and cm.group(3).lower() == arch:
                            cudart_asset = a
                            break
                    return {
                        "tag": tag,
                        "backend": f"cuda-{best_ver[0]}.{best_ver[1]}",
                        "backend_label": f"CUDA {best_ver[0]}.{best_ver[1]}",
                        "asset": best_asset,
                        "cudart_asset": cudart_asset,
                        "cuda_version": best_ver,
                    }

            if req_backend in ("auto", "vulkan"):
                vk = _find_matching_asset(assets, rf"^llama-.+-bin-win-vulkan-{arch}\.zip$")
                if vk:
                    return {
                        "tag": tag,
                        "backend": "vulkan",
                        "backend_label": "Vulkan GPU",
                        "asset": vk,
                        "cudart_asset": None,
                        "cuda_version": None,
                    }

            cpu = _find_matching_asset(assets, rf"^llama-.+-bin-win-cpu-{arch}\.zip$")
            if cpu:
                return {
                    "tag": tag,
                    "backend": "cpu",
                    "backend_label": "CPU",
                    "asset": cpu,
                    "cudart_asset": None,
                    "cuda_version": None,
                }
            continue

        # Linux
        if req_backend in ("auto", "cuda") and (driver_cuda is not None or req_backend == "cuda"):
            cuda_candidates = []
            for a in assets:
                m = _LINUX_CUDA_ASSET_RE.match(str(a.get("name") or ""))
                if not m or m.group(3).lower() != arch:
                    continue
                ver = (int(m.group(1)), int(m.group(2)))
                if driver_cuda is not None and ver > driver_cuda:
                    continue
                cuda_candidates.append((ver, a))
            if cuda_candidates:
                cuda_candidates.sort(key=lambda pair: pair[0], reverse=True)
                best_ver, best_asset = cuda_candidates[0]
                cudart_asset = None
                for a in assets:
                    cm = _LINUX_CUDART_ASSET_RE.match(str(a.get("name") or ""))
                    if cm and (int(cm.group(1)), int(cm.group(2))) == best_ver and cm.group(3).lower() == arch:
                        cudart_asset = a
                        break
                return {
                    "tag": tag,
                    "backend": f"cuda-{best_ver[0]}.{best_ver[1]}",
                    "backend_label": f"CUDA {best_ver[0]}.{best_ver[1]}",
                    "asset": best_asset,
                    "cudart_asset": cudart_asset,
                    "cuda_version": best_ver,
                }

        if req_backend in ("auto", "vulkan"):
            vk = _find_matching_asset(assets, rf"^llama-.+-bin-ubuntu-vulkan-{arch}\.(?:tar\.gz|zip)$")
            if vk:
                return {
                    "tag": tag,
                    "backend": "vulkan",
                    "backend_label": "Vulkan GPU",
                    "asset": vk,
                    "cudart_asset": None,
                    "cuda_version": None,
                }

        cpu = _find_matching_asset(assets, rf"^llama-.+-bin-ubuntu-{arch}\.(?:tar\.gz|zip)$")
        if cpu:
            return {
                "tag": tag,
                "backend": "cpu",
                "backend_label": "CPU",
                "asset": cpu,
                "cudart_asset": None,
                "cuda_version": None,
            }

    raise RuntimeError(
        f"未在官方 llama.cpp 发布列表中找到适配当前环境（{os_name}/{arch}, backend={req_backend}）的预编译包。"
    )


def fetch_official_releases(api_url: str = RELEASES_API_URL, timeout: float = 20.0) -> List[Dict[str, Any]]:
    req = urllib.request.Request(
        api_url,
        headers={"User-Agent": _USER_AGENT, "Accept": "application/vnd.github+json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"无法访问 GitHub 获取官方 llama-server 发布信息：{exc}") from exc
    if not isinstance(data, list):
        raise RuntimeError("GitHub Releases API 返回格式异常。")
    return data


def _is_runtime_member(filename: str) -> bool:
    """Keep only `llama-server(.exe)` and shared runtime libraries (skip 25+ unrelated CLI binaries)."""
    low = filename.lower()
    if low in ("llama-server.exe", "llama-server"):
        return True
    if low.endswith(".dll") or low.endswith(".dylib"):
        return True
    if ".so" in low and (low.endswith(".so") or re.search(r"\.so\.\d", low)):
        return True
    return False


def _safe_member_basename(member_name: str) -> Optional[str]:
    norm = member_name.replace("\\", "/").strip("/")
    if not norm or norm.endswith("/"):
        return None
    parts = [p for p in norm.split("/") if p]
    if any(p == ".." for p in parts):
        raise ValueError(f"Unsafe archive entry rejected: {member_name}")
    return parts[-1]


def extract_runtime_archive(archive_path: Path, dest_dir: Path) -> List[str]:
    """Extract only `llama-server` and shared libraries flat into `dest_dir` with ZipSlip/TarSlip guards."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted: List[str] = []
    name_low = archive_path.name.lower()

    if name_low.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                base = _safe_member_basename(info.filename)
                if not base or not _is_runtime_member(base):
                    continue
                target = dest_dir / base
                with zf.open(info, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=256 * 1024)
                if base.lower() == "llama-server" and os.name != "nt":
                    target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                extracted.append(base)
        return extracted

    if name_low.endswith((".tar.gz", ".tgz", ".tar")):
        mode = "r:gz" if name_low.endswith((".tar.gz", ".tgz")) else "r:"
        with tarfile.open(archive_path, mode) as tf:
            for member in tf.getmembers():
                if member.isdir():
                    continue
                base = _safe_member_basename(member.name)
                if not base or not _is_runtime_member(base):
                    continue
                target = dest_dir / base
                if member.issym():
                    link_base = _safe_member_basename(member.linkname)
                    if not link_base or not _is_runtime_member(link_base):
                        continue
                    if target.exists() or target.is_symlink():
                        target.unlink()
                    os.symlink(link_base, target)
                    extracted.append(base)
                elif member.isfile():
                    src = tf.extractfile(member)
                    if src is None:
                        continue
                    with src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst, length=256 * 1024)
                    if base.lower() == "llama-server" and os.name != "nt":
                        target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                    extracted.append(base)
        return extracted

    raise ValueError(f"Unsupported runtime archive format: {archive_path.name}")


def _download_file(
    url: str,
    dest_path: Path,
    *,
    expected_size: int = 0,
    on_progress: Optional[Callable[[int, int], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    timeout: float = 30.0,
) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(dest_path.name + f".part.{os.getpid()}")
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT}, method="GET")
    downloaded = 0
    total = max(0, int(expected_size or 0))
    last_emit = 0.0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if not total:
                try:
                    total = int(resp.headers.get("Content-Length") or 0)
                except (TypeError, ValueError):
                    total = 0
            with part_path.open("wb") as fh:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("已取消 llama-server 自动下载")
                    chunk = resp.read(_DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    now = time.monotonic()
                    if on_progress is not None and (now - last_emit >= 0.35 or (total and downloaded >= total)):
                        last_emit = now
                        on_progress(downloaded, total)
        os.replace(part_path, dest_path)
        if on_progress is not None:
            on_progress(downloaded, total or downloaded)
        return dest_path
    except BaseException:
        try:
            part_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _verify_llama_server_binary(
    binary_path: Path,
    *,
    extra_lib_dir: Optional[str] = None,
) -> Tuple[bool, str]:
    env = os.environ.copy()
    path_parts = [str(binary_path.parent)]
    if extra_lib_dir:
        path_parts.append(extra_lib_dir)
    if env.get("PATH"):
        path_parts.append(env["PATH"])
    env["PATH"] = os.pathsep.join(path_parts)
    if os.name != "nt":
        ld = [str(binary_path.parent)]
        if extra_lib_dir:
            ld.append(extra_lib_dir)
        if env.get("LD_LIBRARY_PATH"):
            ld.append(env["LD_LIBRARY_PATH"])
        env["LD_LIBRARY_PATH"] = os.pathsep.join(ld)

    cmd = [sys.executable, "-u", str(binary_path), "--version"] if binary_path.suffix.lower() == ".py" else [str(binary_path), "--version"]
    kwargs: Dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": 10,
        "cwd": str(binary_path.parent),
        "env": env,
        "check": False,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(cmd, **kwargs)
    except OSError as exc:
        return False, str(exc)
    lines = [ln.strip() for ln in f"{proc.stdout or ''}\n{proc.stderr or ''}".splitlines() if ln.strip()]
    summary = lines[0][:120] if lines else f"exit={proc.returncode}"
    return proc.returncode == 0, summary


def install_llama_server(
    config_manager: Any,
    *,
    backend: str = "auto",
    force: bool = False,
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    before_swap: Optional[Callable[[], None]] = None,
    releases_override: Optional[Sequence[Dict[str, Any]]] = None,
    env_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Download, verify, and atomically install official `llama-server` into `resources/bin/llama.cpp/`."""

    def _emit(stage: str, message: str, **extra: Any) -> None:
        st = _update_state(installing=(stage not in ("done", "error", "idle")), stage=stage, message=message, **extra)
        if on_progress is not None:
            try:
                on_progress(st)
            except Exception:
                pass

    with _INSTALL_LOCK:
        bin_dir: Path = Path(config_manager.layout.llama_cpp_bin_dir)
        cache_dir: Path = Path(config_manager.layout.cache_dir) / "downloads"
        exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"

        if not force:
            try:
                existing, source = config_manager.resolve_llama_server_binary()
                manifest = read_installed_manifest(bin_dir)
                return {
                    "ok": True,
                    "already_installed": True,
                    "path": existing,
                    "source": source,
                    "tag": manifest.get("tag", ""),
                    "backend": manifest.get("backend_label") or manifest.get("backend", ""),
                    "version": manifest.get("version", ""),
                    "message": f"llama-server 已就绪：{existing}",
                }
            except FileNotFoundError:
                pass

        staging_dir = bin_dir.parent / f".llama_cpp_staging_{os.getpid()}_{int(time.time())}"
        downloaded_archives: List[Path] = []
        try:
            _emit("detecting", "正在检测本机 GPU / CUDA 环境并匹配官方 llama-server…", percent=2, error="")
            env_info = env_override if env_override is not None else detect_runtime_environment()
            releases = list(releases_override) if releases_override is not None else fetch_official_releases()
            plan = select_release_assets(releases, env_info, backend=backend)

            tag = plan["tag"]
            backend_id = plan["backend"]
            backend_label = plan["backend_label"]
            main_asset = plan["asset"]
            cudart_asset = plan["cudart_asset"]
            cuda_ver: Optional[Tuple[int, int]] = plan["cuda_version"]
            main_name = str(main_asset["name"])
            main_size = int(main_asset.get("size") or 0)

            _emit(
                "downloading",
                f"正在自动下载官方 llama-server（{tag} · {backend_label}）…",
                tag=tag,
                backend=backend_label,
                asset=main_name,
                percent=5,
                downloaded_mb=0.0,
                total_mb=round(main_size / 1048576, 1) if main_size else 0.0,
            )

            def _on_main_progress(done_b: int, total_b: int) -> None:
                pct = int(5 + (done_b / total_b) * 65) if total_b > 0 else 25
                _emit(
                    "downloading",
                    f"正在自动下载官方 llama-server（{tag} · {backend_label}）{min(99, pct)}%…",
                    percent=min(70, pct),
                    downloaded_mb=round(done_b / 1048576, 1),
                    total_mb=round(total_b / 1048576, 1) if total_b else 0.0,
                )

            main_archive = _download_file(
                str(main_asset["browser_download_url"]),
                cache_dir / main_name,
                expected_size=main_size,
                on_progress=_on_main_progress,
                cancel_event=cancel_event,
            )
            downloaded_archives.append(main_archive)

            _emit("extracting", f"正在解压 {main_name}…", percent=74)
            extracted_files = extract_runtime_archive(main_archive, staging_dir)
            staged_bin = staging_dir / exe_name
            if not staged_bin.is_file():
                # Fallback if archive contained POSIX binary name on test or vice versa
                alt = staging_dir / ("llama-server" if exe_name.endswith(".exe") else "llama-server.exe")
                if alt.is_file():
                    staged_bin = alt
                else:
                    raise RuntimeError(f"官方压缩包 {main_name} 中未找到 {exe_name}（提取到: {extracted_files[:10]}）")

            # Check if PyTorch ships the exact matching CUDA major version; otherwise test & fetch cudart if needed
            compatible_torch_lib: Optional[str] = None
            torch_cuda = env_info.get("torch_cuda")
            if cuda_ver and torch_cuda and int(torch_cuda[0]) == int(cuda_ver[0]):
                compatible_torch_lib = env_info.get("torch_lib_dir")

            _emit("verifying", "正在校验 llama-server 可执行性与动态库依赖…", percent=80)
            ok, ver_str = _verify_llama_server_binary(staged_bin, extra_lib_dir=compatible_torch_lib)
            used_cudart = ""
            if not ok and cudart_asset is not None:
                rt_name = str(cudart_asset["name"])
                rt_size = int(cudart_asset.get("size") or 0)
                _emit(
                    "downloading",
                    f"正在补充下载对应 CUDA 运行库（{rt_name}）…",
                    asset=rt_name,
                    percent=82,
                    downloaded_mb=0.0,
                    total_mb=round(rt_size / 1048576, 1) if rt_size else 0.0,
                )

                def _on_rt_progress(done_b: int, total_b: int) -> None:
                    pct = int(82 + (done_b / total_b) * 14) if total_b > 0 else 88
                    _emit(
                        "downloading",
                        f"正在补充下载 CUDA 运行库 {min(96, pct)}%…",
                        percent=min(96, pct),
                        downloaded_mb=round(done_b / 1048576, 1),
                        total_mb=round(total_b / 1048576, 1) if total_b else 0.0,
                    )

                rt_archive = _download_file(
                    str(cudart_asset["browser_download_url"]),
                    cache_dir / rt_name,
                    expected_size=rt_size,
                    on_progress=_on_rt_progress,
                    cancel_event=cancel_event,
                )
                downloaded_archives.append(rt_archive)
                _emit("extracting", f"正在解压 CUDA 运行库 {rt_name}…", percent=97)
                extract_runtime_archive(rt_archive, staging_dir)
                used_cudart = rt_name
                ok, ver_str = _verify_llama_server_binary(staged_bin, extra_lib_dir=None)

            if not ok:
                raise RuntimeError(f"llama-server 校验失败（{ver_str}）。请尝试切换 Vulkan/CPU 后端或检查显卡驱动。")

            manifest = {
                "tag": tag,
                "backend": backend_id,
                "backend_label": backend_label,
                "asset": main_name,
                "cudart_asset": used_cudart,
                "version": ver_str,
                "cuda_major": cuda_ver[0] if cuda_ver else None,
                "installed_at": round(time.time(), 2),
            }
            (staging_dir / _MANIFEST_NAME).write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            # Stop any active managed llama-server before swapping binaries on Windows
            if before_swap is not None:
                try:
                    before_swap()
                except Exception:
                    pass

            bin_dir.parent.mkdir(parents=True, exist_ok=True)
            backup_dir = bin_dir.parent / f".llama_cpp_backup_{os.getpid()}_{int(time.time())}"
            moved_old = False
            try:
                if bin_dir.exists():
                    os.rename(bin_dir, backup_dir)
                    moved_old = True
                os.rename(staging_dir, bin_dir)
            except BaseException:
                if moved_old and not bin_dir.exists() and backup_dir.exists():
                    try:
                        os.rename(backup_dir, bin_dir)
                    except OSError:
                        pass
                raise
            finally:
                if backup_dir.exists():
                    shutil.rmtree(backup_dir, ignore_errors=True)

            final_bin = bin_dir / staged_bin.name
            _emit(
                "done",
                f"已自动安装官方 llama-server（{tag} · {backend_label}）",
                percent=100,
                error="",
            )
            return {
                "ok": True,
                "already_installed": False,
                "path": str(final_bin.resolve()),
                "source": "plugin_bin",
                "tag": tag,
                "backend": backend_label,
                "version": ver_str,
                "message": f"已自动安装官方 llama-server（{tag} · {backend_label}）",
            }
        except BaseException as exc:
            _emit("error", f"自动安装 llama-server 失败：{exc}", error=str(exc))
            raise
        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            for arc in downloaded_archives:
                try:
                    arc.unlink(missing_ok=True)
                except OSError:
                    pass
