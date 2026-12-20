"""Unified LLM / VLM Engine supporting managed official C++ `llama-server` (loopback HTTP/SSE),
local HuggingFace Transformers (with CPU RAM <-> CUDA swap),
and OpenAI-compatible streaming APIs (LM Studio / Ollama / Remote).

Integrated with the 3-tier ModelLifecycleManager (L0 Cold / L1 RAM Warm / L2 VRAM Hot)
so multi-turn chatting gets 0ms reload while ComfyUI diffusion always gets 0 MB residual VRAM.
"""

from __future__ import annotations

import atexit
import base64
import http.client
import json
import logging
import os
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..config import ConfigManager, DEFAULT_TASK_PROMPTS, get_config_manager, normalize_llm_provider
from ..lifecycle import ModelLifecycleManager, get_lifecycle_manager, get_ram_info
from ..llama_server_installer import (
    detect_torch_cuda_lib,
    extract_device_id,
    install_llama_server,
    probe_llama_server_devices,
    read_installed_manifest,
)
from ..prompt_ops import ThinkingStreamParser, strip_thinking_tags

logger = logging.getLogger("xcn_every_prompt.llm")

_PREFETCH_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MB sequential read buffer (zero per-chunk heap churn)
_CLI_CAPS_LOCK = threading.Lock()
_CLI_CAPS_CACHE: Dict[Tuple[str, int, int], Dict[str, bool]] = {}


def _probe_cli_capabilities(
    binary_path: str,
    *,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, bool]:
    """Detect supported `llama-server` CLI flags once per binary version (cached by path + mtime + size)."""
    fallback = {
        "load_mode": False,
        "no_mmap": True,
        "no_warmup": False,
        "fit": False,
        "cache_ram": False,
    }
    if not binary_path:
        return fallback
    try:
        resolved = Path(binary_path).resolve()
        st = resolved.stat()
        cache_key = (str(resolved), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return fallback

    with _CLI_CAPS_LOCK:
        cached = _CLI_CAPS_CACHE.get(cache_key)
        if cached is not None:
            return dict(cached)

    proc: Optional[subprocess.Popen] = None
    try:
        exe_prefix, cwd, env = _exe_launch_spec(binary_path)
        popen_kwargs: Dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "cwd": cwd,
            "env": env,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen([*exe_prefix, "--help"], **popen_kwargs)
        deadline = time.monotonic() + 2.0
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                proc.kill()
                proc.wait(timeout=2)
                return dict(fallback)
            if cancel_event is None and _is_comfy_interrupted():
                proc.kill()
                proc.wait(timeout=2)
                _raise_comfy_interrupted()
            if time.monotonic() >= deadline:
                proc.kill()
                proc.wait(timeout=2)
                return dict(fallback)
            time.sleep(0.05)
        raw_out = proc.stdout.read() if proc.stdout is not None else b""
        help_text = raw_out.decode("utf-8", errors="replace")
        caps = {
            "load_mode": "--load-mode" in help_text,
            "no_mmap": "--no-mmap" in help_text,
            "no_warmup": "--no-warmup" in help_text,
            "fit": "--fit" in help_text,
            "cache_ram": "--cache-ram" in help_text,
        }
        if not any(caps.values()) and not help_text.strip():
            caps = dict(fallback)
    except InterruptedError:
        raise
    except Exception:
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except Exception:
                pass
        caps = dict(fallback)

    with _CLI_CAPS_LOCK:
        _CLI_CAPS_CACHE[cache_key] = dict(caps)
    return caps


def _is_comfy_interrupted() -> bool:
    try:
        import comfy.model_management as mm  # type: ignore

        return bool(mm.processing_interrupted())
    except Exception:
        return False


def _raise_comfy_interrupted() -> None:
    try:
        import comfy.model_management as mm  # type: ignore

        mm.throw_exception_if_processing_interrupted()
    except ImportError:
        pass
    raise InterruptedError("ComfyUI execution interrupted")


def _file_to_data_uri(path: Path) -> str:
    ext = path.suffix.lower().lstrip(".")
    mime = {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "webp": "image/webp",
        "bmp": "image/bmp",
    }.get(ext, "image/png")
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _default_thread_count() -> int:
    logical = os.cpu_count() or 8
    return min(max(1, logical // 2), 16)


def _pick_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _close_http_connection(conn: Optional[http.client.HTTPConnection]) -> None:
    if conn is None:
        return
    sock = getattr(conn, "sock", None)
    if sock is not None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
    try:
        conn.close()
    except Exception:
        pass


def _exe_launch_spec(binary_path: str) -> Tuple[List[str], str, Dict[str, str]]:
    resolved = Path(binary_path).resolve()
    bin_dir = str(resolved.parent)
    env = os.environ.copy()
    path_parts = [bin_dir]
    # If installed via auto-installer reusing ComfyUI's matching CUDA major torch/lib, expose it to DLL loader.
    manifest = read_installed_manifest(resolved.parent)
    cuda_major = manifest.get("cuda_major")
    if cuda_major and not manifest.get("cudart_asset"):
        torch_cuda, torch_lib_dir = detect_torch_cuda_lib()
        if torch_cuda and int(torch_cuda[0]) == int(cuda_major) and torch_lib_dir:
            path_parts.append(torch_lib_dir)
    existing_path = env.get("PATH", "")
    if existing_path:
        path_parts.append(existing_path)
    env["PATH"] = os.pathsep.join(path_parts)
    # Avoid eager CUDA fatbin module loading across unused kernels at startup.
    env.setdefault("CUDA_MODULE_LOADING", "LAZY")
    if os.name != "nt":
        ld_parts = list(path_parts[:-1] if existing_path else path_parts)
        if env.get("LD_LIBRARY_PATH"):
            ld_parts.append(env["LD_LIBRARY_PATH"])
        env["LD_LIBRARY_PATH"] = os.pathsep.join(ld_parts)
    if resolved.suffix.lower() == ".py":
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        return [sys.executable, "-u", str(resolved)], bin_dir, env
    return [str(resolved)], bin_dir, env


def _build_openai_messages(
    system_prompt: str,
    user_text: str,
    image_paths: List[str],
    history_messages: Optional[List[Dict[str, str]]] = None,
) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []
    sys_clean = (system_prompt or "").strip()
    if sys_clean:
        messages.append({"role": "system", "content": sys_clean})
    for hm in history_messages or []:
        role = str(hm.get("role") or "")
        content = str(hm.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    if image_paths:
        content_parts: List[Dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": _file_to_data_uri(Path(p))}}
            for p in image_paths
        ]
        fallback_txt = "Follow the instructions for the attached image(s)." if sys_clean else "Describe this image."
        content_parts.append({"type": "text", "text": user_text or fallback_txt})
        messages.append({"role": "user", "content": content_parts})
    else:
        messages.append({"role": "user", "content": user_text})
    return messages


class _WorkerCancelled(Exception):
    """Stop a managed llama-server request blocked in startup, loading, prefill, or streaming."""


class _ManagedLlamaServer:
    """Managed official C++ `llama-server` subprocess speaking loopback HTTP/SSE.

    - Keeps the loaded GGUF + mmproj + KV cache HOT in VRAM across consecutive turns (0 ms reload).
    - Communicates strictly over direct `127.0.0.1:<ephemeral_port>` HTTP/SSE (no stdin/stdout pipe IPC,
      no proxy interference, immune to native stdout/stderr log chatter).
    - On `shutdown()`, the OS reclaims 100% of CUDA context + weight VRAM (true 0 MB residual).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._port: int = 0
        self._base_key: Optional[Tuple[Any, ...]] = None
        self._loaded_vision: bool = False
        self._loaded_mmproj: str = ""
        self._loaded_model_name: str = ""
        self._loaded_device: str = ""
        self._loaded_load_mode: str = ""
        self._log_tail: deque[str] = deque(maxlen=80)
        self._log_thread: Optional[threading.Thread] = None

    def is_alive(self) -> bool:
        proc = self._proc
        return proc is not None and proc.poll() is None

    @staticmethod
    def _drain_logs(proc: subprocess.Popen, tail: deque) -> None:
        stream = proc.stdout
        if stream is None:
            return
        pending = ""
        try:
            with stream:
                while chunk := stream.read1(16384):
                    text = pending + chunk.decode("utf-8", "replace")
                    lines = text.splitlines(keepends=True)
                    pending = ""
                    if lines and not lines[-1].endswith(("\n", "\r")):
                        pending = lines.pop()[-4096:]
                    for raw_line in lines[-40:]:
                        s = raw_line.strip()
                        if s:
                            tail.append(s[:300])
                if pending.strip():
                    tail.append(pending.strip()[:300])
        except (OSError, ValueError):
            pass

    def _tail(self) -> str:
        return " | ".join(list(self._log_tail)[-6:])

    @staticmethod
    def _base_key_from_payload(binary_path: str, payload: Dict[str, Any]) -> Tuple[Any, ...]:
        n_ctx = max(128, int(payload.get("n_ctx", 4096)))
        n_gpu_layers = int(payload.get("n_gpu_layers", -1))
        n_batch = int(payload.get("n_batch") or min(2048, max(512, n_ctx)))
        n_batch = max(64, min(n_batch, max(64, n_ctx)))
        n_threads = int(payload.get("n_threads") or 0)
        if n_threads <= 0:
            n_threads = _default_thread_count()
        flash_attn = bool(payload.get("flash_attn", True))
        raw_lm = str(payload.get("load_mode") or "").strip().lower()
        if raw_lm in ("auto", "dio", "none", "mmap"):
            load_mode = raw_lm
        else:
            load_mode = "mmap" if bool(payload.get("use_mmap", True)) else "none"
        warmup = bool(payload.get("warmup", False))
        raw_cache_ram = payload.get("cache_ram_mb")
        cache_ram_mb = max(0, int(raw_cache_ram)) if raw_cache_ram is not None else None
        return (
            str(Path(binary_path).resolve()),
            str(payload["model_path"]),
            n_ctx,
            n_gpu_layers,
            n_batch,
            n_threads,
            flash_attn,
            load_mode,
            warmup,
            cache_ram_mb,
        )

    @staticmethod
    def _probe_health(port: int, timeout: float = 1.0) -> Tuple[Optional[int], str]:
        conn: Optional[http.client.HTTPConnection] = None
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
            conn.request("GET", "/health", headers={"Connection": "close"})
            resp = conn.getresponse()
            body = resp.read(1024).decode("utf-8", errors="replace").strip()
            return int(resp.status), body
        except (OSError, http.client.HTTPException):
            return None, ""
        finally:
            _close_http_connection(conn)

    @staticmethod
    def _check_abort(cancel_event: Optional[threading.Event]) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise _WorkerCancelled()
        if cancel_event is None and _is_comfy_interrupted():
            _raise_comfy_interrupted()

    def _ensure_loaded_locked(
        self,
        binary_path: str,
        payload: Dict[str, Any],
        *,
        timeout_sec: int = 180,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[bool, int, bool]:
        model_path = str(payload["model_path"])
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"Model path does not exist: {model_path}")
        mmproj_path = str(payload.get("mmproj_path") or "")
        image_paths = [str(p) for p in (payload.get("image_paths") or []) if p]
        force_vision = bool(payload.get("preload_vision", False))
        need_vision = bool(image_paths or force_vision)
        if need_vision and (not mmproj_path or not Path(mmproj_path).is_file()):
            raise FileNotFoundError(f"Vision requires an existing mmproj file: {mmproj_path or '(unset)'}")

        base_key = self._base_key_from_payload(binary_path, payload)
        if self.is_alive() and self._base_key == base_key:
            if not need_vision or (self._loaded_vision and self._loaded_mmproj == mmproj_path):
                for _attempt in range(2):
                    status, _ = self._probe_health(self._port, timeout=1.5)
                    if status == 200:
                        return True, 0, self._loaded_vision
                    if not self.is_alive():
                        break
                    time.sleep(0.05)

        self._shutdown_locked()
        self._check_abort(cancel_event)

        _, _, n_ctx, n_gpu_layers, n_batch, n_threads, flash_attn, load_mode, warmup, cache_ram_mb = base_key
        n_threads_batch = min(max(n_threads, os.cpu_count() or n_threads), 16)
        ngl_arg = "999" if n_gpu_layers < 0 else str(n_gpu_layers)
        port = _pick_free_loopback_port()

        # Deterministically pin `--device` when manifest knows the verified GPU device so
        # llama-server can never silently fall back to CPU when GPU offloading is expected.
        manifest = read_installed_manifest(Path(binary_path).resolve().parent)
        manifest_backend = str(manifest.get("backend") or "").lower()
        manifest_devices = [str(d) for d in (manifest.get("devices") or []) if str(d).strip()]
        manifest_device_ids = [str(d) for d in (manifest.get("device_ids") or []) if str(d).strip()]
        if not manifest_device_ids and manifest_devices:
            manifest_device_ids = [did for did in (extract_device_id(d) for d in manifest_devices) if did]

        pin_device = ""
        target_device_label = ""
        if n_gpu_layers == 0:
            pin_device = "none"
            target_device_label = "CPU"
        elif manifest_backend == "cpu":
            pin_device = "none"
            target_device_label = "CPU"
        elif manifest_device_ids:
            pin_device = manifest_device_ids[0]
            target_device_label = manifest_devices[0] if manifest_devices else pin_device

        caps = _probe_cli_capabilities(binary_path, cancel_event=cancel_event)
        exe_prefix, cwd, env = _exe_launch_spec(binary_path)
        cmd = [
            *exe_prefix,
            "--model", model_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--ctx-size", str(n_ctx),
            "--n-gpu-layers", ngl_arg,
            "--batch-size", str(n_batch),
            "--threads", str(n_threads),
            "--threads-batch", str(n_threads_batch),
            "--parallel", "1",
            "--no-webui",
            "--flash-attn", "on" if flash_attn else "off",
        ]
        if pin_device:
            cmd.extend(["--device", pin_device])
        if need_vision and mmproj_path:
            cmd.extend(["--mmproj", mmproj_path])
        if caps.get("load_mode"):
            if load_mode in ("dio", "none", "mmap"):
                cmd.extend(["--load-mode", load_mode])
        elif load_mode in ("none", "dio") and caps.get("no_mmap"):
            cmd.append("--no-mmap")
        if caps.get("no_warmup") and not warmup:
            cmd.append("--no-warmup")
        if caps.get("fit"):
            cmd.extend(["--fit", "off"])
        if caps.get("cache_ram") and cache_ram_mb is not None:
            cmd.extend(["--cache-ram", str(cache_ram_mb)])

        popen_kwargs: Dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "cwd": cwd,
            "env": env,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        if on_event is not None:
            on_event({"type": "stage", "stage": "starting_worker"})
        self._log_tail = deque(maxlen=80)
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, **popen_kwargs)
        self._proc = proc
        self._port = port
        if on_event is not None:
            on_event({"type": "stage", "stage": "loading_vram", "model": Path(model_path).name, "load_mode": load_mode})
        self._log_thread = threading.Thread(
            target=self._drain_logs,
            args=(proc, self._log_tail),
            name="xcn-llama-server-log",
            daemon=True,
        )
        self._log_thread.start()

        load_budget = max(1.0, float(payload.get("loading_vram_timeout_sec") or timeout_sec))
        deadline = time.monotonic() + load_budget
        while True:
            self._check_abort(cancel_event)
            rc = proc.poll()
            if rc is not None:
                if self._log_thread is not None:
                    self._log_thread.join(timeout=0.3)
                raise RuntimeError(f"llama-server exited during loading_vram (code {rc}). {self._tail()}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"llama-server timed out after {load_budget:g}s during loading_vram. {self._tail()}"
                )
            status, body = self._probe_health(port, timeout=min(0.35, max(0.1, remaining)))
            if status == 200:
                self._base_key = base_key
                self._loaded_vision = need_vision
                self._loaded_mmproj = mmproj_path if need_vision else ""
                self._loaded_model_name = Path(model_path).name
                self._loaded_device = target_device_label
                self._loaded_load_mode = load_mode
                load_ms = round((time.perf_counter() - t0) * 1000)
                return False, load_ms, need_vision
            if status is not None and status != 503:
                raise RuntimeError(f"llama-server /health HTTP {status}: {body[:300]}. {self._tail()}")
            time.sleep(min(0.15, max(0.02, deadline - time.monotonic())))

    def preload(
        self,
        binary_path: str,
        payload: Dict[str, Any],
        *,
        timeout_sec: int = 180,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        cancelled = {"ok": True, "text": "", "cancelled": True, "load_ms": 0, "gen_ms": 0}
        while not self._lock.acquire(timeout=0.1):
            if cancel_event is not None and cancel_event.is_set():
                return cancelled
            if cancel_event is None and _is_comfy_interrupted():
                _raise_comfy_interrupted()
        try:
            was_cached, load_ms, vision_ready = self._ensure_loaded_locked(
                binary_path,
                payload,
                timeout_sec=timeout_sec,
                on_event=on_event,
                cancel_event=cancel_event,
            )
            return {
                "ok": True,
                "cached_in_vram": was_cached,
                "load_ms": load_ms,
                "used_vision": vision_ready,
                "model": self._loaded_model_name,
                "device": self._loaded_device,
                "load_mode": self._loaded_load_mode,
            }
        except _WorkerCancelled:
            self._shutdown_locked(force=True)
            return cancelled
        except BaseException:
            self._shutdown_locked(force=True)
            raise
        finally:
            self._lock.release()

    def generate(
        self,
        binary_path: str,
        payload: Dict[str, Any],
        *,
        timeout_sec: int = 180,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        cancelled = {"ok": True, "text": "", "cancelled": True, "load_ms": 0, "gen_ms": 0}
        while not self._lock.acquire(timeout=0.1):
            if cancel_event is not None and cancel_event.is_set():
                return cancelled
            if cancel_event is None and _is_comfy_interrupted():
                _raise_comfy_interrupted()

        conn: Optional[http.client.HTTPConnection] = None
        reader_thread: Optional[threading.Thread] = None
        try:
            self._check_abort(cancel_event)
            was_cached, load_ms, vision_ready = self._ensure_loaded_locked(
                binary_path,
                payload,
                timeout_sec=timeout_sec,
                on_event=on_event,
                cancel_event=cancel_event,
            )
            self._check_abort(cancel_event)

            image_paths = [str(p) for p in (payload.get("image_paths") or []) if p]
            use_vision = bool(image_paths and vision_ready)
            t_prep = time.perf_counter()
            messages = _build_openai_messages(
                str(payload.get("system_prompt") or ""),
                str(payload.get("user_text") or ""),
                image_paths if use_vision else [],
                history_messages=payload.get("history_messages") or [],
            )
            body: Dict[str, Any] = {
                "model": self._loaded_model_name or Path(str(payload["model_path"])).name,
                "messages": messages,
                "temperature": float(payload.get("temperature", 0.75)),
                "top_p": float(payload.get("top_p", 0.90)),
                "max_tokens": int(payload.get("max_tokens", 512)),
                "repeat_penalty": float(payload.get("repeat_penalty", 1.08)),
                "stream": True,
                "chat_template_kwargs": {"enable_thinking": bool(payload.get("enable_thinking", False))},
            }
            seed = payload.get("seed")
            if seed is not None:
                body["seed"] = int(seed) & 0x7FFFFFFF

            req_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
            image_prepare_ms = round((time.perf_counter() - t_prep) * 1000) if use_vision else 0
            if on_event is not None:
                on_event({"type": "stage", "stage": "prefill", "load_ms": load_ms, "cached_in_vram": was_cached})
            port = self._port
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=None)
            ev_q: "queue.Queue[Tuple[str, Any]]" = queue.Queue()

            def _http_reader() -> None:
                try:
                    assert conn is not None
                    conn.request(
                        "POST",
                        "/v1/chat/completions",
                        body=req_bytes,
                        headers={
                            "Content-Type": "application/json",
                            "Accept": "text/event-stream",
                            "Connection": "close",
                        },
                    )
                    resp = conn.getresponse()
                    ctype = str(resp.getheader("Content-Type") or "").lower()
                    if resp.status >= 400:
                        err_text = resp.read(2048).decode("utf-8", errors="replace").strip()
                        ev_q.put(("http_error", (resp.status, err_text)))
                        return
                    if "application/json" in ctype and "text/event-stream" not in ctype:
                        raw_json = resp.read().decode("utf-8", errors="replace")
                        ev_q.put(("json_body", raw_json))
                        return
                    while True:
                        raw_line = resp.readline()
                        if not raw_line:
                            break
                        ev_q.put(("line", raw_line))
                    ev_q.put(("eof", None))
                except Exception as exc:
                    ev_q.put(("exc", exc))

            t_gen = time.perf_counter()
            reader_thread = threading.Thread(target=_http_reader, name="xcn-llama-sse", daemon=True)
            reader_thread.start()

            idle_budget = max(1.0, float(timeout_sec))
            stage = "prefill"
            budget = max(1.0, float(payload.get("prefill_timeout_sec") or idle_budget))
            deadline = time.monotonic() + budget

            text_parts: List[str] = []
            reasoning_parts: List[str] = []
            raw_non_sse_lines: List[str] = []
            usage: Dict[str, Any] = {}
            resolved_model = self._loaded_model_name
            saw_sse = False
            saw_done = False
            finish_reason: Optional[str] = None
            first_token_ms: Optional[int] = None

            while True:
                self._check_abort(cancel_event)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"llama-server timed out after {budget:g}s during {stage}. {self._tail()}"
                    )
                try:
                    kind, item = ev_q.get(timeout=min(0.1, remaining))
                except queue.Empty:
                    if not self.is_alive():
                        rc = self._proc.poll() if self._proc else None
                        raise RuntimeError(f"llama-server exited during {stage} (code {rc}). {self._tail()}")
                    continue

                if kind == "http_error":
                    status_code, err_text = item
                    raise RuntimeError(f"llama-server HTTP {status_code}: {err_text or self._tail()}")
                if kind == "exc":
                    self._check_abort(cancel_event)
                    if not self.is_alive():
                        rc = self._proc.poll() if self._proc else None
                        raise RuntimeError(f"llama-server exited during {stage} (code {rc}). {self._tail()}")
                    raise RuntimeError(f"llama-server HTTP stream failed during {stage}: {item}. {self._tail()}")
                if kind == "json_body":
                    data = json.loads(item)
                    if isinstance(data, dict) and data.get("error"):
                        err_obj = data["error"]
                        err_msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
                        raise RuntimeError(f"llama-server error: {err_msg or err_obj}")
                    choices = data.get("choices") or []
                    msg = (choices[0].get("message") or {}) if choices else {}
                    txt = str(msg.get("content") or "")
                    rsn = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
                    if on_event is not None and (txt or rsn):
                        on_event({"type": "delta", "content": txt, "reasoning": rsn})
                    return {
                        "ok": True,
                        "text": txt,
                        "reasoning": rsn,
                        "used_vision": use_vision,
                        "model": data.get("model") or resolved_model,
                        "device": self._loaded_device,
                        "load_mode": self._loaded_load_mode,
                        "usage": data.get("usage") or {},
                        "load_ms": load_ms,
                        "gen_ms": round((time.perf_counter() - t_gen) * 1000),
                        "first_token_ms": round((time.perf_counter() - t_gen) * 1000),
                        "image_prepare_ms": image_prepare_ms,
                        "cached_in_vram": was_cached,
                        "cancelled": False,
                    }
                if kind == "eof":
                    break

                line = item.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    saw_sse = True
                    payload_str = line[5:].strip()
                    if payload_str == "[DONE]":
                        saw_done = True
                        break
                    try:
                        chunk = json.loads(payload_str)
                    except Exception:
                        continue
                    if not isinstance(chunk, dict):
                        continue
                    if chunk.get("error"):
                        err_obj = chunk["error"]
                        err_msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
                        raise RuntimeError(f"llama-server stream error during {stage}: {err_msg or err_obj}")
                    if chunk.get("model"):
                        resolved_model = str(chunk["model"])
                    if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                        usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    if choices[0].get("finish_reason"):
                        finish_reason = str(choices[0]["finish_reason"])
                    delta = choices[0].get("delta") or choices[0].get("message") or {}
                    if not isinstance(delta, dict):
                        continue
                    c_delta = str(delta.get("content") or "")
                    r_delta = str(delta.get("reasoning_content") or delta.get("reasoning") or "")
                    if c_delta or r_delta:
                        if first_token_ms is None:
                            first_token_ms = round((time.perf_counter() - t_gen) * 1000)
                        stage, budget = "generating", idle_budget
                        deadline = time.monotonic() + idle_budget
                        if r_delta:
                            reasoning_parts.append(r_delta)
                        if c_delta:
                            text_parts.append(c_delta)
                        if on_event is not None:
                            on_event({"type": "delta", "content": c_delta, "reasoning": r_delta})
                elif not saw_sse:
                    raw_non_sse_lines.append(line)

            if not saw_sse and raw_non_sse_lines:
                data = json.loads("\n".join(raw_non_sse_lines))
                if isinstance(data, dict) and data.get("error"):
                    err_obj = data["error"]
                    err_msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
                    raise RuntimeError(f"llama-server error: {err_msg or err_obj}")
                choices = data.get("choices") or []
                msg = (choices[0].get("message") or {}) if choices else {}
                txt = str(msg.get("content") or "")
                rsn = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
                if on_event is not None and (txt or rsn):
                    on_event({"type": "delta", "content": txt, "reasoning": rsn})
                return {
                    "ok": True,
                    "text": txt,
                    "reasoning": rsn,
                    "used_vision": use_vision,
                    "model": data.get("model") or resolved_model,
                    "device": self._loaded_device,
                    "load_mode": self._loaded_load_mode,
                    "usage": data.get("usage") or usage,
                    "load_ms": load_ms,
                    "gen_ms": round((time.perf_counter() - t_gen) * 1000),
                    "first_token_ms": round((time.perf_counter() - t_gen) * 1000),
                    "image_prepare_ms": image_prepare_ms,
                    "cached_in_vram": was_cached,
                    "cancelled": False,
                }

            if saw_sse and not saw_done and not finish_reason:
                raise RuntimeError(f"llama-server SSE 流异常中断（未收到 [DONE] 或 finish_reason）. {self._tail()}")

            return {
                "ok": True,
                "text": "".join(text_parts),
                "reasoning": "".join(reasoning_parts),
                "used_vision": use_vision,
                "model": resolved_model,
                "device": self._loaded_device,
                "load_mode": self._loaded_load_mode,
                "usage": usage,
                "load_ms": load_ms,
                "gen_ms": round((time.perf_counter() - t_gen) * 1000),
                "first_token_ms": first_token_ms if first_token_ms is not None else round((time.perf_counter() - t_gen) * 1000),
                "image_prepare_ms": image_prepare_ms,
                "cached_in_vram": was_cached,
                "cancelled": False,
            }
        except _WorkerCancelled:
            _close_http_connection(conn)
            if reader_thread is not None:
                reader_thread.join(timeout=0.5)
            self._shutdown_locked(force=True)
            return cancelled
        except BaseException:
            _close_http_connection(conn)
            if reader_thread is not None:
                reader_thread.join(timeout=0.5)
            self._shutdown_locked(force=True)
            raise
        finally:
            _close_http_connection(conn)
            if reader_thread is not None and reader_thread.is_alive():
                reader_thread.join(timeout=0.2)
            self._lock.release()

    def _shutdown_locked(self, *, force: bool = False) -> None:
        proc, self._proc = self._proc, None
        self._port = 0
        self._base_key = None
        self._loaded_vision = False
        self._loaded_mmproj = ""
        self._loaded_model_name = ""
        self._loaded_device = ""
        self._loaded_load_mode = ""
        if proc is None:
            return
        try:
            if not force and proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if self._log_thread is not None and self._log_thread.ident is not None:
                self._log_thread.join(timeout=0.2)

    def shutdown(self) -> None:
        with self._lock:
            self._shutdown_locked()


class LLMEngine:
    """Provider-abstracted LLM/VLM engine under 3-tier RAM/VRAM governance with end-to-end streaming."""

    SLOT_NAME = "llm"

    def __init__(
        self,
        config_manager: Optional[ConfigManager] = None,
        lifecycle: Optional[ModelLifecycleManager] = None,
    ) -> None:
        self.config_manager = config_manager or get_config_manager()
        self.lifecycle = lifecycle or get_lifecycle_manager()
        self._llama_server = _ManagedLlamaServer()
        self._hf_model: Any = None
        self._hf_tokenizer: Any = None
        self._hf_key: Any = None
        self._hf_on_gpu: bool = False
        self.lifecycle.register_unloader(self.SLOT_NAME, self.unload)
        self.lifecycle.register_vram_evictor(self.SLOT_NAME, self.evict_vram_to_ram)
        atexit.register(self._llama_server.shutdown)

    def _evict_other_providers_vram(self, target_provider: str) -> None:
        """Ensure switching between managed llama-server and HF never overlaps two models in VRAM."""
        if target_provider != "llama_server":
            self._llama_server.shutdown()
        if target_provider != "transformers_local" and self._hf_model is not None and self._hf_on_gpu:
            try:
                self._hf_model.to("cpu")
                self._hf_on_gpu = False
            except Exception:
                self._hf_model = None
                self._hf_tokenizer = None
                self._hf_key = None
                self._hf_on_gpu = False

    def _is_provider_resident_in_vram(self, provider: str) -> bool:
        if provider == "llama_server":
            return self._llama_server.is_alive()
        if provider == "transformers_local":
            return self._hf_model is not None and self._hf_on_gpu
        return False

    def evict_vram_to_ram(self) -> None:
        """Release 100% of GPU VRAM (0 MB residual) while keeping L1 RAM warm cache intact."""
        self._llama_server.shutdown()
        if self._hf_model is not None and self._hf_on_gpu:
            try:
                self._hf_model.to("cpu")
                self._hf_on_gpu = False
                if self._hf_key:
                    self.lifecycle.mark_ram_warm(str(self._hf_key), Path(str(self._hf_key)).name, 0.0)
            except Exception:
                self._hf_model = None
                self._hf_tokenizer = None
                self._hf_key = None
                self._hf_on_gpu = False

    def unload(self) -> None:
        """Full unload: release all GPU VRAM and drop any in-process RAM tensors."""
        self._llama_server.shutdown()
        if self._hf_model is not None:
            try:
                self._hf_model.to("cpu")
            except Exception:
                pass
            self._hf_model = None
        self._hf_tokenizer = None
        self._hf_key = None
        self._hf_on_gpu = False

    def _resolve_local_model_info(self, profile: Dict[str, Any], expected_format: str = "gguf") -> Dict[str, Any]:
        configured_path = str(profile.get("model_path") or "").strip()
        configured_mmproj = str(profile.get("mmproj_path") or "").strip()
        if configured_path:
            p = Path(configured_path)
            if p.exists():
                mmproj = configured_mmproj
                if not mmproj and p.is_file():
                    mmproj = ConfigManager.find_mmproj(p)
                return {
                    "name": p.name,
                    "path": str(p.resolve()),
                    "mmproj_path": mmproj,
                    "supports_vision": bool(mmproj and Path(mmproj).is_file()),
                    "format": "transformers" if p.is_dir() else "gguf",
                }
        discovered = self.config_manager.discover_llm_models()
        if configured_path:
            for m in discovered:
                if configured_path.casefold() in (m["name"].casefold(), m["rel_name"].casefold()):
                    res = dict(m)
                    if configured_mmproj:
                        res["mmproj_path"] = configured_mmproj
                        res["supports_vision"] = Path(configured_mmproj).is_file()
                    return res
            raise FileNotFoundError(f"Configured {expected_format} model not found: {configured_path}")

        for m in discovered:
            if not m.get("is_embedding") and m.get("format") == expected_format:
                res = dict(m)
                if configured_mmproj:
                    res["mmproj_path"] = configured_mmproj
                    res["supports_vision"] = Path(configured_mmproj).is_file()
                return res

        raise FileNotFoundError(
            f"No local {expected_format} LLM model found. Place a model in models/llm, "
            f"ComfyUI/models/LLM, or ~/.lmstudio/models, or set model_path in the Studio Panel."
        )

    def profile_supports_vision(self, profile: Dict[str, Any]) -> bool:
        provider = normalize_llm_provider(profile.get("provider"))
        if provider == "openai_api":
            return bool(profile.get("supports_vision", True))
        if provider == "llama_server":
            try:
                info = self._resolve_local_model_info(profile, "gguf")
                return bool(info.get("supports_vision"))
            except FileNotFoundError:
                return False
        return False

    def resolve_system_prompt(
        self,
        task: str,
        custom_system_prompt: str = "",
        profile: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Resolve effective system prompt without forcing hardcoded defaults on plain chat.

        Precedence:
        1. Explicit `custom_system_prompt` (from `{{ skill(...) }}` or session/node override).
        2. Per-role `profile["system_prompt"]` (editable in Role Settings; empty = no system prompt).
        3. Explicit non-auto `task` ID in `config["llm"]["task_prompts"]` / `DEFAULT_TASK_PROMPTS`.
        4. Otherwise `""` (send no system prompt).
        """
        if custom_system_prompt and custom_system_prompt.strip():
            return custom_system_prompt.strip()
        if isinstance(profile, dict):
            role_sys = str(profile.get("system_prompt") or "").strip()
            if role_sys:
                return role_sys
        task_clean = str(task or "").strip()
        if not task_clean or task_clean.lower() in ("auto", "none", "chat"):
            return ""
        cfg = self.config_manager.get()
        prompts = cfg.get("llm", {}).get("task_prompts", {})
        if task_clean in prompts and str(prompts[task_clean]).strip():
            return str(prompts[task_clean]).strip()
        return DEFAULT_TASK_PROMPTS.get(task_clean, "")

    def warm_model_to_ram(
        self,
        model_path: str,
        mmproj_path: str = "",
        *,
        force: bool = False,
        on_stream: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Sequentially prefetch GGUF (+ optional mmproj) into OS Standby RAM Page Cache with RAM safety guard."""
        p_main = Path(model_path)
        if not p_main.is_file():
            return {"warmed": False, "skipped_reason": "file_not_found", "elapsed_ms": 0, "size_mb": 0.0}

        if not force and self.lifecycle.is_ram_warm(str(p_main)) and (
            not mmproj_path or self.lifecycle.is_ram_warm(mmproj_path)
        ):
            size_mb = round(p_main.stat().st_size / (1024 * 1024), 1)
            return {"warmed": True, "already_warm": True, "elapsed_ms": 0, "size_mb": size_mb}

        files = [p_main] if force or not self.lifecycle.is_ram_warm(str(p_main)) else []
        if mmproj_path and Path(mmproj_path).is_file():
            files.append(Path(mmproj_path))

        total_bytes = sum(f.stat().st_size for f in files)
        total_mb = round(total_bytes / (1024 * 1024), 1)

        vcfg = self.config_manager.get().get("vram", {})
        reserve_mb = float(vcfg.get("ram_reserve_gb", 6.0)) * 1024.0
        ram = get_ram_info()
        avail_mb = float(ram.get("available_mb") or 0)
        if (avail_mb - total_mb) < reserve_mb:
            return {
                "warmed": False,
                "already_warm": False,
                "skipped_reason": "insufficient_ram",
                "available_mb": round(avail_mb, 1),
                "size_mb": total_mb,
                "reserve_mb": round(reserve_mb, 1),
                "elapsed_ms": 0,
            }

        if on_stream is not None:
            on_stream({"type": "stage", "stage": "loading_ram", "model": p_main.name, "size_mb": total_mb})

        t0 = time.perf_counter()
        buf = bytearray(_PREFETCH_CHUNK_BYTES)
        view = memoryview(buf)
        for fp in files:
            with fp.open("rb") as fh:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        return {
                            "warmed": False,
                            "already_warm": False,
                            "skipped_reason": "cancelled",
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000),
                            "size_mb": total_mb,
                        }
                    if cancel_event is None and _is_comfy_interrupted():
                        _raise_comfy_interrupted()
                    n = fh.readinto(view)
                    if not n:
                        break

        elapsed_ms = round((time.perf_counter() - t0) * 1000)
        for fp in files:
            self.lifecycle.mark_ram_warm(str(fp), fp.name, round(fp.stat().st_size / 1048576, 1))
        return {
            "warmed": True,
            "already_warm": False,
            "elapsed_ms": elapsed_ms,
            "size_mb": total_mb,
        }

    def _resolve_effective_load_mode(
        self,
        profile: Dict[str, Any],
        info: Dict[str, Any],
        *,
        binary_path: str = "",
        use_vision: bool = False,
        on_stream: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> str:
        """Resolve optimal `llama-server` load mode (`dio` / `none` / `mmap`) for current OS & RAM.

        On Windows + GPU offload, `mmap` causes severe 4 KB demand-paging stalls and leaves
        `token_embd` in `CPU_Mapped` (causing ~10 s first-token latency under RAM pressure),
        whereas `--load-mode dio` (tight RAM) and `--load-mode none` (abundant RAM) stream via
        4x pinned-memory async CUDA DMA at 3–4x the speed without Python pre-reading overhead.
        """
        vcfg = self.config_manager.get().get("vram", {})
        allow_ram_warm = (
            bool(profile["preload_to_ram"])
            if profile.get("preload_to_ram") is not None
            else bool(vcfg.get("preload_to_ram", False))
        )
        raw_mmap = profile.get("use_mmap", "auto")
        mmproj = (info.get("mmproj_path") or "") if use_vision else ""
        caps = _probe_cli_capabilities(binary_path, cancel_event=cancel_event) if binary_path else {
            "load_mode": False,
            "no_mmap": True,
        }

        if raw_mmap is False or (isinstance(raw_mmap, str) and raw_mmap.strip().lower() in ("false", "none")):
            load_mode = "none"
        elif raw_mmap is True or (isinstance(raw_mmap, str) and raw_mmap.strip().lower() in ("true", "mmap")):
            load_mode = "mmap"
        elif isinstance(raw_mmap, str) and raw_mmap.strip().lower() == "dio":
            load_mode = "dio" if caps.get("load_mode") else "none"
        else:
            # Auto mode
            n_gpu_layers = int(profile.get("n_gpu_layers", -1))
            if os.name == "nt" and n_gpu_layers != 0:
                total_bytes = 0
                for fp in (info.get("path"), mmproj):
                    if fp and Path(str(fp)).is_file():
                        try:
                            total_bytes += Path(str(fp)).stat().st_size
                        except OSError:
                            pass
                total_mb = total_bytes / (1024 * 1024)
                reserve_mb = float(vcfg.get("ram_reserve_gb", 6.0)) * 1024.0
                avail_mb = float(get_ram_info().get("available_mb") or 0)
                tight_ram = avail_mb > 0 and (avail_mb - total_mb) < reserve_mb
                if caps.get("load_mode"):
                    load_mode = "dio" if tight_ram else "none"
                else:
                    load_mode = "mmap" if tight_ram else ("none" if caps.get("no_mmap") else "mmap")
            else:
                load_mode = "mmap"

        # Only run automatic Python sequential RAM pre-warming when mmap is explicitly active
        # AND the server is not already hot in VRAM.
        if (
            load_mode == "mmap"
            and allow_ram_warm
            and os.name == "nt"
            and not self._llama_server.is_alive()
        ):
            self.warm_model_to_ram(info["path"], mmproj, on_stream=on_stream, cancel_event=cancel_event)
        return load_mode

    def _resolve_effective_mmap(
        self,
        profile: Dict[str, Any],
        info: Dict[str, Any],
        *,
        binary_path: str = "",
        use_vision: bool = False,
        on_stream: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> bool:
        """Backward-compatible boolean wrapper over `_resolve_effective_load_mode`."""
        return (
            self._resolve_effective_load_mode(
                profile,
                info,
                binary_path=binary_path,
                use_vision=use_vision,
                on_stream=on_stream,
                cancel_event=cancel_event,
            )
            == "mmap"
        )

    def _resolve_keep_alive_policy(
        self,
        profile: Dict[str, Any],
        cfg: Dict[str, Any],
        *,
        evict_after: bool = False,
    ) -> Tuple[bool, float]:
        """Return `(unload_immediately, keep_alive_sec)` respecting auto_unload, role TTL, global TTL, and ComfyUI queue."""
        if evict_after or bool(profile.get("auto_unload", False)):
            return True, 0.0
        vcfg = cfg.get("vram", {})
        raw_ka = profile.get("keep_alive_sec")
        if raw_ka is not None and str(raw_ka).strip() != "":
            eff_ka = max(0, int(raw_ka))
        else:
            eff_ka = max(0, int(vcfg.get("keep_alive_sec", 300)))
        if eff_ka <= 0:
            return True, 0.0
        return False, float(eff_ka)

    def _build_gguf_payload(
        self,
        profile: Dict[str, Any],
        info: Dict[str, Any],
        system_prompt: str,
        user_text: str,
        image_paths: List[str],
        history_messages: List[Dict[str, str]],
        seed: Optional[int],
        *,
        use_mmap: bool = True,
        load_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        n_ctx = int(profile.get("n_ctx", 4096))
        n_batch = int(profile.get("n_batch") or min(2048, max(512, n_ctx)))
        n_threads = int(profile.get("n_threads") or 0)
        timeout = max(1, int(profile.get("timeout_sec", 180)))
        mmproj = info.get("mmproj_path") or ""
        if image_paths and not info.get("supports_vision"):
            raise ValueError("当前 GGUF 未找到可用的 mmproj 视觉模型，请检查角色设置。")
        eff_load_mode = load_mode if load_mode in ("dio", "none", "mmap", "auto") else ("mmap" if use_mmap else "none")
        ctx_policy = str(profile.get("context_policy") or "").strip().lower()
        cache_ram_mb = 0 if ctx_policy == "single_turn" else 512
        # Budget cold disk I/O separately from prefill and token inactivity.
        size = sum(Path(f).stat().st_size for f in (info["path"], mmproj) if f and Path(f).is_file())
        return {
            "loading_vram_timeout_sec": profile.get("loading_vram_timeout_sec") or timeout + size // (32 * 1048576),
            "prefill_timeout_sec": profile.get("prefill_timeout_sec") or timeout * (2 if image_paths else 1),
            "model_path": info["path"],
            "mmproj_path": info.get("mmproj_path") or "",
            "image_paths": image_paths,
            "history_messages": history_messages,
            "system_prompt": system_prompt,
            "user_text": user_text,
            "n_ctx": n_ctx,
            "n_gpu_layers": int(profile.get("n_gpu_layers", -1)),
            "n_batch": n_batch,
            "n_threads": n_threads,
            "flash_attn": bool(profile.get("flash_attn", True)),
            "use_mmap": eff_load_mode == "mmap",
            "load_mode": eff_load_mode,
            "warmup": bool(profile.get("warmup", False)),
            "cache_ram_mb": cache_ram_mb,
            "temperature": float(profile.get("temperature", 0.75)),
            "top_p": float(profile.get("top_p", 0.90)),
            "max_tokens": int(profile.get("max_tokens", 512)),
            "repeat_penalty": float(profile.get("repeat_penalty", 1.08)),
            "enable_thinking": bool(profile.get("enable_thinking", False)),
            "seed": seed,
        }

    def preload_profile(
        self,
        profile: Optional[Dict[str, Any]] = None,
        *,
        profile_id: Optional[str] = None,
        profile_override: Optional[Dict[str, Any]] = None,
        target: str = "ram",
    ) -> Dict[str, Any]:
        """Explicitly pre-warm a local LLM profile into L1 RAM (`target='ram'`) or L2 VRAM (`target='vram'`)."""
        cfg = self.config_manager.get()
        prof = dict(profile) if isinstance(profile, dict) else self.config_manager.get_llm_profile(profile_id)
        if isinstance(profile_override, dict):
            prof.update(profile_override)
        provider = normalize_llm_provider(prof.get("provider"))
        norm_target = "vram" if str(target or "ram").strip().lower() == "vram" else "ram"

        if provider == "openai_api":
            return {
                "ok": True,
                "tier": "remote",
                "elapsed_ms": 0,
                "message": "外部 OpenAI 兼容 API 由远端或本地服务自行托管，无需本插件预热。",
                "lifecycle": self.lifecycle.status(),
            }

        if provider == "llama_server":
            info = self._resolve_local_model_info(prof, "gguf")
            if norm_target == "ram":
                res = self.warm_model_to_ram(info["path"], info.get("mmproj_path") or "", force=True)
                if not res.get("warmed"):
                    reason = res.get("skipped_reason")
                    if reason == "insufficient_ram":
                        msg = (
                            f"可用运存不足（当前可用 {res.get('available_mb', 0):.0f} MB，模型 {res.get('size_mb', 0):.0f} MB，"
                            f"安全预留 {res.get('reserve_mb', 0):.0f} MB），已跳过预热以保护 ComfyUI。"
                        )
                        return {"ok": False, "tier": "unloaded", "message": msg, "error": msg, "lifecycle": self.lifecycle.status()}
                    return {"ok": False, "tier": "unloaded", "message": f"预热失败: {reason}", "error": str(reason), "lifecycle": self.lifecycle.status()}
                return {
                    "ok": True,
                    "tier": "ram_warm",
                    "elapsed_ms": res.get("elapsed_ms", 0),
                    "size_mb": res.get("size_mb", 0),
                    "message": f"已将 {info['name']}（{res.get('size_mb', 0):.0f} MB）预热至运存页缓存，用时 {res.get('elapsed_ms', 0)} ms（0 MB 显存占用）",
                    "lifecycle": self.lifecycle.status(),
                }

            # target == "vram": warm RAM then start managed llama-server into L2 VRAM
            binary_path = self._resolve_or_install_llama_server()
            vcfg = cfg.get("vram", {})
            free_comfy = bool(vcfg.get("free_comfy_vram_before_load", True))
            _, keep_alive_sec = self._resolve_keep_alive_policy(prof, cfg, evict_after=False)
            eff_ka = keep_alive_sec if keep_alive_sec > 0 else float(vcfg.get("keep_alive_sec", 300) or 300)
            label = f"{provider}:{prof.get('id') or info['name']}"
            loaded_ok = False
            res: Dict[str, Any] = {}
            self.lifecycle.acquire(self.SLOT_NAME, label, free_comfy_vram=free_comfy)
            try:
                self._evict_other_providers_vram(provider)
                load_mode = self._resolve_effective_load_mode(
                    prof, info, binary_path=binary_path, use_vision=bool(info.get("supports_vision"))
                )
                payload = self._build_gguf_payload(
                    prof, info, "", "", [], [], None, use_mmap=(load_mode == "mmap"), load_mode=load_mode
                )
                payload["preload_vision"] = bool(info.get("supports_vision"))
                res = self._llama_server.preload(
                    binary_path,
                    payload,
                    timeout_sec=int(prof.get("timeout_sec", 180)),
                )
                if not res.get("ok"):
                    raise RuntimeError(str(res.get("error") or "Managed llama-server preload failed"))
                self.lifecycle.mark_ram_warm(info["path"], info["name"], round(Path(info["path"]).stat().st_size / (1024 * 1024), 1))
                loaded_ok = self._is_provider_resident_in_vram(provider)
            finally:
                self.lifecycle.release(
                    self.SLOT_NAME,
                    unload_slot=not loaded_ok,
                    keep_alive_sec=eff_ka if loaded_ok else 0.0,
                )
            load_ms = int(res.get("load_ms") or 0)
            return {
                "ok": True,
                "tier": "vram_hot",
                "elapsed_ms": load_ms,
                "cached_in_vram": bool(res.get("cached_in_vram", False)),
                "message": (
                    f"{info['name']} 已在显存热驻留（0 ms）"
                    if res.get("cached_in_vram")
                    else f"已将 {info['name']} 载入显存（{load_ms} ms），将在空闲 {int(eff_ka)}s 或出图前自动归还显存"
                ),
                "lifecycle": self.lifecycle.status(),
            }

        if provider == "transformers_local":
            import torch  # type: ignore
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

            info = self._resolve_local_model_info(prof, "transformers")
            model_dir = info["path"]
            vcfg = cfg.get("vram", {})
            _, keep_alive_sec = self._resolve_keep_alive_policy(prof, cfg, evict_after=False)
            eff_ka = keep_alive_sec if keep_alive_sec > 0 else float(vcfg.get("keep_alive_sec", 300) or 300)
            t0 = time.perf_counter()
            if norm_target == "ram":
                self.lifecycle.acquire(self.SLOT_NAME, f"transformers_local:{info['name']}:ram", free_comfy_vram=False)
                try:
                    self._evict_other_providers_vram("transformers_local")
                    if self._hf_key != model_dir or self._hf_model is None:
                        self.unload()
                        dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
                        self._hf_tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
                        self._hf_model = AutoModelForCausalLM.from_pretrained(
                            model_dir,
                            torch_dtype=dtype if torch.cuda.is_available() else torch.float32,
                            trust_remote_code=True,
                        )
                        self._hf_model.eval()
                        self._hf_key = model_dir
                        self._hf_on_gpu = False
                    elif self._hf_on_gpu:
                        self._hf_model.to("cpu")
                        self._hf_on_gpu = False
                    self.lifecycle.mark_ram_warm(model_dir, info["name"], round(float(info.get("size_gb") or 0) * 1024, 1))
                finally:
                    self.lifecycle.release(self.SLOT_NAME, unload_slot=True, keep_alive_sec=0.0)
                elapsed_ms = round((time.perf_counter() - t0) * 1000)
                return {
                    "ok": True,
                    "tier": "ram_warm",
                    "elapsed_ms": elapsed_ms,
                    "message": f"已将 {info['name']} 预加载到运存（{elapsed_ms} ms，0 MB 显存）",
                    "lifecycle": self.lifecycle.status(),
                }

            loaded_ok = False
            self.lifecycle.acquire(
                self.SLOT_NAME,
                f"transformers_local:{info['name']}",
                free_comfy_vram=bool(vcfg.get("free_comfy_vram_before_load", True)),
            )
            try:
                self._evict_other_providers_vram("transformers_local")
                if self._hf_key != model_dir or self._hf_model is None:
                    self.unload()
                    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
                    self._hf_tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
                    self._hf_model = AutoModelForCausalLM.from_pretrained(
                        model_dir,
                        torch_dtype=dtype if torch.cuda.is_available() else torch.float32,
                        trust_remote_code=True,
                    )
                    self._hf_model.eval()
                    self._hf_key = model_dir
                    self._hf_on_gpu = False
                if torch.cuda.is_available() and not self._hf_on_gpu:
                    self._hf_model.to("cuda")
                    self._hf_on_gpu = True
                self.lifecycle.mark_ram_warm(model_dir, info["name"], round(float(info.get("size_gb") or 0) * 1024, 1))
                loaded_ok = self._hf_model is not None and (self._hf_on_gpu or not torch.cuda.is_available())
            finally:
                self.lifecycle.release(
                    self.SLOT_NAME,
                    unload_slot=not loaded_ok,
                    keep_alive_sec=eff_ka if loaded_ok else 0.0,
                )
            elapsed_ms = round((time.perf_counter() - t0) * 1000)
            return {
                "ok": True,
                "tier": "vram_hot",
                "elapsed_ms": elapsed_ms,
                "message": f"已将 {info['name']} 换入显存（{elapsed_ms} ms）",
                "lifecycle": self.lifecycle.status(),
            }

        raise ValueError(f"Unsupported LLM provider: {provider!r}")

    def generate(
        self,
        *,
        user_text: str,
        task: str = "auto",
        profile_id: Optional[str] = None,
        profile_override: Optional[Dict[str, Any]] = None,
        image_paths: Optional[List[str]] = None,
        history_messages: Optional[List[Dict[str, str]]] = None,
        custom_system_prompt: str = "",
        seed: Optional[int] = None,
        on_stream: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        evict_after: bool = False,
    ) -> Dict[str, Any]:
        """Run LLM / VLM generation under 3-tier RAM/VRAM lifecycle control with streaming support."""
        cfg = self.config_manager.get()
        profile = self.config_manager.get_llm_profile(profile_id)
        if profile_override:
            profile.update({k: v for k, v in profile_override.items() if v is not None})

        provider = normalize_llm_provider(profile.get("provider"))
        vcfg = cfg.get("vram", {})
        free_comfy = bool(vcfg.get("free_comfy_vram_before_load", True))
        strip_think = bool(profile.get("strip_thinking", True))

        valid_images = [str(Path(p).resolve()) for p in (image_paths or []) if p and Path(p).is_file()]
        if provider == "llama_server" and len(valid_images) != len(image_paths or []):
            raise FileNotFoundError("MISSING_IMAGE: 图片不存在或无法读取。")
        effective_task = (task or "auto").strip() or "auto"
        system_prompt = self.resolve_system_prompt(effective_task, custom_system_prompt, profile=profile)

        prompt_text = (user_text or "").strip()
        if not prompt_text and not valid_images:
            prompt_text = "Proceed." if system_prompt else ""

        is_local_vram = provider in ("llama_server", "transformers_local") or (
            provider == "openai_api" and profile.get("post_unload_hook", "none") != "none"
        )
        unload_immediately, keep_alive_sec = self._resolve_keep_alive_policy(profile, cfg, evict_after=evict_after)
        if provider == "openai_api":
            # OpenAI API external unload hooks still release immediately when configured
            unload_immediately = True
            keep_alive_sec = 0.0

        parser = ThinkingStreamParser(strip_thinking=strip_think)
        last_stage = {"value": ""}

        def emit_stage(stage: str, **extra: Any) -> None:
            if on_stream is None:
                return
            if stage != last_stage["value"] or extra:
                last_stage["value"] = stage
                on_stream({"type": "stage", "stage": stage, **extra})

        def handle_raw_event(ev: Dict[str, Any]) -> None:
            etype = ev.get("type")
            if etype == "stage":
                emit_stage(str(ev.get("stage") or "generating"), **{k: v for k, v in ev.items() if k not in ("type", "stage", "req_id")})
                return
            if etype == "delta":
                r_raw = str(ev.get("reasoning") or "")
                c_raw = str(ev.get("content") or "")
                if r_raw:
                    for kind, chunk in parser.feed_reasoning(r_raw):
                        emit_stage("thinking")
                        if on_stream is not None:
                            on_stream({"type": "delta", "content": "", "reasoning": chunk})
                if c_raw:
                    for kind, chunk in parser.feed_content(c_raw):
                        if kind == "reasoning":
                            emit_stage("thinking")
                            if on_stream is not None:
                                on_stream({"type": "delta", "content": "", "reasoning": chunk})
                        else:
                            emit_stage("generating")
                            if on_stream is not None:
                                on_stream({"type": "delta", "content": chunk, "reasoning": ""})

        label = f"{provider}:{profile.get('id', 'custom')}"
        cancelled = {"ok": True, "cancelled": True, "text": "", "provider": provider, "vram_released": True}
        free_vram_ms = 0
        if is_local_vram:
            emit_stage("waiting_vram")
            t_free = {"start": 0.0}

            def _on_before_free() -> None:
                t_free["start"] = time.perf_counter()
                emit_stage("freeing_vram")

            if self.lifecycle.acquire(
                self.SLOT_NAME, label, free_comfy_vram=free_comfy, cancel_event=cancel_event,
                before_free=_on_before_free,
            ) is False:
                cancelled["vram_released"] = not self._is_provider_resident_in_vram(provider)
                return cancelled
            if t_free["start"] > 0.0:
                free_vram_ms = round((time.perf_counter() - t_free["start"]) * 1000)
        succeeded = False
        try:
            if is_local_vram:
                if cancel_event is not None and cancel_event.is_set():
                    return cancelled
                self._evict_other_providers_vram(provider)
            hist_msgs = history_messages or []
            if provider == "llama_server":
                raw = self._run_llama_server(
                    profile, system_prompt, prompt_text, valid_images, hist_msgs, seed,
                    on_event=handle_raw_event, cancel_event=cancel_event,
                )
            elif provider == "transformers_local":
                raw = self._run_transformers_local(
                    profile, system_prompt, prompt_text, hist_msgs, seed,
                    on_event=handle_raw_event, cancel_event=cancel_event,
                )
            elif provider == "openai_api":
                raw = self._run_openai_api(
                    profile, system_prompt, prompt_text, valid_images, hist_msgs, seed,
                    on_event=handle_raw_event, cancel_event=cancel_event,
                    stream=(on_stream is not None or cancel_event is not None),
                )
            else:
                raise ValueError(f"Unsupported LLM provider: {provider!r}")

            tail_events, parsed_content, parsed_reasoning = parser.finalize()
            for kind, chunk in tail_events:
                if on_stream is not None and chunk:
                    if kind == "reasoning":
                        on_stream({"type": "delta", "content": "", "reasoning": chunk})
                    else:
                        on_stream({"type": "delta", "content": chunk, "reasoning": ""})

            if parser.content_parts or parser.reasoning_parts:
                final_text = parsed_content
                final_reasoning = parsed_reasoning
            else:
                raw_text = str(raw.get("text") or "")
                final_text = strip_thinking_tags(raw_text) if strip_think else raw_text
                final_reasoning = str(raw.get("reasoning") or "").strip()

            raw["text"] = final_text.strip()
            if final_reasoning:
                raw["reasoning"] = final_reasoning
            raw["provider"] = provider
            raw["profile_id"] = profile.get("id", "")
            raw["task"] = effective_task
            if free_vram_ms > 0:
                raw["free_vram_ms"] = free_vram_ms
            if cancel_event is not None and cancel_event.is_set():
                raw["cancelled"] = True
            succeeded = not raw.get("cancelled")
            still_resident = succeeded and (not unload_immediately) and is_local_vram and self._is_provider_resident_in_vram(provider)
            raw["vram_released"] = not still_resident
            return raw
        finally:
            if is_local_vram:
                keep_hot = succeeded and (not unload_immediately) and self._is_provider_resident_in_vram(provider)
                self.lifecycle.release(
                    self.SLOT_NAME,
                    unload_slot=not keep_hot,
                    keep_alive_sec=keep_alive_sec if keep_hot else 0.0,
                )

    def _resolve_or_install_llama_server(
        self,
        *,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> str:
        """Resolve local `llama-server` binary, auto-installing or repairing missing CUDA runtime DLLs."""
        force_repair = False
        try:
            binary_path, source = self.config_manager.resolve_llama_server_binary()
            if source == "plugin_bin" and os.environ.get("XCN_LLAMA_SERVER_AUTO_INSTALL", "1") != "0":
                manifest = read_installed_manifest(Path(binary_path).parent)
                if (
                    str(manifest.get("backend") or "").lower().startswith("cuda")
                    and not manifest.get("devices")
                    and not any("cuda" in d.lower() for d in probe_llama_server_devices(Path(binary_path)))
                ):
                    force_repair = True
            if not force_repair:
                return binary_path
        except FileNotFoundError:
            cfg_path = str((self.config_manager.get().get("paths") or {}).get("llama_server_path") or "").strip()
            env_path = str(os.environ.get("XCN_LLAMA_SERVER_PATH") or "").strip()
            auto_enabled = os.environ.get("XCN_LLAMA_SERVER_AUTO_INSTALL", "1") != "0"
            if cfg_path or env_path or not auto_enabled:
                raise

        def _forward_progress(st: Dict[str, Any]) -> None:
            if on_event is not None:
                on_event({
                    "type": "stage",
                    "stage": "installing_runtime",
                    "percent": int(st.get("percent") or 0),
                    "message": str(st.get("message") or "正在自动准备官方 llama-server…"),
                })

        _forward_progress({
            "percent": 1,
            "message": (
                "检测到 CUDA 运行库缺失，正在自动补齐 GPU 依赖…"
                if force_repair
                else "首次使用本地 GGUF，正在自动安装官方 llama-server…"
            ),
        })
        res = install_llama_server(
            self.config_manager,
            backend="auto",
            force=force_repair,
            on_progress=_forward_progress,
            cancel_event=cancel_event,
            before_swap=self._llama_server.shutdown,
        )
        return str(res["path"])

    def _run_llama_server(
        self,
        profile: Dict[str, Any],
        system_prompt: str,
        user_text: str,
        image_paths: List[str],
        history_messages: List[Dict[str, str]],
        seed: Optional[int],
        *,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        info = self._resolve_local_model_info(profile, "gguf")
        try:
            binary_path = self._resolve_or_install_llama_server(on_event=on_event, cancel_event=cancel_event)
        except InterruptedError:
            if cancel_event is not None and cancel_event.is_set():
                return {"ok": True, "text": "", "cancelled": True, "load_ms": 0, "gen_ms": 0}
            raise
        timeout_sec = int(profile.get("timeout_sec", 180))
        use_vision = bool(image_paths and info.get("supports_vision"))
        preload_vision = bool(
            info.get("supports_vision")
            and info.get("mmproj_path")
            and str(profile.get("context_policy") or "").strip().lower() == "single_turn"
        )
        load_mode = self._resolve_effective_load_mode(
            profile,
            info,
            binary_path=binary_path,
            use_vision=bool(use_vision or preload_vision),
            on_stream=on_event,
            cancel_event=cancel_event,
        )
        payload = self._build_gguf_payload(
            profile,
            info,
            system_prompt,
            user_text,
            image_paths,
            history_messages,
            seed,
            use_mmap=(load_mode == "mmap"),
            load_mode=load_mode,
        )
        if preload_vision:
            payload["preload_vision"] = True
        result = self._llama_server.generate(
            binary_path,
            payload,
            timeout_sec=timeout_sec,
            on_event=on_event,
            cancel_event=cancel_event,
        )
        if not result.get("ok"):
            raise RuntimeError(f"llama-server inference error: {result.get('error', 'unknown error')}")
        if result.get("cancelled"):
            return result
        if load_mode != "dio":
            try:
                size_mb = round(Path(info["path"]).stat().st_size / (1024 * 1024), 1)
                self.lifecycle.mark_ram_warm(info["path"], info["name"], size_mb)
                mmproj_path = str(info.get("mmproj_path") or "")
                if (use_vision or preload_vision) and mmproj_path and Path(mmproj_path).is_file():
                    mm_mb = round(Path(mmproj_path).stat().st_size / (1024 * 1024), 1)
                    self.lifecycle.mark_ram_warm(mmproj_path, Path(mmproj_path).name, mm_mb)
            except OSError:
                pass
        return result

    def _run_transformers_local(
        self,
        profile: Dict[str, Any],
        system_prompt: str,
        user_text: str,
        history_messages: List[Dict[str, str]],
        seed: Optional[int],
        *,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        import torch  # type: ignore
        from transformers import (  # type: ignore
            AutoModelForCausalLM,
            AutoTokenizer,
            StoppingCriteria,
            StoppingCriteriaList,
            TextIteratorStreamer,
        )

        info = self._resolve_local_model_info(profile, "transformers")
        model_dir = info["path"]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

        t_load = time.perf_counter()
        was_cached = self._hf_key == model_dir and self._hf_model is not None and (self._hf_on_gpu or device == "cpu")
        if self._hf_key != model_dir or self._hf_model is None:
            if on_event is not None:
                on_event({"type": "stage", "stage": "loading_vram", "model": info["name"]})
            self.unload()
            self._hf_tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
            self._hf_model = AutoModelForCausalLM.from_pretrained(
                model_dir,
                torch_dtype=dtype if device == "cuda" else torch.float32,
                trust_remote_code=True,
            ).to(device)
            self._hf_model.eval()
            self._hf_key = model_dir
            self._hf_on_gpu = device == "cuda"
        elif device == "cuda" and not self._hf_on_gpu:
            # Fast L1 RAM -> L2 VRAM swap!
            if on_event is not None:
                on_event({"type": "stage", "stage": "loading_vram", "model": info["name"]})
            self._hf_model.to("cuda")
            self._hf_on_gpu = True
        load_ms = 0 if was_cached else round((time.perf_counter() - t_load) * 1000)

        if seed is not None:
            torch.manual_seed(int(seed) & 0x7FFFFFFF)

        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        for hm in history_messages:
            if hm.get("role") in ("user", "assistant") and str(hm.get("content") or "").strip():
                messages.append({"role": hm["role"], "content": str(hm["content"]).strip()})
        messages.append({"role": "user", "content": user_text})
        if hasattr(self._hf_tokenizer, "apply_chat_template"):
            prompt_str = self._hf_tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt_str = f"{system_prompt}\n\n{user_text}\n" if system_prompt else f"{user_text}\n"

        inputs = self._hf_tokenizer(prompt_str, return_tensors="pt").to(device)
        if on_event is not None:
            on_event({"type": "stage", "stage": "prefill", "load_ms": load_ms, "cached_in_vram": was_cached})

        streamer = TextIteratorStreamer(
            self._hf_tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            timeout=0.5,
        )

        class _CancelStopping(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs) -> bool:
                return bool((cancel_event is not None and cancel_event.is_set()) or _is_comfy_interrupted())

        gen_kwargs = {
            **inputs,
            "max_new_tokens": int(profile.get("max_tokens", 512)),
            "do_sample": True,
            "temperature": max(0.01, float(profile.get("temperature", 0.75))),
            "top_p": float(profile.get("top_p", 0.90)),
            "repetition_penalty": float(profile.get("repeat_penalty", 1.08)),
            "streamer": streamer,
            "stopping_criteria": StoppingCriteriaList([_CancelStopping()]),
        }

        gen_err: List[BaseException] = []
        t_gen = time.perf_counter()

        def _worker() -> None:
            try:
                with torch.inference_mode():
                    self._hf_model.generate(**gen_kwargs)
            except BaseException as exc:
                gen_err.append(exc)
            finally:
                try:
                    streamer.end()
                except Exception:
                    pass

        th = threading.Thread(target=_worker, name="xcn-hf-generate", daemon=True)
        th.start()

        parts: List[str] = []
        cancelled = False
        stream_iter = iter(streamer)
        while True:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            if _is_comfy_interrupted():
                cancelled = True
                break
            try:
                chunk = next(stream_iter)
            except queue.Empty:
                if not th.is_alive():
                    break
                continue
            except StopIteration:
                break
            if chunk:
                parts.append(chunk)
                if on_event is not None:
                    on_event({"type": "delta", "content": chunk, "reasoning": ""})
        th.join(timeout=15.0)
        if gen_err and not cancelled:
            raise gen_err[0]
        gen_ms = round((time.perf_counter() - t_gen) * 1000)
        return {
            "ok": True,
            "text": "".join(parts),
            "used_vision": False,
            "model": info["name"],
            "load_ms": load_ms,
            "gen_ms": gen_ms,
            "cached_in_vram": was_cached,
            "cancelled": cancelled,
        }

    def _run_openai_api(
        self,
        profile: Dict[str, Any],
        system_prompt: str,
        user_text: str,
        image_paths: List[str],
        history_messages: List[Dict[str, str]],
        seed: Optional[int],
        *,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        stream: bool = False,
    ) -> Dict[str, Any]:
        base_url = str(profile.get("base_url") or "http://127.0.0.1:1234/v1").rstrip("/")
        api_key = str(profile.get("api_key") or "").strip()
        model_name = str(profile.get("model") or "").strip()
        timeout_sec = int(profile.get("timeout_sec", 120))
        post_hook = str(profile.get("post_unload_hook") or "none")

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        if not model_name:
            model_name = self._fetch_first_api_model(base_url, headers, timeout=min(10, timeout_sec))

        use_vision = bool(image_paths and profile.get("supports_vision", True))
        if use_vision:
            user_content: Any = [
                {"type": "image_url", "image_url": {"url": _file_to_data_uri(Path(p))}}
                for p in image_paths
            ]
            fallback_txt = "Follow the instructions for the attached image(s)." if system_prompt else "Describe this image."
            user_content.append({"type": "text", "text": user_text or fallback_txt})
        else:
            user_content = user_text

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        for hm in history_messages:
            if hm.get("role") in ("user", "assistant") and str(hm.get("content") or "").strip():
                messages.append({"role": hm["role"], "content": str(hm["content"]).strip()})
        messages.append({"role": "user", "content": user_content})

        body: Dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": float(profile.get("temperature", 0.75)),
            "top_p": float(profile.get("top_p", 0.90)),
            "max_tokens": int(profile.get("max_tokens", 512)),
        }
        if stream:
            body["stream"] = True
        if seed is not None:
            body["seed"] = int(seed) & 0x7FFFFFFF
        if post_hook == "ollama_keep_alive_0":
            body["keep_alive"] = 0

        if on_event is not None:
            on_event({"type": "stage", "stage": "prefill", "model": model_name})

        url = f"{base_url}/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                ctype = str(resp.headers.get("Content-Type") or "").lower() if getattr(resp, "headers", None) else ""
                if stream and ("text/event-stream" in ctype or not ctype or "application/json" not in ctype):
                    text_parts: List[str] = []
                    reasoning_parts: List[str] = []
                    resolved_model = model_name
                    usage: Dict[str, Any] = {}
                    cancelled = False
                    raw_non_sse_lines: List[str] = []
                    saw_sse = False
                    saw_done = False
                    finish_reason: Optional[str] = None
                    deadline = time.perf_counter() + float(timeout_sec)

                    # Use short read timeout when cancel_event is active so Stop unblocks stalled streams promptly
                    if cancel_event is not None:
                        try:
                            raw_sock = getattr(getattr(getattr(resp, "fp", None), "raw", None), "_sock", None)
                            if raw_sock is not None and hasattr(raw_sock, "settimeout"):
                                raw_sock.settimeout(1.0)
                        except Exception:
                            pass

                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            cancelled = True
                            break
                        if time.perf_counter() > deadline:
                            raise TimeoutError(f"OpenAI streaming API timed out after {timeout_sec}s")
                        try:
                            raw_bytes = resp.readline()
                        except (socket.timeout, TimeoutError):
                            continue
                        if not raw_bytes:
                            break
                        line = raw_bytes.decode("utf-8", errors="replace").strip()
                        if not line or line.startswith(":"):
                            continue
                        if line.startswith("data:"):
                            saw_sse = True
                            payload_str = line[5:].strip()
                            if payload_str == "[DONE]":
                                saw_done = True
                                break
                            try:
                                chunk = json.loads(payload_str)
                            except Exception:
                                continue
                            if not isinstance(chunk, dict):
                                continue
                            if chunk.get("error"):
                                err_obj = chunk["error"]
                                err_msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
                                raise RuntimeError(f"OpenAI streaming API error: {err_msg or err_obj}")
                            if chunk.get("model"):
                                resolved_model = str(chunk["model"])
                            if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                                usage = chunk["usage"]
                            choices = chunk.get("choices") or []
                            if not choices:
                                continue
                            if choices[0].get("finish_reason"):
                                finish_reason = str(choices[0]["finish_reason"])
                            delta = choices[0].get("delta") or choices[0].get("message") or {}
                            if not isinstance(delta, dict):
                                continue
                            c_delta = str(delta.get("content") or "")
                            r_delta = str(delta.get("reasoning_content") or delta.get("reasoning") or "")
                            if r_delta:
                                reasoning_parts.append(r_delta)
                            if c_delta:
                                text_parts.append(c_delta)
                            if on_event is not None and (c_delta or r_delta):
                                on_event({"type": "delta", "content": c_delta, "reasoning": r_delta})
                        elif not saw_sse:
                            raw_non_sse_lines.append(line)

                    if not saw_sse and raw_non_sse_lines:
                        data = json.loads("\n".join(raw_non_sse_lines))
                        if isinstance(data, dict) and data.get("error"):
                            err_obj = data["error"]
                            err_msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
                            raise RuntimeError(f"OpenAI API error: {err_msg or err_obj}")
                        choices = data.get("choices") or []
                        msg = (choices[0].get("message") or {}) if choices else {}
                        txt = str(msg.get("content") or "")
                        rsn = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
                        if on_event is not None and (txt or rsn):
                            on_event({"type": "delta", "content": txt, "reasoning": rsn})
                        return {
                            "ok": True,
                            "text": txt,
                            "reasoning": rsn,
                            "used_vision": use_vision,
                            "model": data.get("model") or resolved_model,
                            "usage": data.get("usage") or usage,
                            "gen_ms": round((time.perf_counter() - t0) * 1000),
                            "cancelled": cancelled,
                        }

                    if saw_sse and not cancelled and not saw_done and not finish_reason:
                        raise RuntimeError("OpenAI SSE 流异常中断（未收到 [DONE] 或 finish_reason）")

                    return {
                        "ok": True,
                        "text": "".join(text_parts),
                        "reasoning": "".join(reasoning_parts),
                        "used_vision": use_vision,
                        "model": resolved_model,
                        "usage": usage,
                        "gen_ms": round((time.perf_counter() - t0) * 1000),
                        "cancelled": cancelled,
                    }

                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            raise RuntimeError(f"OpenAI API HTTP {e.code} from {url}: {err_body}") from e
        except Exception as e:
            raise RuntimeError(f"Failed calling OpenAI-compatible endpoint {url}: {e}") from e
        finally:
            self._run_api_post_unload_hook(post_hook, base_url, model_name)

        choices = data.get("choices") or []
        text = ""
        reasoning = ""
        if choices:
            msg = choices[0].get("message") or {}
            text = str(msg.get("content") or "")
            reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        if on_event is not None and (text or reasoning):
            on_event({"type": "delta", "content": text, "reasoning": reasoning})
        return {
            "ok": True,
            "text": text,
            "reasoning": reasoning,
            "used_vision": use_vision,
            "model": data.get("model") or model_name,
            "usage": data.get("usage") or {},
            "gen_ms": round((time.perf_counter() - t0) * 1000),
        }

    @staticmethod
    def _fetch_first_api_model(base_url: str, headers: Dict[str, str], timeout: int = 8) -> str:
        req = urllib.request.Request(f"{base_url}/models", headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            items = data.get("data") or []
            for item in items:
                mid = str(item.get("id") or "")
                if mid and not any(k in mid.lower() for k in ("embed", "bge-m3", "rerank")):
                    return mid
            if items:
                return str(items[0].get("id") or "")
        except Exception as e:
            raise RuntimeError(
                f"No model specified and failed to auto-detect from {base_url}/models: {e}"
            ) from e
        raise RuntimeError(f"No models available at {base_url}/models. Load or specify a model first.")

    @staticmethod
    def _run_api_post_unload_hook(hook: str, base_url: str, model_name: str) -> None:
        if hook == "lms_unload_all":
            lms_exe = shutil.which("lms")
            if not lms_exe:
                candidate = Path.home() / ".lmstudio" / "bin" / "lms.exe"
                if candidate.is_file():
                    lms_exe = str(candidate)
            if lms_exe:
                try:
                    subprocess.run([lms_exe, "unload", "--all"], capture_output=True, timeout=20, check=False)
                except Exception as e:
                    logger.warning("[XCN LLM] lms unload failed: %s", e)
        elif hook == "ollama_keep_alive_0" and model_name:
            root = base_url[:-3] if base_url.endswith("/v1") else base_url
            try:
                req = urllib.request.Request(
                    f"{root}/api/generate",
                    data=json.dumps({"model": model_name, "keep_alive": 0}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10):
                    pass
            except Exception:
                pass

    def test_profile(self, profile: Dict[str, Any]) -> Dict[str, Any]:
        """Lightweight connectivity / model availability verification without heavy inference."""
        provider = normalize_llm_provider(profile.get("provider"))
        if provider == "llama_server":
            info = self._resolve_local_model_info(profile, "gguf")
            binary_path, source = self.config_manager.resolve_llama_server_binary()
            ver = "ready"
            try:
                exe_prefix, cwd, env = _exe_launch_spec(binary_path)
                run_kwargs: Dict[str, Any] = {
                    "capture_output": True,
                    "text": True,
                    "encoding": "utf-8",
                    "errors": "replace",
                    "timeout": 5,
                    "cwd": cwd,
                    "env": env,
                    "check": False,
                }
                if os.name == "nt":
                    run_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                proc = subprocess.run([*exe_prefix, "--version"], **run_kwargs)
                combined = (proc.stdout or proc.stderr or "").strip().splitlines()
                if combined:
                    ver = combined[0].strip()[:80]
            except Exception:
                ver = "ready"
            warm = self.lifecycle.is_ram_warm(info["path"])
            return {
                "ok": True,
                "message": (
                    f"Ready: {info['name']} (llama-server {ver}, "
                    f"vision={'ON' if info['supports_vision'] else 'OFF'}, "
                    f"RAM={'已预热' if warm else '未预热'})"
                ),
                "model": info,
                "llama_server": {"path": binary_path, "source": source, "version": ver},
            }
        if provider == "transformers_local":
            info = self._resolve_local_model_info(profile, "transformers")
            return {"ok": True, "message": f"Ready: {info['name']} (Transformers local folder)", "model": info}
        if provider == "openai_api":
            base_url = str(profile.get("base_url") or "").rstrip("/")
            headers = {"Content-Type": "application/json"}
            if profile.get("api_key"):
                headers["Authorization"] = f"Bearer {profile['api_key']}"
            req = urllib.request.Request(f"{base_url}/models", headers=headers, method="GET")
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("id") for m in (data.get("data") or []) if isinstance(m, dict)]
            return {
                "ok": True,
                "message": f"Connected to {base_url} ({len(models)} models discovered)",
                "models": models[:30],
            }
        raise ValueError(f"Unknown provider: {provider}")


_default_llm: Optional[LLMEngine] = None


def get_llm_engine() -> LLMEngine:
    global _default_llm
    if _default_llm is None:
        _default_llm = LLMEngine()
    return _default_llm
