"""Unified LLM / VLM Engine supporting persistent streaming GGUF workers,
cached in-process GGUF, local HuggingFace Transformers (with CPU RAM <-> CUDA swap),
and OpenAI-compatible streaming APIs (LM Studio / Ollama / Remote).

Integrated with the 3-tier ModelLifecycleManager (L0 Cold / L1 RAM Warm / L2 VRAM Hot)
so multi-turn chatting gets 0ms reload while ComfyUI diffusion always gets 0 MB residual VRAM.
"""

from __future__ import annotations

import atexit
import base64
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
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..config import ConfigManager, DEFAULT_TASK_PROMPTS, get_config_manager
from ..lifecycle import ModelLifecycleManager, get_lifecycle_manager, get_ram_info
from ..prompt_ops import ThinkingStreamParser, strip_thinking_tags

logger = logging.getLogger("xcn_every_prompt.llm")

WORKER_SCRIPT = Path(__file__).resolve().parent / "llm_worker.py"
_PREFETCH_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MB sequential read buffer (zero per-chunk heap churn)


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


class _StartupCancelledError(Exception):
    """Internal signal when user cancels before persistent GGUF worker completes startup."""


class _PersistentGGUFWorker:
    """Long-lived GGUF subprocess daemon speaking NDJSON over stdin/stdout.

    - Keeps the loaded GGUF + mmproj + KV cache HOT in VRAM across consecutive chat turns (0 ms reload).
    - Streams token deltas in real time and supports mid-generation cancellation.
    - On `shutdown()`, the OS reclaims 100% of CUDA context + weight VRAM (true 0 MB residual).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._event_q: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
        self._stderr_tail: deque[str] = deque(maxlen=40)
        self._stdout_thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None

    def is_alive(self) -> bool:
        proc = self._proc
        return proc is not None and proc.poll() is None

    def _drain_stdout(self, proc: subprocess.Popen, event_q: "queue.Queue[Optional[Dict[str, Any]]]") -> None:
        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        event_q.put(obj)
                except Exception:
                    # Non-JSON line leaked by native code; log to stderr tail without breaking stream
                    self._stderr_tail.append(line[:240])
        except Exception:
            pass
        finally:
            event_q.put(None)

    def _drain_stderr(self, proc: subprocess.Popen) -> None:
        try:
            assert proc.stderr is not None
            for raw_line in proc.stderr:
                line = raw_line.rstrip()
                if line:
                    self._stderr_tail.append(line[:300])
        except Exception:
            pass

    def _ensure_started_locked(self, cancel_event: Optional[threading.Event] = None) -> None:
        if self.is_alive():
            return
        self._shutdown_locked()
        self._stderr_tail.clear()
        event_q: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
        self._event_q = event_q

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        cmd = [sys.executable, "-u", str(WORKER_SCRIPT), "--serve"]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        self._proc = proc
        self._stdout_thread = threading.Thread(
            target=self._drain_stdout, args=(proc, event_q), name="xcn-gguf-stdout", daemon=True
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, args=(proc,), name="xcn-gguf-stderr", daemon=True
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

        # Wait for ready handshake
        deadline = time.monotonic() + 25.0
        while True:
            if _is_comfy_interrupted():
                self._shutdown_locked()
                _raise_comfy_interrupted()
            if cancel_event is not None and cancel_event.is_set():
                self._shutdown_locked()
                raise _StartupCancelledError()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                tail = " | ".join(list(self._stderr_tail)[-6:])
                self._shutdown_locked()
                raise RuntimeError(f"Persistent GGUF worker timed out during startup. {tail}")
            try:
                ev = event_q.get(timeout=min(0.1, remaining))
            except queue.Empty:
                if proc.poll() is not None:
                    tail = " | ".join(list(self._stderr_tail)[-6:])
                    self._shutdown_locked()
                    raise RuntimeError(
                        f"Persistent GGUF worker exited during startup (code {proc.returncode}). {tail}"
                    )
                continue
            if ev is None:
                tail = " | ".join(list(self._stderr_tail)[-6:])
                rc = proc.poll()
                self._shutdown_locked()
                raise RuntimeError(f"Persistent GGUF worker closed stdout unexpectedly (code {rc}). {tail}")
            if ev.get("type") == "ready":
                return

    def _send_locked(self, obj: Dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise RuntimeError("Persistent GGUF worker is not running")
        proc.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
        proc.stdin.flush()

    def _drain_stale_events_locked(self) -> None:
        while True:
            try:
                self._event_q.get_nowait()
            except queue.Empty:
                break

    def request(
        self,
        cmd: str,
        payload: Dict[str, Any],
        *,
        timeout_sec: int = 180,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            try:
                self._ensure_started_locked(cancel_event=cancel_event)
            except _StartupCancelledError:
                return {"ok": True, "text": "", "cancelled": True, "load_ms": 0, "gen_ms": 0}
            self._drain_stale_events_locked()
            req_id = uuid.uuid4().hex[:12]
            self._send_locked({"cmd": cmd, "req_id": req_id, "payload": payload})

            deadline = time.monotonic() + max(5.0, float(timeout_sec))
            cancel_sent = False
            cancel_grace_deadline: Optional[float] = None

            while True:
                if _is_comfy_interrupted():
                    try:
                        self._send_locked({"cmd": "cancel", "req_id": req_id})
                    except Exception:
                        pass
                    self._shutdown_locked()
                    _raise_comfy_interrupted()

                if cancel_event is not None and cancel_event.is_set() and not cancel_sent:
                    cancel_sent = True
                    cancel_grace_deadline = time.monotonic() + 4.0
                    try:
                        self._send_locked({"cmd": "cancel", "req_id": req_id})
                    except Exception:
                        pass

                now = time.monotonic()
                if cancel_grace_deadline is not None and now >= cancel_grace_deadline:
                    # Worker is stuck inside C++ prefill/load and could not stop promptly -> kill cleanly
                    self._shutdown_locked()
                    return {
                        "ok": True,
                        "text": "",
                        "reasoning": "",
                        "used_vision": False,
                        "model": Path(str(payload.get("model_path") or "")).name,
                        "usage": {},
                        "cancelled": True,
                    }

                remaining = deadline - now
                if remaining <= 0:
                    self._shutdown_locked()
                    raise TimeoutError(f"Local GGUF worker timed out after {timeout_sec}s")

                try:
                    ev = self._event_q.get(timeout=min(0.15, remaining))
                except queue.Empty:
                    if not self.is_alive():
                        rc = self._proc.returncode if self._proc else -1
                        tail = " | ".join(list(self._stderr_tail)[-8:])
                        self._shutdown_locked()
                        raise RuntimeError(f"Local GGUF worker crashed (code {rc}). {tail}")
                    continue

                if ev is None:
                    rc = self._proc.returncode if self._proc else -1
                    tail = " | ".join(list(self._stderr_tail)[-8:])
                    self._shutdown_locked()
                    raise RuntimeError(f"Local GGUF worker exited unexpectedly (code {rc}). {tail}")

                ev_req = ev.get("req_id")
                if ev_req is not None and ev_req != req_id:
                    continue

                etype = ev.get("type")
                if etype in ("stage", "delta"):
                    if on_event is not None:
                        on_event(ev)
                    continue
                if etype == "done":
                    return ev
                if etype == "loaded":
                    return ev
                if etype == "unloaded":
                    return ev
                if etype == "error":
                    raise RuntimeError(f"Local GGUF inference error: {ev.get('error', 'unknown error')}")

    def _shutdown_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass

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
        self._gguf_worker = _PersistentGGUFWorker()
        self._inproc_runner: Any = None
        self._inproc_lock = threading.Lock()
        self._hf_model: Any = None
        self._hf_tokenizer: Any = None
        self._hf_key: Any = None
        self._hf_on_gpu: bool = False
        self.lifecycle.register_unloader(self.SLOT_NAME, self.unload)
        self.lifecycle.register_vram_evictor(self.SLOT_NAME, self.evict_vram_to_ram)
        atexit.register(self._gguf_worker.shutdown)

    def _evict_other_providers_vram(self, target_provider: str) -> None:
        """Ensure switching between GGUF subprocess / in-process / HF never overlaps two models in VRAM."""
        if target_provider != "llama_cpp_subprocess":
            self._gguf_worker.shutdown()
        if target_provider != "llama_cpp_inprocess":
            with self._inproc_lock:
                if self._inproc_runner is not None:
                    try:
                        self._inproc_runner.unload()
                    except Exception:
                        pass
                    self._inproc_runner = None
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
        if provider == "llama_cpp_subprocess":
            return self._gguf_worker.is_alive()
        if provider == "llama_cpp_inprocess":
            with self._inproc_lock:
                return self._inproc_runner is not None
        if provider == "transformers_local":
            return self._hf_model is not None and self._hf_on_gpu
        return False

    def evict_vram_to_ram(self) -> None:
        """Release 100% of GPU VRAM (0 MB residual) while keeping L1 RAM warm cache intact."""
        self._gguf_worker.shutdown()
        with self._inproc_lock:
            if self._inproc_runner is not None:
                try:
                    self._inproc_runner.unload()
                except Exception:
                    pass
                self._inproc_runner = None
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
        self._gguf_worker.shutdown()
        with self._inproc_lock:
            if self._inproc_runner is not None:
                try:
                    self._inproc_runner.unload()
                except Exception:
                    pass
                self._inproc_runner = None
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
        discovered = self.config_manager.discover_llm_models()

        if configured_path:
            p = Path(configured_path)
            if p.exists():
                mmproj = configured_mmproj
                if not mmproj and p.is_file():
                    for m in discovered:
                        if Path(m["path"]).resolve() == p.resolve():
                            mmproj = str(m.get("mmproj_path") or "")
                            break
                return {
                    "name": p.name,
                    "path": str(p.resolve()),
                    "mmproj_path": mmproj,
                    "supports_vision": bool(mmproj and Path(mmproj).is_file()),
                    "format": "transformers" if p.is_dir() else "gguf",
                }
            for m in discovered:
                if configured_path.casefold() in (m["name"].casefold(), m["rel_name"].casefold()):
                    res = dict(m)
                    if configured_mmproj:
                        res["mmproj_path"] = configured_mmproj
                        res["supports_vision"] = Path(configured_mmproj).is_file()
                    return res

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
        provider = str(profile.get("provider", "llama_cpp_subprocess"))
        if provider == "openai_api":
            return bool(profile.get("supports_vision", True))
        if provider in ("llama_cpp_subprocess", "llama_cpp_inprocess"):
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

        if not force and self.lifecycle.is_ram_warm(str(p_main)):
            size_mb = round(p_main.stat().st_size / (1024 * 1024), 1)
            return {"warmed": True, "already_warm": True, "elapsed_ms": 0, "size_mb": size_mb}

        files = [p_main]
        if mmproj_path and Path(mmproj_path).is_file():
            files.append(Path(mmproj_path))

        total_bytes = sum(f.stat().st_size for f in files)
        total_mb = round(total_bytes / (1024 * 1024), 1)

        vcfg = self.config_manager.get().get("vram", {})
        reserve_mb = float(vcfg.get("ram_reserve_gb", 6.0)) * 1024.0
        ram = get_ram_info()
        avail_mb = float(ram.get("available_mb") or 0)
        if avail_mb > 0 and (avail_mb - total_mb) < reserve_mb:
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
                    n = fh.readinto(view)
                    if not n:
                        break

        elapsed_ms = round((time.perf_counter() - t0) * 1000)
        self.lifecycle.mark_ram_warm(str(p_main), p_main.name, total_mb)
        return {
            "warmed": True,
            "already_warm": False,
            "elapsed_ms": elapsed_ms,
            "size_mb": total_mb,
        }

    def _resolve_effective_mmap(
        self,
        profile: Dict[str, Any],
        info: Dict[str, Any],
        *,
        use_vision: bool,
        on_stream: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> bool:
        """Resolve optimal `use_mmap` flag and optionally pre-warm RAM on Windows to avoid 4KB cold page faults."""
        vcfg = self.config_manager.get().get("vram", {})
        allow_ram_warm = (
            bool(profile["preload_to_ram"])
            if profile.get("preload_to_ram") is not None
            else bool(vcfg.get("preload_to_ram", True))
        )
        raw_mmap = profile.get("use_mmap", "auto")
        mmproj = (info.get("mmproj_path") or "") if use_vision else ""

        if isinstance(raw_mmap, bool):
            if raw_mmap and allow_ram_warm and os.name == "nt" and not self.lifecycle.is_ram_warm(info["path"]):
                self.warm_model_to_ram(info["path"], mmproj, on_stream=on_stream, cancel_event=cancel_event)
            return raw_mmap

        # "auto" mode: on Windows, warm sequentially into OS Page Cache first, then mmap from warm RAM;
        # if RAM headroom is tight, fall back to use_mmap=False (linear C++ fread) to avoid 4KB cold page-fault stalls.
        if os.name == "nt":
            if self.lifecycle.is_ram_warm(info["path"]):
                return True
            if allow_ram_warm:
                warm_res = self.warm_model_to_ram(info["path"], mmproj, on_stream=on_stream, cancel_event=cancel_event)
                if warm_res.get("warmed"):
                    return True
            return False
        return True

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
        use_mmap: bool,
    ) -> Dict[str, Any]:
        n_ctx = int(profile.get("n_ctx", 4096))
        n_batch = int(profile.get("n_batch") or min(2048, max(512, n_ctx)))
        n_threads = int(profile.get("n_threads") or 0)
        return {
            "model_path": info["path"],
            "mmproj_path": info.get("mmproj_path") or "",
            "chat_handler": profile.get("chat_handler") or "auto",
            "image_paths": image_paths if info.get("supports_vision") else [],
            "history_messages": history_messages,
            "system_prompt": system_prompt,
            "user_text": user_text,
            "n_ctx": n_ctx,
            "n_gpu_layers": int(profile.get("n_gpu_layers", -1)),
            "n_batch": n_batch,
            "n_threads": n_threads,
            "flash_attn": bool(profile.get("flash_attn", True)),
            "use_mmap": bool(use_mmap),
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
        provider = str(prof.get("provider") or "llama_cpp_subprocess")
        norm_target = "vram" if str(target or "ram").strip().lower() == "vram" else "ram"

        if provider == "openai_api":
            return {
                "ok": True,
                "tier": "remote",
                "elapsed_ms": 0,
                "message": "外部 OpenAI 兼容 API 由远端或本地服务自行托管，无需本插件预热。",
                "lifecycle": self.lifecycle.status(),
            }

        if provider in ("llama_cpp_subprocess", "llama_cpp_inprocess"):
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

            # target == "vram": warm RAM then load into L2 VRAM hot worker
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
                use_mmap = self._resolve_effective_mmap(prof, info, use_vision=bool(info.get("supports_vision")))
                payload = self._build_gguf_payload(prof, info, "", "", [], [], None, use_mmap=use_mmap)
                payload["preload_vision"] = bool(info.get("supports_vision"))
                if provider == "llama_cpp_subprocess":
                    res = self._gguf_worker.request("load", payload, timeout_sec=int(prof.get("timeout_sec", 180)))
                    if not res.get("ok"):
                        raise RuntimeError(str(res.get("error") or "Local GGUF worker preload failed"))
                else:
                    from .llm_worker import LlamaSessionRunner

                    with self._inproc_lock:
                        if self._inproc_runner is None:
                            self._inproc_runner = LlamaSessionRunner()
                        was_cached, load_ms, _ = self._inproc_runner.ensure_loaded(payload)
                    res = {"ok": True, "cached_in_vram": was_cached, "load_ms": load_ms, "model": info["name"]}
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

        provider = str(profile.get("provider") or "llama_cpp_subprocess")
        vcfg = cfg.get("vram", {})
        free_comfy = bool(vcfg.get("free_comfy_vram_before_load", True))
        strip_think = bool(profile.get("strip_thinking", True))

        valid_images = [str(Path(p).resolve()) for p in (image_paths or []) if p and Path(p).is_file()]
        effective_task = (task or "auto").strip() or "auto"
        system_prompt = self.resolve_system_prompt(effective_task, custom_system_prompt, profile=profile)

        prompt_text = (user_text or "").strip()
        if not prompt_text and not valid_images:
            prompt_text = "Proceed." if system_prompt else ""

        is_local_vram = provider in ("llama_cpp_subprocess", "llama_cpp_inprocess", "transformers_local") or (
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
        if is_local_vram:
            self.lifecycle.acquire(self.SLOT_NAME, label, free_comfy_vram=free_comfy)
        succeeded = False
        try:
            if is_local_vram:
                self._evict_other_providers_vram(provider)
            hist_msgs = history_messages or []
            if provider == "llama_cpp_subprocess":
                raw = self._run_llama_subprocess(
                    profile, system_prompt, prompt_text, valid_images, hist_msgs, seed,
                    on_event=handle_raw_event, cancel_event=cancel_event,
                )
            elif provider == "llama_cpp_inprocess":
                raw = self._run_llama_inprocess(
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
            succeeded = True
            still_resident = (not unload_immediately) and is_local_vram and self._is_provider_resident_in_vram(provider)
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

    def _run_llama_subprocess(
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
        timeout_sec = int(profile.get("timeout_sec", 180))
        use_vision = bool(image_paths and info.get("supports_vision"))
        use_mmap = self._resolve_effective_mmap(
            profile, info, use_vision=use_vision, on_stream=on_event, cancel_event=cancel_event
        )
        payload = self._build_gguf_payload(
            profile, info, system_prompt, user_text, image_paths, history_messages, seed, use_mmap=use_mmap
        )
        result = self._gguf_worker.request(
            "generate",
            payload,
            timeout_sec=timeout_sec,
            on_event=on_event,
            cancel_event=cancel_event,
        )
        if not result.get("ok"):
            raise RuntimeError(f"Local GGUF inference error: {result.get('error', 'unknown error')}")
        try:
            size_mb = round(Path(info["path"]).stat().st_size / (1024 * 1024), 1)
            self.lifecycle.mark_ram_warm(info["path"], info["name"], size_mb)
        except OSError:
            pass
        return result

    def _run_llama_inprocess(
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
        from .llm_worker import LlamaSessionRunner

        info = self._resolve_local_model_info(profile, "gguf")
        use_vision = bool(image_paths and info.get("supports_vision"))
        use_mmap = self._resolve_effective_mmap(
            profile, info, use_vision=use_vision, on_stream=on_event, cancel_event=cancel_event
        )
        payload = self._build_gguf_payload(
            profile, info, system_prompt, user_text, image_paths, history_messages, seed, use_mmap=use_mmap
        )
        with self._inproc_lock:
            if self._inproc_runner is None:
                self._inproc_runner = LlamaSessionRunner()
            result = self._inproc_runner.generate(payload, on_event=on_event, cancel_event=cancel_event)
        if not result.get("ok"):
            raise RuntimeError(f"In-process GGUF error: {result.get('error', 'unknown error')}")
        try:
            size_mb = round(Path(info["path"]).stat().st_size / (1024 * 1024), 1)
            self.lifecycle.mark_ram_warm(info["path"], info["name"], size_mb)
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
        provider = str(profile.get("provider") or "llama_cpp_subprocess")
        if provider in ("llama_cpp_subprocess", "llama_cpp_inprocess"):
            info = self._resolve_local_model_info(profile, "gguf")
            try:
                import llama_cpp  # type: ignore

                ver = getattr(llama_cpp, "__version__", "installed")
            except ImportError as e:
                raise RuntimeError("llama-cpp-python is not installed in the ComfyUI Python environment.") from e
            warm = self.lifecycle.is_ram_warm(info["path"])
            return {
                "ok": True,
                "message": (
                    f"Ready: {info['name']} (llama-cpp-python {ver}, "
                    f"vision={'ON' if info['supports_vision'] else 'OFF'}, "
                    f"RAM={'已预热' if warm else '未预热'})"
                ),
                "model": info,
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
