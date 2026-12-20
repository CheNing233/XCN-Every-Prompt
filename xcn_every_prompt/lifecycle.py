"""Unified 3-tier (Cold L0 / RAM Warm L1 / VRAM Hot L2) model lifecycle & VRAM management."""

from __future__ import annotations

import ctypes
import gc
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("xcn_every_prompt.lifecycle")


def _get_comfy_mm():
    try:
        import comfy.model_management as mm  # type: ignore

        return mm
    except Exception:
        return None


def _get_torch():
    try:
        import torch  # type: ignore

        return torch
    except Exception:
        return None


def get_ram_info() -> Dict[str, Any]:
    """Query host physical RAM stats without third-party dependencies."""
    if os.name == "nt":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_mb = round(stat.ullTotalPhys / (1024 * 1024))
                avail_mb = round(stat.ullAvailPhys / (1024 * 1024))
                used_mb = max(0, total_mb - avail_mb)
                return {
                    "total_mb": total_mb,
                    "available_mb": avail_mb,
                    "used_mb": used_mb,
                    "used_percent": int(stat.dwMemoryLoad),
                }
        except Exception as e:
            logger.debug("GlobalMemoryStatusEx failed: %s", e)
    else:
        try:
            meminfo: Dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if ":" not in line:
                        continue
                    k, v = line.split(":", 1)
                    parts = v.strip().split()
                    if parts and parts[0].isdigit():
                        meminfo[k.strip()] = int(parts[0])
            total_kb = meminfo.get("MemTotal", 0)
            avail_kb = meminfo.get("MemAvailable", meminfo.get("MemFree", 0))
            if total_kb > 0:
                total_mb = round(total_kb / 1024)
                avail_mb = round(avail_kb / 1024)
                used_mb = max(0, total_mb - avail_mb)
                return {
                    "total_mb": total_mb,
                    "available_mb": avail_mb,
                    "used_mb": used_mb,
                    "used_percent": round(used_mb * 100 / max(1, total_mb)),
                }
        except Exception as e:
            logger.debug("Reading /proc/meminfo failed: %s", e)

    return {
        "total_mb": 0,
        "available_mb": 0,
        "used_mb": 0,
        "used_percent": 0,
    }


def get_vram_info() -> Dict[str, Any]:
    """Query current GPU VRAM stats safely (returns zeros if no CUDA GPU)."""
    torch = _get_torch()
    if torch is not None and torch.cuda.is_available():
        try:
            free_b, total_b = torch.cuda.mem_get_info()
            allocated_b = torch.cuda.memory_allocated()
            reserved_b = torch.cuda.memory_reserved()
            return {
                "cuda_available": True,
                "device_name": torch.cuda.get_device_name(0),
                "total_mb": round(total_b / (1024 * 1024)),
                "free_mb": round(free_b / (1024 * 1024)),
                "used_mb": round((total_b - free_b) / (1024 * 1024)),
                "torch_allocated_mb": round(allocated_b / (1024 * 1024)),
                "torch_reserved_mb": round(reserved_b / (1024 * 1024)),
            }
        except Exception as e:
            logger.debug("Failed to query CUDA mem_get_info: %s", e)
    return {
        "cuda_available": False,
        "device_name": "CPU",
        "total_mb": 0,
        "free_mb": 0,
        "used_mb": 0,
        "torch_allocated_mb": 0,
        "torch_reserved_mb": 0,
    }


def free_cuda_memory(*, unload_comfy_models: bool = False) -> None:
    """Reclaim Python/PyTorch/ComfyUI CUDA memory deterministically without redundant GC/sync passes."""
    mm = _get_comfy_mm()
    if unload_comfy_models and mm is not None:
        try:
            fn = getattr(mm, "_xcn_orig_unload_all_models", mm.unload_all_models)
            fn()
        except Exception as e:
            logger.warning("ComfyUI unload_all_models failed: %s", e)

    torch = _get_torch()
    if mm is not None:
        if unload_comfy_models:
            gc.collect()
            try:
                # ComfyUI's soft_empty_cache already calls torch.cuda.empty_cache() + ipc_collect(),
                # and third-party ComfyUI plugins may also wrap it with GC; avoid calling both back-to-back.
                mm.soft_empty_cache()
            except Exception:
                pass
        elif torch is not None and torch.cuda.is_available():
            try:
                if torch.cuda.memory_reserved() > 0:
                    torch.cuda.empty_cache()
            except Exception:
                pass
        return

    gc.collect()
    if torch is not None and torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
        except Exception:
            pass


class ModelLifecycleManager:
    """Central 3-tier serial arbiter ensuring at most ONE local heavy model occupies VRAM at a time.

    Tiers:
    - L0 (`unloaded`): 0 MB VRAM, no warm RAM cache.
    - L1 (`ram_warm`): 0 MB VRAM; GGUF weights pre-warmed in OS Standby RAM Page Cache (or HF tensors on CPU RAM).
    - L2 (`vram_hot` / `running`): Persistent worker or in-process model hot in VRAM for 0ms reload across chat turns.

    Before any ComfyUI diffusion model loads (`mm.load_models_gpu`), when switching slots (e.g. LLM <-> WD14),
    after idle TTL expires, or on manual unload, L2 VRAM is evicted deterministically to 0 MB while keeping L1 warm.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._exec_lock = threading.Lock()
        self._exec_owner_tid: Optional[int] = None
        self._unloaders: Dict[str, Callable[[], None]] = {}
        self._vram_evictors: Dict[str, Callable[[], None]] = {}
        self._ram_warm_models: Dict[str, Dict[str, Any]] = {}
        self._active_slot: Optional[str] = None
        self._active_model: str = ""
        self._state: str = "idle"
        self._last_event: str = "ready"
        self._last_updated: float = time.time()
        self._idle_deadline: float = 0.0
        self._idle_timer: Optional[threading.Timer] = None
        self._idle_gen: int = 0
        self._comfy_hook_installed: bool = False

    def _cancel_idle_timer_locked(self) -> None:
        self._idle_gen += 1
        self._idle_deadline = 0.0
        if self._idle_timer is not None:
            try:
                self._idle_timer.cancel()
            except Exception:
                pass
            self._idle_timer = None

    def _schedule_idle_eviction_locked(self, slot: str, keep_alive_sec: float) -> None:
        self._cancel_idle_timer_locked()
        if keep_alive_sec <= 0:
            return
        gen = self._idle_gen
        self._idle_deadline = time.time() + float(keep_alive_sec)

        def _fire() -> None:
            self._on_idle_timeout(gen, slot)

        timer = threading.Timer(float(keep_alive_sec), _fire)
        timer.daemon = True
        timer.name = f"xcn-vram-ttl-{slot}"
        self._idle_timer = timer
        timer.start()

    def _on_idle_timeout(self, gen: int, slot: str) -> None:
        acquired = self._exec_lock.acquire(blocking=False)
        if not acquired:
            return
        self._exec_owner_tid = threading.get_ident()
        try:
            with self._lock:
                if gen != self._idle_gen or self._state != "cached" or self._active_slot != slot:
                    return
                self._evict_slot_vram_locked(slot)
                free_cuda_memory(unload_comfy_models=False)
                self._active_slot = None
                self._active_model = ""
                self._state = "idle"
                self._idle_deadline = 0.0
                self._idle_timer = None
                self._last_event = f"idle_evicted:{slot}"
                self._last_updated = time.time()
                logger.info("[XCN Lifecycle] Idle TTL expired -> evicted '%s' from VRAM to 0 MB (RAM L1 warm preserved).", slot)
        finally:
            self._exec_owner_tid = None
            self._exec_lock.release()

    def _evict_slot_vram_locked(self, slot: str) -> None:
        evictor = self._vram_evictors.get(slot) or self._unloaders.get(slot)
        if evictor is not None:
            try:
                evictor()
            except Exception as e:
                logger.warning("Error evicting VRAM for slot '%s': %s", slot, e)

    @staticmethod
    def _should_evict_for_comfy() -> bool:
        try:
            from .config import get_config_manager

            vram_cfg = get_config_manager().get().get("vram", {})
            return bool(vram_cfg.get("unload_before_comfy_queue", True))
        except Exception:
            return True

    def _evict_all_slots_for_comfy_locked(self) -> bool:
        with self._lock:
            if self._state != "cached" and self._active_slot is None:
                return False
            self._cancel_idle_timer_locked()
            for slot in list(set(self._vram_evictors.keys()) | set(self._unloaders.keys())):
                self._evict_slot_vram_locked(slot)
            free_cuda_memory(unload_comfy_models=False)
            self._active_slot = None
            self._active_model = ""
            self._state = "idle"
            self._last_event = "evicted_for_comfy"
            self._last_updated = time.time()
            logger.info("[XCN Lifecycle] Auto-evicted L2 VRAM model before ComfyUI GPU allocation (0 MB residual).")
            return True

    def install_comfy_hook(self) -> None:
        """Hook ComfyUI's unload_all_models & load_models_gpu so ComfyUI diffusion never competes for VRAM."""
        with self._lock:
            if self._comfy_hook_installed:
                return
            mm = _get_comfy_mm()
            if mm is None:
                return
            if not hasattr(mm, "_xcn_orig_unload_all_models"):
                orig = mm.unload_all_models
                mm._xcn_orig_unload_all_models = orig

                def _wrapped_unload_all_models(*args, **kwargs):
                    if self._exec_owner_tid != threading.get_ident():
                        self.unload_all(include_comfy=False, clear_ram=True)
                    return orig(*args, **kwargs)

                mm.unload_all_models = _wrapped_unload_all_models
                logger.info("[XCN Every Prompt] Registered ComfyUI unload_all_models VRAM cleanup hook.")

            if hasattr(mm, "load_models_gpu") and not hasattr(mm, "_xcn_orig_load_models_gpu"):
                orig_load = mm.load_models_gpu
                mm._xcn_orig_load_models_gpu = orig_load

                def _wrapped_load_models_gpu(*args, **kwargs):
                    if not self._should_evict_for_comfy():
                        return orig_load(*args, **kwargs)
                    cur_tid = threading.get_ident()
                    if self._exec_owner_tid == cur_tid:
                        # Re-entrant call on the same thread already holding the execution lock
                        return orig_load(*args, **kwargs)
                    # Serialize with any active local LLM/WD14 execution so ComfyUI never OOMs alongside it
                    self._exec_lock.acquire()
                    self._exec_owner_tid = cur_tid
                    try:
                        self._evict_all_slots_for_comfy_locked()
                        return orig_load(*args, **kwargs)
                    finally:
                        self._exec_owner_tid = None
                        self._exec_lock.release()

                mm.load_models_gpu = _wrapped_load_models_gpu
                logger.info("[XCN Every Prompt] Registered ComfyUI load_models_gpu auto-eviction hook.")

            self._comfy_hook_installed = True

    def register_unloader(self, slot: str, callback: Callable[[], None]) -> None:
        with self._lock:
            self._unloaders[slot] = callback

    def register_vram_evictor(self, slot: str, callback: Callable[[], None]) -> None:
        with self._lock:
            self._vram_evictors[slot] = callback

    def mark_ram_warm(self, model_path: str, name: str, size_mb: float) -> None:
        key = str(model_path or "").strip()
        if not key:
            return
        with self._lock:
            self._ram_warm_models[key.casefold()] = {
                "path": key,
                "name": name or Path(key).name,
                "size_mb": round(float(size_mb), 1),
                "warmed_at": round(time.time(), 3),
            }
            self._last_updated = time.time()

    def clear_ram_warm(self, model_path: Optional[str] = None) -> None:
        with self._lock:
            if model_path is None:
                self._ram_warm_models.clear()
            else:
                self._ram_warm_models.pop(str(model_path).strip().casefold(), None)
            self._last_updated = time.time()

    def is_ram_warm(self, model_path: str, *, max_age_sec: float = 1800.0) -> bool:
        key = str(model_path or "").strip().casefold()
        if not key:
            return False
        with self._lock:
            entry = self._ram_warm_models.get(key)
            if not entry:
                return False
            if (time.time() - float(entry.get("warmed_at", 0.0))) > max_age_sec:
                self._ram_warm_models.pop(key, None)
                return False
            return True

    def list_ram_warm(self) -> List[Dict[str, Any]]:
        now = time.time()
        out: List[Dict[str, Any]] = []
        with self._lock:
            stale: List[str] = []
            for key, entry in self._ram_warm_models.items():
                if (now - float(entry.get("warmed_at", 0.0))) > 1800.0:
                    stale.append(key)
                    continue
                out.append(dict(entry))
            for k in stale:
                self._ram_warm_models.pop(k, None)
        out.sort(key=lambda item: float(item.get("warmed_at", 0.0)), reverse=True)
        return out

    def acquire(
        self,
        slot: str,
        model_label: str,
        *,
        free_comfy_vram: bool = True,
        cancel_event: Optional[threading.Event] = None,
        before_free: Optional[Callable[[], None]] = None,
    ) -> bool:
        """Acquire exclusive local-model execution slot, unloading any competing models first."""
        while True:
            if cancel_event is not None and cancel_event.is_set():
                return False
            if self._exec_lock.acquire(timeout=0.1):
                break
        self._exec_owner_tid = threading.get_ident()
        try:
            with self._lock:
                self._cancel_idle_timer_locked()
                already_hot_same_slot = self._state == "cached" and self._active_slot == slot

                # Unload every OTHER registered slot first so WD14 and LLM never overlap in VRAM
                for other_slot in list(self._unloaders.keys()):
                    if other_slot != slot:
                        self._evict_slot_vram_locked(other_slot)

                if not already_hot_same_slot:
                    if before_free and free_comfy_vram:
                        before_free()
                    free_cuda_memory(unload_comfy_models=free_comfy_vram)

                self._active_slot = slot
                self._active_model = model_label
                self._state = "running"
                self._last_event = f"acquired:{slot}:{model_label}"
                self._last_updated = time.time()
                return True
        except Exception:
            self._exec_owner_tid = None
            self._exec_lock.release()
            raise

    def release(
        self,
        slot: str,
        *,
        unload_slot: bool = True,
        keep_alive_sec: float = 0.0,
    ) -> None:
        """Release only the caller's execution slot, optionally retaining the hot model."""
        if self._exec_owner_tid != threading.get_ident():
            raise RuntimeError("Local model execution slot is owned by a different thread")
        try:
            with self._lock:
                if unload_slot:
                    self._cancel_idle_timer_locked()
                    self._evict_slot_vram_locked(slot)
                    free_cuda_memory(unload_comfy_models=False)
                    if self._active_slot == slot:
                        self._active_slot = None
                        self._active_model = ""
                    self._state = "idle"
                    self._last_event = f"unloaded:{slot}"
                else:
                    self._state = "cached"
                    self._last_event = f"kept:{slot}"
                    if keep_alive_sec > 0:
                        self._schedule_idle_eviction_locked(slot, keep_alive_sec)
                self._last_updated = time.time()
        finally:
            self._exec_owner_tid = None
            self._exec_lock.release()

    def evict_vram_for_comfy(self, *, blocking: bool = False) -> bool:
        """Evict cached L2 VRAM before ComfyUI loads diffusion/CLIP/VAE onto GPU."""
        cur_tid = threading.get_ident()
        if self._exec_owner_tid == cur_tid:
            return False
        if not self._exec_lock.acquire(blocking=blocking):
            return False
        self._exec_owner_tid = cur_tid
        try:
            return self._evict_all_slots_for_comfy_locked()
        finally:
            self._exec_owner_tid = None
            self._exec_lock.release()

    def evict_vram_to_ram(self, *, slot: Optional[str] = None, include_comfy: bool = False) -> Dict[str, Any]:
        """Evict L2 VRAM cleanly to 0 MB while preserving L1 RAM warm cache."""
        self._exec_lock.acquire()
        self._exec_owner_tid = threading.get_ident()
        try:
            with self._lock:
                self._cancel_idle_timer_locked()
                targets = [slot] if slot else list(set(self._vram_evictors.keys()) | set(self._unloaders.keys()))
                for target_slot in targets:
                    self._evict_slot_vram_locked(target_slot)
                free_cuda_memory(unload_comfy_models=include_comfy)
                if slot is None or self._active_slot == slot:
                    self._active_slot = None
                    self._active_model = ""
                    self._state = "idle"
                self._last_event = f"evicted_to_ram:{slot or 'all'}"
                self._last_updated = time.time()
                return self.status()
        finally:
            self._exec_owner_tid = None
            self._exec_lock.release()

    def unload_all(self, *, include_comfy: bool = True, clear_ram: bool = False) -> Dict[str, Any]:
        """Force-unload every model managed by this plugin (and optionally ComfyUI models / RAM cache)."""
        self._exec_lock.acquire()
        self._exec_owner_tid = threading.get_ident()
        try:
            with self._lock:
                self._cancel_idle_timer_locked()
                for slot, unloader in list(self._unloaders.items()):
                    try:
                        if clear_ram or slot not in self._vram_evictors:
                            unloader()
                        else:
                            self._vram_evictors[slot]()
                    except Exception as e:
                        logger.warning("Error unloading slot '%s': %s", slot, e)
                if clear_ram:
                    self._ram_warm_models.clear()
                free_cuda_memory(unload_comfy_models=include_comfy)
                self._active_slot = None
                self._active_model = ""
                self._state = "idle"
                self._last_event = "unload_all_ram" if clear_ram else "unload_all"
                self._last_updated = time.time()
                return self.status()
        finally:
            self._exec_owner_tid = None
            self._exec_lock.release()

    def status(self) -> Dict[str, Any]:
        with self._lock:
            warm_list = self.list_ram_warm()
            if self._state == "running":
                tier = "running"
            elif self._state == "cached":
                tier = "vram_hot"
            elif warm_list:
                tier = "ram_warm"
            else:
                tier = "unloaded"
            idle_rem: Optional[int] = None
            if self._state == "cached" and self._idle_deadline > 0:
                idle_rem = max(0, round(self._idle_deadline - time.time()))
            return {
                "state": self._state,
                "tier": tier,
                "active_slot": self._active_slot,
                "active_model": self._active_model,
                "last_event": self._last_event,
                "last_updated": self._last_updated,
                "idle_remaining_sec": idle_rem,
                "ram_warm_models": warm_list,
                "vram": get_vram_info(),
                "ram": get_ram_info(),
            }


_default_lifecycle: Optional[ModelLifecycleManager] = None


def get_lifecycle_manager() -> ModelLifecycleManager:
    global _default_lifecycle
    if _default_lifecycle is None:
        _default_lifecycle = ModelLifecycleManager()
        _default_lifecycle.install_comfy_hook()
    return _default_lifecycle
