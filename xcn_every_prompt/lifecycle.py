"""Unified serial model lifecycle & VRAM management for WD14 Tagger and Local LLM/VLM."""

from __future__ import annotations

import gc
import logging
import threading
import time
from typing import Any, Callable, Dict, Optional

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
    """Reclaim Python/PyTorch/ComfyUI CUDA memory deterministically."""
    if unload_comfy_models:
        mm = _get_comfy_mm()
        if mm is not None:
            try:
                # Call underlying ComfyUI unload without recursing into our own hook
                fn = getattr(mm, "_xcn_orig_unload_all_models", mm.unload_all_models)
                fn()
            except Exception as e:
                logger.warning("ComfyUI unload_all_models failed: %s", e)
    gc.collect()
    torch = _get_torch()
    if torch is not None and torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
        except Exception:
            pass
    mm = _get_comfy_mm()
    if mm is not None:
        try:
            mm.soft_empty_cache()
        except Exception:
            pass


class ModelLifecycleManager:
    """Central serial arbiter ensuring at most ONE local heavy model occupies VRAM at a time.

    Both WD14 Tagger and local LLM/VLM engines register their unload callbacks here.
    Before any slot is acquired, all other slots (and optionally ComfyUI diffusion models)
    are cleanly released. After inference, `release()` guarantees full VRAM return before
    ComfyUI proceeds to CLIPTextEncode / UNET / KSampler.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._exec_lock = threading.Lock()
        self._unloaders: Dict[str, Callable[[], None]] = {}
        self._active_slot: Optional[str] = None
        self._active_model: str = ""
        self._state: str = "idle"
        self._last_event: str = "ready"
        self._last_updated: float = time.time()
        self._comfy_hook_installed: bool = False

    def install_comfy_hook(self) -> None:
        """Hook ComfyUI's unload_all_models so ComfyUI's Free Memory button cleans our models too."""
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
                    self.unload_all(include_comfy=False)
                    return orig(*args, **kwargs)

                mm.unload_all_models = _wrapped_unload_all_models
                logger.info("[XCN Every Prompt] Registered ComfyUI VRAM cleanup hook.")
            self._comfy_hook_installed = True

    def register_unloader(self, slot: str, callback: Callable[[], None]) -> None:
        with self._lock:
            self._unloaders[slot] = callback

    def acquire(
        self,
        slot: str,
        model_label: str,
        *,
        free_comfy_vram: bool = True,
    ) -> None:
        """Acquire exclusive local-model execution slot, unloading any competing models first."""
        self._exec_lock.acquire()
        try:
            with self._lock:
                # Unload every OTHER registered slot first so WD14 and LLM never overlap in VRAM
                for other_slot, unloader in list(self._unloaders.items()):
                    if other_slot != slot:
                        try:
                            unloader()
                        except Exception as e:
                            logger.warning("Failed unloading slot '%s': %s", other_slot, e)

                if free_comfy_vram:
                    free_cuda_memory(unload_comfy_models=True)
                else:
                    free_cuda_memory(unload_comfy_models=False)

                self._active_slot = slot
                self._active_model = model_label
                self._state = "running"
                self._last_event = f"acquired:{slot}:{model_label}"
                self._last_updated = time.time()
        except Exception:
            self._exec_lock.release()
            raise

    def release(self, slot: str, *, unload_slot: bool = True) -> None:
        """Release the execution slot and (when unload_slot=True) purge VRAM immediately."""
        try:
            with self._lock:
                if unload_slot and slot in self._unloaders:
                    try:
                        self._unloaders[slot]()
                    except Exception as e:
                        logger.warning("Error while unloading slot '%s': %s", slot, e)
                    free_cuda_memory(unload_comfy_models=False)
                    if self._active_slot == slot:
                        self._active_slot = None
                        self._active_model = ""
                    self._state = "idle"
                    self._last_event = f"unloaded:{slot}"
                else:
                    self._state = "cached"
                    self._last_event = f"kept:{slot}"
                self._last_updated = time.time()
        finally:
            if self._exec_lock.locked():
                try:
                    self._exec_lock.release()
                except RuntimeError:
                    pass

    def unload_all(self, *, include_comfy: bool = True) -> Dict[str, Any]:
        """Force-unload every model managed by this plugin (and optionally ComfyUI models)."""
        with self._exec_lock, self._lock:
            for slot, unloader in list(self._unloaders.items()):
                try:
                    unloader()
                except Exception as e:
                    logger.warning("Error unloading slot '%s': %s", slot, e)
            free_cuda_memory(unload_comfy_models=include_comfy)
            self._active_slot = None
            self._active_model = ""
            self._state = "idle"
            self._last_event = "unload_all"
            self._last_updated = time.time()
            return self.status()

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "state": self._state,
                "active_slot": self._active_slot,
                "active_model": self._active_model,
                "last_event": self._last_event,
                "last_updated": self._last_updated,
                "vram": get_vram_info(),
            }


_default_lifecycle: Optional[ModelLifecycleManager] = None


def get_lifecycle_manager() -> ModelLifecycleManager:
    global _default_lifecycle
    if _default_lifecycle is None:
        _default_lifecycle = ModelLifecycleManager()
        _default_lifecycle.install_comfy_hook()
    return _default_lifecycle
