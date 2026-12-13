"""GGUF LLM & VLM worker for llama-cpp-python supporting both:
1. Persistent NDJSON streaming daemon (`llm_worker.py --serve`):
   Keeps the model HOT in VRAM across consecutive chat turns (0 ms reload + KV cache reuse),
   streams token deltas over stdout NDJSON, supports mid-generation cancellation, and exits
   cleanly on `shutdown` for 100% OS-level CUDA VRAM reclamation (0 MB residual).
2. Legacy one-shot CLI (`llm_worker.py <request.json> <response.json>`) and in-process reuse
   via `LlamaSessionRunner`.
"""

from __future__ import annotations

import base64
import inspect
import json
import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


def _image_to_data_uri(path_str: str) -> str:
    p = Path(path_str)
    suffix = p.suffix.lower().lstrip(".")
    mime = {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "webp": "image/webp",
        "bmp": "image/bmp",
    }.get(suffix, "image/png")
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _pick_chat_handler_cls(handler_name: str, model_path: str, mmproj_path: str):
    import llama_cpp.llama_chat_format as lcf  # type: ignore

    name_hint = (handler_name or "auto").strip()
    if name_hint and name_hint.lower() != "auto":
        if name_hint.lower() == "none":
            return None
        cls = getattr(lcf, name_hint, None)
        if cls is not None:
            return cls

    low = f"{Path(model_path).name} {Path(mmproj_path).name}".lower()
    candidates: List[str] = []
    if any(k in low for k in ("qwen3.5", "qwen35", "qwopus3.5", "qwopus35", "toriigate")):
        candidates.extend(["Qwen35ChatHandler", "Qwen3VLChatHandler", "GenericMTMDChatHandler", "MTMDChatHandler"])
    elif "qwen3" in low:
        candidates.extend(["Qwen3VLChatHandler", "Qwen35ChatHandler", "GenericMTMDChatHandler"])
    elif "qwen2.5" in low or "qwen25" in low:
        candidates.extend(["Qwen25VLChatHandler", "GenericMTMDChatHandler"])
    elif "gemma4" in low or "gemma-4" in low:
        candidates.extend(["Gemma4ChatHandler", "GenericMTMDChatHandler"])
    elif "gemma3" in low or "gemma-3" in low:
        candidates.extend(["Gemma3ChatHandler", "GenericMTMDChatHandler"])
    elif "glm-4.6" in low:
        candidates.extend(["GLM46VChatHandler", "GenericMTMDChatHandler"])
    elif "minicpm" in low:
        candidates.extend(["MiniCPMv45ChatHandler", "MiniCPMv26ChatHandler", "GenericMTMDChatHandler"])
    else:
        candidates.extend(["GenericMTMDChatHandler", "MTMDChatHandler", "Llava15ChatHandler"])

    for cname in candidates:
        cls = getattr(lcf, cname, None)
        if cls is not None:
            return cls
    return None


def _build_messages(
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
        content_parts: List[Dict[str, Any]] = []
        for img_path in image_paths:
            content_parts.append({"type": "image_url", "image_url": {"url": _image_to_data_uri(img_path)}})
        fallback_txt = "Follow the instructions for the attached image(s)." if sys_clean else "Describe this image."
        content_parts.append({"type": "text", "text": user_text or fallback_txt})
        messages.append({"role": "user", "content": content_parts})
    else:
        messages.append({"role": "user", "content": user_text})
    return messages


def _default_thread_count() -> int:
    logical = os.cpu_count() or 8
    return min(max(1, logical // 2), 16)


def _filter_supported_kwargs(callable_obj: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    try:
        sig = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


class LlamaSessionRunner:
    """Reusable llama-cpp-python model holder supporting fast hot reuse, streaming, and cancellation."""

    def __init__(self) -> None:
        self.llm: Any = None
        self.chat_handler: Any = None
        self.base_key: Optional[Tuple[Any, ...]] = None
        self.loaded_vision: bool = False
        self.loaded_mmproj: str = ""
        self.loaded_model_name: str = ""

    @staticmethod
    def _base_key_from_payload(payload: Dict[str, Any]) -> Tuple[Any, ...]:
        n_ctx = int(payload.get("n_ctx", 4096))
        n_gpu_layers = int(payload.get("n_gpu_layers", -1))
        n_batch = int(payload.get("n_batch") or min(2048, max(512, n_ctx)))
        n_threads = int(payload.get("n_threads") or 0)
        if n_threads <= 0:
            n_threads = _default_thread_count()
        flash_attn = bool(payload.get("flash_attn", True))
        use_mmap = bool(payload.get("use_mmap", True))
        enable_thinking = bool(payload.get("enable_thinking", False))
        handler_name = str(payload.get("chat_handler") or "auto")
        return (
            str(payload["model_path"]),
            n_ctx,
            n_gpu_layers,
            n_batch,
            n_threads,
            flash_attn,
            use_mmap,
            enable_thinking,
            handler_name,
        )

    def unload(self) -> None:
        if self.llm is not None:
            try:
                self.llm.close()
            except Exception:
                pass
            self.llm = None
        if self.chat_handler is not None:
            try:
                exit_stack = getattr(self.chat_handler, "_exit_stack", None)
                if exit_stack is not None:
                    exit_stack.close()
            except Exception:
                pass
            self.chat_handler = None
        self.base_key = None
        self.loaded_vision = False
        self.loaded_mmproj = ""
        self.loaded_model_name = ""

    def ensure_loaded(
        self,
        payload: Dict[str, Any],
        *,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Tuple[bool, int, bool]:
        """Load or reuse cached Llama model. Returns `(was_cached, load_ms, vision_ready)`."""
        from llama_cpp import Llama  # type: ignore

        model_path = str(payload["model_path"])
        mmproj_path = str(payload.get("mmproj_path") or "")
        image_paths = [str(p) for p in (payload.get("image_paths") or []) if p]
        force_vision = bool(payload.get("preload_vision", False))
        need_vision = bool((image_paths or force_vision) and mmproj_path and Path(mmproj_path).is_file())
        base_key = self._base_key_from_payload(payload)

        # Hot cache hit: exact same base config AND either we don't need vision or vision with same mmproj is loaded
        if self.llm is not None and self.base_key == base_key:
            if not need_vision or (self.loaded_vision and self.loaded_mmproj == mmproj_path):
                return True, 0, self.loaded_vision

        # Need to (re)load
        self.unload()
        if on_event is not None:
            on_event({"type": "stage", "stage": "loading_vram", "model": Path(model_path).name})

        t0 = time.perf_counter()
        n_ctx = int(payload.get("n_ctx", 4096))
        n_gpu_layers = int(payload.get("n_gpu_layers", -1))
        n_batch = int(payload.get("n_batch") or min(2048, max(512, n_ctx)))
        n_batch = max(64, min(n_batch, max(64, n_ctx)))
        n_threads = int(payload.get("n_threads") or 0)
        if n_threads <= 0:
            n_threads = _default_thread_count()
        n_threads_batch = min(max(n_threads, os.cpu_count() or n_threads), 16)
        flash_attn = bool(payload.get("flash_attn", True))
        use_mmap = bool(payload.get("use_mmap", True))
        enable_thinking = bool(payload.get("enable_thinking", False))
        handler_name = str(payload.get("chat_handler") or "auto")

        chat_handler = None
        vision_ready = False
        if need_vision:
            handler_cls = _pick_chat_handler_cls(handler_name, model_path, mmproj_path)
            if handler_cls is not None:
                h_kwargs: Dict[str, Any] = {"clip_model_path": mmproj_path, "verbose": False}
                try:
                    sig = inspect.signature(handler_cls.__init__)
                    if "enable_thinking" in sig.parameters:
                        h_kwargs["enable_thinking"] = enable_thinking
                    elif "force_reasoning" in sig.parameters:
                        h_kwargs["force_reasoning"] = enable_thinking
                except Exception:
                    pass
                chat_handler = handler_cls(**h_kwargs)
                vision_ready = True

        raw_kwargs: Dict[str, Any] = {
            "model_path": model_path,
            "n_ctx": n_ctx,
            "n_gpu_layers": n_gpu_layers,
            "n_batch": n_batch,
            "n_threads": n_threads,
            "n_threads_batch": n_threads_batch,
            "flash_attn": flash_attn,
            "use_mmap": use_mmap,
            "use_mlock": False,
            "offload_kqv": n_gpu_layers != 0,
            "verbose": False,
        }
        if chat_handler is not None:
            raw_kwargs["chat_handler"] = chat_handler

        init_kwargs = _filter_supported_kwargs(Llama.__init__, raw_kwargs)
        try:
            llm = Llama(**init_kwargs)
        except Exception:
            # Fallback cleanly if a specific llama-cpp-python build rejects flash_attn/offload_kqv
            if chat_handler is not None:
                try:
                    es = getattr(chat_handler, "_exit_stack", None)
                    if es is not None:
                        es.close()
                except Exception:
                    pass
                chat_handler = None
                vision_ready = False
            fallback_kwargs: Dict[str, Any] = {
                "model_path": model_path,
                "n_ctx": n_ctx,
                "n_gpu_layers": n_gpu_layers,
                "use_mmap": use_mmap,
                "verbose": False,
            }
            if need_vision:
                handler_cls = _pick_chat_handler_cls(handler_name, model_path, mmproj_path)
                if handler_cls is not None:
                    chat_handler = handler_cls(clip_model_path=mmproj_path, verbose=False)
                    fallback_kwargs["chat_handler"] = chat_handler
                    vision_ready = True
            llm = Llama(**_filter_supported_kwargs(Llama.__init__, fallback_kwargs))

        self.llm = llm
        self.chat_handler = chat_handler
        self.base_key = base_key
        self.loaded_vision = vision_ready
        self.loaded_mmproj = mmproj_path if vision_ready else ""
        self.loaded_model_name = Path(model_path).name
        load_ms = round((time.perf_counter() - t0) * 1000)
        return False, load_ms, vision_ready

    def generate(
        self,
        payload: Dict[str, Any],
        *,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        was_cached, load_ms, vision_ready = self.ensure_loaded(payload, on_event=on_event)
        if cancel_event is not None and cancel_event.is_set():
            return {
                "ok": True,
                "text": "",
                "reasoning": "",
                "used_vision": False,
                "model": self.loaded_model_name,
                "usage": {},
                "load_ms": load_ms,
                "gen_ms": 0,
                "cached_in_vram": was_cached,
                "cancelled": True,
            }

        system_prompt = str(payload.get("system_prompt") or "")
        user_text = str(payload.get("user_text") or "")
        image_paths = [str(p) for p in (payload.get("image_paths") or []) if p]
        history_messages = payload.get("history_messages") or []
        temperature = float(payload.get("temperature", 0.75))
        top_p = float(payload.get("top_p", 0.90))
        max_tokens = int(payload.get("max_tokens", 512))
        repeat_penalty = float(payload.get("repeat_penalty", 1.08))
        seed = payload.get("seed")
        use_vision = bool(image_paths and vision_ready)

        messages = _build_messages(
            system_prompt,
            user_text,
            image_paths if use_vision else [],
            history_messages=history_messages,
        )

        if on_event is not None:
            on_event({"type": "stage", "stage": "prefill", "load_ms": load_ms, "cached_in_vram": was_cached})

        call_kwargs: Dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "repeat_penalty": repeat_penalty,
            "stream": True,
        }
        if seed is not None:
            call_kwargs["seed"] = int(seed) & 0x7FFFFFFF
        filtered_kwargs = _filter_supported_kwargs(self.llm.create_chat_completion, call_kwargs)

        t_gen = time.perf_counter()
        result_obj = self.llm.create_chat_completion(**filtered_kwargs)

        text_parts: List[str] = []
        reasoning_parts: List[str] = []
        usage: Dict[str, Any] = {}
        cancelled = False

        if isinstance(result_obj, dict):
            choices = result_obj.get("choices") or []
            if choices:
                msg = choices[0].get("message") or {}
                txt = str(msg.get("content") or "")
                rsn = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
                if rsn:
                    reasoning_parts.append(rsn)
                if txt:
                    text_parts.append(txt)
                if on_event is not None and (txt or rsn):
                    on_event({"type": "delta", "content": txt, "reasoning": rsn})
            usage = result_obj.get("usage") or {}
        else:
            for chunk in result_obj:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    try:
                        close_fn = getattr(result_obj, "close", None)
                        if callable(close_fn):
                            close_fn()
                    except Exception:
                        pass
                    break
                if not isinstance(chunk, dict):
                    continue
                if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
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

        gen_ms = round((time.perf_counter() - t_gen) * 1000)
        return {
            "ok": True,
            "text": "".join(text_parts),
            "reasoning": "".join(reasoning_parts),
            "used_vision": use_vision,
            "model": self.loaded_model_name,
            "usage": usage,
            "load_ms": load_ms,
            "gen_ms": gen_ms,
            "cached_in_vram": was_cached,
            "cancelled": cancelled,
        }


def run_llama_cpp_request(
    payload: Dict[str, Any],
    *,
    on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """One-shot request helper (loads, generates, and closes immediately)."""
    runner = LlamaSessionRunner()
    try:
        return runner.generate(payload, on_event=on_event, cancel_event=cancel_event)
    finally:
        runner.unload()


def _serve_persistent() -> None:
    """Run persistent NDJSON worker daemon reading commands from stdin and streaming events to stdout."""
    proto_out = sys.stdout
    # Redirect stray print() calls from third-party libraries to stderr so NDJSON stays pure
    sys.stdout = sys.stderr
    proto_lock = threading.Lock()

    def emit(obj: Dict[str, Any]) -> None:
        line = json.dumps(obj, ensure_ascii=False) + "\n"
        with proto_lock:
            proto_out.write(line)
            proto_out.flush()

    runner = LlamaSessionRunner()
    work_q: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
    cancel_lock = threading.Lock()
    cancel_events: Dict[str, threading.Event] = {}
    active_req: Dict[str, Any] = {"req_id": None, "event": None}

    def _stdin_reader() -> None:
        try:
            for raw_line in sys.stdin:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except Exception as exc:
                    emit({"type": "protocol_error", "error": f"Invalid JSON command: {exc}"})
                    continue
                cmd = str(msg.get("cmd") or "").strip().lower()
                if cmd == "cancel":
                    target_id = msg.get("req_id")
                    with cancel_lock:
                        if target_id:
                            ev = cancel_events.get(str(target_id))
                            if ev is not None:
                                ev.set()
                        else:
                            for ev in cancel_events.values():
                                ev.set()
                        cur_ev = active_req.get("event")
                        cur_id = active_req.get("req_id")
                        if cur_ev is not None and (not target_id or target_id == cur_id):
                            cur_ev.set()
                    continue
                if cmd == "ping":
                    emit({
                        "type": "pong",
                        "ok": True,
                        "req_id": msg.get("req_id"),
                        "loaded_model": runner.loaded_model_name,
                        "loaded_vision": runner.loaded_vision,
                    })
                    continue
                if cmd == "shutdown":
                    with cancel_lock:
                        for ev in cancel_events.values():
                            ev.set()
                        ev = active_req.get("event")
                        if ev is not None:
                            ev.set()
                    work_q.put(None)
                    return
                if cmd == "generate" and msg.get("req_id") is not None:
                    with cancel_lock:
                        cancel_events[str(msg["req_id"])] = threading.Event()
                work_q.put(msg)
        except Exception:
            pass
        finally:
            with cancel_lock:
                for ev in cancel_events.values():
                    ev.set()
                ev = active_req.get("event")
                if ev is not None:
                    ev.set()
            work_q.put(None)

    reader_thread = threading.Thread(target=_stdin_reader, name="xcn-worker-stdin", daemon=True)
    reader_thread.start()
    emit({"type": "ready", "pid": os.getpid()})

    try:
        while True:
            msg = work_q.get()
            if msg is None:
                break
            cmd = str(msg.get("cmd") or "").strip().lower()
            req_id = msg.get("req_id")
            if cmd == "unload":
                runner.unload()
                emit({"type": "unloaded", "ok": True, "req_id": req_id})
                continue
            if cmd == "load":
                payload = msg.get("payload") or {}
                try:
                    was_cached, load_ms, vision_ready = runner.ensure_loaded(
                        payload,
                        on_event=lambda ev: emit({**ev, "req_id": req_id}),
                    )
                    emit({
                        "type": "loaded",
                        "ok": True,
                        "req_id": req_id,
                        "cached_in_vram": was_cached,
                        "load_ms": load_ms,
                        "vision_ready": vision_ready,
                        "model": runner.loaded_model_name,
                    })
                except Exception as exc:
                    emit({
                        "type": "error",
                        "ok": False,
                        "req_id": req_id,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    })
                continue
            if cmd == "generate":
                payload = msg.get("payload") or {}
                req_key = str(req_id) if req_id is not None else ""
                with cancel_lock:
                    c_ev = cancel_events.get(req_key) if req_key else None
                    if c_ev is None:
                        c_ev = threading.Event()
                        if req_key:
                            cancel_events[req_key] = c_ev
                    active_req["req_id"] = req_id
                    active_req["event"] = c_ev
                try:
                    if c_ev.is_set():
                        emit({"type": "done", "req_id": req_id, "ok": True, "text": "", "cancelled": True, "load_ms": 0, "gen_ms": 0})
                    else:
                        res = runner.generate(
                            payload,
                            on_event=lambda ev: emit({**ev, "req_id": req_id}),
                            cancel_event=c_ev,
                        )
                        emit({"type": "done", "req_id": req_id, **res})
                except Exception as exc:
                    emit({
                        "type": "error",
                        "ok": False,
                        "req_id": req_id,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    })
                finally:
                    with cancel_lock:
                        if req_key:
                            cancel_events.pop(req_key, None)
                        active_req["req_id"] = None
                        active_req["event"] = None
                continue
            emit({"type": "error", "ok": False, "req_id": req_id, "error": f"Unknown command: {cmd}"})
    finally:
        runner.unload()


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--serve":
        _serve_persistent()
        return

    if len(sys.argv) < 3:
        sys.stderr.write("Usage: llm_worker.py --serve | llm_worker.py <request.json> <response.json>\n")
        sys.exit(2)

    req_path = Path(sys.argv[1])
    res_path = Path(sys.argv[2])
    try:
        payload = json.loads(req_path.read_text(encoding="utf-8"))
        result = run_llama_cpp_request(payload)
    except Exception as exc:
        result = {
            "ok": False,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
    res_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
