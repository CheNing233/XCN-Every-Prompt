"""Isolated short-lived subprocess worker for llama-cpp-python (GGUF LLM & VLM).

Running GGUF inference inside a dedicated worker process guarantees OS-level 100% CUDA
VRAM reclamation (0 MB residual) the instant the worker exits — eliminating any risk
of CUDA allocator fragmentation or lingering VRAM before ComfyUI diffusion runs.
"""

from __future__ import annotations

import base64
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional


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
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    for hm in history_messages or []:
        role = str(hm.get("role") or "")
        content = str(hm.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})

    if image_paths:
        content_parts: List[Dict[str, Any]] = []
        for img_path in image_paths:
            content_parts.append({"type": "image_url", "image_url": {"url": _image_to_data_uri(img_path)}})
        content_parts.append({"type": "text", "text": user_text or "Describe this image as an anime prompt."})
        messages.append({"role": "user", "content": content_parts})
    else:
        messages.append({"role": "user", "content": user_text})
    return messages


def run_llama_cpp_request(payload: Dict[str, Any]) -> Dict[str, Any]:
    from llama_cpp import Llama  # type: ignore

    model_path = str(payload["model_path"])
    mmproj_path = str(payload.get("mmproj_path") or "")
    image_paths = [str(p) for p in (payload.get("image_paths") or []) if p]
    system_prompt = str(payload.get("system_prompt") or "")
    user_text = str(payload.get("user_text") or "")
    n_ctx = int(payload.get("n_ctx", 4096))
    n_gpu_layers = int(payload.get("n_gpu_layers", -1))
    temperature = float(payload.get("temperature", 0.75))
    top_p = float(payload.get("top_p", 0.90))
    max_tokens = int(payload.get("max_tokens", 512))
    repeat_penalty = float(payload.get("repeat_penalty", 1.08))
    seed = payload.get("seed")
    enable_thinking = bool(payload.get("enable_thinking", False))
    handler_name = str(payload.get("chat_handler") or "auto")

    chat_handler = None
    use_vision = bool(image_paths and mmproj_path and Path(mmproj_path).is_file())
    if use_vision:
        handler_cls = _pick_chat_handler_cls(handler_name, model_path, mmproj_path)
        if handler_cls is not None:
            kwargs: Dict[str, Any] = {"clip_model_path": mmproj_path, "verbose": False}
            # Pass thinking flag when supported by handler signature
            try:
                import inspect

                sig = inspect.signature(handler_cls.__init__)
                if "enable_thinking" in sig.parameters:
                    kwargs["enable_thinking"] = enable_thinking
                elif "force_reasoning" in sig.parameters:
                    kwargs["force_reasoning"] = enable_thinking
            except Exception:
                pass
            chat_handler = handler_cls(**kwargs)

    llm = None
    try:
        llama_kwargs: Dict[str, Any] = {
            "model_path": model_path,
            "n_ctx": n_ctx,
            "n_gpu_layers": n_gpu_layers,
            "verbose": False,
        }
        if chat_handler is not None:
            llama_kwargs["chat_handler"] = chat_handler
        if seed is not None:
            llama_kwargs["seed"] = int(seed) & 0x7FFFFFFF

        llm = Llama(**llama_kwargs)
        history_messages = payload.get("history_messages") or []
        messages = _build_messages(
            system_prompt,
            user_text,
            image_paths if use_vision else [],
            history_messages=history_messages,
        )
        completion = llm.create_chat_completion(
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            repeat_penalty=repeat_penalty,
        )
        choices = completion.get("choices") or []
        text = ""
        if choices:
            msg = choices[0].get("message") or {}
            text = str(msg.get("content") or "")
        return {
            "ok": True,
            "text": text,
            "used_vision": use_vision,
            "model": Path(model_path).name,
            "usage": completion.get("usage") or {},
        }
    finally:
        if llm is not None:
            try:
                llm.close()
            except Exception:
                pass
        if chat_handler is not None:
            try:
                exit_stack = getattr(chat_handler, "_exit_stack", None)
                if exit_stack is not None:
                    exit_stack.close()
            except Exception:
                pass


def main() -> None:
    if len(sys.argv) < 3:
        sys.stderr.write("Usage: llm_worker.py <request.json> <response.json>\n")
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
