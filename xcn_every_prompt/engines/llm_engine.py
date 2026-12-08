"""Unified LLM / VLM Engine supporting local GGUF (subprocess / in-process),
local HuggingFace Transformers, and OpenAI-compatible APIs (LM Studio / Ollama / Remote).

Strictly integrated with ModelLifecycleManager so local VRAM is always reclaimed before
ComfyUI enters image generation.
"""

from __future__ import annotations

import base64
import json
import logging
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import ConfigManager, DEFAULT_TASK_PROMPTS, get_config_manager
from ..lifecycle import ModelLifecycleManager, get_lifecycle_manager
from ..prompt_ops import strip_thinking_tags

logger = logging.getLogger("xcn_every_prompt.llm")

WORKER_SCRIPT = Path(__file__).resolve().parent / "llm_worker.py"


def _is_comfy_interrupted() -> bool:
    try:
        import comfy.model_management as mm

        return bool(mm.processing_interrupted())
    except Exception:
        return False


def _raise_comfy_interrupted() -> None:
    try:
        import comfy.model_management as mm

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


class LLMEngine:
    """Provider-abstracted LLM/VLM engine under strict serial VRAM governance."""

    SLOT_NAME = "llm"

    def __init__(
        self,
        config_manager: Optional[ConfigManager] = None,
        lifecycle: Optional[ModelLifecycleManager] = None,
    ) -> None:
        self.config_manager = config_manager or get_config_manager()
        self.lifecycle = lifecycle or get_lifecycle_manager()
        self._inproc_llm: Any = None
        self._inproc_handler: Any = None
        self._inproc_key: Any = None
        self._hf_model: Any = None
        self._hf_tokenizer: Any = None
        self._hf_key: Any = None
        self.lifecycle.register_unloader(self.SLOT_NAME, self.unload)

    def unload(self) -> None:
        """Unload any in-process llama.cpp or Transformers model immediately."""
        if self._inproc_llm is not None:
            try:
                self._inproc_llm.close()
            except Exception:
                pass
            self._inproc_llm = None
        if self._inproc_handler is not None:
            try:
                es = getattr(self._inproc_handler, "_exit_stack", None)
                if es is not None:
                    es.close()
            except Exception:
                pass
            self._inproc_handler = None
        self._inproc_key = None

        if self._hf_model is not None:
            try:
                self._hf_model.to("cpu")
            except Exception:
                pass
            self._hf_model = None
        self._hf_tokenizer = None
        self._hf_key = None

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
            # Try matching by filename/rel_name in discovered models
            for m in discovered:
                if configured_path.casefold() in (m["name"].casefold(), m["rel_name"].casefold()):
                    res = dict(m)
                    if configured_mmproj:
                        res["mmproj_path"] = configured_mmproj
                        res["supports_vision"] = Path(configured_mmproj).is_file()
                    return res

        # Auto-pick first suitable non-embedding model matching format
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

    def resolve_system_prompt(self, task: str, custom_system_prompt: str = "") -> str:
        if custom_system_prompt and custom_system_prompt.strip():
            return custom_system_prompt.strip()
        cfg = self.config_manager.get()
        prompts = cfg.get("llm", {}).get("task_prompts", {})
        if task in prompts and str(prompts[task]).strip():
            return str(prompts[task]).strip()
        return DEFAULT_TASK_PROMPTS.get(task, DEFAULT_TASK_PROMPTS["brainstorm"])

    def generate(
        self,
        *,
        user_text: str,
        task: str = "brainstorm",
        profile_id: Optional[str] = None,
        profile_override: Optional[Dict[str, Any]] = None,
        image_paths: Optional[List[str]] = None,
        history_messages: Optional[List[Dict[str, str]]] = None,
        custom_system_prompt: str = "",
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run LLM / VLM generation under unified serial VRAM lifecycle control."""
        cfg = self.config_manager.get()
        profile = self.config_manager.get_llm_profile(profile_id)
        if profile_override:
            profile.update({k: v for k, v in profile_override.items() if v is not None})

        provider = str(profile.get("provider") or "llama_cpp_subprocess")
        vcfg = cfg.get("vram", {})
        free_comfy = bool(vcfg.get("free_comfy_vram_before_load", True))
        auto_unload = bool(profile.get("auto_unload", True)) or bool(vcfg.get("strict_serial_unload", True))
        strip_think = bool(profile.get("strip_thinking", True))

        # Auto-select task based on inputs if task == 'auto'
        valid_images = [str(Path(p).resolve()) for p in (image_paths or []) if p and Path(p).is_file()]
        effective_task = task
        if effective_task == "auto":
            if valid_images:
                effective_task = "describe_image"
            elif not (user_text or "").strip():
                effective_task = "brainstorm"
            elif any(ord(ch) > 127 for ch in user_text):
                effective_task = "zh_to_prompt"
            else:
                effective_task = "expand_nl"

        system_prompt = self.resolve_system_prompt(effective_task, custom_system_prompt)
        prompt_text = (user_text or "").strip()
        if not prompt_text and not valid_images:
            prompt_text = "Create a fresh, vivid anime illustration prompt with rich visual details."

        is_local_vram = provider in ("llama_cpp_subprocess", "llama_cpp_inprocess", "transformers_local") or (
            provider == "openai_api" and profile.get("post_unload_hook", "none") != "none"
        )

        label = f"{provider}:{profile.get('id', 'custom')}"
        if is_local_vram:
            self.lifecycle.acquire(self.SLOT_NAME, label, free_comfy_vram=free_comfy)
        try:
            hist_msgs = history_messages or []
            if provider == "llama_cpp_subprocess":
                raw = self._run_llama_subprocess(profile, system_prompt, prompt_text, valid_images, hist_msgs, seed)
            elif provider == "llama_cpp_inprocess":
                raw = self._run_llama_inprocess(profile, system_prompt, prompt_text, valid_images, hist_msgs, seed)
            elif provider == "transformers_local":
                raw = self._run_transformers_local(profile, system_prompt, prompt_text, hist_msgs, seed)
            elif provider == "openai_api":
                raw = self._run_openai_api(profile, system_prompt, prompt_text, valid_images, hist_msgs, seed)
            else:
                raise ValueError(f"Unsupported LLM provider: {provider!r}")

            text = str(raw.get("text") or "")
            if strip_think:
                text = strip_thinking_tags(text)
            raw["text"] = text.strip()
            raw["provider"] = provider
            raw["profile_id"] = profile.get("id", "")
            raw["task"] = effective_task
            return raw
        finally:
            if is_local_vram:
                self.lifecycle.release(self.SLOT_NAME, unload_slot=auto_unload)

    def _run_llama_subprocess(
        self,
        profile: Dict[str, Any],
        system_prompt: str,
        user_text: str,
        image_paths: List[str],
        history_messages: List[Dict[str, str]],
        seed: Optional[int],
    ) -> Dict[str, Any]:
        info = self._resolve_local_model_info(profile, "gguf")
        timeout_sec = int(profile.get("timeout_sec", 180))

        payload = {
            "model_path": info["path"],
            "mmproj_path": info.get("mmproj_path") or "",
            "chat_handler": profile.get("chat_handler") or "auto",
            "image_paths": image_paths if info.get("supports_vision") else [],
            "history_messages": history_messages,
            "system_prompt": system_prompt,
            "user_text": user_text,
            "n_ctx": int(profile.get("n_ctx", 4096)),
            "n_gpu_layers": int(profile.get("n_gpu_layers", -1)),
            "temperature": float(profile.get("temperature", 0.75)),
            "top_p": float(profile.get("top_p", 0.90)),
            "max_tokens": int(profile.get("max_tokens", 512)),
            "repeat_penalty": float(profile.get("repeat_penalty", 1.08)),
            "enable_thinking": bool(profile.get("enable_thinking", False)),
            "seed": seed,
        }

        with tempfile.TemporaryDirectory(prefix="xcn_llm_") as tmpdir:
            req_path = Path(tmpdir) / "request.json"
            res_path = Path(tmpdir) / "response.json"
            stderr_path = Path(tmpdir) / "stderr.txt"
            req_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

            cmd = [sys.executable, str(WORKER_SCRIPT), str(req_path), str(res_path)]
            with stderr_path.open("w", encoding="utf-8", errors="replace") as stderr_f:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=stderr_f,
                )
                deadline = time.monotonic() + max(1.0, float(timeout_sec))
                try:
                    while True:
                        if _is_comfy_interrupted():
                            proc.terminate()
                            try:
                                proc.wait(timeout=3.0)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                proc.wait(timeout=3.0)
                            _raise_comfy_interrupted()
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            proc.kill()
                            proc.wait(timeout=3.0)
                            raise subprocess.TimeoutExpired(cmd, timeout_sec)
                        try:
                            proc.wait(timeout=min(0.25, remaining))
                            break
                        except subprocess.TimeoutExpired:
                            continue
                except BaseException:
                    if proc.poll() is None:
                        proc.kill()
                        try:
                            proc.wait(timeout=3.0)
                        except subprocess.TimeoutExpired:
                            pass
                    raise

            if not res_path.is_file():
                stderr_tail = stderr_path.read_text(encoding="utf-8", errors="replace").strip()[-800:]
                raise RuntimeError(
                    f"Local GGUF worker exited (code {proc.returncode}) without output. {stderr_tail}"
                )

            result = json.loads(res_path.read_text(encoding="utf-8"))
            if not result.get("ok"):
                raise RuntimeError(f"Local GGUF inference error: {result.get('error', 'unknown error')}")
            return result

    def _run_llama_inprocess(
        self,
        profile: Dict[str, Any],
        system_prompt: str,
        user_text: str,
        image_paths: List[str],
        history_messages: List[Dict[str, str]],
        seed: Optional[int],
    ) -> Dict[str, Any]:
        from .llm_worker import run_llama_cpp_request

        info = self._resolve_local_model_info(profile, "gguf")
        payload = {
            "model_path": info["path"],
            "mmproj_path": info.get("mmproj_path") or "",
            "chat_handler": profile.get("chat_handler") or "auto",
            "image_paths": image_paths if info.get("supports_vision") else [],
            "history_messages": history_messages,
            "system_prompt": system_prompt,
            "user_text": user_text,
            "n_ctx": int(profile.get("n_ctx", 4096)),
            "n_gpu_layers": int(profile.get("n_gpu_layers", -1)),
            "temperature": float(profile.get("temperature", 0.75)),
            "top_p": float(profile.get("top_p", 0.90)),
            "max_tokens": int(profile.get("max_tokens", 512)),
            "repeat_penalty": float(profile.get("repeat_penalty", 1.08)),
            "enable_thinking": bool(profile.get("enable_thinking", False)),
            "seed": seed,
        }
        result = run_llama_cpp_request(payload)
        if not result.get("ok"):
            raise RuntimeError(f"In-process GGUF error: {result.get('error', 'unknown error')}")
        return result

    def _run_transformers_local(
        self,
        profile: Dict[str, Any],
        system_prompt: str,
        user_text: str,
        history_messages: List[Dict[str, str]],
        seed: Optional[int],
    ) -> Dict[str, Any]:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        info = self._resolve_local_model_info(profile, "transformers")
        model_dir = info["path"]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

        if self._hf_key != model_dir or self._hf_model is None:
            self.unload()
            self._hf_tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
            self._hf_model = AutoModelForCausalLM.from_pretrained(
                model_dir,
                torch_dtype=dtype if device == "cuda" else torch.float32,
                trust_remote_code=True,
            ).to(device)
            self._hf_model.eval()
            self._hf_key = model_dir

        if seed is not None:
            torch.manual_seed(int(seed) & 0x7FFFFFFF)

        messages = [{"role": "system", "content": system_prompt}]
        for hm in history_messages:
            if hm.get("role") in ("user", "assistant") and str(hm.get("content") or "").strip():
                messages.append({"role": hm["role"], "content": str(hm["content"]).strip()})
        messages.append({"role": "user", "content": user_text})
        if hasattr(self._hf_tokenizer, "apply_chat_template"):
            prompt_str = self._hf_tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt_str = f"{system_prompt}\n\n{user_text}\n"

        inputs = self._hf_tokenizer(prompt_str, return_tensors="pt").to(device)
        with torch.inference_mode():
            out_ids = self._hf_model.generate(
                **inputs,
                max_new_tokens=int(profile.get("max_tokens", 512)),
                do_sample=True,
                temperature=max(0.01, float(profile.get("temperature", 0.75))),
                top_p=float(profile.get("top_p", 0.90)),
                repetition_penalty=float(profile.get("repeat_penalty", 1.08)),
            )
        gen_ids = out_ids[0][inputs["input_ids"].shape[-1] :]
        text = self._hf_tokenizer.decode(gen_ids, skip_special_tokens=True)
        return {"ok": True, "text": text, "used_vision": False, "model": info["name"]}

    def _run_openai_api(
        self,
        profile: Dict[str, Any],
        system_prompt: str,
        user_text: str,
        image_paths: List[str],
        history_messages: List[Dict[str, str]],
        seed: Optional[int],
    ) -> Dict[str, Any]:
        base_url = str(profile.get("base_url") or "http://127.0.0.1:1234/v1").rstrip("/")
        api_key = str(profile.get("api_key") or "").strip()
        model_name = str(profile.get("model") or "").strip()
        timeout_sec = int(profile.get("timeout_sec", 120))
        post_hook = str(profile.get("post_unload_hook") or "none")

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        # Auto-discover active model on LM Studio / Ollama / llama-server if model is blank
        if not model_name:
            model_name = self._fetch_first_api_model(base_url, headers, timeout=min(10, timeout_sec))

        use_vision = bool(image_paths and profile.get("supports_vision", True))
        if use_vision:
            user_content: Any = [
                {"type": "image_url", "image_url": {"url": _file_to_data_uri(Path(p))}}
                for p in image_paths
            ]
            user_content.append({"type": "text", "text": user_text or "Describe this image as an anime prompt."})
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
        if seed is not None:
            body["seed"] = int(seed) & 0x7FFFFFFF
        if post_hook == "ollama_keep_alive_0":
            body["keep_alive"] = 0

        url = f"{base_url}/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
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
        if choices:
            text = str((choices[0].get("message") or {}).get("content") or "")
        return {
            "ok": True,
            "text": text,
            "used_vision": use_vision,
            "model": data.get("model") or model_name,
            "usage": data.get("usage") or {},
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
            # Explicit Ollama unload endpoint (base without /v1)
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
            return {
                "ok": True,
                "message": f"Ready: {info['name']} (llama-cpp-python {ver}, vision={'ON' if info['supports_vision'] else 'OFF'})",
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
