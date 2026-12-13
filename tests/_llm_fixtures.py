"""Shared test-only LLM profile fixtures for tests exercising local GGUF / LM Studio profiles."""

from __future__ import annotations

from typing import Any


def seed_test_llm_profiles(cfg: Any) -> None:
    """Register synthetic local GGUF & LM Studio profiles on a test ConfigManager."""
    existing = list(cfg.get()["llm"].get("profiles") or [])
    by_id = {p.get("id"): p for p in existing if isinstance(p, dict)}
    extras = [
        {
            "id": "local-gguf-default",
            "name": "Local GGUF (Test)",
            "provider": "llama_cpp_subprocess",
            "enabled": True,
            "model_path": "",
            "mmproj_path": "",
            "chat_handler": "auto",
            "n_ctx": 4096,
            "n_gpu_layers": -1,
            "temperature": 0.75,
            "top_p": 0.90,
            "max_tokens": 512,
            "repeat_penalty": 1.08,
            "strip_thinking": True,
            "enable_thinking": False,
            "auto_unload": True,
            "timeout_sec": 180,
        },
        {
            "id": "lmstudio-api",
            "name": "Test LM Studio API",
            "provider": "openai_api",
            "enabled": True,
            "base_url": "http://127.0.0.1:1234/v1",
            "api_key": "",
            "model": "",
            "temperature": 0.75,
            "top_p": 0.90,
            "max_tokens": 512,
            "strip_thinking": True,
            "post_unload_hook": "lms_unload_all",
            "timeout_sec": 120,
        },
        {
            "id": "openai-compatible",
            "name": "OpenAI / Remote API",
            "provider": "openai_api",
            "enabled": True,
            "base_url": "https://api.openai.com/v1",
            "api_key": "",
            "model": "gpt-4o-mini",
            "system_prompt": "",
            "temperature": 0.75,
            "top_p": 0.90,
            "max_tokens": 512,
            "strip_thinking": True,
            "post_unload_hook": "none",
            "timeout_sec": 90,
        },
    ]
    merged = [p for p in extras if p["id"] not in by_id] + existing
    cfg.update({"llm": {"default_profile": "local-gguf-default", "profiles": merged}})
