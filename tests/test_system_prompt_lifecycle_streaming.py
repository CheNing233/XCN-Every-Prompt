"""Tests for:
1) Non-hardcoded / configurable per-role & per-session system prompts
2) 3-tier (L0 Cold / L1 RAM Warm / L2 VRAM Hot) lifecycle, idle TTL, ComfyUI auto-eviction,
   and managed official `llama-server` loopback HTTP/SSE 0ms hot reuse
3) End-to-end streaming across ThinkingStreamParser, managed llama-server, OpenAI SSE, pipeline, and HTTP SSE routes
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from xcn_every_prompt.config import ConfigManager
from xcn_every_prompt.database import PromptDatabase
from xcn_every_prompt.engines import llm_engine as llm_engine_mod
from xcn_every_prompt.engines.llm_engine import LLMEngine, _build_openai_messages
from xcn_every_prompt.lifecycle import ModelLifecycleManager
from xcn_every_prompt.nodes import XCN_EveryPrompt
from xcn_every_prompt.pipeline import AttachmentStore, PromptPipeline
from xcn_every_prompt.prompt_ops import ThinkingStreamParser
from xcn_every_prompt.wildcards import WildcardEngine


# ---------------------------------------------------------------------------
# 1. System Prompt Resolution & Precedence (No Hardcoded Defaults)
# ---------------------------------------------------------------------------


def test_system_prompt_is_blank_by_default_and_respects_role_and_session_override(tmp_path: Path):
    cfg = ConfigManager(data_dir=tmp_path / "data")
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    lc = ModelLifecycleManager()
    eng = LLMEngine(config_manager=cfg, lifecycle=lc)

    # Default auto / chat / empty tasks must NOT inject any hardcoded anime/Danbooru system prompt
    assert eng.resolve_system_prompt("auto", "") == ""
    assert eng.resolve_system_prompt("", "") == ""
    assert eng.resolve_system_prompt("chat", "") == ""
    assert eng.resolve_system_prompt("none", "") == ""

    # Per-role profile system_prompt is respected when set
    assert eng.resolve_system_prompt("auto", "", profile={"system_prompt": "You are a concise helper."}) == "You are a concise helper."

    # Explicit custom_system_prompt overrides role system_prompt
    assert (
        eng.resolve_system_prompt(
            "auto",
            "Session override instruction.",
            profile={"system_prompt": "Role default instruction."},
        )
        == "Session override instruction."
    )

    # Explicit legacy task names remain backwards-compatible when requested explicitly
    assert "natural-language" in eng.resolve_system_prompt("expand_nl", "").lower()

    # _build_openai_messages must omit the system message completely when system_prompt is blank
    msgs = _build_openai_messages("", "Hello there", [], [])
    assert [m["role"] for m in msgs] == ["user"]
    assert msgs[0]["content"] == "Hello there"

    # Neutral fallback for image-only requests (never hardcoded "anime prompt")
    from PIL import Image

    sample_img = tmp_path / "sample.png"
    Image.new("RGB", (8, 8), (120, 160, 200)).save(sample_img, format="PNG")
    img_msgs = _build_openai_messages("", "", [str(sample_img)], [])
    assert [m["role"] for m in img_msgs] == ["user"]
    text_parts = [p["text"] for p in img_msgs[0]["content"] if p.get("type") == "text"]
    assert text_parts == ["Describe this image."]
    assert "anime" not in str(text_parts).lower()


def test_pipeline_llm_processor_system_prompt_precedence_and_skill_composition(tmp_path: Path):
    cfg = ConfigManager(data_dir=tmp_path / "data")
    cfg.update({
        "paths": {"auto_discover_comfy_assets": False},
        "llm": {
            "default_profile": "blank-role",
            "profiles": [
                {
                    "id": "blank-role",
                    "name": "Blank Role",
                    "provider": "openai_api",
                    "base_url": "http://127.0.0.1:1234/v1",
                    "model": "test-model",
                    "system_prompt": "",
                },
                {
                    "id": "custom-role",
                    "name": "Custom Role",
                    "provider": "openai_api",
                    "base_url": "http://127.0.0.1:1234/v1",
                    "model": "test-model",
                    "system_prompt": "Role persona: speak concisely.",
                },
            ],
        },
    })
    db = PromptDatabase(tmp_path / "data" / "every_prompt.db")
    wc = WildcardEngine(config_manager=cfg, index_dir=tmp_path / "idx")
    lc = ModelLifecycleManager()

    captured: List[Dict[str, Any]] = []

    class _SpyLLM:
        def profile_supports_vision(self, _profile):
            return False

        def generate(self, **kwargs):
            captured.append(kwargs)
            return {
                "ok": True,
                "text": "ok reply",
                "used_vision": False,
                "provider": "openai_api",
                "model": "test-model",
                "task": kwargs.get("task", "auto"),
            }

    pipe = PromptPipeline(
        config_manager=cfg,
        db=db,
        wildcards=wc,
        llm=_SpyLLM(),
        attachments=AttachmentStore(tmp_path / "att"),
    )

    # 1) Role with empty system_prompt + no session override + no skill -> empty custom_system_prompt
    pipe.execute_chat_messages(session_id="s1", engines=["llm:blank-role"], text="Explain quicksort.")
    assert captured[-1]["custom_system_prompt"] == ""

    # 2) Role with configured system_prompt -> passed through
    pipe.execute_chat_messages(session_id="s1", engines=["llm:custom-role"], text="Hello")
    assert captured[-1]["custom_system_prompt"] == "Role persona: speak concisely."

    # 3) Per-session custom_system_prompt overrides role system_prompt
    pipe.execute_chat_messages(
        session_id="s1",
        engines=["llm:custom-role"],
        text="Hello",
        composer_state={"custom_system_prompt": "Session override only."},
    )
    assert captured[-1]["custom_system_prompt"] == "Session override only."

    # 4) Explicit {{ skill(...) }} composes with session override cleanly
    pipe.execute_chat_messages(
        session_id="s1",
        engines=["llm:blank-role"],
        text="{{ skill('zh_to_prompt') }} 蓝天白云",
        composer_state={"custom_system_prompt": "Extra rule."},
    )
    assert "Extra rule." in captured[-1]["custom_system_prompt"]
    assert captured[-1]["custom_system_prompt"].endswith("\n\nExtra rule.")


# ---------------------------------------------------------------------------
# 2. ThinkingStreamParser (Chunk Boundary Safety & Reasoning Separation)
# ---------------------------------------------------------------------------


def test_thinking_stream_parser_handles_single_char_chunks_and_edge_cases():
    parser = ThinkingStreamParser(strip_thinking=True)
    raw = "<think>step 1: check 1 < 2</think>\n\nFinal answer: a < b"
    emitted: List[Tuple[str, str]] = []
    for ch in raw:
        emitted.extend(parser.feed_content(ch))
    tail, content, reasoning = parser.finalize()
    emitted.extend(tail)

    assert reasoning == "step 1: check 1 < 2"
    assert content == "Final answer: a < b"
    assert "".join(txt for kind, txt in emitted if kind == "reasoning") == "step 1: check 1 < 2"
    assert "".join(txt for kind, txt in emitted if kind == "content").strip() == "Final answer: a < b"

    # Unclosed <think> flushes safely into reasoning on finalize()
    p2 = ThinkingStreamParser(strip_thinking=True)
    p2.feed_content("<thought>still thinking...")
    _, c2, r2 = p2.finalize()
    assert c2 == ""
    assert r2 == "still thinking..."

    # Explicit feed_reasoning + strip_thinking=False passthrough
    p3 = ThinkingStreamParser(strip_thinking=False)
    ev3 = p3.feed_reasoning("r1") + p3.feed_content("<think>kept</think>ok")
    _, c3, r3 = p3.finalize()
    assert r3 == "r1"
    assert c3 == "<think>kept</think>ok"
    assert any(k == "reasoning" and v == "r1" for k, v in ev3)


# ---------------------------------------------------------------------------
# 3. 3-Tier RAM/VRAM Lifecycle, Idle TTL, ComfyUI Hook, and Node Queue Eviction
# ---------------------------------------------------------------------------


def test_three_tier_ram_warm_guard_idle_ttl_and_comfy_eviction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = ConfigManager(data_dir=tmp_path / "data")
    cfg.update({
        "paths": {"auto_discover_comfy_assets": False},
        "vram": {
            "keep_alive_sec": 300,
            "preload_to_ram": True,
            "ram_reserve_gb": 6.0,
            "unload_before_comfy_queue": True,
        },
    })
    lc = ModelLifecycleManager()
    eng = LLMEngine(config_manager=cfg, lifecycle=lc)

    model_file = tmp_path / "demo-q8.gguf"
    model_file.write_bytes(b"GGUF" + b"\x00" * (256 * 1024))

    # 1) RAM warm succeeds when available RAM comfortably exceeds file + reserve
    monkeypatch.setattr(
        llm_engine_mod,
        "get_ram_info",
        lambda: {"total_mb": 32768, "available_mb": 20000, "used_mb": 12768, "used_percent": 39},
    )
    warm_res = eng.warm_model_to_ram(str(model_file), force=True)
    assert warm_res["warmed"] is True
    assert lc.is_ram_warm(str(model_file)) is True
    st = lc.status()
    assert st["tier"] == "ram_warm"
    assert len(st["ram_warm_models"]) == 1

    # 2) RAM reserve guard skips warming safely when available RAM is too low
    monkeypatch.setattr(
        llm_engine_mod,
        "get_ram_info",
        lambda: {"total_mb": 16384, "available_mb": 4000, "used_mb": 12384, "used_percent": 75},
    )
    skip_res = eng.warm_model_to_ram(str(model_file), force=True)
    assert skip_res["warmed"] is False
    assert skip_res["skipped_reason"] == "insufficient_ram"

    # 3) Idle TTL automatically evicts L2 VRAM -> L1 RAM warm without dropping RAM warm record
    evict_calls: List[str] = []
    lc.register_vram_evictor("llm", lambda: evict_calls.append("evicted"))
    lc.acquire("llm", "test-model", free_comfy_vram=False)
    lc.release("llm", unload_slot=False, keep_alive_sec=0.15)
    assert lc.status()["tier"] == "vram_hot"

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and not evict_calls:
        time.sleep(0.03)
    assert evict_calls == ["evicted"]
    assert lc.status()["tier"] == "ram_warm"

    # 4) ComfyUI load_models_gpu hook & XCN_EveryPrompt.execute() both auto-evict L2 VRAM to 0 MB
    evict_calls.clear()
    lc.acquire("llm", "test-model", free_comfy_vram=False)
    lc.release("llm", unload_slot=False, keep_alive_sec=60.0)
    assert lc.status()["tier"] == "vram_hot"

    db = PromptDatabase(tmp_path / "data" / "every_prompt.db")
    wc = WildcardEngine(config_manager=cfg, index_dir=tmp_path / "idx")
    pipe = PromptPipeline(
        config_manager=cfg,
        db=db,
        wildcards=wc,
        llm=eng,
        attachments=AttachmentStore(tmp_path / "att"),
    )
    node = XCN_EveryPrompt(pipeline=pipe)
    node.execute(
        prompt="hello world",
        engine="direct",
        llm_task="auto",
        queue_mode="frozen",
        seed=1,
        auto_archive=False,
        composer_state="{}",
    )
    assert evict_calls == ["evicted"]
    assert lc.status()["tier"] == "ram_warm"

    # 5) unload_all(clear_ram=True) clears L1 warm record too
    lc.unload_all(include_comfy=False, clear_ram=True)
    assert lc.status()["tier"] == "unloaded"
    assert lc.list_ram_warm() == []


# ---------------------------------------------------------------------------
# 4. Managed Official `llama-server` Subprocess over Loopback HTTP/SSE
# ---------------------------------------------------------------------------


def _write_fake_llama_server(
    script_path: Path,
    *,
    counter_file: Optional[Path] = None,
    argv_log_file: Optional[Path] = None,
    modern_cli: bool = False,
) -> Path:
    script_path.parent.mkdir(parents=True, exist_ok=True)
    cli_args_block = (
        """
parser.add_argument("--load-mode", default="auto")
parser.add_argument("--no-warmup", action="store_true")
parser.add_argument("--fit", default="on")
parser.add_argument("--cache-ram", type=int, default=8192)
if "--no-mmap" in sys.argv:
    sys.stderr.write("error: invalid argument: --no-mmap\\n")
    sys.exit(1)
"""
        if modern_cli
        else """
parser.add_argument("--no-mmap", action="store_true")
"""
    )
    ver_tag = "b13548" if modern_cli else "b5500"
    script_path.write_text(
        f"""
import argparse, json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if "--version" in sys.argv:
    print("version: {ver_tag} (fake-llama-server)", flush=True)
    sys.exit(0)

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--mmproj", default="")
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--ctx-size", type=int, default=4096)
parser.add_argument("--n-gpu-layers", default="999")
parser.add_argument("--batch-size", type=int, default=2048)
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--threads-batch", type=int, default=4)
parser.add_argument("--parallel", type=int, default=1)
parser.add_argument("--no-webui", action="store_true")
parser.add_argument("--flash-attn", default="on")
{cli_args_block}
args, _unknown = parser.parse_known_args()

COUNTER = {str(counter_file) if counter_file else ''!r}
ARGV_LOG = {str(argv_log_file) if argv_log_file else ''!r}
if COUNTER:
    cp = Path(COUNTER)
    count = int(cp.read_text()) if cp.exists() else 0
    cp.write_text(str(count + 1))
if ARGV_LOG:
    ap = Path(ARGV_LOG)
    history = json.loads(ap.read_text(encoding="utf-8")) if ap.exists() else []
    history.append(sys.argv[1:])
    ap.write_text(json.dumps(history), encoding="utf-8")

# Emit noisy native-like stdout & non-UTF-8 stderr chatter to prove HTTP/SSE isolation
try:
    os.write(1, b"llama_model_loader: loaded meta data\\nno newline native stdout")
    os.write(2, b"\\xff" * 4096 + b"\\nggml_cuda_init: fake gpu ready\\n")
except OSError:
    pass

if "broken" in args.model:
    sys.stderr.write("error: bad projector / failed to load model\\n")
    sys.stderr.flush()
    sys.exit(2)

ready_at = time.monotonic() + (20.0 if "load-hang" in args.model else 0.12)

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, _fmt, *_args):
        return

    def do_GET(self):
        if self.path == "/health":
            if time.monotonic() < ready_at:
                body = json.dumps({{"error": {{"code": 503, "message": "Loading model"}}}}).encode("utf-8")
                self.send_response(503)
            else:
                body = json.dumps({{"status": "ok"}}).encode("utf-8")
                self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length > 0 else b"{{}}"
        data = json.loads(raw.decode("utf-8"))
        messages = data.get("messages") or []
        seed = data.get("seed")
        has_sys = any(m.get("role") == "system" for m in messages)
        last_content = messages[-1].get("content", "") if messages else ""
        if isinstance(last_content, list):
            img_urls = [p["image_url"]["url"] for p in last_content if isinstance(p, dict) and p.get("type") == "image_url"]
            assert img_urls and (
                img_urls[0] == "data:image/png;base64,YWJj" or img_urls[0].startswith("data:image/png;base64,iVBOR")
            ), f"bad image_url: {{img_urls}}"
            assert args.mmproj, "vision request arrived without --mmproj"
            text_parts = [p.get("text", "") for p in last_content if isinstance(p, dict) and p.get("type") == "text"]
            user_txt = "".join(text_parts)
        else:
            user_txt = str(last_content)

        if user_txt == "hang":
            time.sleep(20.0)
            return

        if user_txt == "slow":
            time.sleep(0.40)
            pieces = list("图生图")
            delay = 0.25
        elif "SLOW_STREAM" in user_txt:
            pieces = ["part1 ", "part2 "] + [f"tok{{i}} " for i in range(40)]
            delay = 0.08
        elif user_txt in ("重试", "图生图", "old", "new"):
            pieces = [user_txt]
            delay = 0.0
        else:
            pieces = ["<think>", "plan", "</think>", "hello ", "from ", f"seed={{seed}}", f" sys={{has_sys}}"]
            delay = 0.0

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        for idx, piece in enumerate(pieces):
            if delay > 0 and (user_txt == "slow" or idx >= 2):
                time.sleep(delay)
            chunk = {{"model": Path(args.model).name, "choices": [{{"index": 0, "delta": {{"content": piece}}}}]}}
            line = f"data: {{json.dumps(chunk, ensure_ascii=False)}}\\n\\n".encode("utf-8")
            try:
                self.wfile.write(line)
                self.wfile.flush()
            except OSError:
                return
        done_chunk = {{"model": Path(args.model).name, "choices": [{{"index": 0, "delta": {{}}, "finish_reason": "stop"}}]}}
        try:
            self.wfile.write(f"data: {{json.dumps(done_chunk)}}\\n\\ndata: [DONE]\\n\\n".encode("utf-8"))
            self.wfile.flush()
        except OSError:
            return

server = ThreadingHTTPServer((args.host, args.port), Handler)
server.daemon_threads = True
server.serve_forever()
""",
        encoding="utf-8",
    )
    return script_path


def test_legacy_gguf_provider_migration_and_llama_server_binary_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("XCN_LLAMA_SERVER_PATH", raising=False)
    monkeypatch.setattr("shutil.which", lambda _name: None)

    cfg = ConfigManager(resources_dir=tmp_path / "resources", runtime_dir=tmp_path / "runtime")
    assert cfg.llama_cpp_bin_dir.is_dir()
    assert cfg.get_directories_summary()["resources"]["llama_cpp_bin"] == str(cfg.llama_cpp_bin_dir)

    # Legacy providers auto-normalize to single-track `llama_server` and strip obsolete `chat_handler`
    cfg.update({
        "paths": {"auto_discover_comfy_assets": False},
        "llm": {
            "profiles": [
                {"id": "p1", "name": "Sub", "provider": "llama_cpp_subprocess", "chat_handler": "Qwen35ChatHandler"},
                {"id": "p2", "name": "Inproc", "provider": "llama_cpp_inprocess"},
                {"id": "p3", "name": "API", "provider": "openai_api"},
            ]
        },
    })
    profs = {p["id"]: p for p in cfg.get()["llm"]["profiles"]}
    assert profs["p1"]["provider"] == "llama_server"
    assert "chat_handler" not in profs["p1"]
    assert profs["p2"]["provider"] == "llama_server"
    assert profs["p3"]["provider"] == "openai_api"

    # Missing binary produces clear actionable guidance naming resources/bin/llama.cpp
    st_missing = cfg.get_llama_server_status()
    assert st_missing["found"] is False
    assert "llama-server" in st_missing["error"]

    # Auto-discovery inside resources/bin/llama.cpp/<nested>/llama-server(.exe)
    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    nested_bin = cfg.llama_cpp_bin_dir / "llama-b5500-win-cuda" / exe_name
    nested_bin.parent.mkdir(parents=True, exist_ok=True)
    nested_bin.write_bytes(b"fake")
    resolved_bin, src = cfg.resolve_llama_server_binary()
    assert Path(resolved_bin) == nested_bin.resolve()
    assert src == "plugin_bin"

    # Explicit paths.llama_server_path overrides plugin_bin and env, and test_profile reports version
    fake_srv = _write_fake_llama_server(tmp_path / "custom" / "fake_llama_server.py")
    cfg.update({"paths": {"llama_server_path": str(fake_srv)}})
    resolved_cfg, src_cfg = cfg.resolve_llama_server_binary()
    assert Path(resolved_cfg) == fake_srv.resolve()
    assert src_cfg == "config"

    model_file = tmp_path / "demo.gguf"
    model_file.write_bytes(b"GGUF" + b"\x00" * 1024)
    eng = LLMEngine(config_manager=cfg, lifecycle=ModelLifecycleManager())
    test_res = eng.test_profile({"provider": "llama_server", "model_path": str(model_file)})
    assert test_res["ok"] is True
    assert "b5500" in test_res["message"]
    assert test_res["llama_server"]["source"] == "config"


def test_managed_llama_server_hot_reuse_streaming_and_cancel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    counter_file = tmp_path / "llama_server_spawn_count.txt"
    argv_log = tmp_path / "llama_server_argv.json"
    fake_srv = _write_fake_llama_server(
        tmp_path / "fake_llama_server.py",
        counter_file=counter_file,
        argv_log_file=argv_log,
    )
    monkeypatch.setenv("XCN_LLAMA_SERVER_PATH", str(fake_srv))

    model_file = tmp_path / "fake-model.gguf"
    model_file.write_bytes(b"GGUF" + b"\x00" * 65536)

    cfg = ConfigManager(data_dir=tmp_path / "data")
    cfg.update({
        "paths": {"auto_discover_comfy_assets": False},
        "vram": {
            "free_comfy_vram_before_load": False,
            "strict_serial_unload": True,
            "keep_alive_sec": 300,
            "preload_to_ram": True,
            "ram_reserve_gb": 1.0,
        },
        "llm": {
            "default_profile": "local-gguf",
            "profiles": [{
                "id": "local-gguf",
                "name": "Local GGUF Test",
                "provider": "llama_server",
                "model_path": str(model_file),
                "auto_unload": False,
                "system_prompt": "",
                "strip_thinking": True,
                "n_ctx": 2048,
                "n_batch": 1024,
                "flash_attn": True,
                "use_mmap": "auto",
            }],
        },
    })
    lc = ModelLifecycleManager()
    eng = LLMEngine(config_manager=cfg, lifecycle=lc)

    try:
        # 1) Preload to L1 RAM (0 MB VRAM, llama-server not started yet)
        ram_pre = eng.preload_profile(profile_id="local-gguf", target="ram")
        assert ram_pre["ok"] is True
        assert ram_pre["tier"] == "ram_warm"
        assert eng._llama_server.is_alive() is False

        # 2) Turn 1: cold load into managed llama-server (/health 503 -> 200) + live SSE streaming + <think> extraction
        events_1: List[Dict[str, Any]] = []
        r1 = eng.generate(
            user_text="hi",
            task="auto",
            profile_id="local-gguf",
            seed=101,
            on_stream=events_1.append,
        )
        assert r1["ok"] is True
        assert r1["cached_in_vram"] is False
        assert r1["reasoning"] == "plan"
        assert r1["text"] == "hello from seed=101 sys=False"
        assert int(counter_file.read_text()) == 1
        assert lc.status()["tier"] == "vram_hot"
        assert any(e["type"] == "stage" and e["stage"] == "loading_vram" for e in events_1)
        assert any(e["type"] == "stage" and e["stage"] == "thinking" for e in events_1)
        assert any(e["type"] == "delta" and e.get("reasoning") == "plan" for e in events_1)
        assert any(e["type"] == "delta" and "hello " in e.get("content", "") for e in events_1)

        # 3) Turn 2 with DIFFERENT seed -> 0ms hot VRAM reuse, llama-server NOT respawned!
        r2 = eng.generate(
            user_text="second turn",
            task="auto",
            profile_id="local-gguf",
            seed=202,
        )
        assert r2["ok"] is True
        assert r2["cached_in_vram"] is True
        assert r2["load_ms"] == 0
        assert r2["text"] == "hello from seed=202 sys=False"
        assert int(counter_file.read_text()) == 1

        # 4) Mid-stream cancellation via cancel_event stops promptly & returns partial text
        cancel_ev = threading.Event()
        got_chunks: List[str] = []

        def _on_slow(ev: Dict[str, Any]) -> None:
            if ev.get("type") == "delta" and ev.get("content"):
                got_chunks.append(ev["content"])
                if len(got_chunks) >= 2:
                    cancel_ev.set()

        r3 = eng.generate(
            user_text="SLOW_STREAM test",
            task="auto",
            profile_id="local-gguf",
            seed=303,
            on_stream=_on_slow,
            cancel_event=cancel_ev,
        )
        assert r3["cancelled"] is True
        assert "part1" in r3["text"]
        assert "tok39" not in r3["text"]

        # 5) Evicting VRAM shuts down llama-server cleanly while preserving L1 RAM warm status
        lc.evict_vram_to_ram()
        assert eng._llama_server.is_alive() is False
        assert lc.status()["tier"] == "ram_warm"
    finally:
        eng.unload()


# ---------------------------------------------------------------------------
# 5. OpenAI-Compatible SSE Streaming + Reasoning Content
# ---------------------------------------------------------------------------


def test_openai_api_sse_streaming_with_reasoning_and_no_forced_system_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = ConfigManager(data_dir=tmp_path / "data")
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    lc = ModelLifecycleManager()
    eng = LLMEngine(config_manager=cfg, lifecycle=lc)

    captured_body: Dict[str, Any] = {}

    class _FakeHttpResp(io.BytesIO):
        def __init__(self, lines: List[bytes]):
            super().__init__(b"".join(lines))
            self.headers = {"Content-Type": "text/event-stream; charset=utf-8"}

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    sse_lines = [
        b'data: {"choices":[{"delta":{"reasoning_content":"think A "}}]}\n',
        b'data: {"choices":[{"delta":{"reasoning_content":"think B"}}]}\n',
        b'data: {"choices":[{"delta":{"content":"Answer "}}]}\n',
        b'data: {"choices":[{"delta":{"content":"42"}}]}\n',
        b"data: [DONE]\n",
    ]

    def _fake_urlopen(req, timeout=180):
        captured_body.update(json.loads(req.data.decode("utf-8")))
        return _FakeHttpResp(sse_lines)

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    events: List[Dict[str, Any]] = []
    res = eng.generate(
        user_text="What is 6*7?",
        task="auto",
        profile_override={
            "id": "api-test",
            "provider": "openai_api",
            "base_url": "http://127.0.0.1:1234/v1",
            "model": "gpt-test",
            "system_prompt": "",
        },
        on_stream=events.append,
    )

    assert captured_body["stream"] is True
    assert all(m["role"] != "system" for m in captured_body["messages"])
    assert res["text"] == "Answer 42"
    assert res["reasoning"] == "think A think B"
    assert any(e["type"] == "stage" and e["stage"] == "thinking" for e in events)
    assert any(e["type"] == "stage" and e["stage"] == "generating" for e in events)


# ---------------------------------------------------------------------------
# 6. HTTP SSE Endpoints (`/messages/stream`, `/retry/stream`, `/stream/cancel`, `/llm/preload`)
# ---------------------------------------------------------------------------


def _parse_sse_frames(raw_text: str) -> List[Tuple[str, Dict[str, Any]]]:
    frames: List[Tuple[str, Dict[str, Any]]] = []
    for block in raw_text.split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_lines: List[str] = []
        for line in block.splitlines():
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            frames.append((ev_name, json.loads("\n".join(data_lines))))
    return frames


def test_http_sse_streaming_retry_cancel_and_preload_routes(tmp_path: Path):
    import xcn_every_prompt.config as cfg_mod
    import xcn_every_prompt.database as db_mod
    import xcn_every_prompt.engines.llm_engine as llm_mod
    import xcn_every_prompt.engines.wd14_engine as wd14_mod
    import xcn_every_prompt.lifecycle as lc_mod
    import xcn_every_prompt.pipeline as pipe_mod
    import xcn_every_prompt.routes as routes_mod
    import xcn_every_prompt.tag_dict as tag_mod
    import xcn_every_prompt.wildcards as wc_mod
    from xcn_every_prompt.tag_dict import TagDictionary

    root = tmp_path / "sse_routes"
    disconnected = threading.Event()
    cfg = ConfigManager(data_dir=root / "data")
    cfg.update({
        "paths": {"auto_discover_comfy_assets": False},
        "llm": {
            "default_profile": "stream-llm",
            "profiles": [{
                "id": "stream-llm",
                "name": "Stream LLM",
                "provider": "llama_server",
                "system_prompt": "",
            }],
        },
    })
    db = PromptDatabase(root / "data" / "every_prompt.db")
    wc = WildcardEngine(config_manager=cfg, index_dir=root / "idx")
    lc = ModelLifecycleManager()
    td = TagDictionary(config_manager=cfg, index_db_path=root / "tag_index.db")

    class _StreamingFakeLLM:
        def __init__(self):
            self.calls = 0

        def profile_supports_vision(self, _profile):
            return False

        def preload_profile(self, *, profile_id=None, profile_override=None, target="ram"):
            lc.mark_ram_warm("fake.gguf", "fake.gguf", 512.0)
            return {
                "ok": True,
                "tier": "ram_warm" if target == "ram" else "vram_hot",
                "elapsed_ms": 12,
                "message": f"preloaded:{target}",
                "lifecycle": lc.status(),
            }

        def generate(
            self,
            *,
            user_text,
            task="auto",
            profile_id="stream-llm",
            image_paths=None,
            history_messages=None,
            custom_system_prompt="",
            seed=None,
            on_stream=None,
            cancel_event=None,
            evict_after=False,
        ):
            self.calls += 1
            if callable(on_stream):
                on_stream({"type": "stage", "stage": "thinking"})
                on_stream({"type": "delta", "content": "", "reasoning": "step-think"})
                on_stream({"type": "stage", "stage": "generating"})
            if "WAIT_DISCONNECT" in user_text:
                if cancel_event.wait(timeout=5):
                    disconnected.set()
                return {"ok": True, "text": "", "cancelled": True}
            if "WAIT_CANCEL" in user_text:
                parts: List[str] = []
                for idx in range(30):
                    if cancel_event is not None and cancel_event.is_set():
                        return {
                            "ok": True,
                            "text": "".join(parts),
                            "reasoning": "step-think",
                            "used_vision": False,
                            "provider": "fake_stream",
                            "model": "fake-gguf",
                            "load_ms": 0,
                            "gen_ms": 50,
                            "cached_in_vram": True,
                            "cancelled": True,
                        }
                    chunk = f"chunk{idx} "
                    parts.append(chunk)
                    if callable(on_stream):
                        on_stream({"type": "delta", "content": chunk, "reasoning": ""})
                    time.sleep(0.05)
            chunks = ["Hello ", f"call#{self.calls} ", f"sys={bool(custom_system_prompt)}"]
            for ch in chunks:
                if callable(on_stream):
                    on_stream({"type": "delta", "content": ch, "reasoning": ""})
            return {
                "ok": True,
                "text": "".join(chunks),
                "reasoning": "step-think",
                "used_vision": False,
                "provider": "fake_stream",
                "model": "fake-gguf",
                "load_ms": 0,
                "gen_ms": 15,
                "cached_in_vram": True,
            }

    fake_llm = _StreamingFakeLLM()
    pipe = PromptPipeline(
        config_manager=cfg,
        db=db,
        wildcards=wc,
        llm=fake_llm,
        attachments=AttachmentStore(root / "att"),
    )

    saved = (
        cfg_mod._default_config_manager,
        db_mod._default_db,
        wc_mod._default_wildcards,
        lc_mod._default_lifecycle,
        pipe_mod._default_pipeline,
        tag_mod._default_tag_dict,
        llm_mod._default_llm,
        routes_mod._ROUTES_REGISTERED,
        sys.modules.get("server"),
    )

    table = web.RouteTableDef()
    fake_server = types.ModuleType("server")
    fake_server.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(routes=table, sockets={}, send_sync=lambda *_a, **_kw: None)
    )
    sys.modules["server"] = fake_server

    cfg_mod._default_config_manager = cfg
    db_mod._default_db = db
    wc_mod._default_wildcards = wc
    lc_mod._default_lifecycle = lc
    pipe_mod._default_pipeline = pipe
    tag_mod._default_tag_dict = td
    llm_mod._default_llm = fake_llm
    routes_mod._ROUTES_REGISTERED = False

    assert routes_mod.register_routes() is True
    app = web.Application()
    app.add_routes(table)

    async def _run_scenarios():
        async with TestClient(TestServer(app)) as client:
            # 1) Streaming message creation
            resp = await client.post(
                "/xcn_every_prompt/sessions/s_stream/messages/stream",
                json={"engines": ["llm:stream-llm"], "text": "ping"},
            )
            assert resp.status == 200
            assert "text/event-stream" in resp.headers.get("Content-Type", "")
            frames = _parse_sse_frames(await resp.text())
            ev_names = [name for name, _ in frames]
            assert "ready" in ev_names
            assert "user_message" in ev_names
            assert "agent_start" in ev_names
            assert "agent_stage" in ev_names
            assert "agent_delta" in ev_names
            assert "agent_done" in ev_names
            assert ev_names[-1] == "complete"

            complete = frames[-1][1]
            assert complete["ok"] is True
            agent_msg = complete["agent_messages"][0]
            assert agent_msg["text"] == "Hello call#1 sys=False"
            assert agent_msg["meta"]["reasoning"] == "step-think"
            assert agent_msg["meta"]["cached_in_vram"] is True
            assert agent_msg["meta"]["load_ms"] == 0

            # 2) Streaming single-step retry
            retry_resp = await client.post(
                f"/xcn_every_prompt/messages/{agent_msg['id']}/retry/stream",
                json={"seed": 99},
            )
            assert retry_resp.status == 200
            retry_frames = _parse_sse_frames(await retry_resp.text())
            assert retry_frames[-1][0] == "complete"
            assert retry_frames[-1][1]["message"]["text"] == "Hello call#2 sys=False"

            # 3) Mid-stream cancellation via /stream/cancel keeps partial text cleanly
            token = "tok_cancel_test"

            async def _cancel_soon():
                await asyncio.sleep(0.18)
                c_resp = await client.post("/xcn_every_prompt/stream/cancel", json={"stream_token": token})
                c_json = await c_resp.json()
                assert c_json["ok"] is True

            cancel_task = asyncio.create_task(_cancel_soon())
            cancel_resp = await client.post(
                "/xcn_every_prompt/sessions/s_stream/messages/stream",
                json={"engines": ["llm:stream-llm"], "text": "WAIT_CANCEL please", "stream_token": token},
            )
            await cancel_task
            assert cancel_resp.status == 200
            cancel_frames = _parse_sse_frames(await cancel_resp.text())
            assert cancel_frames[-1][0] == "complete"
            stopped_msg = cancel_frames[-1][1]["agent_messages"][0]
            assert stopped_msg["meta"].get("stopped") is True
            assert "chunk0" in stopped_msg["text"]
            assert "chunk29" not in stopped_msg["text"]

            # Dropping the transport while a model is silent must stop the worker.
            dropped = await client.post(
                "/xcn_every_prompt/sessions/s_stream/messages/stream",
                json={"engines": ["llm:stream-llm"], "text": "WAIT_DISCONNECT", "stream_token": "drop"},
            )
            await asyncio.wait_for(dropped.content.readuntil(b"event: agent_stage"), timeout=4)
            dropped.close()
            assert await asyncio.to_thread(disconnected.wait, 3)

            # 4) Preload endpoint
            pre_resp = await client.post(
                "/xcn_every_prompt/llm/preload",
                json={"profile_id": "stream-llm", "target": "ram"},
            )
            assert pre_resp.status == 200
            pre_json = await pre_resp.json()
            assert pre_json["ok"] is True
            assert pre_json["tier"] == "ram_warm"

    try:
        asyncio.run(_run_scenarios())
    finally:
        (
            cfg_mod._default_config_manager,
            db_mod._default_db,
            wc_mod._default_wildcards,
            lc_mod._default_lifecycle,
            pipe_mod._default_pipeline,
            tag_mod._default_tag_dict,
            llm_mod._default_llm,
            routes_mod._ROUTES_REGISTERED,
            prev_server,
        ) = saved
        if prev_server is None:
            sys.modules.pop("server", None)
        else:
            sys.modules["server"] = prev_server


def test_clean_empty_role_defaults_and_fallback_to_cache_default(tmp_path: Path):
    from xcn_every_prompt.processors import list_active_processors

    cfg = ConfigManager(data_dir=tmp_path / "data")
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    live = cfg.get()
    assert live["llm"]["profiles"] == []
    assert live["llm"]["default_profile"] == ""
    assert live["roles"]["allow_unmanaged_local_models"] is False
    assert live["replay"]["default_fallback_policy"] == "fallback_to_cache"

    # Deleting all LLM profiles must persist empty list (never silently re-create a default profile)
    cfg.update({"llm": {"profiles": [{"id": "temp", "name": "Temp", "provider": "openai_api"}]}})
    assert [p["id"] for p in cfg.get()["llm"]["profiles"]] == ["temp"]
    cfg.update({"llm": {"profiles": [], "default_profile": ""}})
    assert cfg.get()["llm"]["profiles"] == []
    assert cfg.get()["llm"]["default_profile"] == ""

    # list_active_processors starts with `direct` and omits bare unmanaged `tagger`
    procs = list_active_processors(cfg)
    proc_ids = [p["id"] for p in procs]
    assert proc_ids[0] == "direct"
    assert "tagger" not in proc_ids
    assert not any(pid.startswith("llm:") for pid in proc_ids)

    # Default replay policy falls back to last_good_cache automatically when a step fails
    cfg.update({
        "llm": {
            "profiles": [
                {"id": "role-a", "name": "Role A", "provider": "openai_api", "model": "mock-m"}
            ]
        }
    })
    db = PromptDatabase(tmp_path / "data" / "every_prompt.db")
    wc = WildcardEngine(config_manager=cfg, index_dir=tmp_path / "idx")

    class _FlakyLLM:
        def __init__(self):
            self.fail_next = False

        def profile_supports_vision(self, _p):
            return False

        def generate(self, **kwargs):
            if self.fail_next:
                raise RuntimeError("transient upstream failure")
            return {"ok": True, "text": "cached good output", "provider": "openai_api", "model": "mock-m"}

    flaky = _FlakyLLM()
    pipe = PromptPipeline(
        config_manager=cfg,
        db=db,
        wildcards=wc,
        llm=flaky,
        attachments=AttachmentStore(tmp_path / "att"),
    )
    res1 = pipe.execute_chat_messages(session_id="s_fb_default", engine="llm:role-a", text="hi")
    agent_msg = res1["agent_messages"][0]
    db.update_message(agent_msg["id"], {"locked": False})
    flaky.fail_next = True
    rep = pipe.replay_session_pipeline("s_fb_default", seed=77)
    assert rep["fallback_seqs"] == [agent_msg["seq"]]
    after = db.get_message(agent_msg["id"])
    assert after["text"] == "cached good output"
    assert after["meta"]["fallback_used"] is True


def test_keep_alive_policy_real_preload_signature_empty_cancel_and_sse_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Regression coverage for P0-2, P1-1, P1-7, P1-8, P1-21."""
    cfg = ConfigManager(data_dir=tmp_path / "data")
    cfg.update({
        "paths": {"auto_discover_comfy_assets": False},
        "vram": {"keep_alive_sec": 300},
    })
    lc = ModelLifecycleManager()
    eng = LLMEngine(config_manager=cfg, lifecycle=lc)
    live_cfg = cfg.get()

    # P1-1: auto_unload & TTL resolution matrix matches UI promise
    assert eng._resolve_keep_alive_policy({"auto_unload": False}, live_cfg) == (False, 300.0)
    assert eng._resolve_keep_alive_policy({"auto_unload": True}, live_cfg) == (True, 0.0)
    assert eng._resolve_keep_alive_policy({"auto_unload": False, "keep_alive_sec": 0}, live_cfg) == (True, 0.0)
    assert eng._resolve_keep_alive_policy({"auto_unload": False, "keep_alive_sec": 45}, live_cfg) == (False, 45.0)
    assert eng._resolve_keep_alive_policy({"auto_unload": False, "keep_alive_sec": 45}, live_cfg, evict_after=True) == (True, 0.0)

    # P0-2: Real LLMEngine.preload_profile accepts profile_override kwarg cleanly (ram & vram)
    fake_gguf = tmp_path / "model.gguf"
    fake_gguf.write_bytes(b"GGUF" + b"\x00" * 1024)
    monkeypatch.setattr(
        llm_engine_mod,
        "get_ram_info",
        lambda: {"total_mb": 32768, "available_mb": 20000, "used_mb": 12768, "used_percent": 39},
    )
    ram_res = eng.preload_profile(
        profile_id=None,
        profile_override={"provider": "llama_server", "model_path": str(fake_gguf)},
        target="ram",
    )
    assert ram_res["ok"] is True
    assert ram_res["tier"] == "ram_warm"

    fake_srv = _write_fake_llama_server(tmp_path / "preload_srv.py")
    monkeypatch.setenv("XCN_LLAMA_SERVER_PATH", str(fake_srv))
    monkeypatch.setattr(
        eng._llama_server,
        "preload",
        lambda binary, payload, timeout_sec=180: {"ok": True, "cached_in_vram": False, "load_ms": 12, "model": "model.gguf"},
    )
    monkeypatch.setattr(eng._llama_server, "is_alive", lambda: True)
    vram_res = eng.preload_profile(
        profile_id=None,
        profile_override={"provider": "llama_server", "model_path": str(fake_gguf)},
        target="vram",
    )
    assert vram_res["ok"] is True
    assert vram_res["tier"] == "vram_hot"
    assert vram_res["lifecycle"]["tier"] == "vram_hot"

    # P1-8: OpenAI SSE mid-stream error & premature EOF raise instead of returning partial text as ok
    class _FakeHttpResp(io.BytesIO):
        def __init__(self, lines: List[bytes]):
            super().__init__(b"".join(lines))
            self.headers = {"Content-Type": "text/event-stream; charset=utf-8"}

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=180: _FakeHttpResp([
            b'data: {"choices":[{"delta":{"content":"half "}}]}\n',
            b'data: {"error":{"message":"upstream quota exceeded"}}\n',
        ]),
    )
    with pytest.raises(RuntimeError, match="quota exceeded"):
        eng.generate(
            user_text="hi",
            profile_override={"id": "api", "provider": "openai_api", "base_url": "http://127.0.0.1:1234/v1", "model": "m"},
            on_stream=lambda _e: None,
        )

    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout=180: _FakeHttpResp([
            b'data: {"choices":[{"delta":{"content":"truncated"}}]}\n',
        ]),
    )
    with pytest.raises(RuntimeError, match="异常中断"):
        eng.generate(
            user_text="hi",
            profile_override={"id": "api", "provider": "openai_api", "base_url": "http://127.0.0.1:1234/v1", "model": "m"},
            on_stream=lambda _e: None,
        )

    # P1-7: Cancelling before first body token preserves prior auto_latest output & reports cancelled=True
    cfg.update({
        "llm": {
            "profiles": [
                {"id": "cancel-role", "name": "Cancel Role", "provider": "openai_api", "model": "m", "fallback_policy": "fail_fast"}
            ]
        }
    })
    db = PromptDatabase(tmp_path / "data" / "every_prompt.db")
    wc = WildcardEngine(config_manager=cfg, index_dir=tmp_path / "idx")

    class _CancelLLM:
        def __init__(self):
            self.mode = "ok"

        def profile_supports_vision(self, _p):
            return False

        def generate(self, **kwargs):
            if self.mode == "cancel_empty":
                return {"ok": True, "text": "", "cancelled": True, "provider": "openai_api", "model": "m"}
            if self.mode == "fail":
                raise RuntimeError("boom")
            return {"ok": True, "text": "good previous answer", "provider": "openai_api", "model": "m"}

    c_llm = _CancelLLM()
    pipe = PromptPipeline(
        config_manager=cfg,
        db=db,
        wildcards=wc,
        llm=c_llm,
        attachments=AttachmentStore(tmp_path / "att"),
    )
    r1 = pipe.execute_chat_messages(session_id="s_cancel", engine="llm:cancel-role", text="first")
    assert r1["prompt"] == "good previous answer"
    c_llm.mode = "cancel_empty"
    cancel_ev = threading.Event()
    cancel_ev.set()
    r2 = pipe.execute_chat_messages(
        session_id="s_cancel", engine="llm:cancel-role", text="should not become output", cancel_event=cancel_ev
    )
    assert r2["cancelled"] is True
    assert r2["prompt"] == "good previous answer"
    assert all(m["text"] != "should not become output" for m in r2["messages"])

    # P1-21: Role-level `fail_fast` overrides global `fallback_to_cache`
    first_agent = r1["agent_messages"][0]
    db.update_message(first_agent["id"], {"locked": False})
    c_llm.mode = "fail"
    from xcn_every_prompt.pipeline import ReplayContractError

    with pytest.raises(ReplayContractError):
        pipe.replay_session_pipeline("s_cancel", seed=99)

    # P1-21b: Deleted role with global `fallback_to_cache` falls back cleanly without UnboundLocalError
    cfg.update({"llm": {"profiles": []}})
    rep_deleted = pipe.replay_session_pipeline("s_cancel", seed=100)
    assert rep_deleted["fallback_seqs"] == [first_agent["seq"]]


def test_llama_server_modern_load_mode_and_legacy_no_mmap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify both modern `llama.cpp b13548` (`--load-mode dio|none|mmap`, `--no-warmup`,
    `--fit off`, `--cache-ram`) and legacy `--no-mmap` binary compatibility."""
    model_file = tmp_path / "big-demo.gguf"
    model_file.write_bytes(b"GGUF" + b"\x00" * 65536)

    # --- A) Modern b13548 CLI (rejects removed `--no-mmap`) ---
    modern_argv = tmp_path / "modern_argv.json"
    modern_srv = _write_fake_llama_server(
        tmp_path / "modern_srv.py", argv_log_file=modern_argv, modern_cli=True
    )
    monkeypatch.setenv("XCN_LLAMA_SERVER_PATH", str(modern_srv))

    cfg = ConfigManager(data_dir=tmp_path / "data_modern")
    cfg.update({
        "paths": {"auto_discover_comfy_assets": False},
        "vram": {
            "free_comfy_vram_before_load": False,
            "preload_to_ram": True,
            "ram_reserve_gb": 6.0,
        },
        "llm": {
            "profiles": [{
                "id": "win-gguf",
                "name": "Win GGUF",
                "provider": "llama_server",
                "model_path": str(model_file),
                "auto_unload": True,
                "use_mmap": "auto",
                "context_policy": "single_turn",
                "timeout_sec": 15,
            }],
        },
    })
    lc = ModelLifecycleManager()
    eng = LLMEngine(config_manager=cfg, lifecycle=lc)

    # Track that automatic Python warm_model_to_ram is NOT called when using dio/none
    warm_calls: List[str] = []
    monkeypatch.setattr(eng, "warm_model_to_ram", lambda *a, **kw: warm_calls.append("called") or {"warmed": True})

    try:
        # 1) Tight RAM on Windows GPU + modern binary -> `--load-mode dio`, `--no-warmup`, `--fit off`, `--cache-ram 0`
        monkeypatch.setattr(
            llm_engine_mod,
            "get_ram_info",
            lambda: {"total_mb": 32768, "available_mb": 4000, "used_mb": 28768, "used_percent": 88},
        )
        res_dio = eng.generate(user_text="probe-dio", profile_id="win-gguf")
        assert res_dio["ok"] is True
        calls = json.loads(modern_argv.read_text(encoding="utf-8"))
        argv_dio = calls[-1]
        assert "--no-mmap" not in argv_dio
        assert "--no-warmup" in argv_dio
        assert argv_dio[argv_dio.index("--fit") + 1] == "off"
        assert argv_dio[argv_dio.index("--cache-ram") + 1] == "0"
        if os.name == "nt":
            assert argv_dio[argv_dio.index("--load-mode") + 1] == "dio"
            assert warm_calls == []

        # 2) Abundant RAM on Windows GPU + modern binary -> `--load-mode none`
        monkeypatch.setattr(
            llm_engine_mod,
            "get_ram_info",
            lambda: {"total_mb": 65536, "available_mb": 40000, "used_mb": 25536, "used_percent": 39},
        )
        res_none = eng.generate(user_text="probe-none", profile_id="win-gguf")
        assert res_none["ok"] is True
        calls = json.loads(modern_argv.read_text(encoding="utf-8"))
        argv_none = calls[-1]
        assert "--no-mmap" not in argv_none
        if os.name == "nt":
            assert argv_none[argv_none.index("--load-mode") + 1] == "none"

        # 3) Explicit `use_mmap=False` on modern binary -> `--load-mode none` (NEVER `--no-mmap`)
        res_off = eng.generate(
            user_text="probe-off",
            profile_id="win-gguf",
            profile_override={"use_mmap": False, "flash_attn": False},
        )
        assert res_off["ok"] is True
        calls = json.loads(modern_argv.read_text(encoding="utf-8"))
        argv_off = calls[-1]
        assert "--no-mmap" not in argv_off
        assert argv_off[argv_off.index("--load-mode") + 1] == "none"
        assert argv_off[argv_off.index("--flash-attn") + 1] == "off"
    finally:
        eng.unload()

    # --- B) Legacy binary (no `--load-mode`, supports `--no-mmap`) ---
    legacy_argv = tmp_path / "legacy_argv.json"
    legacy_srv = _write_fake_llama_server(
        tmp_path / "legacy_srv.py", argv_log_file=legacy_argv, modern_cli=False
    )
    monkeypatch.setenv("XCN_LLAMA_SERVER_PATH", str(legacy_srv))
    eng2 = LLMEngine(config_manager=cfg, lifecycle=ModelLifecycleManager())
    try:
        monkeypatch.setattr(
            llm_engine_mod,
            "get_ram_info",
            lambda: {"total_mb": 32768, "available_mb": 4000, "used_mb": 28768, "used_percent": 88},
        )
        res_leg1 = eng2.generate(user_text="leg1", profile_id="win-gguf")
        assert res_leg1["ok"] is True
        calls = json.loads(legacy_argv.read_text(encoding="utf-8"))
        assert "--no-mmap" not in calls[-1]
        assert "--load-mode" not in calls[-1]

        res_leg2 = eng2.generate(
            user_text="leg2",
            profile_id="win-gguf",
            profile_override={"use_mmap": False, "flash_attn": False},
        )
        assert res_leg2["ok"] is True
        calls = json.loads(legacy_argv.read_text(encoding="utf-8"))
        assert "--no-mmap" in calls[-1]
        fa_idx = calls[-1].index("--flash-attn")
        assert calls[-1][fa_idx + 1] == "off"
    finally:
        eng2.unload()


@pytest.fixture
def noisy_vlm(tmp_path, monkeypatch):
    fake_srv = _write_fake_llama_server(tmp_path / "noisy_llama_server.py")
    monkeypatch.setenv("XCN_LLAMA_SERVER_PATH", str(fake_srv))
    image = tmp_path / "图片.png"
    image.write_bytes(b"abc")
    model = tmp_path / "ToriiGate 4.8B.gguf"
    broken = tmp_path / "broken-ToriiGate.gguf"
    load_hang = tmp_path / "load-hang-ToriiGate.gguf"
    proj = tmp_path / "mmproj-ToriiGate.gguf"
    for f in (model, broken, load_hang, proj):
        f.touch()
    return {
        "binary_path": str(fake_srv),
        "model_path": str(model),
        "broken_model_path": str(broken),
        "load_hang_model_path": str(load_hang),
        "mmproj_path": str(proj),
        "image_paths": [str(image)],
    }


def test_managed_llama_server_vision_stages_large_body_and_idle_timeout(noisy_vlm):
    srv = llm_engine_mod._ManagedLlamaServer()
    binary = noisy_vlm["binary_path"]
    events = []
    try:
        payload = dict(
            noisy_vlm,
            user_text="slow",
            loading_vram_timeout_sec=8,
            history_messages=[{"role": "user", "content": "图" * 70000}],
        )
        res = srv.generate(binary, payload, timeout_sec=1, on_event=events.append)
        assert res["text"] == "图生图" and res["used_vision"]
        assert [e.get("stage") for e in events if e["type"] == "stage"] == ["starting_worker", "loading_vram", "prefill"]
        assert len(srv._log_tail) <= 80
        assert srv._log_tail
        with pytest.raises(TimeoutError, match="prefill"):
            srv.generate(binary, dict(noisy_vlm, user_text="hang", loading_vram_timeout_sec=8), timeout_sec=1)
        assert not srv.is_alive() and not srv._lock.locked()
        assert srv.generate(binary, dict(noisy_vlm, user_text="重试"), timeout_sec=4)["text"] == "重试"
        with pytest.raises(RuntimeError, match="bad projector"):
            srv.generate(binary, dict(noisy_vlm, model_path=noisy_vlm["broken_model_path"]), timeout_sec=4)
        assert not srv.is_alive()
        with pytest.raises(FileNotFoundError, match="mmproj"):
            srv.generate(binary, dict(noisy_vlm, mmproj_path=""), timeout_sec=4)
    finally:
        srv.shutdown()


def test_managed_llama_server_cancel_during_loading_and_callback_failure(noisy_vlm):
    srv = llm_engine_mod._ManagedLlamaServer()
    binary = noisy_vlm["binary_path"]
    cancel = threading.Event()
    try:
        def stop(ev):
            if ev.get("stage") == "loading_vram":
                cancel.set()

        result = srv.generate(
            binary,
            dict(noisy_vlm, model_path=noisy_vlm["load_hang_model_path"]),
            cancel_event=cancel,
            on_event=stop,
            timeout_sec=5,
        )
        assert result["cancelled"] and not srv.is_alive()

        def broken_callback(ev):
            if ev["type"] == "delta":
                raise RuntimeError("SSE gone")

        with pytest.raises(RuntimeError, match="SSE gone"):
            srv.generate(binary, dict(noisy_vlm, user_text="old"), on_event=broken_callback)
        assert not srv.is_alive()
        assert srv.generate(binary, dict(noisy_vlm, user_text="new"))["text"] == "new"
    finally:
        srv.shutdown()


def test_gguf_waiter_cancel_does_not_evict_owner_and_low_memory_auto_maps(tmp_path, noisy_vlm):
    cfg = ConfigManager(data_dir=tmp_path / "cfg")
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    lc = ModelLifecycleManager()
    engine = LLMEngine(config_manager=cfg, lifecycle=lc)
    profile = {"provider": "llama_server", "model_path": noisy_vlm["model_path"],
               "mmproj_path": noisy_vlm["mmproj_path"], "use_mmap": "auto", "preload_to_ram": False}
    info = {"path": profile["model_path"], "mmproj_path": profile["mmproj_path"], "supports_vision": True}
    assert engine._resolve_effective_mmap(dict(profile, use_mmap=True), info, use_vision=True)
    assert not engine._resolve_effective_mmap(dict(profile, use_mmap=False), info, use_vision=True)
    assert engine._resolve_effective_load_mode(dict(profile, use_mmap="auto", n_gpu_layers=0), info, use_vision=True) == "mmap"
    lc.acquire("other", "current job", free_comfy_vram=False)
    cancel = threading.Event()
    results = []
    stages = []
    waiter = threading.Thread(target=lambda: results.append(engine.generate(
        user_text="test", profile_override=profile, cancel_event=cancel, on_stream=stages.append)))
    try:
        waiter.start()
        time.sleep(.15)
        cancel.set()
        waiter.join(timeout=3)
        assert not waiter.is_alive() and results[0]["cancelled"]
        assert lc.status()["active_slot"] == "other" and lc._exec_lock.locked()
        assert stages[0]["stage"] == "waiting_vram"
    finally:
        lc.release("other")
        waiter.join(timeout=4)
        engine.unload()


def test_autodetect_projector_and_vlm_failure_releases_slot(noisy_vlm, tmp_path, monkeypatch):
    cfg = ConfigManager(data_dir=tmp_path / "cfg")
    cfg.update({"paths": {"auto_discover_comfy_assets": False}, "vram": {"free_comfy_vram_before_load": False}})
    (tmp_path / "mmproj-A-unrelated.gguf").touch()
    lc = ModelLifecycleManager()
    eng = LLMEngine(config_manager=cfg, lifecycle=lc)
    profile = {"provider": "llama_server", "model_path": noisy_vlm["model_path"], "preload_to_ram": False,
               "timeout_sec": 3, "prefill_timeout_sec": 1, "auto_unload": False}
    assert eng._resolve_local_model_info(profile)["mmproj_path"] == noisy_vlm["mmproj_path"]
    with pytest.raises(FileNotFoundError):
        eng._resolve_local_model_info(dict(profile, model_path="missing-model.gguf"))
    stream = []
    # An unrelated Comfy interrupt must not cancel the Web APP stream.
    monkeypatch.setattr(llm_engine_mod, "_is_comfy_interrupted", lambda: True)
    try:
        with pytest.raises(TimeoutError, match="prefill"):
            eng.generate(user_text="hang", profile_override=profile, image_paths=noisy_vlm["image_paths"],
                         on_stream=stream.append, cancel_event=threading.Event())
        assert not eng._llama_server.is_alive()
        assert not lc._exec_lock.locked() and lc.status()["state"] == "idle"
        assert [e["stage"] for e in stream if e.get("type") == "stage"] == [
            "waiting_vram", "starting_worker", "loading_vram", "prefill"]
        res = eng.generate(user_text="重试", profile_override=profile, image_paths=noisy_vlm["image_paths"],
                           cancel_event=threading.Event(), on_stream=stream.append)
        assert res["text"] == "重试" and res["used_vision"]
        assert any(e.get("stage") == "generating" for e in stream)
    finally:
        lc.unload_all(include_comfy=False)


def test_sse_toriigate_image_after_other_workflow_stop_and_retry(tmp_path, monkeypatch, noisy_vlm):
    from PIL import Image
    from tests.test_projects_and_run_lifecycle import _bound_graph, _install_fake_routes, _make_isolated_env

    cfg, db, store, pipe, workflows = _make_isolated_env(tmp_path)
    cfg.update({
        "paths": {"auto_discover_comfy_assets": False},
        "vram": {"free_comfy_vram_before_load": False, "preload_to_ram": False},
        "llm": {"profiles": [{"id": "vlm", "name": "ToriiGate 4.8B 0.5", "provider": "llama_server",
                              "model_path": noisy_vlm["model_path"], "mmproj_path": noisy_vlm["mmproj_path"],
                              "timeout_sec": 5, "auto_unload": True}]},
    })
    lc = ModelLifecycleManager()
    pipe.llm = LLMEngine(config_manager=cfg, lifecycle=lc)
    monkeypatch.setattr("xcn_every_prompt.lifecycle._default_lifecycle", lc)
    app, _, runs = _install_fake_routes(monkeypatch, cfg, db, pipe, workflows)
    a, b = db.create_project("anima-t2.json"), db.create_project("b.json")
    sid = db.create_session(title="图生图", project_id=a["id"])["id"]
    other = db.create_session(title="另一个工作流", project_id=b["id"])
    runs.on_execution_start("p-b", prompt_graph=_bound_graph(b, other), pipeline=pipe)
    runs.on_execution_end("p-b", pipeline=pipe)
    attachment = store.save_pil(Image.new("RGB", (2, 2), "red"), "ref.png")

    async def check():
        async with TestClient(TestServer(app)) as client:
            path = f"/xcn_every_prompt/sessions/{sid}/messages/stream"
            payload = {"engines": ["llm:vlm"], "attachments": [attachment], "text": "hang", "stream_token": "stop-vlm"}
            response = await client.post(path, json=payload)
            await asyncio.wait_for(response.content.readuntil(b'"prefill"'), timeout=7)
            duplicate = await client.post(path, json=payload)
            assert duplicate.status == 409
            cancel = await client.post("/xcn_every_prompt/stream/cancel", json={"stream_token": "stop-vlm"})
            assert (await cancel.json())["cancelled"]
            await asyncio.wait_for(response.read(), timeout=5)
            assert not pipe.llm._llama_server.is_alive() and lc.status()["state"] == "idle"
            retry = await client.post(path, json={**payload, "text": "图生图", "stream_token": "retry-vlm"})
            frames = _parse_sse_frames(await retry.text())
            stages = [e["stage"] for kind, e in frames if kind == "agent_stage"]
            assert "loading_vram" in stages and "prefill" in stages and "generating" in stages
            assert frames[-1][0] == "complete"
            assert frames[-1][1]["agent_messages"][0]["text"] == "图生图"
            assert frames[-1][1]["lifecycle"]["state"] == "idle"

    try:
        asyncio.run(check())
        assert not db.list_messages(other["id"])
        assert not db.get_project_cached_api_prompt(a["id"])
    finally:
        pipe.llm.unload()
