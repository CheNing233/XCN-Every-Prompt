"""Tests for automatic platform/GPU-aware official `llama-server` provisioning."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

import pytest
from aiohttp.test_utils import TestClient, TestServer

from xcn_every_prompt import llama_server_installer as installer
from xcn_every_prompt.config import ConfigManager
from xcn_every_prompt.engines.llm_engine import LLMEngine
from xcn_every_prompt.lifecycle import ModelLifecycleManager


def _sample_releases() -> List[Dict[str, Any]]:
    return [
        # Mimic tag like v1.2.0 that has no llama-server binary assets
        {"tag_name": "v1.2.0", "draft": False, "assets": []},
        {
            "tag_name": "b13548",
            "draft": False,
            "assets": [
                {"name": "llama-b13548-bin-win-cuda-13.5-x64.zip", "size": 229 * 1048576, "browser_download_url": "https://example.invalid/cuda135.zip"},
                {"name": "cudart-llama-bin-win-cuda-13.5-x64.zip", "size": 406 * 1048576, "browser_download_url": "https://example.invalid/cudart135.zip"},
                {"name": "llama-b13548-bin-win-cuda-12.4-x64.zip", "size": 389 * 1048576, "browser_download_url": "https://example.invalid/cuda124.zip"},
                {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "size": 373 * 1048576, "browser_download_url": "https://example.invalid/cudart124.zip"},
                {"name": "llama-b13548-bin-win-vulkan-x64.zip", "size": 30 * 1048576, "browser_download_url": "https://example.invalid/vulkan.zip"},
                {"name": "llama-b13548-bin-win-cpu-x64.zip", "size": 26 * 1048576, "browser_download_url": "https://example.invalid/cpu.zip"},
                {"name": "llama-b13548-bin-macos-arm64.tar.gz", "size": 22 * 1048576, "browser_download_url": "https://example.invalid/macos.tar.gz"},
            ],
        },
    ]


def test_select_release_assets_respects_driver_cuda_ceiling_and_fallbacks():
    rels = _sample_releases()

    # Driver CUDA 13.4 MUST NOT pick cuda-13.5; must pick cuda-12.4 + paired cudart-12.4
    p134 = installer.select_release_assets(rels, {"os": "windows", "arch": "x64", "driver_cuda": (13, 4)}, backend="auto")
    assert p134["tag"] == "b13548"
    assert p134["backend"] == "cuda-12.4"
    assert p134["asset"]["name"] == "llama-b13548-bin-win-cuda-12.4-x64.zip"
    assert p134["cudart_asset"]["name"] == "cudart-llama-bin-win-cuda-12.4-x64.zip"

    # Driver CUDA 13.5 picks cuda-13.5 + paired cudart-13.5
    p135 = installer.select_release_assets(rels, {"os": "windows", "arch": "x64", "driver_cuda": (13, 5)}, backend="auto")
    assert p135["backend"] == "cuda-13.5"
    assert p135["cudart_asset"]["name"] == "cudart-llama-bin-win-cuda-13.5-x64.zip"

    # Non-NVIDIA Windows auto-picks Vulkan GPU
    p_vk = installer.select_release_assets(rels, {"os": "windows", "arch": "x64", "driver_cuda": None}, backend="auto")
    assert p_vk["backend"] == "vulkan"
    assert p_vk["cudart_asset"] is None

    # Explicit CPU override
    p_cpu = installer.select_release_assets(rels, {"os": "windows", "arch": "x64", "driver_cuda": (13, 4)}, backend="cpu")
    assert p_cpu["backend"] == "cpu"

    # macOS arm64 picks Metal archive
    p_mac = installer.select_release_assets(rels, {"os": "macos", "arch": "arm64", "driver_cuda": None}, backend="auto")
    assert p_mac["backend"] == "metal"
    assert p_mac["asset"]["name"].endswith("macos-arm64.tar.gz")


def test_extract_runtime_archive_filters_cli_tools_and_blocks_zipslip(tmp_path: Path):
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("build/bin/llama-server.exe", b"EXE")
        zf.writestr("build/bin/llama.dll", b"DLL1")
        zf.writestr("build/bin/ggml-cuda.dll", b"DLL2")
        zf.writestr("build/bin/mtmd.dll", b"DLL3")
        zf.writestr("build/bin/llama-bench.exe", b"SKIP1")
        zf.writestr("build/bin/llama-cli.exe", b"SKIP2")
        zf.writestr("README.md", b"SKIP3")

    out_dir = tmp_path / "extracted"
    files = installer.extract_runtime_archive(good_zip, out_dir)
    assert set(files) == {"llama-server.exe", "llama.dll", "ggml-cuda.dll", "mtmd.dll"}
    assert not (out_dir / "llama-bench.exe").exists()
    assert not (out_dir / "llama-cli.exe").exists()

    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../outside.dll", b"EVIL")
    with pytest.raises(ValueError, match="Unsafe archive entry"):
        installer.extract_runtime_archive(evil_zip, tmp_path / "out_evil")


def test_install_llama_server_downloads_verifies_cudart_fallback_and_writes_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("XCN_LLAMA_SERVER_PATH", raising=False)
    monkeypatch.setattr("shutil.which", lambda _n: None)

    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    main_zip = tmp_path / "llama-b13548-bin-win-cuda-12.4-x64.zip"
    cudart_zip = tmp_path / "cudart-llama-bin-win-cuda-12.4-x64.zip"
    with zipfile.ZipFile(main_zip, "w") as zf:
        zf.writestr(f"nested/{exe_name}", b"FAKE_SERVER")
        zf.writestr("nested/ggml-cuda.dll", b"FAKE_CUDA")
        zf.writestr("nested/llama-cli.exe", b"IGNORED")
    with zipfile.ZipFile(cudart_zip, "w") as zf:
        zf.writestr("cudart64_12.dll", b"FAKE_CUDART")
        zf.writestr("cublas64_12.dll", b"FAKE_CUBLAS")

    files_by_path = {
        "/main.zip": main_zip.read_bytes(),
        "/cudart.zip": cudart_zip.read_bytes(),
    }

    class _AssetHandler(BaseHTTPRequestHandler):
        def log_message(self, _fmt, *_args):
            return

        def do_GET(self):
            payload = files_by_path.get(self.path)
            if payload is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _AssetHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    # Simulate verification failing before cudart64_12.dll is present, then passing once cudart is extracted
    def _fake_verify(bin_path: Path, *, extra_lib_dir=None):
        if (bin_path.parent / "cudart64_12.dll").is_file():
            return True, "version: b13548 (cuda-12.4)"
        return False, "missing cudart64_12.dll"

    monkeypatch.setattr(installer, "_verify_llama_server_binary", _fake_verify)

    releases = [{
        "tag_name": "b13548",
        "draft": False,
        "assets": [
            {
                "name": main_zip.name,
                "size": len(files_by_path["/main.zip"]),
                "browser_download_url": f"http://127.0.0.1:{port}/main.zip",
            },
            {
                "name": cudart_zip.name,
                "size": len(files_by_path["/cudart.zip"]),
                "browser_download_url": f"http://127.0.0.1:{port}/cudart.zip",
            },
        ],
    }]

    cfg = ConfigManager(resources_dir=tmp_path / "resources", runtime_dir=tmp_path / "runtime")
    progress_stages: List[str] = []
    swapped: List[str] = []
    try:
        res = installer.install_llama_server(
            cfg,
            backend="auto",
            force=True,
            on_progress=lambda st: progress_stages.append(str(st.get("stage"))),
            before_swap=lambda: swapped.append("stopped"),
            releases_override=releases,
            env_override={"os": "windows", "arch": "x64", "driver_cuda": (13, 4), "torch_cuda": (13, 0), "torch_lib_dir": None},
        )
    finally:
        srv.shutdown()
        srv.server_close()

    assert res["ok"] is True
    assert res["tag"] == "b13548"
    assert res["backend"] == "CUDA 12.4"
    assert swapped == ["stopped"]
    assert "downloading" in progress_stages and "extracting" in progress_stages and "done" in progress_stages

    # Installed cleanly into resources/bin/llama.cpp with cudart & manifest, without llama-cli.exe
    assert (cfg.llama_cpp_bin_dir / exe_name).is_file()
    assert (cfg.llama_cpp_bin_dir / "cudart64_12.dll").is_file()
    assert not (cfg.llama_cpp_bin_dir / "llama-cli.exe").exists()
    manifest = installer.read_installed_manifest(cfg.llama_cpp_bin_dir)
    assert manifest["tag"] == "b13548"
    assert manifest["cudart_asset"] == cudart_zip.name
    status = cfg.get_llama_server_status()
    assert status["found"] is True
    assert status["tag"] == "b13548"
    assert status["backend"] == "CUDA 12.4"


def test_first_run_gguf_generate_auto_installs_and_streams(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from tests.test_system_prompt_lifecycle_streaming import _write_fake_llama_server

    monkeypatch.delenv("XCN_LLAMA_SERVER_PATH", raising=False)
    monkeypatch.delenv("XCN_LLAMA_SERVER_AUTO_INSTALL", raising=False)
    monkeypatch.setattr("shutil.which", lambda _n: None)

    cfg = ConfigManager(resources_dir=tmp_path / "resources", runtime_dir=tmp_path / "runtime")
    cfg.update({
        "paths": {"auto_discover_comfy_assets": False},
        "vram": {"free_comfy_vram_before_load": False, "preload_to_ram": False},
    })
    fake_model = tmp_path / "demo.gguf"
    fake_model.write_bytes(b"GGUF" + b"\x00" * 1024)
    fake_srv = _write_fake_llama_server(tmp_path / "installed_fake_server.py")

    called: List[str] = []

    def _fake_install(config_manager, *, backend="auto", force=False, on_progress=None, cancel_event=None, before_swap=None):
        called.append(backend)
        if on_progress is not None:
            on_progress({"stage": "downloading", "percent": 50, "message": "正在自动下载官方 llama-server 50%…"})
        return {"ok": True, "path": str(fake_srv), "source": "plugin_bin", "tag": "b13548", "backend": "CUDA 12.4"}

    monkeypatch.setattr("xcn_every_prompt.engines.llm_engine.install_llama_server", _fake_install)

    lc = ModelLifecycleManager()
    eng = LLMEngine(config_manager=cfg, lifecycle=lc)
    events: List[Dict[str, Any]] = []
    try:
        res = eng.generate(
            user_text="hi",
            profile_override={
                "id": "auto-role",
                "provider": "llama_server",
                "model_path": str(fake_model),
                "auto_unload": True,
                "timeout_sec": 10,
            },
            on_stream=events.append,
        )
        assert called == ["auto"]
        assert res["ok"] is True
        assert "hello from" in res["text"]
        assert any(e.get("type") == "stage" and e.get("stage") == "installing_runtime" for e in events)

        # Explicit invalid custom path must raise FileNotFoundError instead of silently overriding user config
        cfg.update({"paths": {"llama_server_path": str(tmp_path / "nonexistent_llama_server.exe")}})
        with pytest.raises(FileNotFoundError):
            eng._resolve_or_install_llama_server()
    finally:
        eng.unload()


def test_runtime_status_and_install_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from tests.test_projects_and_run_lifecycle import _install_fake_routes, _make_isolated_env

    monkeypatch.delenv("XCN_LLAMA_SERVER_PATH", raising=False)
    monkeypatch.setattr("shutil.which", lambda _n: None)

    cfg, db, _store, pipe, workflows = _make_isolated_env(tmp_path)
    app, _, _ = _install_fake_routes(monkeypatch, cfg, db, pipe, workflows)

    def _fake_route_install(config_manager, *, backend="auto", force=False, before_swap=None):
        exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
        target = Path(config_manager.layout.llama_cpp_bin_dir) / exe_name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"FAKE")
        (target.parent / "manifest.json").write_text(
            json.dumps({"tag": "b13548", "backend_label": f"TEST-{backend}", "version": "b13548"}),
            encoding="utf-8",
        )
        return {"ok": True, "path": str(target), "tag": "b13548", "backend": f"TEST-{backend}", "message": "installed ok"}

    monkeypatch.setattr("xcn_every_prompt.routes.install_llama_server", _fake_route_install)

    async def check():
        async with TestClient(TestServer(app)) as client:
            r0 = await client.get("/xcn_every_prompt/llm/runtime_status")
            assert r0.status == 200
            d0 = await r0.json()
            assert d0["ok"] is True
            assert d0["llama_server"]["found"] is False

            r1 = await client.post("/xcn_every_prompt/llm/install_runtime", json={"backend": "vulkan", "force": True})
            assert r1.status == 200
            d1 = await r1.json()
            assert d1["ok"] is True
            assert d1["llama_server"]["found"] is True
            assert d1["llama_server"]["tag"] == "b13548"
            assert d1["llama_server"]["backend"] == "TEST-vulkan"

    asyncio.run(check())
