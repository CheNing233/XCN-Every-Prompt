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

    # Simulate verification failing before cudart64_12.dll is present (even if --version succeeded), then passing with CUDA0
    def _fake_verify(bin_path: Path, *, extra_lib_dir=None, expected_backend="cpu"):
        if (bin_path.parent / "cudart64_12.dll").is_file():
            return True, "version: b13548 (cuda-12.4)", ["CUDA0: NVIDIA GeForce RTX 5080 (16275 MiB)"]
        return False, "CUDA 后端未加载（--list-devices 未检测到 CUDA 设备）", []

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
    assert manifest["devices"] == ["CUDA0: NVIDIA GeForce RTX 5080 (16275 MiB)"]
    status = cfg.get_llama_server_status()
    assert status["found"] is True
    assert status["tag"] == "b13548"
    assert status["backend"] == "CUDA 12.4"
    assert status["devices"] == ["CUDA0: NVIDIA GeForce RTX 5080 (16275 MiB)"]
    assert status["needs_gpu_repair"] is False


def test_verify_binary_rejects_cuda_backend_when_list_devices_returns_none(tmp_path: Path):
    fake_bin = tmp_path / "fake_llama_server.py"
    fake_bin.write_text(
        """
import sys
from pathlib import Path
if "--version" in sys.argv:
    print("version: b13548")
    sys.exit(0)
if "--list-devices" in sys.argv:
    print("Available devices:")
    if (Path(__file__).parent / "cudart64_12.dll").is_file():
        print("  CUDA0: NVIDIA GeForce RTX 5080 Laptop GPU (16275 MiB)")
    else:
        print("  (none)")
    sys.exit(0)
""",
        encoding="utf-8",
    )
    # Without cudart64_12.dll, --version succeeds (0) yet --list-devices is (none) -> MUST fail CUDA verify!
    ok1, msg1, devs1 = installer._verify_llama_server_binary(fake_bin, expected_backend="cuda-12.4")
    assert ok1 is False
    assert "CUDA" in msg1
    assert devs1 == []

    # With cudart64_12.dll present, --list-devices lists CUDA0 -> verify succeeds!
    (tmp_path / "cudart64_12.dll").write_bytes(b"DLL")
    ok2, ver2, devs2 = installer._verify_llama_server_binary(fake_bin, expected_backend="cuda-12.4")
    assert ok2 is True
    assert "b13548" in ver2
    assert devs2 == ["CUDA0: NVIDIA GeForce RTX 5080 Laptop GPU (16275 MiB)"]
    assert installer.extract_device_id(devs2[0]) == "CUDA0"


def test_find_missing_cuda_dlls_and_device_pinning_prevents_silent_cpu_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from tests.test_system_prompt_lifecycle_streaming import _write_fake_llama_server

    # 1) Deterministic DLL check catches missing CUDA 12 triad before verification even runs
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("LD_LIBRARY_PATH", "")
    search_dir = tmp_path / "cuda_check"
    search_dir.mkdir()
    missing_all = installer.find_missing_cuda_runtime_dlls(12, [search_dir])
    assert len(missing_all) == 3
    for name in missing_all:
        (search_dir / name).write_bytes(b"DLL")
    assert installer.find_missing_cuda_runtime_dlls(12, [search_dir]) == []

    # 2) Managed llama-server pins `--device CUDA0` from manifest (and `--device none` when n_gpu_layers=0)
    srv_dir = tmp_path / "bin_dir"
    argv_log = tmp_path / "pin_argv.json"
    fake_srv = _write_fake_llama_server(srv_dir / "fake_llama_server.py", argv_log_file=argv_log)
    (srv_dir / "manifest.json").write_text(
        json.dumps({
            "tag": "b13548",
            "backend": "cuda-12.4",
            "backend_label": "CUDA 12.4",
            "devices": ["CUDA0: NVIDIA GeForce RTX 5080 Laptop GPU (16275 MiB)"],
            "device_ids": ["CUDA0"],
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("XCN_LLAMA_SERVER_PATH", str(fake_srv))
    model_file = tmp_path / "demo.gguf"
    model_file.write_bytes(b"GGUF" + b"\x00" * 1024)

    cfg = ConfigManager(resources_dir=tmp_path / "resources", runtime_dir=tmp_path / "runtime")
    cfg.update({
        "paths": {"auto_discover_comfy_assets": False},
        "vram": {"free_comfy_vram_before_load": False, "preload_to_ram": False},
    })
    eng = LLMEngine(config_manager=cfg, lifecycle=ModelLifecycleManager())
    try:
        r_gpu = eng.generate(
            user_text="hi",
            profile_override={
                "id": "gpu-role",
                "provider": "llama_server",
                "model_path": str(model_file),
                "n_gpu_layers": -1,
                "auto_unload": True,
                "timeout_sec": 10,
            },
        )
        assert r_gpu["ok"] is True
        assert r_gpu["device"] == "CUDA0: NVIDIA GeForce RTX 5080 Laptop GPU (16275 MiB)"
        calls = json.loads(argv_log.read_text(encoding="utf-8"))
        dev_idx = calls[-1].index("--device")
        assert calls[-1][dev_idx + 1] == "CUDA0"

        r_cpu = eng.generate(
            user_text="hi",
            profile_override={
                "id": "cpu-role",
                "provider": "llama_server",
                "model_path": str(model_file),
                "n_gpu_layers": 0,
                "auto_unload": True,
                "timeout_sec": 10,
            },
        )
        assert r_cpu["ok"] is True
        assert r_cpu["device"] == "CPU"
        calls = json.loads(argv_log.read_text(encoding="utf-8"))
        dev_idx2 = calls[-1].index("--device")
        assert calls[-1][dev_idx2 + 1] == "none"
    finally:
        eng.unload()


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
