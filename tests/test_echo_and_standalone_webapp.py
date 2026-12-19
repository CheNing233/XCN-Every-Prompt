"""Tests for Stage 1: ECHO passive role, XCN_Echo node, and standalone WebUI routes."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from xcn_every_prompt.config import ConfigManager
from xcn_every_prompt.database import PromptDatabase
from xcn_every_prompt.echo import record_echo_message, resolve_echo_session_id
from xcn_every_prompt.nodes import NODE_CLASS_MAPPINGS, XCN_Echo, XCN_EveryPrompt
from xcn_every_prompt.paths import PluginLayout
from xcn_every_prompt.pipeline import AttachmentStore, PromptPipeline
from xcn_every_prompt.wildcards import WildcardEngine


class _DummyEngine:
    pass


def _make_isolated_pipeline(tmp_path: Path):
    layout = PluginLayout(
        resources_dir=tmp_path / "resources",
        runtime_dir=tmp_path / "runtime",
        is_default_plugin_layout=False,
        flat_db_path=False,
    )
    layout.ensure_directories()
    cfg = ConfigManager(layout=layout)
    db = PromptDatabase(
        db_path=layout.db_path,
        rules_dir=layout.rules_dir,
        prompts_dir=layout.prompts_dir,
        config_manager=cfg,
    )
    wc = WildcardEngine(config_manager=cfg, index_dir=layout.wildcard_index_dir)
    atts = AttachmentStore(layout.attachments_dir)
    pipe = PromptPipeline(
        config_manager=cfg,
        db=db,
        wildcards=wc,
        wd14=_DummyEngine(),
        llm=_DummyEngine(),
        attachments=atts,
    )
    return layout, cfg, db, pipe


def test_xcn_echo_node_image_and_auto_session_routing(tmp_path: Path):
    assert "XCN_Echo" in NODE_CLASS_MAPPINGS
    _, _, db, pipe = _make_isolated_pipeline(tmp_path)
    db.ensure_session("sess_art", title="画图会话")

    # Seed an existing prompt bubble so we can prove ECHO never hijacks auto_latest!
    db.add_message(
        session_id="sess_art",
        kind="user",
        actor={"id": "direct", "name": "用户", "origin": "user", "protocol": "LOCAL"},
        raw_text="1girl, silver hair, night sky",
        rendered_text="1girl, silver hair, night sky",
        text="1girl, silver hair, night sky",
        locked=True,
    )

    graph = {
        "10": {
            "class_type": "XCN_EveryPrompt",
            "inputs": {
                "composer_state": json.dumps({"session_id": "sess_art", "snapshot_mode": "session"}),
            },
        }
    }

    # 4D float32 batch image tensor (2, 16, 16, 3)
    batch_arr = np.zeros((2, 16, 16, 3), dtype=np.float32)
    batch_arr[0, :, :, 0] = 0.9
    batch_arr[1, :, :, 2] = 0.8

    echo_node = XCN_Echo(pipeline=pipe)
    echo_inputs = XCN_Echo.INPUT_TYPES()
    # session_id is optional forceInput slot with empty default
    assert "session_id" in echo_inputs["optional"]
    assert echo_inputs["optional"]["session_id"][1]["default"] == ""
    assert echo_inputs["optional"]["session_id"][1]["forceInput"] is True
    assert "path" in echo_inputs["required"]
    assert "filename" in echo_inputs["required"]
    assert echo_inputs["required"]["save_metadata_to_output"][1]["default"] is True

    out = echo_node.execute(
        role_name="出图节点",
        session_id="",
        save_to_output=False,
        images=batch_arr,
        caption="seed 42 成品",
        filename="demo_art",
        _xcn_prompt_graph=graph,
        _xcn_unique_id="99",
    )
    assert out["result"] == ()
    echo_ui = out["ui"]["xcn_echo"][0]
    assert echo_ui["session_id"] == "sess_art"
    assert echo_ui["actor"]["protocol"] == "ECHO"
    assert echo_ui["actor"]["origin"] == "echo"
    assert echo_ui["actor"]["name"] == "出图节点"
    assert echo_ui["count"] == 2
    assert echo_ui["snapshot_id"] is not None

    # Static session stays untouched by XCN_Echo node run (echo media lives on the run snapshot!)
    msgs_before_pin = db.list_messages("sess_art")
    assert len(msgs_before_pin) == 1
    snaps = db.list_run_snapshots("sess_art")
    assert len(snaps) == 1
    assert snaps[0]["id"] == echo_ui["snapshot_id"]
    assert len(snaps[0]["echo_media"]) == 2
    assert all(a["media_type"] == "image" for a in snaps[0]["echo_media"])

    # Explicitly pinning snapshot echo materializes it as a locked, non-replayable ECHO message
    pin_res = db.pin_snapshot_echo_to_session(snaps[0]["id"])
    msgs = db.list_messages("sess_art")
    assert len(msgs) == 2
    echo_msg = pin_res["message"]
    assert echo_msg["kind"] == "agent"
    assert echo_msg["locked"] is True
    assert echo_msg["actor"]["protocol"] == "ECHO"
    assert echo_msg["meta"]["replayable"] is False
    assert len(echo_msg["attachments"]) == 2
    assert all(a["media_type"] == "image" for a in echo_msg["attachments"])

    # ECHO message cannot be unlocked for prompt replay
    with pytest.raises(ValueError):
        db.update_message(echo_msg["id"], {"locked": False})

    # Echoed images ARE available in list_session_images (for VLM / Image output reuse)
    sess_imgs = db.list_session_images("sess_art")
    assert len(sess_imgs) == 2

    # ECHO caption MUST NOT hijack auto_latest primary prompt output!
    core = db.assemble_session_core("sess_art")
    assert core["core_text"] == "1girl, silver hair, night sky"
    asm = pipe.assemble_session_output("sess_art")
    assert asm["prompt"] == "1girl, silver hair, night sky"
    assert asm["replay_summary"]["unlocked_seqs"] == []


def test_echo_video_vhs_and_video_object_never_pollute_session_images(tmp_path: Path):
    _, _, db, pipe = _make_isolated_pipeline(tmp_path)
    db.ensure_session("sess_vid", title="视频会话")

    # 1) Simulate VHS_FILENAMES: (True, [preview.png, output.mp4]) -> prefers .mp4
    fake_out_dir = tmp_path / "comfy_out"
    fake_out_dir.mkdir(parents=True)
    preview_png = fake_out_dir / "vhs_0001.png"
    Image.new("RGB", (8, 8), (120, 80, 200)).save(preview_png)
    fake_mp4 = fake_out_dir / "vhs_0001.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)

    res_vhs = record_echo_message(
        session_id="sess_vid",
        role_name="视频生成",
        video=(True, [str(preview_png), str(fake_mp4)]),
        pipeline=pipe,
        comfy_output_dir=fake_out_dir,
        emit_event=False,
    )
    assert len(res_vhs["attachments"]) == 1
    vid_att = res_vhs["attachments"][0]
    assert vid_att["media_type"] == "video"
    assert vid_att["mime"] == "video/mp4"
    assert vid_att["url"].startswith("/view?filename=vhs_0001.mp4")

    # 2) Simulate native ComfyUI VIDEO object with .save_to(path)
    class _FakeComfyVideo:
        def save_to(self, path: str) -> None:
            Path(path).write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 48)

    res_obj = record_echo_message(
        session_id="sess_vid",
        role_name="原生视频",
        video=_FakeComfyVideo(),
        filename_prefix="wan_clip",
        pipeline=pipe,
        comfy_output_dir=fake_out_dir,
        emit_event=False,
    )
    assert len(res_obj["attachments"]) == 1
    assert res_obj["attachments"][0]["media_type"] == "video"
    assert res_obj["attachments"][0]["filename"].endswith(".mp4")

    # Videos must NOT show up as PIL-readable session images
    assert db.list_session_images("sess_vid") == []

    # Path traversal in dict ref must be rejected cleanly
    res_bad = record_echo_message(
        session_id="sess_vid",
        role_name="安全测试",
        attachments=[{"filename": "secret.mp4", "subfolder": "../../outside", "type": "output"}],
        caption="safe",
        pipeline=pipe,
        comfy_output_dir=fake_out_dir,
        emit_event=False,
    )
    assert res_bad["attachments"] == []


def test_echo_does_not_bust_xcn_every_prompt_is_changed(tmp_path: Path, monkeypatch):
    import xcn_every_prompt.config as cfg_mod
    import xcn_every_prompt.database as db_mod
    import xcn_every_prompt.nodes as nodes_mod
    import xcn_every_prompt.pipeline as pipe_mod

    _, cfg, db, pipe = _make_isolated_pipeline(tmp_path)
    monkeypatch.setattr(cfg_mod, "_default_config_manager", cfg)
    monkeypatch.setattr(db_mod, "_default_db", db)
    monkeypatch.setattr(pipe_mod, "_default_pipeline", pipe)
    monkeypatch.setattr(nodes_mod, "get_config_manager", lambda: cfg)
    monkeypatch.setattr(nodes_mod, "get_database", lambda: db)
    monkeypatch.setattr(nodes_mod, "get_pipeline", lambda: pipe)

    db.ensure_session("sess_cache", title="缓存测试")
    db.add_message(
        session_id="sess_cache",
        kind="user",
        actor={"id": "direct", "name": "用户", "origin": "user", "protocol": "LOCAL"},
        raw_text="masterpiece, forest",
        rendered_text="masterpiece, forest",
        text="masterpiece, forest",
        locked=True,
    )
    cstate = json.dumps({"session_id": "sess_cache", "snapshot_mode": "session"})
    sig_before = XCN_EveryPrompt.IS_CHANGED(composer_state=cstate, seed=7)

    record_echo_message(
        session_id="sess_cache",
        role_name="出图回流",
        images=Image.new("RGB", (8, 8), (20, 40, 60)),
        save_to_output=False,
        pipeline=pipe,
        emit_event=False,
    )
    sig_after = XCN_EveryPrompt.IS_CHANGED(composer_state=cstate, seed=7)
    assert sig_before == sig_after


def test_resolve_echo_session_id_extra_pnginfo_precedence(tmp_path: Path):
    _, _, db, _ = _make_isolated_pipeline(tmp_path)
    db.ensure_session("s_one", title="S1")
    db.ensure_session("s_two", title="S2")

    # Explicit beats extra_pnginfo and graph
    assert (
        resolve_echo_session_id(
            "s_two",
            prompt_graph={"1": {"class_type": "XCN_EveryPrompt", "inputs": {"composer_state": '{"session_id":"s_one"}'}}},
            extra_pnginfo={"xcn_session_id": "s_one"},
            db=db,
        )
        == "s_two"
    )
    # Empty string triggers auto-resolution from extra_pnginfo even without XCN_EveryPrompt in graph
    assert resolve_echo_session_id("", extra_pnginfo={"xcn_session_id": "s_two"}, db=db) == "s_two"
    # Non-empty string is treated literally (not special "auto")
    assert resolve_echo_session_id("auto", extra_pnginfo={"xcn_session_id": "s_two"}, db=db) == "auto"


def test_standalone_webapp_and_session_echo_routes(tmp_path: Path, monkeypatch):
    import xcn_every_prompt.config as cfg_mod
    import xcn_every_prompt.database as db_mod
    import xcn_every_prompt.pipeline as pipe_mod
    import xcn_every_prompt.routes as routes_mod

    _, cfg, db, pipe = _make_isolated_pipeline(tmp_path)
    monkeypatch.setattr(cfg_mod, "_default_config_manager", cfg)
    monkeypatch.setattr(db_mod, "_default_db", db)
    monkeypatch.setattr(pipe_mod, "_default_pipeline", pipe)
    monkeypatch.setattr(routes_mod, "get_config_manager", lambda: cfg)
    monkeypatch.setattr(routes_mod, "get_database", lambda: db)
    monkeypatch.setattr(routes_mod, "get_pipeline", lambda: pipe)
    monkeypatch.setattr(routes_mod, "_ROUTES_REGISTERED", False)

    fake_webapp_dir = tmp_path / "fake_webapp"
    fake_webapp_dir.mkdir(parents=True)
    (fake_webapp_dir / "xcn_webapp.js").write_text("console.log('xcn webapp');", encoding="utf-8")
    (fake_webapp_dir / "webapp.css").write_text(".xcn-scope{}", encoding="utf-8")
    monkeypatch.setattr(routes_mod, "_WEBAPP_DIR", fake_webapp_dir)

    route_table = web.RouteTableDef()

    class _FakePromptServer:
        instance = types.SimpleNamespace(routes=route_table, send_sync=lambda *_a, **_kw: None, sockets={})

    fake_server_mod = types.ModuleType("server")
    fake_server_mod.PromptServer = _FakePromptServer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "server", fake_server_mod)

    assert routes_mod.register_routes() is True

    app = web.Application()
    app.add_routes(route_table)

    async def _run():
        async with TestClient(TestServer(app)) as client:
            # Standalone WebUI HTML routes
            for path in ("/xcn", "/xcn/", "/xcn_every_prompt/app"):
                r = await client.get(path)
                assert r.status == 200
                html = await r.text()
                assert "xcn-webapp-root" in html
                assert "/xcn_every_prompt/webapp/xcn_webapp.js" in html

            # Static webapp assets + traversal protection
            r_js = await client.get("/xcn_every_prompt/webapp/xcn_webapp.js")
            assert r_js.status == 200
            assert "xcn webapp" in await r_js.text()

            r_trav = await client.get("/xcn_every_prompt/webapp/../runtime/config.json")
            assert r_trav.status == 404

            # Session Echo REST endpoint
            db.ensure_session("sess_web", title="WebUI 会话")
            r_echo = await client.post(
                "/xcn_every_prompt/sessions/sess_web/echo",
                json={
                    "role_name": "历史回流 #3",
                    "caption": "来自 ComfyUI 历史",
                    "attachments": [
                        {"filename": "ComfyUI_0001_.png", "subfolder": "", "type": "output", "media_type": "image"}
                    ],
                },
            )
            assert r_echo.status == 200
            body = await r_echo.json()
            assert body["ok"] is True
            assert body["actor"]["protocol"] == "ECHO"
            assert body["actor"]["name"] == "历史回流 #3"
            assert len(body["messages"]) == 1
            assert body["messages"][0]["actor"]["origin"] == "echo"

    asyncio.run(_run())


def test_mcp_update_and_delete_message_crud_and_ownership(tmp_path: Path):
    from xcn_every_prompt.mcp_server import handle_mcp_jsonrpc

    _, cfg, db, pipe = _make_isolated_pipeline(tmp_path)
    db.ensure_session("sess_crud", title="CRUD 会话")
    user_msg = db.add_message(
        session_id="sess_crud",
        kind="user",
        actor={"id": "direct", "name": "用户", "origin": "user", "protocol": "LOCAL"},
        raw_text="original user prompt",
        rendered_text="original user prompt",
        text="original user prompt",
        locked=True,
    )
    events: list = []

    def _call(name: str, arguments: dict, *, is_loopback: bool = True, role=None):
        resp = asyncio.run(
            handle_mcp_jsonrpc(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": name, "arguments": arguments},
                },
                is_loopback=is_loopback,
                authenticated_role=role,
                broadcast_fn=lambda ev, pl: events.append((ev, pl)),
                config_manager=cfg,
                db=db,
                pipeline=pipe,
            )
        )
        result = resp["result"]
        return json.loads(result["content"][0]["text"]), bool(result["isError"])

    # 1) Create two messages as per-role MCP actor `codex`
    codex_role = {
        "id": "codex",
        "name": "Codex",
        "enabled": True,
        "allow_read_post": True,
        "allow_map": True,
        "allow_run": False,
        "allow_remote": False,
    }
    p1, err1 = _call("xcn_post_message", {"session_id": "sess_crud", "text": "test draft 1"}, role=codex_role)
    p2, err2 = _call("xcn_post_message", {"session_id": "sess_crud", "text": "test draft 2"}, role=codex_role)
    assert not err1 and not err2
    m1_id, m1_seq = p1["message"]["id"], p1["message"]["seq"]
    m2_id, m2_seq = p2["message"]["id"], p2["message"]["seq"]

    # Bind m1 into primary output so we verify delete cleans up output references too
    _, bind_err = _call(
        "xcn_bind_output",
        {
            "session_id": "sess_crud",
            "port_name": "prompt",
            "kind": "string",
            "items": [{"type": "message", "message_id": m1_id}],
        },
        role=codex_role,
    )
    assert not bind_err

    # 2) Update own message by seq
    upd, upd_err = _call(
        "xcn_update_message",
        {"session_id": "sess_crud", "seq": m1_seq, "text": "test draft 1 edited", "muted_from_ctx": True},
        role=codex_role,
    )
    assert not upd_err
    assert upd["message"]["text"] == "test draft 1 edited"
    assert upd["message"]["muted_from_ctx"] is True

    # 3) Per-role token CANNOT edit or delete another actor's (user's) message — atomic pre-check!
    forbid_upd, is_err = _call(
        "xcn_update_message",
        {"session_id": "sess_crud", "message_id": user_msg["id"], "text": "hijack"},
        role=codex_role,
    )
    assert is_err and forbid_upd["code"] == "FORBIDDEN_ACTOR"

    forbid_batch, is_err = _call(
        "xcn_delete_message",
        {"session_id": "sess_crud", "message_ids": [m1_id, user_msg["id"]]},
        role=codex_role,
    )
    assert is_err and forbid_batch["code"] == "FORBIDDEN_ACTOR"
    # Atomic pre-check guarantees m1 was NOT deleted when batch failed
    assert db.get_message(m1_id) is not None

    # 4) Per-role token CAN batch-delete its own messages (by message_id & seq) and clean output refs
    del_own, del_err = _call(
        "xcn_delete_message",
        {"session_id": "sess_crud", "message_id": m1_id, "seqs": [m2_seq]},
        role=codex_role,
    )
    assert not del_err
    assert set(del_own["deleted_ids"]) == {m1_id, m2_id}
    assert del_own["remaining_count"] == 1
    assert db.get_message(m1_id) is None and db.get_message(m2_id) is None
    assert del_own["assembled"]["prompt"] == "original user prompt"

    # 5) Local loopback host client (no role restriction) can update & delete any message
    host_del, host_err = _call(
        "xcn_delete_message",
        {"session_id": "sess_crud", "message_id": user_msg["id"]},
        is_loopback=True,
        role=None,
    )
    assert not host_err
    assert host_del["deleted_ids"] == [user_msg["id"]]
    assert host_del["remaining_count"] == 0
    assert any(ev == "xcn.session_updated" and pl.get("reason") == "mcp_delete_message" for ev, pl in events)

    # 6) final_only privacy session rejects update & delete
    db.ensure_session("sess_priv", title="隐私会话")
    priv_msg = db.add_message(
        session_id="sess_priv",
        kind="user",
        actor={"id": "direct", "name": "用户", "origin": "user", "protocol": "LOCAL"},
        text="secret",
        locked=True,
    )
    db.update_session("sess_priv", {"privacy_mode": "final_only"})
    priv_res, priv_err = _call("xcn_delete_message", {"message_id": priv_msg["id"]})
    assert priv_err and priv_res["code"] == "PRIVACY_FINAL_ONLY"


def test_mcp_tool_individual_disable_enable_enforcement(tmp_path: Path):
    from xcn_every_prompt.mcp_server import handle_mcp_jsonrpc, list_mcp_tools_status

    _, cfg, db, pipe = _make_isolated_pipeline(tmp_path)
    all_tools = list_mcp_tools_status(cfg)
    assert len(all_tools) == 9
    assert all(t["enabled"] is True for t in all_tools)

    # Disable xcn_delete_message individually
    cfg.update({"external_access": {"disabled_mcp_tools": ["xcn_delete_message"]}})
    updated_tools = {t["name"]: t["enabled"] for t in list_mcp_tools_status(cfg)}
    assert updated_tools["xcn_delete_message"] is False
    assert updated_tools["xcn_list_sessions"] is True

    # tools/list omits disabled tool
    list_resp = asyncio.run(
        handle_mcp_jsonrpc(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            config_manager=cfg,
            db=db,
            pipeline=pipe,
        )
    )
    listed_names = [t["name"] for t in list_resp["result"]["tools"]]
    assert "xcn_delete_message" not in listed_names
    assert len(listed_names) == 8

    # Direct tools/call is blocked with TOOL_DISABLED
    call_resp = asyncio.run(
        handle_mcp_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "xcn_delete_message", "arguments": {"message_id": 1}},
            },
            config_manager=cfg,
            db=db,
            pipeline=pipe,
        )
    )
    assert call_resp["result"]["isError"] is True
    payload = json.loads(call_resp["result"]["content"][0]["text"])
    assert payload["code"] == "TOOL_DISABLED"
    assert payload["tool"] == "xcn_delete_message"

    # Re-enable all
    cfg.update({"external_access": {"disabled_mcp_tools": []}})
    list_resp2 = asyncio.run(
        handle_mcp_jsonrpc(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            config_manager=cfg,
            db=db,
            pipeline=pipe,
        )
    )
    assert len(list_resp2["result"]["tools"]) == 9


def test_plugin_git_updater_real_bare_remote_flow(tmp_path: Path):
    import subprocess
    from xcn_every_prompt.plugin_updater import get_plugin_git_status, sync_plugin_update

    def _git(args, cwd: Path):
        res = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            text=True,
            capture_output=True,
            check=True,
        )
        return res.stdout.strip()

    bare = tmp_path / "remote.git"
    bare.mkdir()
    _git(["init", "--bare"], bare)

    seed = tmp_path / "seed"
    seed.mkdir()
    _git(["init", "-b", "main"], seed)
    _git(["config", "user.name", "TestBot"], seed)
    _git(["config", "user.email", "test@example.com"], seed)
    (seed / "plugin.txt").write_text("v1\n", encoding="utf-8")
    _git(["add", "plugin.txt"], seed)
    _git(["commit", "-m", "chore: initial v1"], seed)
    _git(["remote", "add", "origin", str(bare)], seed)
    _git(["push", "-u", "origin", "main"], seed)

    # Local plugin clone
    clone = tmp_path / "plugin_clone"
    _git(["clone", "-b", "main", str(bare), str(clone)], tmp_path)

    st0 = get_plugin_git_status(repo_dir=clone, check_remote=True)
    assert st0["ok"] is True
    assert st0["is_git_repo"] is True
    assert st0["branch"] == "main"
    assert st0["has_update"] is False
    assert st0["dirty"] is False

    # Push v2 commit to remote
    (seed / "plugin.txt").write_text("v2\n", encoding="utf-8")
    _git(["add", "plugin.txt"], seed)
    _git(["commit", "-m", "feat: upgrade to v2"], seed)
    _git(["push", "origin", "main"], seed)

    st1 = get_plugin_git_status(repo_dir=clone, check_remote=True)
    assert st1["has_update"] is True
    assert st1["behind_count"] == 1
    assert st1["pending_commits"][0]["subject"] == "feat: upgrade to v2"

    # Dirty worktree guard refuses pull cleanly
    (clone / "plugin.txt").write_text("local edit\n", encoding="utf-8")
    dirty_res = sync_plugin_update(repo_dir=clone)
    assert dirty_res["ok"] is False
    assert dirty_res["code"] == "DIRTY_WORKTREE"
    assert dirty_res["restart_required"] is False

    # Restore clean worktree and execute fast-forward sync
    _git(["checkout", "--", "plugin.txt"], clone)
    sync_res = sync_plugin_update(repo_dir=clone)
    assert sync_res["ok"] is True
    assert sync_res["updated"] is True
    assert sync_res["restart_required"] is True
    assert "重启 ComfyUI" in sync_res["message"]
    assert (clone / "plugin.txt").read_text(encoding="utf-8").strip() == "v2"
    assert len(sync_res["updated_commits"]) == 1

    # Running sync again reports already up-to-date
    again = sync_plugin_update(repo_dir=clone)
    assert again["ok"] is True
    assert again["updated"] is False
    assert again["restart_required"] is False


def test_echo_nested_path_filename_metadata_toggle_and_image_copy_attribution(tmp_path: Path, monkeypatch):
    import io
    import sys
    from xcn_every_prompt.image_meta import (
        PLUGIN_GITHUB_URL,
        PLUGIN_META_KEY,
        copy_png_bytes_to_windows_clipboard,
        encode_image_for_copy,
        read_png_bytes_from_windows_clipboard,
    )

    _, _, db, pipe = _make_isolated_pipeline(tmp_path)
    db.ensure_session("sess_meta", title="元数据测试")
    out_root = tmp_path / "comfy_output"
    out_root.mkdir(parents=True)

    fake_prompt = {"1": {"class_type": "KSampler", "inputs": {"seed": 123456}}}
    fake_extra = {"workflow": {"id": "wf-demo", "nodes": [{"id": 1, "type": "KSampler"}]}}
    img = Image.new("RGB", (24, 16), (40, 120, 220))

    # 1) Nested path + filename + save_metadata_to_output=True (default)
    res_full = record_echo_message(
        session_id="sess_meta",
        role_name="出图回流",
        images=img,
        output_path="2026/characters/../../march7/renders",
        filename="heroine",
        save_to_output=True,
        save_metadata_to_output=True,
        prompt_graph=fake_prompt,
        extra_pnginfo=fake_extra,
        pipeline=pipe,
        comfy_output_dir=out_root,
        emit_event=False,
    )
    ref1 = res_full["ui_images"][0]
    assert ref1["subfolder"] == "2026/characters/march7/renders"
    assert ref1["filename"] == "heroine_00001_.png"
    saved1 = out_root / "2026" / "characters" / "march7" / "renders" / "heroine_00001_.png"
    assert saved1.is_file()
    with Image.open(saved1) as im1:
        assert "prompt" in im1.info
        assert "workflow" in im1.info
        assert PLUGIN_META_KEY in im1.info
        pmeta1 = json.loads(im1.info[PLUGIN_META_KEY])
        assert pmeta1["plugin"] == "XCN Every Prompt"
        assert pmeta1["github"] == PLUGIN_GITHUB_URL
        assert pmeta1["version"]

    # 2) Second save increments filename cleanly AND save_metadata_to_output=False omits prompt/workflow while keeping XCN_Every_Prompt
    res_clean_out = record_echo_message(
        session_id="sess_meta",
        role_name="出图回流",
        images=img,
        output_path="2026/characters/march7/renders",
        filename="heroine",
        save_to_output=True,
        save_metadata_to_output=False,
        prompt_graph=fake_prompt,
        extra_pnginfo=fake_extra,
        pipeline=pipe,
        comfy_output_dir=out_root,
        emit_event=False,
    )
    ref2 = res_clean_out["ui_images"][0]
    assert ref2["filename"] == "heroine_00002_.png"
    saved2 = out_root / "2026" / "characters" / "march7" / "renders" / "heroine_00002_.png"
    assert saved2.is_file()
    with Image.open(saved2) as im2:
        assert "prompt" not in im2.info
        assert "workflow" not in im2.info
        assert PLUGIN_META_KEY in im2.info

    # 3) Copy encoder: default clean copy strips prompt/workflow, ALWAYS embeds XCN_Every_Prompt
    clean_bytes, clean_info = encode_image_for_copy(saved1, include_generation_metadata=False)
    assert clean_info["include_metadata"] is False
    assert clean_info["has_generation_metadata"] is True
    with Image.open(io.BytesIO(clean_bytes)) as imc:
        assert "prompt" not in imc.info
        assert "workflow" not in imc.info
        assert PLUGIN_META_KEY in imc.info
        cmeta = json.loads(imc.info[PLUGIN_META_KEY])
        assert cmeta["plugin"] == "XCN Every Prompt"
        assert cmeta["download"] == PLUGIN_GITHUB_URL

    # 4) Copy encoder: full copy preserves ComfyUI prompt/workflow AND embeds XCN_Every_Prompt
    full_bytes, full_info = encode_image_for_copy(saved1, include_generation_metadata=True)
    assert full_info["include_metadata"] is True
    with Image.open(io.BytesIO(full_bytes)) as imf:
        assert json.loads(imf.info["prompt"]) == fake_prompt
        assert json.loads(imf.info["workflow"]) == fake_extra["workflow"]
        assert PLUGIN_META_KEY in imf.info

    # 5) On Windows, verify native clipboard PNG format round-trip preserves exact PNG bytes + tEXt chunks
    if sys.platform == "win32":
        ok_clip, reason = copy_png_bytes_to_windows_clipboard(clean_bytes)
        assert ok_clip is True, f"clipboard write failed: {reason}"
        roundtrip = read_png_bytes_from_windows_clipboard()
        assert roundtrip == clean_bytes
        with Image.open(io.BytesIO(roundtrip)) as imclip:
            assert PLUGIN_META_KEY in imclip.info
            assert "prompt" not in imclip.info


def test_image_copy_and_export_http_routes(tmp_path: Path, monkeypatch):
    import io
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    import xcn_every_prompt.config as cfg_mod
    import xcn_every_prompt.database as db_mod
    import xcn_every_prompt.pipeline as pipe_mod
    import xcn_every_prompt.routes as routes_mod
    from xcn_every_prompt.image_meta import PLUGIN_META_KEY, build_pnginfo

    _, cfg, db, pipe = _make_isolated_pipeline(tmp_path)
    out_dir = tmp_path / "comfy_out"
    out_dir.mkdir(parents=True)
    sub = out_dir / "nested" / "sub"
    sub.mkdir(parents=True)
    sample_png = sub / "sample.png"
    Image.new("RGB", (20, 20), (10, 200, 150)).save(
        sample_png,
        format="PNG",
        pnginfo=build_pnginfo(
            include_generation_metadata=True,
            prompt_graph={"3": {"class_type": "KSampler", "inputs": {"seed": 77}}},
            extra_pnginfo={"workflow": {"id": "wf-route-test"}},
        ),
    )

    monkeypatch.setattr(cfg_mod, "_default_config_manager", cfg)
    monkeypatch.setattr(db_mod, "_default_db", db)
    monkeypatch.setattr(pipe_mod, "_default_pipeline", pipe)
    monkeypatch.setattr(routes_mod, "get_config_manager", lambda: cfg)
    monkeypatch.setattr(routes_mod, "get_database", lambda: db)
    monkeypatch.setattr(routes_mod, "get_pipeline", lambda: pipe)
    monkeypatch.setattr(routes_mod, "_get_comfy_dirs", lambda: {"output": out_dir})
    monkeypatch.setattr(routes_mod, "_ROUTES_REGISTERED", False)
    monkeypatch.setattr(routes_mod, "copy_png_bytes_to_windows_clipboard", lambda _b: (True, "ok"))

    app = web.Application()

    class _FakePromptServer:
        routes = web.RouteTableDef()

    fake_server = _FakePromptServer()

    class _FakeServerMod:
        PromptServer = type("PS", (), {"instance": fake_server})

    monkeypatch.setitem(__import__("sys").modules, "server", _FakeServerMod)
    assert routes_mod.register_routes() is True
    app.add_routes(fake_server.routes)

    async def _run():
        async with TestClient(TestServer(app)) as client:
            # Export clean (default): no prompt/workflow, YES XCN_Every_Prompt
            r_clean = await client.get(
                "/xcn_every_prompt/images/export",
                params={"source": "comfy", "filename": "sample.png", "subfolder": "nested/sub", "type": "output", "include_metadata": "0"},
            )
            assert r_clean.status == 200
            raw_clean = await r_clean.read()
            with Image.open(io.BytesIO(raw_clean)) as im_c:
                assert PLUGIN_META_KEY in im_c.info
                assert "prompt" not in im_c.info
                assert "workflow" not in im_c.info

            # Export full: keeps prompt + workflow AND XCN_Every_Prompt
            r_full = await client.get(
                "/xcn_every_prompt/images/export",
                params={"source": "comfy", "filename": "sample.png", "subfolder": "nested/sub", "type": "output", "include_metadata": "1"},
            )
            assert r_full.status == 200
            raw_full = await r_full.read()
            with Image.open(io.BytesIO(raw_full)) as im_f:
                assert PLUGIN_META_KEY in im_f.info
                assert "prompt" in im_f.info
                assert "workflow" in im_f.info

            # Copy POST endpoint succeeds via os_clipboard on localhost
            r_copy = await client.post(
                "/xcn_every_prompt/images/copy",
                json={"source": "comfy", "filename": "sample.png", "subfolder": "nested/sub", "type": "output", "include_metadata": False},
            )
            assert r_copy.status == 200
            j = await r_copy.json()
            assert j["ok"] is True
            assert j["copied_via"] == "os_clipboard"
            assert j["include_metadata"] is False
            assert j["has_generation_metadata"] is True
            assert j["plugin_metadata"]["plugin"] == "XCN Every Prompt"

            # Path traversal rejected with 404
            r_bad = await client.get(
                "/xcn_every_prompt/images/export",
                params={"source": "comfy", "filename": "sample.png", "subfolder": "../../outside", "type": "output"},
            )
            assert r_bad.status == 404

    asyncio.run(_run())


def test_delete_session_never_resurrects_on_race_get_focus_or_assemble(tmp_path: Path, monkeypatch):
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    import xcn_every_prompt.config as cfg_mod
    import xcn_every_prompt.database as db_mod
    import xcn_every_prompt.pipeline as pipe_mod
    import xcn_every_prompt.routes as routes_mod

    _, cfg, db, pipe = _make_isolated_pipeline(tmp_path)
    s_keep = db.create_session("保留会话")
    s_kill = db.create_session("待删会话")
    db.add_message(
        session_id=s_kill["id"],
        kind="user",
        actor={"id": "direct", "name": "用户", "origin": "user", "protocol": "LOCAL"},
        raw_text="to be deleted",
        rendered_text="to be deleted",
        text="to be deleted",
        locked=True,
    )
    # Remove default so we also prove deleting s_kill switches to s_keep without recreating default
    db.delete_session("default")

    monkeypatch.setattr(cfg_mod, "_default_config_manager", cfg)
    monkeypatch.setattr(db_mod, "_default_db", db)
    monkeypatch.setattr(pipe_mod, "_default_pipeline", pipe)
    monkeypatch.setattr(routes_mod, "get_config_manager", lambda: cfg)
    monkeypatch.setattr(routes_mod, "get_database", lambda: db)
    monkeypatch.setattr(routes_mod, "get_pipeline", lambda: pipe)
    monkeypatch.setattr(routes_mod, "_ROUTES_REGISTERED", False)

    app = web.Application()

    class _FakePromptServer:
        routes = web.RouteTableDef()

    fake_server = _FakePromptServer()

    class _FakeServerMod:
        PromptServer = type("PS", (), {"instance": fake_server})

    monkeypatch.setitem(__import__("sys").modules, "server", _FakeServerMod)
    assert routes_mod.register_routes() is True
    app.add_routes(fake_server.routes)

    async def _run():
        async with TestClient(TestServer(app)) as client:
            # 1) Delete s_kill -> returns next_session_id == s_keep
            r_del = await client.delete(f"/xcn_every_prompt/sessions/{s_kill['id']}")
            assert r_del.status == 200
            j_del = await r_del.json()
            assert j_del["ok"] is True
            assert j_del["deleted"] is True
            assert j_del["next_session_id"] == s_keep["id"]
            assert [s["id"] for s in j_del["items"]] == [s_keep["id"]]

            # 2) Immediate race requests (GET default create=1, GET create=0, POST focus, POST assemble) MUST return 404 and NOT resurrect s_kill!
            r_get_race = await client.get(f"/xcn_every_prompt/sessions/{s_kill['id']}")
            assert r_get_race.status == 404
            r_get_nocreate = await client.get(f"/xcn_every_prompt/sessions/{s_kill['id']}?create=0")
            assert r_get_nocreate.status == 404
            r_focus_race = await client.post(f"/xcn_every_prompt/sessions/{s_kill['id']}/focus", json={"node_id": "1"})
            assert r_focus_race.status == 404
            r_asm_race = await client.post(f"/xcn_every_prompt/sessions/{s_kill['id']}/assemble", json={})
            assert r_asm_race.status == 404

            # 3) DB confirms s_kill stays gone and no zombie "default" was created
            remaining_ids = [s["id"] for s in db.list_sessions()]
            assert remaining_ids == [s_keep["id"]]
            assert db.get_session(s_kill["id"]) is None

    asyncio.run(_run())





