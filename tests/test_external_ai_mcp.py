"""Tests for External AI Access Layer: Core 7 MCP tools, stdio bridge, llms.txt/context.md,
WS/SSE live sync, remote_run roundtrip, security guardrails, and message/replay routes."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import sys
import types
from pathlib import Path
from typing import Any, Dict, List

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from xcn_every_prompt.config import ConfigManager
from xcn_every_prompt.database import PromptDatabase
from xcn_every_prompt.lifecycle import ModelLifecycleManager
from xcn_every_prompt.pipeline import AttachmentStore, PromptPipeline
from xcn_every_prompt.wildcards import WildcardEngine


def _png_bytes(size=(32, 24), color=(80, 160, 240)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeWD14:
    def __init__(self, lc: ModelLifecycleManager):
        self.lc = lc
        self.lc.register_unloader("wd14", lambda: None)

    def tag_images(self, images, overrides=None):
        return {"model": "fake-wd14", "tags_text": "1girl, solo"}


class _FakeLLM:
    def __init__(self, lc: ModelLifecycleManager):
        self.lc = lc
        self.lc.register_unloader("llm", lambda: None)

    def profile_supports_vision(self, profile):
        return True

    def generate(self, *, user_text, task, profile_id, image_paths=None, history_messages=None, custom_system_prompt="", seed=None, profile_override=None):
        return {
            "ok": True,
            "text": f"[{profile_id}] {user_text}",
            "used_vision": bool(image_paths),
            "provider": "fake",
            "model": f"fake-{profile_id}",
        }


def _mount_shim_app(tmp_path: Path, *, extra_comfy_input_dirs=None):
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

    from tests._llm_fixtures import seed_test_llm_profiles

    root = tmp_path / "mcp_env"
    cfg = ConfigManager(data_dir=root / "data")
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    seed_test_llm_profiles(cfg)
    db = PromptDatabase(root / "data" / "every_prompt.db")
    wc_dir = root / "wildcards"
    wc_dir.mkdir(parents=True, exist_ok=True)
    (wc_dir / "style.txt").write_text("cinematic lighting\n", encoding="utf-8")
    cfg.update({"paths": {"extra_wildcard_dirs": [str(wc_dir)]}})
    wc = WildcardEngine(config_manager=cfg, index_dir=root / "idx")
    lc = ModelLifecycleManager()
    wd14 = _FakeWD14(lc)
    llm = _FakeLLM(lc)
    store = AttachmentStore(root / "data" / "attachments")
    td = TagDictionary(config_manager=cfg, index_db_path=root / "tag_index.db")
    pipe = PromptPipeline(
        config_manager=cfg,
        db=db,
        wildcards=wc,
        wd14=wd14,
        llm=llm,
        attachments=store,
    )

    saved = (
        cfg_mod._default_config_manager,
        db_mod._default_db,
        wc_mod._default_wildcards,
        lc_mod._default_lifecycle,
        pipe_mod._default_pipeline,
        tag_mod._default_tag_dict,
        wd14_mod._default_wd14,
        llm_mod._default_llm,
        routes_mod._ROUTES_REGISTERED,
        sys.modules.get("server"),
    )

    send_sync_events: List[Dict[str, Any]] = []
    table = web.RouteTableDef()
    fake_server = types.ModuleType("server")

    class _ShimPromptServer:
        def __init__(self):
            self.routes = table
            self.sockets: Dict[str, Any] = {}

        def has_active_clients(self) -> bool:
            return len(self.sockets) > 0

        def send_sync(self, event: str, data: Any, sid: Any = None) -> None:
            send_sync_events.append({"event": event, "data": data, "sid": sid})

    shim_inst = _ShimPromptServer()
    fake_server.PromptServer = types.SimpleNamespace(instance=shim_inst)
    sys.modules["server"] = fake_server

    cfg_mod._default_config_manager = cfg
    db_mod._default_db = db
    wc_mod._default_wildcards = wc
    lc_mod._default_lifecycle = lc
    pipe_mod._default_pipeline = pipe
    tag_mod._default_tag_dict = td
    wd14_mod._default_wd14 = wd14
    llm_mod._default_llm = llm
    routes_mod._ROUTES_REGISTERED = False

    assert routes_mod.register_routes(extra_comfy_input_dirs=extra_comfy_input_dirs) is True

    @web.middleware
    async def _test_peer_ip_middleware(request: web.Request, handler):
        override = request.headers.get("X-Test-Peer-IP")
        if override:
            request = request.clone(remote=override)
        return await handler(request)

    app = web.Application(middlewares=[_test_peer_ip_middleware])
    app.add_routes(table)

    def cleanup():
        (
            cfg_mod._default_config_manager,
            db_mod._default_db,
            wc_mod._default_wildcards,
            lc_mod._default_lifecycle,
            pipe_mod._default_pipeline,
            tag_mod._default_tag_dict,
            wd14_mod._default_wd14,
            llm_mod._default_llm,
            routes_mod._ROUTES_REGISTERED,
            old_server,
        ) = saved
        if old_server is None:
            sys.modules.pop("server", None)
        else:
            sys.modules["server"] = old_server

    return app, cfg, db, store, pipe, send_sync_events, cleanup


async def _mcp_call(client: TestClient, method: str, params: Any = None, *, req_id: Any = 1, headers: Dict[str, str] | None = None):
    payload: Dict[str, Any] = {"jsonrpc": "2.0", "method": method}
    if req_id is not None:
        payload["id"] = req_id
    if params is not None:
        payload["params"] = params
    resp = await client.post("/xcn_every_prompt/mcp", json=payload, headers=headers or {})
    if resp.status == 202:
        return resp.status, None
    data = await resp.json()
    return resp.status, data


def _parse_tool_json(rpc_resp: Dict[str, Any]) -> Dict[str, Any]:
    content = rpc_resp["result"]["content"]
    text_item = next(c for c in content if c["type"] == "text")
    return json.loads(text_item["text"])


# ---------------------------------------------------------------------------
# 1. Core 7 MCP Tools + Discovery + Final-Only + Anti-Disconnect
# ---------------------------------------------------------------------------


def test_mcp_core_7_tools_assets_post_bind_and_discovery(tmp_path):
    app, cfg, db, store, pipe, send_sync_events, cleanup = _mount_shim_app(tmp_path)

    async def _run():
        async with TestClient(TestServer(app)) as client:
            # 1) Initialize + tools/list -> 9 core CRUD/workflow tools, NO xcn_invoke_role
            st, init_res = await _mcp_call(client, "initialize", {"protocolVersion": "2025-03-26"}, req_id=1)
            assert st == 200
            assert init_res["result"]["protocolVersion"] == "2025-03-26"

            st_notif, notif_res = await _mcp_call(client, "notifications/initialized", req_id=None)
            assert st_notif == 202 and notif_res is None

            _, list_res = await _mcp_call(client, "tools/list", req_id=2)
            tool_names = [t["name"] for t in list_res["result"]["tools"]]
            assert tool_names == [
                "xcn_list_sessions",
                "xcn_get_session",
                "xcn_read_image",
                "xcn_query_assets",
                "xcn_post_message",
                "xcn_update_message",
                "xcn_delete_message",
                "xcn_bind_output",
                "xcn_run_workflow",
            ]
            assert "xcn_invoke_role" not in tool_names

            # 2) Seed two sessions: one normal with alias & focus, one final_only
            s1 = db.create_session("场景设计", alias="hero-scene")
            s2 = db.create_session("隐私终稿", alias="secret-room")
            att_pub = store.save_bytes(_png_bytes((40, 30), (20, 120, 220)), "pub.png")
            att_priv = store.save_bytes(_png_bytes((16, 16), (220, 20, 20)), "secret.png")

            pipe.execute_chat_messages(session_id=s1["id"], engine="direct", text="1girl, rooftop", attachments=[att_pub])
            pipe.execute_chat_messages(session_id=s2["id"], engine="direct", text="TOP SECRET PROMPT", attachments=[att_priv])

            # Focus s1 & set s2 final_only via /focus (verifies persistence!)
            r_f2 = await client.post(
                f"/xcn_every_prompt/sessions/{s2['id']}/focus",
                json={"node_id": "2", "node_title": "Secret Node", "snapshot_mode": "final_only"},
            )
            assert r_f2.status == 200
            r_f1 = await client.post(
                f"/xcn_every_prompt/sessions/{s1['id']}/focus",
                json={"node_id": "1", "node_title": "Hero Node", "snapshot_mode": "session"},
            )
            assert r_f1.status == 200
            assert db.get_session(s2["id"])["privacy_mode"] == "final_only"

            # 3) xcn_list_sessions: focus pinning order & final_only redaction
            _, ls_rpc = await _mcp_call(client, "tools/call", {"name": "xcn_list_sessions", "arguments": {"limit": 10}}, req_id=3)
            ls_data = _parse_tool_json(ls_rpc)
            assert ls_data["ok"] is True
            assert ls_data["sessions"][0]["id"] == s1["id"]
            assert ls_data["sessions"][0]["focused"] is True
            s2_entry = next(x for x in ls_data["sessions"] if x["id"] == s2["id"])
            assert s2_entry["redacted"] is True
            assert s2_entry["last_message_preview"] == ""

            # 4) xcn_get_session by alias, default focused, and final_only block
            _, gs_alias = await _mcp_call(client, "tools/call", {"name": "xcn_get_session", "arguments": {"session_id": "hero-scene"}}, req_id=4)
            gs_data = _parse_tool_json(gs_alias)
            assert gs_data["ok"] is True
            assert gs_data["session"]["id"] == s1["id"]
            assert len(gs_data["messages"]) == 1
            assert len(gs_data["images"]) == 1
            assert gs_data["images"][0]["width"] == 40

            _, gs_def = await _mcp_call(client, "tools/call", {"name": "xcn_get_session", "arguments": {}}, req_id=5)
            assert _parse_tool_json(gs_def)["session"]["id"] == s1["id"]

            _, gs_priv = await _mcp_call(client, "tools/call", {"name": "xcn_get_session", "arguments": {"session_id": "secret-room"}}, req_id=6)
            assert gs_priv["result"]["isError"] is True
            assert _parse_tool_json(gs_priv)["code"] == "PRIVACY_FINAL_ONLY"

            # 5) xcn_read_image: returns base64 image block + dimensions; blocks final_only attachment
            _, ri_ok = await _mcp_call(client, "tools/call", {"name": "xcn_read_image", "arguments": {"filename": att_pub["filename"]}}, req_id=7)
            assert ri_ok["result"]["isError"] is False
            img_blk = next(c for c in ri_ok["result"]["content"] if c["type"] == "image")
            assert img_blk["mimeType"] == "image/png"
            assert base64.b64decode(img_blk["data"]).startswith(b"\x89PNG")
            meta_blk = json.loads(next(c for c in ri_ok["result"]["content"] if c["type"] == "text")["text"])
            assert meta_blk["width"] == 40 and meta_blk["height"] == 30

            _, ri_priv = await _mcp_call(client, "tools/call", {"name": "xcn_read_image", "arguments": {"filename": att_priv["filename"]}}, req_id=8)
            assert ri_priv["result"]["isError"] is True
            assert _parse_tool_json(ri_priv)["code"] == "PRIVACY_FINAL_ONLY"

            # 6) xcn_query_assets across all 5 kinds
            db.create_prompt(title="MoonLight", content="moonlit garden", kind="full")
            for kind, extra in (
                ("library", {"query": "MoonLight"}),
                ("tags", {"query": ""}),
                ("wildcards", {"query": "style"}),
                ("skills", {"query": "expand"}),
                ("render_preview", {"template": "1girl, {{ wc('style') }}", "seed": 3}),
            ):
                _, qa_rpc = await _mcp_call(client, "tools/call", {"name": "xcn_query_assets", "arguments": {"kind": kind, **extra}}, req_id=9)
                qa_data = _parse_tool_json(qa_rpc)
                assert qa_data["ok"] is True
                if kind == "render_preview":
                    assert "cinematic lighting" in qa_data["rendered"]

            # 7) xcn_post_message: validates image, writes locked replayable=False agent msg, triggers send_sync & SSE
            sse_resp = await client.get("/xcn_every_prompt/events")
            assert sse_resp.status == 200
            first_sse = await sse_resp.content.readuntil(b"\n\n")
            assert b"event: connected" in first_sse

            b64_img = base64.b64encode(_png_bytes((20, 20), (10, 200, 100))).decode("ascii")
            _, pm_rpc = await _mcp_call(
                client,
                "tools/call",
                {
                    "name": "xcn_post_message",
                    "arguments": {
                        "session_id": "hero-scene",
                        "actor_name": "Antigravity",
                        "text": "from external planner",
                        "images": [f"data:image/png;base64,{b64_img}"],
                    },
                },
                req_id=10,
            )
            pm_data = _parse_tool_json(pm_rpc)
            assert pm_data["ok"] is True
            posted = pm_data["message"]
            assert posted["kind"] == "agent"
            assert posted["locked"] is True
            assert posted["meta"]["replayable"] is False
            assert posted["actor"]["protocol"] == "MCP"
            assert len(posted["attachments"]) == 1

            # Verify WS send_sync and SSE xcn.session_updated fired
            assert any(e["event"] == "xcn.session_updated" and e["data"].get("reason") == "mcp_post_message" for e in send_sync_events)
            sse_chunk = await asyncio.wait_for(sse_resp.content.readuntil(b"\n\n"), timeout=2.0)
            assert b"event: xcn.session_updated" in sse_chunk

            # Invalid image bytes rejected
            _, pm_bad = await _mcp_call(
                client,
                "tools/call",
                {"name": "xcn_post_message", "arguments": {"session_id": "hero-scene", "images": ["data:image/png;base64,bm90aW1n"]}},
                req_id=11,
            )
            assert pm_bad["result"]["isError"] is True
            assert _parse_tool_json(pm_bad)["code"] == "INVALID_IMAGE"

            # 8) xcn_bind_output: updates existing port, appends new port, enforces anti-disconnect guardrails
            _, bo_up = await _mcp_call(
                client,
                "tools/call",
                {
                    "name": "xcn_bind_output",
                    "arguments": {
                        "session_id": "hero-scene",
                        "port_name": "prompt",
                        "kind": "string",
                        "items": [{"id": f"msg_{posted['id']}", "type": "message", "message_id": posted["id"]}],
                    },
                },
                req_id=12,
            )
            assert _parse_tool_json(bo_up)["assembled"]["prompt"] == "from external planner"

            _, bo_add = await _mcp_call(
                client,
                "tools/call",
                {
                    "name": "xcn_bind_output",
                    "arguments": {
                        "session_id": "hero-scene",
                        "port_name": "ref_out",
                        "kind": "image",
                        "image_filename": posted["attachments"][0]["filename"],
                    },
                },
                req_id=13,
            )
            bo_add_data = _parse_tool_json(bo_add)
            assert len(bo_add_data["outputs"]) == 2
            assert bo_add_data["outputs"][1]["name"] == "ref_out"

            # Changing existing port kind (slot 0 -> image, or ref_out -> string) rejected with ANTI_DISCONNECT!
            _, bo_bad = await _mcp_call(
                client,
                "tools/call",
                {"name": "xcn_bind_output", "arguments": {"session_id": "hero-scene", "port_name": "prompt", "kind": "image"}},
                req_id=14,
            )
            assert bo_bad["result"]["isError"] is True
            assert _parse_tool_json(bo_bad)["code"] == "ANTI_DISCONNECT"

            ok_mut, msg_mut = PromptDatabase.validate_outputs_mutation(
                bo_add_data["outputs"],
                [bo_add_data["outputs"][0]],
            )
            assert ok_mut is False and "ANTI_DISCONNECT" in msg_mut
            ok_reord, _ = PromptDatabase.validate_outputs_mutation(
                bo_add_data["outputs"],
                [bo_add_data["outputs"][1], bo_add_data["outputs"][0]],
            )
            assert ok_reord is False

            # 9) Discovery endpoints: /llms.txt, /llms-full.txt, /sessions/{id_or_alias}/context.md
            r_llms = await client.get("/xcn_every_prompt/llms.txt")
            assert r_llms.status == 200
            llms_txt = await r_llms.text()
            assert "hero-scene" in llms_txt
            assert "TOP SECRET PROMPT" not in llms_txt
            assert "REDACTED: final_only" in llms_txt

            r_full = await client.get("/xcn_every_prompt/llms-full.txt")
            assert r_full.status == 200
            full_txt = await r_full.text()
            assert "xcn_list_sessions" in full_txt and "{{ msg(seq) }}" in full_txt

            r_ctx = await client.get("/xcn_every_prompt/sessions/hero-scene/context.md")
            assert r_ctx.status == 200
            ctx_md = await r_ctx.text()
            assert "from external planner" in ctx_md
            assert "[Antigravity · MCP]" in ctx_md

            r_ctx_priv = await client.get("/xcn_every_prompt/sessions/secret-room/context.md")
            assert r_ctx_priv.status == 403

            await sse_resp.release()

    try:
        asyncio.run(_run())
    finally:
        cleanup()


# ---------------------------------------------------------------------------
# 2. xcn_run_workflow Handshake + Remote Security Guardrails + Message Routes
# ---------------------------------------------------------------------------


def test_mcp_run_workflow_handshake_security_guardrails_and_message_routes(tmp_path):
    app, cfg, db, store, pipe, send_sync_events, cleanup = _mount_shim_app(tmp_path)

    async def _run():
        async with TestClient(TestServer(app)) as client:
            sess = db.create_session("运行测试", alias="runner")
            pipe.execute_chat_messages(session_id=sess["id"], engine="direct", text="1girl, solo")

            # 1) xcn_run_workflow disabled by default -> RUN_DISABLED
            _, run_dis = await _mcp_call(
                client,
                "tools/call",
                {"name": "xcn_run_workflow", "arguments": {"session_id": "runner", "wait_for_result": True}},
                req_id=1,
            )
            assert run_dis["result"]["isError"] is True
            assert _parse_tool_json(run_dis)["code"] == "RUN_DISABLED"

            # Enable allow_run, but NO active frontend -> NO_ACTIVE_FRONTEND
            cfg.update({"external_access": {"allow_run": True}})
            _, run_nofe = await _mcp_call(
                client,
                "tools/call",
                {"name": "xcn_run_workflow", "arguments": {"session_id": "runner", "wait_for_result": True}},
                req_id=2,
            )
            assert run_nofe["result"]["isError"] is True
            assert _parse_tool_json(run_nofe)["code"] == "NO_ACTIVE_FRONTEND"

            # Connect SSE client -> active frontend present -> xcn.remote_run -> /remote_run/complete roundtrip
            sse_resp = await client.get("/xcn_every_prompt/events")
            await sse_resp.content.readuntil(b"\n\n")  # connected

            async def _complete_from_frontend():
                while True:
                    chunk = await asyncio.wait_for(sse_resp.content.readuntil(b"\n\n"), timeout=5.0)
                    text_chunk = chunk.decode("utf-8", errors="replace")
                    if "event: xcn.remote_run" in text_chunk:
                        data_line = next(l for l in text_chunk.splitlines() if l.startswith("data:"))
                        payload = json.loads(data_line[5:].strip())
                        r_done = await client.post(
                            "/xcn_every_prompt/remote_run/complete",
                            json={
                                "run_id": payload["run_id"],
                                "ok": True,
                                "outputs": [{"filename": "ComfyUI_00001_.png", "type": "output"}],
                            },
                        )
                        assert r_done.status == 200
                        return

            fe_task = asyncio.create_task(_complete_from_frontend())
            _, run_ok = await _mcp_call(
                client,
                "tools/call",
                {"name": "xcn_run_workflow", "arguments": {"session_id": "runner", "wait_for_result": True, "timeout_sec": 10}},
                req_id=3,
            )
            await fe_task
            run_data = _parse_tool_json(run_ok)
            assert run_data["ok"] is True
            assert run_data["outputs"][0]["filename"] == "ComfyUI_00001_.png"
            await sse_resp.release()

            # 2) Security guardrails: non-loopback rejected (403) when allow_remote=False even with spoofed X-Forwarded-For
            spoof_headers = {"X-Test-Peer-IP": "203.0.113.5", "X-Forwarded-For": "127.0.0.1"}
            r_403 = await client.get("/xcn_every_prompt/llms.txt", headers=spoof_headers)
            assert r_403.status == 403
            r_403_mcp, _ = await _mcp_call(client, "ping", req_id=4, headers=spoof_headers)
            assert r_403_mcp == 403

            # Enable allow_remote=True -> 401 without Bearer token, 200 with valid Bearer token
            cfg.update({"external_access": {"allow_remote": True}})
            token = cfg.ensure_bearer_token()
            assert len(token) >= 16

            r_401 = await client.get("/xcn_every_prompt/llms.txt", headers=spoof_headers)
            assert r_401.status == 401

            auth_headers = {**spoof_headers, "Authorization": f"Bearer {token}"}
            r_200 = await client.get("/xcn_every_prompt/llms.txt", headers=auth_headers)
            assert r_200.status == 200

            # bearer_token redacted on non-loopback GET /config
            r_cfg_remote = await client.get("/xcn_every_prompt/config", headers=auth_headers)
            assert r_cfg_remote.status == 200
            cfg_json = await r_cfg_remote.json()
            assert cfg_json["config"]["external_access"]["bearer_token"] == "***"

            # Non-loopback xcn_post_message rejects local file path
            local_img = tmp_path / "local.png"
            local_img.write_bytes(_png_bytes())
            _, pm_remote_path = await _mcp_call(
                client,
                "tools/call",
                {
                    "name": "xcn_post_message",
                    "arguments": {"session_id": "runner", "text": "try path", "images": [str(local_img)]},
                },
                req_id=5,
                headers=auth_headers,
            )
            assert pm_remote_path["result"]["isError"] is True
            assert _parse_tool_json(pm_remote_path)["code"] == "REMOTE_LOCAL_PATH_FORBIDDEN"

            # 3) Message routes: POST /sessions/{id}/messages Fan-out, PUT /messages/{id} 400 on unreplayable unlock,
            #    POST /sessions/{id}/lock_all, POST /sessions/{id}/replay structured diagnostic JSON on ReplayContractError
            r_fanout = await client.post(
                f"/xcn_every_prompt/sessions/{sess['id']}/messages",
                json={"engines": ["llm:local-gguf-default", "fn:extract_tags"], "text": "1girl, blue_eyes"},
            )
            assert r_fanout.status == 200
            fan_data = await r_fanout.json()
            assert len(fan_data["agent_messages"]) == 2

            # MCP unreplayable message unlock -> 400
            _, pm_mcp = await _mcp_call(
                client,
                "tools/call",
                {"name": "xcn_post_message", "arguments": {"session_id": "runner", "text": "locked mcp"}},
                req_id=6,
            )
            mcp_id = _parse_tool_json(pm_mcp)["message"]["id"]
            r_put_400 = await client.put(f"/xcn_every_prompt/messages/{mcp_id}", json={"locked": False})
            assert r_put_400.status == 400

            # Interactive fan-out failure carries meta.fanout_error=True and does NOT hijack ordinary frozen queue
            r_tagger = await client.post(
                f"/xcn_every_prompt/sessions/{sess['id']}/messages",
                json={"engines": ["tagger"], "text": ""},
            )
            assert r_tagger.status == 200
            fanout_err_msg = (await r_tagger.json())["agent_messages"][0]
            assert fanout_err_msg["meta"]["status"] == "error"
            assert fanout_err_msg["meta"]["fanout_error"] is True
            q_frozen = pipe.run_node_queue(
                queue_mode="frozen",
                composer_state=json.dumps({"session_id": sess["id"]}),
            )
            assert q_frozen["engine_used"] == "frozen"

            # Add/unlock a non-fanout replay step (tagger with 0 images) -> POST /replay returns 422 structured diagnostic JSON
            db.add_message(
                session_id=sess["id"],
                kind="agent",
                actor={"id": "tagger", "name": "WD14", "origin": "local", "protocol": "TORCH"},
                text="",
                locked=False,
                meta={"engine": "tagger", "replayable": True, "status": "ok"},
            )
            r_replay_err = await client.post(f"/xcn_every_prompt/sessions/{sess['id']}/replay", json={"seed": 5})
            assert r_replay_err.status == 422
            diag = await r_replay_err.json()
            assert diag["ok"] is False
            assert diag["code"] == "MISSING_IMAGE"
            assert "hint" in diag

            # lock_all locks all messages
            r_lock_all = await client.post(f"/xcn_every_prompt/sessions/{sess['id']}/lock_all", json={})
            assert r_lock_all.status == 200
            la_data = await r_lock_all.json()
            assert all(m["locked"] is True for m in la_data["messages"])

    try:
        asyncio.run(_run())
    finally:
        cleanup()


# ---------------------------------------------------------------------------
# 3. Real Subprocess stdio Bridge (`python -m xcn_every_prompt.mcp_stdio`)
# ---------------------------------------------------------------------------


def test_mcp_stdio_bridge_subprocess_roundtrip(tmp_path):
    app, cfg, db, store, pipe, _, cleanup = _mount_shim_app(tmp_path)
    sess = db.create_session("Stdio 桥测试", alias="stdio-sess")
    pipe.execute_chat_messages(session_id=sess["id"], engine="direct", text="1girl, stdio verified")

    async def _run():
        server = TestServer(app)
        await server.start_server()
        try:
            mcp_url = str(server.make_url("/xcn_every_prompt/mcp"))
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "xcn_every_prompt.mcp_stdio",
                "--url",
                mcp_url,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(Path(__file__).resolve().parent.parent),
            )
            assert proc.stdin is not None and proc.stdout is not None
            requests = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "xcn_get_session", "arguments": {"session_id": "stdio-sess"}}},
            ]
            stdin_payload = "".join(json.dumps(r) + "\n" for r in requests).encode("utf-8")
            stdout_bytes, stderr_bytes = await asyncio.wait_for(proc.communicate(stdin_payload), timeout=15.0)
            assert proc.returncode == 0, f"stderr={stderr_bytes.decode('utf-8', errors='replace')}"

            lines = [json.loads(line) for line in stdout_bytes.decode("utf-8").splitlines() if line.strip()]
            assert len(lines) == 3  # notification produces no stdout line
            assert lines[0]["id"] == 1 and lines[0]["result"]["serverInfo"]["name"] == "xcn-every-prompt"
            assert lines[1]["id"] == 2 and len(lines[1]["result"]["tools"]) == 9
            gs_data = _parse_tool_json(lines[2])
            assert gs_data["ok"] is True
            assert gs_data["messages"][0]["text"] == "1girl, stdio verified"
        finally:
            await server.close()

    try:
        asyncio.run(_run())
    finally:
        cleanup()


# ---------------------------------------------------------------------------
# 4. Security & Privacy Regressions
# ---------------------------------------------------------------------------


def test_remote_capability_privacy_redaction_traversal_and_origin_guardrails(tmp_path):
    app, cfg, db, store, pipe, _, cleanup = _mount_shim_app(tmp_path)

    async def _run():
        async with TestClient(TestServer(app)) as client:
            cfg.update({
                "external_access": {"allow_remote": True, "allow_read_post": True, "allow_map": True},
                "llm": {
                    "profiles": [
                        {
                            "id": "openai-secret",
                            "name": "Secret API",
                            "provider": "openai_api",
                            "api_key": "sk-super-secret-token-1234",
                            "model": "gpt-4o-mini",
                        }
                    ]
                },
            })
            token = cfg.ensure_bearer_token()
            remote_auth = {"X-Test-Peer-IP": "203.0.113.9", "Authorization": f"Bearer {token}"}

            s_pub = db.create_session("Public Room", alias="pub-room")
            s_priv = db.create_session("Private Room", alias="priv-room")
            att_priv = store.save_bytes(_png_bytes((16, 16), (220, 40, 40)), "priv_only.png")
            pipe.execute_chat_messages(session_id=s_pub["id"], engine="direct", text="public hello")
            pipe.execute_chat_messages(session_id=s_priv["id"], engine="direct", text="private secret", attachments=[att_priv])
            db.set_session_focus(s_priv["id"], snapshot_mode="final_only")

            # 1) Loopback Origin foreign-origin rejection (403 FORBIDDEN_ORIGIN)
            r_origin = await client.get("/xcn_every_prompt/llms.txt", headers={"Origin": "https://evil.example"})
            assert r_origin.status == 403
            assert (await r_origin.json())["code"] == "FORBIDDEN_ORIGIN"

            # 2) POST /attachments/from_comfy_input rejects ../ path traversal, ignores data/comfy_input in non-dev mode,
            #    and loopback reverse-proxy headers must not grant local host admin access
            (cfg.data_dir / "comfy_input").mkdir(parents=True, exist_ok=True)
            (cfg.data_dir / "comfy_input" / "demo_ref.png").write_bytes(_png_bytes())
            (cfg.data_dir / "secret.png").write_bytes(_png_bytes())
            r_trav = await client.post(
                "/xcn_every_prompt/attachments/from_comfy_input",
                json={"filename": "../secret.png"},
            )
            assert r_trav.status == 403
            r_dev_only = await client.post(
                "/xcn_every_prompt/attachments/from_comfy_input",
                json={"filename": "demo_ref.png"},
            )
            assert r_dev_only.status == 404
            r_proxy_cfg = await client.get(
                "/xcn_every_prompt/config",
                headers={"X-Forwarded-For": "203.0.113.99"},
            )
            assert r_proxy_cfg.status == 401
            r_rem_cfg_paths = await client.get("/xcn_every_prompt/config", headers=remote_auth)
            rem_cfg_json = await r_rem_cfg_paths.json()
            assert rem_cfg_json["config"]["paths"]["extra_llm_dirs"] == []
            for m in rem_cfg_json["llm_models"]:
                assert "/" not in str(m.get("path") or "") and "\\" not in str(m.get("path") or "")

            # 3) xcn_bind_output rejects binding an attachment owned by a final_only session into a public session
            _, bo_priv = await _mcp_call(
                client,
                "tools/call",
                {
                    "name": "xcn_bind_output",
                    "arguments": {
                        "session_id": s_pub["id"],
                        "port_name": "leaked_img",
                        "kind": "image",
                        "image_filename": att_priv["filename"],
                    },
                },
                req_id=20,
            )
            assert bo_priv["result"]["isError"] is True
            assert _parse_tool_json(bo_priv)["code"] == "PRIVACY_FINAL_ONLY"

            # 4) Non-loopback Bearer GET /config redacts llm.profiles[*].api_key & bearer_token; POST /config is 403
            r_cfg_lb = await client.get("/xcn_every_prompt/config")
            assert r_cfg_lb.status == 200
            assert (await r_cfg_lb.json())["config"]["llm"]["profiles"][0]["api_key"] == "sk-super-secret-token-1234"

            r_cfg_rem = await client.get("/xcn_every_prompt/config", headers=remote_auth)
            assert r_cfg_rem.status == 200
            rem_cfg_data = (await r_cfg_rem.json())["config"]
            assert rem_cfg_data["external_access"]["bearer_token"] == "***"
            assert rem_cfg_data["llm"]["profiles"][0]["api_key"] == "***"

            r_post_cfg_rem = await client.post(
                "/xcn_every_prompt/config",
                json={"external_access": {"allow_run": True}},
                headers=remote_auth,
            )
            assert r_post_cfg_rem.status == 403

            # 5) Non-loopback Bearer rejected on final_only REST /snapshot & /sessions/{id} (403)
            r_priv_snap = await client.get(f"/xcn_every_prompt/sessions/{s_priv['id']}/snapshot", headers=remote_auth)
            assert r_priv_snap.status == 403
            assert (await r_priv_snap.json())["code"] == "PRIVACY_FINAL_ONLY"

            r_priv_get = await client.get(f"/xcn_every_prompt/sessions/{s_priv['id']}", headers=remote_auth)
            assert r_priv_get.status == 403
            assert (await r_priv_get.json())["code"] == "PRIVACY_FINAL_ONLY"

            # 6) Non-loopback Bearer with allow_read_post=False rejected on context.md (403) and REST session routes (403),
            #    while PUT /sessions/{alias} resolves alias, rejects outputs=null (400), redacts history, and ?token=... authenticates remote SSE
            r_put_null = await client.put(
                "/xcn_every_prompt/sessions/pub-room",
                json={"outputs": None},
                headers=remote_auth,
            )
            assert r_put_null.status == 400

            cfg.update({"external_access": {"allow_read_post": False}})
            r_put_alias = await client.put(
                "/xcn_every_prompt/sessions/pub-room",
                json={"join_mode": "comma"},
                headers=remote_auth,
            )
            assert r_put_alias.status == 200
            put_alias_data = await r_put_alias.json()
            assert put_alias_data["session"]["id"] == s_pub["id"]
            assert put_alias_data["session"]["redacted"] is True
            assert "messages" not in put_alias_data
            assert "turns" not in put_alias_data
            assert db.get_session(s_pub["id"])["join_mode"] == "comma"

            # Remote SSE without token -> 401; with ?token=... -> 200 connected
            r_sse_unauth = await client.get("/xcn_every_prompt/events", headers={"X-Test-Peer-IP": "203.0.113.9"})
            assert r_sse_unauth.status == 401
            r_sse_tok = await client.get(
                f"/xcn_every_prompt/events?token={token}",
                headers={"X-Test-Peer-IP": "203.0.113.9"},
            )
            assert r_sse_tok.status == 200
            sse_conn = await r_sse_tok.content.readuntil(b"\n\n")
            assert b"event: connected" in sse_conn
            await r_sse_tok.release()

            for path in (
                f"/xcn_every_prompt/sessions/{s_pub['id']}/context.md",
                "/xcn_every_prompt/sessions",
                f"/xcn_every_prompt/sessions/{s_pub['id']}",
                f"/xcn_every_prompt/sessions/{s_pub['id']}/messages",
            ):
                r_denied = await client.get(path, headers=remote_auth)
                assert r_denied.status == 403, f"Expected 403 on {path}, got {r_denied.status}"

            # 7) POST /sessions/{id}/replay redacts messages when remote allow_read_post=False,
            #    and /focus tab_id propagates into xcn.remote_run target_tab_id + timeout_sec
            cfg.update({"external_access": {"allow_run": True, "allow_read_post": False}})
            r_rep_redacted = await client.post(
                f"/xcn_every_prompt/sessions/{s_pub['id']}/replay",
                json={"seed": 7},
                headers=remote_auth,
            )
            assert r_rep_redacted.status == 200
            rep_red_data = await r_rep_redacted.json()
            assert rep_red_data["ok"] is True
            assert rep_red_data["redacted"] is True
            assert "messages" not in rep_red_data
            assert "turns" not in rep_red_data
            assert "assembled" not in rep_red_data

            r_foc_tab = await client.post(
                f"/xcn_every_prompt/sessions/{s_pub['id']}/focus",
                json={"node_id": "12", "node_title": "Tab Node", "tab_id": "tab_alpha_99"},
            )
            assert r_foc_tab.status == 200

            sse_tab = await client.get("/xcn_every_prompt/events")
            await sse_tab.content.readuntil(b"\n\n")
            seen_remote_run: Dict[str, Any] = {}

            async def _ack_remote_run_with_tab():
                while True:
                    chunk = await asyncio.wait_for(sse_tab.content.readuntil(b"\n\n"), timeout=5.0)
                    txt_c = chunk.decode("utf-8", errors="replace")
                    if "event: xcn.remote_run" in txt_c:
                        data_line = next(l for l in txt_c.splitlines() if l.startswith("data:"))
                        payload = json.loads(data_line[5:].strip())
                        seen_remote_run.update(payload)
                        await client.post(
                            "/xcn_every_prompt/remote_run/complete",
                            json={"run_id": payload["run_id"], "ok": True, "outputs": []},
                        )
                        return

            ack_task = asyncio.create_task(_ack_remote_run_with_tab())
            _, run_tab_rpc = await _mcp_call(
                client,
                "tools/call",
                {"name": "xcn_run_workflow", "arguments": {"session_id": "pub-room", "wait_for_result": True, "timeout_sec": 17}},
                req_id=30,
            )
            await ack_task
            assert _parse_tool_json(run_tab_rpc)["ok"] is True
            assert seen_remote_run["target_tab_id"] == "tab_alpha_99"
            assert seen_remote_run["timeout_sec"] == 17
            await sse_tab.release()

    try:
        asyncio.run(_run())
    finally:
        cleanup()


def test_from_comfy_input_isolation_exact_path_and_upload_limit(tmp_path, monkeypatch):
    monkeypatch.delenv("XCN_COMFY_ROOT", raising=False)
    monkeypatch.delitem(sys.modules, "folder_paths", raising=False)

    dev_input = tmp_path / "dev_only_input"
    (dev_input / "nested").mkdir(parents=True, exist_ok=True)
    (dev_input / "demo_ref.png").write_bytes(_png_bytes())
    (dev_input / "nested" / "deep.png").write_bytes(_png_bytes(color=(200, 80, 120)))

    # 1) Production registration (no extra_comfy_input_dirs) never falls back to data/comfy_input
    import xcn_every_prompt.routes as routes_mod

    monkeypatch.setattr(routes_mod, "MAX_IMAGE_BYTES", 1024)
    app_prod, cfg_prod, _, _, _, _, cleanup_prod = _mount_shim_app(tmp_path / "prod")
    cfg_prod.comfy_root = None
    (cfg_prod.data_dir / "comfy_input").mkdir(parents=True, exist_ok=True)
    (cfg_prod.data_dir / "comfy_input" / "demo_ref.png").write_bytes(_png_bytes())

    async def _run_prod():
        from aiohttp import FormData

        async with TestClient(TestServer(app_prod)) as client:
            r_miss = await client.post("/xcn_every_prompt/attachments/from_comfy_input", json={"filename": "demo_ref.png"})
            assert r_miss.status == 404
            # Oversized multipart upload is rejected with 413 during chunked streaming
            form = FormData()
            form.add_field("file", b"\x89PNG" + b"0" * 4096, filename="huge.png", content_type="image/png")
            r_big = await client.post("/xcn_every_prompt/attachments/upload", data=form)
            assert r_big.status == 413

    try:
        asyncio.run(_run_prod())
    finally:
        cleanup_prod()

    # 2) Explicitly injected dev input dir works for exact relative paths and rejects silent basename fallback
    app_dev, cfg_dev, _, _, _, _, cleanup_dev = _mount_shim_app(tmp_path / "dev", extra_comfy_input_dirs=[dev_input])
    cfg_dev.comfy_root = None

    async def _run_dev():
        async with TestClient(TestServer(app_dev)) as client:
            r_ok = await client.post("/xcn_every_prompt/attachments/from_comfy_input", json={"filename": "demo_ref.png"})
            assert r_ok.status == 200
            r_nested = await client.post(
                "/xcn_every_prompt/attachments/from_comfy_input",
                json={"filename": "nested/deep.png"},
            )
            assert r_nested.status == 200
            r_wrong_sub = await client.post(
                "/xcn_every_prompt/attachments/from_comfy_input",
                json={"filename": "wrong_dir/demo_ref.png"},
            )
            assert r_wrong_sub.status == 404

    try:
        asyncio.run(_run_dev())
    finally:
        cleanup_dev()
