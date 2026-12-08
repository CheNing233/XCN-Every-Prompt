"""Integration tests for Q (Render) and A (Processor) single-step rerun & QAAAA isolation."""

from __future__ import annotations

import asyncio
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from xcn_every_prompt import config, database, lifecycle, pipeline, routes, wildcards

API = "/xcn_every_prompt"


@pytest.fixture
def rerun_app(tmp_path, monkeypatch):
    from tests._llm_fixtures import seed_test_llm_profiles

    cfg = config.ConfigManager(data_dir=tmp_path / "data", comfy_root=tmp_path)
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    seed_test_llm_profiles(cfg)
    db = database.PromptDatabase(cfg.data_dir / "every_prompt.db")
    wc = wildcards.WildcardEngine(config_manager=cfg, index_dir=tmp_path / "wildcard_idx")

    # Deterministic mock LLM that reflects seed & history count so we can verify seed reroll & QAAAA isolation
    llm = Mock()
    llm.profile_supports_vision.return_value = False
    llm_calls = []

    def fake_generate(**kwargs):
        llm_calls.append(dict(kwargs))
        if kwargs.get("user_text") == "TRIGGER_FAIL":
            raise RuntimeError("transient upstream error")
        seed = kwargs.get("seed")
        hist = kwargs.get("history_messages") or []
        prof = kwargs.get("profile_id") or "default"
        return {
            "ok": True,
            "text": f"{prof}:seed={seed}:hist={len(hist)}:{kwargs.get('user_text', '')}",
            "used_vision": False,
            "provider": "mock",
            "model": f"mock-{prof}",
            "task": kwargs.get("task", "auto"),
        }

    llm.generate.side_effect = fake_generate

    pipe = pipeline.PromptPipeline(config_manager=cfg, db=db, wildcards=wc, wd14=Mock(), llm=llm)
    monkeypatch.setattr(config, "_default_config_manager", cfg)
    monkeypatch.setattr(database, "_default_db", db)
    monkeypatch.setattr(lifecycle, "_default_lifecycle", lifecycle.ModelLifecycleManager())
    monkeypatch.setattr(pipeline, "_default_pipeline", pipe)

    table = web.RouteTableDef()
    fake_server = ModuleType("server")
    fake_server.PromptServer = SimpleNamespace(instance=SimpleNamespace(routes=table))
    monkeypatch.setitem(sys.modules, "server", fake_server)
    monkeypatch.setattr(routes, "_ROUTES_REGISTERED", False)
    assert routes.register_routes()

    app = web.Application()
    app.add_routes(table)
    return SimpleNamespace(app=app, db=db, cfg=cfg, wc=wc, llm_calls=llm_calls)


async def _json(resp, *, status=200):
    assert resp.status == status, await resp.text()
    return await resp.json()


def test_qaaaa_single_step_agent_rerun_isolated_and_preserves_lock(rerun_app):
    async def run():
        async with TestClient(TestServer(rerun_app.app)) as client:
            sess = (await _json(await client.post(f"{API}/sessions", json={"title": "QAAAA"})))["session"]
            sid = sess["id"]

            # Create Q + A1 + A2 + A3 in one fan-out round
            send = await _json(await client.post(
                f"{API}/sessions/{sid}/messages",
                json={
                    "engines": ["llm:local-gguf-default", "llm:openai-compatible", "fn:extract_tags"],
                    "text": "1girl, solo, silver hair",
                    "seed": 100,
                },
            ))
            q_msg = send["user_message"]
            a1, a2, a3 = send["agent_messages"]
            assert (a1["reply_to"], a2["reply_to"], a3["reply_to"]) == (q_msg["id"], q_msg["id"], q_msg["id"])

            # Unlock A2 so we also verify single-step rerun preserves existing unlocked state on normal A
            await _json(await client.put(f"{API}/messages/{a2['id']}", json={"locked": False}))

            rerun_app.llm_calls.clear()
            rerun = await _json(await client.post(f"{API}/messages/{a2['id']}/retry", json={"seed": 999}))
            updated_a2 = rerun["message"]
            assert updated_a2["id"] == a2["id"]
            assert updated_a2["locked"] is False
            assert updated_a2["text"] != a2["text"]
            assert "hist=0:" in updated_a2["text"]  # A1 must NOT leak into sibling A2's history!

            # Verify Q, A1, A3 are completely untouched
            by_id = {m["id"]: m for m in rerun["messages"]}
            assert by_id[q_msg["id"]]["text"] == q_msg["text"]
            assert by_id[a1["id"]]["text"] == a1["text"]
            assert by_id[a3["id"]]["text"] == a3["text"]
            assert len(rerun_app.llm_calls) == 1

    asyncio.run(run())


def test_dynamic_q_single_step_rerun_updates_only_q_and_preserves_downstream_a(rerun_app):
    async def run():
        async with TestClient(TestServer(rerun_app.app)) as client:
            sess = (await _json(await client.post(f"{API}/sessions", json={"title": "DynamicQ"})))["session"]
            sid = sess["id"]

            # Create dynamic Q with inline choices + downstream A
            raw_q = "1girl, {crimson|azure|emerald|golden|violet|silver|ivory|amber} dress"
            send = await _json(await client.post(
                f"{API}/sessions/{sid}/messages",
                json={"engines": ["fn:extract_tags"], "text": raw_q, "seed": 11},
            ))
            q_msg = send["user_message"]
            a_msg = send["agent_messages"][0]
            assert q_msg["raw_text"] == raw_q
            assert q_msg["locked"] is True

            # Rerun Q across seeds until output changes (guaranteed within a few seeds across 8 choices)
            changed = None
            for new_seed in range(200, 240):
                res = await _json(await client.post(f"{API}/messages/{q_msg['id']}/retry", json={"seed": new_seed}))
                if res["message"]["rendered_text"] != q_msg["rendered_text"]:
                    changed = res
                    break
            assert changed is not None
            updated_q = changed["message"]
            assert updated_q["id"] == q_msg["id"]
            assert updated_q["raw_text"] == raw_q
            assert updated_q["locked"] is True
            assert updated_q["meta"]["edited"] is False

            # Downstream locked A must NOT be mutated by single-step Q rerun
            by_id = {m["id"]: m for m in changed["messages"]}
            assert by_id[a_msg["id"]]["text"] == a_msg["text"]

    asyncio.run(run())


def test_normal_ok_agent_rerun_failure_preserves_previous_good_bubble(rerun_app):
    async def run():
        async with TestClient(TestServer(rerun_app.app)) as client:
            sess = (await _json(await client.post(f"{API}/sessions", json={"title": "KeepGood"})))["session"]
            sid = sess["id"]

            q_msg = rerun_app.db.add_message(
                session_id=sid, kind="user", actor={"id": "user", "name": "用户", "origin": "user", "protocol": "LOCAL"},
                raw_text="TRIGGER_FAIL", rendered_text="TRIGGER_FAIL", text="TRIGGER_FAIL", locked=True,
            )
            a_msg = rerun_app.db.add_message(
                session_id=sid, kind="agent",
                actor={"id": "llm:local-gguf-default", "name": "Local GGUF", "origin": "local", "protocol": "GGUF"},
                raw_text="TRIGGER_FAIL", rendered_text="TRIGGER_FAIL", text="previously good output",
                locked=True, reply_to=q_msg["id"],
                meta={"engine": "llm:local-gguf-default", "status": "ok", "replayable": True},
            )

            failed = await _json(await client.post(f"{API}/messages/{a_msg['id']}/retry", json={"seed": 77}), status=422)
            assert failed["ok"] is False
            stored = rerun_app.db.get_message(a_msg["id"])
            assert stored["text"] == "previously good output"
            assert stored["meta"]["status"] == "ok"
            assert stored["locked"] is True

    asyncio.run(run())


def test_single_step_rerun_rejects_edited_and_mcp_messages(rerun_app):
    async def run():
        async with TestClient(TestServer(rerun_app.app)) as client:
            sess = (await _json(await client.post(f"{API}/sessions", json={"title": "Guards"})))["session"]
            sid = sess["id"]

            edited_a = rerun_app.db.add_message(
                session_id=sid, kind="agent",
                actor={"id": "fn:extract_tags", "name": "FN", "origin": "local", "protocol": "FN"},
                raw_text="sky", rendered_text="sky", text="manual", locked=True,
                meta={"engine": "fn:extract_tags", "status": "ok", "edited": True},
            )
            mcp_a = rerun_app.db.add_message(
                session_id=sid, kind="agent",
                actor={"id": "mcp:ext", "name": "Ext", "origin": "mcp", "protocol": "MCP"},
                raw_text="", rendered_text="", text="external result", locked=True,
                meta={"replayable": False},
            )

            res_edited = await _json(await client.post(f"{API}/messages/{edited_a['id']}/retry", json={}), status=400)
            assert res_edited["code"] == "FIXED_LOCKED"

            res_mcp = await _json(await client.post(f"{API}/messages/{mcp_a['id']}/retry", json={}), status=400)
            assert res_mcp["code"] == "NOT_REPLAYABLE"

    asyncio.run(run())
