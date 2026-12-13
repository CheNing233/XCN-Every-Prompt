"""HTTP integration tests for Batch 3 rule-set and Python FN processors."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from textwrap import dedent
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from xcn_every_prompt import config, database, lifecycle, pipeline, routes, wildcards

API = "/xcn_every_prompt"
RULES = f"{API}/rules"
PROCESSORS = f"{API}/processors"
PROCESSORS_TEST = f"{PROCESSORS}/test"
REMOTE = {"X-Test-Peer-IP": "203.0.113.5"}
UPPERCASE = "fn:py_uppercase"


@pytest.fixture
def shim_app(tmp_path, monkeypatch):
    cfg = config.ConfigManager(data_dir=tmp_path / "data", comfy_root=tmp_path)
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    db = database.PromptDatabase(cfg.data_dir / "every_prompt.db")
    wc = wildcards.WildcardEngine(config_manager=cfg, index_dir=tmp_path / "wildcard_idx")
    pipe = pipeline.PromptPipeline(config_manager=cfg, db=db, wildcards=wc, wd14=Mock(), llm=Mock())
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

    @web.middleware
    async def override_test_peer(request, handler):
        peer = request.headers.get("X-Test-Peer-IP")
        if peer:
            request = request.clone(remote=peer)
        return await handler(request)

    app = web.Application(middlewares=[override_test_peer])
    app.add_routes(table)
    return app


@pytest.fixture
def local_processors(tmp_path):
    directory = tmp_path / "data" / "processors"
    directory.mkdir(parents=True, exist_ok=True)
    scripts = {
        "uppercase.py": """
            PROCESSOR_SPEC = {"display_name": "Uppercase"}

            def run(inp):
                return inp.rendered_text.upper()
        """,
        "label.py": """
            from xcn_every_prompt.processors import ProcessOutput

            PROCESSOR_SPEC = {"id": "fn:label", "display_name": "Label", "text_input": "optional"}

            def run(inp):
                if inp.rendered_text == "fail":
                    raise RuntimeError("processor failed")
                return ProcessOutput(text=f"sample [{inp.rendered_text}]", notice="Labeled sample")
        """,
        "reverse.py": """
            from xcn_every_prompt.processors import BaseProcessor, ProcessorSpec, ProcessOutput

            class Processor(BaseProcessor):
                spec = ProcessorSpec(
                    id="fn:reverse",
                    display_name="Reverse",
                    badge_protocol="FN",
                    text_input="required",
                    image_input="none",
                    image_cardinality="merge_all",
                    context_policy="single_turn",
                    invocation="active",
                    replayable=True,
                    output_modalities=("text",),
                )

                def run(self, inp):
                    return ProcessOutput(text=inp.rendered_text[::-1])
        """,
        "bad_import.py": "import missing_batch3_processor_dependency\n",
        "bad_syntax.py": "def run(:\n",
        "_private.py": "raise AssertionError('Private helper must be skipped')\n",
    }
    for filename, source in scripts.items():
        (directory / filename).write_text(dedent(source), encoding="utf-8")
    return directory


async def _json(response, *, status=200):
    assert response.status == status, await response.text()
    return await response.json()


async def _create_role(client, role_id, **settings):
    data = await _json(await client.post(f"{API}/mcp_roles", json={
        "id": role_id, "name": role_id.title(), "allow_remote": True, **settings,
    }))
    return {"Authorization": f"Bearer {data['item']['token']}"}


def test_rule_set_exposure_trial_and_chat(shim_app):
    async def run():
        async with TestClient(TestServer(shim_app)) as client:
            rule_set = {
                "name": "Landscape Cleanup",
                "rules": [
                    {"mode": "replace_tag", "find": "trees", "replace": "forest"},
                    {"mode": "exclude_tag", "find": "draft"},
                ],
            }
            saved = await _json(await client.post(RULES, json={**rule_set, "expose_as_role": True}))
            item = saved["item"]
            assert saved["ok"] and item["expose_as_role"] is True
            assert item in (await _json(await client.get(RULES)))["items"]
            rule_set["id"] = item["id"]
            fn_id = f"fn:rule_{item['id']}"

            for url, key in ((PROCESSORS, "items"), (f"{API}/config", "processors")):
                catalog = await _json(await client.get(url))
                role = next(entry for entry in catalog[key] if entry["id"] == fn_id)
                assert role["display_name"] == rule_set["name"]
                assert (role["source"], role["rule_set_id"]) == ("rule_set", item["id"])

            text = "trees, draft, forest, daylight"
            trial = await _json(await client.post(PROCESSORS_TEST, json={"fn_id": fn_id, "text": text}))
            assert trial["ok"] and trial["fn_id"] == fn_id
            assert trial["output_text"] == "forest, daylight"

            session = (await _json(await client.post(f"{API}/sessions", json={"title": "Landscape"})))["session"]
            messages_url = f"{API}/sessions/{session['id']}/messages"
            result = await _json(await client.post(messages_url, json={"engines": [fn_id], "text": text}))
            agent, = result["agent_messages"]
            assert agent["kind"] == "agent" and agent["actor"]["id"] == fn_id
            assert agent["text"] == "forest, daylight"
            assert agent["reply_to"] == result["user_message"]["id"]
            assert (await _json(await client.get(messages_url)))["messages"] == [result["user_message"], agent]

            for patch in ({}, {"expose_as_role": None}):
                saved = await _json(await client.post(RULES, json={**rule_set, **patch}))
                assert saved["item"]["expose_as_role"] is True
            saved = await _json(await client.post(RULES, json={**rule_set, "expose_as_role": False}))
            assert saved["item"]["expose_as_role"] is False
            for url, key in ((PROCESSORS, "items"), (f"{API}/config", "processors")):
                catalog = await _json(await client.get(url))
                assert fn_id not in {entry["id"] for entry in catalog[key]}

    asyncio.run(run())


def test_scan_and_trial_local_python_processors(shim_app, local_processors):
    async def run():
        async with TestClient(TestServer(shim_app)) as client:
            catalog = await _json(await client.get(PROCESSORS))
            assert catalog["ok"] and Path(catalog["processors_dir"]) == local_processors
            assert catalog["disabled_fn_ids"] == []
            records = {item["filename"]: item for item in catalog["custom_python_processors"]}
            assert "_private.py" not in records
            assert {item["id"] for item in catalog["items"] if item["source"] == "python_file"} == {
                UPPERCASE, "fn:label", "fn:reverse",
            }
            for filename, error_type in (("bad_import.py", "ModuleNotFoundError"), ("bad_syntax.py", "SyntaxError")):
                record = records[filename]
                assert record["status"] == "error"
                assert record["error"].startswith(f"{error_type}:")

            for filename, fn_id, expected in (
                ("uppercase.py", UPPERCASE, "FOREST"),
                ("label.py", "fn:label", "sample [forest]"),
                ("reverse.py", "fn:reverse", "tserof"),
            ):
                record = records[filename]
                assert record["id"] == fn_id and record["status"] == "ok" and record["enabled"] is True
                trial = await _json(await client.post(PROCESSORS_TEST, json={"fn_id": fn_id, "text": "forest"}))
                assert trial["ok"] and trial["fn_id"] == fn_id and trial["output_text"] == expected

            default_text = await _json(await client.post(PROCESSORS_TEST, json={"fn_id": "fn:label"}))
            assert default_text["output_text"] == "sample []" and default_text["notice"] == "Labeled sample"
            failed = await _json(await client.post(PROCESSORS_TEST, json={
                "fn_id": "fn:label", "text": "fail",
            }), status=422)
            assert failed == {"ok": False, "error": "processor failed"}

    asyncio.run(run())


def test_disabled_python_processor_is_trialable_but_rejected_in_chat(shim_app, local_processors):
    async def run():
        async with TestClient(TestServer(shim_app)) as client:
            session = (await _json(await client.post(f"{API}/sessions", json={"title": "Extensions"})))["session"]
            messages_url = f"{API}/sessions/{session['id']}/messages"
            message = {"engines": [UPPERCASE], "text": "daylight"}
            result = await _json(await client.post(messages_url, json=message))
            agent, = result["agent_messages"]
            assert agent["actor"]["id"] == UPPERCASE and agent["text"] == "DAYLIGHT"

            config_url = f"{API}/config"
            await _json(await client.post(config_url, json={"roles": {"disabled_fn_ids": [UPPERCASE]}}))
            catalog = await _json(await client.get(PROCESSORS))
            assert catalog["disabled_fn_ids"] == [UPPERCASE]
            assert UPPERCASE not in {item["id"] for item in catalog["items"]}
            record = next(item for item in catalog["custom_python_processors"] if item["id"] == UPPERCASE)
            assert record["status"] == "ok" and record["enabled"] is False
            settings = await _json(await client.get(config_url))
            assert UPPERCASE not in {item["id"] for item in settings["processors"]}

            rejected = await _json(await client.post(messages_url, json=message), status=400)
            assert rejected == {"ok": False, "error": f"该自定义纯函数处理器已停用: {UPPERCASE}"}
            trial = await _json(await client.post(PROCESSORS_TEST, json={"fn_id": UPPERCASE, "text": "daylight"}))
            assert trial["ok"] and trial["output_text"] == "DAYLIGHT"
            assert (await _json(await client.get(messages_url)))["messages"] == result["messages"]

    asyncio.run(run())


def test_processor_trial_rejects_invalid_inputs(shim_app):
    async def run():
        async with TestClient(TestServer(shim_app)) as client:
            for fn_id in ("llm:default", "tagger", "", None):
                rejected = await _json(await client.post(PROCESSORS_TEST, json={
                    "fn_id": fn_id, "text": "forest",
                }), status=400)
                assert rejected == {"ok": False, "error": "仅支持试跑 fn:* 纯函数处理器"}
            rejected = await _json(await client.post(PROCESSORS_TEST, json={
                "fn_id": "fn:tag_cleanup", "text": 123,
            }), status=400)
            assert rejected == {"ok": False, "error": "text 必须为字符串"}
            unknown = await _json(await client.post(PROCESSORS_TEST, json={
                "fn_id": "fn:missing", "text": "forest",
            }), status=400)
            assert unknown == {"ok": False, "error": "未知的纯函数处理器: fn:missing"}

    asyncio.run(run())


def test_processor_routes_enforce_local_admin_and_read_permissions(shim_app):
    async def run():
        async with TestClient(TestServer(shim_app)) as client:
            operator = await _create_role(client, "operator", allow_read_post=True, allow_run=True)
            restricted = await _create_role(client, "restricted", allow_read_post=False)
            settings = await _json(await client.post(f"{API}/config", json={
                "regenerate_bearer_token": True, "external_access": {"allow_remote": True, "allow_read_post": True},
            }))
            token = settings["config"]["external_access"]["bearer_token"]
            legacy_remote = REMOTE | {"Authorization": f"Bearer {token}"}
            for headers in (operator, REMOTE | operator, legacy_remote):
                assert (await _json(await client.get(PROCESSORS, headers=headers)))["ok"] is True
                for url, body in (
                    (PROCESSORS_TEST, {"fn_id": "fn:tag_cleanup", "text": "forest"}),
                    (RULES, {"name": "Remote Cleanup", "expose_as_role": True}),
                ):
                    denied = await _json(await client.post(url, json=body, headers=headers), status=403)
                    assert denied["code"] == "ADMIN_LOCAL_ONLY"

            for headers in (restricted, REMOTE | restricted):
                denied = await _json(await client.get(PROCESSORS, headers=headers), status=403)
                assert (denied["code"], denied["role_id"]) == ("PERMISSION_DENIED", "restricted")

    asyncio.run(run())
