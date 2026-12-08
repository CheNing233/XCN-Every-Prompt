"""HTTP integration tests for Batch 1 roles, Skills, and managed WD14."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from xcn_every_prompt import config, database, lifecycle, pipeline, routes, tag_dict, wildcards
from xcn_every_prompt.engines.llm_engine import LLMEngine

API = "/xcn_every_prompt"
REMOTE = {"X-Test-Peer-IP": "203.0.113.5"}
UNAUTHORIZED = {"ok": False, "code": "UNAUTHORIZED", "error": "Unauthorized: Invalid Bearer token"}


@pytest.fixture
def wd14():
    return SimpleNamespace(tag_images=Mock(return_value={"model": "fake-wd14", "tags_text": "forest, daylight"}))


@pytest.fixture
def shim_app(tmp_path, monkeypatch, wd14):
    cfg = config.ConfigManager(data_dir=tmp_path / "data", comfy_root=tmp_path)
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    db = database.PromptDatabase(cfg.data_dir / "every_prompt.db")
    wc = wildcards.WildcardEngine(config_manager=cfg, index_dir=tmp_path / "idx")
    manager = lifecycle.ModelLifecycleManager()
    pipe = pipeline.PromptPipeline(
        config_manager=cfg,
        db=db,
        wildcards=wc,
        wd14=wd14,
        llm=LLMEngine(config_manager=cfg, lifecycle=manager),
    )
    td = tag_dict.TagDictionary(config_manager=cfg, index_db_path=tmp_path / "tag_index.db")
    monkeypatch.setattr(config, "_default_config_manager", cfg)
    monkeypatch.setattr(database, "_default_db", db)
    monkeypatch.setattr(wildcards, "_default_wildcards", wc)
    monkeypatch.setattr(lifecycle, "_default_lifecycle", manager)
    monkeypatch.setattr(pipeline, "_default_pipeline", pipe)
    monkeypatch.setattr(tag_dict, "_default_tag_dict", td)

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


async def _json(response, *, status=200):
    assert response.status == status, await response.text()
    return await response.json()


def _bearer(token):
    return {"Authorization": f"Bearer {token}"}


async def _create_role(client, **body):
    data = await _json(await client.post(f"{API}/mcp_roles", json=body))
    assert data["ok"] and data["item"] in data["items"]
    return data["item"]


async def _rpc(client, method="ping", params=None, *, headers=None, status=200):
    payload = {"jsonrpc": "2.0", "id": 1, "method": method}
    if params is not None:
        payload["params"] = params
    return await _json(await client.post(f"{API}/mcp", json=payload, headers=headers), status=status)


async def _call_tool(client, name, arguments, *, headers, denied=False):
    data = await _rpc(client, "tools/call", {"name": name, "arguments": arguments}, headers=headers)
    result = data["result"]
    assert result["isError"] is denied, result
    return json.loads(result["content"][0]["text"])


def test_mcp_role_crud_and_immediate_token_revocation(shim_app):
    async def run():
        async with TestClient(TestServer(shim_app)) as client:
            role = await _create_role(client, id="planner", name="Planner", description="Storyboard drafts")
            assert role["id"] == "planner"
            assert role["secret"] and role["token"] == f"xcn_planner.{role['secret']}"
            assert (await _json(await client.get(f"{API}/mcp_roles")))["items"] == [role]

            for invalid in ({"id": "bad.role"}, {"id": "planner", "name": "Duplicate"}):
                data = await _json(await client.post(f"{API}/mcp_roles", json=invalid), status=400)
                assert data["ok"] is False

            role_url = f"{API}/mcp_roles/planner"
            updated = await _json(await client.put(role_url, json={"name": "Scene Planner", "allow_map": False}))
            assert updated["item"]["name"] == "Scene Planner"
            assert updated["item"]["allow_map"] is False
            assert updated["item"]["token"] == role["token"]
            assert updated["items"] == [updated["item"]]

            original = _bearer(role["token"])
            assert (await _rpc(client, headers=original))["result"] == {}
            assert await _rpc(client, headers=_bearer("xcn_planner.错误"), status=401) == UNAUTHORIZED

            rotated = await _json(await client.post(f"{role_url}/rotate"))
            assert rotated["items"] == [rotated["item"]]
            new_secret = rotated["item"]["secret"]
            assert new_secret != role["secret"]
            assert rotated["item"]["token"] == f"xcn_planner.{new_secret}"
            current = _bearer(rotated["item"]["token"])
            assert await _rpc(client, headers=original, status=401) == UNAUTHORIZED
            assert (await _rpc(client, headers=current))["result"] == {}

            disabled = await _json(await client.put(role_url, json={"enabled": False}))
            assert disabled["item"]["enabled"] is False
            assert await _rpc(client, headers=current, status=401) == UNAUTHORIZED
            assert await _json(await client.delete(role_url)) == {"ok": True, "deleted": True, "items": []}
            assert await _json(await client.delete(role_url)) == {"ok": True, "deleted": False, "items": []}
            assert (await _json(await client.put(role_url, json={"enabled": True}), status=404))["ok"] is False
            assert (await _json(await client.post(f"{role_url}/rotate"), status=404))["ok"] is False

    asyncio.run(run())


def test_mcp_actor_binding_and_independent_role_capabilities(shim_app):
    async def run():
        async with TestClient(TestServer(shim_app)) as client:
            await _json(await client.post(f"{API}/config", json={"external_access": {"allow_run": True}}))
            writer = await _create_role(client, id="writer", name="Scene Writer", allow_map=False, allow_run=False)
            operator = await _create_role(
                client, id="operator", name="Operator", allow_read_post=False, allow_map=True, allow_run=True,
            )
            writer_auth = _bearer(writer["token"])
            operator_auth = _bearer(operator["token"])
            session = (await _json(await client.post(f"{API}/sessions", json={"title": "Storyboard"})))["session"]
            sid = session["id"]

            posted = await _call_tool(
                client, "xcn_post_message",
                {"session_id": sid, "actor_name": "Impersonated Director", "text": "A daylight scene"},
                headers=writer_auth,
            )
            assert posted["ok"]
            history = await _json(await client.get(f"{API}/sessions/{sid}/messages"))
            message = history["messages"][0]
            assert message["actor"] == {"id": "mcp:writer", "name": "Scene Writer", "origin": "mcp", "protocol": "MCP"}
            assert message["actor"] == posted["message"]["actor"]
            assert message["meta"]["mcp_role_id"] == "writer"
            assert message["meta"]["claimed_actor_name"] == "Impersonated Director"

            binding = {"session_id": sid, "port_name": "notes", "items": [{"type": "text", "content": "daylight"}]}
            for name, args, code, cap in (
                ("xcn_bind_output", binding, "PERMISSION_DENIED", "allow_map"),
                ("xcn_run_workflow", {"session_id": sid}, "RUN_DISABLED", "allow_run"),
            ):
                denied = await _call_tool(client, name, args, headers=writer_auth, denied=True)
                assert (denied["code"], denied["role_id"], denied["capability"]) == (code, "writer", cap)
            mapped = await _call_tool(client, "xcn_bind_output", binding, headers=operator_auth)
            assert mapped["ok"] is True
            ran = await _call_tool(client, "xcn_run_workflow", {"session_id": sid}, headers=operator_auth)
            assert ran["ok"] is True

            denied = await _call_tool(client, "xcn_get_session", {"session_id": sid}, headers=operator_auth, denied=True)
            assert (denied["code"], denied["role_id"], denied["capability"]) == (
                "PERMISSION_DENIED", "operator", "allow_read_post",
            )
            rest_denied = await _json(await client.get(f"{API}/sessions", headers=operator_auth), status=403)
            assert (rest_denied["code"], rest_denied["role_id"]) == ("PERMISSION_DENIED", "operator")
            pin_denied = await _json(
                await client.put(f"{API}/messages/{message['id']}", json={"pinned": True}, headers=writer_auth),
                status=403,
            )
            assert (pin_denied["code"], pin_denied["role_id"]) == ("PERMISSION_DENIED", "writer")
            replay = await _json(await client.post(f"{API}/sessions/{sid}/replay", json={}, headers=operator_auth))
            assert replay["ok"] and replay["redacted"]
            assert "messages" not in replay

    asyncio.run(run())


def test_remote_role_access_and_credential_redaction(shim_app):
    async def run():
        async with TestClient(TestServer(shim_app)) as client:
            local_role = await _create_role(client, name="Local Planner")
            await _create_role(client, name="Disabled Remote", allow_remote=True, enabled=False)
            assert (await _rpc(client, headers=REMOTE, status=403))["error"] == "Remote access disabled"
            assert await _rpc(client, headers=REMOTE | _bearer("unknown-token"), status=401) == UNAUTHORIZED
            denied = await _rpc(client, headers=REMOTE | _bearer(local_role["token"]), status=403)
            assert denied["code"] == "REMOTE_FORBIDDEN_FOR_ROLE"

            remote_role = await _create_role(client, id="remote", name="Remote Planner", allow_remote=True)
            remote_auth = REMOTE | _bearer(remote_role["token"])
            remote_restricted = await _create_role(
                client, id="restricted", name="Restricted", allow_remote=True, allow_read_post=False,
            )
            settings = await _json(await client.post(f"{API}/config", json={
                "regenerate_bearer_token": True,
                "external_access": {"allow_read_post": False},
                "llm": {"profiles": [{"id": "api", "provider": "openai_api", "api_key": "test-profile-key"}]},
            }))
            assert settings["config"]["external_access"]["allow_remote"] is False
            assert remote_role in settings["mcp_roles"]
            legacy_auth = REMOTE | _bearer(settings["config"]["external_access"]["bearer_token"])
            assert (await _rpc(client, headers=legacy_auth, status=403))["error"] == "Remote access disabled"
            assert await _rpc(client, headers=REMOTE, status=401) == UNAUTHORIZED
            assert (await _rpc(client, headers=remote_auth))["result"] == {}

            listed = await _json(await client.get(f"{API}/mcp_roles", headers=remote_auth))
            assert listed["items"] and all(r["secret"] == r["token"] == "***" for r in listed["items"])
            denied = await _json(
                await client.get(f"{API}/mcp_roles", headers=REMOTE | _bearer(remote_restricted["token"])), status=403,
            )
            assert (denied["code"], denied["role_id"]) == ("PERMISSION_DENIED", "restricted")
            response = await _json(await client.get(f"{API}/config", headers=remote_auth))
            ext = response["config"]["external_access"]
            assert ext["bearer_token"] == "***"
            assert ext["mcp_roles"] and all(r["secret"] == "***" for r in ext["mcp_roles"])
            assert response["config"]["llm"]["profiles"][0]["api_key"] == "***"
            assert response["mcp_roles"] == listed["items"]
            assert remote_role in (await _json(await client.get(f"{API}/mcp_roles")))["items"]

            events_url = f"{API}/events"
            query = {"token": remote_role["token"]}
            async with client.get(events_url, params=query, headers=REMOTE) as events:
                assert events.status == 200
                assert b"event: connected" in await asyncio.wait_for(events.content.readuntil(b"\n\n"), timeout=2)
            wrong_header = await client.get(events_url, params=query, headers=REMOTE | _bearer("unknown-token"))
            assert await _json(wrong_header, status=401) == UNAUTHORIZED

            await _json(await client.post(f"{API}/config", json={"external_access": {"allow_remote": True}}))
            assert (await _rpc(client, headers=legacy_auth))["result"] == {}
            denied = await _rpc(client, headers=REMOTE | _bearer(local_role["token"]), status=403)
            assert denied["code"] == "REMOTE_FORBIDDEN_FOR_ROLE"

    asyncio.run(run())


def test_loopback_mcp_compatibility_switch_keeps_ui_available(shim_app):
    async def run():
        async with TestClient(TestServer(shim_app)) as client:
            assert (await _rpc(client))["result"] == {}
            role = await _create_role(client, name="Local Writer")
            settings = await _json(await client.post(f"{API}/config", json={
                "regenerate_bearer_token": True,
                "external_access": {"allow_unauthenticated_loopback": False},
            }))
            assert (await _rpc(client, status=401))["code"] == "MCP_TOKEN_REQUIRED"
            for path in ("/status", "/config", "/sessions"):
                assert (await _json(await client.get(f"{API}{path}")))["ok"] is True
            assert await _rpc(client, headers=_bearer("unknown-token"), status=401) == UNAUTHORIZED

            for token in (role["token"], settings["config"]["external_access"]["bearer_token"]):
                headers = _bearer(token)
                assert (await _rpc(client, headers=headers))["result"] == {}
                denied = await _rpc(client, headers=headers | {"Origin": "https://foreign.example"}, status=403)
                assert denied["code"] == "FORBIDDEN_ORIGIN"
            denied = await _rpc(client, headers={"Origin": "https://foreign.example"}, status=403)
            assert denied["code"] == "FORBIDDEN_ORIGIN"

    asyncio.run(run())


def test_mcp_roles_cannot_use_host_admin_writes(shim_app):
    async def run():
        async with TestClient(TestServer(shim_app)) as client:
            role = await _create_role(client, id="operator", name="Operator", allow_remote=True, allow_run=True)
            for headers in (_bearer(role["token"]), REMOTE | _bearer(role["token"])):
                for method, path, body in (
                    ("POST", "/config", {"external_access": {"allow_unauthenticated_loopback": False}}),
                    ("POST", "/mcp_roles", {"name": "New Role"}),
                    ("PUT", "/mcp_roles/operator", {"name": "Changed"}),
                    ("POST", "/mcp_roles/operator/rotate", {}),
                    ("DELETE", "/mcp_roles/operator", None),
                    ("POST", "/skills", {"id": "caption", "instruction": "Write a caption."}),
                    ("POST", "/skills/expand_nl/reset", {}),
                    ("DELETE", "/skills/caption", None),
                    ("POST", "/vram/unload", {}),
                ):
                    response = await client.request(method, f"{API}{path}", json=body, headers=headers)
                    denied = await _json(response, status=403)
                    assert denied["code"] == "ADMIN_LOCAL_ONLY", (method, path, denied)
            assert (await _json(await client.get(f"{API}/mcp_roles")))["items"] == [role]

    asyncio.run(run())


def test_skill_management_lifecycle(shim_app):
    async def run():
        async with TestClient(TestServer(shim_app)) as client:
            url = f"{API}/skills"
            before = await _json(await client.get(url))
            builtin = next(item for item in before["items"] if item["id"] == "expand_nl")
            custom = {"id": "caption", "label": "Caption", "description": "Write a caption", "instruction": "Use one line."}
            created = await _json(await client.post(url, json=custom))
            assert created["ok"] and created["item"] in created["items"]
            assert all(created["item"][key] == value for key, value in custom.items())
            assert created["item"]["builtin"] is False

            for invalid in ({"id": "bad skill", "instruction": "Use one line."}, {"id": "caption", "instruction": " "}):
                assert (await _json(await client.post(url, json=invalid), status=400))["ok"] is False
            customized = {"id": builtin["id"], "instruction": "Write two sentences.", "label": "Short expansion"}
            edited = await _json(await client.post(url, json=customized))
            assert all(edited["item"][key] == value for key, value in customized.items())
            assert edited["item"]["builtin"] and edited["item"]["is_modified"]
            assert edited["item"] in edited["items"]
            reset = await _json(await client.post(f"{url}/{builtin['id']}/reset"))
            assert reset["item"] == builtin and builtin in reset["items"]
            assert (await _json(await client.post(f"{url}/missing/reset"), status=404))["ok"] is False
            assert (await _json(await client.delete(f"{url}/{builtin['id']}"), status=400))["ok"] is False
            assert await _json(await client.delete(f"{url}/caption")) == {
                "ok": True, "deleted": True, "items": before["items"],
            }
            assert (await _json(await client.get(url)))["items"] == before["items"]

    asyncio.run(run())


def test_managed_wd14_role_in_config_and_chat_execution(shim_app, wd14):
    async def run():
        async with TestClient(TestServer(shim_app)) as client:
            role = {
                "id": "landscape",
                "name": "Landscape Tags",
                "model": "landscape.onnx",
                "image_cardinality": "take_first",
                "general_threshold": 0.61,
                "use_gpu": False,
            }
            engine = "tagger:role:landscape"
            config_url = f"{API}/config"
            saved = await _json(await client.post(config_url, json={"tagger": {"roles": [role]}}))
            loaded = await _json(await client.get(config_url))
            for data in (saved, loaded):
                managed = next(item for item in data["processors"] if item["id"] == engine)
                assert managed["display_name"] == role["name"]
                assert managed["role_id"] == role["id"]
                assert managed["image_cardinality"] == "take_first"
                assert data["custom_python_processors"] == []

            png = io.BytesIO()
            Image.new("RGB", (12, 8), "green").save(png, format="PNG")
            attachment = (await _json(await client.post(
                f"{API}/attachments/upload", json={"base64": base64.b64encode(png.getvalue()).decode("ascii")},
            )))["attachment"]
            session = (await _json(await client.post(f"{API}/sessions", json={"title": "Landscape"})))["session"]
            result = await _json(await client.post(
                f"{API}/sessions/{session['id']}/messages",
                json={"engine": engine, "attachments": [attachment], "raise_on_error": True},
            ))
            message = result["agent_messages"][0]
            assert message["actor"]["id"] == engine
            assert message["actor"]["name"] == role["name"]
            assert message["text"] == "forest, daylight"
            wd14.tag_images.assert_called_once()
            args, kwargs = wd14.tag_images.call_args
            assert [Path(image).name for image in args[0]] == [attachment["filename"]]
            assert kwargs["overrides"]["model"] == role["model"]
            assert kwargs["overrides"]["general_threshold"] == role["general_threshold"]
            assert kwargs["overrides"]["use_gpu"] is False

    asyncio.run(run())
