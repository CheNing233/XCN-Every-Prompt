"""Regression coverage for the joint review's backend fixes."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from xcn_every_prompt import config, database, lifecycle, mcp_server, pipeline, processors, routes, tag_dict, wildcards

API = "/xcn_every_prompt"


@pytest.fixture
def backend(tmp_path, monkeypatch):
    cfg = config.ConfigManager(data_dir=tmp_path / "data", comfy_root=tmp_path)
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    db = database.PromptDatabase(tmp_path / "sessions.db")
    wc = wildcards.WildcardEngine(cfg, index_dir=tmp_path / "idx")
    tags = tag_dict.TagDictionary(cfg, tmp_path / "tag_index.db")
    store = pipeline.AttachmentStore(tmp_path / "attachments")
    pipe = pipeline.PromptPipeline(config_manager=cfg, db=db, wildcards=wc, wd14=Mock(), llm=Mock(), attachments=store)
    monkeypatch.setattr(config, "_default_config_manager", cfg)
    monkeypatch.setattr(database, "_default_db", db)
    monkeypatch.setattr(wildcards, "_default_wildcards", wc)
    monkeypatch.setattr(tag_dict, "_default_tag_dict", tags)
    monkeypatch.setattr(pipeline, "_default_pipeline", pipe)
    monkeypatch.setattr(lifecycle, "_default_lifecycle", lifecycle.ModelLifecycleManager())
    table = web.RouteTableDef()
    server = SimpleNamespace(routes=table, sockets={})
    monkeypatch.setitem(sys.modules, "server", SimpleNamespace(PromptServer=SimpleNamespace(instance=server)))
    monkeypatch.setattr(routes, "_ROUTES_REGISTERED", False)
    assert routes.register_routes()

    @web.middleware
    async def peer_override(request, handler):
        remote = request.headers.get("X-Test-Peer-IP")
        return await handler(request.clone(remote=remote) if remote else request)

    app = web.Application(middlewares=[peer_override])
    app.add_routes(table)
    return SimpleNamespace(app=app, cfg=cfg, db=db, store=store, pipe=pipe, server=server)


def png_bytes():
    image = io.BytesIO()
    Image.new("RGB", (8, 8)).save(image, format="PNG")
    return image.getvalue()


def role_headers(cfg, name, **permissions):
    role = cfg.create_mcp_role(role_id=name, name=name.title(), **permissions)
    return {"Authorization": f"Bearer {role['token']}"}


async def response_json(response, status=200):
    assert response.status == status, await response.text()
    return await response.json()


async def call_tool(client, name, arguments, headers=None, *, error=False):
    result = (await response_json(await client.post(f"{API}/mcp", headers=headers, json={
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    })))["result"]
    assert result["isError"] is error, result
    return json.loads(result["content"][0]["text"])


def test_loopback_host_header_is_validated_without_an_origin(backend):
    headers = role_headers(backend.cfg, "reader")

    async def run():
        async with TestClient(TestServer(backend.app)) as client:
            url = f"{API}/sessions"
            denied = await response_json(await client.get(url, headers={"Host": "rebound.example:8188"}), 403)
            assert denied == {
                "ok": False, "code": "FORBIDDEN_HOST", "error": "Forbidden: untrusted loopback Host header",
            }
            for host in ("localhost:8188", "127.0.0.1", "[::1]:8188"):
                assert (await response_json(await client.get(url, headers={"Host": host})))["ok"]
            assert (await response_json(await client.get(url, headers={**headers, "Host": "proxy.example"})))["ok"]
            origin = await response_json(await client.get(url, headers={"Origin": "https://foreign.example"}), 403)
            assert origin["code"] == "FORBIDDEN_ORIGIN"

    asyncio.run(run())


def test_session_ids_are_normalized_before_rest_and_mcp_privacy_checks(backend):
    db = backend.db
    db.ensure_session("default")
    db.update_session("default", {"privacy_mode": "final_only"})
    public = db.create_session("Public", alias="padded-alias")
    db.set_session_focus(public["id"], node_id="5")
    headers = role_headers(backend.cfg, "runner", allow_run=True)

    async def run():
        async with TestClient(TestServer(backend.app)) as client:
            path = f"{API}/sessions/%20%09"
            for method, suffix in (
                ("GET", ""), ("PATCH", ""), ("GET", "/messages"), ("POST", "/messages"),
                ("POST", "/assemble"), ("POST", "/replay"), ("GET", "/context.md"),
                ("GET", "/run_snapshots"),
            ):
                result = await response_json(await client.request(method, path + suffix, headers=headers), 403)
                assert (result["code"], result["session_id"]) == ("PRIVACY_FINAL_ONLY", "default")
            denied_delete = await response_json(await client.delete(path, headers=headers), 403)
            assert denied_delete["code"] == "ADMIN_LOCAL_ONLY"

            private_run = await response_json(await client.post(
                f"{API}/composer/run", json={"composer_state": '{"session_id": "  "}'}, headers=headers,
            ), 403)
            assert private_run["session_id"] == "default"
            public_run = await response_json(await client.post(
                f"{API}/composer/run",
                json={"prompt": "canonical session", "composer_state": {"session_id": " padded-alias "}},
                headers=headers,
            ))
            assert public_run["user_message"]["session_id"] == public["id"]
            assert db.get_session("padded-alias") is None
            assert db.list_messages("default") == []

            for name, extra in (
                ("xcn_get_session", {}),
                ("xcn_post_message", {"text": "blocked"}),
                ("xcn_bind_output", {"items": []}),
                ("xcn_run_workflow", {}),
                ("xcn_query_assets", {"kind": "render_preview", "template": "{{ msg(1) }}"}),
            ):
                blocked = await call_tool(client, name, {"session_id": " \t", **extra}, headers, error=True)
                assert blocked["code"] == "PRIVACY_FINAL_ONLY"
            focused = await call_tool(client, "xcn_get_session", {}, headers)
            assert focused["session"]["id"] == public["id"]

    asyncio.run(run())


def test_external_rest_cannot_send_private_attachments_to_processors(backend, monkeypatch):
    db = backend.db
    db.ensure_session("public")
    db.ensure_session("private")
    image = backend.store.save_bytes(png_bytes(), "private.png")
    bound_image = backend.store.save_bytes(png_bytes(), "bound-only.png")
    filename = image["filename"]
    db.add_message(session_id="private", kind="user", actor=db._default_user_actor(), attachments=[image])
    db.add_message(
        session_id="private", kind="agent", actor={"id": "tagger"},
        input_binding={"images_from": [{"type": "attachment", "filename": bound_image["filename"]}]},
    )
    db.update_session("private", {"privacy_mode": "final_only"})
    infer = Mock(side_effect=AssertionError("private attachment reached inference"))
    monkeypatch.setattr(backend.pipe.wd14, "tag_images", infer)
    headers = role_headers(backend.cfg, "sender", allow_run=True)

    async def run():
        async with TestClient(TestServer(backend.app)) as client:
            url = f"{API}/sessions/public/messages"
            requests = (
                (url, {"attachments": [image]}),
                (url, {"attachments": [bound_image]}),
                (url, {"composer_state": {"attachments": [filename]}}),
                (url, {"input_binding": {"images_from": [{"type": "attachment", "filename": filename}]}}),
                (f"{API}/sessions/public/turns", {"attachments": [image]}),
                (f"{API}/composer/run", {"attachments": [image]}),
                (f"{API}/composer/run", {"composer_state": {"session_id": "public", "attachments": [filename]}}),
            )
            for endpoint, fields in requests:
                denied = await response_json(await client.post(
                    endpoint, json={"engine": "tagger", **fields}, headers=headers,
                ), 403)
                assert denied["code"] == "PRIVACY_PROTECTED"
            assert db.list_messages("public") == []
            outputs = db.get_session("public")["outputs"]
            denied = await response_json(await client.patch(f"{API}/sessions/public", headers=headers, json={
                "outputs": [*outputs, {"kind": " image ", "source": "attachment", "filename": filename}],
            }), 403)
            assert denied["code"] == "PRIVACY_PROTECTED"
            assert db.get_session("public")["outputs"] == outputs

            shared = db.add_message(
                session_id="public", kind="user", actor=db._default_user_actor(), attachments=[image],
            )
            denied = await response_json(await client.post(
                url, headers=headers, json={"engine": "tagger", "input_binding": {
                    "images_from": [{"type": "message", "message_id": shared["id"]}],
                }},
            ), 403)
            assert denied["code"] == "PRIVACY_PROTECTED"
            infer.assert_not_called()
            public_image = backend.store.save_bytes(png_bytes(), "new.png")
            success = await response_json(await client.post(
                url, headers=headers, json={"attachments": [public_image]},
            ))
            assert success["user_message"]["attachments"][0]["filename"] == public_image["filename"]

    asyncio.run(run())


def test_loopback_mcp_role_cannot_import_a_host_path(backend, tmp_path):
    local_file = tmp_path / "host.png"
    raw_image = png_bytes()
    local_file.write_bytes(raw_image)
    backend.db.ensure_session("images")
    headers = role_headers(backend.cfg, "illustrator")

    async def run():
        async with TestClient(TestServer(backend.app)) as client:
            for image in (
                {"local_path": str(local_file)}, {"path": str(local_file)},
                {"file_path": str(local_file)}, str(local_file),
            ):
                denied = await call_tool(
                    client, "xcn_post_message", {"session_id": "images", "images": [image]}, headers, error=True,
                )
                assert denied["code"] == "REMOTE_LOCAL_PATH_FORBIDDEN"
            assert backend.db.list_messages("images") == []
            encoded = base64.b64encode(raw_image).decode("ascii")
            posted = await call_tool(client, "xcn_post_message", {"session_id": "images", "images": [encoded]}, headers)
            assert len(posted["images"]) == 1
            imported = await call_tool(client, "xcn_post_message", {"session_id": "images", "images": [str(local_file)]})
            assert len(imported["images"]) == 1

    asyncio.run(run())


def test_map_and_run_do_not_grant_read_post(backend):
    db = backend.db
    db.ensure_session("public")
    writer = role_headers(backend.cfg, "writer", allow_map=False)
    operator = role_headers(backend.cfg, "operator", allow_read_post=False, allow_run=True)
    backend.pipe.execute_chat_messages(session_id="public", text="session content")

    async def run():
        async with TestClient(TestServer(backend.app)) as client:
            session = f"{API}/sessions/public"
            pin = await response_json(await client.post(
                session + "/messages", headers=writer, json={"text": "pin", "pin_immediately": True},
            ), 403)
            assert pin["code"] == "PERMISSION_DENIED"
            assert len(db.list_messages("public")) == 1
            for method in ("PATCH", "PUT"):
                disconnected = await response_json(await client.request(
                    method, session, headers=operator, json={"outputs": []},
                ), 400)
                assert disconnected["code"] == "ANTI_DISCONNECT"

            mapped = await call_tool(client, "xcn_bind_output", {
                "session_id": "public", "port_name": "notes", "items": [{"type": "text", "content": "bound content"}],
            }, operator)
            assert mapped == {"ok": True, "session_id": "public", "outputs_count": 2}
            body = {"prompt": "run content", "composer_state": {"session_id": "public"}}
            executed = await response_json(await client.post(f"{API}/composer/run", headers=operator, json=body))
            assert executed == {"ok": True, "redacted": True}
            assert db.list_messages("public")[-1]["text"] == "run content"
            failed_run = await response_json(await client.post(
                f"{API}/composer/run", headers=operator, json={**body, "engine": "tagger"},
            ), 422)
            assert failed_run == {"ok": False, "code": "MISSING_IMAGE", "redacted": True}
            visible = await response_json(await client.post(f"{API}/composer/run", json=body))
            assert visible["assembled"] and visible["user_message"]["text"] == "run content"

    asyncio.run(run())


def test_rest_message_mutations_are_bound_to_the_authenticated_author_and_session(backend):
    db = backend.db
    host = backend.pipe.execute_chat_messages(session_id="studio", text="host text")["user_message"]
    db.ensure_session("other")
    writer = role_headers(backend.cfg, "writer")
    stranger = role_headers(backend.cfg, "stranger", allow_remote=True)
    stranger["X-Test-Peer-IP"] = "203.0.113.42"

    async def run():
        async with TestClient(TestServer(backend.app)) as client:
            path = f"{API}/sessions/studio/messages"
            posted = await response_json(await client.post(path, headers=writer, json={
                "text": "writer text", "actor": {"id": "host"}, "meta": {"edited": True},
            }))
            msg = posted["user_message"]
            assert msg["actor"] == {"id": "mcp:writer", "name": "Writer", "origin": "mcp", "protocol": "MCP"}
            message_path = f"{path}/{msg['id']}"
            for url, headers in (
                (message_path, stranger),
                (f"{API}/sessions/other/messages/{msg['id']}", writer),
                (f"{path}/{host['id']}", writer),
            ):
                for method in ("PATCH", "DELETE"):
                    denied = await response_json(await client.request(method, url, headers=headers), 403)
                    assert denied["code"] == "FORBIDDEN_ACTOR"
            for method, url in (
                ("PUT", f"{API}/messages/{host['id']}"), ("DELETE", f"{API}/turns/{host['id']}"),
            ):
                denied = await response_json(await client.request(method, url, headers=writer), 403)
                assert denied["code"] == "FORBIDDEN_ACTOR"

            changed = await response_json(await client.patch(message_path, headers=writer, json={
                "text": "edited text", "raw_text": "hidden", "locked": False, "kind": "agent",
                "actor": {"id": "host"}, "meta": {"claimed": True, "replayable": True},
            }))
            updated = changed["message"]
            assert updated["text"] == "edited text"
            assert updated["meta"] == {**msg["meta"], "edited": True}
            for field in ("raw_text", "kind", "actor", "locked"):
                assert updated[field] == msg[field]
            assert (await response_json(await client.delete(message_path, headers=writer)))["deleted"]
            assert db.get_message(msg["id"]) is None
            assert db.get_message(host["id"])["text"] == "host text"

    asyncio.run(run())


def test_sse_filters_subscribers_and_only_host_can_complete_runs(backend):
    backend.db.ensure_session("public")
    backend.db.ensure_session("private")
    backend.db.update_session("private", {"privacy_mode": "final_only"})
    reader = role_headers(backend.cfg, "reader", allow_run=True)
    operator = role_headers(backend.cfg, "operator", allow_read_post=False, allow_run=True)

    async def frame(stream):
        return await asyncio.wait_for(stream.content.readuntil(b"\n\n"), timeout=2)

    async def run():
        async with TestClient(TestServer(backend.app)) as client:
            read_stream = await client.get(f"{API}/events", headers=reader)
            blind_stream = await client.get(f"{API}/events", headers=operator)
            assert b"connected" in await frame(read_stream)
            assert b"connected" in await frame(blind_stream)
            status = await response_json(await client.get(f"{API}/status"))
            assert status["active_frontends"] == 0
            inactive = await call_tool(client, "xcn_run_workflow", {
                "session_id": "public", "wait_for_result": True,
            }, reader, error=True)
            assert inactive["code"] == "NO_ACTIVE_FRONTEND"

            host_stream = await client.get(f"{API}/events")
            assert b"connected" in await frame(host_stream)
            backend.server.sockets["canvas"] = object()
            status = await response_json(await client.get(f"{API}/status"))
            assert status["active_frontends"] == 2
            await response_json(await client.post(f"{API}/sessions/private/messages", json={"text": "event"}))
            await response_json(await client.delete(f"{API}/sessions/private"))
            await response_json(await client.post(f"{API}/sessions/public/messages", json={"text": "event"}))
            assert b'"session_id": "private"' in await frame(host_stream)
            assert b'"reason": "delete_session"' in await frame(host_stream)
            assert b'"session_id": "public"' in await frame(host_stream)
            assert b'"session_id": "public"' in await frame(read_stream)
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(blind_stream.content.readuntil(b"\n\n"), timeout=0.1)

            run_id = "local_callback"
            future = mcp_server.register_remote_run(run_id)
            try:
                completion = {"ok": True, "run_id": run_id}
                for endpoint in ("composer/run_complete", "remote_run/complete"):
                    denied = await response_json(await client.post(
                        f"{API}/{endpoint}", headers=operator, json=completion,
                    ), 403)
                    assert denied["code"] == "ADMIN_LOCAL_ONLY"
                    assert not future.done()
                confirmed = await response_json(await client.post(f"{API}/composer/run_complete", json=completion))
                assert confirmed["resolved"]
                assert await asyncio.wait_for(future, timeout=2) == completion
            finally:
                mcp_server.cancel_remote_run(run_id)
                for stream in (read_stream, blind_stream, host_stream):
                    stream.close()

    asyncio.run(run())


@pytest.fixture
def wildcard_engine(tmp_path, monkeypatch):
    cfg = config.ConfigManager(data_dir=tmp_path / "data", comfy_root=tmp_path)
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    engine = wildcards.WildcardEngine(cfg, index_dir=tmp_path / "idx")
    local = engine.get_writable_dir()
    local.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "WILDCARDS_DIR", local)
    return engine


def test_wildcard_scan_read_clone_and_writes_respect_source_boundaries(wildcard_engine, tmp_path):
    engine = wildcard_engine
    local = engine.get_writable_dir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    cached = local / "cached.txt"
    cached.write_text("original", encoding="utf-8")
    assert engine.resolve_path("cached") == cached
    cached.unlink()
    cached.symlink_to(outside)

    assert engine.resolve_path("cached") is None
    with pytest.raises(FileNotFoundError):
        engine.read_wildcard_content("cached")
    with pytest.raises(FileNotFoundError):
        engine.clone_to_local("cached", "copy")
    assert engine.scan(force=True) == []

    inside = local / "inside.txt"
    inside.write_text("readable", encoding="utf-8")
    (local / "alias.txt").symlink_to(inside)
    data = local / "inside.csv"
    data.write_text("other extension", encoding="utf-8")
    (local / "wrong-extension.txt").symlink_to(data)
    assert {entry["name"] for entry in engine.scan(force=True)} == {"inside", "alias"}
    assert engine.read_wildcard_content("alias")["content"] == "readable"
    assert engine.read_wildcard_content("alias")["editable"] is False
    assert engine.clone_to_local("alias", "verified-copy")["line_count"] == 1
    for name in ("alias", "cached"):
        with pytest.raises(PermissionError):
            engine.save_local_wildcard(name, "replacement")
        with pytest.raises(PermissionError):
            engine.delete_local_wildcard(name)
    assert inside.read_text(encoding="utf-8") == "readable"
    assert outside.read_text(encoding="utf-8") == "outside"


def test_wildcard_writes_reject_linked_parent_directories(wildcard_engine):
    engine = wildcard_engine
    local = engine.get_writable_dir()
    target = local / "actual"
    target.mkdir()
    real_file = target / "source.txt"
    real_file.write_text("original", encoding="utf-8")
    link = local / "linked"
    if os.name == "nt":
        subprocess.run(
            ["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(target)],
            check=True, capture_output=True,
        )
        assert not link.is_symlink()
    else:
        link.symlink_to(target, target_is_directory=True)
    assert (link / real_file.name).is_file()
    with pytest.raises(PermissionError):
        engine.save_local_wildcard("linked/source", "replacement")
    with pytest.raises(PermissionError):
        engine.delete_local_wildcard("linked/source")
    assert real_file.read_text(encoding="utf-8") == "original"


def test_large_wildcard_streams_index_and_cannot_be_overwritten(wildcard_engine, monkeypatch):
    engine = wildcard_engine
    source = engine.get_writable_dir() / "large.txt"
    chunk_size = 64 * 1024
    raw = b" " * chunk_size + b"# comment\r\n\r\n" + b"x" * (1024 * 1024) + b"\nlast"
    source.write_bytes(raw)
    original_open = Path.open
    read_sizes = []

    class ChunkReader:
        def __init__(self, file):
            self.file = file

        def __enter__(self):
            self.file.__enter__()
            return self

        def __exit__(self, *exc):
            return self.file.__exit__(*exc)

        def read(self, size):
            assert 0 < size <= chunk_size
            read_sizes.append(size)
            return self.file.read(size)

    def guard_open(path, mode="r", *args, **kwargs):
        file = original_open(path, mode, *args, **kwargs)
        return ChunkReader(file) if path == source and mode == "rb" else file

    with monkeypatch.context() as guard:
        guard.setattr(Path, "open", guard_open)
        assert engine.get_line_count(source) == 2
    assert len(read_sizes) > 1
    assert engine.sample_line(source, random.Random(0)) == "last"
    with pytest.raises(ValueError, match="1 MiB"):
        engine.save_local_wildcard("large", "small replacement")
    assert source.read_bytes() == raw
    assert list(engine.index_dir.glob("*.tmp")) == []


def test_all_fn_types_respect_disable_and_rule_exposure(tmp_path):
    cfg = config.ConfigManager(data_dir=tmp_path / "data")
    db = database.PromptDatabase(tmp_path / "sessions.db")
    exposed = db.upsert_rule_set(name="Exposed", expose_as_role=True)
    hidden = db.upsert_rule_set(name="Hidden")
    rule_id = f"fn:rule_{exposed['id']}"
    hidden_id = f"fn:rule_{hidden['id']}"
    script = cfg.get_custom_processors_dir() / "joint.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(
        'PROCESSOR_SPEC = {"id": "fn:joint", "display_name": "Joint"}\n'
        'def run(inp):\n    return inp.rendered_text\n',
        encoding="utf-8",
    )
    disabled = ("fn:tag_cleanup", "fn:extract_tags", rule_id, "fn:joint")
    cfg.update({"roles": {"disabled_fn_ids": list(disabled)}})
    for engine_id in disabled:
        with pytest.raises(ValueError, match="已停用"):
            processors.resolve_processor(engine_id, cfg, db=db)
        assert processors.resolve_processor(engine_id, cfg, db=db, allow_disabled=True).spec.id == engine_id
    with pytest.raises(ValueError, match="未公开"):
        processors.resolve_processor(hidden_id, cfg, db=db)
    assert processors.resolve_processor(hidden_id, cfg, db=db, allow_disabled=True).spec.id == hidden_id


def test_explicit_llm_and_tagger_roles_do_not_fall_back(tmp_path):
    cfg = config.ConfigManager(data_dir=tmp_path / "data")
    cfg.update({
        "paths": {"auto_discover_comfy_assets": False},
        "llm": {"default_profile": "active", "profiles": [
            {"id": "active", "provider": "openai_api"},
            {"id": "inactive", "enabled": False},
        ]},
        "tagger": {"roles": [
            {"id": "active", "name": "Active"},
            {"id": "inactive", "name": "Inactive", "enabled": False},
        ]},
    })
    for engine in ("llm:missing", "tagger:role:missing"):
        with pytest.raises(ValueError, match="未找到"):
            processors.resolve_processor(engine, cfg)
    for engine in ("llm:inactive", "tagger:role:inactive"):
        with pytest.raises(ValueError, match="已停用"):
            processors.resolve_processor(engine, cfg)
    assert isinstance(processors.resolve_processor("llm", cfg), processors.OpenAIAPIProcessor)
    assert isinstance(processors.resolve_processor("llm:default", cfg), processors.OpenAIAPIProcessor)
    assert processors.resolve_processor("llm:file:local.gguf", cfg).spec.id == "llm:file:local.gguf"
    assert processors.resolve_processor("tagger", cfg).role_config is None
    assert processors.resolve_processor("tagger:role:active", cfg).role_config["id"] == "active"


@pytest.mark.parametrize(("interruption", "status", "code"), [
    ("delete", 404, "MESSAGE_NOT_FOUND"),
    ("edit", 409, "CONCURRENT_CONFLICT"),
    ("version", 409, "CONCURRENT_CONFLICT"),
    (None, 200, None),
])
def test_single_step_retry_reports_deleted_and_conflicting_messages(backend, monkeypatch, interruption, status, code):
    db = backend.db
    message = db.add_message(
        session_id="retry", kind="agent", actor={"id": "fn:extract_tags"}, locked=False,
        raw_text="blue sky", text="previous", meta={"engine": "fn:extract_tags", "status": "error"},
    )
    mid = message["id"]
    monkeypatch.setattr(database, "_now_ts", lambda: message["updated_at"])

    def run_processor(_processor, _input):
        if interruption == "delete":
            db.delete_message(mid)
        elif interruption == "edit":
            db.update_message(mid, {"text": "manual edit"})
        elif interruption == "version":
            db.update_message(mid, {"meta": {"notice": "concurrent update"}})
        return processors.ProcessOutput(text="recovered")

    monkeypatch.setattr(processors.FnProcessor, "run", run_processor)

    async def run():
        async with TestClient(TestServer(backend.app)) as client:
            reply = await response_json(await client.post(f"{API}/messages/{mid}/retry", json={}), status)
            assert reply.get("code") == code
            if interruption is None:
                assert reply["message"]["text"] == "recovered"

    asyncio.run(run())
    current = db.get_message(mid)
    if interruption == "delete":
        assert current is None
    elif interruption == "edit":
        assert current["text"] == "manual edit"
    elif interruption == "version":
        assert current["text"] == "previous" and current["meta"]["notice"] == "concurrent update"
    else:
        assert current["text"] == "recovered" and not current["meta"]["edited"]


def test_rule_set_partial_updates_preserve_omitted_and_null_fields(backend):
    async def run():
        async with TestClient(TestServer(backend.app)) as client:
            url = f"{API}/rules"
            defaults = (await response_json(await client.post(url, json={"name": "Defaults"})))["item"]
            assert defaults["deduplicate"] and defaults["normalize_commas"]
            assert (defaults["description"], defaults["rules"], defaults["expose_as_role"]) == ("", [], False)
            fields = {
                "name": "Original", "description": "keep me", "deduplicate": False, "normalize_commas": False,
                "rules": [{"type": "replace", "pattern": "x", "replacement": "y"}], "expose_as_role": True,
            }
            rule = (await response_json(await client.post(url, json=fields)))["item"]
            item_id = rule["id"]
            partial = (await response_json(await client.post(url, json={
                "id": item_id, "name": "Renamed", "description": None, "deduplicate": None,
                "normalize_commas": None, "rules": None, "expose_as_role": None,
            })))["item"]
            assert {key: partial[key] for key in fields} == {**fields, "name": "Renamed"}

            updated = backend.db.upsert_rule_set(rule_set_id=item_id, description="", rules=[], expose_as_role=False)
            assert {key: updated[key] for key in fields} == {
                **fields, "name": "Renamed", "description": "", "rules": [], "expose_as_role": False,
            }

    asyncio.run(run())


def test_snapshot_limit_counts_only_visible_sessions_for_external_callers(backend):
    db = backend.db
    public = db.create_session("Public", alias="visible")
    private = db.create_session("Private")
    visible_snapshot = db.add_run_snapshot(session_id=public["id"], snapshot={"prompt": "public"})
    for _ in range(3):
        newest = db.add_run_snapshot(session_id=private["id"], snapshot={"prompt": "private"})
    db.update_session(private["id"], {"replay_config": {"privacy_mode": "final_only"}})
    assert db.list_run_snapshots(private["id"], exclude_final_only=True) == []
    assert db.list_run_snapshots(public["id"], exclude_final_only=True) == [visible_snapshot]
    headers = role_headers(backend.cfg, "reader")

    async def run():
        async with TestClient(TestServer(backend.app)) as client:
            url = f"{API}/run_snapshots"
            host = await response_json(await client.get(url, params={"limit": "1"}))
            assert [item["id"] for item in host["items"]] == [newest["id"]]
            external = await response_json(await client.get(url, params={"limit": "1"}, headers=headers))
            assert [item["id"] for item in external["items"]] == [visible_snapshot["id"]]
            pinned = await response_json(await client.get(url, params={"session_id": " visible "}, headers=headers))
            assert [item["id"] for item in pinned["items"]] == [visible_snapshot["id"]]

    asyncio.run(run())


def test_config_failed_write_leaves_memory_and_disk_unchanged(tmp_path, monkeypatch):
    from xcn_every_prompt import resource_files

    cfg = config.ConfigManager(data_dir=tmp_path / "data")
    cfg.update({"external_access": {"allow_remote": True}})
    cfg.create_mcp_role(role_id="writer", name="Writer")
    cfg.upsert_skill(skill_id="joint-review", instruction="Original skill")
    before = cfg.get()
    disk_before = cfg.config_path.read_bytes()
    skill_file = cfg.skills_dir / "joint-review.md"
    skill_before = skill_file.read_bytes()
    temp_paths = []

    def fail_replace(source, dest):
        path = Path(source)
        dest_p = Path(dest)
        assert dest_p == cfg.config_path or dest_p.parent == cfg.skills_dir
        assert path.suffix == ".tmp"
        assert cfg.get() == before
        temp_paths.append(path)
        raise OSError("replace failed")

    with monkeypatch.context() as fault:
        fault.setattr(config.os, "replace", fail_replace)
        fault.setattr(resource_files.os, "replace", fail_replace)
        for operation in (
            lambda: cfg.update({"external_access": {"allow_map": False}}),
            lambda: cfg.ensure_bearer_token(force_regenerate=True),
            lambda: cfg.create_mcp_role(role_id="new", name="New"),
            lambda: cfg.update_mcp_role("writer", {"allow_run": True}),
            lambda: cfg.rotate_mcp_role_secret("writer"),
            lambda: cfg.delete_mcp_role("writer"),
            lambda: cfg.upsert_skill(skill_id="joint-review", instruction="New skill"),
            lambda: cfg.reset_skill("custom"),
        ):
            with pytest.raises(OSError, match="replace failed"):
                operation()
            assert cfg.get() == before and cfg.config_path.read_bytes() == disk_before
            assert skill_file.read_bytes() == skill_before
            assert list(cfg.data_dir.glob("config.*.tmp")) == []
            assert list(cfg.skills_dir.glob("*.tmp")) == []
    assert len(set(temp_paths)) == len(temp_paths) == 8
    with pytest.raises(TypeError):
        cfg.update({"invalid": object()})
    assert cfg.get() == before and cfg.config_path.read_bytes() == disk_before
    assert list(cfg.data_dir.glob("config.*.tmp")) == []
    updated = cfg.update({"external_access": {"allow_map": False}})
    persisted = json.loads(cfg.config_path.read_text(encoding="utf-8"))
    assert updated == cfg.get()
    assert persisted["external_access"]["allow_map"] is False
    # Skills live in resources/skills/*.md rather than duplicated inside runtime/config.json
    assert "task_prompts" not in persisted.get("llm", {})


def test_custom_tags_recompute_and_restore_base_rows_immediately(tmp_path, monkeypatch):
    cfg = config.ConfigManager(data_dir=tmp_path / "data")
    main = tmp_path / "main.csv"
    translations = tmp_path / "zh.csv"
    main.write_text("base_tag,4,80,base alias\n", encoding="utf-8")
    translations.write_text("base_tag,基础词\n", encoding="utf-8")
    monkeypatch.setattr(cfg, "get_tag_csv_sources", lambda: {"main": [main], "translations": [translations]})
    tags = tag_dict.TagDictionary(cfg, tmp_path / "tag_index.db")

    tags.upsert_custom_tag(name="base_tag", category=1, post_count=200, aliases="custom alias", zh="自定义")
    initial, = tags.search("base_tag")
    assert (initial["category"], initial["post_count"], initial["aliases"], initial["zh"]) == (
        1, 200, "custom alias", "自定义",
    )
    tags.upsert_custom_tag(name="base_tag", category=1, post_count=20, aliases="", zh="")
    lowered, = tags.search("base_tag")
    assert (lowered["category"], lowered["post_count"], lowered["aliases"], lowered["zh"]) == (
        1, 80, "base alias", "基础词",
    )
    tags.upsert_custom_tag(name="custom_only", post_count=100, aliases="custom", zh="只自定义")
    tags.upsert_custom_tag(name="custom_only", post_count=0)
    custom, = tags.search("custom_only")
    assert (custom["post_count"], custom["aliases"], custom["zh"]) == (0, "", "")
    assert tags.delete_custom_tag("custom_only") and tags.search("custom_only") == []

    main.write_text("base_tag,3,150,updated alias\n", encoding="utf-8")
    translations.write_text("base_tag,更新基础词\n", encoding="utf-8")
    tags.rebuild()
    assert tags.delete_custom_tag("base_tag")
    restored, = tags.search("base_tag")
    assert (restored["category"], restored["post_count"], restored["aliases"], restored["zh"]) == (
        3, 150, "updated alias", "更新基础词",
    )


def test_legacy_tag_index_rebuilds_base_rows_before_first_delete(tmp_path, monkeypatch):
    cfg = config.ConfigManager(data_dir=tmp_path / "data")
    main = tmp_path / "main.csv"
    main.write_text("base_tag,4,80,base alias\n", encoding="utf-8")
    monkeypatch.setattr(cfg, "get_tag_csv_sources", lambda: {"main": [main], "translations": []})
    path = tmp_path / "tag_index.db"
    tags = tag_dict.TagDictionary(cfg, path)
    tags.upsert_custom_tag(name="base_tag", category=1, post_count=200, aliases="custom")
    with tags._connect() as conn:
        conn.execute("DROP TABLE overridden_base_tags")

    reopened = tag_dict.TagDictionary(cfg, path)
    assert reopened.delete_custom_tag("base_tag")
    base, = reopened.search("base_tag")
    assert (base["category"], base["post_count"], base["aliases"]) == (4, 80, "base alias")


def test_tag_csv_accepts_bom_gb18030_and_replacement_and_logs_csv_errors(tmp_path, caplog):
    cfg = config.ConfigManager(data_dir=tmp_path / "data")
    tags = tag_dict.TagDictionary(cfg, tmp_path / "tag_index.db")
    utf = tmp_path / "utf.csv"
    utf.write_text("bom_tag,0,30,utf alias\n", encoding="utf-8-sig")
    gb = tmp_path / "tags_gb.csv"
    gb.write_text("gb_tag,4,40,别名\n", encoding="gb18030")
    translation = tmp_path / "tags_zh.csv"
    translation.write_text("gb_tag,中文标签\n", encoding="gb18030")
    undecodable = tmp_path / "undecodable.csv"
    undecodable.write_bytes(b"replacement_tag,0,20,bad\xff\n")
    broken = tmp_path / "broken.csv"
    broken.write_text('good_before_error,0,10,\n"unclosed', encoding="utf-8")
    broken_translation = tmp_path / "broken_zh.csv"
    broken_translation.write_text('"unclosed', encoding="utf-8")

    tags.rebuild(sources={"main": [broken, utf, gb, undecodable], "translations": [broken_translation, translation]})
    assert tags.search("bom_tag")[0]["aliases"] == "utf alias"
    assert tags.search("gb_tag")[0]["aliases"] == "别名"
    assert tags.search("中文标签")[0]["name"] == "gb_tag"
    assert tags.search("replacement_tag")[0]["aliases"] == "bad\ufffd"
    assert tags.search("good_before_error")[0]["name"] == "good_before_error"
    assert "tags_gb.csv" in caplog.text and "GB18030" in caplog.text
    assert "undecodable.csv" in caplog.text and "replacement characters" in caplog.text
    for path in (broken, broken_translation):
        assert f"Skipping remaining rows in tag CSV {path.name}" in caplog.text
