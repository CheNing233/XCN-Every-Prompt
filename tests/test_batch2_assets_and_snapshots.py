"""HTTP integration tests for Batch 2 prompt assets and replay snapshots."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from xcn_every_prompt import config, database, routes, tag_dict, wildcards

API = "/xcn_every_prompt"
WILDCARDS = f"{API}/wildcards"
CUSTOM_TAGS = f"{API}/tags/custom"
SNAPSHOTS = f"{API}/run_snapshots"
REMOTE = {"X-Test-Peer-IP": "203.0.113.5"}


@pytest.fixture
def shim_app(tmp_path, monkeypatch):
    cfg = config.ConfigManager(data_dir=tmp_path / "data", comfy_root=tmp_path)
    external_wildcards = tmp_path / "external" / "wildcards"
    external_tags = tmp_path / "external" / "tags"
    external_wildcards.mkdir(parents=True)
    external_tags.mkdir(parents=True)
    cfg.update({"paths": {
        "auto_discover_comfy_assets": False,
        "extra_wildcard_dirs": [str(external_wildcards)],
        "extra_tag_csv_dirs": [str(external_tags)],
    }})
    monkeypatch.setattr(config, "WILDCARDS_DIR", cfg.data_dir / "wildcards")
    monkeypatch.setattr(config, "TAGS_DIR", cfg.data_dir / "tags")
    monkeypatch.setattr(config, "_default_config_manager", cfg)
    monkeypatch.setattr(database, "_default_db", database.PromptDatabase(cfg.data_dir / "every_prompt.db"))
    monkeypatch.setattr(
        wildcards, "_default_wildcards",
        wildcards.WildcardEngine(config_manager=cfg, index_dir=tmp_path / "wildcard_idx"),
    )
    monkeypatch.setattr(
        tag_dict, "_default_tag_dict",
        tag_dict.TagDictionary(config_manager=cfg, index_db_path=tmp_path / "tag_index.db"),
    )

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


async def _create_role(client, role_id, **settings):
    data = await _json(await client.post(f"{API}/mcp_roles", json={
        "id": role_id, "name": role_id.title(), "allow_remote": True, **settings,
    }))
    return _bearer(data["item"]["token"])


def test_local_wildcard_crud_refreshes_index_and_rolls(shim_app, tmp_path):
    async def run():
        async with TestClient(TestServer(shim_app)) as client:
            name = "scene/palette"
            content_url = f"{WILDCARDS}/content"
            original = "# comment\nbefore\n"
            created = await _json(await client.post(WILDCARDS, json={
                "name": name, "content": original, "overwrite": False,
            }))
            item = created["item"]
            assert created["ok"] and item["editable"] and item["writable"]
            assert item["name"] == name and item["line_count"] == 1
            path = tmp_path / "data" / "wildcards" / f"{name}.txt"
            assert Path(item["path"]) == path
            content = await _json(await client.get(content_url, params={"name": name, "preview_lines": 1}))
            assert content["ok"] and content["content"] == original
            assert content["preview"] == "# comment" and content["truncated"] is False
            roll = {"template": item["token"], "seed": 1}
            assert await _json(await client.post(f"{WILDCARDS}/roll", json=roll)) == {
                "ok": True, "result": "before",
            }

            index, = (tmp_path / "wildcard_idx").glob("*.lineidx")
            original_index = index.read_bytes()
            legacy_index = index.with_suffix(".widx")
            legacy_index.write_bytes(original_index)
            replacement = "after\nsecond\n# comment\n"
            assert (await _json(await client.post(WILDCARDS, json={
                "name": name, "content": replacement, "overwrite": False,
            }), status=409))["ok"] is False
            updated = await _json(await client.post(WILDCARDS, json={"name": name, "content": replacement}))
            assert updated["item"]["line_count"] == 2
            assert index.read_bytes() != original_index
            assert not legacy_index.exists()
            assert (await _json(await client.get(content_url, params={"name": name})))["content"] == replacement
            assert (await _json(await client.post(f"{WILDCARDS}/roll", json=roll)))["result"] == "after"

            assert (await _json(await client.post(WILDCARDS, json={
                "name": "../evil", "content": "invalid",
            }), status=400))["ok"] is False
            assert not (tmp_path / "data" / "evil.txt").exists()
            assert await _json(await client.delete(WILDCARDS, params={"name": name})) == {
                "ok": True, "deleted": True,
            }
            assert not path.exists() and not index.exists()
            assert (await _json(await client.get(content_url, params={"name": name}), status=404))["ok"] is False
            assert (await _json(await client.get(content_url), status=400))["ok"] is False

    asyncio.run(run())


def test_read_only_wildcard_can_be_cloned_and_managed_locally(shim_app, tmp_path):
    source = tmp_path / "external" / "wildcards" / "outdoor.txt"
    original = "forest\nfield\n"
    source.write_text(original, encoding="utf-8")

    async def run():
        async with TestClient(TestServer(shim_app)) as client:
            clone_url = f"{WILDCARDS}/clone"
            content_url = f"{WILDCARDS}/content"
            content = await _json(await client.get(content_url, params={"name": "outdoor"}))
            assert content["content"] == original
            assert content["writable"] is False and content["editable"] is False
            assert (await _json(await client.delete(WILDCARDS, params={"name": "outdoor"}), status=403))["ok"] is False
            assert (await _json(await client.post(clone_url, json={"source_name": "missing"}), status=404))["ok"] is False

            cloned = await _json(await client.post(clone_url, json={"source_name": "outdoor"}))
            item = cloned["item"]
            name = item["name"]
            writable_dir = tmp_path / "data" / "wildcards"
            assert cloned["ok"] and name == "outdoor_local" and item["editable"] and item["writable"]
            assert Path(item["path"]) == writable_dir / f"{name}.txt"
            assert (await _json(await client.get(content_url, params={"name": name})))["content"] == original
            assert (await _json(await client.post(clone_url, json={
                "source_name": "outdoor", "new_name": name,
            }), status=409))["ok"] is False

            listing = await _json(await client.get(WILDCARDS))
            assert Path(listing["writable_dir"]) == writable_dir
            assert {entry["name"] for entry in listing["items"]} == {"outdoor", name}
            for flag in ("1", "true"):
                writable = await _json(await client.get(WILDCARDS, params={"writable_only": flag}))
                assert [entry["name"] for entry in writable["items"]] == [name]

            replacement = "coast\n"
            await _json(await client.post(WILDCARDS, json={"name": name, "content": replacement}))
            assert (await _json(await client.get(content_url, params={"name": name})))["content"] == replacement
            assert await _json(await client.delete(WILDCARDS, json={"name": name})) == {"ok": True, "deleted": True}
            assert not Path(item["path"]).exists()
            assert source.read_text(encoding="utf-8") == original

    asyncio.run(run())


def test_large_wildcard_returns_bounded_preview_and_cannot_be_cloned(shim_app):
    writable_dir = wildcards.get_wildcard_engine().get_writable_dir()
    writable_dir.mkdir(exist_ok=True)
    lines = [f"choice {i}" for i in range(210)]
    tail = "x" * wildcards.MAX_EDITABLE_WILDCARD_BYTES
    (writable_dir / "large.txt").write_text("\n".join([*lines, tail]) + "\n", encoding="utf-8")

    async def run():
        async with TestClient(TestServer(shim_app)) as client:
            for query, count in (
                ({}, 40),
                ({"preview_lines": 3}, 3),
                ({"preview_lines": 0}, 1),
                ({"preview_lines": 999}, 200),
            ):
                data = await _json(await client.get(f"{WILDCARDS}/content", params={"name": "large", **query}))
                assert data["ok"] and data["writable"] and data["truncated"]
                assert data["editable"] is False and data["content"] == ""
                assert data["line_count"] == len(lines) + 1
                assert data["preview"].splitlines() == lines[:count]

            denied = await _json(await client.post(f"{WILDCARDS}/clone", json={
                "source_name": "large", "new_name": "large_copy",
            }), status=400)
            assert denied["ok"] is False and not (writable_dir / "large_copy.txt").exists()

    asyncio.run(run())


def test_custom_tags_are_searchable_and_override_csv_after_rebuild(shim_app, tmp_path):
    csv_file = tmp_path / "external" / "tags" / "danbooru.csv"
    original_csv = "sunlit_cliff,0,30,daylit_rock\n"
    csv_file.write_text(original_csv, encoding="utf-8")

    async def run():
        async with TestClient(TestServer(shim_app)) as client:
            search_url = f"{API}/tags/search"
            rebuild_url = f"{API}/tags/rebuild"
            external = (await _json(await client.get(search_url, params={"q": "sunlit_cliff"})))["items"]
            assert len(external) == 1 and external[0]["aliases"] == "daylit_rock"

            created = await _json(await client.post(CUSTOM_TAGS, json={"name": "Quiet Valley"}))
            custom = created["item"]
            assert created["ok"] and custom["custom"] and custom["name"] == "quiet_valley"
            assert (custom["category"], custom["post_count"]) == (0, 1000)
            found = await _json(await client.get(search_url, params={"q": "quiet valley"}))
            assert [item["name"] for item in found["items"]] == ["quiet_valley"]

            overlay = {
                "name": "sunlit_cliff", "category": 1, "zh": "日照悬崖",
                "aliases": "sunny ridge", "post_count": 2000,
            }
            upserted = (await _json(await client.post(CUSTOM_TAGS, json=overlay)))["item"]
            listed = await _json(await client.get(CUSTOM_TAGS, params={"q": "日照悬崖", "limit": 1}))
            assert listed == {"ok": True, "items": [upserted]}
            assert (await _json(await client.post(CUSTOM_TAGS, json={"name": " "}), status=400))["ok"] is False

            rebuilt = await _json(await client.post(rebuild_url))
            assert rebuilt["ok"] and rebuilt["custom_tags_count"] == 2
            for entry in (custom, upserted):
                found = await _json(await client.get(search_url, params={"q": entry["name"]}))
                expected_tag = {key: value for key, value in entry.items() if key not in ("custom", "updated_at")}
                assert found["items"] == [expected_tag]
            assert all(upserted[key] == value for key, value in overlay.items())

            assert await _json(await client.delete(CUSTOM_TAGS, params={"name": custom["name"]})) == {
                "ok": True, "deleted": True,
            }
            assert (await _json(await client.get(search_url, params={"q": "quiet valley"})))["items"] == []
            assert await _json(await client.delete(CUSTOM_TAGS, json={"name": overlay["name"]})) == {
                "ok": True, "deleted": True,
            }
            assert await _json(await client.get(CUSTOM_TAGS)) == {"ok": True, "items": []}
            await _json(await client.post(rebuild_url))
            assert (await _json(await client.get(search_url, params={"q": "sunlit_cliff"})))["items"] == external
            assert csv_file.read_text(encoding="utf-8") == original_csv

    asyncio.run(run())


def test_run_snapshots_are_sorted_filterable_and_private(shim_app, monkeypatch):
    db = database.get_database()
    public = db.create_session(title="Public Shots", alias="Public")
    private = db.create_session(title="Private Shots", alias="Private")

    def add_snapshot(session, created_at, text):
        monkeypatch.setattr(database, "_now_ts", lambda: created_at)
        item = db.add_run_snapshot(session_id=session["id"], snapshot={"messages": [{"text": text}]})
        return {**item, "session_title": session["title"]}

    oldest = add_snapshot(public, 100.0, "First draft")
    newest = add_snapshot(private, 300.0, "Private draft")
    middle = add_snapshot(public, 200.0, "Second draft")
    db.update_session(private["id"], {"privacy_mode": "final_only"})

    async def run():
        async with TestClient(TestServer(shim_app)) as client:
            assert await _json(await client.get(SNAPSHOTS)) == {"ok": True, "items": [newest, middle, oldest]}
            assert (await _json(await client.get(SNAPSHOTS, params={"limit": 0})))["items"] == [newest]
            for key in (public["id"], "PUBLIC"):
                found = await _json(await client.get(SNAPSHOTS, params={"session_id": key}))
                assert found["items"] == [middle, oldest]
            found = await _json(await client.get(SNAPSHOTS, params={"session_id": private["alias"]}))
            assert found["items"] == [newest]

            role = await _create_role(client, "reader")
            settings = await _json(await client.post(f"{API}/config", json={
                "regenerate_bearer_token": True, "external_access": {"allow_remote": True},
            }))
            legacy = _bearer(settings["config"]["external_access"]["bearer_token"])
            for headers in (role, REMOTE | role, REMOTE | legacy):
                assert await _json(await client.get(SNAPSHOTS, headers=headers)) == {
                    "ok": True, "items": [middle, oldest],
                }
                found = await _json(await client.get(SNAPSHOTS, params={"session_id": "PUBLIC"}, headers=headers))
                assert found["items"] == [middle, oldest]
                for key in (private["id"], "PRIVATE"):
                    denied = await _json(await client.get(
                        SNAPSHOTS, params={"session_id": key}, headers=headers,
                    ), status=403)
                    assert (denied["code"], denied["session_id"]) == ("PRIVACY_FINAL_ONLY", private["id"])

    asyncio.run(run())


def test_mcp_roles_respect_asset_and_snapshot_permissions(shim_app):
    async def run():
        async with TestClient(TestServer(shim_app)) as client:
            operator = await _create_role(client, "operator", allow_run=True)
            for headers in (operator, REMOTE | operator):
                for method, url, body in (
                    ("POST", WILDCARDS, {"name": "new", "content": "forest"}),
                    ("POST", f"{WILDCARDS}/clone", {"source_name": "external"}),
                    ("DELETE", WILDCARDS, {"name": "existing"}),
                    ("POST", CUSTOM_TAGS, {"name": "new"}),
                    ("DELETE", CUSTOM_TAGS, {"name": "existing"}),
                ):
                    denied = await _json(await client.request(method, url, json=body, headers=headers), status=403)
                    assert denied["code"] == "ADMIN_LOCAL_ONLY", (method, url, denied)

            restricted = await _create_role(client, "restricted", allow_read_post=False)
            for url in (WILDCARDS, f"{WILDCARDS}/content?name=existing", CUSTOM_TAGS, SNAPSHOTS):
                denied = await _json(await client.get(url, headers=REMOTE | restricted), status=403)
                assert (denied["code"], denied["role_id"]) == ("PERMISSION_DENIED", "restricted")

    asyncio.run(run())
