"""Tests for draft-vs-formal history archive boundary, two-tier (S, F, O) / O snapshots,
conflict-safe snapshot restore, and .xcn-session.zip handoff packaging across machines.
"""

from __future__ import annotations

import asyncio
import io
import json
import sys
import types
import zipfile
from pathlib import Path

import pytest
from aiohttp import FormData, web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from xcn_every_prompt.config import ConfigManager
from xcn_every_prompt.database import PromptDatabase
from xcn_every_prompt.handoff import (
    HANDOFF_FORMAT,
    build_session_snapshot,
    export_session_handoff_zip,
    import_session_handoff_zip,
    restore_session_snapshot,
)
from xcn_every_prompt.lifecycle import ModelLifecycleManager
from xcn_every_prompt.nodes import XCN_EveryPrompt
from xcn_every_prompt.pipeline import AttachmentStore, PromptPipeline
from xcn_every_prompt.wildcards import WildcardEngine


class _FakeWD14:
    def __init__(self, lc: ModelLifecycleManager):
        self.lc = lc
        self.lc.register_unloader("wd14", lambda: None)

    def tag_images(self, images, overrides=None):
        return {"model": "fake-wd14", "tags_text": "1girl, march 7th, twintails"}


class _FakeLLM:
    def __init__(self, lc: ModelLifecycleManager):
        self.lc = lc
        self.lc.register_unloader("llm", lambda: None)

    def profile_supports_vision(self, profile):
        return True

    def generate(self, *, user_text, task, profile_id, image_paths=None, history_messages=None, custom_system_prompt="", seed=None, profile_override=None):
        return {
            "ok": True,
            "text": f"Refined::{user_text}",
            "used_vision": bool(image_paths),
            "provider": "fake",
            "model": f"fake-{profile_id}",
        }


def _make_machine(tmp_path: Path, name: str):
    root = tmp_path / name
    cfg = ConfigManager(data_dir=root / "data")
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    db = PromptDatabase(root / "data" / "every_prompt.db")
    wc = WildcardEngine(config_manager=cfg, index_dir=root / "idx")
    lc = ModelLifecycleManager()
    wd14 = _FakeWD14(lc)
    llm = _FakeLLM(lc)
    att_store = AttachmentStore(root / "att")
    pipe = PromptPipeline(
        config_manager=cfg,
        db=db,
        wildcards=wc,
        wd14=wd14,
        llm=llm,
        attachments=att_store,
    )
    return cfg, db, wc, lc, pipe


def _make_png_bytes(color=(120, 180, 240)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (24, 24), color).save(buf, format="PNG")
    return buf.getvalue()


def _mount_http_app(cfg, db, wc, lc, pipe):
    import xcn_every_prompt.config as cfg_mod
    import xcn_every_prompt.database as db_mod
    import xcn_every_prompt.lifecycle as lc_mod
    import xcn_every_prompt.pipeline as pipe_mod
    import xcn_every_prompt.routes as routes_mod
    import xcn_every_prompt.wildcards as wc_mod

    saved = (
        cfg_mod._default_config_manager,
        db_mod._default_db,
        wc_mod._default_wildcards,
        lc_mod._default_lifecycle,
        pipe_mod._default_pipeline,
        routes_mod._ROUTES_REGISTERED,
        sys.modules.get("server"),
    )

    app = web.Application()
    table = web.RouteTableDef()
    fake_server = types.ModuleType("server")

    class _Shim:
        instance = types.SimpleNamespace(routes=table)

    fake_server.PromptServer = _Shim
    sys.modules["server"] = fake_server

    cfg_mod._default_config_manager = cfg
    db_mod._default_db = db
    wc_mod._default_wildcards = wc
    lc_mod._default_lifecycle = lc
    pipe_mod._default_pipeline = pipe
    routes_mod._ROUTES_REGISTERED = False
    assert routes_mod.register_routes() is True
    app.add_routes(table)

    def cleanup():
        (
            cfg_mod._default_config_manager,
            db_mod._default_db,
            wc_mod._default_wildcards,
            lc_mod._default_lifecycle,
            pipe_mod._default_pipeline,
            routes_mod._ROUTES_REGISTERED,
            orig_server,
        ) = saved
        if orig_server is None:
            sys.modules.pop("server", None)
        else:
            sys.modules["server"] = orig_server

    return app, cleanup


def test_draft_chat_does_not_pollute_history_until_comfy_queue_run(tmp_path):
    cfg, db, wc, lc, pipe = _make_machine(tmp_path, "draft_vs_formal")
    app, cleanup = _mount_http_app(cfg, db, wc, lc, pipe)
    node = XCN_EveryPrompt(pipeline=pipe)
    sid = "sess_draft_test"

    try:
        async def _run():
            async with TestClient(TestServer(app)) as client:
                # 1) Interactive chat sends default auto_archive=False -> MUST NOT pollute history
                r1 = await client.post(
                    f"/xcn_every_prompt/sessions/{sid}/turns",
                    json={"engine": "template", "text": "1girl, {{ pick('sunset', 'moon') }}", "seed": 42},
                )
                assert r1.status == 200
                r2 = await client.post(
                    f"/xcn_every_prompt/sessions/{sid}/turns",
                    json={"engine": "llm:default", "text": "add cinematic glow", "seed": 42},
                )
                assert r2.status == 200
                assert db.list_history() == []

        asyncio.run(_run())
    finally:
        cleanup()

    # 2) Clicking ComfyUI Run (queue execution) formally archives finalized O to history
    out = node.execute(
        prompt="",
        engine="template",
        llm_task="auto",
        queue_mode="frozen",
        seed=42,
        auto_archive=True,
        composer_state=json.dumps({"session_id": sid, "snapshot_mode": "session"}),
    )
    assert out["result"][0] == "Refined::add cinematic glow"
    hist = db.list_history()
    assert len(hist) == 1
    assert hist[0]["final_prompt"] == "Refined::add cinematic glow"


def test_tier1_pure_final_only_snapshot_executes_without_local_session(tmp_path):
    _, db, _, _, pipe = _make_machine(tmp_path, "pure_final_machine")
    node = XCN_EveryPrompt(pipeline=pipe)

    # Pure Tier-1 composer_state carries ONLY final_snapshot O (no session_id, no turns, no draft)
    pure_state = json.dumps({
        "snapshot_mode": "final_only",
        "final_snapshot": {
            "prompt": "masterpiece, 1girl, silver hair, rooftop night",
            "negative": "lowres, worst quality",
            "raw_prompt": "1girl, silver hair, rooftop night",
            "captured_at": 1796550000.0,
        },
    })

    # Must not request any lazy inputs even if external_text / image are wired (None)
    assert node.check_lazy_status(
        prompt="",
        engine="llm:default",
        queue_mode="live",
        composer_state=pure_state,
        image=None,
        external_text=None,
    ) == []

    # Executes in 0ms returning exact O even on a completely blank machine with no SQLite sessions
    out = node.execute(
        prompt="",
        engine="llm:default",
        llm_task="auto",
        queue_mode="live",
        seed=7,
        auto_archive=True,
        composer_state=pure_state,
    )
    assert out["result"] == ("masterpiece, 1girl, silver hair, rooftop night", "", 7)
    assert out["ui"]["assembled"][0]["negative"] == "lowres, worst quality"
    assert out["ui"]["assembled"][0]["raw_prompt"] == "1girl, silver hair, rooftop night"
    assert db.list_turns("default") == []


def test_tier2_session_snapshot_cross_machine_restore_and_conflict_fork(tmp_path):
    # Machine A creates multi-turn S + structured assembly F -> O
    _, db_a, _, _, pipe_a = _make_machine(tmp_path, "machine_a")
    sid = "sess_origin_a"
    db_a.ensure_session(sid, title="三月七精修会话")
    t1 = pipe_a.execute_chat_turn(
        session_id=sid,
        engine="template",
        text="1girl, {{ pick('sunset', 'dawn') }}",
        seed=42,
        auto_archive=False,
    )["turn"]
    t2 = pipe_a.execute_chat_turn(
        session_id=sid,
        engine="llm:default",
        text="make it painterly",
        seed=42,
        auto_archive=False,
    )["turn"]
    db_a.update_session(
        sid,
        {
            "assembly_items": [
                {"id": "txt_head", "type": "text", "label": "画质前缀", "content": "masterpiece"},
                {"id": "sep_c", "type": "separator", "sep_kind": "comma"},
                {"id": f"turn_{t1['id']}", "type": "turn", "turn_id": t1["id"]},
                {"id": "sep_n", "type": "separator", "sep_kind": "newline"},
                {"id": f"turn_{t2['id']}", "type": "turn", "turn_id": t2["id"]},
            ]
        },
    )
    expected_o = pipe_a.assemble_session_output(sid)["prompt"]
    snap_sfo = build_session_snapshot(pipe_a, sid)
    assert snap_sfo["output"]["prompt"] == expected_o
    assert len(snap_sfo["turns"]) == 2
    assert [i["type"] for i in snap_sfo["assembly"]] == ["text", "separator", "turn", "separator", "turn"]

    # Machine B (fresh empty SQLite) restores (S, F, O) seamlessly
    _, db_b, _, _, pipe_b = _make_machine(tmp_path, "machine_b")
    res_b1 = restore_session_snapshot(pipe_b, snap_sfo)
    assert res_b1["action"] == "restored"
    assert res_b1["session_id"] == sid
    assert res_b1["assembled"]["prompt"] == expected_o
    assert res_b1["turns"][0]["request"]["raw_template"] == "1girl, {{ pick('sunset', 'dawn') }}"
    assert "{{" not in res_b1["turns"][0]["request"]["rendered_text"]

    # Restoring the exact same snapshot again on Machine B -> matched (NO duplicate session!)
    res_b2 = restore_session_snapshot(pipe_b, snap_sfo)
    assert res_b2["action"] == "matched"
    assert res_b2["session_id"] == sid
    assert len(db_b.list_sessions()) == 1

    # Diverge Machine B's local session, then import the older snapshot -> forks independent copy without overwriting!
    pipe_b.execute_chat_turn(session_id=sid, engine="template", text="local extra edit", auto_archive=False)
    res_b3 = restore_session_snapshot(pipe_b, snap_sfo)
    assert res_b3["action"] == "forked_copy"
    assert res_b3["session_id"] != sid
    assert "快照还原" in res_b3["session"]["title"]
    assert res_b3["assembled"]["prompt"] == expected_o
    # Local session on Machine B remains untouched with all 3 turns
    assert len(db_b.list_turns(sid)) == 3


def test_handoff_zip_export_import_with_image_attachments_across_machines(tmp_path):
    # Machine A: create session with WD14 image attachment + LLM turn + mixed separator assembly
    cfg_a, db_a, wc_a, lc_a, pipe_a = _make_machine(tmp_path, "zip_machine_a")
    sid_a = "sess_handoff_src"
    db_a.ensure_session(sid_a, title="带参考图的完整会话")
    img_bytes = _make_png_bytes((200, 90, 140))
    att = pipe_a.attachments.save_bytes(img_bytes, "ref_character.png")

    t1 = pipe_a.execute_chat_turn(
        session_id=sid_a,
        engine="tagger",
        attachments=[att],
        auto_archive=False,
    )["turn"]
    t2 = pipe_a.execute_chat_turn(
        session_id=sid_a,
        engine="llm:default",
        text="1girl, {{ pick('neon rain', 'sunset') }}",
        seed=9,
        auto_archive=False,
    )["turn"]
    db_a.update_session(
        sid_a,
        {
            "assembly_items": [
                {"id": f"turn_{t1['id']}", "type": "turn", "turn_id": t1["id"]},
                {"id": "sep_c", "type": "separator", "sep_kind": "comma"},
                {"id": f"turn_{t2['id']}", "type": "turn", "turn_id": t2["id"]},
            ]
        },
    )
    expected_o = pipe_a.assemble_session_output(sid_a)["prompt"]

    # Export via HTTP on Machine A
    app_a, cleanup_a = _mount_http_app(cfg_a, db_a, wc_a, lc_a, pipe_a)
    exported_zip = b""
    try:
        async def _export():
            nonlocal exported_zip
            async with TestClient(TestServer(app_a)) as client:
                resp = await client.get(f"/xcn_every_prompt/sessions/{sid_a}/export_handoff")
                assert resp.status == 200
                assert "application/zip" in resp.headers.get("Content-Type", "")
                assert ".xcn-session.zip" in resp.headers.get("Content-Disposition", "")
                exported_zip = await resp.read()

        asyncio.run(_export())
    finally:
        cleanup_a()

    # Inspect ZIP structure directly
    with zipfile.ZipFile(io.BytesIO(exported_zip), "r") as zf:
        names = set(zf.namelist())
        assert "manifest.json" in names
        assert "session.json" in names
        att_members = [n for n in names if n.startswith("attachments/")]
        assert len(att_members) == 1
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["format"] == HANDOFF_FORMAT
        assert manifest["turn_count"] == 2
        assert manifest["attachment_count"] == 1

    # Import via HTTP on Machine B (completely fresh DB and empty attachments directory!)
    cfg_b, db_b, wc_b, lc_b, pipe_b = _make_machine(tmp_path, "zip_machine_b")
    app_b, cleanup_b = _mount_http_app(cfg_b, db_b, wc_b, lc_b, pipe_b)
    try:
        async def _import():
            async with TestClient(TestServer(app_b)) as client:
                fd = FormData()
                fd.add_field("file", exported_zip, filename="handoff.xcn-session.zip", content_type="application/zip")
                resp = await client.post("/xcn_every_prompt/sessions/import_handoff", data=fd)
                assert resp.status == 200
                data = await resp.json()
                assert data["ok"] is True
                assert data["stats"]["turns_imported"] == 2
                assert data["stats"]["attachments_imported"] == 1
                assert data["assembled"]["prompt"] == expected_o
                # Verify image attachment was restored to Machine B disk & is servable via REST
                restored_att = data["turns"][0]["request"]["attachments"][0]
                assert restored_att["name"] == "ref_character.png"
                img_resp = await client.get(restored_att["url"])
                assert img_resp.status == 200
                assert await img_resp.read() == img_bytes

                # Verify zip-slip malicious archive is rejected with HTTP 400
                evil_buf = io.BytesIO()
                with zipfile.ZipFile(evil_buf, "w") as ezf:
                    ezf.writestr("../escape.png", b"bad")
                fd_evil = FormData()
                fd_evil.add_field("file", evil_buf.getvalue(), filename="evil.zip", content_type="application/zip")
                bad_resp = await client.post("/xcn_every_prompt/sessions/import_handoff", data=fd_evil)
                assert bad_resp.status == 400

        asyncio.run(_import())
    finally:
        cleanup_b()


def test_final_only_scrubs_png_prompt_metadata_and_preserves_empty_raw(tmp_path):
    """P1-B1 & P2-E2: execute() scrubs PNG prompt metadata in-place in final_only mode and preserves raw_prompt=''."""
    _, db, _, _, pipe = _make_machine(tmp_path, "scrub_png")
    sid = "sess_secret_001"
    db.ensure_session(sid, title="私密草稿会话")
    pipe.execute_chat_turn(
        session_id=sid,
        engine="template",
        text="1girl, secret formula, masterpiece",
        auto_archive=False,
    )

    node = XCN_EveryPrompt(pipeline=pipe)
    live_state_json = json.dumps(
        {
            "session_id": sid,
            "snapshot_mode": "final_only",
            "attachments": [{"filename": "secret.png", "name": "secret.png"}],
        },
        ensure_ascii=False,
    )
    prompt_graph = {
        "7": {
            "class_type": "XCN_EveryPrompt",
            "inputs": {
                "prompt": "my unpublished secret draft",
                "composer_state": live_state_json,
            },
        }
    }
    extra_pnginfo = {
        "workflow": {
            "nodes": [
                {
                    "id": 7,
                    "widgets_values": [
                        "my unpublished secret draft",
                        "direct",
                        "auto",
                        "frozen",
                        0,
                        "fixed",
                        True,
                        live_state_json,
                    ],
                }
            ]
        }
    }

    res = node.execute(
        prompt="my unpublished secret draft",
        engine="direct",
        llm_task="auto",
        queue_mode="frozen",
        seed=0,
        auto_archive=True,
        composer_state=live_state_json,
        _xcn_prompt_graph=prompt_graph,
        _xcn_extra_pnginfo=extra_pnginfo,
        _xcn_unique_id="7",
    )
    assert res["result"][0] == "1girl, secret formula, masterpiece"

    # PNG `prompt` metadata MUST be completely scrubbed (zero draft, zero session_id, zero attachments)
    scrubbed_inputs = prompt_graph["7"]["inputs"]
    assert scrubbed_inputs["prompt"] == ""
    scrubbed_state = json.loads(scrubbed_inputs["composer_state"])
    assert scrubbed_state["snapshot_mode"] == "final_only"
    assert "session_id" not in scrubbed_state
    assert "attachments" not in scrubbed_state
    assert scrubbed_state["final_snapshot"]["prompt"] == "1girl, secret formula, masterpiece"

    # Empty raw_prompt="" (e.g., prefix-only output) MUST be preserved verbatim
    prefix_only_state = json.dumps(
        {
            "snapshot_mode": "final_only",
            "final_snapshot": {
                "prompt": "masterpiece, best quality",
                "negative": "lowres",
                "raw_prompt": "",
            },
        },
        ensure_ascii=False,
    )
    res2 = node.execute(
        prompt="",
        engine="direct",
        llm_task="auto",
        queue_mode="frozen",
        seed=0,
        auto_archive=False,
        composer_state=prefix_only_state,
    )
    assert res2["result"] == ("masterpiece, best quality", "", 0)
    assert res2["ui"]["assembled"][0]["raw_prompt"] == ""


def test_long_session_35_turns_preserves_turn1_pin_and_matches_without_fork(tmp_path):
    """P2-C4: >30 turns keeps Turn #1 pinned in F and matches cleanly on same machine without spurious fork."""
    _, db, _, _, pipe = _make_machine(tmp_path, "long_sess")
    sid = "sess_long_35"
    db.ensure_session(sid, title="超长对话会话")
    turns = []
    for idx in range(1, 36):
        t = pipe.execute_chat_turn(
            session_id=sid,
            engine="template",
            text=f"turn_token_{idx}",
            auto_archive=False,
        )["turn"]
        turns.append(t)

    # Pin Turn #1 + Turn #35
    db.update_session(
        sid,
        {
            "assembly_items": [
                {"id": f"turn_{turns[0]['id']}", "type": "turn", "turn_id": turns[0]["id"]},
                {"id": "sep_c", "type": "separator", "sep_kind": "comma"},
                {"id": f"turn_{turns[-1]['id']}", "type": "turn", "turn_id": turns[-1]["id"]},
            ]
        },
    )

    snap = build_session_snapshot(pipe, sid)
    assert len(snap["turns"]) == 35
    assert snap["truncated"] is False
    assert snap["output"]["prompt"] == "turn_token_1, turn_token_35"

    # Same machine restore MUST return "matched" (no spurious forked_copy!)
    same_res = restore_session_snapshot(pipe, snap)
    assert same_res["action"] == "matched"
    assert same_res["session_id"] == sid
    assert same_res["snapshot"]["snapshot_hash"] == snap["snapshot_hash"]


def test_handoff_zip_missing_attachment_url_empty_and_duplicate_member_rejected(tmp_path):
    """P2-D2 & P2-D4: Missing attachments never synthesize local URLs; duplicate members fail cleanly without orphans."""
    _, db_a, _, _, pipe_a = _make_machine(tmp_path, "miss_a")
    sid = "sess_att_edge"
    db_a.ensure_session(sid, title="缺件测试")
    img_bytes = _make_png_bytes((40, 180, 220))
    att = pipe_a.attachments.save_bytes(img_bytes, "ok.png")
    pipe_a.execute_chat_turn(session_id=sid, engine="tagger", attachments=[att], auto_archive=False)
    snap = build_session_snapshot(pipe_a, sid)

    # Restore text-only snapshot on Machine B (no attachment binary provided)
    _, _, _, _, pipe_b = _make_machine(tmp_path, "miss_b")
    res_b = restore_session_snapshot(pipe_b, snap)
    restored_att = res_b["turns"][0]["request"]["attachments"][0]
    assert restored_att["missing"] is True
    assert restored_att["url"] == ""
    assert res_b["missing_attachments"] == 1

    # Duplicate ZIP member and duplicate attachment basename must be rejected AND leave zero orphaned files
    dup_buf = io.BytesIO()
    with zipfile.ZipFile(dup_buf, "w") as zf:
        zf.writestr("manifest.json", json.dumps({"format": HANDOFF_FORMAT, "schema_version": 1}))
        zf.writestr("session.json", json.dumps(snap))
        zf.writestr("attachments/sub1/a.png", img_bytes)
        zf.writestr("attachments/sub2/a.png", img_bytes)

    before_files = set(pipe_b.attachments.base_dir.iterdir())
    with pytest.raises(ValueError, match="重复"):
        import_session_handoff_zip(pipe_b, dup_buf.getvalue())
    after_files = set(pipe_b.attachments.base_dir.iterdir())
    assert after_files == before_files
