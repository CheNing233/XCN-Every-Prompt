"""Tests for the 3-tier Harness model (Workflow Project -> Static Session -> ComfyUI Full-Run Snapshot).

Verifies all invariants:
  1. Persistent XCN Projects ⊆ ComfyUI persisted workflows (isPersisted === true, disk-verified).
  2. Temporary projects & sessions live purely in process memory + tmp_sessions/ and vanish on restart.
  3. Only when a workflow is truly persisted on disk (isPersisted === true) can a temp project be promoted.
  4. Opening a persisted workflow NEVER auto-resurrects deleted sessions or forks `(快照还原)`.
  5. Snapshot lifecycle strictly tracks a full ComfyUI run (`prompt_id`):
       start -> read-only replay (static session untouched) -> XCN_Echo attach -> end -> freeze + Option A retention.
  6. ComfyUI node Cache Hit (XCN_EveryPrompt skipped) still attaches Echo to the active run snapshot.
  7. Legacy orphan sessions stay in an unowned staging area until moved into a persistent project or deleted.
"""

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
from xcn_every_prompt.database import (
    PromptDatabase,
    is_temp_project_id,
    is_temp_session_id,
)
from xcn_every_prompt.handoff import build_session_snapshot
from xcn_every_prompt.nodes import XCN_Echo, XCN_EveryPrompt
from xcn_every_prompt.pipeline import AttachmentStore, PromptPipeline
from xcn_every_prompt.run_lifecycle import ComfyRunLifecycleManager
from xcn_every_prompt.wildcards import WildcardEngine


class _FakePromptQueue:
    def __init__(self) -> None:
        self.currently_running = {}

    def get_current_queue_volatile(self):
        return (list(self.currently_running.values()), [])


class _FakePromptServer:
    instance = None

    def __init__(self) -> None:
        self.routes = web.RouteTableDef()
        self.sent_events = []
        self.last_prompt_id = ""
        self.prompt_queue = _FakePromptQueue()

    def send_sync(self, event, data, sid=None):
        self.sent_events.append((event, data, sid))


def _make_isolated_env(tmp_path: Path):
    cfg_dir = tmp_path / "xcn_data"
    cfg_mgr = ConfigManager(data_dir=cfg_dir)
    db = PromptDatabase(db_path=cfg_mgr.db_path, config_manager=cfg_mgr)
    store = AttachmentStore(cfg_mgr.attachments_dir, tmp_dir=cfg_mgr.layout.tmp_sessions_dir)
    wc = WildcardEngine(config_manager=cfg_mgr)
    pipe = PromptPipeline(config_manager=cfg_mgr, db=db, wildcards=wc, attachments=store)
    workflows_dir = tmp_path / "comfy_user" / "default" / "workflows"
    workflows_dir.mkdir(parents=True, exist_ok=True)
    return cfg_mgr, db, store, pipe, workflows_dir


def _install_fake_routes(monkeypatch, cfg_mgr, db, pipe, workflows_dir: Path):
    import xcn_every_prompt.config as cfg_mod
    import xcn_every_prompt.database as db_mod
    import xcn_every_prompt.pipeline as pipe_mod
    import xcn_every_prompt.routes as routes_mod
    import xcn_every_prompt.run_lifecycle as lc_mod

    fake_srv = _FakePromptServer()
    _FakePromptServer.instance = fake_srv
    fake_server_mod = types.ModuleType("server")
    fake_server_mod.PromptServer = _FakePromptServer
    monkeypatch.setitem(sys.modules, "server", fake_server_mod)

    fresh_lc = ComfyRunLifecycleManager()
    monkeypatch.setattr(lc_mod, "_lifecycle_manager", fresh_lc)
    monkeypatch.setattr(cfg_mod, "_default_config_manager", cfg_mgr)
    monkeypatch.setattr(db_mod, "_default_db", db)
    monkeypatch.setattr(pipe_mod, "_default_pipeline", pipe)
    monkeypatch.setattr(routes_mod, "_ROUTES_REGISTERED", False)
    monkeypatch.setattr(routes_mod, "_realtime_broadcaster", None)

    assert routes_mod.register_routes(extra_comfy_workflows_dir=workflows_dir) is True
    app = web.Application()
    app.add_routes(fake_srv.routes)
    return app, fake_srv, fresh_lc


def test_persistent_project_subset_invariant_and_crud(tmp_path: Path, monkeypatch):
    cfg_mgr, db, _store, pipe, wf_dir = _make_isolated_env(tmp_path)
    wf_a = wf_dir / "anima-t2.json"
    wf_b = wf_dir / "flux-portrait.json"
    wf_a.write_text('{"nodes": []}', encoding="utf-8")
    wf_b.write_text('{"nodes": []}', encoding="utf-8")

    # Seed one legacy orphan session (project_id == "")
    legacy = db.create_session(title="历史旧会话")
    assert legacy["project_id"] == ""

    app, _srv, _lc = _install_fake_routes(monkeypatch, cfg_mgr, db, pipe, wf_dir)

    async def _run():
        async with TestClient(TestServer(app)) as client:
            # 1) Reject creating a persistent project for a non-existent workflow
            r_bad = await client.post(
                "/xcn_every_prompt/projects",
                json={"workflow_key": "not_saved_yet.json", "name": "Fake"},
            )
            assert r_bad.status == 400
            bad_data = await r_bad.json()
            assert bad_data["code"] == "WORKFLOW_NOT_PERSISTED"

            # 2) Scan persisted ComfyUI workflows
            r_wfs = await client.get("/xcn_every_prompt/comfy/workflows")
            assert r_wfs.status == 200
            wf_keys = {w["workflow_key"] for w in (await r_wfs.json())["items"]}
            assert wf_keys == {"anima-t2.json", "flux-portrait.json"}

            # 3) Create persistent project bound to anima-t2.json
            r_create = await client.post(
                "/xcn_every_prompt/projects",
                json={"workflow_key": "workflows/anima-t2.json", "create_initial_session": True},
            )
            assert r_create.status == 200
            created = await r_create.json()
            proj = created["project"]
            assert proj["workflow_key"] == "anima-t2.json"
            assert proj["is_temporary"] is False
            assert proj["workflow_exists"] is True
            assert proj["disconnected"] is False
            assert created["session"]["project_id"] == proj["id"]

            # 4) Rename project
            r_patch = await client.patch(
                f"/xcn_every_prompt/projects/{proj['id']}",
                json={"name": "Anima 主项目", "pinned": True},
            )
            assert r_patch.status == 200
            assert (await r_patch.json())["project"]["name"] == "Anima 主项目"

            # 5) Legacy orphan session appears in orphan count, and can be moved into proj
            r_list = await client.get("/xcn_every_prompt/projects")
            assert (await r_list.json())["orphan_session_count"] == 1
            r_move = await client.post(
                f"/xcn_every_prompt/sessions/{legacy['id']}/move",
                json={"project_id": proj["id"]},
            )
            assert r_move.status == 200
            assert (await r_move.json())["session"]["project_id"] == proj["id"]
            r_list2 = await client.get("/xcn_every_prompt/projects")
            assert (await r_list2.json())["orphan_session_count"] == 0

            # 6) External deletion of workflow .json marks project as disconnected (never auto-deletes user data)
            wf_a.unlink()
            r_disc = await client.get(f"/xcn_every_prompt/projects/{proj['id']}")
            assert r_disc.status == 200
            disc_proj = (await r_disc.json())["project"]
            assert disc_proj["workflow_exists"] is False
            assert disc_proj["disconnected"] is True

            # 7) Rebind to existing flux-portrait.json restores connected status
            r_rebind = await client.patch(
                f"/xcn_every_prompt/projects/{proj['id']}",
                json={"workflow_key": "flux-portrait.json"},
            )
            assert r_rebind.status == 200
            rebound = (await r_rebind.json())["project"]
            assert rebound["workflow_key"] == "flux-portrait.json"
            assert rebound["disconnected"] is False

            # 8) Deleting XCN project cascades sessions/snapshots but NEVER deletes ComfyUI .json on disk
            r_del = await client.delete(f"/xcn_every_prompt/projects/{proj['id']}")
            assert r_del.status == 200
            assert (await r_del.json())["deleted"] is True
            assert wf_b.exists() is True
            assert db.get_session(legacy["id"]) is None

    asyncio.run(_run())


def test_temp_project_ephemeral_on_restart_and_strict_promote_on_persist(tmp_path: Path, monkeypatch):
    cfg_mgr, db, store, pipe, wf_dir = _make_isolated_env(tmp_path)
    app, _srv, _lc = _install_fake_routes(monkeypatch, cfg_mgr, db, pipe, wf_dir)

    # Prepare an embedded snapshot (simulating a dragged-in PNG workflow)
    seed_sess = db.create_session(title="原图提示词")
    db.add_message(
        session_id=seed_sess["id"],
        kind="user",
        actor={"id": "direct", "name": "用户", "origin": "user", "protocol": "LOCAL"},
        raw_text="1girl, moonlight, rooftop",
        rendered_text="1girl, moonlight, rooftop",
        text="1girl, moonlight, rooftop",
        locked=True,
        pin_immediately=True,
    )
    png_embedded_snap = build_session_snapshot(pipe, seed_sess["id"])
    db.delete_session(seed_sess["id"])

    async def _run():
        async with TestClient(TestServer(app)) as client:
            # 1) Dragged-in PNG opens temporary tab -> creates pure in-memory temp project + restored temp session
            r_res = await client.post(
                "/xcn_every_prompt/projects/resolve_canvas",
                json={
                    "is_persisted": False,
                    "is_temporary": True,
                    "workflow_name": "ComfyUI_00042",
                    "tab_key": "tab_png_42",
                    "embedded_snapshot": png_embedded_snap,
                },
            )
            assert r_res.status == 200
            data = await r_res.json()
            assert data["mode"] == "temporary"
            tmp_proj = data["project"]
            tmp_sess = data["session"]
            assert is_temp_project_id(tmp_proj["id"])
            assert is_temp_session_id(tmp_sess["id"])
            assert data["action"] == "restored_temp_from_import"

            # Upload an attachment into the temp session -> must land in tmp_sessions/, not attachments/
            tmp_att = store.save_bytes(b"\x89PNG\r\n\x1a\nfake", "ref.png", temporary=True)
            assert (store.tmp_dir / tmp_att["filename"]).exists()
            assert not (store.base_dir / tmp_att["filename"]).exists()
            db.add_message(
                session_id=tmp_sess["id"],
                kind="user",
                actor={"id": "direct", "name": "用户", "origin": "user", "protocol": "LOCAL"},
                raw_text="with ref",
                rendered_text="with ref",
                text="with ref",
                attachments=[tmp_att],
                locked=True,
            )

            # 2) Attempt to promote BEFORE workflow is persisted -> MUST FAIL
            r_premature1 = await client.post(
                f"/xcn_every_prompt/projects/{tmp_proj['id']}/promote",
                json={"is_persisted": False, "workflow_key": "saved_later.json"},
            )
            assert r_premature1.status == 400
            assert (await r_premature1.json())["code"] == "WORKFLOW_NOT_PERSISTED"

            # Even if client lies is_persisted=True, disk file does not exist -> MUST FAIL
            r_premature2 = await client.post(
                f"/xcn_every_prompt/projects/{tmp_proj['id']}/promote",
                json={"is_persisted": True, "workflow_key": "saved_later.json"},
            )
            assert r_premature2.status == 400
            assert (await r_premature2.json())["code"] == "WORKFLOW_NOT_PERSISTED"

            # 3) Simulate a second unpromoted temporary project to test restart disappearance
            r_tmp2 = await client.post(
                "/xcn_every_prompt/projects/temporary",
                json={"name": "未保存草稿", "tab_key": "tab_ephemeral", "create_initial_session": True},
            )
            assert r_tmp2.status == 200
            ephemeral_pid = (await r_tmp2.json())["project"]["id"]
            ephemeral_sid = (await r_tmp2.json())["session"]["id"]

            # 4) User truly saves workflow #1 in ComfyUI -> disk file appears -> promote succeeds atomically!
            saved_wf = wf_dir / "saved_later.json"
            saved_wf.write_text('{"nodes": []}', encoding="utf-8")
            r_prom = await client.post(
                f"/xcn_every_prompt/projects/{tmp_proj['id']}/promote",
                json={"is_persisted": True, "workflow_key": "saved_later.json"},
            )
            assert r_prom.status == 200
            prom = await r_prom.json()
            persisted_proj = prom["project"]
            assert not is_temp_project_id(persisted_proj["id"])
            assert persisted_proj["workflow_key"] == "saved_later.json"
            mapped_sid = prom["session_id_map"][tmp_sess["id"]]
            assert not is_temp_session_id(mapped_sid)
            # Temp attachment promoted to persistent attachments/
            assert (store.base_dir / tmp_att["filename"]).exists()
            assert not (store.tmp_dir / tmp_att["filename"]).exists()
            # Original temp project removed from memory
            assert db.get_project(tmp_proj["id"]) is None

            # 5) Simulate ComfyUI restart (fresh PromptDatabase + fresh AttachmentStore reset on same db_path)
            db_after_restart = PromptDatabase(db_path=cfg_mgr.db_path, config_manager=cfg_mgr)
            assert db_after_restart.get_project(ephemeral_pid) is None
            assert db_after_restart.get_session(ephemeral_sid) is None
            # Promoted project & session survive restart intact!
            assert db_after_restart.get_project(persisted_proj["id"]) is not None
            surv_msgs = db_after_restart.list_messages(mapped_sid)
            assert len(surv_msgs) == 2
            assert surv_msgs[0]["text"] == "1girl, moonlight, rooftop"

            # 6) Persisted workflow resolve_canvas NEVER resurrects deleted session or clones `(快照还原)`
            db.delete_session(mapped_sid)
            r_no_resurrect = await client.post(
                "/xcn_every_prompt/projects/resolve_canvas",
                json={
                    "is_persisted": True,
                    "is_temporary": False,
                    "workflow_key": "saved_later.json",
                    "session_id": mapped_sid,
                    "embedded_snapshot": png_embedded_snap,
                },
            )
            assert r_no_resurrect.status == 200
            nr = await r_no_resurrect.json()
            assert nr["mode"] == "persisted"
            assert nr["session"] is None
            assert nr["sessions"] == []
            assert db.get_session(mapped_sid) is None

    asyncio.run(_run())


def test_comfy_full_run_5step_snapshot_lifecycle_readonly_replay_and_retention(tmp_path: Path, monkeypatch):
    cfg_mgr, db, _store, pipe, wf_dir = _make_isolated_env(tmp_path)
    wf_file = wf_dir / "gen-pipeline.json"
    wf_file.write_text('{"nodes": []}', encoding="utf-8")

    # Add a wildcard file so unlocked message produces seed-dependent dynamic prompt
    (cfg_mgr.wildcards_dir / "pose.txt").write_text("standing\nsitting\njumping\nrunning\n", encoding="utf-8")

    proj = db.create_project(workflow_key="gen-pipeline.json", name="生图流水线")
    sess = db.create_session(title="角色测试", project_id=proj["id"])
    sid = sess["id"]

    # Add an UNLOCKED dynamic message with {{ seed }} + wildcard
    msg = db.add_message(
        session_id=sid,
        kind="user",
        actor={"id": "direct", "name": "用户", "origin": "user", "protocol": "LOCAL"},
        raw_text="1girl, __pose__, seed={{ seed }}",
        rendered_text="STATIC_ORIGINAL_RENDERED",
        text="STATIC_ORIGINAL_TEXT",
        locked=False,
        pin_immediately=True,
        meta={"engine": "direct", "replayable": True},
    )

    app, fake_srv, lc = _install_fake_routes(monkeypatch, cfg_mgr, db, pipe, wf_dir)
    _ = app  # routes registered & lifecycle hooks installed on fake_srv

    cstate_json = json.dumps({"project_id": proj["id"], "session_id": sid, "snapshot_mode": "session"})
    prompt_graph = {
        "1": {
            "class_type": "XCN_EveryPrompt",
            "inputs": {"composer_state": cstate_json, "seed": 1001},
        },
        "2": {"class_type": "XCN_Echo", "inputs": {"session_id": ["1", 1]}},
    }

    # --- Run 1: Full 5-step ComfyUI execution ---
    run1_pid = "11111111-1111-4111-8111-111111111111"
    fake_srv.last_prompt_id = run1_pid
    fake_srv.prompt_queue.currently_running[1] = (1, run1_pid, prompt_graph, {}, ["2"])

    # Step 1: ComfyUI execution_start
    fake_srv.send_sync("execution_start", {"prompt_id": run1_pid})
    snaps = db.list_run_snapshots(sid)
    assert len(snaps) == 1
    assert snaps[0]["status"] == "running"
    assert snaps[0]["prompt_id"] == run1_pid

    # Step 2: XCN_EveryPrompt executes (read-only replay -> snapshot; static session MUST NOT be overwritten!)
    node = XCN_EveryPrompt(pipeline=pipe)
    node_out = node.execute(
        prompt="",
        engine="direct",
        llm_task="auto",
        queue_mode="frozen",
        seed=1001,
        auto_archive=False,
        composer_state=cstate_json,
        _xcn_prompt_graph=prompt_graph,
        _xcn_unique_id="1",
    )
    out_prompt = node_out["result"][0]
    assert "seed=" in out_prompt
    assert out_prompt != "STATIC_ORIGINAL_TEXT"
    # Static session message remains untouched!
    assert db.get_message(msg["id"])["text"] == "STATIC_ORIGINAL_TEXT"

    # Step 3: XCN_Echo executes -> attaches media onto active run snapshot (still no static pollution!)
    echo_node = XCN_Echo(pipeline=pipe)
    img_arr = np.full((1, 8, 8, 3), 0.5, dtype=np.float32)
    echo_node.execute(
        role_name="出图",
        save_to_output=False,
        images=img_arr,
        session_id=sid,
        _xcn_prompt_graph=prompt_graph,
        _xcn_unique_id="2",
    )
    assert len(db.list_messages(sid)) == 1
    snap_mid = db.get_latest_run_snapshot(sid, prompt_id=run1_pid)
    assert snap_mid is not None
    assert snap_mid["status"] == "running"
    assert len(snap_mid["echo_media"]) == 1
    assert len(snap_mid["replayed_messages"]) == 1

    # Steps 4 & 5: execution_success freezes snapshot
    fake_srv.send_sync("execution_success", {"prompt_id": run1_pid})
    snap_done = db.get_run_snapshot(snap_mid["id"])
    assert snap_done is not None
    assert snap_done["status"] == "completed"
    assert snap_done["finished_at"] > 0

    # --- Run 2: ComfyUI Node Cache Hit (Step 2 XCN_EveryPrompt skipped, only Step 1 -> Step 3 -> Step 4) ---
    run2_pid = "22222222-2222-4222-8222-222222222222"
    fake_srv.last_prompt_id = run2_pid
    fake_srv.prompt_queue.currently_running[2] = (2, run2_pid, prompt_graph, {}, ["2"])
    fake_srv.send_sync("execution_start", {"prompt_id": run2_pid})
    echo_node.execute(
        role_name="缓存出图",
        save_to_output=False,
        images=img_arr,
        session_id=sid,
        _xcn_prompt_graph=prompt_graph,
        _xcn_unique_id="2",
    )
    fake_srv.send_sync("execution_success", {"prompt_id": run2_pid})
    snap2 = db.get_latest_run_snapshot(sid, prompt_id=run2_pid)
    assert snap2 is not None
    assert snap2["status"] == "completed"
    assert snap2["cached_from_prev"] is True
    assert len(snap2["echo_media"]) == 1

    # --- Test explicit Apply to Session + Fork from Snapshot ---
    forked = db.fork_session(sid, from_snapshot_id=snap_done["id"])
    assert forked["project_id"] == proj["id"]
    assert forked["parent_session_id"] == sid
    assert forked["parent_snapshot_id"] == snap_done["id"]
    forked_msgs = db.list_messages(forked["id"])
    assert "seed=" in forked_msgs[0]["text"]
    # Original static session STILL untouched until explicitly applied
    assert db.get_message(msg["id"])["text"] == "STATIC_ORIGINAL_TEXT"

    db.apply_run_snapshot_to_session(snap_done["id"])
    assert "seed=" in db.get_message(msg["id"])["text"]

    # --- Test Option A bounded retention (pin 2 snapshots + run 23 more -> keep 2 pinned + 20 unpinned = 22) ---
    db.set_run_snapshot_pinned(snap_done["id"], True)
    db.set_run_snapshot_pinned(snap2["id"], True)
    for idx in range(23):
        p_id = f"33333333-3333-4333-8333-{idx:012d}"
        db.begin_run_snapshot(prompt_id=p_id, session_id=sid, project_id=proj["id"], seed=idx)
        db.finalize_run_snapshots_for_prompt(p_id, status="completed", retention_limit=20)

    all_snaps = db.list_run_snapshots(sid, limit=100)
    assert len(all_snaps) == 22
    pinned_ids = {s["id"] for s in all_snaps if s["pinned"]}
    assert pinned_ids == {snap_done["id"], snap2["id"]}

    # --- Test crash recovery: dangling 'running' snapshot settled as 'interrupted' on startup ---
    crash_pid = "44444444-4444-4444-8444-444444444444"
    crashed_snap = db.begin_run_snapshot(prompt_id=crash_pid, session_id=sid, project_id=proj["id"], seed=99)
    assert crashed_snap["status"] == "running"
    db_restarted = PromptDatabase(db_path=cfg_mgr.db_path, config_manager=cfg_mgr)
    settled = db_restarted.get_run_snapshot(crashed_snap["id"])
    assert settled is not None
    assert settled["status"] == "interrupted"
    assert settled["finished_at"] > 0


def test_wysiwyg_seed_trial_cache_and_comfy_run_reuse(tmp_path: Path, monkeypatch):
    cfg_mgr, db, _store, pipe, wf_dir = _make_isolated_env(tmp_path)
    wf_file = wf_dir / "studio-trial.json"
    wf_file.write_text('{"nodes": []}', encoding="utf-8")
    (cfg_mgr.wildcards_dir / "mood.txt").write_text("calm\nhappy\ndramatic\n", encoding="utf-8")

    proj = db.create_project(workflow_key="studio-trial.json", name="试算工作流")
    sess = db.create_session(title="试算会话", project_id=proj["id"])
    sid = sess["id"]
    msg = db.add_message(
        session_id=sid,
        kind="user",
        actor={"id": "direct", "name": "用户", "origin": "user", "protocol": "LOCAL"},
        raw_text="1girl, __mood__, seed={{ seed }}",
        rendered_text="STATIC_BASE",
        text="STATIC_BASE",
        locked=False,
        pin_immediately=True,
        meta={"engine": "direct", "replayable": True},
    )

    app, _srv, lc = _install_fake_routes(monkeypatch, cfg_mgr, db, pipe, wf_dir)
    monkeypatch.setattr("xcn_every_prompt.nodes.get_database", lambda: db)
    monkeypatch.setattr("xcn_every_prompt.nodes.get_pipeline", lambda: pipe)
    monkeypatch.setattr("xcn_every_prompt.nodes.get_config_manager", lambda: cfg_mgr)

    replay_calls: list[int] = []
    orig_replay = pipe.replay_session_pipeline

    def _spy_replay(*args, **kwargs):
        replay_calls.append(int(kwargs.get("seed") or 0))
        return orig_replay(*args, **kwargs)

    monkeypatch.setattr(pipe, "replay_session_pipeline", _spy_replay)

    trial_prompt_holder: list[str] = []

    async def _run():
        async with TestClient(TestServer(app)) as client:
            # 1. Run Studio trial with displayed seed=33 (does NOT mutate static session or create run_snapshots)
            r = await client.post(f"/xcn_every_prompt/sessions/{sid}/replay", json={"seed": 33})
            assert r.status == 200
            body = await r.json()
            assert body["ok"] is True
            assert body["trial_cached"] is True
            assert body["trial_seed"] == 33
            trial_prompt = body["prompt"]
            trial_prompt_holder.append(trial_prompt)
            assert "seed=" in trial_prompt
            assert db.get_message(msg["id"])["text"] == "STATIC_BASE"
            assert replay_calls == [33]

            # 2. run_snapshots list stays pure (0 items, no preview_snapshot slot)
            r_snaps = await client.get(f"/xcn_every_prompt/sessions/{sid}/run_snapshots")
            assert r_snaps.status == 200
            snaps_data = await r_snaps.json()
            assert snaps_data["items"] == []
            assert "preview_snapshot" not in snaps_data

            # 3. /assemble with matching seed=33 returns the cached trial output (WYSIWYG)
            r_asm_hit = await client.post(f"/xcn_every_prompt/sessions/{sid}/assemble", json={"seed": 33})
            assert r_asm_hit.status == 200
            asm_hit = (await r_asm_hit.json())["assembled"]
            assert asm_hit["prompt"] == trial_prompt
            assert asm_hit.get("trial_cached") is True

            # 4. /assemble with a different seed=44 misses trial cache
            r_asm_miss = await client.post(f"/xcn_every_prompt/sessions/{sid}/assemble", json={"seed": 44})
            assert r_asm_miss.status == 200
            asm_miss = (await r_asm_miss.json())["assembled"]
            assert not asm_miss.get("trial_cached")

    asyncio.run(_run())

    # 5. ComfyUI run with exact same displayed seed=33 REUSES the trial cache (0 extra replay_session_pipeline calls!)
    node = XCN_EveryPrompt(pipeline=pipe)
    cstate = json.dumps({"session_id": sid, "project_id": proj["id"]}, ensure_ascii=False)
    prompt_graph = {"1": {"class_type": "XCN_EveryPrompt", "inputs": {"composer_state": cstate, "seed": 33}}}

    lc.on_execution_start("run-wysiwyg-33", prompt_graph=prompt_graph, pipeline=pipe)
    res_hit = node.execute(
        prompt="",
        engine="direct",
        llm_task="auto",
        queue_mode="frozen",
        seed=33,
        auto_archive=False,
        composer_state=cstate,
        _xcn_prompt_graph=prompt_graph,
        _xcn_unique_id="1",
    )
    lc.on_execution_end("run-wysiwyg-33", status="completed", pipeline=pipe)
    assert res_hit["result"][2] == 33
    assert res_hit["result"][0] == trial_prompt_holder[0]
    assert replay_calls == [33]  # ZERO duplicate replay!
    assert len(db.list_run_snapshots(sid)) == 1  # Settled into a normal formal Run Snapshot #1

    # 6. Rolling to next seed=34 (after control_after_generate) misses cache & runs fresh replay
    lc.on_execution_start("run-next-34", prompt_graph=prompt_graph, pipeline=pipe)
    res_next = node.execute(
        prompt="",
        engine="direct",
        llm_task="auto",
        queue_mode="frozen",
        seed=34,
        auto_archive=False,
        composer_state=cstate,
        _xcn_prompt_graph=prompt_graph,
        _xcn_unique_id="1",
    )
    lc.on_execution_end("run-next-34", status="completed", pipeline=pipe)
    assert res_next["result"][2] == 34
    assert "seed=" in res_next["result"][0]
    assert res_next["result"][0] != trial_prompt_holder[0]
    assert replay_calls == [33, 34]

    # 7. Editing static session invalidates cached trial for seed=33
    db.update_message(msg["id"], {"raw_text": "2girls, __mood__, seed={{ seed }}"})
    assert db.get_session_trial(sid, seed=33, revision=db.compute_session_revision(sid)) is None

    # 8. Trial cache is memory-only (fresh DB after restart has no stale trial cache)
    db_restarted = PromptDatabase(db_path=cfg_mgr.db_path, config_manager=cfg_mgr)
    assert db_restarted.get_session_trial(sid, seed=33) is None


def test_snapshot_fix_mode_and_separate_seed_unlock(tmp_path: Path, monkeypatch):
    cfg_mgr, db, _store, pipe, wf_dir = _make_isolated_env(tmp_path)
    wf_file = wf_dir / "fix-mode.json"
    wf_file.write_text('{"nodes": []}', encoding="utf-8")
    (cfg_mgr.wildcards_dir / "color.txt").write_text("crimson\nazure\nemerald\ngold\n", encoding="utf-8")

    proj = db.create_project(workflow_key="fix-mode.json", name="快照复现项目")
    sess = db.create_session(title="复现测试会话", project_id=proj["id"])
    sid = sess["id"]
    msg = db.add_message(
        session_id=sid,
        kind="user",
        actor={"id": "direct", "name": "用户", "origin": "user", "protocol": "LOCAL"},
        raw_text="1girl, __color__ dress, seed={{ seed }}",
        rendered_text="STATIC_BASE",
        text="STATIC_BASE",
        locked=False,
        pin_immediately=True,
        meta={"engine": "direct", "replayable": True},
    )

    _app, _srv, lc = _install_fake_routes(monkeypatch, cfg_mgr, db, pipe, wf_dir)
    monkeypatch.setattr("xcn_every_prompt.nodes.get_database", lambda: db)
    monkeypatch.setattr("xcn_every_prompt.nodes.get_pipeline", lambda: pipe)
    monkeypatch.setattr("xcn_every_prompt.nodes.get_config_manager", lambda: cfg_mgr)

    node = XCN_EveryPrompt(pipeline=pipe)
    cstate = json.dumps({"session_id": sid, "project_id": proj["id"]}, ensure_ascii=False)
    prompt_graph = {
        "1": {
            "class_type": "XCN_EveryPrompt",
            "inputs": {"composer_state": cstate, "seed": 101},
        }
    }

    # 1. Initial live run -> creates formal snapshot #1 with seed=101
    lc.on_execution_start("run-live-1", prompt_graph=prompt_graph, pipeline=pipe)
    res1 = node.execute(
        prompt="",
        engine="direct",
        llm_task="auto",
        queue_mode="frozen",
        seed=101,
        auto_archive=False,
        composer_state=cstate,
        _xcn_prompt_graph=prompt_graph,
        _xcn_unique_id="1",
    )
    lc.on_execution_end("run-live-1", status="completed", pipeline=pipe)
    prompt_1, out_sid_1, out_seed_1 = res1["result"]
    assert out_sid_1 == sid
    assert out_seed_1 == 101
    assert "seed=" in prompt_1 and "dress" in prompt_1
    assert db.get_message(msg["id"])["text"] == "STATIC_BASE"

    snaps = db.list_run_snapshots(sid)
    assert len(snaps) == 1
    snap1 = snaps[0]

    # 2. Select snapshot #1 in Fix Mode (seed LOCKED) via session.replay_config
    db.update_session(sid, {"replay_config": {"active_snapshot_id": snap1["id"], "snapshot_unlock_seed": False}})

    # IS_CHANGED must stay constant even when node seed changes -> ComfyUI cache hit!
    sig_seed_a = XCN_EveryPrompt.IS_CHANGED(
        prompt="", engine="direct", llm_task="auto", queue_mode="frozen",
        seed=555, auto_archive=False, composer_state=cstate, _xcn_prompt_graph=prompt_graph, _xcn_unique_id="1"
    )
    sig_seed_b = XCN_EveryPrompt.IS_CHANGED(
        prompt="", engine="direct", llm_task="auto", queue_mode="frozen",
        seed=777, auto_archive=False, composer_state=cstate, _xcn_prompt_graph=prompt_graph, _xcn_unique_id="1"
    )
    assert sig_seed_a == sig_seed_b

    # check_lazy_status skips upstream image/external evaluation in Fix Mode
    assert node.check_lazy_status(
        prompt="", engine="direct", llm_task="auto", queue_mode="frozen",
        seed=777, auto_archive=False, composer_state=cstate, image=None, external_text=None
    ) == []

    # Executing in Fix Mode (seed locked) returns exact frozen prompt_1 AND locked seed=101,
    # while creating a NEW run snapshot #2 without overwriting snap1!
    lc.on_execution_start("run-fix-locked", prompt_graph=prompt_graph, pipeline=pipe)
    res2 = node.execute(
        prompt="",
        engine="direct",
        llm_task="auto",
        queue_mode="frozen",
        seed=777,
        auto_archive=False,
        composer_state=cstate,
        _xcn_prompt_graph=prompt_graph,
        _xcn_unique_id="1",
    )
    lc.on_execution_end("run-fix-locked", status="completed", pipeline=pipe)
    prompt_2, _sid2, out_seed_2 = res2["result"]
    assert prompt_2 == prompt_1
    assert out_seed_2 == 101

    snaps_after_2 = db.list_run_snapshots(sid)
    assert len(snaps_after_2) == 2
    snap2 = next(s for s in snaps_after_2 if s["id"] != snap1["id"])
    assert snap2["trigger_source"] == "snapshot_fix"
    assert snap2["source_snapshot_id"] == snap1["id"]
    assert snap2["seed_unlocked"] is False
    assert snap2["seed"] == 101

    # 3. Unlock seed ONLY (same frozen prompt_1, NEW seed=888!)
    db.update_session(sid, {"replay_config": {"active_snapshot_id": snap1["id"], "snapshot_unlock_seed": True}})
    sig_u1 = XCN_EveryPrompt.IS_CHANGED(
        prompt="", engine="direct", llm_task="auto", queue_mode="frozen",
        seed=888, auto_archive=False, composer_state=cstate, _xcn_prompt_graph=prompt_graph, _xcn_unique_id="1"
    )
    sig_u2 = XCN_EveryPrompt.IS_CHANGED(
        prompt="", engine="direct", llm_task="auto", queue_mode="frozen",
        seed=999, auto_archive=False, composer_state=cstate, _xcn_prompt_graph=prompt_graph, _xcn_unique_id="1"
    )
    assert sig_u1 != sig_u2

    lc.on_execution_start("run-fix-unlocked", prompt_graph=prompt_graph, pipeline=pipe)
    res3 = node.execute(
        prompt="",
        engine="direct",
        llm_task="auto",
        queue_mode="frozen",
        seed=888,
        auto_archive=False,
        composer_state=cstate,
        _xcn_prompt_graph=prompt_graph,
        _xcn_unique_id="1",
    )
    lc.on_execution_end("run-fix-unlocked", status="completed", pipeline=pipe)
    prompt_3, _sid3, out_seed_3 = res3["result"]
    assert prompt_3 == prompt_1  # exact frozen prompt from snap1, NOT re-rolled!
    assert out_seed_3 == 888     # unlocked seed!

    snaps_after_3 = db.list_run_snapshots(sid)
    assert len(snaps_after_3) == 3
    snap3 = next(s for s in snaps_after_3 if s["id"] not in (snap1["id"], snap2["id"]))
    assert snap3["source_snapshot_id"] == snap1["id"]
    assert snap3["seed_unlocked"] is True
    assert snap3["seed"] == 888

    # 4. Deleting a currently selected snapshot auto-resets replay_config back to live mode
    db.update_session(sid, {"replay_config": {"active_snapshot_id": snap2["id"], "snapshot_unlock_seed": True}})
    assert db.delete_run_snapshot(snap2["id"]) is True
    sess_after_del = db.get_session(sid)
    assert "active_snapshot_id" not in ((sess_after_del or {}).get("replay_config") or {})


def test_live_session_preview_overlays_latest_snapshot_and_preserves_non_destructive_lock(tmp_path: Path, monkeypatch):
    import time as _time

    cfg_mgr, db, _store, pipe, wf_dir = _make_isolated_env(tmp_path)
    (wf_dir / "live-overlay.json").write_text('{"nodes": []}', encoding="utf-8")
    (cfg_mgr.wildcards_dir / "mood.txt").write_text("calm\nexcited\nserene\n", encoding="utf-8")

    proj = db.create_project(workflow_key="live-overlay.json", name="最新快照展示测试")
    sess = db.create_session(title="主会话", project_id=proj["id"])
    sid = sess["id"]

    m1 = db.add_message(
        session_id=sid,
        kind="user",
        actor={"id": "direct", "name": "用户", "origin": "user", "protocol": "LOCAL"},
        raw_text="1girl, solo",
        rendered_text="1girl, solo",
        text="1girl, solo",
        locked=True,
        pin_immediately=True,
        meta={"engine": "direct", "replayable": True},
    )
    m2 = db.add_message(
        session_id=sid,
        kind="user",
        actor={"id": "direct", "name": "用户", "origin": "user", "protocol": "LOCAL"},
        raw_text="__mood__, seed={{ seed }}",
        rendered_text="STATIC_OLD_VALUE",
        text="STATIC_OLD_VALUE",
        locked=False,
        pin_immediately=True,
        meta={"engine": "direct", "replayable": True},
    )

    app, _srv, lc = _install_fake_routes(monkeypatch, cfg_mgr, db, pipe, wf_dir)
    node = XCN_EveryPrompt(pipeline=pipe)
    cstate = json.dumps({"session_id": sid, "project_id": proj["id"]}, ensure_ascii=False)
    graph = {
        "1": {
            "class_type": "XCN_EveryPrompt",
            "inputs": {
                "prompt": "",
                "engine": "direct",
                "llm_task": "auto",
                "queue_mode": "frozen",
                "seed": 314,
                "auto_archive": False,
                "composer_state": cstate,
            },
        }
    }

    # Execute a full run -> creates latest snapshot with replayed m2 while keeping static DB untouched
    lc.on_execution_start("run-live-314", prompt_graph=graph, pipeline=pipe)
    res1 = node.execute(
        prompt="",
        engine="direct",
        llm_task="auto",
        queue_mode="frozen",
        seed=314,
        auto_archive=False,
        composer_state=cstate,
        _xcn_prompt_graph=graph,
        _xcn_unique_id="1",
    )
    lc.on_execution_end("run-live-314", status="completed", pipeline=pipe)
    replayed_prompt_314 = res1["result"][0]
    assert "seed=" in replayed_prompt_314
    assert "STATIC_OLD_VALUE" not in replayed_prompt_314

    # Static DB message remains untouched (read-only replay invariant)
    assert db.get_message(m2["id"])["text"] == "STATIC_OLD_VALUE"

    # Default assemble_session_output (overlay_latest_snapshot=False) stays static for engine/backend callers
    asm_static = pipe.assemble_session_output(sid, seed=999)
    assert "STATIC_OLD_VALUE" in asm_static["prompt"]

    # UI preview assemble_session_output (overlay_latest_snapshot=True) reflects the latest snapshot!
    asm_live = pipe.assemble_session_output(sid, seed=999, overlay_latest_snapshot=True)
    assert asm_live["prompt"] == replayed_prompt_314
    assert asm_live.get("latest_snapshot_seed") == 314

    async def _run():
        async with TestClient(TestServer(app)) as client:
            # 1) GET /sessions/{sid} and POST /sessions/{sid}/assemble both return latest snapshot's prompt
            r_get = await client.get(f"/xcn_every_prompt/sessions/{sid}")
            assert r_get.status == 200
            d_get = await r_get.json()
            assert d_get["assembled"]["prompt"] == replayed_prompt_314

            r_asm = await client.post(f"/xcn_every_prompt/sessions/{sid}/assemble", json={"seed": 999})
            assert r_asm.status == 200
            d_asm = await r_asm.json()
            assert d_asm["assembled"]["prompt"] == replayed_prompt_314

            # 2) Locking an overlaid bubble with mark_edited=False commits the displayed text AND remains unlockable!
            snap_latest = db.get_latest_run_snapshot(sid)
            assert snap_latest is not None
            replayed_m2_text = snap_latest["replayed_messages"][0]["text"]
            r_lock = await client.put(
                f"/xcn_every_prompt/messages/{m2['id']}",
                json={
                    "locked": True,
                    "text": replayed_m2_text,
                    "rendered_text": replayed_m2_text,
                    "mark_edited": False,
                },
            )
            assert r_lock.status == 200
            d_lock = await r_lock.json()
            assert d_lock["message"]["locked"] is True
            assert d_lock["message"]["text"] == replayed_m2_text
            assert not (d_lock["message"]["meta"] or {}).get("edited")

            # Can still unlock it again without error!
            r_unlock = await client.put(
                f"/xcn_every_prompt/messages/{m2['id']}",
                json={"locked": False},
            )
            assert r_unlock.status == 200
            assert (await r_unlock.json())["message"]["locked"] is False

            # 3) Fresh retry/update after snapshot beats older snapshot overlay
            _time.sleep(0.01)
            r_trial = await client.post(
                f"/xcn_every_prompt/sessions/{sid}/replay",
                json={"seed": 555, "commit": False},
            )
            assert r_trial.status == 200
            d_trial = await r_trial.json()
            assert "seed=" in d_trial["assembled"]["prompt"]
            assert d_trial["assembled"]["prompt"] != replayed_prompt_314
            assert len(d_trial["replayed_messages"]) == 1
            trial_text = d_trial["replayed_messages"][0]["text"]

            # Assemble with matching trial seed returns trial_replayed_messages too
            r_asm_trial = await client.post(
                f"/xcn_every_prompt/sessions/{sid}/assemble",
                json={"seed": 555},
            )
            assert r_asm_trial.status == 200
            d_asm_trial = await r_asm_trial.json()
            assert d_asm_trial["assembled"]["trial_cached"] is True
            assert d_asm_trial["assembled"]["trial_replayed_messages"][0]["text"] == trial_text

            # 4) lock_all with commit_messages commits displayed trial text cleanly while keeping edited=False
            r_lock_all = await client.post(
                f"/xcn_every_prompt/sessions/{sid}/lock_all",
                json={
                    "commit_messages": [
                        {"id": m2["id"], "text": trial_text, "rendered_text": trial_text}
                    ]
                },
            )
            assert r_lock_all.status == 200
            m2_after = db.get_message(m2["id"])
            assert m2_after["locked"] is True
            assert m2_after["text"] == trial_text
            assert not (m2_after["meta"] or {}).get("edited")

    asyncio.run(_run())
    assert m1["id"] > 0


def test_cross_workflow_execution_does_not_overwrite_project_a_cached_api_prompt(tmp_path: Path, monkeypatch):
    """If Workflow B's graph executes while referencing Workflow A's session_id,
    Workflow A's cached_api_prompt must NEVER be overwritten with Workflow B's graph."""
    cfg_mgr, db, _store, pipe, wf_dir = _make_isolated_env(tmp_path)
    (wf_dir / "workflow-a.json").write_text('{"nodes": []}', encoding="utf-8")
    (wf_dir / "workflow-b.json").write_text('{"nodes": []}', encoding="utf-8")

    proj_a = db.create_project(workflow_key="workflow-a.json", name="Workflow A")
    proj_b = db.create_project(workflow_key="workflow-b.json", name="Workflow B")
    sess_a = db.create_session(title="Session A", project_id=proj_a["id"])

    graph_a = {
        "10": {
            "class_type": "XCN_EveryPrompt",
            "inputs": {
                "composer_state": json.dumps(
                    {
                        "session_id": sess_a["id"],
                        "project_id": proj_a["id"],
                        "workflow_key": "workflow-a.json",
                    }
                ),
                "seed": 11,
            },
        },
        "11": {"class_type": "KSampler", "inputs": {"steps": 28}},
    }
    graph_b_with_sess_a = {
        "99": {
            "class_type": "XCN_EveryPrompt",
            "inputs": {
                "composer_state": json.dumps(
                    {
                        "session_id": sess_a["id"],
                        "project_id": proj_b["id"],
                        "workflow_key": "workflow-b.json",
                    }
                ),
                "seed": 22,
            },
        },
        "100": {"class_type": "OtherWorkflowNode", "inputs": {}},
    }

    _app, _srv, lc = _install_fake_routes(monkeypatch, cfg_mgr, db, pipe, wf_dir)
    monkeypatch.setattr("xcn_every_prompt.nodes.get_database", lambda: db)
    monkeypatch.setattr("xcn_every_prompt.nodes.get_pipeline", lambda: pipe)
    monkeypatch.setattr("xcn_every_prompt.nodes.get_config_manager", lambda: cfg_mgr)

    # 1) Normal run of Workflow A populates Project A's cached_api_prompt
    lc.on_execution_start("run-a-1", prompt_graph=graph_a, pipeline=pipe)
    lc.on_execution_end("run-a-1", status="completed", pipeline=pipe)
    assert db.get_project_cached_api_prompt(proj_a["id"]) == graph_a

    # 2) Mismatched Workflow B graph executing with Session A must NOT overwrite Project A's cached_api_prompt
    lc.on_execution_start("run-b-hijack", prompt_graph=graph_b_with_sess_a, pipeline=pipe)
    lc.on_xcn_node_executed(
        session_id=sess_a["id"],
        project_id=proj_a["id"],
        prompt_id="run-b-hijack",
        seed=22,
        prompt_graph=graph_b_with_sess_a,
        composer_state={"session_id": sess_a["id"], "project_id": proj_b["id"], "workflow_key": "workflow-b.json"},
        pipeline=pipe,
    )
    lc.on_execution_end("run-b-hijack", status="completed", pipeline=pipe)
    assert db.get_project_cached_api_prompt(proj_a["id"]) == graph_a
    assert db.get_latest_run_snapshot(sess_a["id"], prompt_id="run-b-hijack") is None


def _bound_graph(project, session, **extra):
    state = {"project_id": project["id"], "workflow_key": project["workflow_key"],
             "session_id": session["id"], **extra}
    return {"9:2": {"class_type": "XCN_EveryPrompt", "inputs": {"composer_state": json.dumps(state), "seed": 42}},
            "9:3": {"class_type": "XCN_Echo", "inputs": {"session_id": ["9:2", 1]}}}


@pytest.mark.parametrize("status", ["error", "interrupted"])
def test_terminal_snapshots_do_not_update_cache_or_live_session_or_accept_late_events(tmp_path, monkeypatch, status):
    cfg, db, _, pipe, folder = _make_isolated_env(tmp_path)
    _, srv, lc = _install_fake_routes(monkeypatch, cfg, db, pipe, folder)
    project = db.create_project("folder/a.json")
    session = db.create_session(title="图生图", project_id=project["id"])
    sid = session["id"]
    good = _bound_graph(project, session)
    lc.on_execution_start("ok", prompt_graph=good, pipeline=pipe)
    assert db.get_project_cached_api_prompt(project["id"]) is None
    # Simulate the in-place data injected into PROMPT during node execution.
    good["9:2"]["inputs"]["composer_state"] = "{}"
    lc.on_execution_end("ok", pipeline=pipe)
    assert db.get_project_cached_api_prompt(project["id"]) == _bound_graph(project, session)

    graph = _bound_graph(project, session)
    graph["wrong"] = {"class_type": "Faulty", "inputs": {}}
    srv.prompt_queue.currently_running[1] = (1, "failed", graph)
    srv.send_sync("execution_start", {"prompt_id": "failed"})
    lc.on_xcn_node_executed(session_id=sid, project_id=project["id"], prompt_id="failed",
                            outputs=[{"value": "partial"}], seed=7, pipeline=pipe)
    srv.send_sync("execution_" + status, {"prompt_id": "failed", "exception_message": "GGUF prefill timeout"})
    srv.send_sync("executing", {"prompt_id": "failed", "node": None})
    failed = db.get_latest_run_snapshot(sid)
    assert failed["status"] == status
    if status == "error":
        assert "prefill" in failed["error_message"]
    assert "latest_snapshot_id" not in pipe.assemble_session_output(sid, overlay_latest_snapshot=True)
    with pytest.raises(ValueError, match="已完成"):
        db.apply_run_snapshot_to_session(failed["id"])
    assert not db.resolve_active_fixed_snapshot(sid, {"active_snapshot_override": failed["id"]})[0]
    assert lc.on_echo_received(prompt_id="failed", session_id=sid, media_items=[{"filename": "late"}], pipeline=pipe) is None
    lc.on_xcn_node_executed(session_id=sid, prompt_id="failed", seed=1234, pipeline=pipe)
    assert db.get_run_snapshot(failed["id"]) == failed
    assert db.get_project_cached_api_prompt(project["id"]) == _bound_graph(project, session)
    assert not lc._cached_graphs and not lc._prompt_graphs


def test_duplicate_nodes_mixed_projects_deleted_session_and_cache_routes(tmp_path, monkeypatch):
    cfg, db, _, pipe, folder = _make_isolated_env(tmp_path)
    app, _, lc = _install_fake_routes(monkeypatch, cfg, db, pipe, folder)
    a = db.create_project("a.json")
    (folder / "a.json").write_text("{}", encoding="utf-8")
    b = db.create_project("b.json")
    session = db.create_session(title="A", project_id=a["id"])
    graph = _bound_graph(a, session)
    graph["5"] = _bound_graph(b, session)["9:2"]
    assert lc.on_execution_start("mixed", prompt_graph=graph, pipeline=pipe) == []
    with pytest.raises(ValueError, match="归属"):
        XCN_EveryPrompt(pipeline=pipe).execute(
            prompt="", engine="direct", llm_task="auto", queue_mode="live", seed=1, auto_archive=False,
            composer_state=graph["9:2"]["inputs"]["composer_state"], _xcn_prompt_graph=graph)
    lc.on_execution_end("mixed", pipeline=pipe)
    assert not db.list_run_snapshots(session["id"])
    assert not db.list_messages(session["id"])

    async def verify():
        async with TestClient(TestServer(app)) as client:
            path = "/xcn_every_prompt/projects/" + a["id"]
            assert (await client.patch(path, json={"cached_api_prompt": graph})).status == 400
            assert (await client.patch(path, json={"cached_api_prompt": _bound_graph(a, session)})).status == 200
            assert db.get_project_cached_api_prompt(a["id"]) == _bound_graph(a, session)
    asyncio.run(verify())
    db.update_project(a["id"], {"workflow_key": "other/a.json"})
    assert db.get_project_cached_api_prompt(a["id"]) is None
    assert not lc.on_execution_start("old", prompt_graph=_bound_graph(a, session), pipeline=pipe)
    lc.on_execution_end("old", pipeline=pipe)
    db.delete_session(session["id"])
    assert not lc.on_execution_start("deleted", prompt_graph=_bound_graph(db.get_project(a["id"]), session), pipeline=pipe)
    assert db.get_session(session["id"]) is None


def test_concurrent_prompts_and_echo_never_fall_back_to_unrelated_run(tmp_path, monkeypatch):
    cfg, db, _, pipe, folder = _make_isolated_env(tmp_path)
    _, srv, lc = _install_fake_routes(monkeypatch, cfg, db, pipe, folder)
    project = db.create_project("a.json")
    one, two = [db.create_session(title=name, project_id=project["id"]) for name in ("文生图", "图生图")]
    first, second = _bound_graph(project, two), _bound_graph(project, two)
    for pid, graph in (("p1", first), ("p2", second)):
        lc.on_execution_start(pid, prompt_graph=graph, pipeline=pipe)
    with pytest.raises(ValueError, match="prompt_id"):
        lc.get_active_prompt_id(session_id=two["id"])
    assert lc.get_active_prompt_id(first) == "p1"
    assert lc.get_active_prompt_id(second) == "p2"
    context = types.ModuleType("comfy_execution.utils")
    context.get_executing_context = lambda: types.SimpleNamespace(prompt_id="p1")
    monkeypatch.setitem(sys.modules, "comfy_execution.utils", context)
    srv.last_prompt_id = "p2"
    assert lc.get_active_prompt_id() == "p1"
    echo = XCN_Echo(pipeline=pipe)
    echo.execute(images=np.ones((1, 2, 2, 3)), save_to_output=False, session_id=one["id"],
                 _xcn_prompt_graph=first, _xcn_extra_pnginfo={"xcn_project_id": project["id"], "xcn_session_id": two["id"]})
    assert not db.list_run_snapshots(one["id"])
    assert len(db.get_latest_run_snapshot(two["id"], prompt_id="p1")["echo_media"]) == 1
    assert db.get_latest_run_snapshot(two["id"], prompt_id="p2")["echo_media"] == []
    assert lc.on_echo_received(prompt_id="p1", session_id=one["id"], media_items=[{"filename": "bad"}], pipeline=pipe) is None
    other = db.append_run_snapshot_echo(session_id=two["id"], prompt_id="p3", media_items=[{"filename": "p3"}])
    assert other["prompt_id"] == "p3"
    for pid in ("p1", "p2", "p3"):
        lc.on_execution_end(pid, pipeline=pipe)
    context.get_executing_context = lambda: None
    assert not lc.get_active_prompt_id()


def test_webapp_submission_rebinds_cached_multinode_graph_and_echo(tmp_path):
    from tests.test_challenger_regressions import _bundle_ts, _run_node

    bundle = _bundle_ts(tmp_path, "frontend/src/lib/comfy-runtime.ts", "runtime.cjs")
    result = _run_node(bundle, r"""
(async () => {
  const assert = require("node:assert/strict");
  const project = {id:"a", workflow_key:"folder/A.json", name:"A"};
  const session = {id:"img", project_id:"a"};
  const a = {tabId:"A", workflowName:"A", workflowKey:"workflows\\folder\\A.json", xcnNodeIds:["1"]};
  const b = {...a, tabId:"B", workflowKey:"other/A.json"};
  assert.equal(mod.selectCanvasTab([b,a],project,"B","B").tabId,"A");
  assert.equal(mod.selectCanvasTab([b],project,"B","B"),null);
  assert.equal(mod.matchesProjectCanvas({...a,workflowKey:b.workflowKey},project),false);
  assert.equal(mod.matchesProjectCanvas({...a,workflowKey:"",tabKey:"tmp"}, {...project,is_temporary:true,tab_key:"tmp"}),true);
  const old = {session_id:"txt",project_id:"a",workflow_key:"folder/a.json",attachments:["old"],
    active_snapshot_id:77, snapshot_mode:"final_only", final_snapshot:{}, session_snapshot:{},cached_output_snapshot:{}};
  const node = {class_type:"XCN_EveryPrompt",inputs:{composer_state:old,seed:"99",queue_mode:"live",prompt:"old",image:["3",0]}};
  const graph = {"11:4":node, "2":{...node,inputs:{...node.inputs,composer_state:JSON.stringify(old),seed:["4",0]}},
    "3":{class_type:"LoadImage",inputs:{}}, "4":{class_type:"Noise",inputs:{noise_seed:5}},
    "5":{class_type:"XCN_Echo",inputs:{session_id:"txt"}}, "6":{class_type:"XCN_Echo",inputs:{}},
    "7":{class_type:"XCN_Echo",inputs:{session_id:["11:4",1]}}, "8":{class_type:"XCN_Echo",inputs:{session_id:["3",0]}}};
  const sent = [];
  global.fetch = async (url, init) => {
    assert.equal(url,"/prompt");
    sent.push(JSON.parse(init.body));
    return {ok:true,json:async()=>({prompt_id:"p"})};
  };
  const opts = {sessionId:"img",session,project,seed:123,source:"cache",bindSession:false,
    draft:{sessionId:"img",prompt:"new",engine:"direct",state:{rules_enabled:false}}};
  const widget = {type:"XCN_EveryPrompt",id:2,widgets_values:["old","direct","auto","live",1,JSON.stringify(old)]};
  opts.extraWorkflow = {nodes:[widget],definitions:{subgraphs:[{nodes:[widget]}]}};
  await mod.submitComfyPrompt(graph,opts);
  const wf = sent[0].extra_data.extra_pnginfo.workflow;
  for (const n of [wf.nodes[0],wf.definitions.subgraphs[0].nodes[0]]) {
    const vals = n.widgets_values;
    assert.equal(JSON.parse(vals[5]).session_id,"img");
    assert.equal(vals[0],"new");
    assert.equal(vals[3],"frozen");
    assert.equal(vals[4],1);
  }
  assert.equal(widget.widgets_values[0],"old");
  const posted = sent[0].prompt;
  for (const id of ["2","11:4"]) {
    const input=posted[id].inputs;
    const state=JSON.parse(input.composer_state);
    assert.equal(state.session_id,"img");
    assert.equal(state.project_id,"a");
    assert.equal(state.workflow_key,"folder/A.json");
    assert.equal(state.active_snapshot_override,null);
    assert.equal(state.rules_enabled,false);
    assert.equal(state.snapshot_mode,"session");
    assert.ok(!state.session_snapshot && !state.final_snapshot && !state.attachments && !state.cached_output_snapshot);
    assert.equal(input.prompt,"new");
    assert.equal(input.queue_mode,"frozen");
    assert.deepEqual(input.image,["3",0]);
  }
  assert.equal(posted["11:4"].inputs.seed,123);
  assert.deepEqual(posted["2"].inputs.seed,["4",0]);
  assert.equal(posted["4"].inputs.noise_seed,123);
  for(const id of ["5","6","8"]) assert.equal(posted[id].inputs.session_id,"img");
  assert.deepEqual(posted["7"].inputs.session_id,["11:4",1]);
  assert.equal(sent[0].extra_data.extra_pnginfo.xcn_session_id,"img");
  assert.equal(graph["5"].inputs.session_id,"txt");
  await mod.submitComfyPrompt(graph,{...opts,snapshotFix:{snapshotId:9,unlockSeed:false,lockedSeed:45}});
  assert.equal(sent[1].prompt["4"].inputs.noise_seed,45);
  assert.equal(JSON.parse(sent[1].prompt["11:4"].inputs.composer_state).active_snapshot_override,9);
  await assert.rejects(mod.submitComfyPrompt(graph,{...opts,session:{...session,project_id:"b"}}));
  await assert.rejects(mod.submitComfyPrompt({"1":{class_type:"KSampler",inputs:{}}},opts));
  old.workflow_key="other/A.json";
  await assert.rejects(mod.submitComfyPrompt(graph,opts));
  console.log(JSON.stringify(sent.length));
})().catch(e=>{ console.error(e); process.exitCode=1; });
""", {})
    assert result == 2


def test_clientless_queue_errors_and_closed_workflow_session_delete(tmp_path, monkeypatch):
    cfg, db, _, pipe, folder = _make_isolated_env(tmp_path)
    a = db.create_project("a.json")
    b = db.create_project("b.json")
    session = db.create_session(title="A", project_id=a["id"])
    db.create_session(title="B", project_id=b["id"])
    monkeypatch.setattr(_FakePromptQueue, "get", lambda self: (self.currently_running[1], 1), raising=False)
    monkeypatch.setattr(_FakePromptQueue, "task_done", lambda self, i, result, status: self.currently_running.pop(i), raising=False)
    app, srv, lc = _install_fake_routes(monkeypatch, cfg, db, pipe, folder)
    queue = srv.prompt_queue
    queue.currently_running[1] = (1, "clientless", _bound_graph(a, session), {})
    _, index = queue.get()
    assert db.get_latest_run_snapshot(session["id"])["status"] == "running"
    queue.task_done(index, {}, status=types.SimpleNamespace(completed=False))
    assert db.get_latest_run_snapshot(session["id"])["status"] == "error"
    assert not db.get_project_cached_api_prompt(a["id"]) and not lc._active_prompt_sessions

    async def verify():
        async with TestClient(TestServer(app)) as client:
            response = await client.delete("/xcn_every_prompt/sessions/" + session["id"])
            assert (await response.json())["next_session_id"] == ""
    asyncio.run(verify())


def test_cached_api_prompt_strips_comfy_is_changed_nan_and_heals_legacy_rows(tmp_path: Path, monkeypatch):
    """ComfyUI stamps `is_changed: [float('nan')]` onto queued graphs (e.g. TRTUpscaler).
    Both live capture and legacy SQLite rows must emit strict RFC 8259 JSON without NaN."""
    cfg, db, _, pipe, folder = _make_isolated_env(tmp_path)
    (folder / "anima-t2.json").write_text("{}", encoding="utf-8")
    app, _, lc = _install_fake_routes(monkeypatch, cfg, db, pipe, folder)
    project = db.create_project("anima-t2.json", name="anima-t2")
    session = db.create_session(title="图生图", project_id=project["id"])

    def _strict_parse(raw_text: str):
        def _reject_const(tok: str):
            raise ValueError(f"Non-RFC8259 JSON constant: {tok}")
        return json.loads(raw_text, parse_constant=_reject_const)

    graph = _bound_graph(project, session)
    graph["9:2"]["is_changed"] = ["0f708602"]
    graph["246:71"] = {
        "class_type": "TRTUpscaler",
        "inputs": {"tile_size": 512, "threshold": float("nan"), "scale_inf": float("inf")},
        "_meta": {"title": "TRT Upscaler"},
        "is_changed": [float("nan")],
    }

    # 1) Full-run lifecycle capture must strip `is_changed` and sanitize non-finite floats.
    lc.on_execution_start("run-nan-1", prompt_graph=graph, pipeline=pipe)
    lc.on_execution_end("run-nan-1", status="completed", pipeline=pipe)
    cached = db.get_project_cached_api_prompt(project["id"])
    assert cached is not None
    assert "is_changed" not in cached["9:2"]
    assert "is_changed" not in cached["246:71"]
    assert cached["246:71"]["inputs"]["threshold"] is None
    assert cached["246:71"]["inputs"]["scale_inf"] is None
    assert cached["246:71"]["_meta"] == {"title": "TRT Upscaler"}

    # Stored raw SQLite JSON must also be strict RFC 8259 JSON.
    with db._tx(temp=False) as conn:
        raw_stored = conn.execute(
            "SELECT cached_api_prompt_json FROM workflow_projects WHERE id = ?",
            (project["id"],),
        ).fetchone()[0]
    _strict_parse(raw_stored)

    # 2) Simulate an existing legacy SQLite row already poisoned with `is_changed: [NaN]`.
    poisoned_json = json.dumps(graph, ensure_ascii=False, allow_nan=True)
    assert "NaN" in poisoned_json
    with db._tx(temp=False) as conn:
        conn.execute(
            "UPDATE workflow_projects SET cached_api_prompt_json = ? WHERE id = ?",
            (poisoned_json, project["id"]),
        )

    async def verify():
        async with TestClient(TestServer(app)) as client:
            resp = await client.get(f"/xcn_every_prompt/projects/{project['id']}?include_api_prompt=1")
            assert resp.status == 200
            raw_body = await resp.text()
            data = _strict_parse(raw_body)
            assert data["ok"] is True
            api_prompt = data["project"]["cached_api_prompt"]
            assert "246:71" in api_prompt
            assert "is_changed" not in api_prompt["246:71"]
            assert api_prompt["246:71"]["inputs"]["threshold"] is None
            assert api_prompt["246:71"]["inputs"]["scale_inf"] is None
    asyncio.run(verify())
