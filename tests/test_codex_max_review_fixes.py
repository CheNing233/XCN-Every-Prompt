"""Targeted regression tests for high-priority fixes from the 4-way Codex max review."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from xcn_every_prompt import config, database, lifecycle, pipeline, routes, tag_dict, wildcards
from xcn_every_prompt.engines import llm_engine
from xcn_every_prompt.nodes import XCN_EveryPrompt
from xcn_every_prompt.tag_dict import TagDictionary

API = "/xcn_every_prompt"


class _StubServer:
    def __init__(self) -> None:
        self.routes = web.RouteTableDef()
        self.sockets: Dict[str, Any] = {}

    def send_sync(self, event: str, data: Any, sid=None) -> None:
        pass


class _RecordingLLM:
    def __init__(self, lc: lifecycle.ModelLifecycleManager) -> None:
        self.lc = lc
        self.calls: List[Dict[str, Any]] = []
        self.fail_next = False
        self.lc.register_unloader("llm", lambda: None)

    def profile_supports_vision(self, profile: Dict[str, Any]) -> bool:
        return True

    def generate(
        self,
        *,
        user_text: str,
        task: str,
        profile_id: str,
        image_paths=None,
        history_messages=None,
        custom_system_prompt: str = "",
        seed=None,
        profile_override=None,
    ) -> Dict[str, Any]:
        self.calls.append({
            "user_text": user_text,
            "image_paths": [str(p) for p in (image_paths or [])],
            "history_messages": list(history_messages or []),
            "seed": seed,
        })
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("injected failure")
        return {
            "ok": True,
            "text": f"OUT({user_text}|imgs={len(image_paths or [])}|seed={seed})",
            "used_vision": bool(image_paths),
            "model": profile_id,
        }


class _RecordingWD14:
    def __init__(self, lc: lifecycle.ModelLifecycleManager) -> None:
        self.lc = lc
        self.calls: List[List[str]] = []
        self.lc.register_unloader("wd14", lambda: None)

    def tag_images(self, images, overrides=None):
        self.calls.append([str(p) for p in images])
        return {"model": "fake-wd14", "tags_text": f"tagged:{len(images)}"}


def _make_wired_tensor(color=(220, 80, 40)):
    arr = np.zeros((1, 16, 16, 3), dtype=np.float32)
    arr[..., 0] = color[0] / 255.0
    arr[..., 1] = color[1] / 255.0
    arr[..., 2] = color[2] / 255.0
    return arr


@pytest.fixture()
def wired_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from tests._llm_fixtures import seed_test_llm_profiles

    data_dir = tmp_path / "data"
    cfg = config.ConfigManager(data_dir=data_dir)
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    seed_test_llm_profiles(cfg)
    db = database.PromptDatabase(data_dir / "every_prompt.db")
    wc = wildcards.WildcardEngine(config_manager=cfg, index_dir=data_dir / "wc_idx")
    lc = lifecycle.ModelLifecycleManager()
    llm = _RecordingLLM(lc)
    wd14 = _RecordingWD14(lc)
    store = pipeline.AttachmentStore(data_dir / "attachments")
    pipe = pipeline.PromptPipeline(
        config_manager=cfg, db=db, wildcards=wc, wd14=wd14, llm=llm, attachments=store
    )
    td = TagDictionary(config_manager=cfg, index_db_path=data_dir / "tag_index.db")

    monkeypatch.setattr(config, "_default_config_manager", cfg)
    monkeypatch.setattr(database, "_default_db", db)
    monkeypatch.setattr(wildcards, "_default_wildcards", wc)
    monkeypatch.setattr(lifecycle, "_default_lifecycle", lc)
    monkeypatch.setattr(pipeline, "_default_pipeline", pipe)
    monkeypatch.setattr(tag_dict, "_default_tag_dict", td)
    monkeypatch.setattr(routes, "_ROUTES_REGISTERED", False)

    stub = _StubServer()
    fake_ps = type("FakePromptServer", (), {"instance": stub})
    monkeypatch.setitem(sys.modules, "server", type("FakeServerMod", (), {"PromptServer": fake_ps}))
    assert routes.register_routes() is True

    app = web.Application()
    app.add_routes(stub.routes)
    return {"cfg": cfg, "db": db, "pipe": pipe, "llm": llm, "wd14": wd14, "app": app, "lc": lc}


def test_legacy_chat_turns_delete_session_does_not_break_reinit(tmp_path: Path):
    """P0 regression: deleting a session from a legacy DB without chat_turns FK must not break next DB init."""
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE chat_sessions (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL DEFAULT 's',
            join_mode TEXT NOT NULL DEFAULT 'newline',
            append_latest INTEGER NOT NULL DEFAULT 0,
            assembly_json TEXT NOT NULL DEFAULT '[]',
            created_at REAL NOT NULL DEFAULT 1.0,
            updated_at REAL NOT NULL DEFAULT 1.0
        );
        CREATE TABLE chat_turns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            seq INTEGER NOT NULL,
            engine TEXT NOT NULL DEFAULT 'direct',
            model_used TEXT NOT NULL DEFAULT 'direct',
            request_json TEXT NOT NULL DEFAULT '{}',
            response_text TEXT NOT NULL DEFAULT '',
            response_meta_json TEXT NOT NULL DEFAULT '{}',
            muted_from_ctx INTEGER NOT NULL DEFAULT 0,
            starred INTEGER NOT NULL DEFAULT 0,
            pinned_order INTEGER,
            created_at REAL NOT NULL DEFAULT 1.0,
            updated_at REAL NOT NULL DEFAULT 1.0
        );
        INSERT INTO chat_sessions(id, title) VALUES ('default', 'Default'), ('gone', 'Gone');
        INSERT INTO chat_turns(session_id, seq, response_text) VALUES ('gone', 1, 'old text');
        """
    )
    conn.commit()
    conn.close()

    db1 = database.PromptDatabase(db_path)
    assert db1.delete_session("gone") is True

    # Simulate an orphan chat_turns row left over from an older version before deleting session
    conn = sqlite3.connect(db_path)
    conn.execute("INSERT INTO chat_turns(session_id, seq, response_text) VALUES ('missing_parent', 1, 'orphan')")
    conn.commit()
    conn.close()

    # Re-initializing PromptDatabase must succeed without FOREIGN KEY constraint failure
    db2 = database.PromptDatabase(db_path)
    assert db2.get_session("gone") is None
    assert db2.get_session("default") is not None


def test_wired_image_replay_does_not_duplicate_and_falls_back_when_unwired(wired_backend):
    """R1-P1 #1: single wired image stays 1 image on strict_one replay and falls back when unwired."""
    cfg = wired_backend["cfg"]
    db = wired_backend["db"]
    pipe = wired_backend["pipe"]
    llm = wired_backend["llm"]

    cfg.update({
        "llm": {
            "profiles": [
                {
                    "id": "strict-vlm",
                    "name": "Strict VLM",
                    "provider": "openai_api",
                    "supports_vision": True,
                    "image_cardinality": "strict_one",
                    "context_policy": "single_turn",
                }
            ]
        }
    })
    db.ensure_session("s1")

    res = pipe.execute_chat_messages(
        session_id="s1",
        engine="llm:strict-vlm",
        text="describe this",
        wired_image=_make_wired_tensor((200, 10, 10)),
        seed=1,
    )
    assert len(res["agent_messages"]) == 1
    assert len(llm.calls[-1]["image_paths"]) == 1
    agent_msg = res["agent_messages"][0]
    imgs_from = (agent_msg.get("input_binding") or {}).get("images_from") or []
    assert len(imgs_from) == 1 and imgs_from[0]["type"] == "wired"

    # Unlock agent message and replay with a new live wired image -> must receive ONLY 1 image (not 2!)
    db.update_message(agent_msg["id"], {"locked": False})
    att_before = sorted(p.name for p in pipe.attachments.base_dir.iterdir())
    replay_res = pipe.replay_session_pipeline(
        "s1",
        seed=2,
        wired_image=_make_wired_tensor((10, 200, 10)),
    )
    assert agent_msg["seq"] in replay_res["replayed_seqs"]
    assert len(llm.calls[-1]["image_paths"]) == 1
    # Replay should clean up temporary wired image rather than leaking persistent PNG attachments
    att_after = sorted(p.name for p in pipe.attachments.base_dir.iterdir())
    assert att_after == att_before

    # Replay without live wired_image -> falls back cleanly to saved Q copy
    replay_fallback = pipe.replay_session_pipeline("s1", seed=3, wired_image=None)
    assert agent_msg["seq"] in replay_fallback["replayed_seqs"]
    assert len(llm.calls[-1]["image_paths"]) == 1


def test_single_step_rerun_preserves_parent_instruction_and_clears_stale_error_meta(wired_backend):
    """R1-P1 #2 + R2-P1 #11: A rerun keeps parent Q text alongside text_from, and recovery clears error_code/message."""
    db = wired_backend["db"]
    pipe = wired_backend["pipe"]
    llm = wired_backend["llm"]

    db.ensure_session("s2")
    q1 = pipe.execute_chat_messages(session_id="s2", engine="direct", text="landscape")["user_message"]

    # First run fails on A so error_code / error_message are stored in meta
    llm.fail_next = True
    res = pipe.execute_chat_messages(
        session_id="s2",
        engine="llm:local-gguf-default",
        text="add golden sun",
        input_binding={"text_from": {"type": "message", "message_id": q1["id"], "seq": q1["seq"]}},
        seed=10,
    )
    a_err = res["agent_messages"][0]
    assert a_err["meta"]["status"] == "error"
    assert a_err["meta"].get("error_code")
    assert a_err["meta"].get("error_message")

    # Single-step rerun recovers and MUST preserve BOTH bound text ("landscape") AND parent Q ("add golden sun")
    rerun_res, status = routes._retry_failed_agent_message(pipe, a_err["id"], {"seed": 11})
    assert status == 200
    assert rerun_res["ok"] is True
    assert "landscape" in llm.calls[-1]["user_text"]
    assert "add golden sun" in llm.calls[-1]["user_text"]

    # Persisted meta in SQLite must no longer carry stale error_code / error_message / fanout_error
    fresh = db.get_message(a_err["id"])
    assert fresh is not None
    assert fresh["meta"]["status"] == "ok"
    assert "error_code" not in fresh["meta"]
    assert "error_message" not in fresh["meta"]
    assert "fanout_error" not in fresh["meta"]


def test_lazy_status_ignores_unlocked_fanout_error_bubbles(wired_backend):
    """R1-P1 #5: unlocked fanout_error bubbles must not fool check_lazy_status into skipping live external_text."""
    db = wired_backend["db"]
    pipe = wired_backend["pipe"]
    llm = wired_backend["llm"]

    db.ensure_session("s3")
    llm.fail_next = True
    pipe.execute_chat_messages(
        session_id="s3",
        engine="llm:local-gguf-default",
        text="hello",
        seed=1,
    )
    node = XCN_EveryPrompt(pipeline=pipe)
    needed = node.check_lazy_status(
        prompt="draft",
        engine="external",
        queue_mode="live",
        composer_state=json.dumps({"session_id": "s3"}),
        external_text=None,
    )
    assert "external_text" in needed


def test_remote_openai_api_skips_vram_lock_and_gguf_honors_interrupt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """R1-P1 #6 & #7: remote API without unload hook never acquires VRAM lock; GGUF subprocess stops on interrupt."""
    cfg = config.ConfigManager(data_dir=tmp_path / "data")
    lc = lifecycle.ModelLifecycleManager()
    engine = llm_engine.LLMEngine(config_manager=cfg, lifecycle=lc)

    # 1) Remote OpenAI API without post_unload_hook must run in parallel without acquiring VRAM lock
    in_flight = 0
    max_in_flight = 0
    gate = threading.Barrier(2, timeout=3.0)
    mu = threading.Lock()
    acquire_calls = []
    orig_acquire = lc.acquire
    monkeypatch.setattr(lc, "acquire", lambda *a, **kw: (acquire_calls.append(a), orig_acquire(*a, **kw))[1])

    def _fake_openai(*_a, **_kw):
        nonlocal in_flight, max_in_flight
        with mu:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
        gate.wait()
        with mu:
            in_flight -= 1
        return {"ok": True, "text": "remote ok", "model": "gpt", "used_vision": False}

    monkeypatch.setattr(engine, "_run_openai_api", _fake_openai)
    remote_profile = {"id": "remote-api", "provider": "openai_api", "post_unload_hook": "none"}

    results = []
    threads = [
        threading.Thread(
            target=lambda: results.append(
                engine.generate(user_text="hi", profile_override=remote_profile)
            )
        )
        for _ in range(2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert len(results) == 2
    assert max_in_flight == 2
    assert acquire_calls == []

    # 2) Managed llama-server checks interrupt flag and terminates process promptly
    fake_server = tmp_path / "slow_llama_server.py"
    fake_server.write_text("import time; time.sleep(30)\n", encoding="utf-8")
    fake_model = tmp_path / "x.gguf"
    fake_model.write_bytes(b"GGUF")
    monkeypatch.setenv("XCN_LLAMA_SERVER_PATH", str(fake_server))
    monkeypatch.setattr(engine, "_resolve_local_model_info", lambda *_a, **_kw: {"path": str(fake_model), "name": "x.gguf", "supports_vision": False})

    checks = {"n": 0}

    def _interrupt_after_two():
        checks["n"] += 1
        return checks["n"] >= 2

    monkeypatch.setattr(llm_engine, "_is_comfy_interrupted", _interrupt_after_two)

    t0 = time.monotonic()
    with pytest.raises(InterruptedError):
        engine._run_llama_server({"timeout_sec": 30}, "sys", "hi", [], [], 1)
    assert time.monotonic() - t0 < 5.0


def test_tag_dict_transient_oserror_preserves_existing_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """R1-P2 #11: transient OSError reading CSV aborts rebuild cleanly and keeps existing healthy index."""
    csv_dir = tmp_path / "csvs"
    csv_dir.mkdir()
    csv_file = csv_dir / "danbooru.csv"
    csv_file.write_text("1girl,0,500000,\nblue_hair,0,100000,\n", encoding="utf-8")

    cfg = config.ConfigManager(data_dir=tmp_path / "data")
    cfg.update({"paths": {"auto_discover_comfy_assets": False, "extra_tag_csv_dirs": [str(csv_dir)]}})
    td = TagDictionary(config_manager=cfg, index_db_path=tmp_path / "tag_index.db")
    res = td.ensure_built()
    assert res["count"] == 2

    # Simulate transient sharing violation during rebuild
    monkeypatch.setattr(TagDictionary, "_csv_encoding", staticmethod(lambda _p: (_ for _ in ()).throw(PermissionError("locked"))))
    with pytest.raises(OSError):
        td.rebuild()

    # Existing healthy index must remain intact!
    hits = td.search("blue_hair")
    assert any(h["name"] == "blue_hair" for h in hits)


def test_rest_guards_allow_run_star_focus_seed_and_config_validation(wired_backend):
    """R2-P1 #1, #2, #3, #5, #13, #14: permission matrix, seed validation, mask rejection & paths validation."""
    cfg = wired_backend["cfg"]
    db = wired_backend["db"]
    app = wired_backend["app"]

    writer = cfg.create_mcp_role(name="Writer", role_id="writer", allow_read_post=True, allow_map=False, allow_run=False)
    blind = cfg.create_mcp_role(name="Blind", role_id="blind", allow_read_post=False, allow_map=True, allow_run=True)
    writer_auth = {"Authorization": f"Bearer {writer['token']}"}
    blind_auth = {"Authorization": f"Bearer {blind['token']}"}

    db.ensure_session("room")
    host_msg = wired_backend["pipe"].execute_chat_messages(session_id="room", engine="direct", text="hi")["user_message"]

    async def run():
        async with TestClient(TestServer(app)) as client:
            # 1) Writer (allow_read_post=True, allow_run=False) can speak-only post, NOT trigger LLM/FN or retry
            r_speak = await client.post(f"{API}/sessions/room/messages", headers=writer_auth, json={"engine": "direct", "text": "note"})
            assert r_speak.status == 200
            r_proc = await client.post(f"{API}/sessions/room/messages", headers=writer_auth, json={"engine": "llm:local-gguf-default", "text": "run llm"})
            assert r_proc.status == 403
            r_turn_proc = await client.post(f"{API}/sessions/room/turns", headers=writer_auth, json={"engine": "llm:local-gguf-default", "text": "run llm"})
            assert r_turn_proc.status == 403
            r_retry = await client.post(f"{API}/messages/{host_msg['id']}/retry", headers=writer_auth, json={})
            assert r_retry.status == 403

            # 2) Star writes global prompt library -> host-only; focus snapshot_mode -> host-only
            r_star = await client.post(f"{API}/messages/{host_msg['id']}/star", headers=writer_auth, json={})
            assert r_star.status == 403
            r_tstar = await client.post(f"{API}/turns/{host_msg['id']}/star", headers=writer_auth, json={})
            assert r_tstar.status == 403
            r_focus_priv = await client.post(f"{API}/sessions/room/focus", headers=writer_auth, json={"snapshot_mode": "final_only"})
            assert r_focus_priv.status == 403

            # 3) Config GET respects allow_read_post
            r_cfg_blind = await client.get(f"{API}/config", headers=blind_auth)
            assert r_cfg_blind.status == 403

            # 4) Seed validated BEFORE mutating DB in DELETE message and PUT session
            r_del_bad_seed = await client.delete(f"{API}/messages/{host_msg['id']}", json={"seed": "not-an-int"})
            assert r_del_bad_seed.status == 400
            assert db.get_message(host_msg["id"]) is not None

            r_upd_bad_seed = await client.put(f"{API}/sessions/room", json={"title": "ShouldNotSave", "seed": "bad"})
            assert r_upd_bad_seed.status == 400
            assert db.get_session("room")["title"] != "ShouldNotSave"

            # 5) Config rejects unresolved "***" placeholders, string booleans, and invalid paths types
            r_mask = await client.post(f"{API}/config", json={"external_access": {"bearer_token": "***"}})
            assert r_mask.status == 400
            r_str_bool = await client.post(f"{API}/config", json={"external_access": {"allow_run": "false"}})
            assert r_str_bool.status == 400
            r_bad_paths = await client.post(f"{API}/config", json={"paths": {"extra_llm_dirs": "C:/not-a-list"}})
            assert r_bad_paths.status == 400
            r_role_str_bool = await client.put(f"{API}/mcp_roles/writer", json={"allow_run": "false"})
            assert r_role_str_bool.status == 400
            writer_now = next(r for r in cfg.list_mcp_roles() if r["id"] == "writer")
            assert writer_now["allow_run"] is False

            # 6) GET session with create=0 does not resurrect deleted session
            r_missing = await client.get(f"{API}/sessions/never_existed?create=0")
            assert r_missing.status == 404
            assert db.get_session("never_existed") is None

    asyncio.run(run())


def test_jinja_detect_context_replaces_existing_closing_suffix(tmp_path: Path):
    """R3-P2 #6: accepting completion inside existing {{ wc('hai') }} consumes the trailing ') }} suffix."""
    from tests.test_challenger_regressions import _bundle_ts, _run_node

    bundle = _bundle_ts(tmp_path, "frontend/src/lib/jinja-tokens.ts", "jinja_tokens.cjs")
    res = _run_node(
        bundle,
        """
        const text = "prefix {{ wc('hai') }} suffix";
        const caret = text.indexOf("hai") + 3;
        const m = mod.detectJinjaContext(text.slice(0, caret), text.slice(caret));
        const replaced = text.slice(0, m.replaceStart) + "{{ wc('hair_color') }}" + text.slice(m.replaceEnd);
        console.log(JSON.stringify({ match: m, replaced }));
        """,
        {},
    )
    assert res["match"]["mode"] == "wc_arg"
    assert res["match"]["query"] == "hai"
    assert res["replaced"] == "prefix {{ wc('hair_color') }} suffix"
