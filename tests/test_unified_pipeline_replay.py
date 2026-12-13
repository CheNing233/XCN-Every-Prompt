"""Tests for Unified O = F(I) Pipeline, QAAAAAA Migration, BaseProcessor Contracts,
Multi-Role Fan-out, Sequential Per-Bubble Lock Replay, 4-Layer Fallbacks, and Port Determinism."""

from __future__ import annotations

import io
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

import pytest
from PIL import Image

from xcn_every_prompt.config import ConfigManager
from xcn_every_prompt.database import PromptDatabase
from xcn_every_prompt.handoff import (
    build_session_snapshot,
    export_session_handoff_zip,
    import_session_handoff_zip,
    restore_session_snapshot,
)
from xcn_every_prompt.lifecycle import ModelLifecycleManager
from xcn_every_prompt.nodes import XCN_EveryPrompt
from xcn_every_prompt.pipeline import (
    AttachmentStore,
    PromptPipeline,
    ReplayContractError,
    compute_port_determinism,
    derive_seed,
)
from xcn_every_prompt.processors import (
    BaseProcessor,
    FnProcessor,
    LocalLLMProcessor,
    OpenAIAPIProcessor,
    PassiveMCPActor,
    ProcessInput,
    ProcessOutput,
    ProcessorSpec,
    SpeakOnlyProcessor,
    ToriiGateProcessor,
    WD14TaggerProcessor,
    resolve_processor,
)
from xcn_every_prompt.wildcards import WildcardEngine


def _png_bytes(size=(24, 24), color=(100, 140, 220)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeWD14:
    def __init__(self, lc: ModelLifecycleManager, tags_text: str = "1girl, march 7th, twintails") -> None:
        self.lc = lc
        self.tags_text = tags_text
        self.calls: List[List[str]] = []
        self.fail_next = False
        self.lc.register_unloader("wd14", lambda: None)

    def tag_images(self, images, overrides=None):
        self.calls.append([str(p) for p in images])
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("WD14 mock failure")
        return {"model": "wd-eva02-canary", "tags_text": self.tags_text}


class _FakeLLM:
    def __init__(self, lc: ModelLifecycleManager, *, vision: bool = True) -> None:
        self.lc = lc
        self.vision = vision
        self.calls: List[Dict[str, Any]] = []
        self.responses: List[Any] = []
        self.lc.register_unloader("llm", lambda: None)

    def profile_supports_vision(self, profile: Dict[str, Any]) -> bool:
        if "supports_vision" in profile:
            return bool(profile["supports_vision"])
        return self.vision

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
            "task": task,
            "profile_id": profile_id,
            "image_paths": list(image_paths or []),
            "history": list(history_messages or []),
            "custom_system_prompt": custom_system_prompt,
            "seed": seed,
        })
        if self.responses:
            nxt = self.responses.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            if callable(nxt):
                return nxt(self.calls[-1])
            return nxt
        return {
            "ok": True,
            "text": f"[{profile_id}|seed={seed}] {user_text}",
            "used_vision": bool(image_paths),
            "provider": "openai_api" if "api" in profile_id else "llama_cpp_subprocess",
            "model": f"mock-{profile_id}",
        }


def _make_env(tmp_path: Path, name: str = "env", *, vision: bool = True):
    from tests._llm_fixtures import seed_test_llm_profiles

    root = tmp_path / name
    cfg = ConfigManager(data_dir=root / "data")
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    seed_test_llm_profiles(cfg)
    db = PromptDatabase(root / "data" / "every_prompt.db")
    wc_dir = root / "wildcards"
    wc_dir.mkdir(parents=True, exist_ok=True)
    (wc_dir / "mood.txt").write_text("calm twilight\nneon rain\nsunny breeze\n", encoding="utf-8")
    cfg.update({"paths": {"extra_wildcard_dirs": [str(wc_dir)]}})
    wc = WildcardEngine(config_manager=cfg, index_dir=root / "idx")
    lc = ModelLifecycleManager()
    wd14 = _FakeWD14(lc)
    llm = _FakeLLM(lc, vision=vision)
    store = AttachmentStore(root / "att")
    pipe = PromptPipeline(
        config_manager=cfg,
        db=db,
        wildcards=wc,
        wd14=wd14,
        llm=llm,
        attachments=store,
    )
    return cfg, db, wc, lc, wd14, llm, store, pipe


# ---------------------------------------------------------------------------
# 1. QAAAAAA Migration & Backward Compatibility
# ---------------------------------------------------------------------------


def test_legacy_chat_turns_migration_folding_delete_handoff_and_final_only(tmp_path):
    db_path = tmp_path / "legacy_a" / "every_prompt.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    store_a = AttachmentStore(tmp_path / "legacy_a" / "att")
    att_req = store_a.save_bytes(_png_bytes(color=(200, 60, 60)), "req_ref.png")
    att_resp = store_a.save_bytes(_png_bytes(color=(60, 200, 120)), "resp_sheet.png")

    sid = "sess_legacy_mig"
    # Seed legacy SQLite database BEFORE PromptDatabase runs schema migration
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE chat_sessions (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            join_mode TEXT NOT NULL DEFAULT 'newline',
            append_latest INTEGER NOT NULL DEFAULT 0,
            assembly_json TEXT NOT NULL DEFAULT '[]',
            outputs_json TEXT NOT NULL DEFAULT '[]',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        CREATE TABLE chat_turns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            seq INTEGER NOT NULL,
            engine TEXT NOT NULL DEFAULT 'direct',
            model_used TEXT NOT NULL DEFAULT '',
            request_json TEXT NOT NULL DEFAULT '{}',
            response_text TEXT NOT NULL DEFAULT '',
            response_meta_json TEXT NOT NULL DEFAULT '{}',
            pinned_order INTEGER,
            starred INTEGER NOT NULL DEFAULT 0,
            muted_from_ctx INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        """
    )
    # Turn id=10 (template -> single user msg id=10)
    # Turn id=11 (llm -> user msg + agent msg id=11)
    # Turn id=12 (tagger -> user msg + agent msg id=12)
    outputs_seed = [
        {
            "id": "out_prompt",
            "name": "prompt",
            "kind": "string",
            "items": [
                {"id": "turn_10", "type": "turn", "turn_id": 10},
                {"id": "sep_1", "type": "separator", "sep_kind": "comma"},
                {
                    "id": "txt_excerpt",
                    "type": "text",
                    "label": "neon alley",
                    "content": "neon alley",
                    "source_turn_id": 11,
                    "source_seq": 2,
                    "source_role": "response",
                },
            ],
        },
        {
            "id": "out_img",
            "name": "sheet",
            "kind": "image",
            "source": "attachment",
            "filename": att_resp["filename"],
            "image_name": "resp_sheet.png",
            "turn_seq": 2,
            "turn_role": "response",
        },
    ]
    conn.execute(
        "INSERT INTO chat_sessions(id, title, join_mode, append_latest, assembly_json, outputs_json, created_at, updated_at) VALUES (?, ?, 'comma', 0, ?, ?, 1000.0, 1000.0)",
        (sid, "旧版迁移测试", json.dumps(outputs_seed[0]["items"]), json.dumps(outputs_seed)),
    )
    conn.execute(
        """
        INSERT INTO chat_turns(id, session_id, seq, engine, model_used, request_json, response_text, response_meta_json, pinned_order, starred, muted_from_ctx, created_at, updated_at)
        VALUES (10, ?, 1, 'template', 'template', ?, '1girl, cyberpunk', '{}', 1, 0, 0, 1001.0, 1001.0)
        """,
        (sid, json.dumps({"text": "1girl, cyberpunk", "raw_template": "1girl, cyberpunk", "rendered_text": "1girl, cyberpunk"})),
    )
    conn.execute(
        """
        INSERT INTO chat_turns(id, session_id, seq, engine, model_used, request_json, response_text, response_meta_json, pinned_order, starred, muted_from_ctx, created_at, updated_at)
        VALUES (11, ?, 2, 'llm:openai-compatible', 'openai_api:gpt-4o-mini', ?, 'neon alley, rain reflections', ?, NULL, 1, 0, 1002.0, 1002.0)
        """,
        (
            sid,
            json.dumps({"text": "润色夜景", "rendered_text": "润色夜景", "attachments": [att_req]}),
            json.dumps({"attachments": [att_resp], "used_vision": True}),
        ),
    )
    conn.execute(
        """
        INSERT INTO chat_turns(id, session_id, seq, engine, model_used, request_json, response_text, response_meta_json, pinned_order, starred, muted_from_ctx, created_at, updated_at)
        VALUES (12, ?, 3, 'tagger', 'wd-eva02', ?, 'solo, upper body, night', '{}', NULL, 0, 0, 1003.0, 1003.0)
        """,
        (sid, json.dumps({"text": "", "modality": "image", "attachments": [att_req]})),
    )
    conn.commit()
    conn.close()

    # Initialize PromptDatabase -> auto-migrates chat_turns -> chat_messages idempotently
    db = PromptDatabase(db_path)
    assert db.migrate_legacy_turns() == 0  # already migrated, strictly idempotent

    msgs = db.list_messages(sid)
    # Turn 10 (1 user) + Turn 11 (1 user + 1 agent) + Turn 12 (1 user + 1 agent) = 5 messages
    assert len(msgs) == 5
    assert [m["seq"] for m in msgs] == [1, 2, 3, 4, 5]

    by_id = {m["id"]: m for m in msgs}
    assert by_id[10]["kind"] == "user"
    assert by_id[10]["meta"]["legacy_turn_id"] == 10
    assert by_id[11]["kind"] == "agent"
    assert by_id[11]["meta"]["legacy_turn_id"] == 11
    assert by_id[11]["starred"] is True
    assert by_id[11]["attachments"][0]["filename"] == att_resp["filename"]
    assert by_id[12]["kind"] == "agent"
    assert by_id[12]["meta"]["legacy_turn_id"] == 12
    assert by_id[by_id[12]["reply_to"]]["kind"] == "user"

    # Existing outputs_json pins & highlight source_turn_id keep resolving seamlessly!
    turns = db.list_turns(sid)
    assert len(turns) == 3
    assert [(t["id"], t["seq"]) for t in turns] == [(10, 1), (11, 2), (12, 3)]

    cfg_a = ConfigManager(data_dir=tmp_path / "legacy_a" / "cfg")
    cfg_a.update({"paths": {"auto_discover_comfy_assets": False}})
    wc_a = WildcardEngine(config_manager=cfg_a, index_dir=tmp_path / "legacy_a" / "idx")
    pipe_a = PromptPipeline(config_manager=cfg_a, db=db, wildcards=wc_a, attachments=store_a)
    asm = pipe_a.assemble_session_output(sid)
    assert asm["prompt"] == "1girl, cyberpunk, neon alley"
    assert asm["outputs"][1]["filename"] == att_resp["filename"]

    # Snapshot + restore roundtrip + .xcn-session.zip roundtrip
    snap = build_session_snapshot(pipe_a, sid)
    assert len(snap["messages"]) == 5
    assert len(snap["turns"]) == 3
    # Same machine restore matches without forking
    assert restore_session_snapshot(pipe_a, snap)["action"] == "matched"

    zip_bytes, _ = export_session_handoff_zip(pipe_a, sid)
    _, db_b, _, _, _, _, _, pipe_b = _make_env(tmp_path, "legacy_b")
    imp = import_session_handoff_zip(pipe_b, zip_bytes)
    assert imp["stats"]["messages_imported"] == 5
    assert imp["stats"]["turns_imported"] == 3
    assert imp["stats"]["attachments_imported"] == 2
    assert pipe_b.assemble_session_output(imp["session_id"])["prompt"] == "1girl, cyberpunk, neon alley"

    # final_only scrub on node execute
    node_a = XCN_EveryPrompt(pipeline=pipe_a)
    state_final = json.dumps({"session_id": sid, "snapshot_mode": "final_only"})
    pgraph = {"7": {"class_type": "XCN_EveryPrompt", "inputs": {"prompt": "raw secret", "composer_state": state_final}}}
    node_a.execute(
        prompt="raw secret",
        engine="direct",
        llm_task="auto",
        queue_mode="frozen",
        seed=0,
        auto_archive=False,
        composer_state=state_final,
        _xcn_prompt_graph=pgraph,
        _xcn_unique_id="7",
    )
    scrubbed = json.loads(pgraph["7"]["inputs"]["composer_state"])
    assert pgraph["7"]["inputs"]["prompt"] == ""
    assert "session_id" not in scrubbed
    assert "messages" not in scrubbed
    assert "turns" not in scrubbed
    assert scrubbed["final_snapshot"]["prompt"] == "1girl, cyberpunk, neon alley"

    # delete_turn(12) deletes paired (user, agent) cleanly without leaving orphaned user bubble or renumbering remaining seqs
    assert db.delete_turn(12) is True
    remaining = db.list_messages(sid)
    assert [m["id"] for m in remaining] == [10, by_id[11]["reply_to"], 11]
    assert [m["seq"] for m in remaining] == [1, 2, 3]


# ---------------------------------------------------------------------------
# 2. BaseProcessor & ProcessorSpec 4-Axis Contracts
# ---------------------------------------------------------------------------


def test_processor_spec_four_axis_contracts_and_subclasses(tmp_path):
    cfg, db, _, lc, wd14, llm, _, pipe = _make_env(tmp_path, "proc_contracts")
    cfg.update({
        "llm": {
            "profiles": [
                {
                    "id": "local-gguf-default",
                    "name": "Local GGUF",
                    "provider": "llama_cpp_subprocess",
                    "supports_vision": False,
                },
                {
                    "id": "toriigate-local",
                    "name": "ToriiGate v1.1",
                    "provider": "llama_cpp_subprocess",
                    "model": "ToriiGate-v1.1",
                    "supports_vision": True,
                },
                {
                    "id": "openai-compatible",
                    "name": "OpenAI API",
                    "provider": "openai_api",
                    "model": "gpt-4o-mini",
                    "supports_vision": True,
                },
            ]
        }
    })

    # SpeakOnlyProcessor
    p_speak = resolve_processor("direct", cfg, wd14=wd14, llm=llm, db=db)
    assert isinstance(p_speak, SpeakOnlyProcessor)
    assert isinstance(p_speak, BaseProcessor)
    assert p_speak.spec.badge_protocol == "LOCAL"
    assert p_speak.spec.context_policy == "single_turn"
    assert p_speak.spec.invocation == "active"
    assert p_speak.spec.replayable is True
    assert p_speak.spec.output_modalities == ("text",)

    # FnProcessor (fn:tag_cleanup & fn:extract_tags)
    p_clean = resolve_processor("fn:tag_cleanup", cfg, db=db)
    assert isinstance(p_clean, FnProcessor)
    assert p_clean.spec.badge_protocol == "FN"
    assert p_clean.spec.text_input == "required"
    assert p_clean.spec.image_input == "none"
    assert p_clean.spec.context_policy == "single_turn"
    assert p_clean.spec.invocation == "active"
    out_clean = p_clean.run(
        ProcessInput(rendered_text="1girl, censored, uncensored, 1girl, solo")
    )
    assert "uncensored" in out_clean.text
    assert "censored" not in [t.strip() for t in out_clean.text.split(",")]
    assert out_clean.text.count("1girl") == 1

    p_extract = resolve_processor("fn:extract_tags", cfg, db=db)
    assert isinstance(p_extract, FnProcessor)
    out_extract = p_extract.run(
        ProcessInput(
            rendered_text=(
                "<think>internal reasoning</think>\n"
                "Here are the tags:\n"
                "Tags: 1girl, @omone_hokoma_agm, (silver_hair:1.2), 1girl\n"
                "She stands on a quiet rooftop watching the sunset over the city."
            )
        )
    )
    assert "@omone_hokoma_agm" in out_extract.text
    assert "(silver_hair:1.2)" in out_extract.text
    assert "internal reasoning" not in out_extract.text
    assert "watching the sunset" not in out_extract.text
    assert out_extract.text.count("1girl") == 1

    # WD14TaggerProcessor
    p_wd14 = resolve_processor("tagger", cfg, wd14=wd14, llm=llm, db=db)
    assert isinstance(p_wd14, WD14TaggerProcessor)
    assert p_wd14.spec.text_input == "none"
    assert p_wd14.spec.image_input == "required"
    assert p_wd14.spec.image_cardinality == "merge_all"
    assert p_wd14.spec.context_policy == "single_turn"
    assert p_wd14.is_local_heavy() is True

    # ToriiGateProcessor (forced single_turn lock)
    p_torii = resolve_processor("llm:toriigate-local", cfg, wd14=wd14, llm=llm, db=db)
    assert isinstance(p_torii, ToriiGateProcessor)
    assert p_torii.spec.context_policy == "single_turn"
    assert p_torii.spec.image_cardinality == "take_first"

    # Seed multi-turn history, then call ToriiGate with use_context=True AND {{ msg(1) }} / {{ latest }}
    sid = "sess_torii_single"
    pipe.execute_chat_messages(session_id=sid, engine="direct", text="first_prompt_alpha")
    pipe.execute_chat_messages(session_id=sid, engine="direct", text="second_prompt_beta")
    res_torii = pipe.execute_chat_messages(
        session_id=sid,
        engine="llm:toriigate-local",
        text="combine {{ msg(1) }} + {{ latest }}",
        use_context=True,
    )
    assert llm.calls[-1]["history"] == []  # single_turn lock ignores multi-turn history!
    assert "first_prompt_alpha" in llm.calls[-1]["user_text"]
    assert "second_prompt_beta" in llm.calls[-1]["user_text"]
    assert res_torii["agent_messages"][0]["meta"]["use_context"] is False

    # LocalLLMProcessor & OpenAIAPIProcessor
    p_local = resolve_processor("llm:local-gguf-default", cfg, llm=llm)
    assert isinstance(p_local, LocalLLMProcessor)
    assert p_local.spec.context_policy == "multi_turn"
    assert p_local.spec.image_input == "none"
    assert p_local.is_local_heavy() is True

    p_api = resolve_processor("llm:openai-compatible", cfg, llm=llm)
    assert isinstance(p_api, OpenAIAPIProcessor)
    assert p_api.spec.badge_protocol == "API"
    assert p_api.spec.context_policy == "multi_turn"
    assert p_api.is_local_heavy() is False

    # PassiveMCPActor
    p_mcp = resolve_processor("mcp:Antigravity", cfg)
    assert isinstance(p_mcp, PassiveMCPActor)
    assert p_mcp.spec.invocation == "passive"
    assert p_mcp.spec.replayable is False
    with pytest.raises(RuntimeError):
        p_mcp.run(ProcessInput())
    with pytest.raises(ValueError, match="被动外部角色"):
        pipe.execute_chat_messages(session_id=sid, engines=["mcp:Antigravity"], text="hi")


# ---------------------------------------------------------------------------
# 3. Multi-Role Fan-out, [actor_name] Context Prefixing, Relay & Unlock Guard
# ---------------------------------------------------------------------------


def test_multirole_fanout_partial_success_actor_prefix_relay_and_unlock_guard(tmp_path):
    cfg, db, _, lc, wd14, llm, store, pipe = _make_env(tmp_path, "fanout")
    sid = "sess_fanout"
    db.create_prompt(title="HeroBase", content="1girl, silver hair", kind="full")

    # 1) Single Render + Fan-out across local LLM, API LLM, and fn:extract_tags
    res = pipe.execute_chat_messages(
        session_id=sid,
        engines=["llm:local-gguf-default", "llm:openai-compatible", "fn:extract_tags"],
        text="{{ preset('HeroBase') }}, {{ wc('mood') }}",
        seed=42,
    )
    assert res["user_message"]["kind"] == "user"
    rendered_q = res["user_message"]["rendered_text"]
    assert rendered_q.startswith("1girl, silver hair, ")
    assert len(res["agent_messages"]) == 3
    assert all(m["reply_to"] == res["user_message"]["id"] for m in res["agent_messages"])
    assert all(m["rendered_text"] == rendered_q for m in res["agent_messages"])
    assert len(llm.calls) == 2
    assert llm.calls[0]["user_text"] == rendered_q
    assert llm.calls[1]["user_text"] == rendered_q

    # 2) Partial success: WD14 fails (0 images -> MISSING_IMAGE) while fn:tag_cleanup succeeds
    res_partial = pipe.execute_chat_messages(
        session_id=sid,
        engines=["tagger", "fn:tag_cleanup"],
        text="1girl, censored, 1girl, rooftop",
        seed=7,
    )
    assert len(res_partial["errors"]) == 1
    assert res_partial["errors"][0]["code"] == "MISSING_IMAGE"
    err_msg = next(m for m in res_partial["agent_messages"] if (m.get("meta") or {}).get("status") == "error")
    ok_msg = next(m for m in res_partial["agent_messages"] if (m.get("meta") or {}).get("status") == "ok")
    assert err_msg["locked"] is False
    assert ok_msg["locked"] is True
    assert "censored" not in ok_msg["text"]

    # 3) Empty-text relay when history exists (skips creating empty user bubble)
    res_relay = pipe.execute_chat_messages(
        session_id=sid,
        engines=["llm:openai-compatible"],
        text="",
        use_context=True,
    )
    assert res_relay["user_message"] is None
    assert len(res_relay["agent_messages"]) == 1

    # 4) [actor_name] context prefixing skips muted & error messages
    hist_msgs, ctx_seqs = pipe.build_llm_context_messages(sid, use_context=True)
    assert err_msg["seq"] not in ctx_seqs
    assistant_msgs = [h["content"] for h in hist_msgs if h["role"] == "assistant"]
    assert any(c.startswith("[Local GGUF") for c in assistant_msgs)
    assert any(c.startswith("[OpenAI / Remote API]") for c in assistant_msgs)
    assert any(c.startswith("[标签清洗去重]") for c in assistant_msgs)

    # 5) update_message rejects unlocking replayable=False or edited=True
    mcp_msg = db.add_message(
        session_id=sid,
        kind="agent",
        actor={"id": "mcp:codex", "name": "Codex", "origin": "external", "protocol": "MCP"},
        text="external asset",
        locked=True,
        meta={"replayable": False},
    )
    with pytest.raises(ValueError, match="不可重放"):
        db.update_message(mcp_msg["id"], {"locked": False})

    db.update_message(ok_msg["id"], {"text": "manually edited tags"})
    edited_msg = db.get_message(ok_msg["id"])
    assert edited_msg["meta"]["edited"] is True
    assert edited_msg["locked"] is True
    with pytest.raises(ValueError, match="人工编辑"):
        db.update_message(ok_msg["id"], {"locked": False})


# ---------------------------------------------------------------------------
# 4. Sequential Per-Bubble Lock Replay, 4-Way Precedence, Lazy & IS_CHANGED
# ---------------------------------------------------------------------------


def test_sequential_replay_locks_dependencies_lazy_precedence_and_is_changed(tmp_path):
    cfg, db, wc, lc, wd14, llm, store, pipe = _make_env(tmp_path, "replay_seq")
    sid = "sess_replay"

    # derive_seed determinism
    s1_a = derive_seed(100, 1)
    s1_b = derive_seed(100, 1)
    s2 = derive_seed(100, 2)
    assert s1_a == s1_b
    assert isinstance(s1_a, int) and 0 <= s1_a <= 0x7FFFFFFF
    assert s1_a != s2

    # Build #1 (user SpeakOnly with wc), #2 (agent LLM depending on #1), #3 (locked downstream depending on #1)
    r1 = pipe.execute_chat_messages(session_id=sid, engine="direct", text="1girl, {{ wc('mood') }}", seed=1)
    m1 = r1["user_message"]
    assert m1["locked"] is True  # new bubbles locked by default!

    r2 = pipe.execute_chat_messages(
        session_id=sid,
        engine="llm:local-gguf-default",
        text="refine",
        input_binding={"text_from": {"type": "message", "message_id": m1["id"], "seq": m1["seq"]}},
        seed=1,
    )
    m2_user = r2["user_message"]
    m2_agent = r2["agent_messages"][0]
    assert m2_agent["locked"] is True

    r3 = pipe.execute_chat_messages(
        session_id=sid,
        engine="fn:tag_cleanup",
        text="reuse",
        input_binding={"text_from": {"type": "message", "message_id": m1["id"], "seq": m1["seq"]}},
        seed=1,
    )
    m3_agent = r3["agent_messages"][0]
    assert m3_agent["locked"] is True

    db.update_session(
        sid,
        {
            "outputs": [
                {"id": "out_prompt", "name": "prompt", "kind": "string", "items": [{"id": f"msg_{m2_agent['id']}", "type": "message", "message_id": m2_agent["id"]}]}
            ]
        },
    )

    node = XCN_EveryPrompt(pipeline=pipe)
    state_json = json.dumps({"session_id": sid})

    # All locked: check_lazy_status skips upstream (returns []) even if queue_mode="frozen"
    assert node.check_lazy_status(prompt="", engine="direct", queue_mode="frozen", composer_state=state_json, image=None, external_text=None) == []

    # Precedence (4): all locked & frozen -> 0ms assemble
    llm_before = len(llm.calls)
    res_frozen = pipe.run_node_queue(queue_mode="frozen", seed=999, composer_state=state_json)
    assert res_frozen["engine_used"] == "frozen"
    assert len(llm.calls) == llm_before

    # Unlock #1 (user) and #4 (m2_agent), keep #5 (m3_agent) locked -> replay #1 & #4, skip #5 with dependency_notices
    db.update_message(m1["id"], {"locked": False})
    db.update_message(m2_agent["id"], {"locked": False})

    # Precedence (2): unlocked replayable steps take priority over queue_mode="frozen"!
    res_replay = pipe.run_node_queue(queue_mode="frozen", seed=777, composer_state=state_json)
    assert res_replay["engine_used"] == "replay"
    assert res_replay["replayed_seqs"] == [m1["seq"], m2_agent["seq"]]
    assert m3_agent["id"] in res_replay["dependency_notices"]
    assert m1["seq"] in res_replay["dependency_notices"][m3_agent["id"]]
    assert f"seed={derive_seed(777, m2_agent['seq'])}" in res_replay["prompt"]
    assert len(llm.calls) == llm_before + 1
    # Replayed steps must remain unlocked and NOT be misclassified as manually edited!
    assert db.get_message(m1["id"])["locked"] is False
    assert not db.get_message(m1["id"])["meta"].get("edited")
    assert db.get_message(m2_agent["id"])["locked"] is False
    assert not db.get_message(m2_agent["id"])["meta"].get("edited")

    # check_lazy_status pulls external_text when unlocked user uses {{ external }}
    u_ext = db.add_message(
        session_id=sid,
        kind="user",
        actor=db.get_message(m1["id"])["actor"],
        raw_text="1girl, {{ external }}",
        rendered_text="1girl",
        text="1girl",
        locked=False,
        meta={"engine": "direct", "replayable": True},
    )
    assert node.check_lazy_status(composer_state=state_json, external_text=None, image=None) == ["external_text"]
    db.delete_message(u_ext["id"])

    # Execute ComfyUI node -> persists run_snapshots
    exec_out = node.execute(
        prompt="",
        engine="direct",
        llm_task="auto",
        queue_mode="frozen",
        seed=888,
        auto_archive=True,
        composer_state=state_json,
    )
    snaps = db.list_run_snapshots(sid)
    assert len(snaps) >= 1
    assert snaps[0]["seed"] == 888
    assert snaps[0]["replayed_seqs"] == [m1["seq"], m2_agent["seq"]]
    assert "ui" in exec_out and exec_out["ui"]["replayed_seqs"] == [[m1["seq"], m2_agent["seq"]]]

    # Precedence (3): 0 unlocked replayable + queue_mode="live" -> legacy append one turn
    db.lock_all_messages(sid)
    res_live = pipe.run_node_queue(prompt="new live turn", engine="direct", queue_mode="live", seed=12, composer_state=state_json)
    assert res_live["turn"] is not None
    assert res_live["turn"]["response_text"] == "new live turn"

    # Precedence (1): pure final_only snapshot -> 0ms returns final_snapshot
    pure_state = json.dumps({
        "snapshot_mode": "final_only",
        "final_snapshot": {"prompt": "PURE_FINAL_OK", "negative": "", "raw_prompt": "PURE_FINAL_OK"},
    })
    res_pure = pipe.run_node_queue(queue_mode="live", seed=1, composer_state=pure_state)
    assert res_pure["engine_used"] == "final_only"
    assert res_pure["prompt"] == "PURE_FINAL_OK"

    # XCN_EveryPrompt.IS_CHANGED invalidates on lock toggle, input_binding, and replay_config
    import xcn_every_prompt.config as cfg_mod
    import xcn_every_prompt.database as db_mod
    import xcn_every_prompt.pipeline as pipe_mod

    saved = (cfg_mod._default_config_manager, db_mod._default_db, pipe_mod._default_pipeline)
    try:
        cfg_mod._default_config_manager = cfg
        db_mod._default_db = db
        pipe_mod._default_pipeline = pipe

        sig_0 = XCN_EveryPrompt.IS_CHANGED(composer_state=state_json, seed=1)
        db.update_message(m2_agent["id"], {"locked": False})
        sig_1 = XCN_EveryPrompt.IS_CHANGED(composer_state=state_json, seed=1)
        assert sig_1 != sig_0

        db.update_message(m2_agent["id"], {"input_binding": {"text_from": {"type": "external"}}})
        sig_2 = XCN_EveryPrompt.IS_CHANGED(composer_state=state_json, seed=1)
        assert sig_2 != sig_1

        db.update_session(sid, {"replay_config": {"default_fallback_policy": "fallback_to_cache"}})
        sig_3 = XCN_EveryPrompt.IS_CHANGED(composer_state=state_json, seed=1)
        assert sig_3 != sig_2
    finally:
        cfg_mod._default_config_manager, db_mod._default_db, pipe_mod._default_pipeline = saved


# ---------------------------------------------------------------------------
# 5. 4-Layer Upstream/Downstream Fallbacks & Retries
# ---------------------------------------------------------------------------


def test_four_layer_cardinality_output_guard_fallback_and_retries(tmp_path):
    cfg, db, _, lc, wd14, llm, store, pipe = _make_env(tmp_path, "fallback_layers")
    cfg.update({
        "llm": {
            "profiles": [
                {"id": "openai-compatible", "name": "OpenAI API", "provider": "openai_api", "model": "gpt-4o", "supports_vision": True},
                {"id": "toriigate-api", "name": "ToriiGate API", "provider": "openai_api", "model": "ToriiGate", "supports_vision": True},
            ]
        }
    })

    img_paths = []
    atts = []
    for idx in range(4):
        att = store.save_bytes(_png_bytes(color=(idx * 40, 100, 180)), f"view_{idx}.png")
        atts.append(att)
        p = store.resolve_safe(att["filename"])
        assert p is not None
        img_paths.append(p)

    # Layer 1: merge_all with max_images cap
    p_merge, a_merge, notice_merge = pipe._adapt_images_for_processor(
        img_paths, atts, resolve_processor("tagger", cfg).spec, cardinality="merge_all", max_images=2
    )
    assert len(p_merge) == 2
    assert "max_images=2" in notice_merge

    # Layer 1: take_first & take_last
    p_first, _, notice_first = pipe._adapt_images_for_processor(
        img_paths, atts, resolve_processor("llm:toriigate-api", cfg, llm=llm).spec, cardinality="take_first"
    )
    assert p_first == [img_paths[0]]
    assert "take_first" in notice_first

    p_last, _, notice_last = pipe._adapt_images_for_processor(
        img_paths, atts, resolve_processor("llm:toriigate-api", cfg, llm=llm).spec, cardinality="take_last"
    )
    assert p_last == [img_paths[-1]]
    assert "take_last" in notice_last

    # Layer 1: strict_one (> 1 image -> IMAGE_CARDINALITY_MISMATCH)
    with pytest.raises(ReplayContractError) as exc_strict:
        pipe._adapt_images_for_processor(
            img_paths, atts, resolve_processor("llm:openai-compatible", cfg, llm=llm).spec, cardinality="strict_one"
        )
    assert exc_strict.value.diagnostic["code"] == "IMAGE_CARDINALITY_MISMATCH"

    # Layer 1: 0 images -> MISSING_IMAGE even on optional explicit_images_bound=True
    with pytest.raises(ReplayContractError) as exc_miss:
        pipe._adapt_images_for_processor(
            [], [], resolve_processor("llm:openai-compatible", cfg, llm=llm).spec, cardinality="merge_all", explicit_images_bound=True
        )
    assert exc_miss.value.diagnostic["code"] == "MISSING_IMAGE"

    # Layer 2: Output Guard checks
    spec_text = resolve_processor("llm:openai-compatible", cfg, llm=llm).spec
    with pytest.raises(ReplayContractError) as exc_refusal:
        pipe._check_output_guard(spec_text, ProcessOutput(text="I'm sorry, but I cannot assist with that request."))
    assert exc_refusal.value.diagnostic["code"] == "INVALID_OUTPUT"

    with pytest.raises(ReplayContractError) as exc_empty:
        pipe._check_output_guard(spec_text, ProcessOutput(text="   "))
    assert exc_empty.value.diagnostic["code"] == "INVALID_OUTPUT"

    # Output Guard must NOT fail image-only user messages
    pipe._check_output_guard(
        SpeakOnlyProcessor().spec,
        ProcessOutput(text="", attachments=[atts[0]]),
        is_image_only_user=True,
    )

    # Output Guard requires image when requires_image_downstream=True
    with pytest.raises(ReplayContractError) as exc_down_img:
        pipe._check_output_guard(spec_text, ProcessOutput(text="ok", attachments=[]), requires_image_downstream=True)
    assert exc_down_img.value.diagnostic["code"] == "MISSING_IMAGE"

    # Layer 3: fail_fast vs fallback_to_cache preserving last_good_cache
    sid = "sess_fb"
    r1 = pipe.execute_chat_messages(session_id=sid, engine="llm:openai-compatible", text="good prompt")
    agent_msg = r1["agent_messages"][0]
    good_text = agent_msg["text"]
    db.update_message(agent_msg["id"], {"locked": False, "fallback_policy": "fail_fast"})

    # Cause refusal -> fail_fast aborts & preserves last_good_cache
    llm.responses.append({"ok": True, "text": "I'm sorry, I cannot comply with this.", "provider": "openai_api", "model": "gpt-4o"})
    with pytest.raises(ReplayContractError) as exc_ff:
        pipe.replay_session_pipeline(sid, seed=10)
    assert exc_ff.value.diagnostic["code"] == "INVALID_OUTPUT"
    after_ff = db.get_message(agent_msg["id"])
    assert after_ff["meta"]["status"] == "error"
    assert after_ff["meta"]["last_good_cache"]["text"] == good_text

    # Switch to fallback_to_cache -> restores good_text, sets fallback_used=True and notice
    db.update_message(agent_msg["id"], {"fallback_policy": "fallback_to_cache"})
    llm.responses.append({"ok": True, "text": "", "provider": "openai_api", "model": "gpt-4o"})
    fb_res = pipe.replay_session_pipeline(sid, seed=11)
    assert fb_res["fallback_seqs"] == [agent_msg["seq"]]
    after_fb = db.get_message(agent_msg["id"])
    assert after_fb["text"] == good_text
    assert after_fb["meta"]["fallback_used"] is True
    assert "已回退缓存" in after_fb["meta"]["notice"]

    # Layer 4: bounded retries (0..2) on OpenAIAPIProcessor transient errors
    db.update_message(agent_msg["id"], {"fallback_policy": "fail_fast", "max_retries": 2})
    llm.responses.extend([
        RuntimeError("HTTP 503 Service Unavailable"),
        TimeoutError("Request timed out"),
        {"ok": True, "text": "recovered_after_2_retries", "provider": "openai_api", "model": "gpt-4o"},
    ])
    retry_res = pipe.replay_session_pipeline(sid, seed=12)
    assert retry_res["replayed_seqs"] == [agent_msg["seq"]]
    after_retry = db.get_message(agent_msg["id"])
    assert after_retry["text"] == "recovered_after_2_retries"
    assert after_retry["meta"]["retry_count"] == 2


# ---------------------------------------------------------------------------
# 6. compute_port_determinism
# ---------------------------------------------------------------------------


def test_compute_port_determinism_fixed_wired_and_replay(tmp_path):
    _, db, _, _, _, _, store, pipe = _make_env(tmp_path, "det_ports")
    sid = "sess_det"
    att = store.save_bytes(_png_bytes(), "det.png")

    r1 = pipe.execute_chat_messages(session_id=sid, engine="direct", text="first")
    m1 = r1["user_message"]
    r2 = pipe.execute_chat_messages(session_id=sid, engine="direct", text="second")
    m2 = r2["user_message"]

    # Unlock m1, keep m2 locked
    db.update_message(m1["id"], {"locked": False})
    msgs = db.list_messages(sid)

    outputs = [
        {"id": "out_fixed", "name": "fixed_str", "kind": "string", "items": [{"id": f"msg_{m2['id']}", "type": "message", "message_id": m2["id"]}]},
        {"id": "out_wired", "name": "wired_str", "kind": "string", "items": [{"id": "ext_1", "type": "external", "label": "ext"}]},
        {"id": "out_replay_msg", "name": "replay_str", "kind": "string", "items": [{"id": "txt_ref", "type": "text", "label": "ref", "content": "{{ msg(1) }}"}]},
        {"id": "out_img_fixed", "name": "img_fixed", "kind": "image", "source": "attachment", "filename": att["filename"]},
        {"id": "out_img_wired", "name": "img_wired", "kind": "image", "source": "wired"},
    ]
    det = compute_port_determinism(outputs, msgs)
    assert [d["status"] for d in det] == ["fixed", "wired", "replay", "fixed", "wired"]
    assert det[2]["affected_seqs"] == [1]
    assert det[1]["uses_wired"] is True
    assert det[4]["uses_wired"] is True


# ---------------------------------------------------------------------------
# 7. Targeted M1 & Codex Regressions
# ---------------------------------------------------------------------------


def test_consecutive_replays_seed_64bit_msg_remap_legacy_delete_and_strict_one_cache(tmp_path):
    cfg, db, _, lc, wd14, llm, store, pipe = _make_env(tmp_path, "targeted_reg")
    cfg.update({
        "llm": {
            "profiles": [
                {"id": "openai-compatible", "name": "OpenAI API", "provider": "openai_api", "model": "gpt-4o", "supports_vision": True},
            ]
        }
    })

    # 1) Two consecutive replays with different seeds keep locked=False and edited=False
    sid_rep = "sess_two_replays"
    r1 = pipe.execute_chat_messages(session_id=sid_rep, engine="direct", text="1girl, {{ pick('a', 'b', 'c', 'd') }}", seed=1)
    u1 = r1["user_message"]
    r2 = pipe.execute_chat_messages(session_id=sid_rep, engine="llm:openai-compatible", text="polish", seed=1)
    a2 = r2["agent_messages"][0]
    db.update_message(u1["id"], {"locked": False})
    db.update_message(a2["id"], {"locked": False})

    rep1 = pipe.replay_session_pipeline(sid_rep, seed=101)
    rep2 = pipe.replay_session_pipeline(sid_rep, seed=202)
    assert rep1["replayed_seqs"] == [u1["seq"], a2["seq"]]
    assert rep2["replayed_seqs"] == [u1["seq"], a2["seq"]]
    for mid in (u1["id"], a2["id"]):
        msg_after = db.get_message(mid)
        assert msg_after["locked"] is False
        assert not msg_after["meta"].get("edited")

    # 2) XCN_EveryPrompt.execute(..., seed=2**63, auto_archive=True) succeeds without SQLite OverflowError
    node = XCN_EveryPrompt(pipeline=pipe)
    big_seed = 2**63
    out_big = node.execute(
        prompt="",
        engine="direct",
        llm_task="auto",
        queue_mode="frozen",
        seed=big_seed,
        auto_archive=True,
        composer_state=json.dumps({"session_id": sid_rep}),
    )
    assert out_big["result"][0]
    snaps = db.list_run_snapshots(sid_rep)
    assert len(snaps) >= 1
    assert snaps[0]["seed"] == big_seed
    hist_items = db.list_history(limit=10)
    assert any(h["seed"] == big_seed for h in hist_items)

    # 3) delete_turn on legacy turn + db.migrate_legacy_turns() does NOT resurrect deleted turn;
    #    delete_turn on MCP reply does NOT delete parent user message
    leg_db_path = tmp_path / "leg_no_resurrect" / "every_prompt.db"
    leg_db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(leg_db_path))
    conn.executescript(
        """
        CREATE TABLE chat_sessions (
            id TEXT PRIMARY KEY, title TEXT NOT NULL, join_mode TEXT NOT NULL DEFAULT 'newline',
            append_latest INTEGER NOT NULL DEFAULT 0, assembly_json TEXT NOT NULL DEFAULT '[]',
            outputs_json TEXT NOT NULL DEFAULT '[]', created_at REAL NOT NULL, updated_at REAL NOT NULL
        );
        CREATE TABLE chat_turns (
            id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, seq INTEGER NOT NULL,
            engine TEXT NOT NULL DEFAULT 'direct', model_used TEXT NOT NULL DEFAULT '',
            request_json TEXT NOT NULL DEFAULT '{}', response_text TEXT NOT NULL DEFAULT '',
            response_meta_json TEXT NOT NULL DEFAULT '{}', pinned_order INTEGER,
            starred INTEGER NOT NULL DEFAULT 0, muted_from_ctx INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL, updated_at REAL NOT NULL
        );
        """
    )
    conn.execute("INSERT INTO chat_sessions VALUES ('s_leg', 'Legacy', 'newline', 0, '[]', '[]', 1.0, 1.0)")
    conn.execute(
        "INSERT INTO chat_turns VALUES (1, 's_leg', 1, 'template', 'template', '{\"text\":\"keep me\"}', 'keep me', '{}', NULL, 0, 0, 1.0, 1.0)"
    )
    conn.execute(
        "INSERT INTO chat_turns VALUES (2, 's_leg', 2, 'template', 'template', '{\"text\":\"delete me\"}', 'delete me', '{}', NULL, 0, 0, 2.0, 2.0)"
    )
    conn.commit()
    conn.close()

    leg_db = PromptDatabase(leg_db_path)
    assert len(leg_db.list_messages("s_leg")) == 2
    assert leg_db.delete_turn(2) is True
    assert leg_db.migrate_legacy_turns() == 0
    assert [m["id"] for m in leg_db.list_messages("s_leg")] == [1]

    # MCP reply referencing user via reply_to: delete_turn(mcp_reply) preserves parent user!
    u_parent = leg_db.add_message(
        session_id="s_leg",
        kind="user",
        actor=leg_db._default_user_actor(),
        raw_text="user prompt",
        rendered_text="user prompt",
        text="user prompt",
    )
    mcp_reply = leg_db.add_message(
        session_id="s_leg",
        kind="agent",
        actor={"id": "mcp:ext", "name": "External AI", "origin": "external", "protocol": "MCP"},
        text="external reply",
        reply_to=u_parent["id"],
        meta={"replayable": False},
    )
    assert leg_db.delete_turn(mcp_reply["id"]) is True
    assert leg_db.get_message(u_parent["id"]) is not None

    # 4) Deleting #2 then ZIP export/import remaps {{ msg(3) }} -> {{ msg(2) }}
    sid_remap = "sess_msg_remap"
    m_1 = pipe.execute_chat_messages(session_id=sid_remap, engine="direct", text="msg_one")["user_message"]
    m_2 = pipe.execute_chat_messages(session_id=sid_remap, engine="direct", text="msg_two_deleted")["user_message"]
    m_3 = pipe.execute_chat_messages(session_id=sid_remap, engine="direct", text="msg_three_kept")["user_message"]
    m_4 = pipe.execute_chat_messages(session_id=sid_remap, engine="direct", text="ref={{ msg(3) }}")["user_message"]
    assert m_3["seq"] == 3 and m_4["seq"] == 4
    db.delete_message(m_2["id"])
    db.update_session(
        sid_remap,
        {
            "outputs": [
                {
                    "id": "out_prompt",
                    "name": "prompt",
                    "kind": "string",
                    "items": [{"id": "txt_ref", "type": "text", "label": "ref", "content": "{{ msg(3) }}"}],
                }
            ]
        },
    )
    zip_bytes, _ = export_session_handoff_zip(pipe, sid_remap)
    _, db_imp, _, _, _, _, _, pipe_imp = _make_env(tmp_path, "targeted_imp")
    imp = import_session_handoff_zip(pipe_imp, zip_bytes)
    imp_msgs = db_imp.list_messages(imp["session_id"])
    assert [m["seq"] for m in imp_msgs] == [1, 2, 3]
    assert "{{ msg(2) }}" in imp_msgs[2]["raw_text"]
    imp_outs = db_imp.get_effective_outputs(imp["session_id"])
    assert "{{ msg(2) }}" in imp_outs[0]["items"][0]["content"]

    # 5) Producer returning 2 images for unlocked strict_one consumer preserves producer's 1-image last_good_cache
    sid_strict = "sess_strict_producer"
    att_one = store.save_bytes(_png_bytes(color=(10, 200, 10)), "good_one.png")
    att_extra1 = store.save_bytes(_png_bytes(color=(200, 10, 10)), "bad_1.png")
    att_extra2 = store.save_bytes(_png_bytes(color=(10, 10, 200)), "bad_2.png")

    prod_msg = db.add_message(
        session_id=sid_strict,
        kind="agent",
        actor={"id": "llm:openai-compatible", "name": "OpenAI API", "origin": "api", "protocol": "API"},
        raw_text="make 1 image",
        rendered_text="make 1 image",
        text="good single image",
        attachments=[att_one],
        locked=False,
        meta={
            "engine": "llm:openai-compatible",
            "replayable": True,
            "status": "ok",
            "fallback_policy": "fail_fast",
            "last_good_cache": {"text": "good single image", "attachments": [att_one]},
        },
    )
    db.add_message(
        session_id=sid_strict,
        kind="agent",
        actor={"id": "llm:openai-compatible", "name": "OpenAI API", "origin": "api", "protocol": "API"},
        raw_text="inspect strict one",
        rendered_text="inspect strict one",
        text="prior ok",
        locked=False,
        input_binding={
            "images_from": [{"type": "message", "message_id": prod_msg["id"], "seq": prod_msg["seq"]}],
            "image_cardinality": "strict_one",
        },
        meta={"engine": "llm:openai-compatible", "replayable": True, "status": "ok"},
    )
    llm.responses.append({
        "ok": True,
        "text": "two images returned",
        "attachments": [att_extra1, att_extra2],
        "provider": "openai_api",
        "model": "gpt-4o",
    })
    with pytest.raises(ReplayContractError) as exc_prod:
        pipe.replay_session_pipeline(sid_strict, seed=55)
    assert exc_prod.value.diagnostic["code"] == "IMAGE_CARDINALITY_MISMATCH"
    prod_after = db.get_message(prod_msg["id"])
    assert prod_after["meta"]["last_good_cache"]["attachments"] == [att_one]
    assert prod_after["attachments"] == [att_one]

    # 6) fail_fast staging: when #1 is unlocked ({{ seed }}) and #2 fails with fail_fast,
    #    #1's stored text in SQLite remains untouched (no partial commit before abort)
    sid_stage = "sess_fail_fast_staging"
    u_stage = pipe.execute_chat_messages(
        session_id=sid_stage,
        engine="direct",
        text="seed_val={{ seed }}",
        seed=10,
    )["user_message"]
    assert u_stage["text"] == "seed_val=10"
    a_stage = db.add_message(
        session_id=sid_stage,
        kind="agent",
        actor={"id": "tagger", "name": "WD14", "origin": "local", "protocol": "TORCH"},
        text="cached tags",
        locked=False,
        meta={"engine": "tagger", "replayable": True, "status": "ok", "fallback_policy": "fail_fast"},
    )
    db.update_message(u_stage["id"], {"locked": False})
    with pytest.raises(ReplayContractError):
        pipe.replay_session_pipeline(sid_stage, seed=999)
    assert db.get_message(u_stage["id"])["text"] == "seed_val=10"
    assert db.get_message(a_stage["id"])["meta"]["status"] == "error"

    # 7) text_from + draft parity between execute_chat_messages and replay_session_pipeline
    sid_tf = "sess_text_from_parity"
    m_src = pipe.execute_chat_messages(session_id=sid_tf, engine="direct", text="base_context_tags")["user_message"]
    calls_before = len(llm.calls)
    r_tf = pipe.execute_chat_messages(
        session_id=sid_tf,
        engine="llm:openai-compatible",
        text="extra_draft_note",
        input_binding={"text_from": {"type": "message", "message_id": m_src["id"], "seq": m_src["seq"]}},
        seed=33,
    )
    sent_user_text = llm.calls[calls_before]["user_text"]
    assert sent_user_text == "base_context_tags\nextra_draft_note"
    a_tf = r_tf["agent_messages"][0]
    db.update_message(a_tf["id"], {"locked": False})
    pipe.replay_session_pipeline(sid_tf, seed=44)
    assert llm.calls[-1]["user_text"] == sent_user_text

    # 8) Handoff ZIP preserves fanout_error, remaps images_from[i].filename & context_message_ids,
    #    and neutralizes dangling {{ msg(2) }} -> {{ msg(0) }}
    sid_zip_ext = "sess_zip_ext"
    z_m1 = pipe.execute_chat_messages(
        session_id=sid_zip_ext,
        engine="direct",
        text="img_holder",
        attachments=[att_one],
    )["user_message"]
    z_m2 = pipe.execute_chat_messages(session_id=sid_zip_ext, engine="direct", text="will_be_deleted")["user_message"]
    z_m3 = pipe.execute_chat_messages(
        session_id=sid_zip_ext,
        engine="direct",
        text="dangling={{ msg(2) }}",
    )["user_message"]
    db.delete_message(z_m2["id"])
    z_err = db.add_message(
        session_id=sid_zip_ext,
        kind="agent",
        actor={"id": "tagger", "name": "WD14", "origin": "local", "protocol": "TORCH"},
        text="",
        locked=False,
        meta={"engine": "tagger", "status": "error", "fanout_error": True, "error_code": "MISSING_IMAGE"},
    )
    z_agent = db.add_message(
        session_id=sid_zip_ext,
        kind="agent",
        actor={"id": "llm:openai-compatible", "name": "OpenAI API", "origin": "api", "protocol": "API"},
        text="ctx_bound",
        input_binding={
            "images_from": [{"type": "message", "message_id": z_m1["id"], "seq": z_m1["seq"], "filename": att_one["filename"]}],
            "image_cardinality": "strict_one",
        },
        meta={
            "engine": "llm:openai-compatible",
            "status": "ok",
            "context_message_ids": [z_m1["id"], z_m3["id"]],
        },
    )
    assert z_err["meta"]["fanout_error"] is True
    zbytes_ext, _ = export_session_handoff_zip(pipe, sid_zip_ext)
    _, db_z2, _, _, _, _, _, pipe_z2 = _make_env(tmp_path, "targeted_zip_ext")
    imp_ext = import_session_handoff_zip(pipe_z2, zbytes_ext)
    z2_msgs = db_z2.list_messages(imp_ext["session_id"])
    # Messages: #1 (z_m1), #2 (z_m3), #3 (z_err), #4 (z_agent)
    assert len(z2_msgs) == 4
    assert "{{ msg(0) }}" in z2_msgs[1]["raw_text"]
    assert z2_msgs[2]["meta"]["fanout_error"] is True
    assert z2_msgs[3]["meta"]["context_message_ids"] == [z2_msgs[0]["id"], z2_msgs[1]["id"]]
    remapped_img_fn = z2_msgs[3]["input_binding"]["images_from"][0]["filename"]
    assert remapped_img_fn == z2_msgs[0]["attachments"][0]["filename"]
    assert remapped_img_fn != att_one["filename"]

    # 9) Ordinary execute_chat_messages -> unlock agent only (keep user with {{ seed }} locked) -> replay_session_pipeline:
    #    user text is NOT duplicated (draft\ndraft) and locked user bubble is NOT re-rendered with new seed
    sid_dedup = "sess_q_dedup"
    c_before = len(llm.calls)
    r_dedup = pipe.execute_chat_messages(
        session_id=sid_dedup,
        engine="llm:openai-compatible",
        text="draft_seed_{{ seed }}",
        seed=11,
    )
    u_dedup = r_dedup["user_message"]
    a_dedup = r_dedup["agent_messages"][0]
    assert u_dedup["locked"] is True
    assert u_dedup["rendered_text"] == "draft_seed_11"
    assert llm.calls[c_before]["user_text"] == "draft_seed_11"

    db.update_message(a_dedup["id"], {"locked": False})
    rep_dedup = pipe.replay_session_pipeline(sid_dedup, seed=999)
    assert rep_dedup["replayed_seqs"] == [a_dedup["seq"]]
    assert db.get_message(u_dedup["id"])["rendered_text"] == "draft_seed_11"
    assert llm.calls[-1]["user_text"] == "draft_seed_11"

    # 10) validate_outputs_mutation rejects port id change
    ok_id_change, msg_id_change = PromptDatabase.validate_outputs_mutation(
        [{"id": "out_prompt", "name": "prompt", "kind": "string", "items": []}],
        [{"id": "out_prompt_renamed", "name": "prompt", "kind": "string", "items": []}],
    )
    assert ok_id_change is False
    assert "ANTI_DISCONNECT" in msg_id_change

    # 11) Handoff clears dangling input_binding.text_from and preserves context_explicit_empty when deleted
    sid_ctx_empty = "sess_handoff_ctx_empty"
    c_m1 = pipe.execute_chat_messages(session_id=sid_ctx_empty, engine="direct", text="deleted_ctx_src")["user_message"]
    c_agent = db.add_message(
        session_id=sid_ctx_empty,
        kind="agent",
        actor={"id": "llm:openai-compatible", "name": "OpenAI API", "origin": "api", "protocol": "API"},
        text="prior response",
        input_binding={"text_from": {"type": "message", "message_id": c_m1["id"], "seq": c_m1["seq"]}},
        meta={"engine": "llm:openai-compatible", "use_context": True, "context_message_ids": [c_m1["id"]]},
    )
    db.delete_message(c_m1["id"])
    z_ctx_bytes, _ = export_session_handoff_zip(pipe, sid_ctx_empty)
    _, db_ctx2, _, _, _, _, _, pipe_ctx2 = _make_env(tmp_path, "targeted_ctx_empty")
    imp_ctx = import_session_handoff_zip(pipe_ctx2, z_ctx_bytes)
    restored_agent = db_ctx2.list_messages(imp_ctx["session_id"])[0]
    assert restored_agent["input_binding"] is None or "text_from" not in (restored_agent["input_binding"] or {})
    assert restored_agent["meta"].get("context_explicit_empty") is True
    assert restored_agent["meta"].get("use_context") is False
