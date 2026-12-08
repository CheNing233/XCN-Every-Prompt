"""Black-box acceptance tests for the XCN Every Prompt upgrade (R2, R3, R4, R5)."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from pathlib import Path
from typing import Any, Dict, List

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from xcn_every_prompt.config import BUILTIN_SKILL_CATALOG, ConfigManager, DEFAULT_TASK_PROMPTS
from xcn_every_prompt.database import PromptDatabase
from xcn_every_prompt.engines.llm_engine import LLMEngine
from xcn_every_prompt.lifecycle import ModelLifecycleManager
from xcn_every_prompt.nodes import XCN_EveryPrompt
from xcn_every_prompt.pipeline import AttachmentStore, PromptPipeline
from xcn_every_prompt.template_engine import (
    prepare_q_payload,
    render_prompt_template,
    template_uses_skill,
)
from xcn_every_prompt.wildcards import WildcardEngine


class RecordingLLM:
    """Black-box fake LLMEngine recording exact inputs delivered by Q->Process."""

    def __init__(self, lc: ModelLifecycleManager, vision: bool = True) -> None:
        self.lc = lc
        self.vision = vision
        self.calls: List[Dict[str, Any]] = []
        self.lc.register_unloader("llm", lambda: None)

    def profile_supports_vision(self, profile: Dict[str, Any]) -> bool:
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
        self.lc.acquire("llm", f"rec:{profile_id}", free_comfy_vram=False)
        try:
            self.calls.append(
                {
                    "user_text": user_text,
                    "task": task,
                    "profile_id": profile_id,
                    "image_paths": list(image_paths or []),
                    "history_messages": list(history_messages or []),
                    "custom_system_prompt": custom_system_prompt,
                    "seed": seed,
                }
            )
            return {
                "ok": True,
                "text": f"LLM_OK::task={task}::user={user_text}",
                "used_vision": bool(image_paths),
                "provider": "recording",
                "model": f"rec-{profile_id}",
            }
        finally:
            self.lc.release("llm", unload_slot=True)


class RecordingWD14:
    def __init__(self, lc: ModelLifecycleManager) -> None:
        self.lc = lc
        self.calls = 0
        self.lc.register_unloader("wd14", lambda: None)

    def tag_images(self, images, overrides=None):
        self.calls += 1
        return {"model": "rec-wd14", "tags_text": "1girl, solo"}


def _build_env(tmp_path: Path, *, vision: bool = True):
    from tests._llm_fixtures import seed_test_llm_profiles

    cfg = ConfigManager(data_dir=tmp_path / "data")
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    seed_test_llm_profiles(cfg)
    db = PromptDatabase(tmp_path / "data" / "every_prompt.db")
    wc_dir = tmp_path / "wildcards"
    wc_dir.mkdir(parents=True, exist_ok=True)
    (wc_dir / "mood.txt").write_text("serene twilight\n", encoding="utf-8")
    (wc_dir / "lighting.txt").write_text("golden hour\n", encoding="utf-8")
    cfg.update({"paths": {"extra_wildcard_dirs": [str(wc_dir)]}})
    wc = WildcardEngine(config_manager=cfg, index_dir=tmp_path / "idx")
    lc = ModelLifecycleManager()
    wd14 = RecordingWD14(lc)
    llm = RecordingLLM(lc, vision=vision)
    store = AttachmentStore(tmp_path / "att")
    pipe = PromptPipeline(
        config_manager=cfg,
        db=db,
        wildcards=wc,
        wd14=wd14,
        llm=llm,
        attachments=store,
    )
    return cfg, db, wc, lc, wd14, llm, pipe


def _mount_routes_context(cfg, db, wc, lc, pipe):
    """Context helper returning (app, cleanup_fn) with isolated backend singletons."""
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

    class _PromptServerShim:
        instance = types.SimpleNamespace(routes=table)

    fake_server.PromptServer = _PromptServerShim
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


# ---------------------------------------------------------------------------
# R2 / R3 / R4: Skills Routes, Live Config Reload & Q-Layer Jinja2 Rendering
# ---------------------------------------------------------------------------


def test_acceptance_skills_and_config_routes_live_reload(tmp_path):
    cfg, db, wc, lc, _, llm, pipe = _build_env(tmp_path)
    app, cleanup = _mount_routes_context(cfg, db, wc, lc, pipe)

    expected_ids = ["expand_nl", "brainstorm", "refine_tags", "zh_to_prompt", "describe_image", "custom"]
    assert [s["id"] for s in BUILTIN_SKILL_CATALOG] == expected_ids

    try:
        async def _run():
            async with TestClient(TestServer(app)) as client:
                res_skills = await client.get("/xcn_every_prompt/skills")
                assert res_skills.status == 200
                data_skills = await res_skills.json()
                assert data_skills["ok"] is True
                assert [s["id"] for s in data_skills["items"]] == expected_ids
                for item in data_skills["items"]:
                    assert item["label"]
                    assert item["description"]
                    assert item["jinja"] == f"{{{{ skill('{item['id']}') }}}}"
                    assert item["instruction"] == DEFAULT_TASK_PROMPTS[item["id"]]

                res_cfg = await client.get("/xcn_every_prompt/config")
                assert res_cfg.status == 200
                data_cfg = await res_cfg.json()
                assert data_cfg["ok"] is True
                assert [s["id"] for s in data_cfg["skills"]] == expected_ids

                # Live config update via POST /xcn_every_prompt/config updates Skill instructions
                custom_inst = "LIVE OVERRIDE INSTRUCTION FOR REFINE"
                res_post = await client.post(
                    "/xcn_every_prompt/config",
                    json={"llm": {"task_prompts": {"refine_tags": custom_inst}}},
                )
                assert res_post.status == 200
                data_post = await res_post.json()
                assert {s["id"]: s for s in data_post["skills"]}["refine_tags"]["instruction"] == custom_inst

                res_skills_after = await client.get("/xcn_every_prompt/skills")
                by_id_after = {s["id"]: s for s in (await res_skills_after.json())["items"]}
                assert by_id_after["refine_tags"]["instruction"] == custom_inst

                # Turn executed over HTTP uses the live-reloaded Skill instruction in Q before Process
                res_turn = await client.post(
                    "/xcn_every_prompt/sessions/s_live_cfg/turns",
                    json={
                        "engine": "llm:local-gguf-default",
                        "text": "{{ skill('refine_tags') }} 1girl, {{ wc('mood') }}",
                        "llm_task": "auto",
                    },
                )
                assert res_turn.status == 200
                d_turn = await res_turn.json()
                assert d_turn["ok"] is True
                assert llm.calls[-1]["custom_system_prompt"] == custom_inst
                assert llm.calls[-1]["user_text"] == "1girl, serene twilight"

        asyncio.run(_run())
    finally:
        cleanup()


def test_acceptance_q_layer_jinja2_variables_and_escaped_identifiers(tmp_path):
    cfg, db, wc, lc, _, _, pipe = _build_env(tmp_path)

    # Seed library items including apostrophe title and duplicate-title ID fallback
    p_quote = db.create_prompt(title="Jeanne d'Arc (Fate)", content="1girl, jeanne d'arc, banner", kind="full")
    p_dup_1 = db.create_prompt(title="Shared Name", content="first shared prompt", kind="full")
    p_dup_2 = db.create_prompt(title="Shared Name", content="second shared prompt", kind="full")
    p_rand = db.create_prompt(title="Random Backdrop", content="starry rooftop", kind="prefix")

    # Seed prior turns in session for turn(N) and latest
    t1_res = pipe.execute_chat_turn(session_id="s_refs", engine="direct", text="masterpiece, best quality")
    t2_res = pipe.execute_chat_turn(session_id="s_refs", engine="direct", text="silver hair, crimson eyes")
    turns = db.list_turns("s_refs")
    assert len(turns) == 2

    # 1) Plain render_prompt_template resolves every supported variable/helper cleanly
    tpl = (
        "{{ skill('custom') }} | "
        "{{ preset('Jeanne d\\'Arc (Fate)') }} | "
        "{{ tpl(" + str(p_dup_2["id"]) + ") }} | "
        "{{ tpl(" + str(p_dup_1["id"]) + ") }} | "
        "{{ wc('lighting') }} | "
        "{{ tag(\"jeanne_d'arc_(fate)\") }} | "
        "{{ tag('kedama_milk', artist=true) }} | "
        "{{ random_lib(kind='prefix') }} | "
        "{{ pick('smile') }} | "
        "{{ turn(1) }} | "
        "{{ latest }} | "
        "{{ external }}"
    )
    rendered = render_prompt_template(
        tpl,
        wildcards=wc,
        db=db,
        config_manager=cfg,
        seed=123,
        external_text="upstream_wire_text",
        session_turns=turns,
    )
    assert "{{" not in rendered and "}}" not in rendered
    assert DEFAULT_TASK_PROMPTS["custom"] in rendered
    assert "1girl, jeanne d'arc, banner" in rendered
    assert "second shared prompt" in rendered
    assert "first shared prompt" in rendered
    assert "golden hour" in rendered
    assert r"jeanne d'arc \(fate\)" in rendered
    assert "@kedama milk" in rendered
    assert p_rand["content"] in rendered
    assert "smile" in rendered
    assert t1_res["turn"]["response_text"] in rendered
    assert t2_res["turn"]["response_text"] in rendered
    assert "upstream_wire_text" in rendered

    # 2) Structured prepare_q_payload strips {{ skill(...) }} while keeping all other rendered fragments
    q_payload = prepare_q_payload(
        "{{ skill('expand_nl') }} {{ preset('Jeanne d\\'Arc (Fate)') }}, {{ wc('mood') }}, {{ tag('kedama_milk', artist=true) }}, {{ turn(1) }}, {{ latest }}, {{ external }}",
        wildcards=wc,
        db=db,
        config_manager=cfg,
        seed=7,
        external_text="EXT_VAL",
        session_turns=turns,
    )
    assert "{{" not in q_payload["rendered_text"] and "}}" not in q_payload["rendered_text"]
    assert "skill(" not in q_payload["rendered_text"]
    assert q_payload["rendered_text"] == (
        "1girl, jeanne d'arc, banner, serene twilight, @kedama milk, "
        "masterpiece, best quality, silver hair, crimson eyes, EXT_VAL"
    )
    assert q_payload["skill_instruction"] == DEFAULT_TASK_PROMPTS["expand_nl"]
    assert [s["id"] for s in q_payload["resolved_skills"]] == ["expand_nl"]


def test_acceptance_q_resolution_before_process_and_standalone_skills(tmp_path):
    cfg, db, wc, lc, wd14, llm, pipe = _build_env(tmp_path, vision=True)
    db.create_prompt(title="Heroine's Oath", content="1girl, armored knight", kind="full")
    db.create_prompt(title="Style Roll", content="oil painting texture", kind="prefix")

    # Seed turn #1 for turn(1) / latest references
    pipe.execute_chat_turn(session_id="s_q_proc", engine="direct", text="moonlit castle")
    turns = db.list_turns("s_q_proc")
    assert len(turns) == 1

    # 1) All Q-layer variables + Skill resolve BEFORE LLMEngine.generate even when llm_task="auto"
    res = pipe.execute_chat_turn(
        session_id="s_q_proc",
        engine="llm:local-gguf-default",
        text=(
            "{{ skill('zh_to_prompt') }} "
            "{{ tpl('Heroine\\'s Oath') }}, {{ wc('lighting') }}, {{ tag('blue_eyes') }}, "
            "{{ random_lib(kind='prefix') }}, {{ pick('standing') }}, {{ turn(1) }}, {{ latest }}, {{ external }}"
        ),
        llm_task="auto",
        external_text="windy cliff",
        seed=11,
        composer_state={"custom_system_prompt": "Keep fantasy armor coherent."},
    )
    assert len(llm.calls) == 1
    call = llm.calls[-1]
    assert "{{" not in call["user_text"] and "}}" not in call["user_text"]
    assert "1girl, armored knight" in call["user_text"]
    assert "golden hour" in call["user_text"]
    assert "blue eyes" in call["user_text"]
    assert "oil painting texture" in call["user_text"]
    assert "standing" in call["user_text"]
    assert "moonlit castle" in call["user_text"]
    assert "windy cliff" in call["user_text"]
    assert call["custom_system_prompt"] == (
        f"{DEFAULT_TASK_PROMPTS['zh_to_prompt']}\n\nKeep fantasy armor coherent."
    )
    assert res["turn"]["request"]["skills"] == [{"id": "zh_to_prompt", "label": "中译英"}]

    # 2) Standalone Skill commands with empty user text succeed without ValueError
    for sid_skill in ("brainstorm", "describe_image", "custom"):
        before = len(llm.calls)
        standalone_res = pipe.execute_chat_turn(
            session_id="s_standalone",
            engine="llm:local-gguf-default",
            text=f"{{{{ skill('{sid_skill}') }}}}",
            llm_task="auto",
        )
        assert len(llm.calls) == before + 1
        assert llm.calls[-1]["user_text"] == ""
        assert llm.calls[-1]["custom_system_prompt"] == DEFAULT_TASK_PROMPTS[sid_skill]
        assert standalone_res["turn"]["request"]["skills"][0]["id"] == sid_skill

    # 3) Invalid Jinja2 fails in Q before attachment persistence or touching LLMEngine / WD14
    from PIL import Image

    llm_before = len(llm.calls)
    wd14_before = wd14.calls
    att_files_before = set(pipe.attachments.base_dir.iterdir())
    wired_img = Image.new("RGB", (16, 16), (10, 20, 30))
    with pytest.raises(ValueError, match="Jinja2"):
        pipe.execute_chat_turn(
            session_id="s_q_proc",
            engine="llm:local-gguf-default",
            text="{{ skill('expand_nl') }} {{ unclosed",
            llm_task="auto",
            wired_image=wired_img,
        )
    assert len(llm.calls) == llm_before
    assert wd14.calls == wd14_before
    assert set(pipe.attachments.base_dir.iterdir()) == att_files_before


def test_acceptance_node_lazy_skill_and_showcase_widget_compatibility(tmp_path):
    cfg, db, wc, lc, _, llm, pipe = _build_env(tmp_path, vision=True)
    node = XCN_EveryPrompt(pipeline=pipe)

    # 1) Hidden llm_task slot preserves positional widget compatibility with dev/showcase_workflow.json
    req_keys = list(XCN_EveryPrompt.INPUT_TYPES()["required"].keys())
    assert req_keys == [
        "prompt",
        "engine",
        "llm_task",
        "queue_mode",
        "seed",
        "auto_archive",
        "composer_state",
    ]
    showcase_path = Path(__file__).resolve().parent.parent / "dev" / "showcase_workflow.json"
    showcase = json.loads(showcase_path.read_text(encoding="utf-8"))
    xcn_nodes = [n for n in showcase["nodes"] if n.get("type") == "XCN_EveryPrompt"]
    assert len(xcn_nodes) == 1
    wvals = xcn_nodes[0]["widgets_values"]
    # 7 required widgets + 1 control_after_generate value after seed = 8 positional values
    assert len(wvals) == 8
    assert wvals[2] == "auto"
    assert wvals[3] in ("frozen", "live")

    # 2) check_lazy_status pulls `image` when prompt contains {{ skill('describe_image') }} in live mode
    assert (
        node.check_lazy_status(
            prompt="{{ skill('describe_image') }} add sunset rim light",
            engine="llm:local-gguf-default",
            llm_task="auto",
            queue_mode="live",
            image=None,
        )
        == ["image"]
    )
    assert (
        node.check_lazy_status(
            prompt='{{ skill("看图") }}',
            engine="llm:default",
            llm_task="auto",
            queue_mode="live",
            image=None,
        )
        == ["image"]
    )
    # Non-vision skill or frozen mode does NOT pull image
    assert (
        node.check_lazy_status(
            prompt="{{ skill('expand_nl') }} 1girl",
            engine="llm:default",
            llm_task="auto",
            queue_mode="live",
            image=None,
        )
        == []
    )
    assert (
        node.check_lazy_status(
            prompt="{{ skill('describe_image') }}",
            engine="llm:default",
            llm_task="auto",
            queue_mode="frozen",
            image=None,
        )
        == []
    )
    assert template_uses_skill("{{ skill('describe_image') }}", "describe_image") is True

    # 3) Node live execution passes Q-resolved prompt & skill instruction into Process with llm_task="auto"
    out = node.execute(
        prompt="{{ skill('zh_to_prompt') }} 雨夜霓虹街道",
        engine="llm:local-gguf-default",
        llm_task="auto",
        queue_mode="live",
        seed=5,
        auto_archive=False,
        composer_state=json.dumps({"session_id": "s_node_live"}),
    )
    assert llm.calls[-1]["user_text"] == "雨夜霓虹街道"
    assert llm.calls[-1]["custom_system_prompt"] == DEFAULT_TASK_PROMPTS["zh_to_prompt"]
    assert "雨夜霓虹街道" in out["result"][0]


def test_acceptance_dev_mock_llm_differentiates_all_skills_with_task_auto(tmp_path):
    from dev.dev_server import DevMockLLM

    cfg, db, wc, lc, _, _, _ = _build_env(tmp_path)
    real_llm = LLMEngine(config_manager=cfg, lifecycle=lc)
    mock = DevMockLLM(real_llm, lc)

    # Speed up unit test execution while keeping real DevMockLLM generation logic
    results: Dict[str, Dict[str, Any]] = {}
    for skill_id in ("expand_nl", "brainstorm", "refine_tags", "zh_to_prompt", "describe_image", "custom"):
        results[skill_id] = mock.generate(
            user_text="1girl, silver hair",
            task="auto",
            profile_id="local-gguf-default",
            custom_system_prompt=DEFAULT_TASK_PROMPTS[skill_id],
        )

    for skill_id, res in results.items():
        assert res["ok"] is True
        assert res["task"] == skill_id
        assert res["text"].strip()

    # Verify describe_image BOTH without an image (explicit fallback) and WITH an attached image (vision caption)
    assert results["describe_image"]["used_vision"] is False
    assert "No reference image attached" in results["describe_image"]["text"]
    assert "Based on the attached reference image" not in results["describe_image"]["text"]

    from PIL import Image

    ref_img = tmp_path / "ref_mock.png"
    Image.new("RGB", (24, 24), (100, 140, 200)).save(ref_img, format="PNG")
    desc_with_img = mock.generate(
        user_text="1girl, silver hair",
        task="auto",
        profile_id="local-gguf-default",
        image_paths=[str(ref_img)],
        custom_system_prompt=DEFAULT_TASK_PROMPTS["describe_image"],
    )
    assert desc_with_img["ok"] is True
    assert desc_with_img["task"] == "describe_image"
    assert desc_with_img["used_vision"] is True
    assert "Based on the attached reference image" in desc_with_img["text"]
    assert "No reference image attached" not in desc_with_img["text"]

    # Verify outputs differ meaningfully by skill rather than collapsing to one generic fallback
    assert "golden-hour" in results["expand_nl"]["text"]
    assert "masterpiece" in results["refine_tags"]["text"]
    assert "Translated" in results["zh_to_prompt"]["text"]
    assert "[Custom Skill]" in results["custom"]["text"]
    assert results["brainstorm"]["text"] != results["expand_nl"]["text"]
    assert results["brainstorm"]["text"] != results["refine_tags"]["text"]

    # End-to-end through PromptPipeline with DevMockLLM & llm_task="auto"
    pipe_mock = PromptPipeline(
        config_manager=cfg,
        db=db,
        wildcards=wc,
        wd14=RecordingWD14(lc),
        llm=mock,
        attachments=AttachmentStore(tmp_path / "att_mock"),
    )
    turn_res = pipe_mock.execute_chat_turn(
        session_id="s_mock_e2e",
        engine="llm:local-gguf-default",
        text="{{ skill('refine_tags') }} 1girl, {{ wc('mood') }}",
        llm_task="auto",
    )
    assert "serene twilight, masterpiece" in turn_res["turn"]["response_text"]
    assert turn_res["turn"]["request"]["skills"] == [{"id": "refine_tags", "label": "润色"}]


# ---------------------------------------------------------------------------
# R5: Output Assembly Separator Capsules (Persistence, Lifecycle & Edge Cases)
# ---------------------------------------------------------------------------


def test_acceptance_separator_capsules_http_persistence_and_lifecycle(tmp_path):
    cfg, db, wc, lc, _, _, pipe = _build_env(tmp_path)
    app, cleanup = _mount_routes_context(cfg, db, wc, lc, pipe)
    sid = "s_sep_http"

    try:
        async def _run():
            async with TestClient(TestServer(app)) as client:
                r1 = await client.post(
                    f"/xcn_every_prompt/sessions/{sid}/turns",
                    json={"engine": "direct", "text": "1girl, solo,"},
                )
                t1 = (await r1.json())["turn"]
                r2 = await client.post(
                    f"/xcn_every_prompt/sessions/{sid}/turns",
                    json={"engine": "direct", "text": "silver hair"},
                )
                t2 = (await r2.json())["turn"]
                r3 = await client.post(
                    f"/xcn_every_prompt/sessions/{sid}/turns",
                    json={"engine": "direct", "text": "rooftop night"},
                )
                t3 = (await r3.json())["turn"]

                # Insert multiple newline & comma separator capsules
                u1 = await client.put(
                    f"/xcn_every_prompt/sessions/{sid}",
                    json={
                        "assembly_items": [
                            {"id": f"turn_{t1['id']}", "type": "turn", "turn_id": t1["id"]},
                            {"id": "sep_a", "type": "separator", "sep_kind": "comma"},
                            {"id": f"turn_{t2['id']}", "type": "turn", "turn_id": t2["id"]},
                            {"id": "sep_b", "type": "separator", "sep_kind": "newline"},
                            {"id": f"turn_{t3['id']}", "type": "turn", "turn_id": t3["id"]},
                        ]
                    },
                )
                assert u1.status == 200
                d1 = await u1.json()
                assert d1["assembled"]["prompt"] == "1girl, solo, silver hair\nrooftop night"

                # Reload session from SQLite and verify exact persistence
                g1 = await client.get(f"/xcn_every_prompt/sessions/{sid}")
                gd1 = await g1.json()
                assert gd1["session"]["assembly_items"] == [
                    {"id": f"turn_{t1['id']}", "type": "turn", "turn_id": t1["id"]},
                    {"id": "sep_a", "type": "separator", "sep_kind": "comma"},
                    {"id": f"turn_{t2['id']}", "type": "turn", "turn_id": t2["id"]},
                    {"id": "sep_b", "type": "separator", "sep_kind": "newline"},
                    {"id": f"turn_{t3['id']}", "type": "turn", "turn_id": t3["id"]},
                ]

                # Toggle sep_a <-> newline and reorder sep_b before turn_t2
                u2 = await client.put(
                    f"/xcn_every_prompt/sessions/{sid}",
                    json={
                        "assembly_items": [
                            {"id": f"turn_{t1['id']}", "type": "turn", "turn_id": t1["id"]},
                            {"id": "sep_a", "type": "separator", "sep_kind": "newline"},
                            {"id": f"turn_{t3['id']}", "type": "turn", "turn_id": t3["id"]},
                            {"id": "sep_b", "type": "separator", "sep_kind": "comma"},
                            {"id": f"turn_{t2['id']}", "type": "turn", "turn_id": t2["id"]},
                        ]
                    },
                )
                d2 = await u2.json()
                assert d2["assembled"]["prompt"] == "1girl, solo,\nrooftop night, silver hair"

                # Reorder pins via /reorder_pins -> turn order updates & separators stay intact in assembly_json
                rp = await client.post(
                    f"/xcn_every_prompt/sessions/{sid}/reorder_pins",
                    json={"turn_ids": [t2["id"], t1["id"], t3["id"]]},
                )
                assert rp.status == 200
                g2 = await client.get(f"/xcn_every_prompt/sessions/{sid}")
                items_after_rp = (await g2.json())["session"]["assembly_items"]
                assert [i["id"] for i in items_after_rp if i["type"] == "separator"] == ["sep_a", "sep_b"]
                assert [i["turn_id"] for i in items_after_rp if i["type"] == "turn"] == [t2["id"], t1["id"], t3["id"]]

                # Create & pin a 4th turn via update_turn -> t4 appended & separators survive
                r4 = await client.post(
                    f"/xcn_every_prompt/sessions/{sid}/turns",
                    json={"engine": "direct", "text": "cinematic rim light"},
                )
                t4 = (await r4.json())["turn"]
                ut = await client.put(f"/xcn_every_prompt/turns/{t4['id']}", json={"pinned": True})
                assert ut.status == 200
                g3 = await client.get(f"/xcn_every_prompt/sessions/{sid}")
                items_after_ut = (await g3.json())["session"]["assembly_items"]
                assert [i["id"] for i in items_after_ut if i["type"] == "separator"] == ["sep_a", "sep_b"]
                assert [i["turn_id"] for i in items_after_ut if i["type"] == "turn"] == [
                    t2["id"],
                    t1["id"],
                    t3["id"],
                    t4["id"],
                ]

                # Delete turn t4 -> t4 removed from assembly_items & separators still survive
                dt = await client.delete(f"/xcn_every_prompt/turns/{t4['id']}", json={})
                assert dt.status == 200
                g4 = await client.get(f"/xcn_every_prompt/sessions/{sid}")
                items_after_dt = (await g4.json())["session"]["assembly_items"]
                assert [i["id"] for i in items_after_dt if i["type"] == "separator"] == ["sep_a", "sep_b"]
                assert [i["turn_id"] for i in items_after_dt if i["type"] == "turn"] == [t2["id"], t1["id"], t3["id"]]

                # Delete a separator capsule by updating assembly_items without sep_b
                u3 = await client.put(
                    f"/xcn_every_prompt/sessions/{sid}",
                    json={
                        "assembly_items": [
                            {"id": f"turn_{t1['id']}", "type": "turn", "turn_id": t1["id"]},
                            {"id": "sep_a", "type": "separator", "sep_kind": "comma"},
                            {"id": f"turn_{t2['id']}", "type": "turn", "turn_id": t2["id"]},
                        ]
                    },
                )
                d3 = await u3.json()
                assert d3["assembled"]["prompt"] == "1girl, solo, silver hair"

        asyncio.run(_run())
    finally:
        cleanup()


def test_acceptance_separator_concatenation_edge_cases(tmp_path):
    cfg, db, wc, lc, _, _, pipe = _build_env(tmp_path)
    sid = "s_sep_edges"

    t1 = pipe.execute_chat_turn(session_id=sid, engine="direct", text="1girl, solo, ")["turn"]
    t2 = pipe.execute_chat_turn(session_id=sid, engine="direct", text="blue hair")["turn"]
    t3 = pipe.execute_chat_turn(session_id=sid, engine="direct", text="sunset sky")["turn"]

    # 1) Ordered content + \n + , separator capsules produce exact expected string
    db.update_session(
        sid,
        {
            "assembly_items": [
                {"id": f"turn_{t1['id']}", "type": "turn", "turn_id": t1["id"]},
                {"id": "sep_c", "type": "separator", "sep_kind": "comma"},
                {"id": f"turn_{t2['id']}", "type": "turn", "turn_id": t2["id"]},
                {"id": "sep_n", "type": "separator", "sep_kind": "newline"},
                {"id": f"turn_{t3['id']}", "type": "turn", "turn_id": t3["id"]},
            ]
        },
    )
    res1 = pipe.assemble_session_output(sid)
    assert res1["prompt"] == "1girl, solo, blue hair\nsunset sky"
    assert ",," not in res1["prompt"]

    # 2) Leading/trailing separators dropped + [sepA, empty external, sepB] keeps sepA and drops sepB
    db.update_session(
        sid,
        {
            "assembly_items": [
                {"id": "sep_lead", "type": "separator", "sep_kind": "comma"},
                {"id": f"turn_{t1['id']}", "type": "turn", "turn_id": t1["id"]},
                {"id": "sepA", "type": "separator", "sep_kind": "comma"},
                {"id": "ext_mid", "type": "external", "label": "Ext"},
                {"id": "sepB", "type": "separator", "sep_kind": "newline"},
                {"id": f"turn_{t2['id']}", "type": "turn", "turn_id": t2["id"]},
                {"id": "sep_trail", "type": "separator", "sep_kind": "newline"},
            ]
        },
    )
    res2 = pipe.assemble_session_output(sid, external_text="")
    assert res2["prompt"] == "1girl, solo, blue hair"
    res2_ext = pipe.assemble_session_output(sid, external_text="rain")
    assert res2_ext["prompt"] == "1girl, solo, rain\nblue hair"

    # 3) Intentional adjacent separators (no content item between them) are preserved
    db.update_session(
        sid,
        {
            "assembly_items": [
                {"id": f"turn_{t2['id']}", "type": "turn", "turn_id": t2["id"]},
                {"id": "sep_n1", "type": "separator", "sep_kind": "newline"},
                {"id": "sep_n2", "type": "separator", "sep_kind": "newline"},
                {"id": f"turn_{t3['id']}", "type": "turn", "turn_id": t3["id"]},
            ]
        },
    )
    assert pipe.assemble_session_output(sid)["prompt"] == "blue hair\n\nsunset sky"

    # 4) Separator-only assembly_items falls back cleanly: auto_latest -> draft_prompt -> snapshot -> empty
    db.update_session(
        sid,
        {
            "assembly_items": [
                {"id": "sep_only_1", "type": "separator", "sep_kind": "comma"},
                {"id": "sep_only_2", "type": "separator", "sep_kind": "newline"},
            ]
        },
    )
    res_auto = pipe.assemble_session_output(sid)
    assert res_auto["mode"] == "auto_latest"
    assert res_auto["prompt"] == "sunset sky"

    sid_empty = "s_sep_only_empty"
    db.update_session(
        sid_empty,
        {"assembly_items": [{"id": "s_only", "type": "separator", "sep_kind": "comma"}]},
    )
    res_draft = pipe.assemble_session_output(sid_empty, draft_prompt="draft fallback")
    assert res_draft["mode"] == "draft"
    assert res_draft["prompt"] == "draft fallback"

    snap_state = {
        "session_id": sid_empty,
        "cached_output_snapshot": {
            "session_id": sid_empty,
            "prompt": "snapshot fallback",
            "negative": "",
            "raw_prompt": "snapshot fallback",
        },
    }
    res_snap = pipe.assemble_session_output(sid_empty, composer_state=snap_state)
    assert res_snap["mode"] == "snapshot"
    assert res_snap["prompt"] == "snapshot fallback"

    res_empty = pipe.assemble_session_output(sid_empty)
    assert res_empty["mode"] == "empty"
    assert res_empty["prompt"] == ""

    # 5) Legacy join_mode="comma" without separator capsules still joins with ", "
    db.update_session(
        sid,
        {
            "join_mode": "comma",
            "assembly_items": [
                {"id": f"turn_{t1['id']}", "type": "turn", "turn_id": t1["id"]},
                {"id": f"turn_{t2['id']}", "type": "turn", "turn_id": t2["id"]},
            ],
        },
    )
    assert pipe.assemble_session_output(sid)["prompt"] == "1girl, solo, blue hair"
