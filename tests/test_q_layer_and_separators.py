"""Unit and integration tests for Milestone 1: Q-layer Skills, Jinja2 extensions,
Output Assembly separator capsules, and DevMockLLM system prompt awareness.
"""

from __future__ import annotations

import asyncio
import json
import sys
import types
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from xcn_every_prompt.config import ConfigManager, DEFAULT_TASK_PROMPTS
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


class SpyLLM:
    def __init__(self, lc: ModelLifecycleManager, vision: bool = False):
        self.lc = lc
        self.vision = vision
        self.calls = []
        self.lc.register_unloader("llm", lambda: None)

    def profile_supports_vision(self, profile):
        return self.vision

    def generate(
        self,
        *,
        user_text,
        task,
        profile_id,
        image_paths=None,
        history_messages=None,
        custom_system_prompt="",
        seed=None,
    ):
        self.lc.acquire("llm", f"spy:{profile_id}", free_comfy_vram=False)
        try:
            self.calls.append({
                "user_text": user_text,
                "task": task,
                "profile_id": profile_id,
                "image_paths": list(image_paths or []),
                "history_messages": list(history_messages or []),
                "custom_system_prompt": custom_system_prompt,
                "seed": seed,
            })
            return {
                "ok": True,
                "text": f"OUT::{user_text or '<empty>'}",
                "used_vision": bool(image_paths),
                "provider": "spy",
                "model": f"spy-{profile_id}",
            }
        finally:
            self.lc.release("llm", unload_slot=True)


class SpyWD14:
    def __init__(self, lc: ModelLifecycleManager):
        self.lc = lc
        self.lc.register_unloader("wd14", lambda: None)

    def tag_images(self, images, overrides=None):
        return {"model": "spy-wd14", "tags_text": "1girl, solo"}


def _make_env(tmp_path: Path, *, vision: bool = False):
    from tests._llm_fixtures import seed_test_llm_profiles

    cfg = ConfigManager(data_dir=tmp_path / "data")
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    seed_test_llm_profiles(cfg)
    db = PromptDatabase(tmp_path / "data" / "every_prompt.db")
    wc_dir = tmp_path / "wildcards"
    wc_dir.mkdir(parents=True, exist_ok=True)
    (wc_dir / "lighting.txt").write_text("golden hour\n", encoding="utf-8")
    cfg.update({"paths": {"extra_wildcard_dirs": [str(wc_dir)]}})
    wc = WildcardEngine(config_manager=cfg, index_dir=tmp_path / "idx")
    lc = ModelLifecycleManager()
    wd14 = SpyWD14(lc)
    llm = SpyLLM(lc, vision=vision)
    store = AttachmentStore(tmp_path / "att")
    pipe = PromptPipeline(config_manager=cfg, db=db, wildcards=wc, wd14=wd14, llm=llm, attachments=store)
    return cfg, db, wc, lc, llm, pipe


def test_skill_catalog_live_override_and_routes(tmp_path):
    cfg, db, wc, lc, llm, pipe = _make_env(tmp_path)

    skills = cfg.list_skills()
    assert [s["id"] for s in skills] == [
        "expand_nl",
        "brainstorm",
        "refine_tags",
        "zh_to_prompt",
        "describe_image",
        "custom",
    ]
    for s in skills:
        assert s["label"]
        assert s["description"]
        assert s["jinja"] == f"{{{{ skill('{s['id']}') }}}}"
        assert s["instruction"] == DEFAULT_TASK_PROMPTS[s["id"]]

    cfg.update({"llm": {"task_prompts": {"expand_nl": "CUSTOM EXPAND INSTRUCTION"}}})
    updated_skills = {s["id"]: s for s in cfg.list_skills()}
    assert updated_skills["expand_nl"]["instruction"] == "CUSTOM EXPAND INSTRUCTION"

    # Test HTTP routes GET /xcn_every_prompt/skills and GET /xcn_every_prompt/config
    import xcn_every_prompt.config as cfg_mod
    import xcn_every_prompt.database as db_mod
    import xcn_every_prompt.routes as routes_mod

    orig_cfg = cfg_mod._default_config_manager
    orig_db = db_mod._default_db
    orig_reg = routes_mod._ROUTES_REGISTERED
    orig_server = sys.modules.get("server")

    try:
        app = web.Application()
        table = web.RouteTableDef()
        fake_server_mod = types.ModuleType("server")

        class _Shim:
            instance = types.SimpleNamespace(routes=table)

        fake_server_mod.PromptServer = _Shim
        sys.modules["server"] = fake_server_mod

        cfg_mod._default_config_manager = cfg
        db_mod._default_db = db
        routes_mod._ROUTES_REGISTERED = False
        assert routes_mod.register_routes() is True
        app.add_routes(table)

        async def _check():
            async with TestClient(TestServer(app)) as client:
                r1 = await client.get("/xcn_every_prompt/skills")
                assert r1.status == 200
                d1 = await r1.json()
                assert d1["ok"] is True
                by_id = {x["id"]: x for x in d1["items"]}
                assert by_id["expand_nl"]["instruction"] == "CUSTOM EXPAND INSTRUCTION"

                r2 = await client.get("/xcn_every_prompt/config")
                assert r2.status == 200
                d2 = await r2.json()
                assert d2["ok"] is True
                assert len(d2["skills"]) == 6
                assert any(x["id"] == "zh_to_prompt" for x in d2["skills"])

        asyncio.run(_check())
    finally:
        cfg_mod._default_config_manager = orig_cfg
        db_mod._default_db = orig_db
        routes_mod._ROUTES_REGISTERED = orig_reg
        if orig_server is None:
            sys.modules.pop("server", None)
        else:
            sys.modules["server"] = orig_server


def test_jinja2_tag_tpl_and_prepare_q_payload(tmp_path):
    cfg, db, wc, lc, llm, pipe = _make_env(tmp_path)
    db.create_prompt(title="March Preset", content="1girl, march 7th", kind="full")

    # Backward-compatible render_prompt_template without config_manager
    plain = render_prompt_template(
        "{{ tag(\"jeanne_d'arc_(fate)\") }}, {{ tag('kedama_milk', artist=True) }}, {{ tpl('March Preset') }}, {{ template('March Preset') }}",
        wildcards=wc,
        db=db,
        seed=1,
    )
    assert r"jeanne d'arc \(fate\)" in plain
    assert "@kedama milk" in plain
    assert plain.count("1girl, march 7th") == 2

    # Respects config_manager autocomplete preferences
    cfg.update({"autocomplete": {"replace_underscore": False, "escape_brackets": False}})
    raw_fmt = render_prompt_template(
        "{{ tag('march_7th_(honkai)') }}",
        wildcards=wc,
        db=db,
        config_manager=cfg,
    )
    assert raw_fmt == "march_7th_(honkai)"

    # Plain string mode expands skill() to instruction text
    plain_skill = render_prompt_template(
        "{{ skill('zh_to_prompt') }}",
        wildcards=wc,
        db=db,
        config_manager=cfg,
    )
    assert plain_skill == DEFAULT_TASK_PROMPTS["zh_to_prompt"]

    # Structured Q mode strips {{ skill(...) }} cleanly and captures resolved_skills
    q1 = prepare_q_payload(
        "{{ skill('expand_nl') }} {{ tpl('March Preset') }}, {{ wc('lighting') }}",
        wildcards=wc,
        db=db,
        config_manager=cfg,
        seed=5,
    )
    assert q1["rendered_text"] == "1girl, march 7th, golden hour"
    assert q1["skill_instruction"] == DEFAULT_TASK_PROMPTS["expand_nl"]
    assert [s["id"] for s in q1["resolved_skills"]] == ["expand_nl"]

    # Multiple / alias skills deduplicate by id and strip cleanly across lines
    q2 = prepare_q_payload(
        "1girl\n{{ skill('看图') }}\n{{ skill('refine_tags') }}\n{{ skill('describe_image') }}\nblue eyes",
        wildcards=wc,
        db=db,
        config_manager=cfg,
    )
    assert q2["rendered_text"] == "1girl\nblue eyes"
    assert [s["id"] for s in q2["resolved_skills"]] == ["describe_image", "refine_tags"]
    assert DEFAULT_TASK_PROMPTS["describe_image"] in q2["skill_instruction"]
    assert DEFAULT_TASK_PROMPTS["refine_tags"] in q2["skill_instruction"]

    # template_uses_skill detection
    assert template_uses_skill("{{ skill('describe_image') }} 1girl", "describe_image") is True
    assert template_uses_skill('{{ skill("看图") }}', "describe_image") is True
    assert template_uses_skill("{{ skill('expand_nl') }}", "describe_image") is False
    assert template_uses_skill("skill('describe_image')", "describe_image") is False


def test_q_layer_before_process_llm_and_node_lazy_skill(tmp_path):
    cfg, db, wc, lc, llm, pipe = _make_env(tmp_path, vision=True)
    node = XCN_EveryPrompt(pipeline=pipe)
    db.create_prompt(title="BaseChar", content="1girl, silver hair", kind="full")

    # 1) Legacy llm_task input stays in INPUT_TYPES required for workflow index compatibility
    req_keys = list(XCN_EveryPrompt.INPUT_TYPES()["required"].keys())
    assert "llm_task" in req_keys

    # 2) check_lazy_status pulls wired image when {{ skill('describe_image') }} is in prompt in live mode
    assert node.check_lazy_status(
        prompt="{{ skill('describe_image') }} make it night",
        engine="llm:default",
        llm_task="auto",
        queue_mode="live",
        image=None,
    ) == ["image"]
    assert node.check_lazy_status(
        prompt="{{ skill('describe_image') }}",
        engine="llm:default",
        llm_task="auto",
        queue_mode="frozen",
        image=None,
    ) == []

    # 3) Q validation fails fast BEFORE touching GPU / LLM
    before_calls = len(llm.calls)
    with pytest.raises(ValueError, match="Jinja2"):
        pipe.execute_chat_turn(
            session_id="s_err",
            engine="llm:local-gguf-default",
            text="{{ unclosed",
        )
    assert len(llm.calls) == before_calls

    # 4) Standalone {{ skill('brainstorm') }} (empty resolved_user, no image) is allowed!
    res_standalone = pipe.execute_chat_turn(
        session_id="s_q",
        engine="llm:local-gguf-default",
        text="{{ skill('brainstorm') }}",
        llm_task="auto",
    )
    assert llm.calls[-1]["user_text"] == ""
    assert llm.calls[-1]["custom_system_prompt"] == DEFAULT_TASK_PROMPTS["brainstorm"]
    assert res_standalone["turn"]["request"]["skills"] == [{"id": "brainstorm", "label": "灵感"}]
    assert res_standalone["turn"]["request"]["params_summary"].startswith("灵感")
    hist = db.list_history()
    assert hist[0]["llm_mode"] == "brainstorm"

    # 5) Combined skill + node custom_system_prompt + Jinja templates
    res_combo = pipe.execute_chat_turn(
        session_id="s_q",
        engine="llm:local-gguf-default",
        text="{{ skill('zh_to_prompt') }} {{ tpl('BaseChar') }}, {{ wc('lighting') }}, 霓虹夜景",
        llm_task="auto",
        composer_state={"custom_system_prompt": "Always keep silver hair."},
    )
    last_call = llm.calls[-1]
    assert last_call["user_text"] == "1girl, silver hair, golden hour, 霓虹夜景"
    assert last_call["custom_system_prompt"] == (
        f"{DEFAULT_TASK_PROMPTS['zh_to_prompt']}\n\nAlways keep silver hair."
    )
    assert res_combo["turn"]["request"]["skills"] == [{"id": "zh_to_prompt", "label": "中译英"}]

    # 6) Direct / template engine fallback preserves resolved skill instruction instead of losing it
    res_direct = pipe.execute_chat_turn(
        session_id="s_direct_skill",
        engine="template",
        text="{{ skill('expand_nl') }}",
    )
    assert res_direct["turn"]["response_text"] == DEFAULT_TASK_PROMPTS["expand_nl"]
    assert res_direct["turn"]["request"]["skills"] == [{"id": "expand_nl", "label": "扩写 NL"}]


def test_dev_mock_llm_honors_q_resolved_custom_system_prompt(tmp_path):
    from dev.dev_server import DevMockLLM

    cfg, db, wc, lc, _, _ = _make_env(tmp_path)
    real_llm = LLMEngine(config_manager=cfg, lifecycle=lc)
    mock = DevMockLLM(real_llm, lc)

    r_expand = mock.generate(
        user_text="1girl, blue hair",
        task="auto",
        custom_system_prompt=DEFAULT_TASK_PROMPTS["expand_nl"],
    )
    assert r_expand["task"] == "expand_nl"
    assert "golden-hour" in r_expand["text"]

    r_refine = mock.generate(
        user_text="1girl, park",
        task="auto",
        custom_system_prompt=DEFAULT_TASK_PROMPTS["refine_tags"],
    )
    assert r_refine["task"] == "refine_tags"
    assert "masterpiece" in r_refine["text"]

    r_zh = mock.generate(
        user_text="cyberpunk",
        task="auto",
        custom_system_prompt=DEFAULT_TASK_PROMPTS["zh_to_prompt"],
    )
    assert r_zh["task"] == "zh_to_prompt"
    assert "Translated" in r_zh["text"]


def test_output_assembly_separator_capsules_and_concatenation_rules(tmp_path):
    cfg, db, wc, lc, llm, pipe = _make_env(tmp_path)
    sid = "sess_sep"

    r1 = pipe.execute_chat_turn(session_id=sid, engine="direct", text="1girl, solo,")
    r2 = pipe.execute_chat_turn(session_id=sid, engine="direct", text="blue hair, twintails")
    r3 = pipe.execute_chat_turn(session_id=sid, engine="direct", text="masterpiece")
    t1, t2, t3 = r1["turn"], r2["turn"], r3["turn"]

    # 1) Normalization allows multiple separators with unique IDs and normalizes unknown sep_kind
    norm = db._normalize_assembly_items([
        {"id": "sep_1", "type": "separator", "sep_kind": "comma"},
        {"id": "sep_1", "type": "separator", "sep_kind": "unknown_kind"},
        {"id": f"turn_{t1['id']}", "type": "turn", "turn_id": t1["id"]},
    ])
    assert len(norm) == 3
    assert norm[0] == {"id": "sep_1", "type": "separator", "sep_kind": "comma"}
    assert norm[1]["type"] == "separator" and norm[1]["id"] != "sep_1" and norm[1]["sep_kind"] == "newline"

    # 2) Separator-only assembly_items falls back to auto_latest -> draft -> empty without dangling separators
    db.update_session(sid, {
        "assembly_items": [
            {"id": "sep_only_1", "type": "separator", "sep_kind": "comma"},
            {"id": "sep_only_2", "type": "separator", "sep_kind": "newline"},
        ]
    })
    asm_sep_only = pipe.assemble_session_output(sid)
    assert asm_sep_only["mode"] == "auto_latest"
    assert asm_sep_only["prompt"] == "masterpiece"

    core_sep_only = db.assemble_session_core(sid)
    assert core_sep_only["mode"] == "auto_latest"
    assert core_sep_only["core_text"] == "masterpiece"

    # Empty session with separator-only falls back to draft -> snapshot -> empty
    sid_empty = "sess_sep_empty"
    db.update_session(sid_empty, {"assembly_items": [{"id": "s1", "type": "separator", "sep_kind": "comma"}]})
    assert pipe.assemble_session_output(sid_empty, draft_prompt="draft_tag")["prompt"] == "draft_tag"
    assert pipe.assemble_session_output(sid_empty)["prompt"] == ""

    # 3) Trailing comma stripped before ', ' separator + adjacent intentional separators preserved
    db.update_session(sid, {
        "assembly_items": [
            {"id": f"turn_{t1['id']}", "type": "turn", "turn_id": t1["id"]},
            {"id": "sep_c", "type": "separator", "sep_kind": "comma"},
            {"id": f"turn_{t2['id']}", "type": "turn", "turn_id": t2["id"]},
            {"id": "sep_n1", "type": "separator", "sep_kind": "newline"},
            {"id": "sep_n2", "type": "separator", "sep_kind": "newline"},
            {"id": f"turn_{t3['id']}", "type": "turn", "turn_id": t3["id"]},
        ]
    })
    asm_mix = pipe.assemble_session_output(sid)
    assert asm_mix["prompt"] == "1girl, solo, blue hair, twintails\n\nmasterpiece"
    assert ",," not in asm_mix["prompt"]

    # 4) Leading/trailing separators dropped + [sepA, empty, sepB] keeps sepA and drops sepB
    db.update_session(sid, {
        "assembly_items": [
            {"id": "sep_lead", "type": "separator", "sep_kind": "comma"},
            {"id": "ext_start", "type": "external", "label": "ExtStart"},
            {"id": "sep_after_ext_start", "type": "separator", "sep_kind": "comma"},
            {"id": f"turn_{t1['id']}", "type": "turn", "turn_id": t1["id"]},
            {"id": "sepA", "type": "separator", "sep_kind": "comma"},
            {"id": "ext_mid", "type": "external", "label": "ExtMid"},
            {"id": "sepB", "type": "separator", "sep_kind": "newline"},
            {"id": f"turn_{t2['id']}", "type": "turn", "turn_id": t2["id"]},
            {"id": "sep_trail", "type": "separator", "sep_kind": "comma"},
        ]
    })
    asm_clean = pipe.assemble_session_output(sid, external_text="")
    assert asm_clean["prompt"] == "1girl, solo, blue hair, twintails"

    # When external_text IS provided, ExtStart and ExtMid appear with their separators
    asm_with_ext = pipe.assemble_session_output(sid, external_text="EXT")
    assert asm_with_ext["prompt"] == "EXT, 1girl, solo, EXT\nblue hair, twintails"

    # 5) Legacy join_mode='comma' preserved when no separator capsules exist
    db.update_session(sid, {
        "join_mode": "comma",
        "assembly_items": [
            {"id": f"turn_{t1['id']}", "type": "turn", "turn_id": t1["id"]},
            {"id": f"turn_{t2['id']}", "type": "turn", "turn_id": t2["id"]},
        ],
    })
    assert pipe.assemble_session_output(sid)["prompt"] == "1girl, solo, blue hair, twintails"

    # 6) Separator capsules survive update_turn, reorder_pins, and delete_turn
    db.update_session(sid, {
        "assembly_items": [
            {"id": f"turn_{t1['id']}", "type": "turn", "turn_id": t1["id"]},
            {"id": "sep_keep", "type": "separator", "sep_kind": "comma"},
            {"id": f"turn_{t2['id']}", "type": "turn", "turn_id": t2["id"]},
        ]
    })
    db.reorder_pins(sid, [t2["id"], t1["id"]])
    sess_after_reorder = db.ensure_session(sid)
    assert [i["type"] for i in sess_after_reorder["assembly_items"]] == ["turn", "separator", "turn"]
    assert [i.get("turn_id") for i in sess_after_reorder["assembly_items"]] == [t2["id"], None, t1["id"]]
    assert sess_after_reorder["assembly_items"][1]["id"] == "sep_keep"

    db.update_turn(t3["id"], {"pinned": True})
    sess_after_pin = db.ensure_session(sid)
    assert any(i["id"] == "sep_keep" and i["type"] == "separator" for i in sess_after_pin["assembly_items"])
    assert any(i["type"] == "turn" and i["turn_id"] == t3["id"] for i in sess_after_pin["assembly_items"])

    db.delete_turn(t3["id"])
    sess_after_del = db.ensure_session(sid)
    assert any(i["id"] == "sep_keep" and i["type"] == "separator" for i in sess_after_del["assembly_items"])
    assert not any(i["type"] == "turn" and i["turn_id"] == t3["id"] for i in sess_after_del["assembly_items"])


def test_pin_immediately_and_separator_edge_regressions(tmp_path):
    cfg, db, wc, lc, llm, pipe = _make_env(tmp_path)
    node = XCN_EveryPrompt(pipeline=pipe)
    sid = "sess_regress"

    t1 = pipe.execute_chat_turn(session_id=sid, engine="direct", text="alpha")["turn"]
    t2 = pipe.execute_chat_turn(session_id=sid, engine="direct", text="beta")["turn"]

    # Bug #1: pin_immediately=True appends new turn into existing explicit assembly_items
    db.update_session(sid, {
        "assembly_items": [
            {"id": f"turn_{t1['id']}", "type": "turn", "turn_id": t1["id"]},
            {"id": "sep_mid", "type": "separator", "sep_kind": "comma"},
        ]
    })
    t3 = pipe.execute_chat_turn(session_id=sid, engine="direct", text="gamma", pin_immediately=True)["turn"]
    sess = db.ensure_session(sid)
    assert [i["id"] for i in sess["assembly_items"]] == [f"turn_{t1['id']}", "sep_mid", f"turn_{t3['id']}"]
    assert pipe.assemble_session_output(sid)["prompt"] == "alpha, gamma"

    # Bug #3: Separator-only assembly_items still triggers external_text lazy pull in frozen draft & preserves items in snapshot
    sid_sep = "sess_sep_lazy"
    db.update_session(sid_sep, {"assembly_items": [{"id": "s_only", "type": "separator", "sep_kind": "comma"}]})
    assert node.check_lazy_status(
        prompt="1girl, {{ external }}",
        queue_mode="frozen",
        composer_state=json.dumps({"session_id": sid_sep}),
        external_text=None,
    ) == ["external_text"]
    snap_state = {
        "session_id": sid_sep,
        "cached_output_snapshot": {"session_id": sid_sep, "prompt": "SNAP_OK", "negative": "", "raw_prompt": "SNAP_OK"},
    }
    snap_asm = pipe.assemble_session_output(sid_sep, composer_state=snap_state)
    assert snap_asm["mode"] == "snapshot"
    assert [i["id"] for i in snap_asm["assembly_items"]] == ["s_only"]
    assert [i["id"] for i in snap_asm["session"]["assembly_items"]] == ["s_only"]

    # Bug #5a: Multiple separators after empty slot: [t1, sepA, empty, sepB, sepC, t2] -> keeps sepA, drops sepB, keeps sepC
    db.update_session(sid, {
        "assembly_items": [
            {"id": f"turn_{t1['id']}", "type": "turn", "turn_id": t1["id"]},
            {"id": "sepA", "type": "separator", "sep_kind": "comma"},
            {"id": "ext_empty", "type": "external", "label": "Ext"},
            {"id": "sepB", "type": "separator", "sep_kind": "newline"},
            {"id": "sepC", "type": "separator", "sep_kind": "newline"},
            {"id": f"turn_{t2['id']}", "type": "turn", "turn_id": t2["id"]},
        ]
    })
    assert pipe.assemble_session_output(sid, external_text="")["prompt"] == "alpha, \nbeta"

    # Bug #5b & #5c: Whitespace-only IDs rejected + reserved turn_N / latest IDs cannot be hijacked by earlier items
    norm = db._normalize_assembly_items([
        {"id": "   ", "type": "text", "label": "T", "content": "hi"},
        {"id": "   ", "type": "external", "label": "E"},
        {"id": f"turn_{t1['id']}", "type": "text", "label": "HijackTurn", "content": "x"},
        {"id": "latest", "type": "separator", "sep_kind": "comma"},
        {"type": "turn", "turn_id": t1["id"]},
        {"type": "latest"},
    ])
    assert all(i["id"].strip() for i in norm)
    assert len({i["id"] for i in norm}) == len(norm)
    assert [i for i in norm if i["type"] == "turn"][0]["id"] == f"turn_{t1['id']}"
    assert [i for i in norm if i["type"] == "latest"][0]["id"] == "latest"

    # Bug #5d: Edge-stripped leading sep does not defeat legacy join_mode='comma', and comma-only content avoids leading ', '
    db.update_session(sid, {
        "join_mode": "comma",
        "assembly_items": [
            {"id": "sep_lead_only", "type": "separator", "sep_kind": "newline"},
            {"id": f"turn_{t1['id']}", "type": "turn", "turn_id": t1["id"]},
            {"id": f"turn_{t2['id']}", "type": "turn", "turn_id": t2["id"]},
        ],
    })
    assert pipe.assemble_session_output(sid)["prompt"] == "alpha, beta"

    db.update_session(sid, {
        "assembly_items": [
            {"id": "txt_comma_only", "type": "text", "label": "Comma", "content": ","},
            {"id": "sep_c1", "type": "separator", "sep_kind": "comma"},
            {"id": f"turn_{t2['id']}", "type": "turn", "turn_id": t2["id"]},
        ],
    })
    assert pipe.assemble_session_output(sid)["prompt"] == "beta"


def test_skill_sentinel_filters_commas_ast_and_pipeline_fallbacks(tmp_path):
    cfg, db, wc, lc, llm, pipe = _make_env(tmp_path)

    # Bug #4: Case-insensitive sentinel stripping survives Jinja filters + inline comma cleanup
    q_filtered = prepare_q_payload(
        "{{ skill('expand_nl') | lower }}, 1girl, {{ skill('refine_tags') | upper }}, solo, {{ skill('zh_to_prompt') | title }}",
        wildcards=wc,
        db=db,
        config_manager=cfg,
    )
    assert q_filtered["rendered_text"] == "1girl, solo"
    assert [s["id"] for s in q_filtered["resolved_skills"]] == ["expand_nl", "refine_tags", "zh_to_prompt"]

    # Bug #4b: AST-based template_uses_skill handles {% set %} and string literals with '}}'
    assert template_uses_skill("{% set s = 'describe_image' %}{{ skill(s) }}", "describe_image") is True
    assert template_uses_skill("{{ '}}' ~ skill('看图') }}", "describe_image") is True
    assert template_uses_skill("{{ skill('expand_nl') }}", "看图") is False

    # Bug #6: preview_cpu_only without session_id renders Jinja2, and run(llm_combine='append') uses Q-rendered prior_base
    db.create_prompt(title="StyleA", content="masterpiece, oil painting", kind="full")
    prev = pipe.preview_cpu_only(prompt="{{ tpl('StyleA') }}, {{ wc('lighting') }}", seed=3)
    assert prev["prompt"] == "masterpiece, oil painting, golden hour"

    run_res = pipe.run(
        prompt="{{ skill('expand_nl') }} 1girl, {{ wc('lighting') }}",
        engine="llm:local-gguf-default",
        composer_state={"llm_combine": "append"},
        auto_archive=False,
    )
    assert "{{" not in run_res["prompt"]
    assert "1girl, golden hour" in run_res["prompt"]
    assert "OUT::1girl, golden hour" in run_res["prompt"]


def test_dev_mock_llm_describe_image_without_image_and_routes_external_text(tmp_path):
    from dev.dev_server import DevMockLLM

    cfg, db, wc, lc, llm, pipe = _make_env(tmp_path)
    real_llm = LLMEngine(config_manager=cfg, lifecycle=lc)
    mock = DevMockLLM(real_llm, lc)

    # Bug #2: describe_image without image_paths must NOT claim "Based on the attached reference image"
    no_img = mock.generate(
        user_text="make it dusk",
        task="auto",
        custom_system_prompt=DEFAULT_TASK_PROMPTS["describe_image"],
        image_paths=[],
    )
    assert no_img["task"] == "describe_image"
    assert "Based on the attached reference image" not in no_img["text"]
    assert "make it dusk" in no_img["text"]

    # With image_paths, vision mock output is preserved
    with_img = mock.generate(
        user_text="make it dusk",
        task="auto",
        custom_system_prompt=DEFAULT_TASK_PROMPTS["describe_image"],
        image_paths=["dummy.png"],
    )
    assert with_img["used_vision"] is True
    assert "Based on the attached reference image" in with_img["text"]

    # Bug #7: REST routes forward external_text consistently and /assemble handles ValueError as 400
    import xcn_every_prompt.config as cfg_mod
    import xcn_every_prompt.database as db_mod
    import xcn_every_prompt.pipeline as pipe_mod
    import xcn_every_prompt.routes as routes_mod

    orig_cfg = cfg_mod._default_config_manager
    orig_db = db_mod._default_db
    orig_pipe = pipe_mod._default_pipeline
    orig_reg = routes_mod._ROUTES_REGISTERED
    orig_server = sys.modules.get("server")

    try:
        app = web.Application()
        table = web.RouteTableDef()
        fake_server_mod = types.ModuleType("server")

        class _Shim:
            instance = types.SimpleNamespace(routes=table)

        fake_server_mod.PromptServer = _Shim
        sys.modules["server"] = fake_server_mod

        cfg_mod._default_config_manager = cfg
        db_mod._default_db = db
        pipe_mod._default_pipeline = pipe
        routes_mod._ROUTES_REGISTERED = False
        assert routes_mod.register_routes() is True
        app.add_routes(table)

        async def _check():
            async with TestClient(TestServer(app)) as client:
                r_turn = await client.post(
                    "/xcn_every_prompt/sessions/s_route/turns",
                    json={"engine": "direct", "text": "1girl, {{ external }}", "external_text": "EXT_FROM_TURN"},
                )
                assert r_turn.status == 200
                d_turn = await r_turn.json()
                assert d_turn["prompt"] == "1girl, EXT_FROM_TURN"

                await client.put(
                    "/xcn_every_prompt/sessions/s_route",
                    json={"assembly_items": [{"id": "ext_slot", "type": "external", "label": "Ext"}]},
                )
                r_asm = await client.post(
                    "/xcn_every_prompt/sessions/s_route/assemble",
                    json={"external_text": "EXT_FROM_ASM"},
                )
                assert r_asm.status == 200
                d_asm = await r_asm.json()
                assert d_asm["assembled"]["prompt"] == "EXT_FROM_ASM"

                r_bad = await client.post(
                    "/xcn_every_prompt/sessions/s_route_empty/assemble",
                    json={"draft_prompt": "{{ bad_syntax"},
                )
                assert r_bad.status == 400
                d_bad = await r_bad.json()
                assert d_bad["ok"] is False

                r_run = await client.post(
                    "/xcn_every_prompt/composer/run",
                    json={"engine": "direct", "text": "", "prompt": "hi {{ external }}", "external_text": "EXT_RUN", "record_history": False},
                )
                assert r_run.status == 200
                d_run = await r_run.json()
                assert d_run["prompt"] == "hi EXT_RUN"

        asyncio.run(_check())
    finally:
        cfg_mod._default_config_manager = orig_cfg
        db_mod._default_db = orig_db
        pipe_mod._default_pipeline = orig_pipe
        routes_mod._ROUTES_REGISTERED = orig_reg
        if orig_server is None:
            sys.modules.pop("server", None)
        else:
            sys.modules["server"] = orig_server


def test_sent_q_bubble_stores_rendered_text_and_assembly_preserves_processed_turns(tmp_path):
    """Q->Process->A: sent bubbles always persist rendered Q text (no raw {{ ... }}),
    and Output Assembly concatenates already-processed bubble outputs verbatim without re-rolling wildcards."""
    cfg, db, wc, lc, llm, pipe = _make_env(tmp_path)
    sid = "sess_rendered_q"

    # 1) Template turn renders Jinja2 into BOTH request.text and response_text
    r_tpl = pipe.execute_chat_turn(
        session_id=sid,
        engine="template",
        text="1girl, {{ pick('golden sunset', 'starry rooftop') }}, {{ wc('lighting') }}",
        seed=42,
    )
    t_tpl = r_tpl["turn"]
    assert "{{" not in t_tpl["request"]["text"] and "}}" not in t_tpl["request"]["text"]
    assert "golden hour" in t_tpl["request"]["text"]
    assert t_tpl["request"]["text"] == t_tpl["response_text"]
    assert t_tpl["request"].get("rendered_from_template") is True
    assert "{{ pick(" in str(t_tpl["request"].get("raw_template") or "")

    # 2) LLM turn stores rendered Q request (no raw {{ ... }})
    r_llm = pipe.execute_chat_turn(
        session_id=sid,
        engine="llm:local-gguf-default",
        text="1girl, {{ wc('lighting') }}",
        seed=7,
    )
    t_llm = r_llm["turn"]
    assert "{{" not in t_llm["request"]["text"]
    assert t_llm["request"]["text"] == "1girl, golden hour"
    assert t_llm["request"].get("rendered_from_template") is True

    # 3) Output Assembly takes already-processed bubble outputs verbatim (does NOT re-roll {a|b} or __lighting__)
    t_literal = db.add_turn(
        session_id=sid,
        engine="llm:local-gguf-default",
        model_used="spy:local-gguf-default",
        request_data={"modality": "text", "text": "literal braces"},
        response_text="1girl, {keep|braces}, __lighting__",
    )
    db.update_session(
        sid,
        {
            "assembly_items": [
                {"id": f"turn_{t_literal['id']}", "type": "turn", "turn_id": t_literal["id"]},
            ]
        },
    )
    asm = pipe.assemble_session_output(sid, seed=99)
    assert asm["prompt"] == "1girl, {keep|braces}, __lighting__"


def test_unified_render_stage_feeds_all_process_engines_with_raw_and_rendered(tmp_path):
    """Q -> Render -> Process -> A: Direct/Template, LLM, Tagger, and legacy Random all persist
    both raw_template and deterministic rendered_text via one unified single-pass Render stage."""
    import io
    from PIL import Image

    cfg, db, wc, lc, llm, pipe = _make_env(tmp_path)
    sid = "sess_unified_render"
    db.create_prompt(title="BaseHero", content="1girl, silver hair", kind="full")

    # 1) Direct/Template with skill + wildcard: single-pass full_rendered_text expands both deterministically
    r_direct = pipe.execute_chat_turn(
        session_id=sid,
        engine="template",
        text="{{ skill('refine_tags') }} {{ preset('BaseHero') }}, {{ wc('lighting') }}",
        seed=12,
    )
    req_d = r_direct["turn"]["request"]
    assert req_d["raw_template"] == "{{ skill('refine_tags') }} {{ preset('BaseHero') }}, {{ wc('lighting') }}"
    assert DEFAULT_TASK_PROMPTS["refine_tags"] in req_d["rendered_text"]
    assert "1girl, silver hair, golden hour" in req_d["rendered_text"]
    assert r_direct["turn"]["response_text"] == req_d["rendered_text"]

    # 2) LLM with skill + wildcard + pick: Process receives deterministic body + skill system prompt,
    #    and sender bubble preserves BOTH raw_template and full rendered_text for Rendered/RAW toggle
    r_llm = pipe.execute_chat_turn(
        session_id=sid,
        engine="llm:local-gguf-default",
        text="{{ skill('expand_nl') }} {{ preset('BaseHero') }}, {{ wc('lighting') }}",
        seed=12,
    )
    req_l = r_llm["turn"]["request"]
    assert req_l["raw_template"] == "{{ skill('expand_nl') }} {{ preset('BaseHero') }}, {{ wc('lighting') }}"
    assert req_l["text"] == "1girl, silver hair, golden hour"
    assert DEFAULT_TASK_PROMPTS["expand_nl"] in req_l["rendered_text"]
    assert "1girl, silver hair, golden hour" in req_l["rendered_text"]
    assert llm.calls[-1]["user_text"] == "1girl, silver hair, golden hour"
    assert llm.calls[-1]["custom_system_prompt"] == DEFAULT_TASK_PROMPTS["expand_nl"]

    # 3) Plain text LLM turn also preserves both raw_template and rendered_text
    r_plain = pipe.execute_chat_turn(
        session_id=sid,
        engine="llm:local-gguf-default",
        text="make it cinematic",
        seed=12,
    )
    assert r_plain["turn"]["request"]["raw_template"] == "make it cinematic"
    assert r_plain["turn"]["request"]["rendered_text"] == "make it cinematic"

    # 4) Tagger with optional text still passes through Render first and records both raw & rendered
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (20, 40, 60)).save(buf, format="PNG")
    att = pipe.attachments.save_bytes(buf.getvalue(), "t.png")
    r_tag = pipe.execute_chat_turn(
        session_id=sid,
        engine="tagger",
        text="{{ wc('lighting') }}",
        attachments=[att],
        seed=12,
    )
    assert r_tag["turn"]["request"]["raw_template"] == "{{ wc('lighting') }}"
    assert r_tag["turn"]["request"]["rendered_text"] == "golden hour"


