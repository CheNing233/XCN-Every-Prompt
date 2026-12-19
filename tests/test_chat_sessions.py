"""Unit tests for Q->Process->A Chat Sessions, Pin-to-Assemble, Multi-turn Context, and Frozen vs Live execution."""

import io
import json
from pathlib import Path
from PIL import Image

from xcn_every_prompt.config import ConfigManager
from xcn_every_prompt.database import PromptDatabase
from xcn_every_prompt.lifecycle import ModelLifecycleManager
from xcn_every_prompt.nodes import XCN_EveryPrompt
from xcn_every_prompt.pipeline import AttachmentStore, PromptPipeline
from xcn_every_prompt.wildcards import WildcardEngine


class SpyWD14:
    def __init__(self, lc: ModelLifecycleManager):
        self.lc = lc
        self.calls = 0
        self.lc.register_unloader("wd14", lambda: None)

    def tag_images(self, images, overrides=None):
        self.calls += 1
        self.lc.acquire("wd14", "spy-wd14", free_comfy_vram=False)
        try:
            return {"model": "wd-eva02-canary", "tags_text": "1girl, march 7th, twintails, strawberry crepe"}
        finally:
            self.lc.release("wd14", unload_slot=True)


class SpyLLM:
    def __init__(self, lc: ModelLifecycleManager):
        self.lc = lc
        self.calls = []
        self.lc.register_unloader("llm", lambda: None)

    def profile_supports_vision(self, profile):
        return False

    def generate(self, *, user_text, task, profile_id, image_paths=None, history_messages=None, custom_system_prompt="", seed=None):
        self.lc.acquire("llm", f"spy:{profile_id}", free_comfy_vram=False)
        try:
            self.calls.append({"profile_id": profile_id, "user_text": user_text, "history": list(history_messages or [])})
            return {
                "ok": True,
                "text": f"[{profile_id}] Refined ({user_text}) with {len(history_messages or []) // 2} prior turns",
                "used_vision": False,
                "provider": "spy",
                "model": f"model-{profile_id}",
            }
        finally:
            self.lc.release("llm", unload_slot=True)


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (24, 24), (80, 120, 200)).save(buf, format="PNG")
    return buf.getvalue()


def test_multistep_wd14_then_two_llms_pin_1_and_3_frozen_vs_live(tmp_path):
    from tests._llm_fixtures import seed_test_llm_profiles

    cfg = ConfigManager(data_dir=tmp_path / "data")
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    seed_test_llm_profiles(cfg)
    db = PromptDatabase(tmp_path / "data" / "every_prompt.db")
    wc = WildcardEngine(config_manager=cfg, index_dir=tmp_path / "idx")
    lc = ModelLifecycleManager()
    wd14 = SpyWD14(lc)
    llm = SpyLLM(lc)
    store = AttachmentStore(tmp_path / "att")
    att = store.save_bytes(_png_bytes(), "ref.png")

    pipe = PromptPipeline(config_manager=cfg, db=db, wildcards=wc, wd14=wd14, llm=llm, attachments=store)
    node = XCN_EveryPrompt(pipeline=pipe)
    sid = "sess_mix"

    # Turn 1: WD14 Image Tagger (image only -> tags)
    r1 = pipe.execute_chat_turn(session_id=sid, engine="tagger", attachments=[att])
    t1 = r1["turn"]
    assert t1["seq"] == 1
    assert t1["request"]["modality"] == "image"
    assert t1["request"]["text"] == ""
    assert "march 7th" in t1["response_text"]
    assert r1["assembled"]["mode"] == "auto_latest"
    assert len(db.list_session_images(sid)) == 1

    # Turn 2: LLM A builds on Turn 1 automatically via multi-turn context!
    r2 = pipe.execute_chat_turn(session_id=sid, engine="llm:local-gguf-default", text="扩写成夜景", use_context=True)
    t2 = r2["turn"]
    assert t2["seq"] == 2
    assert len(llm.calls[0]["history"]) == 2  # Turn 1 user+assistant context injected!
    assert "march 7th" in llm.calls[0]["history"][1]["content"]

    # Turn 3: Switch to LLM B
    r3 = pipe.execute_chat_turn(session_id=sid, engine="llm:lmstudio-api", text="更电影感一点", use_context=True)
    t3 = r3["turn"]
    assert t3["seq"] == 3
    assert len(llm.calls[1]["history"]) == 4  # Turns 1 & 2 included!

    # Pin Turn #1 (WD14) + Turn #3 (LLM B), skipping Turn #2!
    db.update_turn(t1["id"], {"pinned": True})
    db.update_turn(t3["id"], {"pinned": True})

    # Reorder pins cleanly via drag-reorder API: put #3 BEFORE #1, ignore unpinned #2, then restore #1 before #3
    db.reorder_pins(sid, [t3["id"], t2["id"], t1["id"]])
    rev_asm = pipe.assemble_session_output(sid)
    assert rev_asm["selected_seqs"] == [3, 1]
    assert rev_asm["prompt"].index("[lmstudio-api]") < rev_asm["prompt"].index("march 7th")
    db.reorder_pins(sid, [t1["id"], t3["id"]])

    # Snapshot from sid must NOT leak into a brand-new blank session, while still working for same session
    stale_state = {
        "session_id": "sess_brand_new",
        "cached_output_snapshot": {"session_id": sid, "prompt": "OLD PROMPT", "negative": "", "raw_prompt": "OLD PROMPT"},
    }
    blank_asm = pipe.assemble_session_output("sess_brand_new", composer_state=stale_state)
    assert blank_asm["mode"] == "empty"
    assert blank_asm["prompt"] == ""
    portable_state = {
        "session_id": "sess_portable_only",
        "cached_output_snapshot": {"session_id": "sess_portable_only", "prompt": "PORTABLE", "negative": "", "raw_prompt": "PORTABLE"},
    }
    portable_asm = pipe.assemble_session_output("sess_portable_only", composer_state=portable_state)
    assert portable_asm["mode"] == "snapshot"
    assert portable_asm["prompt"] == "PORTABLE"

    # Star Turn #3 into Library
    starred = db.star_turn_to_library(t3["id"], title="电影感夜景润色")
    assert starred["turn"]["starred"] is True
    assert db.get_prompt(starred["prompt"]["id"])["title"] == "电影感夜景润色"

    # Frozen Queue Execution -> MUST return #1 + #3 in 0ms with ZERO extra WD14 or LLM calls!
    wd14_calls_before = wd14.calls
    llm_calls_before = len(llm.calls)
    state_json = json.dumps({"session_id": sid})

    assert node.check_lazy_status(engine="tagger", queue_mode="frozen", composer_state=state_json) == []

    frozen_out = node.execute(
        prompt="",
        engine="llm:lmstudio-api",
        llm_task="auto",
        queue_mode="frozen",
        seed=99,
        auto_archive=True,
        composer_state=state_json,
    )
    assert len(frozen_out["result"]) == 3
    pos, out_sid, out_seed = frozen_out["result"]
    assert out_sid == sid
    assert out_seed == 99
    assert "1girl, march 7th, twintails, strawberry crepe" in pos
    assert "[lmstudio-api] Refined (更电影感一点)" in pos
    assert "[local-gguf-default]" not in pos  # Turn #2 was NOT pinned!
    assert wd14.calls == wd14_calls_before
    assert len(llm.calls) == llm_calls_before

    # Now enable append_latest + Live Queue Execution with Random Library!
    db.update_session(sid, {"append_latest": True})
    db.create_prompt(title="Random Action", content="dynamic pose, windswept hair", kind="full")
    live_out = node.execute(
        prompt="",
        engine="random_library",
        llm_task="auto",
        queue_mode="live",
        seed=7,
        auto_archive=True,
        composer_state=state_json,
    )
    assert len(live_out["result"]) == 3
    pos_live, live_sid, live_seed = live_out["result"]
    assert live_sid == sid
    assert live_seed == 7
    # Should keep Pinned #1 + #3 AND append the brand-new Turn #4 from Live Random!
    assert "march 7th" in pos_live
    assert "[lmstudio-api]" in pos_live
    assert "turn_added" in live_out["ui"]
    assert live_out["ui"]["turn_added"][0]["seq"] == 4


def test_jinja2_templates_unified_assembly_and_text_only_llm_notice(tmp_path):
    from tests._llm_fixtures import seed_test_llm_profiles

    cfg = ConfigManager(data_dir=tmp_path / "data")
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    seed_test_llm_profiles(cfg)
    db = PromptDatabase(tmp_path / "data" / "every_prompt.db")
    wc_dir = tmp_path / "wildcards"
    wc_dir.mkdir(parents=True, exist_ok=True)
    (wc_dir / "lighting.txt").write_text("golden hour\nmoonlight\n", encoding="utf-8")
    cfg.update({"paths": {"extra_wildcard_dirs": [str(wc_dir)]}})
    wc = WildcardEngine(config_manager=cfg, index_dir=tmp_path / "idx")
    lc = ModelLifecycleManager()
    wd14 = SpyWD14(lc)
    llm = SpyLLM(lc)
    store = AttachmentStore(tmp_path / "att")
    att = store.save_bytes(_png_bytes(), "ref.png")

    db.create_prompt(title="Quality Prefix", content="masterpiece, best quality", kind="prefix")
    db.create_prompt(title="Anima Full", content="1girl, silver hair, rooftops", kind="full")

    pipe = PromptPipeline(config_manager=cfg, db=db, wildcards=wc, wd14=wd14, llm=llm, attachments=store)
    node = XCN_EveryPrompt(pipeline=pipe)
    sid = "sess_jinja"

    # 1) Template pass-through renders Jinja2 wc(), random_lib(), pick(), preset(), and external
    t_res = pipe.execute_chat_turn(
        session_id=sid,
        engine="template",
        text="{{ preset('Quality Prefix') }}, {{ random_lib(kind='full') }}, {{ wc('lighting') }}, {{ pick('smile', 'smirk') }}, {{ external }}",
        external_text="from upstream node",
        seed=42,
    )
    t1 = t_res["turn"]
    assert "masterpiece, best quality" in t1["response_text"]
    assert "1girl, silver hair, rooftops" in t1["response_text"]
    assert ("golden hour" in t1["response_text"]) or ("moonlight" in t1["response_text"])
    assert "from upstream node" in t1["response_text"]

    # 2) Text-only LLM with attached image gracefully ignores image & returns user notice (NO hidden WD14 call!)
    wd14_before = wd14.calls
    llm_res = pipe.execute_chat_turn(
        session_id=sid,
        engine="llm:local-gguf-default",
        text="润色一下 {{ wc('lighting') }}",
        attachments=[att],
        seed=42,
    )
    t2 = llm_res["turn"]
    assert wd14.calls == wd14_before  # Did NOT silently invoke WD14
    assert "仅支持文本" in llm_res["notice"]
    assert llm_res["used_vision"] is False
    assert ("golden hour" in llm.calls[-1]["user_text"]) or ("moonlight" in llm.calls[-1]["user_text"])

    # 3) Unified draggable assembly_items: [text(Jinja2) -> turn #1 -> external -> turn #2]
    db.update_session(
        sid,
        {
            "join_mode": "comma",
            "assembly_items": [
                {"id": "txt_prefix", "type": "text", "label": "前缀", "content": "{{ preset('Quality Prefix') }}"},
                {"id": f"turn_{t1['id']}", "type": "turn", "turn_id": t1["id"]},
                {"id": "ext_mid", "type": "external", "label": "外部输入"},
                {"id": f"turn_{t2['id']}", "type": "turn", "turn_id": t2["id"]},
            ],
        },
    )
    state_json = json.dumps({"session_id": sid})
    # Even in Frozen mode, having an external capsule pulls wired external_text (when connected), skips when unwired
    assert node.check_lazy_status(queue_mode="frozen", composer_state=state_json) == []
    assert node.check_lazy_status(queue_mode="frozen", composer_state=state_json, external_text=None) == ["external_text"]
    asm = pipe.assemble_session_output(sid, composer_state=state_json, seed=7, external_text="EXT_INJECTED")
    assert asm["prompt"].startswith("masterpiece, best quality")
    assert "EXT_INJECTED" in asm["prompt"]
    assert asm["prompt"].index("1girl, silver hair") < asm["prompt"].index("EXT_INJECTED") < asm["prompt"].index("[local-gguf-default]")

    # 4) Frozen draft referencing {{ external }} pulls wired external_text, skips when unwired
    empty_state = json.dumps({"session_id": "sess_empty_ext"})
    assert node.check_lazy_status(prompt="portrait, {{ external }}", queue_mode="frozen", composer_state=empty_state) == []
    assert node.check_lazy_status(
        prompt="portrait, {{ external }}", queue_mode="frozen", composer_state=empty_state, external_text=None
    ) == ["external_text"]

    # 5) Invalid Jinja2 syntax validation rejects typos before saving
    from xcn_every_prompt.template_engine import validate_prompt_template
    import pytest

    with pytest.raises(ValueError, match="Jinja2"):
        validate_prompt_template("{{ unclosed_expr")


def test_full_session_history_vs_current_input_only_context(tmp_path):
    """use_context=True feeds the full non-muted session timeline; use_context=False sends only the current input."""
    from tests._llm_fixtures import seed_test_llm_profiles

    cfg = ConfigManager(data_dir=tmp_path / "data_ctx")
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    seed_test_llm_profiles(cfg)
    db = PromptDatabase(tmp_path / "data_ctx" / "test.db")
    wc = WildcardEngine(config_manager=cfg, index_dir=tmp_path / "idx_ctx")
    lc = ModelLifecycleManager()
    wd14 = SpyWD14(lc)
    llm = SpyLLM(lc)
    store = AttachmentStore(tmp_path / "data_ctx" / "att")
    pipe = PromptPipeline(config_manager=cfg, db=db, wildcards=wc, wd14=wd14, llm=llm, attachments=store)

    sid = "sess_ctx_modes"
    for i in range(1, 9):
        pipe.execute_chat_turn(session_id=sid, engine="template", text=f"seed_turn_{i}", auto_archive=False)

    # 1) Full history mode (use_context=True): receives ALL 8 prior turns (no silent 6-turn cutoff)
    res_full = pipe.execute_chat_turn(
        session_id=sid,
        engine="llm:local-gguf-default",
        text="结合全部历史整理最终提示词",
        use_context=True,
        auto_archive=False,
    )
    assert len(llm.calls[-1]["history"]) == 8  # 8 SpeakOnly user turns (no duplicate echo)
    assert res_full["turn"]["request"]["context_seqs"] == list(range(1, 9))
    assert "附带历史 8轮" in res_full["turn"]["request"]["params_summary"]

    # 2) Current-input-only mode (use_context=False, e.g. ToriiGate single-shot model): receives 0 history messages
    res_single = pipe.execute_chat_turn(
        session_id=sid,
        engine="llm:local-gguf-default",
        text="只看这一次输入生成标签",
        use_context=False,
        auto_archive=False,
    )
    assert llm.calls[-1]["history"] == []
    assert res_single["turn"]["request"]["context_seqs"] == []
    assert "仅本次输入" in res_single["turn"]["request"]["params_summary"]



