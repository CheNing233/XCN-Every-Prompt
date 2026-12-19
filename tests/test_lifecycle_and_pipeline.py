"""Unit tests for serial ModelLifecycleManager, ComfyUI lazy node evaluation, and full PromptPipeline."""

import json
import os
from pathlib import Path
from PIL import Image

from xcn_every_prompt.config import ConfigManager
from xcn_every_prompt.database import PromptDatabase
from xcn_every_prompt.lifecycle import ModelLifecycleManager
from xcn_every_prompt.nodes import XCN_EveryPrompt
from xcn_every_prompt.pipeline import AttachmentStore, PromptPipeline
from xcn_every_prompt.wildcards import WildcardEngine


class FakeWD14:
    def __init__(self, lifecycle: ModelLifecycleManager, events: list):
        self.lifecycle = lifecycle
        self.events = events
        self.lifecycle.register_unloader("wd14", self.unload)

    def unload(self):
        self.events.append("wd14:unload")

    def tag_images(self, images, overrides=None):
        self.lifecycle.acquire("wd14", "fake-wd14", free_comfy_vram=False)
        try:
            self.events.append(f"wd14:infer:{len(images)}")
            return {"model": "fake-wd14.safetensors", "tags_text": "1girl, censored, uncensored, blue hair"}
        finally:
            self.lifecycle.release("wd14", unload_slot=True)


class FakeLLM:
    def __init__(self, lifecycle: ModelLifecycleManager, events: list, vision: bool = False):
        self.lifecycle = lifecycle
        self.events = events
        self.vision = vision
        self.lifecycle.register_unloader("llm", self.unload)

    def unload(self):
        self.events.append("llm:unload")

    def profile_supports_vision(self, profile):
        return self.vision

    def generate(self, *, user_text, task, profile_id, image_paths=None, history_messages=None, custom_system_prompt="", seed=None):
        self.lifecycle.acquire("llm", f"fake-llm:{profile_id}", free_comfy_vram=False)
        try:
            self.events.append(f"llm:infer:vision={bool(image_paths)}")
            if image_paths:
                return {"ok": True, "text": f"VLM caption ({user_text})", "used_vision": True, "provider": "fake", "model": "fake-vlm"}
            return {"ok": True, "text": f"Expanded NL from: {user_text}", "used_vision": False, "provider": "fake", "model": "fake-llm"}
        finally:
            self.lifecycle.release("llm", unload_slot=True)


def _make_sample_png(tmp_path: Path) -> bytes:
    import io

    img = Image.new("RGB", (32, 32), color=(120, 180, 240))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_attachment_store_blocks_path_traversal(tmp_path):
    store = AttachmentStore(tmp_path / "att")
    meta = store.save_bytes(_make_sample_png(tmp_path), "ref.png")
    assert store.resolve_safe(meta["filename"]) is not None
    assert store.resolve_safe("../outside.png") is None
    assert store.resolve_safe("..\\outside.png") is None
    assert store.resolve_safe("/etc/passwd") is None


def test_node_lazy_evaluation_skips_unused_ports():
    node = XCN_EveryPrompt()
    # Frozen mode must NEVER pull wired image or external_text regardless of engine
    assert node.check_lazy_status(prompt="1girl", engine="tagger", queue_mode="frozen", image=None, external_text=None) == []
    assert node.check_lazy_status(prompt="", engine="external", queue_mode="frozen", image=None, external_text=None) == []
    # Live direct & random modes must NEVER pull image or external_text
    assert node.check_lazy_status(prompt="1girl", engine="direct", queue_mode="live", image=None, external_text=None) == []
    assert node.check_lazy_status(prompt="", engine="random_library", queue_mode="live", image=None, external_text=None) == []
    # Unwired optional ports (omitted kwargs) must NEVER be requested in Live mode (uploaded attachments work!)
    assert node.check_lazy_status(prompt="", engine="tagger", queue_mode="live") == []
    assert node.check_lazy_status(prompt="", engine="llm:default", llm_task="describe_image", queue_mode="live") == []
    assert node.check_lazy_status(prompt="", engine="external", queue_mode="live") == []
    # Connected-but-unevaluated optional ports (ComfyUI passes None) ARE requested when needed
    assert node.check_lazy_status(prompt="", engine="tagger", queue_mode="live", image=None, external_text=None) == ["image"]
    assert node.check_lazy_status(prompt="", engine="external", queue_mode="live", image=None, external_text=None) == ["external_text"]


def test_serial_wd14_then_llm_fallback_and_unload_order(tmp_path):
    from tests._llm_fixtures import seed_test_llm_profiles

    cfg = ConfigManager(data_dir=tmp_path / "data")
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    seed_test_llm_profiles(cfg)
    db = PromptDatabase(tmp_path / "data" / "every_prompt.db")
    wc = WildcardEngine(config_manager=cfg, index_dir=tmp_path / "idx")
    lc = ModelLifecycleManager()
    events = []
    wd14 = FakeWD14(lc, events)
    llm = FakeLLM(lc, events, vision=False)
    store = AttachmentStore(tmp_path / "att")
    att = store.save_bytes(_make_sample_png(tmp_path), "sample.png")

    # Seed presets
    pref = db.create_prompt(title="body", content="large breasts, curvy", kind="prefix")
    art = db.create_prompt(title="artists", content="@omone hokoma agm", kind="artist")
    neg = db.create_prompt(title="neg", content="worst quality, lowres", kind="negative")

    pipe = PromptPipeline(config_manager=cfg, db=db, wildcards=wc, wd14=wd14, llm=llm, attachments=store)
    node = XCN_EveryPrompt(pipeline=pipe)

    state = json.dumps({
        "attachments": [att],
        "prefix_preset_id": pref["id"],
        "artist_preset_id": art["id"],
        "negative_preset_id": neg["id"],
        "rules_enabled": True,
        "llm_combine": "append",
    })

    # Turn 1 (WD14) -> auto-unload -> Turn 2 (Text-only LLM ignores image with notice) -> auto-unload!
    node.execute(
        prompt="",
        engine="tagger",
        llm_task="auto",
        queue_mode="live",
        seed=42,
        auto_archive=False,
        composer_state=state,
    )
    out = node.execute(
        prompt="change background to neon night",
        engine="llm:local-gguf-default",
        llm_task="auto",
        queue_mode="live",
        seed=42,
        auto_archive=True,
        composer_state=state,
    )
    assert len(out["result"]) == 3
    final_pos, out_sid, out_seed = out["result"]
    assert out_sid == "default"
    assert out_seed == 42
    assert "large breasts, curvy" in final_pos
    assert "@omone hokoma agm" in final_pos
    assert "Expanded NL from:" in final_pos
    assert out["ui"]["assembled"][0]["negative"] == "worst quality, lowres"
    assert lc.status()["state"] == "idle"
    assert lc.status()["active_slot"] is None

    # Verify strict serial ordering: wd14 infer -> wd14 unload -> llm infer -> final llm unload
    idx_wd14_infer = events.index("wd14:infer:1")
    idx_wd14_unload = events.index("wd14:unload", idx_wd14_infer + 1)
    idx_llm_infer = events.index("llm:infer:vision=False", idx_wd14_unload + 1)
    idx_llm_unload = events.index("llm:unload", idx_llm_infer + 1)
    assert idx_wd14_infer < idx_wd14_unload < idx_llm_infer < idx_llm_unload

    # Verify auto-history archived the prompt
    hist = db.list_history()
    assert len(hist) == 1
    assert hist[0]["final_prompt"] == final_pos


def test_native_vlm_path_skips_wd14(tmp_path):
    from tests._llm_fixtures import seed_test_llm_profiles

    cfg = ConfigManager(data_dir=tmp_path / "data")
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    seed_test_llm_profiles(cfg)
    db = PromptDatabase(tmp_path / "data" / "every_prompt.db")
    wc = WildcardEngine(config_manager=cfg, index_dir=tmp_path / "idx")
    lc = ModelLifecycleManager()
    events = []
    wd14 = FakeWD14(lc, events)
    vlm = FakeLLM(lc, events, vision=True)
    store = AttachmentStore(tmp_path / "att")
    att = store.save_bytes(_make_sample_png(tmp_path), "vlm.png")

    pipe = PromptPipeline(config_manager=cfg, db=db, wildcards=wc, wd14=wd14, llm=vlm, attachments=store)
    res = pipe.run(
        prompt="make it cyberpunk night",
        engine="llm:local-gguf-default",
        llm_task="describe_image",
        composer_state={"attachments": [att]},
    )
    assert res["used_vision"] is True
    assert "VLM caption (make it cyberpunk night)" in res["prompt"]
    assert not any(e.startswith("wd14:infer") for e in events)
    assert "llm:unload" in events


def test_real_environment_asset_auto_discovery(tmp_path):
    raw_root = os.environ.get("XCN_TEST_COMFY_ROOT", "").strip()
    if not raw_root:
        return
    comfy_root = Path(raw_root)
    if not comfy_root.is_dir():
        return
    cfg = ConfigManager(data_dir=tmp_path / "data", comfy_root=comfy_root)
    taggers = cfg.discover_tagger_models()
    llms = cfg.discover_llm_models()
    csvs = cfg.get_tag_csv_sources()

    assert isinstance(taggers, list)
    assert isinstance(llms, list)
    assert isinstance(csvs.get("main"), list)
    assert isinstance(csvs.get("translations"), list)
