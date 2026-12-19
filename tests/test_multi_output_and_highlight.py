"""End-to-end tests for Dynamic Multi-Output Ports O(String, j) / O(Image, k) and Highlight-to-Capsule."""

from __future__ import annotations

import io
import json
import pytest
from pathlib import Path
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
from xcn_every_prompt.pipeline import AttachmentStore, PromptPipeline
from xcn_every_prompt.wildcards import WildcardEngine


class _DummyLLM:
    def profile_supports_vision(self, profile):
        return True

    def generate(self, **kwargs):
        return {
            "provider": "mock",
            "model": "dummy-llm",
            "text": f"Refined::{kwargs.get('user_text', '')}",
            "used_vision": bool(kwargs.get("image_paths")),
        }


class _DummyWD14:
    def tag_images(self, images, overrides=None):
        return {"model": "dummy-wd14", "tags_text": "1girl, depth_test"}


def _make_png_bytes(size=(48, 32), color=(40, 140, 220)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def _make_env(tmp_path: Path, name: str):
    root = tmp_path / name
    cfg = ConfigManager(data_dir=root / "data")
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    db = PromptDatabase(root / "data" / "every_prompt.db")
    wc = WildcardEngine(config_manager=cfg, index_dir=root / "idx")
    lc = ModelLifecycleManager()
    store = AttachmentStore(root / "data" / "attachments")
    pipe = PromptPipeline(
        config_manager=cfg,
        db=db,
        wildcards=wc,
        wd14=_DummyWD14(),
        llm=_DummyLLM(),
        attachments=store,
    )
    return cfg, db, store, pipe


def test_dynamic_return_types_contract_and_no_output_is_list():
    # Default /object_info exposes prompt (STRING), fixed session_id (STRING), fixed seed (INT); dynamic indices >= 3 return '*'
    assert json.loads(json.dumps(XCN_EveryPrompt.RETURN_TYPES)) == ["STRING", "STRING", "INT"]
    assert XCN_EveryPrompt.RETURN_NAMES == ("prompt", "session_id", "seed")
    assert XCN_EveryPrompt.RETURN_TYPES[0] == "STRING"
    assert XCN_EveryPrompt.RETURN_TYPES[1] == "STRING"
    assert XCN_EveryPrompt.RETURN_TYPES[2] == "INT"
    assert XCN_EveryPrompt.RETURN_TYPES[3] == "*"
    assert XCN_EveryPrompt.RETURN_TYPES[9] == "*"
    assert not hasattr(XCN_EveryPrompt, "OUTPUT_IS_LIST")


def test_multi_string_highlight_snippet_and_image_outputs_execute_cleanly(tmp_path):
    _, db, store, pipe = _make_env(tmp_path, "multi_out")
    sid = "sess_multi_01"
    db.ensure_session(sid, title="多路输出测试")

    att_ref = store.save_bytes(_make_png_bytes((64, 48), (220, 80, 90)), "ref_face.png")
    att_depth = store.save_bytes(_make_png_bytes((32, 32), (10, 200, 120)), "depth_map.png")

    t1 = pipe.execute_chat_turn(
        session_id=sid,
        engine="template",
        text="1girl, silver hair, neon city street, cinematic rim lighting",
        attachments=[att_ref],
        auto_archive=False,
    )["turn"]
    # Simulate an engine/API turn that also produced an output image in response_meta.attachments
    t2 = db.add_turn(
        session_id=sid,
        engine="llm:default",
        model_used="mock:api-image",
        request_data={"text": "generate depth map and style tags", "attachments": []},
        response_text="cyberpunk palette, volumetric fog, ultra detailed",
        response_meta={"attachments": [att_depth]},
    )

    # Session image pool MUST expose both A-turn response images and Q-turn input attachments
    pool = db.list_session_images(sid)
    pool_roles = {img["filename"]: img["source_role"] for img in pool}
    assert pool_roles[att_depth["filename"]] == "response"
    assert pool_roles[att_ref["filename"]] == "request"

    # Configure 4 dynamic outputs:
    # Slot 0: prompt (STRING) = #1 + ", " + highlight snippet from #2
    # Slot 1: style_only (STRING) = single capsule (no separator -> direct output!)
    # Slot 2: depth_map (IMAGE) = bound attachment from Turn #2 output
    # Slot 3: wired_passthrough (IMAGE) = wired image pass-through
    db.update_session(
        sid,
        {
            "outputs": [
                {
                    "id": "out_prompt",
                    "name": "prompt",
                    "kind": "string",
                    "items": [
                        {"id": f"turn_{t1['id']}", "type": "turn", "turn_id": t1["id"]},
                        {"id": "sep_c", "type": "separator", "sep_kind": "comma"},
                        {
                            "id": "txt_clip",
                            "type": "text",
                            "label": "volumetric fog",
                            "content": "volumetric fog",
                            "source_turn_id": t2["id"],
                            "source_seq": t2["seq"],
                            "source_role": "response",
                        },
                    ],
                },
                {
                    "id": "out_style",
                    "name": "style_only",
                    "kind": "string",
                    "items": [
                        {"id": f"turn_{t2['id']}", "type": "turn", "turn_id": t2["id"]},
                    ],
                },
                {
                    "id": "out_depth",
                    "name": "depth_map",
                    "kind": "image",
                    "source": "attachment",
                    "filename": att_depth["filename"],
                    "image_name": "depth_map.png",
                    "turn_seq": t2["seq"],
                    "turn_role": "response",
                },
                {
                    "id": "out_wired",
                    "name": "wired_passthrough",
                    "kind": "image",
                    "source": "wired",
                    "filename": "",
                    "image_name": "",
                },
            ]
        },
    )

    node = XCN_EveryPrompt(pipeline=pipe)
    state_json = json.dumps({"session_id": sid})

    # Even in FROZEN mode, wired IMAGE pass-through must request lazy `image` input!
    assert "image" in node.check_lazy_status(
        prompt="",
        engine="direct",
        queue_mode="frozen",
        composer_state=state_json,
        image=None,
    )

    wired_pil = Image.new("RGB", (24, 16), color=(15, 30, 240))
    res = node.execute(
        prompt="",
        engine="direct",
        llm_task="auto",
        queue_mode="frozen",
        seed=0,
        auto_archive=True,
        composer_state=state_json,
        image=wired_pil,
    )
    out0, out_sid, out_seed, out1, out2, out3 = res["result"]
    assert out0 == "1girl, silver hair, neon city street, cinematic rim lighting, volumetric fog"
    assert out_sid == sid
    assert out_seed == 0
    assert out1 == "cyberpunk palette, volumetric fog, ultra detailed"
    assert tuple(out2.shape) == (1, 32, 32, 3)
    assert tuple(out3.shape) == (1, 16, 24, 3)

    # Deleting Turn #2 removes Turn #2 capsules across secondary STRING outputs too
    db.delete_turn(t2["id"])
    eff_after = db.get_effective_outputs(sid)
    assert eff_after[1]["items"] == []


def test_unbound_image_port_error_when_connected_and_skipped_when_unconnected(tmp_path):
    _, db, _, pipe = _make_env(tmp_path, "unbound_img")
    sid = "sess_unbound_img"
    db.ensure_session(sid)
    pipe.execute_chat_turn(session_id=sid, engine="template", text="clean prompt", auto_archive=False)
    db.update_session(
        sid,
        {
            "outputs": [
                {"id": "out_prompt", "name": "prompt", "kind": "string", "items": []},
                {"id": "out_img", "name": "ref_pose", "kind": "image", "source": "unbound", "filename": ""},
            ]
        },
    )
    node = XCN_EveryPrompt(pipeline=pipe)
    state_json = json.dumps({"session_id": sid})

    # When downstream ONLY connects slot 0 (slot 1 is unconnected), execute() succeeds cleanly!
    graph_slot0_only = {
        "2": {"class_type": "XCN_EveryPrompt", "inputs": {}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": ["2", 0]}},
    }
    res_ok = node.execute(
        prompt="",
        engine="direct",
        llm_task="auto",
        queue_mode="frozen",
        seed=0,
        auto_archive=False,
        composer_state=state_json,
        _xcn_prompt_graph=graph_slot0_only,
        _xcn_unique_id="2",
    )
    assert res_ok["result"][0] == "clean prompt"
    assert res_ok["result"][1] == sid
    assert res_ok["result"][2] == 0
    assert res_ok["result"][3] is None

    # When downstream connects slot 3 (the unbound dynamic IMAGE port #1), execute() raises a clear Chinese error
    graph_slot3_wired = {
        "2": {"class_type": "XCN_EveryPrompt", "inputs": {}},
        "4": {"class_type": "ControlNetApply", "inputs": {"image": ["2", 3]}},
    }
    with pytest.raises(ValueError, match="ref_pose.*尚未绑定图片"):
        node.execute(
            prompt="",
            engine="direct",
            llm_task="auto",
            queue_mode="frozen",
            seed=0,
            auto_archive=False,
            composer_state=state_json,
            _xcn_prompt_graph=graph_slot3_wired,
            _xcn_unique_id="2",
        )


def test_multi_output_handoff_zip_and_final_only_scrub(tmp_path):
    _, db_a, store_a, pipe_a = _make_env(tmp_path, "handoff_a")
    sid = "sess_multi_handoff"
    db_a.ensure_session(sid, title="多模态交接会话")

    depth_bytes = _make_png_bytes((40, 28), (90, 180, 250))
    att_depth = store_a.save_bytes(depth_bytes, "three_view.png")
    t1 = pipe_a.execute_chat_turn(
        session_id=sid,
        engine="template",
        text="heroine portrait, detailed eyes",
        auto_archive=False,
    )["turn"]
    t2 = db_a.add_turn(
        session_id=sid,
        engine="llm:default",
        model_used="mock:vlm",
        request_data={"text": "three view sheet", "attachments": []},
        response_text="front side back orthographic sheet, white background",
        response_meta={"attachments": [att_depth]},
    )

    db_a.update_session(
        sid,
        {
            "outputs": [
                {
                    "id": "out_prompt",
                    "name": "prompt",
                    "kind": "string",
                    "items": [{"id": f"turn_{t1['id']}", "type": "turn", "turn_id": t1["id"]}],
                },
                {
                    "id": "out_clip",
                    "name": "sheet_desc",
                    "kind": "string",
                    "items": [
                        {
                            "id": "txt_snip",
                            "type": "text",
                            "label": "orthographic sheet",
                            "content": "orthographic sheet",
                            "source_turn_id": t2["id"],
                            "source_seq": t2["seq"],
                            "source_role": "response",
                        }
                    ],
                },
                {
                    "id": "out_three_view",
                    "name": "three_view",
                    "kind": "image",
                    "source": "attachment",
                    "filename": att_depth["filename"],
                    "image_name": "three_view.png",
                    "turn_seq": t2["seq"],
                    "turn_role": "response",
                },
            ]
        },
    )

    # 1) Export .xcn-session.zip on Machine A and import on fresh Machine B
    zip_bytes, _ = export_session_handoff_zip(pipe_a, sid)
    _, db_b, _, pipe_b = _make_env(tmp_path, "handoff_b")
    restored = import_session_handoff_zip(pipe_b, zip_bytes)
    assert restored["stats"]["turns_imported"] == 2
    assert restored["stats"]["attachments_imported"] == 1
    assert restored["stats"]["missing_attachments"] == 0

    new_sid = restored["session_id"]
    node_b = XCN_EveryPrompt(pipeline=pipe_b)
    out_b = node_b.execute(
        prompt="",
        engine="direct",
        llm_task="auto",
        queue_mode="frozen",
        seed=0,
        auto_archive=False,
        composer_state=json.dumps({"session_id": new_sid}),
    )
    b0, b_sid, b_seed, b1, b2 = out_b["result"]
    assert b0 == "heroine portrait, detailed eyes"
    assert b_sid == new_sid
    assert b_seed == 0
    assert b1 == "orthographic sheet"
    assert tuple(b2.shape) == (1, 28, 40, 3)

    # Verify highlight snippet source_turn_id was remapped to Machine B's new Turn #2 ID
    restored_turns = db_b.list_turns(new_sid)
    restored_outs = db_b.get_effective_outputs(new_sid)
    assert restored_outs[1]["items"][0]["source_turn_id"] == restored_turns[1]["id"]

    # 2) Verify final_only scrub preserves multiple STRING outputs while stripping IMAGE filename & session_id
    live_final_state = json.dumps({"session_id": sid, "snapshot_mode": "final_only"})
    pgraph = {
        "9": {
            "class_type": "XCN_EveryPrompt",
            "inputs": {"prompt": "secret draft", "composer_state": live_final_state},
        }
    }
    node_a = XCN_EveryPrompt(pipeline=pipe_a)
    node_a.execute(
        prompt="secret draft",
        engine="direct",
        llm_task="auto",
        queue_mode="frozen",
        seed=0,
        auto_archive=False,
        composer_state=live_final_state,
        _xcn_prompt_graph=pgraph,
        _xcn_unique_id="9",
    )
    scrubbed = json.loads(pgraph["9"]["inputs"]["composer_state"])
    assert "session_id" not in scrubbed
    fs_outs = scrubbed["final_snapshot"]["outputs"]
    assert len(fs_outs) == 3
    assert fs_outs[0]["value"] == "heroine portrait, detailed eyes"
    assert fs_outs[1]["value"] == "orthographic sheet"
    assert fs_outs[2]["kind"] == "image"
    assert fs_outs[2]["unbound_final_only"] is True
    assert "filename" not in fs_outs[2]


def test_codex_regressions_hidden_hooks_oob_slot_literal_snippet_batch_trim_and_legacy_hash(tmp_path):
    import numpy as np

    _, db, store, pipe = _make_env(tmp_path, "codex_reg")
    sid = "sess_codex_reg"
    db.ensure_session(sid, title="回归验证")
    att = store.save_bytes(_make_png_bytes((24, 24), (100, 120, 140)), "pose.png")

    t1 = pipe.execute_chat_turn(session_id=sid, engine="template", text="turn one", auto_archive=False)["turn"]
    t2 = pipe.execute_chat_turn(session_id=sid, engine="template", text="turn two", auto_archive=False)["turn"]
    t3 = pipe.execute_chat_turn(session_id=sid, engine="template", text="turn three", auto_archive=False)["turn"]
    db.delete_turn(t2["id"])  # create sparse seqs: #1, #3

    # Slot 0 MUST stay STRING even if an image output is passed first; partial template snippet is literal!
    sess = db.update_session(
        sid,
        {
            "outputs": [
                {
                    "id": "out_img_first",
                    "name": "pose",
                    "kind": "image",
                    "source": "attachment",
                    "filename": att["filename"],
                    "image_name": "pose.png",
                    "turn_seq": t3["seq"],
                    "turn_role": "request",
                },
                {
                    "id": "out_snip",
                    "name": "raw_clip",
                    "kind": "string",
                    "items": [
                        {
                            "id": "txt_partial",
                            "type": "text",
                            "label": "partial",
                            "content": "{{ external",
                            "source_turn_id": t3["id"],
                            "source_seq": t3["seq"],
                            "source_role": "request",
                        }
                    ],
                },
                {
                    "id": "out_wired",
                    "name": "wired_single",
                    "kind": "image",
                    "source": "wired",
                    "filename": "",
                },
            ]
        },
    )
    assert sess["outputs"][0]["kind"] == "string"

    node = XCN_EveryPrompt(pipeline=pipe)
    state_json = json.dumps({"session_id": sid})
    graph_a = {"5": {"class_type": "XCN_EveryPrompt", "inputs": {}}, "6": {"class_type": "Preview", "inputs": {"a": ["5", 0]}}}
    graph_b = {
        "5": {"class_type": "XCN_EveryPrompt", "inputs": {}},
        "6": {"class_type": "Preview", "inputs": {"a": ["5", 0], "b": ["5", 1]}},
    }

    # P1-1: Real ComfyUI passes _xcn_* hidden kwargs to check_lazy_status and IS_CHANGED
    lazy = node.check_lazy_status(
        prompt="{{ external }}",
        engine="direct",
        queue_mode="frozen",
        composer_state=state_json,
        image=None,
        external_text=None,
        _xcn_prompt_graph=graph_a,
        _xcn_extra_pnginfo={},
        _xcn_unique_id="5",
    )
    assert "image" in lazy
    sig_a = XCN_EveryPrompt.IS_CHANGED(
        prompt="", composer_state=state_json, _xcn_prompt_graph=graph_a, _xcn_extra_pnginfo={}, _xcn_unique_id="5"
    )
    sig_b = XCN_EveryPrompt.IS_CHANGED(
        prompt="", composer_state=state_json, _xcn_prompt_graph=graph_b, _xcn_extra_pnginfo={}, _xcn_unique_id="5"
    )
    assert sig_a != sig_b

    # P2-7 & P2-8: Literal broken template excerpt outputs verbatim AND batch wired tensor trims to single frame (1, H, W, 3)
    batch_tensor = np.zeros((3, 16, 20, 3), dtype=np.float32)
    exec_res = node.execute(
        prompt="",
        engine="direct",
        llm_task="auto",
        queue_mode="frozen",
        seed=0,
        auto_archive=False,
        composer_state=state_json,
        image=batch_tensor,
    )
    assert exec_res["result"][1] == sid
    assert exec_res["result"][2] == 0
    assert exec_res["result"][4] == "{{ external"
    assert tuple(exec_res["result"][5].shape) == (1, 16, 20, 3)

    # P2-2: Out-of-bounds connected canvas slot raises clear Chinese error
    graph_oob = {"5": {"class_type": "XCN_EveryPrompt", "inputs": {}}, "9": {"class_type": "Out", "inputs": {"x": ["5", 7]}}}
    with pytest.raises(ValueError, match="待绑定"):
        node.execute(
            prompt="",
            engine="direct",
            llm_task="auto",
            queue_mode="frozen",
            seed=0,
            auto_archive=False,
            composer_state=state_json,
            image=batch_tensor,
            _xcn_prompt_graph=graph_oob,
            _xcn_unique_id="5",
        )

    # P2-9: Sparse seqs (#1, #3 -> #1, #2) remap both turn_seq on IMAGE output and source_seq on highlight snippet!
    zbytes, _ = export_session_handoff_zip(pipe, sid)
    _, db2, _, pipe2 = _make_env(tmp_path, "codex_reg_b")
    imp = import_session_handoff_zip(pipe2, zbytes)
    new_outs = db2.get_effective_outputs(imp["session_id"])
    assert new_outs[1]["turn_seq"] == 2
    assert new_outs[2]["items"][0]["source_seq"] == 2

    # P2-10: Pre-upgrade legacy snapshot (without `outputs` key) matches identical local session without forking
    _, db_leg, _, pipe_leg = _make_env(tmp_path, "legacy_match")
    lsid = "sess_legacy_01"
    db_leg.ensure_session(lsid, title="旧快照会话")
    pipe_leg.execute_chat_turn(session_id=lsid, engine="template", text="legacy hello", auto_archive=False)
    snap_new = build_session_snapshot(pipe_leg, lsid)
    from xcn_every_prompt.handoff import _compute_legacy_snapshot_hash

    legacy_snap = {
        "schema_version": 1,
        "session": snap_new["session"],
        "turns": snap_new["turns"],
        "assembly": snap_new["assembly"],
        "output": {
            "prompt": snap_new["output"]["prompt"],
            "negative": snap_new["output"]["negative"],
            "raw_prompt": snap_new["output"]["raw_prompt"],
        },
    }
    legacy_snap["snapshot_hash"] = _compute_legacy_snapshot_hash(
        title=legacy_snap["session"]["title"],
        join_mode=legacy_snap["session"]["join_mode"],
        turns=legacy_snap["turns"],
        assembly=legacy_snap["assembly"],
        output=legacy_snap["output"],
    )
    res_leg = restore_session_snapshot(pipe_leg, legacy_snap)
    assert res_leg["action"] == "matched"

