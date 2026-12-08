"""Unit tests for SQLite + FTS5 library, auto-history archive, and workflow importer."""

import os
from pathlib import Path

from xcn_every_prompt.database import PromptDatabase
from xcn_every_prompt.workflow_importer import extract_prompts_from_workflow, extract_prompts_from_workflow_file


def test_library_crud_cjk_search_and_random(tmp_path):
    db = PromptDatabase(tmp_path / "test.db")
    p1 = db.create_prompt(
        title="三月七草莓可丽饼",
        content="1girl, march 7th \\(honkai: star rail\\), strawberry crepe, twintails",
        kind="full",
        folder="Characters",
        tags=["崩铁", "甜美"],
        notes="日常可爱风",
        favorite=True,
    )
    p2 = db.create_prompt(
        title="常用画师串",
        content="@omone hokoma agm, (@rhasta:0.5)",
        kind="artist",
        folder="Anima",
    )

    # CJK search on title & notes
    res_zh = db.search_prompts(query="三月七")
    assert len(res_zh) == 1 and res_zh[0]["id"] == p1["id"]

    res_note = db.search_prompts(query="可爱")
    assert len(res_note) == 1 and res_note[0]["id"] == p1["id"]

    # English FTS prefix search
    res_en = db.search_prompts(query="strawberry")
    assert len(res_en) == 1 and res_en[0]["id"] == p1["id"]

    # Kind filtering
    artists = db.search_prompts(kind="artist")
    assert len(artists) == 1 and artists[0]["id"] == p2["id"]

    # Deterministic random draw
    rolled_a = db.roll_random_prompt(kind="full", seed=42)
    rolled_b = db.roll_random_prompt(kind="full", seed=42)
    assert rolled_a["id"] == rolled_b["id"] == p1["id"]

    # Export / import deduplication
    exported = db.export_library()
    imp = db.import_library(exported)
    assert imp["imported_prompts"] == 0
    assert imp["skipped_prompts"] == 2


def test_history_dedup_star_and_promote(tmp_path):
    db = PromptDatabase(tmp_path / "hist.db")
    h1 = db.record_history(final_prompt="1girl, night sky", raw_prompt="1girl, night sky", seed=101)
    h2 = db.record_history(final_prompt="1girl, night sky", raw_prompt="1girl, night sky", seed=202)
    assert h1["id"] == h2["id"]
    assert h2["use_count"] == 2

    h3 = db.record_history(final_prompt="1girl, sunny beach", raw_prompt="1girl, sunny beach", seed=303)
    assert h3["id"] != h1["id"]

    db.set_history_favorite(h1["id"], True, notes="喜欢这个构图")
    promoted = db.promote_history_to_library(h1["id"], title="夜景构图", folder="Favs")
    assert promoted["title"] == "夜景构图"
    assert promoted["favorite"] is True

    removed = db.clear_unstarred_history()
    assert removed == 1
    remaining = db.list_history()
    assert len(remaining) == 1 and remaining[0]["id"] == h1["id"]


def test_workflow_importer_synthetic_and_real():
    wf = {
        "nodes": [
            {"id": 1, "type": "DF_Text_Box", "title": "三月七", "widgets_values": ["1girl, march 7th, blue eyes, smiling"]},
            {"id": 2, "type": "ttN text", "title": "artists", "widgets_values": ["@omone hokoma agm, (@jima:0.8)"]},
            {
                "id": 3,
                "type": "DF_Text_Box",
                "title": "激进",
                "widgets_values": ["worst quality, low quality, lowres, bad hands, jpeg artifacts"],
            },
            {"id": 4, "type": "ttN text", "title": "\\n", "widgets_values": ["\n"]},
        ]
    }
    extracted = extract_prompts_from_workflow(wf, source_name="unit_wf")
    by_kind = {item["kind"]: item for item in extracted}
    assert set(by_kind.keys()) == {"full", "artist", "negative"}

    real_wf_env = os.environ.get("XCN_TEST_WORKFLOW_FILE", "").strip()
    if real_wf_env and Path(real_wf_env).is_file():
        real_items = extract_prompts_from_workflow_file(Path(real_wf_env))
        assert len(real_items) >= 1
