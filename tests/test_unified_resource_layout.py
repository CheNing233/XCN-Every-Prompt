"""Tests for unified resources/ + runtime/ directory layout, startup bootstrap, full file-backed stores, and legacy migration."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pytest

from xcn_every_prompt.config import ConfigManager
from xcn_every_prompt.database import PromptDatabase
from xcn_every_prompt.paths import PluginLayout, migrate_legacy_layout
from xcn_every_prompt.processors import resolve_processor
from xcn_every_prompt.tag_dict import TagDictionary
from xcn_every_prompt.wildcards import WildcardEngine


def _make_isolated_layout(tmp_path: Path) -> PluginLayout:
    return PluginLayout(
        resources_dir=tmp_path / "resources",
        runtime_dir=tmp_path / "runtime",
        is_default_plugin_layout=False,
        flat_db_path=False,
    )


def test_unified_layout_creates_all_resource_and_runtime_directories_on_init(tmp_path):
    layout = _make_isolated_layout(tmp_path)
    cfg = ConfigManager(layout=layout, comfy_root=tmp_path)
    db = PromptDatabase(
        db_path=layout.db_path,
        rules_dir=layout.rules_dir,
        prompts_dir=layout.prompts_dir,
        config_manager=cfg,
    )
    td = TagDictionary(
        config_manager=cfg,
        index_db_path=layout.tag_index_db_path,
        custom_tags_path=layout.custom_tags_file,
    )
    wc = WildcardEngine(config_manager=cfg, index_dir=layout.wildcard_index_dir)

    # Every configurable resource directory lives under resources/ and exists immediately
    for d in (
        layout.skills_dir,
        layout.wildcards_dir,
        layout.tags_dir,
        layout.tag_repos_dir,
        layout.models_dir,
        layout.llm_models_dir,
        layout.tagger_models_dir,
        layout.processors_dir,
        layout.rules_dir,
        layout.prompts_dir,
    ):
        assert d.is_dir(), f"Missing resource directory: {d}"
        assert d.is_relative_to(layout.resources_dir)

    # Every runtime state/cache directory lives under runtime/ and exists immediately
    for d in (
        layout.runtime_dir,
        layout.db_dir,
        layout.attachments_dir,
        layout.cache_dir,
        layout.wildcard_index_dir,
    ):
        assert d.is_dir(), f"Missing runtime directory: {d}"
        assert d.is_relative_to(layout.runtime_dir)

    # Initial baseline files are materialized automatically
    assert layout.config_path.is_file()
    assert layout.db_path.is_file()
    assert layout.tag_index_db_path.is_file()
    assert layout.custom_tags_file.is_file()
    for builtin_id in ("expand_nl", "brainstorm", "refine_tags", "zh_to_prompt", "describe_image", "custom"):
        assert (layout.skills_dir / f"{builtin_id}.md").is_file()
    assert list(layout.rules_dir.glob("*.json"))
    assert wc.get_writable_dir() == layout.wildcards_dir.resolve()
    assert td.custom_tags_path == layout.custom_tags_file
    assert db.rules_dir == layout.rules_dir
    assert db.prompts_dir == layout.prompts_dir


def test_file_backed_skills_support_direct_disk_edits_and_extra_dirs(tmp_path):
    layout = _make_isolated_layout(tmp_path)
    cfg = ConfigManager(layout=layout, comfy_root=tmp_path)

    # Creating via API writes resources/skills/<id>.md without bloating runtime/config.json
    created = cfg.upsert_skill(
        skill_id="anime_lighting",
        label="动漫光影",
        description="强化光影层次",
        instruction="Describe cinematic anime rim lighting.",
    )
    skill_file = layout.skills_dir / "anime_lighting.md"
    assert skill_file.is_file()
    assert Path(created["file_path"]) == skill_file.resolve()
    persisted_cfg = json.loads(layout.config_path.read_text(encoding="utf-8"))
    assert "task_prompts" not in persisted_cfg.get("llm", {})

    # Direct external edit on disk is picked up immediately by list_skills() and resolve_skill()
    skill_file.write_text(
        "---\nid: anime_lighting\nlabel: 电影级光影\ndescription: 外部编辑测试\n---\n\nUse volumetric god rays.\n",
        encoding="utf-8",
    )
    resolved = cfg.resolve_skill("anime_lighting")
    assert resolved is not None
    assert resolved["label"] == "电影级光影"
    assert resolved["instruction"] == "Use volumetric god rays."

    # Dropping a brand-new .md file into extra_skill_dirs is discovered read-only
    extra_dir = tmp_path / "shared_skills"
    extra_dir.mkdir()
    (extra_dir / "ext_palette.md").write_text(
        "---\nlabel: 外部配色\ndescription: 来自共享目录\n---\n\nFocus on pastel color harmony.\n",
        encoding="utf-8",
    )
    cfg.update({"paths": {"extra_skill_dirs": [str(extra_dir)]}})
    ext_skill = cfg.resolve_skill("ext_palette")
    assert ext_skill is not None
    assert ext_skill["writable"] is False
    assert ext_skill["instruction"] == "Focus on pastel color harmony."

    # Deleting custom skill removes file from disk
    assert cfg.delete_skill("anime_lighting") is True
    assert not skill_file.exists()
    assert cfg.resolve_skill("anime_lighting") is None


def test_custom_tags_csv_survives_deleting_runtime_tag_index_cache(tmp_path):
    layout = _make_isolated_layout(tmp_path)
    cfg = ConfigManager(layout=layout, comfy_root=tmp_path)
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    (layout.tags_dir / "base.csv").write_text("starry_sky,0,12000,night_stars\n", encoding="utf-8")

    td = TagDictionary(
        config_manager=cfg,
        index_db_path=layout.tag_index_db_path,
        custom_tags_path=layout.custom_tags_file,
    )
    td.upsert_custom_tag(name="my_signature_style", category=1, zh="我的专属画风", aliases="sig_style", post_count=5000)
    td.upsert_custom_tag(name="starry_sky", category=0, zh="璀璨星空", aliases="starry", post_count=99999)
    assert layout.custom_tags_file.is_file()
    csv_text = layout.custom_tags_file.read_text(encoding="utf-8-sig")
    assert "my_signature_style" in csv_text and "璀璨星空" in csv_text

    # Wipe the entire runtime/cache/tag_index.db* cache!
    for p in layout.cache_dir.glob("tag_index.db*"):
        p.unlink()
    assert not layout.tag_index_db_path.exists()

    # Reopening and rebuilding restores 100% of custom tags from resources/tags/custom_tags.csv
    td2 = TagDictionary(
        config_manager=cfg,
        index_db_path=layout.tag_index_db_path,
        custom_tags_path=layout.custom_tags_file,
    )
    rebuilt = td2.ensure_built()
    assert rebuilt["custom_tags_count"] == 2
    hit_custom = td2.search("我的专属画风")
    assert hit_custom and hit_custom[0]["name"] == "my_signature_style"
    hit_override = td2.search("starry_sky")
    assert hit_override and hit_override[0]["zh"] == "璀璨星空"

    # External edit directly to resources/tags/custom_tags.csv takes effect live
    layout.custom_tags_file.write_text(
        "name,category,post_count,aliases,zh,updated_at\n"
        "external_csv_tag,4,8888,ext_alias,外部表格角色,1000\n",
        encoding="utf-8-sig",
    )
    listed = td2.list_custom_tags()
    assert [t["name"] for t in listed] == ["external_csv_tag"]
    live_hit = td2.search("外部表格角色")
    assert live_hit and live_hit[0]["name"] == "external_csv_tag"


def test_file_backed_rules_and_prompts_sync_bidirectionally_with_disk(tmp_path):
    layout = _make_isolated_layout(tmp_path)
    cfg = ConfigManager(layout=layout, comfy_root=tmp_path)
    db = PromptDatabase(
        db_path=layout.db_path,
        rules_dir=layout.rules_dir,
        prompts_dir=layout.prompts_dir,
        config_manager=cfg,
    )

    # 1) Rules: API write -> JSON file, external JSON drop/edit -> live SQLite & fn:rule_<id>
    rs = db.upsert_rule_set(
        name="Studio Polish",
        description="Trim draft",
        rules=[{"mode": "exclude_tag", "find": "draft", "replace": "", "enabled": True}],
        expose_as_role=True,
    )
    rule_file = layout.rules_dir / "Studio_Polish.json"
    assert rule_file.is_file()
    assert json.loads(rule_file.read_text(encoding="utf-8"))["name"] == "Studio Polish"

    ext_rule_file = layout.rules_dir / "external_custom.json"
    ext_rule_file.write_text(
        json.dumps(
            {
                "name": "External Rename",
                "description": "Added externally",
                "deduplicate": True,
                "normalize_commas": True,
                "expose_as_role": True,
                "rules": [{"mode": "replace_tag", "find": "sky", "replace": "sunset sky", "enabled": True}],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    all_rules = db.list_rule_sets()
    ext_row = next(r for r in all_rules if r["name"] == "External Rename")
    proc = resolve_processor(f"fn:rule_{ext_row['id']}", cfg, db=db)
    assert proc.spec.display_name == "External Rename"

    # Deleting via API removes JSON file on disk
    assert db.delete_rule_set(rs["id"]) is True
    assert not rule_file.exists()

    # 2) Prompts: API write -> Markdown file (preserving Danbooru escapes verbatim), external .md -> FTS5 search
    p1 = db.create_prompt(
        title="三月七预设",
        content=r"1girl, march 7th \(honkai: star rail\), twintails",
        kind="full",
        folder="Characters",
        tags=["崩铁", "角色"],
        notes="测试笔记",
        favorite=True,
    )
    prompt_files = list((layout.prompts_dir / "Characters").glob("*.md"))
    assert len(prompt_files) == 1
    raw_md = prompt_files[0].read_text(encoding="utf-8")
    assert r"march 7th \(honkai: star rail\)" in raw_md

    # Moving folder via update_prompt relocates file cleanly and prunes old empty folder
    db.update_prompt(p1["id"], {"folder": "StarRail", "title": "三月七新版"})
    assert not (layout.prompts_dir / "Characters").exists()
    moved_files = list((layout.prompts_dir / "StarRail").glob("*.md"))
    assert len(moved_files) == 1

    # Dropping an external .md prompt file is immediately searchable via FTS5
    ext_dir = layout.prompts_dir / "Artists"
    ext_dir.mkdir(parents=True, exist_ok=True)
    ext_prompt = ext_dir / "watercolor_mix.md"
    ext_prompt.write_text(
        "---\ntitle: 水彩画师串\nkind: artist\ntags: [\"水彩\"]\n---\n\n@watercolor_master, soft light\n",
        encoding="utf-8",
    )
    found = db.search_prompts(query="水彩画师串", kind="artist")
    assert len(found) == 1
    assert found[0]["content"] == "@watercolor_master, soft light"
    assert found[0]["folder"] == "Artists"

    # Deleting file externally removes it from SQLite index on next read
    ext_prompt.unlink()
    assert db.search_prompts(query="水彩画师串") == []

    # Deleting via API removes backing file
    assert db.delete_prompt(p1["id"]) is True
    assert not list(layout.prompts_dir.rglob("*.md"))


def test_legacy_data_migration_is_lossless_and_non_destructive(tmp_path):
    legacy_data = tmp_path / "legacy_data"
    (legacy_data / "wildcards").mkdir(parents=True)
    (legacy_data / "processors").mkdir(parents=True)
    (legacy_data / "attachments").mkdir(parents=True)
    (legacy_data / "tags").mkdir(parents=True)

    (legacy_data / "config.json").write_text(
        json.dumps(
            {
                "version": 1,
                "llm": {
                    "profiles": [{"id": "local-1", "name": "Local One", "provider": "openai_api"}],
                    "task_prompts": {"legacy_skill": "Legacy migrated skill instruction."},
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (legacy_data / "wildcards" / "mood.txt").write_text("happy\ncalm\n", encoding="utf-8")
    (legacy_data / "processors" / "custom_fn.py").write_text("PROCESSOR_SPEC = {'display_name': 'X'}\ndef run(i): return i.rendered_text\n", encoding="utf-8")
    (legacy_data / "attachments" / "att_legacy.png").write_bytes(b"PNGDATA")

    # Seed genuine legacy every_prompt.db (rows have empty source_file, matching pre-unified-layout DBs)
    legacy_db_path = legacy_data / "every_prompt.db"
    old_db = PromptDatabase(legacy_db_path, rules_dir=tmp_path / "throwaway_rules", prompts_dir=tmp_path / "throwaway_prompts")
    old_db.create_prompt(title="Legacy Prompt", content="1girl, legacy sunset", kind="full", folder="Migrated")
    old_db.upsert_rule_set(name="Legacy Rule", rules=[{"mode": "exclude_tag", "find": "bad"}])
    with sqlite3.connect(str(legacy_db_path)) as conn:
        conn.execute("UPDATE prompts SET source_file = ''")
        conn.execute("UPDATE rule_sets SET source_file = ''")
        conn.commit()

    # Seed legacy tag_index.db with a custom_tags row
    legacy_tag_db = legacy_data / "tag_index.db"
    with sqlite3.connect(str(legacy_tag_db)) as conn:
        conn.execute(
            """
            CREATE TABLE custom_tags (
                name TEXT PRIMARY KEY,
                name_spaced TEXT NOT NULL,
                category INTEGER NOT NULL DEFAULT 0,
                post_count INTEGER NOT NULL DEFAULT 1000,
                aliases TEXT NOT NULL DEFAULT '',
                zh TEXT NOT NULL DEFAULT '',
                updated_at REAL NOT NULL DEFAULT 0
            )
            """
        )
        conn.execute(
            "INSERT INTO custom_tags VALUES ('legacy_custom', 'legacy custom', 4, 4321, 'leg', '历史自定义', 123.0)"
        )

    # Migrate into fresh unified layout
    layout = _make_isolated_layout(tmp_path)
    summary = migrate_legacy_layout(layout, legacy_data_dir=legacy_data)
    assert summary["migrated_config"] is True
    assert summary["migrated_db"] is True
    assert summary["migrated_tag_index"] is True
    assert summary["copied_attachments"] == 1
    assert summary["copied_wildcards"] == 1
    assert summary["copied_processors"] == 1

    # Opening managers on the migrated layout exports skills, prompts, rules, and custom_tags to resources/
    cfg = ConfigManager(layout=layout, comfy_root=tmp_path)
    assert cfg.resolve_skill("legacy_skill")["instruction"] == "Legacy migrated skill instruction."
    assert (layout.skills_dir / "legacy_skill.md").is_file()
    assert cfg.get()["llm"]["profiles"][0]["id"] == "local-1"

    db = PromptDatabase(
        db_path=layout.db_path,
        rules_dir=layout.rules_dir,
        prompts_dir=layout.prompts_dir,
        config_manager=cfg,
    )
    assert any(p["title"] == "Legacy Prompt" for p in db.search_prompts())
    assert list((layout.prompts_dir / "Migrated").glob("*.md"))
    assert any(r["name"] == "Legacy Rule" for r in db.list_rule_sets())
    assert (layout.rules_dir / "Legacy_Rule.json").is_file()

    td = TagDictionary(
        config_manager=cfg,
        index_db_path=layout.tag_index_db_path,
        custom_tags_path=layout.custom_tags_file,
    )
    assert any(t["name"] == "legacy_custom" for t in td.list_custom_tags())
    assert "legacy_custom" in layout.custom_tags_file.read_text(encoding="utf-8-sig")

    # P1-11 & P1-16: Deleting a migrated wildcard or legacy skill must NOT resurrect on next restart
    (layout.wildcards_dir / "mood.txt").unlink()
    summary2 = migrate_legacy_layout(layout, legacy_data_dir=legacy_data)
    assert summary2["skipped"] is True
    assert not (layout.wildcards_dir / "mood.txt").exists()

    assert cfg.delete_skill("legacy_skill") is True
    cfg_reloaded = ConfigManager(layout=layout, comfy_root=tmp_path)
    assert cfg_reloaded.resolve_skill("legacy_skill") is None


def test_skill_delete_boundary_and_filename_ownership(tmp_path: Path):
    """P0-1: Reject traversal/reserved skill IDs and never delete unrelated manual skill files."""
    layout = _make_isolated_layout(tmp_path)
    cfg = ConfigManager(layout=layout, comfy_root=tmp_path)
    readme = layout.skills_dir / "README.md"
    readme.write_text("# Keep me\n", encoding="utf-8")
    outside = tmp_path / "outside.md"
    outside.write_text("do not delete", encoding="utf-8")

    with pytest.raises(ValueError):
        cfg.delete_skill("../outside")
    with pytest.raises(ValueError):
        cfg.delete_skill("README")
    with pytest.raises(ValueError):
        cfg.upsert_skill(skill_id="README", instruction="bad")
    assert outside.is_file()
    assert readme.is_file()

    # Manual foo.json declaring internal id `bar_skill` must survive saving/deleting `foo`
    manual_json = layout.skills_dir / "foo.json"
    manual_json.write_text(json.dumps({"id": "bar_skill", "label": "Bar", "instruction": "bar inst"}), encoding="utf-8")
    cfg.upsert_skill(skill_id="foo", instruction="foo inst")
    assert manual_json.is_file()
    assert cfg.resolve_skill("bar_skill")["instruction"] == "bar inst"
    cfg.delete_skill("foo")
    assert manual_json.is_file()
    assert cfg.resolve_skill("bar_skill") is not None


def test_rules_and_prompts_collision_move_use_count_and_transient_errors(tmp_path: Path):
    """P0-4, P0-5, P1-12, P1-13, P1-14: Non-destructive collision, move ID stability, read-only use_count, parse fault tolerance."""
    layout = _make_isolated_layout(tmp_path)
    cfg = ConfigManager(layout=layout, comfy_root=tmp_path)

    # P0-4: Hand-written ID-less Mood.json (name=Lighting) must not be overwritten when creating rule named "Mood"
    manual_rule = layout.rules_dir / "Mood.json"
    manual_rule.write_text(
        json.dumps({"name": "Lighting", "rules": [{"mode": "replace", "find": "a", "replace": "b"}]}),
        encoding="utf-8",
    )
    # P0-5: Hand-written .txt prompt must NOT be deleted or rewritten on increment_prompt_use()
    manual_prompt = layout.prompts_dir / "Handcrafted" / "my_notes.txt"
    manual_prompt.parent.mkdir(parents=True, exist_ok=True)
    manual_prompt.write_text("1girl, sunlit garden, gentle breeze", encoding="utf-8")

    db = PromptDatabase(
        db_path=layout.db_path,
        rules_dir=layout.rules_dir,
        prompts_dir=layout.prompts_dir,
        config_manager=cfg,
    )
    created_mood = db.upsert_rule_set(name="Mood", rules=[{"mode": "exclude_tag", "find": "bad"}])
    assert json.loads(manual_rule.read_text(encoding="utf-8"))["name"] == "Lighting"
    mood_files = [
        p for p in layout.rules_dir.glob("*.json")
        if json.loads(p.read_text(encoding="utf-8")).get("id") == created_mood["id"]
    ]
    assert len(mood_files) == 1
    assert mood_files[0].resolve() != manual_rule.resolve()
    assert len(db.list_rule_sets()) >= 2

    # Incrementing use_count keeps manual .txt untouched on disk
    found_manual = [p for p in db.search_prompts() if "sunlit garden" in p["content"]]
    assert len(found_manual) == 1
    db.increment_prompt_use(found_manual[0]["id"])
    assert manual_prompt.is_file()
    assert manual_prompt.read_text(encoding="utf-8") == "1girl, sunlit garden, gentle breeze"
    assert db.get_prompt(found_manual[0]["id"])["use_count"] == 1

    # P1-13: Moving a prompt file with explicit frontmatter ID preserves its SQLite ID
    p_orig = db.create_prompt(title="MoveMe", content="1girl, rooftop", kind="full", folder="FolderA")
    orig_id = p_orig["id"]
    orig_files = list((layout.prompts_dir / "FolderA").glob("*.md"))
    assert len(orig_files) == 1
    orig_path = orig_files[0]
    moved_dir = layout.prompts_dir / "FolderB"
    moved_dir.mkdir(parents=True, exist_ok=True)
    moved_path = moved_dir / orig_path.name
    orig_path.replace(moved_path)
    p_after_move = db.get_prompt(orig_id)
    assert p_after_move is not None
    assert p_after_move["id"] == orig_id
    assert p_after_move["title"] == "MoveMe"

    # P1-14: Transient corrupt JSON keeps existing DB row instead of deleting it
    mood_files[0].write_text("{broken json", encoding="utf-8")
    still_there = [r for r in db.list_rule_sets() if r["id"] == created_mood["id"]]
    assert len(still_there) == 1


def test_offline_custom_tags_csv_edit_and_corrupt_csv_protection(tmp_path: Path):
    """P1-17 & P1-18: Offline custom_tags.csv edit refreshes search index; broken CSV never truncates on save."""
    layout = _make_isolated_layout(tmp_path)
    cfg = ConfigManager(layout=layout, comfy_root=tmp_path)
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    (layout.tags_dir / "base.csv").write_text("base_tag,0,1000,bt\n", encoding="utf-8")

    td1 = TagDictionary(
        config_manager=cfg,
        index_db_path=layout.tag_index_db_path,
        custom_tags_path=layout.custom_tags_file,
    )
    td1.ensure_built()
    td1.upsert_custom_tag(name="offline_hero", category=4, zh="旧译名", aliases="old_alias", post_count=5000)

    # Simulate offline edit while process is closed (tag_index.db cache remains intact!)
    time.sleep(0.02)
    layout.custom_tags_file.write_text(
        "name,category,post_count,aliases,zh,updated_at\n"
        "offline_hero,4,5000,new_alias,全新译名,200.0\n",
        encoding="utf-8-sig",
    )

    td2 = TagDictionary(
        config_manager=cfg,
        index_db_path=layout.tag_index_db_path,
        custom_tags_path=layout.custom_tags_file,
    )
    td2.ensure_custom_tags_file()
    hits = td2.search("全新译名")
    assert any(h["name"] == "offline_hero" and h["zh"] == "全新译名" for h in hits)

    # P1-18: Unclosed quote / corrupt CSV raises on strict save instead of truncating the file
    time.sleep(0.02)
    corrupt_body = 'name,category,post_count,aliases,zh,updated_at\n"unclosed_quote,0,100,a,b,1.0\n'
    layout.custom_tags_file.write_text(corrupt_body, encoding="utf-8-sig")
    with pytest.raises(RuntimeError):
        td2.upsert_custom_tag(name="another_tag", zh="测试")
    assert layout.custom_tags_file.read_text(encoding="utf-8-sig") == corrupt_body
