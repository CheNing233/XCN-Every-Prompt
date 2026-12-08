"""Unit tests for O(1) indexed Wildcards and EN/ZH TagDictionary."""

import time
from pathlib import Path

from xcn_every_prompt.config import ConfigManager
from xcn_every_prompt.tag_dict import TagDictionary
from xcn_every_prompt.wildcards import WildcardEngine


def test_wildcard_o1_index_braces_and_determinism(tmp_path):
    wc_dir = tmp_path / "wildcards"
    wc_dir.mkdir()
    (wc_dir / "poses.txt").write_text("# comment line\nsitting\nstanding\nkneeling\n", encoding="utf-8")
    (wc_dir / "outfits.txt").write_text("school uniform\nsundress\n{red|blue} hoodie\n", encoding="utf-8")

    cfg = ConfigManager(data_dir=tmp_path / "data")
    cfg.update({"paths": {"auto_discover_comfy_assets": False, "extra_wildcard_dirs": [str(wc_dir)]}})

    eng = WildcardEngine(config_manager=cfg, index_dir=tmp_path / "idx")
    listed = eng.list_wildcards(include_line_counts=True)
    assert len(listed) == 2
    assert {e["name"]: e["line_count"] for e in listed} == {"outfits": 3, "poses": 3}

    r1 = eng.resolve_text("1girl, __poses__, __outfits__, {2$$, $$smile|blush|wink}", seed=12345)
    r2 = eng.resolve_text("1girl, __poses__, __outfits__, {2$$, $$smile|blush|wink}", seed=12345)
    assert r1 == r2
    assert "__" not in r1 and "{" not in r1


def test_tag_dictionary_en_zh_and_artist_search(tmp_path):
    tags_dir = tmp_path / "tags"
    tags_dir.mkdir()
    (tags_dir / "danbooru.csv").write_text(
        '1girl,0,6000000,"sole_female"\n'
        'twintails,0,2500000,"twin_tails,pigtails"\n'
        'kedama_milk,1,18000,"kedama"\n'
        'march_7th_(honkai:_star_rail),4,42000,"mitsuki"\n',
        encoding="utf-8",
    )
    (tags_dir / "danbooru-0-zh.csv").write_text(
        "1girl,1个女孩\n"
        "twintails,双马尾\n"
        "march_7th_(honkai:_star_rail),三月七\n",
        encoding="utf-8",
    )

    cfg = ConfigManager(data_dir=tmp_path / "data")
    cfg.update({"paths": {"auto_discover_comfy_assets": False, "extra_tag_csv_dirs": [str(tags_dir)]}})
    td = TagDictionary(config_manager=cfg, index_db_path=tmp_path / "tag_index.db")
    build_info = td.ensure_built()
    assert build_info["count"] == 4

    # Chinese reverse lookup
    zh_res = td.search("双马尾")
    assert zh_res and zh_res[0]["name"] == "twintails"

    # @artist mode
    art_res = td.search("@ked")
    assert art_res and art_res[0]["name"] == "kedama_milk" and art_res[0]["artist_prefix"] is True

    # Alias lookup
    alias_res = td.search("pigtails")
    assert alias_res and alias_res[0]["name"] == "twintails"


def test_large_wildcard_o1_cached_seek_speed(tmp_path):
    wc_dir = tmp_path / "wildcards"
    wc_dir.mkdir()
    large_file = wc_dir / "large_80k.txt"
    large_file.write_text(
        "\n".join(f"character_tag_{i:05d}, outfit_{i % 97}, lighting_{i % 13}" for i in range(80000)) + "\n",
        encoding="utf-8",
    )
    cfg = ConfigManager(data_dir=tmp_path / "data")
    cfg.update({"paths": {"auto_discover_comfy_assets": False, "extra_wildcard_dirs": [str(wc_dir)]}})
    eng = WildcardEngine(config_manager=cfg, index_dir=tmp_path / "idx")
    # Build index once
    first = eng.resolve_text("__large_80k__", seed=77)
    assert first.startswith("character_tag_")
    # Cached O(1) seek should be < 50ms
    t0 = time.perf_counter()
    second = eng.resolve_text("__large_80k__", seed=88)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert second.startswith("character_tag_")
    assert first != second
    assert elapsed_ms < 50.0, f"Expected fast O(1) cached seek, got {elapsed_ms:.2f}ms"


def test_default_config_has_no_local_role_clutter():
    from xcn_every_prompt.config import default_config

    cfg = default_config()
    profiles = cfg["llm"]["profiles"]
    ids = [p["id"] for p in profiles]
    assert ids == ["openai-compatible"]
    assert cfg["llm"]["default_profile"] == "openai-compatible"
    assert profiles[0]["api_key"] == ""
    assert profiles[0]["base_url"] == "https://api.openai.com/v1"
    assert cfg["tagger"]["roles"] == []
    assert cfg["external_access"]["mcp_roles"] == []
    assert cfg["external_access"]["bearer_token"] == ""


def test_bundled_upstream_tag_repos_and_rich_wiki_mapping(tmp_path):
    from xcn_every_prompt.config import DATA_DIR, TAGS_DIR

    # 1) Verify upstream submodule repos are discoverable out of the box
    cfg = ConfigManager(data_dir=DATA_DIR, comfy_root=None)
    srcs = cfg.get_tag_csv_sources()
    assert any(p.parent.name == "tags" and p.name == "general.csv" for p in srcs["rich"])
    assert any(p.name == "danbooru_tag_wiki.csv" for p in srcs["wiki"])
    assert TAGS_DIR.is_dir()

    # 2) Verify multi-schema native parsing (main EN + amenorira rich ZH/notes + wiki text/url) on isolated fixture
    tags_dir = tmp_path / "data" / "tags"
    (tags_dir / "repos" / "danbooru-tags-data-zh" / "tags").mkdir(parents=True)
    (tags_dir / "repos" / "datasets_danbooru_tag_wiki").mkdir(parents=True)
    (tags_dir / "repos" / "dbr-e621-lists-archive" / "tag-lists" / "danbooru_e621_merged").mkdir(parents=True)

    (
        tags_dir / "repos" / "dbr-e621-lists-archive" / "tag-lists" / "danbooru_e621_merged" / "danbooru_e621_merged_2026-10-01_pt20-ia-dd-ed-spc.csv"
    ).write_text("flandre_scarlet,4,62000,flandre\nonly_wiki_tag,0,500,\n", encoding="utf-8")
    (tags_dir / "repos" / "danbooru-tags-data-zh" / "tags" / "character.csv").write_text(
        "tag,category,aliases,zh,count,notes\n"
        "flandre_scarlet,4,二小姐|芙兰,芙兰朵露·斯卡雷特,62433,《东方Project》中红魔馆的吸血鬼妹妹\n",
        encoding="utf-8-sig",
    )
    (tags_dir / "repos" / "datasets_danbooru_tag_wiki" / "danbooru_tag_wiki.csv").write_text(
        "danbooru_text,danbooru_url,tag,danbooru_translation\n"
        '"Younger sister of Remilia Scarlet.",https://danbooru.donmai.us/wiki_pages/flandre_scarlet,flandre_scarlet,"フランドール, 芙兰朵露"\n'
        '"None(404)",https://danbooru.donmai.us/wiki_pages/only_wiki_tag,only_wiki_tag,"专属中文别称, カタカナ"\n',
        encoding="utf-8-sig",
    )

    iso_cfg = ConfigManager(data_dir=tmp_path / "data", comfy_root=None)
    iso_cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    td = TagDictionary(config_manager=iso_cfg, index_db_path=tmp_path / "iso_tags.db")
    info = td.ensure_built(force=True)
    assert info["count"] == 2

    # Nickname search from amenorira `|` aliases + rich Chinese notes + Danbooru Wiki text & URL
    hit = td.search("二小姐")[0]
    assert hit["name"] == "flandre_scarlet"
    assert hit["zh"] == "芙兰朵露·斯卡雷特"
    assert "红魔馆" in hit["notes"]
    assert "Remilia Scarlet" in hit["wiki_text"]
    assert hit["wiki_url"] == "https://danbooru.donmai.us/wiki_pages/flandre_scarlet"

    # Fallback pure-Hanzi translation from wiki when amenorira lacks it, while filtering None(404)
    fb = td.search("专属中文别称")[0]
    assert fb["name"] == "only_wiki_tag"
    assert fb["zh"] == "专属中文别称"
    assert fb["wiki_text"] == ""


def test_tag_csv_header_sniffing_decoupled_from_filenames(tmp_path):
    tags_dir = tmp_path / "data" / "tags"
    # Completely arbitrary nested directories and non-standard filenames
    (tags_dir / "repos" / "danbooru-tags-data-zh" / "nested_renamed").mkdir(parents=True)
    (tags_dir / "repos" / "datasets_danbooru_tag_wiki" / "v2").mkdir(parents=True)
    (tags_dir / "repos" / "dbr-e621-lists-archive" / "renamed_folder").mkdir(parents=True)

    (tags_dir / "repos" / "dbr-e621-lists-archive" / "renamed_folder" / "totally_custom_list.csv").write_text(
        "remilia_scarlet,4,95000,remilia\n",
        encoding="utf-8",
    )
    (tags_dir / "repos" / "danbooru-tags-data-zh" / "nested_renamed" / "arbitrary_file_01.csv").write_text(
        "tag,cat,aliases,cn,post_count,note\n"
        "remilia_scarlet,4,大小姐|蕾米,蕾米莉亚·斯卡雷特,96000,红魔馆的主人\n",
        encoding="utf-8",
    )
    # Wiki repo contains both a renamed wiki CSV and an old main CSV (must ignore old main CSV)
    (tags_dir / "repos" / "datasets_danbooru_tag_wiki" / "NoobAIXL1.1_underscore.csv").write_text(
        "stale_old_tag,0,100,\n",
        encoding="utf-8",
    )
    (tags_dir / "repos" / "datasets_danbooru_tag_wiki" / "v2" / "my_wiki_dump_999.csv").write_text(
        "title,wiki_body,wiki_url,other_names\n"
        '"Mistress of Scarlet Devil Mansion.",https://danbooru.donmai.us/wiki_pages/remilia_scarlet,remilia_scarlet,"蕾米莉亚"\n'
        .replace(
            '"Mistress of Scarlet Devil Mansion.",https://danbooru.donmai.us/wiki_pages/remilia_scarlet,remilia_scarlet,"蕾米莉亚"',
            'remilia_scarlet,"Mistress of Scarlet Devil Mansion.",https://danbooru.donmai.us/wiki_pages/remilia_scarlet,"蕾米莉亚"',
        ),
        encoding="utf-8",
    )

    iso_cfg = ConfigManager(data_dir=tmp_path / "data", comfy_root=None)
    iso_cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    srcs = iso_cfg.get_tag_csv_sources()
    assert any(p.name == "totally_custom_list.csv" for p in srcs["main"])
    assert any(p.name == "arbitrary_file_01.csv" for p in srcs["rich"])
    assert [p.name for p in srcs["wiki"]] == ["my_wiki_dump_999.csv"]

    td = TagDictionary(config_manager=iso_cfg, index_db_path=tmp_path / "sniff.db")
    info = td.ensure_built(force=True)
    assert info["count"] == 1
    hit = td.search("大小姐")[0]
    assert hit["name"] == "remilia_scarlet"
    assert hit["zh"] == "蕾米莉亚·斯卡雷特"
    assert "红魔馆" in hit["notes"]
    assert "Scarlet Devil Mansion" in hit["wiki_text"]


def test_atomic_upstream_tag_sync_and_rollback(tmp_path):
    import subprocess
    from xcn_every_prompt.tag_sync import UpstreamRepoSpec, sync_upstream_tag_repos

    def _git(cwd: Path, *args: str) -> str:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=True,
        )
        return proc.stdout.strip()

    def _init_upstream(name: str, rel_file: str, content: str) -> Path:
        repo = tmp_path / "upstreams" / name
        repo.mkdir(parents=True)
        _git(repo, "init")
        _git(repo, "config", "user.email", "test@example.com")
        _git(repo, "config", "user.name", "Test")
        fp = repo / rel_file
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", "v1")
        return repo

    up_zh = _init_upstream(
        "zh_up",
        "tags/general.csv",
        "tag,category,aliases,zh,count,notes\n1girl,0,girl,1个女孩,6000000,单个女性角色\n",
    )
    up_wiki = _init_upstream(
        "wiki_up",
        "wiki_v1.csv",
        'tag,wiki_body,wiki_url\n1girl,"A single female character.",https://danbooru.donmai.us/wiki_pages/1girl\n',
    )

    specs = (
        UpstreamRepoSpec(
            id="danbooru-tags-data-zh",
            name="danbooru-tags-data-zh",
            role="中文翻译",
            url=str(up_zh),
            expected_kinds=("rich", "translations"),
            sparse=False,
        ),
        UpstreamRepoSpec(
            id="datasets_danbooru_tag_wiki",
            name="datasets_danbooru_tag_wiki",
            role="Wiki",
            url=str(up_wiki),
            expected_kinds=("wiki",),
            sparse=False,
        ),
    )

    data_dir = tmp_path / "data"
    repos_dir = data_dir / "tags" / "repos"
    cfg = ConfigManager(data_dir=data_dir, comfy_root=None)
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    td = TagDictionary(config_manager=cfg, index_db_path=tmp_path / "sync.db")

    # 1) Initial atomic clone + index build
    res1 = sync_upstream_tag_repos(config_manager=cfg, tag_dict=td, repos_dir=repos_dir, specs=specs)
    assert res1["ok"] is True
    assert res1["updated"] is True
    assert res1["index"]["count"] == 1
    zh_commit_v1 = _git(repos_dir / "danbooru-tags-data-zh", "rev-parse", "HEAD")
    wiki_commit_v1 = _git(repos_dir / "datasets_danbooru_tag_wiki", "rev-parse", "HEAD")

    # 2) Push valid v2 to zh_up, AND push broken v2 (no valid wiki CSV) to wiki_up -> must roll back BOTH repos!
    (up_zh / "tags" / "general.csv").write_text(
        "tag,category,aliases,zh,count,notes\n"
        "1girl,0,girl,1个女孩,6000000,单个女性角色\n"
        "twintails,0,pigtails,双马尾,2000000,双马尾发型\n",
        encoding="utf-8",
    )
    _git(up_zh, "add", ".")
    _git(up_zh, "commit", "-m", "v2 valid")

    (up_wiki / "wiki_v1.csv").unlink()
    (up_wiki / "README.txt").write_text("oops deleted wiki", encoding="utf-8")
    _git(up_wiki, "add", "-A")
    _git(up_wiki, "commit", "-m", "v2 broken")

    res2 = sync_upstream_tag_repos(config_manager=cfg, tag_dict=td, repos_dir=repos_dir, specs=specs)
    assert res2["ok"] is False
    assert res2["rolled_back"] is True
    # Both repos must be back on v1 commits!
    assert _git(repos_dir / "danbooru-tags-data-zh", "rev-parse", "HEAD") == zh_commit_v1
    assert _git(repos_dir / "datasets_danbooru_tag_wiki", "rev-parse", "HEAD") == wiki_commit_v1
    # SQLite index must still have v1 untouched!
    assert td.stats()["total_tags"] == 1
    assert td.search("twintails") == []

    # 3) Fix wiki_up with renamed file wiki_renamed_v3.csv -> atomic update succeeds!
    (up_wiki / "wiki_renamed_v3.csv").write_text(
        'tag,wiki_body,wiki_url\ntwintails,"Hair tied into two tails.",https://danbooru.donmai.us/wiki_pages/twintails\n',
        encoding="utf-8",
    )
    _git(up_wiki, "add", ".")
    _git(up_wiki, "commit", "-m", "v3 fixed renamed")

    res3 = sync_upstream_tag_repos(config_manager=cfg, tag_dict=td, repos_dir=repos_dir, specs=specs)
    assert res3["ok"] is True
    assert res3["updated"] is True
    assert res3["index"]["count"] == 2
    hit = td.search("双马尾")[0]
    assert hit["name"] == "twintails"
    assert "two tails" in hit["wiki_text"]
