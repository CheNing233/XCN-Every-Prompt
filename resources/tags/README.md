# Upstream Danbooru / e621 / ZH / Wiki Tag Repositories

All upstream tag dictionaries live unmodified under `resources/tags/repos/` and update directly via `git pull` / `git submodule update --remote`.
`xcn_every_prompt/tag_dict.py` reads each upstream CSV schema natively at index build time (`runtime/cache/tag_index.db`) without modifying upstream files.
Custom user tags are persisted cleanly in `resources/tags/custom_tags.csv` (decoupled from the rebuildable index cache).

| Local Path | Sync Mode | Upstream Repository | License | Role |
| :--- | :--- | :--- | :--- | :--- |
| `repos/danbooru-tags-data-zh` | Git Submodule (shallow) | [amenorira/danbooru-tags-data-zh](https://github.com/amenorira/danbooru-tags-data-zh) | MIT | 5-category Simplified Chinese translations, nicknames (`aliases`), and concise Chinese notes (`notes`) |
| `repos/datasets_danbooru_tag_wiki` | Git Submodule (shallow) | [CheNing233/datasets_danbooru_tag_wiki](https://github.com/CheNing233/datasets_danbooru_tag_wiki) | See upstream README | Danbooru Wiki descriptions (`danbooru_text`), Wiki URLs, and fallback CJK other-names |
| `repos/dbr-e621-lists-archive` | Sparse Shallow Git Clone (`scripts/sync_tags.py` / Studio UI) | [DraconicDragon/dbr-e621-lists-archive](https://github.com/DraconicDragon/dbr-e621-lists-archive) | The Unlicense | Latest merged Danbooru + e621 English tag base (~350k tags, ~8.9 MB sparse checkout vs 395 MB full history) |

## Syncing / Updating Upstream Dictionaries

```powershell
# Update both submodules + sparse-pull the latest merged EN CSV via git
python scripts/sync_tags.py

# Or update submodules only via native git
git submodule update --init --remote --depth 1
```

## Adding Custom CSV Dictionaries

Drop any extra `.csv` files directly into `resources/tags/` (standard Danbooru CSV, WD14 CSV, 2-column `-zh.csv`, `amenorira` CSV, or `danbooru_tag_wiki` CSV are all auto-detected), or configure extra directories in **工作台 → 词库词典 → 标签词典**.
