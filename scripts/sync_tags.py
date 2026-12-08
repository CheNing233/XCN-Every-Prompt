"""CLI wrapper to atomically sync unmodified upstream Danbooru/e621/ZH/Wiki tag repos.

Delegates to `xcn_every_prompt.tag_sync.sync_upstream_tag_repos` so CLI and Studio Web UI
share identical schema validation and rollback guarantees.

Usage:
    python scripts/sync_tags.py            # sync all 3 repos (sparse checkout for dbr-e621-lists-archive)
    python scripts/sync_tags.py --no-dbr   # sync only the two ZH/Wiki repos
    python scripts/sync_tags.py --rebuild  # also rebuild local SQLite tag index
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xcn_every_prompt.tag_sync import sync_upstream_tag_repos  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Atomically sync unmodified upstream tag repos via git.")
    parser.add_argument("--no-dbr", action="store_true", help="Skip sparse sync of dbr-e621-lists-archive")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild local SQLite tag index after sync")
    args = parser.parse_args()

    tag_dict = None
    if args.rebuild:
        from xcn_every_prompt.tag_dict import get_tag_dictionary

        tag_dict = get_tag_dictionary()

    result = sync_upstream_tag_repos(
        tag_dict=tag_dict,
        include_dbr=not args.no_dbr,
        force_rebuild=args.rebuild,
    )
    for item in result.get("sync_results", []):
        flag = "updated" if item.get("changed") else "up-to-date"
        files = ", ".join(item.get("matched_files", [])[:3])
        print(
            f"[sync_tags] {item['name']}: {flag} ({item.get('prev_commit') or 'new'} -> {item.get('commit')}) "
            f"[{item.get('duration_ms')}ms] {files}"
        )

    if not result.get("ok"):
        rb = " (rolled back)" if result.get("rolled_back") else ""
        print(f"[sync_tags] ERROR{rb}: {result.get('error')}", file=sys.stderr)
        sys.exit(1)

    idx = result.get("index")
    if isinstance(idx, dict):
        print(f"[sync_tags] Index ready: {idx.get('count', 0)} tags ({idx.get('zh_count', 0)} ZH)")
    print(f"[sync_tags] Done in {result.get('duration_ms', 0)}ms.")


if __name__ == "__main__":
    main()
