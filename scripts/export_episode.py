"""CLI wrapper for Phase 9 Episode Export Pack."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from doc_studio.exporter import export_episode_pack


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a documentary episode pack from data/project.db")
    parser.add_argument("--project", required=True, help="project_id in data/project.db")
    parser.add_argument("--include-drafts", action="store_true", help="Include draft artifacts alongside approved ones")
    parser.add_argument("--out-dir", default="", help="Optional custom output directory")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else None
    manifest = export_episode_pack(
        args.project,
        include_drafts=args.include_drafts,
        out_dir=out_dir,
    )
    print(f"=== EXPORT COMPLETE: {manifest['project_id']} ===")
    print(json.dumps(manifest, indent=2))
    if manifest["fact_check_gate"] != "READY":
        print(
            f"\n[HEADS UP] Pre-recording gate is '{manifest['fact_check_gate']}' "
            f"({manifest['verify_items_count']} flagged claim(s), {manifest['unverified_sources']} unverified source(s)). "
            "Review 06_fact_check_audit.md before recording!"
        )


if __name__ == "__main__":
    main()
