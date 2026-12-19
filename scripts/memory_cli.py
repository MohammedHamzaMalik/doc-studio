"""Phase 6 CLI tool for Shared Project Memory (data/project.db)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from doc_studio.memory import ProjectMemory


def main() -> None:
    parser = argparse.ArgumentParser(description="Shared Project Memory CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init-project", help="Create or update a documentary project.")
    p_init.add_argument("--project", required=True)
    p_init.add_argument("--title", required=True)
    p_init.add_argument("--topic", default="")
    p_init.add_argument("--objectives", default="")
    p_init.add_argument("--guidelines", default="")

    p_dec = sub.add_parser("add-decision", help="Record a locked project decision.")
    p_dec.add_argument("--project", required=True)
    p_dec.add_argument("--title", required=True)
    p_dec.add_argument("--text", required=True)
    p_dec.add_argument("--rationale", default="")
    p_dec.add_argument("--scene", default="GLOBAL")

    p_src = sub.add_parser("add-source", help="Add a reference source (verified or unverified).")
    p_src.add_argument("--project", required=True)
    p_src.add_argument("--title", required=True)
    p_src.add_argument("--ref", default="")
    p_src.add_argument("--notes", default="")
    p_src.add_argument("--scene", default="GLOBAL")
    p_src.add_argument("--verified", action="store_true")

    p_note = sub.add_parser("add-note", help="Ingest a Markdown/text file into Shared Memory.")
    p_note.add_argument("--project", required=True)
    p_note.add_argument("--title", required=True)
    p_note.add_argument("--file", required=True)
    p_note.add_argument("--type", dest="atype", default="research")
    p_note.add_argument("--scene", default="GLOBAL")
    p_note.add_argument("--status", default="approved")

    p_ing = sub.add_parser("ingest-bundle", help="Ingest an approved *_bundle.json from Phase 4/5.")
    p_ing.add_argument("--project", required=True)
    p_ing.add_argument("--bundle", required=True)
    p_ing.add_argument("--status", default="approved")

    p_search = sub.add_parser("search", help="Preview selective context pack + token savings.")
    p_search.add_argument("--project", required=True)
    p_search.add_argument("--query", required=True)
    p_search.add_argument("--scene", default="")
    p_search.add_argument("--budget", type=int, default=1200)
    p_search.add_argument("--top-k", type=int, default=6)

    p_stats = sub.add_parser("stats", help="Show artifact, chunk, embedding, and scene stats.")
    p_stats.add_argument("--project", required=True)

    p_re = sub.add_parser("reindex", help="Compute missing local Ollama embeddings.")
    p_re.add_argument("--project", required=True)

    args = parser.parse_args()
    mem = ProjectMemory()

    if args.cmd == "init-project":
        mem.upsert_project(
            project_id=args.project,
            title=args.title,
            topic=args.topic,
            objectives=args.objectives,
            guidelines=args.guidelines,
        )
        print(f"Initialized project '{args.project}' -> {args.title}")
        print(json.dumps(mem.project_stats(args.project), indent=2))

    elif args.cmd == "add-decision":
        did = mem.add_decision(
            project_id=args.project,
            title=args.title,
            decision_text=args.text,
            rationale=args.rationale,
            scene_id=args.scene,
        )
        print(f"Recorded decision #{did} [{args.scene.upper()}] '{args.title}'")

    elif args.cmd == "add-source":
        sid = mem.add_source(
            project_id=args.project,
            title=args.title,
            url_or_ref=args.ref,
            notes=args.notes,
            scene_id=args.scene,
            verified=args.verified,
        )
        print(f"Recorded source #{sid} [{'VERIFIED' if args.verified else 'UNVERIFIED'}] '{args.title}'")

    elif args.cmd == "add-note":
        path = Path(args.file)
        text = path.read_text(encoding="utf-8")
        res = mem.store_artifact(
            project_id=args.project,
            artifact_type=args.atype,
            title=args.title,
            content=text,
            scene_id=args.scene,
            source_agent_id="director",
            status=args.status,
            file_path=str(path),
        )
        print("Ingested file:", json.dumps(res, indent=2))

    elif args.cmd == "ingest-bundle":
        res = mem.ingest_bundle_file(
            project_id=args.project,
            bundle_path=Path(args.bundle),
            status=args.status,
        )
        print(f"Ingested {len(res)} artifact(s) from {args.bundle}:")
        for item in res:
            print(
                f"  - [{item['scene_id']}] {item['artifact_type']} v{item['version']} "
                f"| chunks={item['chunks']} embedded={item['embedded']} (ollama_ok={item['embedding_ok']})"
            )

    elif args.cmd == "search":
        ctx, stats = mem.build_context_pack(
            project_id=args.project,
            query=args.query,
            scene_id=args.scene or None,
            token_budget=args.budget,
            top_k=args.top_k,
        )
        print("=== RETRIEVAL STATS ===")
        print(json.dumps(stats, indent=2))
        print("\n=== PACKED CONTEXT SENT TO AGENT ===")
        print(ctx or "(No matching memory found)")

    elif args.cmd == "stats":
        print(json.dumps(mem.project_stats(args.project), indent=2))

    elif args.cmd == "reindex":
        count = mem.reindex_missing_embeddings(args.project)
        print(f"Generated embeddings for {count} previously unindexed chunk(s).")


if __name__ == "__main__":
    main()
