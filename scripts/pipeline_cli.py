"""Phase 7 CLI for DAG pipelines, parallel waves, handoff logs, and task approvals."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from doc_studio.pipeline import PipelineEngine, load_pipeline_spec


def _print_status(engine: PipelineEngine, project_id: str) -> None:
    rows = engine._get_task_rows(project_id)
    print(f"=== PIPELINE TASKS ({project_id}) ===")
    if not rows:
        print("  (No tasks recorded yet.)")
    for tid, r in rows.items():
        deps = json.loads(r.get("depends_on_json") or "[]")
        dep_txt = ",".join(deps) if deps else "-"
        print(
            f"  {tid:<18} | {r['status']:<18} | {r['assigned_agent_id']:<20} | "
            f"scene={r['scene_id']:<6} | deps={dep_txt}"
        )

    msgs = engine.recent_messages(project_id, limit=25)
    print("\n=== INTER-AGENT MESSAGE LOG ===")
    if not msgs:
        print("  (No messages logged yet.)")
    for m in msgs:
        print(
            f"  [{m['message_type']:<18}] {m['from_agent']} -> {m['to_agent']} "
            f"({m['task_id']}/{m['scene_id']}): {m['content']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Agent DAG Pipeline CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run a YAML pipeline spec (parallel waves + handoffs).")
    p_run.add_argument("--spec", required=True)
    p_run.add_argument("--workers", type=int, default=2)
    p_run.add_argument("--provider", choices=["auto", "ollama", "gemini", "groq"], default="auto")
    p_run.add_argument("--retry-failed", action="store_true")

    p_status = sub.add_parser("status", help="Show tasks table and inter-agent messages.")
    p_status.add_argument("--project", required=True)

    p_show = sub.add_parser("show", help="Print a task's saved draft bundle JSON.")
    p_show.add_argument("--project", required=True)
    p_show.add_argument("--task", required=True)

    p_app = sub.add_parser("approve", help="Approve a task and promote its artifact to 'approved'.")
    p_app.add_argument("--project", required=True)
    p_app.add_argument("--task", required=True)

    p_rej = sub.add_parser("reject", help="Reject a task and remove its draft chunks from retrieval.")
    p_rej.add_argument("--project", required=True)
    p_rej.add_argument("--task", required=True)
    p_rej.add_argument("--reason", default="")

    args = parser.parse_args()
    engine = PipelineEngine()

    if args.cmd == "run":
        spec = load_pipeline_spec(Path(args.spec))
        force = None if args.provider == "auto" else args.provider
        print(
            f"Running pipeline '{spec.pipeline_id}' for project '{spec.project_id}' "
            f"(workers={args.workers}, provider={args.provider})...\n"
        )
        report = engine.run_pipeline(
            spec,
            max_workers=args.workers,
            force_provider=force,
            retry_failed=args.retry_failed,
        )
        for wave in report["waves"]:
            print(f"=== WAVE {wave['wave']} (workers={wave['parallel_workers']}, tasks={wave['tasks']}) ===")
            for res in wave["results"]:
                if res["status"] == "failed":
                    print(f"  [FAIL] {res['task_id']} ({res['elapsed_ms']} ms) -> {res['error']}")
                else:
                    print(
                        f"  [OK]   {res['task_id']} | {res['started_at']} -> {res['finished_at']} "
                        f"({res['elapsed_ms']} ms) | QC={res['qc_score']}/10 "
                        f"({'PASS' if res['qc_passed'] else 'FAIL'}) | revs={res['revisions_used']}"
                    )
                    for line in res["attempts_log"]:
                        print(f"         {line}")
                    if res["det_issues"]:
                        print(f"         Deterministic flags: {res['det_issues']}")
            print()

        print("=== RATE LIMITER STATS ===")
        print(json.dumps(report["rate_limiter_stats"], indent=2))
        print()
        _print_status(engine, spec.project_id)

    elif args.cmd == "status":
        _print_status(engine, args.project)

    elif args.cmd == "show":
        bundle_path = PROJECT_ROOT / "projects" / args.project / "pipeline" / args.task / "bundle.json"
        if not bundle_path.exists():
            print(f"No bundle found at {bundle_path}")
            sys.exit(1)
        print(bundle_path.read_text(encoding="utf-8"))

    elif args.cmd == "approve":
        res = engine.approve_task(args.project, args.task)
        print("Approved:", json.dumps(res, indent=2))

    elif args.cmd == "reject":
        res = engine.reject_task(args.project, args.task, reason=args.reason)
        print("Rejected:", json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
