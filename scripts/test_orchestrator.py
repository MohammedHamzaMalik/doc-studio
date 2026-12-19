"""Orchestrator CLI harness: run, inspect, and resume checkpointed threads with Shared Project Memory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from langgraph.types import Command

from doc_studio.orchestrator import (
    DEFAULT_CHECKPOINT_DB,
    build_orchestrator_graph,
    discover_agents,
    load_orchestrator_config,
    make_initial_state,
    open_checkpointer,
)
from doc_studio.router import LLMRouter

DEFAULT_GOAL = (
    "Design a high-CTR YouTube thumbnail concept for our 16-minute geopolitical documentary "
    "'The Invisible Chokepoints Behind Global Trade'. Focus on ONE dramatic maritime bottleneck "
    "instead of a generic world map, keep text to 2-3 punchy words that do not repeat the title, "
    "and use clean dark-navy styling."
)


def _extract_interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    first = interrupts[0]
    val = getattr(first, "value", first)
    return val if isinstance(val, dict) else {"value": val}


def _print_events(events: list[dict[str, Any]]) -> None:
    print("\n=== EXECUTION TRACE ===")
    for i, ev in enumerate(events, start=1):
        print(f"  {i}. [{ev.get('node')}] {ev.get('detail')}")


def _print_approval_card(payload: dict[str, Any], thread_id: str) -> None:
    plan = payload.get("plan") or {}
    qc = payload.get("qc_review") or {}
    meta = payload.get("agent_llm_meta") or {}
    out = payload.get("agent_output") or {}
    mem_stats = payload.get("memory_stats")

    print("\n=== HUMAN APPROVAL GATE (PAUSED & SAVED TO SQLITE) ===")
    print(f"  Thread ID       : {thread_id}")
    if payload.get("project_id"):
        print(f"  Project / Scene : {payload.get('project_id')} / {payload.get('scene_id') or 'ALL'}")
    if isinstance(mem_stats, dict):
        print(
            f"  Memory Slice    : {mem_stats.get('chunks_selected')}/{mem_stats.get('chunks_total')} chunks "
            f"(~{mem_stats.get('est_tokens')} vs ~{mem_stats.get('full_project_est_tokens')} tok — "
            f"{mem_stats.get('pct_saved')}% saved | {mem_stats.get('mode')})"
        )
    print(f"  Assigned Agent  : {payload.get('active_agent_id')}")
    print(f"  Agent Backend   : {meta.get('provider')} / {meta.get('model')} ({meta.get('latency_ms')} ms)")
    print(f"  Auto Revisions  : {payload.get('auto_revision_count')} | Human Revisions: {payload.get('human_revision_count')}")
    print(f"  PM Goal Summary : {plan.get('goal_summary')}")
    risks = plan.get("risks_or_conflicts") or []
    if risks:
        print(f"  PM Risks        : {'; '.join(risks)}")
    print(f"  QC Verdict      : {'PASS' if qc.get('passed') else 'FAIL'} ({qc.get('score')}/10) — {qc.get('summary_for_director')}")
    issues = qc.get("issues") or []
    if issues:
        print(f"  QC Issues       : {'; '.join(issues)}")

    print("\n--- AGENT OUTPUT DRAFT ---")
    print(json.dumps(out, indent=2))

    print("\n--- NEXT COMMAND (PICK ONE) ---")
    print(f"  Approve : uv run python scripts/test_orchestrator.py resume --thread {thread_id} --decision approve")
    print(f"  Revise  : uv run python scripts/test_orchestrator.py resume --thread {thread_id} --decision revise --feedback \"Your specific fix instructions here\"")
    print(f"  Reject  : uv run python scripts/test_orchestrator.py resume --thread {thread_id} --decision reject")


def _print_finished(state_vals: dict[str, Any]) -> None:
    print(f"\n=== FINAL STATUS: {state_vals.get('final_status')} ===")
    saved = state_vals.get("saved_paths") or []
    if saved:
        print("Saved files:")
        for p in saved:
            print(f"  - {p}")
    else:
        print("No approved files were written.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Central Orchestrator CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Start a new orchestrated run (pauses at approval gate).")
    p_run.add_argument("--thread", default="demo1", help="Unique run/thread ID saved in SQLite.")
    p_run.add_argument("--project", default="", help="Optional project_id in data/project.db for Shared Memory RAG.")
    p_run.add_argument("--scene", default="", help="Optional scene filter like S01, S02 (auto-detected if omitted).")
    p_run.add_argument("--goal", default=DEFAULT_GOAL, help="High-level instruction for the PM orchestrator.")
    p_run.add_argument("--provider", choices=["auto", "ollama", "gemini", "groq"], default="auto")
    p_run.add_argument("--max-auto-revisions", type=int, default=1)

    p_status = sub.add_parser("status", help="Inspect a saved SQLite thread checkpoint.")
    p_status.add_argument("--thread", default="demo1")

    p_resume = sub.add_parser("resume", help="Resume a paused thread with your approval decision.")
    p_resume.add_argument("--thread", default="demo1")
    p_resume.add_argument("--decision", choices=["approve", "revise", "reject"], required=True)
    p_resume.add_argument("--feedback", default="")

    args = parser.parse_args()
    router = LLMRouter()
    agents = discover_agents(router)
    orch_cfg = load_orchestrator_config()
    config = {"configurable": {"thread_id": args.thread}}

    with open_checkpointer(DEFAULT_CHECKPOINT_DB) as checkpointer:
        graph = build_orchestrator_graph(
            router=router,
            agents=agents,
            orch_cfg=orch_cfg,
            checkpointer=checkpointer,
        )

        if args.cmd == "run":
            existing = graph.get_state(config)
            if existing.values:
                print(
                    f"Thread '{args.thread}' already exists (status={existing.values.get('final_status')}, next={existing.next}).\n"
                    f"Use a new --thread name, or run 'status' / 'resume'."
                )
                sys.exit(1)

            force = None if args.provider == "auto" else args.provider
            init_state = make_initial_state(
                thread_id=args.thread,
                user_goal=args.goal,
                available_agents=list(agents.keys()),
                project_id=args.project,
                scene_id=args.scene,
                force_provider=force,
                max_auto_revisions=args.max_auto_revisions,
            )
            print(f"Starting orchestrator thread '{args.thread}' (provider={args.provider}, project={args.project or 'none'})...")
            print(f"Discovered agents: {list(agents.keys())}")
            result = graph.invoke(init_state, config=config)
            _print_events(result.get("event_log", []))
            payload = _extract_interrupt_payload(result)
            if payload is not None:
                _print_approval_card(payload, args.thread)
            else:
                _print_finished(result)

        elif args.cmd == "status":
            snap = graph.get_state(config)
            if not snap.values:
                print(f"No checkpoint found for thread '{args.thread}'.")
                sys.exit(1)
            print(f"Thread '{args.thread}' | Next node(s): {snap.next or ('DONE',)} | Final status: {snap.values.get('final_status')}")
            _print_events(snap.values.get("event_log", []))
            if snap.tasks and getattr(snap.tasks[0], "interrupts", None):
                intr = snap.tasks[0].interrupts[0]
                payload = getattr(intr, "value", intr)
                if isinstance(payload, dict):
                    _print_approval_card(payload, args.thread)
            elif not snap.next:
                _print_finished(snap.values)

        elif args.cmd == "resume":
            snap = graph.get_state(config)
            if not snap.values:
                print(f"No checkpoint found for thread '{args.thread}'.")
                sys.exit(1)
            if not snap.next:
                print(f"Thread '{args.thread}' is already finished (status={snap.values.get('final_status')}).")
                sys.exit(0)

            print(f"Resuming thread '{args.thread}' with decision='{args.decision}'...")
            result = graph.invoke(
                Command(resume={"action": args.decision, "feedback": args.feedback}),
                config=config,
            )
            _print_events(result.get("event_log", []))
            payload = _extract_interrupt_payload(result)
            if payload is not None:
                _print_approval_card(payload, args.thread)
            else:
                _print_finished(result)


if __name__ == "__main__":
    main()
