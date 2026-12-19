"""Central Orchestrator: LangGraph state machine with SQLite checkpoints, Shared Memory RAG, sticky constraints, and human approvals."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

import yaml
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from doc_studio.agent import BaseAgent
from doc_studio.memory import DEFAULT_MEMORY_DB, ProjectMemory, extract_scene_id
from doc_studio.models import LLMAttempt, OrchestratorPlan, QCReview
from doc_studio.router import PROJECT_ROOT, LLMRouter

DEFAULT_CHECKPOINT_DB = PROJECT_ROOT / "data" / "orchestrator_checkpoints.db"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "orchestrator.yaml"
DEFAULT_AGENTS_DIR = PROJECT_ROOT / "configs" / "agents"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "projects" / "phase6_test"


class OrchestratorState(TypedDict):
    """All fields are plain JSON primitives so LANGGRAPH_STRICT_MSGPACK=true always succeeds."""

    thread_id: str
    project_id: str
    scene_id: str
    user_goal: str
    force_provider: str | None
    available_agents: list[str]
    plan: dict[str, Any] | None
    active_agent_id: str
    current_task: str
    memory_context: str
    memory_stats: dict[str, Any] | None
    agent_output: dict[str, Any] | None
    agent_llm_meta: dict[str, Any] | None
    qc_review: dict[str, Any] | None
    auto_revision_count: int
    max_auto_revisions: int
    auto_revision_feedback: str
    human_revision_count: int
    approval_status: str
    human_feedback: str
    director_constraints: list[str]
    saved_paths: list[str]
    event_log: list[dict[str, Any]]
    final_status: str


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_slug(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip()).strip("_")
    return cleaned or "run"


def _format_failover_suffix(attempts: list[LLMAttempt]) -> str:
    failed = [a for a in attempts if not a.ok]
    if not failed:
        return ""
    notes = "; ".join(f"{a.provider}/{a.model}: {a.error}" for a in failed)
    return f" | failover after -> {notes}"


def _format_constraints_block(constraints: list[str]) -> str:
    if not constraints:
        return ""
    return "\n".join(f"{i}. {item}" for i, item in enumerate(constraints, start=1))


def load_orchestrator_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, str]:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return {
        "pm_profile": str(raw.get("pm_profile", "quality")),
        "qc_profile": str(raw.get("qc_profile", "quality")),
        "pm_system_prompt": str(raw["pm_system_prompt"]),
        "qc_system_prompt": str(raw["qc_system_prompt"]),
    }


def discover_agents(router: LLMRouter, agents_dir: Path = DEFAULT_AGENTS_DIR) -> dict[str, BaseAgent]:
    """Loads every YAML specialist config in configs/agents/ keyed by agent.id."""
    agents: dict[str, BaseAgent] = {}
    for path in sorted(agents_dir.glob("*.yaml")):
        agent = BaseAgent.from_yaml(path, router)
        agents[agent.config.id] = agent
    if not agents:
        raise RuntimeError(f"No agent YAML files found in {agents_dir}")
    return agents


def format_agent_catalog(agents: dict[str, BaseAgent]) -> str:
    lines: list[str] = []
    for agent_id, agent in agents.items():
        lines.append(
            f"- agent_id: {agent_id}\n"
            f"  name: {agent.config.name}\n"
            f"  role: {agent.config.role}\n"
            f"  description: {agent.config.description}\n"
            f"  output_schema: {agent.config.output_schema or 'free_text'}"
        )
    return "\n".join(lines)


def _append_event(
    state: OrchestratorState,
    node: str,
    detail: str,
    meta: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    log = list(state.get("event_log", []))
    entry: dict[str, Any] = {"timestamp": _utc_now(), "node": node, "detail": detail}
    if meta:
        entry.update(meta)
    log.append(entry)
    return log


def build_orchestrator_graph(
    *,
    router: LLMRouter,
    agents: dict[str, BaseAgent],
    orch_cfg: dict[str, str],
    checkpointer: SqliteSaver,
    memory: ProjectMemory | None = None,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
):
    """Builds and compiles the LangGraph StateGraph backed by SqliteSaver + optional ProjectMemory."""
    mem_store = memory if memory is not None else ProjectMemory(DEFAULT_MEMORY_DB)

    def plan_node(state: OrchestratorState) -> dict[str, Any]:
        catalog = format_agent_catalog(agents)
        prompt = (
            f"### DIRECTOR GOAL\n{state['user_goal'].strip()}\n\n"
            f"### AVAILABLE AGENTS\n{catalog}\n\n"
            "Create the delegation plan and return valid JSON matching OrchestratorPlan."
        )
        llm_resp, parsed = router.generate(
            system_prompt=orch_cfg["pm_system_prompt"],
            user_prompt=prompt,
            profile=orch_cfg["pm_profile"],
            schema_cls=OrchestratorPlan,
            force_provider=state.get("force_provider"),
        )
        assert isinstance(parsed, OrchestratorPlan)
        plan_dict = parsed.model_dump()

        chosen_id = plan_dict["assigned_agent_id"]
        if chosen_id not in agents:
            fallback_id = next(iter(agents))
            plan_dict["risks_or_conflicts"].append(
                f"PM requested unregistered agent '{chosen_id}'; redirected to '{fallback_id}'."
            )
            plan_dict["assigned_agent_id"] = fallback_id
            chosen_id = fallback_id

        inferred_scene = (state.get("scene_id") or "").strip().upper()
        if not inferred_scene:
            inferred_scene = extract_scene_id(f"{state['user_goal']} {plan_dict['refined_task']}") or ""

        detail = (
            f"Assigned '{chosen_id}'"
            + (f" [scene={inferred_scene}]" if inferred_scene else "")
            + f" via {llm_resp.provider}/{llm_resp.model} ({llm_resp.latency_ms} ms)"
            + _format_failover_suffix(llm_resp.attempts)
        )
        return {
            "plan": plan_dict,
            "active_agent_id": chosen_id,
            "scene_id": inferred_scene,
            "current_task": plan_dict["refined_task"],
            "available_agents": list(agents.keys()),
            "final_status": "running",
            "event_log": _append_event(
                state,
                "plan_node",
                detail,
                {"provider": llm_resp.provider, "model": llm_resp.model, "used_fallback": llm_resp.used_fallback},
            ),
        }

    def retrieve_memory_node(state: OrchestratorState) -> dict[str, Any]:
        project_id = (state.get("project_id") or "").strip()
        if not project_id:
            return {
                "memory_context": "",
                "memory_stats": None,
                "event_log": _append_event(state, "retrieve_memory_node", "Skipped (no --project specified)."),
            }

        scene_id = (state.get("scene_id") or "").strip() or None
        query = f"{state['user_goal']}\n{state['current_task']}"
        context_text, stats = mem_store.build_context_pack(
            project_id=project_id,
            query=query,
            scene_id=scene_id,
            token_budget=1200,
            top_k=6,
        )
        detail = (
            f"Loaded {stats['chunks_selected']}/{stats['chunks_total']} chunks for project='{project_id}' "
            f"(scene={stats['scene_filter']}, ~{stats['est_tokens']} vs ~{stats['full_project_est_tokens']} tok, "
            f"{stats['pct_saved']}% saved, {stats['mode']})"
        )
        return {
            "memory_context": context_text,
            "memory_stats": stats,
            "event_log": _append_event(state, "retrieve_memory_node", detail, stats),
        }

    def execute_agent_node(state: OrchestratorState) -> dict[str, Any]:
        agent = agents[state["active_agent_id"]]
        context_parts: list[str] = []

        mem_ctx = (state.get("memory_context") or "").strip()
        if mem_ctx:
            context_parts.append(f"### SHARED PROJECT MEMORY (RETRIEVED SLICE)\n{mem_ctx}")

        constraints = list(state.get("director_constraints") or [])
        auto_fix = (state.get("auto_revision_feedback") or "").strip()
        is_revision = state.get("agent_output") is not None and (bool(constraints) or bool(auto_fix))

        if is_revision:
            context_parts.append(
                "### PREVIOUS DRAFT (JSON)\n"
                + json.dumps(state["agent_output"], indent=2)
            )
        if constraints:
            context_parts.append(
                "### MANDATORY DIRECTOR CONSTRAINTS (MUST OBEY ALL — DO NOT SWITCH SUBJECTS)\n"
                + _format_constraints_block(constraints)
            )
        if auto_fix:
            context_parts.append(
                "### REQUIRED QC REVISION FIXES\n"
                + auto_fix
                + "\nFix every item above while keeping accurate details and honoring all mandatory director constraints."
            )

        result = agent.run(
            state["current_task"],
            context="\n\n".join(context_parts),
            force_provider=state.get("force_provider"),
        )
        llm_meta = {
            "provider": result.llm.provider,
            "model": result.llm.model,
            "latency_ms": result.llm.latency_ms,
            "input_tokens": result.llm.input_tokens,
            "output_tokens": result.llm.output_tokens,
            "used_fallback": result.llm.used_fallback,
        }
        mode = "revision" if is_revision else "initial draft"
        detail = (
            f"{agent.config.id} ({mode}) via {result.llm.provider}/{result.llm.model} "
            f"({result.llm.latency_ms} ms){_format_failover_suffix(result.llm.attempts)}"
        )
        return {
            "agent_output": result.structured_data if result.structured_data is not None else {"text": result.raw_text},
            "agent_llm_meta": llm_meta,
            "approval_status": "pending",
            "auto_revision_feedback": "",
            "event_log": _append_event(state, "execute_agent_node", detail, llm_meta),
        }

    def qc_review_node(state: OrchestratorState) -> dict[str, Any]:
        constraints = list(state.get("director_constraints") or [])
        constraints_section = ""
        if constraints:
            constraints_section = (
                "\n\n### MANDATORY DIRECTOR CONSTRAINTS (VERIFY EVERY SINGLE ITEM)\n"
                + _format_constraints_block(constraints)
            )
        mem_ctx = (state.get("memory_context") or "").strip()
        mem_section = f"\n\n### APPROVED SHARED MEMORY REFERENCE\n{mem_ctx}" if mem_ctx else ""
        prompt = (
            f"### ORIGINAL DIRECTOR GOAL\n{state['user_goal'].strip()}\n\n"
            f"### REFINED TASK BRIEF\n{state['current_task'].strip()}"
            f"{constraints_section}{mem_section}\n\n"
            f"### AGENT OUTPUT TO AUDIT ({state['active_agent_id']})\n"
            f"{json.dumps(state['agent_output'], indent=2)}\n\n"
            "Audit strictly and return valid JSON matching QCReview."
        )
        llm_resp, parsed = router.generate(
            system_prompt=orch_cfg["qc_system_prompt"],
            user_prompt=prompt,
            profile=orch_cfg["qc_profile"],
            schema_cls=QCReview,
            force_provider=state.get("force_provider"),
        )
        assert isinstance(parsed, QCReview)
        qc_dict = parsed.model_dump()
        qc_dict["score"] = max(1, min(10, int(qc_dict["score"])))
        verdict = "PASS" if qc_dict["passed"] else "FAIL"
        detail = (
            f"QC {verdict} (score {qc_dict['score']}/10) via {llm_resp.provider}/{llm_resp.model} "
            f"({llm_resp.latency_ms} ms){_format_failover_suffix(llm_resp.attempts)}"
        )
        return {
            "qc_review": qc_dict,
            "event_log": _append_event(
                state,
                "qc_review_node",
                detail,
                {"provider": llm_resp.provider, "model": llm_resp.model, "used_fallback": llm_resp.used_fallback},
            ),
        }

    def prepare_auto_revision_node(state: OrchestratorState) -> dict[str, Any]:
        qc = state.get("qc_review") or {}
        next_count = int(state.get("auto_revision_count", 0)) + 1
        fixes = (qc.get("revision_instructions") or "").strip()
        if not fixes:
            issues = qc.get("issues") or []
            fixes = "; ".join(issues) if issues else "Improve accuracy, clarity, and alignment with the task brief."
        detail = f"Triggering automatic revision {next_count}/{state.get('max_auto_revisions', 1)}"
        return {
            "auto_revision_count": next_count,
            "auto_revision_feedback": fixes,
            "human_feedback": "",
            "event_log": _append_event(state, "prepare_auto_revision_node", detail),
        }

    def route_after_qc(state: OrchestratorState) -> str:
        qc = state.get("qc_review") or {}
        passed = bool(qc.get("passed", False))
        auto_used = int(state.get("auto_revision_count", 0))
        auto_cap = int(state.get("max_auto_revisions", 1))
        if not passed and auto_used < auto_cap:
            return "prepare_auto_revision_node"
        return "human_approval_node"

    def human_approval_node(state: OrchestratorState) -> dict[str, Any]:
        payload = {
            "gate": "director_approval",
            "thread_id": state["thread_id"],
            "project_id": state.get("project_id", ""),
            "scene_id": state.get("scene_id", ""),
            "memory_stats": state.get("memory_stats"),
            "user_goal": state["user_goal"],
            "plan": state["plan"],
            "active_agent_id": state["active_agent_id"],
            "agent_llm_meta": state["agent_llm_meta"],
            "agent_output": state["agent_output"],
            "qc_review": state["qc_review"],
            "auto_revision_count": state["auto_revision_count"],
            "human_revision_count": state["human_revision_count"],
            "director_constraints": list(state.get("director_constraints") or []),
            "allowed_decisions": ["approve", "revise", "reject"],
        }
        decision = interrupt(payload)

        if isinstance(decision, str):
            action = decision.strip().lower()
            feedback = ""
        elif isinstance(decision, dict):
            action = str(decision.get("action", "")).strip().lower()
            feedback = str(decision.get("feedback", "")).strip()
        else:
            action = "reject"
            feedback = f"Unrecognized decision payload: {decision!r}"

        if action not in ("approve", "revise", "reject"):
            action = "reject"
            feedback = f"Invalid decision '{action}'; defaulted to reject for safety."

        constraints = list(state.get("director_constraints") or [])
        if action == "revise" and feedback:
            constraints.append(feedback)

        new_human_rev = int(state.get("human_revision_count", 0)) + (1 if action == "revise" else 0)
        detail = f"Human decision: {action.upper()}" + (f" ({feedback})" if feedback else "")
        return {
            "approval_status": action,
            "human_feedback": feedback if action == "revise" else "",
            "director_constraints": constraints,
            "human_revision_count": new_human_rev,
            "event_log": _append_event(state, "human_approval_node", detail),
        }

    def route_after_approval(state: OrchestratorState) -> str:
        status = state.get("approval_status", "reject")
        if status == "approve":
            return "finalize_node"
        if status == "revise":
            return "execute_agent_node"
        return "reject_node"

    def finalize_node(state: OrchestratorState) -> dict[str, Any]:
        project_id = (state.get("project_id") or "").strip()
        base_dir = (
            PROJECT_ROOT / "projects" / _safe_slug(project_id) / "deliverables"
            if project_id
            else output_root
        )
        run_dir = base_dir / _safe_slug(state["thread_id"])
        run_dir.mkdir(parents=True, exist_ok=True)
        slug = _safe_slug((state.get("plan") or {}).get("suggested_filename", state["active_agent_id"]))

        bundle_path = run_dir / f"{slug}_bundle.json"
        md_path = run_dir / f"{slug}_summary.md"

        final_log = _append_event(state, "finalize_node", f"Approved deliverable saved to {run_dir}")
        constraints = list(state.get("director_constraints") or [])
        bundle = {
            "thread_id": state["thread_id"],
            "project_id": project_id,
            "scene_id": state.get("scene_id", ""),
            "approved_at": _utc_now(),
            "user_goal": state["user_goal"],
            "plan": state["plan"],
            "memory_stats": state.get("memory_stats"),
            "active_agent_id": state["active_agent_id"],
            "agent_llm_meta": state["agent_llm_meta"],
            "agent_output": state["agent_output"],
            "qc_review": state["qc_review"],
            "director_constraints": constraints,
            "auto_revision_count": state["auto_revision_count"],
            "human_revision_count": state["human_revision_count"],
            "event_log": final_log,
        }
        bundle_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

        plan = state.get("plan") or {}
        qc = state.get("qc_review") or {}
        out = state.get("agent_output") or {}
        md_lines = [
            f"# Approved Deliverable — {state['thread_id']}",
            "",
            f"- **Approved at (UTC):** {bundle['approved_at']}",
            f"- **Project / Scene:** `{project_id or 'none'}` / `{state.get('scene_id') or 'GLOBAL'}`",
            f"- **Assigned Agent:** `{state['active_agent_id']}`",
            f"- **QC Verdict:** {'PASS' if qc.get('passed') else 'OVERRIDE-APPROVED'} ({qc.get('score', '?')}/10)",
            f"- **Auto / Human Revisions:** {state['auto_revision_count']} / {state['human_revision_count']}",
            "",
            "## Director Goal",
            state["user_goal"].strip(),
            "",
        ]
        if constraints:
            md_lines.extend(["## Director Constraints Applied", *[f"- {c}" for c in constraints], ""])
        md_lines.extend(
            [
                "## PM Plan Summary",
                plan.get("goal_summary", ""),
                "",
                "## Refined Task Brief",
                plan.get("refined_task", ""),
                "",
                "## Approved Output (JSON)",
                "```json",
                json.dumps(out, indent=2),
                "```",
                "",
                "## QC Summary",
                qc.get("summary_for_director", ""),
                "",
            ]
        )
        md_path.write_text("\n".join(md_lines), encoding="utf-8")

        if project_id and isinstance(out, dict):
            try:
                ingested = mem_store.ingest_agent_output(
                    project_id=project_id,
                    agent_id=state["active_agent_id"],
                    agent_output=out,
                    thread_id=state["thread_id"],
                    scene_id=state.get("scene_id", ""),
                    status="approved",
                    file_path=str(bundle_path),
                )
                mem_store.add_decision(
                    project_id=project_id,
                    title=f"Approved {state['active_agent_id']} ({state['thread_id']})",
                    decision_text=plan.get("goal_summary", "Deliverable approved."),
                    scene_id=state.get("scene_id") or "GLOBAL",
                    decided_by="director",
                )
                final_log.append(
                    {
                        "timestamp": _utc_now(),
                        "node": "finalize_node",
                        "detail": f"Indexed {len(ingested)} approved artifact(s) into project.db ({project_id}).",
                    }
                )
            except Exception as exc:
                final_log.append(
                    {
                        "timestamp": _utc_now(),
                        "node": "finalize_node",
                        "detail": f"WARN: Memory ingest skipped ({type(exc).__name__}: {exc}). Files still saved.",
                    }
                )

        return {
            "saved_paths": [str(bundle_path), str(md_path)],
            "final_status": "approved_and_saved",
            "event_log": final_log,
        }

    def reject_node(state: OrchestratorState) -> dict[str, Any]:
        return {
            "saved_paths": [],
            "final_status": "rejected",
            "event_log": _append_event(state, "reject_node", "Deliverable rejected by director; nothing saved."),
        }

    builder = StateGraph(OrchestratorState)
    builder.add_node("plan_node", plan_node)
    builder.add_node("retrieve_memory_node", retrieve_memory_node)
    builder.add_node("execute_agent_node", execute_agent_node)
    builder.add_node("qc_review_node", qc_review_node)
    builder.add_node("prepare_auto_revision_node", prepare_auto_revision_node)
    builder.add_node("human_approval_node", human_approval_node)
    builder.add_node("finalize_node", finalize_node)
    builder.add_node("reject_node", reject_node)

    builder.add_edge(START, "plan_node")
    builder.add_edge("plan_node", "retrieve_memory_node")
    builder.add_edge("retrieve_memory_node", "execute_agent_node")
    builder.add_edge("execute_agent_node", "qc_review_node")
    builder.add_conditional_edges(
        "qc_review_node",
        route_after_qc,
        {
            "prepare_auto_revision_node": "prepare_auto_revision_node",
            "human_approval_node": "human_approval_node",
        },
    )
    builder.add_edge("prepare_auto_revision_node", "execute_agent_node")
    builder.add_conditional_edges(
        "human_approval_node",
        route_after_approval,
        {
            "finalize_node": "finalize_node",
            "execute_agent_node": "execute_agent_node",
            "reject_node": "reject_node",
        },
    )
    builder.add_edge("finalize_node", END)
    builder.add_edge("reject_node", END)

    return builder.compile(checkpointer=checkpointer)


def make_initial_state(
    *,
    thread_id: str,
    user_goal: str,
    available_agents: list[str],
    project_id: str = "",
    scene_id: str = "",
    force_provider: str | None = None,
    max_auto_revisions: int = 1,
) -> OrchestratorState:
    return {
        "thread_id": thread_id,
        "project_id": project_id,
        "scene_id": scene_id.strip().upper() if scene_id else "",
        "user_goal": user_goal,
        "force_provider": force_provider,
        "available_agents": available_agents,
        "plan": None,
        "active_agent_id": "",
        "current_task": "",
        "memory_context": "",
        "memory_stats": None,
        "agent_output": None,
        "agent_llm_meta": None,
        "qc_review": None,
        "auto_revision_count": 0,
        "max_auto_revisions": max_auto_revisions,
        "auto_revision_feedback": "",
        "human_revision_count": 0,
        "approval_status": "pending",
        "human_feedback": "",
        "director_constraints": [],
        "saved_paths": [],
        "event_log": [],
        "final_status": "running",
    }


def open_checkpointer(db_path: Path = DEFAULT_CHECKPOINT_DB):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver.from_conn_string(str(db_path))
