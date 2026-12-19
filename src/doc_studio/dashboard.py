"""Phase 8 Local Streamlit Mission Control Dashboard (localhost:8501)."""

from __future__ import annotations

import ast
import json
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sqlite_vec
import streamlit as st
from langgraph.types import Command

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from doc_studio.memory import DEFAULT_MEMORY_DB, ProjectMemory
from doc_studio.exporter import build_export_zip, export_episode_pack
from doc_studio.orchestrator import (
    DEFAULT_CHECKPOINT_DB,
    build_orchestrator_graph,
    discover_agents,
    load_orchestrator_config,
    make_initial_state,
    open_checkpointer,
)
from doc_studio.pipeline import (
    PipelineEngine,
    count_spoken_words,
    load_pipeline_spec,
)
from doc_studio.router import PROJECT_ROOT, LLMRouter


def _safe_slug(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip()).strip("_")
    return cleaned or "run"


def _connect_mem_db(db_path: Path = DEFAULT_MEMORY_DB) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn


def _list_projects() -> list[dict[str, Any]]:
    mem = ProjectMemory()
    conn = _connect_mem_db(mem.db_path)
    try:
        rows = conn.execute("SELECT * FROM projects ORDER BY updated_at DESC").fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _reset_task_to_pending(project_id: str, task_id: str) -> dict[str, int]:
    """Moves a pipeline task back to pending and removes stale draft chunks so it can re-run cleanly."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    conn = _connect_mem_db(DEFAULT_MEMORY_DB)
    try:
        row = conn.execute(
            "SELECT assigned_agent_id, scene_id FROM tasks WHERE project_id = ? AND task_id = ?",
            (project_id, task_id),
        ).fetchone()
        if not row:
            raise ValueError(f"Task '{task_id}' not found in '{project_id}'.")

        art_rows = conn.execute(
            """
            SELECT artifact_id FROM artifacts
            WHERE project_id = ? AND source_thread_id = ? AND status = 'draft'
            """,
            (project_id, task_id),
        ).fetchall()
        removed_chunks = 0
        for ar in art_rows:
            aid = int(ar["artifact_id"])
            conn.execute("UPDATE artifacts SET status = 'superseded' WHERE artifact_id = ?", (aid,))
            c_rows = conn.execute("SELECT chunk_id FROM memory_chunks WHERE artifact_id = ?", (aid,)).fetchall()
            for cr in c_rows:
                cid = int(cr["chunk_id"])
                conn.execute("DELETE FROM memory_fts WHERE chunk_id = ?", (cid,))
                conn.execute("DELETE FROM memory_vec WHERE chunk_id = ?", (cid,))
                removed_chunks += 1
            conn.execute("DELETE FROM memory_chunks WHERE artifact_id = ?", (aid,))

        conn.execute(
            "UPDATE tasks SET status = 'pending', output_artifact_id = NULL, updated_at = ? WHERE task_id = ?",
            (now, task_id),
        )
        conn.execute(
            """
            INSERT INTO agent_messages (
                project_id, run_id, from_agent, to_agent, task_id,
                scene_id, message_type, content, created_at
            )
            VALUES (?, ?, 'director', ?, ?, ?, 'reset', ?, ?)
            """,
            (
                project_id,
                task_id,
                str(row["assigned_agent_id"]),
                task_id,
                str(row["scene_id"]),
                f"Reset '{task_id}' to pending ({len(art_rows)} draft artifact(s) superseded, {removed_chunks} chunk(s) removed).",
                now,
            ),
        )
        conn.commit()
        return {"superseded": len(art_rows), "chunks_removed": removed_chunks}
    finally:
        conn.close()


def _query_table(sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    conn = _connect_mem_db(DEFAULT_MEMORY_DB)
    try:
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _list_checkpoint_threads(limit: int = 30) -> list[str]:
    if not DEFAULT_CHECKPOINT_DB.exists():
        return []
    conn = sqlite3.connect(str(DEFAULT_CHECKPOINT_DB), timeout=15.0)
    try:
        rows = conn.execute(
            """
            SELECT thread_id FROM checkpoints
            GROUP BY thread_id
            ORDER BY MAX(rowid) DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [str(r[0]) for r in rows]
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()


def _load_paused_orchestrator_threads(project_id: str) -> list[dict[str, Any]]:
    thread_ids = _list_checkpoint_threads(limit=25)
    if not thread_ids:
        return []
    router = LLMRouter()
    agents = discover_agents(router)
    orch_cfg = load_orchestrator_config()
    paused: list[dict[str, Any]] = []
    with open_checkpointer(DEFAULT_CHECKPOINT_DB) as checkpointer:
        graph = build_orchestrator_graph(
            router=router,
            agents=agents,
            orch_cfg=orch_cfg,
            checkpointer=checkpointer,
        )
        for tid in thread_ids:
            try:
                snap = graph.get_state({"configurable": {"thread_id": tid}})
            except Exception:
                continue
            if not snap.values or not snap.next:
                continue
            if snap.tasks and getattr(snap.tasks[0], "interrupts", None):
                intr = snap.tasks[0].interrupts[0]
                payload = getattr(intr, "value", intr)
                if isinstance(payload, dict):
                    p_proj = str(payload.get("project_id") or "")
                    if p_proj == "" or p_proj == project_id:
                        paused.append({"thread_id": tid, "payload": payload})
    return paused


def _check_python_syntax(code: str) -> tuple[bool, str]:
    try:
        ast.parse(code)
        return True, "Python syntax valid (ast.parse OK)"
    except SyntaxError as exc:
        return False, f"SyntaxError at line {exc.lineno}: {exc.msg}"


def _render_agent_output_preview(agent_id: str, output: dict[str, Any]) -> None:
    if agent_id == "agent4_scriptwriter" and output.get("narration_text"):
        narration = str(output["narration_text"])
        words = count_spoken_words(narration)
        est_sec = round((words / 145.0) * 60.0) if words else 0
        c1, c2, c3 = st.columns(3)
        c1.metric("Actual Spoken Words", words)
        c2.metric("Actual Read Time (145 wpm)", f"{est_sec} s")
        c3.metric("Claimed Words / Sec", f"{output.get('word_count_estimate', '?')} / {output.get('estimated_duration_sec', '?')}s")
        st.text_area("Narration Text", value=narration, height=180, disabled=True, key=f"nar_{hash(narration)}")
        if output.get("visual_cues"):
            st.markdown("**Visual Cues:**")
            st.markdown("\n".join(f"- {c}" for c in output["visual_cues"]))
        if output.get("fact_check_flags"):
            st.warning("Fact-check flags: " + "; ".join(str(x) for x in output["fact_check_flags"]))
    elif agent_id == "agent3_storyboard" and output.get("starter_code"):
        code = str(output["starter_code"])
        ok, msg = _check_python_syntax(code)
        if ok:
            st.success(msg)
        else:
            st.error(msg)
        st.code(code, language="python")
        if output.get("beginner_steps"):
            st.markdown("**Build Steps:**")
            st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(output["beginner_steps"], start=1)))
    else:
        st.json(output)


def main() -> None:
    st.set_page_config(page_title="Doc Studio — Mission Control", page_icon="🎬", layout="wide")
    st.title("🎬 Doc Studio — Mission Control")

    # Initialize memory + pipeline tables cleanly
    mem = ProjectMemory()
    engine = PipelineEngine(memory=mem)
    projects = _list_projects()

    # ---------------- SIDEBAR ----------------
    with st.sidebar:
        st.header("Workspace")
        if not projects:
            st.info("No projects in data/project.db yet. Create one below.")
            selected_project = ""
        else:
            proj_ids = [p["project_id"] for p in projects]
            default_idx = proj_ids.index("hormuz_pilot") if "hormuz_pilot" in proj_ids else 0
            selected_project = st.selectbox("Active Project", proj_ids, index=default_idx)

        provider_choice = st.selectbox("LLM Provider Mode", ["auto", "groq", "gemini", "ollama"], index=0)

        if selected_project:
            stats = mem.project_stats(selected_project)
            tasks_map = engine._get_task_rows(selected_project)
            awaiting_count = sum(1 for r in tasks_map.values() if r["status"] == "awaiting_approval")
            st.divider()
            st.subheader(stats["title"] or selected_project)
            m1, m2 = st.columns(2)
            m1.metric("Active Artifacts", stats["active_artifacts"])
            m2.metric("Embedded", f"{stats['chunks_embedded']}/{stats['chunks_total']}")
            m3, m4 = st.columns(2)
            m3.metric("Decisions", stats["decisions"])
            m4.metric("Pending Review", awaiting_count)
            st.caption("Scenes: " + (", ".join(stats["scenes"]) if stats["scenes"] else "none"))

            if stats["chunks_embedded"] < stats["chunks_total"]:
                if st.button("Reindex Missing Embeddings"):
                    with st.spinner("Calling local Ollama embeddinggemma-2:270m..."):
                        re_cnt = mem.reindex_missing_embeddings(selected_project)
                    st.success(f"Embedded {re_cnt} chunk(s).")
                    st.rerun()

        st.divider()
        with st.expander("➕ Create New Project"):
            new_id = st.text_input("Project ID (slug)", placeholder="malacca_ep2")
            new_title = st.text_input("Episode Title", placeholder="Why Singapore Controls Global Trade")
            new_topic = st.text_input("Topic", "")
            new_obj = st.text_area("Objectives", "", height=68)
            new_guide = st.text_area("Guidelines", "Use dark-navy map aesthetic (#0A1628). Keep visuals 1920x1080.", height=80)
            if st.button("Create Project"):
                clean_id = _safe_slug(new_id)
                if not new_id.strip() or not new_title.strip():
                    st.error("Project ID and Title are required.")
                else:
                    mem.upsert_project(
                        project_id=clean_id,
                        title=new_title.strip(),
                        topic=new_topic.strip(),
                        objectives=new_obj.strip(),
                        guidelines=new_guide.strip(),
                    )
                    st.success(f"Created '{clean_id}'.")
                    st.rerun()

    if not selected_project:
        st.warning("Create a project in the sidebar to begin.")
        return

    tab_overview, tab_approvals, tab_run, tab_memory, tab_deliverables = st.tabs(
        [
            "📊 Overview & Pipeline",
            "✅ Approval Queue",
            "🚀 Run Single Task",
            "🧠 Shared Memory",
            "📁 Agents & Deliverables",
        ]
    )

    # ---------------- TAB 1: OVERVIEW & PIPELINE ----------------
    with tab_overview:
        tasks_map = engine._get_task_rows(selected_project)
        all_tasks = list(tasks_map.values())
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Tasks", len(all_tasks))
        k2.metric("Awaiting Approval", sum(1 for t in all_tasks if t["status"] == "awaiting_approval"))
        k3.metric("Approved", sum(1 for t in all_tasks if t["status"] == "approved"))
        k4.metric("Pending / Failed / Rejected", sum(1 for t in all_tasks if t["status"] in ("pending", "failed", "rejected")))

        st.subheader("Pipeline Tasks")
        if all_tasks:
            display_rows = [
                {
                    "task_id": t["task_id"],
                    "status": t["status"],
                    "agent": t["assigned_agent_id"],
                    "scene": t["scene_id"],
                    "depends_on": ", ".join(json.loads(t.get("depends_on_json") or "[]")) or "-",
                    "updated_at": t["updated_at"],
                }
                for t in all_tasks
            ]
            st.dataframe(display_rows, hide_index=True)
        else:
            st.info("No pipeline tasks recorded for this project yet.")

        st.divider()
        st.subheader("Run / Resume YAML Pipeline")
        spec_dir = PROJECT_ROOT / "configs" / "pipelines"
        spec_files = sorted(spec_dir.glob("*.yaml")) if spec_dir.exists() else []
        if not spec_files:
            st.info(f"Add pipeline specs under `{spec_dir}` to run DAG waves here.")
        else:
            c_spec, c_wrk, c_ret = st.columns([3, 1, 1])
            chosen_spec = c_spec.selectbox("Pipeline Spec", spec_files, format_func=lambda p: p.name)
            workers = c_wrk.slider("Parallel Workers", min_value=1, max_value=3, value=2)
            retry_failed = c_ret.checkbox("Retry failed", value=True)
            if st.button("▶ Run Pending Tasks in Pipeline", type="primary"):
                spec = load_pipeline_spec(chosen_spec)
                if spec.project_id != selected_project:
                    st.warning(f"Note: spec targets project '{spec.project_id}', not '{selected_project}'.")
                force = None if provider_choice == "auto" else provider_choice
                with st.spinner(f"Executing '{spec.pipeline_id}' (workers={workers}, provider={provider_choice})..."):
                    report = engine.run_pipeline(
                        spec,
                        max_workers=workers,
                        force_provider=force,
                        retry_failed=retry_failed,
                    )
                if not report["waves"]:
                    st.info("No pending/runnable tasks left in this pipeline. Use 'Reset to Pending' in Approval Queue to re-run a task.")
                else:
                    st.session_state["last_pipeline_report"] = report
                    st.success(f"Completed {len(report['waves'])} wave(s).")
                    st.rerun()

        if "last_pipeline_report" in st.session_state:
            with st.expander("Last Pipeline Execution Report & Rate Limiter Stats", expanded=True):
                rep = st.session_state["last_pipeline_report"]
                for w in rep.get("waves", []):
                    st.markdown(f"**Wave {w['wave']}** (workers={w['parallel_workers']}, tasks={w['tasks']})")
                    for r in w["results"]:
                        if r["status"] == "failed":
                            st.error(f"{r['task_id']}: {r.get('error')}")
                        else:
                            st.write(
                                f"- `{r['task_id']}`: QC **{r['qc_score']}/10** "
                                f"({'PASS' if r['qc_passed'] else 'FAIL'}) | {r['elapsed_ms']} ms | revs={r['revisions_used']}"
                            )
                st.json(rep.get("rate_limiter_stats", {}))

        st.divider()
        st.subheader("Inter-Agent Message & Handoff Log")
        msgs = engine.recent_messages(selected_project, limit=50)
        msg_types = sorted({m["message_type"] for m in msgs}) if msgs else []
        selected_types = st.multiselect("Filter message types", msg_types, default=msg_types)
        filtered_msgs = [m for m in msgs if m["message_type"] in selected_types] if selected_types else []
        if filtered_msgs:
            st.dataframe(
                [
                    {
                        "time": m["created_at"],
                        "type": m["message_type"],
                        "from": m["from_agent"],
                        "to": m["to_agent"],
                        "task": m["task_id"],
                        "scene": m["scene_id"],
                        "content": m["content"],
                    }
                    for m in reversed(filtered_msgs)
                ],
                hide_index=True,
            )
        else:
            st.info("No matching messages yet.")

    # ---------------- TAB 2: APPROVAL QUEUE ----------------
    with tab_approvals:
        st.subheader("Pipeline Drafts Awaiting Sign-Off")
        tasks_map = engine._get_task_rows(selected_project)
        awaiting = [t for t in tasks_map.values() if t["status"] == "awaiting_approval"]

        if not awaiting:
            st.success("All pipeline drafts reviewed — nothing waiting.")
        else:
            for t in awaiting:
                tid = t["task_id"]
                bundle_path = PROJECT_ROOT / "projects" / _safe_slug(selected_project) / "pipeline" / _safe_slug(tid) / "bundle.json"
                bundle: dict[str, Any] = {}
                if bundle_path.exists():
                    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
                qc = bundle.get("qc_review") or {}
                mem_stats = bundle.get("memory_stats") or {}
                det_issues = bundle.get("deterministic_issues") or []
                verdict = "PASS" if qc.get("passed") else "FAIL"
                header = f"{tid}  |  {t['assigned_agent_id']}  |  {t['scene_id']}  |  QC {qc.get('score', '?')}/10 ({verdict})"

                with st.expander(header, expanded=True):
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("QC Score", f"{qc.get('score', '?')}/10 ({verdict})")
                    c2.metric("Revisions Used", bundle.get("revisions_used", 0))
                    c3.metric("Elapsed", f"{round(bundle.get('elapsed_ms', 0) / 1000.0, 1)} s")
                    c4.metric("Memory Saved", f"{mem_stats.get('pct_saved', 0)}%")

                    if qc.get("summary_for_director"):
                        st.info(f"**QC Summary:** {qc['summary_for_director']}")
                    if det_issues:
                        st.error("**Deterministic Validator Flags:** " + " | ".join(det_issues))
                    if bundle.get("attempts_log"):
                        with st.caption("Execution trace:"):
                            st.write("\n".join(f"- {line}" for line in bundle["attempts_log"]))

                    _render_agent_output_preview(t["assigned_agent_id"], bundle.get("agent_output") or {})

                    reject_reason = st.text_input("Optional rejection reason", key=f"rej_reason_{tid}")
                    b1, b2, b3 = st.columns([1, 1, 1])
                    if b1.button("✅ Approve", key=f"app_{tid}", type="primary"):
                        res = engine.approve_task(selected_project, tid)
                        st.success(f"Approved '{tid}' ({res['artifacts_promoted']} artifact(s) promoted).")
                        st.rerun()
                    if b2.button("🔄 Reset to Pending", key=f"rst_{tid}"):
                        res = _reset_task_to_pending(selected_project, tid)
                        st.warning(f"Reset '{tid}' to pending ({res['chunks_removed']} draft chunk(s) removed). Run Pipeline in Tab 1 to regenerate.")
                        st.rerun()
                    if b3.button("❌ Reject", key=f"rej_{tid}"):
                        res = engine.reject_task(selected_project, tid, reason=reject_reason.strip())
                        st.error(f"Rejected '{tid}' ({res['chunks_removed']} chunk(s) removed).")
                        st.rerun()

        st.divider()
        st.subheader("Paused Orchestrator Threads (LangGraph Checkpoints)")
        paused_threads = _load_paused_orchestrator_threads(selected_project)
        if not paused_threads:
            st.info("No paused single-task orchestrator threads waiting for approval.")
        else:
            for item in paused_threads:
                tid = item["thread_id"]
                payload = item["payload"]
                qc = payload.get("qc_review") or {}
                verdict = "PASS" if qc.get("passed") else "FAIL"
                with st.expander(
                    f"Thread: {tid} | {payload.get('active_agent_id')} | {payload.get('scene_id') or 'GLOBAL'} | QC {qc.get('score', '?')}/10 ({verdict})",
                    expanded=True,
                ):
                    st.write(f"**Goal:** {payload.get('user_goal', '')}")
                    if qc.get("summary_for_director"):
                        st.info(qc["summary_for_director"])
                    _render_agent_output_preview(
                        str(payload.get("active_agent_id") or ""),
                        payload.get("agent_output") or {},
                    )
                    fb = st.text_input("Revision feedback (if requesting Revise)", key=f"orch_fb_{tid}")
                    oc1, oc2, oc3 = st.columns(3)
                    for btn_label, action_name, col in (
                        ("✅ Approve Thread", "approve", oc1),
                        ("✏️ Revise with Feedback", "revise", oc2),
                        ("❌ Reject Thread", "reject", oc3),
                    ):
                        if col.button(btn_label, key=f"orch_{action_name}_{tid}"):
                            if action_name == "revise" and not fb.strip():
                                st.error("Enter specific revision feedback first.")
                            else:
                                router = LLMRouter()
                                agents = discover_agents(router)
                                orch_cfg = load_orchestrator_config()
                                with st.spinner(f"Resuming '{tid}' with '{action_name}'..."):
                                    with open_checkpointer(DEFAULT_CHECKPOINT_DB) as cp:
                                        graph = build_orchestrator_graph(
                                            router=router,
                                            agents=agents,
                                            orch_cfg=orch_cfg,
                                            checkpointer=cp,
                                        )
                                        graph.invoke(
                                            Command(resume={"action": action_name, "feedback": fb.strip()}),
                                            config={"configurable": {"thread_id": tid}},
                                        )
                                st.success(f"Updated thread '{tid}' ({action_name}).")
                                st.rerun()

    # ---------------- TAB 3: RUN SINGLE TASK ----------------
    with tab_run:
        st.subheader("Send a Task to the Central PM Orchestrator")
        stats = mem.project_stats(selected_project)
        scene_options = ["(auto-detect)", "GLOBAL"] + [s for s in stats["scenes"] if s != "GLOBAL"]
        default_thread = "ui_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

        c_tid, c_sc = st.columns([2, 1])
        run_tid = c_tid.text_input("Thread ID", value=default_thread)
        run_scene = c_sc.selectbox("Scene Filter", scene_options)
        run_goal = st.text_area(
            "Director Goal",
            height=130,
            placeholder="Example: Give me the first DaVinci Resolve editing step to assemble scene S01 narration with the map animation.",
        )
        if st.button("🚀 Send to PM Orchestrator", type="primary"):
            if not run_goal.strip() or not run_tid.strip():
                st.error("Both Thread ID and Director Goal are required.")
            else:
                router = LLMRouter()
                agents = discover_agents(router)
                orch_cfg = load_orchestrator_config()
                sc_val = "" if run_scene == "(auto-detect)" else run_scene
                force = None if provider_choice == "auto" else provider_choice
                with st.spinner("PM planning -> retrieving memory -> running specialist -> QC auditing..."):
                    with open_checkpointer(DEFAULT_CHECKPOINT_DB) as cp:
                        graph = build_orchestrator_graph(
                            router=router,
                            agents=agents,
                            orch_cfg=orch_cfg,
                            checkpointer=cp,
                        )
                        existing = graph.get_state({"configurable": {"thread_id": run_tid.strip()}})
                        if existing.values:
                            st.error(f"Thread '{run_tid}' already exists. Pick a new Thread ID.")
                        else:
                            init_state = make_initial_state(
                                thread_id=run_tid.strip(),
                                user_goal=run_goal.strip(),
                                available_agents=list(agents.keys()),
                                project_id=selected_project,
                                scene_id=sc_val,
                                force_provider=force,
                            )
                            res = graph.invoke(init_state, config={"configurable": {"thread_id": run_tid.strip()}})
                            st.success(f"Paused at Approval Gate! Switch to the '✅ Approval Queue' tab to review '{run_tid}'.")
                            st.dataframe(res.get("event_log", []), hide_index=True)

    # ---------------- TAB 4: SHARED MEMORY ----------------
    with tab_memory:
        st.subheader("Live Hybrid Retrieval Tester (FTS5 + Local sqlite-vec)")
        stats = mem.project_stats(selected_project)
        sc_col, q_col, bud_col = st.columns([1, 3, 1])
        s_filter = sc_col.selectbox("Scene Scope", ["ALL", "GLOBAL"] + [s for s in stats["scenes"] if s != "GLOBAL"])
        s_query = q_col.text_input("Query", value="strait width tanker traffic opening hook")
        s_budget = bud_col.slider("Token Budget", min_value=400, max_value=3000, value=1200, step=100)
        if st.button("Search Memory"):
            ctx, rstats = mem.build_context_pack(
                project_id=selected_project,
                query=s_query,
                scene_id=None if s_filter == "ALL" else s_filter,
                token_budget=s_budget,
                top_k=6,
            )
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Mode", rstats["mode"])
            mc2.metric("Chunks Selected", f"{rstats['chunks_selected']}/{rstats['chunks_total']}")
            mc3.metric("Estimated Tokens", f"{rstats['est_tokens']} / {rstats['full_project_est_tokens']}")
            mc4.metric("Tokens Saved", f"{rstats['pct_saved']}%")
            st.code(ctx or "(No matching memory found)", language="markdown")

        st.divider()
        st.subheader("Locked Decisions & Verified Sources")
        col_dec, col_src = st.columns(2)
        with col_dec:
            st.markdown("**Decisions**")
            decs = _query_table(
                "SELECT scene_id, title, decision_text, created_at FROM decisions WHERE project_id = ? ORDER BY id DESC",
                (selected_project,),
            )
            if decs:
                st.dataframe(decs, hide_index=True)
            with st.form("add_decision_form"):
                d_scene = st.text_input("Scene", value="GLOBAL")
                d_title = st.text_input("Decision Title")
                d_text = st.text_area("Decision Rule", height=80)
                if st.form_submit_button("Add Locked Decision") and d_title.strip() and d_text.strip():
                    mem.add_decision(
                        project_id=selected_project,
                        title=d_title.strip(),
                        decision_text=d_text.strip(),
                        scene_id=d_scene.strip() or "GLOBAL",
                    )
                    st.success("Decision recorded.")
                    st.rerun()

        with col_src:
            st.markdown("**Research Sources**")
            srcs = _query_table(
                "SELECT scene_id, verified, title, url_or_ref, notes FROM sources WHERE project_id = ? ORDER BY id DESC",
                (selected_project,),
            )
            if srcs:
                st.dataframe(srcs, hide_index=True)
            with st.form("add_source_form"):
                sr_scene = st.text_input("Scene", value="GLOBAL", key="src_scene")
                sr_title = st.text_input("Source Title")
                sr_ref = st.text_input("URL or Citation")
                sr_notes = st.text_area("Key Fact / Quote", height=68)
                sr_ver = st.checkbox("Verified primary source?")
                if st.form_submit_button("Add Source") and sr_title.strip():
                    mem.add_source(
                        project_id=selected_project,
                        title=sr_title.strip(),
                        url_or_ref=sr_ref.strip(),
                        notes=sr_notes.strip(),
                        scene_id=sr_scene.strip() or "GLOBAL",
                        verified=sr_ver,
                    )
                    st.success("Source saved.")
                    st.rerun()

        st.divider()
        st.subheader("Ingest Research Note (.md / .txt)")
        with st.form("ingest_note_form"):
            n_title = st.text_input("Note Title", placeholder="EIA Hormuz Bypass Capacity 2025")
            n_scene = st.text_input("Scene ID", value="S02")
            n_type = st.selectbox("Artifact Type", ["research", "guideline", "outline", "note"])
            n_upload = st.file_uploader("Upload .md / .txt (optional)", type=["md", "txt"])
            n_body = st.text_area("Or paste text directly", height=110)
            if st.form_submit_button("Ingest into Shared Memory"):
                content = ""
                if n_upload is not None:
                    content = n_upload.read().decode("utf-8", errors="replace")
                elif n_body.strip():
                    content = n_body.strip()
                if not n_title.strip() or not content:
                    st.error("Provide both a title and text/file content.")
                else:
                    res = mem.store_artifact(
                        project_id=selected_project,
                        artifact_type=n_type,
                        title=n_title.strip(),
                        content=content,
                        scene_id=n_scene.strip() or "GLOBAL",
                        source_agent_id="director",
                        status="approved",
                    )
                    st.success(f"Stored {res['chunks']} chunk(s), embedded={res['embedded']} (ollama_ok={res['embedding_ok']}).")
                    st.rerun()

        st.divider()
        st.subheader("Active Artifacts in project.db")
        artifacts = _query_table(
            """
            SELECT artifact_id, scene_id, artifact_type, status, version, title, source_agent_id, content
            FROM artifacts
            WHERE project_id = ? AND status != 'superseded'
            ORDER BY scene_id, artifact_type, version DESC
            """,
            (selected_project,),
        )
        for a in artifacts:
            label = f"[{a['scene_id']}] {a['artifact_type'].upper()} v{a['version']} ({a['status']}) — {a['title']}"
            with st.expander(label):
                st.caption(f"Source agent: `{a['source_agent_id']}` | artifact_id={a['artifact_id']}")
                st.markdown(a["content"])

    # ---------------- TAB 5: AGENTS & DELIVERABLES ----------------
    with tab_deliverables:
        st.subheader("Registered Specialist Agents")
        router = LLMRouter()
        agents = discover_agents(router)
        st.dataframe(
            [
                {
                    "agent_id": aid,
                    "name": ag.config.name,
                    "role": ag.config.role,
                    "profile": ag.config.profile,
                    "output_schema": ag.config.output_schema or "free_text",
                }
                for aid, ag in agents.items()
            ],
            hide_index=True,
        )

        st.divider()
        st.subheader("Export Production Episode Pack")
        inc_drafts = st.checkbox("Include unapproved drafts (for preview)", value=False, key="exp_inc_drafts")
        if st.button("📦 Build Episode Export Pack", type="primary"):
            manifest = export_episode_pack(selected_project, include_drafts=inc_drafts)
            st.session_state[f"export_manifest_{selected_project}"] = manifest
            st.success(f"Exported {len(manifest['files_written'])} file(s) to `{manifest['export_dir']}`.")

        saved_manifest = st.session_state.get(f"export_manifest_{selected_project}")
        if saved_manifest:
            ec1, ec2, ec3, ec4 = st.columns(4)
            ec1.metric("Scenes Scripted", f"{saved_manifest['scenes_scripted']}/{saved_manifest['scenes_outlined']}")
            ec2.metric("Spoken Words", saved_manifest["total_spoken_words"])
            ec3.metric("Python Syntax OK", f"{saved_manifest['animation_syntax_ok']}/{saved_manifest['animation_files']}")
            ec4.metric("Fact-Check Gate", saved_manifest["fact_check_gate"])
            exp_path = Path(saved_manifest["export_dir"])
            if exp_path.exists():
                zip_bytes = build_export_zip(exp_path)
                st.download_button(
                    "⬇️ Download Full Episode Pack (.zip)",
                    data=zip_bytes,
                    file_name=f"{_safe_slug(selected_project)}_export.zip",
                    mime="application/zip",
                )

        st.divider()
        st.subheader("Saved Deliverables on Disk")
        proj_dir = PROJECT_ROOT / "projects" / _safe_slug(selected_project)
        summary_files = sorted(proj_dir.rglob("*.md")) if proj_dir.exists() else []
        if not summary_files:
            st.info(f"No Markdown summaries found under `{proj_dir}` yet.")
        else:
            for sf in summary_files:
                rel = sf.relative_to(PROJECT_ROOT)
                with st.expander(str(rel)):
                    md_text = sf.read_text(encoding="utf-8")
                    st.markdown(md_text)
                    st.download_button(
                        "Download Markdown",
                        data=md_text,
                        file_name=sf.name,
                        mime="text/markdown",
                        key=f"dl_{rel}",
                    )
                    json_sib = sf.with_name(sf.name.replace("summary.md", "bundle.json"))
                    if json_sib.exists():
                        st.download_button(
                            "Download JSON Bundle",
                            data=json_sib.read_text(encoding="utf-8"),
                            file_name=json_sib.name,
                            mime="application/json",
                            key=f"dlj_{rel}",
                        )


if __name__ == "__main__":
    main()
