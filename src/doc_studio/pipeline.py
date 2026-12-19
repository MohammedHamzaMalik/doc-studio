"""Phase 7 Multi-Agent DAG Pipeline: dependencies, bounded parallel execution, handoff log, and deterministic QC."""

from __future__ import annotations

import ast
import json
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from doc_studio.agent import BaseAgent
from doc_studio.memory import DEFAULT_MEMORY_DB, ProjectMemory
from doc_studio.models import QCReview
from doc_studio.orchestrator import _format_failover_suffix, discover_agents, load_orchestrator_config
from doc_studio.router import PROJECT_ROOT, LLMRouter


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_slug(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip()).strip("_")
    return cleaned or "task"


def count_spoken_words(narration_text: str) -> int:
    """Counts approximate spoken words after stripping [cues], (stage notes), and <<markers>>."""
    cleaned = re.sub(r"\[[^\]]*\]", " ", narration_text)
    cleaned = re.sub(r"\([^)]*\)", " ", cleaned)
    cleaned = re.sub(r"<<\s*FACT[\u2011-]CHECK:\s*", " ", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.replace(">>", " ")
    tokens = re.findall(r"[A-Za-z0-9'\u2019-]+", cleaned)
    return len(tokens)


def normalize_code_newlines(code: str) -> str:
    """Repairs single-line JSON outputs where Python newlines were double-escaped as literal '\\n'."""
    if "\n" not in code and "\\n" in code:
        fixed = code.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")
        try:
            ast.parse(fixed)
            return fixed
        except SyntaxError:
            unescaped_quotes = fixed.replace('\\"', '"').replace("\\'", "'")
            try:
                ast.parse(unescaped_quotes)
                return unescaped_quotes
            except SyntaxError:
                return fixed
    return code


def run_deterministic_checks(
    agent_id: str,
    output: dict[str, Any],
    *,
    scene_target_sec: int | None = None,
) -> list[str]:
    """Zero-token Python validators catching exact math, syntax, and safe-zone mistakes."""
    issues: list[str] = []

    if agent_id == "agent4_scriptwriter":
        narration = str(output.get("narration_text") or "")
        actual_words = count_spoken_words(narration)
        reported_words = int(output.get("word_count_estimate") or 0)
        reported_sec = int(output.get("estimated_duration_sec") or 0)
        actual_sec = round((actual_words / 145.0) * 60.0) if actual_words else 0

        if abs(reported_words - actual_words) > max(35, int(actual_words * 0.25)):
            issues.append(
                f"Script word_count_estimate mismatch: claimed {reported_words} words, "
                f"but actual spoken narration has ~{actual_words} words (~{actual_sec}s at 145 wpm)."
            )
        if abs(reported_sec - actual_sec) > max(25, int(actual_sec * 0.35)):
            issues.append(
                f"Script estimated_duration_sec mismatch: claimed {reported_sec}s, "
                f"but ~{actual_words} spoken words reads in ~{actual_sec}s at 145 wpm."
            )
        if scene_target_sec and scene_target_sec > 0:
            lo = int(scene_target_sec * 0.70)
            hi = int(scene_target_sec * 1.30)
            target_words = round((scene_target_sec / 60.0) * 145.0)
            if not (lo <= actual_sec <= hi):
                issues.append(
                    f"Script runtime off target: outline calls for {scene_target_sec}s (~{target_words} spoken words), "
                    f"but actual spoken text is ~{actual_words} words (~{actual_sec}s). Expand or trim accordingly."
                )

    elif agent_id == "agent1_thumbnail":
        overlay = str(output.get("text_overlay") or "").strip()
        words = overlay.split()
        if len(words) > 4:
            issues.append(f"Thumbnail text_overlay has {len(words)} words ('{overlay}'); keep it to 2-4 words.")
        placement = f"{output.get('text_placement', '')} {output.get('composition_layout', '')}".lower()
        if re.search(r"text.*bottom[\s-]right|bottom[\s-]right.*(text|overlay|badge|icon)", placement):
            issues.append("Thumbnail places text or key icon in bottom-right corner (covered by YouTube duration badge).")
        blob = json.dumps(output)
        if re.search(r"\b1:\d{2,3},\d{3}\b", blob):
            issues.append("Thumbnail uses arbitrary map scale ratio (e.g., 1:150,000). Use framing terms instead.")
        if re.search(r"\b\d+(\.\d+)?\s*(mm|em)\b", blob, flags=re.IGNORECASE):
            issues.append("Thumbnail uses print/CSS units (mm/em). Use 1280x720 pixel dimensions instead.")
        if re.search(r"\b\d+%\s*(?:of\s+)?(?:canvas\s+)?height\b", blob, flags=re.IGNORECASE):
            issues.append("Thumbnail specifies '% canvas height'. Use realistic pixel sizes for 1280x720.")

    elif agent_id == "agent3_storyboard":
        code = str(output.get("starter_code") or "").strip()
        if not code:
            issues.append("Animation starter_code is empty.")
        else:
            try:
                ast.parse(code)
            except SyntaxError as exc:
                issues.append(f"Animation starter_code has Python SyntaxError at line {exc.lineno}: {exc.msg}")
        specs = str(output.get("render_specs") or "")
        if "1920" not in specs or "1080" not in specs:
            issues.append("Animation render_specs should specify 1920x1080 output resolution.")

    elif agent_id == "agent2_outline":
        scenes = output.get("scenes") or []
        target_sec = int(output.get("target_duration_min") or 0) * 60
        total_sec = sum(int(s.get("target_duration_sec") or 0) for s in scenes if isinstance(s, dict))
        if target_sec > 0 and abs(total_sec - target_sec) > int(target_sec * 0.15):
            issues.append(
                f"Outline scene durations sum to {total_sec}s, far from target {target_sec}s ({target_sec // 60} min)."
            )
        for s in scenes:
            sid = str(s.get("scene_id") or "")
            if not re.match(r"^S\d{2,3}$", sid):
                issues.append(f"Invalid scene_id '{sid}'; use S01, S02, etc.")

    elif agent_id == "agent5_editing":
        steps = output.get("davinci_instructions") or []
        if len(steps) > 8:
            issues.append(f"EditCoachStep returned {len(steps)} instructions; keep it to one compact step (<=8 actions).")

    return issues


class PipelineTaskSpec(BaseModel):
    task_id: str
    agent_id: str
    title: str
    goal: str
    scene_id: str = "GLOBAL"
    depends_on: list[str] = Field(default_factory=list)
    require_upstream_approval: bool = False
    max_auto_revisions: int = 1


class PipelineSpec(BaseModel):
    pipeline_id: str
    project_id: str
    description: str = ""
    tasks: list[PipelineTaskSpec]


def load_pipeline_spec(path: Path) -> PipelineSpec:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return PipelineSpec.model_validate(raw)


class PipelineEngine:
    """Executes multi-agent DAG workflows backed by data/project.db tasks + agent_messages."""

    def __init__(
        self,
        *,
        router: LLMRouter | None = None,
        memory: ProjectMemory | None = None,
        db_path: Path = DEFAULT_MEMORY_DB,
    ) -> None:
        self.router = router or LLMRouter()
        self.memory = memory or ProjectMemory(db_path)
        self.db_path = Path(self.memory.db_path)
        self.agents: dict[str, BaseAgent] = discover_agents(self.router)
        self.orch_cfg = load_orchestrator_config()
        self._db_lock = threading.Lock()
        self._init_messages_table()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_messages_table(self) -> None:
        with self._db_lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS agent_messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        project_id TEXT NOT NULL,
                        run_id TEXT DEFAULT '',
                        from_agent TEXT NOT NULL,
                        to_agent TEXT NOT NULL,
                        task_id TEXT DEFAULT '',
                        scene_id TEXT DEFAULT 'GLOBAL',
                        message_type TEXT NOT NULL,
                        content TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def _log_message(
        self,
        *,
        project_id: str,
        run_id: str,
        from_agent: str,
        to_agent: str,
        task_id: str,
        scene_id: str,
        message_type: str,
        content: str,
    ) -> None:
        with self._db_lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO agent_messages (
                        project_id, run_id, from_agent, to_agent, task_id,
                        scene_id, message_type, content, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (project_id, run_id, from_agent, to_agent, task_id, scene_id, message_type, content, _utc_now()),
                )
                conn.commit()
            finally:
                conn.close()

    def register_pipeline(self, spec: PipelineSpec) -> None:
        """Inserts tasks into project.db while preserving existing finished/awaiting tasks for crash-safe resume."""
        for t in spec.tasks:
            if t.agent_id not in self.agents:
                raise ValueError(f"Task '{t.task_id}' references unknown agent '{t.agent_id}'.")

        task_ids = {t.task_id for t in spec.tasks}
        for t in spec.tasks:
            for dep in t.depends_on:
                if dep not in task_ids:
                    raise ValueError(f"Task '{t.task_id}' depends on '{dep}', which is not in this pipeline.")

        with self._db_lock:
            self.memory.ensure_project(spec.project_id)
            conn = self._connect()
            now = _utc_now()
            try:
                for t in spec.tasks:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO tasks (
                            task_id, project_id, thread_id, scene_id, assigned_agent_id,
                            title, description, status, depends_on_json, created_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)
                        """,
                        (
                            t.task_id,
                            spec.project_id,
                            t.task_id,
                            t.scene_id.strip().upper() or "GLOBAL",
                            t.agent_id,
                            t.title,
                            t.goal,
                            json.dumps(t.depends_on),
                            now,
                            now,
                        ),
                    )
                conn.commit()
            finally:
                conn.close()

    def _get_task_rows(self, project_id: str) -> dict[str, dict[str, Any]]:
        with self._db_lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT * FROM tasks WHERE project_id = ? ORDER BY created_at, task_id",
                    (project_id,),
                ).fetchall()
                return {str(r["task_id"]): dict(r) for r in rows}
            finally:
                conn.close()

    def _set_task_status(
        self,
        task_id: str,
        status: str,
        *,
        output_artifact_id: int | None = None,
    ) -> None:
        with self._db_lock:
            conn = self._connect()
            try:
                if output_artifact_id is not None:
                    conn.execute(
                        "UPDATE tasks SET status = ?, output_artifact_id = ?, updated_at = ? WHERE task_id = ?",
                        (status, output_artifact_id, _utc_now(), task_id),
                    )
                else:
                    conn.execute(
                        "UPDATE tasks SET status = ?, updated_at = ? WHERE task_id = ?",
                        (status, _utc_now(), task_id),
                    )
                conn.commit()
            finally:
                conn.close()

    def _get_scene_target_sec(self, project_id: str, scene_id: str) -> int | None:
        if not scene_id.startswith("S"):
            return None
        with self._db_lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    """
                    SELECT structured_json FROM artifacts
                    WHERE project_id = ? AND scene_id = ? AND artifact_type = 'scene' AND status != 'superseded'
                    ORDER BY version DESC LIMIT 1
                    """,
                    (project_id, scene_id),
                ).fetchone()
                if not row or not row["structured_json"]:
                    return None
                data = json.loads(row["structured_json"])
                val = data.get("target_duration_sec")
                return int(val) if val else None
            except (ValueError, TypeError):
                return None
            finally:
                conn.close()

    def _load_upstream_handoffs(
        self,
        project_id: str,
        task: PipelineTaskSpec,
        run_id: str,
    ) -> str:
        if not task.depends_on:
            return ""
        blocks: list[str] = []
        with self._db_lock:
            conn = self._connect()
            try:
                for dep_id in task.depends_on:
                    row = conn.execute(
                        """
                        SELECT t.assigned_agent_id, t.scene_id, t.status AS task_status,
                               a.title, a.content, a.status AS artifact_status, a.artifact_type
                        FROM tasks t
                        LEFT JOIN artifacts a ON a.artifact_id = t.output_artifact_id
                        WHERE t.project_id = ? AND t.task_id = ?
                        """,
                        (project_id, dep_id),
                    ).fetchone()
                    if not row or not row["content"]:
                        continue
                    blocks.append(
                        f"### UPSTREAM HANDOFF FROM {row['assigned_agent_id']} (task={dep_id}, "
                        f"scene={row['scene_id']}, status={row['artifact_status']})\n"
                        f"{row['content']}"
                    )
                    dep_agent = str(row["assigned_agent_id"])
                    dep_type = str(row["artifact_type"] or "output")
                    conn.execute(
                        """
                        INSERT INTO agent_messages (
                            project_id, run_id, from_agent, to_agent, task_id,
                            scene_id, message_type, content, created_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, 'handoff', ?, ?)
                        """,
                        (
                            project_id,
                            run_id,
                            dep_agent,
                            task.agent_id,
                            task.task_id,
                            task.scene_id.upper(),
                            f"Passed {dep_type} from '{dep_id}' ({row['title']}) to '{task.task_id}'.",
                            _utc_now(),
                        ),
                    )
                conn.commit()
            finally:
                conn.close()
        return "\n\n".join(blocks)

    def _run_qc(
        self,
        *,
        task: PipelineTaskSpec,
        output: dict[str, Any],
        mem_context: str,
        det_issues: list[str],
        force_provider: str | None,
    ) -> tuple[dict[str, Any], str]:
        det_block = ""
        if det_issues:
            det_block = (
                "\n\n### DETERMINISTIC VALIDATOR FLAGS (MUST FAIL IF PRESENT)\n"
                + "\n".join(f"- {x}" for x in det_issues)
            )
        mem_block = f"\n\n### SHARED PROJECT MEMORY REFERENCE\n{mem_context}" if mem_context else ""
        prompt = (
            f"### ORIGINAL TASK GOAL\n{task.goal.strip()}{det_block}{mem_block}\n\n"
            f"### AGENT OUTPUT TO AUDIT ({task.agent_id})\n{json.dumps(output, indent=2)}\n\n"
            "Audit strictly and return valid JSON matching QCReview (include EVERY required field, including summary_for_director)."
        )
        llm_resp, parsed = self.router.generate(
            system_prompt=self.orch_cfg["qc_system_prompt"],
            user_prompt=prompt,
            profile=self.orch_cfg["qc_profile"],
            schema_cls=QCReview,
            force_provider=force_provider,
        )
        assert isinstance(parsed, QCReview)
        qc = parsed.model_dump()
        qc["score"] = max(1, min(10, int(qc["score"])))

        # Hard guard: deterministic validator failures override an overly lenient LLM score.
        if det_issues:
            qc["passed"] = False
            qc["score"] = min(qc["score"], 6)
            existing = list(qc.get("issues") or [])
            qc["issues"] = list(dict.fromkeys(det_issues + existing))
            extra_fix = " Fix all deterministic checks: " + " | ".join(det_issues)
            qc["revision_instructions"] = (qc.get("revision_instructions") or "").strip() + extra_fix

        note = (
            f"QC {'PASS' if qc['passed'] else 'FAIL'} ({qc['score']}/10) "
            f"via {llm_resp.provider}/{llm_resp.model} ({llm_resp.latency_ms} ms)"
            f"{_format_failover_suffix(llm_resp.attempts)}"
        )
        return qc, note

    def _execute_single_task(
        self,
        *,
        spec: PipelineSpec,
        task: PipelineTaskSpec,
        force_provider: str | None,
    ) -> dict[str, Any]:
        started_at = _utc_now()
        t0 = time.perf_counter()
        self._set_task_status(task.task_id, "running")
        self._log_message(
            project_id=spec.project_id,
            run_id=spec.pipeline_id,
            from_agent="orchestrator",
            to_agent=task.agent_id,
            task_id=task.task_id,
            scene_id=task.scene_id.upper(),
            message_type="dispatch",
            content=f"Dispatched '{task.task_id}': {task.title}",
        )

        try:
            agent = self.agents[task.agent_id]
            scene_id = task.scene_id.strip().upper() or "GLOBAL"

            with self._db_lock:
                mem_ctx, mem_stats = self.memory.build_context_pack(
                    project_id=spec.project_id,
                    query=f"{task.title}\n{task.goal}",
                    scene_id=scene_id if scene_id != "GLOBAL" else None,
                    token_budget=1200,
                    top_k=6,
                )
            upstream_block = self._load_upstream_handoffs(spec.project_id, task, spec.pipeline_id)
            scene_target_sec = self._get_scene_target_sec(spec.project_id, scene_id)

            context_parts: list[str] = []
            if mem_ctx:
                context_parts.append(f"### SHARED PROJECT MEMORY\n{mem_ctx}")
            if upstream_block:
                context_parts.append(upstream_block)
            if scene_target_sec and task.agent_id == "agent4_scriptwriter":
                target_words = round((scene_target_sec / 60.0) * 145.0)
                context_parts.append(
                    f"### RUNTIME REQUIREMENT\n"
                    f"Target scene duration is {scene_target_sec} seconds (~{target_words} SPOKEN words at 145 wpm, "
                    "excluding [bracketed] or (parenthetical) cues)."
                )
            base_context = "\n\n".join(context_parts)

            attempts_log: list[str] = []
            revision_feedback = ""
            final_output: dict[str, Any] = {}
            final_qc: dict[str, Any] = {}
            final_det: list[str] = []
            final_meta: dict[str, Any] = {}
            revisions_used = 0

            for rev in range(task.max_auto_revisions + 1):
                ctx = base_context
                if rev > 0 and final_output:
                    ctx = (
                        f"{base_context}\n\n"
                        f"### PREVIOUS DRAFT (JSON)\n{json.dumps(final_output, indent=2)}\n\n"
                        f"### REQUIRED REVISION FIXES\n{revision_feedback}"
                    )
                res = agent.run(task.goal, context=ctx, force_provider=force_provider)
                final_output = res.structured_data if res.structured_data is not None else {"text": res.raw_text}
                if task.agent_id == "agent3_storyboard" and isinstance(final_output.get("starter_code"), str):
                    final_output["starter_code"] = normalize_code_newlines(final_output["starter_code"])
                final_meta = {
                    "provider": res.llm.provider,
                    "model": res.llm.model,
                    "latency_ms": res.llm.latency_ms,
                    "used_fallback": res.llm.used_fallback,
                }
                attempts_log.append(
                    f"Draft {rev + 1}: {res.llm.provider}/{res.llm.model} ({res.llm.latency_ms} ms)"
                    f"{_format_failover_suffix(res.llm.attempts)}"
                )

                final_det = run_deterministic_checks(
                    task.agent_id, final_output, scene_target_sec=scene_target_sec
                )
                final_qc, qc_note = self._run_qc(
                    task=task,
                    output=final_output,
                    mem_context=mem_ctx,
                    det_issues=final_det,
                    force_provider=force_provider,
                )
                attempts_log.append(f"QC {rev + 1}: {qc_note}")

                if final_qc["passed"]:
                    break
                if rev < task.max_auto_revisions:
                    revisions_used += 1
                    revision_feedback = (final_qc.get("revision_instructions") or "").strip()
                    self._log_message(
                        project_id=spec.project_id,
                        run_id=spec.pipeline_id,
                        from_agent="qc",
                        to_agent=task.agent_id,
                        task_id=task.task_id,
                        scene_id=scene_id,
                        message_type="auto_revision",
                        content=f"Auto-revision {revisions_used}: {revision_feedback[:300]}",
                    )

            # Save draft files to disk
            out_dir = PROJECT_ROOT / "projects" / _safe_slug(spec.project_id) / "pipeline" / _safe_slug(task.task_id)
            out_dir.mkdir(parents=True, exist_ok=True)
            bundle_path = out_dir / "bundle.json"
            summary_path = out_dir / "summary.md"

            bundle = {
                "pipeline_id": spec.pipeline_id,
                "project_id": spec.project_id,
                "task_id": task.task_id,
                "scene_id": scene_id,
                "active_agent_id": task.agent_id,
                "depends_on": task.depends_on,
                "started_at": started_at,
                "finished_at": _utc_now(),
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                "revisions_used": revisions_used,
                "memory_stats": mem_stats,
                "agent_llm_meta": final_meta,
                "deterministic_issues": final_det,
                "qc_review": final_qc,
                "attempts_log": attempts_log,
                "agent_output": final_output,
            }
            bundle_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

            md_lines = [
                f"# Pipeline Draft — {task.task_id} ({task.title})",
                "",
                f"- **Agent:** `{task.agent_id}` | **Scene:** `{scene_id}` | **Status:** `awaiting_approval`",
                f"- **QC:** {'PASS' if final_qc.get('passed') else 'FAIL'} ({final_qc.get('score')}/10)",
                f"- **Auto Revisions:** {revisions_used} | **Elapsed:** {bundle['elapsed_ms']} ms",
                f"- **Memory Slice:** {mem_stats['chunks_selected']}/{mem_stats['chunks_total']} chunks ({mem_stats['pct_saved']}% saved)",
                "",
                "## Trace",
                *[f"- {line}" for line in attempts_log],
                "",
                "## Output (JSON)",
                "```json",
                json.dumps(final_output, indent=2),
                "```",
                "",
            ]
            summary_path.write_text("\n".join(md_lines), encoding="utf-8")

            # Ingest as DRAFT so downstream waves can hand off while awaiting director sign-off
            with self._db_lock:
                ingested = self.memory.ingest_agent_output(
                    project_id=spec.project_id,
                    agent_id=task.agent_id,
                    agent_output=final_output,
                    thread_id=task.task_id,
                    scene_id=scene_id,
                    status="draft",
                    file_path=str(bundle_path),
                )
            art_id = int(ingested[0]["artifact_id"]) if ingested else None
            self._set_task_status(task.task_id, "awaiting_approval", output_artifact_id=art_id)
            self._log_message(
                project_id=spec.project_id,
                run_id=spec.pipeline_id,
                from_agent=task.agent_id,
                to_agent="director",
                task_id=task.task_id,
                scene_id=scene_id,
                message_type="ready_for_approval",
                content=(
                    f"Completed '{task.task_id}' (QC {final_qc.get('score')}/10, "
                    f"{'PASS' if final_qc.get('passed') else 'FAIL'}, {bundle['elapsed_ms']} ms)."
                ),
            )
            return {
                "task_id": task.task_id,
                "agent_id": task.agent_id,
                "status": "awaiting_approval",
                "started_at": started_at,
                "finished_at": bundle["finished_at"],
                "elapsed_ms": bundle["elapsed_ms"],
                "qc_score": final_qc.get("score"),
                "qc_passed": final_qc.get("passed"),
                "revisions_used": revisions_used,
                "det_issues": final_det,
                "bundle_path": str(bundle_path),
                "attempts_log": attempts_log,
            }

        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            self._set_task_status(task.task_id, "failed")
            self._log_message(
                project_id=spec.project_id,
                run_id=spec.pipeline_id,
                from_agent=task.agent_id,
                to_agent="orchestrator",
                task_id=task.task_id,
                scene_id=task.scene_id.upper(),
                message_type="error",
                content=err[:400],
            )
            return {
                "task_id": task.task_id,
                "agent_id": task.agent_id,
                "status": "failed",
                "started_at": started_at,
                "finished_at": _utc_now(),
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                "error": err,
            }

    def run_pipeline(
        self,
        spec: PipelineSpec,
        *,
        max_workers: int = 2,
        force_provider: str | None = None,
        retry_failed: bool = False,
    ) -> dict[str, Any]:
        self.register_pipeline(spec)
        task_map = {t.task_id: t for t in spec.tasks}
        waves_report: list[dict[str, Any]] = []

        for wave_num in range(1, 12):
            rows = self._get_task_rows(spec.project_id)
            runnable: list[PipelineTaskSpec] = []
            for t in spec.tasks:
                row = rows.get(t.task_id)
                if not row:
                    continue
                cur_status = str(row["status"])
                allowed_start = {"pending", "failed"} if retry_failed else {"pending"}
                if cur_status not in allowed_start:
                    continue
                ok_dep_statuses = {"approved"} if t.require_upstream_approval else {"awaiting_approval", "approved"}
                deps_ready = all(
                    dep in rows and str(rows[dep]["status"]) in ok_dep_statuses for dep in t.depends_on
                )
                if deps_ready:
                    runnable.append(t)

            if not runnable:
                break

            workers = max(1, min(max_workers, len(runnable)))
            wave_results: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(
                        self._execute_single_task,
                        spec=spec,
                        task=t,
                        force_provider=force_provider,
                    ): t.task_id
                    for t in runnable
                }
                for fut in as_completed(futures):
                    wave_results.append(fut.result())

            waves_report.append(
                {
                    "wave": wave_num,
                    "parallel_workers": workers,
                    "tasks": [r["task_id"] for r in wave_results],
                    "results": wave_results,
                }
            )

        return {
            "pipeline_id": spec.pipeline_id,
            "project_id": spec.project_id,
            "waves": waves_report,
            "rate_limiter_stats": self.router.rate_limiter.snapshot(),
            "tasks_snapshot": list(self._get_task_rows(spec.project_id).values()),
        }

    def approve_task(self, project_id: str, task_id: str) -> dict[str, Any]:
        with self._db_lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM tasks WHERE project_id = ? AND task_id = ?",
                    (project_id, task_id),
                ).fetchone()
                if not row:
                    raise ValueError(f"Task '{task_id}' not found in project '{project_id}'.")
                now = _utc_now()
                conn.execute(
                    "UPDATE tasks SET status = 'approved', updated_at = ? WHERE task_id = ?",
                    (now, task_id),
                )
                art_rows = conn.execute(
                    """
                    SELECT artifact_id FROM artifacts
                    WHERE project_id = ? AND source_thread_id = ? AND status = 'draft'
                    """,
                    (project_id, task_id),
                ).fetchall()
                art_ids = [int(r["artifact_id"]) for r in art_rows]
                for aid in art_ids:
                    conn.execute("UPDATE artifacts SET status = 'approved' WHERE artifact_id = ?", (aid,))
                    conn.execute("UPDATE memory_chunks SET status = 'approved' WHERE artifact_id = ?", (aid,))
                conn.execute(
                    """
                    INSERT INTO agent_messages (
                        project_id, run_id, from_agent, to_agent, task_id,
                        scene_id, message_type, content, created_at
                    )
                    VALUES (?, ?, 'director', ?, ?, ?, 'approved', ?, ?)
                    """,
                    (
                        project_id,
                        task_id,
                        str(row["assigned_agent_id"]),
                        task_id,
                        str(row["scene_id"]),
                        f"Director approved '{task_id}' ({len(art_ids)} artifact(s) promoted to approved).",
                        now,
                    ),
                )
                conn.commit()
                return {"task_id": task_id, "status": "approved", "artifacts_promoted": len(art_ids)}
            finally:
                conn.close()

    def reject_task(self, project_id: str, task_id: str, reason: str = "") -> dict[str, Any]:
        with self._db_lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT * FROM tasks WHERE project_id = ? AND task_id = ?",
                    (project_id, task_id),
                ).fetchone()
                if not row:
                    raise ValueError(f"Task '{task_id}' not found in project '{project_id}'.")
                now = _utc_now()
                conn.execute(
                    "UPDATE tasks SET status = 'rejected', updated_at = ? WHERE task_id = ?",
                    (now, task_id),
                )
                art_rows = conn.execute(
                    """
                    SELECT artifact_id FROM artifacts
                    WHERE project_id = ? AND source_thread_id = ? AND status != 'superseded'
                    """,
                    (project_id, task_id),
                ).fetchall()
                removed_chunks = 0
                for ar in art_rows:
                    aid = int(ar["artifact_id"])
                    conn.execute("UPDATE artifacts SET status = 'superseded' WHERE artifact_id = ?", (aid,))
                    c_rows = conn.execute(
                        "SELECT chunk_id FROM memory_chunks WHERE artifact_id = ?", (aid,)
                    ).fetchall()
                    for cr in c_rows:
                        cid = int(cr["chunk_id"])
                        conn.execute("DELETE FROM memory_fts WHERE chunk_id = ?", (cid,))
                        conn.execute("DELETE FROM memory_vec WHERE chunk_id = ?", (cid,))
                        removed_chunks += 1
                    conn.execute("DELETE FROM memory_chunks WHERE artifact_id = ?", (aid,))
                conn.execute(
                    """
                    INSERT INTO agent_messages (
                        project_id, run_id, from_agent, to_agent, task_id,
                        scene_id, message_type, content, created_at
                    )
                    VALUES (?, ?, 'director', ?, ?, ?, 'rejected', ?, ?)
                    """,
                    (
                        project_id,
                        task_id,
                        str(row["assigned_agent_id"]),
                        task_id,
                        str(row["scene_id"]),
                        f"Director rejected '{task_id}'." + (f" Reason: {reason}" if reason else ""),
                        now,
                    ),
                )
                conn.commit()
                return {
                    "task_id": task_id,
                    "status": "rejected",
                    "artifacts_superseded": len(art_rows),
                    "chunks_removed": removed_chunks,
                }
            finally:
                conn.close()

    def recent_messages(self, project_id: str, limit: int = 20) -> list[dict[str, Any]]:
        with self._db_lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT * FROM agent_messages
                    WHERE project_id = ?
                    ORDER BY id DESC LIMIT ?
                    """,
                    (project_id, limit),
                ).fetchall()
                return [dict(r) for r in reversed(rows)]
            finally:
                conn.close()
