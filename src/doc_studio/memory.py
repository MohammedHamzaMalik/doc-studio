"""Phase 6 Shared Project Memory: SQLite + FTS5 + sqlite-vec (local embeddinggemma-2:270m)."""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import httpx
import sqlite_vec
from dotenv import load_dotenv

from doc_studio.router import PROJECT_ROOT

load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_MEMORY_DB = PROJECT_ROOT / "data" / "project.db"
EMBED_DIM = 768
RRF_K = 60

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "what", "why", "how", "can", "into", "about", "when", "will", "your", "our",
    "have", "has", "had", "not", "but", "all", "its", "their", "then", "than",
    "just", "only", "make", "write", "create", "build", "plan", "give", "please",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4) if text else 0


def _normalize_scene_id(scene_id: str | None) -> str:
    if not scene_id:
        return "GLOBAL"
    s = scene_id.strip().upper()
    return s if s else "GLOBAL"


def extract_scene_id(text: str) -> str | None:
    """Finds the first explicit scene code like S01, S02, S12 in user text."""
    match = re.search(r"\b(S\d{2,3})\b", text, flags=re.IGNORECASE)
    return match.group(1).upper() if match else None


def _sanitize_fts_query(query: str) -> str:
    """Turns arbitrary text into a safe FTS5 OR query (prevents quote/punctuation syntax errors)."""
    tokens = re.findall(r"[A-Za-z0-9_]+", query)
    kept = [t for t in tokens if len(t) >= 2 and t.lower() not in STOPWORDS]
    if not kept:
        kept = [t for t in tokens if len(t) >= 2]
    if not kept:
        return ""
    return " OR ".join(f'"{t}"' for t in kept[:12])


def _chunk_text(text: str, max_chars: int = 900, overlap: int = 120) -> list[str]:
    """Splits long documents on paragraph boundaries while keeping short scenes as one chunk."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if not current:
            current = para
        elif len(current) + 2 + len(para) <= max_chars:
            current = f"{current}\n\n{para}"
        else:
            chunks.append(current)
            tail = current[-overlap:].strip() if overlap > 0 and len(current) > overlap else ""
            current = f"{tail}\n\n{para}".strip() if tail else para
            while len(current) > max_chars:
                chunks.append(current[:max_chars].strip())
                current = current[max_chars - overlap :].strip()
    if current:
        chunks.append(current)
    return chunks


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if norm == 0.0:
        return [float(x) for x in vec]
    return [float(x) / norm for x in vec]


def _render_scene_markdown(scene: dict[str, Any]) -> str:
    lines = [
        f"Scene {scene.get('scene_id', '?')}: {scene.get('title', 'Untitled')}",
        f"Purpose: {scene.get('purpose', '')}",
        f"Target Duration: {scene.get('target_duration_sec', '?')} seconds",
        f"Retention Hook: {scene.get('retention_hook', '')}",
    ]
    key_info = scene.get("key_information") or []
    if key_info:
        lines.append("Key Information:")
        lines.extend(f"- {item}" for item in key_info)
    visuals = scene.get("visual_opportunities") or []
    if visuals:
        lines.append("Visual Opportunities:")
        lines.extend(f"- {item}" for item in visuals)
    if scene.get("transition_out"):
        lines.append(f"Transition Out: {scene['transition_out']}")
    return "\n".join(lines)


def _render_outline_overview(data: dict[str, Any]) -> str:
    lines = [
        f"Episode Title: {data.get('episode_title', '')}",
        f"Target Duration: {data.get('target_duration_min', '?')} minutes",
        f"Opening Hook Strategy: {data.get('opening_hook_strategy', '')}",
        f"Overall Arc: {data.get('overall_arc_summary', '')}",
    ]
    anchors = data.get("retention_anchors") or []
    if anchors:
        lines.append("Retention Anchors:")
        lines.extend(f"- {a}" for a in anchors)
    scenes = data.get("scenes") or []
    if scenes:
        lines.append("Scene Map:")
        lines.extend(
            f"- {s.get('scene_id')}: {s.get('title')} ({s.get('target_duration_sec')}s)"
            for s in scenes
        )
    notes = data.get("research_verification_notes") or []
    if notes:
        lines.append("Research Verification Notes:")
        lines.extend(f"- {n}" for n in notes)
    return "\n".join(lines)


def _render_generic_json(data: dict[str, Any], max_depth_lines: int = 80) -> str:
    lines: list[str] = []
    for k, v in data.items():
        if isinstance(v, list):
            lines.append(f"{k}:")
            for item in v:
                if isinstance(item, dict):
                    lines.append(f"- {json.dumps(item, ensure_ascii=False)}")
                else:
                    lines.append(f"- {item}")
        elif isinstance(v, dict):
            lines.append(f"{k}: {json.dumps(v, ensure_ascii=False)}")
        else:
            lines.append(f"{k}: {v}")
        if len(lines) >= max_depth_lines:
            break
    return "\n".join(lines)


def _infer_artifact_type(agent_id: str, data: dict[str, Any]) -> str:
    if "scenes" in data and isinstance(data["scenes"], list):
        return "outline"
    if "narration_text" in data:
        return "script"
    if "concept_title" in data and "text_overlay" in data:
        return "thumbnail"
    if "starter_code" in data and "tool_stack" in data:
        return "animation"
    if "davinci_instructions" in data:
        return "edit_step"
    mapping = {
        "agent1_thumbnail": "thumbnail",
        "agent2_outline": "outline",
        "agent3_storyboard": "animation",
        "agent4_scriptwriter": "script",
        "agent5_editing": "edit_step",
    }
    return mapping.get(agent_id, "output")


class ProjectMemory:
    """Single-file SQLite memory combining relational tables, FTS5, and local sqlite-vec search."""

    def __init__(
        self,
        db_path: Path = DEFAULT_MEMORY_DB,
        ollama_base_url: str | None = None,
        embed_model: str | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.ollama_base_url = (ollama_base_url or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")).rstrip("/")
        self.embed_model = embed_model or os.getenv("OLLAMA_EMBED_MODEL", "embeddinggemma-2:270m")
        self.init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                f"""
                CREATE TABLE IF NOT EXISTS projects (
                    project_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    topic TEXT DEFAULT '',
                    objectives TEXT DEFAULT '',
                    guidelines TEXT DEFAULT '',
                    status TEXT DEFAULT 'active',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS artifacts (
                    artifact_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
                    scene_id TEXT NOT NULL DEFAULT 'GLOBAL',
                    artifact_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    structured_json TEXT,
                    source_agent_id TEXT DEFAULT 'director',
                    source_thread_id TEXT DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'draft',
                    version INTEGER NOT NULL DEFAULT 1,
                    file_path TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
                    scene_id TEXT NOT NULL DEFAULT 'GLOBAL',
                    title TEXT NOT NULL,
                    decision_text TEXT NOT NULL,
                    rationale TEXT DEFAULT '',
                    decided_by TEXT DEFAULT 'director',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sources (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
                    scene_id TEXT NOT NULL DEFAULT 'GLOBAL',
                    title TEXT NOT NULL,
                    url_or_ref TEXT DEFAULT '',
                    notes TEXT DEFAULT '',
                    verified INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
                    thread_id TEXT DEFAULT '',
                    scene_id TEXT NOT NULL DEFAULT 'GLOBAL',
                    assigned_agent_id TEXT DEFAULT '',
                    title TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    depends_on_json TEXT DEFAULT '[]',
                    output_artifact_id INTEGER,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS revisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
                    artifact_id INTEGER,
                    changed_by TEXT NOT NULL,
                    change_summary TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS memory_chunks (
                    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
                    artifact_id INTEGER NOT NULL REFERENCES artifacts(artifact_id) ON DELETE CASCADE,
                    scene_id TEXT NOT NULL DEFAULT 'GLOBAL',
                    artifact_type TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'draft',
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    char_len INTEGER NOT NULL,
                    has_embedding INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
                    chunk_id UNINDEXED,
                    title,
                    content,
                    scene_id,
                    artifact_type,
                    tokenize='porter unicode61'
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS memory_vec USING vec0(
                    chunk_id INTEGER PRIMARY KEY,
                    embedding float[{EMBED_DIM}]
                );
                """
            )

    def _embed_texts(self, inputs: list[str]) -> list[list[float]] | None:
        """Calls local Ollama /api/embed. Returns None gracefully if Ollama is unreachable."""
        if not inputs:
            return []
        try:
            resp = httpx.post(
                f"{self.ollama_base_url}/api/embed",
                json={"model": self.embed_model, "input": inputs},
                timeout=90.0,
            )
            resp.raise_for_status()
            vectors = resp.json().get("embeddings", [])
            if len(vectors) != len(inputs):
                return None
            normalized: list[list[float]] = []
            for vec in vectors:
                if len(vec) != EMBED_DIM:
                    return None
                normalized.append(_l2_normalize(vec))
            return normalized
        except (httpx.HTTPError, OSError, ValueError):
            return None

    def ensure_project(self, project_id: str, title: str | None = None) -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO projects (project_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (project_id, title or project_id, now, now),
            )

    def upsert_project(
        self,
        *,
        project_id: str,
        title: str,
        topic: str = "",
        objectives: str = "",
        guidelines: str = "",
        status: str = "active",
    ) -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO projects (project_id, title, topic, objectives, guidelines, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    title=excluded.title,
                    topic=excluded.topic,
                    objectives=excluded.objectives,
                    guidelines=excluded.guidelines,
                    status=excluded.status,
                    updated_at=excluded.updated_at
                """,
                (project_id, title, topic, objectives, guidelines, status, now, now),
            )
        if guidelines.strip():
            self.store_artifact(
                project_id=project_id,
                artifact_type="guideline",
                title=f"Project Guidelines — {title}",
                content=f"Topic: {topic}\nObjectives: {objectives}\nGuidelines:\n{guidelines}".strip(),
                scene_id="GLOBAL",
                source_agent_id="director",
                status="approved",
            )

    def add_decision(
        self,
        *,
        project_id: str,
        title: str,
        decision_text: str,
        rationale: str = "",
        scene_id: str = "GLOBAL",
        decided_by: str = "director",
    ) -> int:
        self.ensure_project(project_id)
        sc = _normalize_scene_id(scene_id)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO decisions (project_id, scene_id, title, decision_text, rationale, decided_by, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (project_id, sc, title, decision_text, rationale, decided_by, _utc_now()),
            )
            return int(cur.lastrowid)

    def add_source(
        self,
        *,
        project_id: str,
        title: str,
        url_or_ref: str = "",
        notes: str = "",
        scene_id: str = "GLOBAL",
        verified: bool = False,
    ) -> int:
        self.ensure_project(project_id)
        sc = _normalize_scene_id(scene_id)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO sources (project_id, scene_id, title, url_or_ref, notes, verified, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (project_id, sc, title, url_or_ref, notes, 1 if verified else 0, _utc_now()),
            )
            return int(cur.lastrowid)

    def _delete_chunks_for_artifact(self, conn: sqlite3.Connection, artifact_id: int) -> None:
        rows = conn.execute("SELECT chunk_id FROM memory_chunks WHERE artifact_id = ?", (artifact_id,)).fetchall()
        for row in rows:
            cid = int(row["chunk_id"])
            conn.execute("DELETE FROM memory_fts WHERE chunk_id = ?", (cid,))
            conn.execute("DELETE FROM memory_vec WHERE chunk_id = ?", (cid,))
        conn.execute("DELETE FROM memory_chunks WHERE artifact_id = ?", (artifact_id,))

    def store_artifact(
        self,
        *,
        project_id: str,
        artifact_type: str,
        title: str,
        content: str,
        scene_id: str = "GLOBAL",
        structured_data: dict[str, Any] | None = None,
        source_agent_id: str = "director",
        source_thread_id: str = "",
        status: str = "draft",
        file_path: str = "",
    ) -> dict[str, Any]:
        """Stores an artifact, supersedes prior versions with same key, and indexes FTS5 + local vector chunks."""
        self.ensure_project(project_id)
        sc = _normalize_scene_id(scene_id)
        now = _utc_now()
        chunks = _chunk_text(content)
        embed_inputs = [f"title: {title} | text: {ch}" for ch in chunks]
        vectors = self._embed_texts(embed_inputs) if embed_inputs else []

        with self._connect() as conn:
            prev_rows = conn.execute(
                """
                SELECT artifact_id, version FROM artifacts
                WHERE project_id = ? AND artifact_type = ? AND scene_id = ? AND title = ? AND status != 'superseded'
                """,
                (project_id, artifact_type, sc, title),
            ).fetchall()
            next_version = 1
            for prow in prev_rows:
                next_version = max(next_version, int(prow["version"]) + 1)
                old_id = int(prow["artifact_id"])
                conn.execute("UPDATE artifacts SET status = 'superseded' WHERE artifact_id = ?", (old_id,))
                self._delete_chunks_for_artifact(conn, old_id)

            cur = conn.execute(
                """
                INSERT INTO artifacts (
                    project_id, scene_id, artifact_type, title, content, structured_json,
                    source_agent_id, source_thread_id, status, version, file_path, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    sc,
                    artifact_type,
                    title,
                    content,
                    json.dumps(structured_data, ensure_ascii=False) if structured_data is not None else None,
                    source_agent_id,
                    source_thread_id,
                    status,
                    next_version,
                    file_path,
                    now,
                ),
            )
            artifact_id = int(cur.lastrowid)

            embedded_count = 0
            for idx, chunk_text in enumerate(chunks):
                has_vec = 1 if (vectors is not None and idx < len(vectors)) else 0
                c_cur = conn.execute(
                    """
                    INSERT INTO memory_chunks (
                        project_id, artifact_id, scene_id, artifact_type, status,
                        title, content, char_len, has_embedding, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (project_id, artifact_id, sc, artifact_type, status, title, chunk_text, len(chunk_text), has_vec, now),
                )
                chunk_id = int(c_cur.lastrowid)
                conn.execute(
                    """
                    INSERT INTO memory_fts (chunk_id, title, content, scene_id, artifact_type)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (chunk_id, title, chunk_text, sc, artifact_type),
                )
                if has_vec and vectors is not None:
                    conn.execute(
                        "INSERT INTO memory_vec (chunk_id, embedding) VALUES (?, ?)",
                        (chunk_id, sqlite_vec.serialize_float32(vectors[idx])),
                    )
                    embedded_count += 1

            conn.execute(
                """
                INSERT INTO revisions (project_id, artifact_id, changed_by, change_summary, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    artifact_id,
                    source_agent_id,
                    f"Stored {artifact_type} v{next_version} [{sc}] '{title}' ({len(chunks)} chunk(s), status={status})",
                    now,
                ),
            )

        return {
            "artifact_id": artifact_id,
            "scene_id": sc,
            "artifact_type": artifact_type,
            "version": next_version,
            "chunks": len(chunks),
            "embedded": embedded_count,
            "embedding_ok": vectors is not None,
        }

    def ingest_agent_output(
        self,
        *,
        project_id: str,
        agent_id: str,
        agent_output: dict[str, Any],
        thread_id: str = "",
        scene_id: str = "",
        status: str = "approved",
        file_path: str = "",
    ) -> list[dict[str, Any]]:
        """Stores structured output cleanly — splitting SceneOutline into GLOBAL + S01..Sxx chunks."""
        self.ensure_project(project_id)
        results: list[dict[str, Any]] = []
        atype = _infer_artifact_type(agent_id, agent_output)

        if atype == "outline" and isinstance(agent_output.get("scenes"), list):
            ep_title = str(agent_output.get("episode_title") or "Documentary Outline")
            overview_text = _render_outline_overview(agent_output)
            results.append(
                self.store_artifact(
                    project_id=project_id,
                    artifact_type="outline",
                    title=f"Outline Overview — {ep_title}",
                    content=overview_text,
                    scene_id="GLOBAL",
                    structured_data=agent_output,
                    source_agent_id=agent_id,
                    source_thread_id=thread_id,
                    status=status,
                    file_path=file_path,
                )
            )
            for scene in agent_output["scenes"]:
                if not isinstance(scene, dict):
                    continue
                sc_id = _normalize_scene_id(str(scene.get("scene_id") or ""))
                sc_title = f"{sc_id}: {scene.get('title', 'Untitled')}"
                results.append(
                    self.store_artifact(
                        project_id=project_id,
                        artifact_type="scene",
                        title=sc_title,
                        content=_render_scene_markdown(scene),
                        scene_id=sc_id,
                        structured_data=scene,
                        source_agent_id=agent_id,
                        source_thread_id=thread_id,
                        status=status,
                        file_path=file_path,
                    )
                )
            return results

        target_scene = _normalize_scene_id(scene_id or str(agent_output.get("scene_id") or ""))
        title = (
            str(agent_output.get("concept_title") or "")
            or str(agent_output.get("section_title") or "")
            or str(agent_output.get("step_title") or "")
            or str(agent_output.get("visual_objective") or "")[:60]
            or f"{agent_id} deliverable"
        ).strip()
        if atype == "script" and agent_output.get("narration_text"):
            content = (
                f"Scene {target_scene} Script — {title}\n"
                f"Narration:\n{agent_output['narration_text']}\n\n"
                f"Visual Cues:\n" + "\n".join(f"- {c}" for c in (agent_output.get("visual_cues") or []))
            )
        else:
            content = _render_generic_json(agent_output)

        results.append(
            self.store_artifact(
                project_id=project_id,
                artifact_type=atype,
                title=title,
                content=content,
                scene_id=target_scene,
                structured_data=agent_output,
                source_agent_id=agent_id,
                source_thread_id=thread_id,
                status=status,
                file_path=file_path,
            )
        )
        return results

    def ingest_bundle_file(
        self,
        *,
        project_id: str,
        bundle_path: Path,
        status: str = "approved",
    ) -> list[dict[str, Any]]:
        bundle = json.loads(Path(bundle_path).read_text(encoding="utf-8"))
        out = bundle.get("agent_output")
        if not isinstance(out, dict):
            raise ValueError(f"Bundle {bundle_path} does not contain an agent_output JSON object.")
        ingested = self.ingest_agent_output(
            project_id=project_id,
            agent_id=str(bundle.get("active_agent_id", "unknown")),
            agent_output=out,
            thread_id=str(bundle.get("thread_id", "")),
            scene_id=str(bundle.get("scene_id") or ""),
            status=status,
            file_path=str(bundle_path),
        )
        for constraint in bundle.get("director_constraints") or []:
            self.add_decision(
                project_id=project_id,
                title=f"Constraint ({bundle.get('thread_id', 'run')})",
                decision_text=str(constraint),
                decided_by="director",
            )
        return ingested

    def reindex_missing_embeddings(self, project_id: str) -> int:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT chunk_id, title, content FROM memory_chunks
                WHERE project_id = ? AND has_embedding = 0
                """,
                (project_id,),
            ).fetchall()
        if not rows:
            return 0
        inputs = [f"title: {r['title']} | text: {r['content']}" for r in rows]
        vectors = self._embed_texts(inputs)
        if vectors is None:
            return 0
        with self._connect() as conn:
            for row, vec in zip(rows, vectors):
                cid = int(row["chunk_id"])
                conn.execute("DELETE FROM memory_vec WHERE chunk_id = ?", (cid,))
                conn.execute(
                    "INSERT INTO memory_vec (chunk_id, embedding) VALUES (?, ?)",
                    (cid, sqlite_vec.serialize_float32(vec)),
                )
                conn.execute("UPDATE memory_chunks SET has_embedding = 1 WHERE chunk_id = ?", (cid,))
        return len(rows)

    def search_memory(
        self,
        *,
        project_id: str,
        query: str,
        scene_id: str | None = None,
        top_k: int = 6,
    ) -> tuple[list[dict[str, Any]], str]:
        """Hybrid RRF search combining FTS5 keyword matching and local sqlite-vec semantic similarity."""
        target_scene = _normalize_scene_id(scene_id) if scene_id else ""
        query_vecs = self._embed_texts([f"task: search result | query: {query}"]) if query.strip() else None
        mode = "hybrid (FTS5 + sqlite-vec)" if query_vecs else "keyword-only (FTS5)"

        with self._connect() as conn:
            all_rows = conn.execute(
                """
                SELECT c.chunk_id, c.artifact_id, c.scene_id, c.artifact_type, c.status,
                       c.title, c.content, c.char_len, a.source_agent_id, a.version
                FROM memory_chunks c
                JOIN artifacts a ON a.artifact_id = c.artifact_id
                WHERE c.project_id = ? AND a.status != 'superseded'
                """,
                (project_id,),
            ).fetchall()
            if not all_rows:
                return [], mode

            by_id: dict[int, dict[str, Any]] = {int(r["chunk_id"]): dict(r) for r in all_rows}

            fts_ranks: dict[int, int] = {}
            fts_q = _sanitize_fts_query(query)
            if fts_q:
                try:
                    fts_rows = conn.execute(
                        """
                        SELECT chunk_id, bm25(memory_fts) AS rank_score
                        FROM memory_fts
                        WHERE memory_fts MATCH ?
                        ORDER BY rank_score
                        LIMIT 40
                        """,
                        (fts_q,),
                    ).fetchall()
                    rank = 1
                    for r in fts_rows:
                        cid = int(r["chunk_id"])
                        if cid in by_id:
                            fts_ranks[cid] = rank
                            rank += 1
                except sqlite3.OperationalError:
                    pass

            vec_ranks: dict[int, int] = {}
            vec_count = conn.execute("SELECT COUNT(*) FROM memory_vec").fetchone()[0]
            if query_vecs and vec_count > 0:
                k_fetch = min(int(vec_count), 40)
                vec_rows = conn.execute(
                    """
                    SELECT chunk_id, distance
                    FROM memory_vec
                    WHERE embedding MATCH ? AND k = ?
                    ORDER BY distance
                    """,
                    (sqlite_vec.serialize_float32(query_vecs[0]), k_fetch),
                ).fetchall()
                rank = 1
                for r in vec_rows:
                    cid = int(r["chunk_id"])
                    if cid in by_id:
                        vec_ranks[cid] = rank
                        rank += 1

        scored: list[tuple[float, dict[str, Any]]] = []
        for cid, row in by_id.items():
            # When targeting a specific scene, exclude unrelated scene rows unless they are GLOBAL or that scene.
            if target_scene and target_scene != "GLOBAL":
                if row["scene_id"] not in (target_scene, "GLOBAL"):
                    continue

            score = 0.0
            if cid in fts_ranks:
                score += 1.0 / (RRF_K + fts_ranks[cid])
            if cid in vec_ranks:
                score += 1.0 / (RRF_K + vec_ranks[cid])
            if target_scene and row["scene_id"] == target_scene:
                score += 0.05
            elif row["artifact_type"] == "guideline":
                score += 0.03
            elif row["scene_id"] == "GLOBAL":
                score += 0.015
            if row["status"] == "approved":
                score += 0.005

            if score > 0 or not (fts_ranks or vec_ranks):
                row_copy = dict(row)
                row_copy["score"] = round(score, 5)
                row_copy["matched_by"] = "+".join(
                    tag
                    for tag, hit in (
                        ("vec", cid in vec_ranks),
                        ("fts", cid in fts_ranks),
                        ("scene", bool(target_scene and row["scene_id"] == target_scene)),
                    )
                    if hit
                ) or "global"
                scored.append((score, row_copy))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:top_k]], mode

    def build_context_pack(
        self,
        *,
        project_id: str,
        query: str,
        scene_id: str | None = None,
        token_budget: int = 1200,
        top_k: int = 6,
    ) -> tuple[str, dict[str, Any]]:
        """Assembles a compact, token-budgeted project memory brief for an agent call."""
        target_scene = _normalize_scene_id(scene_id) if scene_id else ""
        hits, mode = self.search_memory(
            project_id=project_id,
            query=query,
            scene_id=scene_id,
            top_k=top_k,
        )

        with self._connect() as conn:
            total_row = conn.execute(
                """
                SELECT COUNT(*) AS cnt, COALESCE(SUM(c.char_len), 0) AS total_chars
                FROM memory_chunks c
                JOIN artifacts a ON a.artifact_id = c.artifact_id
                WHERE c.project_id = ? AND a.status != 'superseded'
                """,
                (project_id,),
            ).fetchone()
            total_chunks = int(total_row["cnt"])
            full_project_chars = int(total_row["total_chars"])

            dec_rows = conn.execute(
                """
                SELECT scene_id, title, decision_text FROM decisions
                WHERE project_id = ? AND (scene_id = 'GLOBAL' OR scene_id = ?)
                ORDER BY id DESC LIMIT 5
                """,
                (project_id, target_scene or "GLOBAL"),
            ).fetchall()

            src_rows = conn.execute(
                """
                SELECT scene_id, title, url_or_ref, verified FROM sources
                WHERE project_id = ? AND (scene_id = 'GLOBAL' OR scene_id = ?)
                ORDER BY id DESC LIMIT 5
                """,
                (project_id, target_scene or "GLOBAL"),
            ).fetchall()

        char_budget = token_budget * 4
        sections: list[str] = []
        used_chars = 0
        selected_chunks = 0

        if dec_rows:
            dec_block = "### LOCKED PROJECT DECISIONS\n" + "\n".join(
                f"- [{r['scene_id']}] {r['title']}: {r['decision_text']}" for r in dec_rows
            )
            if used_chars + len(dec_block) <= char_budget:
                sections.append(dec_block)
                used_chars += len(dec_block)

        if src_rows:
            src_block = "### RELEVANT SOURCES\n" + "\n".join(
                f"- [{r['scene_id']}] {'[VERIFIED]' if r['verified'] else '[UNVERIFIED]'} {r['title']}"
                + (f" ({r['url_or_ref']})" if r["url_or_ref"] else "")
                for r in src_rows
            )
            if used_chars + len(src_block) <= char_budget:
                sections.append(src_block)
                used_chars += len(src_block)

        for hit in hits:
            header = (
                f"### [{hit['artifact_type'].upper()} | {hit['scene_id']} | "
                f"{hit['status']} | v{hit['version']}] {hit['title']}"
            )
            block = f"{header}\n{hit['content']}"
            if selected_chunks > 0 and used_chars + len(block) + 2 > char_budget:
                break
            sections.append(block)
            used_chars += len(block) + 2
            selected_chunks += 1

        context_text = "\n\n".join(sections).strip()
        est_tokens = _estimate_tokens(context_text)
        full_est_tokens = max(est_tokens, _estimate_tokens("x" * full_project_chars))
        pct_saved = round(max(0.0, (1.0 - (est_tokens / full_est_tokens)) * 100.0), 1) if full_est_tokens > 0 else 0.0

        stats = {
            "project_id": project_id,
            "scene_filter": target_scene or "ALL",
            "mode": mode,
            "chunks_selected": selected_chunks,
            "chunks_total": total_chunks,
            "est_tokens": est_tokens,
            "full_project_est_tokens": full_est_tokens,
            "pct_saved": pct_saved,
        }
        return context_text, stats

    def project_stats(self, project_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            proj = conn.execute("SELECT * FROM projects WHERE project_id = ?", (project_id,)).fetchone()
            active_art = conn.execute(
                "SELECT COUNT(*) FROM artifacts WHERE project_id = ? AND status != 'superseded'",
                (project_id,),
            ).fetchone()[0]
            superseded_art = conn.execute(
                "SELECT COUNT(*) FROM artifacts WHERE project_id = ? AND status = 'superseded'",
                (project_id,),
            ).fetchone()[0]
            chunks_total = conn.execute(
                "SELECT COUNT(*) FROM memory_chunks WHERE project_id = ?", (project_id,)
            ).fetchone()[0]
            chunks_embedded = conn.execute(
                "SELECT COUNT(*) FROM memory_chunks WHERE project_id = ? AND has_embedding = 1", (project_id,)
            ).fetchone()[0]
            decisions = conn.execute(
                "SELECT COUNT(*) FROM decisions WHERE project_id = ?", (project_id,)
            ).fetchone()[0]
            sources = conn.execute(
                "SELECT COUNT(*) FROM sources WHERE project_id = ?", (project_id,)
            ).fetchone()[0]
            scenes = conn.execute(
                """
                SELECT DISTINCT scene_id FROM artifacts
                WHERE project_id = ? AND status != 'superseded'
                ORDER BY scene_id
                """,
                (project_id,),
            ).fetchall()
        return {
            "exists": proj is not None,
            "title": proj["title"] if proj else "",
            "active_artifacts": int(active_art),
            "superseded_artifacts": int(superseded_art),
            "chunks_total": int(chunks_total),
            "chunks_embedded": int(chunks_embedded),
            "decisions": int(decisions),
            "sources": int(sources),
            "scenes": [r["scene_id"] for r in scenes],
            "db_path": str(self.db_path),
        }
