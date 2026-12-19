"""Pre-flight health check for Doc Studio (zero cloud tokens consumed)."""

from __future__ import annotations

import importlib
import os
import sqlite3
import sys
from pathlib import Path

import httpx
import sqlite_vec
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

REQUIRED_MODULES = ("pydantic", "yaml", "httpx", "sqlite_vec", "langgraph", "streamlit", "google.genai", "openai")
EXPECTED_TABLES = {"projects", "artifacts", "decisions", "sources", "tasks", "revisions", "memory_chunks"}


def main() -> None:
    print("=== DOC STUDIO DOCTOR ===")
    ok_all = True

    print(f"[INFO] Python       : {sys.version.split()[0]}")
    print(f"[INFO] Project root : {PROJECT_ROOT}")

    # 1. Modules
    for mod in REQUIRED_MODULES:
        try:
            importlib.import_module(mod)
            print(f"[OK]   module       : {mod}")
        except Exception as exc:
            ok_all = False
            print(f"[FAIL] module       : {mod} ({exc})")

    # 2. API keys (boolean only — never prints values)
    for key in ("GEMINI_API_KEY", "GROQ_API_KEY"):
        val = os.getenv(key, "").strip()
        present = bool(val and not val.startswith("your_"))
        print(f"[{'OK' if present else 'WARN'}] env          : {key} {'present' if present else 'missing'}")

    # 3. Ollama + embedding model
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    embed_model = os.getenv("OLLAMA_EMBED_MODEL", "embeddinggemma-2:270m")
    try:
        resp = httpx.get(f"{ollama_url}/api/tags", timeout=3.0)
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        has_embed = any(m == embed_model or m.startswith(embed_model.split(":")[0]) for m in models)
        print(f"[OK]   ollama       : reachable ({len(models)} model(s) installed)")
        print(f"[{'OK' if has_embed else 'WARN'}] embed model  : {embed_model} {'found' if has_embed else 'not listed'}")
    except Exception as exc:
        print(f"[WARN] ollama       : unreachable at {ollama_url} ({type(exc).__name__}; FTS5 fallback remains active)")

    # 4. Config YAMLs
    agents = sorted((PROJECT_ROOT / "configs" / "agents").glob("*.yaml"))
    pipelines = sorted((PROJECT_ROOT / "configs" / "pipelines").glob("*.yaml"))
    print(f"[{'OK' if agents else 'FAIL'}] agent YAMLs  : {len(agents)} found")
    print(f"[{'OK' if pipelines else 'WARN'}] pipelines    : {len(pipelines)} found")
    if not agents:
        ok_all = False

    # 5. Databases & sqlite-vec
    mem_db = PROJECT_ROOT / "data" / "project.db"
    cp_db = PROJECT_ROOT / "data" / "orchestrator_checkpoints.db"
    if mem_db.exists():
        conn = sqlite3.connect(str(mem_db), timeout=10.0)
        try:
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            missing = EXPECTED_TABLES - tables
            proj_cnt = conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0] if "projects" in tables else 0
            msg_ok = "agent_messages" in tables
            print(f"[{'OK' if not missing else 'FAIL'}] project.db   : {proj_cnt} project(s), vec0 loaded, agent_messages={'yes' if msg_ok else 'no'}")
            if missing:
                ok_all = False
                print(f"[FAIL] missing tbls : {sorted(missing)}")
        finally:
            conn.close()
    else:
        print("[WARN] project.db   : not created yet")

    print(f"[{'OK' if cp_db.exists() else 'WARN'}] checkpoints  : {'present' if cp_db.exists() else 'not created yet'}")
    print("\nRESULT:", "HEALTHY" if ok_all else "ISSUES DETECTED")
    if not ok_all:
        sys.exit(1)


if __name__ == "__main__":
    main()
