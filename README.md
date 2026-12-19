# Doc Studio — Multi-Agent Documentary Production System

Local-first AI studio built for producing geopolitics map documentaries with **zero paid SaaS dependencies**:
3-tier LLM failover (`groq` / `gemini` / local `ollama`), LangGraph SQLite checkpoints, hybrid FTS5 + `sqlite-vec` Shared Project Memory (`embeddinggemma-2:270m`), bounded parallel DAG pipelines, deterministic pre-QC validators, a local Streamlit Mission Control dashboard, and automated DaVinci Resolve export packs.

## Quick Health Check
```bash
cd ~/youtube/doc-studio
uv run python scripts/doctor.py


```
Launch Mission Control UI (http://localhost:8501):

    cd ~/youtube/doc-studio
    uv run streamlit run src/doc_studio/dashboard.py

## Architecture & Directory Map

- configs/providers.yaml — routing profiles (quality, coding, fast, local_only)
- configs/orchestrator.yaml — PM planner & strict QC auditor prompts
- configs/agents/*.yaml — 5 specialist agents (agent1_thumbnail through agent5_editing)
- configs/pipelines/*.yaml — reusable multi-agent DAG batch definitions
- data/project.db — Shared Project Memory (relational tables + FTS5 + sqlite-vec + agent_messages)
- data/orchestrator_checkpoints.db — LangGraph thread snapshots for human-gated single tasks
- src/doc_studio/ — core engine (router.py, rate_limit.py, agent.py, memory.py, orchestrator.py, pipeline.py, exporter.py, dashboard.py)
- scripts/ — CLI tools (doctor.py, memory_cli.py, test_orchestrator.py, pipeline_cli.py, export_episode.py)
- projects/<project_id>/ — saved deliverables, draft pipeline bundles, and final export/ packs

## Daily Episode Workflow

1. **Create a project:** Dashboard sidebar (➕ Create New Project) or `scripts/memory_cli.py init-project`.

2. **Generate & approve outline:** Run a single PM task in Dashboard Tab 3 (agent2_outline), revise if needed, then approve so it auto-splits into GLOBAL + S01..Sxx.

3. **Ground facts & locked rules:** Record primary EIA/IEA/official sources in Tab 4 (Verified primary source?) or via:

       uv run python scripts/memory_cli.py add-source --project hormuz_pilot --scene S02 --title "EIA World Oil Transit Chokepoints" --ref "https://..." --notes "..." --verified

4. **Run scene batches in parallel:** Execute YAML DAG specs (--workers 2) via Dashboard Tab 1 or:

       uv run python scripts/pipeline_cli.py run --spec configs/pipelines/hormuz_s02_s03_batch.yaml --workers 2 --provider auto

5. **Review & approve drafts:** Check spoken word counts (145 wpm), Python ast.parse() status, and QC notes inside Dashboard Tab 2 before approving.

6. **Export production pack:** Click Build Episode Export Pack in Tab 5 (or run CLI):

       uv run python scripts/export_episode.py --project hormuz_pilot

   Output lands in projects/<project_id>/export/ with 01_master_script.md, 02_visual_cues.md, 03_animation_code/*.py, 04_thumbnail_brief.md, 05_davinci_checklist.md, 06_fact_check_audit.md, and export_manifest.json.

7. **Pre-recording check:** Clear all [ ] items inside 06_fact_check_audit.md before recording audio or rendering final map charts.

## Free-Tier Tips

- Keep --workers 2 and run 2 scenes per pipeline YAML so Groq/Gemini free-tier RPM/TPM limits don't throttle waves.
- If a batch task fails mid-run, sibling tasks still finish; rerun the same command with --retry-failed to resume only failed items.
- If Ollama was stopped during ingest, run:

      uv run python scripts/memory_cli.py reindex --project <id>

  (or click Reindex Missing Embeddings in the Dashboard sidebar).
- Always inspect 03_animation_code/*.py syntax headers before executing code locally.
