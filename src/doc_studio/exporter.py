"""Phase 9 Automated Episode Pack Exporter: compiles project.db artifacts into a production-ready folder."""

from __future__ import annotations

import ast
import io
import json
import re
import sqlite3
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from doc_studio.memory import DEFAULT_MEMORY_DB
from doc_studio.pipeline import count_spoken_words, normalize_code_newlines
from doc_studio.router import PROJECT_ROOT

WPM_TARGET = 145.0


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_slug(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip()).strip("_").lower()
    return cleaned or "item"


def _scene_sort_key(scene_id: str) -> tuple[int, int, str]:
    sid = (scene_id or "GLOBAL").strip().upper()
    if sid == "GLOBAL":
        return (0, 0, sid)
    match = re.match(r"^S(\d+)$", sid)
    if match:
        return (1, int(match.group(1)), sid)
    return (2, 9999, sid)


def _parse_structured(raw_json: str | None) -> dict[str, Any]:
    if not raw_json:
        return {}
    try:
        obj = json.loads(raw_json)
        return obj if isinstance(obj, dict) else {}
    except (ValueError, TypeError):
        return {}


def _check_syntax(code: str) -> tuple[bool, str]:
    try:
        ast.parse(code)
        return True, "OK"
    except SyntaxError as exc:
        return False, f"SyntaxError line {exc.lineno}: {exc.msg}"


def _read_snapshot(db_path: Path, project_id: str, include_drafts: bool) -> dict[str, Any]:
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        proj = conn.execute("SELECT * FROM projects WHERE project_id = ?", (project_id,)).fetchone()
        if not proj:
            raise ValueError(f"Project '{project_id}' not found in {db_path}.")

        if include_drafts:
            status_clause = "status IN ('approved', 'draft')"
        else:
            status_clause = "status = 'approved'"

        artifacts = conn.execute(
            f"""
            SELECT * FROM artifacts
            WHERE project_id = ? AND {status_clause}
            ORDER BY version DESC, artifact_id DESC
            """,
            (project_id,),
        ).fetchall()

        decisions = conn.execute(
            "SELECT * FROM decisions WHERE project_id = ? ORDER BY id ASC",
            (project_id,),
        ).fetchall()

        sources = conn.execute(
            "SELECT * FROM sources WHERE project_id = ? ORDER BY verified DESC, id ASC",
            (project_id,),
        ).fetchall()

        tasks = conn.execute(
            "SELECT * FROM tasks WHERE project_id = ? ORDER BY task_id ASC",
            (project_id,),
        ).fetchall()

        return {
            "project": dict(proj),
            "artifacts": [dict(r) for r in artifacts],
            "decisions": [dict(r) for r in decisions],
            "sources": [dict(r) for r in sources],
            "tasks": [dict(r) for r in tasks],
        }
    finally:
        conn.close()


def _dedupe_latest_by_scene_type(rows: list[dict[str, Any]], artifact_type: str) -> dict[str, dict[str, Any]]:
    """Returns the latest artifact per scene_id for a given artifact_type (prefers approved over draft)."""
    selected: dict[str, dict[str, Any]] = {}
    candidates = [r for r in rows if r["artifact_type"] == artifact_type]
    # Prefer approved first, then highest version, then newest artifact_id.
    candidates.sort(
        key=lambda r: (
            1 if r["status"] == "approved" else 0,
            int(r["version"]),
            int(r["artifact_id"]),
        ),
        reverse=True,
    )
    for row in candidates:
        sid = str(row["scene_id"]).upper()
        if sid not in selected:
            selected[sid] = row
    return selected


def _collect_verify_items(
    outline_row: dict[str, Any] | None,
    scene_rows: dict[str, dict[str, Any]],
    script_rows: dict[str, dict[str, Any]],
) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(scene_id: str, source_label: str, claim: str) -> None:
        cleaned = claim.strip()
        if not cleaned:
            return
        key = (scene_id, cleaned.lower())
        if key not in seen:
            seen.add(key)
            items.append({"scene_id": scene_id, "source": source_label, "claim": cleaned})

    if outline_row:
        odata = _parse_structured(outline_row.get("structured_json"))
        for note in odata.get("research_verification_notes") or []:
            _add("GLOBAL", "outline.research_verification_notes", str(note))

    for sid in sorted(scene_rows, key=_scene_sort_key):
        sdata = _parse_structured(scene_rows[sid].get("structured_json"))
        for line in sdata.get("key_information") or []:
            txt = str(line)
            if "[VERIFY]" in txt.upper():
                _add(sid, "scene.key_information", txt)

    for sid in sorted(script_rows, key=_scene_sort_key):
        sc_data = _parse_structured(script_rows[sid].get("structured_json"))
        for flag in sc_data.get("fact_check_flags") or []:
            _add(sid, "script.fact_check_flags", str(flag))

    return items


def export_episode_pack(
    project_id: str,
    *,
    include_drafts: bool = False,
    out_dir: Path | None = None,
    db_path: Path = DEFAULT_MEMORY_DB,
) -> dict[str, Any]:
    """Compiles a complete production export folder for the specified project."""
    snap = _read_snapshot(Path(db_path), project_id, include_drafts=include_drafts)
    proj = snap["project"]
    artifacts = snap["artifacts"]

    export_dir = Path(out_dir) if out_dir else (PROJECT_ROOT / "projects" / _safe_slug(project_id) / "export")
    code_dir = export_dir / "03_animation_code"
    export_dir.mkdir(parents=True, exist_ok=True)
    code_dir.mkdir(parents=True, exist_ok=True)

    # Clear old generated .py files so stale exports never linger
    for old_py in code_dir.glob("*.py"):
        old_py.unlink()

    outline_map = _dedupe_latest_by_scene_type(artifacts, "outline")
    outline_row = outline_map.get("GLOBAL") or (next(iter(outline_map.values())) if outline_map else None)
    scene_map = _dedupe_latest_by_scene_type(artifacts, "scene")
    script_map = _dedupe_latest_by_scene_type(artifacts, "script")
    anim_map = _dedupe_latest_by_scene_type(artifacts, "animation")
    thumb_rows = [r for r in artifacts if r["artifact_type"] == "thumbnail"]
    edit_rows = sorted(
        [r for r in artifacts if r["artifact_type"] == "edit_step"],
        key=lambda r: (_scene_sort_key(str(r["scene_id"])), int(r["artifact_id"])),
    )

    all_scene_ids = sorted(
        {k for k in (set(scene_map) | set(script_map) | set(anim_map)) if k != "GLOBAL"},
        key=_scene_sort_key,
    )
    exported_at = _utc_now()
    mode_label = "approved + draft" if include_drafts else "approved only"

    # ---------------- 01_master_script.md ----------------
    script_lines = [
        f"# Master Narration Script — {proj['title']}",
        "",
        f"- **Project ID:** `{project_id}`",
        f"- **Exported (UTC):** {exported_at} ({mode_label})",
        f"- **Pace Benchmark:** {int(WPM_TARGET)} words/min",
        "",
    ]
    total_spoken_words = 0
    total_est_sec = 0
    scenes_scripted = 0

    if not all_scene_ids:
        script_lines.append("_No scenes found yet. Approve an outline or script first._")
    else:
        for sid in all_scene_ids:
            s_data = _parse_structured(scene_map[sid].get("structured_json")) if sid in scene_map else {}
            sc_row = script_map.get(sid)
            sc_title = s_data.get("title") or (sc_row["title"] if sc_row else "Untitled")
            target_sec = s_data.get("target_duration_sec")

            script_lines.append(f"## {sid} — {sc_title}")
            if not sc_row:
                target_note = f" (outline target: {target_sec}s)" if target_sec else ""
                script_lines.extend([f"_Not scripted yet{target_note}._", ""])
                continue

            scenes_scripted += 1
            sc_data = _parse_structured(sc_row.get("structured_json"))
            narration = str(sc_data.get("narration_text") or sc_row.get("content") or "").strip()
            actual_words = count_spoken_words(narration)
            actual_sec = round((actual_words / WPM_TARGET) * 60.0) if actual_words else 0
            total_spoken_words += actual_words
            total_est_sec += actual_sec

            script_lines.extend(
                [
                    f"- **Status:** `{sc_row['status']}` (v{sc_row['version']})",
                    f"- **Actual Spoken Words:** {actual_words} (~{actual_sec}s at {int(WPM_TARGET)} wpm"
                    + (f" | target: {target_sec}s" if target_sec else "")
                    + ")",
                ]
            )
            if sc_data.get("pacing_notes"):
                script_lines.append(f"- **Pacing Notes:** {sc_data['pacing_notes']}")
            script_lines.extend(["", narration, ""])
            if sc_data.get("transition_line"):
                script_lines.extend([f"> **Transition:** {sc_data['transition_line']}", ""])

    script_lines[5:5] = [
        f"- **Total Spoken Words Exported:** {total_spoken_words} (~{round(total_est_sec / 60.0, 2)} min)",
        f"- **Scenes Scripted:** {scenes_scripted} / {len(all_scene_ids)}",
    ]
    script_path = export_dir / "01_master_script.md"
    script_path.write_text("\n".join(script_lines).strip() + "\n", encoding="utf-8")

    # ---------------- 02_visual_cues.md ----------------
    vis_lines = [
        f"# Visual Cue Sheet — {proj['title']}",
        "",
        f"- **Project ID:** `{project_id}` | **Exported:** {exported_at}",
        "",
    ]
    if proj.get("guidelines"):
        vis_lines.extend([f"**Channel Guidelines:** {proj['guidelines']}", ""])
    for sid in all_scene_ids:
        s_data = _parse_structured(scene_map[sid].get("structured_json")) if sid in scene_map else {}
        sc_data = _parse_structured(script_map[sid].get("structured_json")) if sid in script_map else {}
        an_data = _parse_structured(anim_map[sid].get("structured_json")) if sid in anim_map else {}
        vis_lines.append(f"## {sid} — {s_data.get('title', 'Scene')}")
        opp = s_data.get("visual_opportunities") or []
        if opp:
            vis_lines.append("**Outline Visual Opportunities:**")
            vis_lines.extend(f"- {item}" for item in opp)
        cues = sc_data.get("visual_cues") or []
        if cues:
            vis_lines.append("\n**Script Visual Cues:**")
            vis_lines.extend(f"- {item}" for item in cues)
        if an_data:
            vis_lines.extend(
                [
                    "",
                    f"**Animation Plan:** {an_data.get('visual_objective', '')}",
                    f"- **Tool Stack:** {an_data.get('tool_stack', 'unspecified')}",
                    f"- **Render Specs:** {an_data.get('render_specs', '1920x1080')}",
                ]
            )
            steps = an_data.get("beginner_steps") or []
            if steps:
                vis_lines.append("- **Build Steps:**")
                vis_lines.extend(f"  {i}. {step}" for i, step in enumerate(steps, start=1))
        if not (opp or cues or an_data):
            vis_lines.append("_No visual cues logged yet._")
        vis_lines.append("")

    vis_path = export_dir / "02_visual_cues.md"
    vis_path.write_text("\n".join(vis_lines).strip() + "\n", encoding="utf-8")

    # ---------------- 03_animation_code/ ----------------
    anim_manifest: list[dict[str, Any]] = []
    code_readme = [
        f"# Exported Python Animation Snippets — {proj['title']}",
        "",
        f"Exported: {exported_at} ({mode_label})",
        "",
    ]
    for sid in sorted(anim_map, key=_scene_sort_key):
        arow = anim_map[sid]
        adata = _parse_structured(arow.get("structured_json"))
        raw_code = str(adata.get("starter_code") or "").strip()
        if not raw_code:
            continue
        code = normalize_code_newlines(raw_code)
        ok, msg = _check_syntax(code)
        fname = f"{_safe_slug(sid)}_{_safe_slug(str(arow['title'])[:35])}.py"
        fpath = code_dir / fname
        header = (
            f"# Project: {project_id} | Scene: {sid} | Status: {arow['status']} (v{arow['version']})\n"
            f"# Tool Stack: {adata.get('tool_stack', 'unspecified')}\n"
            f"# Render Specs: {adata.get('render_specs', '1920x1080')}\n"
            f"# Syntax Check (ast.parse): {'OK' if ok else msg}\n\n"
        )
        fpath.write_text(header + code + "\n", encoding="utf-8")
        anim_manifest.append(
            {
                "scene_id": sid,
                "file": f"03_animation_code/{fname}",
                "status": arow["status"],
                "syntax_ok": ok,
                "syntax_message": msg,
            }
        )
        code_readme.append(
            f"- `{fname}` — **{sid}** ({arow['status']}, syntax: `{'OK' if ok else msg}`)"
        )
    if not anim_manifest:
        code_readme.append("_No animation starter_code artifacts exported yet._")
    (code_dir / "README.md").write_text("\n".join(code_readme) + "\n", encoding="utf-8")

    # ---------------- 04_thumbnail_brief.md ----------------
    thumb_lines = [f"# Thumbnail Brief — {proj['title']}", ""]
    if not thumb_rows:
        thumb_lines.append("_No approved thumbnail concept exported yet._")
    else:
        for idx, trow in enumerate(thumb_rows, start=1):
            tdata = _parse_structured(trow.get("structured_json"))
            thumb_lines.append(f"## Concept {idx}: {trow['title']} (`{trow['status']}`, v{trow['version']})")
            if tdata:
                for k, v in tdata.items():
                    thumb_lines.append(f"- **{k}:** {json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v}")
            else:
                thumb_lines.append(str(trow.get("content") or ""))
            thumb_lines.append("")
    thumb_path = export_dir / "04_thumbnail_brief.md"
    thumb_path.write_text("\n".join(thumb_lines).strip() + "\n", encoding="utf-8")

    # ---------------- 05_davinci_checklist.md ----------------
    edit_lines = [
        f"# DaVinci Resolve Assembly Checklist — {proj['title']}",
        "",
        "## Pre-Edit Setup",
        "- [ ] Create 1920x1080 timeline (24 or 30 fps) matching rendered animations.",
        "- [ ] Verify `06_fact_check_audit.md` shows zero unresolved `[VERIFY]` flags before recording.",
        "- [ ] Record narration from `01_master_script.md` (~145 wpm target).",
        "",
        "## Scene-by-Scene Assembly",
    ]
    for sid in all_scene_ids:
        edit_lines.append(f"- [ ] **{sid}:** Sync voiceover, drop rendered map/chart clips from `03_animation_code/`, check lower-thirds & pacing.")
    if edit_rows:
        edit_lines.extend(["", "## Agent 5 Edit Coach Steps"])
        for erow in edit_rows:
            edata = _parse_structured(erow.get("structured_json"))
            edit_lines.append(f"### [{erow['scene_id']}] {erow['title']} (`{erow['status']}`)")
            steps = edata.get("davinci_instructions") or []
            if steps:
                edit_lines.extend(f"- [ ] {step}" for step in steps)
            else:
                edit_lines.append(str(erow.get("content") or ""))
            edit_lines.append("")
    edit_lines.extend(
        [
            "",
            "## Final QC & Upload",
            "- [ ] Check audio levels (consistent dialogue loudness, duck music under VO).",
            "- [ ] Check bottom-right corner of thumbnail mockup stays clear of YouTube duration badge.",
            "- [ ] Watch full cut once end-to-end before exporting final MP4.",
            "",
        ]
    )
    edit_path = export_dir / "05_davinci_checklist.md"
    edit_path.write_text("\n".join(edit_lines).strip() + "\n", encoding="utf-8")

    # ---------------- 06_fact_check_audit.md ----------------
    verify_items = _collect_verify_items(outline_row, scene_map, script_map)
    verified_sources = [s for s in snap["sources"] if int(s["verified"]) == 1]
    unverified_sources = [s for s in snap["sources"] if int(s["verified"]) == 0]
    gate_status = "READY" if (not verify_items and not unverified_sources) else "NEEDS_VERIFICATION"

    audit_lines = [
        f"# Fact-Check & Source Grounding Audit — {proj['title']}",
        "",
        f"- **Pre-Recording Gate:** `{gate_status}`",
        f"- **Open `[VERIFY]` / Flagged Claims:** {len(verify_items)}",
        f"- **Verified Sources Logged:** {len(verified_sources)}",
        f"- **Unverified Sources Logged:** {len(unverified_sources)}",
        f"- **Locked Project Decisions:** {len(snap['decisions'])}",
        "",
        "## Locked Project Decisions",
    ]
    if snap["decisions"]:
        for d in snap["decisions"]:
            audit_lines.append(f"- **[{d['scene_id']}] {d['title']}:** {d['decision_text']}")
    else:
        audit_lines.append("_None logged yet._")

    audit_lines.extend(["", "## Verified Primary Sources"])
    if verified_sources:
        for s in verified_sources:
            ref = f" ({s['url_or_ref']})" if s["url_or_ref"] else ""
            audit_lines.append(f"- [x] **[{s['scene_id']}] {s['title']}**{ref}" + (f" — {s['notes']}" if s["notes"] else ""))
    else:
        audit_lines.append("_No verified sources recorded yet. Add them in Dashboard Tab 4 or via `scripts/memory_cli.py add-source --verified`._")

    audit_lines.extend(["", "## Unverified Sources"])
    if unverified_sources:
        for s in unverified_sources:
            ref = f" ({s['url_or_ref']})" if s["url_or_ref"] else ""
            audit_lines.append(f"- [ ] **[{s['scene_id']}] {s['title']}**{ref}" + (f" — {s['notes']}" if s["notes"] else ""))
    else:
        audit_lines.append("_None._")

    audit_lines.extend(["", "## Flagged Claims Requiring Verification"])
    if verify_items:
        for item in verify_items:
            audit_lines.append(f"- [ ] **[{item['scene_id']}]** {item['claim']} _(`{item['source']}`)_")
    else:
        audit_lines.append("_No open claim flags detected in exported outline/script artifacts._")

    audit_path = export_dir / "06_fact_check_audit.md"
    audit_path.write_text("\n".join(audit_lines).strip() + "\n", encoding="utf-8")

    # ---------------- export_manifest.json ----------------
    files_written = sorted(
        str(p.relative_to(export_dir)) for p in export_dir.rglob("*") if p.is_file() and p.name != "export_manifest.json"
    )
    manifest: dict[str, Any] = {
        "project_id": project_id,
        "title": proj["title"],
        "exported_at": exported_at,
        "include_drafts": include_drafts,
        "export_dir": str(export_dir),
        "scenes_outlined": len(all_scene_ids),
        "scenes_scripted": scenes_scripted,
        "total_spoken_words": total_spoken_words,
        "total_est_sec": total_est_sec,
        "animation_files": len(anim_manifest),
        "animation_syntax_ok": sum(1 for a in anim_manifest if a["syntax_ok"]),
        "animation_details": anim_manifest,
        "thumbnail_concepts": len(thumb_rows),
        "edit_steps": len(edit_rows),
        "verified_sources": len(verified_sources),
        "unverified_sources": len(unverified_sources),
        "verify_items_count": len(verify_items),
        "fact_check_gate": gate_status,
        "files_written": files_written,
    }
    (export_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_export_zip(export_dir: Path) -> bytes:
    """Packs an export folder into an in-memory ZIP archive for one-click download."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(export_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=str(file_path.relative_to(export_dir)))
    return buf.getvalue()
