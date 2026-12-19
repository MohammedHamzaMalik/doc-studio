"""Shared Pydantic schemas for agents, LLM routing metadata, orchestrator plans, and QC reviews."""

from typing import Any, Literal
from pydantic import BaseModel, Field


class RouteCandidate(BaseModel):
    provider: Literal["gemini", "groq", "ollama"]
    model: str
    effort: Literal["low", "medium", "high"] = "low"


class AgentConfig(BaseModel):
    id: str
    name: str
    role: str
    description: str
    profile: str = "fast"
    output_schema: str | None = None
    requires_local: bool = False
    system_prompt: str


class LLMAttempt(BaseModel):
    provider: str
    model: str
    ok: bool
    error: str | None = None


class LLMResponse(BaseModel):
    text: str
    provider: str
    model: str
    latency_ms: int
    input_tokens: int | None = None
    output_tokens: int | None = None
    used_fallback: bool = False
    attempts: list[LLMAttempt] = Field(default_factory=list)


class ThumbnailConcept(BaseModel):
    """Structured output contract for Agent 1 (Thumbnail Designer)."""

    concept_title: str = Field(description="Short internal label for this thumbnail concept.")
    core_hook: str = Field(description="Single visual curiosity gap the viewer immediately feels.")
    focal_subject: str = Field(description="Primary visual centerpiece on the canvas.")
    map_elements: list[str] = Field(description="Specific map features, zoom framing, arrows, pins, or borders.")
    text_overlay: str = Field(description="Exact 2-4 words placed on the thumbnail (never repeats the title).")
    text_placement: str = Field(description="Exact canvas zone, pixel sizing for 1280x720, font weight, and contrast treatment.")
    color_palette: list[str] = Field(description="3-4 hex colors with their assigned role (e.g., '#0B132B ocean background').")
    composition_layout: str = Field(description="Left/center/right spatial breakdown in 16:9 (1280x720) framing.")
    mobile_readability_check: str = Field(description="How this reads at small phone size (e.g., 160px wide).")
    avoid_list: list[str] = Field(description="Visual clutter or cliches to exclude.")


class SceneItem(BaseModel):
    """One scene block inside Agent 2's outline."""

    scene_id: str = Field(description="Stable scene identifier like 'S01', 'S02', 'S03'.")
    title: str = Field(description="Concise scene title.")
    purpose: str = Field(description="Narrative job this scene performs in the episode.")
    target_duration_sec: int = Field(description="Estimated runtime in seconds.")
    key_information: list[str] = Field(description="Core facts, claims, or beats covered in this scene.")
    retention_hook: str = Field(description="Open loop, question, or tension holding viewer attention.")
    visual_opportunities: list[str] = Field(description="Concrete map, chart, diagram, or animation ideas.")
    transition_out: str = Field(description="How this scene bridges smoothly into the next scene.")


class SceneOutline(BaseModel):
    """Structured output contract for Agent 2 (Story Editor & Retention Strategist)."""

    episode_title: str = Field(description="Working documentary episode title.")
    target_duration_min: int = Field(description="Target full episode runtime in minutes.")
    opening_hook_strategy: str = Field(description="First 30-45 seconds strategy to stop drop-off.")
    retention_anchors: list[str] = Field(description="Mid-episode re-hooks, pattern interrupts, or payoff setups.")
    scenes: list[SceneItem] = Field(description="Ordered list of scenes with stable scene_id tags.")
    overall_arc_summary: str = Field(description="Brief summary of beginning, escalation, and resolution.")
    research_verification_notes: list[str] = Field(description="Claims or figures that must be verified against sources.")


class AnimationPlan(BaseModel):
    """Structured output contract for Agent 3 (Python Motion Graphics Engineer)."""

    scene_id: str = Field(description="Target scene identifier (e.g., 'S04').")
    visual_objective: str = Field(description="What the viewer must understand visually in 3 seconds.")
    tool_stack: list[str] = Field(description="Free Python/video tools used (e.g., 'GeoPandas', 'Matplotlib', 'Manim CE').")
    assets_needed: list[str] = Field(description="Shapefiles, GeoJSON, CSVs, icons, or base rasters required.")
    layer_breakdown: list[str] = Field(description="Bottom-to-top visual layers (ocean, land, borders, routes, labels).")
    render_specs: str = Field(description="Resolution (1920x1080), FPS (30/60), duration, and output format (MP4/MOV).")
    implementation_steps: list[str] = Field(description="Ordered beginner-friendly build steps.")
    starter_code: str = Field(description="Concise working starter Python snippet (under 40 lines).")
    beginner_explanation: str = Field(description="Plain-English walkthrough of how the snippet works.")


class NarrationScript(BaseModel):
    """Structured output contract for Agent 4 (Geopolitical Documentary Scriptwriter)."""

    scene_id: str = Field(description="Target scene identifier (e.g., 'S01').")
    section_title: str = Field(description="Scene or segment title.")
    estimated_duration_sec: int = Field(description="Estimated narration read time at ~145 words/min.")
    word_count_estimate: int = Field(description="Approximate spoken word count of narration_text.")
    narration_text: str = Field(description="Word-for-word spoken documentary narration for this scene.")
    visual_cues: list[str] = Field(description="Exact visual/map cue tags aligned to narration beats.")
    fact_check_flags: list[str] = Field(description="Specific numbers, dates, or claims to verify before recording.")
    pacing_notes: str = Field(description="Delivery tone, pauses, emphasis, and music lift notes.")
    transition_line: str = Field(description="Closing bridge sentence leading into the next scene.")


class EditCoachStep(BaseModel):
    """Structured output contract for Agent 5 (DaVinci Resolve Editing Coach)."""

    project_stage: str = Field(description="Current post-production phase (e.g., 'Media Import', 'Rough Cut', 'Audio Mix').")
    current_step_number: int = Field(description="Sequential step number in the editing workflow.")
    step_title: str = Field(description="Short action-oriented step title.")
    estimated_minutes: int = Field(description="Rough hands-on time to complete this single step.")
    goal: str = Field(description="Clear outcome once this single step is done.")
    davinci_instructions: list[str] = Field(description="Exact, click-by-click instructions inside DaVinci Resolve (one small step only).")
    timeline_and_media_notes: str = Field(description="Track placement, naming, or asset tips relevant to this step.")
    common_mistake_to_avoid: str = Field(description="One pitfall beginners hit on this specific step.")
    verification_check: str = Field(description="How the editor confirms this step succeeded before moving on.")
    next_step_preview: str = Field(description="One-sentence preview of what comes next after confirmation.")


class OrchestratorPlan(BaseModel):
    """Structured delegation plan produced by the Central Project Manager."""

    goal_summary: str = Field(description="Concise 1-2 sentence summary of what the director asked for.")
    assigned_agent_id: str = Field(description="Exact agent_id chosen from the Available Agents list.")
    refined_task: str = Field(description="Self-contained, concrete task brief for the chosen specialist agent.")
    rationale: str = Field(description="Brief explanation of why this agent and framing fit the goal.")
    risks_or_conflicts: list[str] = Field(description="Missing details, factual traps, or scope conflicts to watch.")
    requires_approval: bool = Field(description="True if output needs human director sign-off before finalizing.")
    suggested_filename: str = Field(description="Short lowercase slug (e.g., 'chokepoints_outline') without extension.")


class QCReview(BaseModel):
    """Structured audit report produced by the Quality-Control node."""

    passed: bool = Field(description="True only if score >= 8, zero factual/geographic errors, and all director constraints obeyed.")
    score: int = Field(description="Quality score from 1 to 10.")
    strengths: list[str] = Field(description="Concrete elements that work well.")
    issues: list[str] = Field(description="Factual errors, violated director constraints, bad units, or weak craft. Empty if none.")
    revision_instructions: str = Field(description="Specific fixes for the specialist agent if passed is false; empty string if passed.")
    summary_for_director: str = Field(description="Brief 1-2 sentence executive verdict for the human director.")


class AgentResult(BaseModel):
    agent_id: str
    agent_name: str
    task: str
    raw_text: str
    structured_data: dict[str, Any] | None = None
    schema_name: str | None = None
    llm: LLMResponse


SCHEMA_REGISTRY: dict[str, type[BaseModel]] = {
    "ThumbnailConcept": ThumbnailConcept,
    "SceneOutline": SceneOutline,
    "AnimationPlan": AnimationPlan,
    "NarrationScript": NarrationScript,
    "EditCoachStep": EditCoachStep,
    "OrchestratorPlan": OrchestratorPlan,
    "QCReview": QCReview,
}
