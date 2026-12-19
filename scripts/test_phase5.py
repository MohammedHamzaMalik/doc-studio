"""Phase 5 verifier: validates all 5 YAML agents, checks PM routing accuracy, and optionally smoke-tests one agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from doc_studio.models import OrchestratorPlan
from doc_studio.orchestrator import (
    _format_failover_suffix,
    discover_agents,
    format_agent_catalog,
    load_orchestrator_config,
)
from doc_studio.router import LLMRouter

ROUTING_TESTS = [
    (
        "agent1_thumbnail",
        "Design a 1280x720 dark-navy thumbnail concept with 3 words of text highlighting the Strait of Hormuz.",
    ),
    (
        "agent2_outline",
        "Build a 6-scene outline with retention hooks for a 15-minute documentary on why overland pipelines struggle to replace the Strait of Hormuz.",
    ),
    (
        "agent3_storyboard",
        "Plan a GeoPandas and Manim animation for scene S03 showing oil tanker routes narrowing through the Strait of Hormuz at 1920x1080.",
    ),
    (
        "agent4_scriptwriter",
        "Write the word-for-word spoken voiceover narration for scene S01 (opening hook, ~45 seconds) with visual cues.",
    ),
    (
        "agent5_editing",
        "Coach me through my very first step inside DaVinci Resolve Free: importing my narration WAV and creating organized media bins.",
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 5-agent verification harness")
    parser.add_argument(
        "--smoke",
        default="",
        help="Optionally run ONE agent directly (e.g., --smoke agent3_storyboard) with a matching test prompt.",
    )
    parser.add_argument("--provider", choices=["auto", "ollama", "gemini", "groq"], default="auto")
    args = parser.parse_args()

    router = LLMRouter()
    agents = discover_agents(router)
    orch_cfg = load_orchestrator_config()
    force = None if args.provider == "auto" else args.provider

    print("=== 1. AGENT REGISTRY CHECK ===")
    for agent_id, agent in agents.items():
        print(
            f"  [OK] {agent_id:<20} | profile={agent.config.profile:<8} | schema={agent.config.output_schema}"
        )
    print(f"Total loaded: {len(agents)} agent(s)\n")

    if len(agents) != 5:
        print(f"WARN: Expected 5 agents, found {len(agents)}")

    if args.smoke:
        if args.smoke not in agents:
            print(f"Unknown agent_id '{args.smoke}'. Choose from: {list(agents)}")
            sys.exit(1)
        goal_map = {aid: prompt for aid, prompt in ROUTING_TESTS}
        prompt = goal_map.get(args.smoke, "Produce one concise sample output matching your role.")
        print(f"=== SMOKE TEST: {args.smoke} (provider={args.provider}) ===")
        result = agents[args.smoke].run(prompt, force_provider=force)
        print(
            f"Backend: {result.llm.provider}/{result.llm.model} ({result.llm.latency_ms} ms)"
            f"{_format_failover_suffix(result.llm.attempts)}"
        )
        print(json.dumps(result.structured_data, indent=2))
        return

    print(f"=== 2. PM ROUTING ACCURACY CHECK (5 LIGHT CALLS, provider={args.provider}) ===")
    catalog = format_agent_catalog(agents)
    passed = 0
    for expected_id, goal in ROUTING_TESTS:
        prompt = (
            f"### DIRECTOR GOAL\n{goal}\n\n"
            f"### AVAILABLE AGENTS\n{catalog}\n\n"
            "Create the delegation plan and return valid JSON matching OrchestratorPlan."
        )
        llm_resp, parsed = router.generate(
            system_prompt=orch_cfg["pm_system_prompt"],
            user_prompt=prompt,
            profile=orch_cfg["pm_profile"],
            schema_cls=OrchestratorPlan,
            force_provider=force,
        )
        assert isinstance(parsed, OrchestratorPlan)
        ok = parsed.assigned_agent_id == expected_id
        passed += int(ok)
        tag = "PASS" if ok else "FAIL"
        print(
            f"  [{tag}] expected={expected_id:<20} got={parsed.assigned_agent_id:<20} "
            f"| {llm_resp.provider}/{llm_resp.model} ({llm_resp.latency_ms} ms)"
            f"{_format_failover_suffix(llm_resp.attempts)}"
        )

    print(f"\n=== SUMMARY: {passed}/{len(ROUTING_TESTS)} ROUTING CHECKS PASSED ===")
    if passed != len(ROUTING_TESTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
