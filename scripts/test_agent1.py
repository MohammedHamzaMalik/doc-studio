"""Phase 3 test harness: run Agent 1 independently against local or cloud backends."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from doc_studio.agent import BaseAgent
from doc_studio.router import LLMRouter

DEFAULT_TOPIC = (
    "Documentary Title: 'The Invisible Chokepoints Behind Global Trade'\n"
    "Angle: How three narrow maritime corridors carry critical energy and container flows, "
    "and why overland bypass routes struggle to replace them during a disruption.\n"
    "Style: Clean dark-navy geopolitical map documentary (15-18 minutes)."
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Agent 1 (Thumbnail Designer)")
    parser.add_argument(
        "--provider",
        choices=["auto", "ollama", "gemini", "groq"],
        default="ollama",
        help="Backend to test ('auto' uses full failover chain from configs/providers.yaml).",
    )
    parser.add_argument("--topic", default=DEFAULT_TOPIC, help="Documentary brief passed to Agent 1.")
    parser.add_argument("--save", action="store_true", help="Save JSON output into projects/phase3_test/.")
    args = parser.parse_args()

    router = LLMRouter()
    agent_path = PROJECT_ROOT / "configs" / "agents" / "agent1_thumbnail.yaml"
    agent = BaseAgent.from_yaml(agent_path, router)

    force = None if args.provider == "auto" else args.provider
    print(f"Running {agent.config.name} (provider={args.provider})...\n")
    result = agent.run(args.topic, force_provider=force)

    print("=== ROUTING METADATA ===")
    print(f"  Provider / Model : {result.llm.provider} / {result.llm.model}")
    print(f"  Latency          : {result.llm.latency_ms} ms")
    print(f"  Tokens (in/out)  : {result.llm.input_tokens} / {result.llm.output_tokens}")
    print(f"  Used Fallback    : {result.llm.used_fallback}")
    print(f"  Attempts         : {len(result.llm.attempts)}")
    for att in result.llm.attempts:
        status = "OK" if att.ok else f"FAIL ({att.error})"
        print(f"    - {att.provider}/{att.model}: {status}")

    print("\n=== VALIDATED THUMBNAIL CONCEPT (JSON) ===")
    print(json.dumps(result.structured_data, indent=2))

    if args.save:
        out_dir = PROJECT_ROOT / "projects" / "phase3_test"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"agent1_{result.llm.provider}.json"
        out_file.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        print(f"\nSaved full AgentResult to: {out_file}")


if __name__ == "__main__":
    main()
