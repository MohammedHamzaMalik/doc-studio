"""Reusable YAML-driven specialist agent runner."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from doc_studio.models import SCHEMA_REGISTRY, AgentConfig, AgentResult
from doc_studio.router import LLMRouter


class BaseAgent:
    """Runs a single configured specialist agent through the shared LLMRouter."""

    def __init__(self, config: AgentConfig, router: LLMRouter) -> None:
        self.config = config
        self.router = router
        self.schema_cls = SCHEMA_REGISTRY.get(config.output_schema) if config.output_schema else None
        if config.output_schema and self.schema_cls is None:
            raise ValueError(
                f"Agent {config.id!r} references unknown schema {config.output_schema!r}. "
                f"Registered schemas: {list(SCHEMA_REGISTRY)}"
            )

    @classmethod
    def from_yaml(cls, path: Path, router: LLMRouter) -> "BaseAgent":
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(AgentConfig.model_validate(raw), router)

    def _build_user_prompt(self, task: str, context: str) -> str:
        parts: list[str] = []
        if context.strip():
            parts.append(f"### RELEVANT PROJECT CONTEXT\n{context.strip()}")
        parts.append(f"### ASSIGNED TASK\n{task.strip()}")
        if self.schema_cls is not None:
            schema_json = json.dumps(self.schema_cls.model_json_schema(), indent=2)
            parts.append(
                "### REQUIRED OUTPUT FORMAT\n"
                "Respond with ONLY a valid JSON object matching this exact schema (no markdown fences, no commentary):\n"
                f"{schema_json}"
            )
        return "\n\n".join(parts)

    def run(
        self,
        task: str,
        *,
        context: str = "",
        force_provider: str | None = None,
    ) -> AgentResult:
        user_prompt = self._build_user_prompt(task, context)
        llm_resp, parsed_obj = self.router.generate(
            system_prompt=self.config.system_prompt,
            user_prompt=user_prompt,
            profile=self.config.profile,
            schema_cls=self.schema_cls,
            local_only=self.config.requires_local,
            force_provider=force_provider,
        )
        return AgentResult(
            agent_id=self.config.id,
            agent_name=self.config.name,
            task=task,
            raw_text=llm_resp.text,
            structured_data=parsed_obj.model_dump() if parsed_obj is not None else None,
            schema_name=self.config.output_schema,
            llm=llm_resp,
        )
