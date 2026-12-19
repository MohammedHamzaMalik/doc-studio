"""3-tier LLM router with thread-safe rate limiting, backoff with jitter, and automatic failover."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import OpenAI
from pydantic import BaseModel

from doc_studio.models import LLMAttempt, LLMResponse, RouteCandidate
from doc_studio.rate_limit import GLOBAL_RATE_LIMITER, ProviderRateLimiter, backoff_with_jitter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

TRANSIENT_HINTS = (
    "503",
    "502",
    "504",
    "500",
    "429",
    "unavailable",
    "resource_exhausted",
    "rate limit",
    "overloaded",
    "timeout",
)


def extract_json_text(raw: str) -> str:
    """Extracts a JSON object string even if a model wraps output in Markdown fences or prose."""
    text = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1].strip()
    return text


def _is_transient(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(hint in msg for hint in TRANSIENT_HINTS)


def _short_err(exc: Exception, limit: int = 160) -> str:
    msg = str(exc).replace("\n", " ").strip()
    return f"{type(exc).__name__}: {msg[:limit] + ('...' if len(msg) > limit else '')}"


class LLMRouter:
    """Routes requests across Gemini API, Groq API, and local Ollama with rate limiting & failover."""

    def __init__(
        self,
        providers_path: Path | None = None,
        rate_limiter: ProviderRateLimiter | None = None,
    ) -> None:
        self.providers_path = providers_path or (PROJECT_ROOT / "configs" / "providers.yaml")
        raw_cfg = yaml.safe_load(self.providers_path.read_text(encoding="utf-8"))
        self.profiles: dict[str, list[RouteCandidate]] = {
            name: [RouteCandidate.model_validate(item) for item in items]
            for name, items in raw_cfg.get("profiles", {}).items()
        }
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        self.rate_limiter = rate_limiter if rate_limiter is not None else GLOBAL_RATE_LIMITER

    def _resolve_candidates(
        self,
        profile: str,
        local_only: bool = False,
        force_provider: str | None = None,
    ) -> list[RouteCandidate]:
        if local_only:
            candidates = list(self.profiles.get("local_only", []))
        elif profile in self.profiles:
            candidates = list(self.profiles[profile])
        else:
            raise ValueError(f"Unknown routing profile: {profile!r}. Available: {list(self.profiles)}")

        if force_provider:
            if force_provider == "ollama" and local_only:
                return candidates
            filtered = [c for c in candidates if c.provider == force_provider]
            if not filtered:
                seen: set[tuple[str, str]] = set()
                for group in self.profiles.values():
                    for c in group:
                        key = (c.provider, c.model)
                        if c.provider == force_provider and key not in seen:
                            filtered.append(c)
                            seen.add(key)
            if not filtered:
                raise ValueError(f"No models configured for provider {force_provider!r}")
            return filtered

        return candidates

    def _call_gemini(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        effort: str,
        schema_cls: type[BaseModel] | None,
    ) -> tuple[str, int | None, int | None]:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key or api_key.startswith("your_"):
            raise RuntimeError("GEMINI_API_KEY is missing in .env")

        cfg_kwargs: dict[str, Any] = {"system_instruction": system_prompt}
        if schema_cls is not None:
            cfg_kwargs["response_mime_type"] = "application/json"
            cfg_kwargs["response_schema"] = schema_cls
        if model.startswith("gemini-4-"):
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=effort.upper())

        client = genai.Client(api_key=api_key)
        try:
            resp = client.models.generate_content(
                model=model,
                contents=user_prompt,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            text = (resp.text or "").strip()
            if not text:
                raise RuntimeError("Empty response text returned by Gemini")
            usage = getattr(resp, "usage_metadata", None)
            in_tok = getattr(usage, "prompt_token_count", None) if usage else None
            out_tok = getattr(usage, "candidates_token_count", None) if usage else None
            return text, in_tok, out_tok
        finally:
            client.close()

    def _call_groq(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        effort: str,
        schema_cls: type[BaseModel] | None,
    ) -> tuple[str, int | None, int | None]:
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key or api_key.startswith("your_"):
            raise RuntimeError("GROQ_API_KEY is missing in .env")

        client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=api_key, timeout=90.0)
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_completion_tokens": 4096,
        }
        if model.startswith("openai/gpt-oss-"):
            kwargs["reasoning_effort"] = effort if effort in ("low", "medium", "high") else "low"
        if schema_cls is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_cls.__name__,
                    "strict": False,
                    "schema": schema_cls.model_json_schema(),
                },
            }

        resp = client.chat.completions.create(**kwargs)
        text = (resp.choices[0].message.content or "").strip()
        if not text:
            raise RuntimeError(f"Empty content returned by Groq (finish_reason={resp.choices[0].finish_reason})")
        usage = getattr(resp, "usage", None)
        in_tok = getattr(usage, "prompt_tokens", None) if usage else None
        out_tok = getattr(usage, "completion_tokens", None) if usage else None
        return text, in_tok, out_tok

    def _call_ollama(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        effort: str,
        schema_cls: type[BaseModel] | None,
    ) -> tuple[str, int | None, int | None]:
        client = OpenAI(base_url=f"{self.ollama_base_url}/v1", api_key="ollama", timeout=180.0)
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": 4096,
        }
        if model.startswith("gpt-oss"):
            kwargs["reasoning_effort"] = effort if effort in ("low", "medium", "high") else "low"
        if schema_cls is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_cls.__name__,
                    "schema": schema_cls.model_json_schema(),
                },
            }

        resp = client.chat.completions.create(**kwargs)
        text = (resp.choices[0].message.content or "").strip()
        if not text:
            raise RuntimeError(f"Empty content returned by Ollama (finish_reason={resp.choices[0].finish_reason})")
        usage = getattr(resp, "usage", None)
        in_tok = getattr(usage, "prompt_tokens", None) if usage else None
        out_tok = getattr(usage, "completion_tokens", None) if usage else None
        return text, in_tok, out_tok

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        profile: str = "fast",
        schema_cls: type[BaseModel] | None = None,
        local_only: bool = False,
        force_provider: str | None = None,
    ) -> tuple[LLMResponse, BaseModel | None]:
        """Executes a prompt down the candidate chain with rate limiting, jittered retry, and failover."""
        candidates = self._resolve_candidates(profile, local_only=local_only, force_provider=force_provider)
        attempts: list[LLMAttempt] = []

        for idx, cand in enumerate(candidates):
            max_tries = 2  # 1 initial call + 1 exponential-backoff retry on transient errors
            for try_num in range(1, max_tries + 1):
                t0 = time.perf_counter()
                try:
                    with self.rate_limiter.acquire(cand.provider):
                        if cand.provider == "gemini":
                            text, in_tok, out_tok = self._call_gemini(
                                cand.model, system_prompt, user_prompt, cand.effort, schema_cls
                            )
                        elif cand.provider == "groq":
                            text, in_tok, out_tok = self._call_groq(
                                cand.model, system_prompt, user_prompt, cand.effort, schema_cls
                            )
                        elif cand.provider == "ollama":
                            text, in_tok, out_tok = self._call_ollama(
                                cand.model, system_prompt, user_prompt, cand.effort, schema_cls
                            )
                        else:
                            raise ValueError(f"Unsupported provider: {cand.provider}")

                    parsed_obj: BaseModel | None = None
                    if schema_cls is not None:
                        json_text = extract_json_text(text)
                        parsed_obj = schema_cls.model_validate_json(json_text)
                        text = json.dumps(parsed_obj.model_dump(), indent=2)

                    latency_ms = int((time.perf_counter() - t0) * 1000)
                    attempts.append(LLMAttempt(provider=cand.provider, model=cand.model, ok=True))
                    llm_resp = LLMResponse(
                        text=text,
                        provider=cand.provider,
                        model=cand.model,
                        latency_ms=latency_ms,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        used_fallback=(idx > 0),
                        attempts=attempts,
                    )
                    return llm_resp, parsed_obj

                except Exception as exc:
                    self.rate_limiter.record_failure(cand.provider)
                    if try_num < max_tries and _is_transient(exc):
                        self.rate_limiter.record_retry(cand.provider)
                        time.sleep(backoff_with_jitter(try_num))
                        continue
                    attempts.append(
                        LLMAttempt(provider=cand.provider, model=cand.model, ok=False, error=_short_err(exc))
                    )
                    break

        summary = " | ".join(f"{a.provider}/{a.model}: {a.error}" for a in attempts)
        raise RuntimeError(f"All LLM candidates failed -> {summary}")
