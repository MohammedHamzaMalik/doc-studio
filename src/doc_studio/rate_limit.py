"""Thread-safe per-provider rate limiter, Ollama GPU serialization lock, and backoff helpers."""

from __future__ import annotations

import random
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator


@dataclass(frozen=True)
class ProviderLimit:
    max_rpm: int
    min_interval_sec: float
    serialize: bool = False


DEFAULT_LIMITS: dict[str, ProviderLimit] = {
    # Conservative headroom below Groq's 10 RPM free-tier limit (Dec 2026)
    "groq": ProviderLimit(max_rpm=8, min_interval_sec=1.5, serialize=False),
    # Conservative headroom for Gemini free-tier spikes
    "gemini": ProviderLimit(max_rpm=5, min_interval_sec=1.0, serialize=False),
    # Serialize local Metal GPU calls so parallel agents never thrash unified memory
    "ollama": ProviderLimit(max_rpm=60, min_interval_sec=0.0, serialize=True),
}


def backoff_with_jitter(attempt: int, base: float = 1.5, cap: float = 15.0) -> float:
    """Exponential backoff delay with random jitter (seconds)."""
    exp = min(cap, base * (2 ** max(0, attempt - 1)))
    return exp + random.uniform(0.15, 0.75)


class ProviderRateLimiter:
    """Coordinates sliding-window RPM throttling across parallel worker threads."""

    def __init__(self, limits: dict[str, ProviderLimit] | None = None) -> None:
        self.limits = dict(limits or DEFAULT_LIMITS)
        self._lock = threading.Lock()
        self._history: dict[str, deque[float]] = {p: deque() for p in self.limits}
        self._last_call: dict[str, float] = {p: 0.0 for p in self.limits}
        self._gpu_locks: dict[str, threading.Lock] = {
            p: threading.Lock() for p, cfg in self.limits.items() if cfg.serialize
        }
        self._stats: dict[str, dict[str, float | int]] = {
            p: {"calls": 0, "retries": 0, "failures": 0, "waits": 0, "wait_sec": 0.0}
            for p in self.limits
        }

    def _ensure_provider(self, provider: str) -> ProviderLimit:
        if provider not in self.limits:
            self.limits[provider] = ProviderLimit(max_rpm=30, min_interval_sec=0.5, serialize=False)
            self._history[provider] = deque()
            self._last_call[provider] = 0.0
            self._stats[provider] = {"calls": 0, "retries": 0, "failures": 0, "waits": 0, "wait_sec": 0.0}
        return self.limits[provider]

    def _wait_for_slot(self, provider: str) -> None:
        while True:
            sleep_for = 0.0
            with self._lock:
                cfg = self._ensure_provider(provider)
                now = time.monotonic()
                q = self._history[provider]
                while q and now - q[0] >= 60.0:
                    q.popleft()

                wait_interval = max(0.0, (self._last_call[provider] + cfg.min_interval_sec) - now)
                wait_window = max(0.0, (q[0] + 60.05) - now) if len(q) >= cfg.max_rpm else 0.0
                sleep_for = max(wait_interval, wait_window)

                if sleep_for <= 0.0:
                    q.append(now)
                    self._last_call[provider] = now
                    self._stats[provider]["calls"] = int(self._stats[provider]["calls"]) + 1
                    return

                self._stats[provider]["waits"] = int(self._stats[provider]["waits"]) + 1
                self._stats[provider]["wait_sec"] = round(float(self._stats[provider]["wait_sec"]) + sleep_for, 2)

            time.sleep(sleep_for)

    @contextmanager
    def acquire(self, provider: str) -> Iterator[None]:
        gpu_lock = self._gpu_locks.get(provider)
        if gpu_lock is not None:
            gpu_lock.acquire()
        try:
            self._wait_for_slot(provider)
            yield
        finally:
            if gpu_lock is not None:
                gpu_lock.release()

    def record_retry(self, provider: str) -> None:
        with self._lock:
            self._ensure_provider(provider)
            self._stats[provider]["retries"] = int(self._stats[provider]["retries"]) + 1

    def record_failure(self, provider: str) -> None:
        with self._lock:
            self._ensure_provider(provider)
            self._stats[provider]["failures"] = int(self._stats[provider]["failures"]) + 1

    def snapshot(self) -> dict[str, dict[str, float | int]]:
        with self._lock:
            return {p: dict(s) for p, s in self._stats.items()}


GLOBAL_RATE_LIMITER = ProviderRateLimiter()
