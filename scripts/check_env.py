"""Phase 2 smoke test: verifies SQLite-vec, Ollama, Groq, and Gemini fallback models.

Usage:
  uv run python scripts/check_env.py              # Run all 5 checks
  uv run python scripts/check_env.py --gemini-only  # Re-test Gemini fallback chain only (saves Groq quota)
"""

import os
import platform
import sqlite3
import sys
from importlib.metadata import version

import httpx
import sqlite_vec
from dotenv import load_dotenv
from google import genai
from openai import OpenAI

load_dotenv()

DEFAULT_GEMINI_CANDIDATES = [
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
]


def check_runtime() -> None:
    print("=== 1. PYTHON & PACKAGES ===")
    print(f"Python: {sys.version.split()[0]} ({platform.machine()}) at {sys.executable}")
    for pkg in ("google-genai", "openai", "langgraph", "langgraph-checkpoint-sqlite", "sqlite-vec", "streamlit", "pydantic"):
        print(f"  {pkg}: {version(pkg)}")


def check_sqlite_vec() -> bool:
    print("\n=== 2. SQLITE + SQLITE-VEC ===")
    try:
        conn = sqlite3.connect(":memory:")
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        vec_ver = conn.execute("select vec_version()").fetchone()[0]
        conn.close()
        print(f"OK - sqlite3 {sqlite3.sqlite_version} + sqlite-vec {vec_ver}")
        return True
    except Exception as exc:
        print(f"FAIL - {type(exc).__name__}: {exc}")
        return False


def check_ollama_chat() -> bool:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    model = os.getenv("OLLAMA_CHAT_MODEL", "gpt-oss:20b")
    print(f"\n=== 3. OLLAMA LOCAL CHAT ({model}) ===")
    try:
        client = OpenAI(base_url=f"{base_url}/v1", api_key="ollama", timeout=120.0)
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with exactly: OLLAMA_OK"}],
            max_tokens=300,
        )
        text = (resp.choices[0].message.content or "").strip()
        if not text:
            print(f"WARN - empty content (finish_reason={resp.choices[0].finish_reason})")
            return False
        print(f"OK - {text!r}")
        return True
    except Exception as exc:
        print(f"FAIL - {type(exc).__name__}: {exc}")
        return False


def check_ollama_embed() -> bool:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    model = os.getenv("OLLAMA_EMBED_MODEL", "embeddinggemma-2:270m")
    print(f"\n=== 4. OLLAMA LOCAL EMBEDDING ({model}) ===")
    try:
        resp = httpx.post(
            f"{base_url}/api/embed",
            json={
                "model": model,
                "input": "title: none | text: Strait of Hormuz pipeline documentary test",
            },
            timeout=60.0,
        )
        resp.raise_for_status()
        embeddings = resp.json().get("embeddings", [])
        dim = len(embeddings[0]) if embeddings else 0
        if dim > 0:
            print(f"OK - vector dimensions: {dim}")
            return True
        print("FAIL - no embeddings returned")
        return False
    except Exception as exc:
        print(f"FAIL - {type(exc).__name__}: {exc}")
        return False


def check_groq() -> bool:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    model = os.getenv("GROQ_FAST_MODEL", "openai/gpt-oss-20b")
    print(f"\n=== 5. GROQ FREE API ({model}) ===")
    if not api_key or api_key.startswith("your_"):
        print("FAIL - GROQ_API_KEY not configured in .env")
        return False
    try:
        client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=api_key, timeout=60.0)
        raw = client.chat.completions.with_raw_response.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with exactly: GROQ_OK"}],
            max_tokens=300,
        )
        data = raw.parse()
        text = (data.choices[0].message.content or "").strip()
        rem_req = raw.headers.get("x-ratelimit-remaining-requests", "n/a")
        lim_req = raw.headers.get("x-ratelimit-limit-requests", "n/a")
        rem_tok = raw.headers.get("x-ratelimit-remaining-tokens", "n/a")
        lim_tok = raw.headers.get("x-ratelimit-limit-tokens", "n/a")
        print(f"OK - {text!r}")
        print(f"  Live Groq quota headers -> req/day: {rem_req}/{lim_req}, tok/min: {rem_tok}/{lim_tok}")
        return bool(text)
    except Exception as exc:
        print(f"FAIL - {type(exc).__name__}: {exc}")
        return False


def build_gemini_candidates() -> list[str]:
    env_model = os.getenv("GEMINI_MODEL", "").strip()
    candidates = ([env_model] if env_model else []) + DEFAULT_GEMINI_CANDIDATES
    # Deduplicate while preserving order
    return list(dict.fromkeys(candidates))


def check_gemini() -> bool:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    candidates = build_gemini_candidates()
    print("\n=== 6. GEMINI FREE API (FALLBACK CHAIN) ===")
    if not api_key or api_key.startswith("your_"):
        print("SKIP - GEMINI_API_KEY not configured in .env (optional)")
        return False

    client = genai.Client(api_key=api_key)
    try:
        for model in candidates:
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents="Reply with exactly: GEMINI_OK",
                )
                text = (resp.text or "").strip()
                if text:
                    print(f"  [OK] {model} -> {text!r}")
                    print(f"  Recommended GEMINI_MODEL in .env: {model}")
                    return True
                print(f"  [WARN] {model} -> empty response")
            except Exception as exc:
                msg = str(exc).replace("\n", " ")
                if len(msg) > 140:
                    msg = msg[:140] + "..."
                print(f"  [FAIL] {model} -> {type(exc).__name__}: {msg}")
        return False
    finally:
        client.close()


if __name__ == "__main__":
    gemini_only = "--gemini-only" in sys.argv[1:]
    if gemini_only:
        ok = check_gemini()
        print("\n=== SUMMARY (GEMINI ONLY) ===")
        print(f"  [{'PASS' if ok else 'WARN'}] gemini (optional if Groq + Ollama are active)")
        sys.exit(0 if ok else 1)

    check_runtime()
    results = [
        ("sqlite-vec", check_sqlite_vec()),
        ("ollama-chat", check_ollama_chat()),
        ("ollama-embed", check_ollama_embed()),
        ("groq", check_groq()),
        ("gemini", check_gemini()),
    ]
    print("\n=== SUMMARY ===")
    for name, ok in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if not all(ok for _, ok in results):
        sys.exit(1)
