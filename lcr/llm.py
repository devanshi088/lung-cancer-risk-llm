"""Provider-agnostic LLM call over plain HTTP (no vendor SDKs).

LLM_PROVIDER=none       -> disabled; the chatbot returns the retrieved tables (extractive mode)
LLM_PROVIDER=anthropic  -> ANTHROPIC_API_KEY, LLM_MODEL (default claude-haiku-5-5)
LLM_PROVIDER=openai     -> OPENAI_API_KEY, LLM_MODEL (required), OPENAI_BASE_URL for any
                           OpenAI-compatible server (Groq, Together, vLLM, LM Studio ...)
LLM_PROVIDER=ollama     -> local and free: `ollama pull llama3.1`, LLM_MODEL (default llama3.1)
"""
from __future__ import annotations

import os

import httpx

from lcr import config


class LLMError(RuntimeError):
    pass


def provider() -> str:
    return os.getenv("LLM_PROVIDER", config.LLM_PROVIDER).lower()


def is_enabled() -> bool:
    return provider() in {"anthropic", "openai", "ollama"}


def _model(default: str | None) -> str:
    m = os.getenv("LLM_MODEL", config.LLM_MODEL) or default
    if not m:
        raise LLMError(f"Set LLM_MODEL for provider '{provider()}'")
    return m


def _key(var: str) -> str:
    k = os.getenv(var)
    if not k:
        raise LLMError(f"{var} is not set")
    return k


def complete(system: str, user: str, max_tokens: int = 700) -> str:
    p = provider()
    try:
        if p == "anthropic":
            r = httpx.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": _key("ANTHROPIC_API_KEY"), "anthropic-version": "2023-06-01"},
                json={
                    "model": _model("claude-haiku-5-5"),
                    "max_tokens": max_tokens,
                    "temperature": 0,
                    "system": system,
                    "messages": [{"role": "user", "content": user}],
                },
                timeout=config.LLM_TIMEOUT,
            )
            r.raise_for_status()
            return "".join(b.get("text", "") for b in r.json()["content"] if b.get("type") == "text").strip()

        if p == "openai":
            base = os.getenv("OPENAI_BASE_URL", config.OPENAI_BASE_URL).rstrip("/")
            r = httpx.post(
                f"{base}/chat/completions",
                headers={"Authorization": f"Bearer {_key('OPENAI_API_KEY')}"},
                json={
                    "model": _model(None),
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                },
                timeout=config.LLM_TIMEOUT,
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()

        if p == "ollama":
            base = os.getenv("OLLAMA_URL", config.OLLAMA_URL).rstrip("/")
            r = httpx.post(
                f"{base}/api/chat",
                json={
                    "model": _model("llama3.1"),
                    "stream": False,
                    "options": {"temperature": 0},
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                },
                timeout=config.LLM_TIMEOUT,
            )
            r.raise_for_status()
            return r.json()["message"]["content"].strip()
    except httpx.HTTPStatusError as e:
        raise LLMError(f"{p} returned HTTP {e.response.status_code}: {e.response.text[:200]}") from e
    except httpx.HTTPError as e:
        raise LLMError(f"{p} request failed: {e.__class__.__name__}") from e

    raise LLMError("LLM disabled (LLM_PROVIDER=none)")
