"""
TriageOS — Centralized LLM Client
Handles all NVIDIA NIM API calls with retry, token tracking, and error handling.
"""
import json
import httpx
import time
from typing import Optional, Dict, Any
from config import settings


class LLMResponse:
    """Wrapper around raw LLM response with metadata."""
    def __init__(self, content: str, tokens_used: int = 0, latency_ms: float = 0.0, raw: dict = None):
        self.content = content
        self.tokens_used = tokens_used
        self.latency_ms = latency_ms
        self.raw = raw or {}

    def as_json(self) -> Optional[dict]:
        """Try to parse the content as JSON, handling markdown fences."""
        text = self.content.strip()
        # Strip markdown code fences
        if "```json" in text:
            text = text.split("```json", 1)[1].split("```", 1)[0]
        elif "```" in text:
            text = text.split("```", 1)[1].split("```", 1)[0]
        try:
            return json.loads(text.strip())
        except json.JSONDecodeError:
            return None


def call_llm(
    system_prompt: str,
    user_prompt: str,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    retries: int = 2,
) -> LLMResponse:
    """
    Call the NVIDIA NIM LLM API with automatic retry and token tracking.
    Returns an LLMResponse object.  Falls back to an error response on failure.
    """
    api_key = settings.nim_api_key
    base_url = settings.nim_base_url.rstrip("/")
    model = settings.nim_model

    if not api_key:
        return LLMResponse(
            content="",
            tokens_used=0,
            latency_ms=0.0,
            raw={"error": "No API key configured"},
        )

    payload = {
        "model": model,
        "temperature": temperature if temperature is not None else settings.llm_temperature,
        "max_tokens": max_tokens or settings.llm_max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_error = None
    for attempt in range(retries + 1):
        try:
            t0 = time.perf_counter()
            resp = httpx.post(
                f"{base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=settings.llm_timeout,
            )
            latency = (time.perf_counter() - t0) * 1000
            resp.raise_for_status()
            body = resp.json()

            content = body["choices"][0]["message"]["content"]
            usage = body.get("usage", {})
            tokens = usage.get("total_tokens", 0)

            return LLMResponse(
                content=content,
                tokens_used=tokens,
                latency_ms=latency,
                raw=body,
            )
        except Exception as e:
            last_error = e
            if attempt < retries:
                time.sleep(1.0 * (attempt + 1))  # Linear backoff

    return LLMResponse(
        content="",
        tokens_used=0,
        latency_ms=0.0,
        raw={"error": str(last_error)},
    )
