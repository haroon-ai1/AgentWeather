"""LLM client with a fallback chain and full call logging.

Chain: every configured Groq model in order (``GROQ_MODELS``), then an optional
second OpenAI-compatible provider (``FALLBACK_LLM_*``). Each attempt is
retried on rate limits / server errors / timeouts with exponential backoff.
Output that fails the caller's validator counts as a failure and moves on to
the next model. If everything fails the caller uses its deterministic
template, so an agent never stops because of the LLM.

Every attempt is recorded (prompt, response, latency, status) for the agent
call log; failed attempts are also written to the failure log.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable

import requests

from ..config import Settings
from ..sources.http import redact
from ..utils import new_id, utc_now

log = logging.getLogger(__name__)

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


@dataclass
class Provider:
    name: str
    base_url: str
    api_key: str
    model: str


@dataclass
class LLMResult:
    text: str | None
    ok: bool
    provider: str = "none"
    model: str = "none"
    attempts: int = 0
    error: str = ""


class LLMClient:
    def __init__(self, settings: Settings, run_id: str, post: Callable | None = None, sleep: Callable = time.sleep):
        self.settings = settings
        self.run_id = run_id
        self.calls: list[dict] = []
        self._post = post or requests.post
        self._sleep = sleep
        self.providers: list[Provider] = []
        if settings.groq_api_key:
            for model in settings.groq_models:
                self.providers.append(Provider("groq", settings.groq_base_url.rstrip("/"), settings.groq_api_key, model))
        if settings.fallback_llm_base_url and settings.fallback_llm_api_key and settings.fallback_llm_model:
            self.providers.append(
                Provider("fallback", settings.fallback_llm_base_url.rstrip("/"), settings.fallback_llm_api_key, settings.fallback_llm_model)
            )

    @property
    def enabled(self) -> bool:
        return bool(self.providers)

    # ------------------------------------------------------------------ api
    def complete(
        self,
        agent: str,
        system: str,
        user: str,
        validator: Callable[[str], str | None] | None = None,
        max_tokens: int = 1400,
        temperature: float = 0.4,
    ) -> LLMResult:
        """Return the first valid completion along the fallback chain.

        ``validator(text)`` returns None when the text is acceptable, or a short
        reason string when it is not.
        """
        if not self.providers:
            return LLMResult(None, False, error="no LLM provider configured")
        attempts = 0
        last_error = ""
        for provider in self.providers:
            for attempt in range(1, self.settings.llm_max_retries + 2):
                attempts += 1
                status, text, error, retryable = self._call(agent, provider, system, user, max_tokens, temperature, attempt)
                if status == "success":
                    reason = validator(text) if validator else None
                    if reason is None:
                        return LLMResult(text, True, provider.name, provider.model, attempts)
                    # mark the logged call as invalid so it shows up in the failure log
                    self._mark_invalid(reason)
                    last_error = f"{provider.model}: invalid output ({reason})"
                    break  # a different model is more useful than asking the same one again
                last_error = f"{provider.model}: {error}"
                if not retryable:
                    break
                if attempt <= self.settings.llm_max_retries:
                    self._sleep(min(2.0 ** attempt, 20.0))
        return LLMResult(None, False, attempts=attempts, error=last_error)

    # ------------------------------------------------------------- internals
    def _payload(self, provider: Provider, system: str, user: str, max_tokens: int, temperature: float, reasoning: bool) -> dict:
        payload = {
            "model": provider.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if reasoning and "gpt-oss" in provider.model:
            payload["reasoning_effort"] = "low"  # keep the token budget for the answer
        return payload

    def _call(self, agent: str, provider: Provider, system: str, user: str, max_tokens: int, temperature: float,
              attempt: int) -> tuple[str, str, str, bool]:
        url = f"{provider.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {provider.api_key}", "Content-Type": "application/json"}
        started = time.monotonic()
        status, text, error, retryable = "error", "", "", True
        usage: dict = {}
        try:
            resp = self._post(url, json=self._payload(provider, system, user, max_tokens, temperature, True),
                              headers=headers, timeout=self.settings.llm_timeout_s)
            if resp.status_code == 400 and "reasoning" in (resp.text or "").lower():
                resp = self._post(url, json=self._payload(provider, system, user, max_tokens, temperature, False),
                                  headers=headers, timeout=self.settings.llm_timeout_s)
            if resp.status_code >= 400:
                status = "rate_limited" if resp.status_code == 429 else "http_error"
                error = f"HTTP {resp.status_code}: {redact(resp.text[:300])}"
                retryable = resp.status_code in RETRYABLE_STATUS
            else:
                body = resp.json()
                choice = (body.get("choices") or [{}])[0]
                text = ((choice.get("message") or {}).get("content") or "").strip()
                usage = body.get("usage") or {}
                if text:
                    status = "success"
                else:
                    status, error = "empty_response", f"empty content (finish_reason={choice.get('finish_reason')})"
                    retryable = False
        except requests.Timeout:
            status, error = "timeout", f"no response within {self.settings.llm_timeout_s:.0f}s"
        except requests.RequestException as exc:
            status, error = "network_error", redact(str(exc))[:300]
        except ValueError as exc:
            status, error = "bad_json", str(exc)[:200]
            retryable = False
        except Exception as exc:  # noqa: BLE001 - never let a client bug stop an agent
            status, error = "client_error", f"{type(exc).__name__}: {redact(str(exc))[:200]}"
            retryable = False
        latency_ms = (time.monotonic() - started) * 1000.0
        self.calls.append({
            "call_id": new_id("llm"),
            "run_id": self.run_id,
            "timestamp": utc_now(),
            "agent": agent,
            "provider": provider.name,
            "model": provider.model,
            "attempt": attempt,
            "prompt": f"[system]\n{system}\n\n[user]\n{user}",
            "response": text,
            "latency_ms": latency_ms,
            "status": status,
            "error": error,
            "prompt_tokens": usage.get("prompt_tokens", -1),
            "completion_tokens": usage.get("completion_tokens", -1),
        })
        level = logging.INFO if status == "success" else logging.WARNING
        log.log(level, "LLM %s %s/%s attempt %d → %s (%.0f ms) %s", agent, provider.name, provider.model, attempt, status,
                latency_ms, error)
        return status, text, error, retryable

    def _mark_invalid(self, reason: str) -> None:
        if self.calls:
            self.calls[-1]["status"] = "invalid_output"
            self.calls[-1]["error"] = f"validation failed: {reason}"

    def failed_calls(self) -> list[dict]:
        return [c for c in self.calls if c["status"] != "success"]
