"""Simulated OpenAI-compatible chat endpoint for tests and the offline demo.

Answers the alert and report prompts with valid output most of the time and
injects realistic failures (HTTP 429, timeouts, invalid output, server errors)
so the fallback chain and the failure log can be exercised without an API key.
"""

from __future__ import annotations

import json as _json

import numpy as np
import requests


class FakeResponse:
    def __init__(self, status_code: int, body: dict | str):
        self.status_code = status_code
        self._body = body
        self.text = body if isinstance(body, str) else _json.dumps(body)

    def json(self):
        if isinstance(self._body, str):
            return _json.loads(self._body)
        return self._body


class SimulatedLLM:
    def __init__(self, failure_rate: float = 0.25, seed: int = 7, always_fail_models: set[str] | None = None):
        self.failure_rate = failure_rate
        self.rng = np.random.default_rng(seed)
        self.always_fail_models = always_fail_models or set()
        self.requests: list[dict] = []

    def __call__(self, url: str, json: dict | None = None, headers: dict | None = None, timeout: float = 30.0):
        payload = json or {}
        self.requests.append(payload)
        model = payload.get("model", "")
        system = payload["messages"][0]["content"]
        user = payload["messages"][1]["content"]
        if model in self.always_fail_models:
            return FakeResponse(503, {"error": {"message": "model is over capacity"}})
        r = self.rng.random()
        if r < self.failure_rate * 0.4:
            return FakeResponse(429, {"error": {"message": "Rate limit reached for requests per minute"}})
        if r < self.failure_rate * 0.6:
            raise requests.Timeout("simulated timeout")
        if r < self.failure_rate * 0.8:
            return self._ok("I'm sorry, I can't help with that.", user)
        if r < self.failure_rate:
            return FakeResponse(500, {"error": {"message": "internal server error"}})
        if "into natural, simple Urdu" in system:
            from ..urdu import template_report

            return self._ok("\n\n".join(template_report(_json.loads(user.split("(JSON):\n", 1)[1]))), user)
        if "weather reporter" in system:
            return self._ok(self._report(user), user)
        if "weather alerts" in system:
            return self._ok(self._alerts(user), user)
        return self._ok("OK", user)

    def _ok(self, content: str, user: str) -> FakeResponse:
        return FakeResponse(200, {
            "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": len(user) // 4, "completion_tokens": len(content) // 4},
        })

    @staticmethod
    def _alerts(user: str) -> str:
        items = _json.loads(user.split("(JSON):\n", 1)[1])
        out = []
        for it in items:
            msg = it["facts_and_advice"]
            if len(msg) > 320:
                msg = msg[:317].rsplit(" ", 1)[0] + "…"
            out.append({"alert_key": it["alert_key"], "title": it["title"][:60], "message": f"{it['audience'].split(' (')[0]}: {msg}"[:440]})
        return _json.dumps(out)

    @staticmethod
    def _report(user: str) -> str:
        from ..agents.report_agent import template_report

        facts = _json.loads(user.split("(JSON):\n", 1)[1])
        headline, body = template_report(facts)
        return f"{headline}\n\n{body}"
