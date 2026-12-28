import numpy as np
import pandas as pd

from agentweather.agents.drift_agent import calibrated_threshold, psi
from agentweather.agents.llm import LLMClient
from agentweather.devtools.fake_llm import FakeResponse


def _ok(text):
    return FakeResponse(200, {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                              "usage": {"prompt_tokens": 10, "completion_tokens": 5}})


def test_llm_fallback_chain_logs_every_attempt(settings):
    script = {"model-a": [FakeResponse(429, "rate limited"), FakeResponse(503, "busy")], "model-b": [_ok("bad"), _ok("good answer")]}
    seen = []

    def post(url, json=None, headers=None, timeout=None):
        seen.append(json["model"])
        return script[json["model"]].pop(0)

    client = LLMClient(settings, "run-1", post=post, sleep=lambda s: None)
    res = client.complete("report", "sys", "user", validator=lambda t: None if t.startswith("good") else "not good")
    # model-a: 429 then 503 (retry budget 1) → model-b: invalid output → no retry on the same model
    assert not res.ok
    assert seen == ["model-a", "model-a", "model-b"]
    assert [c["status"] for c in client.calls] == ["rate_limited", "http_error", "invalid_output"]
    assert len(client.failed_calls()) == 3

    client2 = LLMClient(settings, "run-2", post=lambda url, json=None, headers=None, timeout=None: _ok("good"), sleep=lambda s: None)
    res2 = client2.complete("report", "s", "u", validator=lambda t: None)
    assert res2.ok and res2.model == "model-a" and client2.calls[0]["prompt_tokens"] == 10


def test_llm_disabled_without_key(settings, monkeypatch):
    from agentweather.config import reset_settings_cache, get_settings

    monkeypatch.delenv("GROQ_API_KEY")
    reset_settings_cache()
    client = LLMClient(get_settings(), "r")
    assert not client.enabled and not client.complete("a", "s", "u").ok and client.calls == []


def test_llm_client_survives_unexpected_exceptions(settings):
    def post(*a, **k):
        raise TypeError("boom")

    client = LLMClient(settings, "r", post=post, sleep=lambda s: None)
    res = client.complete("x", "s", "u")
    assert not res.ok and {c["status"] for c in client.calls} == {"client_error"}


def test_psi_properties():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert psi(ref, rng.normal(0, 1, 2000)) < 0.05
    assert psi(ref, rng.normal(1.5, 1, 2000)) > 1.0
    rain_ref = np.where(rng.random(3000) < 0.9, 0.0, rng.exponential(2, 3000))
    assert np.isfinite(psi(rain_ref, np.zeros(200)))


def test_calibrated_threshold_accounts_for_autocorrelation():
    t = pd.date_range("2025-01-01", periods=24 * 60, freq="h", tz="UTC")
    slow = np.sin(np.arange(len(t)) * 2 * np.pi / (24 * 9))  # 9-day weather cycle: one week never covers all values
    ref = pd.DataFrame({"timestamp": t, "x": slow})
    threshold, n = calibrated_threshold(ref, "x", 168, 0.25)
    assert n >= 8 and threshold > 0.25
    normal_week = psi(slow, slow[-168:])
    assert normal_week <= threshold * 1.05
