"""The dashboard assistant answers from the forecast and nothing else."""

import json
from types import SimpleNamespace

import pytest

from agentweather import assistant
from agentweather.agents.llm import LLMClient


def hour(i, aqi, t=12.0, rp=5, mm=0.0):
    return {"day": "Tuesday 29 December", "h": (4 + i) % 24, "short": f"Tue {(4 + i) % 24:02d}:00", "aqi": aqi, "cat": "Unhealthy" if aqi > 150 else "Moderate",
            "t": t, "mm": mm, "rp": rp, "hu": 60, "uv": 1.0, "ws": 5.0, "wd": 40, "from": "NE"}


@pytest.fixture()
def payload():
    hours = [hour(i, 180 - 4 * i, t=6 + i / 2) for i in range(24)]
    return {"city": "Islamabad", "past": [hour(-1, 190) | {"past": True, "rp": None}], "hours": hours,
            "alerts": [{"level": "warning", "audience": "Outdoor workers", "until": "Tue 13:00", "title": "Unhealthy air quality"}]}


def llm(settings, text, status=200):
    def post(url, **kw):
        body = {"choices": [{"message": {"content": text}, "finish_reason": "stop"}], "usage": {}}
        return SimpleNamespace(status_code=status, json=lambda: body, text=json.dumps(body), headers={}, ok=status < 400)

    return LLMClient(settings, "ask-1", post=post, sleep=lambda s: None)


def test_presets_use_the_forecast(payload):
    out = {k: assistant.answer(k, payload) for k in assistant.PRESETS}
    assert all(o["by"] == "rules" for o in out.values())
    assert "180" in out["outside"]["text"] and "N95" in out["outside"]["text"]
    assert "88" in out["air"]["text"] and "180" in out["air"]["text"]
    assert out["rain"]["text"].startswith("Rain is unlikely")


def test_llm_answer_is_used_and_logged(settings, payload):
    client = llm(settings, "The AQI is **180** at 04:00, so keep it short and wear a mask.")
    out = assistant.answer("Can I walk my dog?", payload, client)
    assert out == {"text": "The AQI is 180 at 04:00, so keep it short and wear a mask.", "by": "AI", "lang": "en"}
    assert client.calls[0]["agent"] == "assistant" and client.calls[0]["status"] == "success"


def test_invented_numbers_are_rejected(settings, payload):
    client = llm(settings, "The AQI will reach 412 tonight.")
    out = assistant.answer("How bad is the smog?", payload, client)
    assert out["by"] == "rules" and "412" not in out["text"]
    assert client.failed_calls()


def test_llm_outage_and_no_forecast(settings, payload):
    assert assistant.answer("will it rain", payload, llm(settings, "", status=500))["text"].startswith("Rain is unlikely")
    empty = payload | {"hours": [], "past": []}
    assert "no forecast yet" in assistant.answer("outside", empty)["text"]


def test_urdu_answers(settings, payload):
    for key in assistant.PRESETS:
        out = assistant.answer(key, payload, lang="ur")
        assert out["lang"] == "ur" and "None" not in out["text"]
    # an Urdu question gets an Urdu answer even when the switch is on English and the LLM is down
    out = assistant.answer("کیا آج بارش ہو گی؟", payload, llm(settings, "", status=500))
    assert out["lang"] == "ur" and "بارش" in out["text"]
    out = assistant.answer("ہوا کیسی ہے؟", payload, llm(settings, "ابھی اے کیو آئی ۱۸۰ ہے، ماسک پہنیں۔"))
    assert out["by"] == "AI" and "180" in out["text"]
