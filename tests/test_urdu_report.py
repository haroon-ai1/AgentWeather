"""Every report is published in English and Urdu, with or without a working LLM."""

import pandas as pd
import pytest

from agentweather import urdu
from agentweather.agents.graph import run_agents
from agentweather.agents.llm import LLMClient
from agentweather.agents.report_agent import make_urdu_validator
from agentweather.agents.rules import RULES
from agentweather.dashboard_data import _reports
from agentweather.devtools.fake_llm import SimulatedLLM
from agentweather.pipelines.feature_pipeline import run_backfill


@pytest.mark.parametrize("works", [True, False])
def test_report_has_urdu(settings, store, sim, works):
    now = pd.Timestamp("2026-12-01 10:20", tz="UTC")
    feats = run_backfill(store, settings, days=20, end=now)
    llm = LLMClient(settings, "x", post=SimulatedLLM(failure_rate=0.0 if works else 1.0), sleep=lambda s: None)
    run_agents(store, settings, features=feats.frame, now=now, llm=llm, force_report=True)
    r = store.read("weather_reports").iloc[-1]
    assert urdu.is_urdu(r["headline_ur"]) and urdu.is_urdu(r["body_ur"]) and r["headline"].isascii()
    assert r["source_ur"] == ("llm" if works else "template")
    assert _reports(store.read("weather_reports"), str)[0]["bodyUr"]


def test_old_reports_without_urdu_still_load():
    old = pd.DataFrame([{"created_at": pd.Timestamp("2026-12-01", tz="UTC"), "headline": "h", "body": "b", "trigger": "daily", "text_source": "llm", "model": "m"}])
    assert _reports(old, str)[0]["bodyUr"] == []


def test_validator_and_hazard_names():
    check = make_urdu_validator("AQI peaks at 198 at 21:00 tonight in the city", {"x": 198})
    assert check("سرخی\nآج رات اے کیو آئی ۱۹۸ تک پہنچے گا۔") is None
    assert "Urdu" in check("Headline\nAQI is 198 tonight.")
    assert "numbers" in check("سرخی\nآج رات اے کیو آئی 412 اور پھر 555 تک پہنچے گا۔")
    assert all(urdu.hazard(r.title) != "موسم کی وارننگ" for r in RULES), [r.title for r in RULES if urdu.hazard(r.title) == "موسم کی وارننگ"]
