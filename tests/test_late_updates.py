"""When the hourly job is late, the dashboard and the assistant must use the real current hour."""

import pandas as pd

from agentweather import assistant
from agentweather.__main__ import hour_is_done
from agentweather.agents.graph import run_agents
from agentweather.agents.llm import LLMClient
from agentweather.dashboard_data import build_payload
from agentweather.pipelines.feature_pipeline import run_backfill


def test_old_forecast_opens_on_the_current_hour(settings, store, sim):
    ran = pd.Timestamp("2026-12-01 10:20", tz="UTC")
    feats = run_backfill(store, settings, days=20, end=ran)
    assert not hour_is_done(store, ran)
    run_agents(store, settings, features=feats.frame, now=ran, llm=LLMClient(settings, "x", sleep=lambda s: None))
    assert hour_is_done(store, ran + pd.Timedelta(minutes=30))
    assert not hour_is_done(store, ran + pd.Timedelta(hours=1))

    def at(hours):
        now = ran + pd.Timedelta(hours=hours)
        return build_payload(lambda key, days=None: store.read(key), settings, now)

    fresh, late, dead = at(0), at(11), at(40)
    assert fresh["cur"] == 0
    # 21:20 UTC is 02:20 in Islamabad
    assert late["hours"][late["cur"]]["h"] == 2
    assert late["hours"][late["cur"]]["short"] in assistant.answer("outside", late)["text"]
    assert len(late["alerts"]) <= len(fresh["alerts"])
    assert dead["cur"] == len(dead["hours"]) and dead["alerts"] == []
    assert "no forecast yet" in assistant.answer("outside", dead)["text"]
