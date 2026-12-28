"""The dashboard payload: valid JSON, taken from the stored tables, honest when they are empty."""

import numpy as np
import pandas as pd

from agentweather.agents.graph import run_agents
from agentweather.agents.llm import LLMClient
from agentweather.dashboard_data import build_payload, to_json_safe
from agentweather.devtools.fake_llm import SimulatedLLM
from agentweather.pipelines.feature_pipeline import run_backfill, run_hourly
from agentweather.pipelines.training_pipeline import run_training


def reader(store, now):
    return lambda key, days=None: store.read(key, start=now - pd.Timedelta(days=days) if days else None)


def test_empty_store(settings, store):
    now = pd.Timestamp("2026-12-01 10:20", tz="UTC")
    p = to_json_safe(build_payload(reader(store, now), settings, now))
    assert p["empty"] is True and p["city"] == "Islamabad"


def test_features_only(settings, store, sim):
    """Before the first agent and training runs every other section must say it is empty."""
    now = pd.Timestamp("2026-12-01 10:20", tz="UTC")
    run_backfill(store, settings, days=5, end=now)
    p = to_json_safe(build_payload(reader(store, now), settings, now))
    assert p["empty"] is False and p["hours"] == [] and p["alerts"] == [] and p["reports"] == []
    assert p["agents"] is None and p["drift"] is None and p["models"] is None and p["accuracy"] == {}


def test_full_payload_matches_the_store(settings, store, sim):
    start = pd.Timestamp("2026-12-01 10:20", tz="UTC")
    run_backfill(store, settings, days=60, end=start)
    run_training(store, settings, reason="test", families=["naive", "ridge"])
    llm = LLMClient(settings, "x", post=SimulatedLLM(failure_rate=0.4, seed=3), sleep=lambda s: None)
    for i in range(1, 5):
        now = start + pd.Timedelta(hours=i)
        sim.now = now.to_pydatetime()
        run_agents(store, settings, features=run_hourly(store, settings, now=now).frame, now=now, llm=llm,
                   force_report=(i == 4), force_drift=(i == 4))
    p = to_json_safe(build_payload(reader(store, now), settings, now))

    ledger = store.read("forecast_ledger")
    last = ledger[ledger["run_id"] == ledger.sort_values("created_at")["run_id"].iloc[-1]]
    assert len(p["hours"]) == 24
    want = last[last["metric"] == "temperature_c"].sort_values("target_time")["value"].to_numpy()
    assert np.allclose([h["t"] for h in p["hours"]], want, atol=0.051)
    wind = last[last["metric"] == "wind_speed_ms"].sort_values("target_time")["value"].to_numpy() * 3.6
    assert np.allclose([h["ws"] for h in p["hours"]], wind, atol=0.051)
    assert p["hours"][0]["h"] == pd.Timestamp(last["target_time"].min()).tz_convert("Asia/Karachi").hour

    assert [c["name"] for c in p["agents"]["cards"]] == ["Forecast Agent", "Alert Agent", "Weather Report Agent", "Drift Agent"]
    assert all(c["steps"] for c in p["agents"]["cards"])
    assert p["agents"]["failedTotal"] == len(store.read("failed_calls"))
    assert p["reports"][0]["body"] and p["drift"]["checks"] >= 1
    assert p["models"]["families"] == ["24 h ago", "Ridge"] and p["models"]["shap"]
    assert set(p["eda"]["metrics"]) == {"aqi", "temperature", "rain", "humidity", "uv", "wind"}
    assert all(len(m["hour"]) == 24 and len(m["month"]) == 12 for m in p["eda"]["metrics"].values())
