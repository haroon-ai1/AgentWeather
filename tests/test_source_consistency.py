"""Training and live data must come from the same pollution source."""

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from agentweather.metrics import POLLUTANT_VARS, SOURCE_PRIORITY
from agentweather.pipelines.feature_pipeline import run_backfill, run_hourly
from agentweather.sources import openweather
from agentweather.sources.http import SourceError


def test_history_and_live_use_the_same_source(settings, store, sim, monkeypatch):
    now = pd.Timestamp("2026-12-01 10:20", tz="UTC")

    def refuse(*args, **kwargs):
        raise SourceError("history not in plan")

    with monkeypatch.context() as m:
        m.setattr(openweather, "fetch_air_history", refuse)
        run_backfill(store, settings, days=20, end=now)
    sim.now = (now + timedelta(hours=1)).to_pydatetime()
    run_hourly(store, settings, now=now + pd.Timedelta(hours=1))
    frame = store.read("weather_features")
    assert (frame["pm2_5_imp"] == 0).all()  # 0 = first-choice source for every hour, old and new
    assert all(SOURCE_PRIORITY[v][0] == "openmeteo_air" for v in POLLUTANT_VARS)


def test_one_failed_month_keeps_the_others(settings, monkeypatch):
    end = datetime(2026, 12, 1, tzinfo=timezone.utc)
    calls = []

    def fake(url, params, timeout):
        calls.append(params)
        if len(calls) >= 3:
            raise SourceError("HTTP 401")
        return {"list": [{"dt": params["start"], "components": {"pm2_5": 50}}]}

    monkeypatch.setattr(openweather, "get_json", fake)
    out = openweather.fetch_air_history(settings, end - timedelta(days=365), end)
    assert len(out) == 2 and len(calls) == 4
    monkeypatch.setattr(openweather, "get_json", lambda *a, **k: (_ for _ in ()).throw(SourceError("HTTP 401")))
    with pytest.raises(SourceError, match="401"):
        openweather.fetch_air_history(settings, end - timedelta(days=365), end)
