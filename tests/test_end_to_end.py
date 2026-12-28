"""Backfill → training → hourly ingestion → LangGraph agents, fully offline."""

import pandas as pd

from agentweather.agents.graph import run_agents
from agentweather.agents.llm import LLMClient
from agentweather.devtools.fake_llm import SimulatedLLM
from agentweather.metrics import LEDGER_METRICS
from agentweather.pipelines.feature_pipeline import run_backfill, run_hourly
from agentweather.pipelines.training_pipeline import run_training


def test_full_system(settings, store, sim):
    now = pd.Timestamp("2026-12-01 10:20", tz="UTC")
    res = run_backfill(store, settings, days=75, end=now)
    assert res.status == "ok" and res.rows_written == 75 * 24 + 1

    train = run_training(store, settings, reason="test", families=["naive", "ridge", "random_forest", "lstm"])
    assert train.status == "ok"
    ev = train.evaluations
    assert set(ev["model_family"]) == {"naive", "ridge", "random_forest", "lstm"}
    assert {"rmse", "mae", "r2"} <= set(ev.columns) and ev["rmse"].notna().all()
    assert len(train.promoted) == 9  # first run: every target gets a champion
    assert not store.read("shap_importance").empty

    # retraining with no new data must not replace champions that are at least as good
    again = run_training(store, settings, reason="test", families=["naive", "ridge"])
    assert all("v2" not in v for v in again.promoted.values()) or len(again.promoted) < 9

    llm = LLMClient(settings, "x", post=SimulatedLLM(failure_rate=0.5, seed=3), sleep=lambda s: None)
    sim.fail_sources = {"aqicn"}
    t1 = now + pd.Timedelta(hours=1)
    sim.now = t1.to_pydatetime()
    feats = run_hourly(store, settings, now=t1)
    assert feats.status in ("ok", "degraded") and feats.sources["aqicn"]["ok"] is False
    out = run_agents(store, settings, features=feats.frame, now=t1, llm=llm, force_report=True, force_drift=True)
    assert out["status"] in ("ok", "partial"), out["state"].get("errors")
    assert not out["state"].get("errors")

    ledger = store.read("forecast_ledger")
    assert len(ledger) == 24 * len(LEDGER_METRICS)
    assert set(ledger["metric"]) == set(LEDGER_METRICS)
    assert (ledger["horizon_h"].between(1, 24)).all()
    assert ledger.loc[ledger["metric"] == "rain_probability", "value"].between(0, 100).all()

    reports = store.read("weather_reports")
    assert len(reports) == 1 and len(reports["body"].iloc[0]) > 100
    assert not store.read("agent_decisions").empty
    assert not store.read("drift_log").empty
    calls = store.read("agent_calls")
    assert len(calls) >= 1 and set(store.read("failed_calls")["call_id"]) <= set(calls["call_id"])

    runs = store.read("ledger_runs")
    assert len(runs) == 1 and runs["status"].iloc[0] == "ok"

    # second hour: same hazards are not "new" again, no report unless due, drift not re-checked
    t2 = t1 + pd.Timedelta(hours=1)
    sim.now = t2.to_pydatetime()
    sim.fail_sources = set()
    feats2 = run_hourly(store, settings, now=t2)
    out2 = run_agents(store, settings, features=feats2.frame, now=t2, llm=llm)
    st2 = out2["state"]
    assert all(not a["is_new"] for a in st2.get("alerts", []) if a["alert_key"] in
               {x["alert_key"] for x in out["state"].get("alerts", [])})
    assert not st2.get("drift")  # checked one hour ago
    assert len(store.read("ledger_runs")) == 2
    assert len(store.read("forecast_ledger")) == 2 * 24 * len(LEDGER_METRICS)
