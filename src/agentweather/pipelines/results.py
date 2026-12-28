"""Results summary for the project report (``docs/RESULTS.md``).

Pulls everything from the Feature Store so the numbers in the report are the
real numbers of the deployed system: model comparison, champions, live
forecast accuracy, alert quality, drift detection, LLM call failures and
pipeline health.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Settings, get_settings
from ..metrics import LEDGER_ACTUAL_COLUMN
from ..models.evaluate import angular_diff
from ..store import Store, get_store
from ..utils import utc_now

log = logging.getLogger(__name__)


def _md(df: pd.DataFrame, index: bool = False) -> str:
    if df is None or df.empty:
        return "_no data yet_"
    return df.to_markdown(index=index, floatfmt=".3f")


def model_section(store: Store) -> list[str]:
    ev = store.read("model_evaluations")
    if ev.empty:
        return ["## Models", "", "_no training run yet_", ""]
    last_run = ev.sort_values("trained_at")["train_run_id"].iloc[-1]
    cur = ev[ev["train_run_id"] == last_run]
    order = ["naive", "prophet", "ridge", "random_forest", "lstm"]

    def pivot(value: str) -> pd.DataFrame:
        table = cur.pivot_table(index="target", columns="model_family", values=value, aggfunc="first")
        return table[[c for c in order if c in table.columns]]

    rmse, r2, skill = pivot("rmse"), pivot("r2"), pivot("skill_vs_naive")
    best = cur[cur["is_run_best"] == 1][["target", "model_family", "rmse", "mae", "r2", "skill_vs_naive", "promoted",
                                         "champion_family", "champion_version"]]
    runs = ev.assign(promoted=(ev["promoted"] == 1).astype(int)).groupby("train_run_id").agg(
        trained_at=("trained_at", "first"), promoted=("promoted", "sum")).sort_values("trained_at")
    rain = cur[cur["target"] == "rain"][["model_family", "brier", "roc_auc"]]
    return [
        "## Models", "",
        f"Latest training run: `{last_run}` — validation window {cur['val_start'].min():%Y-%m-%d} → {cur['val_end'].max():%Y-%m-%d}.", "",
        "### Validation RMSE by model family (lower is better)", "", _md(rmse, index=True), "",
        "### Validation R²", "", _md(r2, index=True), "",
        "### Skill vs naive baseline (1 − RMSE/RMSE_naive; > 0 beats the value-24-h-ago baseline)", "", _md(skill, index=True), "",
        "### Best model per target in the latest run", "", _md(best), "",
        "### Rain probability (classification)", "", _md(rain), "",
        f"Training runs so far: {len(runs)}; champion replacements: {int(runs['promoted'].sum())}.", "",
    ]


def live_accuracy_section(store: Store, days: int = 14) -> list[str]:
    now = utc_now()
    ledger = store.read("forecast_ledger", start=now - pd.Timedelta(days=days + 2))
    feats = store.read("weather_features", start=now - pd.Timedelta(days=days + 2))
    if ledger.empty or feats.empty:
        return ["## Live forecast accuracy", "", "_not enough live forecasts yet_", ""]
    ledger = ledger.sort_values("created_at").drop_duplicates(["metric", "target_time"], keep="last")
    actual = feats.set_index(pd.to_datetime(feats["timestamp"], utc=True))
    rows = []
    for metric, col in LEDGER_ACTUAL_COLUMN.items():
        sub = ledger[(ledger["metric"] == metric) & (ledger["target_time"] <= now)]
        if sub.empty or col not in actual.columns:
            continue
        obs = actual[col].reindex(pd.to_datetime(sub["target_time"], utc=True)).to_numpy(dtype=float)
        pred = sub["value"].to_numpy(dtype=float) / (100.0 if metric == "rain_probability" else 1.0)
        ok = np.isfinite(obs) & np.isfinite(pred)
        if ok.sum() == 0:
            continue
        err = angular_diff(obs[ok], pred[ok]) if metric == "wind_dir_deg" else pred[ok] - obs[ok]
        rows.append({"metric": metric, "hours_evaluated": int(ok.sum()), "rmse": float(np.sqrt(np.mean(err**2))),
                     "mae": float(np.mean(np.abs(err))), "bias": float(np.mean(err)) if metric != "wind_dir_deg" else np.nan})
    return [f"## Live forecast accuracy (last {days} days, Forecast Ledger vs observations)", "",
            _md(pd.DataFrame(rows)), ""]


def agent_section(store: Store) -> list[str]:
    alerts = store.read("alerts")
    reports = store.read("weather_reports")
    calls = store.read("agent_calls")
    failed = store.read("failed_calls")
    drift = store.read("drift_log")
    runs = store.read("ledger_runs")
    lines = ["## Agent performance", ""]
    if not runs.empty:
        lines += [f"Graph runs: {len(runs)} ({(runs['status'] == 'ok').mean() * 100:.1f}% fully ok, "
                  f"{(runs['status'] == 'failed').sum()} failed). Median duration {runs['duration_s'].median():.1f} s.", ""]
    lines += ["### Alert quality", ""]
    if alerts.empty:
        lines += ["_no alerts raised yet_", ""]
    else:
        new = alerts[alerts["is_new"] == 1]
        by = new.groupby(["metric", "level"]).size().rename("new_alerts").reset_index()
        lines += [f"{len(alerts)} alert rows over {alerts['run_id'].nunique()} runs; {len(new)} were new "
                  f"(the rest are continuing alerts). Text source: "
                  + ", ".join(f"{k} {v}" for k, v in alerts["text_source"].str.split(":").str[0].value_counts().items()) + ".", "",
                  _md(by), ""]
        # did the hazard actually happen? compare each new alert's peak value with observations
        lines += _alert_verification(store, new)
    lines += ["### Weather reports", ""]
    if reports.empty:
        lines += ["_no reports yet_", ""]
    else:
        lines += [f"{len(reports)} reports; written by LLM: {(reports['text_source'] == 'llm').sum()}, "
                  f"template fallback: {(reports['text_source'] == 'template').sum()}.", ""]
    lines += ["### LLM calls and failures", ""]
    if calls.empty:
        lines += ["_no LLM calls yet (no API key configured or no report/alert needed)_", ""]
    else:
        per = calls.groupby(["agent", "model"]).agg(calls=("call_id", "count"),
                                                     success_rate=("status", lambda s: (s == "success").mean()),
                                                     median_latency_ms=("latency_ms", "median")).reset_index()
        lines += [f"{len(calls)} calls, {len(failed)} failed ({len(failed) / len(calls) * 100:.1f}%).", "", _md(per), ""]
        if not failed.empty:
            reasons = failed.groupby(["status"]).size().rename("count").reset_index()
            lines += ["Failure reasons:", "", _md(reasons), ""]
    lines += ["### Drift detection", ""]
    if drift.empty:
        lines += ["_no drift checks yet_", ""]
    else:
        ev = drift[drift["drifted"] == 1]
        by = drift.groupby(["drift_type", "metric"]).agg(checks=("drift_id", "count"), drifted=("drifted", "sum"),
                                                         max_score=("score", "max")).reset_index()
        retrains = int(runs["retrain_requested"].sum()) if not runs.empty else 0
        lines += [f"{drift['run_id'].nunique()} drift checks, {len(ev)} threshold crossings, {retrains} extra training runs requested.",
                  "", _md(by), ""]
    return lines


def _alert_verification(store: Store, new_alerts: pd.DataFrame) -> list[str]:
    if new_alerts.empty:
        return []
    feats = store.read("weather_features", start=new_alerts["window_start"].min() - pd.Timedelta(hours=1))
    if feats.empty:
        return []
    from ..agents.rules import RULES, heat_index_c

    feats = feats.set_index(pd.to_datetime(feats["timestamp"], utc=True))
    feats["heat_index_c"] = heat_index_c(feats["temperature_c"], feats["humidity_pct"])
    feats["rain_probability"] = feats["rain_observed"] * 100
    rules = {r.key: r for r in RULES}
    checked = hit = 0
    for _, a in new_alerts.drop_duplicates(["run_id", "rule"]).iterrows():
        rule = rules.get(a["rule"])
        if rule is None or rule.column not in feats.columns or a["window_end"] > utc_now():
            continue
        obs = feats.loc[(feats.index >= a["window_start"]) & (feats.index < a["window_end"]), rule.column]
        if obs.empty:
            continue
        checked += 1
        happened = (obs.sum() >= rule.threshold) if rule.aggregate == "sum24" else (
            (obs >= rule.threshold).any() if rule.op == ">=" else (obs <= rule.threshold).any())
        hit += int(happened)
    if not checked:
        return ["Alert verification: no finished alert windows yet.", ""]
    return [f"Alert verification: {hit}/{checked} new alerts ({hit / checked * 100:.0f}%) were confirmed by the observed "
            "values in their window (precision of the hazard rules applied to forecasts).", ""]


def pipeline_section(store: Store) -> list[str]:
    runs = store.read("pipeline_runs")
    if runs.empty:
        return []
    by = runs.groupby(["pipeline", "status"]).size().rename("runs").reset_index()
    return ["## Pipeline health", "", _md(by), ""]


def write_results(output: str | Path = "docs/RESULTS.md", store: Store | None = None, settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    store = store or get_store(settings)
    lines = [f"# AgentWeather results — {settings.city_name}", "",
             f"_Generated {utc_now():%Y-%m-%d %H:%M} UTC from the {store.backend_name} feature store._", ""]
    for section in (model_section, live_accuracy_section, agent_section, pipeline_section):
        try:
            lines += section(store)
        except Exception as exc:  # noqa: BLE001
            log.warning("results section %s failed: %s", section.__name__, exc)
            lines += [f"_section {section.__name__} unavailable: {exc}_", ""]
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path
