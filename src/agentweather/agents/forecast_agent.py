"""Forecast Agent.

Loads the latest features and the champion model of every target, produces a
24-hour-ahead forecast for each metric, saves it to the Forecast Ledger in the
Feature Store and passes it on to the other agents.

Row ``t`` of the feature table predicts hour ``t + 24``. The newest 24 rows
(which have no target yet) therefore give the forecast for each of the next
24 hours.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..features import wind_direction_from_uv
from ..metrics import HORIZON_HOURS, LEDGER_UNITS, TARGET_NAMES
from ..models.base import NaivePredictor
from ..models.lstm import SEQ_LEN, LSTMPredictor
from ..models.registry import load_champion
from .state import AgentState, RunContext, decision

log = logging.getLogger(__name__)

AGENT = "forecast_agent"
HISTORY_HOURS = HORIZON_HOURS + SEQ_LEN + 24  # enough rows for LSTM windows and rolling features
STALE_AFTER_HOURS = 3


def load_models(ctx: RunContext) -> tuple[dict, list[dict]]:
    """Champion per target (cached on the context); naive fallback where none exists."""
    decisions = []
    if ctx.models:
        return ctx.models, decisions
    for target in TARGET_NAMES:
        champion = load_champion(ctx.store, target, ctx.model_cache_dir)
        if champion is None:
            ctx.models[target] = {"model": NaivePredictor(target).fit(pd.DataFrame(), np.array([])), "family": "naive",
                                  "version": -1, "val_rmse": np.nan, "fallback": True}
            decisions.append(decision(ctx, AGENT, f"use naive baseline for {target}",
                                      "no champion model in the registry yet"))
        else:
            model, meta, version = champion
            ctx.models[target] = {"model": model, "family": meta.get("family", "?"), "version": version,
                                  "val_rmse": meta.get("val_rmse", np.nan), "naive_rmse": meta.get("naive_rmse", np.nan),
                                  "train_end": meta.get("train_end"), "fallback": False}
    return ctx.models, decisions


def recent_features(ctx: RunContext, state: AgentState) -> pd.DataFrame:
    feats = state.get("features")
    if isinstance(feats, pd.DataFrame) and len(feats) >= HORIZON_HOURS:
        return feats
    start = ctx.run_time - pd.Timedelta(hours=HISTORY_HOURS + 24)
    return ctx.store.read("weather_features", start=start, end=ctx.run_time)


def build_forecast(frame: pd.DataFrame, models: dict) -> tuple[pd.DataFrame, dict]:
    """Wide forecast (one row per target hour) from the newest 24 feature rows."""
    frame = frame.sort_values("timestamp").drop_duplicates(subset=["ts"], keep="last").reset_index(drop=True)
    tail = frame.tail(HISTORY_HOURS).reset_index(drop=True)
    issue = tail.tail(HORIZON_HOURS)
    issue_idx = issue.index.to_numpy()
    preds: dict[str, np.ndarray] = {}
    used: dict[str, str] = {}
    for target, info in models.items():
        model = info["model"]
        try:
            if isinstance(model, LSTMPredictor):
                values = model.predict(tail)[issue_idx]
            else:
                values = model.predict(issue)
            if np.isnan(values).all():
                raise ValueError("model returned no values")
        except Exception as exc:  # noqa: BLE001 - fall back to persistence for this target
            log.warning("forecast %s with %s failed (%s); using naive", target, info["family"], exc)
            values = NaivePredictor(target).predict(issue)
            used[target] = "naive (fallback)"
        else:
            used.setdefault(target, f"{info['family']} v{info['version']}" if info["version"] >= 0 else "naive (no model)")
        # any hole (e.g. a missing input) is filled with persistence
        naive = NaivePredictor(target).predict(issue)
        values = np.where(np.isfinite(values), values, naive)
        preds[target] = values

    feature_time = pd.to_datetime(issue["timestamp"], utc=True).to_numpy()
    fc = pd.DataFrame({
        "feature_time": pd.to_datetime(feature_time, utc=True),
        "target_time": pd.to_datetime(feature_time, utc=True) + pd.Timedelta(hours=HORIZON_HOURS),
        "aqi": preds["aqi"],
        "temperature_c": preds["temperature_c"],
        "precipitation_mm": preds["precipitation_mm"],
        "rain_probability": preds["rain"] * 100.0,
        "humidity_pct": preds["humidity_pct"],
        "uv_index": preds["uv_index"],
        "wind_speed_ms": preds["wind_speed_ms"],
        "wind_dir_deg": wind_direction_from_uv(preds["wind_u"], preds["wind_v"]),
    })
    # light physical consistency: no measurable rain when the rain model is very confident it stays dry
    fc.loc[fc["rain_probability"] < 5, "precipitation_mm"] = 0.0
    fc["precipitation_mm"] = fc["precipitation_mm"].round(2)
    return fc.reset_index(drop=True), used


def ledger_rows(fc: pd.DataFrame, run_id: str, created_at: pd.Timestamp, used: dict, models: dict) -> pd.DataFrame:
    metric_model = {
        "aqi": "aqi", "temperature_c": "temperature_c", "precipitation_mm": "precipitation_mm",
        "rain_probability": "rain", "humidity_pct": "humidity_pct", "uv_index": "uv_index",
        "wind_speed_ms": "wind_speed_ms", "wind_dir_deg": "wind_u",
    }
    rows = []
    for _, r in fc.iterrows():
        horizon = int(round((r["target_time"] - created_at).total_seconds() / 3600))
        for metric, target in metric_model.items():
            info = models.get(target, {})
            fam = used.get(target, "")
            rows.append({
                "forecast_id": f"{run_id}|{metric}|{r['target_time']:%Y%m%dT%H}",
                "run_id": run_id,
                "created_at": created_at,
                "feature_time": r["feature_time"],
                "target_time": r["target_time"],
                "horizon_h": horizon,
                "metric": metric,
                "value": float(r[metric]),
                "unit": LEDGER_UNITS[metric],
                "model_family": fam.split(" ")[0] if fam else info.get("family", ""),
                "model_version": info.get("version", -1),
                "is_fallback": int("naive" in fam and info.get("family") != "naive") or int(bool(info.get("fallback"))),
            })
    return pd.DataFrame(rows)


def forecast_node(state: AgentState, ctx: RunContext) -> dict:
    decisions: list[dict] = []
    frame = recent_features(ctx, state)
    if frame is None or len(frame) < HORIZON_HOURS:
        decisions.append(decision(ctx, AGENT, "skip forecast", f"only {0 if frame is None else len(frame)} feature rows available"))
        return {"forecast": None, "forecast_meta": {"ok": False}, "decisions": decisions,
                "errors": ["forecast_agent: not enough feature rows"]}

    latest = pd.to_datetime(frame["timestamp"], utc=True).max()
    age_h = (ctx.run_time - latest).total_seconds() / 3600
    if age_h > STALE_AFTER_HOURS:
        decisions.append(decision(ctx, AGENT, "forecast from stale features",
                                  f"newest feature row is {age_h:.1f} h old (> {STALE_AFTER_HOURS} h); ingestion may be failing",
                                  {"latest_feature_time": latest}))

    models, model_decisions = load_models(ctx)
    decisions.extend(model_decisions)
    fc, used = build_forecast(frame, models)
    champions = {t: {k: v for k, v in info.items() if k != "model"} for t, info in models.items()}

    rows = ledger_rows(fc, ctx.run_id, ctx.run_time, used, models)
    ctx.store.insert("forecast_ledger", rows)
    decisions.append(decision(
        ctx, AGENT, f"forecast {len(fc)} hours × 8 metrics saved to the Forecast Ledger",
        f"target window {fc['target_time'].min():%Y-%m-%d %H:%M} → {fc['target_time'].max():%Y-%m-%d %H:%M} UTC",
        {"models": used, "feature_age_h": round(age_h, 2)},
    ))
    meta = {"ok": True, "models": used, "feature_time": latest, "feature_age_h": age_h, "rows": len(rows)}
    return {"forecast": fc, "forecast_meta": meta, "champions": champions, "features": frame, "decisions": decisions}
