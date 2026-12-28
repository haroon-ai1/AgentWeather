"""Drift Agent.

* **Data drift** — live features (last ``DRIFT_LIVE_WINDOW_HOURS``) versus the
  training features, measured with the Population Stability Index (PSI). The
  reference is *seasonal*: training rows within ±``DRIFT_SEASONAL_WINDOW_DAYS``
  of the same day of year, so a normal winter is not flagged as drift against
  a whole year of data. Hourly weather is strongly autocorrelated, so one week
  never covers the whole reference distribution and the textbook PSI cut-off
  (0.25) would fire every time. The threshold is therefore *calibrated*: it is
  the largest PSI that any historical week of the same seasonal window reached
  against the reference (never below ``DATA_DRIFT_PSI_THRESHOLD``) — the live
  week drifts only when it is more unusual than every normal week on record. A metric also drifts when
  more than 10 % of live hours fall outside the range ever seen in training.
* **Model drift** — recent forecast error of the *current* champion (Forecast
  Ledger joined with what was actually observed) versus its validation error;
  the score is the ratio recent RMSE / validation RMSE.

Every check is written to the drift log. When a score crosses its threshold
the agent alerts the team (log, GitHub job summary, optional webhook) and
requests an extra training run, unless one was requested within the cooldown.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import requests

from ..metrics import LEDGER_ACTUAL_COLUMN, LEDGER_TO_TARGET
from ..models.evaluate import angular_diff
from ..utils import new_id, write_github_summary
from .state import AgentState, RunContext, decision

log = logging.getLogger(__name__)

AGENT = "drift_agent"
DATA_DRIFT_VARS = ["aqi", "temperature_c", "precipitation_mm", "humidity_pct", "uv_index", "wind_speed_ms", "pm2_5"]
MIN_REFERENCE_ROWS = 200
MIN_LIVE_ROWS = 48
MIN_CALIBRATION_WINDOWS = 8
OUT_OF_RANGE_SHARE = 0.10
EPS = 1e-4


def psi(reference: np.ndarray, live: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index with quantile bins of the reference.

    0–0.1 stable, 0.1–0.25 moderate shift, > 0.25 significant shift.
    Zero-inflated variables (rain) collapse to fewer, unique bin edges.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(live, dtype=float)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return np.nan
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:  # constant reference: compare "equal to it" vs "different"
        same_ref = np.mean(np.isclose(ref, edges[0]))
        same_cur = np.mean(np.isclose(cur, edges[0]))
        p, q = np.array([same_ref, 1 - same_ref]), np.array([same_cur, 1 - same_cur])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        p = np.histogram(ref, edges)[0] / len(ref)
        q = np.histogram(cur, edges)[0] / len(cur)
    p, q = np.clip(p, EPS, None), np.clip(q, EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))


def _doy_distance(a: np.ndarray, b: float) -> np.ndarray:
    d = np.abs(a - b) % 365.25
    return np.minimum(d, 365.25 - d)


def drift_due(state: AgentState, ctx: RunContext) -> tuple[bool, str]:
    if state.get("force_drift"):
        return True, "forced by caller"
    last = (state.get("previous") or {}).get("last_drift_check")
    if not last:
        return True, "first drift check"
    hours = (ctx.run_time - pd.Timestamp(last)).total_seconds() / 3600
    if hours >= ctx.settings.drift_check_every_hours:
        return True, f"{hours:.1f} h since last check"
    return False, f"last check {hours:.1f} h ago (every {ctx.settings.drift_check_every_hours} h)"


def calibrated_threshold(ref: pd.DataFrame, var: str, window_h: int, floor: float) -> tuple[float, int]:
    """Largest PSI(reference, historical window) over same-length windows of the reference.

    Returns (threshold, number of windows used). Falls back to ``floor`` when too few windows exist.
    """
    values = ref[var].to_numpy(dtype=float)
    times = pd.to_datetime(ref["timestamp"], utc=True).reset_index(drop=True)
    if len(values) < window_h:
        return floor, 0
    hours = ((times - times.iloc[0]) // pd.Timedelta(hours=1)).to_numpy()
    scores = []
    start = 0
    while start + window_h <= len(values):
        # only contiguous windows (the seasonal reference is made of separate yearly blocks)
        if hours[start + window_h - 1] - hours[start] == window_h - 1:
            scores.append(psi(values, values[start:start + window_h]))
            start += 24
        else:
            start += 1
    scores = [x for x in scores if np.isfinite(x)]
    if len(scores) < MIN_CALIBRATION_WINDOWS:
        return floor, len(scores)
    return max(floor, float(np.max(scores))), len(scores)


def data_drift(ctx: RunContext) -> list[dict]:
    s = ctx.settings
    live_start = ctx.run_time - pd.Timedelta(hours=s.drift_live_window_hours)
    history = ctx.store.read("weather_features", end=ctx.run_time)
    if history.empty:
        return []
    history["timestamp"] = pd.to_datetime(history["timestamp"], utc=True)
    live = history[history["timestamp"] > live_start]
    # reference = data the models were trained on (everything before the live window and its targets)
    ref_all = history[history["timestamp"] <= live_start - pd.Timedelta(hours=24)]
    if len(live) < MIN_LIVE_ROWS or len(ref_all) < MIN_REFERENCE_ROWS:
        return [{"metric": "all", "drift_type": "data", "score": np.nan, "threshold": s.data_drift_psi_threshold,
                 "drifted": 0, "n_live": len(live), "n_reference": len(ref_all),
                 "details": "not enough live or reference rows yet"}]
    centre = float(live["day_of_year"].median())
    ref = ref_all[_doy_distance(ref_all["day_of_year"].to_numpy(dtype=float), centre) <= s.drift_seasonal_window_days]
    reference_kind = "seasonal"
    if len(ref) < MIN_REFERENCE_ROWS:  # less than a year of history: fall back to all training rows
        ref, reference_kind = ref_all, "all history (seasonal window too small)"
    ref = ref.sort_values("timestamp")
    out = []
    for var in DATA_DRIFT_VARS:
        live_vals = live[var].to_numpy(dtype=float)
        ref_vals = ref_all[var].to_numpy(dtype=float)
        score = psi(ref[var].to_numpy(dtype=float), live_vals)
        threshold, n_windows = calibrated_threshold(ref, var, len(live), s.data_drift_psi_threshold)
        lo, hi = np.nanmin(ref_vals), np.nanmax(ref_vals)
        span = max(hi - lo, 1e-9)
        outside = np.mean((live_vals < lo - 0.02 * span) | (live_vals > hi + 0.02 * span)) if len(live_vals) else 0.0
        drifted = (np.isfinite(score) and score > threshold) or outside > OUT_OF_RANGE_SHARE
        out.append({
            "metric": var, "drift_type": "data", "score": score, "threshold": threshold,
            "drifted": int(drifted),
            "n_live": len(live), "n_reference": len(ref),
            "details": f"PSI of live {len(live)}h vs {reference_kind} reference; threshold = max PSI of {n_windows} historical "
                       f"same-season windows (floor {s.data_drift_psi_threshold}); {outside * 100:.0f}% of live hours outside "
                       f"the training range; live mean {np.nanmean(live_vals):.2f} vs reference mean {np.nanmean(ref[var]):.2f}",
        })
    return out


def model_drift(ctx: RunContext, champions: dict) -> list[dict]:
    s = ctx.settings
    start = ctx.run_time - pd.Timedelta(hours=s.model_drift_window_hours)
    ledger = ctx.store.read("forecast_ledger", start=start - pd.Timedelta(hours=48), end=ctx.run_time)
    if ledger.empty:
        return [{"metric": "all", "drift_type": "model", "score": np.nan, "threshold": s.model_drift_ratio_threshold,
                 "drifted": 0, "n_live": 0, "n_reference": 0, "details": "Forecast Ledger is empty"}]
    ledger["target_time"] = pd.to_datetime(ledger["target_time"], utc=True)
    ledger = ledger[(ledger["target_time"] > start) & (ledger["target_time"] <= ctx.run_time)]
    # the latest forecast issued for each (metric, target hour)
    ledger = ledger.sort_values("created_at").drop_duplicates(subset=["metric", "target_time"], keep="last")
    actual = ctx.store.read("weather_features", start=start, end=ctx.run_time)
    actual["timestamp"] = pd.to_datetime(actual["timestamp"], utc=True)
    actual = actual.set_index("timestamp")
    out = []
    for metric, target in LEDGER_TO_TARGET.items():
        rows = ledger[ledger["metric"] == metric]
        # judge only the model that is in service now: forecasts of a replaced champion must not
        # keep triggering retraining after the new one has been deployed
        champ = champions.get(target or "wind_u") or {}
        if "version" in champ and "model_version" in rows.columns:
            rows = rows[rows["model_version"] == int(champ["version"])]
        col = LEDGER_ACTUAL_COLUMN[metric]
        if rows.empty or col not in actual.columns:
            continue
        obs = actual[col].reindex(rows["target_time"]).to_numpy(dtype=float)
        pred = rows["value"].to_numpy(dtype=float)
        if metric == "rain_probability":
            pred = pred / 100.0
        ok = np.isfinite(obs) & np.isfinite(pred)
        n = int(ok.sum())
        if metric == "wind_dir_deg":
            err = angular_diff(obs[ok], pred[ok]) if n else np.array([])
            recent = float(np.mean(err)) if n else np.nan
            out.append({"metric": metric, "drift_type": "model", "score": np.nan, "threshold": np.nan, "drifted": 0,
                        "n_live": n, "n_reference": 0,
                        "details": f"recent angular MAE {recent:.1f}° (monitored, no threshold)"})
            continue
        recent_rmse = float(np.sqrt(np.mean((pred[ok] - obs[ok]) ** 2))) if n else np.nan
        val_rmse = float((champions.get(target) or {}).get("val_rmse", np.nan) or np.nan)
        if n < s.model_drift_min_pairs or not np.isfinite(val_rmse) or val_rmse <= 0:
            out.append({"metric": metric, "drift_type": "model", "score": np.nan, "threshold": s.model_drift_ratio_threshold,
                        "drifted": 0, "n_live": n, "n_reference": 0,
                        "details": f"insufficient data: {n} matched hours (need {s.model_drift_min_pairs}), validation RMSE {val_rmse:.4g}"})
            continue
        ratio = recent_rmse / val_rmse
        out.append({
            "metric": metric, "drift_type": "model", "score": ratio, "threshold": s.model_drift_ratio_threshold,
            "drifted": int(ratio > s.model_drift_ratio_threshold), "n_live": n, "n_reference": 0,
            "details": f"recent RMSE {recent_rmse:.4g} over {n} h vs validation RMSE {val_rmse:.4g} "
                       f"({(champions.get(target) or {}).get('family', '?')})",
        })
    return out


def notify_team(ctx: RunContext, drifted: list[dict], action: str) -> str:
    lines = [f"- **{d['drift_type']}** drift on `{d['metric']}`: score {d['score']:.3f}, limit {d['threshold']:.3f} "
             + ("(over the limit)" if d["score"] > d["threshold"] else "(live values outside the training range)") for d in drifted]
    summary = f"### ⚠️ AgentWeather drift detected ({ctx.run_time:%Y-%m-%d %H:%M} UTC)\n" + "\n".join(lines) + f"\n\nAction: **{action}**"
    write_github_summary(summary)
    for d in drifted:
        log.warning("DRIFT %s/%s score=%.3f threshold=%s", d["drift_type"], d["metric"], d["score"], d["threshold"])
    url = ctx.settings.drift_webhook_url
    if not url:
        return "logged + GitHub job summary"
    try:
        # Slack and Discord both accept a JSON body with a text/content field
        requests.post(url, json={"text": summary, "content": summary[:1900]}, timeout=10)
        return "logged + GitHub job summary + webhook"
    except requests.RequestException as exc:
        log.warning("drift webhook failed: %s", exc)
        return "logged + GitHub job summary (webhook failed)"


def drift_node(state: AgentState, ctx: RunContext) -> dict:
    decisions: list[dict] = []
    due, why = drift_due(state, ctx)
    if not due:
        decisions.append(decision(ctx, AGENT, "skip drift check", why))
        return {"drift": [], "retrain_requested": False, "decisions": decisions}

    results = data_drift(ctx) + model_drift(ctx, state.get("champions") or {})
    drifted = [r for r in results if r["drifted"]]
    retrain = False
    if drifted:
        prev = state.get("previous") or {}
        last_req = prev.get("last_retrain_request")
        hours_since = (ctx.run_time - pd.Timestamp(last_req)).total_seconds() / 3600 if last_req else np.inf
        if hours_since >= ctx.settings.retrain_cooldown_hours:
            retrain, action = True, "extra training run requested"
        else:
            action = f"retraining suppressed (cooldown: last request {hours_since:.1f} h ago)"
        channel = notify_team(ctx, drifted, action)
        decisions.append(decision(ctx, AGENT, action,
                                  f"{len(drifted)} check(s) found drift: "
                                  + ", ".join(f"{d['drift_type']}:{d['metric']}={d['score']:.2f}" for d in drifted),
                                  {"team_notified_via": channel}))
    else:
        action = "none"
        decisions.append(decision(ctx, AGENT, "no drift", f"{len(results)} checks within thresholds ({why})"))

    rows = []
    for r in results:
        rows.append({
            "drift_id": new_id("drift"), "run_id": ctx.run_id, "timestamp": ctx.run_time,
            **r, "action_taken": action if r["drifted"] else "none",
        })
    if rows:
        ctx.store.insert("drift_log", pd.DataFrame(rows))
    return {"drift": results, "retrain_requested": retrain, "decisions": decisions}
