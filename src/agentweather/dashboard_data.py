"""Turns the Feature Store tables into the JSON the dashboard interface draws.

``build_payload`` only reads and reshapes: every number on the dashboard comes
from a stored table, and a section whose table is empty is sent as ``None`` or
an empty list so the interface can say so instead of inventing a value.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable

import numpy as np
import pandas as pd

from .agents.rules import AUDIENCE_LABEL, LEVEL_ORDER
from .aqi import aqi_category
from .config import Settings
from .metrics import compass
from .pipelines import eda

Reader = Callable[..., pd.DataFrame]

# key, observed column / ledger metric, label, unit, factor (stored unit -> shown unit), decimals
METRICS = [
    ("aqi", "aqi", "Air quality", "AQI", 1.0, 0),
    ("temperature", "temperature_c", "Temperature", "°C", 1.0, 1),
    ("rain", "precipitation_mm", "Rain", "mm", 1.0, 2),
    ("humidity", "humidity_pct", "Humidity", "%", 1.0, 0),
    ("uv", "uv_index", "UV index", "", 1.0, 1),
    ("wind", "wind_speed_ms", "Wind", "km/h", 3.6, 1),
]
TARGET_LABEL = {
    "aqi": "Air quality (AQI)", "temperature_c": "Temperature (°C)", "precipitation_mm": "Rain (mm)",
    "rain": "Rain probability (0 to 1)", "humidity_pct": "Humidity (%)", "uv_index": "UV index",
    "wind_speed_ms": "Wind speed (m/s)", "wind_dir": "Wind direction (degrees)", "wind_u": "Wind, east-west (m/s)", "wind_v": "Wind, north-south (m/s)",
}
FAMILY_LABEL = {"naive": "24 h ago", "prophet": "Prophet", "ridge": "Ridge", "random_forest": "Random Forest", "lstm": "LSTM"}
AGENTS = [("forecast_agent", "Forecast Agent"), ("alert_agent", "Alert Agent"),
          ("weather_report_agent", "Weather Report Agent"), ("drift_agent", "Drift Agent")]
CALLER = dict(AGENTS) | {"assistant": "Ask AgentWeather"}
LEDGER_LABEL = {m[1]: m[2] for m in METRICS} | {"rain_probability": "Rain probability", "pm2_5": "PM2.5", "wind_dir_deg": "Wind direction"}


def _num(value, digits: int = 2) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return round(v, digits) if math.isfinite(v) else None


def _nums(values, digits: int = 2) -> list:
    return [_num(v, digits) for v in values]


def build_payload(read: Reader, settings: Settings, now: pd.Timestamp | None = None) -> dict:
    """``read(key, days=None)`` returns a table (empty frame when missing)."""
    tz = settings.local_timezone
    now = now if now is not None else pd.Timestamp.now(tz="UTC")

    def loc(ts) -> pd.Timestamp | None:
        return None if ts is None or pd.isna(ts) else pd.Timestamp(ts).tz_convert(tz)

    def when(ts) -> str:
        t = loc(ts)
        return "" if t is None else f"{t.day} {t:%b, %H:%M}"

    features = read("weather_features")
    base = {"city": settings.city_name, "backend": settings.store_backend,
            "demo": settings.store_backend == "local" and settings.local_data_dir.name == "demo"}
    if features.empty:
        return base | {"empty": True}
    features = features.sort_values("timestamp").reset_index(drop=True)
    last = features["timestamp"].iloc[-1]
    row = features.iloc[-1]
    payload = base | {
        "empty": False,
        "updated": when(last),
        "ageHours": _num((now - last).total_seconds() / 3600, 1),
        "now": {"time": loc(last).strftime("%H:%M"), "aqi": _num(row["aqi"], 0), "temp": _num(row["temperature_c"], 1)},
    }
    payload["hours"], payload["models_used"] = _hours(read("forecast_ledger", 3), loc)
    runs = read("ledger_runs", 7)
    # position of the current hour in the forecast: later than 0 when the newest run is old
    payload["cur"] = min(len(payload["hours"]), max(0, int((now - last).total_seconds() // 3600) - 1))
    payload["past"] = _past(features, payload["hours"], loc)
    payload["alerts"], payload["alertHistory"] = _alerts(read("alerts", 7), runs, when, loc, now)
    payload["reports"] = _reports(read("weather_reports", 14), when)
    payload["agents"] = _agents(read("agent_decisions", 2), runs, read("agent_calls", 7), read("failed_calls", 14), when)
    payload["drift"] = _drift(read("drift_log", 30), when)
    payload["accuracy"] = _accuracy(read("forecast_ledger", 10), features, when)
    payload["models"] = _models(read("model_evaluations", 120), read("shap_importance", 120), when)
    payload["eda"] = _eda(features, tz)
    return payload


def _past(features: pd.DataFrame, hours: list[dict], loc, n: int = 12) -> list[dict]:
    """The last measured hours in the same shape as the forecast (rain chance does not exist for the past)."""
    tail = features.tail(n)
    # only when the forecast continues right after the newest measurement, otherwise the line would hide a gap
    if tail.empty or not hours or f"{loc(tail['timestamp'].iloc[-1] + pd.Timedelta(hours=1)):%a %H:%M}" != hours[0]["short"]:
        return []
    out = []
    for _, r in tail.iterrows():
        t = loc(r["timestamp"])
        out.append({
            "past": True, "day": f"{t:%A} {t.day} {t:%B}", "h": t.hour, "short": f"{t:%a} {t:%H:%M}",
            "aqi": _num(r["aqi"], 0), "cat": aqi_category(r["aqi"]), "t": _num(r["temperature_c"], 1),
            "mm": _num(r["precipitation_mm"]), "rp": None, "hu": _num(r["humidity_pct"], 0), "uv": _num(r["uv_index"], 1),
            "ws": _num(r["wind_speed_ms"] * 3.6, 1), "wd": _num(r["wind_dir_deg"], 0), "from": compass(r["wind_dir_deg"]),
        })
    return out


def _hours(ledger: pd.DataFrame, loc) -> tuple[list[dict], dict]:
    if ledger.empty:
        return [], {}
    run = ledger.sort_values("created_at")["run_id"].iloc[-1]
    cur = ledger[ledger["run_id"] == run]
    wide = cur.pivot_table(index="target_time", columns="metric", values="value", aggfunc="last").sort_index()
    out = []
    for ts, r in wide.iterrows():
        t = loc(ts)
        wd = r.get("wind_dir_deg")
        out.append({
            "day": f"{t:%A} {t.day} {t:%B}", "h": t.hour, "short": f"{t:%a} {t:%H:%M}",
            "aqi": _num(r.get("aqi"), 0), "cat": aqi_category(r.get("aqi", np.nan)), "t": _num(r.get("temperature_c"), 1),
            "mm": _num(r.get("precipitation_mm")), "rp": _num(r.get("rain_probability"), 0),
            "hu": _num(r.get("humidity_pct"), 0), "uv": _num(r.get("uv_index"), 1),
            "ws": _num(r.get("wind_speed_ms", np.nan) * 3.6, 1), "wd": _num(wd, 0), "from": compass(wd),
        })
    used = {LEDGER_LABEL.get(k, k): FAMILY_LABEL.get(v, v) for k, v in cur.groupby("metric")["model_family"].last().items()}
    return out, used


def _alerts(alerts: pd.DataFrame, runs: pd.DataFrame, when, loc, now: pd.Timestamp) -> tuple[list[dict], list[dict]]:
    if alerts.empty:
        return [], []

    def item(a) -> dict:
        end = loc(a["window_end"])
        return {
            "level": a["level"], "title": a["title"], "audience": AUDIENCE_LABEL.get(a["audience"], a["audience"]).split(" (")[0],
            "message": a["message"], "raised": when(a["created_at"]), "until": "" if end is None else f"{end:%a %H:%M}",
            "isNew": bool(a["is_new"] == 1), "source": "LLM" if a["text_source"] == "llm" else "Template",
            "value": _num(a["value"], 1), "threshold": _num(a["threshold"], 1),
        }

    active = []
    if not runs.empty:
        run = runs.sort_values("run_time")["run_id"].iloc[-1]
        cur = alerts[(alerts["run_id"] == run) & (alerts["window_end"] >= now.floor("h"))]  # leave out hazards that are over
        cur = cur.sort_values("level", key=lambda s: -s.map(LEVEL_ORDER).fillna(0), kind="stable")
        active = [item(a) for _, a in cur.iterrows()]
    hist = alerts[alerts["is_new"] == 1].sort_values("created_at", ascending=False).head(40)
    return active, [item(a) for _, a in hist.iterrows()]


def _reports(reports: pd.DataFrame, when) -> list[dict]:
    if reports.empty:
        return []
    out = []
    for _, r in reports.sort_values("created_at", ascending=False).head(12).iterrows():
        out.append({
            "headline": r["headline"], "body": [p.strip() for p in str(r["body"]).split("\n") if p.strip()],
            "time": when(r["created_at"]), "trigger": str(r["trigger"]),
            "llm": bool(r["text_source"] == "llm"), "model": r["model"],
            "headlineUr": r.get("headline_ur") or "", "llmUr": bool(r.get("source_ur") == "llm"),
            "bodyUr": [p.strip() for p in str(r.get("body_ur") or "").split("\n") if p.strip()],
        })
    return out


def _agents(decisions: pd.DataFrame, runs: pd.DataFrame, calls: pd.DataFrame, failed: pd.DataFrame, when) -> dict | None:
    if runs.empty:
        return None
    runs = runs.sort_values("run_time")
    last = runs.iloc[-1]
    cards = []
    mine = decisions[decisions["run_id"] == last["run_id"]].sort_values("timestamp") if not decisions.empty else decisions
    for key, label in AGENTS:
        d = mine[mine["agent"] == key] if len(mine) else mine
        cards.append({"name": label, "steps": [{"what": r["decision"], "why": r["reason"]} for _, r in d.iterrows()][:4]})
    stats = {"runs": int(len(runs)), "okRuns": int((runs["status"] == "ok").sum()), "calls": int(len(calls)),
             "success": None, "latency": None}
    if len(calls):
        stats["success"] = _num((calls["status"] == "success").mean() * 100, 0)
        stats["latency"] = _num(calls["latency_ms"].median() / 1000, 1)
    fails = [] if failed.empty else [
        {"agent": CALLER.get(r["agent"], r["agent"]), "time": when(r["timestamp"]), "status": r["status"],
         "model": r["model"], "attempt": int(r["attempt"]), "error": str(r["error"])[:160]}
        for _, r in failed.sort_values("timestamp", ascending=False).head(30).iterrows()]
    recent = [
        {"time": when(r["run_time"]), "status": r["status"], "alerts": int(r["n_alerts"]), "new": int(r["n_new_alerts"]),
         "report": bool(r["report_generated"] == 1), "drift": bool(r["drift_checked"] == 1),
         "retrain": bool(r["retrain_requested"] == 1), "sec": _num(r["duration_s"], 1)}
        for _, r in runs.iloc[::-1].head(12).iterrows()]
    return {"lastRun": when(last["run_time"]), "status": last["status"], "cards": cards, "stats": stats,
            "failed": fails, "failedTotal": int(len(failed)), "recent": recent}


def _drift(drift: pd.DataFrame, when) -> dict | None:
    if drift.empty:
        return None
    d = drift[np.isfinite(drift["score"]) & np.isfinite(drift["threshold"]) & (drift["threshold"] > 0)].copy()
    d["ratio"] = d["score"] / d["threshold"]
    out: dict = {"checks": int(drift["timestamp"].nunique())}
    for kind in ("data", "model"):
        g = d[d["drift_type"] == kind].sort_values("ratio").groupby("timestamp").last().sort_index()  # worst metric per check
        out[kind] = {"ratio": _nums(g["ratio"], 3), "metric": [LEDGER_LABEL.get(m, m) for m in g["metric"]],
                     "time": [when(t) for t in g.index]}
    ev = drift[drift["drifted"] == 1].sort_values("timestamp", ascending=False)
    out["events"] = [
        {"metric": LEDGER_LABEL.get(r["metric"], r["metric"]), "time": when(r["timestamp"]), "type": r["drift_type"],
         "score": _num(r["score"], 3), "threshold": _num(r["threshold"], 3),
         "why": "Over its limit" if r["score"] > r["threshold"] else "Values outside the training range", "action": str(r["action_taken"])}
        for _, r in ev.head(30).iterrows()]
    out["eventsTotal"] = int(len(ev))
    return out


def _accuracy(ledger: pd.DataFrame, features: pd.DataFrame, when) -> dict:
    """Forecasts issued about 24 h ahead against what was then observed (last 72 hours)."""
    if ledger.empty:
        return {}
    # The first forecast for an hour is the one made about 24 h earlier; later runs repeat the hour with a shorter lead.
    led = ledger.sort_values("created_at").drop_duplicates(["metric", "target_time"], keep="first")
    obs = features.drop_duplicates("timestamp").set_index("timestamp")
    out = {}
    for key, col, label, unit, factor, digits in METRICS:
        sub = led[(led["metric"] == col) & (led["target_time"] <= obs.index.max())].sort_values("target_time").tail(72)
        actual = obs[col].reindex(pd.DatetimeIndex(sub["target_time"])).to_numpy(float) * factor
        fc = sub["value"].to_numpy(float) * factor
        ok = np.isfinite(actual) & np.isfinite(fc)
        if ok.sum() < 3:
            continue
        err = fc[ok] - actual[ok]
        out[key] = {"obs": _nums(actual[ok], 2), "fc": _nums(fc[ok], 2), "rmse": _num(np.sqrt(np.mean(err**2)), 2),
                    "n": int(ok.sum()), "from": when(sub["target_time"].iloc[0]), "to": when(sub["target_time"].iloc[-1])}
    return out


def _models(evals: pd.DataFrame, shap: pd.DataFrame, when) -> dict | None:
    if evals.empty:
        return None
    evals = evals.sort_values("trained_at")
    cur = evals[evals["train_run_id"] == evals["train_run_id"].iloc[-1]]
    fams = [f for f in FAMILY_LABEL if f in set(cur["model_family"])]
    scores: dict = {}
    for m, digits in (("rmse", 3), ("mae", 3), ("r2", 3)):
        piv = cur.pivot_table(index="target", columns="model_family", values=m, aggfunc="first")
        scores[m] = [{"target": TARGET_LABEL[t], "v": [_num(piv.at[t, f], digits) if f in piv.columns else None for f in fams]}
                     for t in TARGET_LABEL if t in piv.index]
    best = cur[cur["is_run_best"] == 1].set_index("target")
    champs = []
    for t, label in TARGET_LABEL.items():
        if t not in best.index:
            continue
        b = best.loc[t]
        skill = _num(b["skill_vs_naive"], 3)
        champs.append({"target": label, "model": FAMILY_LABEL.get(b["champion_family"], b["champion_family"]),
                       "version": int(b["champion_version"]), "skill": None if skill is None else round(skill * 100),
                       "promoted": bool(b["promoted"] == 1), "beats": bool(skill is not None and skill > 0)})
    out = {"families": [FAMILY_LABEL[f] for f in fams], "scores": scores, "champions": champs, "trained": when(cur["trained_at"].iloc[0]),
           "valFrom": when(cur["val_start"].min()), "valTo": when(cur["val_end"].max()), "shap": []}
    if not shap.empty:
        s = shap.sort_values("trained_at")
        s = s[s["train_run_id"] == s["train_run_id"].iloc[-1]]
        for t, label in TARGET_LABEL.items():
            g = s[s["target"] == t]
            if g.empty:
                continue
            champ = best.loc[t, "champion_family"] if t in best.index else None
            fam = champ if champ in set(g["model_family"]) else g["model_family"].iloc[0]
            g = g[g["model_family"] == fam]
            gl = g[g["kind"] == "global"].sort_values("mean_abs_shap", ascending=False).head(8)
            lo = g[g["kind"] == "local"]
            lo = lo.reindex(lo["shap_value"].abs().sort_values(ascending=False).index).head(8)
            out["shap"].append({
                "target": label, "model": FAMILY_LABEL.get(fam, fam), "isChampion": bool(fam == champ),
                "global": [[r["feature"], _num(r["mean_abs_shap"], 4)] for _, r in gl.iterrows()],
                "local": [[r["feature"], _num(r["shap_value"], 4)] for _, r in lo.iterrows()]})
    return out


def _eda(frame: pd.DataFrame, tz: str) -> dict:
    out: dict = {"rows": int(len(frame)), "metrics": {}}
    t = frame["timestamp"].dt.tz_convert(tz)
    out["from"], out["to"] = f"{t.iloc[0].day} {t.iloc[0]:%b %Y}", f"{t.iloc[-1].day} {t.iloc[-1]:%b %Y}"
    for key, col, label, unit, factor, digits in METRICS:
        s = pd.to_numeric(frame[col], errors="coerce") * factor
        if s.notna().sum() < 24:
            continue
        month, hour = s.groupby(t.dt.month).mean(), s.groupby(t.dt.hour).mean()
        weekly = s.groupby(t.dt.tz_localize(None).dt.to_period("W")).mean()
        lo, hi = float(s.min()), float(s.quantile(0.995))
        counts, edges = np.histogram(s.dropna().clip(upper=hi), bins=12, range=(lo, hi if hi > lo else lo + 1))
        imp = "aqi_imp" if col == "aqi" else f"{col}_imp"
        out["metrics"][key] = {
            "month": [_num(month.get(m), 3) for m in range(1, 13)], "hour": [_num(hour.get(h), 3) for h in range(24)],
            "week": _nums(weekly, 3), "hist": [int(c) for c in counts], "edges": _nums(edges[:-1], 0 if key in ("aqi", "humidity") else 1),
            "mean": _num(s.mean(), max(1, digits)), "min": _num(s.min(), digits), "max": _num(s.max(), digits),
            "filled": _num((frame[imp] >= 2).mean() * 100, 1) if imp in frame.columns else None,
            "ac24": _num(s.autocorr(24), 2) if s.notna().sum() > 48 else None,
        }
    try:
        out["notes"] = [n.replace("**", "") for n in eda.observations(frame)]
    except Exception:  # noqa: BLE001 - very short histories cannot support every statistic
        out["notes"] = []
    return out


def to_json_safe(payload: dict) -> dict:
    """Fails loudly in tests if a NaN or a numpy type slipped through."""
    return json.loads(json.dumps(payload, allow_nan=False))
