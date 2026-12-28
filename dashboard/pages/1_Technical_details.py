"""Technical details page: every stored table and the full EDA, in plain Streamlit.

Opened from the "Data" section of the main dashboard (dashboard/app.py).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

st.set_page_config(page_title="AgentWeather technical details", page_icon="🌤️", initial_sidebar_state="collapsed", layout="wide")

# Streamlit Cloud secrets → environment (before the package reads its settings)
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, (str, int, float)) and _k.isupper():
            os.environ.setdefault(_k, str(_v))
except Exception:  # noqa: BLE001 - no secrets file locally
    pass

from agentweather.agents.rules import AUDIENCE_LABEL, LEVEL_ORDER  # noqa: E402
from agentweather.aqi import aqi_category  # noqa: E402
from agentweather.config import get_settings  # noqa: E402
from agentweather.metrics import IMP_LABELS, compass  # noqa: E402
from agentweather.pipelines import eda  # noqa: E402
from agentweather.store import get_store  # noqa: E402

SETTINGS = get_settings()
TZ = SETTINGS.local_timezone
TTL = 300

AQI_BANDS = [(0, 50, "#00b050", "Good"), (50, 100, "#f2d600", "Moderate"), (100, 150, "#ff7e00", "Unhealthy (sensitive)"),
             (150, 200, "#e8202a", "Unhealthy"), (200, 300, "#8f3f97", "Very unhealthy"), (300, 500, "#7e0023", "Hazardous")]
UV_BANDS = [(0, 3, "#4caf50", "Low"), (3, 6, "#f2d600", "Moderate"), (6, 8, "#ff7e00", "High"),
            (8, 11, "#e8202a", "Very high"), (11, 16, "#8f3f97", "Extreme")]
LEVEL_STYLE = {"danger": ("#7e0023", "🟥"), "warning": ("#e8202a", "🟧"), "advisory": ("#f2a900", "🟨")}
FAMILY_LABEL = {"naive": "Naive (24 h ago)", "prophet": "Prophet", "ridge": "Ridge / logistic",
                "random_forest": "Random Forest", "lstm": "LSTM"}

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
      .aw-alert {border-left: 6px solid var(--c); padding: .6rem .9rem; margin: .4rem 0; border-radius: 6px;
                 background: color-mix(in srgb, var(--c) 9%, transparent);}
      .aw-alert b {font-size: 1rem;}
      .aw-muted {opacity: .7; font-size: .85rem;}
      .aw-report h3 {margin-bottom: .3rem;}
      .aw-report p {font-size: 1.02rem; line-height: 1.55;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- data
@st.cache_resource(show_spinner=False)
def store():
    return get_store(SETTINGS)


@st.cache_data(ttl=TTL, show_spinner=False)
def load(key: str, days: float | None = None) -> pd.DataFrame:
    start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days) if days else None
    try:
        return store().read(key, start=start)
    except Exception as exc:  # noqa: BLE001 - show the problem instead of crashing the page
        st.session_state.setdefault("load_errors", {})[key] = str(exc)
        return pd.DataFrame()


def local(ts) -> pd.Series:
    return pd.to_datetime(ts, utc=True).dt.tz_convert(TZ)


def fmt_local(ts) -> str:
    if ts is None or pd.isna(ts):
        return "—"
    return pd.Timestamp(ts).tz_convert(TZ).strftime("%a %d %b %H:%M")


def latest_forecast(ledger: pd.DataFrame) -> pd.DataFrame:
    if ledger.empty:
        return pd.DataFrame()
    last_run = ledger.sort_values("created_at")["run_id"].iloc[-1]
    cur = ledger[ledger["run_id"] == last_run]
    wide = cur.pivot_table(index="target_time", columns="metric", values="value", aggfunc="last").reset_index()
    models = cur.groupby("metric")["model_family"].last().to_dict()
    wide["created_at"] = cur["created_at"].max()
    wide.attrs["models"] = models
    return wide.sort_values("target_time")


def note_metric(col, label: str, value: str, note: str) -> None:
    """Metric with a text note under the value (no up/down arrow: the note is not a change)."""
    try:
        col.metric(label, value, note, delta_color="off", delta_arrow="off", border=True)
    except TypeError:  # Streamlit versions without delta_arrow
        col.metric(label, value, note, delta_color="off", border=True)


def band_shapes(fig, bands, row=None, col=None, opacity=0.10):
    for lo, hi, color, _ in bands:
        fig.add_hrect(y0=lo, y1=hi, fillcolor=color, opacity=opacity, line_width=0, row=row, col=col)


# --------------------------------------------------------------------------- header
features = load("weather_features", 30)
ledger = load("forecast_ledger", 3)
fc = latest_forecast(ledger)

if st.button("← Back to the dashboard"):
    st.switch_page("app.py")
st.title(f"AgentWeather technical details — {SETTINGS.city_name}")
if features.empty:
    st.warning(
        "No data in the feature store yet. Run the backfill (`python -m agentweather backfill`) and the hourly "
        "pipeline, or the offline demo (`python -m agentweather demo`). Store backend: "
        f"**{SETTINGS.store_backend}**."
    )
    if st.session_state.get("load_errors"):
        st.error(st.session_state["load_errors"])
    st.stop()

features = features.sort_values("timestamp")
now_row = features.iloc[-1]
updated = fmt_local(now_row["timestamp"])
st.caption(
    f"24-hour forecasts for six weather and air-quality metrics, produced hourly by a LangGraph agent layer. "
    f"Latest observation: **{updated}** ({TZ}). Forecast issued: **{fmt_local(fc['created_at'].iloc[0]) if len(fc) else '—'}**."
)

c = st.columns(6)
note_metric(c[0], "AQI now", f"{now_row['aqi']:.0f}", aqi_category(now_row["aqi"]))
c[1].metric("Temperature", f"{now_row['temperature_c']:.1f} °C", border=True)
c[2].metric("Precipitation (1 h)", f"{now_row['precipitation_mm']:.1f} mm", border=True)
c[3].metric("Humidity", f"{now_row['humidity_pct']:.0f} %", border=True)
c[4].metric("UV index", f"{now_row['uv_index']:.1f}", border=True)
note_metric(c[5], "Wind", f"{now_row['wind_speed_ms'] * 3.6:.0f} km/h", f"from {compass(now_row['wind_dir_deg'])}")

tabs = st.tabs(["📈 Forecast", "📰 Weather report", "🤖 Agent activity", "🧭 Drift & monitoring", "🧠 Models & SHAP", "🔎 EDA"])

# =========================================================================== forecast
with tabs[0]:
    if fc.empty:
        st.info("No forecast yet — the Forecast Agent runs every hour after ingestion.")
    else:
        fl = fc.copy()
        fl["t"] = local(fl["target_time"])
        hist = features.tail(48).copy()
        hist["t"] = local(hist["timestamp"])
        models = fc.attrs.get("models", {})

        cards = st.columns(6)
        note_metric(cards[0], "AQI (24 h max)", f"{fl['aqi'].max():.0f}", aqi_category(fl["aqi"].max()))
        cards[1].metric("Temp range", f"{fl['temperature_c'].min():.0f}–{fl['temperature_c'].max():.0f} °C", border=True)
        note_metric(cards[2], "Rain (24 h total)", f"{fl['precipitation_mm'].sum():.1f} mm",
                    f"max {fl['rain_probability'].max():.0f}% chance")
        cards[3].metric("Humidity range", f"{fl['humidity_pct'].min():.0f}–{fl['humidity_pct'].max():.0f} %", border=True)
        cards[4].metric("UV max", f"{fl['uv_index'].max():.1f}", border=True)
        cards[5].metric("Wind max", f"{fl['wind_speed_ms'].max() * 3.6:.0f} km/h", border=True)

        fig = make_subplots(rows=3, cols=2, shared_xaxes=False, vertical_spacing=0.11, horizontal_spacing=0.07,
                            subplot_titles=("Air Quality Index (US EPA)", "Temperature (°C)",
                                            "Precipitation (mm) and rain probability (%)", "Humidity (%)",
                                            "UV index", "Wind speed (km/h) and direction"),
                            specs=[[{}, {}], [{"secondary_y": True}, {}], [{}, {}]])
        obs_style = dict(color="#9aa0a6", width=2)
        fc_style = dict(color="#1f77b4", width=3)
        band_shapes(fig, AQI_BANDS, 1, 1)
        fig.add_trace(go.Scatter(x=hist["t"], y=hist["aqi"], name="observed", line=obs_style, legendgroup="obs"), 1, 1)
        fig.add_trace(go.Scatter(x=fl["t"], y=fl["aqi"], name="forecast", line=fc_style, legendgroup="fc"), 1, 1)
        fig.add_trace(go.Scatter(x=hist["t"], y=hist["temperature_c"], line=obs_style, showlegend=False), 1, 2)
        fig.add_trace(go.Scatter(x=fl["t"], y=fl["temperature_c"], line=fc_style, showlegend=False), 1, 2)
        fig.add_trace(go.Bar(x=hist["t"], y=hist["precipitation_mm"], marker_color="#9aa0a6", showlegend=False), 2, 1)
        fig.add_trace(go.Bar(x=fl["t"], y=fl["precipitation_mm"], marker_color="#1f77b4", name="rain (mm)", showlegend=False), 2, 1)
        fig.add_trace(go.Scatter(x=fl["t"], y=fl["rain_probability"], name="rain probability",
                                 line=dict(color="#17becf", dash="dot")), 2, 1, secondary_y=True)
        fig.add_trace(go.Scatter(x=hist["t"], y=hist["humidity_pct"], line=obs_style, showlegend=False), 2, 2)
        fig.add_trace(go.Scatter(x=fl["t"], y=fl["humidity_pct"], line=fc_style, showlegend=False), 2, 2)
        band_shapes(fig, UV_BANDS, 3, 1)
        fig.add_trace(go.Scatter(x=hist["t"], y=hist["uv_index"], line=obs_style, showlegend=False), 3, 1)
        fig.add_trace(go.Scatter(x=fl["t"], y=fl["uv_index"], line=fc_style, showlegend=False), 3, 1)
        fig.add_trace(go.Scatter(x=hist["t"], y=hist["wind_speed_ms"] * 3.6, line=obs_style, showlegend=False), 3, 2)
        fig.add_trace(go.Scatter(
            x=fl["t"], y=fl["wind_speed_ms"] * 3.6, mode="lines+markers", line=fc_style, showlegend=False,
            marker=dict(symbol="arrow", size=11, angle=(fl["wind_dir_deg"] + 180) % 360, color="#1f77b4"),
            text=[compass(d) for d in fl["wind_dir_deg"]], hovertemplate="%{y:.0f} km/h from %{text}<extra></extra>"), 3, 2)
        fig.update_yaxes(range=[0, 100], row=2, col=1, secondary_y=True, title_text="%")
        fig.update_yaxes(rangemode="tozero", row=1, col=1)
        fig.update_yaxes(rangemode="tozero", row=3, col=1)
        fig.update_layout(height=880, margin=dict(l=10, r=10, t=40, b=40),
                          legend=dict(orientation="h", yanchor="top", y=-0.04, x=0.5, xanchor="center"),
                          barmode="overlay", hovermode="x unified")
        st.plotly_chart(fig)
        st.caption("Grey: last 48 h observed · Blue: next 24 h forecast · Arrows point where the wind blows to. "
                   "Models in use: " + ", ".join(f"{k} → {v}" for k, v in sorted(models.items())))

        table = fl[["t", "aqi", "temperature_c", "precipitation_mm", "rain_probability", "humidity_pct", "uv_index",
                    "wind_speed_ms", "wind_dir_deg"]].copy()
        table["wind"] = [f"{s * 3.6:.0f} km/h {compass(d)}" for s, d in zip(table["wind_speed_ms"], table["wind_dir_deg"])]
        table["AQI category"] = table["aqi"].map(aqi_category)
        table = table.drop(columns=["wind_speed_ms", "wind_dir_deg"]).rename(columns={
            "t": "time", "aqi": "AQI", "temperature_c": "temp °C", "precipitation_mm": "rain mm",
            "rain_probability": "rain %", "humidity_pct": "humidity %", "uv_index": "UV"})
        table["time"] = table["time"].dt.strftime("%a %H:%M")
        with st.expander("Hour-by-hour forecast table"):
            st.dataframe(table.round(1), hide_index=True)

# =========================================================================== report
with tabs[1]:
    reports = load("weather_reports", 14)
    if reports.empty:
        st.info("No weather report yet. The Weather Report Agent writes one daily and after every new alert.")
    else:
        reports = reports.sort_values("created_at", ascending=False)
        r = reports.iloc[0]
        source = f"written by {r['model']}" if r["text_source"] == "llm" else "written from the template (LLM fallback)"
        st.markdown(f"<div class='aw-report'><h3>{r['headline']}</h3></div>", unsafe_allow_html=True)
        st.caption(f"{fmt_local(r['created_at'])} · trigger: {r['trigger']} · {source}")
        for para in str(r["body"]).split("\n"):
            if para.strip():
                st.markdown(para)
        with st.expander(f"Earlier reports ({len(reports) - 1})"):
            for _, rr in reports.iloc[1:15].iterrows():
                st.markdown(f"**{rr['headline']}**  \n<span class='aw-muted'>{fmt_local(rr['created_at'])} · "
                            f"{rr['trigger']} · {rr['text_source']}</span>", unsafe_allow_html=True)
                st.write(rr["body"])
                st.divider()

# =========================================================================== agents
with tabs[2]:
    alerts = load("alerts", 7)
    runs = load("ledger_runs", 7)
    decisions = load("agent_decisions", 2)
    calls = load("agent_calls", 7)
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Active alerts")
        if alerts.empty or runs.empty:
            st.success("No active alerts.")
        else:
            last_run = runs.sort_values("run_time")["run_id"].iloc[-1]
            active = alerts[alerts["run_id"] == last_run]
            if active.empty:
                st.success("No active alerts in the latest run.")
            for _, a in active.sort_values("level", key=lambda s: -s.map(LEVEL_ORDER)).iterrows():
                color, icon = LEVEL_STYLE.get(a["level"], ("#888", "⬜"))
                new = " · NEW" if a["is_new"] else ""
                st.markdown(
                    f"<div class='aw-alert' style='--c:{color}'>{icon} <b>{a['title']}</b> "
                    f"<span class='aw-muted'>({a['level']} · {AUDIENCE_LABEL.get(a['audience'], a['audience'])}{new})</span>"
                    f"<br>{a['message']}<br><span class='aw-muted'>{fmt_local(a['window_start'])} → {fmt_local(a['window_end'])}"
                    f" · text: {a['text_source']}</span></div>",
                    unsafe_allow_html=True,
                )
        st.subheader("Latest agent decisions")
        if decisions.empty:
            st.info("No decisions logged yet.")
        else:
            last = decisions[decisions["run_id"] == decisions.sort_values("timestamp")["run_id"].iloc[-1]]
            show = last.sort_values("timestamp")[["agent", "decision", "reason"]]
            st.dataframe(show, hide_index=True)
    with right:
        st.subheader("Graph runs")
        if runs.empty:
            st.info("No runs yet.")
        else:
            rr = runs.sort_values("run_time", ascending=False).head(48).copy()
            rr["time"] = local(rr["run_time"]).dt.strftime("%d %b %H:%M")
            st.dataframe(rr[["time", "status", "n_alerts", "n_new_alerts", "report_generated", "drift_checked",
                             "retrain_requested", "duration_s"]].round(2), hide_index=True, height=300)
        st.subheader("LLM calls (7 days)")
        if calls.empty:
            st.info("No LLM calls (no API key configured, or nothing needed writing).")
        else:
            ok = (calls["status"] == "success").mean() * 100
            m = st.columns(3)
            m[0].metric("Calls", len(calls))
            m[1].metric("Success rate", f"{ok:.0f}%")
            m[2].metric("Median latency", f"{calls['latency_ms'].median() / 1000:.1f} s")
            by = calls.groupby(["model", "status"]).size().rename("calls").reset_index()
            st.dataframe(by, hide_index=True)
    st.subheader("Alert history (7 days)")
    if alerts.empty:
        st.info("No alerts in the last 7 days.")
    else:
        hist_alerts = alerts[alerts["is_new"] == 1].sort_values("created_at", ascending=False).copy()
        hist_alerts["raised"] = local(hist_alerts["created_at"]).dt.strftime("%d %b %H:%M")
        st.dataframe(hist_alerts[["raised", "level", "metric", "audience", "title", "value", "threshold", "text_source"]].round(1),
                     hide_index=True)

# =========================================================================== drift
with tabs[3]:
    drift = load("drift_log", 30)
    failed = load("failed_calls", 14)
    st.subheader("Drift checks")
    if drift.empty:
        st.info("No drift checks yet (the Drift Agent checks every few hours).")
    else:
        d = drift[np.isfinite(drift["score"]) & np.isfinite(drift["threshold"]) & (drift["threshold"] > 0)].copy()
        d["ratio"] = d["score"] / d["threshold"]
        d["t"] = local(d["timestamp"])
        cols = st.columns(2)
        for col, kind, title in ((cols[0], "data", "Data drift (PSI ÷ calibrated threshold)"),
                                 (cols[1], "model", "Model drift (recent RMSE ÷ validation RMSE ÷ threshold)")):
            sub = d[d["drift_type"] == kind]
            fig = go.Figure()
            for metric, g in sub.groupby("metric"):
                fig.add_trace(go.Scatter(x=g["t"], y=g["ratio"], mode="lines+markers", name=metric))
            fig.add_hline(y=1.0, line_dash="dash", line_color="#e8202a", annotation_text="threshold")
            fig.update_layout(title=title, height=330, margin=dict(l=10, r=10, t=40, b=10), legend=dict(font=dict(size=10)))
            col.plotly_chart(fig)
        events = drift[drift["drifted"] == 1].sort_values("timestamp", ascending=False).copy()
        st.markdown(f"**Drift events:** {len(events)} in the last 30 days")
        if len(events):
            events["time"] = local(events["timestamp"]).dt.strftime("%d %b %H:%M")
            st.dataframe(events[["time", "drift_type", "metric", "score", "threshold", "action_taken", "details"]].round(3),
                         hide_index=True)
        with st.expander("All drift checks"):
            st.dataframe(drift.sort_values("timestamp", ascending=False)[
                ["timestamp", "drift_type", "metric", "score", "threshold", "drifted", "n_live", "n_reference", "details"]].round(3),
                hide_index=True)

    st.subheader("Live forecast accuracy (Forecast Ledger vs observed)")
    led = load("forecast_ledger", 10)
    if led.empty:
        st.info("Not enough forecasts yet.")
    else:
        led = led.sort_values("created_at").drop_duplicates(["metric", "target_time"], keep="last")
        obs = features.set_index(pd.to_datetime(features["timestamp"], utc=True))
        pick = st.selectbox("Metric", ["aqi", "temperature_c", "humidity_pct", "uv_index", "wind_speed_ms", "precipitation_mm"])
        sub = led[(led["metric"] == pick) & (led["target_time"] <= obs.index.max())]
        if sub.empty:
            st.info("No forecast has reached its target time yet.")
        else:
            actual = obs[pick].reindex(pd.to_datetime(sub["target_time"], utc=True)).to_numpy()
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=local(sub["target_time"]), y=actual, name="observed", line=dict(color="#9aa0a6", width=2)))
            fig.add_trace(go.Scatter(x=local(sub["target_time"]), y=sub["value"], name="forecast (24 h earlier)",
                                     line=dict(color="#1f77b4")))
            ok = np.isfinite(actual)
            rmse = float(np.sqrt(np.mean((sub["value"].to_numpy()[ok] - actual[ok]) ** 2))) if ok.any() else np.nan
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), title=f"RMSE {rmse:.2f} over {int(ok.sum())} hours")
            st.plotly_chart(fig)

    st.subheader("Failed agent calls (14 days)")
    if failed.empty:
        st.success("No failed LLM calls.")
    else:
        f = failed.sort_values("timestamp", ascending=False).copy()
        f["time"] = local(f["timestamp"]).dt.strftime("%d %b %H:%M")
        st.dataframe(f[["time", "agent", "provider", "model", "attempt", "status", "error", "latency_ms"]].round(0), hide_index=True)

    pipe = load("pipeline_runs", 3)
    with st.expander("Ingestion runs (3 days)"):
        if not pipe.empty:
            pp = pipe.sort_values("run_time", ascending=False).copy()
            pp["time"] = local(pp["run_time"]).dt.strftime("%d %b %H:%M")
            st.dataframe(pp[["time", "pipeline", "status", "rows_written", "duration_s", "message"]].round(1), hide_index=True)

# =========================================================================== models
with tabs[4]:
    evals = load("model_evaluations", 120)
    shap_df = load("shap_importance", 120)
    if evals.empty:
        st.info("No training run yet.")
    else:
        last_run = evals.sort_values("trained_at")["train_run_id"].iloc[-1]
        cur = evals[evals["train_run_id"] == last_run]
        st.caption(f"Latest training run `{last_run}` · trained {fmt_local(cur['trained_at'].iloc[0])} · validation "
                   f"{fmt_local(cur['val_start'].min())} → {fmt_local(cur['val_end'].max())} (time-based split, 24 h embargo)")
        metric_pick = st.radio("Metric", ["rmse", "mae", "r2", "skill_vs_naive"], horizontal=True,
                               format_func=lambda m: {"rmse": "RMSE", "mae": "MAE", "r2": "R²", "skill_vs_naive": "Skill vs naive"}[m])
        piv = cur.pivot_table(index="target", columns="model_family", values=metric_pick, aggfunc="first")
        piv = piv[[c for c in FAMILY_LABEL if c in piv.columns]].rename(columns=FAMILY_LABEL)
        better_high = metric_pick in ("r2", "skill_vs_naive")
        st.dataframe(piv.style.format("{:.3f}").highlight_max(axis=1, color="#c8e6c9") if better_high
                     else piv.style.format("{:.3f}").highlight_min(axis=1, color="#c8e6c9"))
        champ = cur[cur["is_run_best"] == 1][["target", "model_family", "rmse", "skill_vs_naive", "promoted", "champion_family",
                                              "champion_version"]]
        st.markdown("**Champions** (the registry replaces a model only when the new one scores better on the same validation window)")
        st.dataframe(champ.round(3), hide_index=True)

        st.subheader("SHAP explanations")
        if shap_df.empty:
            st.info("No SHAP values yet.")
        else:
            last_shap = shap_df[shap_df["train_run_id"] == shap_df.sort_values("trained_at")["train_run_id"].iloc[-1]]
            c1, c2 = st.columns(2)
            target = c1.selectbox("Target", sorted(last_shap["target"].unique()))
            family = c2.selectbox("Model", sorted(last_shap["model_family"].unique()), format_func=lambda f: FAMILY_LABEL.get(f, f))
            g = last_shap[(last_shap["target"] == target) & (last_shap["model_family"] == family)]
            gl = g[g["kind"] == "global"].sort_values("mean_abs_shap")
            lo = g[g["kind"] == "local"].sort_values("shap_value", key=np.abs).tail(12)
            a, b = st.columns(2)
            fig = go.Figure(go.Bar(x=gl["mean_abs_shap"], y=gl["feature"], orientation="h", marker_color="#1f77b4"))
            fig.update_layout(title="Global importance (mean |SHAP|)", height=520, margin=dict(l=10, r=10, t=40, b=10))
            a.plotly_chart(fig)
            fig = go.Figure(go.Bar(x=lo["shap_value"], y=lo["feature"], orientation="h",
                                   marker_color=np.where(lo["shap_value"] > 0, "#e8202a", "#1f77b4"),
                                   text=[f"value {v:.2f}" for v in lo["feature_value"]], textposition="auto"))
            fig.update_layout(title="Latest hour: what pushes the forecast up (red) or down (blue)", height=520,
                              margin=dict(l=10, r=10, t=40, b=10))
            b.plotly_chart(fig)
            st.caption("For smooth targets the models learn the 24-hour change, so SHAP values explain the predicted change "
                       "from the current value. Tree SHAP for Random Forest, linear SHAP for Ridge.")

# =========================================================================== EDA
with tabs[5]:
    full = load("weather_features", 3650)
    if full.empty:
        st.info("No data.")
    else:
        full = full.sort_values("timestamp")
        full["t"] = local(full["timestamp"])
        st.caption(f"{len(full):,} hourly rows from {fmt_local(full['timestamp'].iloc[0])} to {fmt_local(full['timestamp'].iloc[-1])}")
        st.dataframe(eda.summary_table(full).round(2), hide_index=True)
        pick = st.selectbox("Metric to explore", list(eda.EDA_METRICS), format_func=lambda m: eda.EDA_METRICS[m])
        a, b = st.columns(2)
        daily = full.set_index("t")[pick].resample("D").agg(["mean", "min", "max"])
        fig = go.Figure([
            go.Scatter(x=daily.index, y=daily["max"], line=dict(width=0), showlegend=False),
            go.Scatter(x=daily.index, y=daily["min"], fill="tonexty", line=dict(width=0), fillcolor="rgba(31,119,180,.2)",
                       name="daily range"),
            go.Scatter(x=daily.index, y=daily["mean"], line=dict(color="#1f77b4"), name="daily mean"),
        ])
        fig.update_layout(title="Trend", height=320, margin=dict(l=10, r=10, t=40, b=10))
        a.plotly_chart(fig)
        fig = go.Figure(go.Histogram(x=full[pick], nbinsx=60, marker_color="#1f77b4"))
        fig.update_layout(title="Distribution", height=320, margin=dict(l=10, r=10, t=40, b=10))
        b.plotly_chart(fig)
        a, b = st.columns(2)
        prof = full.groupby("hour")[pick].agg(["mean", "std"])
        fig = go.Figure(go.Scatter(x=prof.index, y=prof["mean"], error_y=dict(array=prof["std"], visible=True)))
        fig.update_layout(title="Daily cycle (mean ± std by local hour)", height=320, margin=dict(l=10, r=10, t=40, b=10))
        a.plotly_chart(fig)
        mprof = full.groupby("month")[pick].mean()
        fig = go.Figure(go.Bar(x=mprof.index, y=mprof.values, marker_color="#1f77b4"))
        fig.update_layout(title="Seasonal cycle (mean by month)", height=320, margin=dict(l=10, r=10, t=40, b=10))
        b.plotly_chart(fig)
        a, b = st.columns(2)
        ac = eda.autocorrelation(full, 72)
        fig = go.Figure(go.Scatter(x=ac.index, y=ac[pick]))
        fig.add_vline(x=24, line_dash="dash")
        fig.update_layout(title="Autocorrelation (lag 24 h = naive baseline)", height=320, margin=dict(l=10, r=10, t=40, b=10))
        a.plotly_chart(fig)
        cv = [c for c in eda.CORR_VARS if c in full.columns]
        corr = full[cv].corr()
        fig = go.Figure(go.Heatmap(z=corr.values, x=cv, y=cv, zmin=-1, zmax=1, colorscale="RdBu_r"))
        fig.update_layout(title="Correlation", height=320, margin=dict(l=10, r=10, t=40, b=10))
        b.plotly_chart(fig)
        st.markdown("**Imputation share** (% of hours by method)")
        st.dataframe(eda.imputation_table(full).round(2))
        st.markdown("**Observations**")
        for note in eda.observations(full):
            st.markdown(f"- {note}")
        legend = ", ".join(f"{k} = {v}" for k, v in IMP_LABELS.items())
        st.caption(f"Imputation codes: {legend}")

st.divider()
st.caption(
    "Data: Open-Meteo (weather, CAMS air quality, UV), OpenWeather (current weather, air pollution), AQICN (station AQI). "
    f"Feature Store & Model Registry: {SETTINGS.store_backend}. Models: Prophet, Ridge, Random Forest, LSTM vs 24-h persistence. "
    "Agents: LangGraph (forecast, alert, weather report, drift). "
    f"Backend: {SETTINGS.store_backend}."
)
