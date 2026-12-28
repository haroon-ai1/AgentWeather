"""Exploratory data analysis of every forecast metric.

Writes figures and a Markdown summary (``docs/eda/EDA.md``) with: summary
statistics, imputation share, long-term trend, distribution, daily (diurnal)
and monthly profiles, autocorrelation (why the 24-hour persistence baseline is
strong), correlation between variables and the persistence scatter
y(t + 24 h) vs y(t). The dashboard's EDA tab uses the same helpers.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Settings, get_settings
from ..metrics import IMP_LABELS
from ..store import Store, get_store

log = logging.getLogger(__name__)

EDA_METRICS = {
    "aqi": "AQI (US EPA)",
    "temperature_c": "Temperature (°C)",
    "precipitation_mm": "Precipitation (mm/h)",
    "humidity_pct": "Humidity (%)",
    "uv_index": "UV index",
    "wind_speed_ms": "Wind speed (m/s)",
}
CORR_VARS = ["aqi", "pm2_5", "pm10", "temperature_c", "humidity_pct", "dew_point_c", "precipitation_mm",
             "pressure_hpa", "cloud_cover_pct", "uv_index", "wind_speed_ms"]


def summary_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, label in EDA_METRICS.items():
        s = pd.to_numeric(frame[col], errors="coerce")
        imp_col = "aqi_imp" if col == "aqi" else f"{col}_imp"
        imputed = (frame[imp_col] >= 2).mean() * 100 if imp_col in frame.columns else np.nan
        rows.append({
            "metric": label, "count": int(s.notna().sum()), "mean": s.mean(), "std": s.std(), "min": s.min(),
            "p05": s.quantile(0.05), "median": s.median(), "p95": s.quantile(0.95), "max": s.max(),
            "imputed_%": imputed,
            "lag24_autocorr": s.autocorr(24) if s.notna().sum() > 48 else np.nan,
        })
    return pd.DataFrame(rows)


def diurnal_profile(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby("hour")[list(EDA_METRICS)].mean()


def monthly_profile(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby("month")[list(EDA_METRICS)].mean()


def autocorrelation(frame: pd.DataFrame, max_lag: int = 72) -> pd.DataFrame:
    lags = list(range(1, max_lag + 1))
    data = {}
    for col in EDA_METRICS:
        s = pd.to_numeric(frame[col], errors="coerce")
        data[col] = [s.autocorr(lag) for lag in lags]
    return pd.DataFrame(data, index=pd.Index(lags, name="lag_h"))


def imputation_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for col in list(EDA_METRICS) + ["pm2_5", "wind_dir_deg", "pressure_hpa", "cloud_cover_pct"]:
        imp_col = "aqi_imp" if col == "aqi" else f"{col}_imp"
        if imp_col in frame.columns:
            counts = frame[imp_col].value_counts(normalize=True) * 100
            rows[col] = {IMP_LABELS.get(int(k), str(k)): round(v, 2) for k, v in counts.items() if k >= 0}
    return pd.DataFrame(rows).T.fillna(0.0)


def observations(frame: pd.DataFrame) -> list[str]:
    notes = []
    di, mo = diurnal_profile(frame), monthly_profile(frame)
    summary = summary_table(frame).set_index("metric")
    for col, label in EDA_METRICS.items():
        if frame[col].notna().sum() < 48:
            continue
        ac = summary.loc[label, "lag24_autocorr"]
        notes.append(
            f"**{label}** peaks around {int(di[col].idxmax()):02d}:00 local and is highest in month {int(mo[col].idxmax())} "
            f"(lowest in month {int(mo[col].idxmin())}); lag-24h autocorrelation {ac:.2f}"
            + (" — a strong persistence baseline to beat." if ac > 0.7 else ".")
        )
    if frame["precipitation_mm"].notna().any():
        wet = (frame["precipitation_mm"] >= 0.1).mean() * 100
        notes.append(f"Only {wet:.1f}% of hours are rainy (≥ 0.1 mm), so precipitation is zero-inflated: "
                     "rain probability is modelled as a separate classification target.")
    corr = frame[["aqi", "wind_speed_ms", "humidity_pct", "temperature_c"]].corr()["aqi"]
    notes.append(f"AQI correlates {corr['wind_speed_ms']:+.2f} with wind speed (ventilation), "
                 f"{corr['temperature_c']:+.2f} with temperature and {corr['humidity_pct']:+.2f} with humidity.")
    return notes


def run_eda(output_dir: str | Path = "docs/eda", store: Store | None = None, settings: Settings | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    settings = settings or get_settings()
    store = store or get_store(settings)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame = store.read("weather_features")
    if frame.empty:
        raise RuntimeError("no features yet — run the backfill first")
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    frame["local"] = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_convert(settings.local_timezone)
    figs: list[tuple[str, str]] = []

    def save(fig, name: str, caption: str) -> None:
        fig.tight_layout()
        fig.savefig(out / name, dpi=110)
        plt.close(fig)
        figs.append((name, caption))

    # 1) trend
    fig, axes = plt.subplots(len(EDA_METRICS), 1, figsize=(11, 2.1 * len(EDA_METRICS)), sharex=True)
    daily = frame.set_index("local")[list(EDA_METRICS)].resample("D").mean()
    for ax, (col, label) in zip(axes, EDA_METRICS.items()):
        ax.plot(daily.index, daily[col], lw=1)
        ax.set_ylabel(label, fontsize=8)
        ax.grid(alpha=0.3)
    save(fig, "trend_daily.png", "Daily mean of each metric over the full history (seasonality and trend).")

    # 2) distributions
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, (col, label) in zip(axes.flat, EDA_METRICS.items()):
        ax.hist(frame[col].dropna(), bins=50, color="#4C78A8")
        ax.set_title(label, fontsize=9)
    save(fig, "distributions.png", "Hourly value distributions (note the zero-inflated precipitation and the skewed AQI).")

    # 3) diurnal and 4) monthly profiles
    for name, prof, xl, caption in (
        ("diurnal_profile.png", diurnal_profile(frame), "local hour", "Average by hour of day (local time)."),
        ("monthly_profile.png", monthly_profile(frame), "month", "Average by month (winter smog, monsoon rain, summer UV)."),
    ):
        fig, axes = plt.subplots(2, 3, figsize=(11, 6))
        for ax, (col, label) in zip(axes.flat, EDA_METRICS.items()):
            ax.plot(prof.index, prof[col], marker="o", ms=3)
            ax.set_title(label, fontsize=9)
            ax.set_xlabel(xl, fontsize=8)
            ax.grid(alpha=0.3)
        save(fig, name, caption)

    # 5) autocorrelation
    ac = autocorrelation(frame)
    fig, ax = plt.subplots(figsize=(10, 4))
    for col, label in EDA_METRICS.items():
        ax.plot(ac.index, ac[col], label=label)
    ax.axvline(24, color="k", ls="--", lw=1)
    ax.set_xlabel("lag (hours)")
    ax.set_ylabel("autocorrelation")
    ax.legend(fontsize=7, ncol=3)
    ax.grid(alpha=0.3)
    save(fig, "autocorrelation.png", "Autocorrelation up to 72 h. The value at lag 24 h is what the naive baseline exploits.")

    # 6) correlation heatmap
    corr = frame[[c for c in CORR_VARS if c in frame.columns]].corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.8)
    save(fig, "correlation.png", "Pearson correlation between observed variables.")

    # 7) persistence scatter
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, (col, label) in zip(axes.flat, EDA_METRICS.items()):
        tcol = f"target_{col}"
        sub = frame[[col, tcol]].dropna()
        if len(sub) > 4000:
            sub = sub.sample(4000, random_state=0)
        ax.scatter(sub[col], sub[tcol], s=2, alpha=0.3)
        lim = [np.nanmin(sub.values), np.nanmax(sub.values)] if len(sub) else [0, 1]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("value at t", fontsize=8)
        ax.set_ylabel("value at t+24h", fontsize=8)
    save(fig, "persistence_scatter.png", "Value now vs value 24 h later (points on the diagonal = persistence works).")

    summary = summary_table(frame)
    imputation = imputation_table(frame)
    lines = [
        "# Exploratory Data Analysis",
        "",
        f"Data: {len(frame):,} hourly rows from {frame['local'].min():%Y-%m-%d} to {frame['local'].max():%Y-%m-%d} "
        f"({settings.city_name}, local time {settings.local_timezone}).",
        "",
        "## Summary statistics",
        "",
        summary.round(2).to_markdown(index=False),
        "",
        "## Imputation share (% of hours by method)",
        "",
        imputation.round(2).to_markdown(),
        "",
        "## Key observations",
        "",
        *[f"- {n}" for n in observations(frame)],
        "",
        "## Figures",
        "",
    ]
    for name, caption in figs:
        lines += [f"### {caption}", "", f"![{caption}]({name})", ""]
    path = out / "EDA.md"
    path.write_text("\n".join(lines))
    log.info("EDA written to %s (%d figures)", path, len(figs))
    return path
