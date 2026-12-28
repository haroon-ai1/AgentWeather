"""Fixed hazard rules used by the Alert Agent.

Thresholds follow public guidance: US EPA AQI categories, NOAA heat index
bands, WHO UV index categories, AMS rain-rate classes and the Beaufort scale.
Every rule names the audiences it applies to, so one hazard can produce
different alerts for the general public, sensitive groups and outdoor workers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..aqi import aqi_category
from ..metrics import compass

AUDIENCES = ["general_public", "sensitive_groups", "outdoor_workers"]
AUDIENCE_LABEL = {
    "general_public": "General public",
    "sensitive_groups": "Sensitive groups (children, elderly, heart/lung conditions)",
    "outdoor_workers": "Outdoor workers",
}
LEVEL_ORDER = {"advisory": 1, "warning": 2, "danger": 3}

ADVICE = {
    ("aqi", "general_public"): "Limit long outdoor activity, keep windows closed during peak hours and consider an N95 mask outside.",
    ("aqi", "sensitive_groups"): "Avoid outdoor exertion, keep rescue medication at hand and run an air purifier indoors if you have one.",
    ("aqi", "outdoor_workers"): "Wear an N95/FFP2 mask, take indoor breaks and reduce heavy physical work during peak hours.",
    ("heat", "general_public"): "Drink water regularly, avoid direct sun 12:00–16:00 and check on elderly neighbours.",
    ("heat", "sensitive_groups"): "Stay in cool rooms during the afternoon, drink water often and watch for dizziness or headache.",
    ("heat", "outdoor_workers"): "Schedule heavy work for early morning, rest in shade every hour and drink water every 15–20 minutes.",
    ("cold", "general_public"): "Dress in layers, protect water pipes and watch for icy patches early in the morning.",
    ("cold", "sensitive_groups"): "Keep homes heated safely (ventilate gas heaters) and limit early-morning outings.",
    ("cold", "outdoor_workers"): "Wear insulated layers and gloves and take warm breaks; watch for frost on surfaces.",
    ("rain", "general_public"): "Avoid low-lying roads and nullahs, do not drive through flooded underpasses and keep drains clear.",
    ("rain", "sensitive_groups"): "Plan trips around the heaviest rain and keep medicines and phones charged in case of outages.",
    ("rain", "outdoor_workers"): "Carry rain gear, secure electrical equipment and pause work on slippery heights.",
    ("humidity", "general_public"): "Fog may reduce visibility: drive slowly with low-beam lights, especially on motorways.",
    ("humidity", "sensitive_groups"): "Very dry air can irritate airways and skin: drink water and use a humidifier if available.",
    ("humidity", "outdoor_workers"): "Expect reduced visibility early in the day; use reflective clothing near traffic.",
    ("uv", "general_public"): "Use SPF 30+ sunscreen, sunglasses and a hat; seek shade around midday.",
    ("uv", "sensitive_groups"): "Keep children out of direct midday sun and reapply sunscreen every two hours.",
    ("uv", "outdoor_workers"): "Cover skin, wear a wide-brim hat and UV-blocking sunglasses; rotate tasks into shade at midday.",
    ("wind", "general_public"): "Secure loose objects on roofs and balconies and avoid parking under trees and billboards.",
    ("wind", "sensitive_groups"): "Dust may rise with strong wind: keep windows closed and masks ready if you have asthma.",
    ("wind", "outdoor_workers"): "Stop crane and scaffolding work in strong gusts and secure materials and tools.",
}


@dataclass
class Rule:
    key: str  # unique rule id
    family: str  # advice family (aqi, heat, cold, rain, humidity, uv, wind)
    metric: str  # public metric
    column: str  # forecast column checked
    op: str  # ">=" or "<="
    threshold: float
    level: str
    audiences: tuple[str, ...]
    title: str
    unit: str
    aggregate: str = "hourly"  # "hourly" or "sum24"
    min_hours: int = 1


RULES: list[Rule] = [
    # --- air quality (US EPA AQI) ---
    Rule("aqi_usg", "aqi", "aqi", "aqi", ">=", 101, "advisory", ("sensitive_groups",), "Air quality unhealthy for sensitive groups", "AQI"),
    Rule("aqi_unhealthy", "aqi", "aqi", "aqi", ">=", 151, "warning", tuple(AUDIENCES), "Unhealthy air quality", "AQI"),
    Rule("aqi_very_unhealthy", "aqi", "aqi", "aqi", ">=", 201, "danger", tuple(AUDIENCES), "Very unhealthy air quality", "AQI"),
    Rule("aqi_hazardous", "aqi", "aqi", "aqi", ">=", 301, "danger", tuple(AUDIENCES), "Hazardous air quality", "AQI"),
    # --- temperature: heat index (NOAA bands) and cold ---
    Rule("heat_caution", "heat", "temperature", "heat_index_c", ">=", 32, "advisory", ("sensitive_groups", "outdoor_workers"),
         "Heat stress: extreme caution", "°C heat index"),
    Rule("heat_danger", "heat", "temperature", "heat_index_c", ">=", 39, "warning", tuple(AUDIENCES), "Dangerous heat", "°C heat index"),
    Rule("heat_extreme", "heat", "temperature", "heat_index_c", ">=", 46, "danger", tuple(AUDIENCES), "Extreme heat", "°C heat index"),
    Rule("cold", "cold", "temperature", "temperature_c", "<=", 3, "advisory", ("sensitive_groups", "outdoor_workers"),
         "Cold conditions", "°C"),
    Rule("frost", "cold", "temperature", "temperature_c", "<=", 0, "warning", tuple(AUDIENCES), "Frost expected", "°C"),
    # --- precipitation (AMS rain-rate classes) and rain probability ---
    Rule("rain_likely", "rain", "precipitation", "rain_probability", ">=", 70, "advisory", ("outdoor_workers",),
         "Rain likely", "% chance"),
    Rule("rain_moderate", "rain", "precipitation", "precipitation_mm", ">=", 2.5, "advisory", ("outdoor_workers", "general_public"),
         "Moderate rain", "mm/h"),
    Rule("rain_heavy", "rain", "precipitation", "precipitation_mm", ">=", 7.6, "warning", tuple(AUDIENCES),
         "Heavy rain and urban flooding risk", "mm/h"),
    Rule("rain_flood", "rain", "precipitation", "precipitation_mm", ">=", 50, "danger", tuple(AUDIENCES),
         "Flash-flood risk (very heavy 24-hour rainfall)", "mm in 24 h", aggregate="sum24"),
    # --- humidity ---
    Rule("dry_air", "humidity", "humidity", "humidity_pct", "<=", 20, "advisory", ("sensitive_groups",), "Very dry air", "%"),
    Rule("fog_risk", "humidity", "humidity", "fog_signal", ">=", 1, "advisory", ("general_public", "outdoor_workers"),
         "Fog risk (near-saturated cold air)", "", min_hours=3),
    # --- UV index (WHO categories) ---
    Rule("uv_high", "uv", "uv_index", "uv_index", ">=", 6, "advisory", ("sensitive_groups", "outdoor_workers"), "High UV", "UV index"),
    Rule("uv_very_high", "uv", "uv_index", "uv_index", ">=", 8, "warning", tuple(AUDIENCES), "Very high UV", "UV index"),
    Rule("uv_extreme", "uv", "uv_index", "uv_index", ">=", 11, "danger", tuple(AUDIENCES), "Extreme UV", "UV index"),
    # --- wind (Beaufort scale) ---
    Rule("wind_strong", "wind", "wind", "wind_speed_ms", ">=", 10.8, "advisory", ("outdoor_workers",), "Strong wind", "m/s"),
    Rule("wind_near_gale", "wind", "wind", "wind_speed_ms", ">=", 13.9, "warning", tuple(AUDIENCES), "Near-gale wind", "m/s"),
    Rule("wind_gale", "wind", "wind", "wind_speed_ms", ">=", 17.2, "danger", tuple(AUDIENCES), "Gale-force wind", "m/s"),
]


def heat_index_c(temp_c: pd.Series, rh: pd.Series) -> pd.Series:
    """NOAA Rothfusz regression (with the low-temperature simple formula)."""
    t = pd.to_numeric(temp_c, errors="coerce") * 9 / 5 + 32
    r = pd.to_numeric(rh, errors="coerce").clip(0, 100)
    simple = 0.5 * (t + 61.0 + (t - 68.0) * 1.2 + r * 0.094)
    full = (-42.379 + 2.04901523 * t + 10.14333127 * r - 0.22475541 * t * r - 0.00683783 * t * t
            - 0.05481717 * r * r + 0.00122874 * t * t * r + 0.00085282 * t * r * r - 0.00000199 * t * t * r * r)
    hi_f = np.where((simple + t) / 2 >= 80, full, simple)
    return pd.Series((hi_f - 32) * 5 / 9, index=temp_c.index)


def enrich_forecast(fc: pd.DataFrame) -> pd.DataFrame:
    out = fc.copy()
    out["heat_index_c"] = heat_index_c(out["temperature_c"], out["humidity_pct"])
    # fog: humidity ≥ 95 % with temperature ≤ 12 °C and light wind
    out["fog_signal"] = ((out["humidity_pct"] >= 95) & (out["temperature_c"] <= 12) & (out["wind_speed_ms"] <= 3)).astype(float)
    return out


def _fmt_value(rule: Rule, value: float) -> str:
    if rule.column == "aqi":
        return f"{value:.0f} ({aqi_category(value)})"
    if rule.column == "rain_probability":
        return f"{value:.0f}%"
    if rule.column == "fog_signal":
        return "near-saturated air"
    if rule.column == "wind_speed_ms":
        return f"{value:.1f} m/s ({value * 3.6:.0f} km/h)"
    if rule.unit:
        return f"{value:.1f} {rule.unit}"
    return f"{value:.1f}"


def evaluate_rules(forecast: pd.DataFrame, local_tz: str) -> list[dict]:
    """Return one alert dict per (triggered rule, audience), highest level per family/audience only."""
    if forecast is None or forecast.empty:
        return []
    fc = enrich_forecast(forecast).sort_values("target_time").reset_index(drop=True)
    times = pd.to_datetime(fc["target_time"], utc=True)
    hits: list[dict] = []
    for rule in RULES:
        series = pd.to_numeric(fc[rule.column], errors="coerce")
        if rule.aggregate == "sum24":
            value = float(series.sum(min_count=1)) if series.notna().any() else np.nan
            if not np.isfinite(value) or not value >= rule.threshold:
                continue
            mask = series > 0
            peak_value = value
        else:
            mask = series >= rule.threshold if rule.op == ">=" else series <= rule.threshold
            if int(mask.sum()) < rule.min_hours:
                continue
            peak_value = float(series[mask].max() if rule.op == ">=" else series[mask].min())
        if not mask.any():
            continue
        start, end = times[mask].min(), times[mask].max() + pd.Timedelta(hours=1)
        peak_idx = series[mask].idxmax() if rule.op == ">=" else series[mask].idxmin()
        peak_time = times[peak_idx]
        for audience in rule.audiences:
            hits.append({
                "rule": rule.key,
                "family": rule.family,
                "metric": rule.metric,
                "level": rule.level,
                "audience": audience,
                "value": peak_value,
                "threshold": rule.threshold,
                "window_start": start,
                "window_end": end,
                "peak_time": peak_time,
                "title": rule.title,
                "value_text": _fmt_value(rule, peak_value),
            })
    # keep only the most severe rule per (family, audience)
    best: dict[tuple[str, str], dict] = {}
    for h in hits:
        k = (h["family"], h["audience"])
        if k not in best or LEVEL_ORDER[h["level"]] > LEVEL_ORDER[best[k]["level"]]:
            best[k] = h
    alerts = []
    for h in best.values():
        local_start = h["window_start"].tz_convert(local_tz)
        local_end = h["window_end"].tz_convert(local_tz)
        local_peak = h["peak_time"].tz_convert(local_tz)
        h["alert_key"] = f"{h['rule']}:{h['level']}:{h['audience']}"
        h["message"] = (
            f"{h['title']} expected between {local_start:%a %H:%M} and {local_end:%a %H:%M} local time, "
            f"peaking around {local_peak:%H:%M} at {h['value_text']}. "
            f"{ADVICE.get((h['family'], h['audience']), '')}"
        ).strip()
        alerts.append(h)
    alerts.sort(key=lambda a: (-LEVEL_ORDER[a["level"]], a["family"], AUDIENCES.index(a["audience"])))
    return alerts


def prevailing_direction(directions: pd.Series, speeds: pd.Series) -> str:
    """Speed-weighted mean wind direction as a compass label."""
    d = np.deg2rad(pd.to_numeric(directions, errors="coerce"))
    w = pd.to_numeric(speeds, errors="coerce").fillna(0)
    if w.sum() <= 0:
        return "variable"
    s = float((np.sin(d) * w).sum())
    c = float((np.cos(d) * w).sum())
    return compass((np.rad2deg(np.arctan2(s, c)) + 360) % 360)
