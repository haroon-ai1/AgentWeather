"""OpenWeather APIs (free tier).

* Current weather: ``/data/2.5/weather`` (one observation, floored to the hour).
* Air pollution: ``/data/2.5/air_pollution`` (current) and
  ``/data/2.5/air_pollution/history`` (hourly, available since Nov 2020), which
  makes OpenWeather usable for both backfill and live pollutant data.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from ..config import Settings
from .http import SourceError, get_json

log = logging.getLogger(__name__)

BASE = "https://api.openweathermap.org/data/2.5"
SOURCE_CURRENT = "openweather_current"
SOURCE_AIR = "openweather_air"
HISTORY_CHUNK_DAYS = 30

COMPONENT_MAP = {"pm2_5": "pm2_5", "pm10": "pm10", "o3": "ozone", "no2": "no2", "so2": "so2", "co": "co"}


def _require_key(settings: Settings) -> str:
    if not settings.openweather_api_key:
        raise SourceError("OPENWEATHER_API_KEY not configured")
    return settings.openweather_api_key


def _num(value) -> float:
    try:
        out = float(value)
        return out if np.isfinite(out) else np.nan
    except (TypeError, ValueError):
        return np.nan


def parse_current(payload: dict) -> pd.DataFrame:
    if not isinstance(payload, dict) or "main" not in payload or "dt" not in payload:
        raise SourceError(f"openweather current: unexpected payload {str(payload)[:200]}")
    main = payload.get("main", {}) or {}
    wind = payload.get("wind", {}) or {}
    rain = payload.get("rain", {}) or {}
    snow = payload.get("snow", {}) or {}
    clouds = payload.get("clouds", {}) or {}
    ts = pd.Timestamp(int(payload["dt"]), unit="s", tz="UTC").floor("h")
    # No "rain" block means no rain in the last hour.
    precip = _num(rain.get("1h", 0.0)) + _num(snow.get("1h", 0.0))
    row = {
        "timestamp": ts,
        "source": SOURCE_CURRENT,
        "temperature_c": _num(main.get("temp")),
        "humidity_pct": _num(main.get("humidity")),
        "pressure_hpa": _num(main.get("pressure")),  # sea-level pressure, same as Open-Meteo pressure_msl
        "wind_speed_ms": _num(wind.get("speed")),
        "wind_dir_deg": _num(wind.get("deg")),
        "wind_gust_ms": _num(wind.get("gust")),
        "cloud_cover_pct": _num(clouds.get("all")),
        "precipitation_mm": precip,
    }
    return pd.DataFrame([row])


def parse_air(payload: dict) -> pd.DataFrame:
    if not isinstance(payload, dict) or "list" not in payload:
        raise SourceError(f"openweather air: unexpected payload {str(payload)[:200]}")
    rows = []
    for item in payload.get("list") or []:
        comps = item.get("components", {}) or {}
        if "dt" not in item:
            continue
        row = {"timestamp": pd.Timestamp(int(item["dt"]), unit="s", tz="UTC").floor("h"), "source": SOURCE_AIR}
        for api_name, col in COMPONENT_MAP.items():
            row[col] = _num(comps.get(api_name))
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["timestamp", "source", *COMPONENT_MAP.values()])
    return pd.DataFrame(rows)


def fetch_current(settings: Settings) -> pd.DataFrame:
    params = {
        "lat": settings.latitude,
        "lon": settings.longitude,
        "appid": _require_key(settings),
        "units": "metric",
    }
    return parse_current(get_json(f"{BASE}/weather", params, timeout=settings.http_timeout_s))


def fetch_air_current(settings: Settings) -> pd.DataFrame:
    params = {"lat": settings.latitude, "lon": settings.longitude, "appid": _require_key(settings)}
    return parse_air(get_json(f"{BASE}/air_pollution", params, timeout=settings.http_timeout_s))


def fetch_air_history(settings: Settings, start: datetime, end: datetime) -> pd.DataFrame:
    key = _require_key(settings)
    start = start.astimezone(timezone.utc)
    end = end.astimezone(timezone.utc)
    frames, errors, failed_in_a_row = [], [], 0
    stop = end
    while stop > start and failed_in_a_row < 2:  # newest first; stop when the plan offers no older data
        cur = max(stop - timedelta(days=HISTORY_CHUNK_DAYS), start)
        params = {
            "lat": settings.latitude,
            "lon": settings.longitude,
            "start": int(cur.timestamp()),
            "end": int(stop.timestamp()),
            "appid": key,
        }
        try:
            frames.append(parse_air(get_json(f"{BASE}/air_pollution/history", params, timeout=max(settings.http_timeout_s, 60))))
            failed_in_a_row = 0
        except SourceError as exc:  # one bad month must not throw away the others
            errors.append(str(exc))
            failed_in_a_row += 1
            log.warning("openweather history %s to %s: %s", cur.date(), stop.date(), exc)
        stop = cur
    if not frames:
        if errors:
            raise SourceError(errors[0])
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    return out.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)
