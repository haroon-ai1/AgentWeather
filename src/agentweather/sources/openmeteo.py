"""Open-Meteo weather and air-quality APIs (free, no key).

* Live/recent hours: ``api.open-meteo.com/v1/forecast`` with ``past_days``.
* Backfill: ``historical-forecast-api.open-meteo.com`` stores the same weather
  models' past output, so backfilled training data and live data come from the
  same model family (no train/serve skew).
* Air quality and UV: ``air-quality-api.open-meteo.com`` (CAMS), both live and
  historical (global data from Aug 2022).
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from ..config import Settings
from .http import SourceError, get_json

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

WEATHER_HOURLY = {
    "temperature_2m": "temperature_c",
    "relative_humidity_2m": "humidity_pct",
    "dew_point_2m": "dew_point_c",
    "precipitation": "precipitation_mm",
    "pressure_msl": "pressure_hpa",
    "cloud_cover": "cloud_cover_pct",
    "wind_speed_10m": "wind_speed_ms",
    "wind_direction_10m": "wind_dir_deg",
    "wind_gusts_10m": "wind_gust_ms",
    "uv_index": "uv_index",
}
AIR_HOURLY = {
    "us_aqi": "us_aqi",
    "pm2_5": "pm2_5",
    "pm10": "pm10",
    "ozone": "ozone",
    "nitrogen_dioxide": "no2",
    "sulphur_dioxide": "so2",
    "carbon_monoxide": "co",
    "uv_index": "uv_index",
}

SOURCE_WEATHER = "openmeteo_weather"
SOURCE_AIR = "openmeteo_air"
# Open-Meteo has no hard limit, but smaller chunks are friendlier and retry cheaper.
CHUNK_DAYS = 90


def parse_hourly(payload: dict, mapping: dict[str, str], source: str) -> pd.DataFrame:
    """Turn an Open-Meteo ``hourly`` block (unixtime format) into a tidy frame."""
    if not isinstance(payload, dict) or "hourly" not in payload:
        reason = payload.get("reason") if isinstance(payload, dict) else None
        raise SourceError(f"{source}: unexpected payload ({reason or 'no hourly block'})")
    hourly = payload["hourly"]
    times = hourly.get("time") or []
    if not times:
        return pd.DataFrame(columns=["timestamp", "source", *mapping.values()])
    if isinstance(times[0], (int, float)):
        ts = pd.to_datetime(times, unit="s", utc=True)
    else:  # iso8601 strings in GMT
        ts = pd.to_datetime(times, utc=True)
    df = pd.DataFrame({"timestamp": ts})
    for api_name, col in mapping.items():
        values = hourly.get(api_name)
        if values is None or len(values) != len(times):
            df[col] = np.nan
        else:
            df[col] = pd.to_numeric(pd.Series(values, dtype="object"), errors="coerce").astype(float)
    df["source"] = source
    return df


def _common_params(settings: Settings) -> dict:
    return {
        "latitude": settings.latitude,
        "longitude": settings.longitude,
        "timezone": "GMT",
        "timeformat": "unixtime",
    }


def fetch_weather_recent(settings: Settings, past_days: int = 3) -> pd.DataFrame:
    params = {
        **_common_params(settings),
        "hourly": ",".join(WEATHER_HOURLY),
        "wind_speed_unit": "ms",
        "past_days": int(min(max(past_days, 1), 92)),
        "forecast_days": 1,
    }
    payload = get_json(FORECAST_URL, params, timeout=settings.http_timeout_s)
    return parse_hourly(payload, WEATHER_HOURLY, SOURCE_WEATHER)


def fetch_air_recent(settings: Settings, past_days: int = 3) -> pd.DataFrame:
    params = {
        **_common_params(settings),
        "hourly": ",".join(AIR_HOURLY),
        "past_days": int(min(max(past_days, 1), 92)),
        "forecast_days": 1,
        "domains": "cams_global",
    }
    payload = get_json(AIR_QUALITY_URL, params, timeout=settings.http_timeout_s)
    return parse_hourly(payload, AIR_HOURLY, SOURCE_AIR)


def _date_chunks(start: date, end: date, days: int) -> list[tuple[date, date]]:
    chunks = []
    cur = start
    while cur <= end:
        stop = min(cur + timedelta(days=days - 1), end)
        chunks.append((cur, stop))
        cur = stop + timedelta(days=1)
    return chunks


def fetch_weather_range(settings: Settings, start: date, end: date) -> pd.DataFrame:
    frames = []
    for a, b in _date_chunks(start, end, CHUNK_DAYS):
        params = {
            **_common_params(settings),
            "hourly": ",".join(WEATHER_HOURLY),
            "wind_speed_unit": "ms",
            "start_date": a.isoformat(),
            "end_date": b.isoformat(),
        }
        payload = get_json(HISTORICAL_FORECAST_URL, params, timeout=max(settings.http_timeout_s, 60))
        frames.append(parse_hourly(payload, WEATHER_HOURLY, SOURCE_WEATHER))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_air_range(settings: Settings, start: date, end: date) -> pd.DataFrame:
    frames = []
    for a, b in _date_chunks(start, end, CHUNK_DAYS):
        params = {
            **_common_params(settings),
            "hourly": ",".join(AIR_HOURLY),
            "start_date": a.isoformat(),
            "end_date": b.isoformat(),
            "domains": "cams_global",
        }
        payload = get_json(AIR_QUALITY_URL, params, timeout=max(settings.http_timeout_s, 60))
        frames.append(parse_hourly(payload, AIR_HOURLY, SOURCE_AIR))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
