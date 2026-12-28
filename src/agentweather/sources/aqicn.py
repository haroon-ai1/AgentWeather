"""AQICN / WAQI station feed (live only — the API has no history endpoint).

The station AQI is stored as a raw observation and used as the last-resort AQI
fallback. Station temperature, humidity, wind and pressure are lower-priority
fallbacks for the weather variables.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Settings
from .http import SourceError, get_json

BASE = "https://api.waqi.info/feed"
SOURCE = "aqicn"


def _num(value) -> float:
    try:
        out = float(value)
        return out if np.isfinite(out) else np.nan
    except (TypeError, ValueError):  # AQICN uses "-" for "no data"
        return np.nan


def _iaqi(iaqi: dict, key: str) -> float:
    item = iaqi.get(key)
    if isinstance(item, dict):
        return _num(item.get("v"))
    return np.nan


def parse_feed(payload: dict) -> pd.DataFrame:
    if not isinstance(payload, dict):
        raise SourceError("aqicn: unexpected payload")
    if payload.get("status") != "ok":
        raise SourceError(f"aqicn: status={payload.get('status')} data={str(payload.get('data'))[:120]}")
    data = payload.get("data") or {}
    time_info = data.get("time") or {}
    ts = None
    if time_info.get("iso"):
        ts = pd.to_datetime(time_info["iso"], utc=True, errors="coerce")
    if (ts is None or pd.isna(ts)) and time_info.get("s"):
        # "s" is station-local time; "tz" is its UTC offset like "+05:00"
        ts = pd.to_datetime(f"{time_info['s']}{time_info.get('tz', '+00:00')}", utc=True, errors="coerce")
    if ts is None or pd.isna(ts):
        raise SourceError("aqicn: missing observation time")
    iaqi = data.get("iaqi") or {}
    row = {
        "timestamp": ts.floor("h"),
        "source": SOURCE,
        "station_aqi": _num(data.get("aqi")),
        "temperature_c": _iaqi(iaqi, "t"),
        "humidity_pct": _iaqi(iaqi, "h"),
        "wind_speed_ms": _iaqi(iaqi, "w"),
        "pressure_hpa": _iaqi(iaqi, "p"),
        "dew_point_c": _iaqi(iaqi, "dew"),
    }
    return pd.DataFrame([row])


def fetch_current(settings: Settings) -> pd.DataFrame:
    if not settings.aqicn_token:
        raise SourceError("AQICN_TOKEN not configured")
    if settings.aqicn_station:
        url = f"{BASE}/{settings.aqicn_station}/"
    else:
        url = f"{BASE}/geo:{settings.latitude};{settings.longitude}/"
    return parse_feed(get_json(url, {"token": settings.aqicn_token}, timeout=settings.http_timeout_s))
