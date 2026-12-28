"""Feature pipeline: hourly ingestion and historical backfill.

Both entry points run the *same* code path (``build_feature_frame``); the
backfill only differs in where raw data comes from (archive endpoints) and in
the time range.

Self-healing: every hourly run re-fetches the last ``RAW_REFETCH_HOURS`` from
the sources and rewrites the last ``HOURLY_REFRESH_DAYS`` of feature rows. Any
missed GitHub Actions run is repaired automatically by the next one, and the
24h-ahead targets of older rows are filled in as soon as the future hour is
observed.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import timedelta

import pandas as pd

from ..config import Settings, get_settings
from ..features import build_feature_frame
from ..fusion import to_raw_rows
from ..sources import aqicn, openmeteo, openweather
from ..store import Store, get_store
from ..utils import floor_hour, run_id, to_json, utc_now

log = logging.getLogger(__name__)


@dataclass
class FeatureRunResult:
    run_id: str
    status: str
    rows_written: int
    frame: pd.DataFrame
    sources: dict = field(default_factory=dict)
    message: str = ""


def _try_source(name: str, fn, status: dict, frames: list, not_after: pd.Timestamp | None = None) -> None:
    started = time.monotonic()
    try:
        df = fn()
        if df is None:
            df = pd.DataFrame()
        if len(df) and not_after is not None:
            df = df[pd.to_datetime(df["timestamp"], utc=True) <= not_after]
        frames.append(df)
        status[name] = {"ok": True, "rows": int(len(df)), "seconds": round(time.monotonic() - started, 2)}
        log.info("source %-20s ok   rows=%d", name, len(df))
    except Exception as exc:  # noqa: BLE001 - every source is optional
        status[name] = {"ok": False, "rows": 0, "error": str(exc)[:300], "seconds": round(time.monotonic() - started, 2)}
        log.warning("source %-20s FAIL %s", name, exc)


def _openweather_air_recent(settings: Settings, start, end) -> pd.DataFrame:
    """History endpoint for the recent window plus the current endpoint for the newest hour.

    Succeeds if at least one of the two calls works.
    """
    parts, errors = [], []
    for fn in (lambda: openweather.fetch_air_history(settings, start, end), lambda: openweather.fetch_air_current(settings)):
        try:
            parts.append(fn())
        except Exception as exc:  # noqa: BLE001
            errors.append(str(exc))
    if not parts:
        raise RuntimeError("; ".join(errors))
    out = pd.concat(parts, ignore_index=True)
    return out.drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)


def fetch_recent(settings: Settings, now_hour: pd.Timestamp, hours: int) -> tuple[list[pd.DataFrame], dict]:
    status: dict = {}
    frames: list[pd.DataFrame] = []
    past_days = max(1, int((hours + 23) // 24))
    start = (now_hour - timedelta(hours=hours)).to_pydatetime()
    end = (now_hour + timedelta(hours=1)).to_pydatetime()
    _try_source("openmeteo_weather", lambda: openmeteo.fetch_weather_recent(settings, past_days), status, frames, now_hour)
    _try_source("openmeteo_air", lambda: openmeteo.fetch_air_recent(settings, past_days), status, frames, now_hour)
    _try_source("openweather_current", lambda: openweather.fetch_current(settings), status, frames, now_hour)
    _try_source("openweather_air", lambda: _openweather_air_recent(settings, start, end), status, frames, now_hour)
    _try_source("aqicn", lambda: aqicn.fetch_current(settings), status, frames, now_hour)
    return frames, status


def _log_run(store: Store, rid: str, when: pd.Timestamp, pipeline: str, status: str, rows: int,
             started: float, sources: dict, message: str) -> None:
    try:
        store.insert(
            "pipeline_runs",
            pd.DataFrame(
                [{
                    "run_id": rid,
                    "run_time": when,
                    "pipeline": pipeline,
                    "status": status,
                    "rows_written": rows,
                    "duration_s": time.monotonic() - started,
                    "sources_json": to_json(sources),
                    "message": message,
                }]
            ),
        )
    except Exception as exc:  # noqa: BLE001 - logging must never break the pipeline
        log.warning("could not write pipeline run log: %s", exc)


def run_hourly(
    store: Store | None = None,
    settings: Settings | None = None,
    now: pd.Timestamp | None = None,
    fetcher=fetch_recent,
) -> FeatureRunResult:
    settings = settings or get_settings()
    store = store or get_store(settings)
    started = time.monotonic()
    now_hour = floor_hour(now if now is not None else utc_now())
    rid = run_id("features", now_hour)

    frames, status = fetcher(settings, now_hour, settings.raw_refetch_hours)
    raw_new = to_raw_rows(frames, ingested_at=utc_now())
    if len(raw_new):
        store.insert("raw_observations", raw_new)

    window_start = now_hour - timedelta(hours=settings.raw_refetch_hours)
    raw_stored = store.read("raw_observations", start=window_start, end=now_hour)
    raw_window = pd.concat([raw_stored, raw_new], ignore_index=True, sort=False)
    if len(raw_window):
        raw_window = raw_window.drop_duplicates(subset=["obs_key"], keep="last")

    refresh_start = now_hour - timedelta(days=settings.hourly_refresh_days)
    compute_start = refresh_start - timedelta(hours=48)  # warm-up for 24h rolling windows and lags
    previous = store.read("weather_features", start=compute_start, end=now_hour)

    frame = build_feature_frame(raw_window, compute_start, now_hour, settings.local_timezone, previous)
    out = frame[frame["timestamp"] >= refresh_start].copy()

    ok_sources = [k for k, v in status.items() if v.get("ok") and v.get("rows", 0) > 0]
    primary_ok = {"openmeteo_weather", "openmeteo_air"} & set(ok_sources)
    run_status = "ok" if len(primary_ok) == 2 else ("degraded" if ok_sources else "sources_down")
    written = store.insert("weather_features", out)
    msg = f"{written} feature rows refreshed ({refresh_start:%Y-%m-%d %H:%M} → {now_hour:%Y-%m-%d %H:%M} UTC); sources ok: {', '.join(ok_sources) or 'none'}"
    _log_run(store, rid, now_hour, "hourly_features", run_status, written, started, status, msg)
    log.info(msg)
    return FeatureRunResult(rid, run_status, written, frame, status, msg)


def run_backfill(
    store: Store | None = None,
    settings: Settings | None = None,
    days: int | None = None,
    end: pd.Timestamp | None = None,
) -> FeatureRunResult:
    """Run the feature pipeline over past dates to build training data."""
    settings = settings or get_settings()
    store = store or get_store(settings)
    started = time.monotonic()
    days = days or settings.backfill_days
    end_hour = floor_hour(end if end is not None else utc_now())
    start_hour = end_hour - timedelta(days=days)
    rid = run_id("backfill", end_hour)
    log.info("backfill %s → %s (%d days)", start_hour, end_hour, days)

    status: dict = {}
    frames: list[pd.DataFrame] = []
    d0, d1 = start_hour.date(), end_hour.date()
    _try_source("openmeteo_weather", lambda: openmeteo.fetch_weather_range(settings, d0, d1), status, frames, end_hour)
    _try_source("openmeteo_air", lambda: openmeteo.fetch_air_range(settings, d0, d1), status, frames, end_hour)
    _try_source(
        "openweather_air",
        lambda: openweather.fetch_air_history(settings, start_hour.to_pydatetime(), (end_hour + timedelta(hours=1)).to_pydatetime()),
        status,
        frames,
        end_hour,
    )
    # the archive endpoints lag a little; the recent endpoints cover the last days
    recent_frames, recent_status = fetch_recent(settings, end_hour, 72)
    frames.extend(recent_frames)
    status.update({f"{k}_recent": v for k, v in recent_status.items()})

    raw = to_raw_rows(frames, ingested_at=utc_now())
    if raw.empty:
        msg = "backfill aborted: no source returned data"
        _log_run(store, rid, end_hour, "backfill", "failed", 0, started, status, msg)
        raise RuntimeError(msg + f" — source status: {status}")
    # archive values first, then the recent endpoints overwrite overlapping hours
    raw = raw.drop_duplicates(subset=["obs_key"], keep="last")
    store.insert("raw_observations", raw)

    frame = build_feature_frame(raw, start_hour, end_hour, settings.local_timezone, previous=None)
    written = store.insert("weather_features", frame)
    msg = f"backfill wrote {written} feature rows and {len(raw)} raw observations"
    _log_run(store, rid, end_hour, "backfill", "ok", written, started, status, msg)
    log.info(msg)
    return FeatureRunResult(rid, "ok", written, frame, status, msg)
