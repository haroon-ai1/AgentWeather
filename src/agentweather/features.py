"""Feature engineering and 24-hour-ahead targets.

Every row describes hour ``t`` (UTC). Features only use information available
at ``t``. Target columns hold the observation at ``t + 24h`` and are NaN for the
newest 24 hours, which are therefore used for forecasting only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .aqi import epa_aqi_from_concentrations
from .fusion import fuse, impute, impute_series, merge_previous
from .metrics import (
    DERIVED_SOURCE_VARS,
    HORIZON_HOURS,
    IMP_SEASONAL,
    IMP_SECONDARY,
    IMPUTED_VARS,
    RAIN_THRESHOLD_MM,
    TARGETS,
)

ROLL_MEAN_WINDOWS = (3, 6, 24)
LAG_VARS = ["aqi", "temperature_c", "humidity_pct", "uv_index", "wind_speed_ms", "precipitation_mm", "pm2_5"]

# Columns that are stored but must never be used as model inputs.
NON_FEATURE_COLUMNS = {
    "ts",
    "timestamp",
    "wind_dir_deg",  # circular: represented by wind_u / wind_v instead
    "aqi_station",  # AQICN has no history, so it is absent from training data
    "hard_imputed_count",
}


def wind_components(speed: pd.Series, direction_deg: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Meteorological convention: direction is where the wind comes FROM."""
    rad = np.deg2rad(direction_deg)
    u = -speed * np.sin(rad)
    v = -speed * np.cos(rad)
    return u, v


def wind_direction_from_uv(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return (np.rad2deg(np.arctan2(-np.asarray(u, float), -np.asarray(v, float))) + 360.0) % 360.0


def hourly_grid(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    start = (start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")).floor("h")
    end = (end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")).floor("h")
    return pd.date_range(start, end, freq="h", name="timestamp")


def add_aqi(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute US-EPA AQI from fused concentrations; fall back to other AQI sources."""
    out = frame.copy()
    aqi = epa_aqi_from_concentrations(out)
    pm_codes = out[["pm2_5_imp", "pm10_imp"]].max(axis=1)
    codes = pm_codes.where(aqi.notna())
    for col in ("aqi_openmeteo", "aqi_station"):
        need = aqi.isna() & out[col].notna()
        aqi[need] = out.loc[need, col]
        codes[need] = IMP_SECONDARY
    aqi, codes = impute_series(aqi, codes)
    out["aqi"] = aqi.clip(0, 500)
    out["aqi_imp"] = codes
    return out


def add_time_features(frame: pd.DataFrame, local_tz: str) -> pd.DataFrame:
    out = frame.copy()
    local = out.index.tz_convert(local_tz)
    out["hour"] = local.hour
    out["day_of_week"] = local.dayofweek
    out["month"] = local.month
    out["day_of_year"] = local.dayofyear
    out["is_weekend"] = (local.dayofweek >= 5).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    out["doy_sin"] = np.sin(2 * np.pi * local.dayofyear / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * local.dayofyear / 365.25)
    return out


def add_derived_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    new_cols: dict[str, pd.Series] = {}
    for var in DERIVED_SOURCE_VARS:
        s = out[var]
        new_cols[f"{var}_roc_1h"] = s.diff(1)
        new_cols[f"{var}_roc_3h"] = s.diff(3)
        for w in ROLL_MEAN_WINDOWS:
            new_cols[f"{var}_rmean_{w}h"] = s.rolling(w, min_periods=1).mean()
        new_cols[f"{var}_rstd_24h"] = s.rolling(24, min_periods=2).std()
    new_cols["precipitation_mm_rsum_6h"] = out["precipitation_mm"].rolling(6, min_periods=1).sum()
    new_cols["precipitation_mm_rsum_24h"] = out["precipitation_mm"].rolling(24, min_periods=1).sum()
    for var in LAG_VARS:
        new_cols[f"{var}_lag_24h"] = out[var].shift(24)
    return pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1)


def add_targets(frame: pd.DataFrame) -> pd.DataFrame:
    """Shift observations 24 h back so row t holds the value observed at t+24h.

    The grid is complete and hourly, so a positional shift equals a time shift.
    """
    out = frame.copy()
    h = HORIZON_HOURS
    for spec in TARGETS.values():
        if spec.name == "rain":
            base = out["rain_observed"]
            base_imp = out["precipitation_mm_imp"]
        else:
            base = out[spec.base]
            base_imp = out[f"{spec.base}_imp"]
        out[spec.column] = base.shift(-h)
        out[f"{spec.column}_imp"] = base_imp.shift(-h)
    return out


def build_feature_frame(
    raw: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    local_tz: str,
    previous: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Raw observations -> fused, imputed, engineered features + targets on an hourly grid."""
    grid = hourly_grid(start, end)
    fused = fuse(raw, grid)
    fused = merge_previous(fused, previous)
    frame = impute(fused)

    frame = add_aqi(frame)
    u, v = wind_components(frame["wind_speed_ms"], frame["wind_dir_deg"])
    frame["wind_u"] = u
    frame["wind_v"] = v
    frame["wind_u_imp"] = frame[["wind_speed_ms_imp", "wind_dir_deg_imp"]].max(axis=1)
    frame["wind_v_imp"] = frame["wind_u_imp"]
    frame["rain_observed"] = (frame["precipitation_mm"] >= RAIN_THRESHOLD_MM).astype(float)
    frame.loc[frame["precipitation_mm"].isna(), "rain_observed"] = np.nan
    hard = np.zeros(len(frame), dtype=int)
    for var in IMPUTED_VARS:
        hard += (frame[f"{var}_imp"].fillna(99) >= IMP_SEASONAL).to_numpy(dtype=int)
    frame["hard_imputed_count"] = hard

    frame = add_time_features(frame, local_tz)
    frame = add_derived_features(frame)
    frame = add_targets(frame)

    frame = frame.reset_index()
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    frame["ts"] = ((frame["timestamp"] - epoch) // pd.Timedelta(seconds=1)).astype("int64")
    # fix the column order so every run produces an identical schema
    ordered = ["ts", "timestamp"] + sorted(c for c in frame.columns if c not in ("ts", "timestamp"))
    return frame[ordered]


def model_feature_columns(frame: pd.DataFrame) -> list[str]:
    """Columns used as model inputs (no targets, imputation codes or identifiers)."""
    cols = []
    for c in frame.columns:
        if c in NON_FEATURE_COLUMNS or c.startswith("target_") or c.endswith("_imp"):
            continue
        if not pd.api.types.is_numeric_dtype(frame[c]):
            continue
        cols.append(c)
    return sorted(cols)
