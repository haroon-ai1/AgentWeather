"""Fusion of multiple sources into one record per hour, and documented imputation.

Fusion strategy: **source priority per variable**. For every hour and variable
the highest-priority source that has a valid value wins (see
``metrics.SOURCE_PRIORITY``). The primary source of each variable is one that
exists both historically and live, so backfilled training data and live data
come from the same source (no train/serve skew). Lower-priority sources
(OpenWeather current conditions, AQICN station) fill gaps during API outages.
Open-Meteo's own US AQI and the AQICN station AQI are kept as separate columns.

Imputation strategy (applied in order, the method is recorded per value in
``<var>_imp``):

1. secondary source (code 1) — already handled by fusion;
2. linear time interpolation for gaps of at most 3 hours (code 2);
3. same hour 24 h earlier, then 48 h earlier — weather is strongly diurnal
   (code 3);
4. hour-of-day profile of the available history, then nearest value (code 4).

Wind direction is imputed through its sine/cosine components so that 350° and
10° average to 0°, never 180°.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import (
    IMP_CLIMATOLOGY,
    IMP_INTERPOLATED,
    IMP_OBSERVED,
    IMP_SEASONAL,
    IMP_SECONDARY,
    IMPUTED_VARS,
    RAW_VALUE_COLUMNS,
    SOURCE_PRIORITY,
    VALID_RANGES,
)

MAX_INTERP_GAP_H = 3


# ---------------------------------------------------------------------------
# raw observations
# ---------------------------------------------------------------------------
def to_raw_rows(frames: list[pd.DataFrame], ingested_at: pd.Timestamp) -> pd.DataFrame:
    """Combine source frames into the wide raw-observation table."""
    usable = [f for f in frames if f is not None and len(f)]
    if not usable:
        return pd.DataFrame(columns=["obs_key", "source", "timestamp", "ingested_at", *RAW_VALUE_COLUMNS])
    raw = pd.concat(usable, ignore_index=True, sort=False)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True).dt.floor("h")
    for col in RAW_VALUE_COLUMNS:
        if col not in raw.columns:
            raw[col] = np.nan
        raw[col] = pd.to_numeric(raw[col], errors="coerce").astype(float)
    ing = pd.Timestamp(ingested_at)
    raw["ingested_at"] = ing.tz_localize("UTC") if ing.tzinfo is None else ing.tz_convert("UTC")
    raw["obs_key"] = raw["source"].astype(str) + "|" + raw["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    raw = raw.drop_duplicates(subset=["obs_key"], keep="last")
    return raw[["obs_key", "source", "timestamp", "ingested_at", *RAW_VALUE_COLUMNS]].reset_index(drop=True)


def sanitize(raw: pd.DataFrame) -> pd.DataFrame:
    """Set physically impossible values to NaN (bad sensor readings, API glitches)."""
    out = raw.copy()
    for col, (lo, hi) in VALID_RANGES.items():
        if col in out.columns:
            vals = pd.to_numeric(out[col], errors="coerce")
            out[col] = vals.where((vals >= lo) & (vals <= hi))
    return out


# ---------------------------------------------------------------------------
# fusion
# ---------------------------------------------------------------------------
def fuse(raw: pd.DataFrame, grid: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per hour of ``grid`` with fused values and source codes."""
    out = pd.DataFrame(index=grid)
    out.index.name = "timestamp"
    if raw is None or len(raw) == 0:
        for var in IMPUTED_VARS:
            out[var] = np.nan
            out[f"{var}_imp"] = np.nan
        out["aqi_openmeteo"] = np.nan
        out["aqi_station"] = np.nan
        return out

    clean = sanitize(raw)
    clean["timestamp"] = pd.to_datetime(clean["timestamp"], utc=True).dt.floor("h")
    if "ingested_at" in clean.columns:
        clean = clean.sort_values("ingested_at")
    clean = clean.drop_duplicates(subset=["source", "timestamp"], keep="last")

    for var in IMPUTED_VARS:
        values = pd.Series(np.nan, index=grid)
        codes = pd.Series(np.nan, index=grid)
        for rank, source in enumerate(SOURCE_PRIORITY.get(var, [])):
            sub = clean.loc[clean["source"] == source, ["timestamp", var]].dropna()
            if sub.empty:
                continue
            s = sub.set_index("timestamp")[var].reindex(grid)
            fill = values.isna() & s.notna()
            values[fill] = s[fill]
            codes[fill] = IMP_OBSERVED if rank == 0 else IMP_SECONDARY
        out[var] = values.to_numpy()
        out[f"{var}_imp"] = codes.to_numpy()

    def single(source: str, col: str) -> np.ndarray:
        sub = clean.loc[clean["source"] == source, ["timestamp", col]].dropna()
        if sub.empty:
            return np.full(len(grid), np.nan)
        return sub.set_index("timestamp")[col].reindex(grid).to_numpy()

    out["aqi_openmeteo"] = single("openmeteo_air", "us_aqi")
    out["aqi_station"] = single("aqicn", "station_aqi")

    # dew point can be derived from temperature and humidity when no source has it
    missing_dp = out["dew_point_c"].isna() & out["temperature_c"].notna() & out["humidity_pct"].notna()
    if missing_dp.any():
        out.loc[missing_dp, "dew_point_c"] = dew_point(out.loc[missing_dp, "temperature_c"], out.loc[missing_dp, "humidity_pct"])
        out.loc[missing_dp, "dew_point_c_imp"] = IMP_SECONDARY
    return out


def dew_point(temp_c: pd.Series, rh_pct: pd.Series) -> pd.Series:
    """Magnus formula."""
    a, b = 17.625, 243.04
    rh = np.clip(pd.to_numeric(rh_pct, errors="coerce"), 1, 100)
    t = pd.to_numeric(temp_c, errors="coerce")
    gamma = np.log(rh / 100.0) + a * t / (b + t)
    return b * gamma / (a - gamma)


def merge_previous(fused: pd.DataFrame, prev: pd.DataFrame | None) -> pd.DataFrame:
    """Fill hours that have no fresh raw data with the previously stored fused values."""
    if prev is None or len(prev) == 0:
        return fused
    p = prev.copy()
    p["timestamp"] = pd.to_datetime(p["timestamp"], utc=True)
    p = p.drop_duplicates(subset=["timestamp"], keep="last").set_index("timestamp").reindex(fused.index)
    out = fused.copy()
    for var in IMPUTED_VARS:
        if var not in p.columns:
            continue
        need = out[var].isna() & p[var].notna()
        if need.any():
            out.loc[need, var] = p.loc[need, var]
            imp_col = f"{var}_imp"
            prev_codes = p[imp_col] if imp_col in p.columns else pd.Series(IMP_OBSERVED, index=p.index)
            out.loc[need, imp_col] = prev_codes[need].where(prev_codes[need] >= 0, IMP_OBSERVED)
    for col in ("aqi_openmeteo", "aqi_station"):
        if col in p.columns:
            need = out[col].isna() & p[col].notna()
            out.loc[need, col] = p.loc[need, col]
    return out


# ---------------------------------------------------------------------------
# imputation
# ---------------------------------------------------------------------------
def _gap_lengths(mask: pd.Series) -> pd.Series:
    """Length of the run of True values each position belongs to (0 where False)."""
    m = mask.to_numpy(dtype=bool)
    lengths = np.zeros(len(m), dtype=int)
    i = 0
    n = len(m)
    while i < n:
        if m[i]:
            j = i
            while j < n and m[j]:
                j += 1
            lengths[i:j] = j - i
            i = j
        else:
            i += 1
    return pd.Series(lengths, index=mask.index)


def impute_series(values: pd.Series, codes: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Impute one hourly series (index must be a complete hourly grid)."""
    s = values.astype(float).copy()
    c = codes.astype(float).copy()
    if s.notna().sum() == 0:
        return s, c

    # 1) short gaps: linear interpolation in time, only for gaps <= 3 h inside the data
    missing = s.isna()
    if missing.any():
        gaps = _gap_lengths(missing)
        interp = s.interpolate(method="time", limit_area="inside")
        use = missing & (gaps <= MAX_INTERP_GAP_H) & interp.notna()
        s[use] = interp[use]
        c[use] = IMP_INTERPOLATED

    # 2) same hour on previous days
    for lag in (24, 48):
        missing = s.isna()
        if not missing.any():
            break
        lagged = s.shift(lag)
        use = missing & lagged.notna()
        s[use] = lagged[use]
        c[use] = IMP_SEASONAL

    # 3) hour-of-day profile, then nearest value
    missing = s.isna()
    if missing.any():
        hours = s.index.hour
        profile = s.groupby(hours).median()
        filled = pd.Series(hours, index=s.index).map(profile)
        use = missing & filled.notna()
        s[use] = filled[use]
        c[use] = IMP_CLIMATOLOGY
        missing = s.isna()
        if missing.any():
            nearest = s.ffill().bfill()
            s[missing] = nearest[missing]
            c[missing] = IMP_CLIMATOLOGY
    return s, c


def impute(fused: pd.DataFrame) -> pd.DataFrame:
    out = fused.copy()
    for var in IMPUTED_VARS:
        if var == "wind_dir_deg":
            continue
        out[var], out[f"{var}_imp"] = impute_series(out[var], out[f"{var}_imp"])

    # wind direction through sin/cos components
    rad = np.deg2rad(out["wind_dir_deg"])
    codes = out["wind_dir_deg_imp"]
    sin_s, sin_c = impute_series(pd.Series(np.sin(rad), index=out.index), codes)
    cos_s, _ = impute_series(pd.Series(np.cos(rad), index=out.index), codes)
    direction = (np.rad2deg(np.arctan2(sin_s, cos_s)) + 360.0) % 360.0
    out["wind_dir_deg"] = direction
    out["wind_dir_deg_imp"] = sin_c

    for var in IMPUTED_VARS:
        lo, hi = VALID_RANGES[var]
        out[var] = out[var].clip(lo, hi)
    return out
