"""US EPA Air Quality Index from pollutant concentrations.

Uses EPA breakpoints (PM2.5 table as revised in 2024) and EPA averaging windows:
24-h mean for PM2.5/PM10, 8-h mean for O3/CO, 1-h for NO2/SO2. Concentrations
come in µg/m³ (OpenWeather / Open-Meteo units) and gases are converted to
ppb/ppm at 25 °C and 1 atm.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# (C_low, C_high, I_low, I_high)
PM25 = [(0.0, 9.0, 0, 50), (9.1, 35.4, 51, 100), (35.5, 55.4, 101, 150), (55.5, 125.4, 151, 200),
        (125.5, 225.4, 201, 300), (225.5, 325.4, 301, 500)]
PM10 = [(0, 54, 0, 50), (55, 154, 51, 100), (155, 254, 101, 150), (255, 354, 151, 200),
        (355, 424, 201, 300), (425, 604, 301, 500)]
O3_8H_PPM = [(0.000, 0.054, 0, 50), (0.055, 0.070, 51, 100), (0.071, 0.085, 101, 150),
             (0.086, 0.105, 151, 200), (0.106, 0.200, 201, 300)]
O3_1H_PPM = [(0.125, 0.164, 101, 150), (0.165, 0.204, 151, 200), (0.205, 0.404, 201, 300),
             (0.405, 0.604, 301, 500)]
NO2_1H_PPB = [(0, 53, 0, 50), (54, 100, 51, 100), (101, 360, 101, 150), (361, 649, 151, 200),
              (650, 1249, 201, 300), (1250, 2049, 301, 500)]
SO2_1H_PPB = [(0, 35, 0, 50), (36, 75, 51, 100), (76, 185, 101, 150), (186, 304, 151, 200),
              (305, 604, 201, 300), (605, 1004, 301, 500)]
CO_8H_PPM = [(0.0, 4.4, 0, 50), (4.5, 9.4, 51, 100), (9.5, 12.4, 101, 150), (12.5, 15.4, 151, 200),
             (15.5, 30.4, 201, 300), (30.5, 50.4, 301, 500)]

MOLAR_VOLUME = 24.45  # litres/mol at 25 °C, 1 atm
MW = {"ozone": 48.00, "no2": 46.01, "so2": 64.07, "co": 28.01}

CATEGORIES = [
    (50, "Good"),
    (100, "Moderate"),
    (150, "Unhealthy for Sensitive Groups"),
    (200, "Unhealthy"),
    (300, "Very Unhealthy"),
    (np.inf, "Hazardous"),
]


def ugm3_to_ppb(values: np.ndarray, pollutant: str) -> np.ndarray:
    return np.asarray(values, dtype=float) * MOLAR_VOLUME / MW[pollutant]


def _truncate(values: np.ndarray, decimals: int) -> np.ndarray:
    factor = 10.0**decimals
    return np.floor(np.asarray(values, dtype=float) * factor + 1e-9) / factor


def sub_index(conc: np.ndarray | pd.Series, table: list[tuple], decimals: int) -> np.ndarray:
    """Piecewise-linear EPA index for one pollutant (NaN-safe, capped at 500)."""
    c = _truncate(np.asarray(conc, dtype=float), decimals)
    out = np.full(c.shape, np.nan)
    lows = np.array([row[0] for row in table])
    valid = np.isfinite(c) & (c >= 0)
    if not valid.any():
        return out
    idx = np.clip(np.searchsorted(lows, c[valid], side="right") - 1, 0, len(table) - 1)
    c_lo = np.array([table[i][0] for i in idx])
    c_hi = np.array([table[i][1] for i in idx])
    i_lo = np.array([table[i][2] for i in idx])
    i_hi = np.array([table[i][3] for i in idx])
    cv = np.minimum(c[valid], c_hi)  # above the top breakpoint the index is capped
    out[valid] = np.round((i_hi - i_lo) / (c_hi - c_lo) * (cv - c_lo) + i_lo)
    if table[0][0] > 0:  # tables like O3 1-h start above zero: undefined below
        out[valid & (c < table[0][0])] = np.nan
    return out


def epa_aqi_from_concentrations(df: pd.DataFrame) -> pd.Series:
    """AQI series for an hourly, time-ordered frame with pollutant columns in µg/m³.

    Expects columns pm2_5, pm10, ozone, no2, so2, co (missing columns are ignored).
    """
    n = len(df)
    if n == 0:
        return pd.Series(dtype=float, index=df.index)
    subs = []

    def col(name: str) -> pd.Series:
        return pd.to_numeric(df[name], errors="coerce") if name in df.columns else pd.Series(np.nan, index=df.index)

    pm25_24 = col("pm2_5").rolling(24, min_periods=18).mean()
    pm10_24 = col("pm10").rolling(24, min_periods=18).mean()
    subs.append(sub_index(pm25_24, PM25, 1))
    subs.append(sub_index(pm10_24, PM10, 0))

    o3_ppm_1h = ugm3_to_ppb(col("ozone"), "ozone") / 1000.0
    o3_ppm_8h = pd.Series(o3_ppm_1h, index=df.index).rolling(8, min_periods=6).mean().to_numpy()
    o3_8 = sub_index(o3_ppm_8h, O3_8H_PPM, 3)
    o3_8[np.isfinite(o3_ppm_8h) & (_truncate(o3_ppm_8h, 3) > 0.200)] = np.nan
    o3_1 = sub_index(o3_ppm_1h, O3_1H_PPM, 3)
    subs.append(np.fmax(o3_8, o3_1))

    subs.append(sub_index(ugm3_to_ppb(col("no2"), "no2"), NO2_1H_PPB, 0))
    subs.append(sub_index(ugm3_to_ppb(col("so2"), "so2"), SO2_1H_PPB, 0))
    co_ppm_8h = pd.Series(ugm3_to_ppb(col("co"), "co") / 1000.0, index=df.index).rolling(8, min_periods=6).mean()
    subs.append(sub_index(co_ppm_8h, CO_8H_PPM, 1))

    stacked = np.vstack(subs)
    with np.errstate(all="ignore"):
        all_nan = np.all(~np.isfinite(stacked), axis=0)
        aqi = np.nanmax(np.where(np.isfinite(stacked), stacked, -np.inf), axis=0)
    aqi = np.where(all_nan, np.nan, aqi)
    # particulate matter drives the AQI almost everywhere; without a PM sub-index the
    # gas-only value would badly understate it, so report "unknown" instead
    no_pm = ~np.isfinite(stacked[0]) & ~np.isfinite(stacked[1])
    aqi = np.where(no_pm, np.nan, aqi)
    return pd.Series(aqi, index=df.index, dtype=float)


def aqi_category(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "Unknown"
    for upper, name in CATEGORIES:
        if value <= upper:
            return name
    return "Hazardous"
