"""Definitions of observed variables, forecast targets and the six public metrics."""

from __future__ import annotations

from dataclasses import dataclass

# --------------------------------------------------------------------------
# Observed (base) variables kept for every hour after fusion and imputation.
# --------------------------------------------------------------------------
WEATHER_VARS = [
    "temperature_c",
    "humidity_pct",
    "precipitation_mm",
    "wind_speed_ms",
    "wind_dir_deg",
    "wind_gust_ms",
    "pressure_hpa",
    "cloud_cover_pct",
    "dew_point_c",
    "uv_index",
]
POLLUTANT_VARS = ["pm2_5", "pm10", "ozone", "no2", "so2", "co"]
# Columns that a raw observation row may carry (wide format, NaN when the
# source does not provide the variable).
RAW_VALUE_COLUMNS = WEATHER_VARS + POLLUTANT_VARS + ["us_aqi", "station_aqi"]

# Variables that get an imputation-method column ("<var>_imp").
IMPUTED_VARS = WEATHER_VARS + POLLUTANT_VARS

# Imputation method codes stored in "<var>_imp" columns.
IMP_OBSERVED = 0  # value from the primary source
IMP_SECONDARY = 1  # value from a lower-priority source
IMP_INTERPOLATED = 2  # short gap (<= 3 h) linearly interpolated
IMP_SEASONAL = 3  # filled from the same hour 24/48 h earlier
IMP_CLIMATOLOGY = 4  # filled from hour-of-day profile / nearest value
IMP_LABELS = {
    IMP_OBSERVED: "observed (primary source)",
    IMP_SECONDARY: "secondary source",
    IMP_INTERPOLATED: "linear interpolation",
    IMP_SEASONAL: "same hour previous day",
    IMP_CLIMATOLOGY: "hour-of-day profile",
}

# Source priority per variable: first available source wins. The first source must exist for the whole
# training history AND live, otherwise models are trained on one source and fed with another.
SOURCE_PRIORITY: dict[str, list[str]] = {
    "temperature_c": ["openmeteo_weather", "openweather_current", "aqicn"],
    "humidity_pct": ["openmeteo_weather", "openweather_current", "aqicn"],
    "precipitation_mm": ["openmeteo_weather", "openweather_current"],
    "wind_speed_ms": ["openmeteo_weather", "openweather_current", "aqicn"],
    "wind_dir_deg": ["openmeteo_weather", "openweather_current"],
    "wind_gust_ms": ["openmeteo_weather", "openweather_current"],
    "pressure_hpa": ["openmeteo_weather", "openweather_current", "aqicn"],
    "cloud_cover_pct": ["openmeteo_weather", "openweather_current"],
    "dew_point_c": ["openmeteo_weather", "aqicn"],
    "uv_index": ["openmeteo_air", "openmeteo_weather"],
    "pm2_5": ["openmeteo_air", "openweather_air"],
    "pm10": ["openmeteo_air", "openweather_air"],
    "ozone": ["openmeteo_air", "openweather_air"],
    "no2": ["openmeteo_air", "openweather_air"],
    "so2": ["openmeteo_air", "openweather_air"],
    "co": ["openmeteo_air", "openweather_air"],
}

# Physical plausibility ranges. Values outside are treated as missing.
VALID_RANGES: dict[str, tuple[float, float]] = {
    "temperature_c": (-40.0, 60.0),
    "humidity_pct": (0.0, 100.0),
    "precipitation_mm": (0.0, 300.0),
    "wind_speed_ms": (0.0, 75.0),
    "wind_dir_deg": (0.0, 360.0),
    "wind_gust_ms": (0.0, 100.0),
    "pressure_hpa": (850.0, 1090.0),
    "cloud_cover_pct": (0.0, 100.0),
    "dew_point_c": (-60.0, 40.0),
    "uv_index": (0.0, 20.0),
    "pm2_5": (0.0, 2000.0),
    "pm10": (0.0, 3000.0),
    "ozone": (0.0, 1500.0),
    "no2": (0.0, 2000.0),
    "so2": (0.0, 3000.0),
    "co": (0.0, 60000.0),
    "us_aqi": (0.0, 999.0),
    "station_aqi": (0.0, 999.0),
}

# Variables that receive rolling / rate-of-change features.
DERIVED_SOURCE_VARS = [
    "aqi",
    "pm2_5",
    "pm10",
    "temperature_c",
    "humidity_pct",
    "precipitation_mm",
    "wind_speed_ms",
    "wind_u",
    "wind_v",
    "pressure_hpa",
    "cloud_cover_pct",
    "dew_point_c",
    "uv_index",
]

HORIZON_HOURS = 24


@dataclass(frozen=True)
class TargetSpec:
    name: str  # model / registry name suffix
    base: str  # observed column the target is shifted from
    kind: str  # "regression" or "classification"
    label: str
    unit: str
    clip: tuple[float, float]

    @property
    def column(self) -> str:
        return f"target_{self.name}"

    @property
    def is_classification(self) -> bool:
        return self.kind == "classification"


TARGETS: dict[str, TargetSpec] = {
    t.name: t
    for t in [
        TargetSpec("aqi", "aqi", "regression", "Air Quality Index", "US AQI", (0.0, 500.0)),
        TargetSpec("temperature_c", "temperature_c", "regression", "Temperature", "°C", (-40.0, 60.0)),
        TargetSpec("precipitation_mm", "precipitation_mm", "regression", "Precipitation", "mm", (0.0, 300.0)),
        TargetSpec("rain", "precipitation_mm", "classification", "Rain probability", "%", (0.0, 1.0)),
        TargetSpec("humidity_pct", "humidity_pct", "regression", "Humidity", "%", (0.0, 100.0)),
        TargetSpec("uv_index", "uv_index", "regression", "UV Index", "index", (0.0, 20.0)),
        TargetSpec("wind_speed_ms", "wind_speed_ms", "regression", "Wind speed", "m/s", (0.0, 75.0)),
        TargetSpec("wind_u", "wind_u", "regression", "Wind east-west component", "m/s", (-75.0, 75.0)),
        TargetSpec("wind_v", "wind_v", "regression", "Wind north-south component", "m/s", (-75.0, 75.0)),
    ]
}
TARGET_NAMES = list(TARGETS)
TARGET_COLUMNS = [t.column for t in TARGETS.values()]

# Precipitation (mm per hour) at or above this counts as a rainy hour.
RAIN_THRESHOLD_MM = 0.1

# The six public metrics shown on the dashboard and checked by the Alert Agent.
PUBLIC_METRICS = {
    "aqi": "Air Quality Index (US EPA)",
    "temperature": "Temperature (°C)",
    "precipitation": "Precipitation (mm and rain probability)",
    "humidity": "Humidity (%)",
    "uv_index": "UV Index",
    "wind": "Wind (speed and direction)",
}

# Forecast ledger metric names (what the Forecast Agent writes per target time).
LEDGER_METRICS = [
    "aqi",
    "temperature_c",
    "precipitation_mm",
    "rain_probability",
    "humidity_pct",
    "uv_index",
    "wind_speed_ms",
    "wind_dir_deg",
]
LEDGER_UNITS = {
    "aqi": "US AQI",
    "temperature_c": "°C",
    "precipitation_mm": "mm/h",
    "rain_probability": "%",
    "humidity_pct": "%",
    "uv_index": "index",
    "wind_speed_ms": "m/s",
    "wind_dir_deg": "°",
}
# Which observed column a ledger metric is checked against for model drift.
LEDGER_ACTUAL_COLUMN = {
    "aqi": "aqi",
    "temperature_c": "temperature_c",
    "precipitation_mm": "precipitation_mm",
    "rain_probability": "rain_observed",
    "humidity_pct": "humidity_pct",
    "uv_index": "uv_index",
    "wind_speed_ms": "wind_speed_ms",
    "wind_dir_deg": "wind_dir_deg",
}
# Which registry target a ledger metric's validation error comes from.
LEDGER_TO_TARGET = {
    "aqi": "aqi",
    "temperature_c": "temperature_c",
    "precipitation_mm": "precipitation_mm",
    "rain_probability": "rain",
    "humidity_pct": "humidity_pct",
    "uv_index": "uv_index",
    "wind_speed_ms": "wind_speed_ms",
    "wind_dir_deg": None,  # direction error is angular, checked separately
}

COMPASS_16 = [
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
]


def compass(deg: float) -> str:
    """Convert a wind direction in degrees (coming FROM) to a 16-point label."""
    if deg is None or deg != deg:  # NaN check
        return "n/a"
    return COMPASS_16[int(((deg % 360) + 11.25) // 22.5) % 16]
