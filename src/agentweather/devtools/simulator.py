"""Offline API simulator for tests and local demos.

Generates a deterministic, realistic Islamabad-like hourly climate (seasonal
and diurnal cycles, smooth weather systems, rain episodes, winter smog) and
answers requests with payloads in the exact JSON formats of Open-Meteo,
OpenWeather and AQICN. Install it with ``install(clock)``; every source module
then talks to the simulator instead of the network.

Never used in production: the CLI only enables it with ``--simulate`` and the
local store.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from ..sources import aqicn, openmeteo, openweather
from ..sources.http import SourceError

LOCAL_OFFSET_H = 5  # Asia/Karachi, no DST


def _smooth_noise(hours: np.ndarray, seed: int, periods=(11, 29, 61, 131, 307), amp: float = 1.0) -> np.ndarray:
    """Deterministic smooth noise: sum of sinusoids with seeded phases (same value for the same hour)."""
    rng = np.random.default_rng(seed)
    out = np.zeros_like(hours, dtype=float)
    for p in periods:
        phase = rng.uniform(0, 2 * np.pi)
        weight = rng.uniform(0.5, 1.0)
        out += weight * np.sin(2 * np.pi * hours / p + phase)
    return amp * out / np.sqrt(len(periods) / 2)


def _hash_noise(hours: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic white noise per hour."""
    x = (hours.astype(np.int64) * 2654435761 + seed * 97531) % 2**32
    return ((x / 2**32) - 0.5) * 2.0


def climate(timestamps: pd.DatetimeIndex) -> pd.DataFrame:
    """Ground-truth hourly state for the given UTC hours."""
    ts = pd.DatetimeIndex(timestamps)
    h = ((ts - pd.Timestamp("2020-01-01", tz="UTC")) // pd.Timedelta(hours=1)).to_numpy(dtype=float)
    local = ts + pd.Timedelta(hours=LOCAL_OFFSET_H)
    hour = local.hour.to_numpy(dtype=float)
    doy = local.dayofyear.to_numpy(dtype=float)
    season = np.cos(2 * np.pi * (doy - 15) / 365.25)  # +1 mid-Jan, -1 mid-Jul
    monsoon = np.exp(-(((doy - 210) / 25.0) ** 2))  # peak late July

    diurnal = np.sin(2 * np.pi * (hour - 9) / 24)  # max ~15:00 local
    temp = 21.0 - 11.0 * season + 6.0 * diurnal + 2.5 * _smooth_noise(h, 1, periods=(37, 83, 151, 251))
    temp += 0.4 * _hash_noise(h, 2)

    rain_drive = _smooth_noise(h, 3, periods=(7, 19, 43, 97)) + 1.6 * monsoon + 0.3 * (season > 0.5)
    precip = np.clip(rain_drive - 1.45, 0, None) * 6.0
    precip = np.where(precip < 0.05, 0.0, precip)

    hum = 55.0 + 18.0 * monsoon - 15.0 * diurnal + 6.0 * _smooth_noise(h, 4) + 25.0 * np.tanh(precip)
    hum = np.clip(hum + 1.5 * _hash_noise(h, 5), 8, 100)
    dew = temp - (100 - hum) / 5.0

    wind_speed = np.clip(2.2 + 1.2 * diurnal + 1.0 * _smooth_noise(h, 6) + 1.5 * np.tanh(precip) + 0.3 * _hash_noise(h, 7), 0.0, None)
    wind_dir = (200 + 120 * _smooth_noise(h, 8, periods=(23, 71, 173))) % 360
    gust = wind_speed * 1.6 + 0.5
    pressure = 1013 + 9 * season - 1.5 * diurnal + 4 * _smooth_noise(h, 9) - 3 * np.tanh(precip)
    cloud = np.clip(30 + 40 * _smooth_noise(h, 10) + 50 * np.tanh(precip) + 20 * monsoon, 0, 100)

    sun = np.clip(np.sin(np.pi * (hour - 6) / 12), 0, None)
    uv_max = 7.5 - 3.5 * season
    uv = np.round(uv_max * sun * (1 - 0.6 * cloud / 100), 2)

    smog = np.clip(season, 0, None)
    traffic = np.exp(-(((hour - 9) / 2.5) ** 2)) + np.exp(-(((hour - 20) / 3.0) ** 2))
    pm25 = 25 + 70 * smog + 15 * traffic + 12 * _smooth_noise(h, 11) - 20 * np.tanh(precip) - 2 * (wind_speed - 2)
    pm25 = np.clip(pm25 + 3 * _hash_noise(h, 12), 3, None)
    pm10 = pm25 * 1.7 + 10 + 5 * _hash_noise(h, 13)
    ozone = np.clip(40 + 45 * sun * (1 - smog * 0.5) + 10 * _smooth_noise(h, 14), 2, None)
    no2 = np.clip(15 + 25 * traffic + 10 * smog + 4 * _hash_noise(h, 15), 1, None)
    so2 = np.clip(6 + 4 * smog + 2 * _hash_noise(h, 16), 0.5, None)
    co = np.clip(350 + 500 * smog + 250 * traffic + 60 * _hash_noise(h, 17), 100, None)

    return pd.DataFrame({
        "timestamp": ts, "temperature_c": temp, "humidity_pct": hum, "dew_point_c": dew,
        "precipitation_mm": np.round(precip, 2), "wind_speed_ms": wind_speed, "wind_dir_deg": wind_dir,
        "wind_gust_ms": gust, "pressure_hpa": pressure, "cloud_cover_pct": cloud, "uv_index": uv,
        "pm2_5": pm25, "pm10": pm10, "ozone": ozone, "no2": no2, "so2": so2, "co": co,
    })


@dataclass
class SimulatedAPIs:
    """Callable replacement for ``get_json`` with a controllable clock and fault injection."""

    now: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    fail_sources: set[str] = field(default_factory=set)  # e.g. {"aqicn"} to simulate an outage
    calls: list[str] = field(default_factory=list)
    # additive shifts applied to hours at or after ``offsets_after`` (e.g. a smog episode to trigger drift)
    offsets: dict[str, float] = field(default_factory=dict)
    offsets_after: pd.Timestamp | None = None

    def _truth(self, idx: pd.DatetimeIndex) -> pd.DataFrame:
        truth = climate(idx)
        if self.offsets and self.offsets_after is not None:
            after = truth["timestamp"] >= pd.Timestamp(self.offsets_after)
            for col, delta in self.offsets.items():
                truth.loc[after, col] = truth.loc[after, col] + delta
        return truth

    def __call__(self, url: str, params: dict | None = None, timeout: float = 30.0):
        params = dict(params or {})
        host = urlparse(url).netloc
        path = urlparse(url).path
        self.calls.append(f"{host}{path}")
        now = pd.Timestamp(self.now).tz_convert("UTC") if pd.Timestamp(self.now).tzinfo else pd.Timestamp(self.now, tz="UTC")

        if "open-meteo.com" in host:
            name = "openmeteo_air" if "air-quality" in host else "openmeteo_weather"
            self._maybe_fail(name)
            return self._openmeteo(host, params, now)
        if "openweathermap.org" in host:
            if path.endswith("/weather"):
                self._maybe_fail("openweather_current")
                return self._owm_current(now)
            self._maybe_fail("openweather_air")
            if path.endswith("/history"):
                return self._owm_air(pd.Timestamp(int(params["start"]), unit="s", tz="UTC"),
                                     pd.Timestamp(int(params["end"]), unit="s", tz="UTC"), now)
            return self._owm_air(now.floor("h"), now.floor("h"), now)
        if "waqi.info" in host:
            self._maybe_fail("aqicn")
            return self._aqicn(now)
        raise SourceError(f"simulator: unknown url {url}")

    def _maybe_fail(self, name: str) -> None:
        if name in self.fail_sources:
            raise SourceError(f"HTTP 503 from simulated {name}: Service Unavailable")

    # ---------------------------------------------------------- open-meteo
    def _openmeteo(self, host: str, params: dict, now: pd.Timestamp) -> dict:
        if "start_date" in params:
            start = pd.Timestamp(params["start_date"], tz="UTC")
            end = pd.Timestamp(params["end_date"], tz="UTC") + pd.Timedelta(hours=23)
            end = min(end, now.floor("h"))  # the archive has nothing in the future
        else:
            today = now.normalize()
            start = today - pd.Timedelta(days=int(params.get("past_days", 0)))
            end = today + pd.Timedelta(days=int(params.get("forecast_days", 1))) - pd.Timedelta(hours=1)
        idx = pd.date_range(start, end, freq="h")
        truth = self._truth(idx)
        mapping = openmeteo.AIR_HOURLY if "air-quality" in host else openmeteo.WEATHER_HOURLY
        hourly: dict = {"time": [int(t.timestamp()) for t in idx]}
        for api_name, col in mapping.items():
            if col == "us_aqi":
                from ..aqi import epa_aqi_from_concentrations

                vals = epa_aqi_from_concentrations(truth).to_numpy()
            else:
                vals = truth[col].to_numpy()
                if "air-quality" in host and col != "uv_index":
                    vals = vals * 1.08  # CAMS reads a little higher than OpenWeather
            hourly[api_name] = [None if not np.isfinite(v) else round(float(v), 2) for v in vals]
        return {"latitude": params.get("latitude"), "longitude": params.get("longitude"), "utc_offset_seconds": 0,
                "timezone": "GMT", "hourly": hourly}

    # --------------------------------------------------------- openweather
    def _owm_current(self, now: pd.Timestamp) -> dict:
        obs_time = now - pd.Timedelta(minutes=12)
        row = self._truth(pd.DatetimeIndex([obs_time.floor("h")])).iloc[0]
        payload = {
            "main": {"temp": round(row.temperature_c + 0.4, 2), "humidity": int(round(row.humidity_pct)),
                     "pressure": int(round(row.pressure_hpa))},
            "wind": {"speed": round(row.wind_speed_ms, 2), "deg": int(row.wind_dir_deg), "gust": round(row.wind_gust_ms, 2)},
            "clouds": {"all": int(row.cloud_cover_pct)},
            "dt": int(obs_time.timestamp()),
            "name": "Islamabad",
            "cod": 200,
        }
        if row.precipitation_mm > 0:
            payload["rain"] = {"1h": round(row.precipitation_mm, 2)}
        return payload

    def _owm_air(self, start: pd.Timestamp, end: pd.Timestamp, now: pd.Timestamp) -> dict:
        end = min(end, now.floor("h"))
        idx = pd.date_range(start.floor("h"), end, freq="h")
        truth = self._truth(idx)
        items = []
        for _, r in truth.iterrows():
            items.append({
                "main": {"aqi": 3},
                "components": {"co": round(r.co, 2), "no": 0.1, "no2": round(r.no2, 2), "o3": round(r.ozone, 2),
                               "so2": round(r.so2, 2), "pm2_5": round(r.pm2_5, 2), "pm10": round(r.pm10, 2), "nh3": 1.0},
                "dt": int(r.timestamp.timestamp()),
            })
        return {"coord": {"lon": 73.05, "lat": 33.68}, "list": items}

    # -------------------------------------------------------------- aqicn
    def _aqicn(self, now: pd.Timestamp) -> dict:
        obs = now.floor("h") - pd.Timedelta(hours=1)
        from ..aqi import epa_aqi_from_concentrations

        window = self._truth(pd.date_range(obs - pd.Timedelta(hours=30), obs, freq="h"))
        aqi_val = float(epa_aqi_from_concentrations(window).iloc[-1]) + 6
        row = window.iloc[-1]
        local = obs + pd.Timedelta(hours=LOCAL_OFFSET_H)
        return {
            "status": "ok",
            "data": {
                "aqi": int(round(aqi_val)),
                "idx": 8669,
                "city": {"name": "Islamabad", "geo": [33.68, 73.05]},
                "dominentpol": "pm25",
                "iaqi": {"t": {"v": round(row.temperature_c, 1)}, "h": {"v": round(row.humidity_pct, 1)},
                         "w": {"v": round(row.wind_speed_ms, 1)}, "p": {"v": round(row.pressure_hpa, 1)},
                         "pm25": {"v": int(round(aqi_val))}},
                "time": {"s": local.strftime("%Y-%m-%d %H:%M:%S"), "tz": "+05:00", "v": int(local.timestamp()),
                         "iso": local.strftime("%Y-%m-%dT%H:%M:%S") + "+05:00"},
            },
        }


def install(sim: SimulatedAPIs) -> SimulatedAPIs:
    """Route all source modules through the simulator."""
    for module in (openmeteo, openweather, aqicn):
        module.get_json = sim  # type: ignore[attr-defined]
    return sim


def uninstall() -> None:
    from ..sources import http

    for module in (openmeteo, openweather, aqicn):
        module.get_json = http.get_json  # type: ignore[attr-defined]


__all__ = ["SimulatedAPIs", "install", "uninstall", "climate", "date"]
