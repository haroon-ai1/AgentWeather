import numpy as np
import pandas as pd

from agentweather.agents.rules import evaluate_rules, heat_index_c
from agentweather.aqi import PM25, aqi_category, epa_aqi_from_concentrations, sub_index


def test_pm25_breakpoints_2024():
    vals = np.array([0.0, 9.0, 9.1, 35.4, 35.5, 55.4, 55.5, 125.4, 225.5, 1000.0, np.nan])
    idx = sub_index(vals, PM25, 1)
    assert list(idx[:-1]) == [0, 50, 51, 100, 101, 150, 151, 200, 301, 500]
    assert np.isnan(idx[-1])


def test_aqi_uses_24h_mean_and_max_of_pollutants():
    n = 30
    df = pd.DataFrame({"pm2_5": [40.0] * n, "pm10": [10.0] * n, "ozone": [20.0] * n,
                       "no2": [5.0] * n, "so2": [2.0] * n, "co": [300.0] * n})
    aqi = epa_aqi_from_concentrations(df)
    assert aqi.iloc[:17].isna().all()  # needs 18 h for the 24-h PM mean
    assert aqi.iloc[-1] == sub_index(np.array([40.0]), PM25, 1)[0] == 112
    assert aqi_category(112) == "Unhealthy for Sensitive Groups"


def test_heat_index_reasonable():
    hi = heat_index_c(pd.Series([35.0, 20.0]), pd.Series([60.0, 50.0]))
    assert 44 < hi.iloc[0] < 47  # NOAA table: 95 °F / 60 % ≈ 114 °F
    assert abs(hi.iloc[1] - 20.0) < 1.5


def _forecast(**overrides):
    t = pd.date_range("2026-07-01 00:00", periods=24, freq="h", tz="UTC")
    base = {"target_time": t, "aqi": 40.0, "temperature_c": 25.0, "precipitation_mm": 0.0, "rain_probability": 5.0,
            "humidity_pct": 50.0, "uv_index": 2.0, "wind_speed_ms": 2.0, "wind_dir_deg": 90.0}
    base.update(overrides)
    return pd.DataFrame(base)


def test_no_alerts_on_calm_day():
    assert evaluate_rules(_forecast(), "Asia/Karachi") == []


def test_aqi_unhealthy_alerts_all_audiences_with_highest_level_only():
    aqi = np.full(24, 60.0)
    aqi[10:14] = 180
    alerts = evaluate_rules(_forecast(aqi=aqi), "Asia/Karachi")
    keys = {a["alert_key"] for a in alerts}
    assert keys == {"aqi_unhealthy:warning:general_public", "aqi_unhealthy:warning:sensitive_groups",
                    "aqi_unhealthy:warning:outdoor_workers"}
    a = alerts[0]
    assert a["value"] == 180 and a["window_end"] - a["window_start"] == pd.Timedelta(hours=4)
    assert "Unhealthy" in a["message"]


def test_uv_and_wind_rules():
    uv = np.zeros(24)
    uv[8] = 7.0
    wind = np.full(24, 3.0)
    wind[20] = 12.0
    alerts = evaluate_rules(_forecast(uv_index=uv, wind_speed_ms=wind), "Asia/Karachi")
    rules = {(a["rule"], a["audience"]) for a in alerts}
    assert ("uv_high", "outdoor_workers") in rules and ("uv_high", "sensitive_groups") in rules
    assert ("uv_high", "general_public") not in rules
    assert ("wind_strong", "outdoor_workers") in rules


def test_flood_rule_uses_24h_total():
    rain = np.full(24, 2.2)  # 52.8 mm in 24 h, never heavy in a single hour
    alerts = evaluate_rules(_forecast(precipitation_mm=rain, rain_probability=90.0), "Asia/Karachi")
    assert any(a["rule"] == "rain_flood" and a["level"] == "danger" for a in alerts)
