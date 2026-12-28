import numpy as np
import pandas as pd

from agentweather.features import build_feature_frame, model_feature_columns, wind_components, wind_direction_from_uv
from agentweather.fusion import fuse, impute, to_raw_rows
from agentweather.metrics import (IMP_INTERPOLATED, IMP_OBSERVED, IMP_SEASONAL, IMP_SECONDARY, TARGET_COLUMNS)


def _raw(source, times, **values):
    df = pd.DataFrame({"timestamp": times, "source": source})
    for k, v in values.items():
        df[k] = v
    return df


def test_source_priority_and_secondary_fill():
    t = pd.date_range("2026-01-01", periods=4, freq="h", tz="UTC")
    om = _raw("openmeteo_weather", t[:3], temperature_c=[10.0, 11.0, 12.0])
    ow = _raw("openweather_current", t, temperature_c=[99.0, 99.0, 99.0, 13.0])
    raw = to_raw_rows([om, ow], pd.Timestamp("2026-01-02", tz="UTC"))
    fused = fuse(raw, t)
    assert list(fused["temperature_c"]) == [10.0, 11.0, 12.0, 13.0]
    assert list(fused["temperature_c_imp"]) == [IMP_OBSERVED] * 3 + [IMP_SECONDARY]


def test_out_of_range_values_dropped_and_imputation_methods():
    t = pd.date_range("2026-01-01", periods=72, freq="h", tz="UTC")
    temp = 10 + 5 * np.sin(np.arange(72) * 2 * np.pi / 24)
    temp[30:32] = np.nan  # short gap → interpolation
    temp[50:60] = np.nan  # long gap → same hour previous day
    temp[5] = 500.0  # impossible → dropped then interpolated
    raw = to_raw_rows([_raw("openmeteo_weather", t, temperature_c=temp)], t[-1])
    out = impute(fuse(raw, t))
    assert out["temperature_c"].notna().all()
    assert out.loc[t[5], "temperature_c_imp"] == IMP_INTERPOLATED
    assert out.loc[t[30], "temperature_c_imp"] == IMP_INTERPOLATED
    assert out.loc[t[55], "temperature_c_imp"] == IMP_SEASONAL
    assert abs(out.loc[t[55], "temperature_c"] - out.loc[t[31], "temperature_c"]) < 1e-9  # 24 h earlier


def test_wind_direction_interpolates_on_the_circle():
    t = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")
    raw = to_raw_rows([_raw("openmeteo_weather", t[[0, 2]], wind_dir_deg=[350.0, 10.0], wind_speed_ms=[3.0, 3.0])], t[-1])
    out = impute(fuse(raw, t))
    d = out["wind_dir_deg"].iloc[1]
    assert min(d, 360 - d) < 1.0  # north, not 180°


def test_wind_components_roundtrip():
    speed = pd.Series([5.0, 5.0, 5.0])
    deg = pd.Series([0.0, 90.0, 225.0])
    u, v = wind_components(speed, deg)
    assert np.allclose(wind_direction_from_uv(u, v), deg)
    assert v.iloc[0] < 0  # northerly wind blows southward


def test_targets_are_exactly_24h_ahead_and_schema_is_stable(sim, settings):
    from agentweather.sources import openmeteo, openweather

    end = pd.Timestamp("2026-12-01 10:00", tz="UTC")
    start = end - pd.Timedelta(days=5)
    frames = [openmeteo.fetch_weather_range(settings, start.date(), end.date()),
              openmeteo.fetch_air_range(settings, start.date(), end.date()),
              openweather.fetch_air_history(settings, start.to_pydatetime(), end.to_pydatetime())]
    raw = to_raw_rows(frames, end)
    frame = build_feature_frame(raw, start, end, "Asia/Karachi")
    assert len(frame) == 5 * 24 + 1
    assert frame["timestamp"].diff().dropna().eq(pd.Timedelta(hours=1)).all()
    i = 10
    assert frame.loc[i, "target_temperature_c"] == frame.loc[i + 24, "temperature_c"]
    assert frame.loc[i, "target_rain"] == frame.loc[i + 24, "rain_observed"]
    assert frame[TARGET_COLUMNS].tail(24).isna().all().all()
    assert frame[TARGET_COLUMNS].iloc[:-24].notna().all().all()
    feats = model_feature_columns(frame)
    assert not any(c.startswith("target_") or c.endswith("_imp") for c in feats)
    assert "aqi_station" not in feats and "wind_dir_deg" not in feats
    # a frame built with no data at all has exactly the same columns (fixed feature-group schema)
    empty = build_feature_frame(raw.iloc[:0], start, end, "Asia/Karachi")
    assert list(empty.columns) == list(frame.columns)
