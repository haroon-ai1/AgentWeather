"""A smog spike far outside the training data must not produce an absurd weather forecast."""

import numpy as np
import pandas as pd
import pytest

from agentweather.models.explain import explain
from agentweather.models.sklearn_models import RidgePredictor
from agentweather.pipelines.feature_pipeline import run_backfill


def spike(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for c in out.columns:
        if c.startswith(("pm2_5", "pm10", "aqi")) and not c.endswith("_imp"):
            out[c] = out[c] + 25 * frame[c].std()
    return out


@pytest.mark.parametrize("target", ["temperature_c", "humidity_pct", "wind_speed_ms"])
def test_ridge_stays_plausible_during_a_spike(settings, store, sim, target):
    run_backfill(store, settings, days=75, end=pd.Timestamp("2026-12-01 10:20", tz="UTC"))
    frame = store.read("weather_features").sort_values("timestamp").reset_index(drop=True)
    model = RidgePredictor(target).fit(frame, frame[f"target_{target}"].notna().to_numpy())
    last = frame.tail(24)
    seen = (frame[f"target_{target}"] - frame[target]).dropna()
    change = model.predict(spike(last)) - last[target].to_numpy()
    assert change.min() >= seen.min() - 1e-6 and change.max() <= seen.max() + 1e-6
    normal = model.predict(last)
    assert np.isfinite(normal).all()
    g, lo = explain(model, frame.tail(60), last.tail(1))
    assert len(g) and len(lo) and np.isfinite(lo["shap_value"]).all()
