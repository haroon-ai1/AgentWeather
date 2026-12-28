"""Statistical family: Prophet with lagged regressors.

Prophet models the series at the *target* time (t + 24 h) with daily, weekly
and yearly seasonality, plus regressors known at forecast time t (the current
value and its 24-hour mean). This keeps Prophet on exactly the same rows and
horizon as the other families, so the comparison is fair.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..metrics import HORIZON_HOURS
from .base import Predictor, base_column

MODEL_FILE = "prophet.json"


def _quiet() -> None:
    """Prophet resets its logger when first imported, so silence it after every import."""
    for name in ("prophet", "cmdstanpy"):
        logging.getLogger(name).setLevel(logging.ERROR)


def regressors_for(target: str, base: str) -> list[str]:
    if target == "rain":
        return ["rain_observed", "precipitation_mm_rmean_24h", "humidity_pct"]
    return [base, f"{base}_rmean_24h"]


class ProphetPredictor(Predictor):
    family = "prophet"

    def __init__(self, target: str, seed: int = 42):
        super().__init__(target)
        self.model = None
        self.regressors = regressors_for(target, base_column(self.spec))
        self.fill_values: dict[str, float] = {}

    def _frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        ds = pd.to_datetime(frame["timestamp"], utc=True) + pd.Timedelta(hours=HORIZON_HOURS)
        df = pd.DataFrame({"ds": ds.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()})
        for r in self.regressors:
            vals = pd.to_numeric(frame[r], errors="coerce").to_numpy(dtype=float) if r in frame.columns else np.nan
            df[r] = vals
            df[r] = df[r].fillna(self.fill_values.get(r, 0.0))
        return df

    def fit(self, frame: pd.DataFrame, mask: np.ndarray) -> "ProphetPredictor":
        from prophet import Prophet

        _quiet()
        train = frame.loc[mask]
        y = pd.to_numeric(train[self.spec.column], errors="coerce")
        keep = y.notna().to_numpy()
        train, y = train.loc[keep], y[keep]
        self.fill_values = {r: float(pd.to_numeric(train[r], errors="coerce").median()) for r in self.regressors if r in train.columns}
        self.fill_values = {k: (v if np.isfinite(v) else 0.0) for k, v in self.fill_values.items()}
        df = self._frame(train)
        df["y"] = y.to_numpy(dtype=float)
        span_days = (df["ds"].max() - df["ds"].min()).days if len(df) else 0
        self.model = Prophet(
            daily_seasonality=True,
            weekly_seasonality=self.target == "aqi",  # traffic-driven weekly cycle only matters for air quality
            yearly_seasonality=span_days >= 300,
            changepoint_prior_scale=0.05,
            seasonality_mode="additive",
            uncertainty_samples=0,
        )
        for r in self.regressors:
            self.model.add_regressor(r, standardize=True)
        self.model.fit(df)
        self.feature_columns = list(self.regressors)
        self.extra_meta = {"regressors": self.regressors, "fill_values": self.fill_values}
        return self

    def _predict_raw(self, frame: pd.DataFrame) -> np.ndarray:
        assert self.model is not None, "model not fitted"
        if len(frame) == 0:
            return np.array([])
        df = self._frame(frame)
        forecast = self.model.predict(df)
        return forecast["yhat"].to_numpy(dtype=float)

    def _save_files(self, path: Path) -> None:
        from prophet.serialize import model_to_json

        (path / MODEL_FILE).write_text(model_to_json(self.model))

    @classmethod
    def _load_files(cls, path: Path, meta: dict) -> "ProphetPredictor":
        from prophet.serialize import model_from_json

        _quiet()
        model = cls(meta["target"])
        model.model = model_from_json((path / MODEL_FILE).read_text())
        model.regressors = meta.get("regressors", model.regressors)
        model.fill_values = meta.get("fill_values", {})
        return model
