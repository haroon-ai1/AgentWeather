"""Classical ML family: Ridge (L2-logistic for rain) and Random Forest."""

from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..features import model_feature_columns
from ..metrics import TARGETS
from .base import Predictor, base_column

MODEL_FILE = "model.joblib"

# scikit-learn 1.8+ announces upcoming LogisticRegressionCV API changes on every fit
warnings.filterwarnings("ignore", category=FutureWarning, module=r"sklearn\.linear_model")


def uses_residual(target: str) -> bool:
    """Learn the 24h *change* instead of the level for smooth regression targets.

    Predicting y(t+24) - y(t) and adding y(t) back lets the models start from
    the persistence forecast and only learn the correction, and lets tree
    models follow levels they never saw during training (e.g. a new smog
    season). Precipitation (mostly zeros) and rain probability keep levels.
    """
    return TARGETS[target].kind == "regression" and target != "precipitation_mm"


class RangeClipper(TransformerMixin, BaseEstimator):
    """Caps every input at the range seen in training (0.1 to 99.9 percentile).

    A linear model extrapolates without limit: during a smog spike far above the
    training data, Ridge predicted -12 °C for Islamabad from the PM values alone.
    """

    def fit(self, X, y=None):
        self.low_, self.high_ = np.nanquantile(X, [0.001, 0.999], axis=0)
        return self

    def transform(self, X):
        return np.clip(X, self.low_, self.high_)


class _SklearnPredictor(Predictor):
    def __init__(self, target: str, seed: int = 42):
        super().__init__(target)
        self.seed = seed
        self.pipeline: Pipeline | None = None
        self.constant: float | None = None  # used when training labels have a single class
        self.residual = uses_residual(target)
        self.change_range: tuple[float, float] | None = None  # smallest and largest 24 h change seen in training

    def _make_pipeline(self) -> Pipeline:  # pragma: no cover - abstract
        raise NotImplementedError

    def _X(self, frame: pd.DataFrame) -> pd.DataFrame:
        data = {
            col: (pd.to_numeric(frame[col], errors="coerce") if col in frame.columns else pd.Series(np.nan, index=frame.index))
            for col in self.feature_columns
        }
        return pd.DataFrame(data, index=frame.index, columns=self.feature_columns).astype(float)

    def _base(self, frame: pd.DataFrame) -> np.ndarray:
        return pd.to_numeric(frame[base_column(self.spec)], errors="coerce").to_numpy(dtype=float)

    def fit(self, frame: pd.DataFrame, mask: np.ndarray) -> "_SklearnPredictor":
        self.feature_columns = model_feature_columns(frame)
        sub = frame.loc[mask]
        X = self._X(sub)
        y = pd.to_numeric(sub[self.spec.column], errors="coerce").to_numpy(dtype=float)
        if self.residual:
            y = y - self._base(sub)
        keep = np.isfinite(y)
        X, y = X.loc[keep], y[keep]
        # columns that are entirely empty carry no information and break imputers
        self.feature_columns = [c for c in self.feature_columns if X[c].notna().any()]
        X = X[self.feature_columns]
        if self.spec.is_classification and len(np.unique(y)) < 2:
            self.constant = float(np.mean(y)) if len(y) else 0.0
            return self
        if self.residual:
            self.change_range = (float(np.min(y)), float(np.max(y)))
        self.pipeline = self._make_pipeline()
        self.pipeline.fit(X.to_numpy(), y.astype(int) if self.spec.is_classification else y)
        self.extra_meta = {"residual": self.residual}
        return self

    def _predict_raw(self, frame: pd.DataFrame) -> np.ndarray:
        if self.constant is not None:
            return np.full(len(frame), self.constant)
        assert self.pipeline is not None, "model not fitted"
        X = self._X(frame).to_numpy()
        if self.spec.is_classification:
            return self.pipeline.predict_proba(X)[:, 1]
        pred = self.pipeline.predict(X)
        if self.residual:
            if self.change_range is not None:
                pred = np.clip(pred, *self.change_range)
            pred = pred + self._base(frame)
        return pred

    def imputed(self, frame: pd.DataFrame) -> np.ndarray:
        """Features after median imputation only (original units), for SHAP."""
        assert self.pipeline is not None
        return self.pipeline.named_steps["impute"].transform(self._X(frame).to_numpy())

    @property
    def estimator(self):
        return None if self.pipeline is None else self.pipeline[-1]

    def _save_files(self, path: Path) -> None:
        joblib.dump(
            {"pipeline": self.pipeline, "constant": self.constant, "residual": self.residual,
             "change_range": self.change_range},
            path / MODEL_FILE,
            compress=3,
        )

    @classmethod
    def _load_files(cls, path: Path, meta: dict) -> "_SklearnPredictor":
        model = cls(meta["target"])
        blob = joblib.load(path / MODEL_FILE)
        model.pipeline = blob["pipeline"]
        model.constant = blob["constant"]
        model.residual = bool(blob.get("residual", False))
        model.change_range = blob.get("change_range")
        return model


class RidgePredictor(_SklearnPredictor):
    family = "ridge"

    def _make_pipeline(self) -> Pipeline:
        # Hyper-parameters are chosen with forward-chaining (time-series) CV: leave-one-out or
        # shuffled K-fold would leak neighbouring, autocorrelated hours and pick too little regularisation.
        cv = TimeSeriesSplit(n_splits=4)
        if self.spec.is_classification:
            est = LogisticRegressionCV(Cs=np.logspace(-3, 1, 9), cv=cv, max_iter=3000, scoring="neg_brier_score")
        else:
            est = RidgeCV(alphas=np.logspace(-1, 4.5, 12), cv=cv)
        return Pipeline([("impute", SimpleImputer(strategy="median")), ("clip", RangeClipper()),
                         ("scale", StandardScaler()), ("model", est)])


class RandomForestPredictor(_SklearnPredictor):
    family = "random_forest"

    def __init__(self, target: str, seed: int = 42, n_estimators: int = 120):
        super().__init__(target, seed)
        self.n_estimators = n_estimators

    def _make_pipeline(self) -> Pipeline:
        params = dict(
            n_estimators=self.n_estimators,
            max_depth=14,
            min_samples_leaf=8,
            max_features=0.4,
            n_jobs=-1,
            random_state=self.seed,
        )
        est = RandomForestClassifier(**params) if self.spec.is_classification else RandomForestRegressor(**params)
        return Pipeline([("impute", SimpleImputer(strategy="median")), ("model", est)])
