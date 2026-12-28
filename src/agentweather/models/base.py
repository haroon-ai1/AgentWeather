"""Predictor interface, naive baseline and save/load helpers.

Every model family exposes the same interface:

* ``fit(frame, mask)`` — ``frame`` is the full, time-ordered hourly feature
  frame; ``mask`` selects training rows (sequence models need the history
  before each row, which is why the full frame is passed).
* ``predict(frame)`` — one prediction per row of ``frame`` (NaN where a
  prediction is impossible, e.g. not enough history for the LSTM).

A saved model is a directory with ``meta.json`` plus family-specific files, so
the Model Registry can store any family and the Forecast Agent can load it
without knowing which family won.
"""

from __future__ import annotations

import json
import platform
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..metrics import TARGETS, TargetSpec

META_FILE = "meta.json"


def base_column(spec: TargetSpec) -> str:
    """Observed column whose current value is the naive 24h-ago forecast."""
    return "rain_observed" if spec.name == "rain" else spec.base


class Predictor(ABC):
    family: str = "abstract"

    def __init__(self, target: str):
        if target not in TARGETS:
            raise KeyError(f"unknown target {target}")
        self.target = target
        self.spec = TARGETS[target]
        self.feature_columns: list[str] = []
        self.extra_meta: dict[str, Any] = {}

    @abstractmethod
    def fit(self, frame: pd.DataFrame, mask: np.ndarray) -> "Predictor": ...

    @abstractmethod
    def _predict_raw(self, frame: pd.DataFrame) -> np.ndarray: ...

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        pred = np.asarray(self._predict_raw(frame), dtype=float)
        lo, hi = self.spec.clip
        return np.clip(pred, lo, hi)

    # ---------------------------------------------------------------- saving
    @abstractmethod
    def _save_files(self, path: Path) -> None: ...

    @classmethod
    @abstractmethod
    def _load_files(cls, path: Path, meta: dict) -> "Predictor": ...

    def save(self, path: Path, meta: dict | None = None) -> Path:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self._save_files(path)
        full_meta = {
            "family": self.family,
            "target": self.target,
            "feature_columns": self.feature_columns,
            "python": platform.python_version(),
            **self.extra_meta,
            **(meta or {}),
        }
        (path / META_FILE).write_text(json.dumps(full_meta, indent=2, default=str))
        return path


class NaivePredictor(Predictor):
    """Persistence baseline: the value observed 24 hours before the target time."""

    family = "naive"

    def fit(self, frame: pd.DataFrame, mask: np.ndarray) -> "NaivePredictor":
        self.feature_columns = [base_column(self.spec)]
        return self

    def _predict_raw(self, frame: pd.DataFrame) -> np.ndarray:
        return pd.to_numeric(frame[base_column(self.spec)], errors="coerce").to_numpy(dtype=float)

    def _save_files(self, path: Path) -> None:  # nothing to store
        return None

    @classmethod
    def _load_files(cls, path: Path, meta: dict) -> "NaivePredictor":
        model = cls(meta["target"])
        model.feature_columns = meta.get("feature_columns", [])
        return model


def find_model_root(path: Path) -> Path:
    """Locate the directory holding meta.json (registries may nest folders)."""
    path = Path(path)
    if (path / META_FILE).exists():
        return path
    found = sorted(path.rglob(META_FILE), key=lambda p: len(p.parts))
    if not found:
        raise FileNotFoundError(f"no {META_FILE} under {path}")
    return found[0].parent


def load_predictor(path: Path) -> tuple[Predictor, dict]:
    from .lstm import LSTMPredictor
    from .prophet_model import ProphetPredictor
    from .sklearn_models import RandomForestPredictor, RidgePredictor

    root = find_model_root(path)
    meta = json.loads((root / META_FILE).read_text())
    families = {
        "naive": NaivePredictor,
        "prophet": ProphetPredictor,
        "ridge": RidgePredictor,
        "random_forest": RandomForestPredictor,
        "lstm": LSTMPredictor,
    }
    cls = families.get(meta.get("family"))
    if cls is None:
        raise ValueError(f"unknown model family in {root}: {meta.get('family')}")
    model = cls._load_files(root, meta)
    model.feature_columns = meta.get("feature_columns", model.feature_columns)
    return model, meta
