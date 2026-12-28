"""Champion model management on top of the store's model registry."""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
from pathlib import Path

from ..store import Store
from .base import Predictor, load_predictor

log = logging.getLogger(__name__)


def model_name(target: str) -> str:
    return f"aw_{target}"


def load_champion(store: Store, target: str, cache_dir: Path | None = None) -> tuple[Predictor, dict, int] | None:
    """Load the current champion for a target, or None if there is none / it cannot be loaded."""
    cache_dir = Path(cache_dir or tempfile.mkdtemp(prefix="aw_models_"))
    try:
        found = store.load_latest_model(model_name(target), cache_dir)
    except Exception as exc:  # noqa: BLE001
        log.warning("registry: could not fetch champion for %s: %s", target, exc)
        return None
    if found is None:
        return None
    path, version = found
    try:
        predictor, meta = load_predictor(path)
    except Exception as exc:  # noqa: BLE001 - incompatible/corrupt model: treat as absent
        log.warning("registry: champion %s v%s could not be loaded (%s)", target, version, exc)
        return None
    return predictor, meta, version


def register_champion(store: Store, predictor: Predictor, meta: dict, metrics: dict[str, float]) -> int:
    tmp = Path(tempfile.mkdtemp(prefix=f"aw_{predictor.target}_"))
    try:
        model_dir = tmp / "model"
        predictor.save(model_dir, meta)
        description = (
            f"AgentWeather 24h-ahead {predictor.spec.label} model ({predictor.family}). "
            f"val RMSE={metrics.get('val_rmse', float('nan')):.4g}. "
            + json.dumps({k: meta.get(k) for k in ("train_run_id", "train_end", "val_start", "val_end")}, default=str)
        )
        return store.save_model(model_name(predictor.target), model_dir, metrics, description)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
