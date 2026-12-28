"""SHAP explanations for the tree and linear models."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .sklearn_models import RandomForestPredictor, RidgePredictor, _SklearnPredictor

log = logging.getLogger(__name__)

TOP_K = 20


def _class1(values) -> np.ndarray:
    """Normalise SHAP outputs to (n_samples, n_features) for the positive class."""
    if isinstance(values, list):  # older shap: list per class
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:  # (n, features, classes)
        values = values[:, :, -1]
    return values


def _base_value(expected) -> float:
    arr = np.atleast_1d(np.asarray(expected, dtype=float))
    return float(arr[-1])


def explain(model: _SklearnPredictor, sample: pd.DataFrame, latest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (global importance, local explanation of the latest row) frames.

    Global: mean |SHAP| per feature over ``sample`` (top 20).
    Local: SHAP contribution of every top feature for the single ``latest`` row.
    """
    import shap

    if model.pipeline is None or len(sample) == 0:
        return pd.DataFrame(), pd.DataFrame()
    est = model.estimator
    Xs = model.imputed(sample)
    Xl = model.imputed(latest)
    names = list(model.feature_columns)
    if Xs.shape[1] != len(names):  # imputer dropped columns (should not happen after fit filtering)
        names = [f"f{i}" for i in range(Xs.shape[1])]

    if isinstance(model, RandomForestPredictor):
        explainer = shap.TreeExplainer(est)
        sv = _class1(explainer.shap_values(Xs, check_additivity=False))
        lv = _class1(explainer.shap_values(Xl, check_additivity=False))
        base = _base_value(explainer.expected_value)
        Xs_disp, Xl_disp = Xs, Xl
    elif isinstance(model, RidgePredictor):
        prepare = model.pipeline[1:-1]  # clip + scale, exactly as in prediction
        Zs = prepare.transform(Xs)
        Zl = prepare.transform(Xl)
        explainer = shap.LinearExplainer(est, Zs)
        sv = _class1(explainer.shap_values(Zs))
        lv = _class1(explainer.shap_values(Zl))
        base = _base_value(explainer.expected_value)
        Xs_disp, Xl_disp = Xs, Xl
    else:  # pragma: no cover
        return pd.DataFrame(), pd.DataFrame()

    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:TOP_K]
    global_df = pd.DataFrame(
        {
            "feature": [names[i] for i in order],
            "rank": np.arange(1, len(order) + 1),
            "mean_abs_shap": mean_abs[order],
            "shap_value": np.nan,
            "feature_value": np.asarray(Xs_disp)[:, order].mean(axis=0),
            "base_value": base,
            "kind": "global",
        }
    )
    lrow = lv[0]
    lorder = np.argsort(np.abs(lrow))[::-1][:TOP_K]
    local_df = pd.DataFrame(
        {
            "feature": [names[i] for i in lorder],
            "rank": np.arange(1, len(lorder) + 1),
            "mean_abs_shap": np.abs(lrow[lorder]),
            "shap_value": lrow[lorder],
            "feature_value": np.asarray(Xl_disp)[0, lorder],
            "base_value": base,
            "kind": "local",
        }
    )
    return global_df, local_df
