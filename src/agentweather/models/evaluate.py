"""Evaluation metrics (RMSE, MAE, R², plus Brier/ROC-AUC for rain and angular error for wind)."""

from __future__ import annotations

import numpy as np


def _pairs(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    ok = np.isfinite(y) & np.isfinite(p)
    return y[ok], p[ok]


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y, p = _pairs(y_true, y_pred)
    n = len(y)
    if n == 0:
        return {"rmse": np.nan, "mae": np.nan, "r2": np.nan, "n": 0}
    err = p - y
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1 - np.sum(err**2) / ss_tot) if ss_tot > 0 else np.nan
    return {"rmse": rmse, "mae": mae, "r2": r2, "n": n}


def classification_metrics(y_true, prob) -> dict[str, float]:
    """For rain probability: RMSE = sqrt(Brier score); also ROC-AUC when both classes occur."""
    y, p = _pairs(y_true, prob)
    out = regression_metrics(y, p)
    out["brier"] = float(np.mean((p - y) ** 2)) if len(y) else np.nan
    out["roc_auc"] = np.nan
    if len(y) and 0 < y.sum() < len(y):
        from sklearn.metrics import roc_auc_score

        out["roc_auc"] = float(roc_auc_score(y.astype(int), p))
    return out


def angular_diff(a_deg, b_deg) -> np.ndarray:
    d = np.abs(np.asarray(a_deg, dtype=float) - np.asarray(b_deg, dtype=float)) % 360.0
    return np.minimum(d, 360.0 - d)


def angular_metrics(true_deg, pred_deg) -> dict[str, float]:
    t, p = _pairs(true_deg, pred_deg)
    if len(t) == 0:
        return {"rmse": np.nan, "mae": np.nan, "r2": np.nan, "angular_mae": np.nan, "n": 0}
    d = angular_diff(t, p)
    return {
        "rmse": float(np.sqrt(np.mean(d**2))),
        "mae": float(np.mean(d)),
        "r2": np.nan,
        "angular_mae": float(np.mean(d)),
        "n": int(len(t)),
    }


def skill(rmse: float, naive_rmse: float) -> float:
    """1 - RMSE/RMSE_naive: >0 means better than the 24h-persistence baseline."""
    if not np.isfinite(rmse) or not np.isfinite(naive_rmse) or naive_rmse <= 0:
        return np.nan
    return float(1.0 - rmse / naive_rmse)
