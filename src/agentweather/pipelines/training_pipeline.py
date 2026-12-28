"""Training pipeline.

1. Fetch features and 24h-ahead targets from the Feature Store.
2. Time-based split: the last ``VAL_DAYS`` of labelled rows are validation; a
   24-hour embargo separates train and validation so no target overlaps.
3. Train five candidates per target: naive baseline (value 24 h ago),
   Prophet (statistical), Ridge and Random Forest (classical ML), LSTM (deep
   learning). Rows whose target or many inputs were imputed with the weak
   methods (seasonal / hour-of-day profile) are excluded from training.
4. Evaluate every candidate with RMSE, MAE and R² (+ Brier/ROC-AUC for rain,
   angular error for wind direction) and its skill against the baseline.
5. Re-score the current champion on the *same* validation window and register
   the new best model only if it is strictly better.
6. Store evaluations and SHAP explanations in the Feature Store.
"""

from __future__ import annotations

import logging
import tempfile
import time
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Settings, get_settings
from ..features import wind_direction_from_uv
from ..metrics import IMP_SEASONAL, TARGET_NAMES, TARGETS
from ..models.base import NaivePredictor, Predictor
from ..models.evaluate import angular_metrics, classification_metrics, regression_metrics, skill
from ..models.explain import explain
from ..models.lstm import LSTMPredictor, MultiTargetLSTM
from ..models.prophet_model import ProphetPredictor
from ..models.registry import load_champion, register_champion
from ..models.sklearn_models import RandomForestPredictor, RidgePredictor
from ..store import Store, get_store
from ..utils import as_utc, new_id, run_id, to_json, utc_now

log = logging.getLogger(__name__)

FAMILIES = ["naive", "prophet", "ridge", "random_forest", "lstm"]
MAX_HARD_IMPUTED_INPUTS = 4


@dataclass
class TrainingResult:
    run_id: str
    status: str
    evaluations: pd.DataFrame
    promoted: dict[str, str] = field(default_factory=dict)
    message: str = ""


@dataclass
class Split:
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp


def load_training_frame(store: Store) -> pd.DataFrame:
    frame = store.read("weather_features")
    if frame.empty:
        raise RuntimeError("weather_features is empty — run the backfill first")
    frame = frame.sort_values("timestamp").drop_duplicates(subset=["ts"], keep="last").reset_index(drop=True)
    return frame


def make_split(frame: pd.DataFrame, settings: Settings) -> Split:
    labelled = frame[TARGETS["temperature_c"].column].notna() | frame[TARGETS["aqi"].column].notna()
    if not labelled.any():
        raise RuntimeError("no labelled rows (targets) yet — need more than 24 h of data")
    val_end = frame.loc[labelled, "timestamp"].max()
    val_start = val_end - timedelta(days=settings.val_days)
    train_end = val_start - timedelta(hours=settings.embargo_hours)
    return Split(train_end=train_end, val_start=val_start, val_end=val_end)


def masks_for(frame: pd.DataFrame, target: str, split: Split) -> tuple[np.ndarray, np.ndarray]:
    spec = TARGETS[target]
    y_ok = frame[spec.column].notna()
    imp_col = f"{spec.column}_imp"
    if imp_col in frame.columns:
        y_ok &= frame[imp_col].fillna(99) < IMP_SEASONAL
    inputs_ok = frame.get("hard_imputed_count", pd.Series(0, index=frame.index)).fillna(0) <= MAX_HARD_IMPUTED_INPUTS
    ts = frame["timestamp"]
    train = (ts <= split.train_end) & y_ok & inputs_ok
    val = (ts > split.val_start) & (ts <= split.val_end) & y_ok
    return train.to_numpy(), val.to_numpy()


def score(target: str, y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    if TARGETS[target].is_classification:
        return classification_metrics(y, p)
    return regression_metrics(y, p)


def _fit_family(family: str, target: str, frame: pd.DataFrame, train_mask: np.ndarray, settings: Settings,
                shared_lstm: MultiTargetLSTM | None) -> Predictor:
    if family == "naive":
        return NaivePredictor(target).fit(frame, train_mask)
    if family == "prophet":
        return ProphetPredictor(target, seed=settings.random_seed).fit(frame, train_mask)
    if family == "ridge":
        return RidgePredictor(target, seed=settings.random_seed).fit(frame, train_mask)
    if family == "random_forest":
        return RandomForestPredictor(target, seed=settings.random_seed, n_estimators=settings.rf_estimators).fit(frame, train_mask)
    if family == "lstm":
        if shared_lstm is None:
            raise RuntimeError("LSTM unavailable")
        return LSTMPredictor(target, shared_lstm).fit(frame, train_mask)
    raise ValueError(family)


def _predict_val(model: Predictor, frame: pd.DataFrame, val_idx: np.ndarray, lstm_cache: dict) -> np.ndarray:
    """Predictions for validation rows (sequence models get the full history)."""
    if isinstance(model, LSTMPredictor):
        key = id(model.shared)
        cached = lstm_cache.get(key)
        if cached is None or cached[0] is not model.shared:  # identity check: ids can be reused
            cached = (model.shared, model.shared.predict_all(frame))
            lstm_cache[key] = cached
        full = cached[1][:, TARGET_NAMES.index(model.target)]
        lo, hi = model.spec.clip
        return np.clip(full[val_idx], lo, hi)
    return model.predict(frame.iloc[val_idx])


def run_training(
    store: Store | None = None,
    settings: Settings | None = None,
    reason: str = "scheduled",
    families: list[str] | None = None,
) -> TrainingResult:
    settings = settings or get_settings()
    store = store or get_store(settings)
    started = time.monotonic()
    trained_at = utc_now()
    rid = run_id("train", trained_at)
    families = families or FAMILIES
    log.info("training run %s (reason: %s)", rid, reason)

    frame = load_training_frame(store)
    split = make_split(frame, settings)
    log.info("split: train ≤ %s | embargo %dh | val %s → %s", split.train_end, settings.embargo_hours, split.val_start, split.val_end)

    # ---- one shared LSTM for all targets ---------------------------------
    shared_lstm = None
    lstm_fit_s = np.nan
    if "lstm" in families:
        t0 = time.monotonic()
        any_target = np.zeros(len(frame), dtype=bool)
        for t in TARGET_NAMES:
            tr, _ = masks_for(frame, t, split)
            any_target |= tr
        try:
            shared_lstm = MultiTargetLSTM(seed=settings.random_seed, epochs=settings.lstm_epochs).fit(frame, any_target)
        except Exception as exc:  # noqa: BLE001
            log.error("LSTM training failed: %s", exc)
        lstm_fit_s = time.monotonic() - t0

    eval_rows: list[dict] = []
    shap_rows: list[pd.DataFrame] = []
    promoted: dict[str, str] = {}
    preds_by_target: dict[str, dict[str, np.ndarray]] = {}
    lstm_cache: dict = {}
    cache_dir = Path(tempfile.mkdtemp(prefix="aw_champions_"))
    latest_row = frame.iloc[[len(frame) - 1]]

    for target in TARGET_NAMES:
        spec = TARGETS[target]
        train_mask, val_mask = masks_for(frame, target, split)
        n_train, n_val = int(train_mask.sum()), int(val_mask.sum())
        if n_train < settings.min_train_rows or n_val < 24:
            log.warning("skip %s: %d train / %d val rows (need ≥%d / 24)", target, n_train, n_val, settings.min_train_rows)
            continue
        val_idx = np.where(val_mask)[0]
        y_val = frame[spec.column].to_numpy(dtype=float)[val_idx]

        fitted: dict[str, Predictor] = {}
        results: dict[str, dict] = {}
        preds_by_target[target] = {}
        for family in families:
            t0 = time.monotonic()
            try:
                model = _fit_family(family, target, frame, train_mask, settings, shared_lstm)
                pred = _predict_val(model, frame, val_idx, lstm_cache)
            except Exception as exc:  # noqa: BLE001 - one failing family must not stop the run
                log.error("%s/%s failed: %s", target, family, exc)
                continue
            fit_s = (time.monotonic() - t0) + (lstm_fit_s if family == "lstm" else 0.0)
            fitted[family] = model
            preds_by_target[target][family] = pred
            results[family] = {**score(target, y_val, pred), "fit_seconds": fit_s}
            log.info("%-16s %-13s rmse=%.4f mae=%.4f r2=%.3f", target, family, results[family]["rmse"],
                     results[family]["mae"], results[family]["r2"])

        if not results:
            continue
        naive_rmse = results.get("naive", {}).get("rmse", np.nan)
        best_family = min(results, key=lambda f: results[f]["rmse"] if np.isfinite(results[f]["rmse"]) else np.inf)
        best_rmse = results[best_family]["rmse"]

        # ---- champion comparison on the same validation rows ------------
        champion = load_champion(store, target, cache_dir)
        champ_rmse, champ_family, champ_version = np.nan, "", -1
        if champion is not None:
            champ_model, champ_meta, champ_version = champion
            champ_family = champ_meta.get("family", "")
            try:
                champ_pred = _predict_val(champ_model, frame, val_idx, lstm_cache)
                champ_rmse = score(target, y_val, champ_pred)["rmse"]
            except Exception as exc:  # noqa: BLE001
                log.warning("champion %s could not be re-scored (%s); it will be replaced", target, exc)
        # replace only on a real improvement (not on noise-level differences)
        promote = np.isfinite(best_rmse) and (
            not np.isfinite(champ_rmse) or best_rmse < champ_rmse * (1.0 - settings.promotion_min_improvement))
        log.info("%s: run best=%s (%.4f) champion=%s v%s (%.4f) → %s", target, best_family, best_rmse,
                 champ_family or "none", champ_version, champ_rmse, "PROMOTE" if promote else "keep champion")

        new_version = champ_version
        if promote:
            r = results[best_family]
            meta = {
                "train_run_id": rid,
                "trained_at": trained_at.isoformat(),
                "train_end": split.train_end.isoformat(),
                "val_start": split.val_start.isoformat(),
                "val_end": split.val_end.isoformat(),
                "n_train": n_train,
                "n_val": n_val,
                "val_rmse": r["rmse"],
                "val_mae": r["mae"],
                "val_r2": r["r2"],
                "naive_rmse": naive_rmse,
                "reason": reason,
            }
            metrics = {"val_rmse": r["rmse"], "val_mae": r["mae"], "val_r2": r["r2"], "naive_rmse": naive_rmse}
            try:
                new_version = register_champion(store, fitted[best_family], meta, metrics)
                promoted[target] = f"{best_family} v{new_version}"
                champ_family = best_family
            except Exception as exc:  # noqa: BLE001
                log.error("could not register %s/%s: %s", target, best_family, exc)
                promote = False

        for family, r in results.items():
            eval_rows.append({
                "eval_id": new_id("eval"),
                "train_run_id": rid,
                "trained_at": trained_at,
                "target": target,
                "model_family": family,
                "rmse": r["rmse"],
                "mae": r["mae"],
                "r2": r["r2"],
                "brier": r.get("brier", np.nan),
                "roc_auc": r.get("roc_auc", np.nan),
                "angular_mae": np.nan,
                "skill_vs_naive": skill(r["rmse"], naive_rmse),
                "beats_baseline": int(np.isfinite(r["rmse"]) and np.isfinite(naive_rmse) and r["rmse"] < naive_rmse),
                "is_run_best": int(family == best_family),
                "promoted": int(promote and family == best_family),
                "champion_family": champ_family,
                "champion_version": new_version,
                "n_train": n_train,
                "n_val": n_val,
                "val_start": split.val_start,
                "val_end": split.val_end,
                "fit_seconds": r["fit_seconds"],
            })

        # ---- SHAP for the tree and linear models -------------------------
        sample_idx = val_idx if len(val_idx) <= settings.shap_sample_size else np.random.default_rng(settings.random_seed).choice(
            val_idx, settings.shap_sample_size, replace=False)
        for family in ("random_forest", "ridge"):
            model = fitted.get(family)
            if model is None:
                continue
            try:
                t0 = time.monotonic()
                g, loc = explain(model, frame.iloc[np.sort(sample_idx)], latest_row)
                for df in (g, loc):
                    if len(df):
                        df = df.copy()
                        df["shap_id"] = [new_id("shap") for _ in range(len(df))]
                        df["train_run_id"] = rid
                        df["trained_at"] = trained_at
                        df["target"] = target
                        df["model_family"] = family
                        shap_rows.append(df)
                log.info("SHAP %s/%s in %.1fs", target, family, time.monotonic() - t0)
            except Exception as exc:  # noqa: BLE001
                log.warning("SHAP failed for %s/%s: %s", target, family, exc)

    # ---- wind direction (derived from u/v predictions) -------------------
    if "wind_u" in preds_by_target and "wind_v" in preds_by_target:
        _, val_mask = masks_for(frame, "wind_u", split)
        _, val_mask_v = masks_for(frame, "wind_v", split)
        if np.array_equal(val_mask, val_mask_v):
            val_idx = np.where(val_mask)[0]
            tu = frame[TARGETS["wind_u"].column].to_numpy(dtype=float)[val_idx]
            tv = frame[TARGETS["wind_v"].column].to_numpy(dtype=float)[val_idx]
            calm = np.hypot(tu, tv) < 1.0  # direction is meaningless in calm air
            true_dir = wind_direction_from_uv(tu, tv)
            true_dir[calm] = np.nan
            for family in set(preds_by_target["wind_u"]) & set(preds_by_target["wind_v"]):
                pdir = wind_direction_from_uv(preds_by_target["wind_u"][family], preds_by_target["wind_v"][family])
                m = angular_metrics(true_dir, pdir)
                eval_rows.append({
                    "eval_id": new_id("eval"), "train_run_id": rid, "trained_at": trained_at,
                    "target": "wind_dir", "model_family": family, "rmse": m["rmse"], "mae": m["mae"], "r2": np.nan,
                    "angular_mae": m["angular_mae"], "n_val": m["n"], "val_start": split.val_start,
                    "val_end": split.val_end, "n_train": -1, "champion_family": "", "champion_version": -1,
                })
            naive_dir = [r for r in eval_rows if r["target"] == "wind_dir" and r["model_family"] == "naive"]
            if naive_dir:
                for r in eval_rows:
                    if r["target"] == "wind_dir":
                        r["skill_vs_naive"] = skill(r["rmse"], naive_dir[0]["rmse"])

    evaluations = pd.DataFrame(eval_rows)
    if len(evaluations):
        store.insert("model_evaluations", evaluations)
    if shap_rows:
        store.insert("shap_importance", pd.concat(shap_rows, ignore_index=True))

    status = "ok" if len(evaluations) else "skipped"
    msg = (f"trained {evaluations['target'].nunique() if len(evaluations) else 0} targets; promoted: "
           + (", ".join(f"{k}→{v}" for k, v in promoted.items()) or "none"))
    try:
        store.insert("pipeline_runs", pd.DataFrame([{
            "run_id": rid, "run_time": trained_at, "pipeline": "training", "status": status,
            "rows_written": len(evaluations), "duration_s": time.monotonic() - started,
            "sources_json": to_json({"reason": reason, "split": {k: str(v) for k, v in split.__dict__.items()}}),
            "message": msg,
        }]))
    except Exception as exc:  # noqa: BLE001
        log.warning("could not log training run: %s", exc)
    log.info(msg)
    return TrainingResult(rid, status, evaluations, promoted, msg)


def evaluation_table(evaluations: pd.DataFrame) -> str:
    """Markdown summary (used in the GitHub Actions job summary)."""
    if evaluations is None or evaluations.empty:
        return "_no evaluations_"
    piv = evaluations.pivot_table(index="target", columns="model_family", values="rmse", aggfunc="first")
    cols = [c for c in FAMILIES if c in piv.columns]
    lines = ["| target | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for target, row in piv[cols].iterrows():
        best = row.idxmin()
        cells = [f"**{row[c]:.3f}**" if c == best else (f"{row[c]:.3f}" if np.isfinite(row[c]) else "–") for c in cols]
        lines.append(f"| {target} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


__all__ = ["run_training", "evaluation_table", "as_utc"]
