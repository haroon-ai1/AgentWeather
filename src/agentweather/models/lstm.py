"""Deep-learning family: one multi-output LSTM (PyTorch) for all targets.

Input: the last 24 hours of a compact set of observed and calendar features.
Output: all nine 24h-ahead targets at once (8 regression heads trained with
MSE on standardised targets, 1 rain head trained with BCE). Missing targets
are masked out of the loss. Early stopping uses the last 10 % of the training
period, never the validation window, so validation scores stay honest.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..metrics import TARGET_NAMES, TARGETS
from .base import Predictor, base_column
from .sklearn_models import uses_residual

log = logging.getLogger(__name__)

SEQ_LEN = 24
SEQ_FEATURES = [
    "aqi", "aqi_openmeteo", "pm2_5", "pm10", "ozone", "no2", "co",
    "temperature_c", "humidity_pct", "dew_point_c", "precipitation_mm", "rain_observed",
    "wind_speed_ms", "wind_u", "wind_v", "wind_gust_ms", "pressure_hpa", "cloud_cover_pct", "uv_index",
    "hour_sin", "hour_cos", "doy_sin", "doy_cos",
]
WEIGHTS_FILE = "lstm.pt"
CONFIG_FILE = "lstm_config.json"


def _torch():
    import torch

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    return torch


def _build_net(n_features: int, n_outputs: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2):
    torch = _torch()
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True, dropout=dropout)
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_outputs))

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])

    return Net()


def _window_end_valid(timestamps: pd.Series) -> np.ndarray:
    """True where the 24 rows ending at i are exactly 24 consecutive hours."""
    ts = pd.Series(pd.to_datetime(timestamps, utc=True)).reset_index(drop=True)
    hours = ((ts - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int64)
    valid = np.zeros(len(hours), dtype=bool)
    if len(hours) >= SEQ_LEN:
        span = hours[SEQ_LEN - 1:] - hours[: len(hours) - SEQ_LEN + 1]
        valid[SEQ_LEN - 1:] = span == (SEQ_LEN - 1)
    return valid


class MultiTargetLSTM:
    """Shared network; ``LSTMPredictor`` exposes one target of it."""

    def __init__(self, seed: int = 42, epochs: int = 30, hidden: int = 64, batch_size: int = 256, lr: float = 2e-3):
        self.seed = seed
        self.epochs = epochs
        self.hidden = hidden
        self.batch_size = batch_size
        self.lr = lr
        self.features: list[str] = []
        self.x_mean: np.ndarray | None = None
        self.x_std: np.ndarray | None = None
        self.y_mean: np.ndarray | None = None
        self.y_std: np.ndarray | None = None
        self.net = None
        self.history: list[dict] = []
        self.trained_epochs = 0
        # regression targets learned as 24h change (see sklearn_models.uses_residual)
        self.residual_targets: list[str] = [t for t in TARGET_NAMES if uses_residual(t)]

    # ------------------------------------------------------------- tensors
    def _matrix(self, frame: pd.DataFrame) -> np.ndarray:
        X = np.column_stack(
            [pd.to_numeric(frame[c], errors="coerce").to_numpy(dtype=float) if c in frame.columns else np.full(len(frame), np.nan)
             for c in self.features]
        )
        X = np.clip((X - self.x_mean) / self.x_std, -6.0, 6.0)  # an extreme spike must not push the net out of range
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def _windows(self, X: np.ndarray, ends: np.ndarray) -> np.ndarray:
        idx = ends[:, None] - np.arange(SEQ_LEN - 1, -1, -1)[None, :]
        return X[idx]

    def _targets(self, frame: pd.DataFrame) -> np.ndarray:
        Y = np.column_stack([pd.to_numeric(frame[TARGETS[t].column], errors="coerce").to_numpy(dtype=float) for t in TARGET_NAMES])
        return Y

    def _base(self, frame: pd.DataFrame) -> np.ndarray:
        """Current value of each residual target's base column (0 for level targets)."""
        cols = []
        for t in TARGET_NAMES:
            if t in self.residual_targets:
                cols.append(pd.to_numeric(frame[base_column(TARGETS[t])], errors="coerce").to_numpy(dtype=float))
            else:
                cols.append(np.zeros(len(frame)))
        return np.nan_to_num(np.column_stack(cols))

    # ---------------------------------------------------------------- fit
    def fit(self, frame: pd.DataFrame, mask: np.ndarray) -> "MultiTargetLSTM":
        torch = _torch()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        frame = frame.reset_index(drop=True)
        mask = np.asarray(mask, dtype=bool)
        self.features = [c for c in SEQ_FEATURES if c in frame.columns and frame.loc[mask, c].notna().any()]

        train_rows = frame.loc[mask, self.features].apply(pd.to_numeric, errors="coerce")
        self.x_mean = train_rows.mean().to_numpy(dtype=float)
        self.x_std = train_rows.std().replace(0, 1.0).fillna(1.0).to_numpy(dtype=float)
        self.x_mean = np.nan_to_num(self.x_mean)

        Y = self._targets(frame) - self._base(frame)
        Ytr = Y[mask]
        self.y_mean = np.nanmean(Ytr, axis=0)
        self.y_std = np.nanstd(Ytr, axis=0)
        rain_idx = TARGET_NAMES.index("rain")
        self.y_mean = np.nan_to_num(self.y_mean)
        self.y_std = np.where((self.y_std > 0) & np.isfinite(self.y_std), self.y_std, 1.0)
        self.y_mean[rain_idx], self.y_std[rain_idx] = 0.0, 1.0

        valid_end = _window_end_valid(frame["timestamp"])
        ends = np.where(mask & valid_end & np.isfinite(Y).any(axis=1))[0]
        if len(ends) < 200:
            raise ValueError(f"not enough training sequences for the LSTM ({len(ends)})")
        n_hold = max(1, int(len(ends) * 0.1))
        tr_ends, es_ends = ends[:-n_hold], ends[-n_hold:]

        X = self._matrix(frame)
        Yn = (Y - self.y_mean) / self.y_std

        def tensors(e):
            xb = torch.from_numpy(self._windows(X, e))
            yb = torch.from_numpy(np.nan_to_num(Yn[e]).astype(np.float32))
            mb = torch.from_numpy(np.isfinite(Yn[e]).astype(np.float32))
            return xb, yb, mb

        Xtr, Ytr_t, Mtr = tensors(tr_ends)
        Xes, Yes_t, Mes = tensors(es_ends)

        self.net = _build_net(len(self.features), len(TARGET_NAMES), hidden=self.hidden)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
        is_cls = torch.zeros(len(TARGET_NAMES), dtype=torch.bool)
        is_cls[rain_idx] = True
        bce = torch.nn.BCEWithLogitsLoss(reduction="none")

        def loss_fn(out, y, m):
            mse = (out - y) ** 2
            cls = bce(out, y)
            per = torch.where(is_cls, cls, mse) * m
            return per.sum() / m.sum().clamp(min=1.0)

        best_loss, best_state, patience, bad = float("inf"), None, 5, 0
        gen = torch.Generator().manual_seed(self.seed)
        for epoch in range(self.epochs):
            self.net.train()
            perm = torch.randperm(len(Xtr), generator=gen)
            total = 0.0
            for i in range(0, len(perm), self.batch_size):
                b = perm[i: i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.net(Xtr[b]), Ytr_t[b], Mtr[b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                total += loss.detach().item() * len(b)
            self.net.eval()
            with torch.no_grad():
                es_loss = float(loss_fn(self.net(Xes), Yes_t, Mes))
            sched.step(es_loss)
            self.history.append({"epoch": epoch + 1, "train_loss": total / len(perm), "holdout_loss": es_loss})
            if es_loss < best_loss - 1e-4:
                best_loss, bad = es_loss, 0
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.trained_epochs = len(self.history)
        log.info("LSTM trained %d epochs, best holdout loss %.4f", self.trained_epochs, best_loss)
        return self

    # ------------------------------------------------------------ predict
    def predict_all(self, frame: pd.DataFrame) -> np.ndarray:
        """(n_rows, n_targets) in original units; rain as probability; NaN without history."""
        torch = _torch()
        frame = frame.reset_index(drop=True)
        out = np.full((len(frame), len(TARGET_NAMES)), np.nan)
        valid_end = _window_end_valid(frame["timestamp"])
        ends = np.where(valid_end)[0]
        if len(ends) == 0 or self.net is None:
            return out
        X = self._matrix(frame)
        self.net.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(ends), 2048):
                xb = torch.from_numpy(self._windows(X, ends[i: i + 2048]))
                preds.append(self.net(xb).numpy())
        P = np.vstack(preds).astype(float)
        P = P * self.y_std + self.y_mean
        P = P + self._base(frame)[ends]
        rain_idx = TARGET_NAMES.index("rain")
        P[:, rain_idx] = 1.0 / (1.0 + np.exp(-P[:, rain_idx]))
        out[ends] = P
        return out

    # ------------------------------------------------------------- saving
    def save(self, path: Path) -> None:
        torch = _torch()
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), path / WEIGHTS_FILE)
        cfg = {
            "features": self.features,
            "x_mean": self.x_mean.tolist(),
            "x_std": self.x_std.tolist(),
            "y_mean": self.y_mean.tolist(),
            "y_std": self.y_std.tolist(),
            "hidden": self.hidden,
            "targets": TARGET_NAMES,
            "residual_targets": self.residual_targets,
            "trained_epochs": self.trained_epochs,
            "history": self.history[-50:],
        }
        (path / CONFIG_FILE).write_text(json.dumps(cfg))

    @classmethod
    def load(cls, path: Path) -> "MultiTargetLSTM":
        torch = _torch()
        cfg = json.loads((path / CONFIG_FILE).read_text())
        if cfg.get("targets") != TARGET_NAMES:
            raise ValueError("LSTM was trained for a different target list; retraining required")
        model = cls(hidden=cfg.get("hidden", 64))
        model.features = cfg["features"]
        model.x_mean = np.array(cfg["x_mean"], dtype=float)
        model.x_std = np.array(cfg["x_std"], dtype=float)
        model.y_mean = np.array(cfg["y_mean"], dtype=float)
        model.y_std = np.array(cfg["y_std"], dtype=float)
        model.trained_epochs = cfg.get("trained_epochs", 0)
        model.residual_targets = cfg.get("residual_targets", [])
        model.history = cfg.get("history", [])
        model.net = _build_net(len(model.features), len(TARGET_NAMES), hidden=model.hidden)
        state = torch.load(path / WEIGHTS_FILE, map_location="cpu", weights_only=True)
        model.net.load_state_dict(state)
        model.net.eval()
        return model


class LSTMPredictor(Predictor):
    """View of one target of a shared ``MultiTargetLSTM``."""

    family = "lstm"

    def __init__(self, target: str, shared: MultiTargetLSTM | None = None):
        super().__init__(target)
        self.shared = shared
        if shared is not None:
            self.feature_columns = list(shared.features)

    def fit(self, frame: pd.DataFrame, mask: np.ndarray) -> "LSTMPredictor":
        if self.shared is None:
            self.shared = MultiTargetLSTM().fit(frame, mask)
        self.feature_columns = list(self.shared.features)
        return self

    def _predict_raw(self, frame: pd.DataFrame) -> np.ndarray:
        assert self.shared is not None
        return self.shared.predict_all(frame)[:, TARGET_NAMES.index(self.target)]

    def _save_files(self, path: Path) -> None:
        assert self.shared is not None
        self.shared.save(path)

    @classmethod
    def _load_files(cls, path: Path, meta: dict) -> "LSTMPredictor":
        return cls(meta["target"], MultiTargetLSTM.load(path))
