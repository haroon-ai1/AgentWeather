"""Storage interface shared by the Hopsworks and local backends."""

from __future__ import annotations

import abc
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

from ..schemas import FEATURE_GROUPS, FGSpec, enforce_schema, normalize_read

log = logging.getLogger(__name__)


def get_spec(key: str) -> FGSpec:
    if key not in FEATURE_GROUPS:
        raise KeyError(f"unknown feature group key '{key}'. Known: {sorted(FEATURE_GROUPS)}")
    return FEATURE_GROUPS[key]


class Store(abc.ABC):
    """Feature store + model registry abstraction.

    Feature groups are addressed by the short keys in ``schemas.FEATURE_GROUPS``
    (e.g. ``"weather_features"``). Writes are upserts on the primary key.
    """

    backend_name = "abstract"

    # ---------------------------------------------------------------- features
    def insert(self, key: str, df: pd.DataFrame) -> int:
        """Validate and upsert rows. Returns the number of rows written."""
        if df is None or len(df) == 0:
            return 0
        spec = get_spec(key)
        clean = enforce_schema(df, spec)
        clean = clean.drop_duplicates(subset=spec.primary_key, keep="last")
        self._insert(spec, clean)
        log.info("store[%s]: wrote %d rows to %s", self.backend_name, len(clean), spec.name)
        return len(clean)

    def read(
        self,
        key: str,
        start: datetime | pd.Timestamp | None = None,
        end: datetime | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Read rows whose event time is within [start, end] (both optional, UTC)."""
        spec = get_spec(key)
        start_ts = _as_utc(start)
        end_ts = _as_utc(end)
        df = self._read(spec, start_ts, end_ts)
        df = normalize_read(df, spec)
        if len(df) and spec.event_time in df.columns:
            mask = pd.Series(True, index=df.index)
            if start_ts is not None:
                mask &= df[spec.event_time] >= start_ts
            if end_ts is not None:
                mask &= df[spec.event_time] <= end_ts
            df = df.loc[mask].reset_index(drop=True)
            df = df.drop_duplicates(subset=[c for c in spec.primary_key if c in df.columns], keep="last")
        return df.reset_index(drop=True)

    def flush(self) -> None:
        """Send collected writes (only needed by stores that batch them)."""

    @abc.abstractmethod
    def _insert(self, spec: FGSpec, df: pd.DataFrame) -> None: ...

    @abc.abstractmethod
    def _read(self, spec: FGSpec, start: pd.Timestamp | None, end: pd.Timestamp | None) -> pd.DataFrame: ...

    # ---------------------------------------------------------- model registry
    @abc.abstractmethod
    def save_model(self, name: str, local_dir: Path, metrics: dict[str, float], description: str) -> int:
        """Register a model directory as a new version. Returns the version."""

    @abc.abstractmethod
    def load_latest_model(self, name: str, dest_dir: Path) -> tuple[Path, int] | None:
        """Download the newest version of a model into ``dest_dir``.

        Returns (path_to_model_dir, version) or None when no version exists.
        """


def _as_utc(value: datetime | pd.Timestamp | None) -> pd.Timestamp | None:
    if value is None:
        return None
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
