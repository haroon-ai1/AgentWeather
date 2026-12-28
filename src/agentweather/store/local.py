"""Local parquet-backed store used for development, tests and offline demos.

It mirrors the Hopsworks behaviour the project depends on: upsert by primary
key, event-time filtering and versioned model directories.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
from pathlib import Path

import pandas as pd

from ..schemas import FGSpec
from .base import Store

_LOCK = threading.Lock()


class LocalStore(Store):
    backend_name = "local"

    def __init__(self, root: Path):
        self.root = Path(root)
        self.fs_dir = self.root / "feature_store"
        self.mr_dir = self.root / "model_registry"
        self.fs_dir.mkdir(parents=True, exist_ok=True)
        self.mr_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, spec: FGSpec) -> Path:
        return self.fs_dir / f"{spec.name}_v{spec.version}.parquet"

    def _insert(self, spec: FGSpec, df: pd.DataFrame) -> None:
        path = self._path(spec)
        with _LOCK:
            if path.exists():
                old = pd.read_parquet(path)
                # keep the existing schema stable: new columns are added, none dropped
                combined = pd.concat([old, df], ignore_index=True, sort=False)
                combined = combined.drop_duplicates(subset=spec.primary_key, keep="last")
            else:
                combined = df
            combined = combined.sort_values(spec.event_time).reset_index(drop=True)
            tmp = path.with_suffix(".tmp.parquet")
            combined.to_parquet(tmp, index=False)
            os.replace(tmp, path)

    def _read(self, spec: FGSpec, start: pd.Timestamp | None, end: pd.Timestamp | None) -> pd.DataFrame:
        path = self._path(spec)
        if not path.exists():
            return pd.DataFrame()
        return pd.read_parquet(path)

    # -------------------------------------------------------------- registry
    def save_model(self, name: str, local_dir: Path, metrics: dict[str, float], description: str) -> int:
        model_root = self.mr_dir / name
        model_root.mkdir(parents=True, exist_ok=True)
        versions = [int(p.name) for p in model_root.iterdir() if p.is_dir() and p.name.isdigit()]
        version = max(versions, default=0) + 1
        target = model_root / str(version)
        shutil.copytree(local_dir, target)
        (target / "_registry.json").write_text(
            json.dumps({"name": name, "version": version, "metrics": metrics, "description": description}, indent=2)
        )
        return version

    def load_latest_model(self, name: str, dest_dir: Path) -> tuple[Path, int] | None:
        model_root = self.mr_dir / name
        if not model_root.exists():
            return None
        versions = sorted(int(p.name) for p in model_root.iterdir() if p.is_dir() and p.name.isdigit())
        if not versions:
            return None
        version = versions[-1]
        dest = Path(dest_dir) / f"{name}_v{version}"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(model_root / str(version), dest)
        return dest, version
