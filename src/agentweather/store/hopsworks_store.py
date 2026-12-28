"""Hopsworks Feature Store + Model Registry backend."""

from __future__ import annotations

import logging
import shutil
import tempfile
import time
from pathlib import Path

import pandas as pd

from ..config import Settings
from ..schemas import FGSpec
from .base import Store

log = logging.getLogger(__name__)


def _retry(fn, what: str, attempts: int = 3, base_delay: float = 5.0):
    """Retry transient Hopsworks/network failures with exponential backoff."""
    last_exc: Exception | None = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - surfaced after retries
            last_exc = exc
            if i < attempts - 1:
                delay = base_delay * (2**i)
                log.warning("hopsworks: %s failed (%s), retry %d/%d in %.0fs", what, exc, i + 1, attempts - 1, delay)
                time.sleep(delay)
    assert last_exc is not None
    raise last_exc


class HopsworksStore(Store):
    backend_name = "hopsworks"

    def __init__(self, settings: Settings):
        if not settings.hopsworks_api_key:
            raise RuntimeError(
                "HOPSWORKS_API_KEY is not set. Add it as an environment variable / GitHub secret, "
                "or run locally with STORE_BACKEND=local."
            )
        self.settings = settings
        self._project = None
        self._fs = None
        self._mr = None
        self._fg_cache: dict[str, object] = {}

    # ------------------------------------------------------------- connection
    def _login(self):
        if self._project is None:
            import hopsworks  # imported lazily: heavy and not needed for local runs

            kwargs = {"api_key_value": self.settings.hopsworks_api_key}
            if self.settings.hopsworks_project:
                kwargs["project"] = self.settings.hopsworks_project
            if self.settings.hopsworks_host:
                kwargs["host"] = self.settings.hopsworks_host
            self._project = _retry(lambda: hopsworks.login(**kwargs), "login")
            log.info("hopsworks: logged in to project '%s'", self._project.name)
        return self._project

    @property
    def fs(self):
        if self._fs is None:
            self._fs = _retry(lambda: self._login().get_feature_store(), "get_feature_store")
        return self._fs

    @property
    def mr(self):
        if self._mr is None:
            self._mr = _retry(lambda: self._login().get_model_registry(), "get_model_registry")
        return self._mr

    # --------------------------------------------------------- feature groups
    def _get_or_create_fg(self, spec: FGSpec):
        if spec.name not in self._fg_cache:
            fg = _retry(
                lambda: self.fs.get_or_create_feature_group(
                    name=spec.name,
                    version=spec.version,
                    description=spec.description,
                    primary_key=spec.primary_key,
                    event_time=spec.event_time,
                    online_enabled=False,
                    statistics_config=False,
                ),
                f"get_or_create_feature_group({spec.name})",
            )
            self._fg_cache[spec.name] = fg
        return self._fg_cache[spec.name]

    def _get_existing_fg(self, spec: FGSpec):
        if spec.name in self._fg_cache and getattr(self._fg_cache[spec.name], "id", None):
            return self._fg_cache[spec.name]
        fg = _retry(lambda: self.fs.get_feature_group(spec.name, version=spec.version), f"get_feature_group({spec.name})")
        if fg is not None:
            self._fg_cache[spec.name] = fg
        return fg

    def _insert(self, spec: FGSpec, df: pd.DataFrame) -> None:
        fg = self._get_or_create_fg(spec)
        _retry(
            lambda: fg.insert(df, operation="upsert", write_options={"wait_for_job": True}),
            f"insert({spec.name}, {len(df)} rows)",
        )

    def _read(self, spec: FGSpec, start: pd.Timestamp | None, end: pd.Timestamp | None) -> pd.DataFrame:
        fg = self._get_existing_fg(spec)
        if fg is None:
            log.info("hopsworks: feature group %s does not exist yet", spec.name)
            return pd.DataFrame()

        def query_read() -> pd.DataFrame:
            query = fg.select_all()
            ev = fg.get_feature(spec.event_time)
            cond = None
            if start is not None:
                cond = ev >= start.to_pydatetime()
            if end is not None:
                end_cond = ev <= end.to_pydatetime()
                cond = end_cond if cond is None else (cond & end_cond)
            if cond is not None:
                query = query.filter(cond)
            return query.read(dataframe_type="pandas")

        try:
            return _retry(query_read, f"read({spec.name})", attempts=2)
        except Exception as exc:  # noqa: BLE001 - fall back to a full scan
            log.warning("hopsworks: filtered read of %s failed (%s); falling back to full read", spec.name, exc)
            return _retry(lambda: fg.read(dataframe_type="pandas"), f"full read({spec.name})")

    # -------------------------------------------------------- model registry
    def save_model(self, name: str, local_dir: Path, metrics: dict[str, float], description: str) -> int:
        clean_metrics = {k: float(v) for k, v in metrics.items() if v is not None and pd.notna(v)}

        def register():
            model = self.mr.python.create_model(name=name, metrics=clean_metrics, description=description[:1900])
            model.save(str(local_dir))
            return int(model.version)

        version = _retry(register, f"save_model({name})")
        log.info("hopsworks: registered model %s v%d", name, version)
        return version

    def load_latest_model(self, name: str, dest_dir: Path) -> tuple[Path, int] | None:
        try:
            models = _retry(lambda: self.mr.get_models(name), f"get_models({name})", attempts=2)
        except Exception as exc:  # noqa: BLE001 - not found is reported as an error by the API
            log.info("hopsworks: no model named %s (%s)", name, exc)
            return None
        if not models:
            return None
        latest = max(models, key=lambda m: int(m.version))
        dest = Path(dest_dir) / f"{name}_v{latest.version}"
        if dest.exists():
            shutil.rmtree(dest)
        tmp = Path(tempfile.mkdtemp(prefix=f"{name}_"))
        downloaded = Path(_retry(lambda: latest.download(str(tmp)), f"download({name} v{latest.version})"))
        # model.download() returns the directory holding the saved files
        src = downloaded
        files = list(src.iterdir()) if src.is_dir() else []
        if len(files) == 1 and files[0].is_dir() and not (src / "meta.json").exists():
            src = files[0]
        shutil.copytree(src, dest)
        shutil.rmtree(tmp, ignore_errors=True)
        return dest, int(latest.version)
