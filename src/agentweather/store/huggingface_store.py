"""Feature Store and Model Registry kept in one free Hugging Face dataset repository.

The backup for when Hopsworks is unavailable. It behaves like the local store
(parquet tables with upserts, versioned model folders) and keeps the files in a
Hugging Face repo so that GitHub Actions and the dashboard share them:

    feature_store/<table>_v1.parquet
    model_registry/<model>/<version>/...

Writes are collected during a command and sent as ONE commit by ``flush``. The
hourly and the training job can overlap, so ``flush`` re-applies this job's rows
to the newest remote file and commits against that exact revision; if another
job committed in between, it starts again from the newer version.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import time
from pathlib import Path

import pandas as pd

from ..schemas import FGSpec
from .local import LocalStore

log = logging.getLogger(__name__)

FLUSH_ATTEMPTS = 5


class HuggingFaceStore(LocalStore):
    backend_name = "huggingface"

    def __init__(self, repo_id: str, token: str, cache_dir: Path | None = None, api=None, refresh_s: float = 240.0):
        if not repo_id or "/" not in repo_id:
            raise RuntimeError("HF_REPO is not set. Use your-username/agentweather-store.")
        if not token:
            raise RuntimeError("HF_TOKEN is not set. Create a token with write access in your Hugging Face settings.")
        super().__init__(Path(cache_dir or tempfile.mkdtemp(prefix="aw_hf_")))
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi(token=token)
        self.api, self.repo_id, self.refresh_s = api, repo_id, refresh_s
        self._rows: dict[str, tuple[FGSpec, list[pd.DataFrame]]] = {}
        self._models: list[tuple[str, int]] = []
        self._pulled_at = 0.0
        self._revision: str | None = None

    # --------------------------------------------------------------- syncing
    def _head(self) -> str | None:
        from huggingface_hub.errors import RepositoryNotFoundError

        try:
            return self.api.repo_info(self.repo_id, repo_type="dataset").sha
        except RepositoryNotFoundError:
            return None

    def _pull(self, force: bool = False) -> None:
        """Download new versions, unless this process still has unsent rows or pulled moments ago."""
        if self._rows or self._models:
            return
        if not force and self._pulled_at and time.monotonic() - self._pulled_at < self.refresh_s:
            return
        head = self._head()
        if head is not None and head != self._revision:
            self._download(head)
        self._revision, self._pulled_at = head, time.monotonic()

    def _download(self, revision: str) -> None:
        self.api.snapshot_download(self.repo_id, repo_type="dataset", revision=revision, local_dir=str(self.root),
                                   allow_patterns=["feature_store/*", "model_registry/*"])

    def verify(self) -> str:
        """Prove that the token works and may write (creates the private repo if it does not exist yet)."""
        user = self.api.whoami()["name"]
        self.api.create_repo(self.repo_id, repo_type="dataset", private=True, exist_ok=True)
        return f"signed in as {user}, repo {self.repo_id}"

    def flush(self) -> None:
        """Send everything written since the last flush as one commit."""
        if not self._rows and not self._models:
            return
        from huggingface_hub import CommitOperationAdd
        from huggingface_hub.errors import HfHubHTTPError

        for attempt in range(1, FLUSH_ATTEMPTS + 1):
            head = self._head()
            if head is None:
                self.api.create_repo(self.repo_id, repo_type="dataset", private=True, exist_ok=True)
                head = self._head()
            if head != self._revision:
                self._rebase(head)
            files = [self._path(spec) for spec, _ in self._rows.values()]
            for name, version in self._models:
                files += [p for p in (self.mr_dir / name / str(version)).rglob("*") if p.is_file()]
            ops = [CommitOperationAdd(path_in_repo=p.relative_to(self.root).as_posix(), path_or_fileobj=str(p)) for p in files]
            try:
                info = self.api.create_commit(self.repo_id, ops, repo_type="dataset", parent_commit=head,
                                              commit_message=f"Update {len(files)} files")
            except HfHubHTTPError as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if attempt == FLUSH_ATTEMPTS or status in (401, 403):
                    raise
                log.warning("Hugging Face commit attempt %d failed (%s); retrying on the newest version", attempt, status)
                time.sleep(min(2.0**attempt, 20.0))
                continue
            self._revision, self._pulled_at = info.oid, time.monotonic()
            self._rows, self._models = {}, []
            log.info("store[huggingface]: committed %d files to %s", len(files), self.repo_id)
            return

    def _rebase(self, head: str) -> None:
        """Another job committed: take its files, then apply this job's rows and models on top."""
        keep = Path(tempfile.mkdtemp(prefix="aw_hf_models_"))
        try:
            mine = []
            for i, (name, version) in enumerate(self._models):
                shutil.move(str(self.mr_dir / name / str(version)), str(keep / str(i)))
                mine.append((name, keep / str(i)))
            self._download(head)
            self._revision = head
            for spec, frames in self._rows.values():
                for df in frames:
                    super()._insert(spec, df)
            self._models = [(name, self._add_version(name, path)) for name, path in mine]
        finally:
            shutil.rmtree(keep, ignore_errors=True)

    def _add_version(self, name: str, path: Path) -> int:
        root = self.mr_dir / name
        root.mkdir(parents=True, exist_ok=True)
        version = max((int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit()), default=0) + 1
        shutil.copytree(path, root / str(version))
        return version

    # ----------------------------------------------------------------- store
    def _insert(self, spec: FGSpec, df: pd.DataFrame) -> None:
        self._pull()
        super()._insert(spec, df)
        self._rows.setdefault(spec.name, (spec, []))[1].append(df.copy())

    def _read(self, spec: FGSpec, start, end) -> pd.DataFrame:
        self._pull()
        return super()._read(spec, start, end)

    def save_model(self, name: str, local_dir: Path, metrics: dict[str, float], description: str) -> int:
        self._pull()
        version = super().save_model(name, local_dir, metrics, description)
        self._models.append((name, version))
        return version

    def load_latest_model(self, name: str, dest_dir: Path) -> tuple[Path, int] | None:
        self._pull()
        return super().load_latest_model(name, dest_dir)
