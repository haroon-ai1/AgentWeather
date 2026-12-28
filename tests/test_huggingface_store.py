"""The Hugging Face backup store against an in-memory stand-in for the Hub."""

import shutil
from pathlib import Path
from types import SimpleNamespace

import httpx
import pandas as pd
import pytest
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError

from agentweather.__main__ import copy_store
from agentweather.store.huggingface_store import HuggingFaceStore
from agentweather.store.local import LocalStore


def _error(cls, status):
    r = httpx.Response(status, request=httpx.Request("POST", "https://huggingface.co"))
    return cls("stand-in", response=r)


class FakeHub:
    def __init__(self, root: Path):
        self.root, self.n, self.exists, self.before_commit = root, 0, False, None

    def repo_info(self, repo_id, repo_type):
        if not self.exists:
            raise _error(RepositoryNotFoundError, 404)
        return SimpleNamespace(sha=str(self.n))

    def create_repo(self, repo_id, repo_type, private, exist_ok):
        assert private
        self.exists = True

    def snapshot_download(self, repo_id, repo_type, revision, local_dir, allow_patterns):
        shutil.copytree(self.root, local_dir, dirs_exist_ok=True)

    def create_commit(self, repo_id, operations, repo_type, parent_commit, commit_message):
        if self.before_commit:
            hook, self.before_commit = self.before_commit, None
            hook()
        if parent_commit != str(self.n):
            raise _error(HfHubHTTPError, 412)
        for op in operations:
            dest = self.root / op.path_in_repo
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(op.path_or_fileobj, dest)
        self.n += 1
        return SimpleNamespace(oid=str(self.n))


@pytest.fixture()
def hub(tmp_path):
    (tmp_path / "hub").mkdir()
    return FakeHub(tmp_path / "hub")


def job(hub, tmp_path, name):
    return HuggingFaceStore("me/store", "token", cache_dir=tmp_path / name, api=hub, refresh_s=0)


def run_row(i):
    return pd.DataFrame([{"run_id": f"r{i}", "run_time": pd.Timestamp("2026-12-01", tz="UTC") + pd.Timedelta(hours=i),
                          "pipeline": "test", "status": "ok"}])


def model_dir(tmp_path, text):
    d = tmp_path / f"m_{text}"
    d.mkdir()
    (d / "model.txt").write_text(text)
    return d


def test_one_commit_per_job_and_next_job_sees_it(hub, tmp_path, monkeypatch):
    a = job(hub, tmp_path, "a")
    assert a.read("pipeline_runs").empty
    a.insert("pipeline_runs", run_row(1))
    a.insert("pipeline_runs", run_row(2))
    a.save_model("aw_aqi", model_dir(tmp_path, "one"), {"val_rmse": 1.0}, "first")
    assert hub.n == 0
    a.flush()
    a.flush()
    assert hub.n == 1
    b = job(hub, tmp_path, "b")
    assert list(b.read("pipeline_runs")["run_id"]) == ["r1", "r2"]
    path, version = b.load_latest_model("aw_aqi", tmp_path / "dest")
    assert version == 1 and (path / "model.txt").read_text() == "one"


def test_overlapping_jobs_lose_nothing(hub, tmp_path, monkeypatch):
    monkeypatch.setattr("agentweather.store.huggingface_store.time.sleep", lambda s: None)
    first = job(hub, tmp_path, "first")
    first.insert("pipeline_runs", run_row(0))
    first.flush()
    a, b = job(hub, tmp_path, "a"), job(hub, tmp_path, "b")
    for i, s in ((1, a), (2, b)):
        s.insert("pipeline_runs", run_row(i))
        s.save_model("aw_aqi", model_dir(tmp_path, f"v{i}"), {}, "")
    hub.before_commit = b.flush  # b commits while a is committing
    a.flush()
    c = job(hub, tmp_path, "c")
    assert sorted(c.read("pipeline_runs")["run_id"]) == ["r0", "r1", "r2"]
    path, version = c.load_latest_model("aw_aqi", tmp_path / "dest")
    assert version == 2 and (path / "model.txt").read_text() == "v1"


def test_missing_settings_are_explained(tmp_path):
    with pytest.raises(RuntimeError, match="HF_REPO"):
        HuggingFaceStore("", "x", cache_dir=tmp_path / "x")
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        HuggingFaceStore("me/store", "", cache_dir=tmp_path / "x")


def test_copy_to_another_store(hub, tmp_path):
    a = job(hub, tmp_path, "a")
    a.insert("pipeline_runs", run_row(1))
    target = LocalStore(tmp_path / "target")
    assert copy_store(a, target)["pipeline_runs"] == 1
    assert len(target.read("pipeline_runs")) == 1
