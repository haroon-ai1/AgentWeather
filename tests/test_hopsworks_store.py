"""Exercise the Hopsworks backend against an in-memory fake of the client API.

The fake mirrors the calls the backend makes (login, feature store, feature
groups with select_all/filter/read, model registry with create_model/save,
get_models/download), so wiring mistakes are caught without network access.
"""

import shutil
import sys
import types
from pathlib import Path

import pandas as pd


class _Feature:
    def __init__(self, name):
        self.name = name

    def __ge__(self, other):
        return ("ge", self.name, pd.Timestamp(other))

    def __le__(self, other):
        return ("le", self.name, pd.Timestamp(other))


class _Cond:
    def __init__(self, parts):
        self.parts = parts

    def __and__(self, other):
        return _Cond(self.parts + (other.parts if isinstance(other, _Cond) else [other]))


class _Query:
    def __init__(self, fg, cond=None):
        self.fg, self.cond = fg, cond

    def filter(self, cond):
        return _Query(self.fg, cond if isinstance(cond, _Cond) else _Cond([cond]))

    def read(self, dataframe_type="pandas"):
        df = self.fg.data.copy()
        for op, col, value in (self.cond.parts if self.cond else []):
            ts = pd.to_datetime(df[col], utc=True)
            value = value.tz_localize("UTC") if value.tzinfo is None else value
            df = df[ts >= value] if op == "ge" else df[ts <= value]
        # Hopsworks returns naive UTC timestamps
        for c in df.columns:
            if isinstance(df[c].dtype, pd.DatetimeTZDtype):
                df[c] = df[c].dt.tz_convert(None)
        return df


class _FG:
    def __init__(self, name, primary_key):
        self.name, self.primary_key, self.data, self.id = name, primary_key, pd.DataFrame(), None

    def insert(self, df, operation="upsert", write_options=None):
        self.id = 1
        self.data = pd.concat([self.data, df], ignore_index=True).drop_duplicates(self.primary_key, keep="last")
        return None, None

    def select_all(self):
        return _Query(self)

    def get_feature(self, name):
        return _FeatureWrapper(name)

    def read(self, dataframe_type="pandas"):
        return _Query(self).read()


class _FeatureWrapper(_Feature):
    def __ge__(self, other):
        return _Cond([super().__ge__(other)])

    def __le__(self, other):
        return _Cond([super().__le__(other)])


class _FS:
    def __init__(self):
        self.fgs = {}

    def get_or_create_feature_group(self, name, version, description, primary_key, event_time, online_enabled,
                                    statistics_config):
        assert event_time and primary_key and statistics_config is False
        return self.fgs.setdefault((name, version), _FG(name, primary_key))

    def get_feature_group(self, name, version):
        fg = self.fgs.get((name, version))
        return fg if fg is not None and fg.id else None


class _Model:
    def __init__(self, reg, name, metrics):
        self.reg, self.name, self.metrics, self.version = reg, name, metrics, None

    def save(self, path):
        versions = self.reg.models.setdefault(self.name, {})
        self.version = len(versions) + 1
        dest = self.reg.root / self.name / str(self.version)
        shutil.copytree(path, dest)
        versions[self.version] = self
        return self

    def download(self, local_path):
        out = Path(local_path) / "download"
        shutil.copytree(self.reg.root / self.name / str(self.version), out)
        return str(out)


class _MR:
    def __init__(self, root):
        self.root, self.models = Path(root), {}
        self.python = types.SimpleNamespace(create_model=self._create)

    def _create(self, name, metrics, description):
        assert all(isinstance(v, float) for v in metrics.values())
        return _Model(self, name, metrics)

    def get_models(self, name):
        if name not in self.models:
            raise RuntimeError("RestAPIError: model not found")
        return list(self.models[name].values())


def test_hopsworks_backend_roundtrip(settings, monkeypatch, tmp_path):
    fs, mr = _FS(), _MR(tmp_path / "registry")
    project = types.SimpleNamespace(name="demo", get_feature_store=lambda: fs, get_model_registry=lambda: mr)
    fake = types.ModuleType("hopsworks")
    fake.login = lambda **kw: project
    monkeypatch.setitem(sys.modules, "hopsworks", fake)
    monkeypatch.setenv("HOPSWORKS_API_KEY", "key")
    from agentweather.config import reset_settings_cache, get_settings
    from agentweather.store.hopsworks_store import HopsworksStore

    reset_settings_cache()
    store = HopsworksStore(get_settings())

    assert store.read("alerts").empty  # feature group does not exist yet
    t = pd.date_range("2026-01-01", periods=5, freq="h", tz="UTC")
    rows = pd.DataFrame({"decision_id": [f"d{i}" for i in range(5)], "run_id": "r", "timestamp": t,
                         "agent": "a", "decision": "x", "reason": "", "details": ""})
    assert store.insert("agent_decisions", rows) == 5
    out = store.read("agent_decisions", start=t[2], end=t[3])
    assert list(out["decision_id"]) == ["d2", "d3"]
    assert str(out["timestamp"].dt.tz) == "UTC"

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "meta.json").write_text("{}")
    assert store.load_latest_model("aw_temperature_c", tmp_path / "cache") is None
    assert store.save_model("aw_temperature_c", model_dir, {"val_rmse": 1.0, "skip": float("nan")}, "d") == 1
    assert store.save_model("aw_temperature_c", model_dir, {"val_rmse": 0.9}, "d") == 2
    path, version = store.load_latest_model("aw_temperature_c", tmp_path / "cache")
    assert version == 2 and (path / "meta.json").exists()
