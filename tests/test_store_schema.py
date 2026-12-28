import numpy as np
import pandas as pd
import pytest

from agentweather.schemas import FEATURE_GROUPS, MAX_TEXT_CHARS, enforce_schema


def test_enforce_schema_types():
    spec = FEATURE_GROUPS["drift_log"]
    df = pd.DataFrame([{"drift_id": "d1", "run_id": "r", "timestamp": pd.Timestamp("2026-01-01 05:00"),
                        "metric": "aqi", "drift_type": "data", "score": np.inf, "threshold": 0.25,
                        "drifted": np.nan, "details": "x" * (MAX_TEXT_CHARS + 50)}])
    out = enforce_schema(df, spec)
    assert list(out.columns) == list(spec.columns)
    assert str(out["timestamp"].dt.tz) == "UTC"
    assert out["drifted"].dtype == np.int64 and out["drifted"].iloc[0] == -1
    assert np.isnan(out["score"].iloc[0])
    assert len(out["details"].iloc[0]) <= MAX_TEXT_CHARS
    assert out["n_live"].iloc[0] == -1  # missing int column → -1


def test_enforce_schema_rejects_empty_primary_key():
    with pytest.raises(ValueError):
        enforce_schema(pd.DataFrame([{"drift_id": "", "timestamp": pd.Timestamp("2026-01-01", tz="UTC")}]),
                       FEATURE_GROUPS["drift_log"])


def test_local_store_upsert_filter_and_registry(store, tmp_path):
    t = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")
    rows = pd.DataFrame({"decision_id": ["a", "b", "c"], "run_id": "r", "timestamp": t, "agent": "x",
                         "decision": ["1", "2", "3"], "reason": "", "details": ""})
    store.insert("agent_decisions", rows)
    store.insert("agent_decisions", pd.DataFrame([{**rows.iloc[1].to_dict(), "decision": "updated"}]))
    out = store.read("agent_decisions")
    assert len(out) == 3 and out.set_index("decision_id").loc["b", "decision"] == "updated"
    assert len(store.read("agent_decisions", start=t[1])) == 2

    model_dir = tmp_path / "m"
    model_dir.mkdir()
    (model_dir / "meta.json").write_text("{}")
    assert store.save_model("aw_test", model_dir, {"val_rmse": 1.0}, "d") == 1
    assert store.save_model("aw_test", model_dir, {"val_rmse": 0.5}, "d") == 2
    path, version = store.load_latest_model("aw_test", tmp_path / "cache")
    assert version == 2 and (path / "meta.json").exists()
    assert store.load_latest_model("aw_missing", tmp_path / "cache") is None
