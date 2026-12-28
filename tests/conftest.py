import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    """Local-store settings with fake keys; never touches the network or Hopsworks."""
    env = {
        "STORE_BACKEND": "local",
        "LOCAL_DATA_DIR": str(tmp_path / "data"),
        "OPENWEATHER_API_KEY": "test",
        "AQICN_TOKEN": "test",
        "GROQ_API_KEY": "test",
        "GROQ_MODELS": "model-a,model-b",
        "LSTM_EPOCHS": "3",
        "RF_ESTIMATORS": "20",
        "VAL_DAYS": "7",
        "MIN_TRAIN_ROWS": "200",
        "SHAP_SAMPLE_SIZE": "30",
        "LLM_MAX_RETRIES": "1",
    }
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    for k in ("HOPSWORKS_API_KEY", "FALLBACK_LLM_BASE_URL", "DRIFT_WEBHOOK_URL", "GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY"):
        monkeypatch.delenv(k, raising=False)
    from agentweather.config import get_settings, reset_settings_cache
    from agentweather.store import reset_store

    reset_settings_cache()
    reset_store()
    yield get_settings()
    reset_settings_cache()
    reset_store()


@pytest.fixture()
def store(settings):
    from agentweather.store.local import LocalStore

    return LocalStore(settings.local_data_dir)


@pytest.fixture()
def sim():
    import pandas as pd

    from agentweather.devtools.simulator import SimulatedAPIs, install, uninstall

    s = install(SimulatedAPIs(now=pd.Timestamp("2026-12-01 10:20", tz="UTC").to_pydatetime()))
    yield s
    uninstall()
