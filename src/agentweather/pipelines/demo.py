"""Offline end-to-end demo: simulated APIs + simulated LLM + local store.

Runs the real pipelines (backfill → training → hourly ingestion + agents) for
a number of simulated hours, injects a source outage (imputation, degraded
runs), a smog episode (alerts, data and model drift, retraining) and LLM
failures (fallback chain, failure log). Use it to see every dashboard panel
populated before the real deployment has accumulated data.
"""

from __future__ import annotations

import dataclasses
import logging
import shutil
from datetime import timedelta
from pathlib import Path

from ..agents.graph import run_agents
from ..agents.llm import LLMClient
from ..config import PROJECT_ROOT, get_settings
from ..devtools.fake_llm import SimulatedLLM
from ..devtools.simulator import SimulatedAPIs, install, uninstall
from ..store.local import LocalStore
from ..utils import floor_hour, utc_now
from .feature_pipeline import run_backfill, run_hourly
from .results import write_results
from .training_pipeline import run_training

log = logging.getLogger(__name__)


def run_demo(days: int = 400, hours: int = 48, data_dir: str | Path | None = None, lstm_epochs: int = 12) -> Path:
    base = get_settings()
    data_dir = Path(data_dir or PROJECT_ROOT / "data" / "demo")
    if data_dir.exists():
        shutil.rmtree(data_dir)
    settings = dataclasses.replace(
        base,
        store_backend="local",
        local_data_dir=data_dir,
        openweather_api_key="simulated",
        aqicn_token="simulated",
        groq_api_key="simulated",
        fallback_llm_base_url=None,
        lstm_epochs=min(base.lstm_epochs, lstm_epochs),
        model_drift_min_pairs=12,
    )
    store = LocalStore(data_dir)
    start = floor_hour(utc_now()) - timedelta(hours=hours)
    sim = install(SimulatedAPIs(now=start.to_pydatetime()))
    try:
        log.info("DEMO: backfill %d days", days)
        run_backfill(store, settings, days=days, end=start)
        log.info("DEMO: initial training")
        run_training(store, settings, reason="initial")
        llm = LLMClient(settings, "demo", post=SimulatedLLM(), sleep=lambda _s: None)
        outage_at, outage_len, smog_at = max(2, hours // 4), 3, max(3, hours // 2)
        for i in range(1, hours + 1):
            now = start + timedelta(hours=i, minutes=7)
            sim.now = now.to_pydatetime()
            if i == outage_at:
                sim.fail_sources = {"aqicn", "openweather_current", "openweather_air"}
                log.info("DEMO: simulating an OpenWeather + AQICN outage for %d hours", outage_len)
            if i == outage_at + outage_len:
                sim.fail_sources = set()
            if i == smog_at:
                sim.offsets = {"pm2_5": 140.0, "pm10": 220.0}
                sim.offsets_after = (now - timedelta(hours=8)).floor("h")
                log.info("DEMO: injecting a smog episode (PM2.5 +140 µg/m³)")
            feats = run_hourly(store, settings, now=now)
            out = run_agents(store, settings, features=feats.frame, now=now, llm=llm, force_drift=(i == hours))
            if out["state"].get("retrain_requested"):
                log.info("DEMO: drift agent requested retraining")
                run_training(store, settings, reason="drift")
        path = write_results(PROJECT_ROOT / "docs" / "RESULTS_demo.md", store, settings)
    finally:
        uninstall()
    print()
    print(f"Demo data written to {data_dir}")
    print(f"Results summary: {path}")
    print("Open the dashboard on the demo data with:")
    print(f"  STORE_BACKEND=local LOCAL_DATA_DIR={data_dir} streamlit run dashboard/app.py")
    return data_dir
