"""Central configuration.

Every setting can be overridden with an environment variable (or a local `.env`
file). GitHub Actions passes secrets as environment variables, Streamlit Cloud
passes them through `st.secrets`, which the dashboard copies into the
environment before importing this module.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

try:  # optional: load a local .env when developing
    from dotenv import load_dotenv

    load_dotenv(override=False)
except Exception:  # pragma: no cover - dotenv is optional
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    try:
        return float(raw) if raw is not None else default
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    try:
        return int(raw) if raw is not None else default
    except ValueError:
        return default


def _env_list(name: str, default: list[str]) -> list[str]:
    raw = _env(name)
    if raw is None:
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    # ---- location -------------------------------------------------------
    city_name: str = field(default_factory=lambda: _env("CITY_NAME", "Islamabad"))
    latitude: float = field(default_factory=lambda: _env_float("CITY_LAT", 33.6844))
    longitude: float = field(default_factory=lambda: _env_float("CITY_LON", 73.0479))
    local_timezone: str = field(default_factory=lambda: _env("CITY_TIMEZONE", "Asia/Karachi"))

    # ---- storage --------------------------------------------------------
    # "hopsworks" in production, "huggingface" as the free backup, "local" for offline development and tests.
    store_backend: str = field(default_factory=lambda: (_env("STORE_BACKEND", "hopsworks") or "hopsworks").lower())
    local_data_dir: Path = field(
        default_factory=lambda: Path(_env("LOCAL_DATA_DIR", str(PROJECT_ROOT / "data")))
    )
    hopsworks_project: str | None = field(default_factory=lambda: _env("HOPSWORKS_PROJECT"))
    hopsworks_api_key: str | None = field(default_factory=lambda: _env("HOPSWORKS_API_KEY"))
    hopsworks_host: str | None = field(default_factory=lambda: _env("HOPSWORKS_HOST"))
    hf_token: str | None = field(default_factory=lambda: _env("HF_TOKEN"))
    hf_repo: str | None = field(default_factory=lambda: _env("HF_REPO"))  # e.g. your-username/agentweather-store

    # ---- data sources ---------------------------------------------------
    openweather_api_key: str | None = field(default_factory=lambda: _env("OPENWEATHER_API_KEY"))
    aqicn_token: str | None = field(default_factory=lambda: _env("AQICN_TOKEN"))
    # Optional AQICN station, e.g. "islamabad" or "@8669". Empty = nearest to lat/lon.
    aqicn_station: str | None = field(default_factory=lambda: _env("AQICN_STATION"))
    http_timeout_s: float = field(default_factory=lambda: _env_float("HTTP_TIMEOUT_S", 30.0))

    # ---- pipeline windows ------------------------------------------------
    backfill_days: int = field(default_factory=lambda: _env_int("BACKFILL_DAYS", 730))
    hourly_refresh_days: int = field(default_factory=lambda: _env_int("HOURLY_REFRESH_DAYS", 7))
    raw_refetch_hours: int = field(default_factory=lambda: _env_int("RAW_REFETCH_HOURS", 72))

    # ---- training --------------------------------------------------------
    val_days: int = field(default_factory=lambda: _env_int("VAL_DAYS", 21))
    embargo_hours: int = field(default_factory=lambda: _env_int("EMBARGO_HOURS", 24))
    min_train_rows: int = field(default_factory=lambda: _env_int("MIN_TRAIN_ROWS", 24 * 30))
    lstm_epochs: int = field(default_factory=lambda: _env_int("LSTM_EPOCHS", 30))
    rf_estimators: int = field(default_factory=lambda: _env_int("RF_ESTIMATORS", 120))
    shap_sample_size: int = field(default_factory=lambda: _env_int("SHAP_SAMPLE_SIZE", 150))
    random_seed: int = field(default_factory=lambda: _env_int("RANDOM_SEED", 42))
    # a new model replaces the champion only if its validation RMSE is at least this much lower (relative)
    promotion_min_improvement: float = field(default_factory=lambda: _env_float("PROMOTION_MIN_IMPROVEMENT", 0.005))

    # ---- LLM --------------------------------------------------------------
    groq_api_key: str | None = field(default_factory=lambda: _env("GROQ_API_KEY"))
    groq_base_url: str = field(
        default_factory=lambda: _env("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
    )
    # Tried in order; the first that answers with valid output wins.
    groq_models: list[str] = field(
        default_factory=lambda: _env_list(
            "GROQ_MODELS", ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
        )
    )
    # Optional second provider (any OpenAI-compatible endpoint, e.g. OpenRouter or Gemini).
    fallback_llm_base_url: str | None = field(default_factory=lambda: _env("FALLBACK_LLM_BASE_URL"))
    fallback_llm_api_key: str | None = field(default_factory=lambda: _env("FALLBACK_LLM_API_KEY"))
    fallback_llm_model: str | None = field(default_factory=lambda: _env("FALLBACK_LLM_MODEL"))
    llm_timeout_s: float = field(default_factory=lambda: _env_float("LLM_TIMEOUT_S", 45.0))
    llm_max_retries: int = field(default_factory=lambda: _env_int("LLM_MAX_RETRIES", 2))

    # ---- agents -----------------------------------------------------------
    report_hour_local: int = field(default_factory=lambda: _env_int("REPORT_HOUR_LOCAL", 7))
    drift_check_every_hours: int = field(default_factory=lambda: _env_int("DRIFT_CHECK_EVERY_HOURS", 6))
    drift_live_window_hours: int = field(default_factory=lambda: _env_int("DRIFT_LIVE_WINDOW_HOURS", 168))
    drift_seasonal_window_days: int = field(default_factory=lambda: _env_int("DRIFT_SEASONAL_WINDOW_DAYS", 21))
    data_drift_psi_threshold: float = field(default_factory=lambda: _env_float("DATA_DRIFT_PSI_THRESHOLD", 0.25))
    model_drift_ratio_threshold: float = field(
        default_factory=lambda: _env_float("MODEL_DRIFT_RATIO_THRESHOLD", 1.5)
    )
    model_drift_window_hours: int = field(default_factory=lambda: _env_int("MODEL_DRIFT_WINDOW_HOURS", 72))
    model_drift_min_pairs: int = field(default_factory=lambda: _env_int("MODEL_DRIFT_MIN_PAIRS", 24))
    retrain_cooldown_hours: int = field(default_factory=lambda: _env_int("RETRAIN_COOLDOWN_HOURS", 12))
    drift_webhook_url: str | None = field(default_factory=lambda: _env("DRIFT_WEBHOOK_URL"))

    @property
    def use_hopsworks(self) -> bool:
        return self.store_backend == "hopsworks"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    """Used by tests after changing environment variables."""
    get_settings.cache_clear()
