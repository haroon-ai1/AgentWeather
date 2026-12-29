"""Feature-group definitions and dtype enforcement.

Hopsworks fixes a feature group's schema on the first insert, so every later
insert must use exactly the same column types. All writes go through
``enforce_schema`` to guarantee that (ints never become floats because of a
NaN, strings never become objects of mixed type, timestamps are UTC).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .metrics import RAW_VALUE_COLUMNS

STRING, FLOAT, INT, TIMESTAMP = "string", "float", "int", "timestamp"

# Text columns are truncated so a single runaway LLM response cannot bloat a row.
MAX_TEXT_CHARS = 8000


@dataclass(frozen=True)
class FGSpec:
    name: str
    description: str
    primary_key: list[str]
    event_time: str
    columns: dict[str, str] = field(default_factory=dict)  # empty = dynamic schema
    version: int = 1


def _cols(**kwargs: str) -> dict[str, str]:
    return dict(kwargs)


FEATURE_GROUPS: dict[str, FGSpec] = {
    "raw_observations": FGSpec(
        name="aw_raw_observations",
        description="Raw hourly observations per source (Open-Meteo, OpenWeather, AQICN), time-aligned to the hour (UTC).",
        primary_key=["obs_key"],
        event_time="timestamp",
        columns={
            "obs_key": STRING,
            "source": STRING,
            "timestamp": TIMESTAMP,
            "ingested_at": TIMESTAMP,
            **{c: FLOAT for c in RAW_VALUE_COLUMNS},
        },
    ),
    "weather_features": FGSpec(
        name="aw_weather_features",
        description="Fused, imputed hourly features plus 24h-ahead targets for the AgentWeather forecasting models.",
        primary_key=["ts"],
        event_time="timestamp",
        columns={},  # dynamic, see enforce_feature_frame
    ),
    "forecast_ledger": FGSpec(
        name="aw_forecast_ledger",
        description="Forecast Ledger: every forecast made by the Forecast Agent (time, metric, target time, value, model).",
        primary_key=["forecast_id"],
        event_time="created_at",
        columns=_cols(
            forecast_id=STRING,
            run_id=STRING,
            created_at=TIMESTAMP,
            feature_time=TIMESTAMP,
            target_time=TIMESTAMP,
            horizon_h=INT,
            metric=STRING,
            value=FLOAT,
            unit=STRING,
            model_family=STRING,
            model_version=INT,
            is_fallback=INT,
        ),
    ),
    "ledger_runs": FGSpec(
        name="aw_ledger_runs",
        description="Forecast Ledger run state: one row per LangGraph run with the shared state carried to the next run.",
        primary_key=["run_id"],
        event_time="run_time",
        columns=_cols(
            run_id=STRING,
            run_time=TIMESTAMP,
            trigger=STRING,
            status=STRING,
            n_forecasts=INT,
            n_alerts=INT,
            n_new_alerts=INT,
            report_generated=INT,
            drift_checked=INT,
            retrain_requested=INT,
            duration_s=FLOAT,
            errors=STRING,
            state_json=STRING,
        ),
    ),
    "alerts": FGSpec(
        name="aw_alerts",
        description="Hazard alerts written by the Alert Agent for the public, sensitive groups and outdoor workers.",
        primary_key=["alert_id"],
        event_time="created_at",
        columns=_cols(
            alert_id=STRING,
            run_id=STRING,
            created_at=TIMESTAMP,
            alert_key=STRING,
            metric=STRING,
            level=STRING,
            audience=STRING,
            title=STRING,
            message=STRING,
            rule=STRING,
            value=FLOAT,
            threshold=FLOAT,
            window_start=TIMESTAMP,
            window_end=TIMESTAMP,
            is_new=INT,
            text_source=STRING,
        ),
    ),
    "weather_reports": FGSpec(
        name="aw_weather_reports",
        description="News-style weather reports written by the Weather Report Agent.",
        primary_key=["report_id"],
        event_time="created_at",
        columns=_cols(
            report_id=STRING,
            run_id=STRING,
            created_at=TIMESTAMP,
            trigger=STRING,
            headline=STRING,
            body=STRING,
            text_source=STRING,
            model=STRING,
            headline_ur=STRING,
            body_ur=STRING,
            source_ur=STRING,
        ),
    ),
    "agent_calls": FGSpec(
        name="aw_agent_calls",
        description="Agent call log: prompt, response, latency and status of every LLM call.",
        primary_key=["call_id"],
        event_time="timestamp",
        columns=_cols(
            call_id=STRING,
            run_id=STRING,
            timestamp=TIMESTAMP,
            agent=STRING,
            provider=STRING,
            model=STRING,
            attempt=INT,
            prompt=STRING,
            response=STRING,
            latency_ms=FLOAT,
            status=STRING,
            error=STRING,
            prompt_tokens=INT,
            completion_tokens=INT,
        ),
    ),
    "failed_calls": FGSpec(
        name="aw_failed_calls",
        description="Failure log: every LLM call that errored, timed out or returned invalid output.",
        primary_key=["call_id"],
        event_time="timestamp",
        columns=_cols(
            call_id=STRING,
            run_id=STRING,
            timestamp=TIMESTAMP,
            agent=STRING,
            provider=STRING,
            model=STRING,
            attempt=INT,
            prompt=STRING,
            response=STRING,
            latency_ms=FLOAT,
            status=STRING,
            error=STRING,
            prompt_tokens=INT,
            completion_tokens=INT,
        ),
    ),
    "drift_log": FGSpec(
        name="aw_drift_log",
        description="Drift log: every data/model drift check with score, threshold and action taken.",
        primary_key=["drift_id"],
        event_time="timestamp",
        columns=_cols(
            drift_id=STRING,
            run_id=STRING,
            timestamp=TIMESTAMP,
            metric=STRING,
            drift_type=STRING,
            score=FLOAT,
            threshold=FLOAT,
            drifted=INT,
            action_taken=STRING,
            n_live=INT,
            n_reference=INT,
            details=STRING,
        ),
    ),
    "agent_decisions": FGSpec(
        name="aw_agent_decisions",
        description="Every decision taken by an agent node, with its reason.",
        primary_key=["decision_id"],
        event_time="timestamp",
        columns=_cols(
            decision_id=STRING,
            run_id=STRING,
            timestamp=TIMESTAMP,
            agent=STRING,
            decision=STRING,
            reason=STRING,
            details=STRING,
        ),
    ),
    "model_evaluations": FGSpec(
        name="aw_model_evaluations",
        description="Validation metrics for every model trained (RMSE, MAE, R2 and skill vs naive baseline).",
        primary_key=["eval_id"],
        event_time="trained_at",
        columns=_cols(
            eval_id=STRING,
            train_run_id=STRING,
            trained_at=TIMESTAMP,
            target=STRING,
            model_family=STRING,
            rmse=FLOAT,
            mae=FLOAT,
            r2=FLOAT,
            brier=FLOAT,
            roc_auc=FLOAT,
            angular_mae=FLOAT,
            skill_vs_naive=FLOAT,
            beats_baseline=INT,
            is_run_best=INT,
            promoted=INT,
            champion_family=STRING,
            champion_version=INT,
            n_train=INT,
            n_val=INT,
            val_start=TIMESTAMP,
            val_end=TIMESTAMP,
            fit_seconds=FLOAT,
        ),
    ),
    "shap_importance": FGSpec(
        name="aw_shap_importance",
        description="SHAP explanations: global mean |SHAP| per feature and local contributions for the latest row.",
        primary_key=["shap_id"],
        event_time="trained_at",
        columns=_cols(
            shap_id=STRING,
            train_run_id=STRING,
            trained_at=TIMESTAMP,
            target=STRING,
            model_family=STRING,
            kind=STRING,
            feature=STRING,
            rank=INT,
            mean_abs_shap=FLOAT,
            shap_value=FLOAT,
            feature_value=FLOAT,
            base_value=FLOAT,
        ),
    ),
    "pipeline_runs": FGSpec(
        name="aw_pipeline_runs",
        description="One row per feature/backfill/training pipeline run with source health and row counts.",
        primary_key=["run_id"],
        event_time="run_time",
        columns=_cols(
            run_id=STRING,
            run_time=TIMESTAMP,
            pipeline=STRING,
            status=STRING,
            rows_written=INT,
            duration_s=FLOAT,
            sources_json=STRING,
            message=STRING,
        ),
    ),
}

# Integer-typed columns of the dynamic feature frame (everything else numeric is float).
FEATURE_INT_COLUMNS = {"ts", "hour", "day_of_week", "month", "day_of_year", "is_weekend"}
FEATURE_TIMESTAMP_COLUMNS = {"timestamp"}


def to_utc(series: pd.Series) -> pd.Series:
    """Return a tz-aware UTC datetime series whatever came in (naive = UTC)."""
    out = pd.to_datetime(series, errors="coerce", utc=True)
    if not isinstance(out, pd.Series):  # Index or scalar input
        out = pd.Series(out)
    return out.astype("datetime64[ns, UTC]")


def _clean_text(series: pd.Series) -> pd.Series:
    def conv(v: object) -> str:
        if v is None:
            return ""
        if isinstance(v, float) and np.isnan(v):
            return ""
        text = str(v)
        return text if len(text) <= MAX_TEXT_CHARS else text[: MAX_TEXT_CHARS - 15] + " …[truncated]"

    return series.map(conv).astype(object)


def enforce_schema(df: pd.DataFrame, spec: FGSpec) -> pd.DataFrame:
    """Return a copy of ``df`` with exactly the spec's columns and dtypes."""
    if not spec.columns:
        return enforce_feature_frame(df)
    out = pd.DataFrame(index=df.index)
    for col, kind in spec.columns.items():
        values = df[col] if col in df.columns else None
        if kind == STRING:
            out[col] = _clean_text(values if values is not None else pd.Series("", index=df.index))
        elif kind == FLOAT:
            series = pd.to_numeric(values, errors="coerce") if values is not None else np.nan
            out[col] = pd.Series(series, index=df.index, dtype="float64")
            out[col] = out[col].replace([np.inf, -np.inf], np.nan)
        elif kind == INT:
            if values is None:
                out[col] = np.int64(-1)
            else:
                out[col] = pd.to_numeric(values, errors="coerce").fillna(-1).round().astype("int64")
        elif kind == TIMESTAMP:
            out[col] = to_utc(values) if values is not None else pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
        else:  # pragma: no cover - programming error
            raise ValueError(f"unknown column kind {kind}")
    out = out.reset_index(drop=True)
    for col in spec.primary_key:
        if (out[col].astype(str) == "").any():
            raise ValueError(f"{spec.name}: empty primary key in column {col}")
    if out[spec.event_time].isna().any():
        raise ValueError(f"{spec.name}: missing event_time values in {spec.event_time}")
    return out


def enforce_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Dtype rules for the (dynamic) weather feature frame."""
    out = df.copy()
    out.columns = [str(c).lower() for c in out.columns]
    for col in out.columns:
        if col in FEATURE_TIMESTAMP_COLUMNS:
            out[col] = to_utc(out[col])
        elif col in FEATURE_INT_COLUMNS or col.endswith("_imp"):
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(-1).round().astype("int64")
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
            out[col] = out[col].replace([np.inf, -np.inf], np.nan)
    if "ts" not in out.columns or "timestamp" not in out.columns:
        raise ValueError("feature frame needs 'ts' and 'timestamp' columns")
    return out.sort_values("timestamp").reset_index(drop=True)


def normalize_read(df: pd.DataFrame, spec: FGSpec) -> pd.DataFrame:
    """Normalize a frame read back from any store (lower-case names, UTC timestamps)."""
    if df is None or len(df) == 0:
        cols = list(spec.columns) if spec.columns else ["ts", "timestamp"]
        return pd.DataFrame(columns=cols)
    out = df.copy()
    out.columns = [str(c).lower() for c in out.columns]
    ts_cols = (
        [c for c, k in spec.columns.items() if k == TIMESTAMP]
        if spec.columns
        else list(FEATURE_TIMESTAMP_COLUMNS)
    )
    for col in ts_cols:
        if col in out.columns:
            out[col] = to_utc(out[col])
    if spec.columns:
        for col, kind in spec.columns.items():
            if col in out.columns and kind == STRING:
                out[col] = out[col].fillna("").astype(str)
    sort_col = spec.event_time if spec.event_time in out.columns else None
    if sort_col:
        out = out.sort_values(sort_col)
    return out.reset_index(drop=True)
