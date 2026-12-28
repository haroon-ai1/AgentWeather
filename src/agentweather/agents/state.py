"""Shared graph state, run context and Forecast Ledger persistence."""

from __future__ import annotations

import logging
import operator
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

import pandas as pd

from ..config import Settings
from ..store import Store
from ..utils import from_json, new_id, utc_now
from .llm import LLMClient

log = logging.getLogger(__name__)


class AgentState(TypedDict, total=False):
    run_id: str
    run_time: pd.Timestamp
    trigger: str
    force_report: bool
    force_drift: bool
    previous: dict  # ledger state saved by the previous run
    features: Any  # pd.DataFrame of recent features
    forecast: Any  # pd.DataFrame, one row per target hour
    forecast_meta: dict
    champions: dict  # target -> {family, version, val_rmse, ...}
    alerts: list[dict]
    new_alerts: list[dict]
    report: dict | None
    report_reason: str
    drift: list[dict]
    retrain_requested: bool
    decisions: Annotated[list[dict], operator.add]
    errors: Annotated[list[str], operator.add]


@dataclass
class RunContext:
    settings: Settings
    store: Store
    llm: LLMClient
    run_id: str
    run_time: pd.Timestamp
    model_cache_dir: str | None = None
    models: dict = field(default_factory=dict)  # loaded champions, reused across nodes


def decision(state_or_ctx: Any, agent: str, decision_text: str, reason: str, details: Any = None) -> dict:
    """Build an agent-decision log entry (also echoed to the console)."""
    from ..utils import to_json

    run_id = state_or_ctx.run_id if isinstance(state_or_ctx, RunContext) else state_or_ctx.get("run_id", "")
    log.info("[%s] %s — %s", agent, decision_text, reason)
    return {
        "decision_id": new_id("dec"),
        "run_id": run_id,
        "timestamp": utc_now(),
        "agent": agent,
        "decision": decision_text,
        "reason": reason,
        "details": to_json(details) if details is not None else "",
    }


def load_previous_state(store: Store, now: pd.Timestamp | None = None) -> dict:
    """State saved by the most recent successful run of the graph (empty on the first run)."""
    now = now if now is not None else utc_now()
    try:
        runs = store.read("ledger_runs", start=now - pd.Timedelta(days=30))
    except Exception as exc:  # noqa: BLE001
        log.warning("could not read previous ledger state: %s", exc)
        return {}
    if runs.empty:
        return {}
    runs = runs[runs["status"].isin(["ok", "partial"])].sort_values("run_time")
    if runs.empty:
        return {}
    last = runs.iloc[-1]
    state = from_json(last.get("state_json"), default={}) or {}
    state["_previous_run_id"] = last["run_id"]
    state["_previous_run_time"] = str(last["run_time"])
    return state
