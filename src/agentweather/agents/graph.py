"""The LangGraph graph: four agents sharing state through the Forecast Ledger.

    START → load_ledger → forecast_agent → alert_agent ─┬─(report due)→ weather_report_agent ─┐
                                                        └─(not due)──────────────────────────┴→ drift_agent → save_ledger → END

``load_ledger`` restores the state saved by the previous run (active alerts,
last report, last drift check, last retrain request) and ``save_ledger``
persists the new state plus every decision and LLM call. Every agent node is
wrapped so an unexpected error is logged as a decision and the rest of the
graph still runs.
"""

from __future__ import annotations

import functools
import logging
import time
import traceback

import pandas as pd
from langgraph.graph import END, START, StateGraph

from ..config import Settings, get_settings
from ..store import Store, get_store
from ..utils import run_id as make_run_id
from ..utils import to_json, utc_now, write_github_output
from .alert_agent import alert_node
from .drift_agent import drift_node
from .forecast_agent import forecast_node
from .llm import LLMClient
from .report_agent import report_due, report_node
from .state import AgentState, RunContext, decision, load_previous_state

log = logging.getLogger(__name__)


def safe(name: str, fn, ctx: RunContext):
    # (no functools.wraps: LangGraph inspects the node signature and must only see `state`)
    def wrapper(state: AgentState) -> dict:
        started = time.monotonic()
        try:
            out = fn(state, ctx)
        except Exception as exc:  # noqa: BLE001 - keep the graph alive
            log.error("%s crashed: %s\n%s", name, exc, traceback.format_exc())
            return {"decisions": [decision(ctx, name, "node error", f"{type(exc).__name__}: {exc}")],
                    "errors": [f"{name}: {type(exc).__name__}: {exc}"]}
        log.info("%s finished in %.1fs", name, time.monotonic() - started)
        return out

    wrapper.__name__ = name
    return wrapper


def load_ledger_node(state: AgentState, ctx: RunContext) -> dict:
    previous = load_previous_state(ctx.store, ctx.run_time)
    note = f"previous run {previous.get('_previous_run_id')}" if previous else "first run (no ledger state)"
    return {"previous": previous, "decisions": [decision(ctx, "ledger", "load shared state", note,
                                                          {k: v for k, v in previous.items() if not k.startswith("_")})]}


def route_after_alerts(state: AgentState, ctx: RunContext) -> str:
    due, _ = report_due(state, ctx)
    return "weather_report_agent" if due else "drift_agent"


def report_gate_node(state: AgentState, ctx: RunContext) -> dict:
    """Records why the report agent will or will not run (the routing itself is a conditional edge)."""
    due, why = report_due(state, ctx)
    return {"report_reason": why,
            "decisions": [decision(ctx, "weather_report_agent", "run" if due else "skip", why)]}


def save_ledger_node(state: AgentState, ctx: RunContext) -> dict:
    prev = state.get("previous") or {}
    alerts = state.get("alerts") or []
    report = state.get("report")
    local_today = ctx.run_time.tz_convert(ctx.settings.local_timezone).date().isoformat()
    drift_ran = bool(state.get("drift"))
    new_state = {
        "active_alert_keys": sorted({a["alert_key"] for a in alerts}) if state.get("forecast") is not None
        else prev.get("active_alert_keys", []),
        "last_report_time": report["created_at"].isoformat() if report else prev.get("last_report_time"),
        "last_report_local_date": local_today if report else prev.get("last_report_local_date"),
        "last_report_id": report["report_id"] if report else prev.get("last_report_id"),
        "last_drift_check": ctx.run_time.isoformat() if drift_ran else prev.get("last_drift_check"),
        "last_retrain_request": ctx.run_time.isoformat() if state.get("retrain_requested") else prev.get("last_retrain_request"),
        "last_forecast_time": ctx.run_time.isoformat() if state.get("forecast") is not None else prev.get("last_forecast_time"),
        "champions": {t: f"{c.get('family')} v{c.get('version')}" for t, c in (state.get("champions") or {}).items()},
    }
    return {"previous": {**prev, "_next_state": new_state}}


def build_graph(ctx: RunContext):
    g = StateGraph(AgentState)
    g.add_node("load_ledger", safe("load_ledger", load_ledger_node, ctx))
    g.add_node("forecast_agent", safe("forecast_agent", forecast_node, ctx))
    g.add_node("alert_agent", safe("alert_agent", alert_node, ctx))
    g.add_node("report_gate", safe("report_gate", report_gate_node, ctx))
    g.add_node("weather_report_agent", safe("weather_report_agent", report_node, ctx))
    g.add_node("drift_agent", safe("drift_agent", drift_node, ctx))
    g.add_node("save_ledger", safe("save_ledger", save_ledger_node, ctx))
    g.add_edge(START, "load_ledger")
    g.add_edge("load_ledger", "forecast_agent")
    g.add_edge("forecast_agent", "alert_agent")
    g.add_edge("alert_agent", "report_gate")
    g.add_conditional_edges("report_gate", functools.partial(route_after_alerts, ctx=ctx),
                            {"weather_report_agent": "weather_report_agent", "drift_agent": "drift_agent"})
    g.add_edge("weather_report_agent", "drift_agent")
    g.add_edge("drift_agent", "save_ledger")
    g.add_edge("save_ledger", END)
    return g.compile()


def _flush_logs(ctx: RunContext, state: dict, status: str, started: float) -> None:
    """Persist decisions, LLM calls, failures and the ledger run row (best effort, never raises)."""
    store = ctx.store

    def safe_insert(key: str, rows) -> None:
        try:
            if rows is not None and len(rows):
                store.insert(key, pd.DataFrame(rows))
        except Exception as exc:  # noqa: BLE001
            log.error("could not write %s: %s", key, exc)

    safe_insert("agent_decisions", state.get("decisions") or [])
    safe_insert("agent_calls", ctx.llm.calls)
    safe_insert("failed_calls", ctx.llm.failed_calls())
    prev = state.get("previous") or {}
    next_state = prev.get("_next_state")
    if next_state is None:  # graph died before save_ledger: carry the old state forward
        next_state = {k: v for k, v in prev.items() if not k.startswith("_")}
    alerts = state.get("alerts") or []
    safe_insert("ledger_runs", [{
        "run_id": ctx.run_id,
        "run_time": ctx.run_time,
        "trigger": state.get("trigger", ""),
        "status": status,
        "n_forecasts": int((state.get("forecast_meta") or {}).get("rows", 0)),
        "n_alerts": len(alerts),
        "n_new_alerts": len(state.get("new_alerts") or []),
        "report_generated": int(bool(state.get("report"))),
        "drift_checked": int(bool(state.get("drift"))),
        "retrain_requested": int(bool(state.get("retrain_requested"))),
        "duration_s": time.monotonic() - started,
        "errors": "; ".join(state.get("errors") or []),
        "state_json": to_json(next_state),
    }])


def run_agents(
    store: Store | None = None,
    settings: Settings | None = None,
    features: pd.DataFrame | None = None,
    trigger: str = "hourly",
    force_report: bool = False,
    force_drift: bool = False,
    now: pd.Timestamp | None = None,
    llm: LLMClient | None = None,
) -> dict:
    settings = settings or get_settings()
    store = store or get_store(settings)
    run_time = (now if now is not None else utc_now()).floor("s")
    rid = make_run_id("agents", run_time)
    ctx = RunContext(settings=settings, store=store, llm=llm or LLMClient(settings, rid), run_id=rid, run_time=run_time)
    if llm is not None:  # a client reused across runs (demo/tests) starts each run with an empty call log
        llm.run_id = rid
        llm.calls = []
    started = time.monotonic()
    initial: AgentState = {
        "run_id": rid, "run_time": run_time, "trigger": trigger, "force_report": force_report,
        "force_drift": force_drift, "features": features, "decisions": [], "errors": [],
    }
    state: dict = dict(initial)
    status = "ok"
    try:
        state = build_graph(ctx).invoke(initial)
        if state.get("errors"):
            status = "partial"
        if state.get("forecast") is None:
            status = "failed"
    except Exception as exc:  # noqa: BLE001
        log.error("agent graph failed: %s\n%s", exc, traceback.format_exc())
        state.setdefault("errors", []).append(f"graph: {exc}")
        status = "failed"
    finally:
        _flush_logs(ctx, state, status, started)

    retrain = bool(state.get("retrain_requested"))
    write_github_output("retrain", "true" if retrain else "false")
    log.info("agent run %s finished: status=%s alerts=%d new=%d report=%s drift_checks=%d retrain=%s llm_calls=%d failed=%d",
             rid, status, len(state.get("alerts") or []), len(state.get("new_alerts") or []), bool(state.get("report")),
             len(state.get("drift") or []), retrain, len(ctx.llm.calls), len(ctx.llm.failed_calls()))
    return {"run_id": rid, "status": status, "state": state, "llm_calls": ctx.llm.calls}
