"""Alert Agent.

Checks all six metrics of the 24-hour forecast against fixed hazard rules and
writes alerts for the general public, sensitive groups and outdoor workers.
The rules decide *whether* to alert; the LLM only rewrites the wording of new
alerts (validated, with the rule template as fallback), so an LLM failure can
never hide or invent a hazard.
"""

from __future__ import annotations

import json
import logging
import re

import pandas as pd

from ..utils import new_id
from .rules import AUDIENCE_LABEL, evaluate_rules
from .state import AgentState, RunContext, decision

log = logging.getLogger(__name__)

AGENT = "alert_agent"

SYSTEM = (
    "You write short public-safety weather alerts for a city weather service. "
    "Rewrite each alert for its audience in clear, calm, practical language. "
    "Keep every number, time and threshold exactly as given; do not add hazards, numbers or advice that contradict the input. "
    "Answer with JSON only: a list of objects with keys alert_key, title, message. Title ≤ 60 characters, message ≤ 320 characters."
)


def _extract_json(text: str):
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    start = min([i for i in (text.find("["), text.find("{")) if i >= 0], default=-1)
    if start > 0:
        text = text[start:]
    return json.loads(text)


def make_validator(expected_keys: set[str]):
    def validate(text: str) -> str | None:
        try:
            data = _extract_json(text)
        except (ValueError, TypeError):
            return "not valid JSON"
        if isinstance(data, dict):
            data = data.get("alerts", [data])
        if not isinstance(data, list) or not data:
            return "expected a non-empty JSON list"
        keys = {str(item.get("alert_key")) for item in data if isinstance(item, dict)}
        if not expected_keys.issubset(keys):
            return f"missing alerts: {sorted(expected_keys - keys)[:3]}"
        for item in data:
            msg = str(item.get("message", ""))
            title = str(item.get("title", ""))
            if not (20 <= len(msg) <= 450) or not (3 <= len(title) <= 90):
                return "title/message length out of bounds"
        return None

    return validate


def rewrite_with_llm(ctx: RunContext, alerts: list[dict], city: str) -> tuple[dict, str]:
    """Returns ({alert_key: (title, message)}, text_source)."""
    if not alerts:
        return {}, "template"
    payload = [
        {"alert_key": a["alert_key"], "audience": AUDIENCE_LABEL[a["audience"]], "level": a["level"],
         "title": a["title"], "facts_and_advice": a["message"]}
        for a in alerts
    ]
    user = f"City: {city}. Alerts to rewrite (JSON):\n{json.dumps(payload, ensure_ascii=False, indent=1)}"
    try:
        result = ctx.llm.complete(AGENT, SYSTEM, user, validator=make_validator({a["alert_key"] for a in alerts}),
                                  max_tokens=1600, temperature=0.3)
    except Exception as exc:  # noqa: BLE001 - templates are always available
        log.warning("alert LLM rewrite failed: %s", exc)
        return {}, "template"
    if not result.ok:
        return {}, "template"
    data = _extract_json(result.text)
    if isinstance(data, dict):
        data = data.get("alerts", [data])
    rewritten = {str(d["alert_key"]): (str(d["title"]).strip(), str(d["message"]).strip()) for d in data if isinstance(d, dict)}
    return rewritten, f"llm:{result.model}"


def alert_node(state: AgentState, ctx: RunContext) -> dict:
    decisions: list[dict] = []
    fc = state.get("forecast")
    if fc is None or len(fc) == 0:
        decisions.append(decision(ctx, AGENT, "skip alert check", "no forecast available"))
        return {"alerts": [], "new_alerts": [], "decisions": decisions}

    alerts = evaluate_rules(fc, ctx.settings.local_timezone)
    previous_keys = set((state.get("previous") or {}).get("active_alert_keys", []))
    for a in alerts:
        a["is_new"] = a["alert_key"] not in previous_keys
    new_alerts = [a for a in alerts if a["is_new"]]
    cleared = sorted(previous_keys - {a["alert_key"] for a in alerts})

    if not alerts:
        decisions.append(decision(ctx, AGENT, "no alerts", "no metric crosses a hazard threshold in the next 24 h",
                                  {"cleared": cleared}))
    else:
        decisions.append(decision(
            ctx, AGENT, f"{len(alerts)} active alert(s), {len(new_alerts)} new",
            "rule thresholds crossed: " + ", ".join(sorted({f"{a['rule']} ({a['level']})" for a in alerts})),
            {"new": [a["alert_key"] for a in new_alerts], "cleared": cleared},
        ))

    rewritten, source = {}, "template"
    if new_alerts:
        if ctx.llm.enabled:
            rewritten, source = rewrite_with_llm(ctx, new_alerts, ctx.settings.city_name)
            if source == "template":
                decisions.append(decision(ctx, AGENT, "use template alert text", "all LLM attempts failed or were invalid"))
            else:
                decisions.append(decision(ctx, AGENT, "alert text rewritten by LLM", f"model {source}"))
        else:
            decisions.append(decision(ctx, AGENT, "use template alert text", "no LLM API key configured"))

    rows = []
    for a in alerts:
        title, message = rewritten.get(a["alert_key"], (a["title"], a["message"]))
        a["final_title"], a["final_message"] = title, message
        a["text_source"] = source if a["alert_key"] in rewritten else "template"
        rows.append({
            "alert_id": new_id("alert"),
            "run_id": ctx.run_id,
            "created_at": ctx.run_time,
            "alert_key": a["alert_key"],
            "metric": a["metric"],
            "level": a["level"],
            "audience": a["audience"],
            "title": title,
            "message": message,
            "rule": a["rule"],
            "value": a["value"],
            "threshold": a["threshold"],
            "window_start": a["window_start"],
            "window_end": a["window_end"],
            "is_new": int(a["is_new"]),
            "text_source": a["text_source"],
        })
    if rows:
        ctx.store.insert("alerts", pd.DataFrame(rows))
    return {"alerts": alerts, "new_alerts": new_alerts, "decisions": decisions}
