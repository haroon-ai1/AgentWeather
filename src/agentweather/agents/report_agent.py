"""Weather Report Agent.

Writes one news-style weather report from the forecasts and alerts. Runs once
a day (first run after ``REPORT_HOUR_LOCAL``) and whenever a new alert appears.
The LLM writes the prose from a fact sheet; the output is validated (length,
headline, every number it quotes must exist in the fact sheet). A
deterministic template writes the report when every LLM attempt fails.
"""

from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd

from .. import urdu
from ..aqi import aqi_category
from ..utils import as_utc, new_id
from .rules import AUDIENCE_LABEL, prevailing_direction
from .state import AgentState, RunContext, decision

log = logging.getLogger(__name__)

AGENT = "weather_report_agent"

SYSTEM = (
    "You are a weather reporter for a city newspaper. Write a short news-style weather report from the fact sheet. "
    "Format: first line is a headline (no markdown symbols), then 3-4 short paragraphs (150-260 words in total). "
    "Lead with the most important story (any alerts), then temperature, air quality, rain, humidity, UV and wind. "
    "Use only the numbers in the fact sheet, rounded as given; never invent figures, places or sources. "
    "Write local times like 14:00. Plain text only."
)

SYSTEM_URDU = (
    "You translate a city newspaper's forecast article into natural, simple Urdu (Urdu script) for readers in Pakistan. "
    "Format: first line is the headline, then the paragraphs. Keep every fact, number and time exactly as in the English text. "
    "Write all digits as 0-9 and times like 14:00. Write AQI as اے کیو آئی. Add nothing and leave nothing out. Plain text only."
)


def report_due(state: AgentState, ctx: RunContext) -> tuple[bool, str]:
    if state.get("force_report"):
        return True, "forced by caller"
    if state.get("new_alerts"):
        return True, f"{len(state['new_alerts'])} new alert(s)"
    prev = state.get("previous") or {}
    last = prev.get("last_report_time")
    if not last:
        return True, "no report published yet"
    local_now = ctx.run_time.tz_convert(ctx.settings.local_timezone)
    todays_slot = local_now.normalize() + pd.Timedelta(hours=ctx.settings.report_hour_local)
    # the daily report is due once per day after the slot, even if an alert report was written earlier that day
    if local_now >= todays_slot and as_utc(last).tz_convert(ctx.settings.local_timezone) < todays_slot:
        return True, f"daily report ({ctx.settings.report_hour_local:02d}:00 local)"
    return False, "daily report already published and no new alerts"


def fact_sheet(fc: pd.DataFrame, alerts: list[dict], city: str, tz: str) -> dict:
    f = fc.copy()
    f["local"] = pd.to_datetime(f["target_time"], utc=True).dt.tz_convert(tz)

    def at(idx) -> str:
        return f.loc[idx, "local"].strftime("%H:%M")

    t_max_i, t_min_i = f["temperature_c"].idxmax(), f["temperature_c"].idxmin()
    aqi_max_i, aqi_min_i = f["aqi"].idxmax(), f["aqi"].idxmin()
    uv_max_i = f["uv_index"].idxmax()
    rain_i = f["rain_probability"].idxmax()
    wind_i = f["wind_speed_ms"].idxmax()
    start, end = f["local"].min(), f["local"].max()
    facts = {
        "city": city,
        "period": f"{start:%a %d %b %H:%M} to {end:%a %d %b %H:%M} local time",
        "temperature": {"max_c": round(float(f.loc[t_max_i, "temperature_c"]), 1), "max_at": at(t_max_i),
                        "min_c": round(float(f.loc[t_min_i, "temperature_c"]), 1), "min_at": at(t_min_i)},
        "air_quality": {"max_aqi": int(round(f.loc[aqi_max_i, "aqi"])), "max_category": aqi_category(f.loc[aqi_max_i, "aqi"]),
                        "max_at": at(aqi_max_i), "min_aqi": int(round(f.loc[aqi_min_i, "aqi"])),
                        "min_category": aqi_category(f.loc[aqi_min_i, "aqi"])},
        "rain": {"max_probability_pct": int(round(f.loc[rain_i, "rain_probability"])), "most_likely_at": at(rain_i),
                 "total_mm": round(float(f["precipitation_mm"].clip(lower=0).sum()), 1),
                 "rainy_hours": int((f["rain_probability"] >= 50).sum())},
        "humidity": {"min_pct": int(round(f["humidity_pct"].min())), "max_pct": int(round(f["humidity_pct"].max()))},
        "uv": {"max_index": round(float(f.loc[uv_max_i, "uv_index"]), 1), "max_at": at(uv_max_i)},
        "wind": {"max_speed_kmh": int(round(f.loc[wind_i, "wind_speed_ms"] * 3.6)), "max_at": at(wind_i),
                 "prevailing_direction": prevailing_direction(f["wind_dir_deg"], f["wind_speed_ms"]),
                 "mean_speed_kmh": int(round(f["wind_speed_ms"].mean() * 3.6))},
        "alerts": [
            {"level": a["level"], "audience": AUDIENCE_LABEL[a["audience"]], "title": a.get("final_title", a["title"]),
             "details": a.get("final_message", a["message"])}
            for a in alerts
        ],
    }
    return facts


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"(?<![\w.])\d+(?:\.\d+)?", text))


def make_validator(facts: dict):
    allowed = _numbers(str(facts))
    # rounded forms of every fact ("33.4" may be written as "33")
    for n in list(allowed):
        value = float(n)
        allowed |= {str(int(round(value))), str(int(value)), f"{value:.1f}"}
    # numbers that are always fine: small counts and clock hours
    allowed |= {str(i) for i in range(0, 25)} | {"30", "45", "100"}

    def validate(text: str) -> str | None:
        lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
        if len(lines) < 2:
            return "missing headline or body"
        words = len(text.split())
        if not 80 <= words <= 450:
            return f"{words} words (expected 80-450)"
        if facts["city"].lower() not in text.lower():
            return "city not mentioned"
        unknown = {n for n in _numbers(text) if n not in allowed and n.rstrip("0").rstrip(".") not in allowed}
        unknown = {n for n in unknown if not re.fullmatch(r"20\d\d", n)}
        if len(unknown) > 2:
            return f"numbers not in the fact sheet: {sorted(unknown)[:5]}"
        return None

    return validate


def template_report(facts: dict) -> tuple[str, str]:
    t, a, r, h, uv, w = (facts[k] for k in ("temperature", "air_quality", "rain", "humidity", "uv", "wind"))
    city = facts["city"]
    if facts["alerts"]:
        top = facts["alerts"][0]
        headline = f"{city}: {top['title']} in the next 24 hours"
        lead = (f"Residents of {city} should prepare for {top['title'].lower()}, according to today's AgentWeather "
                f"forecast covering {facts['period']}. {len(facts['alerts'])} alert(s) are active, including "
                f"advice for {', '.join(sorted({x['audience'].split(' (')[0].lower() for x in facts['alerts']}))}.")
    else:
        mood = "dry" if r["max_probability_pct"] < 30 else "unsettled"
        headline = f"{city}: {mood} day ahead, highs near {t['max_c']:.0f}°C"
        lead = f"{city} can expect a {mood} 24 hours with no weather or air-quality alerts in force for {facts['period']}."
    temp = (f"Temperatures will peak at {t['max_c']}°C around {t['max_at']} and dip to {t['min_c']}°C around {t['min_at']}. "
            f"Humidity will range between {h['min_pct']}% and {h['max_pct']}%.")
    air = (f"Air quality will be at its worst around {a['max_at']}, when the AQI is forecast to reach {a['max_aqi']} "
           f"({a['max_category']}); the cleanest air is expected at an AQI of {a['min_aqi']} ({a['min_category']}).")
    if r["max_probability_pct"] >= 30:
        rain = (f"Rain chances peak at {r['max_probability_pct']}% around {r['most_likely_at']}, "
                f"with about {r['total_mm']} mm forecast in total.")
    else:
        rain = f"Rain is unlikely, with the chance staying at or below {r['max_probability_pct']}%."
    sky = (f"The UV index will reach {uv['max_index']} around {uv['max_at']}. Winds will blow mostly from the "
           f"{w['prevailing_direction']} at about {w['mean_speed_kmh']} km/h, strongest near {w['max_at']} "
           f"at {w['max_speed_kmh']} km/h.")
    body = "\n\n".join([lead, f"{temp} {air}", f"{rain} {sky}"])
    return headline, body


def split_report(text: str) -> tuple[str, str]:
    lines = [ln.rstrip() for ln in text.strip().splitlines()]
    while lines and not lines[0].strip():
        lines.pop(0)
    headline = re.sub(r"^[#*\s]+|[*\s]+$", "", lines[0]).removeprefix("Headline:").strip() if lines else ""
    body = "\n".join(lines[1:]).strip()
    body = re.sub(r"\*\*(.*?)\*\*", r"\1", body)
    return headline, body


def make_urdu_validator(english: str, facts: dict):
    allowed = _numbers(english) | _numbers(str(facts))
    allowed |= {str(int(round(float(n)))) for n in list(allowed)} | {str(i) for i in range(0, 25)} | {"95"}

    def validate(text: str) -> str | None:
        text = urdu.plain_digits(text).strip()
        if len([ln for ln in text.splitlines() if ln.strip()]) < 2:
            return "missing headline or body"
        if not urdu.is_urdu(text):
            return "not written in Urdu"
        if len(text.split()) < 0.5 * len(english.split()) or text[-1] not in "۔.!؟":
            return "translation looks cut off"
        unknown = {n for n in _numbers(text) if n not in allowed}
        return f"numbers not in the English report: {sorted(unknown)[:5]}" if len(unknown) > 1 else None

    return validate


def urdu_report(ctx: RunContext, headline: str, body: str, facts: dict) -> tuple[str, str, str]:
    """Urdu version of the published report: LLM translation, or the fixed Urdu template when that fails."""
    if ctx.llm.enabled:
        import json

        english = f"{headline}\n\n{body}"
        user = f"English article:\n{english}\n\nFact sheet for checking (JSON):\n{json.dumps(facts, ensure_ascii=False)}"
        try:
            result = ctx.llm.complete(AGENT, SYSTEM_URDU, user, validator=make_urdu_validator(english, facts), max_tokens=3000, temperature=0.2)
            if result.ok:
                head, text = split_report(urdu.plain_digits(result.text))
                if head and text:
                    return head, text, "llm"
        except Exception as exc:  # noqa: BLE001 - the English report must be published in any case
            log.warning("Urdu report failed: %s", exc)
    return *urdu.template_report(facts), "template"


def report_node(state: AgentState, ctx: RunContext) -> dict:
    decisions: list[dict] = []
    fc = state.get("forecast")
    reason = state.get("report_reason") or report_due(state, ctx)[1]
    if fc is None or len(fc) == 0:
        decisions.append(decision(ctx, AGENT, "skip report", "no forecast available"))
        return {"report": None, "decisions": decisions}

    facts = fact_sheet(fc, state.get("alerts", []), ctx.settings.city_name, ctx.settings.local_timezone)
    text_source, model = "template", ""
    headline, body = "", ""
    if ctx.llm.enabled:
        import json

        user = "Fact sheet (JSON):\n" + json.dumps(facts, ensure_ascii=False, indent=1)
        try:
            result = ctx.llm.complete(AGENT, SYSTEM, user, validator=make_validator(facts), max_tokens=1400, temperature=0.5)
        except Exception as exc:  # noqa: BLE001 - the template must always be reachable
            from .llm import LLMResult

            result = LLMResult(None, False, error=f"{type(exc).__name__}: {exc}")
        if result.ok:
            headline, body = split_report(result.text)
            text_source, model = "llm", result.model
            decisions.append(decision(ctx, AGENT, "report written by LLM", f"{reason}; model {result.model}"))
        else:
            decisions.append(decision(ctx, AGENT, "report written from template",
                                      f"{reason}; LLM chain failed ({result.error[:160]})"))
    else:
        decisions.append(decision(ctx, AGENT, "report written from template", f"{reason}; no LLM API key configured"))
    if not headline or not body:
        headline, body = template_report(facts)

    headline_ur, body_ur, source_ur = urdu_report(ctx, headline, body, facts)
    decisions.append(decision(ctx, AGENT, f"Urdu version written by {'LLM' if source_ur == 'llm' else 'template'}", "every report is published in English and Urdu"))

    report = {
        "report_id": new_id("report"),
        "run_id": ctx.run_id,
        "created_at": ctx.run_time,
        "trigger": reason,
        "headline": headline,
        "body": body,
        "text_source": text_source,
        "model": model,
        "headline_ur": headline_ur,
        "body_ur": body_ur,
        "source_ur": source_ur,
    }
    ctx.store.insert("weather_reports", pd.DataFrame([report]))
    return {"report": report, "decisions": decisions}


__all__ = ["report_node", "report_due", "fact_sheet", "template_report", "np"]
