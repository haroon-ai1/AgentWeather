"""AgentWeather dashboard (Streamlit).

Run locally:   streamlit run dashboard/app.py
Deploy:        Streamlit Community Cloud → main file `dashboard/app.py`, add the
               store secrets (see README).

This file reads the Feature Store and hands one JSON payload to the interface in
``dashboard/ui`` (plain HTML, CSS and JavaScript shown as a Streamlit component).
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

st.set_page_config(page_title="AgentWeather", page_icon="🌤️", layout="wide", initial_sidebar_state="collapsed")

# Streamlit Cloud secrets → environment (before the package reads its settings)
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, (str, int, float)) and _k.isupper():
            os.environ.setdefault(_k, str(_v))
except Exception:  # noqa: BLE001 - no secrets file locally
    pass

from agentweather import assistant  # noqa: E402
from agentweather.agents.llm import LLMClient  # noqa: E402
from agentweather.config import get_settings  # noqa: E402
from agentweather.dashboard_data import build_payload  # noqa: E402
from agentweather.store import get_store  # noqa: E402
from agentweather.utils import new_id  # noqa: E402

# The interface fills the window and scrolls by itself.
st.markdown(
    """<style>
    html, body, .stApp {background: #0e1522; color: #fff;}
    header[data-testid="stHeader"], [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
    [data-testid="stExpandSidebarButton"] {display: none;}
    .stMain .block-container, [data-testid="stMainBlockContainer"] {padding: 0; max-width: none;}
    [data-stale="true"], .stElementContainer {opacity: 1 !important; transition: none !important;}
    iframe[title*="agentweather_ui"] {position: fixed; inset: 0; width: 100vw; height: 100vh !important; height: 100dvh !important; border: 0; z-index: 10;}
    </style>""",
    unsafe_allow_html=True,
)

interface = components.declare_component("agentweather_ui", path=str(HERE / "ui"))


MAX_QUESTIONS_PER_HOUR = 40  # all visitors together, so that a public page cannot use up the free LLM quota
MAX_QUESTIONS_PER_VISIT = 10


class Shared:
    """One store and one question counter for all visitors; the lock keeps reads and log writes apart."""

    def __init__(self) -> None:
        self.store = get_store(get_settings())
        self.lock = threading.RLock()
        self.asked: deque[float] = deque()

    def may_ask(self) -> bool:
        now = time.time()
        while self.asked and now - self.asked[0] > 3600:
            self.asked.popleft()
        if len(self.asked) >= MAX_QUESTIONS_PER_HOUR:
            return False
        self.asked.append(now)
        return True

    def log_calls(self, llm: LLMClient) -> None:
        try:
            with self.lock:
                self.store.insert("agent_calls", pd.DataFrame(llm.calls))
                if llm.failed_calls():
                    self.store.insert("failed_calls", pd.DataFrame(llm.failed_calls()))
                self.store.flush()
        except Exception:  # noqa: BLE001 - a failed log must not take the answer away
            logging.getLogger("agentweather").exception("could not log the assistant call")
            with self.lock:  # unsent rows would stop the store from picking up new forecasts: start with a clean one
                self.store = get_store(get_settings(), fresh=True)


@st.cache_resource(show_spinner=False)
def shared() -> Shared:
    return Shared()


@st.cache_data(ttl=300, show_spinner="Loading the latest forecast…")
def payload() -> dict:
    problems = []

    def read(key: str, days: float | None = None) -> pd.DataFrame:
        start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days) if days else None
        try:
            with shared().lock:
                return shared().store.read(key, start=start)
        except Exception as exc:  # noqa: BLE001 - one missing table must not hide the others
            problems.append((key, exc))
            return pd.DataFrame()

    data = build_payload(read, get_settings())
    if data["empty"] and problems:
        raise RuntimeError(f"{problems[0][0]}: {problems[0][1]}")  # raised, so that a failed read is not cached
    data["unreadable"] = sorted({key.replace("_", " ") for key, _ in problems})
    return data


def reply(question: str, data: dict, lang: str) -> dict:
    if question in assistant.PRESETS:
        return assistant.answer(question, data, lang=lang)
    settings = replace(get_settings(), llm_timeout_s=15.0, llm_max_retries=0)
    llm = LLMClient(settings, new_id("ask"))
    st.session_state["asked"] = st.session_state.get("asked", 0) + 1
    if st.session_state["asked"] > MAX_QUESTIONS_PER_VISIT or not shared().may_ask():
        text = ("ابھی کے لیے سوالات کی حد پوری ہو گئی ہے۔ تیار سوالات اب بھی کام کرتے ہیں۔" if lang == "ur"
                else "That is a lot of questions for now. The ready-made questions still work.")
        return {"text": text, "by": "rules", "lang": lang}
    out = assistant.answer(question, data, llm, lang)
    if llm.calls:
        threading.Thread(target=shared().log_calls, args=(llm,), daemon=True).start()
    return out


try:
    data = payload()
except Exception as exc:  # noqa: BLE001 - show the problem instead of a blank page
    st.error("The dashboard could not read the Feature Store. Check the store secrets (HOPSWORKS_API_KEY and HOPSWORKS_PROJECT, or STORE_BACKEND, HF_TOKEN and HF_REPO), then reload.")
    st.code(str(exc))
    st.stop()

event = st.session_state.get("ui")
event = event if isinstance(event, dict) else {}
if event.get("page") == "details":
    st.switch_page("pages/1_Technical_details.py")
if event.get("ask") and event.get("id") != st.session_state.get("answer", {}).get("id") and not data["empty"]:
    st.session_state["answer"] = {"id": event.get("id"), **reply(str(event["ask"]), data, "ur" if event.get("lang") == "ur" else "en")}

can_type = bool(get_settings().groq_api_key)
interface(payload=data, presets={"en": assistant.PRESETS, "ur": assistant.PRESETS_UR}, canType=can_type, answer=st.session_state.get("answer"), key="ui", default=None)
