"""AgentWeather dashboard (Streamlit).

Run locally:   streamlit run dashboard/app.py
Deploy:        Streamlit Community Cloud → main file `dashboard/app.py`, add the
               store secrets (see README).

This file reads the Feature Store and hands one JSON payload to the interface in
``dashboard/ui`` (plain HTML, CSS and JavaScript shown as a Streamlit component).
"""

from __future__ import annotations

import os
import sys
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

from agentweather.config import get_settings  # noqa: E402
from agentweather.dashboard_data import build_payload  # noqa: E402
from agentweather.store import get_store  # noqa: E402

# The interface fills the window and scrolls by itself.
st.markdown(
    """<style>
    html, body, .stApp {background: #0e1522; color: #fff;}
    header[data-testid="stHeader"], [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
    [data-testid="stExpandSidebarButton"] {display: none;}
    .stMain .block-container, [data-testid="stMainBlockContainer"] {padding: 0; max-width: none;}
    iframe[title*="agentweather_ui"] {position: fixed; inset: 0; width: 100vw; height: 100vh !important; height: 100dvh !important; border: 0; z-index: 10;}
    </style>""",
    unsafe_allow_html=True,
)

interface = components.declare_component("agentweather_ui", path=str(HERE / "ui"))


@st.cache_resource(show_spinner=False)
def store():
    return get_store(get_settings())


@st.cache_data(ttl=300, show_spinner="Loading the latest forecast…")
def payload() -> dict:
    problems = []

    def read(key: str, days: float | None = None) -> pd.DataFrame:
        start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days) if days else None
        try:
            return store().read(key, start=start)
        except Exception as exc:  # noqa: BLE001 - one missing table must not hide the others
            problems.append((key, exc))
            return pd.DataFrame()

    data = build_payload(read, get_settings())
    if data["empty"] and problems:
        raise RuntimeError(f"{problems[0][0]}: {problems[0][1]}")  # raised, so that a failed read is not cached
    data["unreadable"] = sorted({key.replace("_", " ") for key, _ in problems})
    return data


try:
    data = payload()
except Exception as exc:  # noqa: BLE001 - show the problem instead of a blank page
    st.error("The dashboard could not read the Feature Store. Check the store secrets (HOPSWORKS_API_KEY and HOPSWORKS_PROJECT, or STORE_BACKEND, HF_TOKEN and HF_REPO), then reload.")
    st.code(str(exc))
    st.stop()

event = interface(payload=data, key="ui", default=None)
if isinstance(event, dict) and event.get("page") == "details":
    st.switch_page("pages/1_Technical_details.py")
