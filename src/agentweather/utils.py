"""Small shared helpers."""

from __future__ import annotations

import json
import logging
import os
import sys
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd


def setup_logging(level: str | None = None) -> None:
    level = (level or os.environ.get("LOG_LEVEL", "INFO")).upper()
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
            stream=sys.stdout,
        )
    root.setLevel(level)
    # third-party libraries are very chatty
    for noisy in ("matplotlib", "hsfs", "hopsworks", "hsml", "httpx", "py4j"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # urllib3 retry warnings print full URLs, which can contain API keys in query strings
    logging.getLogger("urllib3").setLevel(logging.ERROR)
    # Prophet/Stan print INFO and benign WARNINGs (e.g. yearly seasonality with < 2 years) on every fit
    for noisy in ("cmdstanpy", "prophet"):
        logging.getLogger(noisy).setLevel(logging.ERROR)


def utc_now() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(timezone.utc))


def as_utc(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def floor_hour(value: Any) -> pd.Timestamp:
    return as_utc(value).floor("h")


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def run_id(prefix: str, when: pd.Timestamp | None = None) -> str:
    when = as_utc(when) if when is not None else utc_now()
    return f"{prefix}-{when:%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"


class _JSONEncoder(json.JSONEncoder):
    def default(self, o: Any) -> Any:  # noqa: D401
        if isinstance(o, (pd.Timestamp, datetime)):
            return o.isoformat()
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, set):
            return sorted(o)
        return str(o)


def to_json(obj: Any) -> str:
    return json.dumps(_nan_to_none(obj), cls=_JSONEncoder, ensure_ascii=False)


def _nan_to_none(obj: Any) -> Any:
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    if isinstance(obj, dict):
        return {str(k): _nan_to_none(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_nan_to_none(v) for v in obj]
    return obj


def from_json(text: str | None, default: Any = None) -> Any:
    if not text:
        return default
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return default


def write_github_output(name: str, value: str) -> None:
    """Expose a value to later GitHub Actions steps/jobs (no-op outside Actions)."""
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(f"{name}={value}\n")


def write_github_summary(markdown: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(markdown + "\n")
