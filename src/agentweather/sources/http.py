"""Shared HTTP session with retries and secret redaction."""

from __future__ import annotations

import logging
import re
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

log = logging.getLogger(__name__)

_SECRET_PARAMS = re.compile(r"(appid|token|apikey|api_key|key)=([^&\s]+)", re.IGNORECASE)
_SESSION: requests.Session | None = None


class SourceError(RuntimeError):
    """Raised when a data source cannot be reached or returns unusable data."""


def redact(text: str) -> str:
    return _SECRET_PARAMS.sub(lambda m: f"{m.group(1)}=***", str(text))


def session() -> requests.Session:
    global _SESSION
    if _SESSION is None:
        retry = Retry(
            total=4,
            connect=4,
            read=3,
            status=4,
            backoff_factor=1.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET"}),
            respect_retry_after_header=True,
            raise_on_status=False,
        )
        s = requests.Session()
        adapter = HTTPAdapter(max_retries=retry)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        s.headers.update({"User-Agent": "AgentWeather/1.0 (10Pearls Shine project)"})
        _SESSION = s
    return _SESSION


def get_json(url: str, params: dict[str, Any] | None = None, timeout: float = 30.0) -> Any:
    try:
        resp = session().get(url, params=params, timeout=timeout)
    except requests.RequestException as exc:
        raise SourceError(f"request failed: {redact(exc)}") from None
    if resp.status_code >= 400:
        body = redact(resp.text[:300])
        raise SourceError(f"HTTP {resp.status_code} from {redact(resp.url)}: {body}")
    try:
        return resp.json()
    except ValueError:
        raise SourceError(f"non-JSON response from {redact(resp.url)}") from None
