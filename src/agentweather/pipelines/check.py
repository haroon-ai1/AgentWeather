"""`python -m agentweather check` — verify keys, data sources, LLM and the store before deploying."""

from __future__ import annotations

from ..config import get_settings


def _mask(value: str | None) -> str:
    if not value:
        return "MISSING"
    return value[:3] + "…" + value[-2:] if len(value) > 6 else "set"


def run_check() -> int:
    s = get_settings()
    ok = True
    print(f"City: {s.city_name} ({s.latitude}, {s.longitude}), timezone {s.local_timezone}")
    print(f"Store backend: {s.store_backend}")
    if s.store_backend == "huggingface":
        print(f"HF_TOKEN: {_mask(s.hf_token)}  HF_REPO: {s.hf_repo or 'MISSING'}")
    else:
        print(f"HOPSWORKS_API_KEY: {_mask(s.hopsworks_api_key)}  project: {s.hopsworks_project or '(default)'}")
    print(f"OPENWEATHER_API_KEY: {_mask(s.openweather_api_key)}  AQICN_TOKEN: {_mask(s.aqicn_token)}  GROQ_API_KEY: {_mask(s.groq_api_key)}")
    print()

    from ..sources import aqicn, openmeteo, openweather

    checks = [
        ("Open-Meteo weather", lambda: openmeteo.fetch_weather_recent(s, 1)),
        ("Open-Meteo air quality", lambda: openmeteo.fetch_air_recent(s, 1)),
        ("OpenWeather current", lambda: openweather.fetch_current(s)),
        ("OpenWeather air pollution", lambda: openweather.fetch_air_current(s)),
        ("AQICN station", lambda: aqicn.fetch_current(s)),
    ]
    for name, fn in checks:
        try:
            df = fn()
            print(f"[ OK ] {name}: {len(df)} rows, latest {df['timestamp'].max()}")
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] {name}: {exc}")
            if name.startswith("Open-Meteo"):
                ok = False

    try:
        from ..store import get_store

        store = get_store(s)
        if hasattr(store, "verify"):
            print(f"[ OK ] {store.verify()}")
        runs = store.read("pipeline_runs")
        print(f"[ OK ] store ({store.backend_name}): {len(runs)} pipeline runs logged")
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] store: {exc}")
        ok = False

    if s.groq_api_key:
        from ..agents.llm import LLMClient

        client = LLMClient(s, "check")
        res = client.complete("check", "Answer with one word.", "Say OK.", max_tokens=400)
        for c in client.calls:
            print(f"[{' OK ' if c['status'] == 'success' else 'FAIL'}] LLM {c['model']}: {c['status']} {c['latency_ms']:.0f} ms {c['error']}")
        if not res.ok:
            print("       (agents will fall back to templates)")
    else:
        print("[WARN] GROQ_API_KEY missing — alert and report agents will use templates")
    print()
    print("All essential checks passed." if ok else "Some essential checks failed (see above).")
    return 0 if ok else 1
