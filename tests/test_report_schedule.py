from types import SimpleNamespace

import pandas as pd

from agentweather.agents.report_agent import fact_sheet, make_validator, report_due, template_report


def _ctx(utc: str):
    return SimpleNamespace(run_time=pd.Timestamp(utc, tz="UTC"),
                           settings=SimpleNamespace(local_timezone="Asia/Karachi", report_hour_local=7))


def test_daily_report_slot_even_after_an_earlier_alert_report():
    alert_report_at_midnight = {"previous": {"last_report_time": "2026-12-04T19:07:00+00:00"}}  # 00:07 PKT
    assert report_due(alert_report_at_midnight, _ctx("2026-12-05 01:07"))[0] is False  # 06:07 PKT
    assert report_due(alert_report_at_midnight, _ctx("2026-12-05 02:07"))[0] is True  # 07:07 PKT
    done = {"previous": {"last_report_time": "2026-12-05T02:07:00+00:00"}}
    assert report_due(done, _ctx("2026-12-05 10:07"))[0] is False
    assert report_due(done, _ctx("2026-12-06 02:07"))[0] is True
    assert report_due({"previous": {}}, _ctx("2026-12-05 10:07"))[0] is True
    assert report_due({**done, "new_alerts": [{}]}, _ctx("2026-12-05 10:07"))[0] is True


def test_template_report_passes_its_own_validator():
    t = pd.date_range("2026-12-05 00:00", periods=24, freq="h", tz="UTC")
    fc = pd.DataFrame({"target_time": t, "aqi": 160.0, "temperature_c": range(24), "precipitation_mm": 0.0,
                       "rain_probability": 10.0, "humidity_pct": 60.0, "uv_index": 3.0, "wind_speed_ms": 2.0,
                       "wind_dir_deg": 90.0})
    facts = fact_sheet(fc, [], "Islamabad", "Asia/Karachi")
    headline, body = template_report(facts)
    assert make_validator(facts)(f"{headline}\n\n{body}") is None
    # an invented figure is rejected
    bad = f"{headline}\n\n{body} Experts expect 987 mm of rain and 654 km/h winds and 321 more."
    assert make_validator(facts)(bad) is not None
