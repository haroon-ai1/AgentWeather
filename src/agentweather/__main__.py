"""Command line interface.

    python -m agentweather backfill [--days 730]
    python -m agentweather features            # hourly ingestion only
    python -m agentweather agents              # run the LangGraph agents on stored features
    python -m agentweather hourly              # ingestion + agents (what GitHub Actions runs every hour)
    python -m agentweather train [--reason drift]
    python -m agentweather eda
    python -m agentweather results             # write docs/RESULTS.md from the Feature Store
    python -m agentweather check               # verify keys, sources and the store
    python -m agentweather copy-store          # move the data to another store
    python -m agentweather demo                # full offline demo with simulated APIs (local store)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

log = logging.getLogger("agentweather")


def _cmd_backfill(args) -> int:
    from .pipelines.feature_pipeline import run_backfill

    result = run_backfill(days=args.days)
    print(result.message)
    return 0


def _cmd_features(args) -> int:
    from .pipelines.feature_pipeline import run_hourly

    result = run_hourly()
    print(result.message)
    return 0 if result.status != "sources_down" else 1


def _cmd_agents(args) -> int:
    from .agents.graph import run_agents

    out = run_agents(trigger="manual", force_report=args.force_report, force_drift=args.force_drift)
    _maybe_inline_retrain(args, out)
    return 0 if out["status"] != "failed" else 1


def hour_is_done(store=None, now=None) -> bool:
    """True when an agent run has already finished in the current hour."""
    from .store import get_store
    from .utils import floor_hour, utc_now

    hour = floor_hour(now if now is not None else utc_now())
    runs = (store or get_store()).read("ledger_runs", start=hour)
    return bool(len(runs)) and bool((runs["status"] != "failed").any())


def _cmd_hourly(args) -> int:
    from .agents.graph import run_agents
    from .pipelines.feature_pipeline import run_hourly

    if args.skip_if_done and hour_is_done():
        print("This hour already has a forecast. Nothing to do.")
        return 0
    features = run_hourly()
    print(features.message)
    out = run_agents(features=features.frame, trigger="hourly", force_report=args.force_report, force_drift=args.force_drift)
    _maybe_inline_retrain(args, out)
    # ingestion problems are visible in the logs; only a failed forecast fails the job
    return 0 if out["status"] != "failed" else 1


def _maybe_inline_retrain(args, out: dict) -> None:
    if out["state"].get("retrain_requested") and getattr(args, "retrain_inline", False):
        from .pipelines.training_pipeline import run_training

        log.info("drift agent requested retraining — training inline")
        run_training(reason="drift")


def _cmd_train(args) -> int:
    from .pipelines.training_pipeline import evaluation_table, run_training
    from .utils import write_github_summary

    result = run_training(reason=args.reason)
    table = evaluation_table(result.evaluations)
    print(table)
    write_github_summary(f"### AgentWeather training ({args.reason})\n\n{table}\n\n{result.message}")
    return 0 if result.status == "ok" else 1


def _cmd_eda(args) -> int:
    from .pipelines.eda import run_eda

    path = run_eda(output_dir=args.output)
    print(f"EDA written to {path}")
    return 0


def _cmd_results(args) -> int:
    from .pipelines.results import write_results

    path = write_results(args.output)
    print(f"results written to {path}")
    return 0


def copy_store(source, target) -> dict[str, int]:
    """Copy all tables (upserts, so it can be repeated). Models are not copied: train again on the target."""
    from .schemas import FEATURE_GROUPS

    counts = {key: target.insert(key, source.read(key)) for key in FEATURE_GROUPS}
    target.flush()
    return counts


def _cmd_copy_store(args) -> int:
    from .config import get_settings
    from .store import open_store

    if args.source == args.target:
        print("source and target are the same store")
        return 1
    settings = get_settings()
    for key, n in copy_store(open_store(args.source, settings), open_store(args.target, settings)).items():
        print(f"{key}: {n} rows")
    print(f"Done. Now set STORE_BACKEND={args.target} and run the training once.")
    return 0


def _cmd_check(args) -> int:
    from .pipelines.check import run_check

    return run_check()


def _cmd_demo(args) -> int:
    from .pipelines.demo import run_demo

    run_demo(days=args.days, hours=args.hours)
    return 0


def main(argv: list[str] | None = None) -> int:
    from .utils import setup_logging

    parser = argparse.ArgumentParser(prog="agentweather", description="AgentWeather pipelines")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("backfill", help="build historical training data")
    p.add_argument("--days", type=int, default=None)
    p.set_defaults(func=_cmd_backfill)

    p = sub.add_parser("features", help="hourly feature pipeline only")
    p.set_defaults(func=_cmd_features)

    for name, fn in (("agents", _cmd_agents), ("hourly", _cmd_hourly)):
        p = sub.add_parser(name)
        p.add_argument("--skip-if-done", action="store_true", help="stop when this hour already has a forecast")
        p.add_argument("--force-report", action="store_true", help="write a weather report even if not due")
        p.add_argument("--force-drift", action="store_true", help="run drift checks even if not due")
        p.add_argument("--retrain-inline", action="store_true", help="train in this process when drift requests it")
        p.set_defaults(func=fn)

    p = sub.add_parser("train", help="training pipeline")
    p.add_argument("--reason", default=os.environ.get("TRAIN_REASON", "scheduled"))
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("eda", help="exploratory data analysis report")
    p.add_argument("--output", default="docs/eda")
    p.set_defaults(func=_cmd_eda)

    p = sub.add_parser("results", help="write model/agent results summary for the report")
    p.add_argument("--output", default="docs/RESULTS.md")
    p.set_defaults(func=_cmd_results)

    p = sub.add_parser("copy-store", help="copy every table to another store, e.g. when Hopsworks works again")
    p.add_argument("--source", default="huggingface", choices=["hopsworks", "huggingface", "local"])
    p.add_argument("--target", default="hopsworks", choices=["hopsworks", "huggingface", "local"])
    p.set_defaults(func=_cmd_copy_store)

    p = sub.add_parser("check", help="verify configuration and connectivity")
    p.set_defaults(func=_cmd_check)

    p = sub.add_parser("demo", help="offline end-to-end demo with simulated APIs (local store)")
    p.add_argument("--days", type=int, default=400)
    p.add_argument("--hours", type=int, default=30)
    p.set_defaults(func=_cmd_demo)

    args = parser.parse_args(argv)
    setup_logging()
    from .store import flush_store

    try:
        return int(args.func(args) or 0)
    finally:
        flush_store()  # also after an error, so that logs and partial results are kept


if __name__ == "__main__":
    sys.exit(main())
