#!/usr/bin/env python3
"""Refresh one season through the pipeline: what the schedule runs.

    python scripts/refresh.py                # current season: new matches -> xG -> checked export
    python scripts/refresh.py --deploy       # ...and deploy to the site if every check passed
    python scripts/refresh.py --season 2526  # another season's slice

launchd runs this on Tuesday and Friday mornings (scripts/com.player-scout.refresh.plist).
Runs are recorded in .dagster/ (DAGSTER_HOME), so the Dagster UI shows them
(scripts/pipeline_ui.sh) with every step's log, metadata and check. A failed
run posts a macOS notification and exits 1.

Why launchd and not Dagster's own scheduler: that needs a daemon running all
the time, and on a laptop that sleeps a missed tick is simply skipped.
launchd runs a missed job when the Mac wakes.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DAGSTER_HOME", str(ROOT / ".dagster"))

import dagster as dg  # noqa: E402  (after DAGSTER_HOME, which it reads)

from pipeline import defs  # noqa: E402
from pipeline.assets import current_season  # noqa: E402


def notify(title: str, text: str) -> None:
    """A macOS notification; nothing elsewhere."""
    if sys.platform == "darwin":
        subprocess.run(["osascript", "-e", f'display notification "{text}" with title "{title}"'],
                       check=False)


def failed_steps(result) -> list[str]:
    return [e.step_key for e in result.all_events if e.event_type_value == "STEP_FAILURE"]


def failure_reasons(result) -> list[str]:
    """The descriptions steps failed with (dg.Failure's), for the notification."""
    out = []
    for e in result.all_events:
        if e.event_type_value != "STEP_FAILURE":
            continue
        data = getattr(e.event_specific_data, "user_failure_data", None)
        if data is not None and data.description:
            out.append(data.description)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default=current_season())
    ap.add_argument("--deploy", action="store_true", help="deploy if the refresh passed")
    args = ap.parse_args()

    Path(os.environ["DAGSTER_HOME"]).mkdir(exist_ok=True)
    instance = dg.DagsterInstance.get()
    result = defs.resolve_job_def("refresh").execute_in_process(
        partition_key=args.season, instance=instance, raise_on_error=False)
    if result.success and args.deploy:
        result = defs.resolve_job_def("deploy").execute_in_process(
            instance=instance, raise_on_error=False)

    if result.success:
        print(f"refresh {args.season}: ok{' and deployed' if args.deploy else ''} (run {result.run_id})")
        return
    steps = ", ".join(failed_steps(result)) or "a check"
    why = "; ".join(failure_reasons(result))
    notify("player-scout refresh failed", f"{args.season}: {steps}{' -- ' + why if why else ''}")
    print(f"refresh {args.season}: FAILED at {steps} (run {result.run_id})")
    sys.exit(1)


if __name__ == "__main__":
    main()
