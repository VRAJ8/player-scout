#!/usr/bin/env python3
"""Find players who play like a given player.

    python scripts/scout.py "Michael Olise"
    python scripts/scout.py "Rodri" --n 15
    python scripts/scout.py "Rodri" --explain "Zubimendi"
    python scripts/scout.py "Declan Rice" --min-minutes 200   # thin data
"""
import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scout.pipeline_events import build_index
from scout.quality import DataQualityError


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("player")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--last-n", type=int, default=15, help="matches in the window")
    ap.add_argument("--min-minutes", type=int, default=270,
                    help="minutes in the window. 270 (~3 matches) suits an early "
                         "season; raise toward 900 once one has matured.")
    ap.add_argument("--min-starts", type=int, default=5,
                    help="starts in the window; keeps out players whose rates "
                         "come mostly from cameos off the bench")
    ap.add_argument("--max-age", type=int)
    ap.add_argument("--explain", help="second player, compared trait by trait")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO, format="%(message)s"
    )

    try:
        index = build_index(last_n=args.last_n, min_minutes=args.min_minutes,
                            min_starts=args.min_starts)
    except DataQualityError as exc:
        print(f"\n{exc}\n")
        raise SystemExit(
            "Nothing to search yet. If an ingest is still running, wait for it "
            "to finish — the combined file is only written at the end."
        )
    results = index.find(args.player, n=args.n, max_age=args.max_age)

    pd.set_option("display.width", 170)
    print(f"\nMost similar to {args.player}   (last {args.last_n} matches)\n")
    print(results.to_string(index=False))

    if args.explain:
        print(f"\n{args.player} vs {args.explain}:\n")
        print(index.explain(args.player, args.explain).to_string(index=False))


if __name__ == "__main__":
    main()
