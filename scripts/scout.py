#!/usr/bin/env python3
"""Find players similar to a given player, across the rolling window.

    python scripts/scout.py "Michael Olise"
    python scripts/scout.py "Rodri" --n 15 --max-age 23
    python scripts/scout.py "Rodri" --explain "Zubimendi"
    python scripts/scout.py "Olise" --playing-now
"""
import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scout.config import SEASONS
from scout.pipeline import build_index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("player")
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--max-age", type=int, help="age today, not age during the season")
    parser.add_argument("--min-age", type=int)
    parser.add_argument("--playing-now", action="store_true",
                        help="only players with minutes in the current season")
    parser.add_argument("--explain", help="second player, compared trait by trait")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO, format="%(message)s"
    )

    index = build_index()
    results = index.find(
        args.player, n=args.n, max_age=args.max_age, min_age=args.min_age
    )

    if args.playing_now and "current_90s" in index.frame.columns:
        current = index.frame.set_index("player")["current_90s"]
        results = results[results["player"].map(current).fillna(0) > 0]

    pd.set_option("display.width", 170)
    window = f"{SEASONS[-1]} - {SEASONS[0]}"
    print(f"\nMost similar to {args.player}   [rolling window: {window}]")
    print("  age_then = age in the most recent season played · age_now = age today\n")
    print(results.rename(columns={"age": "age_then"}).to_string(index=False))

    if args.explain:
        print(f"\n{args.player} vs {args.explain}:\n")
        print(index.explain(args.player, args.explain).to_string(index=False))


if __name__ == "__main__":
    main()
