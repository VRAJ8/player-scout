#!/usr/bin/env python3
"""Fetch every configured league for every season in the rolling window.

    python scripts/ingest.py                  # all seasons in config.SEASONS
    python scripts/ingest.py --season 2627    # just one
    python scripts/ingest.py --current        # newest season only, forced refresh
    python scripts/ingest.py --force          # re-scrape everything

Cached tables are re-used, so the daily run only fetches what has changed.
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scout.config import SEASONS
from scout.ingest import build_player_table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", help="single season, e.g. 2627")
    parser.add_argument("--current", action="store_true",
                        help="newest season only, forcing a refresh")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.current:
        targets, force = [SEASONS[0]], True
    elif args.season:
        targets, force = [args.season], args.force
    else:
        targets, force = SEASONS, args.force

    for season in targets:
        print(f"\n########## season {season} ##########")
        try:
            players = build_player_table(season=season, force=force)
        except Exception as exc:
            print(f"!! season {season} failed: {exc}")
            continue
        print(f"{len(players)} players, {players.shape[1]} columns")
        print(players.groupby("league").size().to_string())


if __name__ == "__main__":
    main()
