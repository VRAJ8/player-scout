#!/usr/bin/env python3
"""Value every action of a season with VAEP, and sum it per player per match.

    python scripts/build_values.py --season 2627
    python scripts/build_values.py --season 2526 --season 2627

Needs the action table (scripts/build_actions.py) and the VAEP model
(scripts/vaep_report.py). Writes data/processed/values_<season>.parquet:
attacking VAEP in open play per (game, player), in total and by part
(scout/values.py). Exits 1 if a match in the action table has no values.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from scout import values as V
from scout.config import DATA_PROCESSED
from scout.files import write_parquet_atomic


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", action="append", required=True, help="a season like 2627 (repeatable)")
    args = ap.parse_args()
    model = V.load_model()
    failed = False
    for season in args.season:
        t = time.time()
        src = DATA_PROCESSED / f"actions_{season}.parquet"
        if not src.exists():
            sys.exit(f"No {src.name}: run scripts/build_actions.py --season {season}")
        actions = pd.read_parquet(src)
        out = V.match_values(actions, model)
        missing = set(actions["game_id"]) - set(out["game_id"])
        path = DATA_PROCESSED / f"values_{season}.parquet"
        write_parquet_atomic(out, path)
        print(f"{season}: {len(out):,} player-matches in {out['game_id'].nunique():,} matches, "
              f"open-play value {out['vaep'].sum():,.0f} in all -> {path.name}, {time.time() - t:.0f}s")
        if missing:
            print(f"  {len(missing)} match(es) without values: {sorted(missing)[:3]}")
            failed = True
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
