#!/usr/bin/env python3
"""Our own xG and xA per player per match, for every season with events.

    python scripts/build_xg.py                    # every season
    python scripts/build_xg.py --season 2627      # one (still valued by the others)

Writes data/processed/xg_own_<season>.parquet in Understat's columns (np_xg,
np_shots, pen_xg, xa_open, xa_sp), which pipeline_events.attach_xg reads
under SCOUT_XG=own. No season is valued by a model that saw it: each
completed season's shots by a model trained on the other completed seasons,
the current one's by a model trained on all of them. Shots tables
(scout/shots.py) are cached in data/processed/shots_<season>.parquet.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from scout import shots as S, xg as X
from scout.config import DATA_PROCESSED
from scout.files import write_parquet_atomic
from scout.touchmap import EVENTS_DIR


def seasons_cached() -> list[str]:
    return sorted({d.name.rsplit("_", 1)[1] for d in EVENTS_DIR.iterdir() if d.is_dir()})


def shots(season: str, rebuild: bool) -> pd.DataFrame:
    path = DATA_PROCESSED / f"shots_{season}.parquet"
    if rebuild or not path.exists():
        write_parquet_atomic(S.season(season), path)
    return pd.read_parquet(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", action="append", help="a season like 2627 (repeatable); default every one")
    ap.add_argument("--rebuild", action="store_true", help="re-read every season's shots from the JSON")
    args = ap.parse_args()
    every = seasons_cached()
    current, completed = every[-1], every[:-1]
    # The current season's table is always re-read: it grows with every ingest.
    tables = {s: shots(s, args.rebuild or s == current) for s in every}
    for season in args.season or every:
        t = time.time()
        train = [s for s in completed if s != season]
        model = X.fit(pd.concat([tables[s] for s in train], ignore_index=True))
        sh = tables[season]
        out = X.player_matches(sh, model.predict(sh))
        path = DATA_PROCESSED / f"xg_own_{season}.parquet"
        write_parquet_atomic(out, path)
        print(f"{season}: valued by a model trained on {', '.join(train)} ({model.model.n_iter_} rounds); "
              f"{len(sh):,} shots, npxG {out['np_xg'].sum():,.0f} for {int(sh['goal'][sh['situation'] != 'penalty'].sum()):,} "
              f"non-penalty goals, open-play xA {out['xa_open'].sum():,.0f} -> {path.name}, {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
