#!/usr/bin/env python3
"""Find players who play like a given player.

    python scripts/scout.py "Michael Olise"
    python scripts/scout.py "Rodri" --n 15
    python scripts/scout.py "Rodri" --explain "Zubimendi"
    python scripts/scout.py "Declan Rice" --set-pieces        # ...who also deliver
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

SP_KEY = ("\nnpxg90 / xa90: non-penalty xG and open-play xA per 90 (Understat), "
          "shown for level; similarity is style\n"
          "sp_90: set-piece deliveries per 90 (corners, attacking-third free kicks)  "
          "sp_ch100: chances created per 100 deliveries  "
          "sp_pct: percentile of sp_ch100 among takers with 30+ deliveries")
SP_POOL = 30
SP_COLS = ["player", "sp_deliveries", "sp_90", "sp_chances", "sp_ch100", "sp_pct",
           "sp_big_chances", "fk_shots", "fk_goals"]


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
    ap.add_argument("--set-pieces", type=int, nargs="?", const=70, metavar="PCT",
                    help=f"of the {SP_POOL} most similar players, only those whose "
                         "set-piece chance rate is at or above this percentile among "
                         "takers (default 70). Similarity is still open-play style.")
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
    if args.set_pieces is None:
        results = index.find(args.player, n=args.n, max_age=args.max_age)
        only = ""
    else:
        # Among the players who play most like him, the ones who also deliver.
        # Filtering the whole role instead fills the list with takers who have
        # nothing else in common with him (similarity near zero).
        pool = index.find(args.player, n=SP_POOL, max_age=args.max_age)
        pool.insert(0, "rank", range(1, len(pool) + 1))
        results = (pool[pool["sp_pct"] >= args.set_pieces]
                   .head(args.n).reset_index(drop=True))
        only = (f"; of his {SP_POOL} closest, set-piece takers at or above the "
                f"{args.set_pieces}th percentile")

    pd.set_option("display.width", 170)
    print(f"\nMost similar to {args.player}   (last {args.last_n} matches{only})\n")
    if results.empty:
        print(f"None of them. {int(pool['sp_pct'].notna().sum())} of his {SP_POOL} "
              f"closest have 30+ deliveries; the best rates at the "
              f"{pool['sp_pct'].max():.0f}th percentile." if pool["sp_pct"].notna().any()
              else f"None of his {SP_POOL} closest have 30+ set-piece deliveries.")
    else:
        print(results.to_string(index=False))
    print(SP_KEY)

    if args.explain:
        print(f"\n{args.player} vs {args.explain}:\n")
        print(index.explain(args.player, args.explain).to_string(index=False))
        rows = pd.DataFrame([index.lookup(p) for p in (args.player, args.explain)])
        print("\nSet pieces (every loaded match, not part of the similarity):\n")
        print(rows[SP_COLS].to_string(index=False))


if __name__ == "__main__":
    main()
