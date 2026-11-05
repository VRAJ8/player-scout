#!/usr/bin/env python3
"""Find players who play like a given player.

    python scripts/scout.py "Michael Olise"
    python scripts/scout.py "Rodri" --n 15
    python scripts/scout.py "Rodri" --explain "Zubimendi"
    python scripts/scout.py "Declan Rice" --set-pieces        # ...who also deliver
    python scripts/scout.py "Harry Kane" --level              # ...at his output level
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
from scout.search import BUCKET_LABELS, POOL, search

SP_KEY = ("\nnpxg90 / xa90: non-penalty xG and open-play xA per 90 (our own model), "
          "shown for level; similarity is style\n"
          "sp_90: set-piece deliveries per 90 (corners, attacking-third free kicks)  "
          "sp_ch100: chances created per 100 deliveries, rated on every ingested season "
          "(sp_rated_on of them)  sp_pct: percentile of sp_ch100 among takers with 30+ deliveries")
SP_COLS = ["player", "sp_deliveries", "sp_90", "sp_chances", "sp_rated_on", "sp_ch100", "sp_pct",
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
                    help=f"of the {POOL} most similar players, only those whose "
                         "set-piece chance rate is at or above this percentile among "
                         "takers (default 70). Similarity is still open-play style.")
    ap.add_argument("--level", type=int, nargs="?", const=80, metavar="PCT",
                    help=f"of the {POOL} most similar players, only those producing at "
                         "least PCT%% of his npxG + open-play xA per 90 (default 80)")
    ap.add_argument("--focus", choices=sorted(BUCKET_LABELS),
                    help="a trait group to count 3x: the brief, e.g. passing_volume for "
                         "another Trent's passing, shooting for another Kane's goals")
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
    found = search(index, args.player, n=args.n, max_age=args.max_age,
                   set_pieces=args.set_pieces, level=args.level, focus=args.focus)
    pool_filters = found.filters[1:] if args.focus else found.filters
    only = (f"; {found.filters[0]}" if args.focus else "") + \
        (f"; of his {POOL} closest, " + " and ".join(pool_filters) if pool_filters else "")

    pd.set_option("display.width", 170)
    print(f"\nMost similar to {args.player}   (last {args.last_n} matches{only})\n")
    if found.empty_reason:
        print(found.empty_reason)
    else:
        print(found.results.drop(columns="player_id").to_string(index=False))
    for note in found.notes:
        print(f"\nNote: {note}")
    print(SP_KEY)

    if args.explain:
        print(f"\n{args.player} vs {args.explain}:\n")
        print(index.explain(args.player, args.explain).to_string(index=False))
        rows = pd.DataFrame([index.lookup(p) for p in (args.player, args.explain)])
        print("\nSet pieces (every loaded match, not part of the similarity):\n")
        print(rows[SP_COLS].to_string(index=False))


if __name__ == "__main__":
    main()
