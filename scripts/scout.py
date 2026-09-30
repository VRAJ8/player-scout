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

SP_KEY = ("\nnpxg90 / xa90: non-penalty xG and open-play xA per 90 (Understat), "
          "shown for level; similarity is style\n"
          "sp_90: set-piece deliveries per 90 (corners, attacking-third free kicks)  "
          "sp_ch100: chances created per 100 deliveries  "
          "sp_pct: percentile of sp_ch100 among takers with 30+ deliveries")
POOL = 30  # --set-pieces and --level filter a player's closest, never the role
SP_COLS = ["player", "sp_deliveries", "sp_90", "sp_chances", "sp_ch100", "sp_pct",
           "sp_big_chances", "fk_shots", "fk_goals"]


def empty_note(pool: pd.DataFrame, sp_pct: int | None, bar: float | None) -> str:
    """Why nobody passed: what each filter let through, and the best on offer."""
    parts = []
    if sp_pct is not None:
        rated = pool["sp_pct"].notna()
        parts.append(
            f"{int((pool['sp_pct'] >= sp_pct).sum())} reach the set-piece bar; "
            + (f"{int(rated.sum())} have 30+ deliveries, the best at the "
               f"{pool['sp_pct'].max():.0f}th percentile" if rated.any()
               else "none has 30+ deliveries"))
    if bar is not None:
        xgi = pool["npxg90"] + pool["xa90"]
        parts.append(f"{int((xgi >= bar).sum())} reach the level bar; the best "
                     f"produces {xgi.max():.2f}")
    return f"None of his {POOL} closest pass. " + ". ".join(parts) + "."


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
    me = index.lookup(args.player)
    bar = None if args.level is None else args.level / 100 * (me["npxg90"] + me["xa90"])
    if args.set_pieces is None and bar is None:
        results = index.find(args.player, n=args.n, max_age=args.max_age)
        only = ""
    else:
        # Among the players who play most like him, the ones who also deliver or
        # produce. Filtering the whole role instead fills the list with players
        # who have nothing else in common with him (similarity near zero).
        pool = index.find(args.player, n=POOL, max_age=args.max_age)
        pool.insert(0, "rank", range(1, len(pool) + 1))
        keep, bars = pd.Series(True, index=pool.index), []
        if args.set_pieces is not None:
            keep &= pool["sp_pct"] >= args.set_pieces
            bars.append(f"set-piece takers at or above the {args.set_pieces}th percentile")
        if bar is not None:
            keep &= (pool["npxg90"] + pool["xa90"]) >= bar
            bars.append(f"at {args.level}%+ of his npxG+xA per 90 "
                        f"({me['npxg90'] + me['xa90']:.2f} -> {bar:.2f}+)")
        results = pool[keep].head(args.n).reset_index(drop=True)
        only = f"; of his {POOL} closest, " + " and ".join(bars)

    pd.set_option("display.width", 170)
    print(f"\nMost similar to {args.player}   (last {args.last_n} matches{only})\n")
    if results.empty:
        print(empty_note(pool, args.set_pieces, bar) if only
              else f"No one else in his role ({me['role']}) clears the minutes and starts floors.")
    else:
        print(results.to_string(index=False))
    if bar is not None:
        role_xgi = index.frame.loc[index.frame["role"] == me["role"], ["npxg90", "xa90"]].sum(axis=1)
        if me["npxg90"] + me["xa90"] < role_xgi.median():
            print(f"\nNote: his npxG+xA per 90 is below the {me['role']} median "
                  f"({role_xgi.median():.2f}), so matching it is a low bar.")
    print(SP_KEY)

    if args.explain:
        print(f"\n{args.player} vs {args.explain}:\n")
        print(index.explain(args.player, args.explain).to_string(index=False))
        rows = pd.DataFrame([index.lookup(p) for p in (args.player, args.explain)])
        print("\nSet pieces (every loaded match, not part of the similarity):\n")
        print(rows[SP_COLS].to_string(index=False))


if __name__ == "__main__":
    main()
