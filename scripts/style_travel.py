#!/usr/bin/env python3
"""Does style travel? The full report: players who changed club between
seasons, against players who stayed (scout/travel.py does the work).

    python scripts/style_travel.py                                  # every completed change of season, pooled
    python scripts/style_travel.py --seasons 2425 2526              # one change of season
    python scripts/style_travel.py --last-n 38 --min-minutes 900 --min-starts 10   # whole seasons

Does a player's later vector find his own earlier one among every player in
his role? Stayers show how far a vector moves anyway (15-match noise, form,
age, a new coach); movers add the change of team. Then, per feature, how
well a player's earlier percentile predicts his later one, for each: a
trait that holds for stayers and not for movers belongs to the team. And
for movers, whether the way he changed points toward his new club (its
players in his role the season before) and away from his old one.
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from scout.travel import SEASONS, run, feature_persistence, shuffled_pull


def summarise(df: pd.DataFrame, label: str) -> None:
    print(f"\n{label}")
    print(f"  {'':24}{'n':>5}{'finds self':>12}{'top 5':>8}{'top 10':>8}"
          f"{'median rank':>13}{'(of pool)':>11}{'self sim':>10}")
    for name, g in label_groups(df):
        if g.empty:
            continue
        print(f"  {name:24}{len(g):5d}{(g['rank'] == 1).mean():12.0%}"
              f"{(g['rank'] <= 5).mean():8.0%}{(g['rank'] <= 10).mean():8.0%}"
              f"{g['rank'].median():13.0f}{g['pool'].median():11.0f}"
              f"{g['self_sim'].median():10.2f}")


def label_groups(df):
    st, mv = df[df["status"] == "stayer"], df[df["status"] == "mover"]
    same_league = mv["league_a"] == mv["league_b"]
    return [("stayed at his club", st), ("changed club", mv),
            ("  same league", mv[same_league]), ("  another league", mv[~same_league])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", nargs="+", default=list(SEASONS),
                    help="two or more seasons; each change to the next is pooled")
    ap.add_argument("--last-n", type=int, default=15)
    ap.add_argument("--min-minutes", type=int, default=270)
    ap.add_argument("--min-starts", type=int, default=5)
    ap.add_argument("--show", type=int, default=20, help="movers to list by name")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    ts = run(args.seasons, args.last_n, args.min_minutes, args.min_starts)

    print(f"Last {args.last_n} matches of each season ({args.min_minutes}+ min, "
          f"{args.min_starts}+ starts)")
    for t in ts:
        df = t["pairs"]
        counts = df.groupby("status").size().to_dict()
        changed = (df["role"] != df["role_b"]).groupby(df["status"]).mean()
        print(f"  {t['label']}: {len(df)} players in both; stayed {counts.get('stayer', 0)}, "
              f"changed club {counts.get('mover', 0)}, inside a window "
              f"{counts.get('mixed', 0)} (left out); main role changed: stayers "
              f"{changed.get('stayer', 0):.0%}, movers {changed.get('mover', 0):.0%} "
              f"(compared only where it didn't)")

    res = pd.concat([t["res"] for t in ts])
    summarise(res, "Does his later vector find his own earlier one, among everyone in his role?")
    print("  (by chance: finds self under 1% -- pools of 60-430 -- median rank half the pool)")
    if len(ts) > 1:
        for t in ts:
            summarise(t["res"], f"  {t['label']} alone")

    print("\nBy role (finds self / median rank):")
    for role, g in res.groupby("role"):
        parts = []
        for name, s in (("stayers", g[g["status"] == "stayer"]), ("movers", g[g["status"] == "mover"])):
            parts.append(f"{name} {len(s):3d}: {(s['rank'] == 1).mean():4.0%} / {s['rank'].median():4.0f}"
                         if len(s) else f"{name}   0")
        print(f"  {role:3} pool {int(g['pool'].median()):3d}   " + "   ".join(parts))

    feats = ts[0]["features"]
    persist = pd.concat([t["persist"] for t in ts], ignore_index=True)
    per = feature_persistence(persist, persist["early"], persist["late"], feats)
    print("\nWhich traits travel: rank correlation of a player's percentile across "
          "consecutive seasons")
    print(f"  {'feature':28}{'trait':14}{'stayers':>9}{'movers':>8}{'drop':>7}")
    for f, r in per.sort_values("drop", ascending=False).iterrows():
        print(f"  {f:28}{r['trait']:14}{r['stayer']:9.2f}{r['mover']:8.2f}{r['drop']:7.2f}")
    by_trait = per.groupby("trait")[["stayer", "mover", "drop"]].mean().sort_values("drop")
    print("\n  by trait (mean):")
    for t, r in by_trait.iterrows():
        print(f"  {t:42}{r['stayer']:9.2f}{r['mover']:8.2f}{r['drop']:7.2f}")

    pull = pd.concat([t["pull"]["pull"] for t in ts if len(t["pull"])])
    if len(pull):
        rng = np.random.default_rng(0)
        print(f"\nTeam pull, movers with players in his role at both clubs ({len(pull)}): "
              f"cos(his change, new club - old club) mean {pull.mean():.2f}, "
              f"median {pull.median():.2f}, positive for {(pull > 0).mean():.0%}")
        null = [pd.concat([shuffled_pull(t, rng) for t in ts if len(t["pull"])]).mean()
                for _ in range(200)]
        print(f"  with clubs shuffled between movers of the same role: mean "
              f"{np.mean(null):.2f} (95% of shuffles {np.percentile(null, 2.5):.2f} "
              f"to {np.percentile(null, 97.5):.2f})")

    if not args.show:
        return
    movers = res[res["status"] == "mover"]
    show = movers.sort_values("minutes", ascending=False).head(args.show)
    print(f"\nThe {args.show} movers with the most minutes in the later season, best kept first:")
    for _, r in show.sort_values("rank").iterrows():
        note = "himself" if r["rank"] == 1 else f"{r['closest_other']} ({r['closest_other_sim']:.2f})"
        print(f"  {r['player'][:22]:22} {r['role']:3} {r['club_a'][:14]:>14} -> {r['club_b'][:14]:14}"
              f" {r['transition'][-4:]} rank {r['rank']:3d}/{r['pool']:<4d} self {r['self_sim']:.2f}"
              f"   closest: {note}")


if __name__ == "__main__":
    main()
