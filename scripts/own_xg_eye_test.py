#!/usr/bin/env python3
"""The engine on Understat's xG and xA against the same engine on our own
(scout/xg.py): the eye test for the swap (made 30 Oct 2026).

    python scripts/own_xg_eye_test.py

Needs data/processed/xg_own_<season>.parquet (scripts/build_xg.py). Both
engines see the same matches and the same everything else; only npxG,
npxG per shot (each source with its own prior, from its own split-half
reliability) and open-play xA differ. Prints how many of each player's top
10 stay, by role; the most-played players whose lists move most; and the
lists of players a scout knows, side by side, with both sources' output.
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from api.main import LAST_N, MIN_MINUTES, MIN_STARTS, load
from scout import features_events
from scout.panel import fold
from scout.pipeline_events import load_matches
from scout.search import search

KNOWN = ["Harry Kane", "Erling Haaland", "Robert Lewandowski", "Kylian Mbappé", "Michael Olise", "Bukayo Saka",
         "Declan Rice", "Pedri", "Trent Alexander-Arnold", "Virgil van Dijk", "Bruno Fernandes", "Florian Wirtz"]


def top(index, pid: int, n: int = 10) -> list[int]:
    return [int(x) for x in search(index, pid, n=n).results["player_id"]]


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    priors = {"understat": 30, "own": features_events.PRIOR_SHOTS}   # npxG per shot, shrunk by
    engines = {}
    for src, k in priors.items():
        features_events.PRIOR_SHOTS = k
        engines[src] = load(LAST_N, MIN_MINUTES, MIN_STARTS, matches=load_matches(None, xg=src))[0]
    features_events.PRIOR_SHOTS = priors["own"]
    us, own = engines["understat"], engines["own"]
    a, b = us.players.set_index("player_id"), own.players.set_index("player_id")
    both = a.index.intersection(b.index)
    print(f"players: Understat engine {len(a)}, own {len(b)}, in both {len(both)}")

    rows = []
    for pid in both:
        la, lb = top(us, pid), top(own, pid)
        rows.append({"player_id": pid, "player": a.loc[pid, "player"], "role": a.loc[pid, "role"],
                     "minutes": a.loc[pid, "minutes"], "kept": len(set(la) & set(lb)),
                     "first_same": la[:1] == lb[:1]})
    df = pd.DataFrame(rows)
    print(f"top 10 kept: mean {df['kept'].mean():.1f} of 10; all 10 {(df['kept'] == 10).mean():.0%}, 8+ "
          f"{(df['kept'] >= 8).mean():.0%}, under 6 {(df['kept'] < 6).mean():.0%}; same first name {df['first_same'].mean():.0%}")
    print("by role: " + ", ".join(f"{r} {g['kept'].mean():.1f}" for r, g in df.groupby("role")))
    busy = df.sort_values("minutes", ascending=False).head(400).sort_values("kept").head(8)
    print("most-played 400, lists that moved most: " + ", ".join(f"{p} ({r}) {k}/10" for p, r, k in
                                                                 zip(busy["player"], busy["role"], busy["kept"])))

    name = {**a["player"].to_dict(), **b["player"].to_dict()}
    folded = a["player"].map(fold)
    for who in KNOWN:
        hit = a.index[folded == fold(who)]
        if not len(hit) or hit[0] not in b.index:
            print(f"\n{who}: not in both")
            continue
        pid = int(hit[0])
        la, lb = top(us, pid), top(own, pid)
        print(f"\n{a.loc[pid, 'player']} ({a.loc[pid, 'role']}): npxG/90 {a.loc[pid, 'npxg90']:.2f} -> {b.loc[pid, 'npxg90']:.2f}, "
              f"xA/90 {a.loc[pid, 'xa90']:.2f} -> {b.loc[pid, 'xa90']:.2f}; {len(set(la) & set(lb))}/10 kept")
        print("  Understat: " + ", ".join(name[i] + ("" if i in lb else "*") for i in la))
        print("  own:       " + ", ".join(name[i] + ("" if i in la else "*") for i in lb))
    print("\n* not in the other list")


if __name__ == "__main__":
    main()
