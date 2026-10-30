#!/usr/bin/env python3
"""Fit expected threat on past seasons, and check it on one it hasn't seen.

    python scripts/xt_report.py                       # train 2023/24-2024/25, test 2025/26
    python scripts/xt_report.py --train 2324 2425 2526 --test 2627

Needs the action tables (scripts/build_actions.py). Reports:

  the grid       where threat lives (a goal-mouth cell should dwarf midfield)
  calibration    on the test season, does an action's starting xT predict
                 that his team scores within the next 10 actions, by decile?
  players        xT added per 90 over the test season (900+ minutes), within
                 role: the top ten (an eye test), split-half reliability
                 (odd vs even matches), and how it relates to npxG + xA and
                 to progressive passes.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from scout import vaep, xt
from scout.config import DATA_PROCESSED
from scout.features_events import ROLE_GROUPS
from scout.pipeline_events import attach_understat

HORIZON = vaep.K          # actions: VAEP's label, so both are judged on the same one
MIN_MINUTES = 900


def actions(season: str) -> pd.DataFrame:
    path = DATA_PROCESSED / f"actions_{season}.parquet"
    if not path.exists():
        sys.exit(f"No {path.name}: run scripts/build_actions.py --season {season}")
    return pd.read_parquet(path)


def roles(season: str) -> pd.Series:
    """player_id -> the role group he played most minutes in that season."""
    m = pd.read_parquet(DATA_PROCESSED / f"player_matches_{season}.parquet")
    m["group"] = m["position"].map(ROLE_GROUPS)
    m = m[m["group"].notna() & (m["group"] != "GK")]
    return m.groupby(["player_id", "group"])["minutes"].sum().reset_index() \
        .sort_values("minutes").drop_duplicates("player_id", keep="last").set_index("player_id")["group"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["2324", "2425"])
    ap.add_argument("--test", default="2526")
    args = ap.parse_args()

    train = pd.concat([actions(s) for s in args.train], ignore_index=True)
    model = xt.fit(train)
    g = model.grid
    print(f"grid fitted on {', '.join(args.train)}: {len(train):,} actions, {model.iterations} iterations")
    print(f"  most threatening cell {g.max():.3f} (row {g.argmax() // xt.NX}, col {g.argmax() % xt.NX}); "
          f"centre circle {g[xt.NY // 2, xt.NX // 2]:.4f}; own box {g[xt.NY // 2, 0]:.4f}")
    print("  by column, own goal -> opponent's (central rows):",
          " ".join(f"{v:.3f}" for v in g[xt.NY // 2 - 1: xt.NY // 2 + 1].mean(axis=0)))

    test = actions(args.test)
    start = xt.cells(test["x"], test["y"])
    test_xt = model.grid.ravel()[start]
    label = vaep.labels(test)["scores"].to_numpy()
    op = test["type"].astype(str).isin(xt.MOVES + xt.SHOTS)
    df = pd.DataFrame({"xt": test_xt[op], "y": label[op]})
    df["decile"] = pd.qcut(df["xt"].rank(method="first"), 10, labels=False)
    cal = df.groupby("decile").agg(xt=("xt", "mean"), scored=("y", "mean"), n=("y", "size"))
    print(f"\ncalibration on {args.test} ({op.sum():,} open-play actions; label: his team scores "
          f"within {HORIZON} actions, base rate {df['y'].mean():.4f})")
    print(cal.to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"  rank correlation across cells: "
          f"{pd.Series(test_xt[op]).groupby(start[op]).mean().corr(pd.Series(label[op]).groupby(start[op]).mean(), method='spearman'):.3f}")

    # Players: xT added per 90 over the test season.
    test["xt"] = model.value(test).to_numpy()
    m = pd.read_parquet(DATA_PROCESSED / f"player_matches_{args.test}.parquet")
    m = attach_understat(m, args.test)
    per_match = test.groupby(["game_id", "player_id"])["xt"].sum()
    m = m.join(per_match, on=["game_id", "player_id"]).fillna({"xt": 0.0})
    role = roles(args.test)
    tot = m.groupby("player_id").agg(player=("player", "last"), team=("team", "last"), minutes=("minutes", "sum"),
                                     xt=("xt", "sum"), np_xg=("np_xg", "sum"), xa=("xa_open", "sum"),
                                     prog=("prog_passes", "sum"))
    tot = tot[tot["minutes"] >= MIN_MINUTES].join(role.rename("role"), how="inner")
    for c in ("xt", "np_xg", "xa", "prog"):
        tot[c + "90"] = tot[c] / tot["minutes"] * 90
    tot["xgxa90"] = tot["np_xg90"] + tot["xa90"]

    # Split-half: odd and even matches of each player, per 90, correlated within role.
    m = m.sort_values(["player_id", "date", "game_id"])
    m["half"] = m.groupby("player_id").cumcount() % 2
    halves = m.groupby(["player_id", "half"]).agg(xt=("xt", "sum"), minutes=("minutes", "sum")).reset_index()
    halves["xt90"] = halves["xt"] / halves["minutes"] * 90
    hw = halves.pivot(index="player_id", columns="half", values="xt90").dropna()

    print(f"\nplayers, {args.test}, {MIN_MINUTES}+ minutes ({len(tot)}): xT added per 90 within role")
    print(f"{'role':4} {'n':>4} {'split-half r':>13} {'r vs npxG+xA':>13} {'r vs prog':>10}   top five")
    for r, grp in tot.groupby("role"):
        h = hw.loc[hw.index.intersection(grp.index)]
        rel = h[0].corr(h[1]) if len(h) > 5 else float("nan")
        sb = 2 * rel / (1 + rel) if rel == rel else rel
        top = grp.sort_values("xt90", ascending=False).head(5)
        names = ", ".join(f"{p} {v:.3f}" for p, v in zip(top["player"], top["xt90"]))
        print(f"{r:4} {len(grp):>4} {rel:>6.2f} ({sb:.2f}) {grp['xt90'].corr(grp['xgxa90'], method='spearman'):>13.2f} "
              f"{grp['xt90'].corr(grp['prog90'], method='spearman'):>10.2f}   {names}")


if __name__ == "__main__":
    main()
