#!/usr/bin/env python3
"""Attacking VAEP against xT added, side by side: which one belongs on the site?

    python scripts/value_eye_test.py                  # 2025/26, models from 2023/24-2024/25
    python scripts/value_eye_test.py --rebuild        # recompute the per-match values

Both on the season neither model saw. Open play only, like style: set pieces
and restarts (corners, free kicks, throw-ins, goal kicks, penalties) are left
out of both. Per 90 within role, 900+ minutes, the role he played most minutes
in. Prints, for players a scout knows, each one's percentile on both and on
npxG + xA (already on the site), what his VAEP is made of, then each role's
top eight on both and the players they disagree about most.

Per player-match values are cached in data/processed/value_eye_test_<season>.parquet.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd

from scout import vaep, xt
from scout.config import DATA_PROCESSED
from scout.panel import fold
from scout.pipeline_events import attach_understat

sys.path.append(str(Path(__file__).resolve().parent))   # after scout/, which scripts/scout.py would shadow
from vaep_report import MODELS  # noqa: E402
from xt_report import actions, roles  # noqa: E402

MIN_MINUTES = 900
RESTARTS = ("corner_crossed", "corner_short", "freekick_crossed", "freekick_short", "shot_freekick",
            "shot_penalty", "throw_in", "goalkick")
PARTS = {"passing": ("pass", "cross"), "carrying": ("carry", "take_on"), "shooting": ("shot",)}
KNOWN = [
    # wingers. "Name/Team" where two players share a name.
    "Michael Olise", "Lamine Yamal", "Bukayo Saka", "Vinicius Junior", "Jeremy Doku", "Khvicha Kvaratskhelia",
    "Raphinha", "Mohamed Salah",
    # strikers
    "Harry Kane", "Erling Haaland", "Kylian Mbappe", "Ousmane Dembele", "Robert Lewandowski",
    "Lautaro Martinez", "Viktor Gyokeres", "Julian Alvarez",
    # attacking and central midfielders
    "Florian Wirtz", "Bruno Fernandes", "Jude Bellingham", "Jamal Musiala", "Cole Palmer", "Martin Ødegaard",
    "Pedri", "Vitinha/PSG", "Nicolo Barella",
    # holding midfielders
    "Declan Rice", "Rodri", "Joshua Kimmich", "Frenkie de Jong", "Martin Zubimendi", "Moises Caicedo",
    # full-backs
    "Trent Alexander-Arnold", "Pedro Porro", "Alphonso Davies", "Achraf Hakimi", "Nuno Mendes",
    "Federico Dimarco", "Alejandro Grimaldo",
    # centre-backs
    "Virgil van Dijk", "William Saliba", "Gabriel Magalhães", "Antonio Rudiger", "Alessandro Bastoni", "Josko Gvardiol",
]


def build(season: str, train: list[str]) -> pd.DataFrame:
    """Per (game, player): xT added, attacking VAEP by part, and what was left out."""
    model = joblib.load(MODELS / f"vaep_{'_'.join(train)}.joblib")
    grid = xt.fit(pd.concat([actions(s) for s in train], ignore_index=True))
    a = actions(season)
    f = vaep.lean(vaep.features(a))
    v = vaep.values(a, model.predict(f), model.expected(a, f))
    t = a["type"].astype(str)
    out = pd.DataFrame({"game_id": a["game_id"], "player_id": a["player_id"],
                        "xt": grid.value(a).to_numpy(),
                        "off": np.where(t.isin(RESTARTS), 0.0, v["offensive"]),
                        "off_restarts": np.where(t.isin(RESTARTS), v["offensive"], 0.0)})
    for part, types in PARTS.items():
        out["off_" + part] = np.where(t.isin(types), v["offensive"], 0.0)
    return out.groupby(["game_id", "player_id"]).sum().reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="2526")
    ap.add_argument("--train", nargs="+", default=["2324", "2425"])
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    path = DATA_PROCESSED / f"value_eye_test_{args.season}.parquet"
    if args.rebuild or not path.exists():
        build(args.season, args.train).to_parquet(path)
    per = pd.read_parquet(path)
    vals = [c for c in per.columns if c not in ("game_id", "player_id")]

    m = attach_understat(pd.read_parquet(DATA_PROCESSED / f"player_matches_{args.season}.parquet"), args.season)
    m = m.merge(per, on=["game_id", "player_id"], how="left").fillna({c: 0.0 for c in vals})
    tot = m.groupby("player_id").agg(player=("player", "last"), team=("team", "last"),
                                     minutes=("minutes", "sum"), np_xg=("np_xg", "sum"), xa=("xa_open", "sum"),
                                     prog=("prog_passes", "sum"), **{c: (c, "sum") for c in vals})
    tot = tot[tot["minutes"] >= MIN_MINUTES].join(roles(args.season).rename("role"), how="inner")
    for c in vals + ["np_xg", "xa", "prog"]:
        tot[c + "90"] = tot[c] / tot["minutes"] * 90
    tot["xgxa90"] = tot["np_xg90"] + tot["xa90"]
    for c in ("off90", "xt90", "xgxa90"):
        tot[c[:-2] + "_pct"] = (tot.groupby("role")[c].rank(pct=True) * 100).round().astype(int)

    # Split-half: odd and even matches, per 90.
    m = m.sort_values(["player_id", "date", "game_id"])
    m["half"] = m.groupby("player_id").cumcount() % 2
    h = m.groupby(["player_id", "half"])[["off", "xt", "minutes"]].sum()
    h["off"], h["xt"] = h["off"] / h["minutes"] * 90, h["xt"] / h["minutes"] * 90
    hw = h.unstack("half").dropna()

    print(f"{args.season}, {MIN_MINUTES}+ minutes, {len(tot)} players; open play; per 90 within role\n")
    print(f"{'role':4} {'n':>4}  split-half: VAEP  xT   rank r: VAEP~xT  VAEP~xG+xA  xT~xG+xA  xT~prog  VAEP~prog")
    for r, g in tot.groupby("role"):
        hh = hw.loc[hw.index.intersection(g.index)]
        rs = lambda a, b: g[a].corr(g[b], method="spearman")  # noqa: E731
        print(f"{r:4} {len(g):>4}  {hh[('off', 0)].corr(hh[('off', 1)]):>15.2f} {hh[('xt', 0)].corr(hh[('xt', 1)]):>4.2f}"
              f"  {rs('off90', 'xt90'):>14.2f} {rs('off90', 'xgxa90'):>11.2f} {rs('xt90', 'xgxa90'):>9.2f}"
              f" {rs('xt90', 'prog90'):>8.2f} {rs('off90', 'prog90'):>10.2f}")

    folded = tot["player"].map(fold)
    print(f"\n{'player':24} {'team':16} {'role':4} {'min':>5}  {'VAEP/90':>7} {'pct':>4}  {'xT/90':>6} {'pct':>4}"
          f"  {'xG+xA':>5} {'pct':>4}   VAEP from passing / carrying / shooting")
    for entry in KNOWN:
        name, _, team = entry.partition("/")          # "Vitinha/PSG": two players share the name
        k = fold(name)
        hit = tot[folded == k]
        if hit.empty:
            hit = tot[folded.str.contains(k, regex=False)]
        if team:
            hit = hit[hit["team"] == team]
        if hit.empty:
            print(f"{name:24} -- under {MIN_MINUTES} minutes or not found")
            continue
        p = hit.sort_values("minutes").iloc[-1]
        print(f"{p['player'][:24]:24} {p['team'][:16]:16} {p['role']:4} {p['minutes']:>5.0f}  {p['off90']:>7.3f} {p['off_pct']:>4}"
              f"  {p['xt90']:>6.3f} {p['xt_pct']:>4}  {p['xgxa90']:>5.2f} {p['xgxa_pct']:>4}"
              f"   {p['off_passing90']:.3f} / {p['off_carrying90']:.3f} / {p['off_shooting90']:.3f}")

    for r, g in tot.groupby("role"):
        top_v = g.sort_values("off90", ascending=False).head(8)
        top_x = g.sort_values("xt90", ascending=False).head(8)
        print(f"\n{r}: top eight\n  VAEP: " + ", ".join(f"{p} ({x})" for p, x in zip(top_v["player"], top_v["xt_pct"]))
              + "\n  xT:   " + ", ".join(f"{p} ({v})" for p, v in zip(top_x["player"], top_x["off_pct"])))
        gap = g.assign(gap=g["off_pct"] - g["xt_pct"])
        hi_v = gap[(gap["off_pct"] >= 85) & (gap["xt_pct"] <= 50)].sort_values("gap", ascending=False).head(4)
        hi_x = gap[(gap["xt_pct"] >= 85) & (gap["off_pct"] <= 50)].sort_values("gap").head(4)
        if len(hi_v):
            print("  VAEP high, xT not: " + ", ".join(
                f"{p} {v}/{x} (xG+xA {q})" for p, v, x, q in zip(hi_v["player"], hi_v["off_pct"], hi_v["xt_pct"], hi_v["xgxa_pct"])))
        if len(hi_x):
            print("  xT high, VAEP not: " + ", ".join(
                f"{p} {v}/{x} (xG+xA {q})" for p, v, x, q in zip(hi_x["player"], hi_x["off_pct"], hi_x["xt_pct"], hi_x["xgxa_pct"])))


if __name__ == "__main__":
    main()
