#!/usr/bin/env python3
"""Our own xG and xA against Understat's: can they stand in for it?

    python scripts/xg_report.py                   # train 2023/24-2024/25, test 2025/26
    python scripts/xg_report.py --rebuild         # re-read the shots from the cached JSON first

Builds the shots table (scout/shots.py) per season, cached in
data/processed/shots_<season>.parquet, and reports:

  the table      shots per player per match against the style pipeline's
                 count -- the same JSON read by different code
  the model      on the test season, non-penalty shots: AUC, Brier score
                 against the base rate, log loss, calibration by decile; what
                 the assist adds (the model without it); by situation
  vs Understat   per player over the test season (900+ minutes): npxG and
                 open-play xA per 90 and npxG per shot, correlation and totals;
                 then split-half reliability within role, ours against
                 theirs -- a feature is only as good as it is steady
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from scout import shots as S, xg as X
from scout.config import DATA_PROCESSED
from scout.files import write_parquet_atomic
from scout.pipeline_events import attach_understat

sys.path.append(str(Path(__file__).resolve().parent))   # after scout/, which scripts/scout.py would shadow
from xt_report import roles  # noqa: E402

MIN_MINUTES = 900


def shots(season: str, rebuild: bool) -> pd.DataFrame:
    path = DATA_PROCESSED / f"shots_{season}.parquet"
    if rebuild or not path.exists():
        write_parquet_atomic(S.season(season), path)
    return pd.read_parquet(path)


def check(sh: pd.DataFrame, season: str) -> None:
    style = pd.read_parquet(DATA_PROCESSED / f"player_matches_{season}.parquet").set_index(["game_id", "player_id"])["shots"]
    mine = sh.groupby(["game_id", "player_id"]).size().rename("mine")
    games = set(sh["game_id"])
    j = pd.concat([mine, style[style.index.get_level_values(0).isin(games)]], axis=1).fillna(0)
    off = j["mine"] != j["shots"]
    print(f"  {season}: {len(sh):,} shots in {sh['game_id'].nunique():,} matches, "
          f"{sh['assister_id'].notna().mean():.0%} linked to an assist; "
          f"against the style counts {int(off.sum())} of {len(j):,} player-matches disagree")


def judge(name: str, y: np.ndarray, p: np.ndarray, deciles: bool = False) -> None:
    b, b0 = brier_score_loss(y, p), brier_score_loss(y, np.full_like(p, y.mean()))
    print(f"  {name:28} n {len(y):6,}  goals {y.mean():.3f}  predicted {p.mean():.3f}  AUC {roc_auc_score(y, p):.3f}  "
          f"Brier skill {1 - b / b0:+.3f}  log loss {log_loss(y, p):.4f}")
    if deciles:
        d = pd.DataFrame({"p": p, "y": y})
        d["q"] = pd.qcut(d["p"].rank(method="first"), 10, labels=False)
        c = d.groupby("q").agg(p=("p", "mean"), y=("y", "mean"))
        print("    calibration by decile, predicted / seen: " + "  ".join(f"{r.p:.3f}/{r.y:.3f}" for r in c.itertuples()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["2324", "2425"])
    ap.add_argument("--test", default="2526")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    print("shots table")
    tables = {s: shots(s, args.rebuild) for s in args.train + [args.test]}
    for s, sh in tables.items():
        check(sh, s)
    train = pd.concat([tables[s] for s in args.train], ignore_index=True)
    test = tables[args.test]

    model = X.fit(train)
    no_assist = X.fit(train, columns=[c for c in X.FEATURES if not c.startswith("assist")])
    np_test = test[test["situation"] != "penalty"]
    y = np_test["goal"].to_numpy()
    p = model.predict(np_test)
    print(f"\nthe model: trained on {', '.join(args.train)} ({len(train):,} shots, {model.model.n_iter_} rounds), "
          f"penalties {model.penalty:.3f}; tested on {args.test}, non-penalty shots")
    judge("ours", y, p, deciles=True)
    judge("ours without the assist", y, no_assist.predict(np_test))
    judge("Opta's BigChance flag alone", y, np_test["big_chance"].to_numpy(float))
    for sit, g in np_test.groupby("situation"):
        if len(g) > 300:
            judge(f"  {sit}", g["goal"].to_numpy(), model.predict(g))

    # Against Understat, per player over the test season.
    own = X.player_matches(test, model.predict(test))
    m = attach_understat(pd.read_parquet(DATA_PROCESSED / f"player_matches_{args.test}.parquet"), args.test)
    m = m.merge(own, on=["game_id", "player_id"], how="left", suffixes=("", "_own"))
    for c in ("np_xg_own", "np_shots_own", "xa_open_own"):
        m[c] = m[c].fillna(0.0)
    m = m[m["np_xg"].notna()]                              # where Understat has the match
    print(f"\nagainst Understat, {args.test}: totals over every matched player-match -- npxG ours "
          f"{m['np_xg_own'].sum():.0f}, theirs {m['np_xg'].sum():.0f}; open-play xA ours {m['xa_open_own'].sum():.0f}, "
          f"theirs {m['xa_open'].sum():.0f}; non-penalty shots ours {m['np_shots_own'].sum():.0f}, theirs {m['np_shots'].sum():.0f}")
    print(f"  per player-match: npxG r {m['np_xg_own'].corr(m['np_xg']):.3f}, open-play xA r {m['xa_open_own'].corr(m['xa_open']):.3f}")

    tot = m.groupby("player_id").agg(minutes=("minutes", "sum"), **{c: (c, "sum") for c in
                                     ("np_xg", "np_xg_own", "xa_open", "xa_open_own", "np_shots", "np_shots_own")})
    tot = tot[tot["minutes"] >= MIN_MINUTES].join(roles(args.test).rename("role"), how="inner")
    for c in ("np_xg", "np_xg_own", "xa_open", "xa_open_own"):
        tot[c + "90"] = tot[c] / tot["minutes"] * 90
    shooters = tot[(tot["np_shots"] >= 20) & (tot["np_shots_own"] >= 20)]
    print(f"  per player, {len(tot)} with {MIN_MINUTES}+ minutes: npxG/90 r {tot['np_xg90'].corr(tot['np_xg_own90']):.3f}, "
          f"open-play xA/90 r {tot['xa_open90'].corr(tot['xa_open_own90']):.3f}; npxG per shot r "
          f"{(shooters['np_xg'] / shooters['np_shots']).corr(shooters['np_xg_own'] / shooters['np_shots_own']):.3f} "
          f"({len(shooters)} with 20+ shots)")

    # Split-half within role: odd and even matches, per 90.
    m = m.sort_values(["player_id", "date", "game_id"])
    m["half"] = m.groupby("player_id").cumcount() % 2
    cols = ["np_xg", "np_xg_own", "xa_open", "xa_open_own"]
    h = m.groupby(["player_id", "half"])[cols + ["minutes"]].sum()
    for c in cols:
        h[c] = h[c] / h["minutes"] * 90
    hw = h.unstack("half").dropna()
    print(f"\nsplit-half r within role (odd vs even matches), {MIN_MINUTES}+ minutes: theirs / ours")
    print(f"  {'role':4} {'n':>4}   {'npxG/90':>13}   {'open-play xA/90':>15}   rank r with theirs: npxG/90  xA/90")
    for r, g in tot.groupby("role"):
        hh = hw.loc[hw.index.intersection(g.index)]
        rel = {c: hh[(c, 0)].corr(hh[(c, 1)]) for c in cols}
        print(f"  {r:4} {len(g):>4}   {rel['np_xg']:>6.2f} / {rel['np_xg_own']:.2f}   {rel['xa_open']:>8.2f} / {rel['xa_open_own']:.2f}"
              f"   {g['np_xg90'].corr(g['np_xg_own90'], method='spearman'):>26.2f}  {g['xa_open90'].corr(g['xa_open_own90'], method='spearman'):.2f}")
    print(f"\n{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
