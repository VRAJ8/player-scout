#!/usr/bin/env python3
"""Fit VAEP on past seasons and judge it on one it hasn't seen.

    python scripts/vaep_report.py                     # train 2023/24-2024/25, test 2025/26
    python scripts/vaep_report.py --train 2324 2425 2526 --test 2627

Needs the action tables (scripts/build_actions.py). Saves the two models to
data/processed/models/ and reports, on the test season:

  the models     Brier score, log loss and AUC for scoring and conceding,
                 against the base rate (Brier skill score), and calibration
                 by decile -- a probability model is only usable if 3% means 3%
  against xT     on the same open-play moves, which ranks "his team scores
                 within 10 actions" better
  players        VAEP per 90 (offensive and defensive) within role, 900+
                 minutes: split-half reliability, relation to xT and to
                 npxG + xA, and the top five of each role (an eye test)
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from scout import vaep, xt
from scout.config import DATA_PROCESSED
from scout.pipeline_events import attach_understat

MIN_MINUTES = 900
MODELS = DATA_PROCESSED / "models"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from xt_report import actions, roles  # noqa: E402  (same loaders as the xT report)


def judge(name: str, y: np.ndarray, p: np.ndarray) -> None:
    base = np.full_like(p, y.mean())
    b, b0 = brier_score_loss(y, p), brier_score_loss(y, base)
    print(f"  {name:9} base rate {y.mean():.4f}  Brier {b:.5f} (base {b0:.5f}, skill {1 - b / b0:+.3f})  "
          f"log loss {log_loss(y, p):.4f} (base {log_loss(y, base):.4f})  AUC {roc_auc_score(y, p):.3f}")
    d = pd.DataFrame({"p": p, "y": y})
    d["decile"] = pd.qcut(d["p"].rank(method="first"), 10, labels=False)
    cal = d.groupby("decile").agg(predicted=("p", "mean"), seen=("y", "mean"))
    print("    calibration by decile, predicted / seen: " + "  ".join(
        f"{r.predicted:.4f}/{r.seen:.4f}" for r in cal.itertuples()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["2324", "2425"])
    ap.add_argument("--test", default="2526")
    args = ap.parse_args()

    t0 = time.time()
    train = pd.concat([actions(s) for s in args.train], ignore_index=True)
    Xtr, ytr = vaep.lean(vaep.features(train)), vaep.labels(train)
    print(f"train {', '.join(args.train)}: {len(train):,} actions, {Xtr.shape[1]} features "
          f"({time.time() - t0:.0f}s); scoring {ytr['scores'].mean():.4f}, conceding {ytr['concedes'].mean():.4f}")
    t1 = time.time()
    model = vaep.fit(Xtr, ytr, shots=vaep.shot_outcomes(train))
    print(f"fitted in {time.time() - t1:.0f}s: {model.scores.n_iter_} and {model.concedes.n_iter_} rounds; "
          f"shot model {model.xg.n_iter_}")
    MODELS.mkdir(parents=True, exist_ok=True)
    path = MODELS / f"vaep_{'_'.join(args.train)}.joblib"
    joblib.dump(model, path)
    del Xtr

    test = actions(args.test)
    Xte, yte = vaep.lean(vaep.features(test)), vaep.labels(test)
    probs = model.predict(Xte)
    print(f"\ntest {args.test}: {len(test):,} actions")
    judge("scores", yte["scores"].to_numpy(), probs["p_scores"].to_numpy())
    judge("concedes", yte["concedes"].to_numpy(), probs["p_concedes"].to_numpy())
    exp = model.expected(test, Xte)
    goal = vaep.shot_outcomes(test)
    judge("xG", goal.to_numpy(), exp["xg"].to_numpy())

    # Against xT, on the moves xT values: who ranks "scores within 10" better?
    grid = xt.fit(train)
    op = test["type"].astype(str).isin(xt.MOVES).to_numpy()
    y = yte["scores"].to_numpy()[op]
    xt_p = grid.grid.ravel()[xt.cells(test.loc[op, "x"], test.loc[op, "y"])]
    print(f"\nopen-play passes, crosses and carries ({op.sum():,}): AUC for 'scores within {vaep.K}' -- "
          f"xT {roc_auc_score(y, xt_p):.3f}, VAEP {roc_auc_score(y, probs['p_scores'].to_numpy()[op]):.3f}")

    # Players: VAEP per 90 over the test season.
    v = vaep.values(test, probs, exp)            # shots at their expected outcome
    np_shot = test["type"].astype(str) == "shot"
    test["xg"] = 0.0
    test.loc[exp.index, "xg"] = exp["xg"].to_numpy()
    test["npxg_ours"] = np.where(np_shot, test["xg"], 0.0)
    test = test.assign(vaep=v["vaep"].to_numpy(), off=v["offensive"].to_numpy(), dfn=v["defensive"].to_numpy(),
                       xt=grid.value(test).to_numpy())
    per = test.groupby(["game_id", "player_id"])[["vaep", "off", "dfn", "xt", "npxg_ours"]].sum()
    m = attach_understat(pd.read_parquet(DATA_PROCESSED / f"player_matches_{args.test}.parquet"), args.test)
    m = m.join(per, on=["game_id", "player_id"]).fillna({c: 0.0 for c in per.columns})
    tot = m.groupby("player_id").agg(player=("player", "last"), minutes=("minutes", "sum"), vaep=("vaep", "sum"),
                                     off=("off", "sum"), dfn=("dfn", "sum"), xt=("xt", "sum"),
                                     np_xg=("np_xg", "sum"), xa=("xa_open", "sum"),
                                     npxg_ours=("npxg_ours", "sum"))
    tot = tot[tot["minutes"] >= MIN_MINUTES].join(roles(args.test).rename("role"), how="inner")
    for c in ("vaep", "off", "dfn", "xt", "np_xg", "xa", "npxg_ours"):
        tot[c + "90"] = tot[c] / tot["minutes"] * 90
    tot["xgxa90"] = tot["np_xg90"] + tot["xa90"]
    print(f"\nour shot model against Understat, npxG per 90 over the season, {len(tot)} players: "
          f"r {tot['npxg_ours90'].corr(tot['np_xg90']):.3f}, totals {tot['npxg_ours'].sum():.0f} vs {tot['np_xg'].sum():.0f}")

    m = m.sort_values(["player_id", "date", "game_id"])
    m["half"] = m.groupby("player_id").cumcount() % 2
    h = m.groupby(["player_id", "half"])[["vaep", "off", "dfn", "minutes"]].sum()
    for c in ("vaep", "off", "dfn"):
        h[c] = h[c] / h["minutes"] * 90
    hw = h.unstack("half").dropna()

    print(f"\nplayers, {args.test}, {MIN_MINUTES}+ minutes ({len(tot)}): VAEP per 90 within role")
    print("split-half r (odd vs even matches) for total / offensive / defensive; rank r with xT and npxG+xA")
    print(f"{'role':4} {'n':>4} {'total':>6} {'off':>6} {'def':>6} {'r xT':>6} {'r xG+xA':>8}   top five (VAEP/90: offensive + defensive)")
    for r, grp in tot.groupby("role"):
        hh = hw.loc[hw.index.intersection(grp.index)]
        rel = {c: hh[(c, 0)].corr(hh[(c, 1)]) for c in ("vaep", "off", "dfn")}
        top = grp.sort_values("vaep90", ascending=False).head(5)
        names = ", ".join(f"{p} {v:.2f} ({o:.2f}+{d:.2f})" for p, v, o, d in
                          zip(top["player"], top["vaep90"], top["off90"], top["dfn90"]))
        print(f"{r:4} {len(grp):>4} {rel['vaep']:>6.2f} {rel['off']:>6.2f} {rel['dfn']:>6.2f} "
              f"{grp['vaep90'].corr(grp['xt90'], method='spearman'):>6.2f} "
              f"{grp['vaep90'].corr(grp['xgxa90'], method='spearman'):>8.2f}   {names}")
    print(f"\nmodel saved to {path.relative_to(DATA_PROCESSED.parent.parent)}; {time.time() - t0:.0f}s in all")


if __name__ == "__main__":
    main()
