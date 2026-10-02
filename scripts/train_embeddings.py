#!/usr/bin/env python3
"""Learned player embeddings against today's engine, on the transfer test.

    python scripts/train_embeddings.py                       # 5-fold CV on the dev players
    python scripts/train_embeddings.py --context --diverse --mover-share 0.5 --lam 0 0.3
    python scripts/train_embeddings.py ... --test            # once, at the end: the locked players
    mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db # every run, its settings and scores

20% of players are locked away as a test set (fixed seed). Every design
decision is made by cross-validation on the other 80%; the locked players are
scored once, with --test, by models trained on all the dev players. Comparing
many variants on one set of scores fits the scores a little each time -- the
garden of forking paths -- and the locked set is the honest number.

Player-disjoint cross-validation: players are split into five folds; each
fold's model trains on the other four and is tested only on players it has
never seen, so every player is scored once, out of sample. Splitting spells
at random instead would let the model memorise a player from his other
spells and flatter it. Every model and today's engine are scored on the same
pairs (scout/retrieval.py); the difference comes with a paired bootstrap
interval. A club probe -- logistic regression guessing a spell's club from
its vector, trained and tested on different players -- measures how much
club is left in the vectors: lower is better, chance is ~1%.

Runs are logged to MLflow (mlruns/, gitignored): parameters, scores per
fold and pooled, and the per-pair ranks.
"""
import argparse
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from scout import embedding, retrieval, windows  # noqa: E402
from scout.pipeline_events import load_matches  # noqa: E402

SEASONS = ["2324", "2425", "2526", "2627"]
MLRUNS = ROOT / "mlruns"
TEST_SHARE, TEST_SEED = 0.2, 2026     # never change: the locked players stay locked


def locked_players(players: np.ndarray) -> set:
    order = np.random.default_rng(TEST_SEED).permutation(np.unique(players))
    return set(order[: int(len(order) * TEST_SHARE)].tolist())


def folds_of(players: np.ndarray, k: int, seed: int) -> list[set]:
    """Players split into k folds at random (fixed seed): disjoint, covering all."""
    order = np.random.default_rng(seed).permutation(np.unique(players))
    return [set(order[i::k].tolist()) for i in range(k)]


def club_probe(vectors: np.ndarray, spells: pd.DataFrame, seed: int) -> float:
    """Accuracy of guessing a spell's club from its vector, trained on half the
    players and tested on the other half (clubs seen in both halves)."""
    rng = np.random.default_rng(seed)
    ids = spells["player_id"].to_numpy()
    half = set(rng.permutation(np.unique(ids))[: len(np.unique(ids)) // 2].tolist())
    train = np.array([p in half for p in ids])
    clubs = spells["team"].to_numpy()
    shared = set(clubs[train]) & set(clubs[~train])
    keep = np.array([c in shared for c in clubs])
    tr, te = train & keep, ~train & keep
    probe = LogisticRegression(max_iter=2000, C=1.0).fit(vectors[tr], clubs[tr])
    return float((probe.predict(vectors[te]) == clubs[te]).mean())


def score(name: str, ranks: pd.DataFrame, probes: list[float]) -> dict:
    s = retrieval.summary(ranks)
    s["club_probe"] = float(np.mean(probes))
    s["method"] = name
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, nargs="+", default=[0.0, 0.1, 0.3, 1.0])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=embedding.Config.epochs)
    ap.add_argument("--dim", type=int, default=embedding.Config.dim)
    ap.add_argument("--tau", type=float, default=embedding.Config.tau)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--context", action="store_true", help="feed the team's style too")
    ap.add_argument("--diverse", action="store_true", help="positives from different club-seasons")
    ap.add_argument("--mover-share", type=float, default=0.0, help="share of a batch from 2-club players")
    ap.add_argument("--test", action="store_true", help="score the locked players (do this once)")
    ap.add_argument("--encoder", choices=["mlp", "linear"], default="mlp")
    ap.add_argument("--lr", type=float, default=embedding.Config.lr)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    spells = windows.spells(load_matches(SEASONS)).reset_index(drop=True)
    x, base = windows.features(spells), windows.baseline_vectors(spells)
    ctx = windows.team_context(spells)
    players, clubs = spells["player_id"].to_numpy(), spells["team"].to_numpy()
    seasons = spells["season"].to_numpy()
    locked = locked_players(players)
    dev = np.array([p not in locked for p in players])
    if args.test:
        # one "fold": train on every dev player, score only the locked ones
        folds = [locked]
    else:
        folds = folds_of(players[dev], args.folds, args.seed)
    asked = set().union(*folds)
    print(f"{len(spells):,} spells of {spells['player_id'].nunique():,} players; "
          + (f"TEST: {len(locked)} locked players" if args.test else
             f"{args.folds} player-disjoint folds of the {len(set(players[dev]))} dev players"))

    MLRUNS.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{MLRUNS / 'mlflow.db'}")
    if mlflow.get_experiment_by_name("embeddings") is None:
        mlflow.create_experiment("embeddings", artifact_location=(MLRUNS / "artifacts").as_uri())
    mlflow.set_experiment("embeddings")

    def fold_probes(vectors_for_fold):
        return [club_probe(vectors_for_fold(f), spells[spells["player_id"].isin(fold)].reset_index(drop=True), args.seed)
                for f, fold in enumerate(folds)]

    results, all_ranks = [], {}
    kind = "test" if args.test else "cv"
    with mlflow.start_run(run_name=f"{kind}-{time.strftime('%Y%m%d-%H%M')}"):
        mlflow.log_params({"kind": kind, "folds": len(folds), "seed": args.seed, "spells": len(spells),
                           "window": windows.WINDOW, "seasons": ",".join(SEASONS)})
        # today's engine: no training, so every asked player at once
        base_ranks = retrieval.transfer_test(spells, base, players=asked)
        mask = lambda f: spells["player_id"].isin(folds[f]).to_numpy()  # noqa: E731
        base_probe = fold_probes(lambda f: base[mask(f)])
        results.append(score("today's engine", base_ranks, base_probe))
        all_ranks["today's engine"] = base_ranks
        with mlflow.start_run(run_name="today's engine", nested=True):
            mlflow.log_metrics({k: v for k, v in results[-1].items() if isinstance(v, float)})

        for lam in args.lam:
            cfg = embedding.Config(lam=lam, epochs=args.epochs, dim=args.dim, tau=args.tau,
                                   seed=args.seed, context=args.context, diverse=args.diverse,
                                   mover_share=args.mover_share, encoder=args.encoder, lr=args.lr)
            name = (f"{'linear' if cfg.encoder == 'linear' else 'learned'}{' +ctx' if cfg.context else ''}{' +div' if cfg.diverse else ''}"
                    f"{f' +mov{cfg.mover_share:g}' if cfg.mover_share else ''}, lambda {lam:g}")
            t0, ranks, probes = time.time(), [], []
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.log_params(cfg.asdict())
                for f, fold in enumerate(folds):
                    # the locked players never train anything
                    train = dev & ~spells["player_id"].isin(fold).to_numpy()
                    enc = embedding.train(x[train], players[train], clubs[train], cfg,
                                          seasons=seasons[train], ctx=ctx[train],
                                          init_weights=windows.trait_weights(spells.attrs["features"]))
                    z = embedding.embed(enc, x, ctx, cfg)
                    r = retrieval.transfer_test(spells, z, players=fold)
                    ranks.append(r)
                    probes.append(club_probe(z[mask(f)], spells[mask(f)].reset_index(drop=True), args.seed))
                    fs = retrieval.summary(r)
                    mlflow.log_metrics({f"fold{f}_{k}": v for k, v in fs.items() if isinstance(v, float)})
                pooled = pd.concat(ranks, ignore_index=True)
                results.append(score(name, pooled, probes))
                all_ranks[name] = pooled
                mlflow.log_metrics({k: v for k, v in results[-1].items() if isinstance(v, float)})
                path = MLRUNS / f"ranks_lam{lam:g}.csv"
                pooled.to_csv(path, index=False)
                mlflow.log_artifact(str(path))
            print(f"  {name}: {time.time() - t0:.0f}s")

    table = pd.DataFrame(results).set_index("method")
    cols = ["mover_n", "mover_top1", "mover_top5", "mover_top10", "mover_median_rank",
            "stayer_n", "stayer_top1", "stayer_top5", "stayer_top10", "stayer_median_rank", "club_probe"]
    print("\n" + table[cols].to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nrecall@10 against today's engine, same pairs (paired bootstrap, 95% interval):")
    for name, r in all_ranks.items():
        if name == "today's engine":
            continue
        parts = []
        for status in ("mover", "stayer"):
            d, lo, hi = retrieval.paired_bootstrap(base_ranks, r, status, 10)
            parts.append(f"{status}s {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print(f"  {name:22} " + "   ".join(parts))


if __name__ == "__main__":
    main()
