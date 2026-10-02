"""The transfer test as a retrieval benchmark, for any vector over spells.

A player's season profile is the mean of his spells' unit vectors in that
season, in his main role. For every player in two consecutive seasons, at
one club in each and the same role in both, his later profile is ranked
against every earlier profile in his role: rank 1 when his own comes first.
Movers changed club, stayers didn't. recall@k is the share ranked k or
better. scout/travel.py asks the same question of the live engine on whole
seasons; this version takes any vectors -- today's hand-built ones or a
learned embedding -- so the two are scored on the same pairs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KS = (1, 5, 10)


def unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(n == 0, 1, n)


def season_profiles(spells: pd.DataFrame, vectors: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """One row per (player, season): his main role (most spells, then most
    minutes), his club if he had one all season (else None), and the mean of
    his unit spell vectors in that role."""
    df = spells[["player_id", "season", "team", "role", "minutes"]].reset_index(drop=True)
    v = unit(vectors)
    rows, out = [], []
    for (pid, season), g in df.groupby(["player_id", "season"], sort=True):
        by_role = g.groupby("role").agg(n=("minutes", "size"), mins=("minutes", "sum"))
        role = by_role.sort_values(["n", "mins"], ascending=False).index[0]
        mine = g[g["role"] == role]
        clubs = g["team"].unique()
        rows.append({"player_id": pid, "season": season, "role": role,
                     "team": clubs[0] if len(clubs) == 1 else None, "spells": len(mine)})
        out.append(unit(v[mine.index].mean(axis=0)))
    return pd.DataFrame(rows), np.vstack(out)


def transfer_test(spells: pd.DataFrame, vectors: np.ndarray,
                  players: set | None = None) -> pd.DataFrame:
    """Every consecutive-season pair (one club each season, same role): his
    later profile's rank among all earlier profiles in his role. `players`
    limits who is asked (a held-out fold); everyone stays in the gallery."""
    prof, pv = season_profiles(spells, vectors)
    seasons = sorted(prof["season"].unique())
    key = {(p, s): i for i, (p, s) in enumerate(zip(prof["player_id"], prof["season"]))}
    rows = []
    for early, late in zip(seasons, seasons[1:]):
        gallery = prof[prof["season"] == early]
        for i, r in prof[prof["season"] == late].iterrows():
            j = key.get((r["player_id"], early))
            if j is None or (players is not None and r["player_id"] not in players):
                continue
            e = prof.loc[j]
            # pandas stores a missing club as NaN, not None: test with isna
            if e["role"] != r["role"] or pd.isna(e["team"]) or pd.isna(r["team"]):
                continue
            pool = gallery.index[gallery["role"] == r["role"]].to_numpy()
            sims = pv[pool] @ pv[i]
            own = sims[pool == j][0]
            rows.append({"player_id": r["player_id"], "early": early, "late": late,
                         "role": r["role"], "status": "mover" if e["team"] != r["team"] else "stayer",
                         "rank": 1 + int((sims[pool != j] > own).sum()), "pool": len(pool)})
    return pd.DataFrame(rows)


def summary(ranks: pd.DataFrame) -> dict[str, float]:
    """recall@k and median rank, for movers and stayers."""
    out = {}
    for status in ("mover", "stayer"):
        r = ranks.loc[ranks["status"] == status, "rank"]
        out[f"{status}_n"] = int(len(r))
        for k in KS:
            out[f"{status}_top{k}"] = float((r <= k).mean()) if len(r) else float("nan")
        out[f"{status}_median_rank"] = float(r.median()) if len(r) else float("nan")
    return out


def paired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, status: str, k: int,
                     n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """recall@k of b minus a on the same pairs: (difference, 2.5%, 97.5%),
    resampling pairs -- both methods ranked every pair, so it's a paired test."""
    on = ["player_id", "early", "late"]
    m = a[a["status"] == status].merge(b[b["status"] == status], on=on, suffixes=("_a", "_b"))
    hit_a = (m["rank_a"] <= k).to_numpy(float)
    hit_b = (m["rank_b"] <= k).to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(m), (n, len(m)))
    diffs = hit_b[idx].mean(axis=1) - hit_a[idx].mean(axis=1)
    return float(hit_b.mean() - hit_a.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
