"""Does style travel? A player's vector one season against the next, for
players who changed club and players who stayed.

Builds the index on each season alone -- each player's last N matches of
that season, ranked against that season's players -- and asks of everyone
in two consecutive seasons, in the same main role: does his later vector
find his own earlier one among every player in his role? Stayers (one club
in both windows) show how far a vector moves anyway; movers (one club in
each window, a different one) add the change of team.

scripts/style_travel.py prints the full report; scripts/export_site.py
writes site_summary() for the landing page. Findings are in NOTES.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scout.config import DATA_PROCESSED
from scout.features_events import bucket_map, window_matches
from scout.pipeline_events import build_index, load_matches

# Completed seasons. The current one is too short for a 15-match window.
SEASONS = ("2324", "2425", "2526")


def season_side(season: str, last_n: int, min_minutes: int, min_starts: int):
    matches = load_matches([season])
    idx = build_index(matches=matches, last_n=last_n, min_minutes=min_minutes,
                      min_starts=min_starts)
    teams = window_matches(matches, last_n).groupby("player_id")["team"]
    club = teams.agg(lambda t: t.iloc[0] if t.nunique() == 1 else None)
    pct = idx.frame.attrs["percentiles"]
    pct = pct[pct["is_primary"]].set_index("player_id")
    season_minutes = matches.groupby("player_id")["minutes"].sum()
    return idx, club, pct, season_minutes


def pairs(a, b, club_a, club_b) -> pd.DataFrame:
    pa, pb = a.players.set_index("player_id"), b.players.set_index("player_id")
    ids = pa.index.intersection(pb.index)
    df = pd.DataFrame({
        "player": pb.loc[ids, "player"], "role": pa.loc[ids, "role"],
        "role_b": pb.loc[ids, "role"], "club_a": club_a.reindex(ids),
        "club_b": club_b.reindex(ids), "league_a": pa.loc[ids, "league"],
        "league_b": pb.loc[ids, "league"], "age": pb.loc[ids, "age"],
    })
    df["status"] = "mixed"            # changed club inside a window
    one_club = df["club_a"].notna() & df["club_b"].notna()
    df.loc[one_club & (df["club_a"] == df["club_b"]), "status"] = "stayer"
    df.loc[one_club & (df["club_a"] != df["club_b"]), "status"] = "mover"
    return df


def unit(X: np.ndarray) -> np.ndarray:
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


def self_match(df: pd.DataFrame, a, b) -> pd.DataFrame:
    """Each player's rank, among every earlier row in his role, by cosine
    similarity to his later vector -- 1 when his own earlier row is closest."""
    fc = a.feature_cols
    later = b.players.set_index("player_id")
    out = []
    for role, grp in df.groupby("role"):
        pool = a.frame[a.frame["position_group"] == role]
        P = unit(pool[fc].to_numpy(dtype=float))
        ids = pool["player_id"].to_numpy()
        for pid, row in grp.iterrows():
            sims = P @ unit(later.loc[pid, fc].to_numpy(dtype=float))
            own = sims[ids == pid].max()
            others = sims[ids != pid]
            best = pool.iloc[np.flatnonzero(ids != pid)[others.argmax()]]
            out.append({"player_id": pid, "rank": 1 + int((others > own).sum()),
                        "pool": len(pool), "self_sim": own,
                        "closest_other": best["player"], "closest_other_team": best["team"],
                        "closest_other_sim": others.max()})
    return df.join(pd.DataFrame(out).set_index("player_id"))


def feature_persistence(df: pd.DataFrame, pct_a, pct_b, features) -> pd.DataFrame:
    """Rank correlation of each feature's earlier and later percentile."""
    buckets = bucket_map()
    rows = []
    for f in features:
        r = {}
        for status in ("stayer", "mover"):
            ids = df.index[df["status"] == status]
            r[status] = pct_a.loc[ids, f].corr(pct_b.loc[ids, f], method="spearman")
        rows.append({"feature": f, "trait": buckets.get(f, "other"), **r})
    out = pd.DataFrame(rows).set_index("feature")
    out["drop"] = out["stayer"] - out["mover"]
    return out


def team_pull(df: pd.DataFrame, a, b) -> pd.DataFrame:
    """For movers: does the way his vector changed point from his old club's
    players in his role toward his new club's (both measured the earlier
    season, himself left out)? Cosine of (later - earlier) with
    (new club - old club); ~0 if the team doesn't matter."""
    fc = a.feature_cols
    early = a.players.set_index("player_id")
    later = b.players.set_index("player_id")
    rows = []
    for pid, r in df[df["status"] == "mover"].iterrows():
        mates = early[(early["role"] == r["role"]) & (early.index != pid)]
        old, new = mates[mates["team"] == r["club_a"]], mates[mates["team"] == r["club_b"]]
        if old.empty or new.empty:
            continue
        d_player = later.loc[pid, fc].to_numpy(float) - early.loc[pid, fc].to_numpy(float)
        d_team = new[fc].mean().to_numpy(float) - old[fc].mean().to_numpy(float)
        rows.append({"player_id": pid, "pull": float(unit(d_player) @ unit(d_team))})
    return pd.DataFrame(rows).set_index("player_id")


def transition(early: str, late: str, sides: dict) -> dict:
    """Everything the report needs for one change of season."""
    a, club_a, pct_a, _ = sides[early]
    b, club_b, pct_b, minutes = sides[late]
    df = pairs(a, b, club_a, club_b)
    same = df[(df["role"] == df["role_b"]) & (df["status"] != "mixed")]
    res = self_match(same, a, b)
    res["minutes"] = minutes.reindex(res.index)
    feats = [f for f in a.feature_cols if f in pct_a.columns]
    persist = pd.concat({
        "early": pct_a.loc[same.index, feats], "late": pct_b.loc[same.index, feats],
    }, axis=1).assign(status=same["status"])
    return {"label": f"{early} -> {late}", "a": a, "b": b, "pairs": df, "same": same,
            "res": res.assign(transition=f"{early} -> {late}"), "persist": persist,
            "features": feats, "pull": team_pull(same, a, b)}


def shuffled_pull(t: dict, rng) -> pd.Series:
    """Team pull with each mover given another same-role mover's two clubs."""
    mv = t["same"][t["same"]["status"] == "mover"].loc[t["pull"].index]
    perm = rng.permutation(len(mv))
    shuffled = mv.copy()
    shuffled[["club_a", "club_b"]] = mv[["club_a", "club_b"]].to_numpy()[perm]
    shuffled = shuffled[shuffled["role"].to_numpy() == mv["role"].to_numpy()[perm]]
    p = team_pull(shuffled, t["a"], t["b"])
    return p["pull"] if len(p) else pd.Series(dtype=float)


def run(seasons=SEASONS, last_n: int = 15, min_minutes: int = 270,
        min_starts: int = 5) -> list[dict]:
    """Every change of season among `seasons` that has data, oldest first."""
    have = [s for s in seasons if (DATA_PROCESSED / f"player_matches_{s}.parquet").exists()]
    sides = {s: season_side(s, last_n, min_minutes, min_starts) for s in have}
    return [transition(e, l, sides) for e, l in zip(have, have[1:])]


def found_within(ranks: pd.Series, k_max: int) -> list[float]:
    """Share of players whose earlier self is among their k closest, k = 1..k_max."""
    r = ranks.to_numpy()
    return [float((r <= k).mean()) for k in range(1, k_max + 1)]


def chance_within(pools: pd.Series, k_max: int) -> list[float]:
    """The same share if the ranking were random: k in a pool of n."""
    n = pools.to_numpy(dtype=float)
    return [float(np.minimum(k / n, 1).mean()) for k in range(1, k_max + 1)]


def site_summary(ts: list[dict], k_max: int = 50, examples_from: int = 40) -> dict:
    """What the landing page shows: derived shares and a few named transfers."""
    res = pd.concat([t["res"] for t in ts])
    st, mv = res[res["status"] == "stayer"], res[res["status"] == "mover"]
    same = mv["league_a"] == mv["league_b"]
    persist = pd.concat([t["persist"] for t in ts], ignore_index=True)
    per = feature_persistence(persist, persist["early"], persist["late"], ts[0]["features"])
    traits = per.groupby("trait")[["stayer", "mover"]].mean()
    traits = traits.assign(gap=traits["stayer"] - traits["mover"]).sort_values("gap", ascending=False)

    busiest = mv.sort_values("minutes", ascending=False).head(examples_from)
    picks = [
        ("still", busiest[busiest["rank"] == 1].sort_values("self_sim", ascending=False)),
        ("pulled", mv[mv["closest_other_team"] == mv["club_b"]].sort_values("minutes", ascending=False)),
        ("changed", busiest.sort_values("rank", ascending=False)),
    ]
    examples = []
    for kind, rows in picks:
        if rows.empty:
            continue
        pid, r = rows.index[0], rows.iloc[0]
        examples.append({
            "kind": kind, "player_id": int(pid), "player": r["player"], "role": r["role"],
            "from": r["club_a"], "to": r["club_b"], "seasons": r["transition"],
            "rank": int(r["rank"]), "pool": int(r["pool"]),
            "closest": r["closest_other"], "closest_team": r["closest_other_team"],
        })

    def r3(x):
        return round(float(x), 3)
    return {
        "transitions": [t["label"] for t in ts],
        "n": {"stayer": len(st), "mover": len(mv)},
        "pool": int(res["pool"].median()),
        "median_rank": {"stayer": r3(st["rank"].median()), "mover": r3(mv["rank"].median())},
        "league": {"same": {"n": int(same.sum()), "median_rank": r3(mv.loc[same, "rank"].median())},
                   "other": {"n": int((~same).sum()), "median_rank": r3(mv.loc[~same, "rank"].median())}},
        "curve": {"stayer": [r3(x) for x in found_within(st["rank"], k_max)],
                  "mover": [r3(x) for x in found_within(mv["rank"], k_max)],
                  "chance": [r3(x) for x in chance_within(res["pool"], k_max)]},
        "traits": [{"bucket": b, "stayer": r3(r["stayer"]), "mover": r3(r["mover"])}
                   for b, r in traits.iterrows()],
        "examples": examples,
    }
