#!/usr/bin/env python3
"""Does style travel? Players who changed club between seasons, against
players who stayed.

    python scripts/style_travel.py                                  # the engine's 15-match window
    python scripts/style_travel.py --last-n 38 --min-minutes 900 --min-starts 10   # whole seasons

Builds the index on one season alone and on the next alone -- each from a
player's last N matches of that season, ranked against that season's
players -- and asks of everyone in both, in the same main role: does his
later vector find his own earlier one among every player in his role?

Stayers (one club in both windows) show how far a vector moves anyway:
15-match noise, form, age, a new coach. Movers (one club in each window, a
different one) add the change of team. If movers find themselves nearly as
often as stayers, the engine measures the player; if far less, his team.

Then, per feature, how well a player's earlier percentile predicts his
later one, for stayers and for movers: a trait that holds for stayers and
not for movers belongs to the team. And for movers, whether the way a
player changed points toward his new club (its players in his role the
season before) and away from his old one.
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from scout.features_events import bucket_map, window_matches
from scout.pipeline_events import build_index, load_matches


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
            best = pool.iloc[np.flatnonzero(ids != pid)[others.argmax()]]["player"]
            out.append({"player_id": pid, "rank": 1 + int((others > own).sum()),
                        "pool": len(pool), "self_sim": own,
                        "closest_other": best, "closest_other_sim": others.max()})
    return df.join(pd.DataFrame(out).set_index("player_id"))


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-season", default="2425")
    ap.add_argument("--to-season", default="2526")
    ap.add_argument("--last-n", type=int, default=15)
    ap.add_argument("--min-minutes", type=int, default=270)
    ap.add_argument("--min-starts", type=int, default=5)
    ap.add_argument("--show", type=int, default=20, help="movers to list by name")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    a, club_a, pct_a, _ = season_side(args.from_season, args.last_n, args.min_minutes, args.min_starts)
    b, club_b, pct_b, minutes = season_side(args.to_season, args.last_n, args.min_minutes, args.min_starts)
    df = pairs(a, b, club_a, club_b)
    counts = df.groupby("status").size().to_dict()
    changed = (df["role"] != df["role_b"]).groupby(df["status"]).mean()
    print(f"{args.from_season} -> {args.to_season}, last {args.last_n} matches of each season "
          f"({args.min_minutes}+ min, {args.min_starts}+ starts): {len(df)} players in both")
    print(f"  stayed {counts.get('stayer', 0)}, changed club {counts.get('mover', 0)}, "
          f"changed club inside a window {counts.get('mixed', 0)} (left out)")
    print(f"  main role changed: stayers {changed.get('stayer', 0):.0%}, "
          f"movers {changed.get('mover', 0):.0%} -- compared only where it didn't")

    same = df[(df["role"] == df["role_b"]) & (df["status"] != "mixed")]
    res = self_match(same, a, b)
    summarise(res, "Does his later vector find his own earlier one, among everyone in his role?")
    print("  (by chance: finds self under 1% -- pools of 60-430 -- median rank half the pool)")

    print("\nBy role (finds self / median rank):")
    for role, g in res.groupby("role"):
        parts = []
        for name, s in (("stayers", g[g["status"] == "stayer"]), ("movers", g[g["status"] == "mover"])):
            parts.append(f"{name} {len(s):3d}: {(s['rank'] == 1).mean():4.0%} / {s['rank'].median():4.0f}"
                         if len(s) else f"{name}   0")
        print(f"  {role:3} pool {int(g['pool'].iloc[0]):3d}   " + "   ".join(parts))

    feats = [f for f in a.feature_cols if f in pct_a.columns]
    per = feature_persistence(same, pct_a, pct_b, feats)
    print("\nWhich traits travel: rank correlation of a player's percentile across the "
          "two seasons")
    print(f"  {'feature':28}{'trait':14}{'stayers':>9}{'movers':>8}{'drop':>7}")
    for f, r in per.sort_values("drop", ascending=False).iterrows():
        print(f"  {f:28}{r['trait']:14}{r['stayer']:9.2f}{r['mover']:8.2f}{r['drop']:7.2f}")
    by_trait = per.groupby("trait")[["stayer", "mover", "drop"]].mean().sort_values("drop")
    print("\n  by trait (mean):")
    for t, r in by_trait.iterrows():
        print(f"  {t:42}{r['stayer']:9.2f}{r['mover']:8.2f}{r['drop']:7.2f}")

    pull = team_pull(same, a, b)
    if len(pull):
        rng = np.random.default_rng(0)
        print(f"\nTeam pull, movers with players in his role at both clubs ({len(pull)}): "
              f"cos(his change, new club - old club) mean {pull['pull'].mean():.2f}, "
              f"median {pull['pull'].median():.2f}, positive for {(pull['pull'] > 0).mean():.0%}")
        # Null: the same movers, each with another mover's pair of clubs.
        mv = same[same["status"] == "mover"].loc[pull.index]
        null = []
        for _ in range(200):
            shuffled = mv.copy()
            perm = rng.permutation(len(mv))
            shuffled[["club_a", "club_b"]] = mv[["club_a", "club_b"]].to_numpy()[perm]
            shuffled = shuffled[shuffled["role"].to_numpy() == mv["role"].to_numpy()[perm]]
            p = team_pull(shuffled, a, b)
            if len(p):
                null.append(p["pull"].mean())
        print(f"  with clubs shuffled between movers of the same role: mean "
              f"{np.mean(null):.2f} (95% of shuffles {np.percentile(null, 2.5):.2f} "
              f"to {np.percentile(null, 97.5):.2f})")

    if not args.show:
        return
    movers = res[res["status"] == "mover"].copy()
    movers["minutes"] = minutes.reindex(movers.index)
    show = movers.sort_values("minutes", ascending=False).head(args.show)
    print(f"\nThe {args.show} movers with the most {args.to_season} minutes, best kept first:")
    for _, r in show.sort_values("rank").iterrows():
        note = "himself" if r["rank"] == 1 else f"{r['closest_other']} ({r['closest_other_sim']:.2f})"
        print(f"  {r['player'][:24]:24} {r['role']:3} {r['club_a'][:14]:>14} -> {r['club_b'][:14]:14}"
              f" rank {r['rank']:3d}/{r['pool']:<4d} self {r['self_sim']:.2f}   closest: {note}")


if __name__ == "__main__":
    main()
