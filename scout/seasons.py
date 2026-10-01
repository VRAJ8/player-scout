"""Season by season, for the player pages.

Each completed season (travel.SEASONS) gets an index of its own, built on the
whole season -- every league match a player played, with 900+ minutes and 10+
starts -- and ranked against that season's players. Per player and season:
his club and league (where he played most minutes), his minutes and
appearances, and when he clears the bar his role, his trait-group
percentiles, npxG and open-play xA per 90, the player he played most like
that season (in his main role), and where his previous season's self ranks
among everyone in his role (the transfer test's measure, scout/travel.py).

The live index -- his last 15 matches -- is the page's "now"; it is already
in the site bundle.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scout.features_events import bucket_map
from scout.pipeline_events import build_index, load_matches
from scout.travel import SEASONS, self_match, unit

# More than any league's season: the window is the whole season.
SEASON_WINDOW = 60
MIN_MINUTES, MIN_STARTS = 900, 10


def bucket_order(features: list[str]) -> list[str]:
    """Trait groups in the order their first feature appears (the site's order)."""
    buckets = bucket_map()
    return list(dict.fromkeys(buckets.get(f, "other") for f in features))


def appearances(matches: pd.DataFrame) -> pd.DataFrame:
    """Per player: club and league where he played most minutes, minutes, apps."""
    by_team = matches.groupby(["player_id", "team", "league"], as_index=False)["minutes"].sum()
    main = by_team.sort_values("minutes", ascending=False).drop_duplicates("player_id")
    out = matches.groupby("player_id").agg(minutes=("minutes", "sum"), apps=("game_id", "nunique"))
    return out.join(main.set_index("player_id")[["team", "league"]])


def closest(index) -> pd.DataFrame:
    """Each player's most similar other player that season, in his main role."""
    fc, frame = index.feature_cols, index.frame
    rows = []
    for _, group in frame.groupby("position_group"):
        X = unit(group[fc].to_numpy(dtype=float))
        sims = X @ X.T
        ids = group["player_id"].to_numpy()
        sims[ids[:, None] == ids[None, :]] = -np.inf          # not himself
        best = sims.argmax(axis=1)
        mains = group["is_primary"].to_numpy()
        for i in np.flatnonzero(mains):
            j = best[i]
            rows.append({"player_id": ids[i], "like": group.iloc[j]["player"],
                         "like_id": int(ids[j]), "like_sim": float(sims[i, j])})
    return pd.DataFrame(rows).set_index("player_id")


def season_profiles(season: str) -> tuple[pd.DataFrame, object]:
    """One row per player who played that season; profile fields where he qualifies."""
    matches = load_matches([season])
    idx = build_index(matches=matches, last_n=SEASON_WINDOW, min_minutes=MIN_MINUTES,
                      min_starts=MIN_STARTS)
    pct = idx.frame.attrs["percentiles"]
    pct = pct[pct["is_primary"]].set_index("player_id")
    fc = [f for f in idx.feature_cols if f in pct.columns]
    buckets = bucket_map()
    groups = pd.DataFrame({b: pct[[f for f in fc if buckets.get(f, "other") == b]].mean(axis=1)
                           for b in bucket_order(fc)})
    players = idx.players.set_index("player_id")
    out = appearances(matches).join(players[["role", "npxg90", "xa90"]])
    out = out.join((100 * groups).round().add_prefix("b:")).join(closest(idx))
    return out, idx


def previous_self(prev, cur, prof_prev: pd.DataFrame, prof_cur: pd.DataFrame) -> pd.DataFrame:
    """Where his previous season's self ranks among everyone in his role, by
    similarity to this season's -- for players in the same main role both times."""
    both = prof_cur["role"].notna() & prof_prev["role"].reindex(prof_cur.index).eq(prof_cur["role"])
    df = prof_cur.loc[both, ["role"]].assign(player=prof_cur.loc[both].index.astype(str))
    if df.empty:
        return pd.DataFrame(columns=["rank", "pool"])
    return self_match(df, prev, cur)[["rank", "pool"]]


def site_seasons(player_ids, seasons=SEASONS) -> dict:
    """seasons.json: per player, one compact row per season he played.

    Row: [season, team, league, minutes, apps, role, [trait-group percentiles],
    npxg90, xa90, [like, like_id, like_sim], [self_rank, pool]] -- role onwards
    null when he didn't clear the bar, the last two null when there's nothing.
    """
    keep = set(int(p) for p in player_ids)
    profiles, indexes = {}, {}
    for s in seasons:
        profiles[s], indexes[s] = season_profiles(s)
    order = [c[2:] for c in profiles[seasons[0]].columns if c.startswith("b:")]
    selves = {late: previous_self(indexes[early], indexes[late], profiles[early], profiles[late])
              for early, late in zip(seasons, seasons[1:])}

    def num(v, digits):
        return None if v is None or pd.isna(v) else round(float(v), digits)

    out: dict[str, list] = {}
    for s in seasons:
        prof = profiles[s]
        selfs = selves.get(s, pd.DataFrame(columns=["rank", "pool"]))
        for pid, r in prof[prof.index.isin(keep)].iterrows():
            rated = pd.notna(r["role"])
            row = [s, r["team"], r["league"], int(r["minutes"]), int(r["apps"])]
            if rated:
                like = ([r["like"], int(r["like_id"]), num(r["like_sim"], 3)]
                        if pd.notna(r.get("like")) else None)
                me = selfs.loc[pid] if pid in selfs.index else None
                row += [r["role"], [int(r[f"b:{b}"]) for b in order],
                        num(r["npxg90"], 2), num(r["xa90"], 2), like,
                        [int(me["rank"]), int(me["pool"])] if me is not None else None]
            else:
                row += [None, None, None, None, None, None]
            out.setdefault(str(int(pid)), []).append(row)
    return {"seasons": list(seasons), "buckets": order,
            "window": {"min_minutes": MIN_MINUTES, "min_starts": MIN_STARTS},
            "players": out}
