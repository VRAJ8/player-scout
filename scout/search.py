"""What a scout asks of the index: filtered searches, profiles, comparisons.

Shared by the CLI (scripts/scout.py) and the API (api/main.py), so both
answer the same question the same way.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from scout.features_events import FEATURE_SPEC, bucket_map
from scout.similarity import FOCUS_FACTOR, ScoutIndex

# --set-pieces and --level filter a player's closest, never the whole role:
# filtering the role fills the list with players who share nothing else with
# him (similarity near zero).
POOL = 30

LABELS = {
    "passes_p90": "Passes", "pass_accuracy": "Pass accuracy",
    "avg_pass_length": "Pass length", "long_share": "Long-ball share",
    "prog_passes_p90": "Progressive passes", "passes_final_third_p90": "Passes into final third",
    "passes_into_box_p90": "Passes into box", "prog_share": "Progressive share",
    "key_passes_p90": "Key passes", "crosses_p90": "Crosses",
    "through_balls_p90": "Through balls", "big_chances_created_p90": "Big chances created",
    "xa_open_p90": "Open-play xA",
    "take_ons_p90": "Take-ons", "take_on_success": "Take-on success",
    "dispossessed_p90": "Dispossessed",
    "shots_p90": "Shots", "touches_in_box_p90": "Touches in box",
    "np_xg_p90": "npxG", "np_xg_per_shot": "xG per shot",
    "tackles_p90": "Tackles", "interceptions_p90": "Interceptions",
    "clearances_p90": "Clearances", "recoveries_p90": "Recoveries",
    "dribbled_past_p90": "Dribbled past",
    "aerials_p90": "Aerials", "aerial_success": "Aerial success",
    "passes_head_p90": "Headed passes",
    "avg_touch_x": "Average touch height", "touch_x_spread": "Touch range",
    "avg_def_action_x": "Defensive line height", "touch_share_att": "Final-third touch share",
    "touch_share_mid": "Middle-third touch share", "touch_share_def": "Own-third touch share",
    "fouls_p90": "Fouls", "fouled_p90": "Fouled",
}
BUCKET_LABELS = {
    "passing_volume": "Passing", "progression": "Progression", "creation": "Creation",
    "carrying": "Carrying", "shooting": "Shooting", "defending": "Defending",
    "aerial": "Aerial", "positioning": "Positioning", "discipline": "Discipline",
}


@dataclass
class Search:
    player: pd.Series                  # the searched player's index row
    results: pd.DataFrame
    filters: list[str] = field(default_factory=list)   # what was applied, in words
    empty_reason: str | None = None    # why nobody passed
    notes: list[str] = field(default_factory=list)     # caveats worth reading


def xgi(df: pd.DataFrame | pd.Series):
    """npxG + open-play xA per 90: a player's attacking output."""
    return df["npxg90"] + df["xa90"]


def focus_text(focus: str) -> str:
    return f"focused on {BUCKET_LABELS[focus].lower()}, which counts {FOCUS_FACTOR:g}x"


def search(index: ScoutIndex, player: str | int, n: int = 10, *,
           max_age: int | None = None, set_pieces: int | None = None,
           level: int | None = None, focus: str | None = None) -> Search:
    """The n players who play most like `player`, optionally filtered.

    focus: a trait group (a FEATURE_SPEC bucket) to count FOCUS_FACTOR times
    -- the scout's brief: "another Trent" for his passing. set_pieces: keep
    those whose set-piece chance rate is at or above this percentile among
    takers. level: keep those producing at least this % of his npxG + xA per
    90. Both filter his POOL closest, with their rank.
    """
    me = index.lookup(player)
    focused = [focus_text(focus)] if focus else []
    if set_pieces is None and level is None:
        results = index.find(player, n=n, max_age=max_age, focus=focus)
        reason = (None if not results.empty else
                  f"No one else in his role ({me['role']}) clears the minutes and starts floors.")
        return Search(me, results, filters=focused, empty_reason=reason)

    pool = index.find(player, n=POOL, max_age=max_age, focus=focus)
    pool.insert(0, "rank", range(1, len(pool) + 1))
    keep, filters, bar = pd.Series(True, index=pool.index), list(focused), None
    if set_pieces is not None:
        keep &= pool["sp_pct"] >= set_pieces
        filters.append(f"set-piece takers at or above the {set_pieces}th percentile")
    if level is not None:
        bar = level / 100 * xgi(me)
        keep &= xgi(pool) >= bar
        filters.append(f"at {level}%+ of his npxG+xA per 90 ({xgi(me):.2f} -> {bar:.2f}+)")
    results = pool[keep].head(n).reset_index(drop=True)

    out = Search(me, results, filters=filters)
    if results.empty:
        out.empty_reason = _empty_reason(pool, set_pieces, bar)
    if level is not None:
        peers = index.players.loc[index.players["role"] == me["role"], ["npxg90", "xa90"]]
        median = peers.sum(axis=1).median()
        if xgi(me) < median:
            out.notes.append(f"his npxG+xA per 90 is below the {me['role']} median "
                             f"({median:.2f}), so matching it is a low bar.")
    return out


def _empty_reason(pool: pd.DataFrame, sp_pct: int | None, bar: float | None) -> str:
    """Why nobody passed: what each filter let through, and the best on offer."""
    parts = []
    if sp_pct is not None:
        rated = pool["sp_pct"].notna()
        parts.append(
            f"{int((pool['sp_pct'] >= sp_pct).sum())} reach the set-piece bar; "
            + (f"{int(rated.sum())} have 30+ deliveries, the best at the "
               f"{pool['sp_pct'].max():.0f}th percentile" if rated.any()
               else "none has 30+ deliveries"))
    if bar is not None:
        parts.append(f"{int((xgi(pool) >= bar).sum())} reach the level bar; the best "
                     f"produces {xgi(pool).max():.2f}")
    return f"None of his {POOL} closest pass. " + ". ".join(parts) + "."


def percentiles(index: ScoutIndex, player: str | int) -> pd.DataFrame:
    """A player's within-role percentile on every feature, with its bucket."""
    row = index.lookup(player)
    pct = index.frame.attrs["percentiles"]
    mine = pct[pct["player_id"] == row["player_id"]]
    if "is_primary" in mine.columns:
        mine = mine[mine["is_primary"]]   # percentiles within his main role
    p = mine.iloc[0]
    buckets = bucket_map()
    return pd.DataFrame([
        {"feature": f, "label": LABELS.get(f, f), "bucket": buckets[f],
         "bucket_label": BUCKET_LABELS.get(buckets[f], buckets[f]), "pct": float(p[f])}
        for spec in FEATURE_SPEC.values() for f, _ in spec if f in index.feature_cols
    ])


def similarity(index: ScoutIndex, a: str | int, b: str | int) -> tuple[float | None, str | None]:
    """Cosine similarity of two players in a role they share, and that role.

    A's main role if B is ranked in it too, else B's main role if A is, else
    any role they share. (None, None) if they share no role: vectors ranked
    against different groups aren't comparable.
    """
    ra, rb = index.rows(a), index.rows(b)
    shared = [g for g in ra["position_group"] if g in set(rb["position_group"])]
    if not shared:
        return None, None
    order = [ra["position_group"].iloc[0], rb["position_group"].iloc[0]] + shared
    group = next(g for g in order if g in shared)
    va = ra.loc[ra["position_group"] == group, index.feature_cols].iloc[0].to_numpy(dtype=float)
    vb = rb.loc[rb["position_group"] == group, index.feature_cols].iloc[0].to_numpy(dtype=float)
    return float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb))), group


def compare(index: ScoutIndex, a: str | int, b: str | int) -> pd.DataFrame:
    """Two players side by side, feature by feature, in percentiles.

    Both are ranked within their own role, so a comparison across roles
    reads each as "against his peers". `gap` is the absolute difference.
    """
    pa, pb = percentiles(index, a), percentiles(index, b)
    out = pa.rename(columns={"pct": "pct_a"})
    out["pct_b"] = pb["pct"].to_numpy()
    out["gap"] = (out["pct_a"] - out["pct_b"]).abs()
    return out
