"""Spells of matches: the training data for learned player embeddings
(scout/embedding.py), and today's hand-built vector on the very same spells,
so the two are compared on equal footing.

A spell is WINDOW consecutive matches of one player at one club in one season,
aggregated the way the engine aggregates its 15-match window -- counts summed,
divided by minutes once, ratios derived (features_events.derive). Its role is
the role group he started most in it. Each spell's 36 features are then
ranked within its season and role and centred at zero: the engine's own
input, before its trait weights. A player has a spell every ~10 matches, so
over four seasons the model sees him many times -- at one club, and for the
players who moved, at two.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from scout.features_events import (COUNT_COLS, MEAN_COLS, ROLE_GROUPS, UNDERSTAT_COLS,
                                   bucket_map, derive, feature_columns)

WINDOW = 10            # matches per spell: ~40% of a season, enough to show a style
MIN_LEFTOVER = 6       # a club-season's last few matches still make a spell from this many
MIN_MINUTES, MIN_STARTS = 450, 4   # the engine asks 270 and 5 of 15 matches; per-90s need minutes
KEYS = ["player_id", "season", "team", "spell"]


def _main_role(positions: pd.Series) -> str | None:
    """The role group he started most in the spell (ties: the first started)."""
    starts = [ROLE_GROUPS.get(p) for p in positions if isinstance(p, str) and p != "Sub"]
    starts = [r for r in starts if r]
    return Counter(starts).most_common(1)[0][0] if starts else None


def spells(matches: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """One row per spell: who, when, where, and its 36 features as centred
    within-season, within-role percentiles."""
    df = matches.sort_values(["player_id", "season", "team", "date", "game_id"]).copy()
    df["spell"] = df.groupby(["player_id", "season", "team"]).cumcount() // window
    df = df[df.groupby(KEYS)["game_id"].transform("size") >= min(MIN_LEFTOVER, window)]
    df["started"] = df["position"].notna() & (df["position"] != "Sub")

    counts = [c for c in COUNT_COLS + UNDERSTAT_COLS if c in df.columns]
    agg = {c: "sum" for c in counts + ["minutes", "started"]}
    agg.update({c: "mean" for c in MEAN_COLS if c in df.columns})
    agg.update({"game_id": "size", "date": ["min", "max"]})
    g = df.groupby(KEYS)
    out = g.agg(agg)
    out.columns = ["matches" if c == ("game_id", "size") else
                   f"{c[0]}_{c[1]}" if c[0] == "date" else c[0] for c in out.columns]
    out = out.rename(columns={"started": "starts", "date_min": "first", "date_max": "last"})
    out["role"] = g["position"].agg(_main_role)
    out["player"] = g["player"].last()
    out["league"] = g["league"].last()
    out = out.reset_index()

    out = out[(out["minutes"] >= MIN_MINUTES) & (out["starts"] >= MIN_STARTS)
              & out["role"].notna() & (out["role"] != "GK")]
    feats = derive(out.reset_index(drop=True))
    fc = feature_columns()
    pct = feats.groupby(["season", "role"])[fc].rank(pct=True) - 0.5
    meta = feats[KEYS + ["player", "league", "role", "matches", "minutes", "starts", "first", "last"]]
    result = pd.concat([meta, pct.fillna(0.0)], axis=1)
    result.attrs["features"] = fc
    result.attrs["unfilled"] = int(pct.isna().sum().sum())
    return result


def features(spell_frame: pd.DataFrame) -> np.ndarray:
    """The model's input: each spell's centred percentiles, (n, 36)."""
    return spell_frame[spell_frame.attrs["features"]].to_numpy(dtype=np.float32)


def trait_weights(features_: list[str]) -> np.ndarray:
    """Today's engine's per-feature weights: each of the nine trait groups
    counts the same, as in pipeline_events.style_frame."""
    buckets = bucket_map()
    sizes = Counter(buckets[c] for c in features_)
    return np.array([np.sqrt(1.0 / sizes[buckets[c]]) for c in features_], dtype=np.float32)


def baseline_vectors(spell_frame: pd.DataFrame) -> np.ndarray:
    """Today's engine on the same spells: centred percentiles times the trait weights."""
    return features(spell_frame) * trait_weights(spell_frame.attrs["features"])


def team_context(spell_frame: pd.DataFrame) -> np.ndarray:
    """Each spell's team style: the mean centred percentiles of his teammates'
    spells at the same club in the same season, himself left out (zeros for a
    player with no teammate in the data). Percentiles are within role, so the
    mean says how a team plays relative to each role's norm -- a possession
    side's players all pass more than their role does."""
    x = features(spell_frame)
    out = np.zeros_like(x)
    groups = spell_frame.groupby(["team", "season"]).indices
    ids = spell_frame["player_id"].to_numpy()
    for idx in groups.values():
        block, who = x[idx], ids[idx]
        total, count = block.sum(axis=0), len(idx)
        for player in np.unique(who):
            mine = who == player
            others = count - mine.sum()
            if others:
                out[idx[mine]] = (total - block[mine].sum(axis=0)) / others
    return out
