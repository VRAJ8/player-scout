"""Combine several seasons into one current view of a player.

The problem this solves: in September the current season is four matches
old. A per-90 built on 350 minutes is noise -- one good afternoon moves a
player thirty percentile points. Ranking on that produces a tool that
returns whoever had a hot weekend.

The problem with the obvious alternative -- just use last season -- is that
it is stale. A 19-year-old who broke out in August is invisible.

So we do what recruitment departments do:

  1. Weighted average across seasons, recent seasons worth more, and each
     season's contribution scaled by minutes actually played in it. A player
     with 3000 minutes last season and 300 this season is mostly described
     by last season -- correctly.

  2. Shrinkage toward the position-group average, strength set by total
     sample. With few minutes a player is pulled toward average, because we
     genuinely do not know yet. As minutes accumulate the shrinkage fades
     and his own numbers take over.

The effect is that early in a season the model leans on history, and by
midwinter it is running almost entirely on live form -- without a
switchover date that anyone has to remember.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from scout.config import SEASON_DECAY, SHRINK_90S

log = logging.getLogger(__name__)

META_PREFER_RECENT = ["team", "league", "pos", "age", "age_now", "nation", "position_group",
                      "league_strength", "season"]


def _player_key(df: pd.DataFrame) -> pd.Series:
    """Identify a player across seasons. Teams change; birth year does not."""
    born = df["born"].astype("Int64").astype(str) if "born" in df.columns else "?"
    return df["player"].astype(str).str.strip() + "|" + born


def blend(
    season_frames: dict[str, pd.DataFrame],
    feature_cols: list[str],
    decay: float = SEASON_DECAY,
    shrink_90s: float = SHRINK_90S,
) -> pd.DataFrame:
    """Blend prepared per-season frames into one row per player.

    season_frames maps season code -> output of features.prepare() for that
    season. Keys are ordered most recent first.
    """
    seasons = list(season_frames.keys())
    parts = []

    for i, season in enumerate(seasons):
        df = season_frames[season].copy()
        if df.empty:
            continue
        df["_key"] = _player_key(df)
        df["_season_rank"] = i
        df["_weight"] = (decay ** i) * df["90s"].clip(lower=0)
        parts.append(df)

    if not parts:
        raise ValueError("no season data to blend")

    stacked = pd.concat(parts, ignore_index=True)
    present = [c for c in feature_cols if c in stacked.columns]

    # FBref columns arrive as pandas nullable dtypes (Int64/Float64) whose
    # pd.NA does not survive .to_numpy(dtype=float). Force real floats.
    stacked[present] = stacked[present].astype("float64")
    stacked["_weight"] = stacked["_weight"].astype("float64")

    # --- weighted mean of each feature ---
    weights = stacked["_weight"].to_numpy()
    values = stacked[present].to_numpy(dtype=float)
    valid = ~np.isnan(values)
    w = np.where(valid, weights[:, None], 0.0)

    grouped = stacked.groupby("_key", sort=False)
    codes, keys = pd.factorize(stacked["_key"])
    n_keys = len(keys)

    num = np.zeros((n_keys, len(present)))
    den = np.zeros((n_keys, len(present)))
    np.add.at(num, codes, np.nan_to_num(values) * w)
    np.add.at(den, codes, w)

    blended = pd.DataFrame(
        np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0),
        columns=present,
    )
    blended.insert(0, "_key", keys)

    # --- sample size and provenance ---
    agg = grouped.agg(
        effective_90s=("_weight", "sum"),
        total_90s=("90s", "sum"),
        seasons_used=("season", "nunique"),
    ).reset_index()
    blended = blended.merge(agg, on="_key", how="left")

    # --- metadata from the most recent season the player appears in ---
    recent = (
        stacked.sort_values("_season_rank")
        .groupby("_key", as_index=False)
        .first()
    )
    meta_cols = ["_key", "player", "born"] + [c for c in META_PREFER_RECENT if c in recent.columns]
    blended = blended.merge(recent[meta_cols].drop_duplicates("_key"), on="_key", how="left")

    # Minutes in the newest season only -- useful as a "is he playing now?" signal.
    newest = stacked[stacked["_season_rank"] == 0][["_key", "90s"]].rename(
        columns={"90s": "current_90s"}
    )
    blended = blended.merge(newest.drop_duplicates("_key"), on="_key", how="left")
    blended["current_90s"] = blended["current_90s"].fillna(0.0)

    # --- shrinkage toward position-group average ---
    for col in present:
        prior = blended.groupby("position_group")[col].transform("mean")
        n = blended["effective_90s"].fillna(0.0)
        blended[col] = (n * blended[col].fillna(prior) + shrink_90s * prior) / (n + shrink_90s)

    blended["minutes"] = blended["total_90s"] * 90
    blended.attrs["feature_cols"] = present
    log.info(
        "blended %s players across %s seasons (median effective 90s: %.1f)",
        len(blended), len(seasons), blended["effective_90s"].median(),
    )
    return blended.drop(columns=["_key"])
