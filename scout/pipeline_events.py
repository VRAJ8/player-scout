"""Build a searchable index from event-derived player features.

    from scout.pipeline_events import build_index
    idx = build_index()
    idx.find("Michael Olise", n=10)

The chain: player-match rows -> rolling window -> quality gate ->
percentile within role -> centre at zero -> equal-weight trait buckets ->
cosine nearest neighbours.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from scout.config import DATA_PROCESSED
from scout.features_events import bucket_map, build, feature_columns
from scout.quality import validate
from scout.set_pieces import profile as set_piece_profile
from scout.similarity import ScoutIndex

log = logging.getLogger(__name__)


def load_matches(seasons: list[str] | None = None) -> pd.DataFrame:
    """Read every player-match file we have, newest season last."""
    seasons = seasons or ["2526", "2627"]
    frames = []
    for season in seasons:
        path = DATA_PROCESSED / f"player_matches_{season}.parquet"
        if not path.exists():
            log.warning("no event data for %s", season)
            continue
        df = pd.read_parquet(path)
        frames.append(df)
        log.info("%s: %d player-match rows from %d matches",
                 season, len(df), df["game_id"].nunique())
    if not frames:
        raise SystemExit(
            f"No event data in {DATA_PROCESSED}. Run: python scripts/ingest_events.py"
        )
    return pd.concat(frames, ignore_index=True)


def style_frame(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Percentile within role, centre at zero, weight buckets equally."""
    buckets = bucket_map()

    ranked = df.groupby("role")[feature_cols].rank(pct=True)

    # Nothing should be NaN by now: success ratios are shrunk toward the role
    # rate rather than left empty when a player never tried. Anything that
    # still is sits at the role median, and says so.
    missing = ranked.isna().sum()
    if missing.any():
        log.warning("filling NaN with the role median: %s",
                    missing[missing > 0].to_dict())
    ranked = ranked.fillna(0.5)

    centred = ranked - 0.5

    counts: dict[str, int] = {}
    for col in feature_cols:
        b = buckets.get(col, "other")
        counts[b] = counts.get(b, 0) + 1
    weights = pd.Series(
        {c: np.sqrt(1.0 / counts[buckets.get(c, "other")]) for c in feature_cols}
    )
    weighted = centred.mul(weights, axis=1)

    meta_cols = [c for c in ("player_id", "player", "team", "league", "role", "age",
                             "minutes", "matches_in_window") if c in df.columns]
    out = pd.concat(
        [df[meta_cols].reset_index(drop=True), weighted.reset_index(drop=True)], axis=1
    )
    # ScoutIndex groups on position_group and prints a `pos` column.
    out["position_group"] = out["role"]
    out["pos"] = out["role"]
    out.attrs["feature_cols"] = feature_cols
    out.attrs["percentiles"] = pd.concat(
        [df[meta_cols].reset_index(drop=True), ranked.reset_index(drop=True)], axis=1
    )
    return out


def build_index(
    seasons: list[str] | None = None,
    last_n: int = 15,
    min_minutes: int = 270,
    min_starts: int = 5,
    strict: bool = True,
) -> ScoutIndex:
    matches = load_matches(seasons)
    players = build(matches, last_n=last_n, min_minutes=min_minutes,
                    min_starts=min_starts)

    fc = [c for c in feature_columns() if c in players.columns]
    validate(players, fc, min_fill=0.5, label="event features", strict=strict)

    styled = style_frame(players, fc)
    # Carried alongside for display and filtering, never part of the vector.
    # join drops attrs, and ScoutIndex reads feature_cols from them.
    attrs = styled.attrs
    styled = styled.join(set_piece_profile(matches, strict=strict), on="player_id")
    styled.attrs = attrs
    log.info("index: %d players across %d roles",
             len(styled), styled["role"].nunique())
    return ScoutIndex(styled)
