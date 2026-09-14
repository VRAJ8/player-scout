"""Load seasons -> blend -> style vectors -> searchable index.

One entry point so the CLI, the tests and (later) the API all build the
index the same way.
"""
from __future__ import annotations

import logging

import pandas as pd

from scout.blend import blend
from scout.config import (
    DATA_PROCESSED,
    MIN_WINDOW_MINUTES,
    SEASONS,
    SEASON_DECAY,
    SHRINK_90S,
)
from scout.features import add_league_strength, bucket_map, prepare, style_frame
from scout.similarity import ScoutIndex

log = logging.getLogger(__name__)


def load_seasons(seasons: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Read and prepare every season we have on disk, most recent first."""
    seasons = seasons or SEASONS
    frames: dict[str, pd.DataFrame] = {}

    for season in seasons:
        path = DATA_PROCESSED / f"players_{season}.parquet"
        if not path.exists():
            log.warning("no data for %s (%s) -- skipping", season, path.name)
            continue
        raw = pd.read_parquet(path)
        prepped = add_league_strength(prepare(raw))
        frames[season] = prepped
        log.info("%s: %s players", season, len(prepped))

    if not frames:
        raise SystemExit(
            f"No season data found in {DATA_PROCESSED}. Run: python scripts/ingest.py"
        )
    return frames


def build_index(
    seasons: list[str] | None = None,
    decay: float = SEASON_DECAY,
    shrink_90s: float = SHRINK_90S,
    min_minutes: int = MIN_WINDOW_MINUTES,
) -> ScoutIndex:
    frames = load_seasons(seasons)
    feature_cols = list(next(iter(frames.values())).attrs["feature_cols"])

    blended = blend(frames, feature_cols, decay=decay, shrink_90s=shrink_90s)
    before = len(blended)
    blended = blended[blended["minutes"] >= min_minutes].reset_index(drop=True)
    log.info("%s -> %s players after the %s-minute window filter",
             before, len(blended), min_minutes)

    styled = style_frame(blended, feature_cols=feature_cols, bucket_of=bucket_map())
    # Carry the sample-size columns through so the CLI can show them.
    for col in ("current_90s", "effective_90s", "total_90s", "seasons_used"):
        if col in blended.columns:
            styled[col] = blended[col].values
    return ScoutIndex(styled)
