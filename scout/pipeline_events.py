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
from scout.quality import DataQualityError, validate
from scout.set_pieces import history as set_piece_history
from scout.set_pieces import profile as set_piece_profile
from scout.similarity import ScoutIndex

log = logging.getLogger(__name__)

# The join matches every EPL 2025/26 minute; a gap beyond a stray match or two
# means Understat hasn't been ingested for new matches, or the join broke.
MIN_UNDERSTAT_COVERAGE = 0.95


def load_matches(seasons: list[str] | None = None) -> pd.DataFrame:
    """Read every player-match file we have, newest season last."""
    seasons = seasons or ["2526", "2627"]
    frames = []
    for season in seasons:
        path = DATA_PROCESSED / f"player_matches_{season}.parquet"
        if not path.exists():
            log.warning("no event data for %s", season)
            continue
        df = attach_understat(pd.read_parquet(path), season)
        frames.append(df)
        log.info("%s: %d player-match rows from %d matches",
                 season, len(df), df["game_id"].nunique())
    if not frames:
        raise SystemExit(
            f"No event data in {DATA_PROCESSED}. Run: python scripts/ingest_events.py"
        )
    return pd.concat(frames, ignore_index=True)


def attach_understat(df: pd.DataFrame, season: str) -> pd.DataFrame:
    """Join Understat's xG/xA onto the WhoScored rows, and check the coverage.

    `us_covered` is the WhoScored minutes of rows Understat matched: the
    Understat per-90s divide by it, so a missing match never reads as a
    goalless 90 minutes.
    """
    path = DATA_PROCESSED / f"understat_join_{season}.parquet"
    if not path.exists():
        raise DataQualityError(
            f"[quality] no Understat data for {season}. Run: "
            f"python scripts/ingest_understat.py --season {season}"
        )
    us = pd.read_parquet(path).drop(columns=["us_player_id", "us_minutes"])
    df = df.merge(us, on=["game_id", "player_id"], how="left")
    df["us_covered"] = df["minutes"].where(df["np_xg"].notna(), 0.0)

    covered = df["us_covered"].sum() / df["minutes"].sum()
    log.info("%s: Understat covers %.1f%% of minutes", season, 100 * covered)
    if covered < MIN_UNDERSTAT_COVERAGE:
        raise DataQualityError(
            f"[quality] Understat covers only {covered:.1%} of {season} minutes. "
            f"Rerun python scripts/ingest_understat.py --season {season} after the "
            "WhoScored ingest; if it stays low, the join is failing."
        )
    return df


def _rank_against_regulars(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Percentile of every row within its group's regulars (main-role rows).

    A hybrid's second-role row is placed on that group's scale without
    joining it. Letting part-timers into the scale moved everyone: the DM
    group gained ~60 CM-first players, and Rodri, no hybrid, changed 7 of 10
    neighbours. This way a regular's percentiles are exactly what they were.
    """
    primary = df["is_primary"]
    ranked = df[primary].groupby("position_group")[feature_cols].rank(pct=True)
    parts = [ranked]
    for group, rows in df[~primary].groupby("position_group"):
        ref = df.loc[primary & (df["position_group"] == group), feature_cols]
        out = pd.DataFrame(index=rows.index, columns=feature_cols, dtype=float)
        for c in feature_cols:
            r = np.sort(ref[c].dropna().to_numpy())
            x = rows[c].to_numpy(dtype=float)
            if len(r):
                lo, hi = np.searchsorted(r, x, "left"), np.searchsorted(r, x, "right")
                out[c] = np.where(np.isnan(x), np.nan, (lo + 0.5 * (hi - lo)) / len(r))
        parts.append(out)
    return pd.concat(parts).loc[df.index]


def style_frame(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Percentile within role, centre at zero, weight buckets equally.

    One row per role a player belongs to (features_events.role_memberships):
    a hybrid is ranked against each of his groups. `position_group` is the
    group a row is ranked in, `role` stays his main role, and `is_primary`
    marks the main-role row.
    """
    buckets = bucket_map()
    roles = df["roles"] if "roles" in df.columns else df["role"].map(lambda r: [r])
    weights = df["role_weights"] if "role_weights" in df.columns else roles.map(lambda r: [1.0])
    df = (df.assign(position_group=roles, role_weight=weights)
          .explode(["position_group", "role_weight"]).reset_index(drop=True))
    df["role_weight"] = df["role_weight"].astype(float)
    df["is_primary"] = df["position_group"] == df["role"]
    ranked = _rank_against_regulars(df, feature_cols)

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
                             "minutes", "matches_in_window", "position_group",
                             "is_primary", "role_weight") if c in df.columns]
    out = pd.concat(
        [df[meta_cols].reset_index(drop=True), weighted.reset_index(drop=True)], axis=1
    )
    # ScoutIndex groups on position_group and prints a `pos` column.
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
    matches: pd.DataFrame | None = None,
    sp_history: pd.DataFrame | None = None,
) -> ScoutIndex:
    """matches: already-loaded player-match rows, e.g. when the caller also
    needs them (the API reports the latest match); otherwise they're loaded,
    and so is sp_history.

    sp_history: the rows set-piece quality is rated on -- set_pieces.history(),
    every ingested season. None rates it on `matches` (a single-season index,
    synthetic tests)."""
    if matches is None:
        matches = load_matches(seasons)
        sp_history = set_piece_history() if sp_history is None else sp_history
    players = build(matches, last_n=last_n, min_minutes=min_minutes,
                    min_starts=min_starts)

    fc = [c for c in feature_columns() if c in players.columns]
    validate(players, fc, min_fill=0.5, label="event features", strict=strict)

    styled = style_frame(players, fc)
    # Carried alongside for display and filtering, never part of the vector.
    # join drops attrs, and ScoutIndex reads feature_cols from them.
    attrs = styled.attrs
    styled = styled.join(set_piece_profile(matches, strict=strict, history=sp_history),
                         on="player_id")
    # Output level, raw, for display. npxG is 2 of the vector's features, so a
    # player's closest style match can carry half his threat: Kane's nearest,
    # Gerard Moreno, has 0.39 npxG/90 to Kane's 0.77 (57th pct vs 97th).
    level = players.set_index("player_id")[["np_xg_p90", "xa_open_p90"]].round(2)
    styled = styled.join(level.rename(columns={"np_xg_p90": "npxg90",
                                               "xa_open_p90": "xa90"}), on="player_id")
    styled.attrs = attrs
    log.info("index: %d players across %d roles",
             len(styled), styled["role"].nunique())
    return ScoutIndex(styled)
