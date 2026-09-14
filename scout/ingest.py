"""Pull player season stats from FBref and cache them to disk.

Two sources, because soccerdata 1.9 only serves a subset:
  * standard / shooting / misc  -> soccerdata's own reader
  * passing / passing_types / gca / defense / possession -> scout.fbref_extra

Everything is written to data/raw as parquet and re-used on the next run.
Delete a file to force a refresh of just that table.

Run from your own terminal:
    python scripts/ingest.py
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd
import soccerdata as sd

from scout.config import (
    DATA_PROCESSED,
    DATA_RAW,
    DEFAULT_SEASON,
    EXTRA_STAT_TYPES,
    LEAGUES,
    NATIVE_STAT_TYPES,
)
from scout.fbref_extra import fetch_extra_table

log = logging.getLogger(__name__)

# FBref labels the same concept differently across tables.
RENAME = {"squad": "team", "pos": "pos", "nation": "nation", "age": "age", "born": "born"}


def _cache_path(league: str, season: str, stat_type: str) -> Path:
    safe = league.replace(" ", "_").replace("/", "-")
    return DATA_RAW / f"player__{safe}__{season}__{stat_type}.parquet"


def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            "_".join(str(p) for p in col if p and not str(p).startswith("Unnamed")).strip("_")
            for col in df.columns
        ]
    return df.reset_index()


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase columns and give every table the same join keys."""
    df = df.copy()
    df.columns = [str(c).lower().strip().replace(" ", "_") for c in df.columns]
    df = df.rename(columns={k: v for k, v in RENAME.items() if k in df.columns})
    if "player" in df.columns:
        df["player"] = df["player"].astype(str).str.strip()
    if "team" in df.columns:
        df["team"] = df["team"].astype(str).str.strip()
    return df


def fetch_league(league: str, season: str = DEFAULT_SEASON, force: bool = False) -> dict:
    fbref = sd.FBref(leagues=league, seasons=season)
    tables: dict[str, pd.DataFrame] = {}

    for stat_type in NATIVE_STAT_TYPES + EXTRA_STAT_TYPES:
        path = _cache_path(league, season, stat_type)
        if path.exists() and not force:
            log.info("cached   %s / %s", league, stat_type)
            tables[stat_type] = pd.read_parquet(path)
            continue

        log.info("fetching %s / %s ...", league, stat_type)
        try:
            if stat_type in NATIVE_STAT_TYPES:
                df = _flatten(fbref.read_player_season_stats(stat_type=stat_type))
            else:
                df = fetch_extra_table(fbref, league, season, stat_type)
                if df is None:
                    continue
        except Exception as exc:
            log.warning("  FAILED %s / %s: %s", league, stat_type, exc)
            continue

        df = _normalise(df)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
        tables[stat_type] = df
        time.sleep(3)

    missing = set(NATIVE_STAT_TYPES + EXTRA_STAT_TYPES) - set(tables)
    if missing:
        log.warning("  !! %s missing tables: %s", league, sorted(missing))

    return tables


def _merge(tables: dict, league: str) -> pd.DataFrame:
    """One row per player, columns prefixed by source table."""
    keys = ["player", "team"]
    passthrough = {"pos", "age", "nation", "born", "90s", "season"}
    base = None

    for stat_type, df in tables.items():
        df = _normalise(df)
        if not all(k in df.columns for k in keys):
            log.warning("skipping %s -- missing join keys %s", stat_type, df.columns[:8].tolist())
            continue

        df = df.rename(
            columns={
                c: f"{stat_type}_{c}"
                for c in df.columns
                if c not in keys and c not in passthrough
            }
        )
        # FBref ships everything as strings. Coerce anything that is not an
        # identity column; non-numeric junk becomes NaN and gets filtered later.
        identity = set(keys) | {"pos", "nation", "season"}
        for c in df.columns:
            if c not in identity:
                df[c] = pd.to_numeric(df[c], errors="coerce")

        df = df.drop_duplicates(subset=keys)

        if base is None:
            base = df
        else:
            overlap = [c for c in df.columns if c in base.columns and c not in keys]
            base = base.merge(df.drop(columns=overlap), on=keys, how="outer")

    if base is None:
        return pd.DataFrame()

    base["league"] = league

    # Canonical minutes column -- FBref spells '90s' differently per table.
    nineties = next(
        (c for c in ("90s", "standard_playing_time_90s", "playing_time_90s") if c in base.columns),
        None,
    )
    if nineties and nineties != "90s":
        base["90s"] = base[nineties]
    return base


def build_player_table(season: str = DEFAULT_SEASON, force: bool = False) -> pd.DataFrame:
    frames = []
    for league in LEAGUES:
        log.info("=== %s ===", league)
        tables = fetch_league(league, season=season, force=force)
        if not tables:
            continue
        merged = _merge(tables, league)
        if not merged.empty:
            frames.append(merged)

    if not frames:
        raise RuntimeError("No data fetched -- check your network and league config.")

    players = pd.concat(frames, ignore_index=True)
    out = DATA_PROCESSED / f"players_{season}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    players.to_parquet(out, index=False)
    log.info("wrote %s rows x %s cols -> %s", *players.shape, out)
    return players
