"""Understat as a data source.

Understat is small but honest: one request per league-season returns every
player with xG, non-penalty xG, xA, shots, key passes, and the two metrics
that make it worth having -- xGChain and xGBuildup, which measure a
player's involvement in possession sequences that end in a shot. Those are
genuinely style-bearing in a way that goals and cards are not.

What it does not have: passing volume, carries, tackles, touches by zone.
So this restores the attacking half of the picture. The defensive and
possession half needs event data -- see scout/source_whoscored.py.
"""
from __future__ import annotations

import logging

import pandas as pd
import soccerdata as sd

from scout.config import DATA_PROCESSED, DATA_RAW

log = logging.getLogger(__name__)

# Understat's league keys differ from FBref's.
UNDERSTAT_LEAGUES = {
    "ENG-Premier League": "Premier League",
    "ESP-La Liga": "La Liga",
    "ITA-Serie A": "Serie A",
    "GER-Bundesliga": "Bundesliga",
    "FRA-Ligue 1": "Ligue 1",
    "RUS-Premier League": "RFPL",
}

# Counting stats to be converted to per-90 downstream.
COUNT_STATS = [
    "goals", "np_goals", "xg", "np_xg", "assists", "xa", "shots",
    "key_passes", "yellow_cards", "red_cards", "xg_chain", "xg_buildup",
]


def fetch(season: str, leagues: list[str] | None = None, force: bool = False) -> pd.DataFrame:
    """Pull one season of Understat player stats for the given leagues."""
    leagues = leagues or list(UNDERSTAT_LEAGUES.values())
    path = DATA_RAW / f"understat__{season}.parquet"
    if path.exists() and not force:
        log.info("cached understat %s", season)
        return pd.read_parquet(path)

    log.info("fetching understat %s for %s", season, leagues)
    us = sd.Understat(leagues=leagues, seasons=season)
    df = us.read_player_season_stats().reset_index()
    df.columns = [str(c).lower().strip().replace(" ", "_") for c in df.columns]

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    log.info("  %s rows x %s cols", *df.shape)
    return df


def prepare_raw(season: str, force: bool = False) -> pd.DataFrame:
    """Fetch and normalise into the shape the rest of the pipeline expects."""
    df = fetch(season, force=force)

    rename = {"team_title": "team", "team": "team", "minutes": "minutes"}
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    if "minutes" not in df.columns:
        raise KeyError(f"no minutes column in understat data; got {list(df.columns)}")
    df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce")
    df["90s"] = df["minutes"] / 90.0
    df["season"] = season

    # Understat positions: 'F M S D GK' style codes -> our coarse groups.
    if "position" in df.columns:
        df["pos"] = df["position"].map(_position_to_fbref).fillna("MF")

    out = DATA_PROCESSED / f"understat_players_{season}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    log.info("wrote %s -> %s", df.shape, out.name)
    return df


def _position_to_fbref(pos: str) -> str:
    """Understat uses D/M/F/S/GK with 'AM','DM' style variants."""
    if not isinstance(pos, str):
        return "MF"
    p = pos.upper()
    if "GK" in p:
        return "GK"
    if p.startswith("D"):
        return "DF"
    if p.startswith("F") or p.startswith("S"):
        return "FW"
    return "MF"


# Per-90 counting stats plus the ratios that describe *how* a player attacks.
FEATURE_SPEC = {
    "volume": [
        ("shots", "count"),
        ("key_passes", "count"),
        ("xg_chain", "count"),
        ("xg_buildup", "count"),
    ],
    "finishing": [
        ("np_xg", "count"),
        ("np_goals", "count"),
        ("xg_per_shot", "rate"),
        ("goals_minus_xg", "rate"),
    ],
    "creation": [
        ("xa", "count"),
        ("assists", "count"),
        ("xa_per_key_pass", "rate"),
    ],
    "involvement": [
        ("buildup_share", "rate"),
        ("chain_minus_buildup", "count"),
        ("shot_share_of_chain", "rate"),
    ],
    "discipline": [
        ("yellow_cards", "count"),
    ],
}


def derive(df: pd.DataFrame) -> pd.DataFrame:
    """Ratios that separate a finisher from a creator from a link player.

    xGChain counts every possession ending in a shot that the player was
    involved in; xGBuildup excludes the shot and the assist. A high
    buildup share is a player who moves the ball into dangerous areas
    without finishing the move -- a deep playmaker. A low one is a player
    who only appears at the end of moves -- a poacher.
    """
    df = df.copy()
    safe = lambda a, b: (a / b.replace(0, pd.NA)).astype(float)

    if {"np_xg", "shots"} <= set(df.columns):
        df["xg_per_shot"] = safe(df["np_xg"], df["shots"])
    if {"np_goals", "np_xg"} <= set(df.columns):
        df["goals_minus_xg"] = (df["np_goals"] - df["np_xg"]) / df["90s"].replace(0, pd.NA)
    if {"xa", "key_passes"} <= set(df.columns):
        df["xa_per_key_pass"] = safe(df["xa"], df["key_passes"])
    if {"xg_buildup", "xg_chain"} <= set(df.columns):
        df["buildup_share"] = safe(df["xg_buildup"], df["xg_chain"])
        df["chain_minus_buildup"] = df["xg_chain"] - df["xg_buildup"]
    if {"np_xg", "xg_chain"} <= set(df.columns):
        df["shot_share_of_chain"] = safe(df["np_xg"], df["xg_chain"])
    return df
