"""Fetch the FBref player tables that soccerdata no longer exposes.

soccerdata 1.9 dropped passing, defence, possession and shot-creation from
`read_player_season_stats` -- only standard, shooting, misc, keeper and
playing_time survive. Those five give you goals, cards and fouls, which is
nowhere near enough to describe how someone plays.

This module goes after the missing tables directly, reusing soccerdata's
own session so we inherit its Cloudflare handling, rate limiting and
on-disk cache rather than getting ourselves blocked.
"""
from __future__ import annotations

import io
import logging
import re

import pandas as pd
from lxml import html as lxml_html

log = logging.getLogger(__name__)

FBREF_API = "https://fbref.com"

# our name -> (url segment, html table id)
EXTRA_TABLES = {
    "passing":            ("passing", "stats_passing"),
    "passing_types":      ("passing_types", "stats_passing_types"),
    "goal_shot_creation": ("gca", "stats_gca"),
    "defense":            ("defense", "stats_defense"),
    "possession":         ("possession", "stats_possession"),
}


def _season_url(fbref, league: str, season: str) -> str:
    """FBref season landing page, e.g.
    /en/comps/9/2024-2025/2024-2025-Premier-League-Stats"""
    seasons = fbref.read_seasons()
    try:
        row = seasons.loc[(league, season)]
    except KeyError as exc:
        raise KeyError(f"season {season} not available for {league}") from exc
    url = row["url"] if isinstance(row, pd.Series) else row.iloc[0]["url"]
    return url if url.startswith("http") else FBREF_API + url


def _stat_url(season_url: str, segment: str) -> str:
    """Insert the stat segment before the final path element.

    .../comps/9/2024-2025/2024-2025-Premier-League-Stats
      -> .../comps/9/2024-2025/passing/2024-2025-Premier-League-Stats
    """
    parts = season_url.rstrip("/").split("/")
    return "/".join(parts[:-1] + [segment, parts[-1]])


def _extract_table(page: str, table_id: str) -> pd.DataFrame | None:
    """Pull one table out of an FBref page.

    FBref hides some tables inside HTML comments to slow scrapers down, so
    strip comment markers before parsing.
    """
    page = page.replace("<!--", "").replace("-->", "")
    tree = lxml_html.fromstring(page)

    nodes = tree.xpath(f"//table[@id='{table_id}']")
    if not nodes:
        # Fall back to any table whose id ends the same way.
        suffix = table_id.replace("stats_", "")
        nodes = tree.xpath(f"//table[contains(@id, '{suffix}')]")
    if not nodes:
        return None

    raw = lxml_html.tostring(nodes[0], encoding="unicode")
    df = pd.read_html(io.StringIO(raw), header=[0, 1])[0]

    # Flatten the two-row header.
    df.columns = [
        "_".join(
            str(p).strip() for p in col
            if p and not str(p).startswith("Unnamed") and "level_" not in str(p)
        ).strip("_")
        for col in df.columns
    ]

    # FBref repeats the header row every ~25 rows.
    if "Player" in df.columns:
        df = df[df["Player"].notna() & (df["Player"] != "Player")]
    if "Rk" in df.columns:
        df = df[df["Rk"] != "Rk"].drop(columns=["Rk"])

    # 'Matches' is a link column; 'Nation' arrives as 'eng ENG'.
    df = df.drop(columns=[c for c in ("Matches",) if c in df.columns])
    if "Nation" in df.columns:
        df["Nation"] = df["Nation"].astype(str).str.split().str[-1]
    if "Age" in df.columns:
        df["Age"] = df["Age"].astype(str).str.split("-").str[0]

    return df.reset_index(drop=True)


def fetch_extra_table(fbref, league: str, season: str, key: str) -> pd.DataFrame | None:
    """Fetch one missing stat table for one league/season."""
    segment, table_id = EXTRA_TABLES[key]
    url = _stat_url(_season_url(fbref, league, season), segment)

    cache_name = re.sub(r"[^A-Za-z0-9]+", "_", f"{league}_{season}_{key}") + ".html"
    filepath = fbref.data_dir / "extra" / cache_name
    filepath.parent.mkdir(parents=True, exist_ok=True)

    log.info("  GET %s", url)
    try:
        page = fbref.get(url, filepath).read().decode("utf-8", errors="ignore")
    except Exception as exc:
        log.warning("  fetch failed for %s / %s: %s", league, key, exc)
        return None

    df = _extract_table(page, table_id)
    if df is None:
        log.warning("  table %s not found on %s", table_id, url)
        return None

    log.info("  got %s rows x %s cols", *df.shape)
    return df
