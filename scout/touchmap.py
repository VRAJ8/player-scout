"""Where a player touches the ball: counts on a coarse pitch grid.

For the site's heatmaps. Summed over each player's style window -- the same
last-N matches his features come from (features_events.window_matches) -- so
the map shows the player the similarity search saw. What leaves this module
is a per-player grid of counts, never an event.

Opta coordinates run 0-100 on both axes, x toward the opponent's goal and y
from the right touchline (0) to the left (100), as the team attacks: left-
backs average y 81, right-backs 22. A grid is GRID_Y rows by GRID_X columns,
row 0 at y 0.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from scout.config import LEAGUES
from scout.features_events import window_matches
from scout.quality import DataQualityError

GRID_X, GRID_Y = 18, 12  # cells ~5.8 m x 5.7 m on a 105 x 68 pitch

# Where soccerdata caches match JSON (its own default, honouring the same
# environment variable). Not imported from soccerdata: the tests don't install it.
EVENTS_DIR = Path(os.environ.get("SOCCERDATA_DIR", Path.home() / "soccerdata")) / "data" / "WhoScored" / "events"


def season_dirs(season: str) -> list[Path]:
    """A season's cached event folders, for the leagues in LEAGUES.

    The cache holds whatever was fetched, which isn't what the engine runs on.
    Walking it would let a league backfilled before it joins LEAGUES into the
    shots and action tables, and so into the models trained on them, with no
    player-match rows to catch it: the checks would only see shots by players
    "not in a line-up". Sorted, so the tables stay in the order they were built.
    """
    return sorted(d for d in EVENTS_DIR.glob(f"*_{season}") if d.name.rsplit("_", 1)[0] in LEAGUES)


def _cell(v: float, n: int) -> int:
    return min(max(int(v / 100 * n), 0), n - 1)


def match_grids(path: str | Path) -> dict[int, np.ndarray]:
    """player_id -> his touch counts in one cached WhoScored match.

    A touch is an event WhoScored flags isTouch, the same flag the `touches`
    count uses, so a player's grid sums to his touches.
    """
    raw = json.loads(Path(path).read_text())
    grids: dict[int, np.ndarray] = {}
    for e in raw.get("events", []):
        pid, x, y = e.get("playerId"), e.get("x"), e.get("y")
        if pid is None or not e.get("isTouch") or x is None or y is None:
            continue
        g = grids.get(int(pid))
        if g is None:
            g = grids[int(pid)] = np.zeros((GRID_Y, GRID_X), dtype=np.int32)
        g[_cell(y, GRID_Y), _cell(x, GRID_X)] += 1
    return grids


def window_grids(matches: pd.DataFrame, last_n: int, player_ids,
                 events_dir: Path = EVENTS_DIR) -> dict[int, np.ndarray]:
    """player_id -> touch counts summed over his style window.

    Fails if a window match has no cached JSON, or if a grid doesn't sum to
    the touches his window counted: either would draw a map of some other
    set of matches than the one his style came from.
    """
    wanted = set(int(p) for p in player_ids)
    window = window_matches(matches, last_n)
    window = window[window["player_id"].isin(wanted)]

    out = {pid: np.zeros((GRID_Y, GRID_X), dtype=np.int64) for pid in wanted}
    missing = []
    for (league, season, gid), rows in window.groupby(["league", "season", "game_id"], sort=False):
        path = events_dir / f"{league}_{season}" / f"{int(gid)}.json"
        if not path.exists():
            missing.append(str(path))
            continue
        grids = match_grids(path)
        for pid in rows["player_id"]:
            g = grids.get(int(pid))
            if g is not None:
                out[int(pid)] += g
    if missing:
        raise DataQualityError(
            f"[quality] {len(missing)} window matches have no cached event JSON, e.g. "
            f"{missing[0]}. Touch maps would cover other matches than the style window."
        )

    counted = window.groupby("player_id")["touches"].sum()
    off = [(pid, int(g.sum()), int(counted.get(pid, 0))) for pid, g in out.items()
           if int(g.sum()) != int(counted.get(pid, 0))]
    if off:
        pid, got, want = off[0]
        raise DataQualityError(
            f"[quality] touch maps disagree with the window's touch counts for "
            f"{len(off)} players (e.g. {pid}: {got} on the map, {want} counted). "
            "The aggregates may predate a parser change -- re-aggregate the season."
        )
    return out
