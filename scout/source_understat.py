"""Understat: xG and xA per player per match.

WhoScored says what a player did; it has no shot or chance quality. Understat
has both, per shot, and per match: every shot's xG, who assisted it, and the
situation it came from (open play, corner, set piece, direct free kick,
penalty). That last field is what lets xA follow the same rule as the rest of
the model -- set pieces and penalties stay out of style.

Match level, not season level, so it can join the same last-N-matches window
the WhoScored features use. Two JSON endpoints, plain HTTP:

    /getLeagueData/{league}/{year}   fixtures, with understat match ids
    /getMatchData/{match_id}         rosters (minutes, xGChain, xGBuildup) + shots

soccerdata wraps the same endpoints, but its HTTP client downloads a native
TLS library on first use. Plain requests get identical JSON, so we don't.
"""
from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import requests

from scout.config import DATA_RAW

log = logging.getLogger(__name__)

URL = "https://understat.com"
LEAGUES = {
    "ENG-Premier League": "EPL",
    "ESP-La Liga": "La_liga",
    "ITA-Serie A": "Serie_A",
    "GER-Bundesliga": "Bundesliga",
    "FRA-Ligue 1": "Ligue_1",
}
RAW_DIR = DATA_RAW / "understat"
# soccerdata's cache holds the same JSON for anything it already fetched.
SOCCERDATA_CACHE = Path.home() / "soccerdata" / "data" / "Understat"

OPEN_PLAY = "OpenPlay"
SET_PIECE_ASSISTS = {"FromCorner", "SetPiece"}  # a direct free kick has no assist
PENALTY = "Penalty"


def season_year(season: str) -> str:
    """'2526' -> '2025': Understat names a season by the year it starts."""
    return f"20{season[:2]}"


class Client:
    """One polite session: a browser user agent, and a pause between calls."""

    def __init__(self, delay: float = 1.0):
        self.delay = delay
        self.s = requests.Session()
        self.s.headers.update({
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0 Safari/537.36",
        })
        self.s.get(URL, timeout=30)  # the site sets cookies on the home page

    def get_json(self, path: str) -> dict:
        for attempt in range(4):
            time.sleep(self.delay * (1 + 3 * attempt))
            try:
                r = self.s.get(URL + path, timeout=30,
                               headers={"X-Requested-With": "XMLHttpRequest"})
                if r.status_code == 200:
                    return r.json()
                log.warning("%s -> HTTP %d", path, r.status_code)
            except (requests.RequestException, ValueError) as exc:
                log.warning("%s -> %s", path, exc)
        raise RuntimeError(f"understat: gave up on {path}")


def fixtures(client: Client, league: str, season: str) -> pd.DataFrame:
    """Played matches for a league-season. Always refetched: it grows weekly."""
    d = client.get_json(f"/getLeagueData/{LEAGUES[league]}/{season_year(season)}")
    rows = [
        {"us_game_id": int(m["id"]), "date": m["datetime"],
         "home": m["h"]["title"], "away": m["a"]["title"]}
        for m in d["dates"] if m.get("isResult")
    ]
    return pd.DataFrame(rows)


def match_path(league: str, season: str, us_game_id: int) -> Path:
    return RAW_DIR / f"{league}_{season}" / f"{us_game_id}.json"


def fetch_match(client: Client, league: str, season: str, us_game_id: int) -> dict:
    """Cached match JSON, fetching only what neither cache has."""
    path = match_path(league, season, us_game_id)
    if path.exists():
        return json.loads(path.read_text())
    seeded = SOCCERDATA_CACHE / f"match_{us_game_id}.json"
    d = (json.loads(seeded.read_text()) if seeded.exists()
         else client.get_json(f"/getMatchData/{us_game_id}"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d))
    return d


def match_rows(d: dict) -> pd.DataFrame:
    """One row per player who played: minutes, xG/xA split by situation.

    xA is credited from the shots, not the roster's xA field, because the
    roster total mixes open play with corners and set pieces.

    A match Understat has no data for (Holstein Kiel-Bochum, 9 Feb 2025)
    comes back with empty rosters, sent as [] rather than {}: no rows.
    """
    def players(side: str) -> list[dict]:
        roster = d["rosters"][side]
        return list(roster.values()) if isinstance(roster, dict) else list(roster)

    stats: dict[str, dict] = defaultdict(lambda: defaultdict(float))
    for side in ("h", "a"):
        by_name = {p["player"]: p["player_id"] for p in players(side)}
        for shot in d["shots"][side]:
            xg, sit = float(shot["xG"]), shot["situation"]
            shooter = stats[shot["player_id"]]
            if sit == PENALTY:
                shooter["pen_xg"] += xg
            else:
                shooter["np_xg"] += xg
                shooter["np_shots"] += 1
            assister = by_name.get(shot.get("player_assisted"))
            if assister is None:
                continue
            if sit == OPEN_PLAY:
                stats[assister]["xa_open"] += xg
            elif sit in SET_PIECE_ASSISTS:
                stats[assister]["xa_sp"] += xg

    rows = []
    for side in ("h", "a"):
        for p in players(side):
            minutes = float(p["time"])
            if minutes <= 0:
                continue
            s = stats[p["player_id"]]
            rows.append({
                "us_player_id": int(p["player_id"]), "us_player": p["player"],
                "us_team_id": int(p["team_id"]), "side": side,
                "us_minutes": minutes,
                "np_xg": s["np_xg"], "np_shots": s["np_shots"], "pen_xg": s["pen_xg"],
                "xa_open": s["xa_open"], "xa_sp": s["xa_sp"],
                "xg_chain": float(p["xGChain"]), "xg_buildup": float(p["xGBuildup"]),
            })
    return pd.DataFrame(rows)
