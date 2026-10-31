"""Synthetic data builders. The real data isn't in git, so every test builds
the few rows it needs."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scout.features_events import COUNT_COLS, MEAN_COLS, UNDERSTAT_COLS


def match_row(player_id: int, game: int, *, player: str | None = None,
              position: str = "MC", minutes: float = 90.0, team: str = "Team A",
              **counts) -> dict:
    """One WhoScored player-match row, every count zero unless given."""
    row = {c: 0.0 for c in COUNT_COLS + UNDERSTAT_COLS}
    row.update({c: 50.0 for c in MEAN_COLS})
    row.update({
        "player_id": player_id, "player": player or f"Player {player_id}",
        "team": team, "league": "TST-League", "age": 25,
        "game_id": game, "date": f"2026-01-{game:02d}T15:00:00",
        "position": position, "minutes": minutes,
        "us_covered": minutes,
    })
    row.update(counts)
    return row


def matches(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def ws_event(player_id: int, team_id: int, type_: str, *, x: float = 50, y: float = 50,
             end_x: float | None = None, end_y: float | None = None,
             ok: bool = True, quals: tuple[str, ...] = (), shot: bool = False,
             goal: bool = False) -> dict:
    """A WhoScored event in the shape of the cached match JSON."""
    return {
        "playerId": player_id, "teamId": team_id, "minute": 10,
        "type": {"displayName": type_},
        "outcomeType": {"displayName": "Successful" if ok else "Unsuccessful"},
        "x": x, "y": y, "endX": end_x, "endY": end_y,
        "isTouch": True, "isShot": shot, "isGoal": goal,
        "qualifiers": [{"type": {"displayName": q}} for q in quals],
    }


def ws_player(player_id: int, name: str, position: str, *, starter: bool = True,
              on: int | None = None, off: int | None = None) -> dict:
    return {"playerId": player_id, "name": name, "position": position, "age": 25,
            "isFirstEleven": starter, "subbedInExpandedMinute": on,
            "subbedOutExpandedMinute": off}


def write_ws_match(tmp: Path, events: list[dict], home: list[dict],
                   away: list[dict] | None = None, *, status: int = 6, elapsed: str = "FT",
                   name: str = "match.json") -> Path:
    """A cached match JSON; status 6 is WhoScored's finished (3 in play, 5 abandoned)."""
    raw = {
        "statusCode": status, "elapsed": elapsed,
        "maxMinute": 90,
        "events": events,
        "home": {"name": "Home FC", "teamId": 1, "players": home},
        "away": {"name": "Away FC", "teamId": 2, "players": away or []},
    }
    path = tmp / name
    path.write_text(json.dumps(raw))
    return path
