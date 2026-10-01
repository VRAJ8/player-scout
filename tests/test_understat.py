"""Understat parsing and the join to WhoScored."""
import pandas as pd
import pytest

from scout.source_understat import match_rows, season_year
from scout.understat_join import METRICS, join, name_score


def test_season_year():
    assert season_year("2526") == "2025"


def _roster_player(pid, name, team_id=10, time=90):
    return {"player_id": str(pid), "player": name, "team_id": str(team_id), "time": str(time),
            "xGChain": "0.5", "xGBuildup": "0.2"}


def _shot(pid, xg, situation, assisted=None):
    return {"player_id": str(pid), "xG": str(xg), "situation": situation,
            "player_assisted": assisted}


def test_match_rows_split_xg_and_xa_by_situation():
    d = {
        "rosters": {"h": {"1": _roster_player(1, "Striker"), "2": _roster_player(2, "Creator"),
                          "3": _roster_player(3, "Bench", time=0)},
                    "a": {}},
        "shots": {"h": [_shot(1, 0.3, "OpenPlay", "Creator"),
                        _shot(1, 0.4, "FromCorner", "Creator"),
                        _shot(1, 0.76, "Penalty")],
                  "a": []},
    }
    rows = match_rows(d).set_index("us_player_id")
    assert 3 not in rows.index                                   # didn't play
    assert rows.loc[1, "np_xg"] == pytest.approx(0.7)           # penalty excluded
    assert rows.loc[1, "np_shots"] == 2
    assert rows.loc[1, "pen_xg"] == pytest.approx(0.76)
    assert rows.loc[2, "xa_open"] == pytest.approx(0.3)
    assert rows.loc[2, "xa_sp"] == pytest.approx(0.4)           # kept out of style


def test_match_without_data_has_no_rows():
    # Understat sends an empty roster as [] (Holstein Kiel-Bochum, 9 Feb 2025)
    d = {"rosters": {"h": [], "a": []}, "shots": {"h": [], "a": []}}
    assert match_rows(d).empty


def test_name_score():
    assert name_score("Vinícius Júnior", "Vinicius Junior") == 1.0
    assert name_score("Son Heung-min", "Heung-Min Son") == 1.0
    assert name_score("Tino Livramento", "Valentino Livramento") > 0.5
    assert name_score("Bukayo Saka", "Kai Havertz") < 0.5


# --- the join, on a toy league -------------------------------------------------

WS_TEAMS = {"Man Utd": "Manchester United", "Wolves": "Wolverhampton Wanderers"}
SQUADS = {"Man Utd": [f"United Player {i}" for i in range(11)],
          "Wolves": [f"Wolves Player {i}" for i in range(11)]}


def _toy(games, *, us_names=None, bad_roster_game=None, us_day_shift=None):
    """WhoScored and Understat rows for `games` matches between the two teams.

    us_names renames a WhoScored player on the Understat side; bad_roster_game
    gives one Understat match another league's roster; us_day_shift dates one
    Understat match N days off.
    """
    us_names = us_names or {}
    ws, us = [], []
    pid = {n: i for i, n in enumerate(n for s in SQUADS.values() for n in s)}
    for g in range(1, games + 1):
        day = pd.Timestamp("2026-01-01") + pd.Timedelta(days=7 * g)
        us_day = day + pd.Timedelta(days=(us_day_shift or {}).get(g, 0)) - pd.Timedelta(hours=1)
        for side, (ws_team, us_team) in zip("ha", WS_TEAMS.items()):
            for name in SQUADS[ws_team]:
                ws.append({"game_id": g, "player_id": pid[name], "player": name, "team": ws_team,
                           "league": "L", "date": day.isoformat(), "minutes": 90.0})
                us_name = f"Stranger {pid[name]}" if g == bad_roster_game else us_names.get(name, name)
                us.append({"us_game_id": 1000 + g, "us_player_id": 5000 + pid[name],
                           "us_player": us_name, "us_team_id": 1 if side == "h" else 2,
                           "side": side, "date": str(us_day), "home": "Manchester United",
                           "away": "Wolverhampton Wanderers", "league": "L",
                           **{m: 0.1 for m in METRICS}, "us_minutes": 90.0})
    return pd.DataFrame(ws), pd.DataFrame(us)


def test_join_matches_teams_whose_names_differ():
    ws, us = _toy(3)
    out, report = join(ws, us)
    assert report["L"]["matched_games"] == 3
    assert len(out) == len(ws)


def test_rescheduled_game_matches_within_three_days():
    ws, us = _toy(3, us_day_shift={2: 2})
    out, _ = join(ws, us)
    assert set(out["game_id"]) == {1, 2, 3}


def test_wrong_roster_is_dropped_not_paired_by_first_names():
    # Understat stored another league's roster under PSG-Rennes, 23 Aug 2026.
    ws, us = _toy(3, bad_roster_game=2)
    out, report = join(ws, us)
    assert 2 not in set(out["game_id"])
    assert len(report["_bad_rosters"]) == 2   # both teams' rosters


def test_loose_name_needs_to_recur_across_games():
    renamed = {"United Player 3": "Valentino Player 3"}  # a loose match, like Tino/Valentino
    ws, us = _toy(3, us_names=renamed)
    out, _ = join(ws, us)
    assert (out["us_player_id"] == 5003).sum() == 3      # recurs in 3 games: kept

    ws, us = _toy(1, us_names=renamed)
    out, report = join(ws, us)
    assert (out["us_player_id"] == 5003).sum() == 0      # a one-off: dropped
    assert report["_loose_one_off_pairings_dropped"] == 1
