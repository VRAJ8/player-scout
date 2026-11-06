"""Our own xG and xA: the shots table (scout/shots.py), the model and its
per-match totals (scout/xg.py), and the switch that feeds them to the engine
(pipeline_events.attach_xg)."""
import json

import numpy as np
import pandas as pd
import pytest

from builders import match_row, matches
from scout import pipeline_events, shots as S, touchmap, xg as X
from scout.quality import DataQualityError

HOME, AWAY = 1, 2


def event(eid, player, team, kind, *, x=50, y=50, quals=(), shot=False, goal=False, period=1, related=None):
    q = [{"type": {"displayName": k}} for k in quals]
    if related is not None:
        q.append({"type": {"displayName": "RelatedEventId"}, "value": str(related)})
    return {"eventId": eid, "playerId": player, "teamId": team, "type": {"displayName": kind},
            "outcomeType": {"displayName": "Successful"}, "x": x, "y": y, "minute": eid, "second": 0,
            "period": {"value": period}, "isShot": shot, "isGoal": goal, "qualifiers": q}


def shots_of(tmp_path, events):
    path = tmp_path / "1234.json"
    path.write_text(json.dumps({"home": {"teamId": HOME}, "events": events}))
    return S.match_shots(path)


def test_a_shot_knows_its_situation_body_and_the_pass_that_set_it_up(tmp_path):
    s = shots_of(tmp_path, [
        event(10, 7, HOME, "Pass", x=85, y=90, quals=("Cross",)),
        event(10, 99, AWAY, "Pass", x=40, y=40),                  # same eventId, other team: not his assist
        event(11, 9, HOME, "Goal", x=94, y=50, quals=("RegularPlay", "Head", "FirstTouch", "Assisted"),
              shot=True, goal=True, related=10),
        event(12, 9, HOME, "SavedShot", x=80, y=40, quals=("FromCorner",), shot=True, related=12),   # links to itself
        event(13, 4, AWAY, "Goal", x=96, y=50, quals=("OwnGoal",), shot=True, goal=True),
        event(14, 9, HOME, "MissedShots", x=89, y=50, quals=("Penalty",), shot=True, period=5),       # shoot-out
    ])
    assert len(s) == 2                                            # no own goal, no shoot-out
    first, second = s.iloc[0], s.iloc[1]
    assert (first["situation"], first["body"], first["first_touch"], first["goal"]) == ("open_play", "head", True, True)
    assert (first["assister_id"], first["assist_type"], first["assist_x"]) == (7, "cross", 85)
    assert second["situation"] == "corner" and pd.isna(second["assister_id"]) and second["assist_type"] == "none"


def test_tables_cover_the_leagues_in_LEAGUES_and_nothing_else_in_the_cache(tmp_path, monkeypatch):
    # A league backfilled before it joins LEAGUES has no player-match rows to catch it,
    # and its shots would have trained the model.
    for league in ("ENG-Premier League", "ENG-Championship"):
        folder = tmp_path / f"{league}_2526"
        folder.mkdir()
        (folder / "7.json").write_text("null")
    (tmp_path / "ENG-Premier League_2425").mkdir()
    monkeypatch.setattr(touchmap, "EVENTS_DIR", tmp_path)
    assert [d.name for d in touchmap.season_dirs("2526")] == ["ENG-Premier League_2526"]


def test_distance_and_angle_from_the_penalty_spot():
    dist, angle = S.geometry([100 - 11 / 105 * 100], [50])
    assert dist[0] == pytest.approx(11.0)
    assert angle[0] == pytest.approx(2 * np.arctan(3.66 / 11.0))


def shots_frame(rows):
    """(player, assister, situation, goal) tuples -> a shots table, one match."""
    out = []
    for i, (player, assister, situation, goal) in enumerate(rows):
        out.append({"game_id": 1, "player_id": player, "assister_id": assister, "situation": situation,
                    "goal": goal, "x": 88.0, "y": 50.0, "distance": 12.0, "angle": 0.5, "body": "foot",
                    "first_touch": False, "volley": False, "individual_play": False,
                    "assist_type": "pass" if assister else "none", "assist_x": 70.0 if assister else np.nan,
                    "assist_y": 50.0 if assister else np.nan})
    df = pd.DataFrame(out)
    df["assister_id"] = df["assister_id"].astype("Int64")
    return df


def test_xa_goes_to_the_passer_split_by_situation_and_penalties_carry_none():
    sh = shots_frame([(9, 7, "open_play", True), (9, 7, "corner", False), (9, None, "penalty", True),
                      (8, 7, "fast_break", False)])
    pm = X.player_matches(sh, np.array([0.3, 0.1, 0.79, 0.2])).set_index("player_id")
    assert pm.loc[9, "np_xg"] == pytest.approx(0.4) and pm.loc[9, "np_shots"] == 2
    assert pm.loc[9, "pen_xg"] == pytest.approx(0.79)
    assert pm.loc[7, "xa_open"] == pytest.approx(0.5)             # open play and the fast break
    assert pm.loc[7, "xa_sp"] == pytest.approx(0.1) and pm.loc[7, "np_shots"] == 0


def test_the_model_learns_distance_and_gives_every_penalty_one_rate():
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(3000):
        near = rng.random() < 0.5
        rows.append({"distance": 6.0 if near else 25.0, "goal": rng.random() < (0.4 if near else 0.03)})
    sh = shots_frame([(9, 7 if i % 2 else None, "open_play", r["goal"]) for i, r in enumerate(rows)])   # some assisted, as in real data
    sh["distance"] = [r["distance"] for r in rows]
    sh = pd.concat([sh, shots_frame([(9, None, "penalty", g) for g in [True] * 3 + [False]])], ignore_index=True)
    model = X.fit(sh, max_iter=50, early_stopping=False)
    p = model.predict(sh)
    pen = (sh["situation"] == "penalty").to_numpy()
    assert p[pen] == pytest.approx(0.75)
    assert p[~pen & (sh["distance"] == 6.0).to_numpy()].mean() > 0.3 > 0.06 > p[~pen & (sh["distance"] == 25.0).to_numpy()].mean()


def test_own_xg_covers_every_match_and_a_quiet_player_is_zero(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline_events, "DATA_PROCESSED", tmp_path)
    df = matches([match_row(1, 1), match_row(2, 1, minutes=30)])
    pd.DataFrame({"game_id": [1], "player_id": [1], "np_xg": [0.4], "np_shots": [2], "pen_xg": [0.0],
                  "xa_open": [0.1], "xa_sp": [0.0]}).to_parquet(tmp_path / "xg_own_2627.parquet")
    out = pipeline_events.attach_xg(df.drop(columns=["np_xg", "np_shots", "xa_open", "xg_covered"]), "2627", "own")
    out = out.set_index("player_id")
    assert out.loc[1, "np_xg"] == pytest.approx(0.4) and out.loc[2, "np_xg"] == 0.0
    assert (out["xg_covered"] == out["minutes"]).all()


def test_own_xg_that_falls_behind_the_matches_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline_events, "DATA_PROCESSED", tmp_path)
    df = matches([match_row(1, 1), match_row(1, 2)]).drop(columns=["np_xg", "np_shots", "xa_open", "xg_covered"])
    with pytest.raises(DataQualityError, match="no own xG"):
        pipeline_events.attach_xg(df, "2627", "own")
    pd.DataFrame({"game_id": [1], "player_id": [1], "np_xg": [0.4], "np_shots": [2], "pen_xg": [0.0],
                  "xa_open": [0.0], "xa_sp": [0.0]}).to_parquet(tmp_path / "xg_own_2627.parquet")
    with pytest.raises(DataQualityError, match="covers only 50.0%"):
        pipeline_events.attach_xg(df, "2627", "own")
