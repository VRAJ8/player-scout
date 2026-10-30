"""The action table (scout/actions.py): Opta events to SPADL-style actions,
with carries inferred, agreeing with the style pipeline's counts."""
import pandas as pd
import pytest

from builders import write_ws_match, ws_event, ws_player
from scout import actions as A
from scout.source_whoscored import aggregate_match, load_match

H, AW = 1, 2          # home and away team ids in write_ws_match
P1, P2, P3, P9 = 101, 102, 103, 201


def ev(player, team, kind, second, *, period=1, minute=10, **kw):
    """ws_event with the clock and period the action table needs."""
    return {**ws_event(player, team, kind, **kw), "minute": minute, "second": second,
            "period": {"value": period}}


def actions_of(tmp_path, events):
    home = [ws_player(P1, "One", "MC"), ws_player(P2, "Two", "FW"), ws_player(P3, "Three", "DC")]
    path = write_ws_match(tmp_path, events, home, [ws_player(P9, "Nine", "DC")])
    return A.match_actions(path), path


def test_passes_are_typed_by_situation(tmp_path):
    a, _ = actions_of(tmp_path, [
        ev(P1, H, "Pass", 0, x=50, y=50, end_x=60, end_y=50),
        ev(P1, H, "Pass", 5, x=80, y=10, end_x=95, end_y=50, quals=("Cross",)),
        ev(P1, H, "Pass", 20, x=99, y=1, end_x=94, end_y=50, quals=("CornerTaken", "Cross")),
        ev(P1, H, "Pass", 40, x=99, y=1, end_x=90, end_y=10, quals=("CornerTaken",)),
        ev(P1, H, "Pass", 60, x=40, y=50, end_x=60, end_y=50, quals=("FreekickTaken",)),
        ev(P1, H, "Pass", 80, x=30, y=0, end_x=35, end_y=10, quals=("ThrowIn",)),
        ev(P1, H, "Pass", 100, x=6, y=50, end_x=60, end_y=50, quals=("GoalKick",)),
        ev(P1, H, "OffsidePass", 120, x=50, y=50, end_x=90, end_y=50),
    ])
    a = a[a["type"] != "carry"]
    assert a["type"].astype(str).tolist() == ["pass", "cross", "corner_crossed", "corner_short",
                                              "freekick_short", "throw_in", "goalkick", "pass"]
    assert a["result"].astype(str).iloc[-1] == "offside"


def test_shots_end_at_goal_and_an_own_goal_is_a_bad_touch(tmp_path):
    a, _ = actions_of(tmp_path, [
        ev(P2, H, "Goal", 0, x=88, y=50, shot=True, goal=True, quals=("Head",)),
        ev(P2, H, "SavedShot", 30, x=80, y=40, shot=True),
        ev(P2, H, "Goal", 60, x=88, y=50, shot=True, goal=True, quals=("Penalty",)),
        ev(P9, AW, "Goal", 90, x=96, y=50, shot=True, goal=True, quals=("OwnGoal",)),
    ])
    rows = a[["type", "result", "bodypart", "end_x", "end_y"]].astype(str).values.tolist()
    assert rows == [["shot", "success", "head", "100.0", "50.0"], ["shot", "fail", "foot", "100.0", "50.0"],
                    ["shot_penalty", "success", "foot", "100.0", "50.0"],
                    ["bad_touch", "owngoal", "foot", "100.0", "50.0"]]


def test_a_shot_from_a_set_piece_phase_is_flagged(tmp_path):
    a, _ = actions_of(tmp_path, [
        ev(P2, H, "SavedShot", 0, x=88, y=50, shot=True, quals=("RegularPlay",)),
        ev(P3, H, "Goal", 30, x=94, y=50, shot=True, goal=True, quals=("FromCorner", "Head")),
        ev(P2, H, "MissedShots", 60, x=85, y=45, shot=True, quals=("ThrowinSetPiece",)),
        ev(P2, H, "MissedShots", 90, x=80, y=50, shot=True, quals=("DirectFreekick",)),
    ])
    a = a[a["type"] != "carry"]
    assert a["set_piece"].tolist() == [False, True, True, False]   # a direct free kick is its own type


def test_only_the_fouler_is_kept(tmp_path):
    a, _ = actions_of(tmp_path, [ev(P1, H, "Foul", 0, ok=False), ev(P9, AW, "Foul", 0, ok=True)])
    assert a[["player_id", "type"]].astype(str).values.tolist() == [[str(P1), "foul"]]


def test_a_carry_fills_the_gap_between_one_teams_actions(tmp_path):
    a, _ = actions_of(tmp_path, [
        ev(P1, H, "Pass", 0, x=40, y=50, end_x=50, end_y=50),
        ev(P2, H, "Pass", 4, x=60, y=50, end_x=70, end_y=50),     # received at 50, passed at 60: a carry
        ev(P2, H, "Pass", 6, x=71, y=50, end_x=80, end_y=50),     # 1 unit on: too short to be a carry
        ev(P9, AW, "Clearance", 7, x=20, y=50, end_x=40, end_y=50),
        ev(P1, H, "Pass", 8, x=60, y=50, end_x=70, end_y=50),     # after the other team: no carry
        ev(P2, H, "Pass", 30, x=80, y=50, end_x=90, end_y=50),    # 22 s later: no carry
    ])
    carries = a[a["type"] == "carry"]
    assert len(carries) == 1
    c = carries.iloc[0]
    assert (c["player_id"], c["x"], c["end_x"]) == (P2, 50, 60)
    assert a["type"].astype(str).tolist()[:3] == ["pass", "carry", "pass"]


def test_no_carry_after_a_shot_or_across_halves(tmp_path):
    a, _ = actions_of(tmp_path, [
        ev(P2, H, "SavedShot", 0, x=85, y=50, shot=True),
        ev(P2, H, "Pass", 3, x=70, y=50, end_x=75, end_y=50),
        ev(P1, H, "Pass", 59, minute=44, x=40, y=50, end_x=50, end_y=50),
        ev(P2, H, "Pass", 2, period=2, minute=45, x=70, y=50, end_x=80, end_y=50),
    ])
    assert "carry" not in a["type"].astype(str).tolist()


def test_shootouts_and_bookkeeping_are_not_actions(tmp_path):
    a, _ = actions_of(tmp_path, [
        ev(P1, H, "Pass", 0, x=50, y=50, end_x=55, end_y=50),
        ev(P1, H, "Card", 1),
        ev(P1, H, "SubstitutionOff", 2),
        ev(P2, H, "Goal", 0, period=5, minute=120, x=88, y=50, shot=True, goal=True),
    ])
    assert a["type"].astype(str).tolist() == ["pass"]


def test_counts_agree_with_the_style_pipeline(tmp_path):
    a, path = actions_of(tmp_path, [
        ev(P1, H, "Pass", 0, x=50, y=50, end_x=60, end_y=50),
        ev(P1, H, "Pass", 5, x=80, y=10, end_x=95, end_y=50, quals=("Cross",)),
        ev(P1, H, "Pass", 9, x=99, y=1, end_x=94, end_y=50, quals=("CornerTaken",)),
        ev(P2, H, "SavedShot", 12, x=85, y=50, shot=True),
        ev(P2, H, "TakeOn", 20, x=70, y=40, ok=False),
        ev(P3, H, "Tackle", 25, x=30, y=50),
        ev(P3, H, "Interception", 30, x=35, y=50),
        ev(P3, H, "Foul", 35, x=40, y=50, ok=False),
        ev(P9, AW, "Goal", 40, x=96, y=50, shot=True, goal=True, quals=("OwnGoal",)),
    ])
    agg = aggregate_match(*load_match(path)).set_index("player_id")
    mine = A.counts(a).droplevel("game_id")
    assert (mine == agg.loc[mine.index, mine.columns]).all().all()
