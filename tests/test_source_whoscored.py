"""The event parser: qualifier names, open play vs set pieces, minutes."""
import pytest

from builders import write_ws_match, ws_event, ws_player
from scout.source_whoscored import NoEventData, NotFinished, aggregate_match, load_match

P1, P2, P3, P4 = 101, 102, 103, 104


@pytest.fixture
def agg(tmp_path):
    events = [
        # P1: an open-play cross, a corner that is also a cross and a key pass,
        # and a through ball.
        ws_event(P1, 1, "Pass", x=80, y=10, end_x=95, end_y=50, quals=("Cross",)),
        ws_event(P1, 1, "Pass", x=99, y=1, end_x=94, end_y=50,
                 quals=("CornerTaken", "Cross", "KeyPass")),
        ws_event(P1, 1, "Pass", x=60, y=50, end_x=85, end_y=50, quals=("Throughball",)),
        # P2: a free kick in his own half (a restart), one in the attacking
        # third (a delivery), and a direct free kick scored.
        ws_event(P2, 1, "Pass", x=30, y=50, end_x=45, end_y=50, quals=("FreekickTaken",)),
        ws_event(P2, 1, "Pass", x=75, y=30, end_x=92, end_y=50, quals=("FreekickTaken",)),
        ws_event(P2, 1, "Goal", x=75, y=50, shot=True, goal=True, quals=("DirectFreekick",)),
    ]
    home = [
        ws_player(P1, "One", "AMR"),
        ws_player(P2, "Two", "MC", off=60),
        ws_player(P3, "Three", "Sub", starter=False, on=60),
        ws_player(P4, "Four", "Sub", starter=False),  # unused substitute
    ]
    events_df, players_df = load_match(write_ws_match(tmp_path, events, home))
    return aggregate_match(events_df, players_df).set_index("player_id")


def test_a_penalty_shootout_is_not_play(tmp_path):
    kick = ws_event(P1, 1, "Goal", x=88, shot=True, goal=True, quals=("Penalty",))
    shootout = {**kick, "period": {"value": 5, "displayName": "PenaltyShootout"}}
    extra_time = {**kick, "period": {"value": 3, "displayName": "FirstPeriodOfExtraTime"}}
    path = write_ws_match(tmp_path, [extra_time, shootout, shootout], [ws_player(P1, "One", "FW")])
    row = aggregate_match(*load_match(path)).set_index("player_id").loc[P1]
    assert row["shots"] == 1 and row["goals"] == 1 and row["touches"] == 1


def test_unused_substitute_is_dropped_and_minutes_follow_subs(agg):
    assert P4 not in agg.index
    assert agg.loc[P1, "minutes"] == 90
    assert agg.loc[P2, "minutes"] == 60
    assert agg.loc[P3, "minutes"] == 30


def test_through_ball_uses_optas_casing(agg):
    # The parser looked for "ThroughBall" until Sept 2026; the data says
    # "Throughball", and through_balls was 0 for every player.
    assert agg.loc[P1, "through_balls"] == 1


def test_creation_counts_are_open_play_only(agg):
    assert agg.loc[P1, "crosses"] == 1          # the corner is not a cross
    assert agg.loc[P1, "key_passes"] == 0       # nor a key pass
    assert agg.loc[P1, "passes"] == 2           # open-play passes only


def test_set_pieces_count_deliveries_not_restarts(agg):
    assert agg.loc[P1, "set_pieces"] == 1       # the corner
    assert agg.loc[P2, "set_pieces"] == 1       # the attacking-third free kick only
    assert agg.loc[P1, "sp_chances"] == 1       # the corner set up a shot


def test_direct_free_kicks(agg):
    assert agg.loc[P2, "fk_shots"] == 1
    assert agg.loc[P2, "fk_goals"] == 1


def test_match_without_event_data_says_so(tmp_path):
    # Rennes-Metz, 13 Aug 2023: Opta didn't cover it, soccerdata cached null
    path = tmp_path / "1741059.json"
    path.write_text("null")
    with pytest.raises(NoEventData, match="no event data for match 1741059"):
        load_match(path)


@pytest.mark.parametrize("status, elapsed", [
    (3, "68'"),     # Sassuolo-Lazio, 27 Oct 2026: cached at 68' by a refresh retried mid-match
    (5, "Abd"),     # Rayo-Athletic, 10 Oct 2026: abandoned at 24', to be finished on 9 Dec
])
def test_a_match_that_was_not_over_when_fetched_is_refused(tmp_path, status, elapsed):
    path = write_ws_match(tmp_path, [ws_event(P1, 1, "Pass")], [ws_player(P1, "One", "MC")],
                          status=status, elapsed=elapsed)
    with pytest.raises(NotFinished, match=f"statusCode {status}"):
        load_match(path)


def test_finished_is_read_from_the_status_not_the_clock(tmp_path):
    # elapsed comes in the page's language: "FT", "F", "MS", "Fim"
    path = write_ws_match(tmp_path, [ws_event(P1, 1, "Pass")], [ws_player(P1, "One", "MC")],
                          elapsed="Fim")
    events, players = load_match(path)
    assert len(events) == 1 and list(players["player_id"]) == [P1]


def test_a_broken_feed_is_unavailable(tmp_path):
    # Holstein Kiel-Bochum, 9 Feb 2025: listed as finished 2-2, but the feed
    # stops in minute 0 -- 13 touches and 90 minutes each, if it were read
    path = write_ws_match(tmp_path, [ws_event(P1, 1, "Pass")], [ws_player(P1, "One", "MC")],
                          name="1834391.json")
    with pytest.raises(NoEventData, match="Kiel"):
        load_match(path)


def test_an_own_goal_is_not_a_shot_or_a_goal(tmp_path):
    # WhoScored flags an own goal isShot and isGoal, credited to the defender
    # who scored it: 133 in 2025/26 counted as his shots until 29 Oct 2026.
    events = [ws_event(P3, 1, "Goal", x=96, y=50, shot=True, goal=True, quals=("OwnGoal", "RightFoot")),
              ws_event(P1, 1, "SavedShot", x=88, y=50, shot=True)]
    home = [ws_player(P1, "One", "FW"), ws_player(P3, "Three", "DC")]
    agg = aggregate_match(*load_match(write_ws_match(tmp_path, events, home))).set_index("player_id")
    assert (agg.loc[P3, "shots"], agg.loc[P3, "goals"]) == (0, 0)
    assert agg.loc[P1, "shots"] == 1
