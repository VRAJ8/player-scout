"""The transfer test: who counts as a mover, and how a player is ranked
against his own earlier self."""
from types import SimpleNamespace

import pandas as pd
import pytest

from scout.travel import chance_within, found_within, pairs, self_match

FC = ["f1", "f2"]


def _players(rows):
    return pd.DataFrame(rows, columns=["player_id", "player", "role", "league", "age"])


def test_mover_stayer_and_mid_window_move():
    rows = [(1, "Stays", "CB", "L1", 25), (2, "Moves", "CB", "L1", 25),
            (3, "Moved mid-window", "CB", "L1", 25)]
    a = SimpleNamespace(players=_players(rows))
    b = SimpleNamespace(players=_players(rows))
    club_a = pd.Series({1: "A", 2: "A", 3: None})     # None: two clubs inside the window
    club_b = pd.Series({1: "A", 2: "C", 3: "D"})
    status = pairs(a, b, club_a, club_b)["status"]
    assert status.to_dict() == {1: "stayer", 2: "mover", 3: "mixed"}


def _frame(rows):
    df = pd.DataFrame(rows, columns=["player_id", "player", "team", "position_group", *FC])
    return df.assign(role=df["position_group"], is_primary=True)


def test_rank_is_one_when_his_own_earlier_vector_is_closest():
    early = _frame([(1, "Him", "A", "W", 1.0, 0.0), (2, "Other", "B", "W", 0.0, 1.0),
                    (3, "Third", "C", "W", -1.0, 0.0)])
    later = _frame([(1, "Him", "B", "W", 0.9, 0.1)])
    a = SimpleNamespace(feature_cols=FC, frame=early)
    b = SimpleNamespace(players=later)
    df = pd.DataFrame({"player": ["Him"], "role": ["W"]}, index=pd.Index([1], name="player_id"))
    r = self_match(df, a, b).loc[1]
    assert (r["rank"], r["pool"]) == (1, 3)
    assert r["closest_other"] == "Other" and r["closest_other_team"] == "B"


def test_rank_counts_the_players_closer_than_himself():
    early = _frame([(1, "Him", "A", "W", 1.0, 0.0), (2, "Teammate-to-be", "B", "W", 0.0, 1.0),
                    (3, "Third", "C", "W", 0.5, 1.0)])
    later = _frame([(1, "Him", "B", "W", 0.1, 1.0)])     # now plays like player 2
    a = SimpleNamespace(feature_cols=FC, frame=early)
    b = SimpleNamespace(players=later)
    df = pd.DataFrame({"player": ["Him"], "role": ["W"]}, index=pd.Index([1], name="player_id"))
    r = self_match(df, a, b).loc[1]
    assert r["rank"] == 3                                  # 2 and 3 are both closer
    assert r["closest_other_team"] == "B"


def test_found_within_and_chance():
    assert found_within(pd.Series([1, 2, 5, 40]), 5) == [0.25, 0.5, 0.5, 0.5, 0.75]
    chance = chance_within(pd.Series([10, 20]), 30)
    assert chance[0] == pytest.approx((1 / 10 + 1 / 20) / 2)
    assert chance[29] == 1.0                               # k past the pool is certain
