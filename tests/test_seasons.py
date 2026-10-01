"""Season by season: a player's club for the season, and his closest match."""
from types import SimpleNamespace

import pandas as pd

from builders import match_row, matches
from scout.seasons import appearances, bucket_order, closest

FC = ["f1", "f2"]


def test_his_club_is_where_he_played_most_minutes():
    rows = ([match_row(1, g, team="Old Club", minutes=90) for g in range(1, 4)]
            + [match_row(1, g, team="New Club", minutes=90) for g in range(4, 10)])
    a = appearances(matches(rows)).loc[1]
    assert (a["team"], a["minutes"], a["apps"]) == ("New Club", 810, 9)


def test_closest_is_another_player_in_his_main_role():
    frame = pd.DataFrame({
        "player_id": [1, 2, 3, 1], "player": ["Him", "Twin", "Far", "Him"],
        "position_group": ["W", "W", "W", "ST"], "is_primary": [True, True, True, False],
        "f1": [1.0, 0.9, -1.0, 1.0], "f2": [0.0, 0.1, 0.0, 0.0],
    })
    c = closest(SimpleNamespace(feature_cols=FC, frame=frame))
    assert c.loc[1, "like"] == "Twin" and c.loc[1, "like_id"] == 2   # never himself
    assert c.index.is_unique                                          # main role only


def test_trait_groups_keep_the_order_of_their_first_feature():
    assert bucket_order(["passes_p90", "prog_passes_p90", "pass_accuracy", "key_passes_p90"]) == \
        ["passing_volume", "progression", "creation"]
