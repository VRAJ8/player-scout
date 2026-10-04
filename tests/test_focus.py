"""A focused search (ScoutIndex.find / scout.search.search with focus): the
chosen trait group counts FOCUS_FACTOR times, and unfocused is unchanged."""
import pandas as pd
import pytest

from scout.search import search
from scout.similarity import FOCUS_FACTOR, ScoutIndex

FC = ["passes_p90", "tackles_p90"]          # passing_volume, defending


def _index():
    # the searched player passes and tackles alike; A shares his passing, B his tackling
    rows = [(1, "Him", [1.0, 1.0]), (2, "Passer", [1.0, 0.2]), (3, "Tackler", [0.2, 1.0]),
            (4, "Neither", [-1.0, -1.0])]
    frame = pd.DataFrame([{"player_id": p, "player": name, "team": "T", "league": "L", "role": "CM",
                           "position_group": "CM", "is_primary": True, "age": 25,
                           "npxg90": 0.1, "xa90": 0.1, FC[0]: v[0], FC[1]: v[1]} for p, name, v in rows])
    return ScoutIndex(frame, feature_cols=FC)


def test_unfocused_the_passer_and_the_tackler_tie():
    sims = _index().find(1, n=3).set_index("player")["similarity"]
    assert sims["Passer"] == pytest.approx(sims["Tackler"])


@pytest.mark.parametrize("focus, first", [("passing_volume", "Passer"), ("defending", "Tackler")])
def test_a_focus_puts_the_player_who_shares_it_first(focus, first):
    assert _index().find(1, n=3, focus=focus)["player"].iloc[0] == first


def test_the_focus_counts_three_times_on_both_sides():
    got = _index().find(1, n=3, focus="passing_volume").set_index("player")["similarity"]["Passer"]
    q, c = [FOCUS_FACTOR, 1.0], [FOCUS_FACTOR, 0.2]
    dot = q[0] * c[0] + q[1] * c[1]
    want = dot / ((q[0] ** 2 + q[1] ** 2) ** 0.5 * (c[0] ** 2 + c[1] ** 2) ** 0.5)
    assert got == pytest.approx(want)


def test_search_says_what_it_focused_on_first():
    found = search(_index(), 1, n=3, focus="defending", level=50)
    assert found.filters[0] == "focused on defending, which counts 3x"
    assert len(found.filters) == 2 and found.filters[1].startswith("at 50%")
    assert search(_index(), 1, n=3).filters == []


def test_an_unknown_focus_is_refused():
    with pytest.raises(ValueError, match="unknown focus"):
        _index().find(1, n=3, focus="vibes")
