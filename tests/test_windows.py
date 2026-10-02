"""Spells (scout/windows.py) and the retrieval benchmark (scout/retrieval.py):
how matches become spells, and how a player is ranked against his old self."""
import numpy as np
import pandas as pd
import pytest

from builders import match_row, matches
from scout import retrieval, windows


def _season(player, games, team="Team A", season="2526", position="MC", start=1, **counts):
    rows = [match_row(player, g, team=team, position=position, **counts)
            for g in range(start, start + games)]
    df = matches(rows)
    df["season"] = season
    df["date"] = [f"2026-{1 + (g // 28):02d}-{1 + g % 28:02d}T15:00:00" for g in range(start, start + games)]
    return df


def _league(*frames):
    df = pd.concat(frames, ignore_index=True)
    # ranks need a spread: give every player a different pass count per match
    df["passes"] = df["player_id"] * 3.0 + 10
    df["passes_ok"] = df["passes"] * 0.8
    return df


def test_a_club_season_is_cut_into_spells_and_a_short_tail_is_dropped():
    s = windows.spells(_league(_season(1, 23), _season(2, 26)))
    assert s.groupby("player_id").size().to_dict() == {1: 2, 2: 3}   # 23 -> 10+10 (3 dropped); 26 -> 10+10+6
    assert set(s["matches"]) == {10, 6}


def test_a_transfer_starts_new_spells_at_the_new_club():
    df = _league(_season(1, 12, team="Old"), _season(1, 12, team="New", start=13),
                 _season(2, 24, team="Old"))
    s = windows.spells(df)
    assert set(s.loc[s["player_id"] == 1, "team"]) == {"Old", "New"}
    assert (s.groupby(["player_id", "team"]).size() == 1).loc[1].all()


def test_a_spells_role_is_the_one_he_started_most():
    df = _league(_season(1, 7, position="DC"), _season(1, 3, position="DL", start=8),
                 _season(2, 10, position="DL"))
    s = windows.spells(df).set_index("player_id")
    assert s.loc[1, "role"] == "CB" and s.loc[2, "role"] == "FB"


def test_features_are_centred_percentiles_within_season_and_role():
    s = windows.spells(_league(*[_season(p, 10) for p in range(1, 6)]))
    x = windows.features(s)
    assert x.shape == (5, len(s.attrs["features"]))
    col = s.attrs["features"].index("passes_p90")
    assert np.allclose(sorted(x[:, col]), [-0.3, -0.1, 0.1, 0.3, 0.5])   # ranks 1..5 of 5, minus 0.5


def test_team_context_is_the_teammates_mean_without_himself():
    s = windows.spells(_league(*[_season(p, 10) for p in (1, 2, 3)]))
    x, ctx = windows.features(s), windows.team_context(s)
    assert np.allclose(ctx[0], x[[1, 2]].mean(axis=0))


# --- retrieval ------------------------------------------------------------------

def _spells(rows):
    return pd.DataFrame(rows, columns=["player_id", "season", "team", "role", "minutes"])


def test_own_profile_closest_ranks_first_and_movers_are_marked():
    spells = _spells([
        (1, "2425", "A", "W", 900), (2, "2425", "B", "W", 900), (3, "2425", "C", "W", 900),
        (1, "2526", "B", "W", 900), (2, "2526", "B", "W", 900)])
    v = np.array([[1, 0], [0, 1], [-1, 0], [0.9, 0.1], [0.1, 0.9]], dtype=float)
    r = retrieval.transfer_test(spells, v).set_index("player_id")
    assert r.loc[1, "status"] == "mover" and r.loc[2, "status"] == "stayer"
    assert r.loc[1, "rank"] == 1 and r.loc[2, "rank"] == 1 and r.loc[1, "pool"] == 3


def test_a_role_change_or_two_clubs_in_a_season_is_left_out():
    spells = _spells([
        (1, "2425", "A", "W", 900), (1, "2526", "A", "ST", 900),                         # role changed
        (2, "2425", "A", "W", 900), (2, "2425", "B", "W", 900), (2, "2526", "B", "W", 900)])  # two clubs
    v = np.eye(5)[:, :2] + 0.1
    assert retrieval.transfer_test(spells, v).empty


def test_summary_and_a_paired_bootstrap_of_identical_ranks():
    ranks = pd.DataFrame({"player_id": [1, 2, 3, 4], "early": "2425", "late": "2526",
                          "status": ["mover", "mover", "stayer", "stayer"], "rank": [1, 12, 3, 30]})
    s = retrieval.summary(ranks)
    assert s["mover_top10"] == 0.5 and s["stayer_top5"] == 0.5 and s["mover_median_rank"] == 6.5
    d, lo, hi = retrieval.paired_bootstrap(ranks, ranks, "mover", 10)
    assert d == lo == hi == pytest.approx(0.0)
