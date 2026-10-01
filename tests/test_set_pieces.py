"""The set-piece profile: duty and quality, and loud failure on stale data."""
import pandas as pd
import pytest

from builders import match_row, matches
from scout.quality import DataQualityError
from scout.set_pieces import MIN_DELIVERIES, PRIOR_DELIVERIES, profile


def _league():
    rows = []
    for g in range(1, 11):
        rows.append(match_row(1, g, set_pieces=6, sp_chances=2, sp_big_chances=1,
                              fk_shots=1, fk_goals=g % 2))           # good taker: 60 deliveries
        rows.append(match_row(2, g, set_pieces=5, sp_chances=0.5))   # poor taker: 50 deliveries
        rows.append(match_row(3, g, set_pieces=0.2))                 # 2 deliveries: not rated
    return matches(rows)


def test_duty_and_quality_are_separate():
    p = profile(_league())
    assert p.loc[1, "sp_90"] == pytest.approx(6.0)
    assert p.loc[1, "sp_ch100"] > p.loc[2, "sp_ch100"]
    assert p.loc[1, "sp_pct"] > p.loc[2, "sp_pct"]


def test_quality_is_shrunk_and_needs_a_minimum():
    p = profile(_league())
    base = (20 + 5) / (60 + 50 + 2)
    assert p.loc[1, "sp_ch100"] == pytest.approx(
        round(100 * (20 + PRIOR_DELIVERIES * base) / (60 + PRIOR_DELIVERIES), 1))
    assert p.loc[3, "sp_deliveries"] < MIN_DELIVERIES
    assert pd.isna(p.loc[3, "sp_ch100"]) and pd.isna(p.loc[3, "sp_pct"])


def test_data_without_set_piece_counts_fails_with_a_hint():
    with pytest.raises(DataQualityError, match="reaggregate"):
        profile(_league().drop(columns=["sp_chances"]))


def test_a_zeroed_count_fails():
    with pytest.raises(DataQualityError, match="sp_chances"):
        profile(_league().assign(sp_chances=0.0))


def _taker(pid, g, deliveries, chances):
    # the other counts vary by player: one value for everyone fails the gate
    return match_row(pid, g, set_pieces=deliveries, sp_chances=chances,
                     sp_big_chances=pid * (g == 1), fk_shots=pid % 2, fk_goals=pid == 1 and g == 1)


def test_quality_is_rated_on_the_history_and_duty_on_the_recent_matches():
    recent = matches([_taker(1, g, 1, 0) for g in range(1, 11)]
                     + [_taker(2, g, 5, 1) for g in range(1, 11)])
    history = pd.concat([
        recent,
        # earlier seasons: player 1 delivered well, player 4 has since left
        matches([_taker(1, g, 6, 2) for g in range(11, 31)]),
        matches([_taker(4, g, 6, 3) for g in range(11, 31)]),
    ], ignore_index=True)
    alone, rated = profile(recent), profile(recent, history=history)
    assert pd.isna(alone.loc[1, "sp_ch100"])                # 10 recent deliveries: unrated
    assert rated.loc[1, "sp_rated_on"] == 130               # 10 recent + 120 earlier
    assert rated.loc[1, "sp_ch100"] > rated.loc[2, "sp_ch100"]
    assert rated.loc[1, "sp_90"] == alone.loc[1, "sp_90"] == pytest.approx(1.0)
    assert 4 not in rated.index                             # rated against, not listed
    assert rated.loc[1, "sp_pct"] < 100                     # player 4 ranks above him


def test_history_reads_every_season_and_fails_on_one_without_counts(tmp_path):
    from scout.set_pieces import history
    rows = matches([_taker(1, g, 3, 1) for g in range(1, 4)])
    rows.to_parquet(tmp_path / "player_matches_2425.parquet")
    rows.to_parquet(tmp_path / "player_matches_2526.parquet")
    assert history(tmp_path)["set_pieces"].sum() == 18
    rows.drop(columns=["sp_chances"]).to_parquet(tmp_path / "player_matches_2324.parquet")
    with pytest.raises(DataQualityError, match="player_matches_2324.*reaggregate"):
        history(tmp_path)
