"""Window, per-90s, shrinkage, filters, and the feature list itself."""
import pytest

from builders import match_row, matches
from scout.features_events import (FEATURE_SPEC, PRIOR_SHOTS, SUCCESS_RATIOS, build,
                                   derive, feature_columns, rolling_window)


def test_counts_are_summed_then_divided_once():
    # 9 passes in a 90-minute start, 5 in a 10-minute cameo: 14 in 100
    # minutes is 12.6 per 90. Averaging the per-match rates (9 and 45) would
    # give 27 -- the cameo would count as much as the start.
    df = matches([match_row(1, 1, passes=9, minutes=90),
                  match_row(1, 2, passes=5, minutes=10)])
    w = derive(rolling_window(df, last_n=15))
    assert w.loc[0, "passes_p90"] == pytest.approx(14 / 100 * 90)


def test_window_keeps_only_the_last_n_matches():
    df = matches([match_row(1, g, passes=g) for g in range(1, 21)])
    w = rolling_window(df, last_n=15)
    assert w.loc[0, "matches_in_window"] == 15
    assert w.loc[0, "passes"] == sum(range(6, 21))


def _two_players(**p1):
    rows = [match_row(1, g, **p1) for g in range(1, 6)]
    rows += [match_row(2, g, take_ons=10, take_ons_won=4, aerials=10, aerials_won=5,
                       np_shots=4, np_xg=0.4) for g in range(1, 6)]
    return derive(rolling_window(matches(rows)))


def test_never_tried_is_the_role_rate_not_nan():
    w = _two_players().set_index("player_id")
    role_rate = 20 / 50  # player 2's 20 of 50 take-ons; player 1 tried none
    assert w.loc[1, "take_on_success"] == pytest.approx(role_rate)


def test_one_of_one_is_not_a_hundred_percent():
    w = _two_players(take_ons=0.2, take_ons_won=0.2).set_index("player_id")  # 1 of 1 over 5 games
    k = dict((name, k) for *_, name, k in SUCCESS_RATIOS)["take_on_success"]
    assert w.loc[1, "take_on_success"] < 0.5
    assert w.loc[1, "take_on_success"] == pytest.approx((1 + k * 21 / 51) / (1 + k))


def test_xg_per_shot_is_shrunk_toward_the_role():
    w = _two_players(np_shots=0.4, np_xg=0.36).set_index("player_id")  # 2 tap-ins, 0.9 each
    assert w.loc[1, "np_xg_per_shot"] < 0.3
    assert w.loc[1, "np_xg_per_shot"] == pytest.approx((1.8 + PRIOR_SHOTS * 3.8 / 22) / (2 + PRIOR_SHOTS))


def test_understat_per_90_uses_only_covered_minutes():
    # 0.5 npxG in the one match Understat covered; the other match is missing.
    df = matches([match_row(1, 1, np_xg=0.5, us_covered=90),
                  match_row(1, 2, np_xg=0.0, us_covered=0)])
    w = derive(rolling_window(df))
    assert w.loc[0, "np_xg_p90"] == pytest.approx(0.5)


def test_build_needs_minutes_and_starts():
    rows = [match_row(1, g) for g in range(1, 7)]                          # 6 starts
    rows += [match_row(2, g, position="Sub", minutes=45) for g in range(1, 7)]
    rows += [match_row(2, 7)]                                              # 1 start
    rows += [match_row(3, g, position="GK") for g in range(1, 7)]          # keeper
    out = build(matches(rows), last_n=15, min_minutes=270, min_starts=5)
    assert list(out["player_id"]) == [1]


def test_every_feature_is_derived():
    rows = [match_row(1, g, passes=10, touches=50, take_ons=2, aerials=2) for g in range(1, 7)]
    out = build(matches(rows), last_n=15, min_minutes=270, min_starts=5)
    missing = [c for c in feature_columns() if c not in out.columns]
    assert not missing


def test_feature_names_are_unique():
    cols = feature_columns()
    assert len(cols) == len(set(cols))


@pytest.mark.parametrize("dropped", [
    "tackle_success",     # binomial noise over 15 matches in 5 of 8 roles
    "set_pieces_p90",     # duty, not style: shown beside results instead
    "goals_p90",          # finishing variance; npxG replaces it
    "shot_assists_p90",   # identical to key passes for 99.4% of players
])
def test_deliberately_excluded_features_stay_out(dropped):
    assert dropped not in feature_columns(), (
        f"{dropped} was removed on purpose -- see the comments in FEATURE_SPEC")


def test_every_bucket_has_features():
    assert all(FEATURE_SPEC.values())
