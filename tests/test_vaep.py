"""VAEP (scout/vaep.py): labels, game-state features, and values, on
sequences small enough to check by hand."""
import numpy as np
import pandas as pd
import pytest

from scout import vaep

HOME, AWAY = 1, 2


def seq(rows, game=1, period=1):
    """Actions in match order from (team, type, result, x, y[, end_x, end_y]) tuples."""
    out = []
    for i, r in enumerate(rows):
        team, kind, result, x, y, *end = r
        ex, ey = end if end else (x, y)
        out.append({"game_id": game, "period": period, "time_s": 10 * i, "team_id": team,
                    "player_id": 100 + team, "home": team == HOME, "type": kind, "result": result,
                    "bodypart": "foot", "x": x, "y": y, "end_x": ex, "end_y": ey})
    return pd.DataFrame(out)


def test_labels_look_ahead_k_actions_for_both_teams():
    a = seq([(HOME, "pass", "success", 50, 50), (AWAY, "tackle", "success", 40, 50),
             (AWAY, "pass", "success", 45, 50), (AWAY, "shot", "success", 90, 50),
             (HOME, "pass", "success", 50, 50)])
    lab = vaep.labels(a, k=3)
    assert lab["scores"].tolist() == [False, True, True, True, False]
    assert lab["concedes"].tolist() == [False, False, False, False, False]
    lab = vaep.labels(a, k=4)
    assert lab["concedes"].tolist() == [True, False, False, False, False]   # home concedes 3 actions later


def test_an_own_goal_scores_for_the_other_team():
    a = seq([(HOME, "pass", "success", 50, 50), (AWAY, "bad_touch", "owngoal", 5, 50)])
    lab = vaep.labels(a, k=2)
    assert lab["scores"].tolist() == [True, False]
    assert lab["concedes"].tolist() == [False, True]


def test_labels_stop_at_the_end_of_a_half():
    a = pd.concat([seq([(HOME, "pass", "success", 50, 50)], period=1),
                   seq([(HOME, "shot", "success", 90, 50)], period=2)], ignore_index=True)
    assert vaep.labels(a, k=5)["scores"].tolist() == [False, True]


def test_an_opponents_earlier_action_is_mirrored_into_our_side():
    a = seq([(AWAY, "pass", "success", 30, 20, 40, 25), (HOME, "interception", "success", 60, 75)])
    f = vaep.features(a)
    assert (f.loc[1, "x_a1"], f.loc[1, "y_a1"]) == (70, 80)
    assert (f.loc[1, "end_x_a1"], f.loc[1, "end_y_a1"]) == (60, 75)
    assert f.loc[1, "ours_a1"] == 0.0
    assert np.isnan(f.loc[0, "x_a1"])                     # no history before the first action


def test_the_score_is_seen_from_the_acting_team():
    a = seq([(AWAY, "shot", "success", 90, 50), (HOME, "pass", "success", 50, 50),
             (AWAY, "pass", "success", 50, 50)])
    f = vaep.features(a)
    assert f["goal_diff"].tolist() == [0.0, -1.0, 1.0]    # before the goal; home behind; away ahead


def test_values_are_changes_in_both_chances_and_swap_sides_with_possession():
    a = seq([(HOME, "pass", "success", 50, 50), (HOME, "pass", "success", 70, 50),
             (AWAY, "tackle", "success", 30, 50)])
    probs = pd.DataFrame({"p_scores": [0.02, 0.05, 0.01], "p_concedes": [0.01, 0.01, 0.03]})
    v = vaep.values(a, probs)
    # first action of the half: from a kick-off, worth nothing before it
    assert v.loc[0, "offensive"] == pytest.approx(0.02) and v.loc[0, "defensive"] == pytest.approx(-0.01)
    # same team: +0.03 to scoring, conceding unchanged
    assert v.loc[1, "vaep"] == pytest.approx(0.03)
    # the tackle: their 5% scoring chance was our conceding chance, now 3%; our scoring 1% (was 1%)
    assert v.loc[2, "offensive"] == pytest.approx(0.01 - 0.01)
    assert v.loc[2, "defensive"] == pytest.approx(-(0.03 - 0.05))


def test_after_a_goal_the_next_action_starts_from_a_kick_off():
    a = seq([(HOME, "shot", "success", 90, 50), (AWAY, "pass", "success", 50, 50)])
    probs = pd.DataFrame({"p_scores": [0.6, 0.01], "p_concedes": [0.0, 0.01]})
    assert vaep.values(a, probs).loc[1, "vaep"] == pytest.approx(0.0)


def test_a_model_fits_and_ranks_shots_near_goal_above_passes_at_home():
    rng = np.random.default_rng(1)
    rows = []
    for _ in range(600):
        if rng.random() < 0.5:
            rows.append((HOME, "shot", "success" if rng.random() < 0.4 else "fail", 92, 50))
        else:
            rows.append((HOME, "pass", "success", 20, 50, 30, 50))
        rows.append((AWAY, "pass", "success", 50, 50, 60, 50))
    a = seq(rows)
    m = vaep.fit(vaep.features(a), vaep.labels(a, k=1), max_iter=30, early_stopping=False)
    p = m.predict(vaep.features(a))["p_scores"]
    t = a["type"].astype(str)
    assert p[t == "shot"].mean() > 0.25 > p[(t == "pass") & (a["x"] == 20)].mean()


def _shooting_sample(n=800, seed=2):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        near = rng.random() < 0.5
        rows.append((HOME, "pass", "success", 60, 50, 85 if near else 70, 50))
        x = 92 if near else 75
        rows.append((HOME, "shot", "success" if rng.random() < (0.35 if near else 0.05) else "fail", x, 50))
        rows.append((AWAY, "goalkick", "success", 5, 50, 50, 50))
    return seq(rows)


def test_shots_are_valued_at_their_expected_outcome():
    a = _shooting_sample()
    f, lab = vaep.features(a), vaep.labels(a, k=1)
    m = vaep.fit(f, lab, shots=vaep.shot_outcomes(a), max_iter=40, early_stopping=False)
    exp = m.expected(a, f)
    shot = a["type"].astype(str) == "shot"
    near, far = exp.loc[shot & (a["x"] == 92), "xg"], exp.loc[shot & (a["x"] == 75), "xg"]
    assert near.mean() > 0.2 > 0.1 > far.mean()                       # the shot model learned distance
    v_real = vaep.values(a, m.predict(f))
    v_exp = vaep.values(a, m.predict(f), exp)
    goals = shot & (a["result"] == "success")
    # a goal is worth less at expectation, a miss more; nothing else changes
    assert (v_exp.loc[goals, "offensive"] < v_real.loc[goals, "offensive"]).all()
    assert (v_exp.loc[shot & ~goals, "offensive"] > v_real.loc[shot & ~goals, "offensive"]).all()
    assert np.allclose(v_exp.loc[~shot, "vaep"], v_real.loc[~shot, "vaep"])


def test_the_shot_model_never_sees_the_result_or_the_timing():
    cols = vaep.xg_columns(["type_a0", "result_a0", "x_a0", "result_a1", "seconds_ago_a1", "seconds_ago_a2"])
    assert cols == ["type_a0", "x_a0", "result_a1"]     # the earlier action's result is fair: it happened
