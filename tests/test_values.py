"""On-ball value for the site (scout/values.py): open play only, summed per
player per match, then per 90 over the season window and ranked in role."""
import numpy as np
import pandas as pd
import pytest

from builders import match_row, matches
from scout import vaep, values as V
from scout.quality import DataQualityError
from scout.site_export import values_doc

HOME, AWAY = 1, 2


def seq(rows, game=1):
    """Actions in match order from (player, team, type, result, x[, set_piece]) tuples."""
    out = []
    for i, (player, team, kind, result, x, *sp) in enumerate(rows):
        out.append({"game_id": game, "period": 1, "time_s": 10 * i, "team_id": team, "player_id": player,
                    "home": team == HOME, "type": kind, "result": result, "bodypart": "foot",
                    "set_piece": bool(sp and sp[0]), "x": x, "y": 50.0, "end_x": x + 5, "end_y": 50.0})
    return pd.DataFrame(out)


class Model:
    """Scoring chance rises toward goal; a shot is worth 0.3 at expectation."""

    def predict(self, f):
        return pd.DataFrame({"p_scores": f["x_a0"].to_numpy() / 1000, "p_concedes": 0.001}, index=f.index)

    def expected(self, a, f):
        shot = a["type"].astype(str).isin(vaep.SHOTS).to_numpy()
        return pd.DataFrame({"p_scores": 0.3, "p_concedes": 0.0, "xg": 0.3}, index=f.index[shot])


def test_every_type_is_open_play_in_one_part_or_a_restart():
    from scout.actions import TYPES
    parts = [t for types in V.PARTS.values() for t in types]
    assert len(parts) == len(set(parts)) and not set(parts) & set(V.RESTARTS)
    assert sorted(parts + list(V.RESTARTS)) == sorted(TYPES)


def test_restarts_and_set_piece_shots_add_nothing_and_the_parts_sum_to_the_total():
    a = seq([(10, HOME, "pass", "success", 40), (10, HOME, "carry", "success", 60),
             (11, HOME, "shot", "fail", 85), (12, AWAY, "goalkick", "success", 5),
             (13, AWAY, "pass", "success", 30), (10, HOME, "interception", "success", 55),
             (11, HOME, "corner_crossed", "success", 99), (12, AWAY, "clearance", "success", 8),
             (11, HOME, "shot", "fail", 92, True), (12, AWAY, "foul", "fail", 20)])
    model = Model()
    f = vaep.features(a)
    v = vaep.values(a, model.predict(f), model.expected(a, f))["offensive"]
    got = V.match_values(a, model).set_index("player_id")
    assert got.loc[10, "passing"] == pytest.approx(v[0])
    assert got.loc[10, "carrying"] == pytest.approx(v[1])
    assert got.loc[10, "winning"] == pytest.approx(v[5])
    assert got.loc[11, "shooting"] == pytest.approx(v[2])        # the open-play shot only
    assert got.loc[12, "losing"] == pytest.approx(v[9])
    assert got.loc[12, "winning"] == pytest.approx(v[7])          # the goal kick adds nothing
    assert np.allclose(got["vaep"], got[list(V.PARTS)].sum(axis=1))
    assert v[6] != 0 and v[8] != 0                                # the corner and the set-piece shot had value


def test_value_per_90_is_summed_over_the_window_and_divided_once():
    rows = [match_row(1, g, minutes=m) for g, m in ((1, 90), (2, 90), (3, 45))]
    rows += [match_row(2, g, minutes=90) for g in (1, 2, 3)]
    rows += [match_row(3, g, minutes=90, position="DC") for g in (1, 2, 3)]
    vals = pd.DataFrame({"game_id": [1, 2, 3, 1, 2, 3, 2],
                         "player_id": [1, 1, 1, 2, 2, 2, 3],
                         "vaep": [0.9, 0.2, 0.3, 0.1, 0.1, 0.1, 0.5]})
    for p in V.PARTS:
        vals[p] = 0.0
    vals["passing"] = vals["vaep"]
    players = pd.DataFrame({"player_id": [1, 2, 3], "role": ["CM", "CM", "CB"]})
    out = V.window_values(matches(rows), vals, 2, players).set_index("player_id")
    assert out.loc[1, "vaep90"] == pytest.approx((0.2 + 0.3) / 135 * 90)     # game 1 is outside his window
    assert out.loc[3, "vaep90"] == pytest.approx(0.5 / 180 * 90)             # game 3 had no action: 0
    assert out.loc[1, "pct"] == 1.0 and out.loc[2, "pct"] == 0.5 and out.loc[3, "pct"] == 1.0


def test_a_window_match_without_values_stops():
    rows = [match_row(1, g) for g in (1, 2)]
    vals = pd.DataFrame({"game_id": [1], "player_id": [1], "vaep": [0.1], **{p: [0.0] for p in V.PARTS}})
    with pytest.raises(DataQualityError, match="no action values"):
        V.window_values(matches(rows), vals, 2, pd.DataFrame({"player_id": [1], "role": ["CM"]}))


def test_the_site_document_carries_percentiles_and_role_medians():
    vals = pd.DataFrame({"player_id": [1, 2], "role": ["ST", "ST"], "minutes": [1800.4, 950.0],
                         "vaep90": [0.3214, 0.1], "pct": [1.0, 0.5],
                         **{p + "90": [0.1, 0.02] for p in V.PARTS}})
    doc = values_doc(vals, 38, "2026-10-25")
    assert doc["players"]["1"] == ["ST", 1800, 100, 0.321, [0.1] * len(V.PARTS)]
    assert doc["medians"] == {"ST": pytest.approx(0.2107, abs=1e-3)} and doc["parts"] == list(V.PARTS)
