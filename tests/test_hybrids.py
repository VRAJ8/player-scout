"""Players in two roles: ranked in both, searched in both, fairly."""
import numpy as np
import pandas as pd
import pytest

from scout.pipeline_events import style_frame
from scout.similarity import ScoutIndex, _allocate

FEATS = ["passes_p90", "tackles_p90", "key_passes_p90", "interceptions_p90"]


def players(hybrid=True):
    rng = np.random.default_rng(3)
    rows = []
    for i in range(8):
        rows.append({"player_id": i, "player": f"DM {i}", "role": "DM", "roles": ["DM"], "role_weights": [1.0]})
        rows.append({"player_id": 100 + i, "player": f"CM {i}", "role": "CM", "roles": ["CM"], "role_weights": [1.0]})
    rows.append({"player_id": 999, "player": "Hybrid", "role": "DM",
                 "roles": ["DM", "CM"] if hybrid else ["DM"],
                 "role_weights": [0.5, 0.5] if hybrid else [1.0]})
    df = pd.DataFrame(rows)
    for f in FEATS:
        df[f] = rng.random(len(df))
    df["team"], df["league"], df["age"], df["minutes"], df["matches_in_window"] = "T", "L", 25, 900.0, 15
    return df


@pytest.fixture
def index():
    return ScoutIndex(style_frame(players(), FEATS))


def test_a_hybrid_has_a_row_per_role_but_is_one_player(index):
    assert (index.frame["player_id"] == 999).sum() == 2
    assert len(index.players) == 17
    assert index.lookup(999)["position_group"] == "DM"          # his main role
    assert list(index.rows(999)["position_group"]) == ["DM", "CM"]


def test_regulars_percentiles_ignore_hybrids():
    # Ranked against the group's regulars without joining the scale: a
    # second role must not move anyone else's vector (Rodri moved 7 of 10).
    with_h = style_frame(players(True), FEATS)
    without = style_frame(players(False), FEATS)
    regulars = lambda f: f[(f["player_id"] != 999)].set_index("player_id")[FEATS].sort_index()
    pd.testing.assert_frame_equal(regulars(with_h), regulars(without))


def test_hybrid_search_splits_slots_by_starts_and_interleaves(index):
    res = index.find(999, n=4)
    assert list(res["as"]) == ["DM", "CM", "DM", "CM"]
    assert 999 not in set(res["player_id"])
    assert res["player_id"].is_unique


def test_a_hybrid_is_found_by_his_second_roles_searches(index):
    # The pool is 8 CMs + the hybrid's CM row: a CM search for 8 must reach him.
    res = index.find(100, n=8)
    hyb = res[res["player_id"] == 999]
    assert len(hyb) == 1 and hyb.iloc[0]["as"] == "CM" and hyb.iloc[0]["role"] == "DM"


@pytest.mark.parametrize("n,weights", [(10, [7 / 13, 6 / 13]), (10, [0.25, 0.375, 0.375]), (30, [0.62, 0.38]), (1, [0.5, 0.5])])
def test_allocate_sums_to_n_and_gives_every_role_a_slot_when_it_can(n, weights):
    slots = _allocate(n, weights)
    assert sum(slots) == n
    if n >= len(weights):
        assert min(slots) >= 1


def test_lookup_returns_the_main_role_row_whatever_the_order():
    styled = style_frame(players(), FEATS)
    index = ScoutIndex(styled.iloc[::-1], feature_cols=FEATS)   # second-role rows first
    assert index.lookup(999)["position_group"] == "DM"
    assert index.lookup("Hybrid")["position_group"] == "DM"
    assert list(index.rows(999)["position_group"]) == ["DM", "CM"]
