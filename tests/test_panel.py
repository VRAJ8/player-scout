"""The football reference panel (scout/panel.py): reading it, and scoring an
index against it -- ranks, limits, and the cases it can't judge."""
import numpy as np
import pandas as pd

from scout import panel
from scout.similarity import ScoutIndex


def _index():
    # player 1's nearest wingers in order: 2, 3, 4, 5; player 6 is a centre-back
    vecs = {1: [1.0, 0.0], 2: [0.99, 0.1], 3: [0.9, 0.4], 4: [0.6, 0.8], 5: [0.0, 1.0], 6: [1.0, 0.05]}
    roles = {1: "W", 2: "W", 3: "W", 4: "W", 5: "W", 6: "CB"}
    names = {1: "Léo One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six"}
    frame = pd.DataFrame([{"player_id": p, "player": names[p], "team": "T", "league": "L",
                           "role": roles[p], "position_group": roles[p], "is_primary": True,
                           "f1": v[0], "f2": v[1]} for p, v in vecs.items()])
    return ScoutIndex(frame, feature_cols=["f1", "f2"])


def test_ranks_limits_and_what_cant_be_judged():
    spec = {"warn_below": 1, "players": {"Leo One": {"Two": 1, "Five": 2, "Six": 10, "Ghost": 5}}}
    rows = panel.score(_index(), spec).set_index("expected")
    assert rows.loc["Two", "rank"] == 1 and rows.loc["Two", "met"]
    assert rows.loc["Five", "rank"] == 4 and not rows.loc["Five", "met"]
    assert "another role" in rows.loc["Six", "note"] and not rows.loc["Six", "met"]
    assert "isn't in the index" in rows.loc["Ghost", "note"]


def test_names_match_without_accents_or_case():
    assert panel.fold("Nicolò Barella") == panel.fold("nicolo barella")


def test_the_panel_file_reads(tmp_path):
    f = tmp_path / "p.yaml"
    f.write_text("warn_below: 3\nplayers:\n  Olise:\n    Yamal: 10\n    Saka: 25\n")
    spec = panel.load(f)
    assert spec == {"warn_below": 3, "players": {"Olise": {"Yamal": 10, "Saka": 25}}}


def test_the_real_panel_is_well_formed():
    spec = panel.load()
    assert spec["warn_below"] > 0
    assert all(isinstance(r, int) and 1 <= r <= panel.DEPTH
               for exp in spec["players"].values() for r in exp.values())
