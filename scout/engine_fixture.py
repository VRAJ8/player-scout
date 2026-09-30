"""A synthetic index and scout.search's answers on it, for the web engine's tests.

The TypeScript engine (web/src/engine) must answer exactly as scout.search
does. CI has no real data, so this builds a small made-up league -- hybrids
in two and three roles, missing ages, missing xG, unrated set-piece takers --
and writes the bundle plus the expected answers to
web/tests/fixtures/synthetic.json. tests/test_site_export.py fails if the file
is stale, so a change to the Python search forces the fixture, and with it
the TypeScript tests, to follow.

    python -m scout.engine_fixture      # regenerate
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scout.features_events import feature_columns
from scout.pipeline_events import style_frame
from scout.site_export import QUERIES, bundle, expected, touches
from scout.similarity import ScoutIndex
from scout.touchmap import GRID_X, GRID_Y

PATH = Path(__file__).resolve().parent.parent / "web" / "tests" / "fixtures" / "synthetic.json"
TOUCH_PATH = PATH.parent / "touches.json"
N = 5


def synthetic_index() -> ScoutIndex:
    rng = np.random.default_rng(7)
    rows = []
    layout = ([("CB", ["CB"], [1.0])] * 12 + [("DM", ["DM"], [1.0])] * 12 + [("CM", ["CM"], [1.0])] * 12
              + [("DM", ["DM", "CM"], [0.54, 0.46])] * 3 + [("CM", ["CM", "DM"], [0.6, 0.4])] * 2
              + [("CB", ["CB", "DM"], [0.7, 0.3])] + [("CM", ["CM", "DM", "CB"], [0.4, 0.35, 0.25])])
    for i, (role, roles, weights) in enumerate(layout):
        rows.append({"player_id": 1000 + i, "player": f"Player {i:02d}", "team": f"Team {i % 7}",
                     "league": "L", "role": role, "roles": roles, "role_weights": weights,
                     "age": None if i == 5 else int(rng.integers(18, 36)),
                     "minutes": 900.0, "matches_in_window": 15})
    df = pd.DataFrame(rows)
    fc = feature_columns()
    df[fc] = rng.random((len(df), len(fc)))
    styled = style_frame(df, fc)
    npxg = rng.uniform(0.02, 0.8, len(df)).round(2)
    npxg[7] = np.nan
    sp = rng.uniform(0, 100, len(df)).round()
    sp[rng.random(len(df)) < 0.35] = np.nan
    extra = pd.DataFrame({
        "player_id": df["player_id"], "npxg90": npxg, "xa90": rng.uniform(0.01, 0.4, len(df)).round(2),
        "sp_90": rng.uniform(0, 5, len(df)).round(1), "sp_ch100": rng.uniform(8, 30, len(df)).round(1),
        "sp_pct": sp, "sp_deliveries": rng.integers(0, 200, len(df)), "sp_chances": rng.integers(0, 40, len(df)),
        "sp_big_chances": rng.integers(0, 8, len(df)), "fk_shots": rng.integers(0, 12, len(df)),
        "fk_goals": rng.integers(0, 3, len(df)),
    }).set_index("player_id")
    attrs = styled.attrs
    styled = styled.join(extra, on="player_id")
    styled.attrs = attrs
    return ScoutIndex(styled)


def build() -> dict:
    index = synthetic_index()
    meta = {"players": len(index.players), "leagues": ["L"], "seasons": ["2627"], "matches": 0,
            "latest_match": None, "window": 15}
    data = bundle(index, meta)
    data["meta"]["generated_at"] = "fixture"
    queries = QUERIES + [{"max_age": 25, "set_pieces": 40}, {"level": 150}]
    return {"n": N, "bundle": data, "expected": expected(index, [p["player_id"] for p in data["players"]],
                                                         queries, n=N)}


def touch_fixture() -> dict:
    """A touch map with cells in known places, for the site's decoder
    (web/tests/touches.test.ts): where each should land when drawn attacking
    to the right, his left touchline at the top."""
    g = np.zeros((GRID_Y, GRID_X), dtype=int)
    g[0, 0] = 2                     # Opta y low -- his right touchline -- by his own goal
    g[GRID_Y - 1, GRID_X - 1] = 8   # his left touchline, by the opponent's goal
    g[3, 9] = 4
    return {
        "doc": touches({1: g}),
        "expect": {"id": 1, "n": 14, "zeros": GRID_X * GRID_Y - 3, "cells": [
            {"row": GRID_Y - 1, "col": 0, "value": 2 / 8},
            {"row": 0, "col": GRID_X - 1, "value": 1.0},
            {"row": GRID_Y - 1 - 3, "col": 9, "value": 0.5},
        ]},
    }


if __name__ == "__main__":
    PATH.parent.mkdir(parents=True, exist_ok=True)
    PATH.write_text(json.dumps(build(), ensure_ascii=False, indent=0, sort_keys=True))
    print(f"wrote {PATH}")
    TOUCH_PATH.write_text(json.dumps(touch_fixture(), indent=0, sort_keys=True))
    print(f"wrote {TOUCH_PATH}")
