"""Touch maps: binned like the touch counts, over the style window exactly."""
import json

import numpy as np
import pytest

from scout.engine_fixture import TOUCH_PATH, touch_fixture
from scout.quality import DataQualityError
from scout.site_export import TOUCH_LEVELS, touches
from scout.touchmap import GRID_X, GRID_Y, match_grids, window_grids
from tests.builders import match_row, matches, write_ws_match, ws_event, ws_player


def test_match_grids_bins_touches_and_skips_the_rest(tmp_path):
    events = [
        ws_event(1, 10, "Pass", x=0, y=0),          # own goal line, right touchline
        ws_event(1, 10, "Pass", x=100, y=100),      # opponent's goal line, left touchline
        ws_event(1, 10, "Pass", x=50, y=50),
        {**ws_event(1, 10, "Card", x=50, y=50), "isTouch": False},
        {**ws_event(None, 10, "Pass"), "playerId": None},
    ]
    path = write_ws_match(tmp_path, events, [ws_player(1, "A", "MC")])
    g = match_grids(path)[1]
    assert g.shape == (GRID_Y, GRID_X) and g.sum() == 3
    assert g[0, 0] == 1 and g[-1, -1] == 1 and g[GRID_Y // 2, GRID_X // 2] == 1


def _season(tmp_path, n_games: int):
    """One player, a touch at a different x in each of n_games cached matches."""
    rows = []
    for game in range(1, n_games + 1):
        rows.append({**match_row(1, game, touches=1), "season": "2526"})
        d = tmp_path / "TST-League_2526"
        d.mkdir(exist_ok=True)
        path = write_ws_match(tmp_path, [ws_event(1, 10, "Pass", x=game * 5 - 1, y=50)],
                              [ws_player(1, "A", "MC")])
        path.rename(d / f"{game}.json")
    return matches(rows)


def test_window_grids_cover_the_style_window_only(tmp_path):
    df = _season(tmp_path, 17)
    g = window_grids(df, 15, [1], events_dir=tmp_path)[1]
    assert g.sum() == 15
    # games 1 and 2 (x 4 and 9: columns 0 and 1) fell out; game 3 (x 14) is the oldest in
    assert g[:, :2].sum() == 0 and g[:, 2].sum() == 1


def test_window_grids_fail_on_a_missing_match(tmp_path):
    df = _season(tmp_path, 5)
    (tmp_path / "TST-League_2526" / "3.json").unlink()
    with pytest.raises(DataQualityError, match="no cached event JSON"):
        window_grids(df, 15, [1], events_dir=tmp_path)


def test_window_grids_fail_when_counts_disagree(tmp_path):
    df = _season(tmp_path, 5)
    df.loc[0, "touches"] = 4   # the aggregate counted touches the JSON doesn't have
    with pytest.raises(DataQualityError, match="disagree"):
        window_grids(df, 15, [1], events_dir=tmp_path)


def test_touches_encoding():
    g = np.zeros((GRID_Y, GRID_X))
    g[GRID_Y - 1, GRID_X - 1] = 10   # left touchline, final third: his busiest cell
    g[0, 0] = 5                      # right touchline, own third
    n, cells, zones = touches({7: g})["players"]["7"]
    assert n == 15 and len(cells) == GRID_X * GRID_Y
    # rows run left touchline first: the busiest cell ends the first row
    assert cells[GRID_X - 1] == TOUCH_LEVELS[-1]
    assert cells[(GRID_Y - 1) * GRID_X] == TOUCH_LEVELS[30]   # 5/10 of 61 = 30.5, half-to-even
    assert zones == [33.3, 0.0, 66.7, 66.7, 0.0, 33.3]


def test_touch_fixture_is_current():
    # The site's decoder is tested on this file: python -m scout.engine_fixture
    assert json.loads(TOUCH_PATH.read_text()) == json.loads(json.dumps(touch_fixture()))
