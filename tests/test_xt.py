"""Expected threat (scout/xt.py) on pitches small enough to solve by hand."""
import numpy as np
import pandas as pd
import pytest

from scout import xt


def act(kind, x, y, end_x=None, end_y=None, ok=True):
    return {"type": kind, "result": "success" if ok else "fail", "x": x, "y": y,
            "end_x": x if end_x is None else end_x, "end_y": y if end_y is None else end_y}


# A 2 x 1 grid: cell A is x < 50, cell B is x >= 50.
A, B = (25, 50), (75, 50)


def model(rows):
    return xt.fit(pd.DataFrame(rows), nx=2, ny=1)


def test_a_cell_where_every_action_is_a_shot_is_worth_its_goal_rate():
    m = model([act("shot", *B, ok=True), act("shot", *B, ok=False)])
    assert m.grid[0, 1] == pytest.approx(0.5)


def test_a_cell_is_worth_where_its_completed_moves_go():
    rows = [act("shot", *B, ok=True), act("shot", *B, ok=False),          # B: xT 0.5
            act("pass", *A, *B, ok=True), act("pass", *A, *B, ok=False)]   # A: half its passes reach B
    m = model(rows)
    assert m.grid[0, 1] == pytest.approx(0.5)
    assert m.grid[0, 0] == pytest.approx(0.25)         # m(A) 1 x T(A->B) 0.5 x xT(B) 0.5


def test_a_completed_move_is_worth_the_difference_and_nothing_else_counts():
    rows = [act("shot", *B, ok=True), act("shot", *B, ok=False),
            act("pass", *A, *B, ok=True), act("pass", *A, *B, ok=False)]
    m = model(rows)
    probe = pd.DataFrame([act("carry", *A, *B, ok=True), act("pass", *A, *B, ok=False),
                          act("shot", *B, ok=True), act("corner_crossed", *A, *B, ok=True)])
    assert m.value(probe).tolist() == pytest.approx([0.25, 0.0, 0.0, 0.0])


def test_set_pieces_and_penalties_dont_shape_the_grid():
    base = [act("shot", *B, ok=False)]
    with_set_pieces = base + [act("shot_penalty", *B, ok=True), act("corner_crossed", *A, *B, ok=True)]
    assert np.array_equal(model(base).grid, model(with_set_pieces).grid)


def test_cells_cover_the_pitch_edges():
    assert xt.cells([0, 99.99, 100], [0, 50, 100]).tolist() == [0, 6 * xt.NX + xt.NX - 1, xt.NX * xt.NY - 1]
