"""Expected threat (xT): what a pass or carry adds to the chance of a goal.

Karun Singh's model (2018), on the action table (scout/actions.py). The
pitch is a grid; for each cell z, learned from history:

  s(z)      how often an action there is a shot
  g(z)      how often a shot from there scores
  m(z)      how often it's a move instead (pass, cross, carry)
  T(z, z')  how often a move from z ends, completed, in z'

and a cell's value solves

  xT(z) = s(z) g(z) + m(z) * sum over z' of T(z, z') xT(z')

-- shoot now, or move the ball somewhere worth more, until the possession
ends. A failed move has nowhere to go: T counts only completed moves out
of all tried, so failure costs what it should. A completed move is worth
xT(end) - xT(start); everything else 0.

Open play only: set pieces are kept out of style, and a corner's threat is
the coach's routine, not the taker's. Penalties and direct free kicks aren't
shots here either.

Transparent on purpose: a grid you can draw, a baseline VAEP must beat.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

NX, NY = 16, 12                     # Singh's grid: ~6.6 m x 5.7 m cells on a 105 x 68 pitch
MOVES = ("pass", "cross", "carry")
SHOTS = ("shot",)


def cells(x, y, nx: int = NX, ny: int = NY) -> np.ndarray:
    """Flat cell index of Opta (x, y), x toward the goal attacked."""
    cx = np.clip((np.asarray(x, dtype=float) / 100 * nx).astype(int), 0, nx - 1)
    cy = np.clip((np.asarray(y, dtype=float) / 100 * ny).astype(int), 0, ny - 1)
    return cy * nx + cx


@dataclass
class XT:
    grid: np.ndarray                # (ny, nx) value of each cell
    shot: np.ndarray                # s(z)
    goal: np.ndarray                # g(z)
    move: np.ndarray                # m(z)
    iterations: int
    n_actions: int

    def value(self, actions: pd.DataFrame) -> pd.Series:
        """xT added by each action: xT(end) - xT(start) for a completed open-play
        move, else 0."""
        flat = self.grid.ravel()
        ny, nx = self.grid.shape
        t = actions["type"].astype(str)
        ok = t.isin(MOVES) & (actions["result"].astype(str) == "success")
        start = cells(actions["x"], actions["y"], nx, ny)
        end = cells(actions["end_x"], actions["end_y"], nx, ny)
        v = flat[end] - flat[start]
        return pd.Series(np.where(ok, v, 0.0), index=actions.index, name="xt")


def fit(actions: pd.DataFrame, nx: int = NX, ny: int = NY, tol: float = 1e-6,
        max_iter: int = 200) -> XT:
    """Learn the grid from open-play actions (any number of seasons)."""
    t = actions["type"].astype(str)
    r = actions["result"].astype(str)
    is_move, is_shot = t.isin(MOVES), t.isin(SHOTS)
    start = cells(actions["x"], actions["y"], nx, ny)
    n = nx * ny

    shots = np.bincount(start[is_shot], minlength=n).astype(float)
    goals = np.bincount(start[is_shot & (r == "success")], minlength=n).astype(float)
    moves = np.bincount(start[is_move], minlength=n).astype(float)
    done = is_move & (r == "success")
    end = cells(actions.loc[done, "end_x"], actions.loc[done, "end_y"], nx, ny)
    trans = np.zeros((n, n))
    np.add.at(trans, (start[done], end), 1.0)

    total = shots + moves
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(total > 0, shots / total, 0.0)
        m = np.where(total > 0, moves / total, 0.0)
        g = np.where(shots > 0, goals / shots, 0.0)
        T = np.where(moves[:, None] > 0, trans / moves[:, None], 0.0)

    xt = np.zeros(n)
    for i in range(1, max_iter + 1):
        nxt = s * g + m * (T @ xt)
        if np.max(np.abs(nxt - xt)) < tol:
            xt = nxt
            break
        xt = nxt
    shape = (ny, nx)
    return XT(xt.reshape(shape), s.reshape(shape), g.reshape(shape), m.reshape(shape), i, int(len(actions)))
