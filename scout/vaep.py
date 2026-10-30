"""VAEP: what every action does to the chance of scoring and of conceding.

Decroos et al., "Actions Speak Louder than Goals" (2019), on the action
table (scout/actions.py). Where xT values only completed passes and
carries, VAEP values every action -- a tackle that ends a counter, a shot,
a pass given away in the own half -- with two models:

  P_scores(S)    the acting team scores within its next K actions
  P_concedes(S)  it concedes within the next K actions

given the game state S: the last three actions (type, result, body part,
where they started and ended, whose they were, how long ago) and the
context (period, clock, score). An action's value is

  ΔP_scores - ΔP_concedes

how much it moved those two chances from the state before it. When the
previous action was the other team's, its probabilities swap sides
(their scoring is our conceding); after a goal, or at the start of a half,
the state before is a kick-off, worth nothing.

Every action is seen from its own team's side: Opta already gives each
action its team's direction, and an earlier action by the other team is
mirrored into ours.

Gradient boosting (scikit-learn's HistGradientBoostingClassifier): it
takes categories as they are, copes with missing history at the start of a
half, and fits millions of rows in minutes -- no new dependency.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from scout.actions import BODYPARTS, RESULTS, TYPES

K = 10                         # the label's horizon, in actions (the paper's)
PREVIOUS = 3                   # actions in a game state: this one and the two before
SHOTS = ("shot", "shot_freekick", "shot_penalty")
GOAL_X, GOAL_Y = 100.0, 50.0
MX, MY = 1.05, 0.68            # Opta units to metres on a 105 x 68 pitch


def goals(actions: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(goal for the acting team, own goal: a goal for the other one)."""
    t, r = actions["type"].astype(str).to_numpy(), actions["result"].astype(str).to_numpy()
    return np.isin(t, SHOTS) & (r == "success"), r == "owngoal"


def lean(feats: pd.DataFrame) -> pd.DataFrame:
    """float32 for the numbers: half the memory (a season's game states are
    ~1 GB in float64), nothing the trees can see. The models are fitted on
    lean features, so predict on them too."""
    num = feats.select_dtypes("float64").columns
    feats[num] = feats[num].astype("float32")
    return feats


def labels(actions: pd.DataFrame, k: int = K) -> pd.DataFrame:
    """scores / concedes: does the acting team score / concede in this action or
    the next k-1 (same match and half)? `actions` in match order."""
    n = len(actions)
    goal, own = goals(actions)
    team = actions["team_id"].to_numpy()
    game, half = actions["game_id"].to_numpy(), actions["period"].to_numpy()
    scores = np.zeros(n, dtype=bool)
    concedes = np.zeros(n, dtype=bool)
    for j in range(min(k, n)):
        same = np.zeros(n, dtype=bool)
        same[: n - j] = (game[j:] == game[: n - j]) & (half[j:] == half[: n - j])
        g, o, mine = (np.zeros(n, dtype=bool) for _ in range(3))
        g[: n - j], o[: n - j] = goal[j:], own[j:]
        mine[: n - j] = team[j:] == team[: n - j]
        scores |= same & ((g & mine) | (o & ~mine))
        concedes |= same & ((g & ~mine) | (o & mine))
    return pd.DataFrame({"scores": scores, "concedes": concedes}, index=actions.index)


def _polar(x, y):
    dx, dy = (GOAL_X - x) * MX, (GOAL_Y - y) * MY
    return np.hypot(dx, dy), np.abs(np.arctan2(dy, dx))


def features(actions: pd.DataFrame, previous: int = PREVIOUS) -> pd.DataFrame:
    """The game state at each action, from its team's side. `actions` in match order."""
    a = actions.reset_index(drop=True)
    team = a["team_id"].to_numpy()
    out = {}
    for i in range(previous):
        prev = a.shift(i) if i else a
        # the history stops at the start of a match or half
        same_half = ((a["game_id"] == prev["game_id"]) & (a["period"] == prev["period"])).to_numpy()
        valid = same_half if i else np.ones(len(a), dtype=bool)
        ours = (prev["team_id"].to_numpy() == team)
        x, y = prev["x"].to_numpy(float), prev["y"].to_numpy(float)
        ex, ey = prev["end_x"].to_numpy(float), prev["end_y"].to_numpy(float)
        # an earlier action by the other team, mirrored into ours
        flip = ~ours
        x, y = np.where(flip, 100 - x, x), np.where(flip, 100 - y, y)
        ex, ey = np.where(flip, 100 - ex, ex), np.where(flip, 100 - ey, ey)
        sd, sa = _polar(x, y)
        ed, ea = _polar(ex, ey)
        cols = {
            "type": pd.Categorical(prev["type"].astype(str), categories=TYPES),
            "result": pd.Categorical(prev["result"].astype(str), categories=RESULTS),
            "bodypart": pd.Categorical(prev["bodypart"].astype(str), categories=BODYPARTS),
            "x": x, "y": y, "end_x": ex, "end_y": ey,
            "dx": (ex - x) * MX, "dy": (ey - y) * MY, "move": np.hypot((ex - x) * MX, (ey - y) * MY),
            "start_dist": sd, "start_angle": sa, "end_dist": ed, "end_angle": ea,
        }
        if i:
            cols["ours"] = ours.astype(float)
            cols["seconds_ago"] = (a["time_s"] - prev["time_s"]).to_numpy(float)
        for name, v in cols.items():
            if isinstance(v, pd.Categorical):
                v = v.copy()
                v[~valid] = np.nan
                out[f"{name}_a{i}"] = v
            else:
                out[f"{name}_a{i}"] = np.where(valid, v, np.nan)

    # Context: the half, the clock, the score before this action, from its team's side.
    goal, own = goals(a)
    home = a["home"].to_numpy()
    home_goal = (goal & home) | (own & ~home)
    away_goal = (goal & ~home) | (own & home)
    key = a["game_id"].to_numpy()
    hg = pd.Series(home_goal.astype(int)).groupby(key).cumsum().to_numpy() - home_goal
    ag = pd.Series(away_goal.astype(int)).groupby(key).cumsum().to_numpy() - away_goal
    gf, gc = np.where(home, hg, ag), np.where(home, ag, hg)
    out.update({"period": a["period"].to_numpy(float), "time_s": a["time_s"].to_numpy(float),
                "goals_for": gf.astype(float), "goals_against": gc.astype(float),
                "goal_diff": (gf - gc).astype(float)})
    return pd.DataFrame(out)


@dataclass
class Model:
    scores: object
    concedes: object
    columns: list[str]
    xg: object = None                  # P(goal | shot), for valuing shots at expectation

    def predict(self, feats: pd.DataFrame) -> pd.DataFrame:
        X = feats[self.columns]
        return pd.DataFrame({"p_scores": self.scores.predict_proba(X)[:, 1],
                             "p_concedes": self.concedes.predict_proba(X)[:, 1]}, index=feats.index)

    def expected(self, actions: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
        """For each shot, the probabilities after it at its expected outcome:
        xG x (if it scores) + (1 - xG) x (if it misses), with xG from this
        model's shot model. A shot's value then rewards taking it from where
        it was taken, not the finish -- its outcome alone is noise: split
        between odd and even matches, players' shot values correlate ~0."""
        shot = actions["type"].astype(str).isin(SHOTS).to_numpy()
        f = feats.loc[shot]
        xg = self.xg.predict_proba(f[xg_columns(self.columns)])[:, 1]
        out = {}
        for res in ("success", "fail"):
            g = f[self.columns].copy()
            g["result_a0"] = pd.Categorical([res] * len(g), categories=RESULTS)
            out[res] = self.predict(g)
        p = out["success"].mul(xg, axis=0) + out["fail"].mul(1 - xg, axis=0)
        return p.assign(xg=xg)


def xg_columns(columns: list[str]) -> list[str]:
    """The shot model sees the shot and what led to it -- never its result,
    and never the time since the actions before it. In 2023/24 and 2024/25
    WhoScored stamped a goal about a second later after the previous action
    than a miss (a 3 s gap before 19% of goals, 9.5% of misses; not so in
    2025/26), so timing gave the result away: trained on 2023/24, a shot
    model with it scored AUC 0.88 on 2024/25 and 0.72 on 2025/26, 50% too
    many goals. Without it: 0.79 and calibrated on 2025/26."""
    return [c for c in columns if c != "result_a0" and not c.startswith("seconds_ago")]


def fit(feats: pd.DataFrame, labs: pd.DataFrame, seed: int = 0, shots: pd.Series | None = None,
        **params) -> Model:
    """Two classifiers on the same game states, and -- given `shots`
    (shot_outcomes: goal or not, indexed by the shot rows) -- the shot model.
    Actions, features and labels share one RangeIndex, in match order. Early
    stopping holds out 5% of the training rows; the test season is never seen."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    settings = dict(max_iter=500, learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=200,
                    early_stopping=True, validation_fraction=0.05, n_iter_no_change=20,
                    categorical_features="from_dtype", random_state=seed)
    settings.update(params)
    # Conceding within K actions is rare (0.4% of actions): at the scoring
    # model's pace early stopping quit after 21 rounds. Slower and more
    # patient it runs ~200, AUC 0.79 -> 0.80 on 2025/26.
    slow = dict(learning_rate=0.03, min_samples_leaf=1000, n_iter_no_change=60, max_iter=1500)
    models = {}
    for target in ("scores", "concedes"):
        clf = HistGradientBoostingClassifier(**{**settings, **(slow if target == "concedes" and not params else {})})
        clf.fit(feats, labs[target].to_numpy())
        models[target] = clf
    model = Model(models["scores"], models["concedes"], list(feats.columns))
    if shots is not None:
        # xG: the shot's own features and the two actions before it, not its result
        xg = HistGradientBoostingClassifier(**{**settings, "min_samples_leaf": 50})
        xg.fit(feats.loc[shots.index, xg_columns(model.columns)], shots.to_numpy())
        model.xg = xg
    return model


def shot_outcomes(actions: pd.DataFrame) -> pd.Series:
    """Goal or not, for the shot rows: the shot model's target (penalties and
    direct free kicks included -- each has its own type, so its own rate)."""
    shot = actions["type"].astype(str).isin(SHOTS)
    return (actions.loc[shot, "result"].astype(str) == "success")


def values(actions: pd.DataFrame, probs: pd.DataFrame, expected: pd.DataFrame | None = None) -> pd.DataFrame:
    """offensive (ΔP_scores), defensive (-ΔP_concedes) and their sum, per action.
    `actions` and `probs` aligned, in match order. `expected` (Model.expected)
    values each shot at its expected outcome; the next action still starts from
    what actually happened."""
    a = actions.reset_index(drop=True)
    p = probs.reset_index(drop=True)
    prev = a.shift(1)
    same_team = (prev["team_id"] == a["team_id"]).to_numpy()
    ps, pc = p["p_scores"].to_numpy(), p["p_concedes"].to_numpy()
    prev_s = np.where(same_team, np.roll(ps, 1), np.roll(pc, 1))
    prev_c = np.where(same_team, np.roll(pc, 1), np.roll(ps, 1))
    # a kick-off follows a goal, and a half starts from nothing
    goal, own = goals(a)
    after_goal = np.roll(goal | own, 1)
    new_half = ~((prev["game_id"] == a["game_id"]) & (prev["period"] == a["period"])).to_numpy()
    reset = after_goal | new_half
    prev_s, prev_c = np.where(reset, 0.0, prev_s), np.where(reset, 0.0, prev_c)
    if expected is not None:
        pos = actions.index.get_indexer(expected.index)
        ps, pc = ps.copy(), pc.copy()
        ps[pos], pc[pos] = expected["p_scores"].to_numpy(), expected["p_concedes"].to_numpy()
    off, dfn = ps - prev_s, -(pc - prev_c)
    return pd.DataFrame({"offensive": off, "defensive": dfn, "vaep": off + dfn}, index=actions.index)
