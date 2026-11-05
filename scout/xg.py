"""Our own expected goals and expected assists, from the shots table
(scout/shots.py) -- to stand in for Understat's, which covers only the top
five leagues.

xG: the chance a shot scores, from what's known before it's struck --
distance and angle, body part, situation, first touch or volley, individual
play, and the pass that set it up (its type, and where it started relative
to the shot, so a cut-back differs from a through ball). Gradient boosting
(scikit-learn, categories native), trained on past seasons. Penalties get
one rate, the training seasons' conversion: what varies between them is the
taker's finishing, not the chance.

xA: each assisted shot's xG, credited to the passer Opta links it to.
Per player per match, in Understat's terms so the two can be swapped:
np_xg and np_shots (penalties out), pen_xg, and xa_open / xa_sp -- xA from
open play (regular play and fast breaks) and from set pieces.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from scout.shots import ASSIST_TYPES, BODY, OPEN_PLAY, SITUATIONS

CATEGORIES = {"body": BODY, "situation": list(SITUATIONS.values()), "assist_type": ASSIST_TYPES}
FEATURES = ["distance", "angle", "x", "y_off", "body", "situation", "first_touch", "volley",
            "individual_play", "assist_type", "assist_dx", "assist_y_off"]


def features(shots: pd.DataFrame) -> pd.DataFrame:
    s = shots
    out = pd.DataFrame({
        "distance": s["distance"].astype(float), "angle": s["angle"].astype(float),
        "x": s["x"].astype(float), "y_off": (s["y"].astype(float) - 50).abs(),
        "first_touch": s["first_touch"].astype(float), "volley": s["volley"].astype(float),
        "individual_play": s["individual_play"].astype(float),
        # where the assist started relative to the shot: behind it (a through ball, > 0 gap)
        # or level with or beyond it (a cut-back, <= 0); missing when unassisted
        "assist_dx": s["x"].astype(float) - s["assist_x"].astype(float),
        "assist_y_off": (s["assist_y"].astype(float) - 50).abs(),
    }, index=s.index)
    for col, cats in CATEGORIES.items():
        out[col] = pd.Categorical(s[col].astype(str), categories=cats)
    return out[FEATURES]


@dataclass
class XG:
    model: object
    penalty: float                     # every penalty's xG: the training seasons' rate
    columns: list[str]

    def predict(self, shots: pd.DataFrame) -> np.ndarray:
        xg = self.model.predict_proba(features(shots)[self.columns])[:, 1]
        return np.where(shots["situation"].astype(str) == "penalty", self.penalty, xg)


def fit(shots: pd.DataFrame, columns: list[str] = FEATURES, seed: int = 0, **params) -> XG:
    """Train on non-penalty shots (any number of seasons)."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    pen = shots["situation"].astype(str) == "penalty"
    settings = dict(max_iter=600, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=80,
                    l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                    n_iter_no_change=30, categorical_features="from_dtype", random_state=seed)
    settings.update(params)
    clf = HistGradientBoostingClassifier(**settings)
    train = shots[~pen]
    clf.fit(features(train)[columns], train["goal"].to_numpy())
    rate = float(shots.loc[pen, "goal"].mean()) if pen.any() else 0.76
    return XG(clf, rate, list(columns))


def player_matches(shots: pd.DataFrame, xg: np.ndarray) -> pd.DataFrame:
    """Per (game, player): np_xg, np_shots, pen_xg as the shooter; xa_open and
    xa_sp as the passer who set the shot up. Penalties carry no xA."""
    s = shots.assign(xg=xg)
    pen = s["situation"].astype(str) == "penalty"
    shooter = pd.DataFrame({"game_id": s["game_id"], "player_id": s["player_id"],
                            "np_xg": np.where(pen, 0.0, s["xg"]), "np_shots": (~pen).astype(int),
                            "pen_xg": np.where(pen, s["xg"], 0.0)})
    a = s[s["assister_id"].notna() & ~pen]
    open_play = a["situation"].astype(str).isin(OPEN_PLAY)
    passer = pd.DataFrame({"game_id": a["game_id"], "player_id": a["assister_id"].astype("int64"),
                           "xa_open": np.where(open_play, a["xg"], 0.0),
                           "xa_sp": np.where(open_play, 0.0, a["xg"])})
    out = pd.concat([shooter, passer], ignore_index=True).fillna(0.0)
    out = out.groupby(["game_id", "player_id"], as_index=False).sum()
    out["np_shots"] = out["np_shots"].astype(int)
    return out[["game_id", "player_id", "np_xg", "np_shots", "pen_xg", "xa_open", "xa_sp"]]
