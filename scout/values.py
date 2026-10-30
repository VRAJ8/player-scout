"""On-ball value for the site: attacking VAEP in open play, per 90 within role.

Attacking VAEP (scout/vaep.py) is how much each action moved his team's
chance of scoring within its next 10 actions, net of the ball he gives
away, with shots at their expected outcome. Summed per player per match
(scripts/build_values.py -> data/processed/values_<season>.parquet), then
per 90 over the season view's window, the same matches as its list, as a
percentile within his role.

Chosen over xT by a side-by-side eye test (30 Oct 2026,
scripts/value_eye_test.py): xT scores a lost ball 0 and ignores shots, so
its best strikers were carriers and Kane sat 59th. Over a whole season
VAEP holds up as well as xT (split-half 0.40-0.74), not over 15 matches,
so it uses the season window only. It can't see runs without the ball: a
tap-in's credit goes to the pass, so box strikers rate low (Lewandowski
1st in 2025/26, npxG + xA 96th) -- the page says to read a striker's
beside his npxG. The defensive half isn't shown: its split-half is ~0.

Open play, like style: restarts (corners, free kicks, throw-ins, goal
kicks, penalties) are left out, and so are shots Opta places in a
set-piece phase -- they moved centre-backs most (Gabriel 89th -> 75th).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scout import vaep
from scout.actions import TYPES
from scout.config import DATA_PROCESSED
from scout.features_events import window_matches
from scout.quality import DataQualityError

# Trained on 2023/24-2024/25 and judged on 2025/26, a season it never saw
# (scripts/vaep_report.py): every action the site values comes after the
# seasons it learned from.
MODEL = DATA_PROCESSED / "models" / "vaep_2324_2425.joblib"
RESTARTS = ("corner_crossed", "corner_short", "freekick_crossed", "freekick_short", "shot_freekick",
            "shot_penalty", "throw_in", "goalkick")
# Every open-play action is in exactly one part, so the parts sum to the total.
PARTS = {
    "passing": ("pass", "cross"),
    "carrying": ("carry", "take_on"),
    "shooting": ("shot",),
    "winning": ("tackle", "interception", "clearance", "save", "keeper_claim", "keeper_punch",
                "keeper_pick_up"),
    "losing": ("bad_touch", "foul"),
}
assert sorted(sum(PARTS.values(), RESTARTS)) == sorted(TYPES)


def load_model(path=MODEL):
    import joblib

    if not path.exists():
        raise DataQualityError(f"[quality] no VAEP model at {path}. Run: python scripts/vaep_report.py")
    return joblib.load(path)


def match_values(actions: pd.DataFrame, model) -> pd.DataFrame:
    """Per (game, player): attacking VAEP in open play, in total ("vaep") and
    by part. `actions` is an action table in match order (scout/actions.py)."""
    a = actions.reset_index(drop=True)
    feats = vaep.lean(vaep.features(a))
    v = vaep.values(a, model.predict(feats), model.expected(a, feats))["offensive"].to_numpy()
    t = a["type"].astype(str)
    open_play = ~t.isin(RESTARTS) & ~a["set_piece"].astype(bool)
    out = pd.DataFrame({"game_id": a["game_id"], "player_id": a["player_id"]})
    for part, types in PARTS.items():
        out[part] = np.where(open_play & t.isin(types), v, 0.0)
    out["vaep"] = out[list(PARTS)].sum(axis=1)
    return out.groupby(["game_id", "player_id"], as_index=False).sum()


def load() -> pd.DataFrame:
    """Every season's values (data/processed/values_<season>.parquet)."""
    paths = sorted(DATA_PROCESSED.glob("values_*.parquet"))
    if not paths:
        raise DataQualityError("[quality] no action values. Run: python scripts/build_values.py --season 2627")
    return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)


def window_values(matches: pd.DataFrame, values: pd.DataFrame, last_n: int,
                  players: pd.DataFrame) -> pd.DataFrame:
    """For each of `players` (player_id, role): minutes and value per 90 over
    his last `last_n` matches -- window_matches, the rows his features are
    summed over -- and its percentile within his role among them.

    A player-match with no on-ball action adds 0; a window match with no
    values at all means the values are behind the matches, and stops."""
    w = window_matches(matches, last_n)
    w = w[w["player_id"].isin(players["player_id"])][["game_id", "player_id", "minutes"]]
    missing = set(w["game_id"]) - set(values["game_id"])
    if missing:
        raise DataQualityError(
            f"[quality] {len(missing)} match(es) in the season window have no action values "
            f"(e.g. {sorted(missing)[:3]}). Run: python scripts/build_actions.py --season <season> "
            "&& python scripts/build_values.py --season <season>")
    cols = list(PARTS) + ["vaep"]
    w = w.merge(values, on=["game_id", "player_id"], how="left").fillna({c: 0.0 for c in cols})
    tot = players.set_index("player_id")[["role"]].join(w.groupby("player_id")[["minutes"] + cols].sum(),
                                                         how="inner")
    for c in cols:
        tot[c + "90"] = tot[c] / tot["minutes"] * 90          # summed, then divided once
    tot["pct"] = tot.groupby("role")["vaep90"].rank(pct=True)
    return tot.reset_index()
