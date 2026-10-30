"""Every on-ball action of a match, in order: the input to action values.

xT and VAEP (scout/vaep.py, to come) value what a player does with the
ball by how it changes his team's chance of scoring. They need the match
as a sequence of actions -- what, where, by whom, how it ended -- not the
per-player counts the style index sums. This builds that sequence from the
same cached WhoScored JSON, in the shape of SPADL (Decroos et al., 2019):
one row per action, a small fixed vocabulary of types, start and end
coordinates, a result and a body part.

Why not socceraction, which does this: its latest release (1.4.2) pins
pandas<2, numpy<2 and lxml<5 and won't install beside this stack. The
mapping below follows SPADL's for Opta where it can, and says where it
doesn't.

Coordinates stay in Opta's 0-100, each action from its own team's view (x
toward the goal it attacks), as the rest of the project uses them.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scout.source_whoscored import NoEventData

# The vocabulary. Set pieces are kept apart from open play, as in SPADL.
TYPES = ["pass", "cross", "throw_in", "freekick_short", "freekick_crossed", "corner_short",
         "corner_crossed", "goalkick", "carry", "take_on", "shot", "shot_freekick", "shot_penalty",
         "tackle", "interception", "clearance", "foul", "bad_touch", "save", "keeper_claim",
         "keeper_punch", "keeper_pick_up"]
RESULTS = ["fail", "success", "offside", "owngoal"]
BODYPARTS = ["foot", "head", "other"]
SHOT_TYPES = {"Goal", "SavedShot", "MissedShots", "ShotOnPost"}
# Opta gives every shot one situation: RegularPlay, FastBreak, FromCorner,
# SetPiece, ThrowinSetPiece, DirectFreekick or Penalty. The last two are
# types of their own; these three mark a shot from a set-piece phase.
SET_PIECE_SHOTS = {"FromCorner", "SetPiece", "ThrowinSetPiece"}
KEEPER = {"Save": "save", "Smother": "save", "Claim": "keeper_claim", "Punch": "keeper_punch",
          "KeeperPickup": "keeper_pick_up", "KeeperSweeper": "clearance"}
SIMPLE = {"TakeOn": "take_on", "Tackle": "tackle", "Interception": "interception",
          "Clearance": "clearance"}
# Not actions: duels and recoveries (the action that follows carries the ball),
# a foul's fouled side, bookkeeping. BallRecovery, Aerial, Challenge,
# Dispossessed, BlockedPass, CornerAwarded, OffsideGiven/Provoked, Card,
# SubstitutionOn/Off, FormationSet/Change, Start, End, Error, ...

# A carry is inferred between two actions of the same team when the ball
# moved without an event: the next action starts away from where the last
# ended. SPADL's limits, in metres on a 105 x 68 pitch.
CARRY_MIN_M, CARRY_MAX_M, CARRY_MAX_S = 3.0, 60.0, 10.0
PITCH_X, PITCH_Y = 105.0, 68.0


def _type(e: dict, q: dict) -> str | None:
    t = (e.get("type") or {}).get("displayName")
    outcome = (e.get("outcomeType") or {}).get("displayName")
    if t in ("Pass", "OffsidePass"):
        cross = "Cross" in q
        if "CornerTaken" in q:
            return "corner_crossed" if cross else "corner_short"
        if "FreekickTaken" in q:
            return "freekick_crossed" if cross else "freekick_short"
        if "ThrowIn" in q:
            return "throw_in"
        if "GoalKick" in q:
            return "goalkick"
        return "cross" if cross else "pass"
    if t in SHOT_TYPES:
        if t == "Goal" and "OwnGoal" in q:
            return "bad_touch"                    # SPADL: an own goal is a bad touch, result owngoal
        if "Penalty" in q:
            return "shot_penalty"
        return "shot_freekick" if "DirectFreekick" in q else "shot"
    if t == "Foul":
        return "foul" if outcome == "Unsuccessful" else None    # the fouler, not the fouled
    if t == "BallTouch":
        return "bad_touch" if outcome == "Unsuccessful" else None
    return SIMPLE.get(t) or KEEPER.get(t)


def _result(e: dict, q: dict, kind: str) -> str:
    t = (e.get("type") or {}).get("displayName")
    if t == "Goal" and "OwnGoal" in q:
        return "owngoal"
    if t == "OffsidePass":
        return "offside"
    if kind.startswith("shot"):
        return "success" if t == "Goal" else "fail"
    if kind in ("foul", "bad_touch"):
        return "fail"
    return "success" if (e.get("outcomeType") or {}).get("displayName") == "Successful" else "fail"


def _bodypart(q: dict) -> str:
    if "Head" in q or "HeadPass" in q:
        return "head"
    if "OtherBodyPart" in q:
        return "other"
    return "foot"


def match_actions(path: str | Path) -> pd.DataFrame:
    """One match's actions, in order, carries inferred."""
    raw = json.loads(Path(path).read_text())
    if raw is None:
        raise NoEventData(f"WhoScored has no event data for match {Path(path).stem}")
    stem = Path(path).stem
    game_id = int(stem) if stem.isdigit() else stem     # cached files are named by WhoScored's game id
    home = (raw.get("home") or {}).get("teamId")
    rows = []
    for order, e in enumerate(raw.get("events", [])):
        q = {qual["type"]["displayName"]: qual.get("value") for qual in (e.get("qualifiers") or [])}
        kind = _type(e, q)
        if kind is None or e.get("playerId") is None:
            continue
        period = (e.get("period") or {}).get("value")
        if period not in (1, 2, 3, 4):              # no shootouts (5) or pre/post-match (14, 16)
            continue
        x, y = e.get("x"), e.get("y")
        end_x, end_y = e.get("endX"), e.get("endY")
        if kind.startswith("shot") or kind == "bad_touch" and _result(e, q, kind) == "owngoal":
            end_x, end_y = 100.0, 50.0             # SPADL: a shot ends at the goal it aims for
        rows.append({"game_id": game_id, "order": order, "period": period,
                     "time_s": 60 * (e.get("minute") or 0) + (e.get("second") or 0),
                     "team_id": e.get("teamId"), "player_id": e.get("playerId"),
                     "home": e.get("teamId") == home, "type": kind, "result": _result(e, q, kind),
                     "bodypart": _bodypart(q), "set_piece": kind == "shot" and bool(SET_PIECE_SHOTS & q.keys()),
                     "x": x, "y": y,
                     "end_x": x if end_x is None else end_x, "end_y": y if end_y is None else end_y})
    actions = pd.DataFrame(rows)
    if actions.empty:
        return actions
    # The JSON is in order within a period; sort on the clock, keeping it for ties.
    actions = actions.sort_values(["period", "time_s", "order"], kind="stable").reset_index(drop=True)
    return add_carries(actions)


def add_carries(actions: pd.DataFrame) -> pd.DataFrame:
    """Insert a carry wherever the same team's next action starts away from
    where its last one ended, in the same period and soon after (SPADL)."""
    a, b = actions.iloc[:-1].reset_index(drop=True), actions.iloc[1:].reset_index(drop=True)
    dx = (b["x"] - a["end_x"]) * PITCH_X / 100
    dy = (b["y"] - a["end_y"]) * PITCH_Y / 100
    dist = np.hypot(dx, dy)
    gap = b["time_s"] - a["time_s"]
    keep = ((a["team_id"] == b["team_id"]) & (a["period"] == b["period"])
            & (dist >= CARRY_MIN_M) & (dist <= CARRY_MAX_M) & (gap <= CARRY_MAX_S)
            & ~a["type"].isin(["shot", "shot_freekick", "shot_penalty", "foul"])
            & (a["result"] != "offside"))
    carries = pd.DataFrame({
        "game_id": b["game_id"], "order": b["order"] - 0.5, "period": b["period"],
        "time_s": (a["time_s"] + b["time_s"]) / 2, "team_id": b["team_id"],
        "player_id": b["player_id"], "home": b["home"], "type": "carry", "result": "success",
        "bodypart": "foot", "set_piece": False, "x": a["end_x"], "y": a["end_y"],
        "end_x": b["x"], "end_y": b["y"],
    })[keep.to_numpy()]
    out = pd.concat([actions, carries], ignore_index=True)
    out = out.sort_values(["period", "order"], kind="stable").reset_index(drop=True)
    out["action_id"] = np.arange(len(out))
    for col, cats in (("type", TYPES), ("result", RESULTS), ("bodypart", BODYPARTS)):
        out[col] = pd.Categorical(out[col], categories=cats)
    return out.drop(columns="order")


def counts(actions: pd.DataFrame) -> pd.DataFrame:
    """Per (game, player) counts the style pipeline also makes -- so the two
    can be checked against each other (scripts/build_actions.py)."""
    # Player 0 is WhoScored's unidentified player: kept in the sequence, but
    # no line-up holds him, so the style pipeline has no row for him.
    actions = actions[actions["player_id"] != 0]
    t, r = actions["type"].astype(str), actions["result"].astype(str)
    flags = pd.DataFrame({
        "game_id": actions["game_id"], "player_id": actions["player_id"],
        # open-play passes, offside ones apart: aggregate_match's open_pass counts type Pass only
        "passes": t.isin(["pass", "cross"]) & (r != "offside"),
        "shots": t.isin(["shot", "shot_freekick", "shot_penalty"]),
        "take_ons": t == "take_on", "tackles": t == "tackle",
        "interceptions": t == "interception", "fouls": t == "foul",
    })
    return flags.groupby(["game_id", "player_id"]).sum().astype(int)
