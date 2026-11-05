"""Every shot of a match: what an xG model can know before it's struck, and
who set it up. The input to our own xG and xA (scout/xg.py), which free the
engine from Understat -- and so from the five leagues Understat covers.

From the same cached WhoScored JSON as everything else. Per shot: where it
was taken (distance and the angle the goal mouth presents, in metres on a
105 x 68 pitch), the body part, the situation Opta gives every shot
(regular play, fast break, corner, set piece, throw-in, direct free kick,
penalty), first touch, volley, individual play, and the pass that set it up.
Opta links an assisted shot to that pass (qualifier RelatedEventId, an
eventId numbered within the shooting team): its passer gets the xA, and its
type (cross, through ball, cut back...) and where it started describe the
chance. Nothing that happens after the ball is struck is kept as a
feature -- where it went, whether it was blocked -- since that would tell a
model the answer. Opta's BigChance flag is kept for comparison only: an
analyst's call, made knowing how it ended.

Own goals aren't shots (scout/source_whoscored.py counts them out too).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scout.source_whoscored import NoEventData
from scout.touchmap import EVENTS_DIR

PITCH_X, PITCH_Y = 105.0, 68.0
POST = 3.66 / PITCH_Y * 100          # half the goal's width, in Opta's y units
# Opta's pattern of play: exactly one on every shot.
SITUATIONS = {"RegularPlay": "open_play", "FastBreak": "fast_break", "FromCorner": "corner",
              "SetPiece": "set_piece", "ThrowinSetPiece": "throw_in", "DirectFreekick": "direct_fk",
              "Penalty": "penalty"}
OPEN_PLAY = ("open_play", "fast_break")      # Understat's OpenPlay, for open-play xA
# The assisting pass's type, first match wins: a set-piece delivery, then what kind of ball.
ASSISTS = [("CornerTaken", "corner"), ("FreekickTaken", "free_kick"), ("ThrowIn", "throw_in"),
           ("Throughball", "through_ball"), ("Cross", "cross"), ("LayOff", "layoff"),
           ("HeadPass", "head"), ("Chipped", "chipped"), ("Longball", "long")]
ASSIST_TYPES = ["none", "pass"] + [t for _, t in ASSISTS]
BODY = ["foot", "head", "other"]


def geometry(x, y) -> tuple[np.ndarray, np.ndarray]:
    """(distance to the goal's centre, angle between the posts), metres and radians."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    dx = (100 - x) * PITCH_X / 100
    left, right = (y - (50 - POST)) * PITCH_Y / 100, (y - (50 + POST)) * PITCH_Y / 100
    dist = np.hypot(dx, (y - 50) * PITCH_Y / 100)
    angle = np.abs(np.arctan2(right, dx) - np.arctan2(left, dx))
    return dist, angle


def match_shots(path: str | Path) -> pd.DataFrame:
    """One match's shots, in order."""
    raw = json.loads(Path(path).read_text())
    if raw is None:
        raise NoEventData(f"WhoScored has no event data for match {Path(path).stem}")
    stem = Path(path).stem
    game_id = int(stem) if stem.isdigit() else stem
    events = raw.get("events", [])
    by_id = {(e.get("teamId"), e.get("eventId")): e for e in events}
    rows = []
    for e in events:
        if not e.get("isShot") or e.get("playerId") is None:
            continue
        q = {qual["type"]["displayName"]: qual.get("value") for qual in (e.get("qualifiers") or [])}
        period = (e.get("period") or {}).get("value")
        if "OwnGoal" in q or period not in (1, 2, 3, 4):
            continue
        situation = next((v for k, v in SITUATIONS.items() if k in q), "open_play")
        body = "head" if "Head" in q else "other" if "OtherBodyPart" in q else "foot"
        assister, kind, ax, ay = None, "none", np.nan, np.nan
        related = q.get("RelatedEventId")
        if related is not None:
            p = by_id.get((e.get("teamId"), int(related)))
            if p and p["type"]["displayName"] == "Pass" and p.get("playerId") not in (None, e.get("playerId")):
                pq = {qual["type"]["displayName"] for qual in (p.get("qualifiers") or [])}
                assister, ax, ay = p["playerId"], p.get("x"), p.get("y")
                kind = next((t for k, t in ASSISTS if k in pq), "pass")
        rows.append({
            "game_id": game_id, "period": period, "minute": e.get("minute"), "second": e.get("second") or 0,
            "team_id": e.get("teamId"), "player_id": e.get("playerId"), "x": e.get("x"), "y": e.get("y"),
            "body": body, "situation": situation, "first_touch": "FirstTouch" in q, "volley": "Volley" in q,
            "individual_play": "IndividualPlay" in q, "big_chance": "BigChance" in q,
            "assister_id": assister, "assist_type": kind, "assist_x": ax, "assist_y": ay,
            "goal": bool(e.get("isGoal")),
        })
    shots = pd.DataFrame(rows)
    if shots.empty:
        return shots
    shots["distance"], shots["angle"] = geometry(shots["x"], shots["y"])
    shots["assister_id"] = shots["assister_id"].astype("Int64")
    return shots


def season(season: str) -> pd.DataFrame:
    """Every cached match's shots for a season, with its league."""
    parts = []
    for league_dir in sorted(EVENTS_DIR.glob(f"*_{season}")):
        for f in sorted(league_dir.glob("*.json")):
            try:
                s = match_shots(f)
            except NoEventData:
                continue
            if not s.empty:
                parts.append(s.assign(league=league_dir.name.rsplit("_", 1)[0]))
    return pd.concat(parts, ignore_index=True)
