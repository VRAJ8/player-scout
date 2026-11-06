"""Build player features from WhoScored (Opta) event streams.

This is the replacement for FBref's aggregate tables, and it is a better
foundation than they were: instead of accepting someone's definition of a
"progressive pass", we compute it from the coordinates of every pass. When
a provider changes its mind about a metric, nothing here moves.

Opta's pitch is 0-100 in both axes. x runs toward the opponent's goal, so
x=0 is a team's own goal line and x=100 the opponent's. y=50 is the centre
of the pitch.

Events carry a `type` (Pass, Tackle, TakeOn, Aerial, ...), an
`outcomeType` (Successful / Unsuccessful), start coordinates, end
coordinates for passes, and a list of `qualifiers` -- which is where Opta
records that a pass was a cross, a long ball, a through ball, or the
key pass that set up a shot.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Pitch geography, in Opta's 0-100 coordinates.
DEF_THIRD, ATT_THIRD = 100 / 3, 200 / 3
BOX_X, BOX_Y_LO, BOX_Y_HI = 83.0, 21.1, 78.9

# A pass counts as progressive if it carries the ball at least this far
# toward the opponent's goal. 10 units of a 105m pitch is ~10.5m.
PROGRESSIVE_GAIN = 10.0


def _in_box(x: float, y: float) -> bool:
    return x >= BOX_X and BOX_Y_LO <= y <= BOX_Y_HI


class NoEventData(ValueError):
    """WhoScored has no event data for this match."""


class NotFinished(ValueError):
    """The match wasn't over when its page was fetched: in progress, or
    abandoned and still to be finished."""


# statusCode once a match is over: 5,650 of 5,651 cached feeds. `elapsed` says
# the same in the language the page came in ("FT", "F", "MS", "Fim").
FINISHED = 6

# Opta's period for a penalty shootout. Each kick is logged as the taker's shot,
# and a goal if it went in. scout/shots.py and scout/actions.py have always left
# them out; the top five have no knockout matches, so this reader never met one.
SHOOTOUT = 5

# Feeds WhoScored lists as finished that hold next to nothing. Like a match
# Opta didn't cover, they're unavailable: no rows, rather than a 90-minute
# match with no events in it.
BROKEN_FEEDS = {
    1834391: "Holstein Kiel-Bochum, 9 Feb 2025 (2-2): the feed stops a minute after kickoff, "
             "22 events all in minute 0; Understat has no data for it either",
}

# Matches abandoned for good that WhoScored lists as finished. Their feeds
# hold the minutes played and the minutes say how few, so they stay; the
# pipeline's check for partial feeds (pipeline/checks.py) lets them through.
ABANDONED = {
    1824906: "Montpellier-Saint-Etienne, 16 Mar 2025: stopped at 59' (0-2) after flares "
             "from the stands, not restarted",
    1911525: "Nantes-Toulouse, 17 May 2026: stopped at 21' (0-0) by a pitch invasion, "
             "not restarted",
}


def load_match(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read one cached WhoScored match into (events, players)."""
    raw = json.loads(Path(path).read_text())
    stem = Path(path).stem
    if raw is None:
        # A match Opta didn't cover (Rennes-Metz, 13 Aug 2023, "matchIsOpta":
        # false) has no match centre; soccerdata caches the answer as null.
        raise NoEventData(f"WhoScored has no event data for match {stem}")
    if stem.isdigit() and int(stem) in BROKEN_FEEDS:
        raise NoEventData(f"WhoScored's feed for match {stem} is broken: {BROKEN_FEEDS[int(stem)]}")
    if raw.get("statusCode") != FINISHED:
        # A page read before the end is a snapshot, and soccerdata serves a
        # cached page forever: Sassuolo-Lazio (27 Oct 2026) was cached at 68'
        # by a refresh retried during the match.
        raise NotFinished(f"match {stem} wasn't finished when fetched "
                          f"(statusCode {raw.get('statusCode')}, {raw.get('elapsed')!r})")

    rows = []
    for e in raw.get("events", []):
        if (e.get("period") or {}).get("value") == SHOOTOUT:
            continue
        q = {
            qual["type"]["displayName"]: qual.get("value")
            for qual in (e.get("qualifiers") or [])
        }
        rows.append(
            {
                "player_id": e.get("playerId"),
                "team_id": e.get("teamId"),
                "minute": e.get("minute"),
                "type": (e.get("type") or {}).get("displayName"),
                "outcome": (e.get("outcomeType") or {}).get("displayName"),
                "x": e.get("x"),
                "y": e.get("y"),
                "end_x": e.get("endX"),
                "end_y": e.get("endY"),
                "is_touch": bool(e.get("isTouch")),
                "is_shot": bool(e.get("isShot")),
                "is_goal": bool(e.get("isGoal")),
                "q_cross": "Cross" in q,
                "q_longball": "Longball" in q,
                "q_throughball": "Throughball" in q,  # Opta's casing, not ThroughBall
                "q_keypass": "KeyPass" in q,
                "q_shotassist": "ShotAssist" in q,
                "q_bigchance_created": "BigChanceCreated" in q,
                "q_corner": "CornerTaken" in q,
                "q_freekick": "FreekickTaken" in q,
                "q_throwin": "ThrowIn" in q,
                "q_goalkick": "GoalKick" in q,
                "q_directfk": "DirectFreekick" in q,
                # WhoScored marks an own goal isShot and isGoal, by the defender who scored it
                "q_owngoal": "OwnGoal" in q,
                "q_head": "Head" in q or "HeadPass" in q,
                "length": pd.to_numeric(q.get("Length"), errors="coerce"),
            }
        )
    events = pd.DataFrame(rows)

    max_minute = raw.get("maxMinute", 90) or 90
    players = []
    for side in ("home", "away"):
        team = raw.get(side) or {}
        for p in team.get("players", []):
            on = p.get("subbedInExpandedMinute")
            off = p.get("subbedOutExpandedMinute")
            started = bool(p.get("isFirstEleven"))
            if not started and on is None:
                continue  # unused substitute
            start_min = 0 if started else on
            end_min = off if off is not None else max_minute
            players.append(
                {
                    "player_id": p.get("playerId"),
                    "player": p.get("name"),
                    "team": team.get("name"),
                    "team_id": team.get("teamId"),
                    "position": p.get("position"),
                    "age": p.get("age"),
                    "minutes": max(float(end_min) - float(start_min), 0.0),
                }
            )
    return events, pd.DataFrame(players)


def aggregate_match(events: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """One row per player for this match, with raw event counts.

    Counts, not rates -- per-90 conversion happens after the rolling window
    sums them, so a player's 12-minute cameo and his 90-minute start
    combine correctly.
    """
    ev = events[events["player_id"].notna()].copy()
    if ev.empty:
        return players.assign(**{})

    is_pass = ev["type"].eq("Pass")
    ok = ev["outcome"].eq("Successful")
    touch = ev["is_touch"]

    # Open play only: set pieces describe a role, not a passing style, so they
    # stay out of the passing and creation counts. Crosses were 29% corners
    # and free kicks, key passes 14%, so a regular taker was credited with
    # his duty four times over.
    dead = ev["q_corner"] | ev["q_freekick"] | ev["q_throwin"] | ev["q_goalkick"]
    open_pass = is_pass & ~dead
    # Deliveries, not restarts: 88% of free-kick passes are taken in a team's
    # own or middle third, which only says who restarts after a foul.
    delivery = is_pass & (ev["q_corner"] | (ev["q_freekick"] & (ev["x"] >= ATT_THIRD)))

    forward_gain = ev["end_x"] - ev["x"]
    ends_in_box = ev.apply(
        lambda r: _in_box(r["end_x"], r["end_y"])
        if pd.notna(r["end_x"]) and pd.notna(r["end_y"]) else False,
        axis=1,
    )
    starts_in_box = ev.apply(
        lambda r: _in_box(r["x"], r["y"]) if pd.notna(r["x"]) and pd.notna(r["y"]) else False,
        axis=1,
    )

    flags = {
        # --- passing ---
        "passes": open_pass,
        "passes_ok": open_pass & ok,
        "passes_long": open_pass & ev["q_longball"],
        "passes_head": open_pass & ev["q_head"],
        "prog_passes": open_pass & ok & (forward_gain >= PROGRESSIVE_GAIN),
        "passes_final_third": open_pass & ok & (ev["x"] < ATT_THIRD) & (ev["end_x"] >= ATT_THIRD),
        "passes_into_box": open_pass & ok & ends_in_box & ~starts_in_box,
        "crosses": open_pass & ev["q_cross"],
        "through_balls": open_pass & ev["q_throughball"],
        "key_passes": open_pass & ev["q_keypass"],
        "shot_assists": open_pass & ev["q_shotassist"],
        "big_chances_created": ev["q_bigchance_created"] & ~dead,
        # --- set pieces: not style features, see scout/set_pieces.py ---
        "set_pieces": delivery,
        "sp_chances": delivery & ev["q_keypass"],
        "sp_big_chances": delivery & ev["q_bigchance_created"],
        "fk_shots": ev["is_shot"] & ev["q_directfk"],
        "fk_goals": ev["is_goal"] & ev["q_directfk"],
        # --- carrying / duels ---
        "take_ons": ev["type"].eq("TakeOn"),
        "take_ons_won": ev["type"].eq("TakeOn") & ok,
        "dispossessed": ev["type"].eq("Dispossessed"),
        "aerials": ev["type"].eq("Aerial"),
        "aerials_won": ev["type"].eq("Aerial") & ok,
        # --- defending ---
        "tackles": ev["type"].eq("Tackle"),
        "tackles_won": ev["type"].eq("Tackle") & ok,
        "interceptions": ev["type"].eq("Interception"),
        "clearances": ev["type"].eq("Clearance"),
        "blocked_passes": ev["type"].eq("BlockedPass"),
        "recoveries": ev["type"].eq("BallRecovery"),
        "dribbled_past": ev["type"].eq("Challenge"),
        "fouls": ev["type"].eq("Foul") & ~ok,
        "fouled": ev["type"].eq("Foul") & ok,
        # --- touches & shooting ---
        "touches": touch,
        "touches_def_third": touch & (ev["x"] < DEF_THIRD),
        "touches_mid_third": touch & ev["x"].between(DEF_THIRD, ATT_THIRD),
        "touches_att_third": touch & (ev["x"] > ATT_THIRD),
        "touches_in_box": touch & starts_in_box,
        # Not an own goal: WhoScored flags one as a shot and a goal by the
        # defender who put it in -- 133 in 2025/26, found by checking the
        # action table (scout/actions.py) against these counts.
        "shots": ev["is_shot"] & ~ev["q_owngoal"],
        "goals": ev["is_goal"] & ~ev["q_owngoal"],
    }

    agg = pd.DataFrame({name: mask.astype(int) for name, mask in flags.items()})
    agg["player_id"] = ev["player_id"].values
    out = agg.groupby("player_id", as_index=False).sum()

    # Positional signals: where on the pitch this player actually operates.
    pos = ev[touch].groupby("player_id")["x"].agg(
        avg_touch_x="mean", touch_x_spread="std"
    ).reset_index()
    def_actions = ev[ev["type"].isin(["Tackle", "Interception", "Clearance", "BallRecovery"])]
    dline = def_actions.groupby("player_id")["x"].mean().rename("avg_def_action_x").reset_index()
    plen = ev[open_pass].groupby("player_id")["length"].mean().rename("avg_pass_length").reset_index()

    for extra in (pos, dline, plen):
        out = out.merge(extra, on="player_id", how="left")

    return players.merge(out, on="player_id", how="left")


def match_to_frame(path: str | Path) -> pd.DataFrame:
    events, players = load_match(path)
    return aggregate_match(events, players)
