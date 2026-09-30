"""Attach Understat's xG/xA to WhoScored player-match rows.

The two sources share no ids and disagree on names ("Man Utd" / "Manchester
United", "Vinícius Júnior" / "Vinicius Junior") and on kickoff times (UK
local vs UTC). Three steps, each checked:

1. Teams, by the players they share. Most player names are identical in
   both sources and two teams in a league share almost none, so an
   Understat team maps to the WhoScored squad it overlaps most. Match days
   were tried first: over a full season they tell teams apart, but five
   rounds in everyone has played the same weekends and 17 of 20 EPL teams
   mapped to Everton.
2. Games, by the mapped pair of teams, nearest date within three days (one
   rescheduled Ligue 1 match is dated two days apart). A pair meets at most
   twice a season, months apart. The ten early 2026/27 EPL aggregates with
   no date match on the pair alone, which is unique that early.
3. Players, within each matched game and team, by name similarity with an
   optimal one-to-one assignment. Then a vote across games: an Understat
   player maps to the WhoScored player he was paired with most often, and
   a game where the pairing disagrees is dropped rather than trusted.

Names alone can't separate right from wrong: correct pairs score as low as
0.5 (Michel / Ndary Adopo, 43 games; Frank Anguissa / Franck Zambo) while
wrong ones score 0.57-0.64. What gives the wrong ones away is context --
Understat stored another league's roster under one PSG-Rennes match, and
every false pair came from a single such game. So a team-game where most
names don't match near-exactly is dropped whole, and a loose name pairing
must recur in STRONG_SUPPORT games to be believed.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

log = logging.getLogger(__name__)

METRICS = ["np_xg", "np_shots", "pen_xg", "xa_open", "xa_sp", "xg_chain", "xg_buildup",
           "us_minutes"]
MIN_NAME_SCORE = 0.5
STRONG_NAME = 0.9       # a near-exact name
MIN_STRONG_SHARE = 0.6  # of a team-game's pairings, or the roster is not this team's
STRONG_SUPPORT = 2      # games a loose name pairing needs to be believed


def _tokens(name: str) -> list[str]:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()


def name_score(a: str, b: str) -> float:
    """1.0 for the same name; high when one name's tokens sit inside the other."""
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    if ta == tb:
        return 1.0
    overlap = len(set(ta) & set(tb)) / min(len(set(ta)), len(set(tb)))
    seq = SequenceMatcher(None, " ".join(ta), " ".join(tb)).ratio()
    return max(overlap, seq)


def map_teams(wl: pd.DataFrame, ul: pd.DataFrame) -> dict[str, str]:
    """Understat team -> WhoScored team, by squad overlap (one-to-one)."""
    ws_sets = wl.groupby("team")["player"].agg(lambda s: {" ".join(_tokens(n)) for n in s})
    us_sets = ul.groupby("us_team")["us_player"].agg(lambda s: {" ".join(_tokens(n)) for n in s})
    overlap = np.array([[len(u & w) for w in ws_sets] for u in us_sets])
    mapping = {}
    for r, c in zip(*linear_sum_assignment(-overlap)):
        # The right team shares most of its squad; anything less is a guess.
        smaller = min(len(us_sets.iloc[r]), len(ws_sets.iloc[c]))
        if overlap[r, c] < 0.5 * smaller:
            raise ValueError(f"no squad match for {us_sets.index[r]}: best is "
                             f"{ws_sets.index[c]} with {overlap[r, c]} of {smaller} names")
        mapping[us_sets.index[r]] = ws_sets.index[c]
    return mapping


def map_games(ws_games: pd.DataFrame, us_games: pd.DataFrame,
              teams: dict[str, str]) -> dict[int, int]:
    """WhoScored game_id -> Understat game id."""
    by_pair = defaultdict(list)
    for g in us_games.itertuples():
        if g.home in teams and g.away in teams:
            by_pair[frozenset((teams[g.home], teams[g.away]))].append(g)
    out = {}
    for g in ws_games.itertuples():
        cands = by_pair.get(frozenset(g.teams), [])
        if pd.notna(g.day):
            cands = sorted((abs((c.day - g.day).days), c.us_game_id) for c in cands)
            if cands and cands[0][0] <= 3:
                out[g.game_id] = cands[0][1]
        elif len(cands) == 1:
            out[g.game_id] = cands[0].us_game_id
    return out


def join(ws: pd.DataFrame, us: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Understat metrics keyed by WhoScored (game_id, player_id), plus a report."""
    ws = ws.copy()
    us = us.copy()
    ws["day"] = pd.to_datetime(ws["date"], errors="coerce").dt.normalize()
    us["day"] = pd.to_datetime(us["date"]).dt.normalize()
    us["us_team"] = us["home"].where(us["side"] == "h", us["away"])

    pairs = []  # (game_id, ws player_id, us_player_id, us_game_id, name score)
    bad_rosters = []
    report = {}
    for league, wl in ws.groupby("league"):
        ul = us[us["league"] == league]
        if ul.empty:
            continue
        ws_games = (wl.groupby("game_id")
                    .agg(day=("day", "first"), teams=("team", lambda s: frozenset(s)))
                    .reset_index())
        us_games = ul.drop_duplicates("us_game_id")[["us_game_id", "day", "home", "away"]]
        teams = map_teams(wl, ul)
        games = map_games(ws_games, us_games, teams)

        for gid, ugid in games.items():
            wg = wl[wl["game_id"] == gid]
            ug = ul[ul["us_game_id"] == ugid]
            for u_team, ut in ug.groupby("us_team"):
                wt = wg[wg["team"] == teams[u_team]]
                if wt.empty:
                    continue
                score = np.array([[name_score(a, b) for b in wt["player"]] for a in ut["us_player"]])
                # Minutes agree to within a few in both sources; use it to
                # break near-ties between similar names.
                dm = np.abs(ut["us_minutes"].to_numpy()[:, None] - wt["minutes"].to_numpy()[None, :])
                cost = -(score + 0.1 * (dm <= 5))
                ri, ci = linear_sum_assignment(cost)
                kept = [(r, c) for r, c in zip(ri, ci) if score[r, c] >= MIN_NAME_SCORE]
                strong = sum(score[r, c] >= STRONG_NAME for r, c in kept)
                if strong < MIN_STRONG_SHARE * min(len(ut), len(wt)):
                    bad_rosters.append((league, gid, teams[u_team], strong, len(wt)))
                    continue
                for r, c in kept:
                    pairs.append((gid, int(wt["player_id"].iloc[c]),
                                  int(ut["us_player_id"].iloc[r]), ugid, score[r, c]))
        report[league] = {"ws_games": len(ws_games), "matched_games": len(games),
                          "teams": len(teams)}

    p = pd.DataFrame(pairs, columns=["game_id", "player_id", "us_player_id", "us_game_id",
                                     "score"])
    # The vote: each Understat player's most frequent WhoScored partner.
    votes = (p.groupby(["us_player_id", "player_id"])
             .agg(n=("score", "size"), score=("score", "max")).reset_index())
    best = votes.sort_values("n", ascending=False).drop_duplicates("us_player_id")
    loose = (best["score"] < STRONG_NAME) & (best["n"] < STRONG_SUPPORT)
    report["_loose_one_off_pairings_dropped"] = int(loose.sum())
    best = best[~loose]
    agreed = p.merge(best[["us_player_id", "player_id"]], on=["us_player_id", "player_id"])
    report["_pair_rows_dropped"] = len(p) - len(agreed)
    report["_bad_rosters"] = bad_rosters

    out = agreed.merge(us[["us_game_id", "us_player_id"] + METRICS],
                       on=["us_game_id", "us_player_id"])
    out = out.drop_duplicates(["game_id", "player_id"])
    return out[["game_id", "player_id", "us_player_id"] + METRICS], report
