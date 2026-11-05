"""Scouting reports: how a player plays, in a scout's words, from his numbers.

facts() gathers everything a report may say about one player -- his role, the
traits where he stands out from it, where he has the ball, who he plays like
and where they differ, his seasons, his set pieces -- from the same index and
site data his page shows. Claude writes the report from those facts alone
(request()), as JSON in a fixed shape (SCHEMA). check() then verifies it in
code: every number must be in the facts, every trait it singles out must be
one the facts single out (and quote that trait's own numbers), every player
it compares him with must be in his lists, every name must be in the facts.
A report that fails isn't published. judge_request() asks a second read for
what code can't see: a number pinned on the wrong trait, "among the most" for
a 60th percentile, anything about him the facts don't say.

No API calls here: requests are plain dicts, so this module and its tests run
without the SDK or a key. scripts/scouting_reports.py sends them.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

import pandas as pd

from scout.features_events import FEATURE_SPEC
from scout.pipeline_events import XG_SOURCE
from scout.search import BUCKET_LABELS, LABELS, compare, percentiles, search, xgi
from scout.similarity import ScoutIndex

MODEL = "claude-opus-5-5"
EFFORT = "medium"           # Opus 5.5's default, set so a model change can't move it
MAX_TOKENS = 16000          # thinking shares it; a report is ~500 tokens

HIGH, LOW = 80, 20          # a trait stands out at the 80th percentile or above, is rare at the 20th or below
CLOSEST = 10                # his list, as the page shows it
CONTRAST = 5                # the first five get what they share and where they differ
THIN_MINUTES = 600          # under this the report must carry a caveat
STANDOUTS = 10              # at most this many traits each way, most extreme first

ROLE_NAMES = {"CB": "centre-back", "FB": "full-back", "DM": "defensive midfielder",
              "CM": "central midfielder", "WM": "wide midfielder", "AM": "attacking midfielder",
              "W": "winger", "ST": "striker"}
FEATURES = [f for spec in FEATURE_SPEC.values() for f, _ in spec]
PERCENT = {"pass_accuracy", "long_share", "prog_share"}
# Shrunk success rates, positions in Opta's pitch units, pass length and touch
# shares (the touch map gives the shares the page shows): a raw figure would
# mislead or duplicate, so only the percentile goes in.


def season_label(s: str) -> str:
    """'2425' -> '2024/25'."""
    return f"20{s[:2]}/{s[2:]}"


def _r(v, digits: int = 2):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return round(float(v), digits)


def _pct(p: float) -> int:
    return int(round(100 * float(p)))


def _value(feature: str, raw: pd.Series | None) -> dict:
    if raw is None or feature not in raw.index or pd.isna(raw[feature]):
        return {}
    if feature.endswith("_p90"):
        return {"value": _r(raw[feature]), "unit": "per 90"}
    if feature in PERCENT:
        return {"value": _pct(raw[feature]), "unit": "%"}
    return {}


def _contrast(index: ScoutIndex, a: int, b: int) -> tuple[list, list]:
    """What two players share (both 75th+) and where they differ most (25+ points)."""
    c = compare(index, a, b)
    c = c.assign(his=(100 * c["pct_a"]).round().astype(int), theirs=(100 * c["pct_b"]).round().astype(int))
    both = c[(c["his"] >= 75) & (c["theirs"] >= 75)]
    both = both.assign(low=both[["his", "theirs"]].min(axis=1)).sort_values("low", ascending=False, kind="stable")
    apart = c[c["gap"] >= 0.25].sort_values("gap", ascending=False, kind="stable")
    pick = lambda df: [{"trait": r.label, "his": int(r.his), "theirs": int(r.theirs)}  # noqa: E731
                       for r in df.head(3).itertuples()]
    return pick(both), pick(apart)


def _player(r: pd.Series, role: str) -> dict:
    return {"player_id": int(r["player_id"]), "name": r["player"], "club": r["team"],
            "league": r["league"], "role": r["role"], "similarity": _r(r["similarity"]),
            "npxg_per90": _r(r["npxg90"]), "open_play_xa_per90": _r(r["xa90"]),
            # given, so a comparison of output never needs a sum the model would do in its head
            "npxg_plus_xa_per90": _r(xgi(r)),
            **({"compared_as": r["as"]} if r["as"] != role else {})}


def facts(index: ScoutIndex, player: str | int, *, raw: pd.DataFrame | None = None,
          zones: list[float] | None = None, seasons: dict | None = None,
          season_index: ScoutIndex | None = None, through: str | None = None) -> dict:
    """Everything a report on `player` may say, from the index his page searches.

    raw: build()'s rows by player_id (the per-90s behind his percentiles).
    zones: his touch shares from touches.json (own, middle, final third; left,
    centre, right). seasons: seasons.json. season_index: the season view's
    index (last 38 matches). through: the latest match in the data.
    """
    me = index.lookup(player)
    pid = int(me["player_id"])
    mine = raw.loc[pid] if raw is not None and pid in raw.index else None
    pct = percentiles(index, pid)
    pct["p"] = (100 * pct["pct"]).round().astype(int)

    groups = pct.groupby("bucket_label", sort=False)["pct"].mean()
    trait = lambda r: {"trait": r.feature, "label": r.label, "group": r.bucket_label,  # noqa: E731
                       "percentile": int(r.p), **_value(r.feature, mine)}
    high = pct[pct["p"] >= HIGH].sort_values("p", ascending=False, kind="stable")
    low = pct[pct["p"] <= LOW].sort_values("p", kind="stable")

    rows = index.rows(pid)
    peers = index.players[index.players["role"] == me["role"]]
    out = {
        "player": {"player_id": pid, "name": me["player"], "age": None if pd.isna(me["age"]) else int(me["age"]),
                   "club": me["team"], "league": me["league"], "role": me["role"],
                   "role_name": ROLE_NAMES.get(me["role"], me["role"]),
                   "also_plays": [f"{g} ({ROLE_NAMES.get(g, g)})" for g in rows["position_group"] if g != me["role"]]},
        "window": {"matches": int(me["matches_in_window"]), "minutes": int(me["minutes"]),
                   "data_through": through},
        "trait_groups": {g: _pct(v) for g, v in groups.items()},
        "standouts": {"high": [trait(r) for r in high.head(STANDOUTS).itertuples()],
                      "low": [trait(r) for r in low.head(STANDOUTS).itertuples()]},
        "output": {"npxg_per90": _r(me["npxg90"]), "open_play_xa_per90": _r(me["xa90"]),
                   "npxg_plus_xa_per90": _r(xgi(me)),
                   "role_median_npxg_plus_xa_per90": _r(xgi(peers).median())},
    }
    if zones is not None:
        own, mid, fin, left, centre, right = (int(round(z)) for z in zones)
        out["touches_pct"] = {"own_third": own, "middle_third": mid, "final_third": fin,
                              "left": left, "centre": centre, "right": right}

    closest = []
    for i, r in search(index, pid, n=CLOSEST).results.iterrows():
        p = _player(r, me["role"])
        if i < CONTRAST:
            p["shares"], p["differs"] = _contrast(index, pid, int(r["player_id"]))
        closest.append(p)
    out["closest"] = closest

    level = search(index, pid, n=5, level=80)
    out["closest_at_his_level"] = {
        "rule": level.filters[0] if level.filters else None,
        "players": [{**_player(r, me["role"]), "rank_in_his_closest": int(r["rank"])}
                    for _, r in level.results.iterrows()],
        "note": level.empty_reason or (level.notes[0] if level.notes else None),
    }
    if season_index is not None and pid in set(season_index.players["player_id"]):
        out["closest_over_last_38_matches"] = [_player(r, me["role"])
                                               for _, r in search(season_index, pid, n=5).results.iterrows()]

    out["seasons"] = _seasons(seasons, pid)
    out["set_pieces"] = _set_pieces(me)
    return out


def _seasons(doc: dict | None, pid: int) -> list[dict]:
    if not doc:
        return []
    labels = [BUCKET_LABELS.get(b, b) for b in doc["buckets"]]
    out = []
    for season, team, league, minutes, apps, role, groups, npxg, xa, like, self_ in doc["players"].get(str(pid), []):
        s = {"season": season_label(season), "club": team, "league": league,
             "minutes": int(minutes), "appearances": int(apps)}
        if role is None:
            s["profile"] = None   # under the season's minutes and starts bar
        else:
            s["role"] = role
            s["trait_groups"] = dict(zip(labels, groups))
            s["npxg_per90"], s["open_play_xa_per90"] = npxg, xa
            if like:
                s["played_most_like"] = {"name": like[0], "similarity": _r(like[2])}
            if self_:
                s["previous_season_self_rank"] = {"rank": self_[0], "of": self_[1]}
        out.append(s)
    return out


def _set_pieces(me: pd.Series) -> dict | None:
    """None unless he takes them regularly or has enough deliveries to be rated."""
    duty, rated = me.get("sp_90"), me.get("sp_pct")
    if (pd.isna(duty) or duty < 1.0) and pd.isna(rated):
        return None
    return {"deliveries_per90": _r(duty, 1),
            "delivery_quality_percentile": None if pd.isna(rated) else int(rated),
            "rated_on_deliveries": int(me.get("sp_rated_on", 0) or 0),
            "big_chances_from_set_pieces": int(me.get("sp_big_chances", 0) or 0),
            "direct_free_kick_shots": int(me.get("fk_shots", 0) or 0),
            "direct_free_kick_goals": int(me.get("fk_goals", 0) or 0)}


def render(f: dict) -> str:
    # One line: indentation costs tokens on every request and reads no better.
    return json.dumps(f, ensure_ascii=False)


# ----------------------------------------------------------------------------
# The request

# How the facts are made: the writer and the judge read the same account, so
# the judge holds the report to what the writer was told.
GUIDE = """How the facts are made
- Every percentile ranks him against the other regulars in his main role at all clubs (wingers against wingers, centre-backs against centre-backs) over the matches in "window". 90 means he does it more than 90% of them. Percentiles say nothing about his share of his own team's play.
- Percentiles measure how much he does something, not how well, except Pass accuracy, Take-on success, Aerial success and xG per shot, which rate success. For Dispossessed, Dribbled past and Fouls a high percentile means it happens more, usually a cost.
- The Positioning group describes where on the pitch he has the ball (how high, how widely spread, which third), not defensive positioning. Touch range is how widely his touches spread up and down the pitch, not distance covered.
- A percentile is a rank, not a share or a rate: the 98th percentile for aerial success does not mean he wins most of his duels, and the 100th for passes into the box does not mean much of his passing goes there. Per-90 counts like open-play xA mix how many chances with how good they are.
- A trait group's number is the average percentile of its traits.
- npxG per 90 counts the quality of every chance he shoots from, penalties excepted (set-piece headers included); open-play xA per 90 counts the chances he creates in open play. Together they measure attacking output. Style and output are separate: two players can play alike at very different levels.
- Similarity (0 to 1) compares styles within a role: who does the same things in the same proportions. It never means equally good. "compared_as" means the match was made in another role he also plays.
- Lists are in the site's order. For a player in more than one role, they take turns between his roles, so a lower similarity can come before a higher one; "leads" means first in that order. "closest" is his list as the site shows it. "closest_at_his_level" keeps those of his 30 closest who match his output. "closest_over_last_38_matches" is the same search over a longer stretch, so it is steadier than his recent form.
- "touches_pct" says where he has the ball: by third (own, middle, final) and by lane (left, centre, right).
- "seasons" are whole completed seasons, each ranked against that season's players. "previous_season_self_rank" is where his previous season's profile ranked among everyone in his role that season: rank 1 means he still played most like himself. His first season has none: there was nothing before it to compare.
- Set pieces are kept out of his passing and creation numbers, which count open play only. Shots, touches in the box, npxG, aerial duels and defensive actions count every situation, set pieces included, and the facts don't split them: never say where they came from. Deliveries per 90 is his set-piece duty, which is the coach's choice; the delivery quality percentile rates the chances his deliveries create, among regular takers."""

SYSTEM = f"""You write scouting reports for a football club's recruitment team. Each report describes how one player plays, from a sheet of facts produced by a style-similarity engine covering Europe's top five leagues. The reader is a head of recruitment who knows the game well and has a minute to read.

{GUIDE}

What to write
- headline: one sentence of at most 20 words that tells the reader what kind of player he is.
- style: two or three sentences on how he plays and where on the pitch.
- stands_out: two to four traits from standouts.high, the ones that best define him. In each, say what he does and what it means on the pitch. Quote only that trait's own numbers.
- does_little: up to three traits from standouts.low that a recruiter should know about; empty if none matter. Quote only that trait's own numbers.
- plays_like: two or three players from his lists, by player_id. For each, say what they share and where they differ, from "shares" and "differs" where given, and mention output when it differs clearly from his.
- level: one or two sentences on his output against his role's median and against the players he plays like. Compare only with players you name, using their own numbers from the facts.
- trend: one or two sentences on how his profile has changed across his seasons; null if fewer than two seasons have a profile.
- set_pieces: one sentence if the facts include set pieces; otherwise null.
- caveat: one sentence when the window is under 600 minutes, when he plays more than one role, or when his recent and longer-run lists tell different stories; otherwise null. State the fact; don't guess what it means.

Rules
- Use only the facts. Every number you write must appear in the facts exactly as given, and percentiles are written as whole numbers ("97th percentile"). Do not calculate new numbers: no differences, ratios, sums or averages.
- Name only players, clubs and leagues that appear in the facts, spelled exactly as there. When you say who leads a list, take them in the facts' order, ties included.
- Say what the numbers count, not why it happens or what opponents do. Headed passes are headers he plays on, not second balls he wins; being dribbled past rarely is not "nobody beats him"; progressive passes against his peers do not make him his team's "main route", "hub" or "focal point".
- Each trait is a separate rank: don't link two as cause and effect ("feeds", "comes with", "the cost of"). Put them side by side and let the reader draw the line.
- Say nothing the facts cannot show: physique, pace, footedness, age-based predictions, personality, injuries, value, contracts, or what his coach asks of him.
- Match words to percentiles: 90 and above "among the most in his role"; 75 to 89 "more than most"; 25 and below "less than most"; 10 and below "among the fewest". Do not call anything between 25 and 75 a strength or a weakness. No "never", "always" or "only".
- Write "plays like", never "as good as": similarity is about style.
- Plain British football English. No hype ("world-class", "elite", "generational"), no clichés, no exclamation marks. Use his full name once, then his surname or "he"."""

_TRAIT_ITEM = {"type": "object",
               "properties": {"trait": {"type": "string", "enum": FEATURES}, "text": {"type": "string"}},
               "required": ["trait", "text"], "additionalProperties": False}
_NULLABLE = {"anyOf": [{"type": "string"}, {"type": "null"}]}
SCHEMA = {
    "type": "object",
    "properties": {
        "headline": {"type": "string"},
        "style": {"type": "string"},
        "stands_out": {"type": "array", "items": _TRAIT_ITEM},
        "does_little": {"type": "array", "items": _TRAIT_ITEM},
        "plays_like": {"type": "array", "items": {
            "type": "object",
            "properties": {"player_id": {"type": "integer"}, "text": {"type": "string"}},
            "required": ["player_id", "text"], "additionalProperties": False}},
        "level": {"type": "string"},
        "trend": _NULLABLE,
        "set_pieces": _NULLABLE,
        "caveat": _NULLABLE,
    },
    "required": ["headline", "style", "stands_out", "does_little", "plays_like",
                 "level", "trend", "set_pieces", "caveat"],
    "additionalProperties": False,
}

JUDGE_SYSTEM = f"""You check football scouting reports against the facts they were written from. The writer was told this about the facts:

{GUIDE}

List every statement in the report that the facts do not support:
- a number that is wrong, or attached to the wrong trait, player or season;
- a comparison or difference between players that the facts do not show;
- a word of degree the percentile does not justify ("among the most" needs 90+, "more than most" 75+, "less than most" 25 or below, "among the fewest" 10 or below; nothing between 25 and 75 is a strength or weakness);
- a success claim from a volume trait, or a claim about his share of his own team's play;
- a cause or mechanism the numbers don't show (why he does it, what opponents do);
- anything about the player the facts cannot show: physique, pace, footedness, personality, injuries, value, his coach's instructions, predictions;
- a similarity read as quality ("as good as").

Football interpretation that follows from the facts is fine: many take-ons and most touches in the final third on the right can be called a winger who looks to beat his man high up the right. Quote the exact words. Severity "error" for anything false or unsupported; "minor" for loose wording a careful reader would still read correctly. Return no problems if there are none."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"problems": {"type": "array", "items": {
        "type": "object",
        "properties": {"quote": {"type": "string"}, "issue": {"type": "string"},
                       "severity": {"type": "string", "enum": ["error", "minor"]}},
        "required": ["quote", "issue", "severity"], "additionalProperties": False}}},
    "required": ["problems"],
    "additionalProperties": False,
}

# Changes whenever the instructions or the shape do: every report goes stale.
PROMPT_VERSION = hashlib.sha256(
    (SYSTEM + json.dumps(SCHEMA, sort_keys=True)).encode()).hexdigest()[:10]


def _system(text: str, ttl: str | None) -> list[dict]:
    # One breakpoint after the shared instructions; the facts that follow
    # differ per player and are never read back, so they stay uncached.
    cache = {"type": "ephemeral", **({"ttl": ttl} if ttl else {})}
    return [{"type": "text", "text": text, "cache_control": cache}]


def request(f: dict, feedback: list[str] | None = None, *, model: str = MODEL,
            ttl: str | None = None) -> dict:
    """Messages API parameters for one report. feedback: a failed draft's problems."""
    user = f"Facts:\n{render(f)}\n\nWrite the report."
    if feedback:
        user += ("\n\nA previous draft failed these checks. Write the report again "
                 "without them:\n" + "\n".join(f"- {p}" for p in feedback))
    return {"model": model, "max_tokens": MAX_TOKENS, "system": _system(SYSTEM, ttl),
            "messages": [{"role": "user", "content": user}],
            "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}}}


def judge_request(f: dict, report: dict, *, model: str = MODEL, ttl: str | None = None) -> dict:
    user = (f"Facts:\n{render(f)}\n\nReport:\n{json.dumps(report, ensure_ascii=False)}\n\n"
            "List the report's unsupported statements.")
    return {"model": model, "max_tokens": MAX_TOKENS, "system": _system(JUDGE_SYSTEM, ttl),
            "messages": [{"role": "user", "content": user}],
            "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": JUDGE_SCHEMA}}}


def key(f: dict, xg: str = XG_SOURCE) -> str:
    """What a report rests on. When it changes the report is rewritten; until
    then it stands, dated, like a scout's: percentiles drift a point or two
    every matchday, and rewriting 1,865 reports twice a week for that would
    cost more than the rest of the project. Not the instructions: a report
    that passed its checks stays good when they improve. `xg` is whose
    expected goals the facts' output came from: a report written on another
    source's quotes npxG and xA his page no longer shows (Understat's ran
    ~15% above ours)."""
    core = {"xg": xg, "role": f["player"]["role"], "club": f["player"]["club"],
            "high": sorted(t["trait"] for t in f["standouts"]["high"]),
            "low": sorted(t["trait"] for t in f["standouts"]["low"]),
            "closest": [p["player_id"] for p in f["closest"][:5]],
            "seasons": sum(1 for s in f["seasons"] if s.get("profile", True) is not None),
            "set_pieces": f["set_pieces"] is not None}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------
# The checks

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
# Capitalised words a report may use that are not names in the facts.
COMMON = {
    "a", "an", "the", "he", "his", "him", "himself", "it", "its", "they", "their", "them",
    "both", "neither", "either", "each", "all", "most", "few", "fewer", "more", "less",
    "and", "but", "or", "nor", "so", "yet", "for", "of", "in", "on", "at", "to", "from",
    "with", "without", "by", "as", "than", "like", "unlike", "over", "under", "across",
    "where", "when", "while", "what", "who", "whose", "which", "that", "this", "these",
    "those", "there", "here", "if", "only", "even", "also", "not", "no", "none",
    "europe", "european", "england", "spain", "italy", "germany", "france",
    "premier", "serie", "ligue", "liga", "bundesliga", "league",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
}


# The instructions' scale, for the items where the trait is known.
DEGREES = [("among the most", lambda p: p >= 90), ("more than most", lambda p: p >= 75),
           ("among the fewest", lambda p: p <= 10), ("less than most", lambda p: p <= 25)]


# Phrases a scout reaches for that these numbers can't back, caught before the
# judge so the draft is rewritten instead of dropped. Found by reading the
# judge's findings on the sample reports (24 by round 4): every match there
# was a real overreach (one the judge itself missed), none a false alarm.
OVERREACH = {
    "his share of his own team's play, which percentiles never show":
        re.compile(r"\b(?:his|the) (?:team|side)['’]s\b|\bthrough him\b|\bmain route\b|\bfocal point\b"
                   r"|\bhub\b|\bheavily involved\b", re.I),
    "a rate or share read from a percentile, which is a rank":
        re.compile(r"\b(?:high|low) (?:rate|share)\b|\bwins most\b|\bmost of (?:his|the) (?:duels|headers|aerials)\b"
                   r"|\bmajority of\b|\busually end in his favour\b"
                   # a share of his own passing; touch shares are real shares (touches_pct), so not those
                   r"|\b(?:much|most|a lot|a large (?:amount|share|part)|the bulk) of (?:his|that) pass(?:ing|es)\b"
                   r"|\b(?:a large|a big|a high|a small|a low) share of his\b|\bshare of his (?:play|game)\b"
                   r"|\b(?:a lot|much|most|many) of his (?:distribution|involvement|play|game|aerial|headers|duels|defending)\b",
                   re.I),
    "one trait causing another, when each is a separate rank":
        re.compile(r"\b(?:feeds|fuels|comes with|the cost of|which explains|partly reflects|reflects how|goes? with)\b", re.I),
    "where his touches or shots come from, which the facts don't split":
        re.compile(r"\b(?:at|from|for|on) set[- ](?:plays?|pieces?|ups?)\b", re.I),
}
# Sections a pattern doesn't apply to: set pieces are the set_pieces section's subject.
OVERREACH_SKIP = {"where his touches or shots come from, which the facts don't split": {"set_pieces"}}


def numbers(text: str) -> set[float]:
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)   # 1,067 -> 1067
    return {float(n) for n in _NUMBER.findall(text)}


def _vocabulary(text: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(text)}


def names(text: str) -> list[str]:
    """Capitalised words that aren't the first of a sentence, possessives stripped."""
    out = []
    for sentence in re.split(r"(?<=[.!?;:])\s+", text.strip()):
        words = _WORD.findall(sentence)
        for w in words[1:]:
            if w[0].isupper():
                out.append(re.sub(r"['’]s$", "", w))
    return out


def texts(report: dict) -> list[tuple[str, str]]:
    """(where, text) for every string in a report."""
    out = []
    for k in ("headline", "style", "level", "trend", "set_pieces", "caveat"):
        if report.get(k):
            out.append((k, report[k]))
    for k in ("stands_out", "does_little", "plays_like"):
        for i, item in enumerate(report.get(k) or []):
            out.append((f"{k}[{i}]", item["text"]))
    return out


def check(report: dict, f: dict) -> list[str]:
    """Every way `report` goes beyond `f`, in words. Empty: it passes."""
    problems = []
    facts_text = render(f)
    known, vocab = numbers(facts_text), _vocabulary(facts_text)
    for where, text in texts(report):
        for n in sorted(numbers(text) - known):
            problems.append(f"{where}: {n:g} is not in the facts")
        for w in dict.fromkeys(names(text)):
            if w.lower() not in vocab and w.lower() not in COMMON:
                problems.append(f"{where}: '{w}' is not a name in the facts")
        for claim, pattern in OVERREACH.items():
            if where in OVERREACH_SKIP.get(claim, ()):
                continue
            for m in pattern.finditer(text):
                problems.append(f"{where}: \"{m.group(0)}\" claims {claim}")

    every = f["standouts"]["high"] + f["standouts"]["low"]
    for part, side in (("stands_out", "high"), ("does_little", "low")):
        listed = {t["trait"]: t for t in f["standouts"][side]}
        for i, item in enumerate(report[part]):
            t = listed.get(item["trait"])
            if t is None:
                problems.append(f"{part}[{i}]: {item['trait']} is not in standouts.{side}")
                continue
            # its own numbers, and those of any other standout it names ("take-on
            # success at the 98th" inside Take-ons): a number stays tied to a trait
            text = item["text"].lower()
            own = numbers(json.dumps(t)).union(*(numbers(json.dumps(o)) for o in every
                                                 if o["label"].lower() in text))
            for n in sorted(numbers(item["text"]) - own):
                problems.append(f"{part}[{i}]: {n:g} is not the number of a trait it names")
            for words, fits in DEGREES:
                if words in item["text"].lower() and not fits(t["percentile"]):
                    problems.append(f"{part}[{i}]: \"{words}\" doesn't fit {t['label']} at the "
                                    f"{t['percentile']}th percentile")
    if len(f["standouts"]["high"]) >= 2 and not 2 <= len(report["stands_out"]) <= 4:
        problems.append(f"stands_out has {len(report['stands_out'])} traits, not 2 to 4")
    if len(report["does_little"]) > 3:
        problems.append(f"does_little has {len(report['does_little'])} traits, more than 3")

    listed = {p["player_id"]: p for p in f["closest"] + f["closest_at_his_level"]["players"]
              + f.get("closest_over_last_38_matches", [])}
    for i, item in enumerate(report["plays_like"]):
        p = listed.get(item["player_id"])
        if p is None:
            problems.append(f"plays_like[{i}]: player {item['player_id']} is not in his lists")
        elif not _vocabulary(p["name"]) & _vocabulary(item["text"]):
            problems.append(f"plays_like[{i}]: doesn't name {p['name']}")
    if listed and not 1 <= len(report["plays_like"]) <= 3:
        problems.append(f"plays_like has {len(report['plays_like'])} players, not 1 to 3")

    profiled = sum(1 for s in f["seasons"] if s.get("profile", True) is not None)
    if report["trend"] and profiled < 2:
        problems.append(f"trend is written but only {profiled} season(s) have a profile")
    if report["set_pieces"] and f["set_pieces"] is None:
        problems.append("set_pieces is written but the facts have no set pieces")
    if f["window"]["minutes"] < THIN_MINUTES and not report["caveat"]:
        problems.append(f"no caveat, but the window is {f['window']['minutes']} minutes")
    if len(report["headline"].split()) > 25:
        problems.append(f"headline is {len(report['headline'].split())} words")
    return problems


# ----------------------------------------------------------------------------
# Publishing

def published(rec: dict) -> bool:
    """Passed the checks in code, and the judge found no error."""
    return (rec.get("report") is not None and not rec.get("problems")
            and rec.get("judge") is not None
            and not any(p["severity"] == "error" for p in rec["judge"]["problems"]))


def site_reports(store: dict) -> dict:
    """{player_id: report} for the site: published reports only, ready to show
    (trait labels and player names resolved from the facts they came from)."""
    out = {}
    for pid, rec in store.items():
        if not published(rec):
            continue
        f, r = rec["facts"], rec["report"]
        labels = {t["trait"]: t["label"] for side in ("high", "low") for t in f["standouts"][side]}
        names = {p["player_id"]: p["name"] for p in f["closest"] + f["closest_at_his_level"]["players"]
                 + f.get("closest_over_last_38_matches", [])}
        out[pid] = {
            **{k: r[k] for k in ("headline", "style", "level", "trend", "set_pieces", "caveat")},
            "stands_out": [{"label": labels[i["trait"]], "text": i["text"]} for i in r["stands_out"]],
            "does_little": [{"label": labels[i["trait"]], "text": i["text"]} for i in r["does_little"]],
            "plays_like": [{"player_id": i["player_id"], "name": names[i["player_id"]], "text": i["text"]}
                           for i in r["plays_like"]],
            "written": rec["written_at"], "through": rec["data_through"],
        }
    return out


# ----------------------------------------------------------------------------
# Cost

# $ per million tokens: input, output, cache read (checked 3 Oct 2026). Cache
# writes cost 1.25x input for the 5-minute TTL and 2x for the hour; the
# Batches API halves everything, cache reads and writes included.
PRICES = {"claude-opus-5-5": (4.00, 20.00, 0.20),
          "claude-opus-5": (5.00, 25.00, 0.50),
          "claude-opus-4-8": (5.00, 25.00, 0.50)}


def cost(usage: dict, model: str = MODEL, *, batch: bool = False, ttl: str | None = None) -> float:
    inp, out, read = PRICES[model]
    write = inp * (2.0 if ttl == "1h" else 1.25)
    dollars = (usage.get("input_tokens", 0) * inp + usage.get("output_tokens", 0) * out
               + usage.get("cache_read_input_tokens", 0) * read
               + usage.get("cache_creation_input_tokens", 0) * write) / 1e6
    return dollars * (0.5 if batch else 1.0)
