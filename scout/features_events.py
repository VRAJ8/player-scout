"""Turn player-match event aggregates into style vectors.

The unit here is a match, not a season, which is what event data buys us.
A scout asking "who plays like this player" means now -- his last fifteen
matches -- not his cumulative output since August. Season totals were only
ever an approximation of that, forced on us by what the old source
published.

Ordering of operations:

1. Resolve role        -- WhoScored labels substitutes 'Sub', so a player's
                          role comes from the matches he started, within
                          the same window the features use; a near-tie
                          there is settled by his whole history.
2. Take the window     -- most recent N matches per player, by kickoff.
3. Sum, then rate      -- sum raw counts and minutes across the window and
                          divide once, so a 12-minute cameo and a 90-minute
                          start combine correctly. Averaging per-match rates
                          would weight them equally, which is wrong.
4. Derive ratios       -- style is proportion, not volume: what share of a
                          player's touches are in the final third, how much
                          of his passing goes long, how often he beats a man
                          when he tries (pulled toward his role's rate when
                          he has tried only a few times).
5. Percentile, centre  -- within role group, then centred at zero so cosine
                          similarity discriminates.
"""
from __future__ import annotations

import logging
from collections import Counter

import numpy as np
import pandas as pd

from scout.quality import DataQualityError

log = logging.getLogger(__name__)

# WhoScored position codes -> the role a scout would actually search within.
ROLE_GROUPS = {
    "GK": "GK",
    "DC": "CB",
    "DL": "FB", "DR": "FB", "DML": "FB", "DMR": "FB",
    "DMC": "DM",
    "MC": "CM", "ML": "WM", "MR": "WM",
    "AMC": "AM",
    "AML": "W", "AMR": "W",
    # The wide forwards of a front three. Missing until 29 Sept 2026: a player
    # whose most common code was FWL/FWR got no role and silently left the
    # index (Kvaratskhelia, Lee Kang-In). resolve_roles now refuses unknown codes.
    "FWL": "W", "FWR": "W",
    "FW": "ST",
}

COUNT_COLS = [
    "passes", "passes_ok", "passes_long", "passes_head", "prog_passes",
    "passes_final_third", "passes_into_box", "crosses", "through_balls",
    "key_passes", "shot_assists", "big_chances_created", "set_pieces",
    "take_ons", "take_ons_won", "dispossessed", "aerials", "aerials_won",
    "tackles", "tackles_won", "interceptions", "clearances", "blocked_passes",
    "recoveries", "dribbled_past", "fouls", "fouled", "touches",
    "touches_def_third", "touches_mid_third", "touches_att_third",
    "touches_in_box", "shots", "goals",
]

MEAN_COLS = ["avg_touch_x", "touch_x_spread", "avg_def_action_x", "avg_pass_length"]

# xG and xA (scout/xg.py, or Understat's), summed like the counts but rated
# per 90 of the minutes the source covers (xg_covered), not all minutes -- see
# pipeline_events.attach_xg. Penalties and set-piece xA stay out, as set
# pieces do everywhere in style.
XG_COLS = ["np_xg", "np_shots", "xa_open", "xg_covered"]

FEATURE_SPEC = {
    "passing_volume": [
        ("passes_p90", "rate"),
        ("pass_accuracy", "rate"),
        ("avg_pass_length", "rate"),
        ("long_share", "rate"),
    ],
    "progression": [
        ("prog_passes_p90", "rate"),
        ("passes_final_third_p90", "rate"),
        ("passes_into_box_p90", "rate"),
        ("prog_share", "rate"),
    ],
    "creation": [
        ("key_passes_p90", "rate"),
        ("crosses_p90", "rate"),
        ("through_balls_p90", "rate"),
        ("big_chances_created_p90", "rate"),
        # Opta's ShotAssist and KeyPass counts are identical for 99.4% of
        # players, so shot_assists_p90 only double-weighted key passes.
        # Open-play xA replaces it: how good the chances were, not their count.
        ("xa_open_p90", "rate"),
    ],
    "carrying": [
        ("take_ons_p90", "rate"),
        ("take_on_success", "rate"),
        ("dispossessed_p90", "rate"),
    ],
    # No goals_p90: over 15 matches goals are mostly finishing variance
    # (within-role rank correlation with npxG 0.58) and include penalties.
    # npxG measures the same threat with far less noise.
    "shooting": [
        ("shots_p90", "rate"),
        ("touches_in_box_p90", "rate"),
        ("np_xg_p90", "rate"),
        ("np_xg_per_shot", "rate"),
    ],
    # No tackle success: over a 15-match window its spread across players is
    # no wider than binomial noise in 5 of 8 roles, so it only added noise.
    "defending": [
        ("tackles_p90", "rate"),
        ("interceptions_p90", "rate"),
        ("clearances_p90", "rate"),
        ("recoveries_p90", "rate"),
        ("dribbled_past_p90", "rate"),
    ],
    "aerial": [
        ("aerials_p90", "rate"),
        ("aerial_success", "rate"),
        ("passes_head_p90", "rate"),
    ],
    "positioning": [
        ("avg_touch_x", "rate"),
        ("touch_x_spread", "rate"),
        ("avg_def_action_x", "rate"),
        ("touch_share_att", "rate"),
        ("touch_share_mid", "rate"),
        ("touch_share_def", "rate"),
    ],
    # No set_pieces_p90: who takes set pieces is the coach's call and depends
    # on who else is in the team, so it says nothing about how a player plays.
    "discipline": [
        ("fouls_p90", "rate"),
        ("fouled_p90", "rate"),
    ],
}


# The window's top two roles within this many starts are a near-tie, settled
# by the player's whole history -- see resolve_roles().
ROLE_TIE_MARGIN = 2

# A player also belongs to any other role he started at least this share of
# his window starts in (and at least SECONDARY_MIN_STARTS times) -- see
# role_memberships().
SECONDARY_SHARE = 0.3
SECONDARY_MIN_STARTS = 3

# (won, attempts, feature, prior attempts). Each ratio is shrunk toward the
# role's rate by that many pseudo-attempts -- see derive(). The priors come
# from split-half reliability within role (odd vs even matches, both
# seasons), and hold across attempt floors of 20-100: take-ons 71-79,
# aerials 45-62.
SUCCESS_RATIOS = [
    ("take_ons_won", "take_ons", "take_on_success", 75),
    ("aerials_won", "aerials", "aerial_success", 50),
]

# Average xG per non-penalty shot is shrunk toward the role's by this many
# shots -- see derive(). Split-half reliability within role (odd vs even
# matches, three completed seasons) gives 22-27 for our own xG on players with
# 20, 40 and 60+ shots; the same estimate gives Understat's 26-31 (it was 30
# when Understat fed the engine): our xG per shot is a little steadier.
PRIOR_SHOTS = 25


def bucket_map() -> dict[str, str]:
    return {c: b for b, spec in FEATURE_SPEC.items() for c, _ in spec}


def feature_columns() -> list[str]:
    return [c for spec in FEATURE_SPEC.values() for c, _ in spec]


def resolve_roles(df: pd.DataFrame, last_n: int) -> pd.Series:
    """player_id -> role group, from the matches he started.

    `df` is every match, sorted by player and kickoff. WhoScored labels
    substitutes 'Sub', which says nothing about how they play, so only starts
    count, and they count by role group (a DL and a DR start are both FB).

    The window's most-started role decides: Rice started 12 of his last 15 at
    DMC after a career mostly at MC, and he is a DM now. But when the top two
    are within ROLE_TIE_MARGIN starts, one match could flip it. Over their
    last ten windows 78 of 1,346 players oscillated (Avdullahu DM/CM six
    times, Hato CB/FB five). So a near-tie goes to whichever of the tied
    roles he has started most over his whole history, then to the one he
    started most recently. That cuts it to 47 (reversals 131 -> 72); the
    rest genuinely split their time. A margin of 3 would override clear
    majorities (van den Boomen's 9 CM starts to 6 DM). A player with no
    starts in the window takes his most-started role.
    """
    unknown = set(df["position"].dropna()) - set(ROLE_GROUPS) - {"Sub"}
    if unknown:
        raise DataQualityError(
            f"[quality] WhoScored position codes with no role: {sorted(unknown)}. "
            "Add them to ROLE_GROUPS -- players whose main code is unmapped would "
            "otherwise get the wrong role, or none."
        )
    roles = {}
    for pid, positions in df.groupby("player_id", sort=False)["position"]:
        grp = [ROLE_GROUPS.get(p) if isinstance(p, str) else None for p in positions]
        window = Counter(r for r in grp[-last_n:] if r)
        career = Counter(r for r in grp if r)
        if not career:
            continue
        counts = window or career
        top = max(counts.values())
        margin = ROLE_TIE_MARGIN if window else 0
        tied = [r for r, n in counts.items() if top - n <= margin]
        if len(tied) > 1:
            best = max(career[r] for r in tied)
            tied = [r for r in tied if career[r] == best]
        if len(tied) > 1:
            tied = [next(r for r in reversed(grp) if r in tied)]
        roles[pid] = tied[0]
    return pd.Series(roles, dtype=object)


def role_memberships(df: pd.DataFrame, last_n: int, primary: pd.Series) -> pd.Series:
    """player_id -> {role: window starts} for every role he is compared in,
    his main role first.

    One role per player forced hybrids into one group: Pedri (7 DM, 6 CM
    starts) was compared only with DMs, Hato (7 FB, 6 CB) only with FBs, and
    Güler -- 3 W, 3 WM, 2 CM, 2 AM -- only with CMs. A role he started at
    least SECONDARY_SHARE of his window starts in (and SECONDARY_MIN_STARTS
    times) is his as well: he is ranked in it, found by its searches, and
    his own search covers it. At 30%, 281 of 1,852 players have a second
    role; Rice (12 DM, 3 CM) and Otto (12 CB, 3 FB) stay single.
    """
    window = df[df.groupby("player_id").cumcount(ascending=False) < last_n]
    starts = window.assign(grp=window["position"].map(ROLE_GROUPS)).dropna(subset=["grp"])
    counts = starts[starts["grp"] != "GK"].groupby(["player_id", "grp"]).size()
    totals = counts.groupby(level=0).sum()
    out = {}
    for pid, role in primary.dropna().items():
        # Most starts first; ties alphabetical. A plain sort_values isn't stable,
        # so a tie (Güler's 3 W and 3 WM) came out W, WM on macOS and WM, W on
        # Linux -- and the order decides who wins a tied slot in his search.
        mine = (counts.loc[pid].sort_index().sort_values(ascending=False, kind="stable")
                if pid in totals.index else pd.Series())
        roles = {role: int(mine.get(role, 0))}
        roles.update({r: int(n) for r, n in mine.items() if r != role
                      and n >= SECONDARY_MIN_STARTS and n / totals[pid] >= SECONDARY_SHARE})
        out[pid] = roles
    return pd.Series(out, dtype=object)


def _windowed(matches: pd.DataFrame, last_n: int) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """(every match sorted by player and kickoff, each player's last `last_n`
    of them, the column they were sorted by)."""
    df = matches.copy()

    order = "date" if "date" in df.columns and df["date"].notna().any() else "game_id"
    if order == "game_id":
        log.warning("no kickoff dates — ordering the window by game_id, which is "
                    "only approximately chronological")
    df = df.sort_values(["player_id", order])
    df["_rank"] = df.groupby("player_id").cumcount(ascending=False)
    return df, df[df["_rank"] < last_n], order


def window_matches(matches: pd.DataFrame, last_n: int = 15) -> pd.DataFrame:
    """Each player's last `last_n` match rows: the window every feature is
    summed over. Anything else drawn from "his recent matches" (the site's
    touch maps) should use exactly these."""
    return _windowed(matches, last_n)[1]


def rolling_window(matches: pd.DataFrame, last_n: int = 15) -> pd.DataFrame:
    """Most recent `last_n` matches per player, summed."""
    df, window, order = _windowed(matches, last_n)

    present_counts = [c for c in COUNT_COLS + XG_COLS if c in window.columns]
    agg = {c: "sum" for c in present_counts}
    agg["minutes"] = "sum"
    for c in MEAN_COLS:
        if c in window.columns:
            agg[c] = "mean"

    out = window.groupby("player_id").agg(agg)
    out["matches_in_window"] = window.groupby("player_id").size()

    meta = (
        window.sort_values(order)
        .groupby("player_id")
        .agg(player=("player", "last"), team=("team", "last"),
             league=("league", "last"), age=("age", "last"))
    )
    out = meta.join(out)
    out["starts_in_window"] = (
        (window["position"].notna() & (window["position"] != "Sub"))
        .groupby(window["player_id"]).sum()
    )

    out["role"] = resolve_roles(df, last_n).reindex(out.index)
    members = role_memberships(df, last_n, out["role"]).reindex(out.index)
    out["roles"] = members.map(list, na_action="ignore")   # NaN: no role, dropped in build()
    # Each role's share of his starts across them: how much of his search it gets.
    out["role_weights"] = members.map(
        lambda m: [n / sum(m.values()) for n in m.values()] if sum(m.values()) else [1.0] * len(m),
        na_action="ignore")
    return out.reset_index()


def derive(df: pd.DataFrame) -> pd.DataFrame:
    """Per-90 rates and the proportion features that describe style."""
    df = df.copy()
    nineties = (df["minutes"] / 90.0).replace(0, np.nan)

    for col in COUNT_COLS:
        if col in df.columns:
            df[f"{col}_p90"] = df[col] / nineties

    def share(a: str, b: str) -> pd.Series:
        return (df[a] / df[b].replace(0, np.nan)).astype(float)

    df["pass_accuracy"] = share("passes_ok", "passes")
    df["long_share"] = share("passes_long", "passes")
    df["prog_share"] = share("prog_passes", "passes")
    # A raw success ratio puts one event at an extreme: 182 players sat at
    # exactly 0% or 100% take-on success, mostly CBs with 1-4 attempts, while
    # a player who never tried was NaN and filled downstream. Instead each
    # player gets `k` extra attempts at his role's rate, so never tried -> the
    # role rate, 0 of 3 -> a little below it, 0 of 100 -> well below. k was
    # 20 until the split-half estimates showed it too weak for both: at 20,
    # McNeil's 7 of 10 take-ons ranked 3rd of 146 wingers; at 75 he is out of
    # the top 6 and Yamal's 60 of 120 is 2nd.
    for won, att, name, k in SUCCESS_RATIOS:
        pooled = df.groupby("role")[[won, att]].transform("sum")
        prior = pooled[won] / pooled[att].replace(0, np.nan)
        df[name] = ((df[won] + k * prior) / (df[att] + k)).astype(float)
    # xG and xA, per 90 of the minutes the source covers.
    us90 = (df["xg_covered"] / 90.0).replace(0, np.nan)
    df["np_xg_p90"] = df["np_xg"] / us90
    df["xa_open_p90"] = df["xa_open"] / us90
    # Shot quality. Two tap-ins are not a profile: shrink toward the role's
    # average xG per shot by PRIOR_SHOTS shots, like the success ratios.
    pooled = df.groupby("role")[["np_xg", "np_shots"]].transform("sum")
    prior = pooled["np_xg"] / pooled["np_shots"].replace(0, np.nan)
    df["np_xg_per_shot"] = ((df["np_xg"] + PRIOR_SHOTS * prior)
                            / (df["np_shots"] + PRIOR_SHOTS)).astype(float)
    df["touch_share_att"] = share("touches_att_third", "touches")
    df["touch_share_mid"] = share("touches_mid_third", "touches")
    df["touch_share_def"] = share("touches_def_third", "touches")
    return df


def build(
    matches: pd.DataFrame, last_n: int = 15, min_minutes: int = 450,
    min_starts: int = 5,
) -> pd.DataFrame:
    """matches -> one row per player with every modelling feature.

    min_starts: a minutes floor alone lets in players who mostly come off the
    bench -- Nahuel Estévez cleared 270 with 466 minutes from 3 starts and 12
    cameos, and topped Rice's list at 0.71. Per-90 rates from cameos are
    noisy enough to look like anyone.
    """
    win = rolling_window(matches, last_n=last_n)
    before = len(win)
    kept = win[(win["minutes"] >= min_minutes) & (win["starts_in_window"] >= min_starts)]

    if kept.empty and before:
        # Say what the data actually holds, rather than just that it is empty.
        mins = win["minutes"]
        log.error(
            "no player reaches %d minutes and %d starts. %d players in the pool; the "
            "busiest has %.0f minutes across %d matches (median %.0f), the most "
            "starts is %d. You probably have fewer matches ingested than you think "
            "-- check how far the ingest has got, or lower --min-minutes / "
            "--min-starts to look at what is there.",
            min_minutes, min_starts, before, mins.max(),
            int(win.loc[mins.idxmax(), "matches_in_window"]), mins.median(),
            int(win["starts_in_window"].max()),
        )

    win = kept[kept["role"].notna() & (kept["role"] != "GK")]
    out = derive(win)
    log.info("window: %d of %d players clear %d minutes and %d starts in their "
             "last %d matches", len(out), before, min_minutes, min_starts, last_n)
    return out
