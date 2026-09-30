"""Turn player-match event aggregates into style vectors.

The unit here is a match, not a season, which is what event data buys us.
A scout asking "who plays like this player" means now -- his last fifteen
matches -- not his cumulative output since August. Season totals were only
ever an approximation of that, forced on us by what the old source
published.

Ordering of operations:

1. Resolve position    -- WhoScored labels substitutes 'Sub', so a player's
                          role comes from the matches he started, within
                          the same window the features use.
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

import numpy as np
import pandas as pd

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

# Understat, summed like the counts but rated per 90 of the minutes Understat
# covers (us_covered), not all minutes -- see pipeline_events.attach_understat.
# Penalties and set-piece xA stay out, as set pieces do everywhere in style.
UNDERSTAT_COLS = ["np_xg", "np_shots", "xa_open", "us_covered"]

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
# matches, both seasons) gives 30 on players with 20+ shots and 31 with 40+.
PRIOR_SHOTS = 30


def bucket_map() -> dict[str, str]:
    return {c: b for b, spec in FEATURE_SPEC.items() for c, _ in spec}


def feature_columns() -> list[str]:
    return [c for spec in FEATURE_SPEC.values() for c, _ in spec]


def resolve_positions(matches: pd.DataFrame) -> pd.Series:
    """A player's role, from the matches where he actually started.

    WhoScored gives substitutes the position 'Sub', which says nothing about
    how they play. Take the most common real position instead.
    """
    real = matches[matches["position"].notna() & (matches["position"] != "Sub")]
    modal = real.groupby("player_id")["position"].agg(
        lambda s: s.value_counts().idxmax()
    )
    return modal


def rolling_window(matches: pd.DataFrame, last_n: int = 15) -> pd.DataFrame:
    """Most recent `last_n` matches per player, summed."""
    df = matches.copy()

    order = "date" if "date" in df.columns and df["date"].notna().any() else "game_id"
    if order == "game_id":
        log.warning("no kickoff dates — ordering the window by game_id, which is "
                    "only approximately chronological")
    df = df.sort_values(["player_id", order])
    df["_rank"] = df.groupby("player_id").cumcount(ascending=False)
    window = df[df["_rank"] < last_n]

    present_counts = [c for c in COUNT_COLS + UNDERSTAT_COLS if c in window.columns]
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

    # Role from the same matches the features come from. Taken over the
    # whole history, Rice was a CM (21 MC starts vs 18 DMC over two seasons)
    # while his window was 12 of 15 at DMC -- so he was compared with CMs,
    # and Kimmich and Rodri could never appear. Fall back to the whole
    # history only for a player with no starts in the window.
    role = resolve_positions(window).combine_first(resolve_positions(matches))
    out["role"] = role.reindex(out.index).map(ROLE_GROUPS)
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
    # Understat, per 90 of the minutes it covers.
    us90 = (df["us_covered"] / 90.0).replace(0, np.nan)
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
