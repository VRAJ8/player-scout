"""Turn the raw FBref table into comparable playing-style vectors.

The central idea: style is ratios, not volumes.

Two players can both make 60 passes a game and play nothing alike. What
separates them is the *shape* of those 60 passes -- how long, how far
forward, from which third of the pitch. So alongside the per-90 rates we
derive share and intensity features (touches in the final third as a
fraction of all touches, progressive distance per pass, take-ons per
touch) which describe how a player uses the ball rather than how often
they get it.

Pipeline order, each step earning its place:

1. Minutes filter     -- per-90 numbers from small samples are noise.
2. Derived ratios     -- the style features described above.
3. Per-90 conversion  -- otherwise you rank by playing time.
4. Possession adjust  -- defensive volume scales with how little of the
                         ball your team has; without this every midfielder
                         at a relegation side looks like a destroyer.
5. Percentile rank    -- within position group, because the raw scales are
                         wildly different and heavily skewed.
6. Centre at zero     -- THE fix for the compressed-similarity problem.
                         Percentiles live in [0,1], so every vector points
                         into the same corner of the space and cosine
                         similarity reads 0.95+ for everyone. Subtracting
                         0.5 re-centres on the average player, and
                         similarity becomes "do these two deviate from
                         average in the same directions".
7. Bucket weighting   -- FBref gives ~20 passing columns and ~8 defensive
                         ones. Left alone, passing would dominate purely by
                         column count. Each trait bucket is scaled to
                         contribute equally.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from scout.config import LEAGUES, MIN_MINUTES

ID_COLS = ["player", "team", "league", "season", "pos", "age", "age_now", "born", "nation"]

# --- feature specification -------------------------------------------------
# kind: "count" -> divide by 90s   |   "rate" -> already a rate, leave alone
#
# Buckets are weighted equally, so adding a column to a bucket dilutes the
# others inside it rather than inflating the bucket as a whole.

FEATURE_SPEC: dict[str, list[tuple[str, str]]] = {
    "shooting": [
        ("shooting_standard_sh", "count"),
        ("shooting_standard_sot/90", "rate"),
        ("shooting_standard_g/sh", "rate"),
        ("standard_per_90_minutes_g-pk", "rate"),
        ("possession_touches_att_pen", "count"),
    ],
    "creation": [
        ("goal_shot_creation_sca_sca90", "rate"),
        ("goal_shot_creation_gca_gca90", "rate"),
        ("passing_kp", "count"),
        ("passing_ppa", "count"),
        ("passing_crspa", "count"),
        ("standard_per_90_minutes_ast", "rate"),
        ("goal_shot_creation_sca_types_passlive", "count"),
        ("goal_shot_creation_sca_types_to", "count"),
    ],
    "passing": [
        ("passing_total_att", "count"),
        ("passing_total_cmp%", "rate"),
        ("passing_short_cmp%", "rate"),
        ("passing_medium_cmp%", "rate"),
        ("passing_long_cmp%", "rate"),
        ("pass_share_short", "rate"),
        ("pass_share_long", "rate"),
    ],
    "progression": [
        ("passing_1/3", "count"),
        ("passing_total_prgdist", "count"),
        ("possession_carries_prgdist", "count"),
        ("possession_carries_1/3", "count"),
        ("possession_carries_cpa", "count"),
        ("prgdist_per_pass", "rate"),
    ],
    "carrying": [
        ("possession_carries_carries", "count"),
        ("possession_take-ons_att", "count"),
        ("possession_take-ons_succ%", "rate"),
        ("possession_carries_mis", "count"),
        ("possession_carries_dis", "count"),
        ("carry_dist_per_carry", "rate"),
        ("takeon_rate", "rate"),
    ],
    "receiving": [
        ("possession_rec", "count"),
        ("possession_touches_touches", "count"),
        ("touch_share_att_3rd", "rate"),
        ("touch_share_mid_3rd", "rate"),
        ("touch_share_def_3rd", "rate"),
        ("touch_share_att_pen", "rate"),
    ],
    "defending": [
        ("defense_tackles_tkl", "count"),
        ("defense_int", "count"),
        ("defense_blocks_blocks", "count"),
        ("defense_clr", "count"),
        ("defense_challenges_tkl%", "rate"),
        ("tackle_share_att_3rd", "rate"),
        ("tackle_share_def_3rd", "rate"),
    ],
    "physical": [
        ("misc_performance_fls", "count"),
        ("misc_performance_fld", "count"),
        ("misc_performance_crdy", "count"),
        ("misc_performance_off", "count"),
        ("misc_performance_crs", "count"),
    ],
    "set_pieces": [
        ("passing_types_pass_types_ck", "count"),
        ("passing_types_pass_types_fk", "count"),
        ("passing_types_pass_types_dead", "count"),
    ],
}

# Defensive volume scales with how much defending the team has to do.
PADJ_COLUMNS = {
    "defense_tackles_tkl",
    "defense_int",
    "defense_blocks_blocks",
    "defense_clr",
}

POSITION_GROUPS = {"GK": "GK", "DF": "DF", "MF": "MF", "FW": "FW"}


def bucket_map() -> dict[str, str]:
    """column -> trait bucket, straight from FEATURE_SPEC."""
    return {col: bucket for bucket, spec in FEATURE_SPEC.items() for col, _ in spec}


def add_current_age(df: pd.DataFrame, today: date | None = None) -> pd.DataFrame:
    """FBref reports age as of 1 August of the season in question.

    That is the correct age for judging the *performance* -- a 17-year-old's
    numbers mean something different from a 27-year-old's. But it is not the
    player's age today, and on a season two years old the gap is jarring:
    Kenan Yildiz reads as 19 in 2024/25 data when he is 21 now.

    So we keep both. `age` stays as-shipped (age during the season) and
    `age_now` is what a scout actually wants to filter on.
    """
    df = df.copy()
    today = today or date.today()
    if "season" not in df.columns or "age" not in df.columns:
        return df

    season_start = pd.to_numeric(
        df["season"].astype(str).str[:2], errors="coerce"
    ) + 2000
    # FBref's season boundary is 1 August.
    elapsed = today.year - season_start - (1 if today.month < 8 else 0)
    df["age_now"] = pd.to_numeric(df["age"], errors="coerce") + elapsed
    return df


def assign_position_group(pos: str) -> str:
    if not isinstance(pos, str) or not pos:
        return "UNK"
    return POSITION_GROUPS.get(pos.split(",")[0].strip().upper(), "UNK")


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a / b.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)


def derive(df: pd.DataFrame) -> pd.DataFrame:
    """Build the ratio features. These describe style independent of volume."""
    df = df.copy()
    touches = df.get("possession_touches_touches")
    passes = df.get("passing_total_att")
    carries = df.get("possession_carries_carries")
    tackles = df.get("defense_tackles_tkl")

    if touches is not None:
        for third in ("att_3rd", "mid_3rd", "def_3rd", "att_pen"):
            col = f"possession_touches_{third}"
            if col in df:
                df[f"touch_share_{third}"] = _safe_div(df[col], touches)
        if "possession_take-ons_att" in df:
            df["takeon_rate"] = _safe_div(df["possession_take-ons_att"], touches)

    if passes is not None:
        if "passing_total_prgdist" in df:
            df["prgdist_per_pass"] = _safe_div(df["passing_total_prgdist"], passes)
        for length in ("short", "long"):
            col = f"passing_{length}_att"
            if col in df:
                df[f"pass_share_{length}"] = _safe_div(df[col], passes)

    if carries is not None and "possession_carries_totdist" in df:
        df["carry_dist_per_carry"] = _safe_div(df["possession_carries_totdist"], carries)

    if tackles is not None:
        for third in ("att_3rd", "def_3rd"):
            col = f"defense_tackles_{third}"
            if col in df:
                df[f"tackle_share_{third}"] = _safe_div(df[col], tackles)

    return df


def prepare(df: pd.DataFrame, min_minutes: int = MIN_MINUTES) -> pd.DataFrame:
    """Filter, derive, per-90 and possession-adjust."""
    df = df.copy()
    df.columns = [str(c).lower().strip().replace(" ", "_") for c in df.columns]

    if "90s" not in df.columns:
        raise KeyError("expected a '90s' column")
    df["90s"] = pd.to_numeric(df["90s"], errors="coerce")
    df["minutes"] = df["90s"] * 90
    df = df[df["minutes"] >= min_minutes].copy()

    df = add_current_age(df)

    df["position_group"] = df["pos"].apply(assign_position_group)
    df = df[~df["position_group"].isin(["UNK", "GK"])].copy()

    df = derive(df)

    # Which spec'd features actually exist in this data?
    feature_cols, bucket_of, missing = [], {}, []
    for bucket, spec in FEATURE_SPEC.items():
        for col, kind in spec:
            if col not in df.columns:
                missing.append(col)
                continue
            df[col] = pd.to_numeric(df[col], errors="coerce")
            if kind == "count":
                df[col] = _safe_div(df[col], df["90s"])
            feature_cols.append(col)
            bucket_of[col] = bucket
    if missing:
        print(f"[features] {len(missing)} spec'd columns absent: {missing}")

    # Possession adjustment. We have no team-possession column from this
    # source, so use the player's own share of defensive-third touches as a
    # proxy for how much defending their side does.
    if "touch_share_def_3rd" in df.columns:
        exposure = df["touch_share_def_3rd"].fillna(df["touch_share_def_3rd"].median())
        adj = (exposure.median() / exposure.clip(lower=0.01)) ** 0.5
        for col in feature_cols:
            if col in PADJ_COLUMNS:
                df[col] = df[col] * adj

    df.attrs["feature_cols"] = feature_cols
    df.attrs["bucket_of"] = bucket_of
    return df


def add_league_strength(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["league_strength"] = (
        df["league"].map({k: v["strength"] for k, v in LEAGUES.items()}).fillna(0.70)
    )
    return df


def style_frame(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    bucket_of: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Percentile-rank within position group, centre at zero, weight buckets."""
    feature_cols = feature_cols or df.attrs.get("feature_cols")
    bucket_of = bucket_of or df.attrs.get("bucket_of") or bucket_map()
    if not feature_cols:
        raise ValueError("run prepare() first")

    ranked = df.groupby("position_group")[feature_cols].rank(pct=True)
    ranked = ranked.fillna(0.5)

    # Centre: this is what makes cosine similarity discriminate at all.
    centred = ranked - 0.5

    # Equal weight per bucket, spread across its columns.
    counts: dict[str, int] = {}
    for col in feature_cols:
        counts[bucket_of.get(col, "misc")] = counts.get(bucket_of.get(col, "misc"), 0) + 1
    weights = pd.Series(
        {col: np.sqrt(1.0 / counts[bucket_of.get(col, "misc")]) for col in feature_cols}
    )
    weighted = centred.mul(weights, axis=1)

    meta = [c for c in ID_COLS + ["position_group", "minutes", "league_strength"] if c in df.columns]
    out = pd.concat(
        [df[meta].reset_index(drop=True), weighted.reset_index(drop=True)], axis=1
    )
    out.attrs["feature_cols"] = feature_cols
    out.attrs["bucket_of"] = bucket_of
    # Keep the uncentred percentiles around -- they are what a scouting
    # report should display ("83rd percentile for progressive carries").
    out.attrs["percentiles"] = pd.concat(
        [df[meta].reset_index(drop=True), ranked.reset_index(drop=True)], axis=1
    )
    return out


# Back-compat for the earlier CLI.
percentile_frame = style_frame
