"""Fail loudly when a data source stops giving us data.

This module exists because of a specific, expensive mistake. FBref removed
its advanced stats in January 2026 after Opta terminated their agreement.
The pages kept loading. The rows were all still there. Every stat cell was
simply empty. The pipeline carried on, filled the missing percentiles with
0.5, and produced confident, plausible-looking nonsense -- Bellingham's
closest match was a winger, computed from ten features with the entire
passing, carrying and defending signal absent.

Nothing in the code complained, because nothing in the code was checking.

The rule now: a feature that is mostly empty is a broken feature, and a
pipeline running on broken features stops rather than guesses.
"""
from __future__ import annotations

import logging

import pandas as pd

log = logging.getLogger(__name__)


class DataQualityError(RuntimeError):
    """Raised when the input data is too incomplete to model."""


def fill_report(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Per-feature fill rate and distinct-value count, worst first."""
    rows = []
    for col in feature_cols:
        if col not in df.columns:
            rows.append({"feature": col, "present": False, "fill_rate": 0.0, "distinct": 0})
        else:
            rate = float(df[col].notna().mean()) if len(df) else 0.0
            rows.append({"feature": col, "present": True, "fill_rate": rate,
                         "distinct": int(df[col].nunique(dropna=True))})
    return pd.DataFrame(rows).sort_values("fill_rate").reset_index(drop=True)


def constant_features(report: pd.DataFrame, min_fill: float) -> pd.DataFrame:
    """Features that are filled in but hold one value for every player.

    Fill rate can't see these: through_balls was 100% filled and 0 for every
    player in both seasons, because the parser looked for Opta's qualifier
    "ThroughBall" and the data spells it "Throughball". A column with no
    variation carries no signal, so it is a bug, never a gap.
    """
    return report[report["present"] & (report["fill_rate"] >= min_fill)
                  & (report["distinct"] <= 1)]


def validate(
    df: pd.DataFrame,
    feature_cols: list[str],
    min_fill: float = 0.5,
    max_broken_share: float = 0.2,
    label: str = "dataset",
    strict: bool = True,
) -> pd.DataFrame:
    """Check that the features we intend to model on actually contain data.

    Parameters
    ----------
    min_fill
        A feature must be non-null for at least this share of rows.
    max_broken_share
        If more than this share of features fail, the dataset is unusable
        and we stop. A couple of missing columns is a gap; half of them
        missing means the source changed underneath us.
    strict
        Raise on failure. Set False to warn and continue (useful when
        deliberately exploring a new source).
    """
    # An empty frame has a NaN fill rate for every column, and NaN < min_fill
    # is False -- so without this check the gate reports "all features
    # present" on a dataset with no rows at all. That is precisely the kind
    # of silent pass this module exists to prevent.
    if len(df) == 0:
        msg = f"[quality] {label}: no rows at all ({len(feature_cols)} features expected)"
        if strict:
            raise DataQualityError(
                msg + "\n\nSomething upstream filtered everything out -- check the "
                      "minutes threshold and the window size before touching the features."
            )
        log.warning(msg)
        return fill_report(df, feature_cols)

    report = fill_report(df, feature_cols)

    # One constant feature is enough to stop: unlike a sparse column, it is
    # never the source thinning out -- it is our parsing, and it silently
    # removes a dimension from every similarity score.
    constant = constant_features(report, min_fill)
    if not constant.empty:
        msg = (f"[quality] {label}: {len(constant)} feature(s) hold one value "
               f"for every player: {', '.join(constant['feature'])}")
        if strict:
            raise DataQualityError(
                msg + "\n\nCheck the event parser for these (e.g. an Opta "
                      "qualifier name that doesn't match the data)."
            )
        log.warning(msg)

    broken = report[report["fill_rate"] < min_fill]
    share = len(broken) / max(len(report), 1)

    if broken.empty:
        log.info("[quality] %s: all %d features present", label, len(report))
        return report

    lines = [
        f"[quality] {label}: {len(broken)}/{len(report)} features below "
        f"{min_fill:.0%} fill ({share:.0%} of the feature set)"
    ]
    for _, r in broken.head(15).iterrows():
        state = "MISSING COLUMN" if not r["present"] else f"{r['fill_rate']:.1%} filled"
        lines.append(f"    {r['feature']:<40} {state}")
    if len(broken) > 15:
        lines.append(f"    ... and {len(broken) - 15} more")
    message = "\n".join(lines)

    if share > max_broken_share and strict:
        raise DataQualityError(
            message
            + "\n\nThis usually means the data source changed, not that the code "
              "broke. Check whether the provider still publishes these fields "
              "before adjusting thresholds."
        )
    log.warning(message)
    return report
