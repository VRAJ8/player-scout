"""Set-piece profile: does he take them, and are his deliveries any good?

Kept out of the style vector on purpose -- who takes set pieces is the
coach's call and depends on who else is in the team, so it says nothing
about how a player plays. But a scout still asks the question, so it is
answered here, separately, and shown next to the similarity results.

Two things a raw count conflates:

- duty     deliveries per 90 (corners + attacking-third free kicks)
- quality  chances created per 100 deliveries

They come apart badly. In 2025/26 Rice took 149 deliveries at 16 chances
per 100, below the median regular taker; Ward-Prowse took 62 at 29; Olise
105 at under 10.

Uses every loaded match, not the 15-match style window: a regular taker
makes ~50 deliveries in 15 matches, about 9 chances -- too few to judge --
and delivery skill changes more slowly than form.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scout.quality import DataQualityError, validate

COUNTS = ["set_pieces", "sp_chances", "sp_big_chances", "fk_shots", "fk_goals"]

# Fewer deliveries than this and a player is not rated at all.
MIN_DELIVERIES = 30

# The chance rate is shrunk toward the all-player rate by this many
# pseudo-deliveries. Beta-binomial method of moments on two seasons gives
# 67-152 depending on the volume floor. Big chances per delivery (322-400)
# and direct free-kick conversion (13 players with 10+ shots) are too thin
# to rate, so they are shown as counts only. Split-half reliability (odd vs
# even matches, 115 takers with 60+ deliveries) agrees: k ~ 119.
#
# Understat's xA from set-piece deliveries looks like the better measure --
# it weighs how good each chance was -- but it is noise: split-half r 0.03,
# k ~ 1,700. How dangerous a delivery turns out depends on who attacks it,
# not who takes it. So it is not shown.
PRIOR_DELIVERIES = 100


def profile(matches: pd.DataFrame, strict: bool = True) -> pd.DataFrame:
    """One row per player_id: volume, rated quality, and raw counts."""
    missing = [c for c in COUNTS if c not in matches.columns]
    if missing:
        raise DataQualityError(
            f"[quality] set-piece profile: no {', '.join(missing)} in the match data. "
            "It predates the set-piece counts -- run "
            "`python scripts/ingest_events.py --season <season> --reaggregate`."
        )

    p = matches.groupby("player_id")[COUNTS + ["minutes"]].sum()
    # A column of zeros here is a parser bug (a renamed Opta qualifier), the
    # same failure as through_balls, so the style gate's constant check runs.
    validate(p, COUNTS, label="set-piece profile", strict=strict)

    p = p.rename(columns={"set_pieces": "sp_deliveries"})
    p["sp_90"] = p["sp_deliveries"] / (p["minutes"] / 90.0).replace(0, np.nan)

    base = p["sp_chances"].sum() / p["sp_deliveries"].sum()
    rate = (p["sp_chances"] + PRIOR_DELIVERIES * base) / (p["sp_deliveries"] + PRIOR_DELIVERIES)
    rated = p["sp_deliveries"] >= MIN_DELIVERIES
    # NaN means "not a set-piece taker", not missing data: nothing to rate.
    p["sp_ch100"] = (100 * rate).where(rated)
    p["sp_pct"] = (100 * p["sp_ch100"].rank(pct=True)).round()

    p["sp_90"] = p["sp_90"].round(1)
    p["sp_ch100"] = p["sp_ch100"].round(1)
    return p.drop(columns="minutes")
