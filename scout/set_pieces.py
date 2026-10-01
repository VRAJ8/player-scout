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

Duty and the counts use every loaded match (the seasons the index loads),
not the 15-match style window: a regular taker makes ~50 deliveries in 15
matches, about 9 chances -- too few to judge. Quality goes further back, to
every ingested season (history()): it holds from season to season about as
well as one stretch of matches agrees with itself (2023/24-24/25 against
2025/26-26/27, r 0.33 for 77 takers with 60+ deliveries in each; odd
against even matches, r 0.30 at ~90 deliveries a half), so older
deliveries are evidence, not noise. Today's rated takers go from a median
of 58 deliveries to 100. Duty stays recent: who takes them is the coach's
call and changes with the club.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pathlib import Path

from scout.config import DATA_PROCESSED
from scout.quality import DataQualityError, validate

COUNTS = ["set_pieces", "sp_chances", "sp_big_chances", "fk_shots", "fk_goals"]

# Fewer deliveries than this and a player is not rated at all.
MIN_DELIVERIES = 30

# The chance rate is shrunk toward the all-player rate by this many
# pseudo-deliveries. Beta-binomial method of moments on four seasons
# (2023/24 to 2026/27) gives 143-171 at volume floors of 30-150 deliveries;
# split-half reliability (odd vs even matches) 136-205. It was 100, from
# 2025/26 alone, which gives 71-130 -- the other seasons give 140-220 on
# their own. Big chances per delivery (322-400) and direct free-kick
# conversion (13 players with 10+ shots) are too thin to rate, so they are
# shown as counts only.
#
# Understat's xA from set-piece deliveries looks like the better measure --
# it weighs how good each chance was -- but it is noise: split-half r 0.03,
# k ~ 1,700. How dangerous a delivery turns out depends on who attacks it,
# not who takes it. So it is not shown.
PRIOR_DELIVERIES = 150


def history(directory: Path = DATA_PROCESSED) -> pd.DataFrame:
    """Every ingested season's deliveries and chances, per player-match: what
    quality is rated on."""
    frames = []
    for f in sorted(directory.glob("player_matches_*.parquet")):
        try:
            frames.append(pd.read_parquet(f, columns=["player_id", "set_pieces", "sp_chances"]))
        except Exception as exc:  # noqa: BLE001 -- a file from before the set-piece counts
            raise DataQualityError(
                f"[quality] set-piece history: {f.name} has no set-piece counts. It predates "
                "them -- run `python scripts/ingest_events.py --season <season> --reaggregate`."
            ) from exc
    if not frames:
        raise DataQualityError(f"[quality] set-piece history: no player-match files in {directory}")
    return pd.concat(frames, ignore_index=True)


def profile(matches: pd.DataFrame, strict: bool = True,
            history: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per player_id in `matches`: duty and raw counts from them, and
    quality rated on `history` (history() -- every ingested season), or on
    `matches` when there is none. `sp_rated_on` is the deliveries the rating
    rests on."""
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

    q = (p[["sp_deliveries", "sp_chances"]] if history is None else
         history.groupby("player_id")[["set_pieces", "sp_chances"]].sum()
         .rename(columns={"set_pieces": "sp_deliveries"}))
    base = q["sp_chances"].sum() / q["sp_deliveries"].sum()
    rate = (q["sp_chances"] + PRIOR_DELIVERIES * base) / (q["sp_deliveries"] + PRIOR_DELIVERIES)
    rated = q["sp_deliveries"] >= MIN_DELIVERIES
    # NaN means "not a set-piece taker", not missing data: nothing to rate.
    ch100 = (100 * rate).where(rated)
    # Ranked among every rated taker in the history, then kept for those in `matches`.
    p["sp_ch100"] = ch100.reindex(p.index)
    p["sp_pct"] = (100 * ch100.rank(pct=True)).round().reindex(p.index)
    p["sp_rated_on"] = q["sp_deliveries"].reindex(p.index).fillna(0).astype(int)

    p["sp_90"] = p["sp_90"].round(1)
    p["sp_ch100"] = p["sp_ch100"].round(1)
    return p.drop(columns="minutes")
