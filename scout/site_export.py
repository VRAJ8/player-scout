"""The static data bundle the web app searches in the browser.

The deployed site has no server: bundle() turns the index into three JSON
documents and web/src/engine reproduces scout.search on them. Derived numbers
only -- style vectors, within-role percentiles, per-90 figures, similarity
inputs. No match rows, no events.

touches() encodes each player's touch map (scout.touchmap) for the site's
heatmaps: a grid of counts relative to his busiest cell, plus his exact share
of touches in each third and lane.

expected() runs scout.search for a list of queries, so the TypeScript engine
can be checked against it: on a synthetic fixture in CI, and on the real
bundle locally (scripts/export_site.py --parity).
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from scout.features_events import FEATURE_SPEC, bucket_map
from scout.search import BUCKET_LABELS, LABELS, POOL, search
from scout.similarity import ScoutIndex

SUMMARY = ["player_id", "player", "team", "league", "role", "age", "minutes",
           "matches_in_window", "npxg90", "xa90", "sp_90", "sp_ch100", "sp_pct",
           "sp_deliveries", "sp_chances", "sp_big_chances", "fk_shots", "fk_goals"]
# 9 dp: at 6, rounding moved cosines by ~1e-6, enough to swap Rafa Marín and
# James Tarkowski (0.37118958 vs 0.37118951) against Python's order.
VECTOR_DIGITS = 9


def _num(v, digits: int = 4):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if math.isnan(f) else round(f, digits)
    return v


def bundle(index: ScoutIndex, meta: dict, universe: dict[int, tuple[float, float]] | None = None) -> dict:
    """{"meta": ..., "players": [...], "vectors": [...]} for the web app."""
    fc = index.feature_cols
    buckets = bucket_map()
    pct = index.frame.attrs["percentiles"]
    if "is_primary" in pct.columns:
        pct = pct[pct["is_primary"]]
    pct = pct.set_index("player_id")[fc]

    players, vectors = [], []
    for _, row in index.players.iterrows():
        pid = int(row["player_id"])
        rows = index.rows(pid)
        p = {k: _num(row[k]) if k in row.index else None for k in SUMMARY}
        p["player_id"] = pid
        p["roles"] = rows["position_group"].tolist()
        p["pct"] = [_num(x, 4) for x in pct.loc[pid].to_numpy()]
        if universe is not None and pid in universe:
            p["xy"] = [round(universe[pid][0], 4), round(universe[pid][1], 4)]
        players.append(p)
        for _, r in rows.iterrows():
            # Weights at full precision: they split a hybrid's slots, and
            # rounding 7/12 to 0.583333 turned an exact 17.5/12.5 tie into a
            # different split in the browser than in Python.
            vectors.append([pid, r["position_group"], float(r.get("role_weight", 1.0)),
                            bool(r["is_primary"]),
                            [round(float(x), VECTOR_DIGITS) for x in r[fc].to_numpy(dtype=float)]])

    features = [{"key": f, "label": LABELS.get(f, f), "bucket": buckets[f],
                 "bucket_label": BUCKET_LABELS.get(buckets[f], buckets[f])}
                for spec in FEATURE_SPEC.values() for f, _ in spec if f in fc]
    return {
        "meta": {**meta, "features": features, "pool": POOL,
                 "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        "players": players,
        "vectors": vectors,
    }


# One character per cell: 62 levels of a player's busiest cell.
TOUCH_LEVELS = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def touches(grids: dict[int, np.ndarray]) -> dict:
    """{"grid": [cols, rows], "players": {id: [touches, cells, zones]}}.

    cells: one TOUCH_LEVELS character per cell, rows from the team's left
    touchline to its right, each row from its own goal line to the
    opponent's -- the pitch as drawn attacking to the right. Relative to his
    busiest cell, so it shows where he plays, not how much.
    zones: % of his touches in his own, the middle and the final third, then
    down the left, the centre and the right (exact, not from the levels).
    """
    out = {}
    rows = cols = 0
    for pid, g in grids.items():
        g = np.asarray(g, dtype=float)
        rows, cols = g.shape
        n = g.sum()
        if n == 0:
            continue
        top = TOUCH_LEVELS[-1]
        levels = np.rint(g / g.max() * (len(TOUCH_LEVELS) - 1)).astype(int)
        cells = "".join(TOUCH_LEVELS[v] for v in levels[::-1].ravel())
        assert top in cells
        c3, r3 = cols // 3, rows // 3
        zones = [g[:, :c3].sum(), g[:, c3:2 * c3].sum(), g[:, 2 * c3:].sum(),
                 g[2 * r3:].sum(), g[r3:2 * r3].sum(), g[:r3].sum()]
        out[str(int(pid))] = [int(n), cells, [round(100 * z / n, 1) for z in zones]]
    return {"grid": [cols, rows], "players": out}


def values_doc(vals: pd.DataFrame, last_n: int, through: str | None) -> dict:
    """On-ball value (scout/values.window_values) for player pages:
    {"window", "through", "parts", "medians": {role: per 90},
     "players": {id: [role, minutes, percentile 0-100, per 90, [per 90 by part]]}}."""
    from scout.values import PARTS

    players = {
        str(int(r.player_id)): [r.role, int(round(r.minutes)), int(round(100 * r.pct)), round(float(r.vaep90), 3),
                                [round(float(getattr(r, p + "90")), 3) for p in PARTS]]
        for r in vals.itertuples()}
    medians = {role: round(float(m), 3) for role, m in vals.groupby("role")["vaep90"].median().items()}
    return {"window": last_n, "through": through, "parts": list(PARTS), "medians": medians, "players": players}


QUERIES = [{}, {"set_pieces": 70}, {"level": 80}, {"max_age": 23},
           {"set_pieces": 70, "level": 80},
           {"focus": "passing_volume"}, {"focus": "shooting"}, {"focus": "defending", "level": 80}]


def expected(index: ScoutIndex, player_ids: list[int], queries=QUERIES, n: int = 10) -> list[dict]:
    """scout.search's answers, to check the TypeScript engine against."""
    out = []
    for pid in player_ids:
        for q in queries:
            found = search(index, int(pid), n=n, **q)
            r = found.results
            out.append({
                "player_id": int(pid), "query": q,
                "ids": [int(x) for x in r["player_id"]],
                "similarity": [round(float(x), 6) for x in r["similarity"]],
                "as": r["as"].tolist() if "as" in r else [],
                "rank": [int(x) for x in r["rank"]] if "rank" in r else [],
                "filters": found.filters, "empty_reason": found.empty_reason,
                "notes": found.notes,
            })
    return out
