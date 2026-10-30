#!/usr/bin/env python3
"""Export the index as static data for the web app.

    python scripts/export_site.py              # -> web/public/data/*.json
    python scripts/export_site.py --parity     # + expected answers for every player

The deployed site searches in the browser (web/src/engine), so it needs no
server. This writes the style vectors, percentiles and summaries it searches,
each player's place on the style map, and his touch map over the same
window (touches.json, loaded by player pages only), the same index on each
player's last 38 matches for the season view (season/*.json), each completed season's
profile (seasons.json, scout/seasons.py, player pages too), the transfer
test's summary (travel.json, scout/travel.py), the scouting reports
that passed their checks (reports.json, scripts/scouting_reports.py), and
each player's on-ball value over the season view's window (values.json,
scout/values.py).
Derived numbers only. The files are gitignored -- `vercel deploy` uploads
them from here.

--parity also writes web/.parity/expected.json (scout.search's answers for
every player, with and without filters); `npm run test:parity --prefix web`
then checks the TypeScript engine gives the same ones.
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

from api.main import LAST_N, MIN_MINUTES, MIN_STARTS, SEASON_MINUTES, SEASON_N, SEASON_STARTS, load
from scout.config import DATA_PROCESSED
from scout.features_events import build, bucket_map, feature_columns
from scout.pipeline_events import load_matches
from scout import reports, seasons, travel, values
from scout.site_export import bundle, expected, touches, values_doc
from scout.touchmap import window_grids

WEB = Path(__file__).resolve().parent.parent / "web"
OUT = WEB / "public" / "data"


def universe(players: pd.DataFrame) -> dict[int, tuple[float, float]]:
    """Every player on one 2D map of style.

    From the raw per-90s and ratios standardized across all players -- not the
    within-role percentiles the search uses, which put each role on its own
    scale -- so roles form their own regions and hybrids sit between them.
    Trait groups are weighted equally, as in the search.
    """
    fc = [c for c in feature_columns() if c in players.columns]
    X = players[fc].astype(float)
    X = ((X - X.mean()) / X.std(ddof=0)).clip(-3, 3).fillna(0.0)
    buckets = bucket_map()
    counts = pd.Series([buckets[c] for c in fc]).value_counts()
    X = X * np.array([np.sqrt(1.0 / counts[buckets[c]]) for c in fc])
    xy = TSNE(n_components=2, perplexity=35, init="pca", learning_rate="auto",
              random_state=0).fit_transform(X.to_numpy())
    xy = (xy - xy.mean(axis=0)) / np.abs(xy - xy.mean(axis=0)).max()
    # t-SNE's orientation is arbitrary. The map lays itself out from attack to
    # defence (strikers at x -0.80, centre-backs at +0.71); pin that direction
    # so the site can label the axis across re-exports.
    role = players["role"].to_numpy()
    if xy[role == "ST", 0].mean() > xy[role == "CB", 0].mean():
        xy[:, 0] = -xy[:, 0]
    return {int(pid): (float(x), float(y)) for pid, (x, y) in zip(players["player_id"], xy)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parity", action="store_true",
                    help="also write scout.search's answers for every player")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    t = time.time()
    matches = load_matches(None)
    index, meta = load(matches=matches)
    players = build(matches, last_n=LAST_N, min_minutes=MIN_MINUTES, min_starts=MIN_STARTS)
    data = bundle(index, meta, universe(players))
    data["touches"] = touches(window_grids(matches, LAST_N, [p["player_id"] for p in data["players"]]))
    # The landing page's transfer test: do movers still match themselves?
    transitions = travel.run()
    if transitions:
        data["travel"] = travel.site_summary(transitions)
    else:
        print("travel.json skipped: it needs two completed seasons (scout/travel.py SEASONS)")
    # Player pages' season by season, for the seasons that have data.
    done = [s for s in travel.SEASONS if (DATA_PROCESSED / f"player_matches_{s}.parquet").exists()]
    if done:
        data["seasons"] = seasons.site_seasons([p["player_id"] for p in data["players"]], done)
    # Scouting reports that passed their checks (scripts/scouting_reports.py).
    store = DATA_PROCESSED / "reports.json"
    if store.exists():
        data["reports"] = reports.site_reports(json.loads(store.read_text()))

    OUT.mkdir(parents=True, exist_ok=True)
    for name, doc in data.items():
        path = OUT / f"{name}.json"
        path.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")))
        print(f"{path.relative_to(WEB.parent)}: {path.stat().st_size / 1e3:.0f} kB")
    print(f"{len(data['players'])} players, {len(data['vectors'])} style vectors "
          f"in {time.time() - t:.0f}s")

    # The season view: the same index on each player's last 38 matches, loaded
    # by player pages only when someone switches timeframe. No map, no touches.
    season_index, season_meta = load(SEASON_N, SEASON_MINUTES, SEASON_STARTS, matches=matches)
    season = bundle(season_index, season_meta)
    (OUT / "season").mkdir(exist_ok=True)
    for name in ("meta", "players", "vectors"):
        path = OUT / "season" / f"{name}.json"
        path.write_text(json.dumps(season[name], ensure_ascii=False, separators=(",", ":")))
        print(f"{path.relative_to(WEB.parent)}: {path.stat().st_size / 1e3:.0f} kB")
    print(f"season view: {len(season['players'])} players over their last {SEASON_N} matches")

    # On-ball value: attacking VAEP per 90 over the same 38 matches, for the
    # players the season view profiles -- steady enough over a season, not
    # over 15 matches. Loaded by player pages, whichever view they show.
    vals = values.window_values(matches, values.load(), SEASON_N, season_index.players[["player_id", "role"]])
    path = OUT / "values.json"
    path.write_text(json.dumps(values_doc(vals, SEASON_N, season_meta.get("latest_match")),
                               ensure_ascii=False, separators=(",", ":")))
    print(f"{path.relative_to(WEB.parent)}: {path.stat().st_size / 1e3:.0f} kB, {len(vals)} players valued")

    if args.parity:
        for name, ix, doc in (("expected", index, data), ("expected_season", season_index, season)):
            exp = expected(ix, [p["player_id"] for p in doc["players"]])
            path = WEB / ".parity" / f"{name}.json"
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(exp, ensure_ascii=False))
            print(f"{path.relative_to(WEB.parent)}: {len(exp)} expected answers")


if __name__ == "__main__":
    main()
