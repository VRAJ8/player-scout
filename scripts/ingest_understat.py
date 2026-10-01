#!/usr/bin/env python3
"""Pull Understat match data and build per-player-match xG/xA rows.

    python scripts/ingest_understat.py --season 2526
    python scripts/ingest_understat.py --season 2627 --league "ENG-Premier League"
    python scripts/ingest_understat.py --season 2526 --build-only   # no fetching

One request per match, a second apart; raw JSON is cached under
data/raw/understat/, so a rerun only fetches new matches and Ctrl-C is safe.
Writes data/processed/understat_matches_<season>.parquet, then joins it to
the WhoScored player-match rows (scout/understat_join.py) and writes
data/processed/understat_join_<season>.parquet, which the pipeline reads.
Run it after the WhoScored ingest for the same season.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from scout.config import DATA_PROCESSED
from scout.source_understat import (LEAGUES, RAW_DIR, Client, fetch_match, fixtures,
                                    match_path, match_rows)
from scout.files import write_parquet_atomic
from scout.understat_join import join

log = logging.getLogger(__name__)


def fixtures_path(league: str, season: str) -> Path:
    return RAW_DIR / f"{league}_{season}" / "fixtures.parquet"


def fetch_league(client: Client, league: str, season: str) -> None:
    fx = fixtures(client, league, season)
    fixtures_path(league, season).parent.mkdir(parents=True, exist_ok=True)
    fx.to_parquet(fixtures_path(league, season), index=False)
    todo = [g for g in fx["us_game_id"] if not match_path(league, season, g).exists()]
    print(f"{league} {season}: {len(fx)} played, {len(todo)} to fetch", flush=True)
    for i, g in enumerate(todo, 1):
        fetch_match(client, league, season, g)
        if i % 50 == 0 or i == len(todo):
            print(f"  {league}: {i}/{len(todo)}", flush=True)


def build_season(season: str) -> pd.DataFrame:
    frames = []
    for league in LEAGUES:
        fp = fixtures_path(league, season)
        if not fp.exists():
            continue
        fx = fx_all = pd.read_parquet(fp)
        fx = fx[[match_path(league, season, g).exists() for g in fx["us_game_id"]]]
        if len(fx) < len(fx_all):
            print(f"  !! {league}: {len(fx_all) - len(fx)} fixtures not fetched yet")
        for m in fx.itertuples():
            rows = match_rows(json.loads(match_path(league, season, m.us_game_id).read_text()))
            if rows.empty:
                print(f"  !! {league} game {m.us_game_id} ({m.home}-{m.away}, {m.date[:10]}): "
                      "Understat has no data for it -- skipped")
                continue
            rows["us_game_id"], rows["date"] = m.us_game_id, m.date
            rows["home"], rows["away"], rows["league"] = m.home, m.away, league
            frames.append(rows)
    df = pd.concat(frames, ignore_index=True)
    df["season"] = season
    out = DATA_PROCESSED / f"understat_matches_{season}.parquet"
    df.to_parquet(out, index=False)
    print(f"wrote {len(df)} player-match rows from {df['us_game_id'].nunique()} "
          f"matches -> {out}")
    print(df.groupby("league")["us_game_id"].nunique().to_string())
    return df


def join_season(season: str, us: pd.DataFrame) -> None:
    ws = pd.read_parquet(DATA_PROCESSED / f"player_matches_{season}.parquet")
    out, report = join(ws, us)
    path = DATA_PROCESSED / f"understat_join_{season}.parquet"
    write_parquet_atomic(out, path)  # the API reloads when this changes

    m = ws.merge(out[["game_id", "player_id"]].assign(hit=True),
                 on=["game_id", "player_id"], how="left")
    m["hit"] = m["hit"].fillna(False).astype(bool)
    print(f"\njoined {len(out)} rows -> {path}")
    for league, g in m.groupby("league"):
        r = report.get(league, {})
        print(f"  {league:20} games {r.get('matched_games', 0)}/{r.get('ws_games', 0)}  "
              f"minutes covered {g.loc[g['hit'], 'minutes'].sum() / g['minutes'].sum():.1%}")
    print(f"  player-match pairings dropped (vote or one-off loose name): "
          f"{report['_pair_rows_dropped']}; one-off loose names: "
          f"{report['_loose_one_off_pairings_dropped']}")
    for league, gid, team, strong, n in report["_bad_rosters"]:
        print(f"  !! {league} game {gid}: Understat roster isn't {team}'s "
              f"({strong} of {n} names match) -- skipped")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", required=True, help="e.g. 2526")
    ap.add_argument("--league", choices=list(LEAGUES))
    ap.add_argument("--build-only", action="store_true",
                    help="skip fetching; rebuild the season file from cached JSON")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    if not args.build_only:
        client = Client(delay=args.delay)
        for league in [args.league] if args.league else list(LEAGUES):
            fetch_league(client, league, args.season)
    join_season(args.season, build_season(args.season))


if __name__ == "__main__":
    main()
