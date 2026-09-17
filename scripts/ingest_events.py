#!/usr/bin/env python3
"""Pull WhoScored event streams and aggregate them to player-match rows.

    python scripts/ingest_events.py --season 2627            # current season
    python scripts/ingest_events.py --season 2526            # full season (slow)
    python scripts/ingest_events.py --season 2627 --league "ENG-Premier League"

Resumable: every match is cached twice -- soccerdata keeps the raw JSON, and
we keep the aggregated rows. Re-running skips anything already done, so an
interrupted run costs nothing. Ctrl-C is safe.
"""
import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import soccerdata as sd

from scout.config import DATA_PROCESSED, DATA_RAW, LEAGUES
from scout.source_whoscored import aggregate_match, load_match

log = logging.getLogger(__name__)


def ingest_league_season(league: str, season: str, limit: int | None = None) -> pd.DataFrame:
    cache_dir = DATA_RAW / "events" / f"{league.replace(' ', '_')}__{season}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    ws = sd.WhoScored(leagues=[league], seasons=season)
    sched = ws.read_schedule().reset_index()
    game_ids = [int(g) for g in sched["game_id"].dropna().unique()]
    if limit:
        game_ids = game_ids[:limit]
    log.info("%s %s: %d fixtures", league, season, len(game_ids))

    frames, fetched, skipped, failed = [], 0, 0, 0
    for i, gid in enumerate(game_ids, 1):
        out = cache_dir / f"{gid}.parquet"
        if out.exists():
            frames.append(pd.read_parquet(out))
            skipped += 1
            continue
        try:
            ws.read_events(match_id=gid)  # populates soccerdata's JSON cache
            raw = _find_raw(ws, gid)
            if raw is None:
                failed += 1
                continue
            events, players = load_match(raw)
            df = aggregate_match(events, players)
            df["game_id"] = gid
            df["league"] = league
            df["season"] = season
            df.to_parquet(out, index=False)
            frames.append(df)
            fetched += 1
        except KeyboardInterrupt:
            log.warning("interrupted — %d matches already cached", fetched + skipped)
            break
        except Exception as exc:
            log.warning("  game %s failed: %s", gid, exc)
            failed += 1
        if i % 10 == 0:
            log.info("  %d/%d (%d new, %d cached, %d failed)",
                     i, len(game_ids), fetched, skipped, failed)
        time.sleep(0.5)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _find_raw(ws, game_id: int) -> Path | None:
    """Locate the raw match JSON soccerdata just cached."""
    hits = list(Path(ws.data_dir).rglob(f"{game_id}.json"))
    return hits[0] if hits else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="2627")
    ap.add_argument("--league", help="one league; default is all configured")
    ap.add_argument("--limit", type=int, help="first N matches per league (for testing)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    leagues = [args.league] if args.league else list(LEAGUES)

    all_frames = []
    for league in leagues:
        print(f"\n########## {league} {args.season} ##########")
        try:
            df = ingest_league_season(league, args.season, limit=args.limit)
        except Exception as exc:
            print(f"!! {league} failed: {exc}")
            continue
        if not df.empty:
            all_frames.append(df)
            print(f"  -> {len(df)} player-match rows")

    if not all_frames:
        raise SystemExit("nothing ingested")

    out = DATA_PROCESSED / f"player_matches_{args.season}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    combined = pd.concat(all_frames, ignore_index=True)
    combined.to_parquet(out, index=False)
    print(f"\nwrote {len(combined)} player-match rows x {combined.shape[1]} cols -> {out}")
    print(combined.groupby('league')['game_id'].nunique().to_string())


if __name__ == "__main__":
    main()
