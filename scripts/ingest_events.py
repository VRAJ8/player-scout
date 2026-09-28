#!/usr/bin/env python3
"""Pull WhoScored event streams and aggregate them to player-match rows.

    python scripts/ingest_events.py --season 2627            # current season
    python scripts/ingest_events.py --season 2526            # full season (slow)
    python scripts/ingest_events.py --season 2627 --league "ENG-Premier League"

Two things make this bearable:

* The fixture list is fetched ONCE per league-season, not once per match.
  soccerdata re-scrapes the calendar and all ten fixture pages on every
  read_events() call unless you pass force_cache, which turned a one-minute
  job into a fourteen-minute one. We prime the cache, then batch.
* Everything is cached twice -- soccerdata keeps each match's raw JSON, and
  we keep the aggregated rows. Re-running skips both. Ctrl-C is safe.
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import soccerdata as sd

from scout.config import DATA_PROCESSED, DATA_RAW, LEAGUES
from scout.source_whoscored import aggregate_match, load_match

log = logging.getLogger(__name__)


class WhoScored(sd.WhoScored):
    """WhoScored with a cap on how long one page may take to load.

    Chrome's default page-load timeout is 300 s, and soccerdata tries each
    page five times, rebuilding the browser in between -- so one page that
    never finishes can stall a run for twenty minutes. With a cap, a hung
    load raises, soccerdata restarts the browser, and the retry usually
    works. soccerdata calls _init_webdriver again after every crash, so
    overriding it covers the replacement browsers too.

    The name must stay "WhoScored": soccerdata looks up the valid leagues
    by cls.__name__.
    """

    page_timeout = 60

    def _init_webdriver(self):
        driver = super()._init_webdriver()
        driver.set_page_load_timeout(self.page_timeout)
        driver.set_script_timeout(self.page_timeout)
        return driver


def _agg_dir(league: str, season: str) -> Path:
    return DATA_RAW / "events" / f"{league.replace(' ', '_')}__{season}"


def combine_season(season: str) -> None:
    """Rebuild the season file from every league's aggregates on disk.

    Built from disk rather than from what this run fetched: a --league run
    used to overwrite the file with that one league, silently dropping the
    other four from the index.
    """
    frames = [
        pd.read_parquet(p)
        for league in LEAGUES
        for p in sorted(_agg_dir(league, season).glob("*.parquet"))
    ]
    if not frames:
        raise SystemExit(f"no aggregated matches on disk for {season}")

    combined = pd.concat(frames, ignore_index=True)
    out = DATA_PROCESSED / f"player_matches_{season}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(out, index=False)
    print(f"\nwrote {len(combined)} player-match rows x {combined.shape[1]} cols -> {out}")
    print(combined.groupby("league")["game_id"].nunique().to_string())


def _raw_json_paths(ws) -> dict[int, Path]:
    """Every match JSON soccerdata has already cached, by game id."""
    out = {}
    for p in Path(ws.data_dir).rglob("*.json"):
        if p.stem.isdigit():
            out[int(p.stem)] = p
    return out


def ingest_league_season(
    league: str, season: str, limit: int | None = None, batch: int = 25,
    headless: bool = True,
) -> pd.DataFrame:
    agg_dir = _agg_dir(league, season)
    agg_dir.mkdir(parents=True, exist_ok=True)

    ws = WhoScored(leagues=[league], seasons=season, headless=headless)

    # One schedule fetch. Everything after this uses force_cache.
    log.info("fetching fixture list (once) ...")
    sched = ws.read_schedule().reset_index()

    # A season's schedule lists every fixture, including ones not yet played.
    # Fetching those costs ten seconds each to be told "No events found" --
    # in September that is ~330 of 380 fixtures per league, hours of nothing.
    before = len(sched)
    if "start_time" in sched.columns:
        kickoff = pd.to_datetime(sched["start_time"], errors="coerce", utc=True)
        played = kickoff.notna() & (kickoff < pd.Timestamp.now(tz="UTC"))
        sched = sched[played]
        log.info("  %d of %d fixtures have been played", len(sched), before)

    game_ids = [int(g) for g in sched["game_id"].dropna().unique()]
    # Keep kickoff times: the rolling window needs real chronology, and
    # game_id order is only approximately chronological.
    dates = {}
    if "start_time" in sched.columns:
        dates = dict(zip(sched["game_id"].astype("Int64"), sched["start_time"]))
    if limit:
        game_ids = game_ids[:limit]

    done = {int(p.stem) for p in agg_dir.glob("*.parquet")}
    todo = [g for g in game_ids if g not in done]
    log.info("%s %s: %d fixtures, %d already aggregated, %d to fetch",
             league, season, len(game_ids), len(done), len(todo))

    # Fetch raw events in batches, reusing the cached schedule.
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        log.info("  fetching matches %d-%d of %d ...",
                 i + 1, min(i + batch, len(todo)), len(todo))
        try:
            ws.read_events(match_id=chunk, force_cache=True, on_error="skip")
        except KeyboardInterrupt:
            log.warning("  interrupted — cached matches are kept")
            break
        except Exception as exc:
            log.warning("  batch failed (%s); continuing", exc)

    # Aggregate whatever JSON we now hold.
    raws = _raw_json_paths(ws)
    frames, built, missing = [], 0, 0
    for gid in game_ids:
        cached = agg_dir / f"{gid}.parquet"
        if cached.exists():
            frames.append(pd.read_parquet(cached))
            continue
        path = raws.get(gid)
        if path is None:
            missing += 1
            continue
        try:
            events, players = load_match(path)
            df = aggregate_match(events, players)
            df["game_id"] = gid
            df["league"] = league
            df["season"] = season
            df["date"] = dates.get(gid)
            df.to_parquet(cached, index=False)
            frames.append(df)
            built += 1
        except Exception as exc:
            log.warning("  aggregate failed for %s: %s", gid, exc)
            missing += 1

    log.info("  aggregated %d new, %d cached, %d unavailable",
             built, len(frames) - built, missing)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="2627")
    ap.add_argument("--league", help="one league; default is all configured")
    ap.add_argument("--limit", type=int, help="first N matches per league (testing)")
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument(
        "--no-headless", dest="headless", action="store_false",
        help="show the Chrome window. Headless keeps it off your screen, but "
             "soccerdata cannot solve a captcha headless — if a run stalls, "
             "rerun with this flag to see what it is asking for.",
    )
    ap.add_argument(
        "--combine-only", action="store_true",
        help="skip scraping; rebuild the season file from aggregates on disk",
    )
    ap.set_defaults(headless=True)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    leagues = [] if args.combine_only else [args.league] if args.league else list(LEAGUES)

    for league in leagues:
        print(f"\n########## {league} {args.season} ##########")
        try:
            df = ingest_league_season(league, args.season, args.limit,
                                      args.batch, headless=args.headless)
        except Exception as exc:
            print(f"!! {league} failed: {exc}")
            continue
        if not df.empty:
            print(f"  -> {len(df)} player-match rows from "
                  f"{df['game_id'].nunique()} matches")

    combine_season(args.season)


if __name__ == "__main__":
    main()
