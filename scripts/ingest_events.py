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
import seleniumbase as sb
import soccerdata as sd
from soccerdata.whoscored import WHOSCORED_DATADIR

from scout.config import DATA_PROCESSED, DATA_RAW, LEAGUES
from scout.files import write_parquet_atomic
from scout.source_whoscored import aggregate_match, load_match

log = logging.getLogger(__name__)


# Ad exchanges a WhoScored match page auctions to. One Serie A page pulled in
# 480 ad iframes from these, pinned Chrome above 100% CPU and stalled the run
# for 25 minutes. Match data is inline in WhoScored's own page, so none of
# these are needed. Each entry also blocks its subdomains.
AD_HOSTS = [
    "rubiconproject.com", "onetag-sys.com", "cootlogix.com", "pubmatic.com",
    "eskimi.com", "tynt.com", "vdo.ai", "openwebmp.com", "nextmillmedia.com",
    "yellowblue.io", "undertone.com", "openx.net", "seedtag.com", "a-mo.net",
    "360yield.com", "criteo.com", "kueezrtb.com", "kueez.com",
    "ads-tinyorbit.com", "presage.io", "ingage.tech", "admanmedia.com",
    "pixad.com.tr", "syncingbridge.com", "smartadserver.com", "bidswitch.net",
    "programmaticx.ai", "outbrain.com", "adtarget.com.tr", "adtarget.biz",
    "admatic.de", "amitydigital.io", "unrulymedia.com", "omnitagjs.com",
    "gumgum.com", "adkernel.com", "adform.net", "4dex.io", "3lift.com",
    "sparteo.com", "monetixads.com", "loopme.me", "lijit.com",
    "doubleclick.net", "casalemedia.com", "1rx.io", "smaato.net",
    "servenobid.com", "richaudience.com", "opti-digital.com",
    "minutemedia-prebid.com", "measureadv.com", "marphezis.com",
    "intentiq.com", "id5-sync.com", "copper6.live", "cadent.com",
    "aniview.com", "adnxs.com", "pbstck.com", "googlesyndication.com",
    "amazon-adsystem.com", "adsrvr.org", "taboola.com",
]


class WhoScored(sd.WhoScored):
    """WhoScored with ad networks blocked and a cap on page-load time.

    Ads: the host-resolver rules make every AD_HOSTS domain fail to resolve,
    browser-wide. SeleniumBase's own ad blocker is an extension, which
    headless Chrome can't load.

    Timeout: Chrome's default page-load timeout is 300 s, and soccerdata
    tries each page five times, rebuilding the browser in between -- so one
    page that never finishes can stall a run for twenty minutes.

    soccerdata calls _init_webdriver again after every crash, so overriding
    it covers the replacement browsers too. This replaces soccerdata's
    version rather than wrapping it, because the resolver rules have to be
    passed when the browser starts.

    The name must stay "WhoScored": soccerdata looks up the valid leagues
    by cls.__name__.
    """

    page_timeout = 60
    block_ads = True

    def _init_webdriver(self):
        if hasattr(self, "_driver"):
            self._driver.quit()

        rules = []
        if self.block_ads:
            rules += [f"MAP {p} ~NOTFOUND" for h in AD_HOSTS for p in (h, f"*.{h}")]
        proxy_str = self.proxy()
        if proxy_str is not None:
            rules.append("MAP * ~NOTFOUND , EXCLUDE 127.0.0.1")

        driver = sb.Driver(
            uc=True,
            headless=self.headless,
            binary_location=self.path_to_browser,
            host_resolver_rules=", ".join(rules) or None,
            proxy=proxy_str,
        )
        if self.headers:
            driver.execute_cdp_cmd("Network.setExtraHTTPHeaders", {"headers": self.headers})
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
    write_parquet_atomic(combined, out)  # the API reloads when this changes
    print(f"\nwrote {len(combined)} player-match rows x {combined.shape[1]} cols -> {out}")
    print(combined.groupby("league")["game_id"].nunique().to_string())


def reaggregate_season(season: str) -> None:
    """Rebuild every existing aggregate from soccerdata's cached match JSON.

    For when the event parser changes: the ingest only builds aggregates that
    don't exist yet, and it opens a browser and fetches fixture lists first.
    This touches neither. league/season/date are carried over from the old
    aggregate, since the kickoff time came from the schedule, not the JSON.
    """
    for league in LEAGUES:
        raw_dir = WHOSCORED_DATADIR / "events" / f"{league}_{season}"
        paths = sorted(_agg_dir(league, season).glob("*.parquet"))
        rebuilt, failed = 0, []
        for cached in paths:
            gid = int(cached.stem)
            raw = raw_dir / f"{gid}.json"
            if not raw.exists():
                failed.append(f"{gid} (no cached JSON)")
                continue
            try:
                meta = pd.read_parquet(cached).iloc[0]
                events, players = load_match(raw)
                df = aggregate_match(events, players)
                df["game_id"] = gid
                df["league"] = meta["league"]
                df["season"] = meta["season"]
                # The earliest aggregates predate the date column; keep them
                # dateless rather than invent one.
                df["date"] = meta.get("date")
                df.to_parquet(cached, index=False)
                rebuilt += 1
            except Exception as exc:
                failed.append(f"{gid} ({str(exc).splitlines()[0][:120]})")
        if paths:
            print(f"{league} {season}: re-aggregated {rebuilt} of {len(paths)}")
        for f in failed:
            print(f"  !! kept old aggregate for {f}")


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
    ap.add_argument(
        "--reaggregate", action="store_true",
        help="skip scraping; rebuild every existing aggregate from cached match "
             "JSON (after an event-parser change), then the season file",
    )
    ap.set_defaults(headless=True)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.reaggregate:
        reaggregate_season(args.season)
    offline = args.combine_only or args.reaggregate
    leagues = [] if offline else [args.league] if args.league else list(LEAGUES)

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
