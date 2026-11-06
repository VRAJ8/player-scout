"""The pipeline as Dagster assets: what the project produces, and in what order.

    whoscored_events [season]   scripts/ingest_events.py        -> player_matches_<season>.parquet
    own_xg           [season]   scripts/build_xg.py             -> xg_own_<season>.parquet
    action_values    [season]   scripts/build_actions.py,       -> actions_<season>.parquet,
                                scripts/build_values.py            values_<season>.parquet
    site_data                   scripts/export_site.py --parity -> web/public/data/*.json
    live_site                   vercel build + deploy           -> https://playslike.vercel.app

An asset is a piece of data the pipeline keeps up to date. Dagster knows what
each one depends on, runs them in that order, records every run, and draws
the graph. The work stays in the scripts: each runs as its own process --
the scraper drives Chrome and installs its own logging, signal handling and
stall watchdog, none of which belongs inside the orchestrator -- and Dagster
checks what they wrote. A failed blocking check stops everything downstream,
so bad data never reaches the site.

The ingest, xG and value assets are partitioned by season: one slice of the asset per
season, built and checked on its own. A refresh builds the current season's
slice; a backfill is choosing older ones. Season is fine-grained enough
because the ingest skips matches it has already fetched -- re-running a
season only fetches what's missing.
"""

import json
import shutil
import subprocess
import sys
import time
from datetime import date, datetime
from pathlib import Path

import dagster as dg
import requests

from pipeline import checks
from scout.config import DATA_PROCESSED, ROOT, leagues_in
from scout.ingest_guard import CAPTCHA_EXIT

FIRST_SEASON = "2324"          # the earliest season ingested
SITE_URL = "https://playslike.vercel.app"
LOGS = ROOT / "logs" / "pipeline"
WEB = ROOT / "web"
STALE_DAYS = 10                # an international break is two weeks: a warning, not a stop


def current_season(today: date | None = None) -> str:
    """'2627' from August 2026 to July 2027: a season starts in August."""
    today = today or date.today()
    start = today.year if today.month >= 8 else today.year - 1
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


def seasons_through(last: str, first: str = FIRST_SEASON) -> list[str]:
    """Every season from `first` to `last`: '2324', '2425', ..."""
    return [f"{y:02d}{y + 1:02d}" for y in range(int(first[:2]), int(last[:2]) + 1)]


# Built when the code loads, so a new season appears on its own in August.
SEASONS = dg.StaticPartitionsDefinition(seasons_through(current_season()))


def call(cmd: list[str], log_name: str, cwd: Path = ROOT) -> tuple[int, Path]:
    """Run a command as its own process, appending its output to
    logs/pipeline/<log_name>.log: (exit code, log). The exit code is the
    whole contract between a script and its scheduler."""
    if shutil.which(cmd[0]) is None and not Path(cmd[0]).exists():
        raise dg.Failure(f"{cmd[0]} isn't on PATH ({cwd})")
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{log_name}.log"
    with log.open("a") as fh:
        fh.write(f"\n=== {datetime.now():%Y-%m-%d %H:%M:%S}  {' '.join(cmd)}\n")
        fh.flush()
        code = subprocess.run(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT).returncode
    return code, log


def tail(log: Path, lines: int = 25) -> dg.MetadataValue:
    text = "\n".join(log.read_text(errors="replace").splitlines()[-lines:])
    return dg.MetadataValue.md(f"```\n{text}\n```")


def run(context: dg.AssetExecutionContext, cmd: list[str], log_name: str, cwd: Path = ROOT,
        explain: dict[int, str] | None = None) -> Path:
    """call(), but a non-zero exit fails the step, with the end of its log
    attached. explain: what particular exit codes mean, in words."""
    context.log.info(f"running {' '.join(cmd)} (log: {LOGS.relative_to(ROOT)}/{log_name}.log)")
    code, log = call(cmd, log_name, cwd)
    if code:
        why = (explain or {}).get(code, f"{Path(cmd[1] if len(cmd) > 1 else cmd[0]).name} exited {code}")
        raise dg.Failure(description=why,
                         metadata={"log": dg.MetadataValue.path(str(log)), "last lines": tail(log)})
    return log


def season_files(season: str) -> tuple[Path, Path]:
    return (DATA_PROCESSED / f"player_matches_{season}.parquet",
            DATA_PROCESSED / f"xg_own_{season}.parquet")


@dg.asset(
    partitions_def=SEASONS,
    group_name="ingest",
    kinds={"python", "parquet"},
    # The ingest resumes from its cache, so a retry only redoes what failed.
    # Half an hour, then an hour: a WhoScored captcha (13 Oct 2026) usually
    # clears within hours, and five minutes was too soon.
    retry_policy=dg.RetryPolicy(max_retries=2, delay=1800, backoff=dg.Backoff.EXPONENTIAL),
    check_specs=[
        dg.AssetCheckSpec("one_row_per_player_match", asset="whoscored_events", blocking=True,
                          description="No (match, player) pair appears twice."),
        dg.AssetCheckSpec("every_league_has_matches", asset="whoscored_events", blocking=True,
                          description="Every league the season should hold is in its file."),
        dg.AssetCheckSpec("every_match_is_whole", asset="whoscored_events", blocking=True,
                          description=f"No match's feed is hollow or cut short: its touches reach "
                                      f"{checks.HOLLOW_SHARE:.0%} of the season's median and someone "
                                      f"is on the pitch for {checks.FULL_LENGTH}+ minutes."),
        dg.AssetCheckSpec("fresh", asset="whoscored_events",
                          description=f"The current season's latest kickoff is within {STALE_DAYS} "
                                      "days. A warning only: an international break is longer."),
    ],
)
def whoscored_events(context: dg.AssetExecutionContext):
    """Every played match's events from WhoScored, counted per player per match:
    three leagues at a time, only matches not already cached."""
    season = context.partition_key
    log = run(context, [sys.executable, "scripts/ingest_events.py", "--season", season,
                        "--parallel", "3"], f"whoscored_{season}",
              explain={CAPTCHA_EXIT: "WhoScored showed a captcha, which can't be solved headless; "
                                     "it usually clears within hours, and the retry resumes"})
    path, _ = season_files(season)
    leagues = checks.matches_per_league(path)
    latest = checks.latest_kickoff(path)
    yield dg.MaterializeResult(metadata={
        "matches": sum(leagues.values()),
        "player-match rows": checks.player_match_rows(path),
        "latest kickoff": str(latest),
        "matches per league": dg.MetadataValue.json(dict(sorted(leagues.items()))),
        "file": dg.MetadataValue.path(str(path)),
        "log": dg.MetadataValue.path(str(log)),
    })
    dupes = checks.duplicate_player_matches(path)
    yield dg.AssetCheckResult(check_name="one_row_per_player_match", passed=dupes == 0,
                              metadata={"duplicated pairs": dupes})
    missing = [lg for lg in leagues_in(season) if not leagues.get(lg)]
    yield dg.AssetCheckResult(check_name="every_league_has_matches", passed=not missing,
                              metadata={"missing": ", ".join(missing) or "none"})
    partial = checks.partial_matches(path)
    yield dg.AssetCheckResult(
        check_name="every_match_is_whole", passed=not partial,
        metadata={"partial matches": dg.MetadataValue.md("\n".join(
                      f"- {gid} {league} {str(kickoff)[:10]}: {touches:.0f} touches, "
                      f"longest on the pitch {longest:.0f} min"
                      for gid, league, kickoff, touches, longest in partial) or "none"),
                  "what to do": "If its JSON in soccerdata's cache wasn't finished, delete it and "
                                "the match's aggregate in data/raw/events/ and re-run the ingest. "
                                "If WhoScored's feed is the problem, list the match in "
                                "scout/source_whoscored.py: BROKEN_FEEDS, or ABANDONED if it "
                                "was stopped for good."})
    is_current = season == current_season()
    age = (date.today() - latest).days if latest else None
    yield dg.AssetCheckResult(
        check_name="fresh", severity=dg.AssetCheckSeverity.WARN,
        passed=not is_current or (age is not None and age <= STALE_DAYS),
        metadata={"days since the latest kickoff": age, "current season": is_current})


@dg.asset(
    partitions_def=SEASONS,
    deps=[whoscored_events],
    group_name="values",
    kinds={"python", "parquet"},
    check_specs=[
        dg.AssetCheckSpec("xg_covers_every_match", asset="own_xg", blocking=True,
                          description="Every match in the season's player-match file has xG, so "
                                      "no window rates a match as goalless."),
        dg.AssetCheckSpec("shots_agree_with_style_counts", asset="own_xg", blocking=True,
                          description="The shots table counts each player's shots in each match "
                                      "as the style pipeline does: the same JSON, read twice."),
        dg.AssetCheckSpec("calibrated", asset="own_xg",
                          description="The season's npxG and non-penalty goals agree within three "
                                      "times chance (the square root of npxG). A warning: a "
                                      "season can run hot or cold."),
        dg.AssetCheckSpec("calibrated_in_each_league", asset="own_xg",
                          description="The same, league by league: the season's total can hide "
                                      "one running hot behind one running cold. A warning."),
    ],
)
def own_xg(context: dg.AssetExecutionContext):
    """Every shot of the season valued by our own xG model (trained on the
    other completed seasons, never this one), summed per player per match as
    npxG and, for the passer who set it up, xA."""
    season = context.partition_key
    log = run(context, [sys.executable, "scripts/build_xg.py", "--season", season], f"xg_{season}")
    matches, path = season_files(season)
    shots = DATA_PROCESSED / f"shots_{season}.parquet"
    npxg, goals = checks.xg_against_goals(shots, path)
    yield dg.MaterializeResult(metadata={"npxG": round(npxg, 1), "non-penalty goals": goals,
                                         "file": dg.MetadataValue.path(str(path)),
                                         "log": dg.MetadataValue.path(str(log))})
    missing = checks.matches_without_xg(matches, path)
    yield dg.AssetCheckResult(check_name="xg_covers_every_match", passed=missing == 0,
                              metadata={"matches without xG": missing})
    disagree, unlisted = checks.shots_against_style(matches, shots)
    yield dg.AssetCheckResult(check_name="shots_agree_with_style_counts", passed=disagree == 0,
                              metadata={"player-matches that disagree": disagree,
                                        "shots by players not in a line-up": unlisted})
    z = (goals - npxg) / max(npxg, 1.0) ** 0.5
    yield dg.AssetCheckResult(check_name="calibrated", severity=dg.AssetCheckSeverity.WARN,
                              passed=abs(z) <= 3,
                              metadata={"goals minus npxG, in square roots of npxG": round(z, 2)})
    by_league = {lg: round((g - x) / max(x, 1.0) ** 0.5, 2)
                 for lg, (x, g) in checks.xg_against_goals_by_league(shots, path).items()}
    yield dg.AssetCheckResult(check_name="calibrated_in_each_league", severity=dg.AssetCheckSeverity.WARN,
                              passed=all(abs(z) <= 3 for z in by_league.values()),
                              metadata={"goals minus npxG, in square roots of npxG": dg.MetadataValue.json(by_league)})


@dg.asset(
    partitions_def=SEASONS,
    deps=[whoscored_events],
    group_name="values",
    kinds={"python", "parquet"},
    check_specs=[
        dg.AssetCheckSpec("values_cover_every_match", asset="action_values", blocking=True,
                          description="Every match in the season's player-match file has action "
                                      "values, so no window on the site counts a match as 0."),
    ],
)
def action_values(context: dg.AssetExecutionContext):
    """Every on-ball action of the season in order, checked against the style
    counts (a disagreement exits 1 and stops here), then valued with VAEP and
    summed per player per match."""
    season = context.partition_key
    run(context, [sys.executable, "scripts/build_actions.py", "--season", season], f"actions_{season}")
    log = run(context, [sys.executable, "scripts/build_values.py", "--season", season], f"values_{season}")
    path = DATA_PROCESSED / f"values_{season}.parquet"
    missing = checks.matches_without_values(season_files(season)[0], path)
    yield dg.MaterializeResult(metadata={"file": dg.MetadataValue.path(str(path)),
                                         "log": dg.MetadataValue.path(str(log))})
    yield dg.AssetCheckResult(check_name="values_cover_every_match", passed=missing == 0,
                              metadata={"matches without values": missing})


@dg.asset(
    deps=[own_xg, action_values],   # every season: the index, set pieces and seasons read them all
    group_name="site",
    kinds={"python", "json"},
    check_specs=[
        dg.AssetCheckSpec("browser_engine_matches_python", asset="site_data", blocking=True,
                          description="The TypeScript engine gives scout.search's answer for "
                                      "every player, 5 filter settings each."),
        dg.AssetCheckSpec("matches_football_panel", asset="site_data",
                          description="The lists keep enough of the football reference panel "
                                      "(scout/football_panel.yaml): who a person says should be "
                                      "near the top. A warning: lists move with form, and the "
                                      "call is a person's."),
    ],
)
def site_data(context: dg.AssetExecutionContext):
    """The static bundle the site searches -- index, touch maps, season by season,
    the transfer test -- plus scout.search's answers to check the browser engine."""
    log = run(context, [sys.executable, "scripts/export_site.py", "--parity"], "site_data")
    out = WEB / "public" / "data"
    meta = json.loads((out / "meta.json").read_text())
    yield dg.MaterializeResult(metadata={
        "players": meta["players"],
        "matches": meta["matches"],
        "latest match": meta["latest_match"],
        "generated at": meta["generated_at"],
        "file sizes (kB)": dg.MetadataValue.json(
            {f.name: round(f.stat().st_size / 1e3) for f in sorted(out.glob("*.json"))}),
        "log": dg.MetadataValue.path(str(log)),
    })
    answers = len(json.loads((WEB / ".parity" / "expected.json").read_text()))
    code, parity_log = call(["npm", "run", "test:parity"], "parity", cwd=WEB)
    yield dg.AssetCheckResult(check_name="browser_engine_matches_python", passed=code == 0,
                              metadata={"answers": answers, "log": dg.MetadataValue.path(str(parity_log)),
                                        "last lines": tail(parity_log, 8)})
    out = LOGS / "football_panel.json"
    code, panel_log = call([sys.executable, "scripts/football_panel.py", "--out", str(out)],
                           "football_panel")
    if code == 0 and out.exists():
        p = json.loads(out.read_text())
        yield dg.AssetCheckResult(
            check_name="matches_football_panel", severity=dg.AssetCheckSeverity.WARN,
            passed=p["met"] >= p["warn_below"],
            metadata={"met": f"{p['met']} of {p['total']}", "warn below": p["warn_below"],
                      "misses": dg.MetadataValue.md("\n".join(f"- {m}" for m in p["misses"]) or "none")})
    else:
        yield dg.AssetCheckResult(check_name="matches_football_panel", passed=False,
                                  severity=dg.AssetCheckSeverity.WARN,
                                  metadata={"log": dg.MetadataValue.path(str(panel_log)),
                                            "last lines": tail(panel_log, 8)})


def live_generated_at(url: str = SITE_URL, tries: int = 6) -> str | None:
    """generated_at of the meta.json the public site serves (the CDN can lag a few seconds)."""
    for i in range(tries):
        try:
            return requests.get(f"{url}/data/meta.json", timeout=15,
                                headers={"Cache-Control": "no-cache"}).json()["generated_at"]
        except (requests.RequestException, ValueError, KeyError):
            time.sleep(5 * (i + 1))
    return None


@dg.asset(
    deps=[site_data],
    group_name="site",
    kinds={"vercel"},
    # Vercel has answered a deploy "Not authorized" and taken the same one a
    # minute later, twice; on 23 Oct 2026 the network dropped ("fetch failed")
    # for longer than two one-minute retries. 2, 4, 8, 16 minutes.
    retry_policy=dg.RetryPolicy(max_retries=4, delay=120, backoff=dg.Backoff.EXPONENTIAL),
    check_specs=[
        dg.AssetCheckSpec("serves_this_export", asset="live_site",
                          description="The public site's meta.json is the one just exported."),
    ],
)
def live_site(context: dg.AssetExecutionContext):
    """The public site: built here, where the data is (it isn't in git), and
    uploaded to Vercel's production deployment."""
    run(context, ["vercel", "build", "--prod"], "deploy", cwd=WEB)
    log = run(context, ["vercel", "deploy", "--prebuilt", "--prod"], "deploy", cwd=WEB)
    local = json.loads((WEB / "public" / "data" / "meta.json").read_text())["generated_at"]
    live = live_generated_at()
    yield dg.MaterializeResult(metadata={"url": dg.MetadataValue.url(SITE_URL),
                                         "generated at": local, "log": dg.MetadataValue.path(str(log))})
    yield dg.AssetCheckResult(check_name="serves_this_export", passed=live == local,
                              metadata={"local": local, "live": str(live)})


# A refresh: the current season's new matches, their xG and values, and a checked export.
# Deploying is its own job, so a person (or --deploy) decides when the site changes.
refresh_job = dg.define_asset_job(
    "refresh", selection=dg.AssetSelection.assets(whoscored_events, own_xg, action_values, site_data),
    partitions_def=SEASONS,
    description="New matches for one season, their xG and action values, and a site export "
                "checked against Python.")
deploy_job = dg.define_asset_job(
    "deploy", selection=dg.AssetSelection.assets(live_site),
    description="Upload the checked export to playslike.vercel.app.")
