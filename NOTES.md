# player-scout

Football player similarity engine: give it a player, it finds the players who
play most like him, across Europe's top five leagues. Portfolio / passion
project by Vraj — not a course project or paper. Goal: something a club or
scout could realistically use, running on current data and eventually served
as a web app (FastAPI + React).

## Data source — read this first

**FBref is dead as a source.** On 20 Jan 2026 Opta terminated FBref's data
agreement and every advanced stat (xG, progressive passes, SCA, passing,
possession, defending) was removed site-wide. Pages still load with every row
present and every stat cell empty, so scrapers silently return hollow data.
The old FBref code (`scout/ingest.py`, `scout/fbref_extra.py`,
`scout/features.py`, `scout/blend.py`, `scout/pipeline.py`) is kept for
history but should not be used. Do not try to scrape around it.

**Current source: WhoScored (Opta) event streams via `soccerdata`.** Every
pass, tackle, take-on, aerial with x/y coordinates. We compute our own
features from raw events — see `scout/source_whoscored.py`.

**xG and xA: our own model, from the same events (since 30 Oct 2026)** --
`scout/shots.py`, `scout/xg.py`, `scripts/build_xg.py`; see "Own xG and xA".
Understat supplied them before, and is kept to check ours against
(`scripts/xg_report.py`; `SCOUT_XG=understat` runs anything on it):

**Understat, the old xG/xA source** (`scout/source_understat.py`). Per
match: every shot's xG, its assister, and its situation (open play, corner,
set piece, direct free kick, penalty). Fetched with plain `requests` from
two JSON endpoints -- not soccerdata's Understat reader, whose `tls_requests`
client downloads a native TLS library on first use. Joined to WhoScored
player-match rows by `scout/understat_join.py`: teams by shared match days
(names differ), games by team pair within a day (kickoff times differ by
time zone), players by name within each game and team, then a vote across
games. EPL 2025/26: 380/380 games, 100% of minutes.

## Pipeline

```
scripts/ingest_events.py   WhoScored -> per-match player aggregates (cached)
scripts/build_xg.py        every shot -> our own xG -> per-match npxG/xA (xg_own_<season>.parquet)
scripts/ingest_understat.py Understat -> per-match xG/xA -> joined to WhoScored (comparison only)
scout/source_whoscored.py  event JSON -> per-player per-match counts
scout/features_events.py   rolling last-N-matches window -> per-90 + ratios
scout/quality.py           fails loudly if features are empty/hollow
scout/pipeline_events.py   percentile within role -> centre -> weight -> index
scout/similarity.py        cosine nearest neighbours, one index per role
scout/set_pieces.py        set-piece duty + quality, shown beside results
scout/search.py            filters (--set-pieces, --level), profiles, comparisons
scout/touchmap.py          touch counts on a pitch grid over the style window (site heatmaps)
scout/travel.py            does style travel? movers vs stayers, season to season (report + site)
scout/seasons.py           each completed season's profile, for the player pages' season by season
scripts/scout.py           CLI
pipeline/                  Dagster: the steps above as assets, with quality checks; scripts/refresh.py runs it
scout/windows.py           spells (10 matches, one club-season) for learned embeddings
scout/embedding.py         the embedding models (contrastive, adversarial, engine-shaped linear)
scout/retrieval.py         the transfer test as a benchmark for any vectors over spells
scripts/train_embeddings.py  player-disjoint CV, a locked test set, MLflow (mlruns/)
scout/football_panel.yaml  a person's football judgement: who should be near the top of whose list
scout/panel.py             scores an engine against it (scripts/football_panel.py prints it)
scout/actions.py           every on-ball action of a match, SPADL-style (scripts/build_actions.py)
scout/xt.py                expected threat: what a completed pass or carry adds (scripts/xt_report.py)
scout/vaep.py              VAEP: every action valued by its change to scoring and conceding (scripts/vaep_report.py)
scout/values.py            on-ball value: open-play attacking VAEP per player-match (scripts/build_values.py), per 90 over the season window
scout/shots.py             every shot with its pre-shot context and Opta's link to the assisting pass
scout/xg.py                our own xG and xA, in Understat's columns (scripts/build_xg.py)
scout/reports.py           scouting reports: facts -> Claude -> checked in code and by a judge
scripts/scouting_reports.py  writes them (a few now, or everyone as one batch)
api/main.py                FastAPI over the index (built once at startup, ~1.5 s)
web/                       React + TypeScript (Vite) front end
```

- Roles come from WhoScored positions: CB, FB, DM, CM, WM, AM, W, ST (GK excluded).
  A player's role is his most-started role group within the same last-N
  window the features use. If the top two are within 2 starts, the one he
  has started most over his whole history wins (then the most recent), so
  one match can't flip a DM/CM or CB/FB player back and forth. WhoScored's
  FWL/FWR (wide forwards in a front three) map to W; an unmapped position
  code stops the pipeline.
- A player is also in any other role he started 30%+ of his window starts in
  (3+ starts): 281 of 1,852, e.g. Pedri DM+CM, Hato FB+CB, Vinícius W+ST,
  Güler CM+W+WM. He gets a row per role in the index. Second-role rows are
  ranked against that group's regulars without joining the scale -- letting
  them in moved everyone (Rodri changed 7 of 10 neighbours). A hybrid's
  search gives each role slots in proportion to his starts there, ordered by
  rank within role: scores from a role he isn't a regular in run high (0.58
  vs 0.55 over 281 hybrids) and took 58% of lists for roles holding 45% of
  starts. `as` says which role a match was made in; its similarity is on
  that role's scale. Compare measures similarity in a shared role.
- A player needs `--min-minutes` (270) and `--min-starts` (5) in the window.
  Minutes alone let in bench players whose per-90s come from cameos.
- Success ratios are shrunk toward the role's rate by pseudo-attempts --
  75 for take-ons, 50 for aerials -- so 1 of 1 is not 100% and never-tried
  is the role rate, not NaN. The priors (like npxG per shot's 30) come from
  split-half reliability within role: rate each player on odd and even
  matches, and k = (n/2)(1-r)/r. Re-estimate the same way before changing
  them. Tackle success is not a feature: over 15 matches its spread
  across players is no wider than chance in 5 of 8 roles.
- Set pieces are kept out of style. Passing and creation counts (crosses,
  key passes, shot assists, big chances) are open play only; `set_pieces`
  counts deliveries (corners + attacking-third free kicks) but is not a
  feature, since who takes them is the coach's call.
- Set pieces come back as a separate profile (`scout/set_pieces.py`), not
  the 15-match window: deliveries per 90 (duty) over every loaded match, and
  chances per 100 deliveries (quality) over every ingested season, from
  2023/24 (`set_pieces.history()`; `sp_rated_on` is how many deliveries),
  shrunk by 150 pseudo-deliveries and rated from 30+. Duty is the coach's
  call and changes with the club, so it stays recent; quality holds from
  season to season about as well as one stretch of matches agrees with
  itself, so older deliveries count. Duty and quality come apart: Olise
  takes 3.9 per 90 and rates 6th percentile. Big chances and direct free
  kicks are too thin to rate; shown as counts. Understat's set-piece xA
  looks better but is noise (split-half r 0.03); not used.
- xG features: npxG/90, npxG per shot (shrunk toward the role by 25
  shots, from split-half reliability; 30 on Understat's), open-play xA/90. They replace
  goals_p90 (mostly finishing variance over 15 matches) and
  shot_assists_p90 (identical to key passes for 99.4% of players -- key
  passes had been counted twice). Penalties and set-piece xA stay out.
- Results show npxg90 / xa90 raw beside the similarity: style and level
  come apart. Kane's closest style match, Griezmann, has 0.34 npxG/90 to
  Kane's 0.62 (Oct 2026, our xG). `--level [PCT]` keeps, of the 30 closest, those at PCT% (80)
  of his npxG + open-play xA per 90: Kane -> Raphinha, Mbappé, Adeyemi,
  Lautaro. It combines with `--set-pieces` (Bruno -> Thauvin, Soulé, Dybala). For
  a player below his role's median output it says the bar is low. The
  pipeline stops if xG covers <95% of a season's minutes.
- Opta pitch is 0–100 both axes; x runs toward the opponent's goal.
- Counts are summed across the window and divided by minutes ONCE; never
  average per-match rates.
- Percentiles are centred at zero before cosine similarity. Without that,
  every vector sits in the positive corner and similarity reads ~0.96 for
  everyone.

## Commands

```bash
source .venv/bin/activate
python scripts/ingest_events.py --season 2627           # current season, ~15 min
python scripts/build_xg.py --season 2627                # then xG/xA for its shots, ~6 s
python scripts/ingest_events.py --season 2526 --league "ESP-La Liga"   # one league, ~1 h
python scripts/ingest_events.py --season 2526 --combine-only  # rebuild season file, no scraping
python scripts/ingest_events.py --season 2526 --reaggregate   # after a parser change, no scraping
pytest -q                                               # tests, synthetic data, ~1 s
python scripts/export_site.py                           # index -> web/public/data (the site's data)
python scripts/style_travel.py                          # do movers still match themselves? (every completed change of season)
python scripts/refresh.py                               # the pipeline: new matches -> xG -> checked export (add --deploy)
scripts/pipeline_ui.sh                                  # Dagster UI on :3000: graph, runs, checks, backfills
npm run dev --prefix web                                # the site on :5173, no API needed
npm test --prefix web                                   # browser engine vs scout.search
uvicorn api.main:app --reload                           # JSON API on :8000 (/docs), optional
python scripts/scout.py "Michael Olise"
python scripts/scout.py "Rodri" --explain "Zubimendi"
python scripts/scout.py "Pedri" --min-minutes 450
python scripts/scout.py "Declan Rice" --set-pieces      # of his 30 closest, top-30% deliverers
python scripts/scout.py "Harry Kane" --level            # of his 30 closest, 80%+ of his npxG+xA
python scripts/scout.py "Trent Alexander-Arnold" --focus passing_volume   # the brief: his passing counts 3x
python scripts/scouting_reports.py --dry-run "Michael Olise"   # a report's facts and request, no API call
python scripts/scouting_reports.py "Michael Olise"             # write, check, judge (on the Claude subscription)
python scripts/scouting_reports.py --all                       # who needs a report, and the batch's cost
```

Long runs (a backfill): every league, three at a time, detached:

```bash
caffeinate -s nohup python scripts/ingest_events.py --season 2425 --parallel 3 > logs/backfill_2425.log 2>&1 &
```

Each league runs in its own process and browser, logging to
`logs/ingest_<season>_<league>.log` (appended to, so a resumed run keeps
the earlier part); the main log gets a line every 30 s with the matches
cached per league. `caffeinate -s` only holds off sleep on mains power; on
battery, add `caffeinate -i -w <pid> &` for the run's pid (a closed lid
still sleeps). A league's aggregates are written only after all its
matches are fetched. Stopping (Ctrl-C, or SIGINT to the main process)
loses nothing: every league keeps its cached JSON and the next run resumes.

Ingest is headless by default (a visible Chrome window steals focus on every
page load). `--no-headless` only if a run stalls — soccerdata can't solve a
captcha headless. Ingest skips fixtures whose kickoff hasn't passed, keeps no
match WhoScored doesn't call finished (see "Partial feeds"), and is
resumable: raw JSON cached by soccerdata, aggregates in `data/raw/events/`.
Every run rebuilds `data/processed/player_matches_<season>.parquet` from all
leagues' aggregates on disk, so a `--league` run never drops the others.

Scraper hardening (`scripts/ingest_events.py`, `scout/ingest_guard.py`):
- Ad networks are blocked via Chrome host-resolver rules (`AD_HOSTS`). Some
  match pages load 400–700 ad iframes, peg Chrome and hang soccerdata
  for 25 min to 3 h. Blocking cut the worst page from 168 s to 18 s.
- 60 s page-load cap on every browser, including crash replacements.
- A normal match takes 11 s (median; 90% under 14 s), but in the 2025/26
  backfill stalls right after a browser crash cost Serie A 219 of its 294
  minutes (one lasted 164), La Liga 39, the Bundesliga 18. soccerdata's
  recovery (quit the browser, start a new one) has no time limit, and both
  steps can hang.
- A stall watchdog runs inside the ingest (`--stall`, 150 s): every log
  line counts as progress, and after 150 s of none it kills this process's
  own browser processes -- never any other Chrome -- and flags the driver
  dead, so soccerdata's next use gets a fresh browser. The flag matters:
  soccerdata's retry after a failed page validation reuses the dead driver,
  SeleniumBase then starts a new chromedriver that hangs on the dead Chrome,
  and recovery took a second full stall (seen when testing by freezing the
  browser with SIGSTOP). The flag goes up before the kill: the kill
  unblocks the scrape at once, and set afterwards it lost that race. With
  both, a frozen browser was back in 11 s, one round, its match kept.
  150 s clears soccerdata's slowest honest retry.
- `quit()` on a dead browser is given 20 s, then its processes are killed.
- Each league closes its browser when it ends: soccerdata never does, and
  one from the 28 Sept backfill was still running nearly three days later.
- Matches still without JSON after the batches get a second pass.
- `--parallel N`: leagues in separate processes. Testing it on 2026/27
  (5 leagues, 3 at a time) took 6.5 min, mostly fixture-list fetches. The
  four logged 2025/26 leagues took ~9 h one after another, about half of
  it stalls.
  This replaces `scripts/ingest_watchdog.sh`.
- The WhoScored subclass must stay named `WhoScored`: soccerdata looks up
  valid leagues by `cls.__name__`.

## Orchestration (Dagster, 1 Oct 2026)

`pipeline/` runs the steps as Dagster assets -- data the pipeline keeps up
to date, each knowing what it depends on:

```
whoscored_events [season] -> own_xg [season] ---------> site_data -> live_site
 ingest_events.py --parallel 3   build_xg.py              export_site.py    vercel build
                          \---> action_values [season] -/  --parity          + deploy
                                 build_actions.py, build_values.py
```

- The work stays in the scripts; each runs as its own process
  (`assets.call`, output appended to `logs/pipeline/<step>.log`). The
  scraper drives Chrome and installs its own logging, signals and stall
  watchdog, none of which belongs inside the orchestrator. The exit code is
  the contract: a parallel ingest with a failed league used to exit 0 (it
  printed a warning) -- now 1, after combining the leagues that worked
  (tests/test_ingest_exit.py).
- The two ingest assets are partitioned by season ('2324' ... the current
  one, from `current_season()`, so a new season appears in August). A
  refresh builds the current slice; a backfill is choosing older ones in
  the UI. Season is fine-grained enough because the ingest skips cached
  matches.
- Checks run inside each step on what it wrote, in SQL over the parquet
  files with DuckDB (`pipeline/checks.py`). Blocking -- a failure stops
  everything downstream: one row per (match, player), all five leagues
  present, no match's feed hollow or cut short (see "Partial feeds"), own xG
  for every match with a shot and the shots table counting
  each player's shots as the style pipeline does (since 30 Oct 2026; before,
  Understat covering 95%+ of minutes), the browser engine matches Python on
  every answer. Warnings only: the
  current season's latest kickoff within 10 days (an international break is
  two weeks), a season's npxG within three square roots of its non-penalty
  goals, the football panel (see below) keeping `warn_below` of its
  expectations, the live site serving the export just deployed.
- Retries: the ingest once after 5 min (it resumes from its cache); own xG
  none, being local (Understat's fetch had two, 2 min apart).
- Jobs: `refresh` (one season: events, xG, checked export) and `deploy`
  (live_site): `scripts/refresh.py --deploy` runs both, the UI either.
  The deploy retries twice, a minute apart: Vercel has answered "Not
  authorized" and taken the same deploy a minute later, twice.
- Schedule: launchd runs `scripts/refresh.py --deploy` Tuesday and Friday 07:30
  (`scripts/com.player-scout.refresh.plist`, under caffeinate -i; install
  with `cp` + `launchctl load`, see the file). Not Dagster's scheduler: it
  needs a daemon up all the time and skips ticks missed while the laptop
  sleeps; launchd runs a missed job on wake. Runs land in `.dagster/`
  (DAGSTER_HOME, SQLite, gitignored but for `dagster.yaml`, telemetry off),
  so the UI (`scripts/pipeline_ui.sh`) shows scheduled runs too. A failed
  run posts a macOS notification and exits 1. The schedule deploys since
  3 Oct 2026: the refresh's blocking checks are the gate, and a failed one
  stops the run before live_site.
- First real run, 1 Oct 2026, in the international break (no top-five match
  between 21 Sept and 10 Oct): 6.6 min -- 5 min of it the ingest reading
  fixture lists to find 0 new matches, 11 s of Understat, 1 min 22 s of
  export and parity (9,325 answers). Every blocking check passed; `fresh`
  warned (11 days), as designed, and didn't stop the export.
- Why Dagster over Airflow (task-centred, and a scheduler, web server and
  database to keep running) or Prefect (light, also task-centred): it thinks
  in assets and partitions, which is how this project already reasons --
  "is 2026/27's player-match table fresh and right?" Why DuckDB for the
  checks: SQL straight over parquet, in-process, no loading a season into
  pandas; Great Expectations is a framework for six checks, dbt tests need a
  warehouse.

## State (late Sept 2026)

- 2025/26 backfill: done 28 Sept 2026. All 1,752 matches (380 × EPL, La
  Liga, Serie A; 306 × Bundesliga, Ligue 1), 0 unavailable, 54,336
  player-match rows. Windows now span the season boundary: 1,815 players
  clear 270 min and 5 starts in their last 15 matches.
- 2024/25 backfill: done 30 Sept 2026 with `--parallel 3`. All 1,752
  matches, 54,286 player-match rows, 2,708 players; about 2 h 10 min of
  scraping (paused once, resumed), against ~9 h for 2025/26 one league at
  a time. After the resume the stall watchdog never fired; 6 page retries
  in the three big leagues, all soccerdata's own. Understat joined 1,751
  games, 100% of minutes except the Bundesliga's 99.7%: it has no data at
  all for Holstein Kiel-Bochum (9 Feb 2025) -- empty rosters, sent as []
  -- so that game is skipped with a warning. The index still loads
  2025/26 and 2026/27 only (`load_matches`); 2024/25 is there for the
  checks in next steps item 1.
- 2023/24 backfill: done 1 Oct 2026, the same way. 1,751 of 1,752
  matches, 54,070 player-match rows, 2,710 players; the stall watchdog
  never fired (3-7 page retries per league, all soccerdata's). WhoScored
  has no event data for Rennes-Metz (13 Aug 2023, "matchIsOpta": false;
  soccerdata caches null): skipped as unavailable, and `load_match` now
  says why. Understat joined 1,750 games, 99.7-100% of minutes per league.
  Udinese-Roma (suspended 14 Apr 2024 when Ndicka collapsed, finished
  25 Apr) is dated 11 days apart in the two sources, past the join's
  three days, so it's unmatched.
- 2026/27: 230 matches (~4–6 rounds). 10 early EPL aggregates have no
  kickoff date (they predate the date column).
- Eye test on the two-season data, all passing: van Dijk -> Orbán/Rrahmani/
  Huijsen, Rice -> Moro/Xhaka/Kimmich, Rodri -> Højbjerg/Tielemans/Kimmich/
  de Jong, Olise -> Yamal/Vinícius/Doku, Davies -> Stanišić/Cancelo/Nuno
  Mendes. Top similarity 0.69–0.81. Rice only passed after role and
  starts were taken from the window (see Pipeline).
- Rodri shows as Barcelona: same player_id as Man City 2025/26, a transfer.
- `through_balls` was 0 for every player until 28 Sept 2026: the parser
  looked for Opta qualifier "ThroughBall", the data says "Throughball".
  Fixed and both seasons re-aggregated. The quality gate now also fails on
  any feature that holds one value for every player.
- Creation counts made open-play only on 28 Sept 2026 (crosses -29%, key
  passes -14%); both seasons re-aggregated. Set-piece takers no longer
  cluster by duty: Rice's top 10 went from 6 heavy takers to 3, De Bruyne's
  from 8 to 5.
- Set-piece counts (sp_chances, sp_big_chances, fk_shots, fk_goals) added
  29 Sept 2026; both seasons re-aggregated. Data from before that fails the
  profile with a re-aggregate hint.
- Understat fetched 29 Sept 2026: all 1,752 2025/26 matches and 250 of
  2026/27. Joined 100% of 2025/26 minutes, 99.5% of 2026/27. One 2026/27
  match (PSG-Rennes, 23 Aug) has another league's roster on Understat; the
  join skips it. Eye tests on 19 players moved 0-2 names each: xG/xA
  mostly agree with shots, box touches and key passes (rank corr 0.6-0.84).
- Until 29 Sept 2026 WhoScored's FWL/FWR codes had no role: a player whose
  most common code was one of them silently left the index (34 wingers,
  incl. Kvaratskhelia, Doué, Gruda). Mapped to W; 1,852 players indexed,
  up from 1,815.
- `--min-minutes` default is 270 for an early season; raise toward 900 as
  the season matures.

## Does style travel? (1 Oct 2026)

(Measured on Understat's xG, the source until 30 Oct 2026; re-run on ours
under "Own xG and xA": stayers the same, movers a point better.)

`scripts/style_travel.py`: the index built on 2024/25 alone and on 2025/26
alone, each from a player's last 15 matches, ranked against that season's
players. Of 1,148 players in both, compared where the main role held: 658
stayed at their club, 176 changed club (82 of them league). Does his
2025/26 vector find his own 2024/25 one among everyone in his role (pools
of 80-426; by chance under 1%, median rank half the pool)?

- Stayers find themselves 22% of the time (top 5: 46%, median rank 7);
  movers 9% (31%, median 15). Over whole seasons (`--last-n 38
  --min-minutes 900 --min-starts 10`): stayers 46% (median rank 2), movers
  21% (median 6). The engine mostly measures the player -- a mover's old
  self is in his top 5 of ~300 half the time over a season -- but a change
  of team halves how often he finds himself. Stayers keep their teammates
  and coach too, so their rate includes the team; movers aren't a random
  sample either (role, age, career stage).
- Team traits: passing volume most (rank correlation across seasons,
  stayers -> movers: pass accuracy 0.74 -> 0.46, passes per 90 0.76 ->
  0.55, long-ball share, pass length), then positioning (touch spread,
  middle-third share) and, over whole seasons, shooting volume. Player
  traits, the same for both: take-ons, crosses, being fouled, passes into
  the box, key passes, attacking-third touch share.
- By role: centre-backs and strikers depend most on the team (mover CBs'
  median rank 46 vs stayers' 13; no striker mover found himself over 15
  matches); central midfielders least.
- Replicated on 2023/24 -> 2024/25 (1 Oct 2026, `--seasons 2324 2425
  2526`): stayers 23%, movers 11% (median rank 8 vs 26). Pooled, 1,286
  stayers find themselves 22% of the time (median rank 7) and 352 movers
  10% (median 20); whole seasons 44% vs 19% (median 2 vs 9). A move to
  another league costs more than one within it (median rank 27 vs 14).
  The striker result was small numbers: pooled, 9% of 65 find
  themselves; centre-backs stay the most team-bound (median rank 43).
  Team pull pooled 0.15 (null 0.01, 95% of shuffles -0.05 to 0.07).
- A mover changes toward his new club: his change points from his old
  club's 2024/25 players in his role toward his new club's (cosine 0.14,
  positive for 72%; 0.01 with clubs shuffled between movers, 95% of
  shuffles -0.08 to 0.09). Højlund (Man Utd -> Napoli) now matches
  Lukaku's 2024/25 first, the player he replaced.
- Eye test, the most-played movers: Akanji, Alderete and Remberg find
  themselves; Zubimendi ranks 7th, Modrić 8th; João Pedro (Brighton ->
  Chelsea, 144th) and Gudmundsson (Lille -> Leeds, 216th) changed most.
- Team-adjusted passing, tried 1 Oct 2026 as a prototype (not in the
  pipeline): passes per 90 became his share of his team's passes while he
  was on, and pass accuracy, long-ball share and pass length his figure
  minus his teammates' in the same matches. Movers improved a little --
  15 matches: finds self 9% -> 10%, median rank 15 -> 14, 81 ranked
  better and 63 worse (sign test p 0.16); whole seasons: 21% -> 23%,
  median 6 -> 5, 46 better and 31 worse (p 0.11) -- and the team pull fell
  from 0.14 to 0.11-0.12, while stayers held (22% and 46-47%). Relative
  accuracy and long-ball share travel better (whole-season movers 0.52 ->
  0.61 and 0.57 -> 0.63). Adjusting more on top -- touch position relative
  to teammates, possession-adjusted defending, shares of the team's shots,
  box touches and npxG -- made movers worse (all of it: 58 better, 94
  worse over 15 matches).
- Re-scored on both changes of season (352 movers, 1 Oct 2026): movers
  10% -> 12% over 15 matches, 163 ranked better and 130 worse (p 0.06);
  whole seasons 19% -> 21%, 100 better and 75 worse (p 0.07). But stayers
  got worse (418 better, 479 worse, p 0.045), and passes as a share of
  the team's travel worse than passes per 90 (movers 0.53 -> 0.47). Only
  pass length relative to teammates helped movers in both (0.43 -> 0.49)
  at no cost to stayers; relative long-ball share helped movers (0.46 ->
  0.49) but cost stayers (0.70 -> 0.64). Not adopted: a small gain for
  movers, paid for by stayers, and a feature change moves every list on
  the site. This test is the yardstick for any change aimed at measuring
  the player rather than his team.
- Re-run 30 Oct 2026 on the data after the own-goal fix, for the write-up:
  the pooled headline holds (15 matches: stayers 22% / top 5 45% / median
  7, movers 10% / 29% / 20; whole seasons 44% / 68% / 2 against 19% / 41% /
  9; team pull 0.15, null 0.01). By role over whole seasons, defenders are
  the most team-bound and wingers the least: centre-back movers find
  themselves 5% of the time (median rank 21) against 35% (4) for stayers,
  full-backs 15% (16) against 43% (2), strikers 21% (4) against 42% (2),
  CMs 31% (4) against 45% (2), wingers 50% (2) against 50% (1), 20 movers.
  The striker result in September was small numbers.

## Football reference panel (2 Oct 2026)

The football eye test, written down. `scout/football_panel.yaml` holds, for
ten players, who should be near the top of their lists and within what rank
-- by a person's football judgement, never taken from the engine, so it can
tell the engine it's wrong. Vraj's calls are quoted in the file (Saka in
Olise's top 25, Lewandowski in Kane's top 20 for his goal threat, Gabriel
and Saliba in van Dijk's top 15, Tchouaméni and Caicedo in Rice's top 20,
Porro closest to Trent, Gyökeres in Haaland's top 50 at most); the rest were
drafted and left. `python scripts/football_panel.py` scores today's engine
(any window via --last-n); the pipeline runs it after every export as a
warning. Use it with the side-by-side eye test whenever lists would move,
not as a target to tune to -- 30 judgements are easy to overfit.

Today's engine meets 21 of 30 (warn below 19). The misses come in two kinds:

- Noise and form: Saka is an elite creator over seasons (0.22-0.28 xA/90,
  1.8 key passes) but 0.01 and 0.81 in 443 minutes of 2026/27, so his
  15-match window doesn't look like Olise; Gabriel's open-play aerials
  dipped (48% this season, 55-63% before -- his headers from corners are set
  pieces, outside style). A longer window fixes those (38 matches: Saka #16,
  Gabriel #7, Zubimendi #9, Gyökeres #49) but breaks others (Barella, Fabián
  Ruiz, Wirtz, Álvarez, Rüdiger; Davies no longer profiled): 25 matches meet
  16 of 30, 38 matches 17. The 15-match window stays the best overall.
- What defines a player: Porro, Lewandowski, Caicedo and Saliba miss at
  every window. Trent and Porro share the defining trait -- pass length,
  long-ball share and through balls at the 93rd-100th percentiles -- but
  Trent tackles at the 7th and Porro the 85th, and defending weighs as much
  as passing. Kane is an elite creator as well as a scorer (98-100th for
  chances and final-third passes), so creation outweighs the goal threat he
  shares with Lewandowski. Rice is aerial and expansive, Caicedo compact
  (similarity -0.24). Arsenal's centre-backs carry and lose the ball far
  more than Liverpool's (Saliba dispossessed 86th, van Dijk 9th) -- team
  style. A scout asking for "another Trent" means the passing: weighting a
  player's defining traits more is the next engine idea, judged by this
  panel, the side-by-side eye test and the transfer test together.

Tried next (2 Oct 2026), and every global change lost to today's engine:
weighting each search by the searched player's strengths (5 versions,
10-19 of 30: Porro rose to #7-10 for Trent, but boosting a complete
player's every strength cost van Dijk Rüdiger, #5 -> #33); role priorities
set by football judgement -- shooting 2.5x for strikers, defending and
aerial 2x for centre-backs, and so on (16 of 30, and worse on the transfer
test: movers 37.8% -> 31.8%, stayers 57.3% -> 50.1%; Kane's list became all
finishers and lost Griezmann and Álvarez); blending each 15-match profile
with the 38-match one (19 of 30). No fixed weighting is right for every
search, because what defines a player depends on the question a scout
asks: Trent's passing, or the whole player. Lewandowski is form, not
weighting: in his last 15 (892 minutes, at 38) his shots sit at the 48th
percentile and his box touches the 33rd.

So the default stays, and the scout asks the question (see "Web app"):
a focus (one trait group counts 3x, both sides of the cosine) and a
timeframe (form, the last 15 matches; season, the last 38). Against the
panel's calls: Saka #16 for Olise (season), Lewandowski #7 for Kane (season
+ goal threat), Gabriel #7 for van Dijk (season), Tchouaméni #9 for Rice
(season), Gyökeres #49 for Haaland (season), Porro #11 for Trent (passing).
Still out of reach anywhere: Saliba for van Dijk, Caicedo for Rice.

## Learned embeddings (2 Oct 2026)

Can a learned vector measure the player better than the hand-built one --
and drop the team? `scripts/train_embeddings.py`, runs logged to MLflow
(`mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`).

- Data (`scout/windows.py`): 11,287 spells -- 10 consecutive matches of one
  player at one club in one season (a tail of 6+ is a spell too), 450+
  minutes and 4+ starts -- of 2,690 players, 2023/24 to 2026/27; 602 are
  seen at two or more clubs. A spell's 36 features are centred percentiles
  within its season and role: the engine's input before its trait weights.
- Benchmark (`scout/retrieval.py`): a season profile is the mean of a
  player's unit spell vectors in his main role; for players at one club in
  each of two consecutive seasons, in the same role, the later profile is
  ranked among all earlier profiles in the role. Players who changed club
  inside a season are left out -- they were counted as movers until a test
  caught that pandas stores the missing club as NaN, not None; every number
  here is after the fix.
- Protocol: 20% of players locked away (seed 2026) and scored once; every
  design decision by player-disjoint 5-fold CV on the other 80% (splitting
  spells at random would let a model memorise a player from his other
  spells); paired bootstrap against the engine on the same pairs; a club
  probe (logistic regression guessing a spell's club, trained and tested on
  different players; chance ~1%).

Dev CV, recall@10 (280 movers, 1,049 stayers; engine 45.0% and 71.0%):

| model | movers | stayers | club probe |
|---|---|---|---|
| MLP, contrastive (SupCon) | -4.6 [-10.0, +0.7] | -4.7 [-7.3, -1.9] | 2.6% |
| MLP + club adversary (gradient reversal, lambda 1) | -2.9 | -5.1 | 2.1% |
| MLP + team style as input | 17.1% vs 45.0% | 95.1% vs 71.0% | 45% |
| MLP, cross-club positives, movers half of each batch | +0.7 | -3.6 | 2.4% |
| linear, learned weights (72 params, starts as the engine) | +1.8 [-1.4, +5.0] | +3.0 [+1.1, +4.8] | 2.7% |
| **linear + cross-club positives + movers** | **+3.6 [+0.7, +6.8]** | **+3.3 [+1.6, +5.1]** | 2.8% |
| linear + capped team adjustment | +2.1 [-1.4, +5.7] | +3.4 [+1.6, +5.1] | 2.5% |

- The MLP (~20k parameters, ~1,700 training players) never beats the
  engine: equal-weighted within-role percentiles are a strong prior, and it
  has too little data to rediscover them. The adversary has little to fight
  -- a club is barely recognisable from one spell (probe 2-3%); what moves a
  player's numbers is his team's style, not its badge.
- Team style as an input is a shortcut: for a stayer it is the same every
  season, so "same team style" became "same player" -- stayers 95%, movers
  17%, club probe 45%. Shortcut learning, caught because movers and stayers
  are scored apart.
- What works is small and anchored: z = unit((x - a * ctx) * w), w starting
  at the engine's weights, a capped to (0, 1) so it can only subtract team
  style. At initialisation it is the engine. Chosen before the locked test:
  without the team adjustment (no gain within noise, one less input to
  compute). Stable across seeds: movers +3.6 / +2.9 / +2.5, stayers +3.3 /
  +3.3 / +3.5.
- What it learned is reliability, not team removal: passing volume x1.48,
  defending x1.26, aerial and discipline x1.14; cut hardest are final-third
  touch share x0.13 (the three thirds sum to one -- redundant), npxG/90
  x0.15, progressive passes x0.20, big chances x0.25, xA x0.29 -- the
  features that swing most from one 10-match spell to the next. Movers and
  stayers gain alike; the ~25-point gap between them stays.
- Locked test (80 movers, 246 stayers): top-5 movers +7.5 [+1.3, +13.8],
  stayers +6.9 [+2.4, +11.4]; top-1 +5.0 and +3.3 (intervals cross 0); but
  top-10, the metric fixed in advance, -1.3 [-7.5, +5.0] and +2.4 [-1.2,
  +6.5]. The test is underpowered at 80 movers (the dev effect sits inside
  its interval) and confirms the gain only near the top of the list.
- Eye test, then rejected (2 Oct 2026). The learned weights, trained on
  every player and dropped into the live index in place of the trait
  weights, against today's engine: 6.6 of 10 names shared on average, but
  the changes fail football sense. Davies lost Nuno Mendes, Cancelo and
  Grimaldo -- the attacking full-backs -- for Curtis Jones and Matheus
  Nunes; Olise and Yamal lost Kvaratskhelia; Pedri lost de Jong, Barella
  and Fabián Ruiz; Kane's new names carry less threat (Baena 0.15 npxG/90,
  Cunha 0.20; Mbappé fell from 4th to 8th). Rodri (9/10) and Rice (7/10,
  all holding midfielders) were fine. The model cut exactly the attacking
  output -- npxG, xA, big chances, progressive passes, final-third touches
  -- because it is noisy over 10 matches, and that output is what makes an
  attacking full-back attacking. It got better at finding a player's old
  season and worse at "who plays like him": the proxy isn't the product
  (Goodhart). Rule: the football eye test is the final say on any change
  to the lists; a metric gain that fails it doesn't ship. Today's engine
  stays.

## Scouting reports (3 Oct 2026)

A few paragraphs per player on how he plays, as a scout would write them
for a head of recruitment -- written by Claude (`claude-opus-5-5`) from his
numbers, and checked against them before anything is published.

- Facts first (`scout/reports.facts`): from the index and site data his page
  shows -- role and other roles, the window, trait groups, his standouts
  (80th percentile and up, 20th and down, at most 10 each, with the per-90
  behind them where it means something), output against his role's median,
  touch shares by third and lane (the heatmap's numbers), his list with
  what the first five share and where they differ (75th+ for both; 25+
  points apart), the level-filtered list, the 38-match list, his completed
  seasons, set pieces when he takes them. ~2,700 tokens; the instructions
  (~1,000) are cached.
- Shape: structured output, a JSON schema (`reports.SCHEMA`): headline,
  style, stands_out and does_little (each item names a trait from an enum
  of the 37 features), plays_like (by player_id), level, trend, set_pieces,
  caveat. The schema guarantees the shape; the checks the content.
- Checks in code (`reports.check`), each with a test that fails without it:
  every number in the text is in the facts (1,067 and 1067, 97th and 97
  match); a stands_out item comes from standouts.high, a does_little one
  from standouts.low, and quotes only that trait's own numbers; plays_like
  ids are in his lists and the text names the player; capitalised words
  that aren't a sentence's first are names in the facts (or ordinary words:
  `COMMON`); no trend without two profiled seasons, no set pieces unless the
  facts have them, a caveat under 600 minutes. A draft that fails is
  written again once, with its problems attached.
- The judge (`reports.judge_request`): a second request reads the report
  against the facts for what code can't see -- a right number on the wrong
  trait, "among the most" for a 60th percentile, a volume read as quality,
  anything the facts can't show (pace, footedness, his coach's
  instructions). Published only if it finds no error (`reports.published`).
- Words match percentiles, in the instructions and the judge: 90+ "among
  the most in his role", 75-89 "more than most", 25 and below "less than
  most", 10 and below "among the fewest"; nothing between 25 and 75 is a
  strength or weakness. Similarity is "plays like", never "as good as".
- Two routes to the model (`--via`), the same instructions, schema, checks
  and judge either way. `cli`, the default: the Claude Code CLI on Vraj's
  subscription (`claude -p --safe-mode --tools "" --json-schema ...` from a
  neutral directory, so the model sees the report's prompt and nothing
  else; --bare would demand an API key). No key, no bill, but plan usage
  limits: samples and a few dozen at a time (`--all --limit N`, most-played
  first). `api`: ANTHROPIC_API_KEY, billed; everyone as one Message Batch
  (half price, most done within the hour, instructions cached for an
  hour), and one at a time with server-side fallback (`fallbacks:
  "default"`) in case a request is declined. Every report records what its
  tokens cost at API prices, billed or not, so --all can price a batch;
  --submit refuses one estimated over --budget ($20).
- A report stands until what it rests on changes (`reports.key`: role,
  club, standout traits, his first five, seasons profiled, set pieces, the
  prompt's version), dated like a scout's ("written 3 Oct, matches through
  20 Sept"). Rewriting all of them twice a week for a point of percentile
  drift would cost more than the rest of the project.
- Kept in `data/processed/reports.json` with the facts each was written
  from; `scripts/export_site.py` publishes the passing ones as
  `reports.json`. The key goes in `.env` (gitignored) or the shell.
- Samples, 3 Oct 2026, on the subscription (`claude-opus-5-5`, effort
  medium; ~45 s and ~$0.18-0.27 at API prices per player, report and judge,
  not billed). Round 1, six players: all passed the code checks (two after
  a rewrite), the judge found 7 errors, 1 publishable (Kane). The errors
  were overreach, not invented numbers: Rice "the main route into attack"
  (a percentile ranks him against other clubs' players, not his
  teammates), van Dijk "wins clearances and second balls" (headed passes
  count headers), output comparisons built on sums done in the head and
  wrong, "among the fewest" at the 13th percentile -- and npxG described
  as excluding set pieces, a mistake in the instructions the judge caught.
  Fixes: one account of the facts shared by writer and judge, rules
  against team-share claims and causes, each listed player's npxG+xA
  given, degree words checked in code. Round 2, same six: 4 errors, 2
  publishable (Rice, Pedri). Left: ranks read as shares or rates ("much of
  his passing goes into the box", "wins most of his headers").
- Round 3, six players the instructions had never seen (Saka, Rodri,
  Haaland, Trent, Wirtz, Bruno): code checks 6 of 6, 6 judge errors, 2
  publishable (Saka, Wirtz) -- the same third as round 2, so the fixes
  held but didn't fit the first six. The same two slips again (Rodri "a
  lot of his team's possession goes through him", Haaland "wins a high
  share of his duels"), so they are now caught in code (`OVERREACH`): over
  all 18 reports the patterns matched 14 phrases, every one a real
  overreach (6 judge errors, 5 judge minors, 1 the judge missed: Olise
  "the side's attacks run through him"), no false alarms; they'd have sent
  back 4 of round 3's 6 errors for a rewrite. Bruno's error was the facts'
  fault: a hybrid's lists take turns between his roles, so "led by" meant
  first to the writer and highest similarity to the judge. Every list entry
  now carries compared_as, and the guide says how lists are ordered.
- Round 4, six more new players (Yamal, Bellingham, Gvardiol, Kimmich,
  Mbappé, Saliba), the first with OVERREACH and roles in every list: 3
  publishable (Bellingham, Gvardiol, Mbappé), 2 judge errors in 5 judged
  reports. The code checks sent back 3 first drafts, each for a number not
  in the facts or not the named trait's (Yamal 30, Bellingham 10, Saliba
  7): invented numbers do appear in first drafts, and never got through.
  Saliba failed twice (the second time "among the fewest" at the 11th
  percentile), so no report. Judge errors: Yamal's draft contradicted
  itself mid-sentence about Olise's headed passes; Kimmich "a large amount
  of his passing moves the ball up the pitch" -- a rank read as a share
  again, in new words, now a pattern too (it matches 3 phrases in all the
  samples, all judge-flagged; "most of his touches" is left alone, touch
  shares being real shares). OVERREACH didn't fire in round 4.
- Judge errors per judged report: 1.17, 0.8, 1.0, 0.4 over the four
  rounds; publishable 1, 2, 2, 3 of 6. On the twelve held-out players
  (rounds 3-4), 5 publishable. Small samples: one report flips a round.
- Rounds kept in data/processed/reports_sample_v{1,2,3}.json (round 4 is
  in reports.json) and logs/reports_sample_v{1,2,3,4}.log.
- First batch, 4 Oct 2026 (`--all --limit 25`, most-played first, so 14
  centre-backs): 23 new players, 6 publishable (Scott, Mata, Groß, van
  Hecke, Deman, Eggestein); all 3 defensive midfielders passed, 2 of 14
  centre-backs. ~$0.18 a player at API prices, not billed. Centre-back
  drafts reach for explanations: four said their box touches come "at set
  plays" -- plausible, but nothing in the facts splits touches, shots or
  aerials by situation (only passing and creation exclude set pieces,
  which the guide had blurred: now exact), and several linked two traits
  as cause and effect ("that partly reflects how often he plays long").
  OVERREACH grew to cover both, a share of "his play/distribution", and
  set pieces outside their own section; over every report so far the
  patterns match only real overreach (one false alarm, a set-pieces
  section naming set pieces, now exempt). A report the judge fails now
  gets a second round, rewritten with the judge's errors attached
  (`ROUNDS`, `--all --retry`), where before it was simply dropped.
  `--jobs N` writes N at once (threads over separate `claude -p` or API
  calls; one thread saves the store as each lands): the 28-report second
  round runs at 3 (~45 s a player one at a time). The key
  no longer includes the instructions' version, so a published report
  stays published when they improve; the old key had the batch rewrite
  van Dijk and Bruno, unpublished both times.
- On the site (4 Oct 2026): a "Scouting report" panel under the player's
  name (`web/src/components/Report.tsx`, data via `web/src/data/reports.ts`)
  -- headline and style, the rest behind "Read the full report" (stands
  out, does little, plays like with links to their pages, level, trend,
  set pieces, caveat). Labelled "Written by an AI model from this page's
  numbers (his last 15 matches) and checked against them", with the date
  written and the last match. Only published reports are exported; a
  player without one shows no panel. 7 so far (Rice, Pedri, Saka, Wirtz,
  Bellingham, Gvardiol, Mbappé), 24 kB. Second round (4 Oct): 20 of the
  28 unpublished rescued by the judge's feedback, 33 live.
- Going stale (29 Oct 2026): five weeks of matches changed every live
  report's list (22 their standouts too), while the panel still said "from
  this page's numbers". The label now names its matches ("from his last 15
  matches up to 20 Sept"). Rewrites: `--all --existing` takes the players
  who already have one; both rounds run in one go (`write_rounds`); and a
  rewrite that fails both keeps the published report (`keep`: an older,
  dated report beats none), noting the facts it was tried at so they aren't
  tried again. The first rewrite run hit an expired CLI login and recorded
  41 "failed" reports, each marked as tried; the store was restored, and a
  call that never reached the model (login, network, timeout: no output
  tokens) now raises TransportError and stops the run with nothing
  recorded.
- The rewrite, 30 Oct 2026 (`--all --existing --limit 41 --jobs 3`, on the
  subscription): 35 of 41 rewritten and published (both rounds), 4 failed
  the judge twice and kept their 4 Oct reports (Rodri, Mata, Cabrera,
  Tapsoba), 2 still have none; 39 live, up from 33. The first attempt hit
  a logged-out CLI and stopped at the first call with nothing recorded, as
  designed. `reports.json` is one file loaded
  by player pages; at full coverage (~2.5 kB a report, ~4.7 MB) it should
  be split, e.g. by player_id into buckets.

## Action values (29 Oct 2026)

Style says how a player plays; action values say how much what he does
moves his team toward a goal. Built here from the papers (socceraction
won't install beside pandas 2: see next steps 9).

- Action table (`scout/actions.py`, `scripts/build_actions.py` ->
  `data/processed/actions_<season>.parquet`): every on-ball action in order,
  SPADL's shape and vocabulary -- passes typed by situation (open play,
  cross, corner, free kick, throw-in, goal kick), take-ons, shots
  (penalties and direct free kicks apart), tackles, interceptions,
  clearances, fouls (the fouler: WhoScored records both sides), keeper
  actions, bad touches (an own goal is one, result owngoal) -- with carries
  inferred where a team's next action starts 3-60 m from where its last
  ended within 10 s. 9.0M actions over 5,651 matches (2.7-2.9M a season,
  ~23% carries, ~30 MB, ~24 s a season). Every season is checked against
  the style pipeline's counts -- passes, shots, take-ons, tackles,
  interceptions, fouls, per player per match, the same JSON read by
  different code -- and exits 1 on any disagreement: 0 of 175,000
  player-matches disagree. One Monza player with 51 events against Milan
  (2024/25) isn't in WhoScored's line-up; he has actions but no minutes and
  is reported, not compared.
- The check's first run found a bug in the style features: WhoScored flags
  an own goal isShot and isGoal, credited to the defender who scored it,
  and aggregate_match counted it as his shot -- 148, 147, 133 and 40 own
  goals in the four seasons. Fixed with a test, all seasons re-aggregated
  (29 Oct 2026). 373 of 1,976 top-10 lists moved, 260 only in order, 106
  by one name, 7 by more (Jacob Greaves 4: one phantom shot had made him a
  shooting centre-back). The football panel didn't move (17 of 30 with and
  without the fix); it fell from 21 in September on five weeks of form --
  Álvarez out of the index (too few starts), Lautaro #35 for Kane, Rüdiger
  #15 for van Dijk, Wirtz #28 for Bruno.
- xT (`scout/xt.py`, Singh 2018): a 16 x 12 grid; per cell how often an
  action is a shot, how often that shot scores, how often it's a move and
  where completed moves go; value iteration (48 rounds). Open play only --
  passes, crosses, carries, non-penalty shots; a completed move is worth
  xT(end) - xT(start), anything else 0. Fitted on 2023/24-2024/25 (5.6M
  actions): the goal-mouth cell 0.318, the centre circle 0.011, a team's
  own box 0.004; threat climbs steeply from the edge of the box.
- Checked on 2025/26, a season it hadn't seen (`scripts/xt_report.py`):
  against "his team scores within the next 10 actions", the deciles are in
  order (top decile 0.044 predicted, 0.061 seen; bottom 0.004 and 0.005;
  rank correlation across cells 0.985) -- it ranks well and runs a little
  low, since the label also counts goals after the ball is won back and
  set pieces won. Players, 900+ minutes, xT added per 90 within role:
  split-half reliability 0.68-0.87 over a season (Spearman-Brown); with
  npxG + xA, 0.20 (strikers) to 0.55 (DMs) -- a different axis, not the
  same one again; with progressive passes 0.70 for CBs and DMs, 0.18 for
  wingers, whose threat comes from carries. Eye test, top five: wingers
  Yamal and Olise 0.424, Doku; AMs De Ketelaere, Cherki, Yildiz; CMs Baena,
  Barella, Locatelli; DMs Kimmich, Pedri, Groß, de Jong; FBs Dimarco, Raum,
  Nuno Mendes; CBs Senesi, Bastoni, Schlotterbeck; strikers Dembélé,
  Vinícius, Mbappé.
- VAEP (`scout/vaep.py`, Decroos et al. 2019): every action valued by how
  it changes two chances -- the acting team scores within its next 10
  actions, or concedes -- from the game state (this action and the two
  before: type, result, body part, where, whose, how long ago; half, clock,
  score), each action from its own team's side (an opponent's mirrored).
  Gradient boosting (scikit-learn HistGradientBoosting, categories native,
  no new dependency), trained on 2023/24-2024/25 (5.6M actions, 51
  features, ~2 min), judged on 2025/26 (`scripts/vaep_report.py`; model in
  `data/processed/models/`, gitignored).
- The models on 2025/26: scoring AUC 0.80, Brier 15% better than the base
  rate, calibrated to the decile (top: 6.88% predicted, 6.81% seen);
  conceding AUC 0.80, 6% better (rare: 0.4% of actions; it needed a slower,
  more patient fit -- 21 rounds became ~250). On the passes and carries xT
  values, VAEP ranks "scores within 10" better: AUC 0.76 against 0.70.
- Two things the held-out season caught. (1) Shot outcomes are noise: a
  goal was worth +0.78, a miss -0.06, and players' shot values correlated
  ~0 between odd and even matches -- the reason goals_p90 left the style
  vector. Shots are now valued at their expected outcome (xG x if it
  scores + (1 - xG) x if it misses), with a shot model trained alongside.
  (2) That shot model first leaked: in 2023/24 and 2024/25 WhoScored
  stamped a goal about a second later after the previous action than a
  miss (a 3 s gap before 19% of goals, 9.5% of misses; not in 2025/26), so
  the time since the previous action gave the result away -- trained on
  2023/24 it scored AUC 0.88 on 2024/25 and 0.72 on 2025/26, with 50% too
  many goals. Timing is out of the shot model (`xg_columns`): AUC 0.785 on
  2025/26, 17% better than the base rate, calibrated (top decile 43.7%
  predicted, 42.1% seen), and per player 0.98 correlated with Understat's
  npxG per 90. The scoring and conceding models keep timing: they see the
  action's result anyway, and calibrate on 2025/26.
- Players, 2025/26, 900+ minutes, per 90 within role, split-half r (odd vs
  even matches): attacking VAEP 0.41 (AM) to 0.74 (DM) -- near xT's 0.51
  to 0.77, a little lower for AMs, strikers and wingers, whose values swing
  more; defensive VAEP -0.03 to 0.11, noise (most defending is off the
  ball, and conceding is too rare for one action to move it much), so it
  isn't shown. Rank correlation with xT 0.62-0.85, with npxG + xA
  0.33-0.52. Top fives: wingers Yamal 0.61, Olise, Doku; DMs de Jong,
  Pedri, Kimmich; CMs Locatelli, Barella, Vitinha, Mkhitaryan; AMs Cherki,
  De Ketelaere, Yildiz, Bruno; FBs Dimarco, Raum; CBs Schlotterbeck,
  Senesi, Bastoni, Guéhi; strikers Dembélé, Vinícius, Haaland.
- Side-by-side eye test, 30 Oct 2026 (`scripts/value_eye_test.py`;
  2025/26, open play: restarts and penalties out of both). They agree
  where a player's value is in his passing and carrying (rank r 0.74-0.87;
  the same top four wingers, Pedri and Kimmich atop DMs, Bastoni and
  Senesi atop CBs) and split on three things xT can't see:
  - Turnovers. xT scores a failed pass 0, VAEP charges what it cost:
    Trent 85th on xT, 43rd on VAEP (8.3 failed passes and 4 failed crosses
    per 90), Dybala 92nd and 43rd (take-ons, passes, touches lost).
  - Shots. xT ignores them, so its strikers are carriers (Becker, Honorat
    in its top eight; Kane 59th). VAEP: Kane 99th, Haaland 98th.
  - Movement without the ball, which neither sees -- but it hurts VAEP's
    box strikers. A shot is worth its xG minus the chance already there,
    so a tap-in's credit went to the pass: a striker gets 11-37% of his
    npxG as VAEP. Lewandowski 1st percentile (npxG+xA 96th; also 2.3 lost
    touches per 90), Guirassy 5th, David 11th, Thuram 20th, Sørloth 33rd.
  VAEP's DM list reads better (Pedri, Kimmich, de Jong, Enzo, Pavlović,
  Stiller, Rodri; xT has Iwobi and Barco). Shots straight after a
  restart (20% of shots) matter only for centre-backs -- 14 of 348 move
  20+ points, Gabriel 89th -> 75th -- so an open-play value leaves them
  out too. xT is steadier (split-half 0.51-0.77 vs 0.40-0.74).
- On the site (30 Oct 2026), attacking VAEP, chosen by Vraj over xT on
  that eye test. `scout/values.py` sums it per player per match in open
  play -- restarts out, and shots Opta places in a set-piece phase
  (FromCorner, SetPiece, ThrowinSetPiece: 27% of shots; the action table
  now keeps the flag) -- by part: passing, carrying, shooting, winning the
  ball, lost touches and fouls. `scripts/build_values.py` writes
  `values_<season>.parquet` (~20 s a season) with the model trained on
  2023/24-2024/25, so every action the site values is after its training
  seasons. The export sums each player's last 38 matches -- the season
  view's window, the same rows its list uses -- for the players the season
  view profiles (900+ minutes, 10+ starts; 1,563), divides by minutes
  once, and ranks within his season role (`values.json`, 97 kB). Season
  window only: VAEP holds up over a season, not 15 matches. A window
  match without values stops the export. In the pipeline,
  `action_values [season]` runs build_actions (whose count check exits 1)
  then build_values, with a blocking check that every match has values.
  The player page's side panel shows "On-ball value": the percentile, per
  90 against the role's median, the parts, and what it means -- including
  that it can't see runs without the ball, so read a striker's beside his
  npxG. Over the last 38 matches to 27 Oct: Yamal 100th (+0.59 per 90),
  Olise 99th, Kimmich 99th, Pedri 98th, Kane 98th, Mbappé 98th, Haaland
  96th, Bastoni 99th, Trent 71st, Lewandowski 3rd (striker median +0.04).
  Deployed 30 Oct 2026 (parity: 28,312 answers identical).
  The comparison drawer shows it too (30 Oct): a "Value added" row of a/b
  bars, each player's percentile within his own role, then both per-90s;
  a player below the season floors gets a dash, never a 0 -- and the
  drawer's trait rows now show a missing percentile as a dash as well
  (they drew it as 0).

## Own xG and xA (30 Oct 2026)

Understat covers only the top five leagues, and the engine needs its npxG,
npxG per shot and open-play xA -- so it can't go where clubs actually scout
(Eredivisie, Portugal, the Championship). Our own, from the events:

- Shots table (`scout/shots.py`): every shot with what's known before it's
  struck -- distance and the angle between the posts, body part, Opta's
  situation (one of seven on every shot), first touch, volley, individual
  play -- and the pass that set it up: Opta links an assisted shot to it
  (RelatedEventId, numbered within the shooting team), 70% of shots, never
  to the shooter; its type (cross, through ball, lay-off, corner...) and
  where it started. Nothing after the strike (where it went, blocked), and
  Opta's BigChance flag kept out as an analyst's call made knowing the
  outcome. Shots per player per match agree with the style pipeline's in
  162,000 player-matches but 1.
- Model (`scout/xg.py`): gradient boosting, penalties one rate (0.795).
  Trained on 2023/24-2024/25, on 2025/26 (`scripts/xg_report.py`): AUC
  0.777, Brier 14% better than the base rate, calibrated (10.1% predicted,
  9.9% scored; deciles in order). The assist adds a little (0.771 without);
  direct free kicks are poorly predicted (AUC 0.56 on 1,166). Per player
  against Understat (900+ minutes): npxG/90 r 0.983, open-play xA/90 0.950,
  npxG per shot 0.933. Understat's totals run ~15% above the goals scored
  (npxG 5,006 for ~4,300 non-penalty goals); ours 4,388.
- Steadier: split-half reliability within role is higher than Understat's
  in every role, for both (DMs' npxG 0.36 -> 0.52, strikers' xA 0.35 ->
  0.48).
- `scripts/build_xg.py` writes `xg_own_<season>.parquet`, each season
  valued by a model that never saw it (the other completed seasons; the
  current one by all of them): every season's npxG within 3% of its goals.
  `SCOUT_XG=own` (or `load_matches(xg="own")`) runs anything on it.
- Eye test (`scripts/own_xg_eye_test.py`), the engine on each: 8.4 of each
  top 10 kept, 82% keep 8+, 73% the same first name. Kane and Rice 10/10;
  Haaland, Lewandowski, Mbappé, Olise, Saka, Trent, van Dijk, Wirtz 9;
  Bruno 8; Pedri 7 (loses de Jong, Fagioli, Koke; gains Kimmich,
  Guendouzi, Fofana). Centre-backs move most (8.0): their npxG is mostly
  set-piece headers, where the models differ most.
- Football panel 17 -> 14 of 30, three near-misses: de Jong #11 for Pedri
  (limit 10), Grimaldo #12 for Davies (10), Marquinhos #28 for van Dijk (20).
- Transfer test: stayers the same (22%, median 7), movers a little better
  (10% -> 11%, top 10 38% -> 40%, median 20 -> 19). And the features travel
  with the player far better -- rank correlation across seasons, stayers /
  movers: npxG/90 0.41 / 0.29 on Understat, 0.42 / 0.35 ours; npxG per shot
  0.31 / 0.19 and 0.30 / 0.25; open-play xA 0.32 / 0.22 and 0.34 / 0.32.
  Part of Understat's xA was the team.
- The per-90s the site shows would change scale: ours are calibrated to
  goals, Understat's run high (Kane 0.82 -> 0.62 npxG/90, Olise's xA 0.36
  -> 0.27). Percentiles don't care; a reader who knows Understat's numbers
  will notice.
- Switching is the prerequisite for any new league: percentiles pool the
  leagues within a role, so every league needs the same source.

Switched 30 Oct 2026, Vraj's call (`XG_SOURCE` defaults to "own"):

- The npxG-per-shot prior re-estimated the same way (split-half within
  role, three completed seasons): 22-27 shots on ours at 20, 40 and 60+
  shots, 26-31 on Understat's (which had given 30). Ours is a little
  steadier, so 25. The panel is 14 of 30 at either.
- Pipeline: `own_xg` [season] replaces `understat_xg`, after the ingest
  (`build_xg.py --season`, ~6 s: it trains on the completed seasons each
  time). Blocking: every match with a shot has xG, and the shots table
  counts each player's shots as the style pipeline does (shots by players
  missing from the line-up -- the Monza player, 2024/25 -- counted apart).
  Warning: a season's npxG within three square roots of its non-penalty
  goals (2023/24 to 2026/27: -0.2, +2.0, -1.6, +0.2). Understat is no longer
  fetched by the refresh. The API's live reload watches `xg_own_*`.
- The coverage check skips a match without a shot: there's nothing to
  value. Holstein Kiel-Bochum (9 Feb 2025), whose feed stops in the first
  minute, was the one such match; it and the other partial feeds found then
  have since been dealt with (see "Partial feeds").
- The eye test with each source on its own prior: unchanged, 8.4 of 10
  kept. Rúben Dias (5/10) gains Saliba, Upamecano, Tah, Christensen,
  Bastoni for Jaquez, Amenda, Bozhinov.
- Transfer test on ours (`style_travel.py`, both changes of season): 15
  matches, stayers 22% / top 5 45% / median 7, movers 11% / 29% / 19 (were
  10% / 29% / 20); whole seasons 43% / 68% / 2 and 20% / 40% / 9 (were 44%
  and 19%). By role over seasons: centre-back movers 8% (were 5%), wingers
  45% against stayers' 51%. Shooting travels better (movers 0.35 -> 0.38),
  creation too (0.30 -> 0.32). The write-up's numbers follow; its two
  experiments (team-adjusted passing, learned embeddings) ran on Understat
  and say so.
- Scouting reports: `reports.key` now includes the xG source, recorded as
  `xg` on each report (one without it: Understat). Every report quotes npxG
  and xA, so all 41 are due a rewrite (`--all --existing`); until then the
  published ones stand, dated.
- The site credits our model for xG and xA (footer, universe, the
  pipeline story); `value_eye_test.py` reads the engine's source.

## Honours (29 Oct 2026)

Things the match data can't show, kept by hand in `web/src/data/honours.ts`
with a date and a source, checked before they go in: Harry Kane, Ballon d'Or
2026 (London, 26 Oct; the first Englishman since Michael Owen in 2001). His
page shows a gold badge above his name (`HonourBadge`, linking the source,
a sheen that's off under reduced motion); a laurel mark sits beside his name
in search and in other players' lists (`HonourMark`).

## Partial feeds (31 Oct 2026)

Five matches' WhoScored feeds held only part of the match, and nothing caught
them: the ingest cached and aggregated them, and every check passed. Median
touches per match run 1,262-1,313 a season; no whole match falls under 0.67
of its season's median, or has nobody on the pitch for 88 minutes.

- Sassuolo-Lazio (27 Oct 2026): cached mid-match. The Tuesday refresh failed
  at 07:33 and Dagster retried it at 11:57 (Pacific); Serie A reached the
  match at 19:02 UTC, 68' in (`statusCode` 3, `elapsed` "68'", 2-6 at the
  time). Its kickoff had passed, which was all the ingest asked, and
  soccerdata serves a cached page forever. 955 touches (0.73 of the median),
  70 minutes the longest anyone played, late subs missing (Pinamonti's 14
  minutes). Refetched alone: 2-6, 1,376 touches.
- Rayo Vallecano-Athletic (10 Oct 2026): abandoned at 24' after fans threw
  objects in a protest against the club's president (`statusCode` 5, "Abd");
  cached ten days later, not mid-match. LaLiga has the rest played behind
  closed doors, and WhoScored lists it on 9 Dec under the same game_id. 187
  touches, starters at 24 minutes. JSON and aggregate deleted: it's out of
  the data until it's finished, and the next run after 9 Dec fetches it.
- Nantes-Toulouse (17 May 2026): stopped at 21' by a pitch invasion (0-0)
  and not restarted; WhoScored lists it finished. 346 touches in 21 honest
  minutes: kept, as abandoned.
- Montpellier-Saint-Etienne (16 Mar 2025): stopped at 59' after flares
  (0-2), not restarted; finished on WhoScored. 849 touches in 59 minutes:
  kept, as abandoned.
- Holstein Kiel-Bochum (9 Feb 2025): an ordinary 2-2 whose feed stops a
  minute after kickoff -- 22 events, all in minute 0, its `timeStamp`
  14:31:19 for a 14:30 kickoff; WhoScored serves the same today, so a
  refetch can't help. `maxMinute` 0 falls back to 90, so 22 players had 90
  minutes and 13 touches between them. Now unavailable, like Rennes-Metz:
  its rows are out of player_matches_2425 (54,264 rows, Bundesliga 305 of 306).

The guards:
- `load_match` refuses a feed whose `statusCode` isn't 6 (`NotFinished`);
  5,650 of the 5,651 cached feeds are 6. `elapsed` can't be used: it comes in
  the page's language ("FT", "F", "MS", "Fim"). The ingest deletes such a
  JSON instead of aggregating it ("not finished" in its summary line), so a
  run after the final whistle fetches the match whole.
- `BROKEN_FEEDS` and `ABANDONED` in `scout/source_whoscored.py`, each with
  its reason: a broken feed is unavailable (`NoEventData`); an abandoned
  match stays, with the minutes it lasted.
- A blocking check on whoscored_events, `every_match_is_whole`
  (`checks.partial_matches`): a match under half its season's median
  touches, or with nobody on the pitch for 85 minutes, stops the refresh
  unless it's in `ABANDONED`; its metadata says what to do. On the data
  before the fix it found exactly these five. Touches alone would have
  missed Sassuolo-Lazio; minutes alone, Kiel-Bochum.
- Tests, each failing with its guard taken out: `test_source_whoscored.py`
  (in play, abandoned, broken), `test_ingest_unfinished.py` (a fake
  WhoScored that caches pages: the snapshot is dropped and fetched again;
  local only, CI has no soccerdata), `test_pipeline.py` (the check on a
  synthetic season; a partial feed stops the refresh before xG).

Eye test, run on Understat's xG, which the committed code still used then
(2026/27 rebuilt: 404 matches; Understat re-joined from its cache,
+3 rows for the late subs; actions and values rebuilt, 0 of 12,691
player-matches disagree): 779 of 1,981 form lists moved, 517 only in order,
248 by one name (195 of them the 9th or 10th), 14 by two or more -- all but
one at the four clubs. Season view: 443 of 1,564, 3 by two names. Elsewhere
the top three similarities moved 0.0009 on average. The football panel holds
17 of 30, the same 13 misses. Nico Williams, Berardi, Guendouzi, Rovella and
Laurienté don't move; Iñaki Williams swaps Cutrone for Daghim; Aitor Paredes
loses Rüdiger and van Dijk for Rúben Dias and Bozhinov, ball-playing
centre-backs either way; Balliu gains Nacho Vidal and Adam Smith, veteran
right-backs like him. Pinamonti moves most -- his window gained the missing
cameo and lost an older start: Dieng, Piccoli and Barry stay, Sesko,
Douvikas and Calvert-Lewin give way to Emersonn, Bakambu and Muniz. Peio
Canales and Mujaid Sadick leave the index: without Rayo-Athletic's 24'
they have under 5 starts.

## A sixth league: the Championship (5 Nov 2026)

Own xG removed the last thing tying the engine to five leagues, so we probed
three more on `own-xg`, before it merged: 20 regular-season matches each of
the Eredivisie, Primeira Liga and Championship. All 60 feeds had the top
five's shape and went through `load_match`, the shots and action tables, the
pipeline checks and `build_index`, no captcha. Nothing in the fixture list
marks a coverage gap (`matchIsOpta` is false on all 5,708 finished top-five
fixtures), so only fetching shows one: the Eredivisie's Conference League
play-offs were null feeds, both of the two fetched.

The Championship won on players. In the sample, 82 of 481 had 900+ top-five
minutes in 2023-27, 19% of its minutes, against 6% for the Primeira and 4%
for the Eredivisie. The same players either side of the line is what an eye
test needs, and what no other league gives.

Prerequisites, none of which changes the top five (same folders, `shots_2526`
rebuilt identical at 44,049 rows, 150 matches re-aggregated with no
difference, no shootout anywhere in the cache):

- `touchmap.season_dirs`: `shots.season` and `build_actions` walked the events
  folder, so a league merely cached entered xG training. They read LEAGUES now.
- `load_match` drops penalty shootouts (period 5), which the play-offs can
  reach. Tested on a doctored copy only: no real feed holds one.
- `ingest_events._slug` gives `eng-premier-league`, not `eng`, or two English
  leagues would share a log. The ingest's log names change with it.
- `config.leagues_in(season)` and `first_season` in a LEAGUES entry: a league
  that joins later isn't expected in older seasons.
- `calibrated_in_each_league`, a warning at |z| > 3: the season's total can
  hide a league running hot behind a cold one. No season trips it (largest
  2.7, the Premier League in 2025/26).

The backfill sits in `~/soccerdata-championship` (`SOCCERDATA_DIR`, with its
own `config/league_dict.json`), because `main` lacks the LEAGUES gate and a
Championship folder in `~/soccerdata` would enter xG training at the next
refresh. It moves across only after the gate has merged.

A captcha stopped it on 5 Nov, 334 matches and 96 minutes in, at 17 s a match.
It stopped there on purpose, nothing retried. Cached: 354 of 725 -- 350 of
557 from 2025/26 (everything to 30 Jan, plus seven seeded later) and 4 of 168
from 2026/27. The rest should go in smaller sittings, 2026/27 first, clear of
the refresh: the last-15 window wants current matches, and these stop in
January.

All 354 are whole: no null or unfinished feed, the smallest at 0.79 of the
median's 1,206 touches, none under 92 minutes, no unmapped position, shots
table and style pipeline agreeing on every player-match. Trained only on the
top five, the model gives 859.4 npxG for 855 non-penalty goals (+0.5%, z -0.2;
chance alone allows about 6%), AUC 0.77. The top five's unseen-league gaps ran
-5.7% to +10.8%. Single months swing (October +19%, November -11%), which is
why the 20-match read of -10% meant nothing. It's a league of long throws:
5.5% of its shots come from throw-ins against 2.4% in the top five, and on
those the model gives 40.4 for 31 goals (z -1.7). Within chance, but the first
thing to recheck on a full season. Assisted share 0.677 (top five 0.709).

Left before it can ship: the other 371 matches; `"first_season": "2526"` in
LEAGUES and a real `league_dict.json`; pooled or fixed percentile scale
(adding a league keeps 7.4-7.9 of 10 names; among the same candidates pooled
keeps 9.3, fixed 9.6); site and report wording that says five leagues
(`Landing.tsx`, `Universe.tsx`, `Seasons.tsx`, `reports.py`); `--level`
compares raw npxG+xA across leagues, with no league adjustment; and the eye
test, the same players either side of promotion and relegation first.

## Known rough edges / next steps

1. Backfill 2024/25: done 30 Sept 2026 (see State). It doesn't change
   the 15-match style window, but: (a) it tests whether similarity measures
   the player or his team -- only 6 players have 900+ minutes at two clubs now,
   summer-2025 movers would add a full season at each; (b) set-piece
   ratings firm up (median taker 58 deliveries, reliability 0.37 -> ~0.54);
   (c) season-by-season context in the app. Decide on 2023/24 after (a).
   (a) answered 1 Oct 2026: see "Does style travel?". (b) done 1 Oct 2026:
   quality rated on every ingested season. Today's rated takers go from a
   median of 58 deliveries to 100, and 428 of the 1,865 players in the
   index are rated, up from 282. Re-estimating the prior on four seasons moved it from 100
   to 150 (method of moments 143-171 at floors of 30-150 deliveries;
   split-half 136-205; 2025/26 alone, where 100 came from, gives 71-130),
   so reliability at the median taker goes from 0.28 (58 deliveries at
   k 150; 0.37 was with k 100) to 0.40. Early (2023/24-24/25) against late
   (2025/26-26/27): r 0.33 for 77 takers with 60+ deliveries in each, the
   same as odd against even matches at ~90 a half (0.30); takers who
   changed club 0.26-0.36, too few (14-29) to separate. Old and new
   percentiles agree (rank correlation 0.83, median shift 6 points); the
   one-season extremes move most: Kimmich 1st -> 31st (436 deliveries),
   Grimaldo 29th -> 76th, Raum 99th -> 89th. A player can now pass
   `--set-pieces` on older deliveries while taking few today (Gilmour, 0.3
   per 90, 85th, in Rice's list): the filter is about delivery quality,
   and sp_90 sits beside it.
   (c) done 1 Oct 2026: season by season on the player pages (see "Web
   app").
2. Leagues have uneven match counts early in a season (La Liga 64 vs
   Bundesliga 33).
3. Ingest hardening: done 30 Sept 2026 (see "Scraper hardening").
   Captchas: first seen 13 Oct 2026, four leagues at once; soccerdata can't
   solve them headless and failed with "'NoneType' object is not
   subscriptable". Now `ingest_guard.CaptchaSeen` notices soccerdata's
   warning, the league says so and exits `CAPTCHA_EXIT` (3), the asset fails
   with that in words (`run(..., explain=)`), and the notification carries
   it. The ingest retries after 30 then 60 min (it was once, after 5) --
   the captcha cleared by the next run. Nothing tries to get past one. The
   deploy retries 4 times at 2, 4, 8, 16 min after a network outage on 23
   Oct outlasted two one-minute retries.
4. Web app: first version done (search, style profile, similar players with
   the set-piece and level filters, side-by-side comparison; state in the
   URL); it picks up new data without a restart. Now becoming a public
   portfolio site, static on Vercel (see "Portfolio site" below): 1. data
   export + browser engine (done), 2. site foundation and motion design
   (done), 3. player universe and player pages (radar, touch heatmap,
   neighbour web) (done), 4. story landing page (done), 5. deploy (done,
   30 Sept 2026: https://playslike.vercel.app; the first address,
   player-scout-hazel.vercel.app, still works). Redeployed 1 Oct 2026 with
   the transfer test on the landing page and the index through 20 Sept
   2026 (1,865 players).
5. WhoScored codes Barcelona's double pivot as DMC, so Pedri's main role is
   DM (he is CM as well now).

Roadmap (1 Oct 2026), in order -- each piece solves a measured problem:
6. Orchestrated pipeline: done 1 Oct 2026 (see "Orchestration").
7. Learned, team-invariant player embeddings -- the flagship. First round
   done 2 Oct 2026 (see "Learned embeddings"): a 72-parameter learned
   reweighting beat the engine on the transfer test but failed the football
   eye test (it dropped attacking output), so today's engine stays.
   Original plan: The transfer
   test says movers find their old self in their top 10 38% of the time,
   stayers 57%: part of the vector is the team. Train an encoder where the
   same player in different windows is close (contrastive) and an
   adversarial head can't recover his club (gradient reversal). Train on
   2023/24 -> 2024/25, test on 2024/25 -> 2025/26; recall@1/5/10 for movers
   and stayers against today's engine. Ships as vectors.json; the browser
   engine doesn't change.
8. Scouting reports by an LLM, generated in batch at export time from the
   structured profile, with an automated faithfulness check (every number
   verified against the data in code, unsupported claims judged); pass
   rate and cost tracked. Optional: plain-English search via tool calls.
   Built 3 Oct 2026 (see "Scouting reports"); next: a sample for the eye
   test, then the batch and the player page.
9. Action values (xT, VAEP via socceraction) from the raw events: a second
   axis beside style, with time-based splits and calibration.
   Started 29 Oct 2026. socceraction is out: its latest release (1.4.2)
   pins pandas<2, numpy<2 and lxml<5, and won't install beside this stack
   (Python 3.14, pandas 2); a second environment for an ageing library
   isn't worth it. So both are built here from their papers -- VAEP
   (Decroos et al., 2019) and xT (Singh, 2018) -- on our own event parsing.
   The raw JSON has what they need beyond today's parser: period, minute,
   second and event order, body part, situation (open play, set piece,
   corner, penalty). Data: 5,256 matches over three full seasons plus
   2026/27's so far; a match parses in 0.02 s. Plan: (1) an action table
   per match, SPADL-style (passes, crosses, carries between events,
   take-ons, shots, tackles, interceptions, clearances), checked against
   today's counts; (2) xT on passes and carries, the transparent baseline;
   (3) VAEP -- will the team score / concede in the next 10 actions --
   with gradient boosting (sklearn's HistGradientBoosting, no new
   dependency), trained on 2023/24-2024/25, tested on 2025/26, judged on
   Brier score and calibration against the base rate; (4) value per 90
   within role over the same window as style, eye-tested and split-half
   checked; (5) on the site, value beside style.
10. A write-up: does a similarity engine measure the player or his team?
   Drafted 30 Oct 2026: `docs/player-or-team.md` (~3,700 words) -- the
   transfer test, where the team lives, the two attempts to take it out
   (relative passing; learned embeddings and the Goodhart failure), the
   football panel, VAEP's off-ball blind spot, a reading guide for scouts.
   On the site at `/player-or-team` (see "Web app").
Not planned: Kafka, Spark, Kubernetes, a feature store -- ~54k rows a
season, updated twice a week, needs none of them.

## Web app

The site (`web/`) is static and searches in the browser -- see "Portfolio
site". Routes: `/` landing, `/explore`, `/player/:id` (filters and the
comparison in the query string: `?sp=&level=&age=&n=&vs=`), `/universe` (every
player on the style map, `?p=` selects one; `web/src/components/universe/`:
Canvas 2D, d3-zoom for the camera, d3-quadtree for hit tests), and
`/player-or-team`, the write-up (`web/src/pages/Writeup.tsx`): it renders
`docs/player-or-team.md` itself (imported `?raw`, parsed by `marked` 18.1.1,
pinned; `web/src/data/writeup.ts`), so GitHub and the site show one text.
The transfer test's live charts (the curve, the traits, the three
transfers, exported from `Travel.tsx`) go where the markdown says
`<!-- figure: name -->`; a block closed by `<!-- /figure -->` is the
GitHub fallback the chart replaces. `web/tests/writeup.test.ts` parses the
real file: an unknown figure, a link left pointing into the repo, or an
unclosed marker swallowing text fails CI. A contents list follows the
reader on wide screens; its own chunk, 25 kB gzipped. A player page
shows his trait groups as a radar, where he touches the ball (heatmap with
shares by third and lane), and his list as a web (`web/src/components/viz/`);
the comparison drawer overlays both players on the radar and puts their
heatmaps side by side. Two choices sit in the filter bar, both in the URL
(`?focus=&tf=season`): a focus (Passing, Progression, Creation, Goal threat,
Carrying, Defending, Aerial -- that trait group counts 3x, `FOCUS_FACTOR`,
on both sides of the cosine; ScoutIndex.find does it by brute force,
engine.ts by `scaledCosine`), and a timeframe -- Form, the last 15 matches,
or Season, the last 38 with 900+ minutes and 10+ starts (`season/*.json`,
fetched the first time someone switches; 1,522 players). In season view the
list, radar, trait bars and comparison all use the season index; the
heatmap stays on the last 15 and says so; a player below the season floors
keeps form with a note. Below them, season by season
(`web/src/components/Seasons.tsx`): a column per completed season, each
built on that season alone (`scout/seasons.py`: every league match, 900+
minutes and 10+ starts to be profiled, ranked against that season's
players), and a last column for his last 15 matches, the search's window.
Rows: club, role and minutes, the nine trait groups shaded by percentile,
npxG and xA per 90, who he played most like that season (main role, one
matrix product per role, not a search per player), and where his previous
season's self ranks among everyone in his role (the transfer test's
measure). Below the bar a season still shows club and minutes, with dashes.
The line above it names his biggest change between his first and latest
whole seasons in the same role -- not against the last 15 matches, which
are noisier, and never across roles, since percentiles are within role.
1,812 of 1,865 players have at least one completed season. The landing page tells how it works through one real
player (the first of Olise, Yamal, Bruno, Pedri in the data): his touches
arrive on a pitch as you scroll (dots sampled from his touch map, not
events), become his heatmap, his trait bars, his radar, then his closest
matches on the style map. Then "what the checks caught" (eight bugs from
this file, as case files that scroll sideways), "the transfer test" (does
style travel? `Travel.tsx`: how often a player's old self is among his k
closest, stayers vs movers vs chance, with a slider; trait groups as
stayer -> mover dumbbells; three transfers picked by rule, not by hand --
the most-played mover who finds himself, the one now closest to a player
from his new club, the one furthest from himself) and the pipeline
(`web/src/components/story/`). Every page is its own chunk (`React.lazy`), so
GSAP loads with the landing page and d3 with the universe. Motion: `motion`
(Framer Motion) for components and page transitions, Lenis smooth scroll,
GSAP + ScrollTrigger for scroll scenes; all off under prefers-reduced-motion
(`<MotionConfig reducedMotion="user">`, Lenis skipped). Fonts self-hosted via
@fontsource (Space Grotesk, Inter). `web/vercel.json` rewrites every path to
index.html so deep links work. Screenshots of the in-app Browser pane taken
while it's hidden catch animations mid-way (rAF pauses): check state with JS
instead.

The JSON API is still there for programmatic use. `api/main.py` builds the
index at startup and serves JSON: `/api/players?q=`
(accent-insensitive name search), `/api/players/{id}` (summary + style
profile), `/api/players/{id}/similar` (n, max_age, set_pieces, level),
`/api/compare?a=&b=`, `/api/meta`. Players are addressed by WhoScored
player_id, not name. The CLI and the API share `scout/search.py`, so they
give the same answers (the CLI's output was checked byte-for-byte after the
move). `web/` keeps everything a view depends on in the URL
(`?player=&vs=&sp=&level=&age=&n=`), so links and back/forward work.

No restart after an ingest: every `SCOUT_RELOAD_SECONDS` (default 60, 0 =
off) the API checks the files it loads (`player_matches_*.parquet`,
`xg_own_*.parquet`), and when they change rebuilds the index in the
background and swaps it in. The ingest scripts write those files atomically
(`scout/files.py`), so a reload never reads half a file. A rebuild that fails
keeps the last good index serving and shows why in `/api/meta` as
`reload_error` -- expected between `ingest_events.py` and `build_xg.py`
for the same matches, when xG coverage is below 95%; it clears when the xG
lands. `loaded_at` in `/api/meta` says when the
index being served was built.

## Portfolio site

A static site on Vercel: no server. `scripts/export_site.py` writes the index
to `web/public/data/` (gitignored; `vercel deploy` uploads it):
`players.json` (summaries, roles, within-role percentiles, style-map
position), `vectors.json` (one weighted style vector per player-role row),
`meta.json`, `touches.json` (loaded by player pages only), `seasons.json`
(each completed season's profile per player from `scout/seasons.py`, 519 kB,
player pages only, compact rows decoded in `web/src/data/seasons.ts`), and
`travel.json` (the transfer test's summary from `scout/travel.py` over the
completed seasons in `travel.SEASONS`, ~2 kB, loaded by the landing page),
`reports.json` (the scouting reports that passed their checks, player
pages only; see "Scouting reports"), and `values.json` (on-ball value over
the last 38 matches, player pages only; see "Action values"). The style map is t-SNE on the raw features standardized across
all players -- not the within-role percentiles, which put each role on its
own scale -- so roles form regions and hybrids sit between them. It lays
itself out from attack to defence along x (strikers -0.80, centre-backs
+0.71); t-SNE's orientation is arbitrary, so the export flips x when needed
to keep that direction, and the universe page labels the axis. Map distance
only approximates similarity: a player's matches come from the within-role
index and can sit far apart on the map.

Touch maps (`scout/touchmap.py`) count every isTouch event on an 18 x 12
grid over each player's style window -- `features_events.window_matches`,
the rows his features are summed over, so the heatmap shows the matches the
search saw. The export fails if a window match has no cached JSON or a grid
doesn't sum to the touches his window counted (all 1,852 agree; ~16 s for
~2,000 matches). Opta y runs from the right touchline (0) to the left (100):
left-backs average 81. `touches.json` holds, per player, his touch count,
one character per cell (62 levels of his busiest cell; rows from his left
touchline, attacking right) and exact shares by third and lane -- 491 kB,
246 kB gzipped. Eye test: Davies 78% down the left, Olise 75% right and 68%
in the final third, van Dijk 3% on the right, Rodri 61% in the middle third.

`web/src/engine/engine.ts` is a TypeScript port of `scout/search.py` and
`ScoutIndex.find` that runs on that bundle in the browser. It must answer
exactly as Python does:
- CI: `scout/engine_fixture.py` builds a synthetic league and writes its
  bundle plus scout.search's answers to `web/tests/fixtures/synthetic.json`;
  `npm test --prefix web` checks the engine against it, and
  `tests/test_site_export.py` fails if the fixture is stale -- so a change to
  the Python search forces the TypeScript one to follow. The same file writes
  `web/tests/fixtures/touches.json` (a touch map with cells in known places)
  for the heatmap decoder's test.
- Real data, locally: `python scripts/export_site.py --parity && npm run
  test:parity --prefix web` -- every player x 8 settings (three of them
  focused), on both views: 14,920 answers for the 15-match index and 12,176
  for the season view, identical (1 Oct 2026; first run 9,260 answers on
  1,852 players x 5 settings). With --parity the export takes ~3 min:
  Python answers every focused query by brute force. Getting there found two export bugs: role weights
  rounded to 6 dp broke an exact 17.5/12.5 slot tie differently than Python,
  and 6-dp vectors swapped two players 6e-8 apart. Weights go out at full
  precision, vectors at 9 dp.

Deploying (Vercel, project `player-scout` on Vraj's account, linked in
`web/.vercel/`, gitignored): build locally, where the data is, and upload the
build -- `python scripts/export_site.py`, then in `web/`: `vercel build --prod
&& vercel deploy --prebuilt --prod`. There is no Git integration on purpose:
the data isn't in git, so a build on Vercel's servers would have none. The
link-preview tags in `web/index.html` carry the absolute domain
(playslike.vercel.app); change them with the domain. Another free
*.vercel.app name can be added to the project any time
(`vercel domains add <name>.vercel.app player-scout`); old ones keep working. `vercel link`
wrote an OIDC token to `web/.env.local` (gitignored, unused by the build).
A deep link to `/universe?p=` failed only once deployed: data arriving before
the page's chunk mounted the map before the page measured its layout, and the
camera aimed at the placeholder layout. The map now mounts after the first
measurement, and re-aims after any re-layout until the viewer takes the camera.

## Tests

`tests/` builds synthetic rows and match JSON (`tests/builders.py`) -- the real
data isn't in git -- and CI (`.github/workflows/tests.yml`) runs them on every
push to main and every PR. Each bug fixed so far has a test that fails if it
comes back (Throughball casing, set pieces in creation counts, FWL/FWR, role
flip-flop, key passes counted twice, wrong Understat rosters, ...): all 14
were checked by reintroducing the bug. Fix a bug, add its test.

## Working rules

- Verify a data source actually contains data before building on it. Uniform
  emptiness across every file is a source change, not a parser bug — search
  for news before debugging code.
- Never fill missing features silently. The quality gate exists because this
  project twice produced confident, plausible, wrong results.
- Eye-test in the terminal before putting results behind a UI.
- Data terms (checked 30 Sept 2026). WhoScored's terms (last modified
  5 Nov 2018) prohibit "the copying, downloading, reproduction,
  republication ... of WhoScored.com content including ... all statistics,
  data" without an official licence -- no non-commercial exception. A public
  app showing stats derived from it is republication. The repo holds no
  data. Understat has no terms
  page; its support said in 2018 the data is free for non-commercial use.
  StatsBomb open data (licensed, with attribution) was checked as a public
  alternative: its recent league seasons are one team only (Bundesliga
  2023/24 = Leverkusen's 34 matches, Ligue 1 2022/23 = PSG's 32), too thin
  for a similarity engine. A licensed public version needs licensed data.
  Decision (30 Sept 2026): publish anyway, as a non-commercial portfolio
  site, accepting a possible takedown request -- derived numbers only
  (percentiles, per-90s, similarities, aggregated maps), no raw events, no
  bulk download or open API, both sources credited. Pull the data if asked
  (deploy a build without web/public/data, or remove the Vercel project).
  Deployed 30 Sept 2026.
