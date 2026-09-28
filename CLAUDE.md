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
features from raw events — see `scout/source_whoscored.py`. Understat
(`scout/source_understat.py`) can add xG/xA per player-season; not yet wired in.

## Pipeline

```
scripts/ingest_events.py   WhoScored -> per-match player aggregates (cached)
scout/source_whoscored.py  event JSON -> per-player per-match counts
scout/features_events.py   rolling last-N-matches window -> per-90 + ratios
scout/quality.py           fails loudly if features are empty/hollow
scout/pipeline_events.py   percentile within role -> centre -> weight -> index
scout/similarity.py        cosine nearest neighbours, one index per role
scripts/scout.py           CLI
```

- Roles come from WhoScored positions: CB, FB, DM, CM, WM, AM, W, ST (GK excluded).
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
python scripts/ingest_events.py --season 2526           # full backfill, ~5–6 h
python scripts/scout.py "Michael Olise"
python scripts/scout.py "Rodri" --explain "Zubimendi"
python scripts/scout.py "Pedri" --min-minutes 450
```

Long runs: `caffeinate -s nohup python scripts/ingest_events.py --season 2526 > logs/backfill.log 2>&1 &`

Ingest is headless by default (a visible Chrome window steals focus on every
page load). `--no-headless` only if a run stalls — soccerdata can't solve a
captcha headless. Ingest skips fixtures whose kickoff hasn't passed, and is
resumable: raw JSON cached by soccerdata, aggregates in `data/raw/events/`.

## State (late Sept 2026)

- 2026/27: 230 matches ingested across 5 leagues (~4–6 rounds). Eye test
  passes: Davies -> Hakimi, van Dijk -> Cubarsí/Huijsen, Olise ->
  Vinícius/Saka, Rice -> Kimmich/Xhaka. Similarity spread 0.30–0.72.
- 2025/26 backfill: not yet run. Needed before results can be trusted —
  four matches per player is thin.
- `--min-minutes` default is 270 for an early season; raise toward 900 as
  the season matures.

## Known rough edges / next steps

1. Run the 2025/26 backfill so the window spans the season boundary.
2. Success ratios (take-on/tackle/aerial success) are NaN when a player never
   attempts the action; currently filled with the role median. Treat
   "never tried" distinctly from "tried and failed".
3. Rodri resolves as CM, not DM (modal WhoScored position). Review role
   resolution once more data exists.
4. Leagues have uneven match counts early in a season (La Liga 64 vs
   Bundesliga 33).
5. Wire Understat xG/xA in as a per-player join.
6. Ingest hardening: concurrency, retries with backoff, basic monitoring.
7. Then the web app: FastAPI over `build_index()`, React front end.

## Working rules

- Verify a data source actually contains data before building on it. Uniform
  emptiness across every file is a source change, not a parser bug — search
  for news before debugging code.
- Never fill missing features silently. The quality gate exists because this
  project twice produced confident, plausible, wrong results.
- Eye-test in the terminal before putting results behind a UI.
- WhoScored is an unofficial source: fine for a portfolio demo; check terms
  before publishing or redistributing data.
