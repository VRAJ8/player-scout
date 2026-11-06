# player-scout

[![tests](https://github.com/VRAJ8/player-scout/actions/workflows/tests.yml/badge.svg)](https://github.com/VRAJ8/player-scout/actions/workflows/tests.yml)

**Give it a player, it finds the players who play like him** — 1,865 players
across the Premier League, La Liga, Serie A, Bundesliga and Ligue 1, compared
on their last 15 matches.

**Live: [playslike.vercel.app](https://playslike.vercel.app)** ·
**Write-up: [Player or team? What a football similarity engine actually
measures](https://playslike.vercel.app/player-or-team)** ([also on
GitHub](docs/player-or-team.md))

It's the question a recruitment department asks when a starter leaves: who
else does the same job? Not who has similar goals and assists, but who
touches the ball in the same places, passes the same way, carries it the same
way and defends in the same zones — built from every pass, tackle, take-on
and shot, with their pitch coordinates.

![Michael Olise's page: his style shape and the players most like him](docs/img/player.png)

Nothing in the pipeline knows Olise, Yamal and Kvaratskhelia are all
inverted wingers who create. It works that out from the events.

## What it does

- **Style similarity within role.** Each player is compared with players in
  the same role (CB, FB, DM, CM, WM, AM, W, ST) over his last 15 matches, on
  36 features in nine trait groups: passing, progression, creation, carrying,
  shooting, defending, aerial, positioning, discipline.
- **Output level beside style.** Style and level come apart: Harry Kane's
  closest style match is Antoine Griezmann, who produces half his goal
  threat (0.34 npxG per 90 to 0.62). Results show npxG and open-play xA per
  90, and `--level` keeps only those at his output.
- **Blind Scout, a daily game.** One hidden player a day, a scouting file with
  the name blacked out. Name anyone and the engine says how close that
  player's style is; every wrong guess unseals another clue and glows on the
  style map. Eight guesses, no server: it's the search, played in the browser.
- **Set pieces, measured properly.** Who takes set pieces is the coach's
  call, so it's kept out of the style match and shown separately — as duty
  (deliveries per 90, this season and last) and quality (chances per 100
  deliveries, rated on every season since 2023/24, since it holds from one
  to the next). They come apart: Michael Olise takes 3.9 per 90 and rates in
  the 6th percentile.
- **Players who play two roles.** Pedri (DM and CM), Vinícius (winger and
  striker) and 279 others are compared in both roles.
- **Side-by-side comparison** of any two players, trait by trait, with
  their style shapes overlaid and their touch maps side by side.
- **A public site that searches in your browser.** The index is exported as
  static data and a TypeScript port of the search runs client-side, checked
  against Python on every answer (1,865 players × 8 settings, 14,920
  answers, plus the season view's 12,176). Searches take a brief: a focus
  (passing, goal threat, defending...) and a timeframe (form over 15
  matches, or the season over 38). Every player on one style map; player
  pages with a radar, a touch heatmap,
  his matches as a web and his style season by season since 2023/24; and a
  scroll-told story of how it works.
- **On-ball value beside style.** How much a player's actions on the ball
  add to his team's chance of scoring, net of the ball he gives away (VAEP,
  trained on past seasons and judged on one it never saw), per 90 over his
  last 38 matches as a percentile within role — chosen over expected
  threat by a side-by-side football eye test, and shown with what it can't
  see: runs without the ball.
- **Scouting reports, checked.** A few paragraphs on how a player plays,
  written by an LLM from his numbers. Every number is checked against the
  data in code and every claim by a second model; only reports that pass
  are published, dated with the matches they were written from.
- **A command-line tool**, and a FastAPI app for local use that picks up new
  data without a restart.

| Every player on one style map | Where he plays, and who sits around him |
|---|---|
| ![The universe: every player placed by style, Pedri and his matches lit](docs/img/universe.png) | ![Olise's touch heatmap and his neighbour web](docs/img/visuals.png) |
| **Comparison: style vs level** | **How it works, told through one player** |
| ![Harry Kane compared with Antoine Griezmann](docs/img/compare.png) | ![The landing page's story: Olise's touches become his heatmap](docs/img/story.png) |

## How it works

```
WhoScored match events ──> per-player per-match counts ──┐
  └──> every shot ──> our own xG model ──> xG and xA ─────┴─> per player-match
  ──> last 15 matches: sum counts, divide by minutes once
  ──> role: most-started role, near-ties settled by career; hybrids in both
  ──> per-90 rates and style ratios, small samples shrunk toward the role
  ──> quality gate ──> percentile within role ──> centre ──> equal-weight groups
  ──> cosine nearest neighbours, one index per role
```

1. **Ingest.** Opta event streams from WhoScored, one match at a time: every
   event's type, outcome, start and end coordinates, and qualifiers (cross,
   through ball, key pass, corner, free kick).
2. **Count.** Per player per match: progressive passes from the ball's
   forward gain, passes into the final third and box from end coordinates,
   touches by third, defensive line height — creation counted from open play
   only.
3. **Value the shots.** Every shot's expected goals, from what's known before
   it's struck: where it was taken, the body part, the situation, and the
   pass that set it up, whose passer gets the xA. A gradient-boosted model
   (scikit-learn), and no season is valued by a model that saw it: each is
   valued by one trained on the others. Each season's npxG lands within 3%
   of its non-penalty goals. (Understat supplied xG until October 2026;
   ours agrees with it per player at r 0.98, varies less from match to match,
   and doesn't tie the engine to Understat's five leagues.)
4. **Window and rate.** Sum each player's last 15 matches and divide by
   minutes once, so a 12-minute cameo and a full 90 combine correctly.
5. **Compare.** Percentile within role, centre at zero, weight each trait
   group equally, nearest neighbours by cosine similarity.

## Design decisions

**Computed features, not borrowed ones.** A progressive pass is defined by
the coordinates of the pass, not by a provider's table. When a provider
changes a definition — or disappears — nothing downstream moves.

**Centring before cosine.** Percentiles live in [0, 1], so every vector
points into the same corner and cosine similarity reads ~0.96 for everyone.
Centring at 0.5 makes it "do these two deviate from average in the same
directions": scores went from a 0.956–0.968 band to 0.30–0.72.

**Shrinkage, with strengths estimated from the data.** A winger with 7 of 10
take-ons isn't the best dribbler in Europe. Success rates and xG per shot are
pulled toward the role's rate by a prior worth *k* attempts, and *k* comes
from split-half reliability (rate each player on odd and even matches,
correlate): 75 for take-ons, 50 for aerials, 25 shots for xG per shot, 150
deliveries for set pieces (on four seasons; one season had said 100). Tackle success didn't survive: across players it
varies no more than chance does in 5 of 8 roles, so it isn't a feature.

**Hybrid players, fairly.** A player in two roles is ranked against each
role's regulars without joining their scale — letting him in shifted
everyone else's percentiles. And his list gives each role places in
proportion to his starts there: against a group he isn't a regular in, his
matches score higher (0.58 vs 0.55 on average), which had given second roles
58% of lists for 45% of starts.

**Fail loudly.** `scout/quality.py` stops the pipeline when features are
empty or constant, xG covers under 95% of minutes, or a
position code has no role. The web app keeps serving its last good index
when new data fails those checks, and says why.

## What the checks caught

This project has twice produced confident, plausible, wrong results. Most of
what's above exists because of these:

- **FBref went hollow.** The first version ran on FBref's player tables. On
  20 January 2026 Opta ended FBref's data agreement and every advanced stat
  disappeared — but the pages kept loading, every row present, every cell
  empty. The pipeline filled the gaps with defaults and Jude Bellingham's
  closest match became a winger. Hence the quality gate, and the move to raw
  events.
- **Through balls were zero for every player** — the parser looked for
  Opta's `ThroughBall`; the data says `Throughball`. The gate now fails on
  any feature that holds one value for everyone.
- **Set pieces counted four times.** 29% of crosses and 14% of key passes
  were corners and free kicks, so set-piece takers matched each other.
  Creation is now open play only.
- **Key passes counted twice.** Opta's key-pass and shot-assist counts were
  identical for 99.4% of players, so both were in the model.
- **34 wingers were missing.** WhoScored codes a front three's wide forwards
  `FWL`/`FWR`, which weren't mapped to a role, so those players silently
  left the index — Kvaratskhelia and Doué among them. Unknown codes now stop
  the pipeline.
- **A wrong roster on Understat.** One PSG–Rennes match carries another
  league's players. Name matching paired a few by first name; the join now
  drops any team-game where most names don't match.
- **Everyone mapped to Everton.** Matching teams by the dates they played
  worked across a season, but five rounds in it mapped 14 Premier League
  teams to Everton. Teams are now matched by the players they share.
- **Different results on macOS and Linux.** Two tied roles came out in a
  different order on CI, because the sort wasn't stable.
- **Own goals counted as shots.** WhoScored flags an own goal as a shot
  and a goal by the defender who put it in, so 133 to 148 a season went
  down as his shots. Found by building a second parser of the same events
  (the action table behind VAEP) and checking every count against the
  first: 0 of 175,000 player-matches disagree now.
- **Browser and Python, 6e-8 apart.** The in-browser engine disagreed with
  Python on 27 lists: role weights rounded to 6 decimals broke an exact slot
  tie, and 6-decimal vectors swapped two players 0.00000006 apart. Weights
  now go out at full precision and vectors at 9 decimals; all 9,260 answers
  match.

Every one of these has a test that fails if it comes back, checked by
reintroducing the bug. 226 Python tests, the browser engine's tests and the
front-end build run in CI on every pull request.

## Does style travel?

A similarity engine could just be measuring the team around a player. To
check, the index is built on one season and on the next, separately, and
every player in both is asked: does his new profile pick out his old one
among everyone in his role (about 370 players)? Over two changes of season
(2023/24 → 2024/25 → 2025/26):

| | players | old self comes first | median rank of old self |
|---|---|---|---|
| stayed at their club | 1,286 | 22% | 7th |
| changed club | 352 | 11% | 19th |
| by chance | | 0.3% | ~185th |

Changing club halves how often a player finds himself, but he still does so
37 times more often than chance: the engine mostly measures the player, and
partly his team. Mbappé's 2024/25 at Real Madrid picks out his 2023/24 at
PSG first among 246 strikers. Passing volume follows the team most — pass
accuracy's rank correlation across seasons falls from 0.73 for players who
stayed to 0.43 for players who moved — while take-ons, crosses and passes
into the box go with the player. Measuring passing relative to teammates
was tried and didn't earn its place: it helped movers a little and cost
stayers a little. The landing page shows the result, and
`scripts/style_travel.py` prints the full report.

The whole story — which traits follow the team and which the player, why
defenders' profiles travel worst and wingers' best, two attempts to take the
team out (one beat the benchmark and failed the eye test), and how a scout
should read a profile — is in the write-up:
**[Player or team?](docs/player-or-team.md)**

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# data (see "Data and terms" below)
python scripts/ingest_events.py --season 2627      # WhoScored events, resumable
python scripts/build_xg.py --season 2627           # then xG/xA for its shots

# command line
python scripts/scout.py "Michael Olise"
python scripts/scout.py "Declan Rice" --set-pieces         # ...who also deliver
python scripts/scout.py "Harry Kane" --level               # ...at his output level
python scripts/scout.py "Harry Kane" --focus shooting      # ...whose goal threat is like his
python scripts/scout.py "Rodri" --explain "Casemiro"       # trait by trait

# the site: export the index as static data, then run it (no server needed)
python scripts/export_site.py                      # -> web/public/data
npm install --prefix web && npm run dev --prefix web   # site on :5173

# the pipeline (Dagster): new matches -> xG -> export, each step checked
python scripts/refresh.py                          # the current season; --deploy to publish
scripts/pipeline_ui.sh                             # UI on :3000: asset graph, runs, checks
python scripts/football_panel.py                   # the lists against a person's football judgement

# deploy to Vercel: build locally, where the data is, and upload the build
cd web && vercel build --prod && vercel deploy --prebuilt --prod

# optional JSON API
uvicorn api.main:app --reload                      # API on :8000

pytest -q && npm test --prefix web
```

## Project structure

```
scripts/ingest_events.py     WhoScored events -> per-match player rows
scripts/build_xg.py          every shot -> our own xG/xA per player-match
scripts/scout.py             command-line search
scout/source_whoscored.py    event JSON -> per-player counts
scout/shots.py               every shot, and the pass that set it up
scout/xg.py                  the xG model, and xA for the passer
scout/source_understat.py,   Understat's xG, the source until October 2026,
scout/understat_join.py        kept to check ours against (scripts/xg_report.py)
scout/features_events.py     window, per-90s, ratios, shrinkage, roles
scout/quality.py             the quality gate
scout/pipeline_events.py     percentiles, centring, weighting, index
scout/similarity.py          nearest neighbours per role
scout/set_pieces.py          set-piece duty and quality
scout/search.py              filters, profiles, comparisons (CLI and API)
scout/touchmap.py            touch counts on a pitch grid, for the heatmaps
scout/site_export.py         the static bundle the site searches
scout/travel.py              does style travel? movers against stayers, season to season
scout/seasons.py             each completed season's profile, for the player pages
scout/actions.py             every on-ball action in order, SPADL-style, checked against the counts
scout/xt.py, scout/vaep.py   expected threat and VAEP, from the papers
scout/values.py              on-ball value per player per match, for the site
scout/reports.py             scouting reports: facts -> LLM -> checked in code and by a judge
scripts/export_site.py       index -> web/public/data
pipeline/                    Dagster assets + DuckDB quality checks; scripts/refresh.py runs it
api/main.py                  FastAPI, with live reload (optional)
web/src/engine/              the search, ported to TypeScript
web/src/game/                Blind Scout's rules, its hidden players and a viewer's saved games
web/                         React + TypeScript site (Vite, Motion, GSAP, d3)
tests/                       pytest, on synthetic data
```

## Data and terms

The site is public as an independent, non-commercial portfolio project. It
shows derived numbers only: within-role percentiles, per-90 rates,
similarity scores, positions on the style map and touch counts per pitch
zone. Never the events themselves, and there is no bulk download or API.
This repository contains no data.

- **WhoScored** (event data from Opta, fetched with
  [`soccerdata`](https://github.com/probberechts/soccerdata)). Its
  [terms](https://www.whoscored.com/termsofuse) prohibit republishing its
  statistics without a licence. The site shows only figures derived from the
  events, credits the source, and the data comes down if WhoScored asks.
  Check the terms before running the ingest yourself.
- **Understat** supplied xG and xA until October 2026; the site's are now
  computed here from the WhoScored events. Understat is still used to check
  our model against, and has no published terms; its support has said the
  data is free for non-commercial use.

The screenshots show derived statistics for illustration. This project is
not affiliated with either site.

## Next

- On-ball value in the scouting reports' facts.
- More leagues: with its own xG, nothing in the pipeline is tied to five.
- Comparable-transfer valuation: price a player off what his nearest
  neighbours sold for.
- What events can't see: movement off the ball, which would take tracking
  data.
