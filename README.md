# player-scout

**Give it a player, it finds the players who play like him** — across the
Premier League, La Liga, Serie A, Bundesliga and Ligue 1, on current-season
data.

It's the question a recruitment department asks when a starter leaves: who
else does the same job? Not who has similar goals and assists, but who
touches the ball in the same places, passes the same way, carries it the
same way and defends in the same zones.

```
$ python scripts/scout.py "Alphonso Davies"

        player        team       league  role  similarity
        Wesley        Roma      Serie A   FB       0.706
 Achraf Hakimi         PSG      Ligue 1   FB       0.659
    Andy Diouf       Inter      Serie A   FB       0.584
 Carlos Romero  Villarreal      La Liga   FB       0.564
       Emerson   Marseille      Ligue 1   FB       0.559
```

More from the same run, early 2026/27:

| Query | Top matches |
|---|---|
| Virgil van Dijk | Pau Cubarsí, Dean Huijsen, Renato Veiga |
| Michael Olise | Francisco Conceição, Vinícius Júnior, Bukayo Saka |
| Declan Rice | Aleix García, Joshua Kimmich, Granit Xhaka |
| Erling Haaland | Estéban Lepaul, Alexander Isak, Igor Matanovic |

Nothing in the pipeline knows Davies and Hakimi are both attacking
full-backs. It works that out from the coordinates of every pass, carry,
tackle and touch they made.

## How it works

```
WhoScored match events  ->  per-player per-match counts  ->  rolling window
      ->  per-90 rates + style ratios  ->  quality gate
      ->  percentile within role  ->  centre  ->  cosine nearest neighbours
```

1. **Ingest.** Pull Opta event streams from WhoScored, one match at a time.
   Every event carries a type (pass, tackle, take-on, aerial…), an outcome,
   start and end coordinates, and qualifiers (cross, through ball, long
   ball, key pass).
2. **Aggregate.** Turn each match into per-player counts computed from the
   raw events: progressive passes from the ball's forward gain, passes into
   the final third and box from end coordinates, touches and defensive
   actions bucketed by pitch third, average touch position.
3. **Window.** Take each player's last 15 matches. Sum the counts and
   minutes, then divide once — so a 12-minute cameo and a full 90 combine
   correctly instead of counting equally.
4. **Describe style.** 37 features in nine trait buckets. Most are ratios
   rather than volumes — share of touches in the final third, share of
   passes played long, take-on success — because two players can both make
   60 passes a game and play nothing alike.
5. **Compare within role.** Players are percentile-ranked against their
   own role (CB, FB, DM, CM, WM, AM, W, ST), not against everyone.
6. **Search.** Centre the percentiles at zero, weight each trait bucket
   equally, and run cosine nearest neighbours per role.

## Design decisions worth explaining

**Computed features, not borrowed ones.** A progressive pass here is defined
by the coordinates of the pass, not by a provider's table. When a provider
changes a definition, or disappears, nothing downstream moves.

**Centring before cosine.** Percentiles live in [0, 1], so every raw vector
points into the same corner of the space and cosine similarity reads ~0.96
for everyone. Subtracting 0.5 re-centres on the average player, and
similarity becomes "do these two deviate from average in the same
directions". Scores went from a 0.956–0.968 band to 0.30–0.72.

**Equal-weight trait buckets.** Passing naturally produces more columns than
aerial duels. Without weighting, it would dominate by column count alone.

**A quality gate that fails loudly.** `scout/quality.py` checks that every
feature is actually populated and stops the pipeline if it isn't. That
exists because of what happened next.

## Why event data: the FBref story

The first version ran on FBref's aggregated player tables. On
**20 January 2026**, Opta terminated FBref's data agreement and every
advanced stat — xG, progressive passes, shot-creating actions, passing,
possession, defending — was removed site-wide.

The pages kept loading. Every row was still there. Every stat cell was
empty. The scraper returned 574 players per league with no numbers, the
pipeline filled the gaps with neutral defaults, and it produced confident,
plausible nonsense: Jude Bellingham's closest match was a winger, computed
from ten surviving features with the whole passing, carrying and defending
signal missing.

Nothing complained, because nothing was checking. Two fixes came out of it:
a quality gate that refuses to model on hollow data, and a move to raw event
data, which is a better foundation than the tables ever were.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# fetch the current season (headless, resumable, skips unplayed fixtures)
python scripts/ingest_events.py --season 2627

# backfill a full season — ~1,900 matches, a few hours; run it in the background
caffeinate -s nohup python scripts/ingest_events.py --season 2526 > logs/backfill.log 2>&1 &

# search
python scripts/scout.py "Michael Olise"
python scripts/scout.py "Declan Rice" --n 15 --max-age 23
python scripts/scout.py "Rodri" --explain "Martín Zubimendi"
python scripts/scout.py "Pedri" --min-minutes 450
```

`--min-minutes` defaults to 270 (about three full matches), which suits an
early season. Raise it toward 900 once a season has matured.

Ingest runs headless by default. If a run ever stalls, re-run with
`--no-headless` — the scraper can't solve a captcha without a visible browser.

## Project structure

```
scripts/ingest_events.py    fetch WhoScored events -> per-match player rows
scripts/scout.py            command-line search
scout/source_whoscored.py   event JSON -> per-player counts
scout/features_events.py    rolling window, per-90 rates, style ratios, roles
scout/quality.py            data-quality gate
scout/pipeline_events.py    percentiles, centring, weighting, index
scout/similarity.py         nearest-neighbour search and trait-level explain
scout/source_understat.py   xG / xA per player-season (not yet wired in)
```

The FBref-era modules (`scout/ingest.py`, `scout/fbref_extra.py`,
`scout/features.py`, `scout/blend.py`, `scout/pipeline.py`,
`scripts/ingest.py`) are kept for history. They no longer produce usable
data.

## Roadmap

- [ ] Backfill 2025/26 so the rolling window spans the season boundary
- [ ] Treat "never attempted" separately from "attempted and failed" in success ratios
- [ ] Join Understat xG / xA per player
- [ ] Ingest hardening: concurrency, retries with backoff, monitoring
- [ ] FastAPI service over the index, React front end
- [ ] Finer role taxonomy via clustering (ball-playing CB, inverted full-back…)
- [ ] Comparable-transfer valuation: price a player off what his nearest
      neighbours actually sold for
- [ ] More leagues — the pipeline is league-agnostic

## Data

Event data comes from WhoScored via the
[`soccerdata`](https://github.com/probberechts/soccerdata) library. It is an
unofficial source, used here for a personal, non-commercial project. Raw and
processed data are gitignored and not redistributed; run the ingest to
fetch your own copy.
