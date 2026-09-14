# player-scout

Give it a player, it finds the ones who play like him.

A scouting engine that builds a style vector for every player in Europe's
top leagues from FBref data and searches for nearest neighbours -- the
same question a recruitment department asks when a starter leaves and
they need someone who does the same job for less money.

## How it works

1. **Ingest** -- pull eight FBref stat tables per league per season, cached
   to parquet. Three come from `soccerdata`; the other five it no longer
   serves, so `scout/fbref_extra.py` fetches them directly.
2. **Normalise** -- derive style ratios (touch share by third, progressive
   distance per pass, take-ons per touch), per-90 the counting stats,
   possession-adjust defensive volume, percentile-rank within position
   group, then centre at zero.
3. **Blend** -- combine the last three seasons into one current view:
   recency-weighted, minutes-weighted, and shrunk toward the positional
   average in proportion to sample size.
4. **Search** -- cosine nearest neighbours over the resulting vectors, one
   index per position group.
5. **Explain** -- surface which traits drive the match and which break it.

## Staying current

The hard part of a live scouting tool is not fetching today's data, it is
that today's data is thin. Four matchdays into a season a per-90 is noise:
one good afternoon moves a player thirty percentile points.

So the model never looks at one season in isolation. `scout/blend.py`
averages across a three-season window, weighting recent seasons higher and
weighting each season by minutes actually played, then shrinks the result
toward the position-group average in proportion to total sample. In August
a player is described mostly by his history; by December his current form
dominates. There is no switchover date to remember -- the weighting does it.

`scripts/daily_refresh.sh` re-scrapes the current season and rebuilds the
index. Finished seasons are never re-fetched, so the daily run is short.

```bash
# install the scheduled job (07:30 daily)
cp scripts/com.player-scout.daily.plist ~/Library/LaunchAgents/
launchctl load ~/Library/LaunchAgents/com.player-scout.daily.plist

# run it by hand to check
./scripts/daily_refresh.sh && tail -20 logs/refresh-$(date +%F).log
```

## Why each normalisation step exists

Skip the minutes filter and a striker with 120 minutes and two goals reads
as prime Haaland. Skip per-90 and you rank by playing time. Skip the
possession adjustment and every midfielder at a relegation side looks like
a destroyer, because they spend the whole match chasing the ball. Skip
within-position percentiles and every defender looks alike next to the
forwards.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Use

```bash
python scripts/ingest.py                    # every season in the window
python scripts/ingest.py --current          # today's season only
python scripts/scout.py "Michael Olise"
python scripts/scout.py "Rodri" --n 15 --max-age 23     # age today
python scripts/scout.py "Rodri" --playing-now           # minutes this season
python scripts/scout.py "Rodri" --explain "Zubimendi"
```

Ages appear twice: `age_then` is the player's age during the season the
numbers come from (the right lens for judging the performance) and
`age_now` is his age today (what you filter on).

## Scaling beyond the top 5

`scout/config.py` holds the league registry. Uncommenting an entry adds
that competition to the next ingest -- nothing downstream is hardcoded to
a competition. Each league carries a `strength` multiplier for
cross-league comparison, since a progressive pass in the Eredivisie is not
worth what one in the Premier League is.

## Roadmap

- [ ] Finer role taxonomy via clustering (ball-playing CB, inverted FB, ...)
- [ ] Quality dimension -- style matching alone finds Rodri's stylistic
      twin in the Bundesliga relegation zone, which is half of what you want
- [ ] Age-curve aware search -- who is this player's younger version
- [ ] Comparable-transfer valuation: price a player off what his nearest
      neighbours actually sold for
- [ ] FastAPI service + React front end
- [ ] Natural-language queries ("left-footed CB under 23 who progresses like Gvardiol")
