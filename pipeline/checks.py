"""Data-quality checks on the pipeline's own outputs, written in SQL and run
by DuckDB straight over the parquet files.

DuckDB is a database that lives inside this process -- no server -- and
reads parquet files directly, so a check doesn't load a season into pandas
first, and each one reads as the question it asks. Plain functions with no
Dagster in them: pipeline/assets.py turns their answers into asset checks,
and tests/test_pipeline.py runs them on synthetic files.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb

from scout.source_whoscored import ABANDONED

# A match's feed is partial when its touches fall under HOLLOW_SHARE of the
# season's median, or nobody is on the pitch for FULL_LENGTH minutes. Over four
# seasons no whole match fell under 0.67 of the median or ended before 88
# minutes; the partial feeds sat at 0.01-0.27 of it, or 21-70 minutes.
HOLLOW_SHARE = 0.5
FULL_LENGTH = 85

def _rows(sql: str, *params) -> list[tuple]:
    return duckdb.connect().execute(sql, list(params)).fetchall()


def matches_per_league(path: Path) -> dict[str, int]:
    """Distinct matches in a season's player-match file, per league."""
    return dict(_rows(
        "select league, count(distinct game_id) from read_parquet(?) group by league", str(path)))


def player_match_rows(path: Path) -> int:
    return _rows("select count(*) from read_parquet(?)", str(path))[0][0]


def duplicate_player_matches(path: Path) -> int:
    """(match, player) pairs that appear more than once: one row each, always."""
    return _rows("""
        select count(*) from (
            select game_id, player_id from read_parquet(?)
            group by game_id, player_id having count(*) > 1)""", str(path))[0][0]


def latest_kickoff(path: Path) -> date | None:
    """The most recent kickoff in a season's file (dates are ISO strings)."""
    latest = _rows("select max(date) from read_parquet(?)", str(path))[0][0]
    return date.fromisoformat(latest[:10]) if latest else None


def understat_coverage(matches: Path, join: Path) -> dict[str, float]:
    """Share of WhoScored minutes the Understat join matched, overall ("all")
    and per league -- the same measure as the pipeline's 95% gate."""
    rows = _rows("""
        select coalesce(m.league, 'all') as league,
               sum(case when j.player_id is not null then m.minutes else 0 end) / sum(m.minutes)
        from read_parquet(?) m
        left join (select distinct game_id, player_id from read_parquet(?)) j
               using (game_id, player_id)
        group by rollup (m.league)""", str(matches), str(join))
    return {league: float(share) for league, share in rows}


def matches_without_values(matches: Path, values: Path) -> int:
    """Matches in a season's player-match file with no action values: the
    values fell behind the matches."""
    return _rows("""
        select count(*) from (
            select distinct game_id from read_parquet(?)
            except select distinct game_id from read_parquet(?))""", str(matches), str(values))[0][0]


def partial_matches(path: Path, known: dict[int, str] = ABANDONED) -> list[tuple]:
    """Matches whose feed holds only part of the match, as (game_id, league,
    kickoff, touches, longest minutes on the pitch). Hollow: Holstein
    Kiel-Bochum's feed stopped a minute in, 13 touches against a median of
    ~1,260, with everyone given 90 minutes. Cut short: Sassuolo-Lazio was
    cached at 68' and never fetched again. Matches abandoned for good
    (`known`) are short by nature and left out."""
    rows = _rows("""
        with m as (select game_id, any_value(league) as league, min(date) as kickoff,
                          sum(touches) as touches, max(minutes) as longest
                   from read_parquet(?) group by game_id)
        select game_id, league, kickoff, touches, longest from m
        where touches < ? * (select median(touches) from m) or longest < ?
        order by kickoff, game_id""", str(path), HOLLOW_SHARE, FULL_LENGTH)
    return [r for r in rows if r[0] not in known]
