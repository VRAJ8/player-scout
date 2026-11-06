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


def matches_without_xg(matches: Path, xg: Path) -> int:
    """Matches with a shot in a season's player-match file but no xG: new
    matches were ingested and the xG not rebuilt. A match without a shot has
    nothing to value, and the per-90s leave it out."""
    return _rows("""
        select count(*) from (
            select distinct game_id from read_parquet(?) where shots > 0
            except select distinct game_id from read_parquet(?))""", str(matches), str(xg))[0][0]


def shots_against_style(matches: Path, shots: Path) -> tuple[int, int]:
    """(player-matches where the shots table and the style pipeline count a
    different number of shots, shots by players missing from the line-ups):
    the same JSON read by different code. A player with events but no
    line-up entry (one Monza player against Milan, 2024/25) has no row to
    compare with, so his shots are counted apart."""
    return _rows("""
        with mine as (select game_id, player_id, count(*) as n from read_parquet(?) group by all),
             style as (select game_id, player_id, shots from read_parquet(?)
                       where game_id in (select game_id from mine))
        select count(*) filter (where s.player_id is not null and coalesce(m.n, 0) != s.shots),
               coalesce(sum(m.n) filter (where s.player_id is null), 0)
        from mine m full outer join style s using (game_id, player_id)""",
                 str(shots), str(matches))[0]


def xg_against_goals(shots: Path, xg: Path) -> tuple[float, int]:
    """(the season's npxG, its non-penalty goals): a calibrated model's two
    totals agree within chance -- goals scatter around npxG by about its
    square root."""
    npxg = _rows("select sum(np_xg) from read_parquet(?)", str(xg))[0][0] or 0.0
    goals = _rows("select count(*) from read_parquet(?) where goal and situation != 'penalty'",
                  str(shots))[0][0]
    return float(npxg), int(goals)


def xg_against_goals_by_league(shots: Path, xg: Path) -> dict[str, tuple[float, int]]:
    """{league: (npxG, non-penalty goals)}. The season's totals can hide a league
    that runs hot behind one that runs cold: in 2025/26 the Premier League ran
    9% over its goals and the Bundesliga 4% under, in a season within 3%."""
    rows = _rows("""
        with games as (select distinct game_id, league from read_parquet(?)),
             xg as (select league, sum(np_xg) as npxg from read_parquet(?) join games using (game_id)
                    group by league),
             goals as (select league, count(*) filter (where goal and situation != 'penalty') as n
                       from read_parquet(?) group by league)
        select league, npxg, n from xg join goals using (league) order by league""",
                 str(shots), str(xg), str(shots))
    return {league: (float(npxg), int(n)) for league, npxg, n in rows}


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
