"""The pipeline (pipeline/): its SQL checks, its seasons, how its jobs are
wired, and -- with the scripts stubbed out -- that a failed blocking check
stops everything after it."""
import json
from datetime import date

import dagster as dg
import pandas as pd
import pytest

from builders import match_row, matches
from pipeline import assets, checks, defs
from scout import config
from scout.config import LEAGUES


# --- the checks, on synthetic season files ------------------------------------------

def _season(tmp_path, rows):
    path = tmp_path / "player_matches.parquet"
    matches(rows).assign(league="ENG-Premier League").to_parquet(path)
    return path


def test_checks_count_matches_rows_and_the_latest_kickoff(tmp_path):
    rows = [match_row(p, g) for p in (1, 2) for g in (1, 2, 3)]
    path = _season(tmp_path, rows)
    assert checks.matches_per_league(path) == {"ENG-Premier League": 3}
    assert checks.player_match_rows(path) == 6
    assert checks.latest_kickoff(path) == date(2026, 1, 3)
    assert checks.duplicate_player_matches(path) == 0


def test_a_player_twice_in_one_match_is_a_duplicate(tmp_path):
    path = _season(tmp_path, [match_row(1, 1), match_row(1, 1), match_row(2, 1)])
    assert checks.duplicate_player_matches(path) == 1


def test_matches_without_values_are_counted(tmp_path):
    path = _season(tmp_path, [match_row(1, 10), match_row(1, 11), match_row(2, 12)])
    vals = tmp_path / "values.parquet"
    pd.DataFrame({"game_id": [10, 10], "player_id": [1, 2], "vaep": [0.1, 0.2]}).to_parquet(vals)
    assert checks.matches_without_values(path, vals) == 2


def test_hollow_and_cut_short_matches_are_found(tmp_path):
    team = range(1, 12)
    whole = [match_row(p, g, touches=60) for p in team for g in (1, 2, 3)]
    hollow = [match_row(p, 4, touches=1) for p in team]                # Kiel-Bochum: 90 minutes, no events
    cut = [match_row(p, 5, touches=45, minutes=68) for p in team]      # Sassuolo-Lazio, cached at 68'
    path = _season(tmp_path, whole + hollow + cut)
    found = {g: (t, m) for g, _, _, t, m in checks.partial_matches(path, known={})}
    assert found == {4: (11, 90), 5: (495, 68)}       # 495 touches is 75% of the median: short, not hollow
    assert [g for g, *_ in checks.partial_matches(path, known={5: "abandoned"})] == [4]


def test_matches_without_xg_are_counted(tmp_path):
    path = _season(tmp_path, [match_row(1, 10, shots=1), match_row(1, 11, shots=2), match_row(2, 12, shots=1),
                              match_row(1, 13)])                 # no shot: nothing to value
    xg = tmp_path / "xg.parquet"
    pd.DataFrame({"game_id": [10, 12], "player_id": [1, 2], "np_xg": [0.3, 0.1]}).to_parquet(xg)
    assert checks.matches_without_xg(path, xg) == 1


def _shots(tmp_path, rows):
    """(game, player, goal, situation) -> a shots table on disk."""
    path = tmp_path / "shots.parquet"
    pd.DataFrame(rows, columns=["game_id", "player_id", "goal", "situation"]).to_parquet(path)
    return path


def test_shots_are_counted_against_the_style_pipeline(tmp_path):
    path = _season(tmp_path, [match_row(1, 10, shots=2), match_row(2, 10, shots=1), match_row(3, 10)])
    shots = _shots(tmp_path, [(10, 1, False, "open_play"), (10, 1, True, "open_play"),
                              (10, 99, False, "open_play")])      # 99 isn't in the line-up
    # player 2's shot is missing from the table: one disagreement; 99's shot is set apart
    assert checks.shots_against_style(path, shots) == (1, 1)


def test_xg_is_set_against_non_penalty_goals(tmp_path):
    shots = _shots(tmp_path, [(10, 1, True, "open_play"), (10, 1, True, "penalty"), (10, 2, False, "corner")])
    xg = tmp_path / "xg.parquet"
    pd.DataFrame({"game_id": [10, 10], "player_id": [1, 2], "np_xg": [0.6, 0.2]}).to_parquet(xg)
    npxg, goals = checks.xg_against_goals(shots, xg)
    assert npxg == pytest.approx(0.8) and goals == 1


def test_xg_is_set_against_goals_in_each_league(tmp_path):
    rows = [(10, 1, True, "open_play"), (10, 1, True, "penalty"), (20, 2, False, "corner"), (20, 2, True, "corner")]
    path = _shots(tmp_path, rows)
    pd.read_parquet(path).assign(league=["A", "A", "B", "B"]).to_parquet(path)
    xg = tmp_path / "xg.parquet"
    pd.DataFrame({"game_id": [10, 20], "player_id": [1, 2], "np_xg": [0.6, 1.5]}).to_parquet(xg)
    assert checks.xg_against_goals_by_league(path, xg) == {"A": (pytest.approx(0.6), 1), "B": (pytest.approx(1.5), 1)}


def test_a_league_running_hot_warns_behind_a_calm_total(stubbed):
    monkeypatch, _ = stubbed
    monkeypatch.setattr(checks, "xg_against_goals_by_league",
                        lambda s, x: {"A": (500.0, 600), "B": (500.0, 410)})   # the total is level
    result, built = _refresh()
    assert result.success and "site_data" in built
    cal = {e.check_name: e.passed for e in result.get_asset_check_evaluations()}
    assert cal["calibrated"] and not cal["calibrated_in_each_league"]


# --- seasons -----------------------------------------------------------------------

@pytest.mark.parametrize("today, season", [
    (date(2026, 10, 1), "2627"), (date(2027, 7, 31), "2627"), (date(2027, 8, 1), "2728")])
def test_a_season_starts_in_august(today, season):
    assert assets.current_season(today) == season


def test_a_league_that_joined_later_is_not_expected_in_older_seasons(monkeypatch):
    monkeypatch.setitem(config.LEAGUES, "TST-Later", {"first_season": "2526"})
    assert "TST-Later" not in config.leagues_in("2425")
    assert "TST-Later" in config.leagues_in("2526") and "TST-Later" in config.leagues_in("2627")
    assert "ENG-Premier League" in config.leagues_in("2324")


def test_partitions_run_from_the_first_season_to_now():
    assert assets.seasons_through("2627") == ["2324", "2425", "2526", "2627"]
    assert assets.SEASONS.get_partition_keys()[-1] == assets.current_season()


# --- wiring ------------------------------------------------------------------------

def _selected(job_name):
    job = defs.resolve_job_def(job_name)
    return {k.to_user_string() for k in job.asset_layer.selected_asset_keys}


def test_refresh_stops_short_of_deploying():
    assert _selected("refresh") == {"whoscored_events", "own_xg", "action_values", "site_data"}
    assert _selected("deploy") == {"live_site"}


def test_data_checks_block_and_the_warnings_do_not():
    specs = {spec.name: spec.blocking for a in (assets.whoscored_events, assets.own_xg,
                                                 assets.action_values, assets.site_data, assets.live_site)
             for spec in a.check_specs}
    assert specs == {"one_row_per_player_match": True, "every_league_has_matches": True,
                     "every_match_is_whole": True, "fresh": False,
                     "xg_covers_every_match": True, "shots_agree_with_style_counts": True,
                     "calibrated": False, "calibrated_in_each_league": False,
                     "values_cover_every_match": True,
                     "browser_engine_matches_python": True, "matches_football_panel": False,
                     "serves_this_export": False}


# --- gating: the real job, scripts stubbed ----------------------------------------

@pytest.fixture
def stubbed(tmp_path, monkeypatch):
    """The refresh job with every script replaced: each 'run' just logs, the
    export's files are fakes, and the checks read whatever the test sets."""
    log = tmp_path / "step.log"
    log.write_text("ok\n")
    web = tmp_path / "web"
    (web / "public" / "data").mkdir(parents=True)
    (web / ".parity").mkdir()
    (web / "public" / "data" / "meta.json").write_text(json.dumps(
        {"players": 10, "matches": 5, "latest_match": "2026-09-20", "generated_at": "now"}))
    (web / ".parity" / "expected.json").write_text("[]")
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "football_panel.json").write_text(json.dumps(
        {"met": 21, "total": 30, "warn_below": 19, "misses": []}))
    monkeypatch.setattr(assets, "LOGS", logs)
    ran = []
    monkeypatch.setattr(assets, "run", lambda context, cmd, name, cwd=None, explain=None: ran.append(name) or log)
    monkeypatch.setattr(assets, "call", lambda cmd, name, cwd=None: (0, log))
    monkeypatch.setattr(assets, "WEB", web)
    monkeypatch.setattr(checks, "matches_per_league", lambda p: {lg: 10 for lg in LEAGUES})
    monkeypatch.setattr(checks, "player_match_rows", lambda p: 300)
    monkeypatch.setattr(checks, "latest_kickoff", lambda p: date.today())
    monkeypatch.setattr(checks, "duplicate_player_matches", lambda p: 0)
    monkeypatch.setattr(checks, "partial_matches", lambda p: [])
    monkeypatch.setattr(checks, "matches_without_xg", lambda m, x: 0)
    monkeypatch.setattr(checks, "shots_against_style", lambda m, s: (0, 0))
    monkeypatch.setattr(checks, "xg_against_goals", lambda s, x: (1000.0, 1010))
    monkeypatch.setattr(checks, "xg_against_goals_by_league", lambda s, x: {"ENG-Premier League": (500.0, 505)})
    monkeypatch.setattr(checks, "matches_without_values", lambda m, v: 0)
    return monkeypatch, ran


def _refresh():
    result = defs.resolve_job_def("refresh").execute_in_process(
        partition_key=assets.current_season(), instance=dg.DagsterInstance.ephemeral(),
        raise_on_error=False)
    built = {e.asset_key.to_user_string() for e in result.get_asset_materialization_events()}
    return result, built


def test_a_clean_refresh_builds_every_asset(stubbed):
    _, ran = stubbed
    result, built = _refresh()
    assert result.success
    season = assets.current_season()
    assert built == {"whoscored_events", "own_xg", "action_values", "site_data"}
    assert ran[0] == f"whoscored_{season}" and ran[-1] == "site_data"
    assert set(ran[1:-1]) == {f"xg_{season}", f"actions_{season}", f"values_{season}"}
    assert ran.index(f"actions_{season}") < ran.index(f"values_{season}")


def test_duplicated_rows_stop_the_refresh_before_xg(stubbed):
    monkeypatch, ran = stubbed
    monkeypatch.setattr(checks, "duplicate_player_matches", lambda p: 3)
    result, built = _refresh()
    assert not result.success
    assert built == {"whoscored_events"}                 # written, but nothing built on it
    assert len(ran) == 1


def test_a_partial_feed_stops_the_refresh_before_xg(stubbed):
    monkeypatch, ran = stubbed
    monkeypatch.setattr(checks, "partial_matches",
                        lambda p: [(1981056, "ITA-Serie A", "2026-10-27T17:30:00", 955, 70.0)])
    result, built = _refresh()
    assert not result.success
    assert built == {"whoscored_events"}
    assert len(ran) == 1


def test_xg_behind_the_matches_stops_the_export(stubbed):
    monkeypatch, ran = stubbed
    monkeypatch.setattr(checks, "matches_without_xg", lambda m, x: 3)
    result, built = _refresh()
    assert not result.success
    assert "site_data" not in built and "site_data" not in ran


def test_shots_that_disagree_with_the_style_counts_stop_the_export(stubbed):
    monkeypatch, ran = stubbed
    monkeypatch.setattr(checks, "shots_against_style", lambda m, s: (4, 0))
    result, built = _refresh()
    assert not result.success
    assert "site_data" not in built and "site_data" not in ran


def test_a_season_running_hot_warns_but_does_not_stop(stubbed):
    monkeypatch, _ = stubbed
    monkeypatch.setattr(checks, "xg_against_goals", lambda s, x: (1000.0, 1200))    # 6.3 square roots
    result, built = _refresh()
    assert result.success and "site_data" in built
    cal = [e for e in result.get_asset_check_evaluations() if e.check_name == "calibrated"]
    assert cal and not cal[0].passed


def test_values_behind_the_matches_stop_the_export(stubbed):
    monkeypatch, ran = stubbed
    monkeypatch.setattr(checks, "matches_without_values", lambda m, v: 2)
    result, built = _refresh()
    assert not result.success
    assert "site_data" not in built and "site_data" not in ran


def test_a_stale_season_warns_but_does_not_stop(stubbed):
    monkeypatch, _ = stubbed
    monkeypatch.setattr(checks, "latest_kickoff", lambda p: date(2000, 1, 1))
    result, built = _refresh()
    assert result.success and "site_data" in built
    fresh = [e for e in result.get_asset_check_evaluations() if e.check_name == "fresh"]
    assert fresh and not fresh[0].passed


def test_a_football_panel_miss_warns_but_does_not_stop(stubbed, tmp_path):
    (tmp_path / "logs" / "football_panel.json").write_text(json.dumps(
        {"met": 12, "total": 30, "warn_below": 19, "misses": ["Davies: Nuno Mendes #31 (≤10)"]}))
    result, built = _refresh()
    assert result.success and "site_data" in built
    panel = [e for e in result.get_asset_check_evaluations() if e.check_name == "matches_football_panel"]
    assert panel and not panel[0].passed
