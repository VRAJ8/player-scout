"""The ingest keeps no match that wasn't over when it was fetched. soccerdata
serves a cached page forever, so a snapshot taken mid-match stayed in the data
for good: Sassuolo-Lazio, cached at 68' on 27 Oct 2026 by a retried refresh."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from builders import write_ws_match, ws_event, ws_player

pytest.importorskip("soccerdata")       # the script imports the scrapers; CI doesn't install them
pytest.importorskip("seleniumbase")

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "ingest_events.py"


def _load():
    spec = importlib.util.spec_from_file_location("ingest_events_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_two_leagues_from_one_country_get_their_own_log():
    slug = _load()._slug
    assert slug("ENG-Premier League") == "eng-premier-league"
    assert slug("ENG-Championship") != slug("ENG-Premier League")


class FakeWhoScored:
    """soccerdata's WhoScored as the ingest uses it: a schedule, and match pages
    cached on first fetch and served from the cache after. `pages` is what
    WhoScored would answer now: game id -> (statusCode, elapsed)."""

    def __init__(self, data_dir: Path, pages: dict[int, tuple[int, str]]):
        self.data_dir, self.pages, self.fetched = data_dir, pages, []
        self.events_dir = data_dir / "events" / "TST-League_2627"
        self.events_dir.mkdir(parents=True)

    def read_schedule(self):
        return pd.DataFrame({"game_id": list(self.pages), "start_time": "2026-10-27T17:30:00"})

    def read_events(self, match_id, force_cache, on_error):
        for gid in match_id:
            if (self.events_dir / f"{gid}.json").exists():
                continue
            status, elapsed = self.pages[gid]
            self.fetched.append(gid)
            write_ws_match(self.events_dir, [ws_event(1, 1, "Pass")], [ws_player(1, "One", "MC")],
                           status=status, elapsed=elapsed, name=f"{gid}.json")


def test_a_match_fetched_while_it_was_played_is_fetched_again_once_it_is_over(tmp_path):
    mod = _load()
    ws = FakeWhoScored(tmp_path / "whoscored", {1: (6, "FT"), 2: (3, "68'")})
    agg = tmp_path / "aggregates"
    agg.mkdir()

    mod._scrape_and_aggregate(ws, "TST-League", "2627", agg, None, 25)
    assert sorted(p.stem for p in agg.glob("*.parquet")) == ["1"]
    assert not (ws.events_dir / "2.json").exists()          # the snapshot didn't stay cached

    ws.pages[2] = (6, "FT")                                   # the final whistle
    mod._scrape_and_aggregate(ws, "TST-League", "2627", agg, None, 25)
    assert sorted(p.stem for p in agg.glob("*.parquet")) == ["1", "2"]
    assert ws.fetched == [1, 2, 2]
