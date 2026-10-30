"""The ingest's exit code: a scheduler only sees that, so a league that failed
in a parallel run must fail the whole run -- after the others are combined."""
import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("soccerdata")       # the script imports the scrapers; CI doesn't install them
pytest.importorskip("seleniumbase")

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "ingest_events.py"


def _load():
    spec = importlib.util.spec_from_file_location("ingest_events_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FinishedProc:
    """A league's child process that has already exited with `code`."""
    def __init__(self, code: int):
        self.pid, self.returncode = 4242, code

    def poll(self):
        return self.returncode


def test_a_failed_league_fails_a_parallel_run(tmp_path, monkeypatch):
    mod = _load()
    combined = []
    codes = iter([0, 1, 0, 0, 0])                         # the second league fails
    monkeypatch.setattr(mod, "LOGS", tmp_path)
    monkeypatch.setattr(mod.subprocess, "Popen", lambda *a, **k: _FinishedProc(next(codes)))
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    monkeypatch.setattr(mod, "_cached", lambda league, season: 0)
    monkeypatch.setattr(mod, "combine_season", combined.append)
    monkeypatch.setattr(sys, "argv", ["ingest_events.py", "--season", "2627", "--parallel", "3"])
    with pytest.raises(SystemExit) as exit_:
        mod.main()
    assert exit_.value.code == 1
    assert combined == ["2627"]                           # the leagues that worked still land


def test_a_captcha_in_every_failed_league_exits_with_its_own_code(tmp_path, monkeypatch):
    mod = _load()
    codes = iter([0, mod.CAPTCHA_EXIT, 0, mod.CAPTCHA_EXIT, 0])
    monkeypatch.setattr(mod, "LOGS", tmp_path)
    monkeypatch.setattr(mod.subprocess, "Popen", lambda *a, **k: _FinishedProc(next(codes)))
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    monkeypatch.setattr(mod, "_cached", lambda league, season: 0)
    monkeypatch.setattr(mod, "combine_season", lambda season: None)
    monkeypatch.setattr(sys, "argv", ["ingest_events.py", "--season", "2627", "--parallel", "3"])
    with pytest.raises(SystemExit) as stop:
        mod.main()
    assert stop.value.code == mod.CAPTCHA_EXIT
