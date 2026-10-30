"""The ingest's stall watchdog: acts only when progress stops, and only on
this process's own browser."""
import logging
import shutil
import subprocess
import threading

import pytest

from scout import ingest_guard
from scout.ingest_guard import StallWatchdog, browser_processes, kill_browsers, quit_or_kill


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_watchdog_acts_only_after_a_full_stall():
    clock, kills = Clock(), []
    dog = StallWatchdog(stall=120, on_stall=lambda: kills.append(1) or 2, clock=clock)
    clock.t = 119
    assert not dog.check() and not kills
    clock.t = 120
    assert dog.check() and len(kills) == 1 and dog.restarts == 1
    # a fresh window after acting: not again straight away
    clock.t = 200
    assert not dog.check()


def test_log_records_count_as_progress():
    clock, kills = Clock(), []
    dog = StallWatchdog(stall=120, on_stall=lambda: kills.append(1) or 0, clock=clock)
    for t in range(0, 600, 60):  # a record every minute: never stalled
        clock.t = t
        dog.emit(logging.LogRecord("soccerdata", logging.INFO, __file__, 1, "match", None, None))
        assert not dog.check()
    assert not kills


def test_watchdog_listens_to_the_root_logger_while_active():
    clock = Clock()
    dog = StallWatchdog(stall=120, on_stall=lambda: 0, clock=clock, poll=60)
    with dog:
        clock.t = 100
        logging.getLogger("root").warning("a soccerdata line")  # soccerdata logs to "root"
        assert dog.last == 100
    assert dog not in logging.getLogger().handlers


def test_quit_or_kill_waits_for_a_quick_quit():
    kills = []
    assert quit_or_kill(lambda: None, timeout=1, kill=lambda: kills.append(1) or 0)
    assert not kills


def test_quit_or_kill_kills_a_hung_quit():
    hang, kills = threading.Event(), []
    try:
        assert not quit_or_kill(hang.wait, timeout=0.2, kill=lambda: kills.append(1) or 3)
        assert kills == [1]
    finally:
        hang.set()


def test_kill_browsers_spares_everything_else(tmp_path):
    pytest.importorskip("psutil")
    sleep = shutil.which("sleep")
    fake = tmp_path / "chromedriver"  # named like a browser process
    shutil.copy(sleep, fake)
    fake.chmod(0o755)
    other = subprocess.Popen([sleep, "30"])
    browser = subprocess.Popen([str(fake), "30"])
    try:
        found = {p.pid for p in browser_processes()}
        assert browser.pid in found and other.pid not in found
        assert kill_browsers() >= 1
        assert browser.wait(timeout=5) is not None
        assert other.poll() is None
    finally:
        other.kill()
        browser.kill()


def test_its_own_log_lines_are_not_progress():
    clock = Clock()
    dog = StallWatchdog(stall=120, on_stall=lambda: 0, clock=clock)
    clock.t = 100
    dog.emit(logging.LogRecord("scout.ingest_guard", logging.WARNING, __file__, 1, "killed", None, None))
    assert dog.last == 0


def test_the_driver_is_flagged_dead_before_the_kill(monkeypatch):
    # the kill unblocks the scrape at once; the flag must already be up
    ingest_guard.browser_killed.clear()
    seen = []
    monkeypatch.setattr(ingest_guard, "kill_browsers", lambda: seen.append(ingest_guard.browser_killed.is_set()) or 4)
    assert ingest_guard.kill_and_flag() == 4
    assert seen == [True]
    ingest_guard.browser_killed.clear()


def test_a_captcha_warning_is_noticed_and_other_lines_are_not():
    import logging
    from scout.ingest_guard import CaptchaSeen
    seen = CaptchaSeen()
    log = logging.getLogger("captcha-test")
    log.addHandler(seen)
    log.warning("Opening page 3 of 40")
    assert not seen.seen
    log.warning("CAPTCHA detected for https://www.whoscored.com/... trying to solve captcha...")
    assert seen.seen
    log.removeHandler(seen)


def test_a_captcha_fails_the_step_in_words(tmp_path, monkeypatch):
    import dagster as dg
    import pytest
    from pipeline import assets
    from scout.ingest_guard import CAPTCHA_EXIT
    monkeypatch.setattr(assets, "call", lambda cmd, name, cwd=None: (CAPTCHA_EXIT, tmp_path / "x.log"))
    (tmp_path / "x.log").write_text("!! WhoScored showed a captcha\n")
    ctx = dg.build_asset_context()
    with pytest.raises(dg.Failure, match="captcha"):
        assets.run(ctx, ["python", "scripts/ingest_events.py"], "whoscored_2627",
                   explain={CAPTCHA_EXIT: "WhoScored showed a captcha"})
