"""Keeping a long WhoScored scrape moving.

soccerdata recovers from a crashed browser by quitting it and starting a new
one, with no time limit on either -- and both can hang: quit() on a dead
session, or a new Chrome that never opens a window. In the 2025/26 backfill
stalls right after a browser crash cost Serie A 219 of its 294 minutes, one
of them 164 minutes long; a normal match takes 11 seconds.

StallWatchdog counts every log record as progress -- soccerdata logs each
match it fetches, each retry, each fixture page -- and when there has been
none for `stall` seconds it kills this process's own browser processes,
never any other Chrome. soccerdata sees the dead session as a crash and
retries with a fresh browser.

No soccerdata or psutil import at module level: the tests run without them.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Callable

# Set when the watchdog has killed the browser: the driver object the scrape
# holds is now dead, and the scraper should start a fresh one before its next
# use (see WhoScored._driver in scripts/ingest_events.py).
browser_killed = threading.Event()

# Process names of the browser stack SeleniumBase starts: Chrome and its
# helpers, and chromedriver (SeleniumBase's uc mode calls its copy uc_driver).
BROWSER_NAMES = ("chrome", "chromedriver", "uc_driver")


def _log() -> logging.Logger:
    # Fetched when used: soccerdata's import runs logging.config.dictConfig,
    # which disables loggers created before it.
    return logging.getLogger("scout.ingest_guard")


def browser_processes(pid: int | None = None) -> list:
    """This process's browser descendants (psutil.Process objects)."""
    import psutil

    found = []
    for p in psutil.Process(pid or os.getpid()).children(recursive=True):
        try:
            name = p.name().lower()
        except psutil.Error:
            continue
        if any(b in name for b in BROWSER_NAMES):
            found.append(p)
    return found


def kill_browsers(pid: int | None = None, passes: int = 3) -> int:
    """Kill this process's browser descendants; how many there were.

    Scans again after each kill, up to `passes` times: in the first real
    test one process outlived the first sweep, and the scrape stayed blocked
    until the watchdog's next round 45 s later.
    """
    import psutil

    killed: list[str] = []
    for _ in range(passes):
        procs = browser_processes(pid)
        if not procs:
            break
        for p in procs:
            try:
                killed.append(p.name())
                p.kill()
            except psutil.Error:
                pass
        psutil.wait_procs(procs, timeout=5)
    if killed:
        counts: dict[str, int] = {}
        for n in killed:
            counts[n] = counts.get(n, 0) + 1
        _log().info("killed %s", ", ".join(f"{n} x{c}" for n, c in sorted(counts.items())))
    return len(killed)


def kill_and_flag() -> int:
    """The ingest's stall action: flag the driver dead, then kill the browser.

    The flag goes up first. The kill unblocks the scrape at once, and in
    testing its retry reached for the driver within the kill's own few
    seconds -- found it not yet flagged, and hung on the dead browser again.
    """
    browser_killed.set()
    return kill_browsers()


def quit_or_kill(quit: Callable[[], object], timeout: float = 20.0,
                 kill: Callable[[], int] = kill_browsers) -> bool:
    """Call a driver's quit(), but don't wait on it for more than `timeout`
    seconds: on a crashed session it can hang. Kills the browser instead.
    True if quit() returned in time."""
    done = threading.Event()

    def run():
        try:
            quit()
        except Exception:  # noqa: BLE001 -- a dead session often raises; that's fine
            pass
        finally:
            done.set()

    threading.Thread(target=run, daemon=True).start()
    if done.wait(timeout):
        return True
    n = kill()
    _log().warning("browser quit() hung for %.0fs; killed %d browser process(es)", timeout, n)
    return False


# The exit code of an ingest that stopped at a captcha: the scheduler backs off
# and tries again later instead of reporting a mystery.
CAPTCHA_EXIT = 3


class CaptchaSeen(logging.Handler):
    """Notices soccerdata's "CAPTCHA detected" warning.

    WhoScored sometimes answers with a captcha (first seen 13 Oct 2026, four
    leagues at once). soccerdata can't solve it headless and then fails with
    "'NoneType' object is not subscriptable", which says nothing. With this
    on the root logger the ingest can say what happened. It never tries to
    get past the captcha: it usually clears within hours, and the run backs
    off and resumes from its cache.
    """

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.seen = False

    def emit(self, record: logging.LogRecord) -> None:
        if "captcha" in record.getMessage().lower():
            self.seen = True


class StallWatchdog(logging.Handler):
    """A logging handler that treats every record as progress, and a thread
    that calls `on_stall` when progress stops for `stall` seconds.

        with StallWatchdog(stall=150):
            scrape()
    """

    def __init__(self, stall: float = 150.0, on_stall: Callable[[], int] = kill_browsers,
                 clock: Callable[[], float] = time.monotonic, poll: float = 5.0):
        super().__init__(level=logging.DEBUG)
        self.stall, self.on_stall, self.clock, self.poll = stall, on_stall, clock, poll
        self.last = clock()
        self.restarts = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def emit(self, record: logging.LogRecord) -> None:
        if record.name != "scout.ingest_guard":  # its own lines aren't progress
            self.last = self.clock()

    def check(self) -> bool:
        """One look: if stalled, act and start a fresh window. True if it acted."""
        idle = self.clock() - self.last
        if idle < self.stall:
            return False
        n = self.on_stall()
        self.restarts += 1
        self.last = self.clock()  # a full window for the browser to come back
        _log().warning("no progress for %.0fs; killed %d browser process(es), so the "
                       "scrape restarts its browser (restart %d)", idle, n, self.restarts)
        return True

    def _run(self) -> None:
        while not self._stop.wait(self.poll):
            try:
                self.check()
            except Exception as exc:  # noqa: BLE001 -- the watchdog must not die
                _log().warning("watchdog check failed: %s", exc)

    def __enter__(self) -> "StallWatchdog":
        logging.getLogger().addHandler(self)
        self.last = self.clock()
        self._thread = threading.Thread(target=self._run, name="stall-watchdog", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=self.poll + 1)
        logging.getLogger().removeHandler(self)
