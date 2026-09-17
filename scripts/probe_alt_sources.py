#!/usr/bin/env python3
"""Check which replacement sources actually work, and what they give us.

FBref lost its advanced stats on 20 Jan 2026 when Opta terminated the
agreement. This probes the two candidates that soccerdata already supports.

    python scripts/probe_alt_sources.py

Understat is quick (one request per league-season). WhoScored pulls a
single match's event stream, which is slower and may hit bot protection --
if it does, that tells us what we need to know too.
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import soccerdata as sd


def probe_understat() -> None:
    print("\n" + "=" * 72)
    print("1. UNDERSTAT  (xG family, one request per league-season)")
    print("=" * 72)
    try:
        us = sd.Understat(leagues=["Premier League"], seasons="2526")
        df = us.read_player_season_stats().reset_index()
        print(f"  rows: {len(df)}   columns: {list(df.columns)}")
        fill = {c: f"{df[c].notna().mean():.0%}" for c in df.columns}
        print(f"  fill rates: {fill}")
        cols = [c for c in ("player", "team_title", "team", "minutes", "goals",
                            "xg", "np_xg", "xa", "shots", "key_passes",
                            "xg_chain", "xg_buildup") if c in df.columns]
        print("\n  top 5 by minutes:")
        print(df.nlargest(5, "minutes")[cols].to_string(index=False))
        print("\n  >>> USABLE" if len(df) > 100 else "\n  >>> suspiciously few rows")
    except Exception as exc:
        print(f"  FAILED: {type(exc).__name__}: {exc}")


def probe_whoscored() -> None:
    print("\n" + "=" * 72)
    print("2. WHOSCORED  (Opta event streams — the real prize)")
    print("=" * 72)
    try:
        ws = sd.WhoScored(leagues=["ENG-Premier League"], seasons="2526")
        sched = ws.read_schedule().reset_index()
        print(f"  schedule rows: {len(sched)}  cols: {list(sched.columns)[:10]}")
        if not len(sched):
            print("  no fixtures returned")
            return
        match_id = sched.iloc[0].get("game_id")
        print(f"  pulling events for one match (game_id={match_id}) ...")
        ev = ws.read_events(match_id=int(match_id))
        print(f"  events: {len(ev)} rows, {len(ev.columns)} cols")
        print(f"  columns: {list(ev.columns)[:25]}")
        if "type" in ev.columns:
            print("\n  event types present:")
            print(ev["type"].value_counts().head(20).to_string())
        print("\n  >>> USABLE" if len(ev) > 500 else "\n  >>> too few events")
    except Exception as exc:
        print(f"  FAILED: {type(exc).__name__}: {exc}")
        print("  (bot protection or a soccerdata/WhoScored mismatch — either way, "
              "worth knowing before we build on it)")


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    pd.set_option("display.width", 170)
    probe_understat()
    probe_whoscored()
    print("\nDone. Paste this back.\n")


if __name__ == "__main__":
    main()
