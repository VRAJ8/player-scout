#!/usr/bin/env python3
"""Save a few matches of WhoScored events so the aggregation can be built
against the real schema rather than a guess at it.

    python scripts/dump_sample_events.py           # 3 matches
    python scripts/dump_sample_events.py --n 6
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import soccerdata as sd

from scout.config import DATA_RAW


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--league", default="ENG-Premier League")
    ap.add_argument("--season", default="2526")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    ws = sd.WhoScored(leagues=[args.league], seasons=args.season)
    sched = ws.read_schedule().reset_index()
    played = sched[sched["status"].astype(str).str.contains("Full", case=False, na=False)] \
        if "status" in sched.columns else sched
    ids = [int(x) for x in played["game_id"].dropna().head(args.n)]
    print(f"pulling {len(ids)} matches: {ids}")

    frames = []
    for i, gid in enumerate(ids, 1):
        print(f"  [{i}/{len(ids)}] game {gid}")
        try:
            frames.append(ws.read_events(match_id=gid))
        except Exception as exc:
            print(f"     failed: {exc}")

    if not frames:
        raise SystemExit("no events retrieved")

    ev = pd.concat(frames, ignore_index=True)
    # qualifiers arrive as python objects; store as text so parquet is happy
    if "qualifiers" in ev.columns:
        ev["qualifiers"] = ev["qualifiers"].astype(str)

    out = DATA_RAW / "sample_events.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    ev.to_parquet(out, index=False)
    print(f"\nwrote {len(ev)} events x {len(ev.columns)} cols -> {out}")
    print("Tell Claude it's there.")


if __name__ == "__main__":
    main()
