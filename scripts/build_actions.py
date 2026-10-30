#!/usr/bin/env python3
"""Build the action table (scout/actions.py) for every cached match, by season.

    python scripts/build_actions.py                 # every season with cached events
    python scripts/build_actions.py --season 2526

Writes data/processed/actions_<season>.parquet: one row per on-ball action,
in order, with carries inferred -- the input to xT and VAEP. Then checks it
against the style pipeline's own counts (player_matches_<season>.parquet):
passes, shots, take-ons, tackles, interceptions and fouls must agree for
every player in every match, or it exits 1. Both come from the same JSON by
different code, so a disagreement is a bug in one of them.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from scout import actions as A
from scout.config import DATA_PROCESSED
from scout.files import write_parquet_atomic
from scout.source_whoscored import NoEventData
from scout.touchmap import EVENTS_DIR


def seasons_cached() -> list[str]:
    return sorted({d.name.rsplit("_", 1)[1] for d in EVENTS_DIR.iterdir() if d.is_dir()})


def build(season: str) -> pd.DataFrame:
    parts, skipped = [], 0
    for league_dir in sorted(EVENTS_DIR.glob(f"*_{season}")):
        league = league_dir.name.rsplit("_", 1)[0]
        for f in sorted(league_dir.glob("*.json")):
            try:
                a = A.match_actions(f)
            except NoEventData:
                skipped += 1
                continue
            if not a.empty:
                parts.append(a.assign(league=league))
    out = pd.concat(parts, ignore_index=True)
    for col, cats in (("type", A.TYPES), ("result", A.RESULTS), ("bodypart", A.BODYPARTS)):
        out[col] = pd.Categorical(out[col].astype(str), categories=cats)
    out["league"] = out["league"].astype("category")
    if skipped:
        print(f"  {skipped} match(es) without event data skipped")
    return out


def check(actions: pd.DataFrame, season: str) -> int:
    """Pairs (game, player) whose counts disagree with the style pipeline's."""
    path = DATA_PROCESSED / f"player_matches_{season}.parquet"
    if not path.exists():
        print(f"  no {path.name} to check against")
        return 0
    mine = A.counts(actions)
    theirs = pd.read_parquet(path).set_index(["game_id", "player_id"])[mine.columns]
    # Only matches both have: the style file holds every match the ingest kept.
    games = set(mine.index.get_level_values(0)) & set(theirs.index.get_level_values(0))
    mine = mine[mine.index.get_level_values(0).isin(games)]
    theirs = theirs[theirs.index.get_level_values(0).isin(games)]
    # A player WhoScored left out of a line-up (a Monza player with 51
    # events against Milan, 2024/25) has no minutes, so the style file has no
    # row for him: the source's gap, not either side's bug. Said, not failed.
    unlisted = mine.index.difference(theirs.index)
    if len(unlisted):
        print(f"  {len(unlisted)} player-match(es) with actions but no line-up entry, not compared: "
              f"{list(unlisted[:3])}")
    j = mine.drop(unlisted).join(theirs, rsuffix="_style", how="outer").fillna(0)
    bad = pd.Series(False, index=j.index)
    for c in mine.columns:
        off = j[c] != j[c + "_style"]
        if off.any():
            print(f"  {c}: {int(off.sum())} player-matches disagree, e.g. "
                  f"{j.loc[off, [c, c + '_style']].head(3).reset_index().to_dict('records')}")
        bad |= off
    print(f"  checked {len(j):,} player-matches in {len(games):,} matches: {int(bad.sum())} disagree")
    return int(bad.sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", action="append", help="a season like 2526 (repeatable); default every cached one")
    args = ap.parse_args()
    failed = 0
    for season in args.season or seasons_cached():
        t = time.time()
        actions = build(season)
        path = DATA_PROCESSED / f"actions_{season}.parquet"
        write_parquet_atomic(actions, path)
        print(f"{season}: {len(actions):,} actions in {actions['game_id'].nunique():,} matches "
              f"({(actions['type'] == 'carry').mean():.0%} carries) -> {path.name}, "
              f"{path.stat().st_size / 1e6:.0f} MB, {time.time() - t:.0f}s")
        failed += check(actions, season)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
