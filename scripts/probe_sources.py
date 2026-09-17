#!/usr/bin/env python3
"""Find out which FBref pages still carry real numbers.

FBref has stripped the advanced stats out of its league-wide player tables:
the pages load, the rows are all there, and every stat cell is empty. This
probe checks whether the same is true of squad pages and match reports,
which is what decides where this project gets its data.

    python scripts/probe_sources.py

Three page loads. Takes about a minute.
"""
import collections
import sys
from pathlib import Path

from lxml import html as LH

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import soccerdata as sd

IDENTITY = {
    "ranker", "player", "nationality", "position", "team", "age",
    "birth_year", "minutes_90s", "matches", "shirtnumber", "country",
}


def census(page: str, table_hint: str, label: str) -> None:
    """Report which data-stats in a table actually have values."""
    tree = LH.fromstring(page)
    candidates = list(tree.xpath(f"//table[contains(@id,'{table_hint}')]"))
    # FBref hides most tables inside HTML comments; squad pages suffix the id
    # with the competition (stats_passing_9), so match on contains, not equals.
    for c in tree.xpath("//comment()"):
        txt = c.text or ""
        if table_hint not in txt:
            continue
        try:
            candidates += LH.fromstring(txt).xpath(f"//table[contains(@id,'{table_hint}')]")
        except Exception:
            continue

    if not candidates:
        ids = sorted({t.get("id") for t in tree.xpath("//table[@id]")})
        print(f"  [{label}] no table matching {table_hint!r}")
        print(f"     table ids present: {ids[:15]}")
        return

    # Pick whichever copy actually has rows -- the uncommented one is often a stub.
    tbl = max(candidates, key=lambda t: len(t.xpath(".//tbody/tr")))
    rows = tbl.xpath(".//tbody/tr[not(contains(@class,'thead'))]")
    filled, total = collections.Counter(), collections.Counter()
    for r in rows:
        for cell in r.xpath("./th|./td"):
            ds = cell.get("data-stat")
            total[ds] += 1
            if cell.text_content().strip():
                filled[ds] += 1

    real = [k for k in total if k not in IDENTITY and filled[k] > len(rows) * 0.5]
    dead = [k for k in total if k not in IDENTITY and filled[k] == 0]
    print(f"  [{label}] id={tbl.get('id')}  rows={len(rows)}")
    print(f"     WITH DATA ({len(real)}): {', '.join(real[:22])}")
    print(f"     EMPTY     ({len(dead)}): {', '.join(dead[:22])}")
    print(f"     >>> {'USABLE' if len(real) >= 8 else 'STRIPPED — no good'}")


def main() -> None:
    league, season = "ENG-Premier League", "2526"
    fb = sd.FBref(leagues=league, seasons=season)

    print(f"\n=== probing {league} {season} ===\n")

    # --- 1. a squad page ---
    print("1. SQUAD PAGE")
    try:
        seasons = fb.read_seasons()
        season_url = "https://fbref.com" + seasons.loc[(league, season)]["url"]
        page = fb.get(season_url).read().decode("utf-8", errors="ignore")
        tree = LH.fromstring(page)
        links = [h for h in tree.xpath("//table//a/@href") if "/squads/" in h]
        if not links:
            print("  couldn't find a squad link on the season page")
        else:
            squad_url = "https://fbref.com" + links[0]
            print(f"  {squad_url}")
            sp = fb.get(squad_url).read().decode("utf-8", errors="ignore")
            for hint in ("stats_passing", "stats_possession", "stats_defense"):
                census(sp, hint, hint.replace("stats_", ""))
    except Exception as exc:
        print(f"  FAILED: {exc}")

    # --- 2. a match report ---
    print("\n2. MATCH REPORT")
    try:
        sched = fb.read_schedule().reset_index()
        played = sched[sched["score"].notna()] if "score" in sched.columns else sched
        url_col = next(
            (c for c in ("match_report", "url", "game_url", "match_url") if c in played.columns),
            None,
        )
        if url_col is None:
            print(f"  no url-ish column. columns: {list(played.columns)}")
            url = None
        else:
            url = played.iloc[0][url_col]
        if not url or not isinstance(url, str):
            print("  no usable match url in the schedule")
        else:
            match_url = url if url.startswith("http") else "https://fbref.com" + url
            print(f"  {match_url}")
            mp = fb.get(match_url).read().decode("utf-8", errors="ignore")
            tree = LH.fromstring(mp)
            ids = sorted({t.get("id") for t in tree.xpath("//table[@id]") if t.get("id")})
            summary_ids = [i for i in ids if i.endswith("_summary")]
            print(f"     player tables found: {summary_ids or ids[:10]}")
            census(mp, summary_ids[0] if summary_ids else "_summary", "match summary")
            census(mp, "_passing", "match passing")
    except Exception as exc:
        print(f"  FAILED: {exc}")

    print("\nDone. Paste this output back.\n")


if __name__ == "__main__":
    main()
