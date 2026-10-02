#!/usr/bin/env python3
"""Score the engine against the football reference panel (scout/football_panel.yaml).

    python scripts/football_panel.py                     # today's engine
    python scripts/football_panel.py --last-n 38 --min-minutes 900 --min-starts 10
    python scripts/football_panel.py --out panel.json    # for the pipeline's weekly check

Prints, per panel player, where each expected name sits in his list and
whether that's within the limit a person set. Exits 0 either way: the panel
informs a decision, it doesn't make it.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scout import panel  # noqa: E402
from scout.pipeline_events import build_index  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--last-n", type=int, default=15)
    ap.add_argument("--min-minutes", type=int, default=270)
    ap.add_argument("--min-starts", type=int, default=5)
    ap.add_argument("--out", type=Path, help="also write the result as JSON")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    spec = panel.load()
    index = build_index(last_n=args.last_n, min_minutes=args.min_minutes, min_starts=args.min_starts)
    rows = panel.score(index, spec)
    met, total = int(rows["met"].sum()), len(rows)

    for player, g in rows.groupby("player", sort=False):
        cells = []
        for r in g.itertuples():
            where = f"#{int(r.rank)}" if r.rank == r.rank and r.rank is not None else f">{panel.DEPTH}"
            cells.append(f"{'✓' if r.met else '✗'} {r.expected} {where} (≤{r.limit})"
                         + (f" [{r.note}]" if r.note else ""))
        print(f"{player:24} " + "   ".join(cells))
    print(f"\n{met} of {total} expectations met (the pipeline warns below {spec['warn_below']})")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "met": met, "total": total, "warn_below": spec["warn_below"],
            "misses": [f"{r.player}: {r.expected} {('#' + str(int(r.rank))) if r.rank == r.rank and r.rank is not None else '>' + str(panel.DEPTH)} (≤{r.limit})"
                       for r in rows.itertuples() if not r.met],
        }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
