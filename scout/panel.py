"""Score an engine against the football reference panel (scout/football_panel.yaml).

The panel is a person's football judgement -- who should be near the top of
whose list -- so it can catch what the numbers can't: the learned weights
won on the transfer test and lost Davies his attacking full-backs. Any change
that moves lists gets scored here and eye-tested beside today's engine; a
metric gain that fails football sense doesn't ship.
"""
from __future__ import annotations

import unicodedata
from pathlib import Path

import pandas as pd
import yaml

PANEL = Path(__file__).with_name("football_panel.yaml")
DEPTH = 100      # how far down a list to look for a name


def fold(name: str) -> str:
    """Accent- and case-insensitive: 'Vítinha' == 'vitinha'."""
    return unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower().strip()


def load(path: Path = PANEL) -> dict:
    doc = yaml.safe_load(path.read_text())
    return {"warn_below": int(doc.get("warn_below", 0)),
            "players": {p: {n: int(r) for n, r in (exp or {}).items()}
                        for p, exp in doc["players"].items()}}


def score(index, panel: dict) -> pd.DataFrame:
    """One row per expectation: where today's list ranks him, and whether
    that's within the limit. A note says why a row can't be judged on
    style alone: the player or the expected name isn't in the index, or the
    expected name plays another role (the engine compares within a role)."""
    players = index.players
    by_name = {fold(n): r for n, r in zip(players["player"], players.itertuples())}
    roles_of = index.frame.groupby("player_id")["position_group"].agg(set)
    rows = []
    for player, expected in panel["players"].items():
        me = by_name.get(fold(player))
        hits = index.find(me.player_id, n=DEPTH) if me is not None else None
        ranks = ({int(pid): i + 1 for i, pid in enumerate(hits["player_id"])}
                 if hits is not None else {})
        for name, limit in expected.items():
            other = by_name.get(fold(name))
            if me is None:
                note, rank = f"{player} isn't in the index", None
            elif other is None:
                note, rank = f"{name} isn't in the index", None
            else:
                rank = ranks.get(int(other.player_id))
                shared = roles_of.get(me.player_id, set()) & roles_of.get(other.player_id, set())
                note = "" if shared else f"another role ({other.role})"
            rows.append({"player": player, "expected": name, "limit": limit, "rank": rank,
                         "met": rank is not None and rank <= limit, "note": note})
    return pd.DataFrame(rows)
