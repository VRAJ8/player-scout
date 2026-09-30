"""Nearest-neighbour search over player style vectors.

Deliberately plain: sklearn NearestNeighbors over an in-memory matrix.
That is the right call at a few thousand players. Swapping in pgvector or
Qdrant later is a change to `_index` and `query` only -- the feature
pipeline above it does not move.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


class ScoutIndex:
    def __init__(self, frame: pd.DataFrame, feature_cols: list[str] | None = None):
        self.frame = frame.reset_index(drop=True)
        self.feature_cols = feature_cols or frame.attrs.get("feature_cols")
        if not self.feature_cols:
            raise ValueError("no feature columns supplied")
        self._models: dict[str, NearestNeighbors] = {}
        self._index_by_group: dict[str, np.ndarray] = {}
        self._build()

    def _build(self) -> None:
        """One index per position group. Cross-position matches are noise --
        nobody scouts a striker to replace a centre-back."""
        for group, sub in self.frame.groupby("position_group"):
            X = sub[self.feature_cols].to_numpy(dtype=float)
            model = NearestNeighbors(metric="cosine", n_neighbors=min(50, len(sub)))
            model.fit(X)
            self._models[group] = model
            self._index_by_group[group] = sub.index.to_numpy()

    def lookup(self, player: str | int) -> pd.Series:
        """A player's row: by player_id, or by name -- exact first, then substring."""
        if isinstance(player, (int, np.integer)):
            matches = self.frame[self.frame["player_id"] == player]
            if matches.empty:
                raise KeyError(f"player not found: {player!r}")
            return matches.iloc[0]
        matches = self.frame[self.frame["player"].str.lower() == player.lower()]
        if matches.empty:
            matches = self.frame[
                self.frame["player"].str.contains(player, case=False, na=False)
            ]
        if matches.empty:
            raise KeyError(f"player not found: {player!r}")
        return matches.iloc[0]

    def find(self, player: str | int, n: int = 10, **filters) -> pd.DataFrame:
        """Return the n most similar players to `player`.

        Optional filters: max_age, min_age, leagues (list), exclude_team (bool).
        """
        row = self.lookup(player)
        group = row["position_group"]
        model = self._models[group]
        group_idx = self._index_by_group[group]

        vec = row[self.feature_cols].to_numpy(dtype=float).reshape(1, -1)
        k = min(len(group_idx), max(n * 6, 60))  # over-fetch, then filter
        dist, idx = model.kneighbors(vec, n_neighbors=k)

        out = self.frame.loc[group_idx[idx[0]]].copy()
        out["similarity"] = 1 - dist[0]
        # By id where there is one: two players can share a name.
        if "player_id" in out.columns:
            out = out[out["player_id"] != row["player_id"]]
        else:
            out = out[out["player"].str.lower() != row["player"].lower()]

        # Age filters apply to age TODAY, not age during the season -- a
        # scout searching "under 23" means now, not two seasons ago.
        age_col = "age_now" if "age_now" in out.columns else "age"
        if filters.get("max_age"):
            out = out[pd.to_numeric(out[age_col], errors="coerce") <= filters["max_age"]]
        if filters.get("min_age"):
            out = out[pd.to_numeric(out[age_col], errors="coerce") >= filters["min_age"]]
        if filters.get("leagues"):
            out = out[out["league"].isin(filters["leagues"])]
        if filters.get("exclude_team"):
            out = out[out["team"] != row["team"]]

        cols = [c for c in ["player_id", "player", "team", "league", "pos", "role", "age",
                            "age_now", "minutes", "matches_in_window",
                            "current_90s", "total_90s", "similarity",
                            "npxg90", "xa90", "sp_90", "sp_ch100", "sp_pct"]
                if c in out.columns]
        return out[cols].head(n).reset_index(drop=True)

    def explain(self, player_a: str, player_b: str, top: int = 8) -> pd.DataFrame:
        """Which traits drive (or break) the match between two players.

        This is what turns a similarity score into something a scout will
        actually read.
        """
        a, b = self.lookup(player_a), self.lookup(player_b)
        diff = pd.DataFrame({
            "feature": self.feature_cols,
            player_a: [a[c] for c in self.feature_cols],
            player_b: [b[c] for c in self.feature_cols],
        })
        diff["gap"] = (diff[player_a] - diff[player_b]).abs()
        closest = diff.nsmallest(top, "gap").assign(kind="shared")
        furthest = diff.nlargest(top, "gap").assign(kind="differs")
        return pd.concat([closest, furthest], ignore_index=True)
