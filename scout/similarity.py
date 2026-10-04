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

from scout.features_events import bucket_map

# A focused search counts one trait group this many times over, for the
# searched player and every candidate alike: "another Trent" for his passing,
# "another Kane" for his goals. Unfocused, every group counts the same.
FOCUS_FACTOR = 3.0


class ScoutIndex:
    def __init__(self, frame: pd.DataFrame, feature_cols: list[str] | None = None):
        self.frame = frame.reset_index(drop=True)
        if "is_primary" not in self.frame.columns:
            self.frame["is_primary"] = True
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

    @property
    def players(self) -> pd.DataFrame:
        """One row per player: the row for his main role."""
        return self.frame[self.frame["is_primary"]]

    def lookup(self, player: str | int) -> pd.Series:
        """A player's main-role row: by player_id, or by name -- exact first,
        then substring."""
        f = self.players
        if isinstance(player, (int, np.integer)):
            matches = f[f["player_id"] == player]
            if matches.empty:
                raise KeyError(f"player not found: {player!r}")
            return matches.iloc[0]
        matches = f[f["player"].str.lower() == player.lower()]
        if matches.empty:
            matches = f[f["player"].str.contains(player, case=False, na=False)]
        if matches.empty:
            raise KeyError(f"player not found: {player!r}")
        return matches.iloc[0]

    def rows(self, player: str | int) -> pd.DataFrame:
        """Every row of a player -- one per role he is ranked in, main role first."""
        row = self.lookup(player)
        if "player_id" not in self.frame.columns:
            return row.to_frame().T
        mine = self.frame[self.frame["player_id"] == row["player_id"]]
        return mine.sort_values("is_primary", ascending=False)

    def focus_scale(self, focus: str) -> np.ndarray:
        """Per-feature multipliers for a focus on one trait group."""
        buckets = bucket_map()
        if focus not in set(buckets.values()):
            raise ValueError(f"unknown focus {focus!r}: one of {sorted(set(buckets.values()))}")
        return np.array([FOCUS_FACTOR if buckets.get(c) == focus else 1.0
                         for c in self.feature_cols])

    def find(self, player: str | int, n: int = 10, focus: str | None = None,
             **filters) -> pd.DataFrame:
        """Return the n most similar players to `player`.

        A player in more than one role is searched in each, and each role
        gets a share of the n in proportion to his starts there: Pedri, 7 DM
        and 6 CM starts, gets 5 and 5. Scores from different roles aren't
        ranked against each other -- against a group he isn't a regular in,
        a player's vector is more extreme and his matches score higher (0.58
        vs 0.55 on average over 281 hybrids), which let a minority role take
        58% of the list. For the same reason the list is ordered by rank
        within each role, interleaved by slots (DM #1, CM #1, DM #2, ...),
        not by raw score. A candidate found through two roles counts once;
        if a role runs short (strict filters), the others fill in. `as` is
        the role a match was made in, and its similarity is on that role's scale.

        Optional filters: max_age, min_age, leagues (list), exclude_team (bool).
        """
        row = self.lookup(player)
        mine = self.rows(player)
        # By id where there is one: two players can share a name.
        key = "player_id" if "player_id" in self.frame.columns else "player"
        per_role = []
        for _, r in mine.iterrows():
            group = r["position_group"]
            group_idx = self._index_by_group[group]
            vec = r[self.feature_cols].to_numpy(dtype=float).reshape(1, -1)
            k = min(len(group_idx), max(n * 6, 60))  # over-fetch, then filter
            if focus is None:
                dist, idx = self._models[group].kneighbors(vec, n_neighbors=k)
                order, sims = idx[0], 1 - dist[0]
            else:
                # the focused group counts FOCUS_FACTOR times, on both sides
                scale = self.focus_scale(focus)
                X = self.frame.loc[group_idx, self.feature_cols].to_numpy(dtype=float) * scale
                q = vec[0] * scale
                cos = X @ q / (np.linalg.norm(X, axis=1) * np.linalg.norm(q))
                order = np.argsort(-cos, kind="stable")[:k]
                sims = cos[order]
            hits = self.frame.loc[group_idx[order]].copy()
            # The frame's attrs hold a DataFrame; concat compares attrs and
            # can't compare DataFrames. Results don't need them.
            hits.attrs = {}
            hits["similarity"] = sims
            hits["as"] = group
            hits = _filter(hits[hits[key] != row[key]], row, filters)
            per_role.append(hits.sort_values("similarity", ascending=False, kind="stable"))

        weights = mine["role_weight"] if "role_weight" in mine.columns else [1.0] * len(mine)
        taken, picks = set(), []
        for hits, slots in zip(per_role, _allocate(n, list(weights))):
            fresh = hits[~hits[key].isin(taken)].head(slots).copy()
            fresh["_order"] = (np.arange(len(fresh)) + 0.5) / max(slots, 1)
            taken.update(fresh[key])
            picks.append(fresh)
        short = n - sum(len(p) for p in picks)
        if short > 0:
            rest = pd.concat(per_role).sort_values("similarity", ascending=False, kind="stable")
            rest = rest[~rest[key].isin(taken)].drop_duplicates(key).head(short).copy()
            rest["_order"] = 1 + np.arange(len(rest))   # after every slotted pick
            picks.append(rest)
        out = pd.concat(picks).sort_values("_order", kind="stable")

        cols = [c for c in ["player_id", "player", "team", "league", "pos", "role", "as", "age",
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


def _filter(out: pd.DataFrame, row: pd.Series, filters: dict) -> pd.DataFrame:
    # Age filters apply to age TODAY, not age during the season -- a scout
    # searching "under 23" means now, not two seasons ago.
    age_col = "age_now" if "age_now" in out.columns else "age"
    if filters.get("max_age"):
        out = out[pd.to_numeric(out[age_col], errors="coerce") <= filters["max_age"]]
    if filters.get("min_age"):
        out = out[pd.to_numeric(out[age_col], errors="coerce") >= filters["min_age"]]
    if filters.get("leagues"):
        out = out[out["league"].isin(filters["leagues"])]
    if filters.get("exclude_team"):
        out = out[out["team"] != row["team"]]
    return out


def _allocate(n: int, weights: list[float]) -> list[int]:
    """Split n slots by weight (largest remainder); each role gets one if n allows."""
    w = np.asarray(weights, dtype=float)
    raw = n * w / w.sum()
    slots = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - slots), kind="stable")[: n - slots.sum()]:
        slots[i] += 1
    if n >= len(slots):
        while (slots == 0).any():
            slots[np.argmax(slots)] -= 1
            slots[np.argmin(slots)] += 1
    return slots.tolist()
