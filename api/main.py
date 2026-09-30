"""HTTP API over the scout index.

    uvicorn api.main:app --reload            # http://127.0.0.1:8000/docs

The index is built once at startup (about 1.5 s) and held in memory; a
search is a few milliseconds. Players are addressed by WhoScored player_id,
not name -- names collide. If web/dist exists (npm run build), the React
app is served from / as well.
"""
from __future__ import annotations

import logging
import math
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import unicodedata
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.staticfiles import StaticFiles

from scout.pipeline_events import build_index, load_matches
from scout.search import BUCKET_LABELS, compare, percentiles, search, similarity
from scout.similarity import ScoutIndex

log = logging.getLogger(__name__)

WEB_DIST = Path(__file__).resolve().parent.parent / "web" / "dist"
SUMMARY = ["player_id", "player", "team", "league", "role", "age", "minutes",
           "matches_in_window", "npxg90", "xa90", "sp_90", "sp_ch100", "sp_pct"]
LAST_N, MIN_MINUTES, MIN_STARTS = 15, 270, 5


def load() -> tuple[ScoutIndex, dict]:
    """Build the index from the data on disk, plus what the UI shows about it."""
    matches = load_matches(None)
    index = build_index(last_n=LAST_N, min_minutes=MIN_MINUTES, min_starts=MIN_STARTS,
                        matches=matches)
    dates = pd.to_datetime(matches["date"], errors="coerce")
    meta = {
        "players": len(index.players),
        "roles": index.players["role"].value_counts().to_dict(),
        "leagues": sorted(index.players["league"].dropna().unique().tolist()),
        "seasons": sorted(matches["season"].dropna().astype(str).unique().tolist()),
        "matches": int(matches["game_id"].nunique()),
        "latest_match": dates.max().date().isoformat() if dates.notna().any() else None,
        "window": LAST_N, "min_minutes": MIN_MINUTES, "min_starts": MIN_STARTS,
        "features": len(index.feature_cols),
    }
    return index, meta


def _clean(v):
    """numpy / NaN -> plain JSON values."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if math.isnan(v) else round(float(v), 4)
    return v


def records(df: pd.DataFrame) -> list[dict]:
    return [{k: _clean(v) for k, v in row.items()} for row in df.to_dict("records")]


def summary(row: pd.Series) -> dict:
    return {k: _clean(row[k]) for k in SUMMARY if k in row.index}


def _fold(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def create_app(index: ScoutIndex | None = None, meta: dict | None = None) -> FastAPI:
    """The app. Pass an index to skip loading from disk (tests do)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if index is None:
            app.state.index, app.state.meta = load()
            log.info("index ready: %d players", len(app.state.index.players))
        else:
            app.state.index, app.state.meta = index, meta or {}
        yield

    app = FastAPI(title="player-scout", lifespan=lifespan)

    def idx(request: Request) -> ScoutIndex:
        return request.app.state.index

    def row_or_404(ix: ScoutIndex, player_id: int) -> pd.Series:
        try:
            return ix.lookup(player_id)
        except KeyError:
            raise HTTPException(404, f"no player {player_id} in the index")

    @app.get("/api/meta")
    def get_meta(request: Request) -> dict:
        return request.app.state.meta

    @app.get("/api/players")
    def find_players(request: Request, q: str = Query(..., min_length=2),
                     limit: int = Query(12, ge=1, le=50)) -> list[dict]:
        """Name search, accent-insensitive: 'vinicius' finds Vinícius Júnior."""
        f = idx(request).players
        names = f["player"].map(_fold)
        needle = _fold(q)
        hit = f[names.str.contains(needle, regex=False)].copy()
        # Names that start with the query first, then the busiest players.
        hit["_prefix"] = ~names[hit.index].str.startswith(needle)
        hit = hit.sort_values(["_prefix", "minutes"], ascending=[True, False])
        return [summary(r) for _, r in hit.head(limit).iterrows()]

    @app.get("/api/players/{player_id}")
    def get_player(request: Request, player_id: int) -> dict:
        """A player and his style profile: within-role percentiles by bucket."""
        ix = idx(request)
        row = row_or_404(ix, player_id)
        pct = percentiles(ix, player_id)
        profile = [
            {"bucket": b, "label": BUCKET_LABELS.get(b, b),
             "pct": round(float(g["pct"].mean()), 4),
             "features": records(g[["feature", "label", "pct"]])}
            for b, g in pct.groupby("bucket", sort=False)
        ]
        roles = ix.rows(player_id)["position_group"].tolist()
        return {"player": summary(row), "roles": roles, "profile": profile}

    @app.get("/api/players/{player_id}/similar")
    def similar(request: Request, player_id: int,
                n: int = Query(10, ge=1, le=30),
                max_age: int | None = Query(None, ge=15, le=45),
                set_pieces: int | None = Query(None, ge=0, le=100),
                level: int | None = Query(None, ge=1, le=300)) -> dict:
        ix = idx(request)
        row_or_404(ix, player_id)
        found = search(ix, player_id, n=n, max_age=max_age,
                       set_pieces=set_pieces, level=level)
        return {"player": summary(found.player), "roles": ix.rows(player_id)["position_group"].tolist(),
                "results": records(found.results),
                "filters": found.filters, "empty_reason": found.empty_reason,
                "notes": found.notes}

    @app.get("/api/compare")
    def get_compare(request: Request, a: int, b: int) -> dict:
        """Two players feature by feature, and their similarity in a role they share."""
        ix = idx(request)
        ra, rb = row_or_404(ix, a), row_or_404(ix, b)
        sim, role = similarity(ix, a, b)
        return {"a": summary(ra), "b": summary(rb),
                "similarity": None if sim is None else round(sim, 4), "similarity_role": role,
                "features": records(compare(ix, a, b))}

    if WEB_DIST.exists():
        app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
    return app


app = create_app()
