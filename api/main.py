"""HTTP API over the scout index.

    uvicorn api.main:app --reload            # http://127.0.0.1:8000/docs

The index is built at startup (about 1.5 s) and held in memory; a search
is a few milliseconds. When an ingest rewrites the data it reads, the index
is rebuilt in the background and swapped in -- no restart (Refresher,
checked every SCOUT_RELOAD_SECONDS, default 60; 0 turns it off). Players are
addressed by WhoScored player_id, not name -- names collide. If web/dist
exists (npm run build), the React app is served from / as well.
"""
from __future__ import annotations

import asyncio
import logging
import math
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import unicodedata
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.staticfiles import StaticFiles

from scout.config import DATA_PROCESSED
from scout.pipeline_events import build_index, load_matches
from scout.set_pieces import history as set_piece_history
from scout.search import BUCKET_LABELS, compare, percentiles, search, similarity
from scout.similarity import ScoutIndex

log = logging.getLogger(__name__)

WEB_DIST = Path(__file__).resolve().parent.parent / "web" / "dist"
SUMMARY = ["player_id", "player", "team", "league", "role", "age", "minutes",
           "matches_in_window", "npxg90", "xa90", "sp_90", "sp_ch100", "sp_pct"]
LAST_N, MIN_MINUTES, MIN_STARTS = 15, 270, 5
# The site's season view: the last 38 matches (about a season), with a
# season's floors. Form shifts a 15-match profile; this one holds steadier.
SEASON_N, SEASON_MINUTES, SEASON_STARTS = 38, 900, 10
RELOAD_SECONDS = float(os.environ.get("SCOUT_RELOAD_SECONDS", 60))


def describe(index: ScoutIndex, matches: pd.DataFrame, window: int, min_minutes: int,
             min_starts: int) -> dict:
    """What the UI shows about an index: who's in it and what it's built on."""
    dates = pd.to_datetime(matches["date"], errors="coerce")
    return {
        "players": len(index.players),
        "roles": index.players["role"].value_counts().to_dict(),
        "leagues": sorted(index.players["league"].dropna().unique().tolist()),
        "seasons": sorted(matches["season"].dropna().astype(str).unique().tolist()),
        "matches": int(matches["game_id"].nunique()),
        "latest_match": dates.max().date().isoformat() if dates.notna().any() else None,
        "window": window, "min_minutes": min_minutes, "min_starts": min_starts,
        "features": len(index.feature_cols),
        "loaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def load(window: int = LAST_N, min_minutes: int = MIN_MINUTES, min_starts: int = MIN_STARTS,
         matches: pd.DataFrame | None = None) -> tuple[ScoutIndex, dict]:
    """Build the index from the data on disk, plus what the UI shows about it
    (the site's season view: window=SEASON_N with the season floors)."""
    matches = load_matches(None) if matches is None else matches
    index = build_index(last_n=window, min_minutes=min_minutes, min_starts=min_starts,
                        matches=matches, sp_history=set_piece_history())
    return index, describe(index, matches, window, min_minutes, min_starts)


def data_signature(directory: Path = DATA_PROCESSED) -> tuple:
    """The files load() reads, as (name, size, mtime): changes when an ingest writes."""
    files = sorted(directory.glob("player_matches_*.parquet")) + \
        sorted(directory.glob("xg_own_*.parquet"))
    return tuple((f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in files)


class Refresher:
    """Keeps state.index current with the data on disk, without a restart.

    A rebuild that fails leaves the last good index serving and records why
    in meta["reload_error"]. That is expected between a WhoScored ingest and
    its xG rebuild (scripts/build_xg.py): new matches have no xG yet,
    coverage drops under 95% and the pipeline refuses the data. A signature
    that failed isn't retried until the files change again (the xG, usually).
    """

    def __init__(self, state, loaded: tuple, loader=None, signature=None):
        self.state = state
        self.loaded = loaded          # signature of the data being served
        self.failed = None            # a signature that failed to load
        self.loader = loader or load
        self.signature = signature or data_signature

    def check(self) -> bool:
        """Rebuild if the data changed. True if a new index went live."""
        sig = self.signature()
        if sig in (self.loaded, self.failed):
            return False
        try:
            index, meta = self.loader()
        except Exception as exc:  # keep serving the last good index
            self.failed = sig
            first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
            self.state.meta = {**self.state.meta,
                               "reload_error": f"{type(exc).__name__}: {first}"}
            log.warning("reload failed, still serving the previous index: %s", exc)
            return False
        # Handlers read state.index once per request, so each request sees
        # one index from start to finish.
        self.state.index, self.state.meta = index, meta
        self.loaded, self.failed = sig, None
        log.info("reloaded: %d players, latest match %s", len(index.players), meta.get("latest_match"))
        return True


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
        if index is not None:
            app.state.index, app.state.meta = index, meta or {}
            yield
            return
        signature = data_signature()          # before loading: a write mid-load is caught next check
        app.state.index, app.state.meta = load()
        log.info("index ready: %d players", len(app.state.index.players))
        refresher = Refresher(app.state, loaded=signature)

        async def watch():
            while True:
                await asyncio.sleep(RELOAD_SECONDS)
                await asyncio.to_thread(refresher.check)

        task = asyncio.create_task(watch()) if RELOAD_SECONDS > 0 else None
        yield
        if task:
            task.cancel()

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
                level: int | None = Query(None, ge=1, le=300),
                focus: str | None = Query(None, description="a trait group to count 3x")) -> dict:
        ix = idx(request)
        row_or_404(ix, player_id)
        if focus is not None and focus not in BUCKET_LABELS:
            raise HTTPException(422, f"focus must be one of {sorted(BUCKET_LABELS)}")
        found = search(ix, player_id, n=n, max_age=max_age,
                       set_pieces=set_pieces, level=level, focus=focus)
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
