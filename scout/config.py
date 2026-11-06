"""Central configuration: leagues, seasons, and the knobs the pipeline reads.

Adding a new league is a one-line change here. Everything downstream
(ingest, features, similarity) iterates over LEAGUES and never hardcodes
a competition.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"

# Season in soccerdata's shorthand: "2425" == 2024/25.
DEFAULT_SEASON = "2627"

# Seasons that make up the rolling window, most recent first.
# The current season is thin early on, so older seasons carry the weight
# until enough minutes accumulate -- see scout/blend.py.
SEASONS = ["2627", "2526", "2425"]

# Each season back is worth this much of the one after it.
SEASON_DECAY = 0.55

# Shrinkage strength, in 90s. A player with this many 90s in the window sits
# halfway between his own numbers and his position group's average. Tune it
# down as the season matures if you want the model to react faster.
SHRINK_90S = 8.0

# Minimum minutes to appear at all, summed across the whole window.
MIN_WINDOW_MINUTES = 600

# key: soccerdata league id  ->  metadata
#
# `strength` is a rough multiplier for cross-league comparison. A goal or a
# progressive pass in Ligue 1 is not worth the same as one in the Premier
# League, and once you scout outside the top 5 this matters a lot.
# These are starting values, tuned by eye; refine them later against
# actual transfer outcomes.
LEAGUES = {
    # --- Top 5 (v1 scope) ---
    "ENG-Premier League": {"name": "Premier League",  "country": "England",     "tier": 1, "strength": 1.00},
    "ESP-La Liga":        {"name": "La Liga",         "country": "Spain",       "tier": 1, "strength": 0.97},
    "ITA-Serie A":        {"name": "Serie A",         "country": "Italy",       "tier": 1, "strength": 0.95},
    "GER-Bundesliga":     {"name": "Bundesliga",      "country": "Germany",     "tier": 1, "strength": 0.94},
    "FRA-Ligue 1":        {"name": "Ligue 1",         "country": "France",      "tier": 1, "strength": 0.90},

    # --- Next wave: uncomment as you scale out ---
    # "NED-Eredivisie":       {"name": "Eredivisie",       "country": "Netherlands", "tier": 1, "strength": 0.80},
    # "POR-Liga Portugal":    {"name": "Primeira Liga",    "country": "Portugal",    "tier": 1, "strength": 0.80},
    # "ENG-Championship":     {"name": "Championship",     "country": "England",     "tier": 2, "strength": 0.78},
    # "BEL-Pro League":       {"name": "Belgian Pro League","country": "Belgium",    "tier": 1, "strength": 0.74},
    # "TUR-Super Lig":        {"name": "Super Lig",        "country": "Turkey",      "tier": 1, "strength": 0.74},
    # "BRA-Serie A":          {"name": "Brasileirao",      "country": "Brazil",      "tier": 1, "strength": 0.76},
    # "ARG-Liga Profesional": {"name": "Liga Profesional", "country": "Argentina",   "tier": 1, "strength": 0.74},
    # "USA-Major League Soccer": {"name": "MLS",           "country": "USA",         "tier": 1, "strength": 0.70},
}


def leagues_in(season: str) -> list[str]:
    """The leagues a season's data should hold. A league that joins later has
    only the seasons backfilled for it: its entry says so with `first_season`
    (like "2526"), or the ingest would scrape it for older seasons and the
    blocking league check would fail a re-run of one."""
    return [lg for lg, meta in LEAGUES.items() if season >= meta.get("first_season", season)]


# Tables soccerdata still serves via read_player_season_stats().
NATIVE_STAT_TYPES = ["standard", "shooting", "misc"]

# Tables soccerdata dropped in 1.9 -- we scrape these ourselves.
# Without them there is no passing, defending, carrying or shot-creation
# signal at all, which is most of what "playstyle" means.
EXTRA_STAT_TYPES = [
    "passing",
    "passing_types",
    "goal_shot_creation",
    "defense",
    "possession",
]

STAT_TYPES = NATIVE_STAT_TYPES + EXTRA_STAT_TYPES

# Minimum minutes for a player to enter the pool. Below this, per-90 numbers
# are noise -- a striker with 120 minutes and 2 goals reads as prime Haaland.
MIN_MINUTES = 180   # per-season floor; the real gate is MIN_WINDOW_MINUTES
