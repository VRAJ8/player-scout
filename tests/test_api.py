"""The HTTP API, over a synthetic index (the real data isn't in git)."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from scout.features_events import feature_columns
from scout.pipeline_events import style_frame
from scout.similarity import ScoutIndex

NAMES = ["Vinícius Júnior", "Declan Rice", "Rodri", "Rodrigo Bentancur", "Pedri",
         "Joshua Kimmich", "Casemiro", "Virgil van Dijk", "William Saliba"]
ROLES = ["DM"] * 7 + ["CB"] * 2


@pytest.fixture
def client():
    rng = np.random.default_rng(1)
    feats = feature_columns()
    df = pd.DataFrame(rng.random((len(NAMES), len(feats))), columns=feats)
    df.insert(0, "player", NAMES)
    df.insert(0, "player_id", range(100, 100 + len(NAMES)))
    df["team"], df["league"], df["role"], df["age"] = "Team", "L", ROLES, 28
    df["minutes"], df["matches_in_window"] = 900.0, 15
    # Rodrigo Bentancur plays DM and CB: two rows in the index, one player.
    df["roles"] = [[r] for r in ROLES]
    df["role_weights"] = [[1.0]] * len(NAMES)
    df.at[3, "roles"], df.at[3, "role_weights"] = ["DM", "CB"], [0.6, 0.4]
    styled = style_frame(df, feats)
    extra = pd.DataFrame({
        "player_id": df["player_id"],
        "npxg90": np.linspace(0.05, 0.45, len(NAMES)), "xa90": 0.1,
        "sp_90": 2.0, "sp_ch100": 18.0,
        "sp_pct": [95, 90, np.nan, 40, 75, 1, np.nan, np.nan, np.nan],
    }).set_index("player_id")
    attrs = styled.attrs
    styled = styled.join(extra, on="player_id")
    styled.attrs = attrs
    app = create_app(index=ScoutIndex(styled), meta={"players": len(NAMES)})
    with TestClient(app) as c:
        yield c


def test_meta(client):
    assert client.get("/api/meta").json() == {"players": len(NAMES)}


def test_name_search_ignores_accents_and_ranks_prefixes_first(client):
    assert [p["player"] for p in client.get("/api/players?q=vinicius").json()] == ["Vinícius Júnior"]
    assert [p["player"] for p in client.get("/api/players?q=rod").json()][:2] == \
        ["Rodri", "Rodrigo Bentancur"]
    assert client.get("/api/players?q=r").status_code == 422   # too short


def test_similar_stays_in_role_and_excludes_the_player(client):
    body = client.get("/api/players/101/similar?n=5").json()     # Declan Rice
    ids = [r["player_id"] for r in body["results"]]
    assert 101 not in ids and len(ids) == 5
    assert {r["role"] for r in body["results"]} == {"DM"}
    sims = [r["similarity"] for r in body["results"]]
    assert sims == sorted(sims, reverse=True)


def test_similar_filters_report_rank_and_bar(client):
    body = client.get("/api/players/101/similar?set_pieces=70").json()
    assert body["filters"] == ["set-piece takers at or above the 70th percentile"]
    assert all(r["sp_pct"] >= 70 for r in body["results"])
    assert all("rank" in r for r in body["results"])


def test_empty_filter_explains_itself(client):
    body = client.get("/api/players/101/similar?set_pieces=99").json()
    assert body["results"] == []
    assert body["empty_reason"].startswith("None of his")


def test_missing_values_come_back_as_null(client):
    body = client.get("/api/players/102").json()                  # Rodri: sp_pct NaN
    assert body["player"]["sp_pct"] is None


def test_profile_groups_percentiles_by_bucket(client):
    profile = client.get("/api/players/102").json()["profile"]
    assert [b["label"] for b in profile][:3] == ["Passing", "Progression", "Creation"]
    pcts = [f["pct"] for b in profile for f in b["features"]]
    assert len(pcts) == len(feature_columns()) and all(0 < p <= 1 for p in pcts)


def test_compare(client):
    same = client.get("/api/compare?a=101&b=102").json()           # two DMs
    assert same["similarity"] is not None and len(same["features"]) == len(feature_columns())
    across = client.get("/api/compare?a=101&b=107").json()         # DM vs CB
    assert across["similarity"] is None


def test_unknown_player_and_bad_params(client):
    assert client.get("/api/players/1").status_code == 404
    assert client.get("/api/players/1/similar").status_code == 404
    assert client.get("/api/players/101/similar?n=99").status_code == 422
    assert client.get("/api/players/101/similar?set_pieces=150").status_code == 422


def test_a_hybrid_is_one_player_in_name_search(client):
    names = [p["player"] for p in client.get("/api/players?q=rod").json()]
    assert names.count("Rodrigo Bentancur") == 1


def test_similar_reports_the_players_roles(client):
    assert client.get("/api/players/103/similar").json()["roles"] == ["DM", "CB"]
    assert client.get("/api/players/101/similar").json()["roles"] == ["DM"]
    assert client.get("/api/players/103").json()["roles"] == ["DM", "CB"]


def test_compare_uses_a_shared_role(client):
    # Bentancur (DM, CB) and van Dijk (CB) share CB.
    body = client.get("/api/compare?a=107&b=103").json()
    assert body["similarity"] is not None and body["similarity_role"] == "CB"


def test_similar_takes_a_focus_and_refuses_an_unknown_one(client):
    body = client.get("/api/players/101/similar?n=5&focus=passing_volume").json()
    assert body["filters"][0] == "focused on passing, which counts 3x"
    assert client.get("/api/players/101/similar?focus=vibes").status_code == 422
