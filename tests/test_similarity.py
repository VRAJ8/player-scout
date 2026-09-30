"""Percentile-centred style vectors and the search over them."""
import numpy as np
import pandas as pd
import pytest

from scout.features_events import bucket_map
from scout.pipeline_events import style_frame
from scout.similarity import ScoutIndex


@pytest.fixture
def players():
    rng = np.random.default_rng(0)
    names = ["Rodrigo Bentancur", "Rodri", "Pedri", "Kimmich", "Casemiro", "Busquets"]
    feats = ["passes_p90", "long_share", "prog_passes_p90", "tackles_p90"]
    df = pd.DataFrame(rng.random((len(names), len(feats))), columns=feats)
    df.insert(0, "player", names)
    df.insert(0, "player_id", range(len(names)))
    df["team"] = ["Spurs", "Barcelona", "Barcelona", "Bayern", "Man Utd", "Inter Miami"]
    df["league"], df["role"], df["age"] = "L", "DM", 30
    df["minutes"], df["matches_in_window"] = 900.0, 15
    return df, feats


def test_percentiles_are_centred(players):
    df, feats = players
    styled = style_frame(df, feats)
    # Without centring every vector sits in the positive corner and cosine
    # similarity reads ~0.96 for everyone.
    assert styled[feats].mean().abs().max() < 0.1
    assert (styled[feats] < 0).any().all()


def test_each_bucket_weighs_the_same(players):
    df, feats = players
    df.loc[0, feats] = 10.0          # top of every feature: centred percentile 0.5
    styled = style_frame(df, feats)
    buckets = bucket_map()
    # Squared weights must sum to 1 in every bucket, so no bucket outvotes
    # another by having more features.
    w = styled.loc[0, feats] / 0.5
    by_bucket = (w ** 2).groupby(pd.Series({f: buckets[f] for f in feats})).sum()
    assert by_bucket.to_numpy() == pytest.approx(1.0)


def test_lookup_prefers_the_exact_name(players):
    df, feats = players
    idx = ScoutIndex(style_frame(df, feats))
    # "Rodri" is a substring of "Rodrigo Bentancur", who comes first.
    assert idx.lookup("Rodri")["player"] == "Rodri"
    assert idx.lookup("bentancur")["player"] == "Rodrigo Bentancur"
    with pytest.raises(KeyError):
        idx.lookup("Nobody")


def test_find_excludes_the_player_and_ranks_by_similarity(players):
    df, feats = players
    idx = ScoutIndex(style_frame(df, feats))
    res = idx.find("Pedri", n=3)
    assert "Pedri" not in set(res["player"])
    assert len(res) == 3
    assert res["similarity"].is_monotonic_decreasing


def test_find_filters(players):
    df, feats = players
    idx = ScoutIndex(style_frame(df, feats))
    res = idx.find("Pedri", n=5, exclude_team=True)
    assert "Rodri" not in set(res["player"])      # same team
