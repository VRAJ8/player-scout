"""The quality gate fails loudly instead of letting hollow data through."""
import pandas as pd
import pytest

from scout.quality import DataQualityError, validate


def test_empty_frame_fails():
    with pytest.raises(DataQualityError, match="no rows"):
        validate(pd.DataFrame(columns=["a"]), ["a"])


def test_constant_feature_fails():
    # through_balls was 100% filled and 0 for every player.
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "through_balls": [0.0, 0.0, 0.0]})
    with pytest.raises(DataQualityError, match="through_balls"):
        validate(df, ["a", "through_balls"])


def test_mostly_empty_features_fail():
    # FBref after Jan 2026: every row present, every stat cell empty.
    df = pd.DataFrame({c: [None, None, None, 1.0] for c in "abcde"})
    with pytest.raises(DataQualityError, match="below"):
        validate(df, list("abcde"))


def test_healthy_frame_passes():
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    assert validate(df, ["a", "b"])["fill_rate"].min() == 1.0
