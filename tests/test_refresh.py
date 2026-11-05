"""Reloading the index when the data changes, without a restart."""
from types import SimpleNamespace

import pandas as pd
import pytest

from api.main import Refresher, data_signature
from scout.files import write_parquet_atomic
from scout.quality import DataQualityError


def fake_index(version):
    return SimpleNamespace(version=version, players=[None] * 10)


class Disk:
    """A stand-in for the data directory's signature and the index loader."""

    def __init__(self):
        self.version, self.calls, self.fail_next = 1, 0, None

    def signature(self):
        return (("player_matches_2627.parquet", self.version),)

    def load(self):
        self.calls += 1
        if self.fail_next:
            exc, self.fail_next = self.fail_next, None
            raise exc
        return fake_index(self.version), {"latest_match": f"v{self.version}"}


@pytest.fixture
def disk():
    return Disk()


@pytest.fixture
def refresher(disk):
    state = SimpleNamespace(index=fake_index(1), meta={"latest_match": "v1"})
    return Refresher(state, loaded=disk.signature(), loader=disk.load, signature=disk.signature)


def test_nothing_changed_nothing_reloads(refresher, disk):
    assert refresher.check() is False
    assert disk.calls == 0


def test_new_data_goes_live(refresher, disk):
    disk.version = 2
    assert refresher.check() is True
    assert refresher.state.index.version == 2
    assert refresher.state.meta["latest_match"] == "v2"
    assert refresher.check() is False          # and only once


def test_a_failed_rebuild_keeps_the_old_index_and_says_why(refresher, disk):
    # Between a WhoScored ingest and its xG rebuild, coverage is low and the
    # pipeline refuses the data.
    disk.version = 2
    disk.fail_next = DataQualityError("[quality] own xG covers only 82.0% of 2627 minutes.\nRun ...")
    assert refresher.check() is False
    assert refresher.state.index.version == 1
    assert refresher.state.meta["reload_error"] == \
        "DataQualityError: [quality] own xG covers only 82.0% of 2627 minutes."
    refresher.check()
    assert disk.calls == 1                     # same files: not retried


def test_the_next_change_retries_and_clears_the_error(refresher, disk):
    disk.version = 2
    disk.fail_next = DataQualityError("low coverage")
    refresher.check()
    disk.version = 3                           # the xG lands
    assert refresher.check() is True
    assert refresher.state.index.version == 3
    assert "reload_error" not in refresher.state.meta


def test_signature_tracks_the_files_the_api_reads(tmp_path):
    before = data_signature(tmp_path)
    write_parquet_atomic(pd.DataFrame({"a": [1]}), tmp_path / "player_matches_2627.parquet")
    after = data_signature(tmp_path)
    assert after != before and after[0][0] == "player_matches_2627.parquet"
    # Files the API doesn't read, and in-flight temp files, don't count.
    pd.DataFrame({"a": [1]}).to_parquet(tmp_path / "understat_join_2627.parquet")    # no longer read
    (tmp_path / ".player_matches_2627.parquet.tmp").write_bytes(b"partial")
    assert data_signature(tmp_path) == after
    write_parquet_atomic(pd.DataFrame({"a": [1]}), tmp_path / "xg_own_2627.parquet")    # the xG it reads
    assert data_signature(tmp_path) != after


def test_atomic_write_leaves_no_temp_file(tmp_path):
    path = tmp_path / "xg_own_2627.parquet"
    write_parquet_atomic(pd.DataFrame({"a": [1, 2]}), path)
    write_parquet_atomic(pd.DataFrame({"a": [3]}), path)
    assert pd.read_parquet(path)["a"].tolist() == [3]
    assert [p.name for p in tmp_path.iterdir()] == ["xg_own_2627.parquet"]
