"""The static bundle for the web app, and the fixture its engine is tested on."""
import json
import math

import pytest

from scout.engine_fixture import PATH, build, synthetic_index
from scout.site_export import SUMMARY, bundle, expected
from scout.search import search


def close(a, b, path="") -> list[str]:
    """Differences between two JSON documents; floats within 1e-6.

    Floats can differ in the last bits between macOS and Linux BLAS, and the
    fixture's similarities are rounded to 6 dp.
    """
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return [f"{path}: keys {sorted(a.keys() ^ b.keys())}"]
        return [d for k in a for d in close(a[k], b[k], f"{path}.{k}")]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} vs {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in close(x, y, f"{path}[{i}]")]
    if isinstance(a, float) or isinstance(b, float):
        ok = a is not None and b is not None and math.isclose(a, b, abs_tol=1e-6)
        return [] if ok else [f"{path}: {a} vs {b}"]
    return [] if a == b else [f"{path}: {a!r} vs {b!r}"]


def test_engine_fixture_is_current():
    # A change to the search must regenerate the fixture, and with it the
    # web engine's tests: python -m scout.engine_fixture
    committed = json.loads(PATH.read_text())
    diffs = close(build(), committed)
    assert not diffs, f"{len(diffs)} differences, e.g. {diffs[:3]}"


@pytest.fixture(scope="module")
def data():
    index = synthetic_index()
    return index, bundle(index, {"players": len(index.players)})


def test_bundle_is_valid_json_without_nan(data):
    _, b = data
    json.dumps(b, allow_nan=False)


def test_bundle_holds_derived_fields_only(data):
    # Summaries, within-role percentiles, style vectors, map positions --
    # nothing else leaves the machine.
    _, b = data
    allowed = set(SUMMARY) | {"roles", "pct", "xy"}
    for p in b["players"]:
        assert set(p) <= allowed, set(p) - allowed


def test_a_vector_per_role_row_main_role_first(data):
    index, b = data
    assert len(b["vectors"]) == len(index.frame)
    first = {}
    for pid, group, weight, primary, vec in b["vectors"]:
        first.setdefault(pid, primary)
        assert len(vec) == len(index.feature_cols) and 0 < weight <= 1
    assert all(first.values())                  # each player's first row is his main role
    multi = [p for p in b["players"] if len(p["roles"]) > 1]
    assert multi and all(p["roles"][0] == p["role"] for p in multi)


def test_expected_matches_search(data):
    index, b = data
    pid = b["players"][0]["player_id"]
    [e] = expected(index, [pid], [{"set_pieces": 40}], n=5)
    found = search(index, pid, n=5, set_pieces=40)
    assert e["ids"] == found.results["player_id"].tolist()
    assert e["filters"] == found.filters and e["empty_reason"] == found.empty_reason
