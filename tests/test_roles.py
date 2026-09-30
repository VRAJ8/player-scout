"""resolve_roles: the window decides, history breaks near-ties, codes map."""
import pandas as pd
import pytest

from scout.features_events import resolve_roles
from scout.quality import DataQualityError


def history(*blocks: tuple[str, int]) -> pd.DataFrame:
    """One player's matches, oldest first: history(("MC", 20), ("DMC", 12))."""
    positions = [code for code, n in blocks for _ in range(n)]
    return pd.DataFrame({"player_id": 1, "position": positions})


def role(*blocks, last_n=15) -> str:
    return resolve_roles(history(*blocks), last_n).loc[1]


def test_clear_window_majority_beats_career():
    # Rice: a career mostly at MC, then 12 of his last 15 at DMC. He's a DM.
    assert role(("MC", 21), ("MC", 3), ("DMC", 12)) == "DM"


def test_near_tie_goes_to_career_among_the_tied_roles():
    # 7 DMC vs 6 MC in the window (+2 subs); DMC dominates his career.
    assert role(("DMC", 13), ("MC", 6), ("Sub", 2), ("DMC", 7)) == "DM"
    # Same window, but a career at MC.
    assert role(("MC", 20), ("MC", 6), ("Sub", 2), ("DMC", 7)) == "CM"


def test_career_tiebreak_never_picks_a_role_outside_the_tie():
    # Split DM/CM now, a winger three seasons ago: not a winger.
    assert role(("AML", 60), ("DMC", 7), ("MC", 6), ("Sub", 2)) in {"DM", "CM"}


def test_one_new_start_cannot_flip_a_near_tie():
    base = [("DMC", 30), ("DMC", 7), ("MC", 6), ("Sub", 2)]
    assert role(*base) == role(*base, ("MC", 1)) == "DM"


def test_starts_count_by_role_group_not_raw_code():
    # 5 DL + 5 DR + 5 DC: raw modal code would be arbitrary; it's 10 FB to 5 CB.
    assert role(("DL", 5), ("DR", 5), ("DC", 5)) == "FB"


def test_substitute_appearances_are_ignored():
    assert role(("Sub", 14), ("AMC", 1)) == "AM"


def test_no_starts_in_window_uses_career():
    assert role(("DC", 20), ("Sub", 15)) == "CB"


def test_wide_forwards_are_wingers():
    # FWL/FWR were unmapped until Sept 2026: Kvaratskhelia had no role and
    # silently left the index.
    assert role(("FWL", 9), ("FW", 2)) == "W"
    assert role(("FWR", 8)) == "W"


def test_unknown_position_code_stops_the_pipeline():
    with pytest.raises(DataQualityError, match="XYZ"):
        role(("MC", 5), ("XYZ", 1))
