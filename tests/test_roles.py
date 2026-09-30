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


# --- second roles ------------------------------------------------------------

from scout.features_events import role_memberships  # noqa: E402


def members(*blocks, primary):
    df = history(*blocks)
    return role_memberships(df, 15, pd.Series({1: primary})).loc[1]


def test_a_real_share_of_starts_is_a_second_role():
    # Pedri: 7 DMC and 6 MC in the window.
    assert members(("MC", 6), ("Sub", 2), ("DMC", 7), primary="DM") == {"DM": 7, "CM": 6}


def test_the_odd_start_elsewhere_is_not():
    # Rice: 12 DMC, 3 MC -- 20% of his starts.
    assert members(("MC", 3), ("DMC", 12), primary="DM") == {"DM": 12}


def test_a_second_role_needs_three_starts():
    # 2 of 5 starts is 40%, but only two matches.
    assert members(("Sub", 10), ("MC", 3), ("DMC", 2), primary="CM") == {"CM": 3}


def test_main_role_comes_first_even_with_fewer_starts():
    # Güler: 2 CM starts is his main role (the career tie-break), 3 W and 3 WM.
    m = members(("MC", 2), ("AMC", 2), ("AML", 3), ("ML", 3), ("Sub", 5), primary="CM")
    assert list(m) == ["CM", "W", "WM"]


def test_tied_second_roles_have_one_order_everywhere():
    # Same starts, opposite order in the data: the result mustn't depend on it
    # (an unstable sort gave W, WM on macOS and WM, W on Linux CI).
    a = members(("AML", 3), ("ML", 3), ("MC", 4), ("Sub", 5), primary="CM")
    b = members(("ML", 3), ("AML", 3), ("MC", 4), ("Sub", 5), primary="CM")
    assert list(a) == list(b) == ["CM", "W", "WM"]
