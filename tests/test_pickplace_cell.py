"""The robot cell's pure readers and clock (`nagasim/core/pickplace.py`, D1777-D1781).
Values are synthetic and worked out by hand."""
import math

import pytest

from nagasim.core import pickplace as cell

TABLE = {"name": "t", "at_override": 1.0, "rows": [
    ["ptp", "empty", 100, 0.2], ["ptp", "empty", 1000, 2.0],
    ["ptp", "loaded", 100, 0.3], ["ptp", "loaded", 1000, 3.0],
    ["lift", "empty", 10, 0.05], ["lift", "empty", 100, 0.5],
    ["lift", "loaded", 10, 0.1], ["lift", "loaded", 100, 1.0]]}


def test_an_area_reads_its_search_stretch_and_its_limit():
    a = cell.read_area({"belt": "in", "from": 0.4, "length": 0.6, "width": 0.3,
                        "search": {"start": -0.1, "length": 0.8}})
    assert (a.start, a.end, a.window) == (0.4, pytest.approx(1.0), (pytest.approx(0.3), pytest.approx(1.1)))
    assert a.across(0.15) and not a.across(0.16)
    plain = cell.read_area({"belt": "in", "length": 1.0, "width": 0.2})
    assert plain.window == (0.0, 1.0)
    for bad in ({"belt": "in", "length": 0, "width": 1}, {"belt": "", "length": 1, "width": 1},
                {"belt": "in", "length": 1, "width": 1, "search": {"start": -1}},
                {"belt": "in", "length": 1, "width": 1, "colour": "red"}):
        with pytest.raises(ValueError):
            cell.read_area(bad)


def test_moves_plan_and_their_defaults():
    m = cell.read_moves({"lift": 0.03})
    assert (m.lift, m.multi_pick_lift, m.on_limit) == (0.03, 0.03, "drop")
    assert cell.read_moves({"pick_angles": [0, 90]}).pick_angles == (0.0, 90.0)
    with pytest.raises(ValueError):
        cell.read_moves({"on_limit": "retry"})
    assert cell.read_plan("plan_first", {"count": 2, "type": "A"}) == cell.Plan("plan_first", 2, "A")
    with pytest.raises(ValueError):
        cell.read_plan("match_first", {})


def test_the_table_clock_splits_a_move_and_reads_each_sequence_override():
    """Hover 0.5 m empty: 1.0 s; loaded at the place override 0.5 (linear): 1.5 / 0.5 = 3.0 s;
    a 0.05 m lift loaded: 0.5 s; a turn of 90 degrees at 45 deg/s outlasts a short hover."""
    c = cell.read_clock({"table": TABLE, "override_place": 0.5, "yaw_speed": 45.0})
    assert c.hover(0.5, 0.0, False, "pick") == pytest.approx(1.0)
    assert c.hover(0.5, 0.0, True, "place") == pytest.approx(3.0)
    assert c.vertical(-0.05, True, "pick") == pytest.approx(0.5)
    assert c.hover(0.1, 90.0, False, "pick") == pytest.approx(2.0)


def test_the_profile_clock_is_the_robots_trapezoid():
    """1 m/s, 2 m/s2: 1 m takes 1 / 1 + 1 / 2 = 1.5 s; 0.25 m (under v2 / a = 0.5) is
    triangular, 2 sqrt(0.25 / 2)."""
    robot = type("R", (), {"tcp_speed": 1.0, "tcp_accel": 2.0})()
    c = cell.read_clock({}, robot)
    assert c.hover(1.0, 0.0, False, "pick") == pytest.approx(1.5)
    assert c.vertical(0.25, False, "pick") == pytest.approx(2 * math.sqrt(0.125))
    with pytest.raises(ValueError, match="tcp_speed"):
        cell.read_clock({}, None)
    with pytest.raises(ValueError, match="loaded"):
        cell.read_clock({"table": {"rows": [r for r in TABLE["rows"] if r[1] == "empty"]}})


def test_a_move_path_credits_each_blended_corner():
    """A vertical leg h with a quarter arc of radius h at each end: 2 h - 2 (2 h - pi h / 2)
    = (pi - 3) h; a move adds its hover and tracking at length."""
    assert cell.vertical_path(0.1) == pytest.approx(0.1 * (math.pi - 3))
    assert cell.move_path(0.5, 0.05, 0.02, 0.05) == pytest.approx(0.52 + 0.1 * (math.pi - 3))
