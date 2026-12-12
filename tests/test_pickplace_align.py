"""Multi-cup alignment, yaw candidates and cup choice (`nagasim/core/pickplace.py`,
D1763-D1764). Geometry is synthetic; expected results are worked out by hand."""
import math

import pytest

from nagasim.core import handling
from nagasim.core.pickplace import (
    DEFAULT_YAW_OFFSETS, align, cup_order, spread_heading, yaw_candidates)
from nagasim.core.pickplace import Item, carrier_pockets

# Flow +x, exit at x = 1.0. A 2 x 3 tray: columns 0.1 m apart along the flow, rows 0.08 m
# across; a 2-cup tool with its cups 0.08 m apart across (tool y), so at yaw 0 it spans one
# column and at yaw 90 it cannot fit (0.08 against 0.1).
TRAY = handling.carrier_look({"carrier": {"shape": "tray", "slots": {
    "grid": {"rows": 2, "cols": 3, "pitch": [0.1, 0.08]}}}})["slots"]
TOOL = {"cups": {"offsets": [[0, -0.04], [0, 0.04]]}}
CUPS = handling.tool_cups(TOOL)


def _tray(yaw=0.0):
    return carrier_pockets("t", TRAY, 0.5, 0.0, yaw, 0.5)


def test_default_offsets_are_the_axes_the_diagonals_then_every_15():
    assert DEFAULT_YAW_OFFSETS[:8] == (0, 90, 180, 270, 45, 135, 225, 315)
    assert DEFAULT_YAW_OFFSETS[8:11] == (15, 30, 60)
    assert len(DEFAULT_YAW_OFFSETS) == 24 and len(set(DEFAULT_YAW_OFFSETS)) == 24


def test_two_cups_on_a_2x3_tray_take_the_downstream_column_at_yaw_0():
    a = align(CUPS, _tray(), yaw_candidates(current=0.0), tolerance=0.01)
    assert a.yaw == 0.0
    assert (a.x, a.y) == pytest.approx((0.6, 0.0))
    # Places are listed row by row: index 2 is (0.6, -0.04), index 5 is (0.6, 0.04).
    assert a.pairs == ((0, 2), (1, 5))
    assert a.rms == pytest.approx(0.0, abs=1e-12)


def test_a_45_degree_carrier_is_met_at_yaw_45_among_the_defaults():
    row = handling.layout_places({"row": {"count": 2, "pitch": 0.08}})
    pockets = carrier_pockets("r", row, 0.5, 0.0, 45.0, 0.5)
    cups = handling.tool_cups({"cups": {"row": {"count": 2, "pitch": 0.08}}})
    # Rotation from 0 in 7.5 degree bands: 0 | 15, 345 | 30, 330 | 45, 315 ...; 45 is listed
    # before 315 and fits, 225 fits too but turns further.
    a = align(cups, pockets, yaw_candidates(current=0.0), tolerance=0.005)
    assert a.yaw == 45.0
    assert (a.x, a.y) == pytest.approx((0.5, 0.0))


def test_least_rotation_keeps_the_current_yaw_on_symmetric_ties():
    # The tool is symmetric: yaw 0 and yaw 180 serve the same column equally well.
    assert align(CUPS, _tray(), yaw_candidates(current=180.0), 0.01).yaw == 180.0
    assert align(CUPS, _tray(), yaw_candidates(current=186.0), 0.01).yaw == 180.0
    # From 90 both turn 90 degrees: the listing order decides, 0 first.
    assert align(CUPS, _tray(), yaw_candidates(current=90.0), 0.01).yaw == 0.0


def test_yaw_candidates_order_and_user_offsets():
    assert yaw_candidates(base=10.0, offsets=[0, 180, -90], current=0.0) == (10.0, 280.0, 190.0)
    # Same 7.5 degree band (rotation 2 and 5): the listing order is kept, not the smaller turn.
    assert yaw_candidates(base=0.0, offsets=[5, 358], current=0.0) == (5.0, 358.0)
    assert yaw_candidates(base=0.0, offsets=[8, 5], current=0.0) == (5.0, 8.0)


def _pair(gap):
    return [Item("a", 0.6, 0.0, 0.4), Item("b", 0.6 - gap, 0.0, 0.4 + gap)]


def test_tolerance_rejects_a_near_miss():
    cups = handling.tool_cups({"cups": {"row": {"count": 2, "pitch": 0.1}}})
    assert align(cups, _pair(0.125), [0.0], tolerance=0.018) is None
    hit = align(cups, _pair(0.115), [0.0], tolerance=0.018)
    # One cup sits on its target, the other 0.015 off: rms = 0.015 / sqrt(2).
    assert hit.rms == pytest.approx(0.015 / math.sqrt(2))


def test_gates_on_pairs_and_poses():
    cups = handling.tool_cups({"cups": {"row": {"count": 2, "pitch": 0.1}}})
    targets = _pair(0.1)
    assert align(cups, targets, [0.0], 0.01, accept_pair=lambda cup, t: t != 1) is None
    assert align(cups, targets, [0.0], 0.01, accept_pose=lambda x, y, yaw: x < 0.5) is None
    assert align(cups, targets, [0.0], 0.01, accept_pose=lambda x, y, yaw: x > 0.5) is not None
    assert align(cups, targets[:1], [0.0], 0.01) is None          # fewer targets than cups


def test_axis_bias_comes_before_downstream():
    cups = handling.tool_cups({"cups": {"row": {"count": 2, "pitch": 0.1}}})
    low = [Item("l0", 0.6, -0.1, 0.4), Item("l1", 0.5, -0.1, 0.5)]
    high = [Item("h0", 0.6, 0.1, 0.4), Item("h1", 0.5, 0.1, 0.5)]
    assert align(cups, low + high, [0.0], 0.01).pairs == ((0, 1), (1, 0))
    got = align(cups, low + high, [0.0], 0.01, bias=("y", False))     # high y first
    assert got.pairs == ((0, 3), (1, 2))
    # The bias wins over a further-downstream pair.
    ahead = [Item("l0", 0.7, -0.1, 0.3), Item("l1", 0.6, -0.1, 0.4)]
    assert align(cups, ahead + high, [0.0], 0.01, bias=("y", False)).pairs == ((0, 3), (1, 2))
    assert align(cups, ahead + high, [0.0], 0.01).pairs == ((0, 1), (1, 0))


def test_tcp_shifts_the_commanded_point():
    cups = handling.tool_cups({"cups": {"row": {"count": 2, "pitch": 0.1}}})
    a = align(cups, _pair(0.1), [0.0], 0.01, tcp=(0.0, 0.02))
    assert (a.x, a.y) == pytest.approx((0.55, 0.02))


# A row of three cups 0.1 m apart; the first pick goes on (0, 0).
ROW3 = handling.tool_cups({"cups": {"row": {"count": 3, "pitch": 0.1}}})


@pytest.mark.parametrize("free,nxt,expected", [
    # next at +0.25: cup 0 on the target leaves cup 2 at 0.2 (0.05 off), cup 1 leaves cup 2 at
    # 0.1 (0.15 off), cup 2 leaves cup 1 at -0.1 (0.35 off).
    ((0, 1, 2), (0.25, 0.0), (0, 1, 2)),
    ((0, 1, 2), (-0.25, 0.0), (2, 1, 0)),
    # Cup 0 busy: cup 1 leaves cup 2 at 0.1 (0.15 off); cup 2 leaves only cup 1 at -0.1.
    ((1, 2), (0.25, 0.0), (1, 2)),
    ((0, 1, 2), None, (0, 1, 2)),          # nothing next: the free order
    ((1,), (0.25, 0.0), (1,)),             # one free cup: no choice
])
def test_lookahead_cup_choice(free, nxt, expected):
    assert cup_order(ROW3, free, (0.0, 0.0), nxt, yaw=0.0) == expected


def test_lookahead_at_a_yaw_and_a_fixed_order():
    # At yaw 90 the row lies along world y: cup 0 at -0.1 y, cup 2 at +0.1 y.
    assert cup_order(ROW3, (0, 1, 2), (0.0, 0.0), (0.0, 0.25), yaw=90.0) == (0, 1, 2)
    assert cup_order(ROW3, (0, 2), (0.0, 0.0), (0.25, 0.0), order=[2, 1, 0]) == (2, 0)


def test_spread_heading_points_downstream_along_the_farthest_pair():
    pts = [Item("a", 0.0, 0.0, 0.5), Item("b", 0.1, 0.1, 0.4), Item("c", 0.3, 0.3, 0.2)]
    assert spread_heading(pts) == pytest.approx(45.0)
    assert spread_heading(list(reversed(pts))) == pytest.approx(45.0)
    assert spread_heading(pts[:1]) is None
