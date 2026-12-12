"""One meeting-time solver for any move-time function and any target path
(`nagasim.core.robotics.intercept.meet`), catalogue port wave 1 task 3
(docs/design/catalog-port.md, "Intercept"). Hand values in each test's comment.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from robotcases import gantry_robot

from nagasim.core.motion import move_time
from nagasim.core.robotics import intercept
from nagasim.core.robotics.moves import BeltLine, intercept_ptp


def _constant(v):
    """A move at constant speed *v*, no acceleration."""
    return lambda start, end: float(np.linalg.norm(np.asarray(end) - np.asarray(start))) / v


@pytest.mark.parametrize("d0, v_r, v_b", [(1.0, 2.0, 0.5), (0.3, 1.5, 1.2), (2.0, 1.0, 0.0)])
def test_a_collinear_chase_meets_at_the_closed_form(d0, v_r, v_b):
    # the target starts d0 ahead and runs away along +x: d0 + v_b t = v_r t -> t = d0 / (v_r - v_b)
    path = intercept.on_track(intercept.line_track([d0, 0, 0], [1, 0, 0]), 0.0, v_b)
    got = intercept.meet(_constant(v_r), np.zeros(3), path)
    assert got.t == pytest.approx(d0 / (v_r - v_b), abs=1e-6)
    assert np.allclose(got.target, [d0 * v_r / (v_r - v_b), 0, 0], atol=1e-5)
    assert got.seconds <= got.t + 1e-12


def test_a_belt_half_as_fast_as_the_arm_converges():
    # v_b = v_r / 2: a 4-step fixed point t <- (d0 + v_b t) / v_r from t = 0 is still 1/16 short;
    # the bracket meets t = 2 d0 / v_r = 2.0 to the bisection's 1e-6
    path = intercept.on_track(intercept.line_track([1.0, 0, 0], [1, 0, 0]), 0.0, 0.5)
    got = intercept.meet(_constant(1.0), np.zeros(3), path)
    assert got.t == pytest.approx(2.0, abs=1e-6)


def test_no_meeting_before_the_window_end_is_none():
    # 1 m ahead, running away at the robot's own speed: never; at 0.5 m/s it takes
    # t = 2 s, after a window ending at 1.5 s
    away = intercept.on_track(intercept.line_track([1.0, 0, 0], [1, 0, 0]), 0.0, 1.0)
    assert intercept.meet(_constant(1.0), np.zeros(3), away, t_max=10.0) is None
    slow = intercept.on_track(intercept.line_track([1.0, 0, 0], [1, 0, 0]), 0.0, 0.5)
    assert intercept.meet(_constant(1.0), np.zeros(3), slow, t_max=1.5) is None
    assert intercept.meet(_constant(1.0), np.zeros(3), slow, t_max=2.5).t == pytest.approx(2.0, abs=1e-6)


def test_an_unreachable_target_is_not_met_until_it_is_reachable():
    # move_time None: out of reach. Reachable from x = 2 on: the target, from x = 1 at 1 m/s,
    # is there at t = 1, and a 3 m/s move takes 2/3 s <= 1
    path = intercept.on_track(intercept.line_track([1.0, 0, 0], [1, 0, 0]), 0.0, 1.0)
    fast = _constant(3.0)
    got = intercept.meet(lambda s, e: fast(s, e) if e[0] >= 2.0 else None, np.zeros(3), path)
    assert got.t == pytest.approx(1.0, abs=1e-6)


def test_a_curved_belt_keeps_the_lateral_offset_normal_to_the_track():
    # a quarter circle of radius 2 about (0, 0, 0.5), counter-clockwise from angle 0, the item
    # 0.3 m left of the track's line: left of a counter-clockwise turn is the centre side,
    # so the item rides at radius 1.7
    track = intercept.arc_track([0, 0, 0.5], 2.0, 0.0, turn=1)
    path = intercept.on_track(track, 0.0, 0.4, lateral=0.3)
    for t in (0.0, 1.0, 3.7):
        point, tangent = track(0.4 * t)
        offset = path(t) - point
        assert np.linalg.norm(offset) == pytest.approx(0.3, abs=1e-12)
        assert float(offset @ tangent) == pytest.approx(0.0, abs=1e-12)
        assert np.linalg.norm(path(t) - [0, 0, 0.5]) == pytest.approx(1.7, abs=1e-12)
    # clockwise: the left side is outward, radius 2.3; s = pi m along is angle -pi/2
    cw = intercept.on_track(intercept.arc_track([0, 0, 0], 2.0, 0.0, turn=-1), 0.0, 1.0, lateral=0.3)
    assert np.allclose(cw(math.pi), [0, -2.3, 0], atol=1e-12)


def test_a_curved_belt_meeting_is_on_the_item():
    # robot at the centre of the arc: every point of the item's circle (radius 1.7) is 1.7 m
    # away, so a 1 m/s move meets it at t = 1.7 wherever it is
    path = intercept.on_track(intercept.arc_track([0, 0, 0], 2.0, 0.0), 0.0, 0.4, lateral=0.3)
    got = intercept.meet(_constant(1.0), np.zeros(3), path)
    assert got.t == pytest.approx(1.7, abs=1e-6)
    assert np.allclose(got.target, path(got.t), atol=1e-12)


def _gantry_clock(start, end):
    # at z = 2.5 the gantry moves x and y only, both 1 m/s at 2 m/s^2 (tests/robotcases.py), and
    # they finish together: the longer axis sets the time; its TCP is the joint vector
    assert end[2] == 2.5
    return max(move_time(abs(float(end[i]) - float(start[i])), 1.0, 2.0) for i in (0, 1))


@pytest.mark.parametrize("origin, direction, speed", [
    ([1.0, 0, 2.5], [0, 1, 0], 0.2),
    ([0.5, 0, 2.5], [1, 0, 0], 0.5),
    ([0.8, 0.4, 2.5], [0.6, 0.8, 0], 0.3),
])
def test_meet_agrees_with_intercept_ptp_on_the_gantry(origin, direction, speed):
    belt = BeltLine(np.array(origin, float), np.array(direction, float), speed, 0.0)
    old = intercept_ptp(gantry_robot(), np.eye(4), np.zeros(3), belt)
    new = intercept.meet(_gantry_clock, np.zeros(3),
                         intercept.on_track(intercept.line_track(origin, direction), 0.0, speed))
    assert new.t == pytest.approx(old.t, abs=2e-6)
    assert np.allclose(new.target, old.point, atol=2e-6)
