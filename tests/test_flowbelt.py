"""The flow belt (catalogue port wave 2, D1765-D1774): odometer, item poses, window crossings
as events re-planned on a speed change, chain-pitch spawning, lanes. Every expected value is
worked out by hand in the test's docstring; the data is synthetic."""
import math

import numpy as np
import pytest
import simpy

from nagasim.core.conveyor_path import Pose
from nagasim.core.flowbelt import (Belt, Odometer, Track, check_lanes, lane_draw, lane_times)
from nagasim.core.robotics.intercept import on_track


def run_to(env, t):
    env.run(until=t)


# -- odometer ----------------------------------------------------------------------------------

def test_an_item_abscissa_after_a_stop_and_restart_equals_the_integral():
    """Speed 2 on [0, 3), stopped on [3, 5), 1.5 after. An item that entered at t = 1 at 0.5:
    s(7) = 0.5 + integral of v over [1, 7] = 0.5 + 2*2 + 0*2 + 1.5*2 = 7.5."""
    odo = Odometer(0.0, 2.0)
    odo.set_speed(3.0, 0.0)
    odo.set_speed(5.0, 1.5)
    offset = 0.5 - odo.travel(1.0)
    assert offset + odo.travel(7.0) == pytest.approx(7.5)
    assert odo.travel(4.0) == pytest.approx(6.0)            # stopped: no travel
    assert odo.time_of(9.0, 5.0) == pytest.approx(7.0)      # S = 6 at 5, 3 more at 1.5


def test_odometer_replays_recorded_rows_passing_over_an_earlier_one_d1934():
    """The 3D view and the hosted page read a recorded belt with the run's own odometer."""
    odo = Odometer(1.0, 2.0)
    odo.replay(3.0, 0.0)
    odo.replay(2.0, 5.0)                                     # before the last change: passed over
    odo.replay(5.0, 1.0)
    assert odo.start == 1.0
    assert odo.travel(4.0) == pytest.approx(4.0)
    assert odo.travel(6.0) == pytest.approx(5.0)


def test_odometer_refuses_a_negative_speed_and_a_change_in_the_past():
    odo = Odometer(0.0, 1.0)
    with pytest.raises(ValueError):
        odo.set_speed(1.0, -1.0)
    odo.set_speed(2.0, 0.5)
    with pytest.raises(ValueError):
        odo.set_speed(1.0, 2.0)
    assert odo.set_speed(3.0, 0.5) is False                  # same speed: no change
    assert odo.time_of(10.0, 3.0) == pytest.approx(3.0 + (10.0 - 2.5) / 0.5)
    odo.set_speed(4.0, 0.0)
    assert odo.time_of(10.0, 4.0) is None                   # stopped short of it


# -- track ---------------------------------------------------------------------------------------

def test_track_point_heading_and_lateral_on_a_straight_then_a_left_arc():
    """From (0, 0) heading east: 2 m straight, then a left quarter of radius 1. Left on screen
    is north, y negative (y points south): the arc's centre is (2, -1), its end (3, -1) heading
    -90. Half a metre to the left at s = 1 is (1, -0.5)."""
    track = Track([{"straight": 2}, {"arc": {"radius": 1, "angle": 90, "turn": "left"}}])
    assert track.length == pytest.approx(2 + math.pi / 2)
    x, y = track.track_point(2 + math.pi / 2)
    assert (x, y) == (pytest.approx(3.0), pytest.approx(-1.0))
    assert track.heading(2 + math.pi / 2) == pytest.approx(-90.0)
    p = track.pose(1.0, lateral=0.5)
    assert (p.x, p.y) == (pytest.approx(1.0), pytest.approx(-0.5))
    # on the arc the offset turns with the track: at its end, left of a north heading is west
    q = track.pose(2 + math.pi / 2, lateral=0.25)
    assert (q.x, q.y) == (pytest.approx(2.75), pytest.approx(-1.0))
    # past the end it runs on straight
    assert track.track_point(2 + math.pi / 2 + 1) == (pytest.approx(3.0), pytest.approx(-2.0))


def test_a_track_in_the_belts_unit_and_its_intercept_path_agree():
    """A belt in millimetres (factor 0.001): 1000 mm straight is 1 m on the floor. The
    intercept path (Z up, y north, metres: its lateral offset too) at t is the floor pose with
    y negated."""
    track = Track([{"straight": 1000}, {"arc": {"radius": 500, "angle": 90, "turn": "right"}}],
                  start=Pose(1.0, 2.0, 0.0), factor=0.001)
    assert track.length == pytest.approx(1000 + 250 * math.pi)
    path = on_track(track.as_track(), 900.0, 100.0, lateral=0.04)
    for t in (0.0, 1.0, 3.0):
        floor = track.pose(900.0 + 100.0 * t, lateral=40.0)
        assert np.allclose(path(t), [floor.x, -floor.y, 0.0])


# -- belt events -----------------------------------------------------------------------------------

def test_a_window_entry_time_after_a_speed_change():
    """Speed 0.5, an item at 0 at t = 0, a window from 3: due at 6. At t = 2 (S = 1) the
    belt goes to 2: the 2 left take 1 more, so it enters at 3 and leaves the window [3, 4)
    at 3.5."""
    env = simpy.Environment()
    belt = Belt(env, length=10.0, speed=0.5)
    seen = []
    belt.add_window(3.0, 4.0, on_enter=lambda i, t: seen.append(("in", t)),
                    on_exit=lambda i, t: seen.append(("out", t)))
    belt.enter("a")
    env.timeout(2.0).callbacks.append(lambda _e: belt.set_speed(env.now, 2.0))
    run_to(env, 5.0)
    assert seen == [("in", pytest.approx(3.0)), ("out", pytest.approx(3.5))]


def test_a_stopped_belt_holds_its_crossings_until_it_restarts():
    """Speed 1, item at 0, end at 5. Stopped on [2, 6): it falls off at 5 + 4 = 9."""
    env = simpy.Environment()
    off = []
    belt = Belt(env, length=5.0, speed=1.0, on_end=lambda item: off.append(env.now))
    belt.enter("a")
    belt.set_speed(2.0, 0.0)
    belt.set_speed(6.0, 1.0)
    run_to(env, 20.0)
    assert off == [pytest.approx(9.0)]
    assert belt.fell_off == 1 and belt.items == []


def test_pitch_holds_when_the_belt_slows():
    """Pitch 0.4 at 0.8: a carrier every 0.5 (0, 0.5, 1.0). At 1.2 (S = 0.96) the belt slows
    to 0.2: the next at S = 1.2 comes at 1.2 + 0.24 / 0.2 = 2.4, the one after at 4.4. On the
    belt they stay 0.4 apart."""
    env = simpy.Environment()
    belt = Belt(env, length=20.0, speed=0.8)
    spawned = []
    belt.set_pitch(0.4, lambda: (spawned.append(env.now), belt.enter(len(spawned))))
    belt.set_speed(1.2, 0.2)
    run_to(env, 5.0)
    assert spawned == pytest.approx([0.0, 0.5, 1.0, 2.4, 4.4])
    s = sorted(belt.s(i) for i in belt.items)
    assert np.allclose(np.diff(s), 0.4)


def test_items_fall_off_the_end_and_a_taken_item_drops_its_crossings():
    """Length 2 at speed 1: an item entering at 0 falls off at 2. One taken at 1 never reaches
    the window [1.5, 1.8) nor the end."""
    env = simpy.Environment()
    off, inside = [], []
    belt = Belt(env, length=2.0, speed=1.0, on_end=lambda item: off.append((item.entity, env.now)))
    belt.add_window(1.5, 1.8, on_enter=lambda i, t: inside.append(i.entity))
    belt.enter("kept")
    taken = belt.enter("taken", lateral=0.1, yaw=30)
    env.timeout(1.0).callbacks.append(lambda _e: belt.remove(taken))
    run_to(env, 10.0)
    assert off == [("kept", pytest.approx(2.0))]
    assert inside == ["kept"]
    assert (belt.entered, belt.fell_off, belt.taken) == (2, 1, 1)


def test_an_item_entering_inside_a_window_is_in_it_at_once():
    env = simpy.Environment()
    belt = Belt(env, length=4.0, speed=1.0)
    window = belt.add_window(0.0, 1.0)
    item = belt.enter("a", along=0.5)
    assert window.items == [item]
    run_to(env, 0.6)
    assert window.items == []


def test_pose_of_an_item_on_the_belt():
    """Speed 0.25 on a straight east belt from (1, 1): at t = 4 an item entered at 0 with
    along 0.5, lateral 0.2 and yaw 15 is at s = 1.5, (2.5, 0.8), heading 15."""
    env = simpy.Environment()
    belt = Belt(env, length=3.0, speed=0.25, track=Track([{"straight": 3}], start=Pose(1, 1, 0)))
    item = belt.enter("a", along=0.5, lateral=0.2, yaw=15)
    run_to(env, 4.0)
    p = belt.pose(item)
    assert (p.x, p.y, p.heading) == (pytest.approx(2.5), pytest.approx(0.8), pytest.approx(15))
    assert belt.between(1.0, 2.0) == [item]


# -- lanes ---------------------------------------------------------------------------------------

def test_lane_arrivals_reproduce_a_cyclic_pattern():
    """Intervals 0.3, 0.1, 0.6 from 0.2 up to 3: 0.2, 0.5, 0.6, 1.2, 1.5, 1.6, 2.2, 2.5, 2.6."""
    assert list(lane_times([0.3, 0.1, 0.6], start=0.2, end=3.0)) == pytest.approx(
        [0.2, 0.5, 0.6, 1.2, 1.5, 1.6, 2.2, 2.5, 2.6])


def test_seeded_jitter_is_reproducible_and_missing_does_not_move_the_other_draws():
    lane = {"lateral": 0.3, "intervals": [1], "jitter": {"along": 0.01, "lateral": 0.02, "yaw": 4},
            "score": {"mean": 0.7, "sd": 0.2}}
    draw = lambda ln, seed: [lane_draw(np.random.default_rng(seed), ln) for _ in range(1)][0]
    first, again = draw(lane, 11), draw(lane, 11)
    assert first == again
    assert abs(first["along"]) <= 0.01 and abs(first["lateral"] - 0.3) <= 0.02
    assert abs(first["yaw"]) <= 4 and 0 <= first["score"] <= 1
    rng_a, rng_b = np.random.default_rng(5), np.random.default_rng(5)
    plain = [lane_draw(rng_a, lane) for _ in range(20)]
    sparse = [lane_draw(rng_b, {**lane, "missing": 0.5}) for _ in range(20)]
    assert any(d is None for d in sparse)
    assert all(d is None or d == p for d, p in zip(sparse, plain))
    assert lane_draw(None, lane, deterministic=True) == {
        "along": 0.0, "lateral": 0.3, "yaw": 0.0, "score": 0.7}


def test_check_lanes_names_each_fault():
    assert check_lanes([{"lateral": 0, "intervals": [0.6]}]) == []
    faults = check_lanes([{"intervals": [0, 0], "missing": 1, "colour": "x",
                           "jitter": {"along": -1}, "score": {"mean": 1}}])
    assert len(faults) == 5
    assert check_lanes([]) and check_lanes("x")
