"""Line control and the pick-and-place KPIs (catalogue port wave 4, D1790-D1796): the pure
arbitration, readers and KPI functions, and the rules on bare belts. Every expected value is
worked out by hand in the test's docstring; the data is synthetic."""
import math

import pytest
import simpy

from nagasim.core.flowbelt import Belt
from nagasim.core.linecontrol import (IDLE, Line, Request, arbitrate, carrier_state, fill_ratio,
                                      read_control, third_fraction, wire_control)
from nagasim.core.pickplace import belt_kpis, cell_kpis, zone_counts


# -- pure ------------------------------------------------------------------------------------

def test_arbitration_picks_the_stop_then_the_lowest_then_nominal():
    """A stop wins even when its own value is not the lowest; without it the lowest active
    value wins, an inactive request is ignored whatever its value, and with none active the
    line runs at nominal (1)."""
    slow, fast, off = Request(0.6, True), Request(1.1, True), Request(0.2, False)
    stop = Request(0.9, True, stop=True)
    assert arbitrate([fast, slow, stop, off]) == 0.0
    assert arbitrate([fast, slow, Request(0.9, False, stop=True), off]) == 0.6
    assert arbitrate([fast, off]) == 1.1
    assert arbitrate([off]) == 1.0 and arbitrate([]) == 1.0


def test_fill_and_carrier_state():
    """Three pockets of capacity 1, 1 and 2: 2 products of 4 is half full and partial; all at
    capacity is full; none is empty; a carrier of no pockets reads full."""
    assert fill_ratio([1, 0, 1], [1, 1, 2]) == 0.5
    assert carrier_state([1, 0, 1], [1, 1, 2]) == "partial"
    assert carrier_state([1, 1, 2], [1, 1, 2]) == "full"
    assert carrier_state([0, 0, 0], [1, 1, 2]) == "empty"
    assert fill_ratio([], []) == 1.0


@pytest.mark.parametrize("along, expected", [(1.0, 1.1), (1.29, 1.1), (1.3, 1.0), (1.59, 1.0),
                                             (1.6, 0.9), (1.9, 0.9), (0.5, 1.1), (2.5, 0.9)])
def test_the_drop_point_third_asks_more_nominal_or_less(along, expected):
    """An area from 1.0 m, 0.9 m long, a = 0.1: thirds [1.0, 1.3), [1.3, 1.6), [1.6, 1.9];
    a drop outside counts in the nearer third."""
    assert third_fraction(along, 1.0, 0.9, 0.1) == pytest.approx(expected)


def test_read_control_reads_every_rule_and_refuses_what_it_cannot_read():
    control = read_control({"linked": ["next"], "reject": "BAD", "rules": [
        {"rule": "fill", "at": 1, "length": 0.5, "below": 0.75, "speed": 0.5},
        {"rule": "fill", "at": 2, "length": 0.5, "below": 1, "stop": True, "belt": "next"},
        {"rule": "crowd", "at": 3, "length": 0.2, "above": 4, "speed": 0.7},
        {"rule": "stop", "at": 3.5, "length": 0.1},
        {"rule": "missed", "interval": 30, "above": 5, "speed": 0.6}]})
    assert control.linked == ("next",) and control.reject == "BAD"
    kinds = [(r.kind, r.stop) for r in control.rules]
    assert kinds == [("fill", False), ("fill", True), ("crowd", False), ("stop", True),
                     ("missed", False)]
    assert control.rules[1].belt == "next" and control.rules[4].interval == 30
    assert read_control({}) is None
    for bad in ({"rules": [{"rule": "fill", "at": 1, "length": 1, "below": 0.5}]},      # no speed
                {"rules": [{"rule": "fill", "at": 1, "length": 1, "below": 0.5, "speed": 0}]},
                {"rules": [{"rule": "fill", "at": 1, "length": 1, "below": 1.5, "speed": 0.5}]},
                {"rules": [{"rule": "crowd", "at": 1, "length": 1, "above": 1.5, "speed": 0.5}]},
                {"rules": [{"rule": "stop", "at": 1, "length": 1, "speed": 0.5}]},
                {"rules": [{"rule": "missed", "above": 1, "speed": 0.5}]},          # no interval
                {"rules": [{"rule": "slow"}]}, {"linked": "next"}, {"bogus": 1}):
        with pytest.raises(ValueError):
            read_control(bad)


def test_manoeuvres_per_minute_from_a_hand_trace():
    """Seconds model. First move at t = 10; three cycles of 2, 3 and 2.5 s end at 12, 15 and
    17.5, with picks between; the run ends at 70: 3 cycles over (70 - 10) s = 1 min, so 3 a
    minute, at most 60 / 2 = 30 and at least 60 / 3 = 20. Paths per cycle (every move since
    the previous emptying place): 0.3 + 0.5, 0.2 + 0.4, 0.6 = 0.8, 0.6, 0.6."""
    log = [{"t": 11.0, "path": 0.3, "cycle": None}, {"t": 12.0, "path": 0.5, "cycle": 2.0},
           {"t": 13.0, "path": 0.2, "cycle": None}, {"t": 15.0, "path": 0.4, "cycle": 3.0},
           {"t": 17.5, "path": 0.6, "cycle": 2.5}]
    row = cell_kpis(log, 10.0, 0.0, 70.0, 1.0)
    assert (row["Moves"], row["Cycles"]) == (5, 3)
    assert (row["Min Cycle"], row["Avg Cycle"], row["Max Cycle"]) == pytest.approx((2.0, 2.5, 3.0))
    assert row["Manoeuvres Per Min"] == pytest.approx(3.0)
    assert row["Max Manoeuvres Per Min"] == pytest.approx(30.0)
    assert row["Min Manoeuvres Per Min"] == pytest.approx(20.0)
    assert (row["Avg Cycle Path"], row["Max Cycle Path"]) == pytest.approx((2.0 / 3, 0.8))
    # The same run in minutes: times / 60, the cycles reported in minutes too, rates unchanged.
    in_min = [{**r, "t": r["t"] / 60} for r in log]
    row = cell_kpis(in_min, 10.0 / 60, 0.0, 70.0 / 60, 60.0)
    assert row["Min Cycle"] == pytest.approx(2.0 / 60)
    assert row["Manoeuvres Per Min"] == pytest.approx(3.0)
    # A warm-up to 12.5 leaves the last two cycles over (70 - 12.5) s.
    row = cell_kpis(log, 10.0, 12.5, 70.0, 1.0)
    assert row["Cycles"] == 2 and row["Manoeuvres Per Min"] == pytest.approx(2 / (57.5 / 60))
    assert math.isnan(cell_kpis([], None, 0.0, 70.0, 1.0)["Avg Cycle"])


def test_belt_kpis_and_zones_from_hand_rows():
    """Run [0, 120] s. Missed at t = 10, 50, 100 with travels 8, 9, 13 and laterals -0.25,
    0.05, 0.29; a reject; carriers full, partial, full, empty; two placed products travelled
    20 and 30 s. Missed a minute: 3 / 2. Zones of a 0.6 m belt in 3: [-0.3, -0.1), [-0.1,
    0.1), [0.1, 0.3] from the right edge: one each."""
    missed = [(10.0, -0.25, 8.0), (50.0, 0.05, 9.0), (100.0, 0.29, 13.0)]
    carriers = [(20.0, "full"), (40.0, "partial"), (60.0, "full"), (80.0, "empty")]
    row = belt_kpis(missed, [30.0], carriers, [(20.0, 20.0), (60.0, 30.0)], 0.0, 120.0, 1.0)
    assert (row["Missed"], row["Rejected"], row["Missed Per Min"]) == (3, 1, 1.5)
    assert (row["Full Carriers"], row["Partial Carriers"], row["Empty Carriers"]) == (2, 1, 1)
    assert (row["Min Missed Travel"], row["Avg Missed Travel"], row["Max Missed Travel"]) == \
        pytest.approx((8.0, 10.0, 13.0))
    assert (row["Min Placed Travel"], row["Avg Placed Travel"]) == pytest.approx((20.0, 25.0))
    zones = zone_counts([m[1] for m in missed] + [0.5], 0.6, 3)
    assert [(z, n) for z, _a, _b, n in zones] == [(1, 1), (2, 1), (3, 2)]      # 0.5 is outside: zone 3
    assert zones[0][1:3] == pytest.approx((-0.3, -0.1))


# -- on bare belts ---------------------------------------------------------------------------

def belts(env, *speeds, length=10.0):
    return [Belt(env, length, v) for v in speeds]


def test_a_line_applies_one_speed_to_every_belt():
    """Two belts of one line, nominal 2: a request of 0.5 runs both at 1; a stop at 0; the
    stop withdrawn, 1 again; nothing active, nominal."""
    env = simpy.Environment()
    a, b = belts(env, 2.0, 3.0)
    line = Line(env, [a, b], 2.0)
    assert (a.speed, b.speed) == (2.0, 2.0) and a.line is line and b.line is line
    line.post("x", Request(0.5, True))
    assert (a.speed, b.speed) == (1.0, 1.0)
    line.post("s", Request(1.0, True, stop=True))
    assert (a.speed, b.speed) == (0.0, 0.0)
    line.post("s", IDLE)
    assert a.speed == 1.0
    line.post("x", IDLE)
    assert (a.speed, b.speed) == (2.0, 2.0)


class Thing:
    def __init__(self, kind):
        self.e_type = kind


def _wire(env, rules, belt, fills=None):
    control = read_control({"rules": rules})
    listeners = []
    line = wire_control(env, control, "own", {"own": belt}, 1.0,
                        good=lambda e: e.e_type == "PART",
                        ratio=lambda e: (fills or {}).get(e), fill_listeners=listeners)
    return line, listeners


def _speeds(belt):
    """The belt's speed changes, flat: [t0, v0, t1, v1, ...]."""
    odo = belt.odometer
    return [x for pair in zip(odo._t, odo._v) for x in pair]


def flat(*pairs):
    return [x for pair in pairs for x in pair]


def test_a_carrier_below_its_fill_slows_the_line_until_full_or_gone():
    """Belt at 1 m/s, a fill sensor [2, 3) asking 0.4 below half full. Carrier A enters at s=0,
    t=0: in the sensor at t=2, the line slows to 0.4; at t=2.5 it is half full and a place
    tells the rule: nominal again. Carrier B, entering at t=3, stays empty: slowed at t=5 until
    it leaves the sensor 1 m later, at 0.4 m/s: t = 7.5."""
    env = simpy.Environment()
    (belt,) = belts(env, 1.0)
    a, b = Thing("TRAY"), Thing("TRAY")
    fills = {a: 0.0, b: 0.0}
    _line, listeners = _wire(env, [{"rule": "fill", "at": 2, "length": 1, "below": 0.5,
                                    "speed": 0.4}], belt, fills)
    belt.enter(a)

    def later():
        yield env.timeout(2.5)
        fills[a] = 0.5
        for listener in listeners:
            listener()
        yield env.timeout(0.5)
        belt.enter(b)
    env.process(later())
    env.run(until=20)
    assert _speeds(belt) == pytest.approx(flat((0, 1.0), (2, 0.4), (2.5, 1.0), (5, 0.4), (7.5, 1.0)))


def test_a_crowd_slows_and_a_stop_holds_until_the_product_is_taken():
    """Crowd sensor [2, 3) asking 0.5 above 1 good product: products at t=0 and 0.5 enter it at
    2 and 2.5 (two: slow); the first leaves at s = 3, 0.5 m later at 0.5 m/s, t = 3.5 (one:
    nominal). A reject does not count. Then a stop sensor [8, 9): the first product reaches it
    at s=8, t = 3.5 + 5 = 8.5, and the line stops until it is taken at t = 12."""
    env = simpy.Environment()
    (belt,) = belts(env, 1.0, length=20.0)
    _wire(env, [{"rule": "crowd", "at": 2, "length": 1, "above": 1, "speed": 0.5},
                {"rule": "stop", "at": 8, "length": 1}], belt)
    first = belt.enter(Thing("PART"))
    belt.enter(Thing("REJECT"))

    def later():
        yield env.timeout(0.5)
        belt.enter(Thing("PART"))
        yield env.timeout(11.5)
        belt.remove(first)
    env.process(later())
    env.run(until=12.4)       # the second product reaches the sensor at 12.5
    assert _speeds(belt) == pytest.approx(flat((0, 1.0), (2.5, 0.5), (3.5, 1.0), (8.5, 0.0),
                                           (12, 1.0)))


def test_missed_products_over_an_interval_slow_the_line_for_the_next():
    """A 1 m belt at 1 m/s; good products enter at t = 0, 1, 2 and fall off at 1, 2, 3 (a
    reject entering at 3.5 falls off at 4.5, not counted). The first miss opens a 10 s interval: 3 > 2
    missed, so at t = 11 the line asks 0.5 for the next interval; none is missed in it, so at
    21 it is back to nominal."""
    env = simpy.Environment()
    (belt,) = belts(env, 1.0, length=1.0)
    _wire(env, [{"rule": "missed", "interval": 10, "above": 2, "speed": 0.5}], belt)

    def feed():
        for _ in range(3):
            belt.enter(Thing("PART"))
            yield env.timeout(1.0)
        yield env.timeout(0.5)
        belt.enter(Thing("REJECT"))
    env.process(feed())
    env.run(until=30)
    assert _speeds(belt) == pytest.approx(flat((0, 1.0), (11, 0.5), (21, 1.0)))


def test_a_stop_raised_inside_a_crossing_still_fires_the_other_crossings_once():
    """Two products side by side reach a stop sensor [2, 3) at the same travel: the first one's
    entry stops the line from inside the belt's wake-up; the second still enters the sensor,
    once, and a second window at the same start sees both once."""
    env = simpy.Environment()
    (belt,) = belts(env, 1.0)
    line, _ = _wire(env, [{"rule": "stop", "at": 2, "length": 1}], belt)
    seen = []
    watch = belt.add_window(2.0, 3.0, on_enter=lambda item, t: seen.append((item, t)))
    p, q = belt.enter(Thing("PART"), lateral=-0.1), belt.enter(Thing("PART"), lateral=0.1)
    env.run(until=10)
    assert belt.speed == 0.0 and line.speed == 0.0
    assert seen == [(p, 2.0), (q, 2.0)] and watch.items == [p, q]
