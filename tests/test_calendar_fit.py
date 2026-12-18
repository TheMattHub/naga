"""Calendar barriers and pauses of a capacity schedule, and the "fits before closure" query
(D1975, test plant library item 4); LOT_DISPATCH's calendar fit on it (D1976).

A gap is a maximal run of value 0. A gap from `pause_min` to `pause_max` long is a pause (work
stops and goes on after it); any other gap is a barrier (work must not cross it). Expected values are worked
out by hand in each docstring."""
import math

import pytest

from nagasim.core.schedules import Schedule, WorkCalendar


def _cal(points, repeat=True, pause_max=1.0, offset=0.0):
    # pause_min 0: these unitless patterns read every gap up to pause_max as a pause
    return WorkCalendar(Schedule("ops", "capacity", points, repeat, offset=offset), pause_max, 0.0)


# A day of 24: open 0-4, a pause 4-5 (1 long), open 5-9, closed 9-24 (the night, 15 long).
DAY = [[4, 2], [1, 0], [4, 2], [15, 0]]


@pytest.mark.parametrize("t, left", [
    (0, 8),         # 4 before the pause, 4 after it; the pause does not count
    (2, 6),
    (4, 4),         # at the pause's start
    (4.5, 4),       # inside the pause: the 4 after it
    (5, 4),
    (8, 1),
    (9, 0),         # the night starts
    (20, 0),        # inside the night
    (24, 8),        # the next day
    (26, 6),
])
def test_work_left_before_the_next_barrier(t, left):
    assert _cal(DAY).work_left(t) == pytest.approx(left)


def test_a_gap_longer_than_pause_max_is_a_barrier():
    """With pause_max 0.5 the 1-long gap at 4 is a barrier too: from 0, only 4 are left."""
    assert _cal(DAY, pause_max=0.5).work_left(0) == pytest.approx(4)


def test_a_short_shift_change_is_a_barrier_and_a_meal_a_pause():
    """Minutes, pause_min 15, pause_max 60: open 0-240, a 30 minute meal (a pause), open 270-480,
    a 10 minute shift change (under pause_min: a barrier), open 490-970, the night to 1440.
    From 0: 240 + 210 = 450 before the shift change; from 490: 480."""
    points = [[240, 1], [30, 0], [210, 1], [10, 0], [480, 1], [470, 0]]
    cal = WorkCalendar(Schedule("ops", "capacity", points, True), 60, 15)
    assert cal.work_left(0) == pytest.approx(450)
    assert cal.next_open(0) == pytest.approx(490)
    assert cal.work_left(490) == pytest.approx(480)
    assert cal.longest_window == pytest.approx(480)


def test_a_duration_ending_exactly_at_closure_fits():
    cal = _cal(DAY)
    assert cal.fits(8, 0) and not cal.fits(8.001, 0)
    assert cal.fits(0, 20)          # nothing to do fits anywhere
    assert not cal.fits(0.1, 20)


def test_zero_points_merge_and_a_gap_across_the_wrap_is_one_gap():
    """Closed 0-1 and 21-24 of a 24 cycle wrap into one 4-long night; with pause_max 3 it is a
    barrier although each part alone (1 and 3) would be a pause. Two adjacent zero points
    (10-11, 11-12) are one 2-long pause."""
    points = [[1, 0], [9, 1], [1, 0], [1, 0], [9, 1], [3, 0]]
    cal = _cal(points, pause_max=3.0)
    assert cal.work_left(1) == pytest.approx(18)        # 9 + 9, the pause skipped
    assert cal.work_left(22) == 0                       # in the night
    assert cal.next_open(22) == pytest.approx(25)       # 24 + 1
    assert cal.longest_window == pytest.approx(18)


def test_an_offset_shifts_the_gaps():
    """Offset 5: model time 0 reads the pattern at 5 (just after the pause): 4 left."""
    assert _cal(DAY, offset=5).work_left(0) == pytest.approx(4)
    assert _cal(DAY, offset=5).next_open(4) == pytest.approx(19)   # pattern 24 = model 19


def test_a_pattern_that_does_not_repeat_holds_its_last_value():
    open_for_ever = _cal([[2, 0], [3, 1]], repeat=False, pause_max=5)
    assert open_for_ever.work_left(0) == math.inf       # a 2-long pause, then open for ever
    closed_for_ever = _cal([[3, 1], [2, 0]], repeat=False, pause_max=5)
    assert closed_for_ever.work_left(1) == pytest.approx(2)
    assert closed_for_ever.next_open(1) == math.inf
    assert closed_for_ever.longest_window == pytest.approx(3)


def test_a_schedule_with_no_barrier_never_closes():
    cal = _cal(DAY, pause_max=20.0)         # the night is a pause now
    assert cal.work_left(3) == math.inf and cal.next_open(3) == math.inf
    assert cal.longest_window == math.inf


def test_next_open_is_the_end_of_the_next_barrier():
    cal = _cal(DAY)
    assert cal.next_open(2) == pytest.approx(24)        # inside a window: after tonight
    assert cal.next_open(9) == pytest.approx(24)
    assert cal.next_open(24) == pytest.approx(48)       # at a window's start: the next one


def test_folded_float_bounds_make_progress():
    """#476's case: bounds that do not fold to exact floats still end every walk."""
    cal = _cal([[0.7, 1], [0.3, 0]], pause_max=0.1)
    assert cal.work_left(8.7) < 1e-9
    assert cal.next_open(8.65) == pytest.approx(9.0)


# ---------------------------------------------------------------- the fit's durations, as a table
def _variant(**fit):
    from nagasim.core import lots
    base = {"lot_size": 2, "time": 10.0, "per_item": 1.0, "setup": 2.0, "unload": 3.0,
            "handling": 6.0, "walk": 0.5, "changeover": 4.0}
    base.update(fit)
    return lots.Variant(0, "P", 0, ("M",), (), base.pop("lot_size"), base.pop("time"), **base)


@pytest.mark.parametrize("fit, count, switching, stay_under, work", [
    # manual, attended (the operator stays): setup 2 + test (10 + 2 x 1) + unload 3
    # + handling of the second item 6 + walk 0.5
    ({"attended": True}, 2, False, 0.0, 23.5),
    ({"attended": True}, 2, True, 0.0, 27.5),           # + changeover 4 inside the test
    ({"attended": True}, 3, False, 0.0, 30.5),          # 3 items: test 13, handling 12
    # manual, the operator leaves: setup 2 + two thirds of handling 6 + walk 0.5
    ({}, 2, False, 0.0, 6.5),
    ({}, 2, False, 12.5, 23.5),         # a test of 12 under stay_under: the operator stays
    ({"kind": "automated", "attended": True}, 2, True, 0.0, 16.0),   # the test only
    ({"kind": "automated"}, 2, False, 0.0, None),       # runs alone: no check
])
def test_the_checked_work_by_station_kind(fit, count, switching, stay_under, work):
    from nagasim.core import lots
    assert lots.fit_duration(_variant(**fit), count, switching, stay_under) == work


# ---------------------------------------------------------------- LOT_DISPATCH in a run
from test_lot_dispatch import BAY, _arrivals, _exits, _plant, _run  # noqa: E402

from conftest import problem_codes  # noqa: E402

# Hours: open 0-10, night 10-24.
SHIFT = {"name": "Shift", "kind": "capacity", "repeat": True, "points": [[10, 1], [14, 0]]}


def _fit_plant(variant, n=6, schedule=SHIFT, sources=None, **over):
    params = {"phases": ["P"], "areas": [{"name": "bay", "stations": "Bay1"}],
              "variants": [{"phase": "P", "area": "bay", "lot_size": 2, **variant}],
              "shift_schedule": schedule["name"], **over}
    model = _plant(params, sources or [_arrivals(n)], [("M1", 1)],
                   [{"name": "Bay1", "members": ["M1"]}], time_limit=100)
    model["schedules"] = [schedule]
    model["simulation"]["time_unit"] = "hours"
    return model


def test_a_lot_that_does_not_fit_waits_for_the_next_shift_start():
    """Lots of 2, 4 h each, attended, on one machine; the shift is 0-10. Lots at 0-4 and 4-8;
    the third needs 4 with 2 left, so it waits for the shift start at 24 (nothing else wakes the
    dispatcher): 24-28."""
    model = _fit_plant({"time": 4.0, "attended": True})
    assert problem_codes(model) == set()
    assert _exits(_run(model)) == [4.0, 4.0, 8.0, 8.0, 28.0, 28.0]


def test_a_lot_ending_at_the_closure_fits_and_the_margin_counts():
    """Lots of 5 h: 0-5 and 5-10 (ends exactly at closure). With fit_margin 1 h the second needs
    6 with 5 left: it waits to 24."""
    model = _fit_plant({"time": 5.0, "attended": True}, n=4)
    assert _exits(_run(model)) == [5.0, 5.0, 10.0, 10.0]
    model = _fit_plant({"time": 5.0, "attended": True}, n=4, fit_margin=1.0,
                       fit_margin_unit="hours")
    assert _exits(_run(model)) == [5.0, 5.0, 29.0, 29.0]


def test_a_pause_is_not_work_time():
    """Open 0-4, a 1 h meal 4-5 (a pause: pause_max is 60 minutes), open 5-10. A lot of 8 h at 0
    has 9 h of work before the night: it starts. The second, at 8, has 2 left: 24-32."""
    day = {"name": "Day", "kind": "capacity", "repeat": True,
           "points": [[4, 1], [1, 0], [5, 1], [14, 0]]}
    model = _fit_plant({"time": 8.0, "attended": True}, n=4, schedule=day)
    assert _exits(_run(model)) == [8.0, 8.0, 32.0, 32.0]
    # a 30 minute pause_max makes the meal a barrier: 4 h of work, the 8 h lot never fits
    model = _fit_plant({"time": 8.0, "attended": True}, n=4, schedule=day, pause_max=30)
    assert "W_LOT_DISPATCH_FIT" in problem_codes(model, severity=None)


def test_a_changeover_is_checked_when_the_machine_switches_type():
    """An A lot of 4 h 0-4; then a B lot: 4 h + a 3 h changeover = 7 with 6 left, so it waits
    to 24 (without the changeover it would fit)."""
    sources = [_arrivals(2, "A", name="ina"), _arrivals(2, "B", start=0.5, name="inb")]
    results = _run(_fit_plant({"time": 4.0, "attended": True, "changeover": 3.0},
                              sources=sources))
    assert _exits(results, "A") == [4.0, 4.0] and _exits(results, "B") == [28.0, 28.0]


def test_an_unattended_automated_test_is_not_checked():
    """A 30 h burn-in, automated and unattended: it starts at 0 though the shift is 10 h."""
    model = _fit_plant({"time": 30.0, "kind": "automated"}, n=2)
    assert problem_codes(model) == set()
    assert _exits(_run(model)) == [30.0, 30.0]


def test_a_lot_longer_than_every_window_warns_once_and_never_starts(caplog):
    model = _fit_plant({"time": 12.0, "attended": True}, n=4)
    assert "W_LOT_DISPATCH_FIT" in problem_codes(model, severity=None)
    with caplog.at_level("WARNING"):
        assert _exits(_run(model)) == []
    assert sum("never fits" in r.getMessage() for r in caplog.records) == 1


@pytest.mark.parametrize("change", [
    {"shift_schedule": "Nope"},
    {"pause_max": 10},                                   # 10 minutes, under pause_min 15
    {"variants": [{"phase": "P", "area": "bay", "kind": "robot"}]},
    {"variants": [{"phase": "P", "area": "bay", "setup": -1}]},
    {"variants": [{"phase": "P", "area": "bay", "attended": "yes"}]},
])
def test_validation_names_a_fit_that_cannot_run(change):
    model = _fit_plant({"time": 4.0})
    model["blocks"][2]["params"].update(change)
    assert "E_LOT_DISPATCH" in problem_codes(model)


def test_an_arrival_schedule_is_no_shift_calendar():
    model = _fit_plant({"time": 4.0}, schedule={**SHIFT, "kind": "arrival"})
    assert "E_LOT_DISPATCH" in problem_codes(model)


def test_a_pattern_that_opens_with_a_pause_has_its_window():
    """Review probe: hours, not repeating: a 30 minute pause 0-0.5, open 0.5-10.5, then closed for
    ever. The one window runs from 0 (the pause does not end it): 10 h, so 4 h lots fit and
    validation stays quiet; two lots run, the third needs 4 with 2 left and never starts."""
    day = {"name": "Day", "kind": "capacity", "repeat": False,
           "points": [[0.5, 0], [10, 1], [100, 0]]}
    model = _fit_plant({"time": 4.0, "attended": True}, schedule=day)
    assert problem_codes(model, severity=None) == set()
    assert len(_exits(_run(model))) == 4
    cal = WorkCalendar(Schedule("ops", "capacity", day["points"], False, time_unit="hours"), 60)
    assert cal.longest_window == pytest.approx(600)


def test_validation_counts_the_changeover():
    """4 h + a 7 h changeover = 11 > the 10 h shift: a lot that switches type never fits."""
    model = _fit_plant({"time": 4.0, "attended": True, "changeover": 7.0})
    assert "W_LOT_DISPATCH_FIT" in problem_codes(model, severity=None)


def test_the_calendar_pause_min_defaults_to_15_minutes():
    """Minutes: a 10 minute gap is a barrier by default, as in the block and D1975."""
    cal = WorkCalendar(Schedule("ops", "capacity", [[100, 1], [10, 0], [100, 1], [1000, 0]],
                                True), 60)
    assert cal.work_left(0) == pytest.approx(100)


def test_a_bad_number_is_reported_once():
    model = _fit_plant({"time": 4.0})
    model["blocks"][2]["params"]["fit_margin"] = "x"
    assert problem_codes(model, severity=None) == {"E_PARAM_TYPE"}


def test_a_changeover_that_never_fits_warns_softer_than_a_lot_that_never_starts():
    """Review A2: one type, a 7 h lot and a 4 h changeover on a 10 h shift. The machine never
    switches type, so its lots start: no "never start" warning, only the softer one that lots
    switching type never start. Two types: the same softer warning."""
    from conftest import validate_model_structured
    model = _fit_plant({"time": 7.0, "attended": True, "changeover": 4.0}, n=4)
    fits = [p for p in validate_model_structured(model) if p.code == "W_LOT_DISPATCH_FIT"]
    assert [p.fields["case"] for p in fits] == ["switch"]
    assert "never start" in fits[0].message and "switch type" in fits[0].message
    assert len(_exits(_run(model))) == 4
    model = _fit_plant({"time": 12.0, "attended": True, "changeover": 4.0}, n=4)
    fits = [p for p in validate_model_structured(model) if p.code == "W_LOT_DISPATCH_FIT"]
    assert [p.fields["case"] for p in fits] == ["never"]
