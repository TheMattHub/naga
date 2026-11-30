"""Plan R task 4 (D1561): `nagasim.build.weekly_points(values_168, unit="minutes")`.

Assumptions, from docs/schedules (nagasim/core/schedules.py): a `points` schedule is
`{"points": [[duration, value], ...], "repeat": True}`; each point holds `value` for
`duration` base-unit time units, then the next point takes over. So "one point per change
of value" means one [duration, value] pair per run of equal hours, duration = run length in
hours x 60 (minutes) or x 3,600 (seconds). Monday 00:00 is time 0, so the first point is
hour 0's run. Runs are NOT merged across the week wrap (that would rotate the week and move
Monday 00:00 off time 0): the repeat period is always one week, 10,080 min / 604,800 s.
The helper's result is asserted only on `points` and `repeat` (it may add name/kind).
"""
from __future__ import annotations

import pytest
from conftest import chain, create, dispose, layout

from nagasim import build as nb
from nagasim.core.schema import validate_model_structured

WEEK_MIN = 168 * 60
WEEK_SEC = 168 * 3600



def _period(result):
    return sum(d for d, _ in result["points"])


def test_all_equal_is_one_point_and_one_week_period():
    r = nb.weekly_points([3] * 168)
    assert r["repeat"] is True
    assert r["points"] == [[WEEK_MIN, 3]] and _period(r) == 10_080
    s = nb.weekly_points([3] * 168, unit="seconds")
    assert s["points"] == [[WEEK_SEC, 3]] and _period(s) == 604_800


def test_change_only_at_hour_167_gives_two_points_and_a_week_period():
    """Hour 167 differs from hour 0 across the wrap; runs are not merged over it."""
    values = [1] * 167 + [5]
    r = nb.weekly_points(values)
    assert r["points"] == [[167 * 60, 1], [60, 5]]
    assert _period(r) == WEEK_MIN
    assert nb.weekly_points(values, unit="seconds")["points"] == [[167 * 3600, 1], [3600, 5]]


def test_first_hour_different_keeps_monday_at_time_zero():
    r = nb.weekly_points([7] + [2] * 167)
    assert r["points"] == [[60, 7], [167 * 60, 2]]


def test_equal_runs_merge_and_minutes_scale_by_sixty():
    """Per day 00-07 -> 0, 08-15 -> 2, 16-23 -> 0, seven days. The evening and next
    morning zeros join into 16 h runs; 1 + 7 + 6 + 1 = 15 points; sum is one week."""
    day = [0] * 8 + [2] * 8 + [0] * 8
    r = nb.weekly_points(day * 7)
    expected = [[480, 0]] + [[480, 2], [960, 0]] * 6 + [[480, 2], [480, 0]]
    assert r["repeat"] is True
    assert r["points"] == expected
    assert len(r["points"]) == 15 and _period(r) == WEEK_MIN


def test_seconds_unit_scales_by_3600_and_minutes_is_the_default():
    day = [0] * 8 + [2] * 8 + [0] * 8
    mins = nb.weekly_points(day * 7)["points"]
    secs = nb.weekly_points(day * 7, unit="seconds")["points"]
    assert secs == [[d * 60, v] for d, v in mins]
    assert nb.weekly_points(day * 7, unit="minutes")["points"] == mins


@pytest.mark.parametrize("bad", [[1] * 167, [1] * 169, [], "x" * 168, ["a"] + [1] * 167,
                                 [float("nan")] + [1] * 167, None],
                         ids=["167", "169", "empty", "string", "text-item", "nan", "none"])
def test_not_168_numbers_is_refused_with_one_sentence(bad):
    """NaN is refused too: it is not a usable schedule value (judgement call)."""
    with pytest.raises(ValueError) as err:
        nb.weekly_points(bad)
    text = str(err.value)
    assert text and "\n" not in text.strip() and "168" in text


def test_result_validates_as_a_schedule_in_a_model():
    values = [0] * 8 + [2] * 8 + [0] * 8
    sched = {"name": "week", "kind": "capacity", **nb.weekly_points(values * 7)}
    doc = layout([create(), dispose()], chain(create(), dispose()), schedules=[sched],
                 simulation={"time_limit": WEEK_MIN, "warmup": 0, "replications": 1})
    errors = [p.code for p in validate_model_structured(doc) if p.code.startswith("E_")]
    assert errors == []


def test_unknown_unit_is_a_value_error():
    with pytest.raises(ValueError, match="unit"):
        nb.weekly_points([1] * 168, unit="hours")
