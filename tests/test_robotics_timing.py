"""The table clock and the profile clock (`nagasim.core.robotics.timing`), catalogue port wave 1
task 2 (docs/design/catalog-port.md, "Timing").

Every golden is hand-computed from the SYNTHETIC table below, which is made up for these tests:
ptp rows lie on t = 0.2 + 0.001 d (empty) and t = 0.25 + 0.001 d (loaded), d in mm, t in s;
lift rows are two points (20 mm, 0.25 s) and (80 mm, 0.5 s). No measured table enters the repo;
a measured one is checked locally by `test_a_local_table_reads_back_its_own_rows`.
"""
from __future__ import annotations

import csv
import math
import os
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from nagasim.core.robotics import timing

ROWS = [["ptp", "empty", 100, 0.30], ["ptp", "empty", 400, 0.60], ["ptp", "empty", 1000, 1.20],
        ["ptp", "loaded", 100, 0.35], ["ptp", "loaded", 400, 0.65], ["ptp", "loaded", 1000, 1.25],
        ["lift", "empty", 20, 0.25], ["lift", "empty", 80, 0.50]]
TABLE = {"name": "synthetic", "rows": ROWS, "at_override": 1.0}


@pytest.mark.parametrize("kind, d, t", [
    ("ptp", 250.0, 0.45),            # inside: halfway between 100 (0.3) and 400 (0.6)
    ("ptp", 100.0, 0.30),            # on a row
    ("ptp", 12.5, 0.15),             # below the first row: 0.3 * (12.5 / 100) ** (1/3) = 0.3 * 0.5
    ("ptp", 1500.0, 1.70),           # above the last row: 1.2 + 0.001 * 500 (the last slope)
    ("ptp", 0.0, 0.0),
    ("lift", 50.0, 0.375),           # inside: halfway between 20 (0.25) and 80 (0.5)
    ("lift", 5.0, 0.125),            # below: 0.25 * sqrt(5 / 20)
    ("lift", 320.0, 1.0),            # above: 0.5 * sqrt(320 / 80)
])
def test_lookup_inside_below_and_above_the_rows(kind, d, t):
    assert timing.lookup(ROWS, kind, "empty", d) == pytest.approx(t, abs=1e-12)


def test_lookup_reads_kind_and_payload_in_any_case_and_none_without_rows():
    assert timing.lookup([["PTP", "Empty", 100, 0.3]], "ptp", "EMPTY", 100) == pytest.approx(0.3)
    assert timing.lookup(ROWS, "lift", "loaded", 50) is None


def test_a_single_row_scales_through_the_origin_above_it():
    rows = [["ptp", "empty", 200, 0.5]]
    assert timing.lookup(rows, "ptp", "empty", 400) == pytest.approx(1.0)
    assert timing.lookup(rows, "ptp", "empty", 25) == pytest.approx(0.25)   # 0.5 * (1/8) ** (1/3)


def test_the_fixed_part_of_a_linear_table_is_its_intercept():
    linear = [["ptp", "empty", d, 0.2 + 0.001 * d] for d in (100, 400, 1000)]
    assert timing.fixed_part(linear, "ptp") == pytest.approx(0.2, abs=1e-12)
    # two payloads: the mean of their intercepts, 0.2 and 0.25
    assert timing.fixed_part(ROWS, "ptp") == pytest.approx(0.225, abs=1e-12)


def test_the_fixed_part_is_clamped_and_zero_without_a_line():
    # intercept -0.1 -> 0
    assert timing.fixed_part([["ptp", "empty", 100, 0.1], ["ptp", "empty", 200, 0.3]], "ptp") == 0.0
    # falling rows: intercept 1.2 above the shortest row's 1.0 -> 1.0
    assert timing.fixed_part([["ptp", "empty", 100, 1.0], ["ptp", "empty", 200, 0.8]], "ptp") == \
        pytest.approx(1.0)
    # one row per payload is no line
    assert timing.fixed_part([["lift", "empty", 50, 0.3]], "lift") == 0.0


@pytest.mark.parametrize("t100, override, rule, fixed, t", [
    (0.45, 0.5, "linear", 0.0, 0.90),
    (0.45, 0.5, "fixed", 0.2, 0.70),      # 0.2 + (0.45 - 0.2) / 0.5
    (0.15, 0.5, "fixed", 0.2, 0.15),      # within the fixed part: unchanged
    (0.45, 0.0, "linear", 0.0, 0.45),     # override 0 reads as 1
    (0.45, 0.5, "fixed", 0.0, 0.90),      # no fixed part: linear
])
def test_scaled_by_the_linear_and_the_fixed_part_rule(t100, override, rule, fixed, t):
    assert timing.scaled(t100, override, rule, fixed) == pytest.approx(t, abs=1e-12)


def test_scaled_refuses_an_unknown_rule_and_a_negative_override():
    with pytest.raises(ValueError, match="rule"):
        timing.scaled(1.0, 1.0, "cubic")
    with pytest.raises(ValueError, match="override"):
        timing.scaled(1.0, -0.5)


@pytest.mark.parametrize("dyaw, override, t", [
    (0.0, 1.0, 0.825),      # ptp 0.45 (250 mm) + one lift 0.375 (50 mm)
    (90.0, 1.0, 0.875),     # the turn, 90 / 180 = 0.5 s, outlasts the ptp: 0.5 + 0.375
    (90.0, 0.5, 1.75),      # max(0.9, 90 / (180 * 0.5)) + 0.75
])
def test_leg_seconds_overlaps_the_turn_with_the_horizontal_move(dyaw, override, t):
    assert timing.leg_seconds(TABLE, 0.25, 0.05, dyaw, "empty", override, yaw_speed=180.0) == \
        pytest.approx(t, abs=1e-12)


def test_leg_seconds_counts_lifts_reads_the_table_override_and_the_fixed_rule():
    assert timing.leg_seconds(TABLE, 0.25, 0.05, lifts=2) == pytest.approx(1.2)
    # a table measured at 0.8: a real override of 0.4 is 0.5 of the table's
    slow = {**TABLE, "at_override": 0.8}
    assert timing.leg_seconds(slow, 0.25, 0.05, override=0.4) == pytest.approx(1.65)
    # fixed rule, o = 0.5: ptp c = 0.225 -> 0.225 + 0.225 / 0.5 = 0.675; lift's two rows meet
    # d = 0 at c = 0.25 - 20 * 0.25 / 60 = 1/6 -> 1/6 + (0.375 - 1/6) / 0.5 = 7/12
    assert timing.leg_seconds(TABLE, 0.25, 0.05, override=0.5, rule="fixed") == \
        pytest.approx(0.675 + 7 / 12)


def test_leg_seconds_names_the_missing_rows():
    with pytest.raises(ValueError, match="lift.*loaded"):
        timing.leg_seconds(TABLE, 0.25, 0.05, payload="loaded")
    # no vertical move needs no lift rows
    assert timing.leg_seconds(TABLE, 0.25, 0.0, payload="loaded") == pytest.approx(0.5)


def test_the_two_clocks_take_two_points():
    table = timing.table_clock(TABLE, "empty")
    assert table(np.array([0.0, 0.0, 0.05]), np.array([0.15, 0.2, 0.0])) == pytest.approx(0.825)
    # trapezoid at v = 1 * 0.5, a = 2: 1 m takes 1 / 0.5 + 0.5 / 2
    profile = timing.profile_clock(1.0, 2.0, override=0.5)
    assert profile(np.zeros(3), np.array([0.6, 0.8, 0.0])) == pytest.approx(2.25)


@pytest.mark.slow
@settings(max_examples=60, deadline=None)
@given(steps=st.lists(st.tuples(st.floats(1.0, 500.0), st.floats(0.01, 1.0)), min_size=1, max_size=6),
       queries=st.lists(st.floats(0.0, 5000.0), min_size=2, max_size=20),
       kind=st.sampled_from(["ptp", "lift"]), rule=st.sampled_from(["linear", "fixed"]))
def test_time_never_falls_as_the_distance_grows(steps, queries, kind, rule):
    d = np.cumsum([s[0] for s in steps])
    t = np.cumsum([s[1] for s in steps])
    rows = [[kind, "empty", float(a), float(b)] for a, b in zip(d, t)]
    table = {"rows": rows, "at_override": 1.0}
    queries = sorted(queries)
    looked = [timing.lookup(rows, kind, "empty", q) for q in queries]
    assert all(b >= a - 1e-12 for a, b in zip(looked, looked[1:]))
    dxy, dz = (queries, [0.0] * len(queries)) if kind == "ptp" else ([0.0] * len(queries), queries)
    legs = [timing.leg_seconds(table, x / 1000.0, z / 1000.0, override=0.6, rule=rule)
            for x, z in zip(dxy, dz)]
    assert all(b >= a - 1e-12 for a, b in zip(legs, legs[1:]))


TIMING_TABLE = "NAGA_TIMING_TABLE"


def test_a_local_table_reads_back_its_own_rows():
    """Local only: a measured table (CSV: kind, payload, mm, s, one header row) named by
    NAGA_TIMING_TABLE, outside the repo. It must read back each row's time at its distance
    and meet its end rows without a jump. A failure says how many rows are off, never a figure."""
    path = os.environ.get(TIMING_TABLE)
    if not path or not Path(path).is_file():
        pytest.skip(f"{TIMING_TABLE} names no local table")
    with open(path, encoding="utf-8", newline="") as handle:
        rows = [[r[0], r[1], float(r[2]), float(r[3])] for r in list(csv.reader(handle))[1:] if r]
    off, kinds = 0, {(r[0].lower(), r[1].lower()) for r in rows}
    for kind, payload in kinds:
        mine = sorted((d, t) for k, p, d, t in rows
                      if (k.lower(), p.lower()) == (kind, payload) and d > 0 and t > 0)
        distances = [d for d, _t in mine]
        for d, t in mine:
            if distances.count(d) == 1 and not math.isclose(timing.lookup(rows, kind, payload, d), t,
                                                            rel_tol=1e-9):
                off += 1
        for d, t in (mine[0], mine[-1]):
            for side in (d * (1 - 1e-9), d * (1 + 1e-9)):
                if not math.isclose(timing.lookup(rows, kind, payload, side), t, rel_tol=1e-6):
                    off += 1
        if not 0.0 <= timing.fixed_part(rows, kind) <= max(t for _d, t in mine):
            off += 1
    if off:
        pytest.fail(f"{off} checks of the local table are off", pytrace=False)
