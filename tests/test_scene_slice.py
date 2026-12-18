"""The slice rule of a 3D run (`nagasim.scene.slice`, D1685-D1688, C1 I5) on plain numbers. It
imports no product module, so the engine wheel ships it. Each expected value is worked out by hand
from the rule its docstring states."""
from __future__ import annotations

import math

import pytest

from nagasim.scene.slice import LOOP_RANGE, busiest, check_loop, cut, longest_still


def test_busiest_takes_the_earliest_of_equal_windows():
    """D1687's tie rule on the coarse counts alone: two equal bursts, the first window wins; a span
    shorter than the slice starts at its start."""
    moved = [0, 0, 5, 0, 0, 0, 5, 0, 0, 0]

    times = [float(k) for k in range(10)]
    assert busiest(moved, times, 1.0, 0.0, 9.0) == 1.0       # (1, 2] and (5, 6] hold 5 each
    assert busiest(moved, times, 20.0, 0.0, 9.0) == 0.0


def test_busiest_breaks_a_tie_on_stirred_rows():
    """Samples at 0..7, windows of length 1: the window starting at t counts sample t + 1 only.
    `moved` ties at t = 1 and t = 4 (3 each); `stirred` holds 1 at sample 2 and 4 at sample 5,
    so (3, 4) beats (3, 1) and the later window wins. With no `stirred` the earliest wins."""
    moved = [0, 0, 3, 0, 0, 3, 0, 0]
    stirred = [0, 0, 1, 0, 0, 4, 0, 0]
    times = [float(k) for k in range(8)]
    assert busiest(moved, times, 1.0, 0.0, 7.0, stirred) == 4.0
    assert busiest(moved, times, 1.0, 0.0, 7.0) == 1.0


def test_cut_trims_the_still_head_and_tail_to_keep():
    """Samples 0..9, sample k still when it equals sample k - 1; samples 4 and 6 change. The head
    holds 3 still samples (1-3), the tail 3 (7-9). keep=1 drops 2 from each end: (2, 7); keep=0
    drops all: (3, 6); a keep longer than either keeps the window whole: (0, 9)."""
    still = [True, True, True, True, False, True, False, True, True, True]
    assert cut(still, 1) == (2, 7)
    assert cut(still, 0) == (3, 6)
    assert cut(still, 5) == (0, 9)
    # A window that never changes after sample 0 is kept whole, as is one of a single sample.
    assert cut([False, True, True], 0) == (0, 2)
    assert cut([True], 0) == (0, 0)


def test_longest_still_in_model_seconds():
    """The longest run of still samples over the rate: 3 at 10 a second is 0.3 s; 7 at 5 a second
    is 1.4 s; none is 0."""
    assert longest_still([True, True, False, True, True, True, False], 10) == 0.3
    assert longest_still([True] * 7, 5) == 1.4
    assert longest_still([False, False], 10) == 0.0


def test_check_loop_bounds():
    """Real minutes within `LOOP_RANGE` (1 to 60) as a float, both ends included; anything else,
    a bool or a non-number included, is one ValueError that names the range."""
    assert LOOP_RANGE == (1.0, 60.0)
    assert check_loop(10) == 10.0
    assert check_loop("2.5") == 2.5
    assert check_loop(1.0) == 1.0 and check_loop(60) == 60.0
    for bad in (0.5, 61, True, None, "x", math.nan):
        with pytest.raises(ValueError, match="The loop must be from 1 to 60 minutes long."):
            check_loop(bad)
