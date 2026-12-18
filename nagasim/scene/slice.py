"""The slice rule of a 3D run (D1685-D1688, C1 I5): how long the looped window is, how fast it is
sampled, and how the window is chosen and trimmed. Plain numbers and sequences only, so a producer
of frames in the engine and the product's run file encoder (`product.page3d.run`, D1931) share
one rule without sharing the rows they sample.
"""
from __future__ import annotations

import bisect
import math
from collections.abc import Sequence

__all__ = ["COARSE", "EDGE_S", "LOOP_MINUTES", "LOOP_RANGE", "RATES", "busiest", "check_loop", "cut",
           "longest_still"]

RATES = (10, 5)                # samples per model second (D1686)
LOOP_MINUTES, LOOP_RANGE = 10.0, (1.0, 60.0)    # the slice, real minutes (D1685)
COARSE = 2000                  # most samples of the coarse pass over the whole run (D1687)
EDGE_S = 0.5                   # model seconds of a still head or tail a slice keeps (C1 I5)


def check_loop(value) -> float:
    """*value* as the slice's real minutes, within `LOOP_RANGE` (D1685); else a ValueError."""
    low, high = LOOP_RANGE
    try:
        minutes = float(value)
    except (TypeError, ValueError):
        minutes = math.nan
    if isinstance(value, bool) or not low <= minutes <= high:
        raise ValueError(f"The loop must be from {low:g} to {high:g} minutes long.")
    return minutes


def longest_still(still: Sequence[bool], rate: int) -> float:
    """The longest run of still samples, in model seconds at *rate* samples a second."""
    best = run = 0
    for flag in still:
        run = run + 1 if flag else 0
        best = max(best, run)
    return round(best / rate, 6)


def busiest(moved: Sequence[int], times: Sequence[float], length: float, start: float, end: float,
            stirred: Sequence[int] | None = None) -> float:
    """The start of the window of *length* model time units within *start* to *end* with the
    most items moving over the coarse pass (D1687, the D1629 measure: *moved* holds, per sample,
    the entity rows and load boxes whose place changed since the sample before), counting the
    samples after the window's start up to its end; on a tie the one where most rows move
    (*stirred*, vehicles too), so a model whose items only stand or ride a vehicle still plays
    something; then the earliest, so a seed gives one window."""
    if end - start <= length + 1e-9:
        return start
    totals = []
    for counts in (moved, stirred or [0] * len(moved)):
        total = [0]
        for n in counts:
            total.append(total[-1] + n)
        totals.append(total)
    best, at = None, start
    # Each window ends at a coarse sample, so it holds one at least even when the coarse pass's
    # step is longer than the slice (a long run in hours or days).
    candidates = sorted({max(start, min(t, end) - length) for t in times if t > start}) or [start]
    for t in candidates:
        first = bisect.bisect_right(times, t + 1e-9)
        last = bisect.bisect_right(times, t + length + 1e-9)
        score = tuple(total[last] - total[first] for total in totals)
        if best is None or score > best:
            best, at = score, t
    return at


def cut(still: Sequence[bool], keep: int) -> tuple[int, int]:
    """(first, last) sample of the window with its still head and tail cut to *keep* samples
    each (C1 I5: a model that has drained, or not yet started, plays its busy part instead of
    a faster speed). A window that never changes after sample 0 is kept whole."""
    last = len(still) - 1
    if last < 1 or not any(not flag for flag in still[1:]):
        return 0, last
    lead = next(i for i, flag in enumerate(still[1:]) if not flag)
    trail = next(i for i, flag in enumerate(reversed(still)) if not flag)
    first, end = max(0, lead - keep), last - max(0, trail - keep)
    return (first, end) if first < end else (0, last)
