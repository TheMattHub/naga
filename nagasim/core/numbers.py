"""The two number checks a value read from a file goes through (#2281), stdlib only, so
code that runs inside Blender's Python (no simpy, no numpy: the film's walls and library
readers, D1954) can import them without the engine (#2316)."""
from __future__ import annotations

import sys

__all__ = ["is_number", "is_finite_number"]


def is_number(value) -> bool:
    """True for a plain int or float, excluding bool (a bool IS an int in
    Python, but a checkbox value should never pass a numeric-field check).
    C3.5: folds five byte-identical `_is_number` copies (core/conversions.py,
    core/levels.py, core/orders.py, core/tables.py, core/timeseries_inputs.py)
    plus core/initial_state.py's identically-bodied `_number`."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_finite_number(value) -> bool:
    """`is_number` and finite: no NaN, no infinity, and an int a float can hold
    (`math.isfinite` raises on a larger one, #373). The one copy of what a
    dozen modules spelled out for a value read from a file."""
    return is_number(value) and abs(value) <= sys.float_info.max
