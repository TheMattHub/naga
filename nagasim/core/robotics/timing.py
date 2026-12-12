"""Robot move times from a timing table (the table clock) or from a speed profile (the
profile clock). Pure functions, no engine.

A table is a model record `{"name", "rows": [[kind, payload, mm, s], ...], "at_override"}`:
the time a move of `mm` millimetres took, measured with the robot's speed override at
`at_override` (default 1). Kinds are "ptp" (a horizontal move) and "lift" (a vertical one);
payloads are free labels such as "empty" and "loaded"; both are read in any case. Distances
are millimetres in the rows only; every function here that is not about rows takes metres.

An override is read relative to the table's: a table measured at 0.8 and a robot at 0.4
run at 0.5 of the table's times' speed. Override 0 (or None) means "not set" and reads as 1.

Both clocks give `clock(start, end) -> seconds` over two points (Z up, metres), so the
intercept solver (`intercept.meet`) takes either.
"""
from __future__ import annotations

import bisect
import math

import numpy as np

from nagasim.core.motion import move_time

__all__ = ["RULES", "lookup", "fixed_part", "scaled", "leg_seconds", "table_clock", "profile_clock"]

RULES = ("linear", "fixed")


def _points(rows, kind: str, payload: str | None = None) -> list[tuple[float, float]]:
    kind = kind.lower()
    return sorted((float(d), float(t)) for k, p, d, t in rows
                  if str(k).lower() == kind and (payload is None or str(p).lower() == payload.lower())
                  and float(d) > 0 and float(t) > 0)


def lookup(rows, kind: str, payload: str, d_mm: float) -> float | None:
    """Seconds for a *kind* move of *d_mm* millimetres with *payload*, at the table's override;
    None when the table has no such rows.

    Between rows: linear. A lift outside its rows: the nearest end row scaled by the square
    root of the distance ratio (a short vertical move is mostly acceleration). Any other kind
    below its first row: the first row scaled by the cube root of the ratio; above its last:
    on along the last two rows' slope (one row: through the origin)."""
    points = _points(rows, kind, payload)
    if not points:
        return None
    if d_mm <= 0:
        return 0.0
    (d1, t1), (dn, tn) = points[0], points[-1]
    if kind.lower() == "lift" and not d1 <= d_mm <= dn:
        de, te = (d1, t1) if d_mm < d1 else (dn, tn)
        return te * math.sqrt(d_mm / de)
    if d_mm < d1:
        return t1 * (d_mm / d1) ** (1.0 / 3.0)
    if d_mm > dn:
        if len(points) == 1:
            return tn * d_mm / dn
        dp, tp = points[-2]
        return tn + (tn - tp) / (dn - dp) * (d_mm - dn)
    i = bisect.bisect_left(points, (d_mm, -math.inf))
    if points[i][0] == d_mm:
        return points[i][1]
    (da, ta), (db, tb) = points[i - 1], points[i]
    return ta + (tb - ta) * (d_mm - da) / (db - da)


def fixed_part(rows, kind: str) -> float:
    """The seconds of a *kind* move that the override does not shorten: per payload, the
    least-squares line through its rows met at zero distance, clamped to [0, its shortest
    row's time]; the mean over the payloads with a line (two distinct distances); 0 when none."""
    parts = []
    for payload in sorted({str(r[1]).lower() for r in rows if str(r[0]).lower() == kind.lower()}):
        points = _points(rows, kind, payload)
        d = np.array([p[0] for p in points])
        if len(set(d)) < 2:
            continue
        t = np.array([p[1] for p in points])
        slope = float(np.sum((d - d.mean()) * (t - t.mean())) / np.sum((d - d.mean()) ** 2))
        parts.append(min(max(float(t.mean()) - slope * float(d.mean()), 0.0), points[0][1]))
    return float(np.mean(parts)) if parts else 0.0


def _override(override) -> float:
    if override is None or override == 0:
        return 1.0
    if not override > 0:
        raise ValueError(f"an override is a positive fraction, not {override}")
    return float(override)


def scaled(t100: float, override=1.0, rule: str = "linear", fixed: float = 0.0) -> float:
    """*t100* (seconds at the table's override) at *override* relative to it. "linear":
    t100 / override. "fixed": the *fixed* seconds do not scale, the rest does; a move no
    longer than the fixed part keeps its time. With fixed 0 both rules agree."""
    if rule not in RULES:
        raise ValueError(f"an override rule is one of {', '.join(RULES)}, not '{rule}'")
    o = _override(override)
    if rule == "linear" or t100 <= fixed:
        return t100 / o if rule == "linear" else t100
    return fixed + (t100 - fixed) / o


def _kind_seconds(table: dict, kind: str, payload: str, d_m: float, o: float, rule: str) -> float:
    if d_m <= 0:
        return 0.0
    rows = table.get("rows") or []
    t100 = lookup(rows, kind, payload, d_m * 1000.0)
    if t100 is None:
        raise ValueError(f"timing table '{table.get('name', '')}' has no {kind} rows for payload "
                         f"'{payload}'")
    return scaled(t100, o, rule, fixed_part(rows, kind) if rule == "fixed" else 0.0)


def leg_seconds(table: dict, dxy: float, dz: float = 0.0, dyaw: float = 0.0, payload: str = "empty",
                override=1.0, rule: str = "linear", yaw_speed: float | None = None,
                lifts: int = 1) -> float:
    """Seconds for one leg: a horizontal move of *dxy* metres (ptp rows) while the tool turns
    *dyaw* degrees at *yaw_speed* degrees a second (at the table's override; None: the turn
    is free), so the longer of the two counts, plus *lifts* vertical moves of *dz* metres
    each (lift rows). *override* is the robot's, read relative to the table's `at_override`."""
    o = _override(override) / _override(table.get("at_override", 1.0))
    move = _kind_seconds(table, "ptp", payload, float(dxy), o, rule)
    if yaw_speed and dyaw:
        move = max(move, abs(float(dyaw)) / (float(yaw_speed) * o))
    return move + lifts * _kind_seconds(table, "lift", payload, abs(float(dz)), o, rule)


def table_clock(table: dict, payload: str = "empty", override=1.0, rule: str = "linear",
                lifts: int = 1):
    """`clock(start, end)`: `leg_seconds` from point to point, horizontal over x and y, the
    lift over z."""
    def clock(start, end) -> float:
        step = np.asarray(end, dtype=float) - np.asarray(start, dtype=float)
        return leg_seconds(table, float(np.hypot(step[0], step[1])), float(step[2]), 0.0, payload,
                           override, rule, None, lifts)
    return clock


def profile_clock(speed: float, accel: float, override=1.0):
    """`clock(start, end)`: the straight-line distance on the trapezoid of `motion.move_time`,
    the top speed scaled by *override*."""
    v = float(speed) * _override(override)

    def clock(start, end) -> float:
        d = float(np.linalg.norm(np.asarray(end, dtype=float) - np.asarray(start, dtype=float)))
        return move_time(d, v, float(accel))
    return clock
