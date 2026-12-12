"""Meeting a moving target: one solver, `meet`, for any move-time function and any target path,
and the paths of an item on a straight or curved belt. Pure: no engine.

`meet(move_time, start, path)` finds the earliest t with move_time(start, path(t)) <= t: a robot
leaving *start* now reaches the point the target holds at t no later than the target does. It
scans in fixed steps and bisects the first step that makes it, so it needs no fixed point to
converge (a fixed point t <- move_time(start, path(t)) creeps when the belt is fast against the
robot) and takes any clock: `timing.table_clock`, `timing.profile_clock`, or a robot's own
joint-space time, as `intercept_ptp` gives it.

A track is `track(s) -> (point, unit tangent)` in metres, Z up; `on_track` turns it into the path
of an item that is at abscissa s0 at t = 0, moves at a constant speed and rides `lateral` metres
to the left of the track's line, along the track's normal, so the offset turns with the track.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from nagasim.core.robotics.chain import _DOWN, Robot, _rot, ik

__all__ = ["Meeting", "meet", "line_track", "arc_track", "on_track", "Intercept", "intercept_ptp"]

_UP = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class Meeting:
    t: float                 # seconds from now
    target: object           # path(t)
    seconds: float           # move_time(start, target), at most t


def meet(move_time, start, path, t_max: float = 60.0, step: float = 0.05,
         tol: float = 1e-6) -> Meeting | None:
    """The earliest t in [0, t_max] at which a move from *start* (`move_time(start, path(t))`,
    None when it cannot be made) arrives by t: the first *step* that makes it, then bisection
    to *tol*. None when no step up to *t_max*, the end of the target's window, makes it."""
    lo, t = None, 0.0
    while t <= t_max + 1e-12:
        target = path(t)
        seconds = move_time(start, target)
        if seconds is not None and seconds <= t:
            break
        # rounded so a long scan does not drift off the step grid
        lo, t = t, round(t + step, 10)
    else:
        return None
    hi = t
    if lo is not None:
        while hi - lo > tol:
            mid = (lo + hi) / 2.0
            sec = move_time(start, path(mid))
            if sec is not None and sec <= mid:
                hi = mid
            else:
                lo = mid
        target = path(hi)
        seconds = move_time(start, target)
    return Meeting(hi, target, seconds)


def line_track(origin, direction):
    """A straight track from *origin* along *direction*."""
    origin = np.asarray(origin, dtype=float)
    direction = np.asarray(direction, dtype=float)
    direction = direction / np.linalg.norm(direction)
    return lambda s: (origin + direction * s, direction)


def arc_track(centre, radius: float, angle: float, turn: int = 1):
    """A circular track about *centre* (horizontal, at the centre's height) of *radius*,
    starting at *angle* radians from +x and turning counter-clockwise (*turn* 1) or
    clockwise (-1) seen from above."""
    centre = np.asarray(centre, dtype=float)
    sign = 1.0 if turn >= 0 else -1.0

    def track(s):
        a = angle + sign * s / radius
        radial = np.array([math.cos(a), math.sin(a), 0.0])
        return centre + radius * radial, sign * np.array([-math.sin(a), math.cos(a), 0.0])
    return track


def on_track(track, s0: float, speed: float, lateral: float = 0.0):
    """`path(t)`: the item at abscissa s0 + speed t on *track*, *lateral* metres to the left
    of the track's line (Z up)."""
    def path(t):
        point, tangent = track(s0 + speed * t)
        if not lateral:
            return point
        left = np.cross(_UP, tangent)
        return point + lateral * left / np.linalg.norm(left)
    return path


@dataclass(frozen=True)
class Intercept:
    t: float
    point: np.ndarray
    q: np.ndarray
    seconds: float


def intercept_ptp(robot: Robot, base: np.ndarray, q_start, belt, yaw_deg=0.0,
                  payload_kg=0.0, t_max=60.0) -> Intercept | None:
    """The earliest t at which a PTP from *q_start* reaches the point of *belt* (a
    `moves.BeltLine`) it meets, the tool down and turned *yaw_deg* clockwise: `meet` on the
    robot's own PTP time, with the joints the meeting pose solves to. None when no t in
    [0, t_max] is reachable."""
    # moves imports this module, so the way back is taken at call time.
    from nagasim.core.robotics.moves import ptp_seconds
    q_start = np.asarray(q_start, dtype=float)
    inv = np.linalg.inv(base)
    turn = _rot((0, 0, 1), -math.radians(float(yaw_deg))) @ _DOWN

    def joints(point):
        frame = np.eye(4)
        frame[:3, :3] = turn
        frame[:3, 3] = point
        return ik(robot, inv @ frame, q_start)

    def seconds(_start, point):
        q = joints(point)
        return None if q is None else ptp_seconds(robot, q_start, q, payload_kg)

    # The belt's own line, not line_track: its direction is taken as given, unnormalised.
    got = meet(seconds, q_start, lambda t: belt.origin + belt.direction * (belt.s0 + belt.speed * t), t_max)
    if got is None:
        return None
    return Intercept(got.t, got.target, joints(got.target), got.seconds)
