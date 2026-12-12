"""A non-accumulating belt that knows where every item is without time steps
(D1765-D1774).

The belt's travel S(t) is piecewise linear (`Odometer`): constant speed between changes. An item
keeps what it had at its entry, its abscissa then (`s0`), its lateral offset and its yaw, and
its abscissa later is s0 + S(t) - S(t0), held as one offset k = s0 - S(t0) so s(t) = k + S(t).
Items never touch each other: the belt does not accumulate, and an item no one takes falls off
the end.

Everything that happens on the belt is "when S reaches X": an item entering or leaving a
window, an item reaching the end, the next carrier of a chain pitch. They wait in one heap keyed
by that travel, and the belt keeps one wake-up, at S^-1 of the smallest; a speed change moves
that one wake-up and nothing per item. A wake-up fires the entries it was set for by their
travel, never by comparing S(now) with X, so a rounding error neither drops nor repeats one.

`Track` lays the belt on the floor with the CONVEYOR's own `path` pieces (`conveyor_path`):
`track_point(s)`, `heading(s)` and an item's pose with its lateral offset along the normal
(left of travel, as seen on screen, is positive). `as_track` hands the same line to
`robotics.intercept.on_track`. `Odometer`, `Track`, `lane_times` and `lane_draw` are pure; `Belt`
wires them to the event loop (`utils.timeout_at`).
"""
from __future__ import annotations

import heapq
import math
from bisect import bisect_right
from dataclasses import dataclass, field

import numpy as np

from nagasim.core import conveyor_path
from nagasim.core.conveyor_path import Pose

__all__ = ["Odometer", "Track", "BeltItem", "Window", "Belt", "lane_times", "lane_draw",
           "check_lanes", "LANE_KEYS"]


# -- odometer --------------------------------------------------------------------------------

class Odometer:
    """S(t), the belt's travel: breakpoints (t_i, S_i, v_i), S(t) = S_i + v_i (t - t_i) on
    [t_i, t_i+1). A speed is 0 or more; the past is kept, so a pose can be read at any time
    since the first breakpoint (playback)."""

    def __init__(self, t0: float = 0.0, speed: float = 0.0):
        self._t = [float(t0)]
        self._s = [0.0]
        self._v = [_speed(speed)]

    def replay(self, t: float, v: float) -> None:
        """Playback (D1934): a recorded `belt_pose` row's speed, passed over when it comes
        before the last change, where a run's own `set_speed` would raise."""
        if t >= self._t[-1]:
            self.set_speed(t, v)

    @property
    def start(self) -> float:
        """The first breakpoint's time: `travel` reads no earlier."""
        return self._t[0]

    @property
    def speed(self) -> float:
        """The speed after the last change."""
        return self._v[-1]

    def _index(self, t: float) -> int:
        if t < self._t[0]:
            raise ValueError(f"time {t} is before the belt's first breakpoint {self._t[0]}")
        return bisect_right(self._t, t) - 1

    def travel(self, t: float) -> float:
        """S(t)."""
        i = self._index(t)
        return self._s[i] + self._v[i] * (t - self._t[i])

    def set_speed(self, t: float, v: float) -> bool:
        """The speed from *t* on (not before the last change). False when it is already *v*."""
        v = _speed(v)
        if t < self._t[-1]:
            raise ValueError(f"a speed change at {t} comes before the last one at {self._t[-1]}")
        if v == self._v[-1]:
            return False
        if t == self._t[-1]:                    # two changes in one instant: the last one holds
            self._v[-1] = v
            if len(self._v) > 1 and self._v[-2] == v:
                del self._t[-1], self._s[-1], self._v[-1]
            return True
        self._s.append(self.travel(t))
        self._t.append(float(t))
        self._v.append(v)
        return True

    def time_of(self, s: float, now: float) -> float | None:
        """S^-1(s) at or after *now* (no earlier than the last change): *now* when the belt has
        travelled s already, None when it is stopped short of it."""
        t0 = max(float(now), self._t[-1])
        s_now = self._s[-1] + self._v[-1] * (t0 - self._t[-1])
        if s <= s_now:
            return t0
        v = self._v[-1]
        if v <= 0.0:
            return None
        return self._t[-1] + (s - self._s[-1]) / v


def _speed(v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
        raise ValueError(f"a belt speed is a number of 0 or more, not {v!r}")
    return float(v)


# -- track -----------------------------------------------------------------------------------

class Track:
    """The belt's centre line on the floor plan (D1354 frame: x east, y south, metres, heading
    clockwise on screen). *path* is a CONVEYOR `path` (pieces in the belt's unit), *factor*
    metres per belt unit; no path is one straight run. Past either end the line goes on
    straight, so an item jittered upstream of the entry still has a pose."""

    def __init__(self, path=None, start: Pose = Pose(0.0, 0.0, 0.0), factor: float = 1.0):
        self.factor = float(factor)
        self.start = Pose(*start)
        self.segments = [conveyor_path.Segment(seg.kind, seg.length * self.factor,
                                               seg.radius * self.factor, seg.angle, seg.turn)
                         for seg in conveyor_path.parse_path(path or [])]
        self.length = conveyor_path.path_length(self.segments) / self.factor

    def pose(self, s: float, lateral: float = 0.0) -> Pose:
        """The floor pose at abscissa *s* (belt unit), *lateral* (belt unit) to the left of
        travel; the heading is the track's there."""
        run = float(s) * self.factor
        total = self.length * self.factor
        if run < 0.0:
            base = _straight(self.start, run)
        elif run > total:
            base = _straight(conveyor_path.end_pose(self.start, self.segments), run - total)
        else:
            base = conveyor_path.pose_at(self.start, self.segments, run)
        if lateral:
            h = math.radians(base.heading)
            off = float(lateral) * self.factor
            # y is south: the left of travel on screen is the heading turned counter-clockwise
            base = Pose(base.x + off * math.sin(h), base.y - off * math.cos(h), base.heading)
        return base

    def track_point(self, s: float) -> tuple[float, float]:
        p = self.pose(s)
        return (p.x, p.y)

    def heading(self, s: float) -> float:
        return self.pose(s).heading

    def as_track(self):
        """`track(s) -> (point, unit tangent)` for `robotics.intercept` (s in the belt's unit):
        the robot cell frame (`moves.cell_point`: Z up, y NORTH), metres (a lateral offset given to `on_track` is in metres too), so the
        floor's y is negated and intercept's left normal is this left."""
        def track(s):
            p = self.pose(s)
            h = math.radians(p.heading)
            return (np.array([p.x, -p.y, 0.0]), np.array([math.cos(h), -math.sin(h), 0.0]))
        return track


def _straight(pose: Pose, run: float) -> Pose:
    h = math.radians(pose.heading)
    return Pose(pose.x + run * math.cos(h), pose.y + run * math.sin(h), pose.heading)


# -- items and windows -----------------------------------------------------------------------

@dataclass(eq=False)
class BeltItem:
    """An item on a belt: s(t) = offset + S(t). *lateral* in the belt's unit, *yaw* in
    degrees from the belt heading (clockwise on screen, as the heading)."""
    entity: object
    offset: float
    lateral: float
    yaw: float
    t0: float
    on_belt: bool = True

    def s(self, odometer: Odometer, t: float) -> float:
        return self.offset + odometer.travel(t)


@dataclass(eq=False)
class Window:
    """A stretch [start, end) of the belt; *items* are those inside, in the order they came in.
    `on_enter(item, t)` and `on_exit(item, t)` are called as an item crosses; an item taken off
    the belt or falling off its end inside the window leaves *items* with no exit call, but
    with `on_remove(item, t)` when given (line control counts what a sensor holds, D1792)."""
    start: float
    end: float
    on_enter: object = None
    on_exit: object = None
    items: list = field(default_factory=list)
    on_remove: object = None


_ENTER, _EXIT, _END, _PITCH = 0, 1, 2, 3


class Belt:
    """A flow belt on *env*: an odometer, its items, windows and an optional chain pitch.

    `on_end(item)` is called when an item reaches *length* (it is off the belt by then);
    `on_pitch()` every *pitch* of travel from the travel when the pitch was set, the first at
    once. Speed changes come through `set_speed(t, v)`; `speed_listeners` are called with
    (t, v) after each one that changes the speed, `end_listeners` with (item, t) after an item
    falls off the end, and *line* is the `linecontrol.Line` that sets its speed, if any.
    """

    def __init__(self, env, length: float, speed: float, track: Track | None = None,
                 on_end=None):
        self.env = env
        self.length = float(length)
        self.odometer = Odometer(env.now, speed)
        self.track = track or Track([{"straight": self.length}] if self.length > 0 else None)
        self.on_end = on_end
        self.items: list[BeltItem] = []
        self.windows: list[Window] = []
        self.speed_listeners: list = []
        self.end_listeners: list = []
        self.line = None
        self._heap: list = []
        self._seq = 0
        self._timer = None              # the wake-up in force, and what it was set for
        self._timer_due = None
        self._timer_target = None
        self._armed: dict = {}          # due time -> an unfired wake-up, adopted when due again
        self._pitch = 0.0
        self._pitch_from = 0.0
        self._pitch_count = 0
        self._on_pitch = None
        self.entered = 0
        self.fell_off = 0
        self.taken = 0

    # -- reading -------------------------------------------------------------------------------

    @property
    def speed(self) -> float:
        return self.odometer.speed

    def s(self, item: BeltItem, t: float | None = None) -> float:
        return item.s(self.odometer, self.env.now if t is None else t)

    def pose(self, item: BeltItem, t: float | None = None) -> Pose:
        """The item's floor pose: its point and its own yaw added to the track heading."""
        p = self.track.pose(self.s(item, t), item.lateral)
        return Pose(p.x, p.y, p.heading + item.yaw)

    def between(self, a: float, b: float, t: float | None = None) -> list[BeltItem]:
        """Items on the belt with a <= s < b at *t* (default now), most downstream first."""
        t = self.env.now if t is None else t
        found = [(self.s(i, t), i) for i in self.items if a <= self.s(i, t) < b]
        return [i for _, i in sorted(found, key=lambda pair: -pair[0])]

    # -- changing ------------------------------------------------------------------------------

    def enter(self, entity, along: float = 0.0, lateral: float = 0.0, yaw: float = 0.0) -> BeltItem:
        """Put *entity* on the belt now at abscissa *along* (0 is the entry)."""
        now = self.env.now
        item = BeltItem(entity, float(along) - self.odometer.travel(now), float(lateral),
                        float(yaw), now)
        self.items.append(item)
        self.entered += 1
        s = float(along)
        for window in self.windows:
            self._plan_window(item, window, s, now)
        self._push(self.length - item.offset, _END, item)
        self._arm()
        return item

    def remove(self, item: BeltItem) -> None:
        """Take *item* off the belt (a robot picked it): its crossings are dropped."""
        if not item.on_belt:
            return
        item.on_belt = False
        self.items.remove(item)
        self._leave_windows(item)
        self.taken += 1

    def _leave_windows(self, item):
        now = self.env.now
        for window in self.windows:
            if item in window.items:
                window.items.remove(item)
                if window.on_remove is not None:
                    window.on_remove(item, now)

    def add_window(self, start: float, end: float, on_enter=None, on_exit=None,
                   on_remove=None) -> Window:
        if not end > start:
            raise ValueError(f"a window ends after it starts, not [{start}, {end})")
        window = Window(float(start), float(end), on_enter, on_exit, on_remove=on_remove)
        self.windows.append(window)
        now = self.env.now
        for item in list(self.items):
            self._plan_window(item, window, self.s(item, now), now)
        self._arm()
        return window

    def set_pitch(self, pitch: float, on_pitch) -> None:
        """Call *on_pitch* every *pitch* of travel from now, the first at once; 0 stops it."""
        self._pitch, self._on_pitch = float(pitch), on_pitch
        self._pitch_from, self._pitch_count = self.odometer.travel(self.env.now), 0
        self._heap = [e for e in self._heap if e[2] != _PITCH]
        heapq.heapify(self._heap)
        if self._pitch > 0:
            self._push(self._pitch_from, _PITCH, None)
        self._arm()

    def set_speed(self, t: float, v: float) -> None:
        """The belt runs at *v* from *t* (now or later; a later change waits for its time)."""
        _speed(v)
        if t > self.env.now:
            from nagasim.core.utils import timeout_at
            timeout_at(self.env, t).callbacks.append(lambda _e: self.set_speed(self.env.now, v))
            return
        now = self.env.now
        if not self.odometer.set_speed(now, v):
            return
        self._arm()
        for listener in list(self.speed_listeners):
            listener(now, self.odometer.speed)

    # -- events ------------------------------------------------------------------------------

    def _plan_window(self, item, window, s, now):
        if s < window.start:
            self._push(window.start - item.offset, _ENTER, (item, window))
        elif s < window.end:
            window.items.append(item)
            if window.on_enter is not None:
                window.on_enter(item, now)
        else:
            return
        self._push(window.end - item.offset, _EXIT, (item, window))

    def _push(self, target, kind, payload):
        self._seq += 1
        heapq.heappush(self._heap, (target, self._seq, kind, payload))

    def _arm(self):
        """Point the one wake-up at the smallest pending travel."""
        heap = self._heap
        while heap and heap[0][2] != _PITCH and not _live(heap[0]):
            heapq.heappop(heap)
        if not heap:
            self._timer = None
            return
        target = heap[0][0]
        now = self.env.now
        due = self.odometer.time_of(target, now)
        if due is None:
            self._timer = None
            return
        if self._timer is not None and self._timer_due == due and self._timer_target == target:
            return
        event = self._armed.get(due)
        if event is None:
            from nagasim.core.utils import timeout_at
            event = timeout_at(self.env, due)
            event.callbacks.append(self._fire)
            self._armed[due] = event
        self._timer, self._timer_due, self._timer_target = event, due, target

    def _fire(self, event):
        for due, armed in list(self._armed.items()):
            if armed is event:
                del self._armed[due]
                break
        if event is not self._timer:
            return                      # set for a travel a speed change has moved
        target, self._timer = self._timer_target, None
        heap, now = self._heap, self.env.now
        while heap and heap[0][0] <= target:
            _, _, kind, payload = heapq.heappop(heap)
            if kind == _PITCH:
                self._pitch_count += 1
                self._push(self._pitch_from + self._pitch_count * self._pitch, _PITCH, None)
                if self._on_pitch is not None:
                    self._on_pitch()
                continue
            if kind == _END:
                item = payload
                if not item.on_belt:
                    continue
                item.on_belt = False
                self.items.remove(item)
                self._leave_windows(item)
                self.fell_off += 1
                if self.on_end is not None:
                    self.on_end(item)
                for listener in list(self.end_listeners):
                    listener(item, now)
                continue
            item, window = payload
            if not item.on_belt:
                continue
            if kind == _ENTER:
                window.items.append(item)
                if window.on_enter is not None:
                    window.on_enter(item, now)
            elif item in window.items:
                window.items.remove(item)
                if window.on_exit is not None:
                    window.on_exit(item, now)
        self._arm()


def _live(entry) -> bool:
    payload = entry[3]
    item = payload if entry[2] == _END else payload[0]
    return item.on_belt


# -- lanes -----------------------------------------------------------------------------------

LANE_KEYS = frozenset({"lateral", "intervals", "start", "end", "missing", "yaw", "jitter",
                       "types", "score", "reject_below", "reject_type"})
_JITTER_KEYS = frozenset({"along", "lateral", "yaw"})


def _num(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def check_lanes(lanes) -> list[str]:
    """What is wrong with a CREATE's `lanes` list, one text per fault (empty: none)."""
    if not isinstance(lanes, list) or not lanes:
        return ["lanes must be a non-empty list of lanes"]
    out = []
    for i, lane in enumerate(lanes):
        where = f"lane {i}"
        if not isinstance(lane, dict):
            out.append(f"{where} is not an object")
            continue
        for key in sorted(set(lane) - LANE_KEYS):
            out.append(f"{where}: unknown key {key!r}")
        intervals = lane.get("intervals")
        if (not isinstance(intervals, list) or not intervals
                or not all(_num(x) and x >= 0 for x in intervals) or not sum(intervals) > 0):
            out.append(f"{where}: intervals must be a list of times of 0 or more, not all 0")
        for key in ("lateral", "yaw", "start", "end", "reject_below"):
            if key in lane and lane[key] is not None and not _num(lane[key]):
                out.append(f"{where}: {key} must be a number")
        if _num(lane.get("start", 0)) and lane.get("start", 0) < 0:
            out.append(f"{where}: start must be 0 or more")
        missing = lane.get("missing", 0)
        if not _num(missing) or not 0 <= missing < 1:
            out.append(f"{where}: missing must be a probability from 0 up to (not including) 1")
        jitter = lane.get("jitter", {})
        if not isinstance(jitter, dict) or set(jitter) - _JITTER_KEYS or not all(
                _num(v) and v >= 0 for v in jitter.values()):
            out.append(f"{where}: jitter is {{along, lateral, yaw}}, each 0 or more")
        types = lane.get("types", [])
        if not isinstance(types, list) or not all(isinstance(t, str) and t for t in types):
            out.append(f"{where}: types must be a list of entity type names")
        score = lane.get("score")
        if score is not None and (not isinstance(score, dict) or set(score) != {"mean", "sd"}
                                  or not all(_num(v) for v in score.values()) or score["sd"] < 0):
            out.append(f"{where}: score is {{mean, sd}}, sd 0 or more")
        if "reject_type" in lane and not (isinstance(lane["reject_type"], str) and lane["reject_type"]):
            out.append(f"{where}: reject_type must be an entity type name")
    return out


def lane_times(intervals, start: float = 0.0, end: float | None = None):
    """A lane's arrival times: *start*, then each interval in turn, cycling, up to (not
    including) *end*. Each time is *start* plus the sum of the intervals so far, summed
    afresh per cycle so a long run does not drift."""
    intervals = [float(x) for x in intervals]
    cycle = sum(intervals)
    k = 0
    while True:
        base = start + (k // len(intervals)) * cycle
        t = base + sum(intervals[:k % len(intervals)])
        if end is not None and t >= end:
            return
        yield t
        k += 1


def lane_draw(rng, lane: dict, deterministic: bool = False) -> dict | None:
    """One arrival of *lane*: None when the product is missing, else its `along`, `lateral`,
    `yaw` and `score`. Five draws every time, in this order (missing, along, lateral, yaw,
    score), so changing one setting does not move the others' draws; *deterministic* draws
    nothing: no product is missing, no jitter, the score at its mean."""
    jitter = lane.get("jitter") or {}
    score = lane.get("score")
    lateral, yaw = float(lane.get("lateral", 0.0)), float(lane.get("yaw", 0.0))
    if deterministic:
        return {"along": 0.0, "lateral": lateral, "yaw": yaw,
                "score": float(score["mean"]) if score else 1.0}
    u, a, b, c = rng.random(), rng.random(), rng.random(), rng.random()
    z = float(rng.standard_normal())
    if u < float(lane.get("missing", 0.0)):
        return None

    def spread(key, r):
        half = float(jitter.get(key, 0.0))
        return (2.0 * r - 1.0) * half

    value = 1.0
    if score:
        value = min(1.0, max(0.0, float(score["mean"]) + float(score["sd"]) * z))
    return {"along": spread("along", a), "lateral": lateral + spread("lateral", b),
            "yaw": yaw + spread("yaw", c), "score": value}
