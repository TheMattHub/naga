"""Pick-and-place for a robot cell serving belts, as pure functions and readers
(D1760-D1764, D1777-D1781, D1795-D1796; one module since D1936): which products and pockets
are candidates and in what order, where the tool goes to serve several cups at once, the cell's
settings and clock, and the KPIs of its frames. No engine state, no Qt; positions in metres,
angles in degrees counter-clockwise from above, as in `nagasim.core.handling`."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from nagasim.core.handling import turned
from nagasim.core.motion import move_time
from nagasim.core.robotics import timing
from nagasim.core.utils import is_finite_number

__all__ = ["WILDCARD", "REJECT", "ROW", "Item", "Pocket", "Key", "Policy", "PICK_PRESETS",
           "PLACE_PRESETS", "compatible", "pickable", "carrier_pockets", "open_pockets",
           "policy", "rank", "exit_key", "urgency", "serve_order",
           "DEFAULT_YAW_OFFSETS", "YAW_BAND", "Alignment", "yaw_candidates",
           "spread_heading", "align", "cup_order", "mirror", "Area", "Moves", "Plan",
           "Clock", "read_area", "read_moves", "read_plan", "read_clock",
           "vertical_path", "move_path", "MODES", "STRATEGIES", "ON_LIMIT",
           "DEFAULT_YAW_SPEED", "cell_kpis", "belt_kpis", "zone_counts"]


# == Candidates and their order (select) ================================================
#
# Candidates of a pick or place area and their order (D1760-D1762).
#
# A candidate is a product (`Item`) or a free pocket of a carrier (`Pocket`) whose centre is in the
# area's search window; the caller (the robot cell) gives its world position and `to_exit`, the
# distance along the flow to the area's exit (negative past it). Types match unless either side is
# the reject type; a wildcard or no type matches anything; types compare without case, since
# the engine upper-cases entity types (D1776). Only the pockets of a carrier's lowest free
# priority level are open, so a carrier fills in layers; a pocket's capacity, type, priority and
# angle come from `handling.read_carrier`'s slots (D1776).
#
# A ranking policy is one shape, `{filter, key, then}` (D1760):
#
# - `filter`: `{"band": [low, high], "axis": "y", "else": <policy>}` keeps the candidates strictly
#   inside a lateral band, and with `else` ranks everything by that policy while the band is empty;
#   `{"max_fill": n}` keeps the pockets of carriers holding at most n products.
# - `key` and each `then`: a name or `{"by", "ascending": true, "row": 0}`, `by` one of `exit`,
#   `x`, `y`, `nearest_tool`, `carrier_fill` (products in the carrier) and `carrier_fill_ratio`. A
#   `row` above 0 groups values into rows of that width (5 mm puts one row of products together).
# - `preset`: start from a named preset and replace the fields given (`filter` merges).
#
# Every policy is a preset below or the one user policy (upstream first), which needs no
# code. An area's urgency is how soon its first candidate is lost (D1761).


WILDCARD = "any"
REJECT = "reject"
ROW = 0.005             # products within 5 mm along the flow are one row (design doc)
_KEYS = ("exit", "x", "y", "nearest_tool", "carrier_fill", "carrier_fill_ratio")


@dataclass(frozen=True)
class Item:
    """A product in an area: world position, distance to the area's exit, type, own angle."""
    id: object
    x: float
    y: float
    to_exit: float
    type: str | None = None
    angle: float = 0.0


@dataclass(frozen=True)
class Pocket:
    """A pocket of a carrier in an area, with its carrier's fill (a snapshot from the engine)."""
    carrier: object
    index: int
    x: float
    y: float
    to_exit: float
    capacity: int = 1
    count: int = 0
    type: str | None = None
    priority: int = 0
    angle: float = 0.0
    carrier_fill: int = 0
    carrier_capacity: int = 0

    @property
    def free(self) -> bool:
        return self.count < self.capacity


def _fold(name):
    return None if name is None else str(name).casefold()


def compatible(item_type, pocket_type, *, wildcard=WILDCARD, reject=REJECT) -> bool:
    """Whether a product of *item_type* may go into a pocket of *pocket_type* (or be picked for
    that type): never a reject on either side; a wildcard or no type matches anything. Names
    compare without case: `REJECT`, `Reject` and `reject` are one type (D1776)."""
    item, pocket, wildcard, reject = (_fold(t) for t in (item_type, pocket_type, wildcard, reject))
    if item == reject or pocket == reject:
        return False
    if item in (None, wildcard) or pocket in (None, wildcard):
        return True
    return item == pocket


def pickable(items, want=None, **types) -> tuple:
    """The items a robot may pick for type *want* (None: any good product)."""
    return tuple(i for i in items if compatible(i.type, want, **types))


def carrier_pockets(carrier, slots, x, y, yaw, to_exit, *, heading=0.0,
                    counts=None) -> tuple[Pocket, ...]:
    """The pockets of carrier *carrier* whose middle is at world (*x*, *y*), turned by *yaw*,
    *to_exit* from the area's exit. *slots* are `handling.read_carrier(...).slots` (capacity,
    type, priority and angle per slot), or bare places `(x, y, angle)` such as
    `handling.layout_places` gives (one each, any type, priority 0); *heading* is the flow
    direction, so a pocket's own exit distance follows its offset along the flow; *counts* go by
    slot index (default: empty). A pocket's angle is its slot's turned by *yaw*."""
    slots = list(slots)
    world = turned([(sl[0], sl[1], sl[2]) for sl in slots], yaw)
    counts = list(counts) if counts is not None else [0] * len(world)
    if len(counts) != len(world):
        raise ValueError("counts must give one entry per slot")
    c, s = math.cos(math.radians(heading)), math.sin(math.radians(heading))

    def field_of(sl, name, default):
        return getattr(sl, name, default)
    fill, cap = sum(counts), sum(field_of(sl, "capacity", 1) for sl in slots)
    return tuple(Pocket(carrier, k, x + dx, y + dy, to_exit - (dx * c + dy * s),
                        capacity=field_of(sl, "capacity", 1), count=n, type=field_of(sl, "type", None),
                        priority=field_of(sl, "priority", 0), angle=a, carrier_fill=fill,
                        carrier_capacity=cap)
                 for k, ((dx, dy, a), sl, n) in enumerate(zip(world, slots, counts)))


def open_pockets(pockets, item_type=..., **types) -> tuple[Pocket, ...]:
    """The free pockets at each carrier's lowest free priority level (D1762), in input order;
    with *item_type*, only those a product of that type may go into. The level is taken
    before the type, so a product never skips a layer that is not its own."""
    lowest: dict = {}
    for p in pockets:
        if p.free:
            lowest[p.carrier] = min(lowest.get(p.carrier, p.priority), p.priority)
    return tuple(p for p in pockets if p.free and p.priority == lowest[p.carrier]
                 and (item_type is ... or compatible(item_type, p.type, **types)))


@dataclass(frozen=True)
class Key:
    by: str
    ascending: bool = True
    row: float = 0.0


@dataclass(frozen=True)
class Policy:
    keys: tuple[Key, ...]
    band: tuple[float, float] | None = None
    band_axis: str = "y"
    max_fill: int | None = None
    otherwise: Policy | None = field(default=None)


_SHARED = {
    "exit": {"key": {"by": "exit", "row": ROW}, "then": "nearest_tool"},
    "y_high_first": {"key": {"by": "y", "ascending": False}, "then": "exit"},
    "y_low_first": {"key": {"by": "y"}, "then": "exit"},
}
PICK_PRESETS = {
    **_SHARED,
    "x_low_first": {"key": {"by": "x", "row": ROW}, "then": "nearest_tool"},
    "x_high_first": {"key": {"by": "x", "ascending": False, "row": ROW}, "then": "nearest_tool"},
    "band": {"filter": {"band": None}, "key": {"by": "x", "ascending": False}, "then": "exit"},
    "band_else_exit": {"filter": {"band": None, "else": "exit"},
                       "key": {"by": "x", "ascending": False}, "then": "exit"},
}
PLACE_PRESETS = {
    **_SHARED,
    "x_low_first": {"key": {"by": "x", "row": ROW}, "then": "exit"},
    "x_high_first": {"key": {"by": "x", "ascending": False, "row": ROW}, "then": "exit"},
    "emptiest_carrier": {"key": "carrier_fill_ratio", "then": "x"},
    "only_empty": {"filter": {"max_fill": 0}, "key": "carrier_fill", "then": "exit"},
    "fill_limit": {"filter": {"max_fill": None}, "key": "carrier_fill", "then": "exit"},
}


def _key(spec) -> Key:
    if isinstance(spec, str):
        spec = {"by": spec}
    if not isinstance(spec, dict) or set(spec) - {"by", "ascending", "row"}:
        raise ValueError(f"a key is a name or {{by, ascending, row}}, not {spec!r}")
    by = spec.get("by")
    if by not in _KEYS:
        raise ValueError(f"unknown key {by!r}; known: {', '.join(_KEYS)}")
    row = float(spec.get("row", 0.0))
    if not row >= 0:
        raise ValueError(f"key row must be 0 or more, not {row!r}")
    return Key(by, bool(spec.get("ascending", True)), row)


def policy(spec, side: str = "pick") -> Policy:
    """The `Policy` of *spec*: a preset name of *side* (`pick` or `place`) or a policy dict
    (module docstring). Raises ValueError for one it cannot read."""
    presets = {"pick": PICK_PRESETS, "place": PLACE_PRESETS}.get(side)
    if presets is None:
        raise ValueError(f"side must be pick or place, not {side!r}")
    if isinstance(spec, str):
        spec = {"preset": spec}
    if not isinstance(spec, dict) or set(spec) - {"preset", "filter", "key", "then"}:
        raise ValueError(f"a policy is {{preset, filter, key, then}}, not unknown fields in {spec!r}")
    if "preset" in spec:
        base = presets.get(spec["preset"])
        if base is None:
            raise ValueError(f"unknown preset {spec['preset']!r}; known: {', '.join(presets)}")
        merged = {**base, **{k: v for k, v in spec.items() if k != "preset"}}
        if isinstance(base.get("filter"), dict) and isinstance(spec.get("filter"), dict):
            merged["filter"] = {**base["filter"], **spec["filter"]}
        spec = merged
    then = spec.get("then", [])
    then = then if isinstance(then, list) else [then]
    keys = tuple(_key(k) for k in [spec.get("key", "exit"), *then])
    filt = spec.get("filter") or {}
    if not isinstance(filt, dict) or set(filt) - {"band", "axis", "else", "max_fill"}:
        raise ValueError(f"a filter is {{band, axis, else}} or {{max_fill}}, not {filt!r}")
    band = None
    if "band" in filt:
        b = filt["band"]
        if not (isinstance(b, (list, tuple)) and len(b) == 2 and float(b[0]) < float(b[1])):
            raise ValueError(f"this policy needs filter.band [low, high] with low < high, not {b!r}")
        band = (float(b[0]), float(b[1]))
    axis = filt.get("axis", "y")
    if axis not in ("x", "y"):
        raise ValueError(f"band axis must be x or y, not {axis!r}")
    max_fill = None
    if "max_fill" in filt:
        if not (isinstance(filt["max_fill"], int) and filt["max_fill"] >= 0):
            raise ValueError(f"this policy needs filter.max_fill, a count of 0 or more, "
                             f"not {filt['max_fill']!r}")
        max_fill = filt["max_fill"]
    otherwise = policy(filt["else"], side) if filt.get("else") is not None else None
    return Policy(keys, band, axis, max_fill, otherwise)


def _value(c, key: Key, tool) -> float:
    if key.by == "nearest_tool":
        v = math.hypot(c.x - tool[0], c.y - tool[1])
    elif key.by == "carrier_fill":
        v = getattr(c, "carrier_fill", 0)
    elif key.by == "carrier_fill_ratio":
        cap = getattr(c, "carrier_capacity", 0)
        v = getattr(c, "carrier_fill", 0) / cap if cap else 0.0
    else:
        v = getattr(c, "to_exit" if key.by == "exit" else key.by)
    if key.row > 0:
        v = math.floor(v / key.row + 0.5)      # half up, not Python's half-even round
    return v if key.ascending else -v


def rank(candidates, pol: Policy, tool=(0.0, 0.0)) -> tuple:
    """*candidates* filtered and ordered by *pol*; *tool* is the tool's current (x, y) for the
    `nearest_tool` key. Full ties keep the input order."""
    kept = list(candidates)
    if pol.max_fill is not None:
        kept = [c for c in kept if getattr(c, "carrier_fill", 0) <= pol.max_fill]
    if pol.band is not None:
        lo, hi = pol.band
        inside = [c for c in kept if lo < getattr(c, pol.band_axis) < hi]
        if not inside and pol.otherwise is not None:
            return rank(kept, pol.otherwise, tool)
        kept = inside
    return tuple(sorted(kept, key=lambda c: tuple(_value(c, k, tool) for k in pol.keys)))


def exit_key(to_exit: float, speed: float) -> float:
    """How soon a candidate leaves its area: seconds on a moving belt, metres on a stopped one
    (where it cannot leave; the distance still orders it)."""
    return to_exit / abs(speed) if speed else to_exit


def urgency(ranked, speed: float) -> float:
    """An area's urgency (D1761): the exit key of its most urgent candidate, whatever the
    ranking policy; infinity when it has none."""
    return min((exit_key(c.to_exit, speed) for c in ranked), default=math.inf)


def serve_order(urgencies) -> list[int]:
    """Indices of the areas in the order they are served: most urgent first, ties in list
    order."""
    return sorted(range(len(urgencies)), key=lambda i: urgencies[i])


# == Where the tool goes (align) ========================================================
#
# Where the tool goes: yaw candidates, multi-cup alignment and cup choice (D1763-D1764).
#
# Cups are tool-frame offsets `(x, y[, angle])` as `handling.read_tool(...).cups` gives them;
# `tcp` is that tool's `tcp`, the point the robot is commanded with (D1753, D1776). Targets are
# `select.Item` or `select.Pocket` (anything with `x`, `y`, `to_exit`).
#
# Concurrent alignment is an exhaustive search: for each seed target (most urgent first), each yaw
# (least rotation first) and each cup as the anchor on the seed, every other cup takes the nearest
# unused target within the tolerance. Full mappings are scored by an optional axis bias, then by
# how far downstream the group is (its least downstream target), then by fit error; a later
# mapping replaces the best only when strictly better, so equal scores keep the earlier seed and
# yaw, and a symmetric tool keeps its current turn.


_FIRST = (0, 90, 180, 270, 45, 135, 225, 315)
DEFAULT_YAW_OFFSETS = _FIRST + tuple(a for a in range(15, 360, 15) if a not in _FIRST)
YAW_BAND = 7.5          # degrees of rotation that count as equal, so noise does not flip ties
_EPS = 1e-9
_SAME_M = 1e-6          # cups this close are in the same place


def _turn(a: float, b: float) -> float:
    return abs((b - a + 180.0) % 360.0 - 180.0)


def yaw_candidates(base: float = 0.0, offsets=None, current: float = 0.0) -> tuple[float, ...]:
    """Yaws to try, in [0, 360): *base* (the belt heading, or `spread_heading` on a curve) plus
    each of *offsets* (default `DEFAULT_YAW_OFFSETS`), ordered by the rotation from *current* in
    `YAW_BAND` bands, listing order inside a band."""
    offs = DEFAULT_YAW_OFFSETS if offsets is None else offsets
    yaws = []
    for o in offs:
        y = round((base + o) % 360.0, 9) % 360.0
        if y not in yaws:
            yaws.append(y)
    return tuple(sorted(yaws, key=lambda y: math.floor(_turn(current, y) / YAW_BAND)))


def spread_heading(targets) -> float | None:
    """Heading in degrees of the line through the two farthest-apart *targets*, pointing
    downstream (towards the smaller `to_exit`): the base yaw on a curved belt. None for fewer
    than two."""
    best, pair = -1.0, None
    for i, a in enumerate(targets):
        for b in targets[i + 1:]:
            d = math.hypot(b.x - a.x, b.y - a.y)
            if d > best + _EPS:
                best, pair = d, (a, b)
    if pair is None:
        return None
    a, b = pair if pair[0].to_exit >= pair[1].to_exit else pair[::-1]
    return math.degrees(math.atan2(b.y - a.y, b.x - a.x)) % 360.0


@dataclass(frozen=True)
class Alignment:
    """A tool pose serving every cup at once: the commanded point (*x*, *y*), *yaw*, the
    `(cup, target index)` pairs by cup, and the root-mean-square cup-to-target error."""
    yaw: float
    x: float
    y: float
    pairs: tuple[tuple[int, int], ...]
    rms: float


def _better(a: tuple, b: tuple | None) -> bool:
    if b is None:
        return True
    for u, v in zip(a, b):
        if abs(u - v) > _EPS:
            return u < v
    return False


def align(cups, targets, yaws, tolerance: float, *, tcp=(0.0, 0.0), accept_pair=None,
          accept_pose=None, bias=None) -> Alignment | None:
    """The best pose putting each of *cups* within *tolerance* of a distinct one of *targets*,
    or None. *yaws* in the order to try (`yaw_candidates`); *accept_pair(cup, target_index)*
    gates a pairing (types, a held product's pocket); *accept_pose(x, y, yaw)* gates a pose
    (the area's limit); *bias* `(axis, ascending)` prefers groups low (or high) on a world axis,
    as the ranking policy's axis key does."""
    offs = [(c[0] - tcp[0], c[1] - tcp[1], 0.0) for c in cups]
    n = len(offs)
    if n == 0 or len(targets) < n:
        return None
    ok = accept_pair or (lambda cup, t: True)
    seeds = sorted(range(len(targets)), key=lambda i: targets[i].to_exit)
    best, best_score = None, None
    for s in seeds:
        for yaw in yaws:
            world = turned(offs, yaw)
            for anchor in range(n):
                if not ok(anchor, s):
                    continue
                ox, oy = targets[s].x - world[anchor][0], targets[s].y - world[anchor][1]
                if accept_pose is not None and not accept_pose(ox, oy, yaw):
                    continue
                pairs, err2 = {anchor: s}, 0.0
                for c in range(n):
                    if c == anchor:
                        continue
                    px, py = ox + world[c][0], oy + world[c][1]
                    near, dist = None, tolerance
                    for t, tg in enumerate(targets):
                        if t in pairs.values() or not ok(c, t):
                            continue
                        d = math.hypot(tg.x - px, tg.y - py)
                        if d <= dist:
                            near, dist = t, d
                    if near is None:
                        break
                    pairs[c], err2 = near, err2 + dist * dist
                else:
                    mapped = [targets[t] for t in pairs.values()]
                    score = (max(t.to_exit for t in mapped), math.sqrt(err2 / n))
                    if bias is not None:
                        axis, ascending = bias
                        m = sum(getattr(t, axis) for t in mapped) / n
                        score = (m if ascending else -m, *score)
                    if _better(score, best_score):
                        best_score = score
                        best = Alignment(yaw, ox, oy, tuple(sorted(pairs.items())), score[-1])
    return best


def cup_order(cups, free, target, next_target=None, yaw: float = 0.0, *, order="lookahead",
              tcp=(0.0, 0.0)) -> tuple[int, ...]:
    """The free cups to try for one sequential pick or place on *target* `(x, y)`, best first.
    `order="lookahead"` prefers the cup that leaves another free cup nearest *next_target* (the
    next ranked candidate), ties and no next target in *free* order; a list is a fixed order."""
    free = tuple(free)
    if order != "lookahead":
        return tuple(c for c in order if c in free)
    if next_target is None or len(free) < 2:
        return free
    world = turned([(c[0] - tcp[0], c[1] - tcp[1], 0.0) for c in cups], yaw)

    def gap(c):
        ox, oy = target[0] - world[c][0], target[1] - world[c][1]
        d = min(math.hypot(ox + world[o][0] - next_target[0], oy + world[o][1] - next_target[1])
                for o in free if o != c)
        return round(d / _EPS)
    return tuple(sorted(free, key=gap))


def mirror(cups, tcp, turn: float) -> tuple[int, ...] | None:
    """The tool's rotational symmetry (D1898): with the tool turned *turn* degrees more about
    *tcp*, `p[i]` is the cup standing where cup *i* stood, its angle the same up to a half turn
    (a product is taken as unchanged by one). None when the turned cups do not cover the same
    places, so the turned tool is a different pose."""
    a = math.radians(-turn)
    c, s = math.cos(a), math.sin(a)
    rel = [(x - tcp[0], y - tcp[1], float(rest[0]) if rest else 0.0) for x, y, *rest in cups]
    out = []
    for x, y, ang in rel:
        qx, qy = x * c - y * s, x * s + y * c
        for j, (u, v, b) in enumerate(rel):
            off = (turn + b - ang) % 180.0
            if (j not in out and abs(u - qx) <= _SAME_M and abs(v - qy) <= _SAME_M
                    and min(off, 180.0 - off) <= 1e-6):
                out.append(j)
                break
        else:
            return None
    return tuple(out)


# == The cell's settings and clock (cell) ===============================================
#
# The robot cell's settings and its clock, as pure readers (D1777-D1781).
#
# A PICKCELL block (`nagasim/core/blocks/pickcell.py`) is one robot with a tool, pick areas and
# place areas. Its own lengths are metres and its times seconds, as a robot record's are, whatever
# the model's units; the belts it reads keep theirs, and the block converts at that boundary.
#
# An area is a stretch of one FLOWBELT: `{belt, from, length, width, lateral, height, search}`.
# `from` and `length` run along the belt from its entry, `width` across it centred `lateral` to
# the left of its centre line, `height` is where the tool meets a product or a pocket, and
# `search: {start, length}` is the stretch whose items are candidates, from `from` (`start` may be
# negative: the search begins upstream of the area; it may run past the exit). The area itself is
# the robot's software limit: the tool's centre must be inside it when it meets a target and when
# it stops tracking it.
#
# One gated move is hover (horizontal, the tool turning meanwhile), descend, grip or release,
# track (the tool follows the belt for a fixed time), lift. Its path counts the hover and the
# tracking at their length and each vertical leg h as (pi - 3) h: the two corners of a leg are
# blended as quarter arcs of radius h, each saving (2 - pi / 2) h (D1780).


MODES = ("sequential", "concurrent")
STRATEGIES = ("pick_first", "plan_first")
ON_LIMIT = ("drop", "stop")
_AREA_KEYS = {"belt", "from", "length", "width", "lateral", "height", "search", "speed_adjust"}
_MOVE_KEYS = {"lift", "multi_pick_lift", "tracking_pick", "tracking_place", "tolerance_pick",
              "tolerance_place", "pick_angles", "place_angles", "on_limit"}
_TIMING_KEYS = {"table", "override_pick", "override_place", "rule", "yaw_speed"}
# #2212, D1898: a tool's turn is never free. With no `yaw_speed` and no robot yaw axis, the
# delta's tool axis of the bundled line (a4) is the stand-in.
DEFAULT_YAW_SPEED = 1200.0


def _number(value, what: str, *, low: float | None = 0.0, above: bool = False) -> float:
    if not is_finite_number(value):
        raise ValueError(f"{what} must be a number, not {value!r}")
    value = float(value)
    if low is not None and (value <= low if above else value < low):
        raise ValueError(f"{what} must be {'above' if above else 'at least'} {low:g}, not {value:g}")
    return value


@dataclass(frozen=True)
class Area:
    """A pick or place area, metres along and across its belt."""
    belt: str
    start: float
    length: float
    width: float
    lateral: float = 0.0
    height: float = 0.0
    search_start: float = 0.0
    search_length: float = 0.0
    speed_adjust: float = 0.0       # a place area's line-control request (D1793); 0: none

    @property
    def end(self) -> float:
        return self.start + self.length

    @property
    def window(self) -> tuple[float, float]:
        """The search stretch along the belt, metres from its entry."""
        a = self.start + self.search_start
        return (a, a + self.search_length)

    def across(self, lateral: float) -> bool:
        return abs(lateral - self.lateral) <= self.width / 2.0 + 1e-12


def read_area(spec, where: str = "area") -> Area:
    """The `Area` of one entry of `pick_areas` or `place_areas`. Raises ValueError."""
    if not isinstance(spec, dict) or set(spec) - _AREA_KEYS:
        raise ValueError(f"{where} must be {{{', '.join(sorted(_AREA_KEYS))}}}")
    belt = spec.get("belt")
    if not isinstance(belt, str) or not belt.strip():
        raise ValueError(f"{where}: belt must name a FLOWBELT block")
    start = _number(spec.get("from", 0.0), f"{where}: from")
    length = _number(spec.get("length"), f"{where}: length", above=True)
    width = _number(spec.get("width"), f"{where}: width", above=True)
    lateral = _number(spec.get("lateral", 0.0), f"{where}: lateral", low=None)
    height = _number(spec.get("height", 0.0), f"{where}: height", low=None)
    search = spec.get("search") or {}
    if not isinstance(search, dict) or set(search) - {"start", "length"}:
        raise ValueError(f"{where}: search must be {{start, length}}")
    s0 = _number(search.get("start", 0.0), f"{where}: search start", low=None)
    sl = _number(search.get("length", length - s0), f"{where}: search length", above=True)
    if start + s0 < 0:
        raise ValueError(f"{where}: the search starts before the belt's entry")
    adjust = _number(spec.get("speed_adjust", 0.0), f"{where}: speed_adjust")
    if adjust >= 1:
        raise ValueError(f"{where}: speed_adjust is a fraction of the line's speed, below 1")
    return Area(belt.strip(), start, length, width, lateral, height, s0, sl, adjust)


@dataclass(frozen=True)
class Moves:
    """How each gated move goes: lifts in metres, tracking in seconds, tolerances in metres,
    angles in degrees (offsets from the belt's heading; None: `DEFAULT_YAW_OFFSETS`)."""
    lift: float = 0.02
    multi_pick_lift: float = 0.02
    tracking_pick: float = 0.1
    tracking_place: float = 0.1
    tolerance_pick: float = 0.01
    tolerance_place: float = 0.01
    pick_angles: tuple | None = None
    place_angles: tuple | None = None
    on_limit: str = "drop"


def _angles(value, what):
    if value is None:
        return None
    if not isinstance(value, list) or not value or not all(is_finite_number(a) for a in value):
        raise ValueError(f"{what} must be a non-empty list of degrees")
    return tuple(float(a) for a in value)


def read_moves(spec) -> Moves:
    """The `Moves` of a cell's `moves`; absent keys keep their defaults (`multi_pick_lift`
    defaults to `lift`). Raises ValueError."""
    spec = spec or {}
    if not isinstance(spec, dict) or set(spec) - _MOVE_KEYS:
        raise ValueError(f"moves must be {{{', '.join(sorted(_MOVE_KEYS))}}}")
    d = Moves()
    lift = _number(spec.get("lift", d.lift), "moves: lift")
    on_limit = spec.get("on_limit", d.on_limit)
    if on_limit not in ON_LIMIT:
        raise ValueError(f"moves: on_limit is one of {', '.join(ON_LIMIT)}, not {on_limit!r}")
    return Moves(
        lift, _number(spec.get("multi_pick_lift", lift), "moves: multi_pick_lift"),
        _number(spec.get("tracking_pick", d.tracking_pick), "moves: tracking_pick"),
        _number(spec.get("tracking_place", d.tracking_place), "moves: tracking_place"),
        _number(spec.get("tolerance_pick", d.tolerance_pick), "moves: tolerance_pick"),
        _number(spec.get("tolerance_place", d.tolerance_place), "moves: tolerance_place"),
        _angles(spec.get("pick_angles"), "moves: pick_angles"),
        _angles(spec.get("place_angles"), "moves: place_angles"), on_limit)


@dataclass(frozen=True)
class Plan:
    """The strategy: `pick_first`, or `plan_first` with how many to pick (0: one per cup) of
    which type (None: any good product)."""
    strategy: str = "pick_first"
    count: int = 0
    type: str | None = None


def read_plan(strategy, plan) -> Plan:
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy is one of {', '.join(STRATEGIES)}, not {strategy!r}")
    plan = plan or {}
    if not isinstance(plan, dict) or set(plan) - {"count", "type"}:
        raise ValueError("plan must be {count, type}")
    count = plan.get("count", 0)
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError(f"plan count must be a whole number of 0 or more, not {count!r}")
    kind = plan.get("type")
    if kind is not None and not (isinstance(kind, str) and kind.strip()):
        raise ValueError("plan type must be an entity type name")
    return Plan(strategy, count, kind.strip() if kind else None)


class Clock:
    """Seconds of the two parts of a move: `hover(dxy, dyaw, loaded, seq)` (a horizontal move
    while the tool turns, the longer counts) and `vertical(dz, loaded, seq)`. *seq* is "pick" or
    "place", choosing the override of that sequence (D1781)."""

    def __init__(self, *, table=None, speed=None, accel=None, override_pick=1.0,
                 override_place=1.0, rule="linear", yaw_speed=None):
        self.table, self.speed, self.accel = table, speed, accel
        self.override = {"pick": override_pick, "place": override_place}
        self.rule, self.yaw_speed = rule, yaw_speed

    def _o(self, seq) -> float:
        o = self.override[seq]
        return 1.0 if not o else float(o)

    def hover(self, dxy: float, dyaw: float, loaded: bool, seq: str) -> float:
        o = self._o(seq)
        if self.table is not None:
            return timing.leg_seconds(self.table, dxy, 0.0, dyaw, "loaded" if loaded else "empty",
                                      o, self.rule, self.yaw_speed, lifts=0)
        move = move_time(dxy, self.speed * o, self.accel)
        if self.yaw_speed and dyaw:
            move = max(move, abs(dyaw) / (self.yaw_speed * o))
        return move

    def vertical(self, dz: float, loaded: bool, seq: str) -> float:
        dz = abs(dz)
        if self.table is not None:
            return timing.leg_seconds(self.table, 0.0, dz, 0.0, "loaded" if loaded else "empty",
                                      self._o(seq), self.rule, None, lifts=1)
        return move_time(dz, self.speed * self._o(seq), self.accel)


def _yaw_axis_speed(robot) -> float | None:
    """The robot's tool-turning axis speed in degrees a second: its last axis when its task
    turns the tool (four axes and up), else None."""
    axes = getattr(robot, "axes", None)
    if not axes or getattr(robot, "task", "xyz") == "xyz":
        return None
    return float(axes[-1].speed)


def read_clock(spec, robot=None) -> Clock:
    """The cell's clock: `timing.table` (a table record, inline) when given, else the robot's
    profile (its record's `tcp_speed` and `tcp_accel`). The tool turns at `timing.yaw_speed`,
    else the robot's yaw axis speed, else `DEFAULT_YAW_SPEED` (D1898). Raises ValueError."""
    spec = spec or {}
    if not isinstance(spec, dict) or set(spec) - _TIMING_KEYS:
        raise ValueError(f"timing must be {{{', '.join(sorted(_TIMING_KEYS))}}}")
    rule = spec.get("rule", "linear")
    if rule not in timing.RULES:
        raise ValueError(f"timing rule is one of {', '.join(timing.RULES)}, not {rule!r}")
    overrides = {}
    for key in ("override_pick", "override_place"):
        overrides[key] = _number(spec.get(key, 1.0), f"timing: {key}")
    yaw_speed = spec.get("yaw_speed")
    if yaw_speed is not None:
        yaw_speed = _number(yaw_speed, "timing: yaw_speed", above=True)
    else:
        yaw_speed = _yaw_axis_speed(robot) or DEFAULT_YAW_SPEED
    table = spec.get("table")
    if table is not None:
        if not isinstance(table, dict) or not isinstance(table.get("rows"), list) or not table["rows"]:
            raise ValueError("timing table must be {name, rows: [[kind, payload, mm, s], ...], "
                             "at_override}")
        for row in table["rows"]:
            if not (isinstance(row, list) and len(row) == 4 and all(is_finite_number(v) for v in row[2:])):
                raise ValueError(f"a timing table row is [kind, payload, mm, s], not {row!r}")
        for payload in ("empty", "loaded"):
            for kind in ("ptp", "lift"):
                if timing.lookup(table["rows"], kind, payload, 1.0) is None:
                    raise ValueError(f"timing table has no {kind} rows for payload '{payload}'")
        return Clock(table=table, rule=rule, yaw_speed=yaw_speed, **overrides)
    speed = getattr(robot, "tcp_speed", None)
    accel = getattr(robot, "tcp_accel", None)
    if not speed or not accel:
        raise ValueError("give timing.table, or a robot whose record has tcp_speed and tcp_accel")
    return Clock(speed=float(speed), accel=float(accel), rule=rule, yaw_speed=yaw_speed, **overrides)


def vertical_path(h: float) -> float:
    """A vertical leg's path with its two blended corners: h - 2 (2 - pi / 2) h."""
    return (math.pi - 3.0) * abs(h)


def move_path(hover: float, descend: float, track: float, lift: float) -> float:
    """One gated move's path in metres (module docstring)."""
    return hover + track + vertical_path(descend) + vertical_path(lift)


# == The KPIs (kpis) ====================================================================
#
# The pick-and-place KPIs as pure functions over the rows a run keeps
# (D1795-D1796): a PICKCELL's moves and what fell off a FLOWBELT's end. The frames in
# `nagasim.core.outputs` call these; tests call them on hand-made rows.
#
# Times are in the model's time unit, *sec* seconds each; only the rows at or after the warm-up
# *t0* count, and rates are per minute of [t0, t1].


_NAN = float("nan")


def _stats(values):
    if not values:
        return _NAN, _NAN, _NAN
    return min(values), sum(values) / len(values), max(values)


def cell_kpis(log, first_move, t0: float, t1: float, sec: float) -> dict:
    """One cell's row from its move log (`{t, path, cycle}` per move, `cycle` in seconds on
    the place that empties the tool, else None): cycle time min, mean and max; path per cycle
    (every move since the previous emptying place, metres); manoeuvres per minute, the cycles
    over the minutes from the first move (or the warm-up's end, if later) to *t1*, at most
    60 / the shortest cycle and at least 60 / the longest."""
    moves = [row for row in log if row["t"] >= t0]
    cycles, paths, path = [], [], 0.0
    for row in moves:
        path += row["path"]
        if row["cycle"] is not None:
            cycles.append(row["cycle"])
            paths.append(path)
            path = 0.0
    lo, mean, hi = _stats(cycles)
    start = t0 if first_move is None else max(t0, first_move)
    minutes = (t1 - start) * sec / 60.0
    per_min = len(cycles) / minutes if cycles and minutes > 0 else _NAN
    return {"Moves": len(moves), "Cycles": len(cycles),
            "Min Cycle": lo / sec, "Avg Cycle": mean / sec, "Max Cycle": hi / sec,
            "Avg Cycle Path": _stats(paths)[1], "Max Cycle Path": _stats(paths)[2],
            "Manoeuvres Per Min": per_min,
            "Max Manoeuvres Per Min": 60.0 / lo if cycles and lo > 0 else _NAN,
            "Min Manoeuvres Per Min": 60.0 / hi if cycles and hi > 0 else _NAN,
            "First Move": _NAN if first_move is None else first_move}


def belt_kpis(missed, rejected, carriers, placed, t0: float, t1: float, sec: float) -> dict:
    """One belt's row from what fell off its end: *missed* (t, lateral, travel) per good
    product no one took, *rejected* t per reject, *carriers* (t, state) per carrier, *placed*
    (t, travel) per product leaving in a carrier. Missed per minute is over [t0, t1]; travel
    is from a product's creation to its leaving the belt's end, alone or in its carrier."""
    missed = [m for m in missed if m[0] >= t0]
    states = [s for t, s in carriers if t >= t0]
    minutes = (t1 - t0) * sec / 60.0
    m_lo, m_mean, m_hi = _stats([m[2] for m in missed])
    p_lo, p_mean, p_hi = _stats([p[1] for p in placed if p[0] >= t0])
    return {"Missed": len(missed), "Rejected": sum(1 for t in rejected if t >= t0),
            "Missed Per Min": len(missed) / minutes if minutes > 0 else _NAN,
            "Full Carriers": states.count("full"), "Partial Carriers": states.count("partial"),
            "Empty Carriers": states.count("empty"),
            "Min Missed Travel": m_lo, "Avg Missed Travel": m_mean, "Max Missed Travel": m_hi,
            "Min Placed Travel": p_lo, "Avg Placed Travel": p_mean, "Max Placed Travel": p_hi}


def zone_counts(laterals, width: float, count: int) -> list[tuple[int, float, float, int]]:
    """Missed products by lateral zone: the belt's *width*, centred on its line, cut into
    *count* zones from the right edge looking downstream (lateral -width / 2) to the left; a
    product outside the width counts in the nearer edge zone. (zone from 1, from, to, missed)."""
    step = width / count
    counts = [0] * count
    for lateral in laterals:
        k = math.floor((lateral + width / 2.0) / step)
        counts[min(count - 1, max(0, k))] += 1
    return [(k + 1, -width / 2.0 + k * step, -width / 2.0 + (k + 1) * step, n)
            for k, n in enumerate(counts)]
