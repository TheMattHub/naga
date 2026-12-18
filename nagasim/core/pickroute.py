"""Pick routes in one block of parallel aisles, and the orders they walk (roadmap item G, D2125).

The block: `aisles` parallel aisles `pitch_m` apart (centre to centre), each `length_m` long with
`slots` pick positions; a front cross aisle at y = 0 and a back one at y = length_m. Position k of
aisle a stands at (a * pitch_m, (k + 0.5) * length_m / slots), the slot-centre convention of the
storage map (`core/storagemap.py`). The depot is the front of aisle 0, (0, 0). Walking is on the
floor: levels, turns, aisle width and picker acceleration are left out, and so are pickers blocking
each other and stock per item and slot.

Route rules, as the routing literature states them (Hall 1993; Petersen and Aase 2004; De Koster,
Le-Duc and Roodbergen 2007), counting only aisles that hold a pick:

* `traversal` (S-shape): every picked aisle end to end; with an odd count the last one is a return;
* `return`: every picked aisle in and out from the front, up to its farthest pick;
* `largest_gap`: the outer picked aisles end to end; every other picked aisle skips its largest gap;
* `optimal`: the shortest route (Ratliff and Rosenthal 1983), a dynamic programme over the aisles.

Pure: no simulation, no I/O. Randomness is the caller's numpy Generator.
"""
from __future__ import annotations

import functools
import math

from nagasim.core.expressions import (MAX_PICK_AISLES, MAX_PICK_LINES, MAX_PICK_POSITIONS,
                                      MAX_PICK_WORK)
from nagasim.core.numbers import is_finite_number
from nagasim.core.storagemap import class_bands

__all__ = ["RULES", "Block", "place", "route_length", "position_shares", "draw_picks",
           "order_distance", "mean_distance"]

RULES = ("traversal", "return", "largest_gap", "optimal")
MEAN_ORDERS = 1000          # orders behind the deterministic-mode mean (D2127)
MIN_MEAN_ORDERS = 100       # fewer would make that mean too rough: refused instead (#2357)
# Work units of one exact route per aisle: at most 8 corner states x 9 cross-aisle choices x 5
# ways through the aisle (`_optimal`). A rule is linear in the aisles: one unit each (#2357).
OPTIMAL_UNITS_PER_AISLE = 360


class Block:
    """One block's geometry, checked."""

    def __init__(self, aisles, slots, length_m, pitch_m):
        for name, value in (("aisles", aisles), ("slots", slots)):
            if not _whole(value) or value < 1:
                raise ValueError(f"{name} must be a whole number >= 1; got {value!r}")
        for name, value in (("length_m", length_m), ("pitch_m", pitch_m)):
            # #2358: an infinite length or pitch would walk forever, or find no route.
            if not is_finite_number(value) or not value > 0:
                raise ValueError(f"{name} must be a finite number > 0; got {value!r}")
        if aisles > MAX_PICK_AISLES:
            raise ValueError(f"aisles {aisles:g} exceeds the limit of {MAX_PICK_AISLES}")
        if aisles * slots > MAX_PICK_POSITIONS:
            raise ValueError(f"aisles x slots = {aisles * slots:g} exceeds the limit of "
                             f"{MAX_PICK_POSITIONS} positions")
        self.aisles, self.slots = int(aisles), int(slots)
        self.length, self.pitch = float(length_m), float(pitch_m)

    def y(self, k: int) -> float:
        return (k + 0.5) * self.length / self.slots


def _whole(value) -> bool:
    return is_finite_number(value) and float(value).is_integer()


def place(block: Block, aisle: int, k: int) -> tuple[float, float]:
    """(x, y) of position *k* of *aisle*."""
    return (aisle * block.pitch, block.y(k))


def _by_aisle(block: Block, picks) -> dict[int, list[float]]:
    """{aisle: sorted distinct y} of the picks; two lines at one position are one stop."""
    out: dict[int, set] = {}
    for aisle, k in picks:
        if not (0 <= aisle < block.aisles and 0 <= k < block.slots):
            raise ValueError(f"no position {k} in aisle {aisle}")
        out.setdefault(int(aisle), set()).add(block.y(int(k)))
    return {a: sorted(ys) for a, ys in out.items()}


def route_length(block: Block, picks, rule: str) -> float:
    """Metres from the depot through every pick and back, by *rule*."""
    if rule not in RULES:
        raise ValueError(f"unknown rule '{rule}'; one of: {', '.join(RULES)}")
    aisles = _by_aisle(block, picks)
    if not aisles:
        return 0.0
    if rule == "optimal":
        return _optimal(block, aisles)
    length, last = block.length, max(aisles)
    across = 2.0 * last * block.pitch          # out to the farthest picked aisle and back
    if rule == "return":
        return across + sum(2.0 * ys[-1] for ys in aisles.values())
    if rule == "traversal":
        count = len(aisles)
        if count % 2 == 0:
            return across + count * length
        return across + (count - 1) * length + 2.0 * aisles[last][-1]
    first = min(aisles)                        # largest_gap
    if first == last:
        return across + 2.0 * aisles[last][-1]
    inside = 0.0
    for a, ys in aisles.items():
        if a not in (first, last):
            inside += 2.0 * (length - max(_gaps(ys, length)))
    return across + 2.0 * length + inside


def _gaps(ys: list[float], length: float) -> list[float]:
    return [ys[0], *(b - a for a, b in zip(ys, ys[1:])), length - ys[-1]]


# -- the shortest route --------------------------------------------------------------------------
# The route is a connected multigraph on the ladder with every degree even (Ratliff and Rosenthal
# 1983). Left to right, the state after aisle j is what the rest needs to know about its front and
# back corner: each corner's degree (0, odd, even and above 0) and whether the two lie in one piece.
# The transitions are worked out here from that definition (a small union of four corners), not
# copied from the paper's tables; tests/test_pickroute.py checks them against brute force.

_ZERO, _ODD, _EVEN = 0, 1, 2


def _add(degree: int, k: int) -> int:
    if k == 0:
        return degree
    odd = (degree == _ODD) != (k % 2 == 1)
    return _ODD if odd else _EVEN


def _aisle_options(ys: list[float], length: float) -> list[tuple[float, int, int, bool]]:
    """(cost, front degree added, back degree added, joins front and back) of each way to cover
    the aisle's points *ys*. Only the cheapest split in the middle is kept: every middle split
    has the same effect on the corners."""
    options = [(length, 1, 1, True), (2.0 * length, 2, 2, True)]
    if not ys:
        return [(0.0, 0, 0, False), *options]
    options.append((2.0 * ys[-1], 2, 0, False))                   # from the front only
    options.append((2.0 * (length - ys[0]), 0, 2, False))         # from the back only
    if len(ys) > 1:
        gap = max(b - a for a, b in zip(ys, ys[1:]))
        options.append((2.0 * (length - gap), 2, 2, False))      # both ends, skipping a gap
    return options


def _optimal(block: Block, aisles: dict[int, list[float]]) -> float:
    length, last = block.length, max(aisles)
    # The depot counts as a point at the front of aisle 0, so the route must touch it.
    points = {a: list(ys) for a, ys in aisles.items()}
    points[0] = [0.0, *points.get(0, [])]
    states: dict[tuple, float] = {}
    for cost, fa, fb, joined in _aisle_options(points[0], length):
        _keep(states, (_add(_ZERO, fa), _add(_ZERO, fb), joined), cost)
    for j in range(1, last + 1):
        nxt: dict[tuple, float] = {}
        options = _aisle_options(points.get(j, []), length)
        for (front, back, joined), base in states.items():
            for hf in range(3):
                for hb in range(3):
                    if _add(front, hf) == _ODD or _add(back, hb) == _ODD:
                        continue                          # a corner left behind must be even
                    step = base + (hf + hb) * block.pitch
                    for cost, fa, fb, through in options:
                        state = _advance(front, back, joined, hf, hb, fa, fb, through)
                        if state is not None:
                            _keep(nxt, state, step + cost)
        states = nxt
    best = min((cost for (front, back, joined), cost in states.items()
                if _ODD not in (front, back) and (front, back) != (_ZERO, _ZERO)
                and (joined or _ZERO in (front, back))), default=None)
    if best is None:
        raise RuntimeError("no closed route found")       # unreachable: return always closes
    return best


def _keep(states: dict, state: tuple, cost: float) -> None:
    if cost < states.get(state, float("inf")):
        states[state] = cost


# Pure on a few small integers (under 3000 cases), so cached: a transition then costs a dict
# lookup (#2357).
@functools.lru_cache(maxsize=None)
def _advance(front, back, joined, hf, hb, fa, fb, through):
    """The state at aisle j from the state at aisle j - 1, or None when a piece is left behind."""
    # Corners 0, 1: the old front and back; 2, 3: the new ones.
    parent = list(range(4))

    def find(v):
        while parent[v] != v:
            v = parent[v]
        return v

    def union(u, v):
        parent[find(u)] = find(v)

    if front != _ZERO and back != _ZERO and joined:
        union(0, 1)
    if hf:
        union(0, 2)
    if hb:
        union(1, 3)
    new_front, new_back = _add(_ZERO, hf + fa), _add(_ZERO, hb + fb)
    if through:
        union(2, 3)
    live = [v for v, d in ((2, new_front), (3, new_back)) if d != _ZERO]
    if not live:
        return None
    for old, degree in ((0, front), (1, back)):
        if degree != _ZERO and all(find(old) != find(v) for v in live):
            return None                                   # that piece can never join the rest
    together = len(live) == 2 and find(2) == find(3)
    return (new_front, new_back, together)


# -- orders ----------------------------------------------------------------------------------------

def _check_shares(fast_slots, fast_lines) -> tuple[float, float]:
    for name, value in (("fast_slots", fast_slots), ("fast_lines", fast_lines)):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 < value <= 1:
            raise ValueError(f"{name} must be a share in (0, 1]; got {value!r}")
    return float(fast_slots), float(fast_lines)


@functools.lru_cache(maxsize=64)
def _bands(aisles, slots, length_m, pitch_m, fast_slots) -> tuple[tuple, ...]:
    """Positions (aisle, k) in classes: ordered by one-way walk from the depot (x + y, ties by
    index), cut by the storage map's own `class_bands`, fastest band first."""
    block = Block(aisles, slots, length_m, pitch_m)
    positions = [(a, k) for a in range(block.aisles) for k in range(block.slots)]
    order = sorted(range(len(positions)), key=lambda n: (sum(place(block, *positions[n])), n))
    if fast_slots >= 1.0:
        return (tuple(positions[n] for n in order),)
    bands = class_bands({"classes": [fast_slots, 1.0 - fast_slots]}, order)
    if not all(bands):
        raise ValueError(f"a fast share of {fast_slots:g} leaves a class with no position in a "
                         f"block of {len(positions)}")
    return tuple(tuple(positions[n] for n in band) for band in bands)


def _classes(block: Block, fast_slots, fast_lines):
    fast_slots, fast_lines = _check_shares(fast_slots, fast_lines)
    if fast_slots == fast_lines:
        fast_slots = fast_lines = 1.0                    # equal shares: random storage
    bands = _bands(block.aisles, block.slots, block.length, block.pitch, fast_slots)
    return bands, (fast_lines if len(bands) == 2 else 1.0)


def position_shares(block: Block, fast_slots=1.0, fast_lines=1.0) -> dict[tuple, float]:
    """{(aisle, k): probability one line goes there}."""
    bands, fast = _classes(block, fast_slots, fast_lines)
    shares = {p: fast / len(bands[0]) for p in bands[0]}
    if len(bands) == 2:
        shares.update({p: (1.0 - fast) / len(bands[1]) for p in bands[1]})
    return shares


def draw_picks(rng, block: Block, lines: int, fast_slots=1.0, fast_lines=1.0) -> list[tuple]:
    """*lines* positions, with replacement: per line one draw for its class and one for the
    position in it, so the count of draws does not depend on the rule or the shares."""
    bands, fast = _classes(block, fast_slots, fast_lines)
    picks = []
    for _ in range(lines):
        u = rng.random()
        band = bands[0] if len(bands) == 1 or u < fast else bands[1]
        picks.append(band[int(rng.integers(len(band)))])
    return picks


def _lines(lines) -> float:
    """A finite number of lines >= 0; a fractional one is a mean, e.g. DISC's in deterministic
    mode or a typed 2.5 (#2356)."""
    if not is_finite_number(lines) or lines < 0:
        raise ValueError(f"lines must be a finite number >= 0; got {lines!r}")
    if lines > MAX_PICK_LINES:
        raise ValueError(f"lines {lines:g} exceeds the limit of {MAX_PICK_LINES}")
    return float(lines)


def _work(lines: float, rule: str, aisles) -> float:
    """Work units of one order, before it is computed (#2357): its lines, plus its aisles at
    OPTIMAL_UNITS_PER_AISLE for the exact route or one each for a rule."""
    per_aisle = OPTIMAL_UNITS_PER_AISLE if rule == "optimal" else 1
    return math.ceil(lines) + per_aisle * int(aisles)


def _check(lines, rule, aisles, slots, length_m, pitch_m, fast_slots, fast_lines):
    lines = _lines(lines)
    if rule not in RULES:
        raise ValueError(f"unknown rule '{rule}'; one of: {', '.join(RULES)}")
    block = Block(aisles, slots, length_m, pitch_m)
    _classes(block, fast_slots, fast_lines)
    return lines, block


def order_distance(rng, lines, rule, aisles, slots, length_m, pitch_m,
                   fast_slots=1.0, fast_lines=1.0) -> float:
    """Metres walked by one order of *lines* lines drawn from *rng* (PICKROUTE). Fractional
    lines (#2356): floor(lines), plus one with probability equal to the fraction, so the mean
    count is *lines*; that extra draw happens only for a fractional value, so a whole-number
    model's stream is unchanged."""
    lines, block = _check(lines, rule, aisles, slots, length_m, pitch_m, fast_slots, fast_lines)
    if _work(lines, rule, block.aisles) > MAX_PICK_WORK:
        raise ValueError(f"one order of {lines:g} lines over {block.aisles} aisles exceeds the "
                         f"limit of {MAX_PICK_WORK} work units")
    count = math.floor(lines)
    if lines > count and rng.random() < lines - count:
        count += 1
    return route_length(block, draw_picks(rng, block, count, fast_slots, fast_lines), rule)


def _mean_orders(lines: int, rule: str, aisles) -> int:
    """Orders behind the deterministic mean: MEAN_ORDERS, fewer on a block so large that they
    would pass MAX_PICK_WORK, refused below MIN_MEAN_ORDERS (#2357)."""
    orders = min(MEAN_ORDERS, MAX_PICK_WORK // _work(lines, rule, aisles))
    if orders < MIN_MEAN_ORDERS:
        raise ValueError(f"the deterministic mean of {MIN_MEAN_ORDERS} orders of {lines:g} lines "
                         f"over {int(aisles)} aisles by rule '{rule}' exceeds the limit of "
                         f"{MAX_PICK_WORK} work units")
    return int(orders)


def _mean_distance(lines, rule, aisles, slots, length_m, pitch_m, fast_slots, fast_lines,
                   orders=MEAN_ORDERS) -> float:
    import numpy as np

    rng = np.random.default_rng(0)
    return sum(order_distance(rng, lines, rule, aisles, slots, length_m, pitch_m, fast_slots,
                              fast_lines) for _ in range(orders)) / orders


@functools.lru_cache(maxsize=256)
def _cached_mean(*arguments) -> float:
    return _mean_distance(*arguments)


def mean_distance(lines, rule, aisles, slots, length_m, pitch_m, fast_slots=1.0,
                  fast_lines=1.0) -> float:
    """The deterministic-mode value (D2127): the mean of up to 1000 orders from a fixed seed,
    cached by the arguments, so a model calling it for every entity computes it once.
    Fractional lines interpolate the means at floor and ceil (#2356)."""
    lines, _block = _check(lines, rule, aisles, slots, length_m, pitch_m, fast_slots, fast_lines)
    rest = tuple(float(a) if is_finite_number(a) else a
                 for a in (aisles, slots, length_m, pitch_m, fast_slots, fast_lines))

    def at(n: int) -> float:
        return _cached_mean(float(n), rule, *rest, _mean_orders(n, rule, aisles))

    low, high = math.floor(lines), math.ceil(lines)
    if low == high:
        return at(low)
    return (high - lines) * at(low) + (lines - low) * at(high)
