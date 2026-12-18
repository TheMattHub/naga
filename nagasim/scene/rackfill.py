"""Rack fill for the 3D view (D1652-D1654): slot geometry and the fill rule.

Pure geometry and numpy: no Qt, so Studio and the web page's exporter share it.
"""
from __future__ import annotations

import math
import zlib
from typing import NamedTuple

import numpy as np

DEFAULT_FILL = 0.6


class Slot(NamedTuple):
    """A load position in local metres: x along the footprint, y up, z across."""
    x: float
    y: float
    z: float
    level: int


def rack_slots(rack: dict, size_m: tuple[float, float]) -> list[Slot]:
    """Slots level by level (bottom first), spread evenly along the length."""
    length = float(size_m[0])
    per_level = int(rack["bays"]) * int(rack["slots_per_bay"])
    if per_level <= 0:
        return []
    cell = length / per_level
    return [Slot((i + 0.5) * cell - length / 2.0, float(y), 0.0, lvl)
            for lvl, y in enumerate(rack["levels_m"]) for i in range(per_level)]


def fill_order(slots: list[Slot], block: str) -> list[int]:
    """A full permutation of the slot indices: bottom level first, seeded within a level.

    The order is nested on purpose: a fuller rack holds every slot of an emptier
    one, so a rising stock adds loads and never makes them jump.
    """
    rng = np.random.default_rng(zlib.crc32(block.encode()))
    by_level: dict[int, list[int]] = {}
    for i, s in enumerate(slots):
        by_level.setdefault(s.level, []).append(i)
    order: list[int] = []
    for lvl in sorted(by_level):
        idx = by_level[lvl]
        order.extend(idx[int(p)] for p in rng.permutation(len(idx)))
    return order


def permille(fraction: float) -> int:
    """*fraction* as the hosted page receives it: per mille, half up, clamped to 0..1000."""
    return min(1000, max(0, math.floor(float(fraction) * 1000.0 + 0.5)))


def shown(fraction: float | None, n: int) -> int:
    """How many of *n* slots hold a load at *fraction* (None: none): its per mille `p`, then
    `(p * n + 500) // 1000`, in integers. The page computes the same from the same per mille
    (D1655), so Studio and the page never differ by a load at a half slot."""
    if fraction is None:
        return 0
    return (permille(fraction) * int(n) + 500) // 1000


def filled(slots: list[Slot], fraction: float | None, block: str) -> list[int]:
    """The slot indices holding a load: the first `shown(fraction, n)` of the order."""
    return fill_order(slots, block)[:shown(fraction, len(slots))]


def amount_of(fill, has_stock: bool) -> str | float | None:
    """A block's `fill` as "stock" or a fraction in 0..1; the default (no amount) is stock where
    there is stock, else DEFAULT_FILL. None for a value E_FILL refuses, which the caller draws
    as the default and warns about: a display key never breaks the view (checkpoint C1)."""
    if isinstance(fill, dict):
        if set(fill) - {"amount", "item", "from"}:
            return None     # a stray key is E_FILL's shape case: the default, with a warning
        fill = fill.get("amount")
    if fill is None:
        return "stock" if has_stock else DEFAULT_FILL
    if fill == "stock":
        return "stock"
    if fill == "empty":
        return 0.0
    if isinstance(fill, (int, float)) and not isinstance(fill, bool) and 0.0 <= fill <= 1.0:
        return float(fill)
    return None
