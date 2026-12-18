"""The two library-graphics reads the 3D scene needs: a waiting place's seats and the token scale on
them (D1057). The library validator that refuses a bad seat list stays in the product
(`product.libraries.geometry`) and imports `queue_slot_problem` from here, so one rule serves both.
"""
from __future__ import annotations

import math

from nagasim.core.svgsafe import MAX_QUEUE_SLOTS      # one cap for the player and this parser

QUEUE_SLOT_RANGE = (-1.0, 2.0)      # normalised; one footprint beyond the picture each way


def queue_slot_problem(slot) -> str | None:
    """Why one `queue_slots` entry is refused, or None: `[x, y]` or `[x, y, facing]`, finite
    numbers, x and y inside `QUEUE_SLOT_RANGE`."""
    if not (isinstance(slot, list) and len(slot) in (2, 3)
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in slot)):
        return "must be [x, y] or [x, y, facing]"
    if not all(math.isfinite(v) for v in slot):
        return "must hold finite numbers"
    low, high = QUEUE_SLOT_RANGE
    if not all(low <= v <= high for v in slot[:2]):
        return f"x and y must lie in {low:g}..{high:g} (normalised over the picture)"
    return None


def queue_slots(graphics) -> list[tuple[float, float, float | None]]:
    """A graphic's `queue_slots` as `[(x, y, facing or None), ...]`, normalised over the picture
    (facing: degrees clockwise on the plan from +x), or [] when it has none or the field is
    malformed -- a refused list draws the plain queue row, the same in every view (D1057)."""
    raw = graphics.get("queue_slots") if isinstance(graphics, dict) else None
    if not isinstance(raw, list) or not raw or len(raw) > MAX_QUEUE_SLOTS or any(queue_slot_problem(slot) for slot in raw):
        return []
    return [(float(s[0]), float(s[1]), float(s[2]) if len(s) == 3 else None) for s in raw]


SEAT_FILL = 0.9     # a token on a seat is at most this share of the gap to the nearest seat


def seat_scale(points, diameter: float) -> float:
    """The scale (at most 1) of a token *diameter* across drawn on seats at *points* (any one unit:
    scene units, metres, pixels), so neighbours do not overlap (D1057): real seats are 0.55 m
    apart and a token is drawn larger than a person. The player's `seatScale` is the same rule."""
    if len(points) < 2 or not diameter > 0:
        return 1.0
    gap = min(math.dist(a, b) for i, a in enumerate(points) for b in points[i + 1:])
    return min(1.0, SEAT_FILL * gap / diameter)
