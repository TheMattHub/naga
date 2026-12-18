"""Qt-free block outlines (blocks-in-3D, task 1).

The 3D view extrudes these polygons into tiles, so they must not need PySide6. The
canvas (`ui/style.block_path`) keeps its own QPainterPath code so the 2D look stays
bit-identical; a test holds the two within 1 % of each other's area.

Coordinates: a box from (0, 0) to (w, h), y down as on the canvas. Vertices run
top-left, top-right, bottom-right, bottom-left, i.e. a positive shoelace area.
"""
from __future__ import annotations

import math

from nagasim.core.block_registry import BLOCK_REGISTRY

# Geometry shared with ui/style.py (which imports these, so there is one source).
BLOCK_W = 120.0                 # the narrowest block: a short name keeps today's cell
BLOCK_H = 60.0
# The canvas cell a block is drawn in: the 3D view's tile faces and outlines are painted in it.
CANVAS_CELL = (BLOCK_W, BLOCK_H)
CORNER_RADIUS = 12.0            # the accepted mock-up's B+ radius (Phase 13)
DOUBLE_INSET = 5.0              # inset of the inner outline of a "double" block

# The four silhouettes of Phase 13 (D749), sized for a 60-unit-high block and
# scaled with the height: SEIZE a grab notch on the entry side, RELEASE a pointed exit
# side, SEND a folded top-right corner, RECORD a ruled bottom edge (ticks not outline).
CUT_SHAPES = ("seize", "release", "send", "record")
SEIZE_NOTCH = 12.0
RELEASE_POINT = 14.0
SEND_FOLD = 16.0
RECORD_TICK_STEP, RECORD_TICK_INSET = 10.0, 14.0
RECORD_TICKS = (9.0, 6.0)       # long, short, alternating

# Shape per block type; anything unlisted (blank on the spec) is a plain rectangle.
SHAPES = {t: spec.shape for t, spec in BLOCK_REGISTRY.items() if spec.shape}

Point = tuple[float, float]


def shape_of(type_name: str) -> str:
    # A plugin block's own BlockUi.shape wins over the built-in table.
    spec = BLOCK_REGISTRY.get(type_name.upper())
    ui = getattr(spec, "ui", None) if spec is not None else None
    if ui is not None:
        return ui.shape
    return SHAPES.get(type_name.upper(), "rect")


def _arc(cx: float, cy: float, r: float, a0: float, a1: float, n: int) -> list[Point]:
    """n + 1 points on a circle, angles in degrees, y down."""
    out = []
    for i in range(n + 1):
        a = math.radians(a0 + (a1 - a0) * i / n)
        out.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return out


def _rounded_rect(w: float, h: float, r: float, samples: int) -> list[Point]:
    r = min(r, w / 2, h / 2)
    pts: list[Point] = []
    for cx, cy, a0 in ((w - r, r, -90), (w - r, h - r, 0), (r, h - r, 90), (r, r, 180)):
        pts += _arc(cx, cy, r, a0, a0 + 90, samples)
    return pts


def _box(w: float, h: float, radius: float, corners: str, samples: int) -> list[Point]:
    """Rounded on every flat theme; chamfered or notched (cut by radius + 2) under an
    easter-egg chrome, as `style._box` does."""
    if corners == "round" or radius <= 0:
        return _rounded_rect(w, h, radius, samples)
    c = min(radius + 2, w / 4, h / 4)
    l, t, r, b = 0.0, 0.0, w, h
    if corners == "chamfer":
        return [(l + c, t), (r - c, t), (r, t + c), (r, b - c), (r - c, b), (l + c, b),
                (l, b - c), (l, t + c)]
    return [(l + c, t), (r - c, t), (r - c, t + c), (r, t + c), (r, b - c), (r - c, b - c),
            (r - c, b), (l + c, b), (l + c, b - c), (l, b - c), (l, t + c), (l + c, t + c)]


def _toward(a: Point, b: Point, d: float) -> Point:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy) or 1.0
    return (a[0] + dx * d / length, a[1] + dy * d / length)


def _corner_polygon(points, round_corners: bool, samples: int) -> list[Point]:
    """Outline through (x, y, radius) vertices: a radius rounds the corner with a
    quadratic curve on flat themes and cuts it straight otherwise."""
    out: list[Point] = []
    count = len(points)
    for i, (x, y, r) in enumerate(points):
        corner = (x, y)
        if r <= 0:
            out.append(corner)
            continue
        before, after = points[i - 1], points[(i + 1) % count]
        p_in = _toward(corner, before[:2], r)
        p_out = _toward(corner, after[:2], r)
        if not round_corners:
            out += [p_in, p_out]
            continue
        for k in range(samples + 1):
            u = k / samples
            out.append(((1 - u) ** 2 * p_in[0] + 2 * u * (1 - u) * x + u * u * p_out[0],
                        (1 - u) ** 2 * p_in[1] + 2 * u * (1 - u) * y + u * u * p_out[1]))
    return out


def _cut(shape: str, w: float, h: float, corners: str, samples: int) -> list[Point]:
    s = h / BLOCK_H
    cy = h / 2
    rad = min(CORNER_RADIUS, w / 4, h / 4)
    if shape == "seize":
        pts = [(0, 0, rad), (w, 0, rad), (w, h, rad), (0, h, rad),
               (0, 0.68 * h, 0), (SEIZE_NOTCH * s, cy, 0), (0, 0.32 * h, 0)]
    elif shape == "release":
        pts = [(0, 0, rad), (w - RELEASE_POINT * s, 0, 0), (w, cy, 0),
               (w - RELEASE_POINT * s, h, 0), (0, h, rad)]
    elif shape == "send":
        pts = [(0, 0, rad), (w - SEND_FOLD * s, 0, 0), (w, SEND_FOLD * s, 0),
               (w, h, rad), (0, h, rad)]
    else:   # record: the plain box
        pts = [(0, 0, rad), (w, 0, rad), (w, h, rad), (0, h, rad)]
    return _corner_polygon(pts, corners == "round", samples)


def outline(shape: str, w: float, h: float, *, corners: str = "round",
            samples: int = 8) -> list[Point]:
    """Counter-clockwise polygon (positive shoelace area, y down) of a block of
    *shape* in the box (0, 0)-(w, h). An unknown name gives "rect". "double" and
    "motion" return the outer outline only; *corners* ("round", "chamfer", "notch")
    only touches the rectangular shapes and the cut shapes, as on the canvas."""
    samples = max(1, int(samples))
    if shape == "diamond":
        return [(w / 2, 0.0), (w, h / 2), (w / 2, h), (0.0, h / 2)]
    if shape == "pill":
        return _rounded_rect(w, h, h / 2, samples)
    if shape == "cap":
        r = h / 2
        pts: list[Point] = [(r, 0.0), (w, 0.0), (w, h), (r, h)]
        pts += _arc(r, r, r, 90, 270, 2 * samples)[1:-1]
        return pts
    if shape in CUT_SHAPES:
        return _cut(shape, w, h, corners, samples)
    return _box(w, h, CORNER_RADIUS, corners, samples)
