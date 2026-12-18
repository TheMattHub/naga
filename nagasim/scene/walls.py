"""The solid pieces of a wall segment, gaps cut out: the 3D scene's walls (`scene3d`) and the
product's Blender film script (`product/film3d/walls.py`) cut walls with this one rule.

Stdlib only: Blender's Python imports it for the films, and has no simpy or PySide6
(`tests/render3d/test_blender_imports.py`).
"""
from __future__ import annotations

import math

__all__ = ["wall_pieces"]


def wall_pieces(seg: dict, default_t: float):
    """The solid pieces of one segment as (a, b, thickness) centre-line pairs, gaps cut out.

    Outer ends grow by half a thickness so corners close; gap edges do not.
    """
    (ax, ay), (bx, by) = seg["a"], seg["b"]
    length = math.dist((ax, ay), (bx, by))
    ux, uy = (bx - ax) / length, (by - ay) / length
    t = seg.get("thickness", default_t)
    cuts = sorted((max(0.0, g[0]), min(length, g[1])) for g in seg.get("gaps", []))
    spans, at = [], 0.0
    for g0, g1 in cuts:
        if g0 - at > 1e-3:
            spans.append((at, g0))
        at = max(at, g1)
    if length - at > 1e-3:
        spans.append((at, length))
    out = []
    for s0, s1 in spans:
        e0 = s0 - (t / 2 if s0 == 0.0 else 0.0)
        e1 = s1 + (t / 2 if s1 == length else 0.0)
        out.append(((ax + ux * e0, ay + uy * e0), (ax + ux * e1, ay + uy * e1), t))
    return out
