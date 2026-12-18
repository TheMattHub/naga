"""Triangulation and the extruded mesh of a block's tile (blocks-in-3D).

Qt-free: numpy only, so the geometry is testable without a window.
The tile is centred on the origin; canvas y maps to world +z, as in scene3d.to_world.
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-9


def _cross(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _area(poly) -> float:
    return sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1])) / 2


def clean(poly):
    """Drop consecutive duplicate and collinear middle points (arcs repeat their junctions)."""
    pts = [tuple(map(float, p)) for p in poly]
    changed = True
    while changed and len(pts) >= 3:
        changed = False
        out = []
        for p in pts:
            if not out or abs(p[0] - out[-1][0]) > _EPS or abs(p[1] - out[-1][1]) > _EPS:
                out.append(p)
        if len(out) > 1 and abs(out[0][0] - out[-1][0]) <= _EPS and abs(out[0][1] - out[-1][1]) <= _EPS:
            out.pop()
        pts = out
        keep = []
        n = len(pts)
        for i, p in enumerate(pts):
            a, b = pts[i - 1], pts[(i + 1) % n]
            scale = max(abs(b[0] - a[0]), abs(b[1] - a[1]), 1.0)
            if n >= 3 and abs(_cross(a, p, b)) <= _EPS * scale:
                changed = True
            else:
                keep.append(p)
        if changed:
            pts = keep
    return pts


def _inside(p, a, b, c) -> bool:
    return _cross(a, b, p) >= -_EPS and _cross(b, c, p) >= -_EPS and _cross(c, a, p) >= -_EPS


def triangulate(poly):
    """Ear clipping of a CCW polygon; returns index triples into `poly`."""
    n = len(poly)
    distinct = {(round(x / _EPS), round(y / _EPS)) for x, y in poly}
    if n < 3 or len(distinct) < 3 or abs(_area(list(poly))) < _EPS:
        raise ValueError("degenerate polygon")
    rest = list(range(n))
    tris = []
    while len(rest) > 3:
        for k in range(len(rest)):
            i, j, l = rest[k - 1], rest[k], rest[(k + 1) % len(rest)]
            a, b, c = poly[i], poly[j], poly[l]
            if _cross(a, b, c) <= _EPS:
                continue
            if any(m not in (i, j, l) and _inside(poly[m], a, b, c) for m in rest):
                continue
            tris.append((i, j, l))
            del rest[k]
            break
        else:
            raise ValueError("polygon cannot be triangulated")
    tris.append(tuple(rest))
    return tris


def tile_geometry(poly, width_m: float, depth_m: float, height_m: float):
    """Prism of `poly` (a box-space outline): top face, side walls, no bottom.

    Returns float32 positions, normals, texcoords and uint32 indices. Top texcoords map the
    outline's bounding box to (0..1, 0..1). A degenerate outline falls back to the rectangle.
    """
    try:
        pts = clean(poly)
        tris = triangulate(pts)
    except ValueError:
        pts = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        tris = triangulate(pts)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, y0 = min(xs), min(ys)
    bw, bh = (max(xs) - x0) or 1.0, (max(ys) - y0) or 1.0
    uvs = [((x - x0) / bw, (y - y0) / bh) for x, y in pts]
    ring = [((u - 0.5) * width_m, (v - 0.5) * depth_m) for u, v in uvs]

    pos, nor, tex, idx = [], [], [], []
    for (x, z), uv in zip(ring, uvs):
        pos.append((x, height_m, z)); nor.append((0, 1, 0)); tex.append(uv)
    # World y is up, so a triangle CCW in the (x, z) plane faces down: reverse it.
    for a, b, c in tris:
        idx += [a, c, b]

    n = len(ring)
    perim = [0.0]
    for i in range(n):
        (xa, za), (xb, zb) = ring[i], ring[(i + 1) % n]
        perim.append(perim[-1] + float(np.hypot(xb - xa, zb - za)))
    total = perim[-1] or 1.0
    for i in range(n):
        (xa, za), (xb, zb) = ring[i], ring[(i + 1) % n]
        dx, dz = xb - xa, zb - za
        ln = float(np.hypot(dx, dz)) or 1.0
        nrm = (dz / ln, 0.0, -dx / ln)               # outward for a CCW ring
        base = len(pos)
        u0, u1 = perim[i] / total, perim[i + 1] / total
        pos += [(xa, 0.0, za), (xb, 0.0, zb), (xb, height_m, zb), (xa, height_m, za)]
        nor += [nrm] * 4
        tex += [(u0, 0.0), (u1, 0.0), (u1, 1.0), (u0, 1.0)]
        idx += [base, base + 2, base + 1, base, base + 3, base + 2]
    return (np.array(pos, np.float32), np.array(nor, np.float32),
            np.array(tex, np.float32), np.array(idx, np.uint32))


def tile_parts(poly, width_m: float, depth_m: float, height_m: float):
    """`tile_geometry` split into its top face and its side walls, each (positions, normals,
    texcoords, triangles as an (m, 3) index array into its own vertices): the top carries
    the face image, the sides a plain colour. The split follows `tile_geometry`'s order (the
    top ring first, then four vertices a wall), kept here so no caller depends on it."""
    positions, normals, texcoords, indices = tile_geometry(poly, width_m, depth_m, height_m)
    ring = len(positions) // 5          # n top vertices, then 4 per ring edge
    cut = 3 * (ring - 2)                # the top's n - 2 triangles come first
    top = (positions[:ring], normals[:ring], texcoords[:ring], indices[:cut].reshape(-1, 3))
    sides = (positions[ring:], normals[ring:], texcoords[ring:],
             (indices[cut:] - ring).reshape(-1, 3))
    return top, sides
