"""Floor placement with the bump: no two footprints overlap or come within gap_m.

Pure Python, no Qt. x east, z south, world metres; yaw in degrees about +Y as in scene3d:
Ry(yaw) turns a footprint's own x axis to (cos, -sin) in (x, z) (`scene3d._rotate_y`), so the
rectangle placed here is the one the 3D view draws.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Footprint:
    name: str
    x: float
    z: float
    w: float
    d: float
    yaw: float = 0.0


def _rect(x, z, w, d, yaw):
    """Centre, half sizes, the own x axis (c, s) and the bounding-circle radius; the own z
    axis is (-s, c)."""
    a = math.radians(yaw)
    c, s = math.cos(a), -math.sin(a)
    return (x, z, w / 2, d / 2, c, s, math.hypot(w, d) / 2)


def corners(f: Footprint) -> list[tuple[float, float]]:
    """The footprint's four corners (x, z), in order round its edge."""
    _, _, hw, hd, c, s, _ = _rect(f.x, f.z, f.w, f.d, f.yaw)
    return [(f.x + u * hw * c - v * hd * s, f.z + u * hw * s + v * hd * c)
            for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def overlaps(a: Footprint, b: Footprint) -> bool:
    """True when the two footprints overlap; touching does not count."""
    return _hit(_rect(a.x, a.z, a.w, a.d, a.yaw), _rect(b.x, b.z, b.w, b.d, b.yaw))


def _hit(p, q):
    """Separating-axis test; touching counts as free."""
    px, pz, phw, phd, pc, ps, pr = p
    qx, qz, qhw, qhd, qc, qs, qr = q
    dx, dz = qx - px, qz - pz
    if dx * dx + dz * dz >= (pr + qr) ** 2:
        return False
    for ux, uz in ((pc, ps), (-ps, pc), (qc, qs), (-qs, qc)):
        rp = phw * abs(pc * ux + ps * uz) + phd * abs(-ps * ux + pc * uz)
        rq = qhw * abs(qc * ux + qs * uz) + qhd * abs(-qs * ux + qc * uz)
        if abs(dx * ux + dz * uz) >= rp + rq - 1e-9:
            return False
    return True


_RINGS: dict[int, list[tuple[int, int]]] = {}


def _ring(k):
    """Integer offsets on square ring k, nearest first, then by angle from +x, then (i, j)."""
    r = _RINGS.get(k)
    if r is None:
        pts = {(i, j) for i in range(-k, k + 1) for j in (-k, k)}
        pts |= {(i, j) for j in range(-k, k + 1) for i in (-k, k)}
        r = sorted(pts, key=lambda p: (p[0] ** 2 + p[1] ** 2,
                                       math.atan2(p[1], p[0]) % (2 * math.pi), p))
        _RINGS[k] = r
    return r


# A rectangle covering more grid cells than this is checked directly, not registered per cell:
# a 10 km yard would otherwise fill millions of cells before the first candidate is tried.
_GRID_CELLS_MAX = 64


def _pushed_out(f: Footprint, rects, gap_m: float) -> tuple[float, float]:
    """*f*'s start, moved out of every fixed rectangle (`_rect`) it lies inside: across the
    nearer side of that rectangle, far enough that *f* clears it by *gap_m*. A start in the
    middle of a 400 m item is then a short ring search from a free spot, not hundreds of rings
    from its centre. A push that lands inside another rectangle is pushed again, a few times."""
    x, z = f.x, f.z
    _, _, fhw, fhd, fc, fs, _ = _rect(0.0, 0.0, f.w, f.d, f.yaw)
    for _ in range(8):
        for rx, rz, hw, hd, c, s, _r in rects:
            dx, dz = x - rx, z - rz
            u, v = dx * c + dz * s, -dx * s + dz * c       # in the rectangle's own frame
            if abs(u) >= hw or abs(v) >= hd:
                continue
            # f's half size along the rectangle's own x (c, s) and z (-s, c) axes
            eu = fhw * abs(fc * c + fs * s) + fhd * abs(-fs * c + fc * s)
            ev = fhw * abs(-fc * s + fs * c) + fhd * abs(fs * s + fc * c)
            if hw - abs(u) <= hd - abs(v):
                u = math.copysign(hw + gap_m + eu + 1e-6, u)
            else:
                v = math.copysign(hd + gap_m + ev + 1e-6, v)
            x, z = rx + u * c - v * s, rz + u * s + v * c
            break
        else:
            return x, z
    return x, z


def place(fixed, wanted, *, gap_m=0.3, step_m=0.5, max_rings=400, max_tries=20000):
    """Return {name: (x, z)}: each wanted footprint at its start, or bumped to the nearest free spot.

    After the exact start fails, a start inside a fixed footprint is first pushed out past that
    footprint's nearer side (`_pushed_out`); then candidates are points of a world lattice of
    spacing step_m, searched in square rings around the lattice point nearest that start, at
    most max_tries of them per footprint. With no free spot found it keeps that start.
    """
    if not wanted:
        return {}
    # Every rectangle is registered in each cell its bounding box covers and a candidate looks in
    # each cell its grown box covers, so two overlapping rectangles always share a cell, however long.
    reach = max(math.hypot(f.w / 2 + gap_m, f.d / 2 + gap_m) for f in wanted)
    cell = max(2 * reach, 1e-6)
    grid: dict[tuple[int, int], list] = {}
    big: list = []          # rectangles too large for the grid, checked by every candidate

    def cells(x, z, hx, hz):
        return [(i, j) for i in range(math.floor((x - hx) / cell), math.floor((x + hx) / cell) + 1)
                for j in range(math.floor((z - hz) / cell), math.floor((z + hz) / cell) + 1)]

    def extent(r, grow=0.0):
        _, _, hw, hd, c, s, _ = r
        return (hw + grow) * abs(c) + (hd + grow) * abs(s), (hw + grow) * abs(s) + (hd + grow) * abs(c)

    def add(r):
        hx, hz = extent(r)
        if (2 * hx / cell + 2) * (2 * hz / cell + 2) > _GRID_CELLS_MAX:
            big.append(r)
            return
        for key in cells(r[0], r[1], hx, hz):
            grid.setdefault(key, []).append(r)

    def free(x, z, f):
        # The candidate is grown by gap_m on every side, so "closer than gap_m" counts as a hit.
        cand = _rect(x, z, f.w + 2 * gap_m, f.d + 2 * gap_m, f.yaw)
        hx, hz = extent(cand)
        for key in cells(x, z, hx, hz):
            for r in grid.get(key, ()):
                if _hit(cand, r):
                    return False
        return not any(_hit(cand, r) for r in big)

    rects = [_rect(f.x, f.z, f.w, f.d, f.yaw) for f in fixed]
    for r in rects:
        add(r)
    out = {}
    # The placed set only grows, so a lattice point that failed for a shape fails for good: remember
    # it per shape, and resume each (shape, start cell) search where its last one stopped.
    failed: dict[tuple, set] = {}
    resume: dict[tuple, tuple[int, int]] = {}
    for f in wanted:
        spot = None
        start = (f.x, f.z)
        if free(f.x, f.z, f):
            spot = start
        else:
            start = _pushed_out(f, rects, gap_m)
            if start != (f.x, f.z) and free(*start, f):
                spot = start
        if spot is None:
            shape = (f.w, f.d, f.yaw)
            bad = failed.setdefault(shape, set())
            ci, cj = round(start[0] / step_m), round(start[1] / step_m)
            rk = (shape, ci, cj)
            k0, n0 = resume.get(rk, (0, 0))
            tries = 0
            for k in range(k0, max_rings + 1):
                ring = _ring(k)
                for n in range(n0 if k == k0 else 0, len(ring)):
                    p = (ci + ring[n][0], cj + ring[n][1])
                    if p in bad:
                        continue
                    x, z = p[0] * step_m, p[1] * step_m
                    tries += 1
                    if free(x, z, f):
                        spot = (x, z)
                        resume[rk] = (k, n)
                        break
                    bad.add(p)
                    if tries >= max_tries:
                        break
                if spot or tries >= max_tries:
                    break
        if spot is None:
            log.warning("floorplace: no free spot for %s within %d rings; keeping its start", f.name, max_rings)
            spot = start
        out[f.name] = spot
        add(_rect(spot[0], spot[1], f.w, f.d, f.yaw))
    return out
