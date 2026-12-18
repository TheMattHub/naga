"""Triangulation and the extruded tile mesh (blocks-in-3D, task 2)."""
from __future__ import annotations

import numpy as np
import pytest

from nagasim.core.block_registry import BLOCK_REGISTRY
from nagasim.scene import blockshape
from nagasim.scene import tilemesh

CUT_SHAPES = tuple(sorted({s.shape for s in BLOCK_REGISTRY.values()}
                          - {"", "pill", "cap", "double", "motion", "diamond", "rect", "submodel"}))


def signed_area(pts):
    return sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1])) / 2


def tri_area(poly, t):
    return signed_area([poly[i] for i in t])


def test_triangles_cover_exactly_the_polygon_area():
    for shape in ("pill", "cap", "diamond", "rect", *CUT_SHAPES):
        # Outlines repeat points where arcs meet; the mesh works on the cleaned polygon.
        poly = tilemesh.clean(blockshape.outline(shape, 120, 60))
        tris = tilemesh.triangulate(poly)
        assert len(tris) == len(poly) - 2
        assert sum(tri_area(poly, t) for t in tris) == pytest.approx(signed_area(poly), rel=1e-9)


def test_a_concave_polygon_is_triangulated_without_overlap():
    poly = [(0, 0), (4, 0), (4, 4), (2, 1), (0, 4)]
    tris = tilemesh.triangulate(poly)
    assert all(tri_area(poly, t) > 0 for t in tris)
    assert sum(tri_area(poly, t) for t in tris) == pytest.approx(signed_area(poly))


def test_a_degenerate_polygon_raises():
    with pytest.raises(ValueError):
        tilemesh.triangulate([(0, 0), (1, 0), (2, 0)])
    with pytest.raises(ValueError):
        tilemesh.triangulate([(0, 0), (1, 1)])


def test_a_degenerate_outline_falls_back_to_the_rectangle():
    pos, nor, uv, idx = tilemesh.tile_geometry([(0, 0), (1, 0), (2, 0)], 1.6, 0.8, 0.06)
    assert pos[:, 1].max() == pytest.approx(0.06) and idx.size % 3 == 0


def test_the_top_face_spans_the_tile_and_its_texcoords_the_unit_square():
    pos, _, uv, _ = tilemesh.tile_geometry(blockshape.outline("rect", 120, 60), 1.6, 0.8, 0.06)
    top = np.isclose(pos[:, 1], 0.06)   # approx() on an array gives one bool, not a mask
    assert pos[top][:, 0].min() == pytest.approx(-0.8) and pos[top][:, 2].max() == pytest.approx(0.4)
    assert uv.min() >= 0 and uv.max() <= 1


def test_array_types_and_side_normals_point_outward():
    pos, nor, uv, idx = tilemesh.tile_geometry(blockshape.outline("pill", 120, 60), 1.6, 0.8, 0.06)
    assert pos.dtype == nor.dtype == uv.dtype == np.float32 and idx.dtype == np.uint32
    assert len(pos) == len(nor) == len(uv) and idx.max() < len(pos)
    side = np.abs(nor[:, 1]) < 0.5
    assert side.any()
    # A wall's normal points away from the tile centre in the ground plane.
    assert np.all((pos[side][:, [0, 2]] * nor[side][:, [0, 2]]).sum(axis=1) > -1e-6)
    top = nor[:, 1] > 0.5
    assert np.allclose(nor[top], (0, 1, 0))


def test_triangle_winding_matches_the_stored_normals():
    pos, nor, _, idx = tilemesh.tile_geometry(blockshape.outline("pill", 120, 60), 1.6, 0.8, 0.06)
    for a, b, c in idx.reshape(-1, 3):
        face = np.cross(pos[b] - pos[a], pos[c] - pos[a])
        assert np.dot(face, nor[a]) > 0


def test_tile_parts_split_the_prism_into_its_top_and_its_walls():
    for shape in ("rect", "pill", "seize", "diamond"):
        poly = blockshape.outline(shape, 120, 60)
        positions, _n, _t, indices = tilemesh.tile_geometry(poly, 1.6, 0.8, 0.06)
        (tp, tn, tt, ti), (sp, sn, st, si) = tilemesh.tile_parts(poly, 1.6, 0.8, 0.06)
        assert len(tp) + len(sp) == len(positions) and len(ti) * 3 + len(si) * 3 == len(indices)
        assert (tp[:, 1] == 0.06).all() and (tn == (0, 1, 0)).all()     # the top is flat and up
        assert ti.max() < len(tp) and si.max() < len(sp) and si.min() == 0
        assert (abs(sn[:, 1]) < 1e-6).all()                              # the walls stand
