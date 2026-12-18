"""Item meshes built at their real size (D1459): pure numpy, no renderer."""
import numpy as np
import pytest

from nagasim.scene import item3d

BODY = (0.78, 0.63, 0.40)


def _tape_rgb(body=BODY):
    return item3d.tape_rgb(body)


def _luma(rgb):
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


@pytest.mark.parametrize("body", [(0xC8 / 255, 0xA1 / 255, 0x65 / 255), (1.0, 1.0, 1.0), (0.1, 0.15, 0.4),
                                  (0.0, 0.0, 0.0), (0.95, 0.95, 0.9)])
def test_the_tape_stands_out_from_the_body(body):
    """Checkpoint 1 review I4: on the bridge's #C8A165 carton the plain mix was 1-2% lighter."""
    tape = item3d.tape_rgb(body)
    assert abs(_luma(tape) - _luma(body)) >= item3d.TAPE_MIN_DL - 1e-9
    assert all(0.0 <= v <= 1.0 for v in tape)


def test_the_tape_keeps_the_mix_where_it_already_shows():
    body = (0.1, 0.15, 0.4)
    mix = item3d.TAPE_MIX * np.array(item3d.TAPE_RGB) + (1.0 - item3d.TAPE_MIX) * np.array(body)
    assert item3d.tape_rgb(body) == pytest.approx(tuple(mix))


def _is(colors, rgb):
    return np.all(np.abs(colors[:, :3] - np.asarray(rgb, np.float32)) < 1e-6, axis=1)


def test_a_carton_has_56_triangles_and_a_plain_box_44():
    carton = item3d.carton_mesh(0.38, 0.28, 0.3, BODY)
    plain = item3d.carton_mesh(0.38, 0.28, 0.3, BODY, "plain")
    assert (len(carton.indices), len(carton.positions)) == (56, 120)
    assert (len(plain.indices), len(plain.positions)) == (44, 96)
    for mesh in (carton, plain):
        assert mesh.positions.dtype == mesh.normals.dtype == mesh.colors.dtype == np.float32
        assert mesh.indices.dtype == np.uint32 and mesh.colors.shape[1] == 4
        assert mesh.indices.max() < len(mesh.positions)


def test_the_carton_fills_its_size():
    p = item3d.carton_mesh(0.38, 0.28, 0.3, BODY).positions
    lo, hi = p.min(axis=0), p.max(axis=0)
    assert lo == pytest.approx((-0.19, 0.0, -0.14), abs=0.001)
    assert hi == pytest.approx((0.19, 0.3, 0.14), abs=0.001)


@pytest.mark.parametrize("length, width, half", [(0.38, 0.28, 0.024), (1.17, 0.28, 0.024), (0.38, 0.1, 0.0125)])
def test_the_tape_does_not_stretch_with_the_box(length, width, half):
    mesh = item3d.carton_mesh(length, width, 0.3, BODY)
    top = mesh.positions[_is(mesh.colors, _tape_rgb()) & (mesh.positions[:, 1] > 0.3 - 1e-6)]
    assert len(top) == 4
    assert (top[:, 2].min(), top[:, 2].max()) == pytest.approx((-half, half), abs=1e-6)


def test_edges_are_darker_than_the_body():
    mesh = item3d.carton_mesh(0.38, 0.28, 0.3, BODY, "plain")
    slanted = np.count_nonzero(np.abs(mesh.normals) > 1e-6, axis=1) > 1      # chamfers and corners
    assert slanted.sum() == 72
    assert _is(mesh.colors[slanted], item3d.EDGE_SHADE * np.array(BODY)).all()
    assert _is(mesh.colors[~slanted], BODY).all()


@pytest.mark.parametrize("body", [(0.0, 0.0, 0.0), (0.04, 0.03, 0.02), (0.1, 0.15, 0.4), BODY,
                                  (0.97, 0.97, 0.95), (1.0, 1.0, 1.0)])
@pytest.mark.parametrize("k", [item3d.EDGE_SHADE, item3d.SEAM_SHADE])
def test_an_edge_or_seam_shade_stands_out_from_the_body(body, k):
    """Final review I5: at 0.6 and 0.45 of a black body (the default entity colour) the edges and
    the seam were black on black; like the tape, they keep `TAPE_MIN_DL` from the body."""
    shade = item3d.shade_rgb(body, k)
    assert abs(_luma(shade) - _luma(body)) >= item3d.TAPE_MIN_DL - 1e-9
    assert all(0.0 <= v <= 1.0 for v in shade)


def test_a_shade_keeps_its_factor_where_it_already_shows():
    assert item3d.shade_rgb(BODY, item3d.EDGE_SHADE) == pytest.approx(tuple(item3d.EDGE_SHADE * np.array(BODY)))
    assert item3d.shade_rgb((0.0, 0.0, 0.0), item3d.EDGE_SHADE) == pytest.approx((0.08, 0.08, 0.08))


def test_a_black_carton_shows_its_edges_and_seam():
    black = (0.0, 0.0, 0.0)
    mesh = item3d.carton_mesh(0.38, 0.28, 0.3, black)
    slanted = np.count_nonzero(np.abs(mesh.normals) > 1e-6, axis=1) > 1
    assert _is(mesh.colors[slanted], item3d.shade_rgb(black, item3d.EDGE_SHADE)).all()
    assert _luma(mesh.colors[slanted][0]) >= item3d.TAPE_MIN_DL - 1e-6
    # On black the seam lifts to the edges' grey (72 + 12 vertices), and lies on the far lighter tape.
    seam = item3d.shade_rgb(black, item3d.SEAM_SHADE)
    assert _is(mesh.colors, seam).sum() == 84
    assert _luma(item3d.tape_rgb(black)) - _luma(seam) >= item3d.TAPE_MIN_DL


def test_a_plain_box_has_no_tape():
    mesh = item3d.carton_mesh(0.38, 0.28, 0.3, BODY, "plain")
    assert not _is(mesh.colors, _tape_rgb()).any()
    assert not _is(mesh.colors, item3d.SEAM_SHADE * np.array(BODY)).any()


@pytest.mark.parametrize("look", ["carton", "plain"])
def test_normals_point_out(look):
    mesh = item3d.carton_mesh(0.38, 0.28, 0.3, BODY, look)
    assert np.linalg.norm(mesh.normals, axis=1) == pytest.approx(1.0, abs=1e-6)
    tri = mesh.positions[mesh.indices]                         # (m, 3, 3)
    normal = mesh.normals[mesh.indices[:, 0]]
    centre = np.array([0.0, 0.15, 0.0])
    assert (np.einsum("ij,ij->i", tri.mean(axis=1) - centre, normal) > 0).all()
    # Counter-clockwise seen from outside: the winding agrees with the normal, so lighting is right.
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    assert (np.einsum("ij,ij->i", cross, normal) > 0).all()


def test_a_tiny_box_keeps_its_chamfer_inside_the_box():
    mesh = item3d.carton_mesh(0.02, 0.01, 0.005, BODY)
    assert np.isfinite(mesh.positions).all() and np.isfinite(mesh.normals).all()
    p = mesh.positions
    assert p[:, 1].min() == pytest.approx(0.0) and p[:, 1].max() <= 0.005 + item3d.DECAL_LIFT_M + 1e-7


# The EUR pallet, EPAL 1 (D1463): 20 plain boxes scaled per axis.

def _faces(mesh, axis, value, sign):
    """The (lo, hi) z extents of the quads lying at `axis` = `value` with that normal sign."""
    pos, nrm = mesh.positions, mesh.normals
    out = []
    for q in range(0, len(pos), 4):
        p, n = pos[q:q + 4], nrm[q]
        if n[axis] == sign and np.allclose(p[:, axis], value, atol=1e-6):
            out.append((float(p[:, 2].min()), float(p[:, 2].max())))
    return np.asarray(sorted(out))


def _parts(kind):
    return [p[1:] for p in item3d.EPAL_PARTS if p[0] == kind]


def test_an_epal_has_20_parts():
    mesh = item3d.pallet_mesh(1.2, 0.8, 0.144)
    assert len(item3d.EPAL_PARTS) == 20
    assert [k for k, *_ in item3d.EPAL_PARTS].count("deck") == 5
    assert [k for k, *_ in item3d.EPAL_PARTS].count("block") == 5
    assert [k for k, *_ in item3d.EPAL_PARTS].count("corner") == 4
    assert len(mesh.indices) == 240 and len(mesh.positions) == 480


def test_the_epal_fills_its_size_and_matches_the_form_default():
    from nagasim.scene import itemforms
    pos = item3d.pallet_mesh(*itemforms.EPAL_M).positions
    assert pos.min(axis=0) == pytest.approx((-0.6, 0.0, -0.4), abs=1e-6)
    assert pos.max(axis=0) == pytest.approx((0.6, 0.144, 0.4), abs=1e-6)


def test_the_top_deck_is_145_100_145_100_145():
    mesh = item3d.pallet_mesh(1.2, 0.8, 0.144)
    assert _faces(mesh, 1, 0.144, 1.0) == pytest.approx(np.asarray(
        [(-0.4, -0.255), (-0.21375, -0.11375), (-0.0725, 0.0725), (0.11375, 0.21375), (0.255, 0.4)]), abs=1e-6)


def test_the_stringers_cross_the_width_on_the_blocks():
    parts = _parts("stringer")
    assert len(parts) == 3
    assert all(p[2:] == pytest.approx((0.100, 0.122, -0.4, 0.4)) for p in parts)
    assert np.asarray(sorted(p[:2] for p in parts)) == pytest.approx(
        np.asarray([(-0.6, -0.455), (-0.0725, 0.0725), (0.455, 0.6)]))


def test_nine_blocks_78_mm_tall_and_the_centre_row_square():
    blocks = _parts("block") + _parts("corner")
    assert len(blocks) == 9
    assert all(p[2:4] == pytest.approx((0.022, 0.100)) and p[1] - p[0] == pytest.approx(0.145) for p in blocks)
    centre = [p for p in blocks if p[4] == pytest.approx(-0.0725)]
    outer = [p for p in blocks if p not in centre]
    assert len(centre) == 3 and all(p[5] == pytest.approx(0.0725) for p in centre)
    assert len(outer) == 6 and all(p[5] - p[4] == pytest.approx(0.100) for p in outer)


def test_the_bottom_boards_are_100_145_100():
    mesh = item3d.pallet_mesh(1.2, 0.8, 0.144)
    assert _faces(mesh, 1, 0.0, -1.0) == pytest.approx(
        np.asarray([(-0.4, -0.3), (-0.0725, 0.0725), (0.3, 0.4)]), abs=1e-6)


def test_the_stamped_corner_blocks_are_darker():
    mesh = item3d.pallet_mesh(1.2, 0.8, 0.144)
    pine = np.asarray(item3d.PINE_RGB)
    assert item3d.PINE_RGB == (0.86, 0.73, 0.53) and item3d.STAMP_SHADE == 0.85
    for i, (kind, *_rest) in enumerate(item3d.EPAL_PARTS):    # every part is one box of 24 vertices
        rgb = mesh.colors[24 * i:24 * (i + 1), :3]
        want = 0.85 * pine if kind == "corner" else pine
        assert rgb == pytest.approx(np.tile(want, (24, 1)), abs=1e-6)


def test_another_size_scales_each_axis():
    mesh = item3d.pallet_mesh(1.2, 1.0, 0.15)
    top = _faces(mesh, 1, 0.15, 1.0)
    assert len(top) == 5 and top[2] == pytest.approx((-0.090625, 0.090625), abs=1e-6)
    assert mesh.positions[:, 1].max() == pytest.approx(0.15, abs=1e-6)


# -- people and vehicles (D1464, D1465) -----------------------------------------

SHIRT = (0.2, 0.4, 0.8)


def test_a_standing_person_is_124_triangles_and_fills_its_height():
    mesh = item3d.person_mesh(0.3, 0.5, 1.7, SHIRT)
    assert len(mesh.indices) == 124 and len(mesh.positions) == 264
    lo, hi = mesh.positions.min(axis=0), mesh.positions.max(axis=0)
    assert lo == pytest.approx((-0.15, 0.0, -0.25), abs=1e-6)
    assert hi == pytest.approx((0.15, 1.7, 0.25), abs=1e-6)


def test_a_persons_head_is_neutral_and_legs_darker():
    mesh = item3d.person_mesh(0.3, 0.5, 1.7, SHIRT)
    rgb = mesh.colors[:, :3]
    head = np.asarray(item3d.HEAD_RGB)
    for c in rgb[mesh.positions[:, 1] > 1.462 + 1e-6]:
        assert c == pytest.approx(head, abs=1e-6) or c == pytest.approx(item3d.EDGE_SHADE * head, abs=1e-6)
    legs = rgb[mesh.positions[:, 1] < 0.79]
    assert len(legs) and legs == pytest.approx(np.tile(item3d.LEG_SHADE * np.asarray(SHIRT), (len(legs), 1)),
                                               abs=1e-6)


def test_a_seated_person_sits_on_the_cushion():
    mesh = item3d.person_mesh(0.3, 0.5, 1.7, SHIRT, seated=True, seat_y=0.5)
    assert len(mesh.indices) == 148 and len(mesh.positions) == 312
    assert mesh.positions[:, 1].max() == pytest.approx(1.401, abs=1e-6)
    assert mesh.positions[:, 0].max() == pytest.approx(-0.12 + 0.425, abs=1e-6)
    assert mesh.positions[:, 1].min() == pytest.approx(0.0, abs=1e-6)


def test_a_vehicle_has_a_cab_in_front_and_four_wheels():
    rgb = (0.9, 0.3, 0.1)
    mesh = item3d.vehicle_mesh(2.4, 1.08, 1.8, rgb)
    assert len(mesh.indices) == 150 and len(mesh.positions) == 316
    lo, hi = mesh.positions.min(axis=0), mesh.positions.max(axis=0)
    assert lo == pytest.approx((-1.2, 0.0, -0.54), abs=1e-3)
    assert hi == pytest.approx((1.2, 1.8, 0.54), abs=1e-3)
    colors = mesh.colors[:, :3]
    glass = np.all(np.abs(colors - np.asarray(item3d.GLASS_RGB)) < 1e-6, axis=1)
    assert glass.sum() == 4 and np.all(mesh.positions[glass, 0] >= 1.2 - 1e-6)
    tyre = np.flatnonzero(np.all(np.abs(colors - np.asarray(item3d.TYRE_RGB)) < 1e-6, axis=1))
    assert len(tyre) == 96
    groups = {i // 24 for i in tyre}
    assert len(groups) == 4 and all(np.all(np.isin(np.arange(24 * g, 24 * g + 24), tyre)) for g in groups)
    cab = np.all(np.abs(colors - item3d.CAB_SHADE * np.asarray(rgb)) < 1e-6, axis=1)
    assert cab.any() and mesh.positions[cab, 0].min() >= 0.22 * 2.4 - 1e-6    # the cab leads, at +x
