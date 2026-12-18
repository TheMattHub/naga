"""PHASE4 M3D-1: the 3D view's pure data layer (`nagasim/scene/scene3d.py`).

No Qt anywhere in this file -- that is the point of the module.
"""
import math
import time

import pytest

from nagasim.core import network
from nagasim.scene import scene3d
from nagasim.scene.scene3d import (
    AssetRow, Camera, DEFAULT_COLOR, MAX_LINKS_3D, Scene3D,
    asset_height_m, from_world, project, ray_pick, screen_ray, to_world, yaw_of,
)


def rotate_y(x, z, yaw_deg):
    """Ry(yaw) on a ground-plane offset, written out independently of the module."""
    rad = math.radians(yaw_deg)
    return (x * math.cos(rad) + z * math.sin(rad), -x * math.sin(rad) + z * math.cos(rad))


def build(**kw):
    kw.setdefault("blocks", {})
    kw.setdefault("places", {})
    kw.setdefault("graphics", {})
    kw.setdefault("links", [])
    kw.setdefault("network", None)
    return Scene3D.build(**kw)


# -- coordinates -----------------------------------------------------------

def test_to_world_and_from_world_are_hand_computed():
    assert to_world(3.0, 4.0) == (3.0, 0.0, 4.0)
    assert to_world(-2.5, 7.0, 1.5) == (-2.5, 1.5, 7.0)
    assert from_world(3.0, 4.0) == (3.0, 4.0)


def test_yaw_of_flips_the_sign_and_normalises():
    assert yaw_of(0) == 0.0
    assert yaw_of(90) == -90.0
    assert yaw_of(-90) == 90.0
    assert yaw_of(180) == 180.0
    assert yaw_of(270) == 90.0
    assert yaw_of(450) == -90.0


def test_a_quarter_turn_agrees_with_network_rotate_offset():
    """The one sign that matters: turning a geometry fragment 90 degrees in the
    PLAN frame must equal turning its world offset by `yaw_of(90)` about Y."""
    for dx, dy in [(10.0, 0.0), (0.0, 4.0), (3.0, -2.0)]:
        plan = to_world(*network.rotate_offset(dx, dy, 90))
        wx, wz = rotate_y(dx, dy, yaw_of(90))
        assert plan == pytest.approx((wx, 0.0, wz), abs=1e-9)


# -- assets ----------------------------------------------------------------

def test_default_height_rule():
    assert asset_height_m({"size_m": [3, 1.5]}) == 1.0       # half of 1.5, clamped up
    assert asset_height_m({"size_m": [30, 15]}) == 4.0       # half of 15, clamped down
    assert asset_height_m({"size_m": [8, 6]}) == 3.0
    assert asset_height_m({"size_m": [3, 1.5], "height_m": 12}) == 12.0
    assert asset_height_m({"height_m": 0}) == 1.0            # not positive -> fall through
    assert asset_height_m(None) == 1.0


def test_colour_falls_back_when_absent_or_malformed():
    blocks = {"a": {"definition": "d", "layout_rotation": 0},
              "b": {"definition": "d", "layout_rotation": 0},
              "c": {"definition": "d", "layout_rotation": 0}}
    places = {"a": (0.0, 0.0), "b": (5.0, 0.0), "c": (10.0, 0.0)}
    graphics = {"a": {"size_m": [2, 2], "color": "#1A2B3C"},
                "b": {"size_m": [2, 2], "color": "red"},
                "c": {"size_m": [2, 2]}}
    rows = {r.name: r for r in build(blocks=blocks, places=places, graphics=graphics).assets}
    assert rows["a"].color == "#1A2B3C"
    assert rows["b"].color == DEFAULT_COLOR
    assert rows["c"].color == DEFAULT_COLOR


def test_a_block_without_size_m_is_a_compact_tag_and_one_without_a_place_is_hidden():
    blocks = {"tag": {"definition": "", "layout_rotation": 0},
              "nowhere": {"definition": "", "layout_rotation": 0}}
    scene = build(blocks=blocks, places={"tag": (1.0, 2.0), "nowhere": None},
                  graphics={"tag": None, "nowhere": None})
    assert scene.hidden == 1
    assert [r.name for r in scene.assets] == ["tag"]
    row = scene.assets[0]
    assert row.compact and (row.w, row.h, row.d) == (1.0, 1.0, 0.5)
    assert row.label == "tag"


def test_a_compact_block_on_the_path_network_is_a_floor_tag_a_vehicle_stands_on():
    """Phase 15 FC: a plain STATION on its node was a half-metre box a parked vehicle
    swallowed; it is now 3 cm high, as is a belt's marker in the middle of its run."""
    blocks = {"station": {"definition": "", "layout_rotation": 0, "on_network": True}}
    [row] = build(blocks=blocks, places={"station": (1.0, 2.0)}, graphics={"station": None}).assets
    assert row.compact and (row.w, row.h, row.d) == scene3d.NODE_TAG_SIZE_M
    assert row.h < 0.05


def test_mesh_and_selection_come_from_the_definition_and_the_selection_set():
    blocks = {"a": {"definition": "forklift", "layout_rotation": 0}}
    scene = build(blocks=blocks, places={"a": (0.0, 0.0)}, graphics={"a": {"size_m": [2, 2]}},
                  meshes={"forklift": "meshes/logistics/forklift.glb"}, selected={"a"})
    assert scene.assets[0].mesh.endswith("forklift.glb")
    assert scene.assets[0].selected


# -- links -----------------------------------------------------------------

def test_links_need_both_ends_placed_and_are_capped():
    count = MAX_LINKS_3D + 7
    blocks = {f"b{i}": {"definition": "", "layout_rotation": 0} for i in range(count + 1)}
    places = {f"b{i}": (float(i), 0.0) for i in range(count + 1)}
    places["b0"] = None
    links = [(f"b{i}", f"b{i + 1}") for i in range(count + 1) if i + 1 <= count]
    scene = build(blocks=blocks, places=places, graphics={}, links=links)
    assert len(scene.links) == MAX_LINKS_3D
    # one link lost an end (b0), the rest past the cap are counted
    assert scene.dropped_links == len(links) - 1 - MAX_LINKS_3D
    assert scene.links[0] == scene3d.LinkRow("b1", "b2", 1.0, 0.0, 2.0, 0.0)


# -- network ---------------------------------------------------------------

def test_segment_midpoint_length_and_yaw():
    net = {"nodes": [{"name": "w", "x": 0.0, "y": 0.0},
                     {"name": "e", "x": 10.0, "y": 0.0},
                     {"name": "s", "x": 0.0, "y": 8.0}],
           "segments": [{"from": "w", "to": "e"},
                        {"from": "w", "to": "s", "two_way": False},
                        {"from": "w", "to": "gone"}]}
    scene = build(network=net)
    assert len(scene.nodes) == 3
    east, south = scene.segments
    assert (east.x, east.z, east.length, east.yaw) == (5.0, 0.0, 10.0, 0.0)
    assert east.two_way
    # north-south: a +X cylinder must turn -90 degrees to point south
    assert (south.x, south.z, south.length) == (0.0, 4.0, 8.0)
    assert south.yaw == pytest.approx(-90.0)
    assert not south.two_way
    assert len(scene.segments) == 2      # the segment with a missing node is skipped


# -- bounds and ground -----------------------------------------------------

def test_bounds_follow_the_rotated_footprint():
    """A 20 x 2 m asset turned a quarter turn is wide along Z, not X."""
    blocks = {"a": {"definition": "d", "layout_rotation": 90}}
    scene = build(blocks=blocks, places={"a": (0.0, 0.0)},
                  graphics={"a": {"size_m": [20, 2]}}, margin_m=0.0)
    xmin, zmin, xmax, zmax = scene.bounds
    assert (xmin, xmax) == pytest.approx((-1.0, 1.0))
    assert (zmin, zmax) == pytest.approx((-10.0, 10.0))


def test_empty_model_gives_the_default_bounds_and_ground():
    scene = build()
    assert scene.bounds == (-10.0, -10.0, 10.0, 10.0)
    assert (scene.ground.x, scene.ground.z, scene.ground.w, scene.ground.d) == (0.0, 0.0, 20.0, 20.0)
    assert scene.ground.image == ""


def test_ground_from_a_floor_plan_converts_pixels_to_metres():
    """600 px at 2 scene units per pixel and 6 units per metre is 200 m, with
    the image's top-left corner at plan (0, 0)."""
    background = {"path": "plan.png", "position": [12.0, 34.0], "scale": 2.0,
                  "opacity": 0.4, "units_per_metre": 6.0}
    scene = build(background=background, image_size=(600, 300), margin_m=5.0)
    ground = scene.ground
    assert (ground.w, ground.d) == pytest.approx((200.0, 100.0))
    assert (ground.x, ground.z) == pytest.approx((100.0, 50.0))
    assert ground.image == "plan.png" and ground.opacity == pytest.approx(0.4)
    assert scene.bounds == pytest.approx((-5.0, -5.0, 205.0, 105.0))


# -- picking (PHASE5 O9, D97) -----------------------------------------------

def picking_scene():
    """A 4 x 2 x 3 m machine at (10, 5), a node at (0, 0) and an aisle along +x."""
    net = {"nodes": [{"name": "n", "x": 0.0, "y": 0.0}, {"name": "m", "x": 6.0, "y": 0.0}],
           "segments": [{"from": "n", "to": "m"}]}
    return build(blocks={"mc": {"definition": "d", "layout_rotation": 0}},
                 places={"mc": (10.0, 5.0)}, graphics={"mc": {"size_m": [4, 3], "height_m": 2}},
                 network=net)


def test_project_and_screen_ray_are_inverses_in_both_projections():
    for cam in (Camera(target_x=3.0, target_z=-2.0, distance=40.0, yaw=30.0, pitch=-35.0),
                Camera(distance=25.0, yaw=0.0, pitch=-90.0, ortho=True)):
        for w, h in ((800, 500), (400, 700)):                 # wide and tall viewports
            for point in ((0.0, 0.0, 0.0), (5.0, 2.0, 4.0), (-7.0, 0.5, 3.0)):
                px, py = project(cam, point, w, h)
                origin, direction = screen_ray(cam, px, py, w, h)
                # the point lies on the ray: origin + t * direction for some t > 0
                t = sum((point[i] - origin[i]) * direction[i] for i in range(3))
                assert t > 0
                assert [origin[i] + t * direction[i] for i in range(3)] ==                     pytest.approx(point, abs=1e-6)


def test_top_down_centre_ray_points_straight_down_and_x_runs_right():
    cam = Camera(target_x=4.0, target_z=6.0, distance=30.0)
    cam.top_down((-10.0, -10.0, 10.0, 10.0))
    origin, direction = screen_ray(cam, 400, 250, 800, 500)
    assert direction == pytest.approx((0.0, -1.0, 0.0), abs=1e-9)
    assert (origin[0], origin[2]) == pytest.approx((cam.target_x, cam.target_z))
    right, _ = screen_ray(cam, 600, 250, 800, 500)        # right of centre -> +x
    below, _ = screen_ray(cam, 400, 400, 800, 500)        # lower on screen -> +z (south)
    assert right[0] > origin[0] and below[2] > origin[2]


def test_ray_pick_finds_the_nearest_thing_and_the_ground_behind_it():
    scene = picking_scene()
    down = (0.0, -1.0, 0.0)
    assert ray_pick(scene, (10.0, 50.0, 5.0), down) == ("block", "mc", pytest.approx((10.0, 2.0, 5.0)))
    assert ray_pick(scene, (0.0, 50.0, 0.0), down)[:2] == ("node", "n")
    assert ray_pick(scene, (3.0, 50.0, 0.1), down)[:2] == ("segment", "n|m")
    assert ray_pick(scene, (3.0, 50.0, 0.1), down, segment_width_m=0.1)[:2] == ("ground", "")
    # ground_only looks through the machine to the floor under it
    assert ray_pick(scene, (10.0, 50.0, 5.0), down, ground_only=True) ==         ("ground", "", pytest.approx((10.0, 0.0, 5.0)))
    assert ray_pick(scene, (0.0, 5.0, 0.0), (0.0, 1.0, 0.0)) is None     # never reaches the floor


def test_ray_pick_respects_the_assets_rotation():
    """A 20 x 2 m asset turned a quarter turn is long along Z: a ray 8 m south of
    its centre hits it, one 8 m east misses."""
    scene = build(blocks={"a": {"definition": "d", "layout_rotation": 90}},
                  places={"a": (0.0, 0.0)}, graphics={"a": {"size_m": [20, 2]}})
    down = (0.0, -1.0, 0.0)
    assert ray_pick(scene, (0.0, 30.0, 8.0), down)[:2] == ("block", "a")
    assert ray_pick(scene, (8.0, 30.0, 0.0), down)[:2] == ("ground", "")


# -- camera ----------------------------------------------------------------

def test_fit_contains_both_extents():
    cam = Camera()
    bounds = (-40.0, -5.0, 60.0, 15.0)
    cam.fit(bounds, fov_deg=60.0, aspect=1.6)
    assert (cam.target_x, cam.target_z) == pytest.approx((10.0, 5.0))
    half_v = cam.distance * math.tan(math.radians(60.0) / 2.0)
    half_h = half_v * 1.6            # the tangent scales with the aspect, not the angle
    assert half_h >= (bounds[2] - bounds[0]) / 2.0 - 1e-9
    assert half_v >= (bounds[3] - bounds[1]) / 2.0 - 1e-9


def test_top_down_is_orthographic_and_orbit_only_drops_it_on_a_pitch_change():
    cam = Camera()
    cam.top_down((-10.0, -10.0, 10.0, 10.0))
    assert cam.ortho and cam.pitch == -90.0 and cam.yaw == 0.0
    cam.orbit(45.0, 0.0)
    assert cam.ortho and cam.yaw == 45.0 and cam.pitch == -90.0
    cam.orbit(0.0, 10.0)
    assert not cam.ortho and cam.pitch == -80.0


def test_orbit_clamps_pitch_and_zoom_clamps_distance():
    cam = Camera()
    cam.orbit(0.0, -100.0)
    assert cam.pitch == -89.0
    cam.orbit(0.0, 200.0)
    assert cam.pitch == -5.0
    cam.zoom(100)
    assert cam.distance == Camera.MIN_DISTANCE
    cam.zoom(-1000)
    assert cam.distance == Camera.MAX_DISTANCE


def test_pan_follows_the_screen_axes():
    cam = Camera()
    cam.pan(3.0, 2.0)
    assert (cam.target_x, cam.target_z) == pytest.approx((3.0, 2.0))
    cam.yaw = 90.0
    cam.target_x = cam.target_z = 0.0
    cam.pan(3.0, 2.0)                      # right on screen is -Z once turned
    assert (cam.target_x, cam.target_z) == pytest.approx((2.0, -3.0))


def test_position_and_euler_agree_and_match_the_2d_screen_axes():
    """Rebuild the view basis from `euler()` (pitch about X, then yaw about Y)
    and check the eye `position()` looks at the target -- and that top-down at
    yaw 0 puts +X right and +Z down the screen, like the layout view."""
    def basis(pitch, yaw):
        p, y = math.radians(pitch), math.radians(yaw)

        def rot(v):
            x, ry, rz = v[0], v[1] * math.cos(p) - v[2] * math.sin(p), v[1] * math.sin(p) + v[2] * math.cos(p)
            return (x * math.cos(y) + rz * math.sin(y), ry, -x * math.sin(y) + rz * math.cos(y))
        return rot((0.0, 0.0, -1.0)), rot((1.0, 0.0, 0.0)), rot((0.0, 1.0, 0.0))

    for yaw, pitch in [(0.0, -45.0), (37.0, -20.0), (-120.0, -89.0), (0.0, -90.0)]:
        cam = Camera(target_x=4.0, target_z=-6.0, distance=25.0, yaw=yaw, pitch=pitch)
        forward, _, _ = basis(*cam.euler()[:2])
        eye = cam.position()
        for axis, (e, t) in enumerate(zip(eye, (cam.target_x, 0.0, cam.target_z))):
            assert e + 25.0 * forward[axis] == pytest.approx(t, abs=1e-9)

    cam = Camera(yaw=0.0, pitch=-90.0)
    forward, right, up = basis(*cam.euler()[:2])
    assert forward == pytest.approx((0.0, -1.0, 0.0), abs=1e-9)     # straight down
    assert right == pytest.approx((1.0, 0.0, 0.0), abs=1e-9)        # +X to the right
    assert up == pytest.approx((0.0, 0.0, -1.0), abs=1e-9)          # +Z down the screen
    assert cam.position()[1] == pytest.approx(cam.distance)         # above the floor


def test_view_height_is_the_vertical_extent_on_a_wide_viewport_and_grows_on_a_tall_one():
    cam = Camera(distance=50.0)
    visible_m = 2 * 50.0 * math.tan(math.radians(60.0) / 2.0)
    assert cam.view_height_m(1600, 800) == pytest.approx(visible_m)
    assert cam.view_height_m(400, 800) == pytest.approx(visible_m * 2.0)   # fov is horizontal there


# -- performance -----------------------------------------------------------

def test_build_is_fast_enough_for_a_big_layout():
    """200 assets, 60 nodes, 80 segments and 200 links build in about 1.3 ms on
    the development machine and 6.2 ms on a GitHub Ubuntu runner (2026-09-25);
    the guard is about 11x the development time so shared CI runners pass while
    an algorithmic regression (e.g. quadratic) still fails."""
    blocks, places, graphics = {}, {}, {}
    for i in range(200):
        name = f"b{i}"
        blocks[name] = {"definition": f"d{i % 20}", "layout_rotation": (i * 15) % 360}
        places[name] = (i % 20 * 5.0, i // 20 * 5.0)
        graphics[name] = {"size_m": [3, 1.5], "color": "#112233"}
    net = {"nodes": [{"name": f"n{i}", "x": i * 2.0, "y": i % 7 * 3.0} for i in range(60)],
           "segments": ([{"from": f"n{i}", "to": f"n{i + 1}"} for i in range(59)]
                        + [{"from": f"n{i}", "to": f"n{i + 20}"} for i in range(21)])}
    links = [(f"b{i}", f"b{(i + 1) % 200}") for i in range(200)]

    best = min(_timed(blocks, places, graphics, links, net) for _ in range(5))
    scene = Scene3D.build(blocks=blocks, places=places, graphics=graphics, links=links, network=net)
    assert (len(scene.assets), len(scene.nodes), len(scene.segments), len(scene.links)) == (200, 60, 80, 200)
    assert best < 15.0, f"Scene3D.build took {best:.1f} ms"


def _timed(blocks, places, graphics, links, net):
    start = time.perf_counter()
    Scene3D.build(blocks=blocks, places=places, graphics=graphics, links=links, network=net)
    return (time.perf_counter() - start) * 1000.0


def test_asset_row_is_immutable():
    row = AssetRow("a", "d", 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, DEFAULT_COLOR)
    with pytest.raises(Exception):
        row.x = 5.0


def test_stack_rows_turn_the_slot_offsets_with_the_carrier():
    load = {"slots": [{"entity": 7, "pose": [0.3, -0.2, 0.269, 90]},
                      {"entity": 8, "slot": 2}]}      # no pose: no box
    item = {"length": 0.4, "width": 0.3, "height": 0.25}
    (box,) = scene3d.stack_rows(10.0, 5.0, 90.0, load, item)
    # Ry(90) takes the offset (0.3, -0.2) to (-0.2, -0.3); the 90 degree item adds to the yaw
    assert (box.id, round(box.x, 9), round(box.z, 9)) == (7, 9.8, 4.7)
    assert box.y == 0.269 and (box.w, box.h, box.d) == (0.4, 0.25, 0.3)
    assert box.yaw == scene3d.yaw_of(90) + 90.0
    (flat,) = scene3d.stack_rows(10.0, 5.0, 0.0, load, {**item, "to_m": 2.0})
    assert (flat.x, flat.z, flat.y, flat.w) == (10.6, 4.6, 0.538, 0.8)
