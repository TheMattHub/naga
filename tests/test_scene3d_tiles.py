"""Blocks in 3D, Task 6: tiles, belts, robots, arrows and floor placement in `scene/scene3d.py`.

No Qt here: these are the pure rows the renderer and the view build on. `Scene3D.build` draws
them only with `tiles=True`; the default build is the film's and the exporters' (C1).
"""
import math

import pytest

from nagasim.scene import floorplace
from nagasim.scene.floorplace import Footprint
from nagasim.scene import scene3d
from nagasim.scene.scene3d import (
    BELT_HEIGHT_M, BELT_WIDTH_M, LABEL_TILE_SCALE, ROBOT_HEIGHT_M, TILE_HEIGHT_M, TILE_SIZE_M,
    ArrowRow, BeltRow, RobotRow, Scene3D, TileRow, ray_pick,
)

DOWN = (0.0, -1.0, 0.0)


def build(**kw):
    kw.setdefault("blocks", {})
    kw.setdefault("places", {})
    kw.setdefault("graphics", {})
    kw.setdefault("links", [])
    kw.setdefault("network", None)
    kw.setdefault("tiles", True)
    return Scene3D.build(**kw)


def corners(x, z, w, d, yaw):
    return floorplace.corners(Footprint("", x, z, w, d, yaw))


def overlap(a, b):
    """Separating-axis test on two corner lists; touching is not an overlap."""
    for poly in (a, b):
        for i in range(4):
            (x1, z1), (x2, z2) = poly[i], poly[(i + 1) % 4]
            nx, nz = z1 - z2, x2 - x1
            pa = [nx * x + nz * z for x, z in a]
            pb = [nx * x + nz * z for x, z in b]
            if max(pa) <= min(pb) + 1e-6 or max(pb) <= min(pa) + 1e-6:
                return False
    return True


def footprints(scene):
    out = [(t.name, corners(t.x, t.z, t.w, t.d, t.yaw)) for t in scene.tiles]
    out += [(b.name, corners(b.x, b.z, b.length, b.width, b.yaw)) for b in scene.belts]
    out += [(a.name, corners(a.x, a.z, a.w, a.d, a.yaw)) for a in scene.assets]
    out += [(r.name, corners(r.x, r.z, r.w, r.d, r.yaw)) for r in scene.robots]
    return out


def on_edge(point, x, z, w, d, yaw):
    """True when *point* lies on the edge of the w x d rectangle at (x, z) turned by yaw."""
    lx, lz = scene3d._rotate_y(point[0] - x, point[1] - z, -yaw)
    return abs(max(abs(lx) / (w / 2), abs(lz) / (d / 2)) - 1.0) < 1e-9


def plain(*names, **extra):
    return {n: {"definition": "", "layout_rotation": 0.0, **extra} for n in names}


def belt_pick_inputs(belt_rotation=0.0):
    """The shape of `tests/robotcases.gantry_pick_cell`: create_1 -> belt -> dispose_end, belt ->
    robot -> dispose_1; the belt (4 m) and the robot placed, the CREATE and DISPOSEs not."""
    types = {"create_1": "CREATE", "belt": "CONVEYOR", "dispose_end": "DISPOSE",
             "robot": "MOTION", "dispose_1": "DISPOSE"}
    blocks = plain(*types)
    blocks["belt"].update(length=4.0, layout_rotation=belt_rotation)
    places = {"create_1": None, "belt": (2.0, 0.0), "dispose_end": None, "robot": (0.0, 0.0),
              "dispose_1": None}
    # Canvas points (layout units) put the unplaced blocks on top of the belt and the robot,
    # so the bump has work to do.
    canvas = {"create_1": (0.0, 0.0), "belt": (12.0, 0.0), "dispose_end": (24.0, 0.0),
              "robot": (12.0, 6.0), "dispose_1": (12.0, 6.0)}
    links = [("create_1", "belt"), ("belt", "dispose_end"), ("belt", "robot"),
             ("robot", "dispose_1")]
    return dict(blocks=blocks, places=places, graphics={n: None for n in types}, links=links,
                block_types=types, canvas_points=canvas, robots={"robot": (2.0, 1.5, 0, 0, 0)},
                family_colors={n: "#3366AA" for n in types}, theme_key="studio_light")


# -- C1: the default build is the old one ------------------------------------------------------

def test_without_tiles_the_build_is_the_old_one_and_publishes_places():
    kw = belt_pick_inputs()
    scene = build(**{**kw, "tiles": False})
    assert [a.name for a in scene.assets] == ["belt", "robot"]
    assert all(a.compact for a in scene.assets)
    assert scene.tiles == scene.belts == scene.robots == scene.arrows == [] and scene.glow == {}
    assert [(k.source, k.target) for k in scene.links] == [("belt", "robot")]
    assert (scene.hidden, scene.hidden_links) == (3, 3)
    assert scene.places == {"belt": (2.0, 0.0, 0.0), "robot": (0.0, 0.0, 0.0)}
    assert Scene3D.build(blocks=kw["blocks"], places=kw["places"], graphics=kw["graphics"],
                         links=kw["links"], network=None) == scene


# -- placement, tiles, belts, robots ------------------------------------------------------------

@pytest.mark.parametrize("belt_rotation", [0.0, 30.0])
def test_belt_pick_gives_tiles_a_belt_a_robot_and_no_overlap(belt_rotation):
    kw = belt_pick_inputs(belt_rotation)
    scene = build(**kw)
    full = sorted(t.name for t in scene.tiles if not t.beside)
    labels = sorted((t.name, t.beside) for t in scene.tiles if t.beside)
    assert full == ["create_1#tile", "dispose_1#tile", "dispose_end#tile"]
    assert labels == [("belt#tile", "belt"), ("robot#tile", "robot")]
    [belt] = scene.belts
    assert (belt.name, belt.length, belt.width, belt.height) == ("belt#belt", 4.0, BELT_WIDTH_M,
                                                                 BELT_HEIGHT_M)
    assert (belt.x, belt.z) == (2.0, 0.0) and belt.yaw == pytest.approx(scene3d.yaw_of(belt_rotation))
    assert scene.robots == [RobotRow("robot", 0.0, 0.0, 0.0, 2.0, 1.5)]
    assert scene.assets == [] and scene.hidden == 0 and scene.links == []
    prints = footprints(scene)
    # Real places are never moved: the gantry straddles the belt it picks from, on purpose.
    real = {"belt#belt", "robot"}
    for i, (na, a) in enumerate(prints):
        for nb, b in prints[i + 1:]:
            if {na, nb} != real:
                assert not overlap(a, b), f"{na} overlaps {nb}"
    # Along the belt, belt -> robot has nothing between its ends (the gantry stands over the
    # belt's end): no arrow. A turned belt leaves the line sooner and a short arrow shows.
    arrows = {(a.source, a.target) for a in scene.arrows}
    assert arrows == set(kw["links"]) - ({("belt", "robot")} if belt_rotation == 0.0 else set())
    assert set(scene.places) == set(kw["blocks"])
    assert scene.places["belt"] == (2.0, 0.0, belt.yaw)


def test_tile_sizes_shapes_faces_and_labels():
    scene = build(**belt_pick_inputs())
    tiles = {t.name: t for t in scene.tiles}
    create = tiles["create_1#tile"]
    assert (create.w, create.d, create.h, create.y0) == (*TILE_SIZE_M, TILE_HEIGHT_M, 0.0)
    assert create.shape == "pill" and create.face_key == ("CREATE", "", "studio_light")
    assert create.label == "Create 1" and create.color == "#3366AA" and create.definition == ""
    label = tiles["belt#tile"]
    assert (label.w, label.d) == pytest.approx((TILE_SIZE_M[0] * LABEL_TILE_SCALE,
                                                TILE_SIZE_M[1] * LABEL_TILE_SCALE))
    # The label stands on the belt's +z side, the side the default camera looks at.
    assert label.z > 0.0 and abs(label.x - 2.0) < 1.0


def test_a_turned_belt_keeps_its_label_beside_it():
    """Minor fix: the label starts outside the belt along its own side normal, not at its
    bounding box's edge (a 40 m belt at 45 degrees put it 10.6 m away)."""
    blocks = plain("belt", length=40.0, layout_rotation=45.0)
    scene = build(blocks=blocks, places={"belt": (0.0, 0.0)}, graphics={"belt": None},
                  block_types={"belt": "CONVEYOR"})
    [belt] = scene.belts
    label = next(t for t in scene.tiles if t.beside == "belt")
    assert math.hypot(label.x - belt.x, label.z - belt.z) < 1.5
    # on the belt's own +z side
    nx, nz = scene3d._rotate_y(0.0, 1.0, belt.yaw)
    assert (label.x - belt.x) * nx + (label.z - belt.z) * nz > 0
    assert not overlap(corners(label.x, label.z, label.w, label.d, 0.0),
                       corners(belt.x, belt.z, belt.length, belt.width, belt.yaw))


def test_a_flowchart_only_model_keeps_its_canvas_arrangement():
    names = [f"b{i}" for i in range(8)]
    canvas = {n: (i * 150.0, (i % 3) * 20.0) for i, n in enumerate(names)}
    scene = build(blocks=plain(*names), places={n: None for n in names},
                  graphics={n: None for n in names},
                  block_types={n: "PROCESS" for n in names}, canvas_points=canvas)
    by_x = [t.name.split("#")[0] for t in sorted(scene.tiles, key=lambda t: t.x)]
    assert by_x == sorted(names, key=lambda n: canvas[n][0])
    assert scene.bounds != scene3d.EMPTY_BOUNDS
    assert {n: scene.places[n][:2] for n in names} == {
        t.name.split("#")[0]: (t.x, t.z) for t in scene.tiles}


def test_a_plain_block_is_a_tile_and_a_sizeless_mesh_on_the_network_a_floor_tag():
    blocks = {**plain("station", "nowhere", on_network=True),
              "dock": {"definition": "dock", "layout_rotation": 0, "on_network": True}}
    scene = build(blocks=blocks, places={"station": (1.0, 2.0), "dock": (9.0, 2.0),
                                         "nowhere": None},
                  graphics={"station": None, "dock": None, "nowhere": None},
                  meshes={"dock": "dock.glb"})
    assert scene.hidden == 1
    [tile] = [t for t in scene.tiles if not t.beside]
    assert (tile.name, tile.x, tile.z) == ("station#tile", 1.0, 2.0)
    assert (tile.w, tile.d, tile.h) == (*TILE_SIZE_M, TILE_HEIGHT_M) and tile.label == "station"
    [row] = scene.assets
    assert row.compact and (row.w, row.h, row.d) == scene3d.NODE_TAG_SIZE_M


def test_a_mover_gets_a_tile_at_its_depot_and_glows_its_tile_only():
    blocks = {"fleet": {"definition": "forklift", "layout_rotation": 0.0}}
    scene = build(blocks=blocks, places={"fleet": (5.0, 3.0)},
                  graphics={"fleet": {"size_m": [2.4, 1.2], "color": "#AA5500"}},
                  meshes={"forklift": "meshes/logistics/forklift.glb"},
                  block_types={"fleet": "SUBMODEL"}, movers=frozenset({"fleet"}),
                  family_colors={"fleet": "#225588"})
    assert scene.assets == []                       # the vehicles are the view's to draw
    [tile] = scene.tiles
    assert (tile.name, tile.x, tile.z, tile.beside) == ("fleet#tile", 5.0, 3.0, "")
    assert scene.glow["fleet"] == ("#AA5500", frozenset({"fleet#tile"}))


def test_a_library_item_is_its_asset_and_a_label_tile_in_its_colour():
    blocks = {"mc": {"definition": "ws", "layout_rotation": 0.0}, **plain("plain")}
    scene = build(blocks=blocks, places={"mc": (0.0, 0.0), "plain": (10.0, 0.0)},
                  graphics={"mc": {"size_m": [3, 1.5], "color": "#AA5500"}, "plain": None},
                  meshes={"ws": "ws.glb"}, block_types={"mc": "SUBMODEL", "plain": "PROCESS"},
                  family_colors={"mc": "#225588", "plain": "#33AA33"}, theme_key="dark")
    [asset] = scene.assets
    assert asset.name == "mc" and asset.mesh == "ws.glb"
    assert scene.glow["mc"] == ("#AA5500", frozenset({"mc", "mc#tile"}))
    assert scene.glow["plain"] == ("#33AA33", frozenset({"plain#tile"}))
    label = next(t for t in scene.tiles if t.beside == "mc")
    # I4: a library item's face is keyed by its definition and painted in its own colour
    assert (label.color, label.definition, label.face_key) == ("#AA5500", "ws",
                                                               ("SUBMODEL", "ws", "dark"))
    other = next(t for t in scene.tiles if t.name == "plain#tile")
    assert (other.color, other.face_key) == ("#33AA33", ("PROCESS", "", "dark"))


# -- I3: robots ---------------------------------------------------------------------------------

def test_a_placed_robot_stands_at_its_offset_in_the_block_s_frame():
    """A palletizer BATCH turned 90 degrees clockwise with robot_at = [1, 0, 90]: the robot is
    1 m along the block's own x, which points south, and turned a further 90 degrees."""
    scene = build(blocks=plain("pal", layout_rotation=90.0), places={"pal": (5.0, 5.0)},
                  graphics={"pal": None}, block_types={"pal": "BATCH"},
                  robots={"pal": (2.0, 1.0, 1.0, 0.0, 90.0)})
    [robot] = scene.robots
    assert (robot.name, robot.w, robot.d) == ("pal", 2.0, 1.0)
    assert (robot.x, robot.z) == pytest.approx((5.0, 6.0))
    assert robot.yaw == pytest.approx(scene3d.yaw_of(180.0))
    assert scene.places["pal"] == pytest.approx((5.0, 5.0, scene3d.yaw_of(90.0)))
    assert scene.glow["pal"][1] == frozenset({"pal", "pal#tile"})
    kind, name, point = ray_pick(scene, (robot.x, 30.0, robot.z), DOWN)
    assert (kind, name) == ("block", "pal") and point[1] == pytest.approx(ROBOT_HEIGHT_M)


@pytest.mark.parametrize("rotation, at", [(37.0, (1.2, -0.7, 25.0)), (-110.0, (-0.4, 2.1, -60.0))])
def test_the_robot_offset_is_the_engine_s_robot_at(rotation, at):
    """The robot stands where the engine plans it: `robot_base @ cell_pose(*robot_at)`
    (`pallets._robot_frame`), read back from the cell frame (y north) to the plan."""
    from nagasim.core.robotics.moves import cell_pose
    pose = cell_pose(4.0, -3.0, rotation) @ cell_pose(*at)
    want_x, want_z = pose[0, 3], -pose[1, 3]
    want_turn = -math.degrees(math.atan2(pose[1, 0], pose[0, 0]))     # clockwise on the plan
    scene = build(blocks=plain("pal", layout_rotation=rotation), places={"pal": (4.0, -3.0)},
                  graphics={"pal": None}, block_types={"pal": "BATCH"},
                  robots={"pal": (2.0, 1.0, *at)})
    [robot] = scene.robots
    assert (robot.x, robot.z) == pytest.approx((want_x, want_z))
    assert robot.yaw == pytest.approx(scene3d.yaw_of(want_turn))


def test_an_unplaced_robot_is_bumped_as_a_unit_with_its_label_beside_it():
    blocks = plain("t", "pal")
    scene = build(blocks=blocks, places={"t": (0.0, 0.0), "pal": None},
                  graphics={"t": None, "pal": None}, block_types={"t": "PROCESS", "pal": "BATCH"},
                  canvas_points={"pal": (-6.0, 0.0)}, robots={"pal": (2.0, 1.0, 1.0, 0.0, 0.0)})
    [robot] = scene.robots
    # the block's place moved with its robot
    assert scene.places["pal"][:2] == pytest.approx((robot.x - 1.0, robot.z))
    assert (robot.x, robot.z) != (0.0, 0.0)
    label = next(t for t in scene.tiles if t.beside == "pal")
    assert math.hypot(label.x - robot.x, label.z - robot.z) < 2.0
    prints = footprints(scene)
    for i, (na, a) in enumerate(prints):
        for nb, b in prints[i + 1:]:
            assert not overlap(a, b), (na, nb)


def test_a_robot_with_a_resolved_asset_3d_carries_its_mesh():
    scene = build(blocks=plain("cell"), places={"cell": (0.0, 0.0)}, graphics={"cell": None},
                  block_types={"cell": "MOTION"}, robots={"cell": (1.0, 1.0, 0, 0, 0)},
                  asset_3d={"cell": "automation/irb"}, meshes={"automation/irb": "irb.glb"})
    assert scene.robots[0].mesh == "irb.glb" and scene.assets == []


# -- I2: a conveyor that names an asset ---------------------------------------------------------

def test_a_conveyor_with_a_resolved_asset_3d_is_its_mesh_and_an_unresolved_one_a_belt():
    blocks = {**plain("own", length=6.0), **plain("missing", length=4.0)}
    scene = build(blocks=blocks, places={"own": (0.0, 0.0), "missing": (0.0, 10.0)},
                  graphics={"own": None, "missing": None},
                  block_types={"own": "CONVEYOR", "missing": "CONVEYOR"},
                  asset_3d={"own": "logistics/roller", "missing": "logistics/nope"},
                  meshes={"logistics/roller": "roller.glb"})
    [asset] = scene.assets
    assert (asset.name, asset.mesh, asset.w, asset.d, asset.h) == (
        "own", "roller.glb", 6.0, BELT_WIDTH_M, BELT_HEIGHT_M)
    assert [b.name for b in scene.belts] == ["missing#belt"]
    assert {t.beside for t in scene.tiles} == {"own", "missing"}
    assert scene.notes == ["missing: 3D asset 'logistics/nope' is not installed."]


def test_an_unresolved_asset_3d_gives_a_full_tile_and_a_note():
    blocks = plain("press", "drill")
    scene = build(blocks=blocks, places={"press": (0.0, 0.0), "drill": (8.0, 0.0)},
                  graphics={"press": None, "drill": None}, meshes={"tools/drill": "drill.glb"},
                  asset_3d={"press": "tools/press", "drill": "tools/drill"},
                  block_types={"press": "PROCESS", "drill": "PROCESS"})
    assert [t.name for t in scene.tiles if not t.beside] == ["press#tile"]
    assert [a.name for a in scene.assets] == ["drill"] and scene.assets[0].mesh == "drill.glb"
    assert scene.notes == ["press: 3D asset 'tools/press' is not installed."]


# -- D1: a placed plain tile over a placed item --------------------------------------------------

def test_a_placed_tile_over_a_placed_item_stays_on_the_floor():
    """D1432: a placed plain tile is no longer lifted onto the belt, mesh or robot it overlaps
    (the D1 lift); it stays at y0 = 0, and the taller item over it picks first."""
    blocks = {**plain("belt", length=4.0), **plain("on_belt", "both", "free", "twin", "robot")}
    places = {"belt": (0.0, 0.0), "on_belt": (0.0, 0.0), "both": (2.5, 0.0), "free": (0.0, 9.0),
              "twin": (0.0, 9.0), "robot": (3.5, 0.0)}
    scene = build(blocks=blocks, places=places, graphics={n: None for n in blocks},
                  block_types={"belt": "CONVEYOR", "robot": "MOTION"},
                  robots={"robot": (1.0, 1.0, 0, 0, 0)})
    tiles = {t.name: t for t in scene.tiles}
    assert {t.y0 for t in tiles.values()} == {0.0}
    # two placed tiles at one point stay where the modeller put them
    assert (tiles["free#tile"].x, tiles["free#tile"].z) == (tiles["twin#tile"].x,
                                                            tiles["twin#tile"].z) == (0.0, 9.0)
    kind, name, point = ray_pick(scene, (-0.6, 30.0, 0.0), DOWN)
    assert (kind, name) == ("block", "belt")
    assert point[1] == pytest.approx(BELT_HEIGHT_M)


# -- I5: arrows ----------------------------------------------------------------------------------

def test_arrows_run_edge_to_edge_in_the_link_colour():
    scene = build(**belt_pick_inputs(), link_color="#445566")
    tiles = {t.name: t for t in scene.tiles}
    belt = scene.belts[0]
    arrow = next(a for a in scene.arrows if (a.source, a.target) == ("create_1", "belt"))
    create = tiles["create_1#tile"]
    assert on_edge((arrow.x1, arrow.z1), create.x, create.z, create.w, create.d, create.yaw)
    assert on_edge((arrow.x2, arrow.z2), belt.x, belt.z, belt.length, belt.width, belt.yaw)
    assert arrow.color == "#445566"


def test_arrows_skip_self_links_and_overlapping_ends_and_fill_only_arrows():
    blocks = plain("a", "b", "c")
    scene = build(blocks=blocks, places={"a": (0.0, 0.0), "b": (10.0, 0.0), "c": (0.0, 0.0)},
                  graphics={n: None for n in blocks},
                  links=[("a", "b"), ("a", "a"), ("a", "c"), ("b", "missing")])
    assert scene.links == []
    [arrow] = scene.arrows
    half = TILE_SIZE_M[0] / 2
    assert (arrow.x1, arrow.z1, arrow.x2, arrow.z2) == pytest.approx((half, 0.0, 10 - half, 0.0))
    assert scene.hidden_links == 1


# -- picking and rows ----------------------------------------------------------------------------

def test_ray_pick_on_a_tile_or_a_belt_returns_its_block():
    scene = build(**belt_pick_inputs())
    tile = next(t for t in scene.tiles if t.name == "create_1#tile")
    kind, name, point = ray_pick(scene, (tile.x, 30.0, tile.z), DOWN)
    assert (kind, name) == ("block", "create_1")
    assert point[1] == pytest.approx(TILE_HEIGHT_M)
    belt = scene.belts[0]
    assert ray_pick(scene, (belt.x + 1.5, 30.0, belt.z), DOWN)[:2] == ("block", "belt")


def test_a_block_with_neither_place_nor_canvas_point_stays_hidden():
    scene = build(blocks=plain("a"), places={"a": None}, graphics={"a": None}, links=[("a", "a")])
    assert scene.hidden == 1 and scene.tiles == [] and scene.hidden_links == 1


def test_new_rows_are_frozen():
    for row in (TileRow("a#tile", 0, 0, 0, 1, 1, 0.06, "rect", "#000000", ("", "", ""), "a"),
                BeltRow("a#belt", 0, 0, 0, 1, 0.8, 0.75), RobotRow("a", 0, 0, 0, 1, 1),
                ArrowRow("a", "b", 0, 0, 1, 1, "#000000")):
        with pytest.raises(Exception):
            row.x = 5.0


def test_an_unplaced_conveyor_is_a_tile_not_a_belt():
    scene = build(blocks=plain("belt", length=4.0), places={"belt": None},
                  graphics={"belt": None}, block_types={"belt": "CONVEYOR"},
                  canvas_points={"belt": (60.0, 30.0)})
    assert scene.belts == []
    [tile] = scene.tiles
    assert (tile.name, tile.beside) == ("belt#tile", "")
    assert (tile.x, tile.z) == pytest.approx((0.8, 0.4))      # 60 x 30 canvas units at 75 a metre


# -- Task 8: footprints, robot height, belt tops, vehicles, the canvas fit -----------------------

def test_every_drawn_block_has_a_footprint_and_a_robot_block_its_own_place():
    """`Scene3D.footprints` is where tokens queue: a tile's, a belt's, a mesh's, and for a robot
    block its own place (a palletizer's pallet), not its robot's."""
    blocks = {**plain("t", "pal"), "belt": {"definition": "", "layout_rotation": 0.0, "length": 4.0},
              "mc": {"definition": "ws", "layout_rotation": 0.0}}
    scene = build(blocks=blocks, places={"t": (9.0, 0.0), "pal": (0.0, 5.0), "belt": (0.0, 0.0),
                                         "mc": (0.0, -6.0)},
                  graphics={"mc": {"size_m": [2, 1]}}, meshes={"ws": "ws.glb"},
                  block_types={"t": "PROCESS", "pal": "BATCH", "belt": "CONVEYOR", "mc": "SUBMODEL"},
                  robots={"pal": (1.0, 2.0, 1.5, 0.0, 0.0, 3.2)})
    prints = scene.footprints
    assert set(prints) == {"t", "pal", "belt", "mc"}
    assert (prints["t"].w, prints["t"].d) == TILE_SIZE_M
    assert (prints["belt"].w, prints["belt"].d) == (4.0, BELT_WIDTH_M)
    assert (prints["mc"].w, prints["mc"].d) == (2, 1)
    assert (prints["pal"].x, prints["pal"].z) == (0.0, 5.0)
    [robot] = scene.robots
    assert (robot.x, robot.h) == (1.5, 3.2)
    hit = ray_pick(scene, (1.5, 10.0, 5.0), DOWN)
    assert hit[:2] == ("block", "pal") and hit[2][1] == pytest.approx(3.2)


def test_a_vehicle_picks_as_its_block():
    scene = build(blocks=plain("fleet"), places={"fleet": (0.0, 0.0)}, graphics={"fleet": None})
    hit = ray_pick(scene, (20.0, 10.0, 0.0), DOWN, movers=[("fleet", 20.0, 0.0, 0.0, 2.4, 1.8, 1.1)])
    assert hit[:2] == ("block", "fleet") and hit[2][1] == pytest.approx(1.8)


def test_canvas_points_on_one_spot_fall_back_to_the_default_scale():
    """Two placed blocks a hair apart on the canvas would give a huge scale: the default
    instead, shifted so their mean canvas point lands on their mean floor place."""
    fit = scene3d.canvas_fit({"a": (100.0, 100.0), "b": (100.0, 100.4)},
                             {"a": (0.0, 0.0), "b": (40.0, 0.0)})
    unit = 1.0 / scene3d.CANVAS_UNITS_PER_METRE
    assert fit == pytest.approx((unit, 20.0 - 100.0 * unit, 0.0 - 100.2 * unit))



def test_a_robot_footprint_is_centred_on_its_solids_not_its_base():
    """A gantry's beam runs to one side of its base: the footprint (cx, cz) from the base, in
    the robot's own frame, is what is bumped, picked and kept clear; the row keeps the base."""
    scene = build(blocks=plain("g", layout_rotation=90.0), places={"g": (0.0, 0.0)},
                  graphics={"g": None}, block_types={"g": "MOTION"},
                  robots={"g": (1.0, 4.0, 0.0, 0.0, 0.0, 3.0, 0.0, -2.0)})
    [robot] = scene.robots
    assert (robot.x, robot.z, robot.cz) == (0.0, 0.0, -2.0)
    cx, cz = robot.centre()                     # turned 90 clockwise: own -z points west
    assert (cx, cz) == pytest.approx(scene3d._rotate_y(0.0, -2.0, robot.yaw))
    assert ray_pick(scene, (cx, 10.0, cz), DOWN)[:2] == ("block", "g")
    assert ray_pick(scene, (-cx, 10.0, -cz), DOWN)[0] == "ground"


# -- final review fixes ------------------------------------------------------------

def test_a_plain_block_linked_to_a_mesh_stands_at_the_meshs_size():
    """Final review C2: a PROCESS linked to airport/baggage_tug (8.7 x 1.6 x 2.7 m in the
    manifest) was a 1 x 0.5 m compact row; it takes the manifest's size, its label just outside."""
    pytest.importorskip("product", reason="the mesh manifest is the product's")
    from nagasim.core.document import ModelDocument
    from nagasim.scene.gather import scene_inputs

    doc = ModelDocument()
    tug = doc.add_block("PROCESS", (0, 0))
    doc.set_layout_positions({tug: (10.0, 5.0)})
    doc.set_asset_3d({tug: "airport/baggage_tug"})
    inputs = scene_inputs(doc)
    assert inputs.asset_sizes == {"airport/baggage_tug": pytest.approx((8.7, 1.6, 2.7))}
    scene = Scene3D.from_inputs(inputs)
    [row] = scene.assets
    assert (row.w, row.d, row.h) == pytest.approx((8.7, 1.6, 2.7)) and not row.compact
    label = next(t for t in scene.tiles if t.beside == tug)
    assert not overlap(corners(label.x, label.z, label.w, label.d, 0.0),
                       corners(row.x, row.z, row.w, row.d, row.yaw))
    # just outside the footprint's +z side: within the gap, the label's half depth and a margin
    edge = row.z + row.d / 2.0
    assert 0.0 < label.z - label.d / 2.0 - edge < scene3d.PLACE_GAP_M + 0.1
    assert label.x == pytest.approx(row.x)


def test_a_non_finite_place_or_canvas_point_counts_as_none():
    """Final review M1: a NaN layout_position or an infinite canvas point made the bump raise."""
    from nagasim.core.document import ModelDocument
    from nagasim.scene.gather import scene_inputs

    doc = ModelDocument({"blocks": [
        {"name": "a", "type": "PROCESS", "position": [0, 0], "layout_position": [math.nan, 1.0]},
        {"name": "b", "type": "PROCESS", "position": [math.inf, 0]},
        {"name": "c", "type": "PROCESS", "position": [150, 0]}], "links": []})
    inputs = scene_inputs(doc)
    assert inputs.places["a"] is None and "b" not in inputs.canvas_points
    scene = Scene3D.from_inputs(inputs)
    assert set(scene.places) == {"a", "c"} and scene.hidden == 1
    assert all(math.isfinite(v) for p in scene.places.values() for v in p)


def test_parts_on_a_conveyor_drawn_with_its_own_mesh_ride_at_the_meshs_height():
    """Final review minor: parts rode at floor height on a conveyor drawn as its own mesh."""
    blocks = plain("belt", "line", length=6.0)
    scene = build(blocks=blocks, places={"belt": (0.0, 0.0), "line": (0.0, 5.0)},
                  graphics={"belt": None, "line": None},
                  block_types={"belt": "CONVEYOR", "line": "CONVEYOR"},
                  asset_3d={"belt": "lib/roller"}, meshes={"lib/roller": "roller.glb"},
                  asset_sizes={"lib/roller": (6.0, 1.0, 1.1)})
    assert [a.name for a in scene.assets] == ["belt"] and [b.name for b in scene.belts] == ["line#belt"]
    state = {"entities": {1: ("belt", "Box"), 2: ("line", "Box")}, "queues": {}}
    frame = scene3d.build_frame(state, scene=scene, belt_points={1: (0.5, 0.0), 2: (0.5, 5.0)})
    by_id = {t.id: t for t in frame.tokens}
    assert by_id[1].y == pytest.approx(1.1) and by_id[2].y == pytest.approx(BELT_HEIGHT_M)


def test_a_mover_with_an_uninstalled_3d_asset_says_so():
    scene = build(blocks=plain("fleet"), places={"fleet": (0.0, 0.0)}, graphics={"fleet": None},
                  movers=frozenset({"fleet"}), asset_3d={"fleet": "lib/missing"})
    assert scene.notes == ["fleet: 3D asset 'lib/missing' is not installed."]
    [tile] = scene.tiles
    assert not tile.beside              # a mover's block stays a full tile


# -- modeller walk 2026-11-21 ---------------------------------------------------------------------

def _gantry_over_a_tile():
    tile = TileRow(name="under#tile", x=0.0, z=0.0, yaw=0.0, w=1.0, d=1.0, h=TILE_HEIGHT_M,
                   shape="rect", color="#888888", face_key=("PROCESS", "", ""), label="under")
    robot = RobotRow(name="gantry", x=0.0, z=0.0, yaw=0.0, w=6.0, d=6.0, h=3.6)
    scene = Scene3D()
    scene.tiles, scene.robots = [tile], [robot]
    return scene


def test_a_tile_under_a_gantrys_pick_box_stays_clickable():
    """F7: a slanted ray meets the gantry's solid pick box before the tile under (or behind) its
    open beam; the tile wins. A ray into the box that meets no tile still picks the robot."""
    scene = _gantry_over_a_tile()
    origin = (-10.0, 10.0, 0.0)
    to_tile = tuple(c / math.dist(origin, (0.0, TILE_HEIGHT_M, 0.0))
                    for c in (10.0, TILE_HEIGHT_M - 10.0, 0.0))
    assert ray_pick(scene, origin, to_tile)[:2] == ("block", "under")
    assert ray_pick(scene, (2.5, 10.0, 2.5), DOWN)[:2] == ("block", "gantry")
    scene.tiles = []
    assert ray_pick(scene, origin, to_tile)[:2] == ("block", "gantry")


def test_the_camera_fits_the_items_and_the_ground_keeps_its_margin():
    """F4: `bounds` (the ground) keeps the 10 m margin; `content_bounds`, which the view's camera
    fits, has CONTENT_MARGIN_M round the items, so a small model fills the view."""
    scene = build(blocks=plain("a", "b"), places={"a": (0.0, 0.0), "b": (12.0, 4.0)},
                  graphics={"a": None, "b": None})
    xmin, zmin, xmax, zmax = scene.bounds
    cxmin, czmin, cxmax, czmax = scene.content_bounds
    assert (cxmin - xmin, czmin - zmin) == pytest.approx((10.0 - scene3d.CONTENT_MARGIN_M,) * 2)
    assert (xmax - cxmax, zmax - czmax) == pytest.approx((10.0 - scene3d.CONTENT_MARGIN_M,) * 2)
    camera = scene3d.Camera()
    camera.fit(scene.content_bounds, scene3d.DEFAULT_FOV_DEG, 1.6)
    xs = [scene3d.project(camera, (x, 0.0, z), 800, 500)[0]
          for x in (cxmin, cxmax) for z in (czmin, czmax)]
    assert (max(xs) - min(xs)) / 800 >= 0.6


def test_a_label_over_a_nearer_one_is_hidden_and_a_kept_one_always_shows():
    """F3: nearest first; a box overlapping a shown one is hidden, so a hidden label hides
    nothing; a kept label (the selection's) shows whatever its depth; touching is no overlap."""
    near, far, chain = ("near", 0, 0, 100, 20, 5.0, False), ("far", 50, 10, 150, 30, 9.0, False), \
        ("chain", 120, 25, 220, 45, 12.0, False)
    assert scene3d.declutter_labels([far, near, chain]) == {"far"}       # chain only met "far"
    assert scene3d.declutter_labels([("far", *far[1:6], True), near, chain]) == {"near", "chain"}
    assert scene3d.declutter_labels([near, ("touch", 100, 0, 200, 20, 9.0, False)]) == set()


def _gantry_with_solids():
    """Two 0.2 m posts 3 m tall at x = -2.9 and +2.9 and a beam across their tops: an open
    frame inside a 6 x 3.6 x 6 m pick box, with a tile on the floor at its middle."""
    def solid(centre, half):
        return (centre, tuple(tuple((1.0 / half[i]) if i == j else 0.0 for j in range(3))
                              for i in range(3)))
    solids = (solid((-2.9, 1.5, 0.0), (0.1, 1.5, 0.1)), solid((2.9, 1.5, 0.0), (0.1, 1.5, 0.1)),
              solid((0.0, 3.3, 0.0), (3.0, 0.3, 0.3)))
    scene = _gantry_over_a_tile()
    scene.robots = [RobotRow(name="gantry", x=0.0, z=0.0, yaw=0.0, w=6.0, d=6.0, h=3.6,
                             mesh="memory:robot/x", solids=solids)]
    return scene


def test_a_robot_with_solids_is_picked_by_its_body_and_a_tile_shows_through_its_gaps():
    """F7 ruling: the nearest real hit. A click on the drawn post or beam picks the robot, even
    with a tile behind it; a tile seen through the empty part of the pick box picks the tile."""
    scene = _gantry_with_solids()
    toward = lambda o, p: tuple(c / math.dist(o, p) for c in (p[0] - o[0], p[1] - o[1], p[2] - o[2]))
    origin = (0.0, 10.0, -10.0)      # under the beam, between the posts, into the pick box
    assert ray_pick(scene, origin, toward(origin, (0.0, TILE_HEIGHT_M, 0.0)))[:2] == ("block", "under")
    post = (-6.0, 1.5, 0.0)          # level with the post's middle: the post is in front of the tile
    assert ray_pick(scene, post, toward(post, (0.0, 0.0, 0.0)))[:2] == ("block", "gantry")
    assert ray_pick(scene, (0.0, 10.0, 0.0), DOWN)[:2] == ("block", "gantry")       # the beam
    assert ray_pick(scene, (1.5, 10.0, 2.0), DOWN)[0] == "ground"                    # a gap


# -- D1708: a timed link is a slab ---------------------------------------------------------------

def test_a_timed_link_is_a_slab_from_the_belts_exit_and_an_instant_link_keeps_its_arrow():
    """A link with a travel time (`link_ends`) becomes a `ConnectorRow` on the floor from below
    its belt's exit to a plain block's place, with one riser up to the belt's top at the belt
    end only (D1709), and draws no arrow; an instant link keeps its arrow and gets no slab. The
    slab is `CONNECTOR_THICK_M` thick everywhere."""
    kw = belt_pick_inputs()
    kw["places"]["dispose_end"] = (8.0, 0.0)
    scene = build(**kw, link_ends={("belt", "dispose_end"): ((4.0, 0.0), None)},
                  link_color="#445566")
    [row] = scene.connectors
    x, z, _yaw = scene.places["dispose_end"]
    assert (row.source, row.target, row.x1, row.z1, row.x2, row.z2) == (
        "belt", "dispose_end", 4.0, 0.0, x, z)
    floor = scene3d.CONNECTOR_THICK_M
    assert (row.y1, row.y2, row.top1, row.top2) == (floor, floor, BELT_HEIGHT_M, floor)
    arrows = {(a.source, a.target) for a in scene.arrows}
    assert ("belt", "dispose_end") not in arrows and ("create_1", "belt") in arrows
    (points, normals, tris), (head, head_normals, head_tris), starts = scene3d.connector_triangles([row])
    assert len(points) == len(normals) == 24 and len(tris) == 12 and len(head_tris) == 1
    assert starts == [(("belt", "dispose_end"), 0)]
    # The four corners above each end: top at the row's height, bottom one thickness down.
    for end, top in ((row.x1, row.y1), (x, row.y2)):
        ys = sorted({round(p[1], 6) for p in points if abs(p[0] - end) < 1e-6})
        assert ys == [round(top - scene3d.CONNECTOR_THICK_M, 6), round(top, 6)], (end, ys)
    widths = {round(abs(p[2] - z), 6) for p in points if abs(p[0] - x) < 1e-6}
    assert widths == {round(scene3d.CONNECTOR_WIDTH_M / 2, 6)}
    assert all(p[1] > scene3d.connector_top(row, p[0], p[2]) for p in head)
    # One riser, a rod over the belt's exit from the floor to the belt's top (4 sides + cap).
    rp, rn, rt = scene3d.riser_triangles([row])
    assert len(rp) == len(rn) == 20 and len(rt) == 10
    assert all(math.hypot(p[0] - row.x1, p[2] - row.z1) < scene3d.CONNECTOR_RISER_M for p in rp)
    assert {round(p[1], 6) for p in rp} == {0.0, round(BELT_HEIGHT_M, 6)}
    # The path: off the belt's end (half a part past the exit), down beside the riser, along
    # the slab to the place, at one speed.
    drop, run = BELT_HEIGHT_M - floor, math.hypot(x - row.x1, z - row.z1) - 0.2
    start = (row.x1 - 0.2, row.z1)
    assert scene3d.connector_point(row, 0.0, start, None, 0.2) == (row.x1 - 0.2, BELT_HEIGHT_M, row.z1)
    total = 0.4 + drop + run
    mid_drop = scene3d.connector_point(row, (0.4 + drop / 2) / total, start, None, 0.2)
    assert abs(mid_drop[0] - (row.x1 + 0.2)) < 1e-9
    assert abs(mid_drop[1] - (BELT_HEIGHT_M - drop / 2)) < 1e-9
    end = scene3d.connector_point(row, 1.0, start, None, 0.2)
    assert abs(end[0] - x) < 1e-9 and abs(end[1] - floor) < 1e-9
    # Every face is wound to face its normal: the page's single-sided materials cull the rest.
    for pts, nrm, faces in ((points, normals, tris), (head, head_normals, head_tris),
                            (rp, rn, rt)):
        for i, j, k in faces:
            a, b, c = pts[i], pts[j], pts[k]
            u = [b[m] - a[m] for m in range(3)]
            v = [c[m] - a[m] for m in range(3)]
            n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
            assert sum(n[m] * nrm[i][m] for m in range(3)) > 0, (i, j, k)
    assert build(**belt_pick_inputs()).connectors == []
