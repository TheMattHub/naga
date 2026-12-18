"""Conveyor kit C, Task 4: floor conveyor pieces and transfers as kit rows in `scene/scene3d.py`.

A floor piece (a CONVEYOR with a `path`) is drawn as the kit's parts (`KitRow`) plus its chord
boxes (`Scene3D.kit_boxes`), which serve picking, glow and the bump; an untyped piece draws the
boxes themselves (D1429). Plain tiles are no longer lifted onto what they overlap (D1432).
No Qt: pure rows.
"""
import math

import pytest

from nagasim.core.conveyor_path import Pose, parse_path
from nagasim.core.conveyor_types import TYPES
from nagasim.core.document import ModelDocument
from nagasim.scene import conveyorkit
from nagasim.scene import gather
from nagasim.scene import scene3d
from nagasim.scene.scene3d import BELT_HEIGHT_M, BELT_WIDTH_M, BeltRow, KitRow, Scene3D, ray_pick

DOWN = (0.0, -1.0, 0.0)


def build(**kw):
    kw.setdefault("places", {n: (0.0, 0.0) for n in kw.get("blocks", {})})
    kw.setdefault("graphics", {n: None for n in kw.get("blocks", {})})
    kw.setdefault("links", [])
    kw.setdefault("network", None)
    kw.setdefault("tiles", True)
    return Scene3D.build(**kw)


def plain(*names, **extra):
    return {n: {"definition": "", "layout_rotation": 0.0, **extra} for n in names}


def piece(kind, path, at=(0.0, 0.0), heading=0.0, diverts=()):
    return {"kind": kind, "start": Pose(at[0], at[1], heading), "segments": parse_path(path),
            "diverts": list(diverts)}


def transfer(mechanism, at, line_type, rotation=0.0, lift_height=1.0):
    return {"transfer": mechanism, "position": at, "rotation": rotation, "line_type": line_type,
            "lift_height": lift_height}


def rows_of(scene, name, part=None):
    return [r for r in scene.kit if r.piece == name and (part is None or r.part == part)]


def facing(row):
    """The world (x, z) of a row's local +Z: a rail's outer face, a lift deck's shoe side."""
    return scene3d._rotate_y(0.0, 1.0, row.yaw)


def run_ends(rows):
    """(lowest start, highest end) along world x of an eastward piece's rows: each part spans
    its PARTS length along its heading."""
    spans = [(r.x - conveyorkit.PARTS[r.part].length / 2, r.x + conveyorkit.PARTS[r.part].length / 2)
             for r in rows]
    return min(a for a, _ in spans), max(b for _, b in spans)


def doc(blocks, links=()):
    return ModelDocument({"blocks": blocks,
                          "links": [{"source": s, "target": t} for s, t in links]})


# -- the brief's tests ---------------------------------------------------------------------------

def test_a_typed_floor_piece_becomes_kit_rows_not_a_belt_box():
    path = [{"straight": 3.37}]
    scene = build(blocks=plain("p"), block_types={"p": "CONVEYOR"},
                  floor_pieces={"p": piece("roller", path)})
    assert not [b for b in scene.belts if b.name.startswith("p#")]
    want = conveyorkit.assemble_piece("roller", Pose(0.0, 0.0, 0.0), parse_path(path), [])
    rows = rows_of(scene, "p")
    assert len(rows) == len(want) and all(isinstance(r, KitRow) for r in rows)
    half = TYPES["roller"].width / 2 + conveyorkit.PROUD_M
    for r in rows:
        assert -1e-9 <= r.x <= 3.37 + 1e-9 and abs(r.z) <= half + 1e-9
    (box,) = scene.kit_boxes["p"]
    assert (box.length, box.width, box.height) == pytest.approx(
        (3.37, TYPES["roller"].width, TYPES["roller"].height))
    assert scene.ride_heights["p"] == TYPES["roller"].height
    # one place (its entry, where layout_position puts it), one footprint, a label beside it
    assert scene.places["p"] == pytest.approx((0.0, 0.0, 0.0))
    assert "p" in scene.footprints
    assert [t.beside for t in scene.tiles if t.name == "p#tile"] == ["p"]
    assert box.name in scene.glow["p"][1]
    kind, name, _ = ray_pick(scene, (2.0, 10.0, 0.0), DOWN)
    assert (kind, name) == ("block", "p")


def test_an_untyped_piece_keeps_generated_boxes_along_its_path():
    path = [{"arc": {"radius": 2.0, "angle": 90.0, "turn": "right"}}]
    scene = build(blocks=plain("a"), block_types={"a": "CONVEYOR"},
                  floor_pieces={"a": piece("", path)})
    boxes = scene.kit_boxes["a"]
    assert len(boxes) == math.ceil(2.0 * math.pi / 2 / conveyorkit.CHORD_M)
    assert all((b.width, b.height) == (BELT_WIDTH_M, BELT_HEIGHT_M) for b in boxes)
    assert [b for b in scene.belts if b.name.startswith("a#")] == boxes
    assert len({b.name for b in boxes}) == len(boxes)
    assert all(b.name.rsplit("#", 1)[0] == "a" for b in boxes)
    assert rows_of(scene, "a") == []
    assert scene.ride_heights["a"] == BELT_HEIGHT_M
    # every chord's ends lie on the arc: centre (0, 2), radius 2
    for b in boxes:
        for end in (-0.5, 0.5):
            dx, dz = scene3d._rotate_y(b.length * end, 0.0, b.yaw)
            assert math.hypot(b.x + dx, b.z + dz - 2.0) == pytest.approx(2.0, abs=1e-9)


def test_a_transfer_stands_at_its_in_lines_height():
    d = doc([{"name": "a", "type": "CONVEYOR", "position": [0, 0], "layout_position": [0, 0],
              "params": {"type": "chain", "path": [{"straight": 3.0}]}},
             {"name": "x", "type": "CONVEYOR_TRANSFER", "position": [1, 0],
              "layout_position": [3.6, 0], "params": {"mechanism": "popup"}}], [("a", "x")])
    inputs = gather.scene_inputs(d)
    assert inputs.floor_pieces["x"]["line_type"] == "chain"
    assert inputs.floor_pieces["a"]["kind"] == "chain"
    scene = Scene3D.from_inputs(inputs)
    (deck,) = rows_of(scene, "x", "transfer/popup_chain")
    assert deck.y + conveyorkit.PARTS["transfer/popup_chain"].height == pytest.approx(0.775)
    assert scene.ride_heights["x"] == pytest.approx(0.775)
    (box,) = scene.kit_boxes["x"]
    assert (box.x, box.z, box.length, box.width) == pytest.approx(
        (3.6, 0.0, conveyorkit.DECK_M, conveyorkit.DECK_M))


def test_a_refused_path_draws_as_a_tile_with_its_note():
    d = doc([{"name": "c", "type": "CONVEYOR", "position": [0, 0], "layout_position": [0, 0],
              "params": {"type": "roller", "path": [{"straight": "x"}]}}])
    inputs = gather.scene_inputs(d)
    assert "c" not in inputs.floor_pieces
    assert any(n.startswith("c:") for n in inputs.notes)
    scene = Scene3D.from_inputs(inputs)
    assert scene.kit == []
    assert [(t.name, t.beside) for t in scene.tiles] == [("c#tile", "")]
    assert any(n.startswith("c:") for n in scene.notes)


def test_a_tile_beside_a_piece_stays_on_the_floor():
    """D1432: a placed plain tile overlapping a piece's chord box stays at y0 = 0 (no lift)."""
    blocks = {**plain("p"), **plain("t")}
    scene = build(blocks=blocks, places={"p": (0.0, 0.0), "t": (1.0, 0.0)},
                  block_types={"p": "CONVEYOR", "t": "PROCESS"},
                  floor_pieces={"p": piece("chain", [{"straight": 3.0}])})
    (tile,) = [t for t in scene.tiles if t.name == "t#tile"]
    assert tile.y0 == 0.0 and (tile.x, tile.z) == (1.0, 0.0)


def test_node_belts_are_unchanged():
    network = {"nodes": [{"name": "n1", "x": 0.0, "y": 0.0}, {"name": "n2", "x": 4.0, "y": 0.0}],
               "segments": []}
    blocks = plain("belt", from_node="n1", to_node="n2")
    scene = build(blocks=blocks, places={"belt": (2.0, 0.0)}, network=network,
                  block_types={"belt": "CONVEYOR"})
    assert scene.belts == [BeltRow("belt#belt", 2.0, 0.0, -0.0, 4.0, BELT_WIDTH_M, BELT_HEIGHT_M)]
    assert scene.kit == [] and scene.kit_boxes == {}
    d = doc([{"name": "belt", "type": "CONVEYOR", "position": [0, 0],
              "params": {"from_node": "n1", "to_node": "n2"}}])
    assert gather.scene_inputs(d).floor_pieces == {}


# -- controller rulings --------------------------------------------------------------------------

def test_a_transfer_covers_the_line_ends_it_is_linked_to():
    """Ruling 1 (fix round 2, checkpoint 1): a transfer stands on the ports it joins, as the
    editor puts it. An end linked to it is assembled DECK_M / 2 short, so the frame ends flush
    at the deck's edge, no part under the deck and no gap; the chord boxes follow the trimmed
    run; an unlinked piece keeps both ends."""
    half = conveyorkit.DECK_M / 2
    floor = {"a": piece("chain", [{"straight": 3.0}]),
             "x": transfer("popup", (3.0, 0.0), "chain"),
             "b": piece("chain", [{"straight": 3.0}], at=(3.0, 0.0)),
             "free": piece("chain", [{"straight": 3.0}], at=(0.0, 5.0))}
    scene = build(blocks=plain(*floor), floor_pieces=floor, links=[("a", "x"), ("x", "b")],
                  block_types={"a": "CONVEYOR", "x": "CONVEYOR_TRANSFER", "b": "CONVEYOR",
                               "free": "CONVEYOR"})
    assert run_ends(rows_of(scene, "a")) == pytest.approx((0.0, 3.0 - half))
    assert run_ends(rows_of(scene, "b")) == pytest.approx((3.0 + half, 6.0))
    assert run_ends(rows_of(scene, "free")) == pytest.approx((0.0, 3.0))
    (box_a,), (box_b,) = scene.kit_boxes["a"], scene.kit_boxes["b"]
    assert (box_a.x - box_a.length / 2, box_a.x + box_a.length / 2) == pytest.approx((0.0, 2.4))
    assert (box_b.x - box_b.length / 2, box_b.x + box_b.length / 2) == pytest.approx((3.6, 6.0))


def test_the_left_rail_is_on_the_plans_left_and_faces_out():
    """Ruling 2. The plan is x east, y SOUTH, heading clockwise; the world is X = x, Z = y,
    yaw = -heading (a rotation, no mirror). Heading 0 (east): the plan's left is north, y < 0,
    so world z < 0. Each rail's outer face (its mesh's +Z) points away from the centre line."""
    for heading, left in ((0.0, (0.0, -1.0)), (90.0, (1.0, 0.0))):
        scene = build(blocks=plain("p"), block_types={"p": "CONVEYOR"},
                      floor_pieces={"p": piece("roller", [{"straight": 2.0}], heading=heading)})
        rails = [r for r in rows_of(scene, "p") if "/rail_" in r.part]
        half = TYPES["roller"].width / 2
        on_left = [r for r in rails if r.x * left[0] + r.z * left[1] == pytest.approx(half)]
        on_right = [r for r in rails if r.x * left[0] + r.z * left[1] == pytest.approx(-half)]
        assert on_left and on_right and len(on_left) + len(on_right) == len(rails)
        for r in rails:
            out = (r.x * left[0] + r.z * left[1]) / half           # +1 left, -1 right
            fx, fz = facing(r)
            assert (fx * left[0] + fz * left[1]) * out == pytest.approx(1.0)


def test_a_left_arc_in_the_plan_turns_left_in_3d():
    """A 90-degree left arc from heading 0 ends heading north at plan (2, -2): world (2, -2), and
    its yaw rises by 90 (counter-clockwise seen from above +Y, a left turn)."""
    scene = build(blocks=plain("p"), block_types={"p": "CONVEYOR"},
                  floor_pieces={"p": piece("roller", [{"arc": {"radius": 2.0, "angle": 90.0,
                                                                "turn": "left"}}])})
    rollers = rows_of(scene, "p", "roller/roller")
    first, last = rollers[0], rollers[-1]
    assert 0.0 < first.yaw < 3.0                                   # a pitch into the turn
    assert last.yaw == pytest.approx(90.0, abs=3.0)
    assert last.z < -1.9 and last.x > 1.9
    dx, dz = scene3d._rotate_y(1.0, 0.0, last.yaw)                 # its +X: the way it runs
    assert (dx, dz) == pytest.approx((0.0, -1.0), abs=0.06)
    # the rails still face out on the arc: away from the centre (0, -2)
    for r in rows_of(scene, "p"):
        if "/rail_" in r.part:
            fx, fz = facing(r)
            rx, rz = r.x, r.z + 2.0
            radial = (fx * rx + fz * rz) / math.hypot(rx, rz)
            assert abs(radial) == pytest.approx(1.0, abs=0.05)
            assert (radial > 0) == (math.hypot(rx, rz) > 2.0)


def test_a_lifts_shoe_faces_its_mast():
    scene = build(blocks=plain("x"), block_types={"x": "CONVEYOR_TRANSFER"},
                  floor_pieces={"x": transfer("lift", (0.0, 0.0), "roller")})
    (deck,) = rows_of(scene, "x", "transfer/lift_deck")
    masts = rows_of(scene, "x", "transfer/lift_mast")
    assert masts and all(m.z < 0 for m in masts)                    # plan left of east: north
    fx, fz = facing(deck)
    assert fx * (masts[0].x - deck.x) + fz * (masts[0].z - deck.z) > 0


def test_a_transfer_with_no_typed_feeder_is_a_belt_line_deck():
    """D1430: no feeder, or an untyped one, gives a kit deck at the belt type's TOC on a belt
    leg, not a generated box."""
    scene = build(blocks=plain("x"), block_types={"x": "CONVEYOR_TRANSFER"},
                  floor_pieces={"x": transfer("popup", (1.0, 2.0), "")})
    (deck,) = rows_of(scene, "x", "transfer/popup_roller")
    assert deck.y + conveyorkit.PARTS["transfer/popup_roller"].height == pytest.approx(
        TYPES["belt"].height)
    assert [r.part for r in rows_of(scene, "x", "belt/leg")] == ["belt/leg"]
    (box,) = scene.kit_boxes["x"]
    assert box not in scene.belts and box.height == pytest.approx(TYPES["belt"].height)
    assert scene.ride_heights["x"] == pytest.approx(TYPES["belt"].height)


def test_a_click_on_a_deck_picks_the_transfer_not_its_feeder():
    """Checkpoint 1, Important 1: the feeder's boxes stop at the deck's edge, so a pick inside
    the deck names the transfer and one in the piece's middle names the piece."""
    floor = {"a": piece("chain", [{"straight": 3.0}]),
             "x": transfer("popup", (3.0, 0.0), "chain")}
    scene = build(blocks=plain(*floor), floor_pieces=floor, links=[("a", "x")],
                  block_types={"a": "CONVEYOR", "x": "CONVEYOR_TRANSFER"})
    for x, z in ((3.0, 0.0), (2.7, 0.0), (3.0, 0.3), (3.0, -0.3)):
        assert ray_pick(scene, (x, 10.0, z), DOWN)[:2] == ("block", "x"), (x, z)
    assert ray_pick(scene, (1.5, 10.0, 0.0), DOWN)[:2] == ("block", "a")


def test_conveyor_line_deck_picks_its_transfer():
    """The same on the bundled conveyor_line model (Main line feeds the transfer at (20, 7))."""
    from pathlib import Path

    import nagasim
    from nagasim.core import schema
    path = Path(nagasim.__file__).parent / "models" / "conveyor_line.json"
    d = ModelDocument(schema.load_layout(path))
    inputs = gather.scene_inputs(d)
    transfers = [n for n, e in inputs.floor_pieces.items() if "transfer" in e]
    assert len(transfers) == 1
    (name,) = transfers
    x, z = inputs.floor_pieces[name]["position"]
    scene = Scene3D.from_inputs(inputs)
    for dx, dz in ((0.0, 0.0), (-0.3, 0.0), (0.0, -0.3), (0.3, 0.0), (0.0, 0.3)):
        assert ray_pick(scene, (x + dx, 10.0, z + dz), DOWN)[1] == name, (dx, dz)
    feeder = next(s for s, t in inputs.links if t == name)
    box = scene.kit_boxes[feeder][len(scene.kit_boxes[feeder]) // 2]
    assert ray_pick(scene, (box.x, 10.0, box.z), DOWN)[1] == feeder


def test_an_unplaced_piece_is_bumped_as_its_whole_run():
    """A piece with no floor place is bumped by its path's footprint, not a tile's, so the spot
    `place_on_floor` writes keeps its run clear of a placed piece; its kit and boxes are laid
    out from that spot, its place being its entry."""
    from nagasim.scene import floorplace
    floor = {"a": piece("roller", [{"straight": 4.0}]),
             "b": piece("roller", [{"straight": 4.0}])}
    scene = build(blocks=plain("a", "b"), places={"a": (0.0, 0.0), "b": None},
                  block_types={"a": "CONVEYOR", "b": "CONVEYOR"}, floor_pieces=floor,
                  canvas_points={"a": (0.0, 0.0), "b": (0.0, 0.0)})
    (box_a,), (box_b,) = scene.kit_boxes["a"], scene.kit_boxes["b"]
    fa, fb = (floorplace.Footprint(b.name, b.x, b.z, b.length, b.width, b.yaw)
              for b in (box_a, box_b))
    assert not floorplace.overlaps(fa, fb)
    bx, bz, _ = scene.places["b"]
    assert box_b.x - box_b.length / 2 == pytest.approx(bx)        # the run starts at its place
    assert box_b.z == pytest.approx(bz)
    assert min(r.x for r in rows_of(scene, "b")) >= bx - 1e-9


def _same_rows(rows, placements, piece_name):
    want = [scene3d._kit_row(piece_name, p) for p in placements]
    assert [r.part for r in rows] == [w.part for w in want]
    for r, w in zip(rows, want):
        assert (r.x, r.y, r.z, r.yaw) == pytest.approx((w.x, w.y, w.z, w.yaw), abs=1e-9)


def test_an_out_end_under_a_deck_is_trimmed_before_assembly():
    """Fix round 2: a 3 m chain piece whose out feeds a transfer standing on that port is
    assembled as a 2.4 m one (DECK_M / 2 off its end), so its fill and head end stop flush at
    the deck's edge; its chord box covers the same 2.4 m."""
    deck = conveyorkit.DECK_M
    floor = {"a": piece("chain", [{"straight": 3.0}]),
             "x": transfer("popup", (3.0, 0.0), "chain")}
    scene = build(blocks=plain("a", "x"), floor_pieces=floor, links=[("a", "x")],
                  block_types={"a": "CONVEYOR", "x": "CONVEYOR_TRANSFER"})
    _same_rows(rows_of(scene, "a"), conveyorkit.assemble_piece(
        "chain", Pose(0.0, 0.0, 0.0), parse_path([{"straight": 3.0 - deck / 2}]), []), "a")
    assert run_ends(rows_of(scene, "a"))[1] == pytest.approx(3.0 - deck / 2)    # no gap
    assert scene.kit_boxes["a"][0].length == pytest.approx(3.0 - deck / 2)


def test_an_in_end_fed_by_a_deck_starts_at_its_edge():
    """Fix round 2: a piece fed by a transfer exit on its in port is assembled from 0.6 m
    along, its start moved there, flush with the deck's edge; a divert in the cut part goes,
    the other shifts with the start."""
    deck = conveyorkit.DECK_M
    diverts = [{"at": 0.3, "angle": 90}, {"at": 2.0, "angle": 90}]
    floor = {"x": transfer("popup", (0.0, 0.0), "roller"),
             "b": piece("roller", [{"straight": 3.0}], diverts=diverts)}
    scene = build(blocks=plain("x", "b"), floor_pieces=floor, links=[("x", "b")],
                  block_types={"b": "CONVEYOR", "x": "CONVEYOR_TRANSFER"})
    _same_rows(rows_of(scene, "b"), conveyorkit.assemble_piece(
        "roller", Pose(deck / 2, 0.0, 0.0), parse_path([{"straight": 3.0 - deck / 2}]),
        [{"at": 2.0 - deck / 2, "angle": 90}]), "b")
    frame = [r for r in rows_of(scene, "b") if "/divert" not in r.part]
    assert run_ends(frame)[0] == pytest.approx(deck / 2)                          # no gap


def test_an_arc_end_loses_angle_and_a_short_end_segment_goes():
    """An arc at a covered end keeps its radius and loses DECK_M / 2 of centre line; an end
    segment shorter than the cut goes and the next is cut by the rest; a piece no longer than
    the cut has no kit rows, only its boxes."""
    half = conveyorkit.DECK_M / 2
    segs = parse_path([{"straight": 1.0}, {"arc": {"radius": 2.0, "angle": 90, "turn": "left"}},
                       {"straight": 0.2}])
    start, cut, *_ = scene3d._trimmed(Pose(0.0, 0.0, 0.0), segs, [], [sum(s.length for s in segs)])
    assert start == Pose(0.0, 0.0, 0.0) and len(cut) == 2
    assert cut[1].radius == 2.0
    assert cut[1].length == pytest.approx(segs[1].length - (half - 0.2))
    assert cut[1].angle == pytest.approx(math.degrees(cut[1].length / 2.0))
    floor = {"a": piece("chain", [{"straight": 1.0}]),
             "x": transfer("popup", (1.0, 0.0), "chain"),
             "y": transfer("popup", (0.0, 0.0), "chain")}
    scene = build(blocks=plain(*floor), floor_pieces=floor, links=[("y", "a"), ("a", "x")],
                  block_types={"a": "CONVEYOR", "x": "CONVEYOR_TRANSFER",
                               "y": "CONVEYOR_TRANSFER"})
    assert rows_of(scene, "a") == [] and scene.kit_boxes["a"]


# -- Task 6: a part rides a floor piece at its TOC, along its path -----------------------------

def _riding(kind, s=1.0):
    """One part `s` metres along an arc `kind` piece, through the real document -> scene ->
    `belt_points` -> `build_frame` chain; returns (its TokenRow, the piece's start, segments)."""
    from nagasim.core import floor as D
    from nagasim.scene.beltpose import belt_points

    path = [{"arc": {"radius": 2.0, "angle": 90.0, "turn": "right"}}]
    document = ModelDocument({"blocks": [], "links": []})
    D.add_belt_piece(document, path, kind=kind, pose=(1.0, 2.0, 0.0), name="a")
    scene = Scene3D.from_inputs(gather.scene_inputs(document))
    points = belt_points(document, None, {"a": [(7, s, "ride")]})
    frame = scene3d.build_frame({"entities": {7: ("a", "part")}}, scene=scene, belt_points=points)
    (row,) = frame.tokens
    return row, Pose(1.0, 2.0, 0.0), parse_path(path)


@pytest.mark.parametrize("kind, toc", [("pallet", 0.095), ("roller", 0.762)])
def test_a_part_on_a_floor_piece_rides_at_its_toc_on_the_path(kind, toc):
    from nagasim.core.conveyor_path import pose_at

    row, start, segments = _riding(kind)
    pose = pose_at(start, segments, 1.0)
    x, _, z = scene3d.to_world(pose.x, pose.y)
    assert (row.x, row.z) == pytest.approx((x, z), abs=1e-3)
    assert row.y == pytest.approx(toc) and row.kind == "belt"


# -- plan H, Task 5: a piece's look height and width (D1472, D1478) ------------------------------

def test_a_piece_height_moves_its_ride_height_and_deck():
    d = doc([{"name": "a", "type": "CONVEYOR", "position": [0, 0], "layout_position": [0, 0],
              "params": {"type": "roller", "path": [{"straight": 3.0}],
                         "look": {"height": 0.9, "width": 0.7}}},
             {"name": "x", "type": "CONVEYOR_TRANSFER", "position": [1, 0],
              "layout_position": [3.6, 0], "params": {"mechanism": "popup"}}], [("a", "x")])
    inputs = gather.scene_inputs(d)
    assert inputs.floor_pieces["x"]["top"] == 0.9
    scene = Scene3D.from_inputs(inputs)
    assert scene.ride_heights["a"] == 0.9
    assert scene.ride_heights["x"] == pytest.approx(0.9)
    (deck,) = rows_of(scene, "x", "transfer/popup_roller")
    assert deck.y + conveyorkit.PARTS["transfer/popup_roller"].height == pytest.approx(0.9)
    assert all(b.height == 0.9 and b.width == 0.7 for b in scene.kit_boxes["a"])
    rollers = rows_of(scene, "a", "roller/roller")
    assert rollers and all(r.y == pytest.approx(0.9 - 0.05) for r in rollers)
    assert rollers[0].scale == pytest.approx((1.0, 1.0, 0.7 / 0.533))


def test_a_transfer_with_no_feeder_has_no_top():
    d = doc([{"name": "x", "type": "CONVEYOR_TRANSFER", "position": [1, 0],
              "layout_position": [3.6, 0], "params": {"mechanism": "popup"}}])
    assert gather.scene_inputs(d).floor_pieces["x"]["top"] is None


def test_trimming_shifts_and_clamps_the_openings():
    segs = parse_path([{"straight": 3.0}])
    look = {"width": 0.533, "openings": [{"side": "left", "start": 0.2, "end": 1.0},
                                         {"side": "right", "start": 0.1, "end": 0.5},
                                         {"side": "both", "start": 2.0, "end": 2.9}]}
    *_, moved = scene3d._trimmed(Pose(0.0, 0.0, 0.0), segs, [], [0.0, 3.0], look)
    half = conveyorkit.DECK_M / 2
    assert moved["width"] == 0.533
    assert moved["openings"] == [
        {"side": "left", "start": 0.0, "end": pytest.approx(1.0 - half)},
        {"side": "both", "start": pytest.approx(2.0 - half), "end": pytest.approx(3.0 - 2 * half)}]
    assert look["openings"][0]["start"] == 0.2                     # the entry is not changed
