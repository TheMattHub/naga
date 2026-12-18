"""Floor geometry helper for drawing conveyor pieces (plan B, Task 2): spec tests.

Every expected value is derived by hand in the D1354 frame: x east, y SOUTH, metres, heading
= `layout_rotation` in degrees clockwise on screen (0 east, 90 south). A "right" arc turns
clockwise on screen; "left" is the left of a part travelling along the belt as seen on screen
(travelling east, left is north = -y; travelling south, left is east = +x).

The module is imported inside each test so collection works before it exists.
"""
from __future__ import annotations

import math

from conftest import create, layout

from nagasim.core import conveyor_path
from nagasim.core.conveyor_path import Pose, Port, Segment
from nagasim.core.document import ModelDocument


def _draw():
    import nagasim.scene.conveyor_draw as draw
    return draw


def _close(a, b, tol=1e-6):
    return math.isclose(a, b, abs_tol=tol)


def _same_heading(a, b, tol=1e-6):
    return abs((a - b + 180.0) % 360.0 - 180.0) <= tol


def _belt(name="B", path=None, pose=(0.0, 0.0, 0.0), **params):
    block = {"name": name, "description": name, "type": "CONVEYOR", "position": [0, 0],
             "layout_position": [pose[0], pose[1]], "layout_rotation": pose[2],
             "params": {"speed": 1.0, **params}}
    if path is not None:
        block["params"]["path"] = path
    return block


def _doc(blocks, **simulation):
    return ModelDocument(layout(blocks, [], simulation={
        "time_limit": None, "warmup": 0, "replications": 1, **simulation}))


# --- arc end pose, through the helper -------------------------------------------------------

def test_arc_end_pose():
    """Start (0, 0, 0), radius 1. A right turn's centre is (0, 1); the pointer (1, 1) is due east
    of it, 90 deg round from the start, so the sweep is 90 right and the arc ends at (1, 1)
    heading 90 (south). The mirror pointer (1, -1) gives 90 left, ending at (1, -1, -90)."""
    draw = _draw()
    start = Pose(0.0, 0.0, 0.0)
    right = draw.arc_sweep(start, (1.0, 1.0), 1.0)
    assert right == {"arc": {"radius": 1.0, "angle": 90, "turn": "right"}}
    end = conveyor_path.end_pose(start, conveyor_path.parse_path([right]))
    assert _close(end.x, 1.0) and _close(end.y, 1.0) and _same_heading(end.heading, 90.0)

    left = draw.arc_sweep(start, (1.0, -1.0), 1.0)
    assert left == {"arc": {"radius": 1.0, "angle": 90, "turn": "left"}}
    end = conveyor_path.end_pose(start, conveyor_path.parse_path([left]))
    assert _close(end.x, 1.0) and _close(end.y, -1.0) and _same_heading(end.heading, -90.0)


# --- nearest point on a path ----------------------------------------------------------------

def test_nearest_on_a_straight():
    """Belt from (5, 5) heading east, straight 3. (6.5, 4.2): 1.5 along, 0.8 north = left.
    (6.5, 5.3): 1.5 along, 0.3 south = right."""
    draw = _draw()
    start, segments = Pose(5.0, 5.0, 0.0), conveyor_path.parse_path([{"straight": 3}])
    s, side, offset = draw.nearest_on_path(start, segments, (6.5, 4.2))
    assert _close(s, 1.5) and side == "left" and _close(offset, 0.8)
    s, side, offset = draw.nearest_on_path(start, segments, (6.5, 5.3))
    assert _close(s, 1.5) and side == "right" and _close(offset, 0.3)


def test_nearest_on_a_straight_heading_south():
    """Belt from (0, 0) heading 90 (south), straight 4. (-0.5, 1.0): 1.0 along, 0.5 west; facing
    south on screen, west is on the right."""
    draw = _draw()
    start, segments = Pose(0.0, 0.0, 90.0), conveyor_path.parse_path([{"straight": 4}])
    s, side, offset = draw.nearest_on_path(start, segments, (-0.5, 1.0))
    assert _close(s, 1.0) and side == "right" and _close(offset, 0.5)


def test_nearest_on_an_arc():
    """Start (0, 0, 0), arc radius 2, 90 deg right, centre (0, 2), ends at (2, 2) heading south.
    (2.5, 2) is 0.5 east of the end: s = 2 * pi/2 = pi; facing south, east is left."""
    draw = _draw()
    start = Pose(0.0, 0.0, 0.0)
    segments = conveyor_path.parse_path([{"arc": {"radius": 2, "angle": 90, "turn": "right"}}])
    s, side, offset = draw.nearest_on_path(start, segments, (2.5, 2.0))
    assert _close(s, math.pi) and side == "left" and _close(offset, 0.5)


def test_nearest_mid_arc_both_sides():
    """Same arc. 45 deg round from the start the unit direction from the centre (0, 2) is
    (sin 45, -cos 45). At radius 2.5 (outside a right turn = left): s = 2 * pi/4, offset 0.5.
    At radius 1.5 (inside = right): same s, offset 0.5. Exact, not sampled."""
    draw = _draw()
    start = Pose(0.0, 0.0, 0.0)
    segments = conveyor_path.parse_path([{"arc": {"radius": 2, "angle": 90, "turn": "right"}}])
    c = math.sqrt(0.5)
    outside = (2.5 * c, 2.0 - 2.5 * c)
    inside = (1.5 * c, 2.0 - 1.5 * c)
    s, side, offset = draw.nearest_on_path(start, segments, outside)
    assert _close(s, math.pi / 2) and side == "left" and _close(offset, 0.5)
    s, side, offset = draw.nearest_on_path(start, segments, inside)
    assert _close(s, math.pi / 2) and side == "right" and _close(offset, 0.5)


def test_nearest_accumulates_over_pieces():
    """Straight 2 then a 90 deg right arc radius 1 from (0, 0, 0): the arc starts at (2, 0), centre
    (2, 1). 45 deg round at radius 1.5 is (2 + 1.5 c, 1 - 1.5 c): s = 2 + pi/4, left, 0.5."""
    draw = _draw()
    start = Pose(0.0, 0.0, 0.0)
    segments = conveyor_path.parse_path(
        [{"straight": 2}, {"arc": {"radius": 1, "angle": 90, "turn": "right"}}])
    c = math.sqrt(0.5)
    s, side, offset = draw.nearest_on_path(start, segments, (2.0 + 1.5 * c, 1.0 - 1.5 * c))
    assert _close(s, 2.0 + math.pi / 4) and side == "left" and _close(offset, 0.5)


# --- straight length --------------------------------------------------------------------------

def test_straight_length():
    """Start (2, 3) east: (5.2, 3.4) projects to 5.2 - 2 = 3.2. A pointer behind, (1, 3), and one
    0.02 ahead, (2.02, 3.5), both floor at MIN_PIECE_M = 0.05."""
    draw = _draw()
    start = Pose(2.0, 3.0, 0.0)
    assert _close(draw.straight_length(start, (5.2, 3.4)), 3.2)
    assert _close(draw.straight_length(start, (1.0, 3.0)), 0.05)
    assert _close(draw.straight_length(start, (2.02, 3.5)), 0.05)
    assert _close(draw.MIN_PIECE_M, 0.05)


def test_straight_length_heading_south():
    """Start (0, 0) heading 90 = south (+y): (0.3, 2) projects to 2.0."""
    draw = _draw()
    assert _close(draw.straight_length(Pose(0.0, 0.0, 90.0), (0.3, 2.0)), 2.0)


# --- arc sweep --------------------------------------------------------------------------------

def test_arc_sweep_steps():
    """Radius 1 from (0, 0, 0). (0.9, 0.6) is south of the start line, so right; from the centre
    (0, 1) it is (0.9, -0.4), atan2(0.9, 0.4) = 66.04 deg round from (0, -1): nearest 15 deg step
    60. The mirror (0.9, -0.6) round the left centre (0, -1) is the same 66 deg, left."""
    draw = _draw()
    start = Pose(0.0, 0.0, 0.0)
    assert draw.arc_sweep(start, (0.9, 0.6), 1.0) == {
        "arc": {"radius": 1, "angle": 60, "turn": "right"}}
    assert draw.arc_sweep(start, (0.9, -0.6), 1.0) == {
        "arc": {"radius": 1, "angle": 60, "turn": "left"}}


def test_arc_sweep_floor_and_far_round():
    """A pointer barely ahead, (0.05, 0.001), is about 2.9 deg round: the floor is one step, 15.
    (0, 2) is straight across the right centre (0, 1): 180. (-1, 1) is 270 round the right turn
    (east, south, west of the centre in turn), not the 90 an unsigned angle would give."""
    draw = _draw()
    start = Pose(0.0, 0.0, 0.0)
    assert draw.arc_sweep(start, (0.05, 0.001), 1.0)["arc"]["angle"] == 15
    assert draw.arc_sweep(start, (0.0, 2.0), 1.0) == {
        "arc": {"radius": 1, "angle": 180, "turn": "right"}}
    assert draw.arc_sweep(start, (-1.0, 1.0), 1.0) == {
        "arc": {"radius": 1, "angle": 270, "turn": "right"}}


# --- port capture -----------------------------------------------------------------------------

def test_capture():
    """Out port at (3, 0); probe (3.04, 0.02) is sqrt(0.0016 + 0.0004) = 0.0447 away: inside 0.1,
    outside 0.03. A second out port at (3.1, 0) is 0.0632 away, so the first is the nearest.
    Asking for role "in" finds none."""
    draw = _draw()
    near = Port("A", "out", Pose(3.0, 0.0, 0.0), "out")
    far = Port("C", "out", Pose(3.1, 0.0, 0.0), "out")
    probe = (3.04, 0.02)
    assert draw.capture([far, near], probe, "out", 0.1) == near
    assert draw.capture([near], probe, "out", 0.03) is None
    assert draw.capture([near], probe, "in", 0.1) is None


# --- units --------------------------------------------------------------------------------------

def test_units_round_trip():
    """Model in centimeters, belt length_unit millimeters (the belt's own unit wins): path
    [{"straight": 3048}] is 3.048 m on the floor, starting at its layout pose (4, 2, 90); the
    factor is 0.001 m per mm, and 1.5 m back is 1.5 / 0.001 = 1500.0 mm."""
    draw = _draw()
    doc = _doc([_belt(path=[{"straight": 3048}], pose=(4.0, 2.0, 90.0),
                      length_unit="millimeters")], length_unit="centimeters")
    start, segments, diverts = draw.floor_geometry(doc, "B")
    assert _close(start.x, 4.0) and _close(start.y, 2.0) and _same_heading(start.heading, 90.0)
    assert len(segments) == 1 and segments[0].kind == "straight"
    assert _close(segments[0].length, 3.048)
    assert diverts == []
    factor = draw.belt_factor(doc, "B")
    assert _close(factor, 0.001, 1e-12)
    straight = Segment("straight", 1.5, 0.0, 0.0, "")
    assert draw.to_belt_path([straight], factor) == [{"straight": 1500.0}]


def test_belt_factor_falls_back_to_the_model_unit():
    """A belt with no own length_unit in a centimeter model: 0.01 m per unit."""
    draw = _draw()
    doc = _doc([_belt(path=[{"straight": 300}])], length_unit="centimeters")
    assert _close(draw.belt_factor(doc, "B"), 0.01, 1e-12)


def test_to_belt_path_rounds_to_a_hundredth_of_the_unit():
    """At 0.001 m/unit 1.23456 m is 1234.56 mm; at 1 m/unit it is 1.23. An arc's radius 0.7654321 m
    is 765.43 mm; its angle and turn pass through unchanged."""
    draw = _draw()
    straight = Segment("straight", 1.23456, 0.0, 0.0, "")
    arc = Segment("arc", 0.7654321 * math.radians(90), 0.7654321, 90.0, "right")
    assert draw.to_belt_path([straight, arc], 0.001) == [
        {"straight": 1234.56}, {"arc": {"radius": 765.43, "angle": 90, "turn": "right"}}]
    assert draw.to_belt_path([straight], 1.0) == [{"straight": 1.23}]


# --- floor_geometry refusals --------------------------------------------------------------------

def test_floor_geometry_none_for_a_refused_path_or_another_block():
    """A path the engine refuses (a negative straight) and a non-conveyor block give None."""
    draw = _draw()
    doc = _doc([_belt(path=[{"straight": -1}]), create()])
    assert draw.floor_geometry(doc, "B") is None
    assert draw.floor_geometry(doc, "create_1") is None


# --- added with the implementation (cases the spec tests leave out) -----------------------------

def test_module_imports_no_qt():
    """The helper is the Qt-free half: importing it loads no PySide6."""
    import subprocess
    import sys
    code = "import sys, nagasim.scene.conveyor_draw; sys.exit(any(m.startswith('PySide6') for m in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code], timeout=60).returncode == 0


def test_floor_geometry_none_without_a_path():
    draw = _draw()
    doc = _doc([_belt(path=None, length=3)])
    assert draw.floor_geometry(doc, "B") is None
    assert draw.floor_geometry(doc, "missing") is None


def test_nearest_clamps_beyond_the_ends():
    """Straight 3 from (0, 0) east: a point 2 past the end is at s = 3, offset 2; one 1 behind the
    start is at s = 0, offset 1."""
    draw = _draw()
    start, segments = Pose(0.0, 0.0, 0.0), conveyor_path.parse_path([{"straight": 3}])
    s, _side, offset = draw.nearest_on_path(start, segments, (5.0, 0.0))
    assert _close(s, 3.0) and _close(offset, 2.0)
    s, _side, offset = draw.nearest_on_path(start, segments, (-1.0, 0.0))
    assert _close(s, 0.0) and _close(offset, 1.0)


def test_nearest_picks_the_closer_of_two_pieces():
    """Straight 2 east then a straight after a 90 right arc radius 1 (ends (3, 1) heading south):
    a point at (3.2, 2.5) is on the second straight, 1.5 along it: s = 2 + pi/2 + 1.5."""
    draw = _draw()
    start = Pose(0.0, 0.0, 0.0)
    segments = conveyor_path.parse_path(
        [{"straight": 2}, {"arc": {"radius": 1, "angle": 90, "turn": "right"}}, {"straight": 3}])
    s, side, offset = draw.nearest_on_path(start, segments, (3.2, 2.5))
    assert _close(s, 2.0 + math.pi / 2 + 1.5) and side == "left" and _close(offset, 0.2)


def test_arc_sweep_caps_at_a_full_circle():
    """A pointer just short of a full turn round the right centre rounds to 360, never above."""
    draw = _draw()
    angle = draw.arc_sweep(Pose(0.0, 0.0, 0.0), (-0.02, 0.0), 1.0)["arc"]["angle"]
    assert angle == 360


def test_capture_picks_the_nearest_of_the_role():
    draw = _draw()
    a = Port("A", "out", Pose(3.0, 0.0, 0.0), "out")
    b = Port("B", "out", Pose(3.05, 0.0, 90.0), "out")
    i = Port("C", "in", Pose(3.04, 0.0, 0.0), "in")
    assert draw.capture([a, b, i], (3.04, 0.0), "out", 0.1) == b
    assert draw.capture([a, b, i], (3.04, 0.0), "in", 0.1) == i


def test_piece_joins_are_the_port_joins_to_pieces_left_behind():
    """Task 5 (O10), Qt-free: A -> B -> C joined, C -> D an area link (delay), CREATE -> A plain.
    Moving B drops A-B and B-C; moving A and B drops only B-C; neither drops C -> D or the
    CREATE link. `relink` after moving B back onto its old pose joins both again."""
    from nagasim.core import floor as D
    conveyor_draw = _draw()
    doc = ModelDocument()
    D.add_belt_piece(doc, [{"straight": 2.0}], pose=(0.0, 0.0, 0.0), name="A")
    out = lambda n: next(p for p in D.piece_ports(doc, n) if p.name == "out")  # noqa: E731
    D.add_belt_piece(doc, [{"straight": 2.0}], source=out("A"), name="B")
    D.add_belt_piece(doc, [{"straight": 2.0}], source=out("B"), name="C")
    D.add_belt_piece(doc, [{"straight": 2.0}], pose=(9.0, 9.0, 0.0), name="D")
    doc.add_link("C", "D")
    doc.set_link_delay("C", "D", {"distribution": "Constant", "dist_params": {"value": 1.0}})
    made = doc.add_block("CREATE", (0.0, 0.0))
    doc.add_link(made, "A")
    assert sorted(conveyor_draw.piece_joins(doc, {"B"})) == [("A", "B", 0), ("B", "C", 0)]
    assert conveyor_draw.piece_joins(doc, {"A", "B"}) == [("B", "C", 0)]
    conveyor_draw.unlink(doc, conveyor_draw.piece_joins(doc, {"B"}))
    assert {(k.source, k.target) for k in doc.link_records()} == {("C", "D"), (made, "A")}
    assert conveyor_draw.drop_delta(doc, {"B"}, 0.5) == (0.0, 0.0)
    assert conveyor_draw.relink(doc, {"B"}) == 2
    assert {(k.source, k.target) for k in doc.link_records()} == {
        ("C", "D"), (made, "A"), ("A", "B"), ("B", "C")}
