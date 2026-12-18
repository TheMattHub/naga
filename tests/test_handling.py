"""Carrier and tool descriptions (nagasim/core/handling.py, D1736-D1738, D1750-D1754): ring and
layers layouts, outlines sized from the layout, per-slot properties, the tool's centre, cups,
plate and reach margin. Goldens are hand-computed from the formulas in the docstrings."""
from __future__ import annotations

import math

import jsonschema
import pytest

from nagasim.core import handling


def places(spec, **kw):
    return [tuple(round(v, 9) for v in p) for p in handling.layout_places(spec, **kw)]


# -- the branch's existing layouts and forms stay as they were ------------------------------------

def test_existing_layouts_and_forms_unchanged():
    assert places({"row": {"count": 3, "pitch": 0.1}}) == [
        (-0.1, 0.0, 0.0), (0.0, 0.0, 0.0), (0.1, 0.0, 0.0)]
    assert places({"grid": {"rows": 2, "cols": 3, "pitch": [0.1, 0.1]}}) == [
        (-0.1, -0.05, 0.0), (0.0, -0.05, 0.0), (0.1, -0.05, 0.0),
        (-0.1, 0.05, 0.0), (0.0, 0.05, 0.0), (0.1, 0.05, 0.0)]
    row = {"carrier": {"shape": "tray", "slots": {"row": {"count": 2, "pitch": 0.1}}}}
    look = handling.carrier_look(row)
    assert set(look) == {"shape", "slots"}
    assert handling.carrier_form(look) == (
        'carrier:{"shape":"tray","slots":[[-0.05,0.0,0.0],[0.05,0.0,0.0]]}')
    assert handling.tool_cups({"cups": {"row": {"count": 2, "pitch": 0.1}}, "angle": 90}) == (
        (-0.05, 0.0, 0.0), (0.05, 0.0, 0.0))


# -- ring -------------------------------------------------------------------------------------------

def test_ring_of_three_by_gap_with_and_without_centre():
    # Pocket diameter 0.04 plus a gap of 0.02: neighbours 0.06 apart. Three on a circle:
    # radius = 0.06 / (2 sin 60 deg) = 0.034641; with a centre place the ring must keep 0.06
    # from it too, so radius = max(0.034641, 0.06) = 0.06.
    ring = {"ring": {"count": 3, "gap": 0.02}}
    r = 0.06 / (2 * math.sin(math.pi / 3))
    assert r == pytest.approx(0.0346410162)
    got = handling.layout_places(ring, size=0.04)
    assert len(got) == 3
    assert [math.hypot(x, y) for x, y, _a in got] == pytest.approx([r] * 3)
    assert got[0][:2] == pytest.approx((r, 0.0))           # first on +x, counter-clockwise
    assert got[1][:2] == pytest.approx((r * math.cos(2 * math.pi / 3), r * math.sin(2 * math.pi / 3)))
    centred = handling.layout_places({"ring": {"count": 3, "gap": 0.02, "centre": True}}, size=0.04)
    assert len(centred) == 4 and centred[0] == (0.0, 0.0, 0.0)   # the centre comes first
    assert [math.hypot(x, y) for x, y, _a in centred[1:]] == pytest.approx([0.06] * 3)


def test_ring_by_radius_or_pitch_and_its_edge_cases():
    # Flat lists: pytest 9.2's approx refuses nested tuples.
    assert [v for p in places({"ring": {"count": 4, "radius": 0.1}}) for v in p] == pytest.approx(
        [0.1, 0, 0, 0, 0.1, 0, -0.1, 0, 0, 0, -0.1, 0])
    two = handling.layout_places({"ring": {"count": 2, "pitch": 0.08}})
    assert [p[0] for p in two] == pytest.approx([0.04, -0.04])
    # One place: at the centre, or a pitch away from a centre place.
    assert handling.layout_places({"ring": {"count": 1, "pitch": 0.05}}) == ((0.0, 0.0, 0.0),)
    assert places({"ring": {"count": 1, "pitch": 0.05, "centre": True}}) == [
        (0.0, 0.0, 0.0), (0.05, 0.0, 0.0)]
    for bad in ({"ring": {}}, {"ring": {"count": 3}}, {"ring": {"count": 3, "radius": 0.1, "pitch": 0.1}},
                {"ring": {"count": 3, "spin": 1}}):
        with pytest.raises(ValueError):
            handling.layout_places(bad)
    with pytest.raises(ValueError, match="size"):
        handling.layout_places({"ring": {"count": 3, "gap": 0.01}})      # a gap needs a size


# -- layers and per-slot properties -----------------------------------------------------------------

LAYERED = {"shape": "tray",
           "slots": {"layers": [{"row": {"count": 2, "pitch": 0.1}},
                                {"offsets": [[0.0, 0.0]]},
                                {"row": {"count": 2, "pitch": 0.1}}]},
           "capacity": 2, "type": "A",
           "per_slot": [{"index": 2, "capacity": 1, "type": None, "angle": 90},
                        {"index": 4, "priority": 7}]}


def test_layers_fill_bottom_to_top_and_per_slot_overrides():
    slots = handling.read_carrier(LAYERED).slots
    assert [v for s in slots for v in (s.x, s.y)] == pytest.approx(
        [-0.05, 0, 0.05, 0, 0, 0, -0.05, 0, 0.05, 0])
    assert [s.priority for s in slots] == [0, 0, 1, 2, 7]
    assert [s.capacity for s in slots] == [2, 2, 1, 2, 2]
    assert [s.type for s in slots] == ["A", "A", None, "A", "A"]
    assert [s.angle for s in slots] == [0, 0, 90, 0, 0]
    # The look the view draws: every place, each with its own angle; the form keeps the format.
    look = handling.carrier_look({"carrier": LAYERED})
    assert look["slots"][2] == (0.0, 0.0, 90.0) and set(look) == {"shape", "slots"}


def test_plain_carrier_slots_default_to_one_each_any_type_level_zero():
    slots = handling.read_carrier({"slots": {"grid": {"rows": 1, "cols": 2, "pitch": [0.1, 0]}}}).slots
    assert [(s.capacity, s.type, s.priority) for s in slots] == [(1, None, 0)] * 2


@pytest.mark.parametrize("bad", [
    {"per_slot": [{"index": 5}]},                               # no such slot
    {"per_slot": [{"index": 0}, {"index": 0}]},                 # twice
    {"per_slot": [{"index": 0, "capacity": 0}]},
    {"per_slot": [{"index": 0, "colour": "red"}]},
    {"capacity": 1.5},
    {"slots": {"layers": [{"layers": [{"row": {"count": 1}}]}]}},   # no layers in layers
    {"outline": "oval"},
    {"wall": -0.001},
])
def test_unreadable_carriers_are_refused(bad):
    spec = {"slots": {"row": {"count": 2, "pitch": 0.1}}, **bad}
    with pytest.raises(ValueError):
        handling.read_carrier(spec)


# -- outlines ---------------------------------------------------------------------------------------

def test_two_by_three_grid_fits_its_tray():
    # 2 rows across, 3 columns along at 0.08: cells 3 x 0.08 along and 2 x 0.08 across, plus
    # a 2 mm wall and 4 mm of clearance inside it on each side (three walls' worth in all):
    # 0.24 + 2 x 0.006 = 0.252 along, 0.16 + 0.012 = 0.172 across.
    spec = {"shape": "tray", "outline": "rect", "wall": 0.002, "margin": 0.004,
            "slots": {"grid": {"rows": 2, "cols": 3, "pitch": [0.08, 0.08]}}}
    kind, size = handling.read_carrier(spec).outline
    assert kind == "rect" and size == pytest.approx((0.252, 0.172))
    # Pockets smaller than the pitch do not shrink it; a larger pocket grows it.
    assert handling.read_carrier({**spec, "pocket": {"rect": [0.05, 0.05]}}).outline[1] == \
        pytest.approx((0.252, 0.172))
    assert handling.read_carrier({**spec, "pocket": {"rect": [0.1, 0.05]}}).outline[1] == \
        pytest.approx((0.16 + 0.1 + 0.012, 0.172))


def test_round_outline_fits_a_ring():
    # Ring of 3 by gap (radius 0.034641 as above): each place's cell is a circle of the 0.06
    # pitch, so the outline reaches 0.034641 + 0.03, plus a 3 mm wall.
    spec = {"outline": "round", "wall": 0.003, "pocket": {"round": 0.02},
            "slots": {"ring": {"count": 3, "gap": 0.02}}}
    kind, radius = handling.read_carrier(spec).outline
    assert kind == "round" and radius == pytest.approx(0.0346410162 + 0.03 + 0.003)
    # A rect pocket turned 45 degrees at (0.1, 0): its far corner is 0.1 + 0.02 x sqrt(2) out.
    turned = {"outline": "round", "pocket": {"rect": [0.04, 0.04]},
              "slots": {"offsets": [[0.1, 0.0, 45]]}}
    assert handling.read_carrier(turned).outline[1] == pytest.approx(0.1 + 0.02 * math.sqrt(2))
    # Given outlines stay as given; none given: the row's size rules (None).
    assert handling.read_carrier({"outline": {"round": 0.2}}).outline == ("round", 0.2)
    assert handling.read_carrier({"outline": {"rect": [0.3, 0.2]}}).outline == ("rect", (0.3, 0.2))
    assert handling.read_carrier({"slots": {"row": {"count": 1}}}).outline is None


# -- tool -------------------------------------------------------------------------------------------

def test_reach_margin_of_an_asymmetric_tool():
    # Cups at (0, 0), (0.06, 0), (0, -0.03) with the tool centre at (0.02, 0.01): distances
    # sqrt(0.02^2 + 0.01^2) = 0.02236, sqrt(0.04^2 + 0.01^2) = 0.04123 and
    # sqrt(0.02^2 + 0.04^2) = 0.04472, the largest.
    tool = {"cups": {"offsets": [[0, 0], [0.06, 0, 90], [0, -0.03]]}, "tcp": [0.02, 0.01], "angle": 30}
    assert handling.reach_margin(tool) == pytest.approx(math.hypot(0.02, 0.04))
    assert handling.reach_margin({"cups": {"row": {"count": 3, "pitch": 0.07}}}) == pytest.approx(0.07)
    assert handling.reach_margin({}) == 0.0
    read = handling.read_tool(tool)
    assert read.tcp == (0.02, 0.01) and read.angle == 30.0
    assert [c[2] for c in read.cups] == [0.0, 90.0, 0.0]        # each cup's own turn


def test_cup_geometry_and_plate():
    tool = {"cups": {"row": {"count": 2, "pitch": 0.1}}, "cup": {"radius": 0.01, "height": 0.04}}
    read = handling.read_tool(tool)
    assert read.cup == handling.Cup(radius=0.01, height=0.04, held_height=0.02)   # half by default
    # Plate from the cups: their span plus one cup diameter, centred on the flange.
    assert read.plate == ("rect", pytest.approx((0.12, 0.02)))
    held = handling.read_tool({**tool, "cup": {"radius": 0.01, "height": 0.04, "held_height": 0.03},
                               "plate": {"round": 0.08}})
    assert held.cup.held_height == 0.03 and held.plate == ("round", 0.08)
    # A ring of cups by gap: the gap is between cup edges.
    ring = handling.read_tool({"cups": {"ring": {"count": 4, "gap": 0.01}}, "cup": {"radius": 0.01}})
    assert math.hypot(*ring.cups[0][:2]) == pytest.approx(0.03 / (2 * math.sin(math.pi / 4)))
    assert handling.read_tool({}).cups == () and handling.read_tool({}).plate is None
    for bad in ({"tcp": [0]}, {"cup": {"radius": -1}}, {"cup": {"height": 0.02, "held_height": 0.03}},
                {"plate": {"hex": 1}}, {"grip": 1}):
        with pytest.raises(ValueError):
            handling.read_tool({"cups": {"row": {"count": 1}}, **bad})


def test_a_tool_reads_every_new_key():
    tool = {"cups": {"ring": {"count": 3, "pitch": 0.05, "centre": True}}, "tcp": [0, 0],
            "cup": {"radius": 0.01, "height": 0.03, "held_height": 0.02},
            "plate": {"round": 0.06}, "angle": 15}
    assert len(handling.tool_cups(tool)) == 4


def test_layouts_and_tool_angle():
    row = handling.layout_places({"row": {"count": 3, "pitch": 0.1}})
    assert [v for p in row for v in p] == pytest.approx([-0.1, 0, 0, 0, 0, 0, 0.1, 0, 0])
    assert handling.layout_places({"offsets": [[0.1, 0.0], [0.0, 0.2, 45]]}) == (
        (0.1, 0.0, 0.0), (0.0, 0.2, 45.0))
    turned = handling.turned(handling.tool_cups({"cups": {"row": {"count": 2, "pitch": 0.1}}}),
                             90.0)
    assert [p[:2] for p in turned] == [pytest.approx((0.0, -0.05)), pytest.approx((0.0, 0.05))]
    for bad in ({"row": {"count": 0}}, {"grid": {"rows": 2}}, {"ring": {}}, {"offsets": [[1]]}):
        with pytest.raises(ValueError):
            handling.layout_places(bad)


def test_a_tray_draws_as_a_carrier_with_pockets():
    # D1736: the explicit `carrier` field picks the look, not the type's name.
    from nagasim.core.document import ModelDocument
    from nagasim.core.entity_forms import forms_of
    from nagasim.scene import item3d

    tray = {"length": 0.34, "width": 0.24, "height": 0.025}
    pockets = {"grid": {"rows": 2, "cols": 3, "pitch": [0.1, 0.1]}}
    forms = forms_of(ModelDocument({"entities": [
        {"name": name, "size": dict(tray), "carrier": {"shape": "tray", "slots": pockets}}
        for name in ("TRAY", "TRAY_FULL")]}))
    look = handling.look_of_form(forms["TRAY_FULL"].form)
    assert look["shape"] == "tray" and len(look["slots"]) == 6
    assert forms["TRAY"].size == pytest.approx((0.34, 0.24, 0.025))
    assert handling.family(forms["TRAY"].form) == "pallet"
    mesh = item3d.item_mesh(forms["TRAY"].form, forms["TRAY"].size, (0.2, 0.4, 0.7))
    pallet = item3d.item_mesh("pallet", forms["TRAY"].size, (0.2, 0.4, 0.7))
    assert len(mesh.indices) and len(mesh.indices) != len(pallet.indices)
    # The same name without the field keeps the usual rules.
    assert forms_of(ModelDocument({"entities": [{"name": "TRAY"}]}))["TRAY"].form == "carton"


# -- schema round trip ------------------------------------------------------------------------------

CARRIERS = [
    {"shape": "tray", "slots": {"grid": {"rows": 2, "cols": 3, "pitch": [0.1, 0.1]}}},
    LAYERED,
    {"shape": "tote", "outline": "round", "wall": 0.003, "margin": 0.0, "pocket": {"round": 0.02},
     "slots": {"ring": {"count": 5, "gap": 0.01, "centre": True}}},
    {"outline": {"rect": [0.3, 0.2]}, "pocket": {"rect": [0.05, 0.04]},
     "slots": {"offsets": [[0, 0, 30]]}, "per_slot": [{"index": 0, "pocket": {"round": 0.01}}]},
]
TOOLS = [
    {"cups": {"row": {"count": 3, "pitch": 0.1}}, "angle": 0},
    {"cups": {"offsets": [[-0.04, 0, 0], [0.04, 0, 90]]}, "tcp": [0, 0],
     "cup": {"radius": 0.01, "height": 0.06, "held_height": 0.03}, "plate": {"rect": [0.1, 0.03]}},
]


@pytest.mark.parametrize("spec", CARRIERS)
def test_carrier_schema_and_reader_agree(spec):
    jsonschema.validate(spec, handling.CARRIER_SCHEMA)
    handling.read_carrier(spec)
    handling.carrier_look({"carrier": spec})


@pytest.mark.parametrize("spec", TOOLS)
def test_tool_schema_and_reader_agree(spec):
    jsonschema.validate(spec, handling.TOOL_SCHEMA)
    handling.read_tool(spec)


def test_schema_and_reader_both_refuse_an_unknown_key():
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"slots": {"ring": {"count": 3, "spin": 1}}}, handling.CARRIER_SCHEMA)
    with pytest.raises(ValueError):
        handling.read_carrier({"slots": {"ring": {"count": 3, "spin": 1}}})
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"grip": 1}, handling.TOOL_SCHEMA)
    # A ring takes exactly one of radius, pitch or gap, in the schema as in the reader.
    for ring in ({"count": 3}, {"count": 3, "radius": 0.1, "pitch": 0.1}):
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate({"slots": {"ring": ring}}, handling.CARRIER_SCHEMA)
        with pytest.raises(ValueError):
            handling.read_carrier({"slots": {"ring": ring}})


def test_ring_and_layered_carriers_draw():
    from nagasim.scene import item3d

    for spec in CARRIERS[1:3]:
        form = handling.carrier_form(handling.carrier_look({"carrier": spec}))
        assert len(item3d.item_mesh(form, (0.3, 0.2, 0.03), (0.5, 0.5, 0.5)).indices)
