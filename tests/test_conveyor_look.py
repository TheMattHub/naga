"""Conveyor look settings, plan H Task 1: the fields, their validation, the stored form and the
one width every reader takes. Qt-free except the width reader in the animation module."""
from pathlib import Path

import pytest

from conftest import create, dispose, layout
from test_conveyor_checks import piece
from nagasim import api
from nagasim.core import conveyor_look as L
from nagasim.core import floor
from nagasim.core.conveyor_checks import static_checks
from nagasim.core.conveyor_types import TYPES
from nagasim.core.document import ModelDocument
from nagasim.core.schema import validate_model_structured

MODELS = sorted((Path(api.__file__).parent / "models").glob("*.json"))


def _codes(kind, look=None, look_set=None, **params):
    block = piece("p", [{"straight": 3.0}], **params)
    if kind:
        block["params"]["type"] = kind
    if look is not None:
        block["params"]["look"] = look
    if look_set is not None:
        block["params"]["look_set"] = look_set
    doc = layout([create(max_arrivals=1), block, dispose()],
                 [{"source": "create_1", "target": "p"}, {"source": "p", "target": "dispose_1"}])
    return [p.code for p in validate_model_structured(doc) if p.code == "E_CONVEYOR_LOOK"]


def test_defaults_are_todays_values():
    for kind, spec in TYPES.items():
        look = L.look_of({"type": kind})
        assert (look["width"], look["height"]) == (spec.width, spec.height)
        if kind in L.ROLLER_TYPES:
            assert look["roller_pitch"] == spec.roller_pitch
    assert L.default("pallet", "roller_diameter") == 0.089
    assert L.default("roller", "roller_diameter") == 0.05
    assert L.default("pallet", "leg_spacing") == 0
    assert L.default("pallet", "drive_side") == "right"
    assert "drive_side" not in L.fields_of("mdr")


def test_leg_spacing_default_follows_height():
    """D1486: a pallet piece above RAISED_PALLET_M stands on legs every LEG_SPACING_M; at or
    under it, or at a height the validator refuses (5 m: the type's 0.095 m counts), none."""
    def of(h):
        return L.look_of({"type": "pallet", "look": {"height": h}})["leg_spacing"]
    assert L.RAISED_PALLET_M == 0.2 and "RAISED_PALLET_M" in L.__all__
    assert (of(0.095), of(0.2), of(0.21), of(0.6), of(5.0)) == (0, 0, 1.5, 1.5, 0)
    assert L.look_of({"type": "roller"})["leg_spacing"] == 1.5      # other types unchanged
    assert L.default("pallet", "leg_spacing", {"height": 0.6}) == 1.5
    assert L.default("pallet", "leg_spacing", "not a look") == 0
    assert L.default("roller", "leg_spacing", {"height": 0.15}) == 1.5
    assert L.height_m({"type": "pallet", "look": {"height": 0.6}}) == 0.6


def test_tidy_and_raised_pallet_legs():
    keep = {"type": "pallet", "look": {"height": 0.6, "leg_spacing": 0}}
    assert L.tidy(keep) is keep                                       # 0 is not the default here
    reversed_order = {"type": "pallet", "look": {"leg_spacing": 0, "height": 0.6}}
    assert L.tidy(reversed_order) is reversed_order                   # key order never matters
    assert L.tidy({"type": "pallet", "look": {"height": 0.6, "leg_spacing": 1.5}})["look"]         == {"height": 0.6}
    assert L.tidy({"type": "pallet", "look": {"leg_spacing": 0}})["look"] == {}
    assert L.value_problem("pallet", "drive_side", "under") is not None

def test_fields_of_each_type():
    assert "belt_kind" in L.fields_of("belt") and "belt_kind" not in L.fields_of("roller")
    assert "chain_strands" in L.fields_of("chain")
    assert L.fields_of("") == () and L.fields_of("nonsense") == ()


@pytest.mark.parametrize("kind, look, look_set", [
    ("roller", {"width": 0}, None),
    ("roller", {"frame_color": "pink"}, None),
    ("roller", {"belt_kind": "x"}, None),
    ("roller", {"roller_diameter": 0.1}, None),
    ("chain", {"chain_strands": 7}, None),
    ("roller", {"openings": [{"side": "up", "start": 0, "end": 1}]}, None),
    ("roller", {"openings": [{"side": "left", "start": 1, "end": 1}]}, None),
    ("roller", {}, ["openings"]),
    ("roller", {}, ["belt_kind"]),
    ("", {"width": 0.5}, None),
])
def test_validation_names_each_refusal(kind, look, look_set):
    assert _codes(kind, look, look_set) == ["E_CONVEYOR_LOOK"]


@pytest.mark.parametrize("kind, look", [
    ("roller", {"height": 0.1, "roller_diameter": 0.12, "roller_pitch": 0.15}),
    ("pallet", {"height": 0.095, "roller_diameter": 0.1}),
    ("belt", {"height": 0.1, "pulley_diameter": 0.12}),
])
def test_a_roller_or_pulley_taller_than_the_height_is_refused(kind, look):
    """The kit stands a roller or pulley at H - d, so d above H would sink it under the floor."""
    assert _codes(kind, look) == ["E_CONVEYOR_LOOK"]
    from nagasim.core.document import ModelDocument
    doc = ModelDocument({"blocks": [{"name": "A", "type": "CONVEYOR", "params": {
        "type": kind, "path": [{"straight": 3.0}]}}], "links": []})
    with pytest.raises(ValueError, match="height"):
        L.apply_look(doc, "A", look, scope="piece")
    assert "look" not in doc.blocks["A"].params



def test_strands_fit_inside_the_rails():
    """Checkpoint 2 I1: the outer strand's outer edge stays inboard of the rail's inner face,
    (n - 1) x spacing <= W - 2 x RAIL_DEPTH_M - STRAND_WIDTH_M = 1.012 - 0.15 = 0.862 on the
    default chain. The default 2 x 0.822 (0.822) fits; 4 x 0.287 (0.861) fits; 4 x 0.3 (0.9)
    cuts into the rails."""
    from nagasim.scene import conveyorkit as ck
    assert (L.RAIL_DEPTH_M, L.STRAND_WIDTH_M) == (0.05, 0.05)
    assert (ck.RAIL_D, ck.STRAND_W) == (L.RAIL_DEPTH_M, L.STRAND_WIDTH_M)
    assert _codes("chain", {"chain_strands": 2, "strand_spacing": 0.822}) == []
    assert _codes("chain", {"chain_strands": 4, "strand_spacing": 0.287}) == []
    assert _codes("chain", {"chain_strands": 4, "strand_spacing": 0.3}) == ["E_CONVEYOR_LOOK"]


@pytest.mark.parametrize("kind, height, ok", [
    ("belt", 0.05, False), ("belt", 0.099, False), ("belt", 0.1, True),
    ("chain", 0.06, False), ("mdr", 0.1, True),
    ("pallet", 0.095, True), ("pallet", 0.094, False)])
def test_height_is_at_least_the_frame(kind, height, ok):
    """Checkpoint 2 I3: the rails and ends are min(type height, FRAME_HEIGHT_M) tall, so a lower
    height would sink them under the floor; the default pallet (0.095 m) is still accepted."""
    from nagasim.scene import conveyorkit as ck
    assert L.FRAME_HEIGHT_M == ck._RAIL_H == 0.1
    assert (L.value_problem(kind, "height", height) is None) == ok
    assert (_codes(kind, {"height": height}) == []) == ok
    assert L.value_problem("pallet", "height", L.default("pallet", "height")) is None

def test_a_good_look_gives_no_problem():
    good = {"width": 0.7, "guide_left": 0.05,
            "openings": [{"side": "left", "start": 0.5, "end": 1.2}]}
    assert _codes("roller", good) == []


def test_tidy_drops_defaults_unless_set_by_hand():
    base = {"type": "roller", "path": [{"straight": 3.0}]}
    assert L.tidy({**base, "look": {"width": 0.533}})["look"] == {}
    kept = {**base, "look": {"width": 0.533}, "look_set": ["width"]}
    assert L.tidy(kept) is kept


def test_type_change_keeps_shared_fields_only():
    doc = ModelDocument()
    name = doc.add_block("CONVEYOR", (0, 0))
    doc.set_params(name, {**doc.blocks[name].params, "type": "belt",
                          "look": {"width": 0.7, "belt_kind": "green_pvc"},
                          "look_set": ["width", "belt_kind"]})
    doc.set_params(name, {**doc.blocks[name].params, "type": "roller"})
    params = doc.blocks[name].params
    assert params["look"] == {"width": 0.7} and params["look_set"] == ["width"]


def test_a_type_change_drops_the_fields_the_new_type_refuses():
    """D1475: a roller at pitch 0.06 m turned into a pallet piece would break
    the pallet's 0.089 m rollers (diameter > pitch). The pitch goes, so the pallet's own 0.1905
    m pitch holds and the model validates; a pitch set by hand stays for the validator."""
    def turned(look_set):
        doc = ModelDocument()
        name = doc.add_block("CONVEYOR", (0, 0))
        doc.set_params(name, {**doc.blocks[name].params, "type": "roller",
                              "look": {"roller_pitch": 0.06, "width": 0.7}, "look_set": look_set})
        doc.set_params(name, {**doc.blocks[name].params, "type": "pallet"})
        return doc.blocks[name].params
    params = turned([])
    assert params["look"] == {"width": 0.7}
    assert L._cross_problems("A", "", "pallet", params["look"]) == []
    assert turned(["roller_pitch"])["look"]["roller_pitch"] == 0.06
    same = {"type": "pallet", "look": {"roller_pitch": 0.06}}
    assert L.tidy(same, {"type": "pallet"}) is same          # no type change: the validator's


def test_openings_merge_and_clamp():
    path = [{"straight": 3.0}]
    two = {"type": "roller", "path": path, "look": {"openings": [
        {"side": "left", "start": 0.5, "end": 1.0}, {"side": "left", "start": 0.8, "end": 1.5}]}}
    assert L.tidy(two)["look"]["openings"] == [{"side": "left", "start": 0.5, "end": 1.5}]
    mixed = {"type": "roller", "path": path, "look": {"openings": [
        {"side": "both", "start": 0.8, "end": 1.5}, {"side": "left", "start": 0.5, "end": 1.0}]}}
    assert L.tidy(mixed)["look"]["openings"] == [{"side": "left", "start": 0.5, "end": 1.0},
                                                 {"side": "both", "start": 0.8, "end": 1.5}]
    past = {"type": "roller", "path": path, "look": {"openings": [
        {"side": "right", "start": 3.2, "end": 3.5}, {"side": "left", "start": 2.5, "end": 4.0}]}}
    assert L.tidy(past)["look"]["openings"] == [{"side": "left", "start": 2.5, "end": 3.0}]


def test_shortening_a_piece_clamps_and_drops_openings():
    doc = ModelDocument()
    name = doc.add_block("CONVEYOR", (0, 0))
    openings = [{"side": "left", "start": 1.5, "end": 2.5}, {"side": "right", "start": 2.2, "end": 2.8}]
    doc.set_params(name, {**doc.blocks[name].params, "type": "roller", "path": [{"straight": 3.0}],
                          "look": {"openings": openings}})
    doc.set_params(name, {**doc.blocks[name].params, "path": [{"straight": 2.0}]})
    assert doc.blocks[name].params["look"]["openings"] == [
        {"side": "left", "start": 1.5, "end": 2.0}]


def test_a_block_without_a_look_is_never_touched():
    seen = 0
    for path in MODELS:
        for block in ModelDocument.load(path).blocks.values():
            if block.type == "CONVEYOR":
                seen += 1
                assert L.tidy(block.params) is block.params
    assert seen


def test_every_bundled_model_saves_byte_same(tmp_path):
    assert len(MODELS) == 70
    for path in MODELS:
        out = tmp_path / path.name
        ModelDocument.load(path).save(out, short=True, written_by=False)
        assert out.read_bytes() == path.read_bytes(), path.name


def _out(doc, name):
    return next(p for p in floor.piece_ports(doc, name) if p.name == "out")


def test_a_snapped_piece_takes_the_look_without_openings():
    doc = ModelDocument()
    floor.add_belt_piece(doc, [{"straight": 3.0}], kind="roller", pose=(0.0, 0.0, 0.0), name="A")
    look = {"width": 0.7, "guide_left": 0.1, "openings": [{"side": "left", "start": 1, "end": 2}]}
    doc.set_params("A", {**doc.blocks["A"].params, "look": look, "look_set": ["width"]})
    floor.add_belt_piece(doc, [{"straight": 2.0}], kind="roller", source=_out(doc, "A"), name="B")
    assert doc.blocks["B"].params["look"] == {"width": 0.7, "guide_left": 0.1}
    assert doc.blocks["B"].params["look_set"] == []
    floor.add_transfer_piece(doc, source=_out(doc, "B"), name="T")
    floor.add_belt_piece(doc, [{"straight": 2.0}], kind="roller",
                         source=next(p for p in floor.piece_ports(doc, "T") if p.name == "out"),
                         name="C")
    assert doc.blocks["C"].params.get("look", {}) == {}


def test_width_reaches_every_reader():
    from nagasim.scene.beltpose import _belt_width
    doc = ModelDocument()
    floor.add_belt_piece(doc, [{"straight": 3.0}], kind="roller", pose=(0.0, 0.0, 0.0), name="A")
    doc.set_params("A", {**doc.blocks["A"].params, "look": {"width": 0.9}})
    assert floor.belt_width_m(doc.blocks["A"].params) == 0.9
    assert _belt_width(doc.blocks["A"]) == 0.9

    def overlaps(look):
        blocks = []
        for name, y in (("a", 0.0), ("b", 0.8)):
            block = piece(name, [{"straight": 3.0}], 0.0, y)
            block["params"]["type"] = "roller"
            if look:
                block["params"]["look"] = look
            blocks.append(block)
        found = static_checks(layout(blocks, []))
        return [p for p in found if p.code == "W_CONVEYOR_OVERLAP"]

    assert overlaps({"width": 0.9}) and not overlaps(None)


def test_guide_runs():
    both = [{"side": "both", "start": 1, "end": 2}]
    assert L.guide_runs(3.0, both, "left") == [(0.0, 1.0), (2.0, 3.0)]
    assert L.guide_runs(3.0, [{"side": "right", "start": 0, "end": 3}], "left") == [(0.0, 3.0)]


@pytest.mark.parametrize("kind, field, low, high", [
    ("roller", "width", 0.1, 3.0), ("roller", "height", 0.1, 3.0),
    ("pallet", "height", 0.095, 3.0),
    ("roller", "roller_pitch", 0.03, 1.0), ("pallet", "roller_diameter", 0.02, 0.3),
    ("roller", "leg_spacing", 0.5, 10.0), ("roller", "guide_left", 0.0, 1.5),
    ("roller", "guide_right", 0.0, 1.5), ("belt", "pulley_diameter", 0.03, 0.5),
    ("chain", "strand_spacing", 0.05, 1.5)])
def test_dimension_bounds_inside_and_outside(kind, field, low, high):
    assert L.value_problem(kind, field, low) is None
    assert L.value_problem(kind, field, high) is None
    assert L.value_problem(kind, field, high * 1.01)
    if low:
        assert L.value_problem(kind, field, low * 0.99)
    else:
        assert L.value_problem(kind, field, -0.01)
    assert L.value_problem("roller", "leg_spacing", 0) is None     # 0 means none
    assert L.value_problem("roller", "leg_spacing", 0.4)
    assert L.value_problem("chain", "chain_strands", 6) is None
    assert L.value_problem("chain", "chain_strands", 7) and L.value_problem("chain", "chain_strands", 0)
    props = L.look_schema()["properties"]
    assert props["width"]["minimum"] == 0.1 and props["width"]["maximum"] == 3.0


def test_the_look_schema_is_a_valid_schema_with_its_bounds():
    """A guide's lowest is 0, so it is one number, not an anyOf holding a lone dict."""
    import jsonschema
    jsonschema.Draft202012Validator.check_schema(L.look_schema())
    props = L.look_schema()["properties"]
    assert props["guide_left"] == {**props["guide_left"], "type": "number", "minimum": 0,
                                   "maximum": 1.5}
    assert [s.get("const") for s in props["leg_spacing"]["anyOf"]] == [0, None]
    assert props["leg_spacing"]["anyOf"][1]["minimum"] == 0.5
    check = jsonschema.Draft202012Validator(L.look_schema())
    assert check.is_valid({"guide_left": 0, "leg_spacing": 0})
    assert not check.is_valid({"guide_right": 1.6}) and not check.is_valid({"leg_spacing": 0.4})


def test_the_schemas_lowest_height_is_the_lowest_a_type_takes():
    """The schema and the validator agree (T7 ruling): its minimum is accepted on some type, and
    nothing below it on any; its text names the frame's 0.1."""
    height = L.look_schema()["properties"]["height"]
    low = height["minimum"]
    assert any(L.value_problem(k, "height", low) is None for k in TYPES)
    assert all(L.value_problem(k, "height", low - 0.001) for k in TYPES)
    assert low == 0.095 and "0.1" in height["description"]


def test_the_full_form_save_is_byte_same_for_every_bundled_model(tmp_path):
    """An empty look is not written, short or full (I3). A model whose file sets a look (the test
    line's stacked conveyors, D1956) keeps it; its save is byte-same above."""
    for path in MODELS:
        if '"look"' in path.read_text(encoding="utf-8"):
            continue
        doc = ModelDocument.load(path)
        base = tmp_path / "base.json"
        doc.save(base, written_by=False)
        for block in doc.blocks.values():
            if block.type == "CONVEYOR":
                assert block.params.get("look") == {} and block.params.get("look_set") == []
        text = base.read_text(encoding="utf-8")
        assert '"look' not in text, path.name


# -- checkpoint 2 I2: a side exit opens its side's guide, never written to the file -----------

def _exit_doc(trunk_params, blocks=(), unit=None):
    sim = {"length_unit": unit} if unit else {}
    return ModelDocument({"simulation": sim, "blocks": [
        {"name": "A", "type": "CONVEYOR", "layout_position": [0, 0],
         "params": {"type": "roller", "path": [{"straight": 3000 if unit else 3.0}],
                    **trunk_params}}, *blocks], "links": []})


def test_a_divert_exit_breaks_its_sides_guide():
    """A square left divert at 1.5 m on a 0.533 m roller: the left guide opens 1.5 +- 0.2665."""
    doc = _exit_doc({"look": {"guide_left": 0.1, "guide_right": 0.1},
                     "diverts": [{"at": 1.5, "side": "left", "condition": "0"}]})
    cuts = L.exit_openings(doc, "A")
    assert cuts == [{"side": "left", "start": pytest.approx(1.2335),
                     "end": pytest.approx(1.7665)}]
    openings = L.look_of(doc.blocks["A"].params)["openings"] + cuts
    left = L.guide_runs(3.0, openings, "left")
    assert [(round(a, 4), round(b, 4)) for a, b in left] == [(0.0, 1.2335), (1.7665, 3.0)]
    assert L.guide_runs(3.0, openings, "right") == [(0.0, 3.0)]
    assert "openings" not in doc.blocks["A"].params["look"]        # nothing written


def test_an_angled_right_divert_in_mm_cuts_its_exit_width():
    """At 30 degrees the exit crosses the side over W / sin 30 = 1.066 m; `at` 1500 mm."""
    doc = _exit_doc({"diverts": [{"at": 1500, "side": "right", "angle": 30, "condition": "0"}]},
                    unit="millimeters")
    [cut] = L.exit_openings(doc, "A")
    assert cut == {"side": "right", "start": pytest.approx(1.5 - 0.533),
                   "end": pytest.approx(1.5 + 0.533)}


def test_a_near_parallel_divert_cuts_at_most_two_widths():
    """At 10 degrees W / sin 10 would open 3.07 m of a 0.533 m roller's guide; the cut is held at
    2 W, the 30 degree exit's (T7 review ruling)."""
    doc = _exit_doc({"diverts": [{"at": 1.5, "side": "left", "angle": 10, "condition": "0"}]})
    [cut] = L.exit_openings(doc, "A")
    assert cut == {"side": "left", "start": pytest.approx(1.5 - 0.533),
                   "end": pytest.approx(1.5 + 0.533)}


def test_a_side_merge_opens_the_feeders_side():
    """Feeder F (a belt, 0.61 m) runs south and ends on A's north (left) edge at x = 2: the
    left guide opens 2 +- 0.305. Ended on the centreline it is still the left, by its heading;
    a feeder not on the floor cuts nothing."""
    feeder = {"name": "F", "type": "CONVEYOR", "layout_position": [2.0, -2.0],
              "layout_rotation": 90, "params": {"type": "belt", "path": [{"straight": 1.7335}]}}
    doc = _exit_doc({"merges": [{"at": 2.0, "from": "F"}]}, [feeder])
    assert L.exit_openings(doc, "A") == [{"side": "left", "start": pytest.approx(1.695),
                                          "end": pytest.approx(2.305)}]
    doc.set_params("F", {**doc.blocks["F"].params, "path": [{"straight": 2.0}]})
    assert [c["side"] for c in L.exit_openings(doc, "A")] == ["left"]
    plain = _exit_doc({"merges": [{"at": 2.0, "from": "F"}]},
                      [{"name": "F", "type": "CONVEYOR", "params": {"length": 2.0}}])
    assert L.exit_openings(plain, "A") == []


def test_frame_color_hex_forms():
    assert L.value_problem("roller", "frame_color", "#5e646b") is None
    for bad in ("#abc", "5E646B", "#GGGGGG", "#5E646B ", 0x5E646B):
        assert "#RRGGBB" in L.value_problem("roller", "frame_color", bad)
    assert L.value_problem("belt", "belt_kind", "#123456") is not None
    params = {"type": "roller", "look": {"frame_color": "#5E646B"}}
    assert L.tidy(params) is params            # a hex never equals the "steel" default
