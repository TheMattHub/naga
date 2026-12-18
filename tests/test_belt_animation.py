"""Parts on a belt in the floor plan and the 3D view (Phase 15 FC, #1160).

`beltpose.belt_points` turns `Timeline.state_at()["belts"]` into plan points for both views:
a part's position is in the model's length unit (the engine scales a declared `length` from its
`length_unit`), drawn at the same share of the path between the belt's two nodes.
"""
from __future__ import annotations

import pytest

from conftest import create, dispose, layout

from nagasim import api
from nagasim.core.document import ModelDocument
from nagasim.core.network import build_network
from nagasim.core.playback import Timeline
from nagasim.core.trace import TraceRecorder
from nagasim.scene import scene3d
from nagasim.scene.beltpose import belt_points


def _model(length, length_unit="base", **simulation):
    """CREATE -> belt from a (0, 0) to b (10, 0) -> DISPOSE, one part at 0, speed 1."""
    params = {"length": length, "length_unit": length_unit, "speed": 1.0, "spacing": 1.0,
              "from_node": "a", "to_node": "b"}
    blocks = [create(max_arrivals=1, start_time=0),
              {"name": "belt", "description": "belt", "type": "CONVEYOR", "position": [1, 0],
               "params": params}, dispose()]
    links = [{"source": "create_1", "target": "belt"}, {"source": "belt", "target": "dispose_1"}]
    return layout(blocks, links, network={
        "nodes": [{"name": "a", "x": 0.0, "y": 0.0}, {"name": "b", "x": 10.0, "y": 0.0}],
        "segments": [{"from": "a", "to": "b", "two_way": True}]},
        simulation={"time_limit": None, "warmup": 0, "replications": 1, **simulation})


def _points(model, belts):
    doc = ModelDocument(model)
    return belt_points(doc, build_network(doc.network), belts)


@pytest.mark.parametrize("length, unit, x, want", [
    (10.0, "base", 2.5, 2.5),           # the model's metres
    (10.0, "meters", 2.5, 2.5),         # what a load writes (D159): not skipped (#1160)
    (400.0, "centimeters", 2.0, 5.0),   # 400 cm = 4 m: a part 2 m along is half way
    (0.0, "base", 4.0, 4.0),            # no length: the network distance
])
def test_a_part_stands_at_its_share_of_the_belt_in_the_belts_own_unit(length, unit, x, want):
    [(px, py)] = _points(_model(length, unit), {"belt": [(1, x, "ride")]}).values()
    assert (px, py) == pytest.approx((want, 0.0))


def test_a_belt_off_the_network_or_with_an_unknown_unit_is_not_placed():
    model = _model(10.0, "furlongs")
    assert _points(model, {"belt": [(1, 1.0, "ride")]}) == {}
    model = _model(10.0)
    model["blocks"][1]["params"]["to_node"] = "nowhere"
    assert _points(model, {"belt": [(1, 1.0, "ride")]}) == {}


def test_the_engine_and_the_drawing_agree_on_a_belt_declared_in_centimetres():
    """A 10 m path, the belt declared 500 cm (5 m), speed 1 m/min: at t = 2.5 the part is
    half way along the belt, so half way along the drawn path."""
    model = _model(500.0, "centimeters")
    recorder = TraceRecorder()
    api.run_model(model, replications=1, trace=recorder)
    belts = Timeline(recorder.events).state_at(2.5)["belts"]
    [(px, _py)] = _points(model, belts).values()
    assert px == pytest.approx(5.0)


def test_the_3d_frame_draws_a_belt_part_along_the_belt_not_in_the_queue_row():
    row = scene3d.AssetRow(name="belt", definition="", x=5.0, z=3.0, yaw=0.0, w=1.0, h=0.5,
                           d=1.0, color="#123456")
    state = {"entities": {7: ("belt", "Box"), 8: ("belt", "Box")}, "queues": {}}
    frame = scene3d.build_frame(state, scene=scene3d.Scene3D(assets=[row]),
                                queue_layout={"belt": scene3d.queue_anchor(row)},
                                belt_points={7: (2.5, 0.0)})
    by_id = {t.id: t for t in frame.tokens}
    assert (by_id[7].kind, by_id[7].x, by_id[7].z, by_id[7].e_type) == ("belt", 2.5, 0.0, "Box")
    assert by_id[8].kind == "service"           # a part the belt did not place keeps its row
