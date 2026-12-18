"""A tool's cup stroke (D1894): `cup.height` is the cup's length extended (empty), its lip meeting
the part; `cup.held_height` its length retracted while its vacuum holds one, so the held part
rides up by the stroke `height - held_height`. Drawn only: the engine's moves do not read it.

Checked here: the reader's default and refusal, the tool mesh per vacuum state, and on the bundled
pick_and_place_line (stroke 0.04 m) the frames Studio's 3D view and the hosted page sample
(`frames3d.ViewSampler`): cups retract one by one as they grip, all extend at the release, and a
held product hangs the stroke higher, clear of the products beside the next one picked."""
import json
from pathlib import Path

import pytest

from nagasim import api
from nagasim.core import handling
from nagasim.core.trace import TraceRecorder

ROOT = Path(__file__).resolve().parents[1]
BUNDLED = ROOT / "nagasim" / "models" / "pick_and_place_line.json"


def test_the_stroke_defaults_to_half_the_cup_and_never_exceeds_it():
    cup = handling.read_tool({"cups": {"row": {"count": 2, "pitch": 0.1}}}).cup
    assert cup.held_height == pytest.approx(0.5 * cup.height)
    cup = handling.read_tool({"cups": {"row": {"count": 1}},
                              "cup": {"height": 0.06, "held_height": 0.02}}).cup
    assert cup.height - cup.held_height == pytest.approx(0.04)
    with pytest.raises(ValueError, match="held_height"):
        handling.read_tool({"cups": {"row": {"count": 1}}, "cup": {"height": 0.02, "held_height": 0.03}})
    props = handling.TOOL_SCHEMA["properties"]["cup"]["properties"]
    assert "extended" in props["height"]["description"] and "retracted" in props["held_height"]["description"]


def test_a_holding_cup_is_drawn_shortened_by_its_stroke_the_others_extended():
    from nagasim.scene import item3d

    look = handling.tool_look({"cups": {"row": {"count": 3, "pitch": 0.1}},
                               "cup": {"radius": 0.015, "height": 0.06, "held_height": 0.02}})

    def cup_bottoms(holding):
        mesh = item3d.tool_mesh(look, holding)
        verts = mesh.positions.reshape(-1, 3) if hasattr(mesh, "positions") else mesh.vertices
        out = []
        for x, y in look["cups"]:
            near = [v for v in verts if abs(v[0] - x) < 0.016 and abs(v[2] + y) < 0.016]
            out.append(round(min(float(v[1]) for v in near), 6))
        return out

    assert cup_bottoms(()) == [0.0, 0.0, 0.0]
    assert cup_bottoms((1,)) == [0.0, 0.04, 0.0]
    assert cup_bottoms((0, 1, 2)) == [0.04, 0.04, 0.04]


def _sampled(run_length=20.0):
    from nagasim.core.document import ModelDocument
    from nagasim.scene import frames3d

    layout = json.loads(BUNDLED.read_text(encoding="utf-8"))
    recorder = TraceRecorder()
    api.run_model(layout, replications=1, seed=0, run_length=run_length, trace=recorder)
    return layout, recorder.events, frames3d.ViewSampler(ModelDocument(layout), recorder.events)


def test_the_bundled_line_retracts_cups_one_by_one_and_hangs_held_products_clear():
    """delta_1's first full cycle: after each grip one more cup is retracted; while the tool's
    lip is down on the next product, the products it already holds have their bottoms the
    stroke above that product's top minus their height, above the neighbours' tops (0.03 m);
    after the release no cup is retracted."""
    layout, events, sampler = _sampled()
    cell = next(b for b in layout["blocks"] if b["name"] == "delta_1")["params"]
    cup = cell["tool"]["cup"]
    stroke = cup["height"] - cup["held_height"]
    assert stroke == pytest.approx(0.04)
    product_h = next(e for e in layout["entities"] if e["name"] == "PRODUCT")["size"]["height"]
    grips = [e for e in events if e.block == "delta_1" and e.kind == "grip"]
    releases = [e for e in events if e.block == "delta_1" and e.kind == "release"]
    first = next(r.t for r in releases)
    cycle = [g for g in grips if g.t > first][:3]          # the three picks after the first place
    place = next(r.t for r in releases if r.t > cycle[-1].t)

    def tool_and_held(t):
        frame, _rest = sampler.frame(t)
        tool = next(k for k in frame.tokens if k.kind == "tool" and k.block == "delta_1")
        return tool, handling.look_of_tool(tool.form)["holding"], {k.id: k for k in frame.tokens}

    for n, grip in enumerate(cycle, start=1):
        tool, holding, rows = tool_and_held(grip.t + 1e-6)
        assert len(holding) == n, (grip.t, holding)
        if n > 1:       # the lip is on product n's top: the ones held before hang clear
            for g in cycle[:n - 1]:
                held = rows[g.entity_id]
                assert held.y == pytest.approx(tool.y + stroke - product_h, abs=1e-6)
                assert held.y - tool.y > 0.005 - 1e-9        # 1 cm clear in this model
    _tool, holding, _rows = tool_and_held(place + 0.05)
    assert holding == []
