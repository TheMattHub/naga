"""Readable players Phase 1, Task 1: the layout panel fits its contents (#2207).

A large generated plant model's page drew its 152 x 98 m building as a thumbnail in the panel's
top-left corner: the page played the schematic view (block positions in canvas units, thousands
wide) and still carried the building as a floor plan in metres, and the page's fit (`boxOf` in
the player script) takes the union of the two. #2092 (D1559) put building-only models on the
floor plan; a caller's `background` (the model's own plan file, `disk_pictures`) still reached a
schematic page. The fit is computed in the page's script, so these tests read the numbers it
reads (the scene's box and the floor) from the page's data and mirror its union in `fitted`.
"""
import copy
import json
import re
from pathlib import Path

from nagasim import api, player
from nagasim.core import tape
from nagasim.core.schema.prepare import load_layout
from nagasim.core.trace import TraceRecorder
from nagasim.experiments import BASELINE

MODELS = Path(player.__file__).parent / "models"
PLAN = '<svg xmlns="http://www.w3.org/2000/svg" width="912" height="588"><rect width="912" height="588"/></svg>'


def _data(page: str) -> dict:
    return json.loads(re.search(r'<script[^>]*id="tape"[^>]*>(.*?)</script>', page, re.S).group(1))


def fitted(data: dict) -> list:
    """The box the page fits (the script's `boxOf`, no graphics in these models): the scene's box,
    grown to the floor plan when the page draws one."""
    b, f = data["runs"][BASELINE]["scene"]["box"], data["art"].get("floor")
    if not f:
        return b
    return [min(b[0], f["x"]), min(b[1], f["y"]), max(b[2], f["x"] + f["w"]), max(b[3], f["y"] + f["h"])]


def _far(layout: dict, factor: float = 20.0) -> dict:
    """*layout* with its schematic positions *factor* times further out (a generated model's
    canvas spans thousands of units against a plan of tens of metres)."""
    layout = copy.deepcopy(layout)
    for block in layout["blocks"]:
        if block.get("position"):
            block["position"] = [block["position"][0] * factor, block["position"][1] * factor]
    return layout


def _page(tmp_path, layout: dict, *, view=None, plan_file=False, run_length=30) -> dict:
    path = tmp_path / "m.json"
    if plan_file:
        (tmp_path / "plan.svg").write_text(PLAN, encoding="utf-8")
        layout = {**layout, "background": {"path": "plan.svg"}}     # 912 / 6 = 152 m wide
    path.write_text(json.dumps(layout), encoding="utf-8")
    recorder = TraceRecorder()
    api.run_model(str(path), replications=1, seed=0, warmup=0, run_length=run_length, trace=recorder)
    loaded = load_layout(str(path))
    return _data(player.build_player(loaded, {BASELINE: recorder}, view=view, samples=20,
                                     pictures=player.disk_pictures(loaded, str(path))))


def _span(box) -> tuple[float, float]:
    return box[2] - box[0], box[3] - box[1]


def _blocks_box(data: dict) -> list:
    scene = data["runs"][BASELINE]["scene"]
    return [min(b["x"] - b["w"] / 2 for b in scene["blocks"]), min(b["y"] - b["h"] / 2 for b in scene["blocks"]),
            max(b["x"] + b["w"] / 2 for b in scene["blocks"]), max(b["y"] + b["h"] / 2 for b in scene["blocks"])]


def test_floor_plan_fills_the_layout_panel(tmp_path):
    """A building with blocks placed on it and schematic positions far away: the page fits the
    floor plan, not the canvas. Two routes: a network model (ed_pathway) and a building-only one
    placed by `layout_position`s (the generated plant's route, #2092)."""
    network = _far(json.loads((MODELS / "ed_pathway.json").read_text("utf-8")))
    data = _page(tmp_path, network, run_length=120)
    x0, y0, x1, y1 = network["building"]["extent"]
    assert data["runs"][BASELINE]["scene"]["view"] == "layout"
    box = fitted(data)
    # The extent plus the plan's own items (a block's 6 x 3 m box may reach past a wall).
    assert box[0] >= x0 - 5 and box[1] >= y0 - 5 and box[2] <= x1 + 5 and box[3] <= y1 + 5
    assert _span(box)[0] < 2 * (x1 - x0) and _span(box)[1] < 2 * (y1 - y0)

    plant = _far(json.loads((MODELS / "decide_routing.json").read_text("utf-8")))
    plant["building"] = {"extent": [0, 0, 152, 98], "rooms": [{"name": "Hall", "rect": [0, 0, 152, 98]}]}
    for k, block in enumerate(plant["blocks"]):
        block["layout_position"] = [15 + 30 * k, 40]
    data = _page(tmp_path, plant)
    assert data["runs"][BASELINE]["scene"]["view"] == "layout"
    assert fitted(data) == [0, 0, 152, 98]


def test_schematic_view_fits_its_blocks(tmp_path):
    """The schematic view with the model's plan file (metres): the page draws no floor plan, so it
    fits its blocks alone, not a union with a 152 m plan at the origin (#2207)."""
    layout = _far(json.loads((MODELS / "decide_routing.json").read_text("utf-8")))
    data = _page(tmp_path, layout, plan_file=True)
    assert data["runs"][BASELINE]["scene"]["view"] == "schematic"
    assert "floor" not in data["art"]
    assert fitted(data) == _blocks_box(data)
    # The same plan in the layout view is the floor plan, as before (D1052).
    data = _page(tmp_path, layout, plan_file=True, view="layout")
    assert data["art"]["floor"]["w"] == 152.0


def test_building_without_plan_places_still_fits(tmp_path):
    """A building and no block placed on it: the schematic view fits its blocks and draws no plan;
    asked for the layout view, the plan fits the panel."""
    layout = _far(json.loads((MODELS / "decide_routing.json").read_text("utf-8")))
    layout["building"] = {"extent": [0, 0, 150, 60], "rooms": [{"name": "Hall", "rect": [0, 0, 150, 60]}]}
    assert tape.default_view(layout) == "schematic"
    data = _page(tmp_path, layout)
    assert "floor" not in data["art"] and fitted(data) == _blocks_box(data)
    data = _page(tmp_path, layout, view="layout")
    assert fitted(data) == [0, 0, 150, 60]
