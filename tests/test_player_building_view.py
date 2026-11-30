"""Plan R task 1 (D1559, #2092): a model with a `building` opens the player on its floor plan.

Spec tests, written from the plan before the implementation. Assumptions, all from the plan and
the spec (goals 1-2, Review Focus 1-2), none from the implementation:

- The model is `decide_routing.json` (create_1 -> decide_1 -> delay_fast/delay_slow -> dispose_1,
  5 blocks, 5 links) plus a 150 x 60 m `building` (extent [0, 0, 150, 60]).
- In the layout view the scene's block `x`, `y` and `box` are metres, as for a network model; the
  floor plan is `art["floor"]` (x, y, w, h in metres) in the page's data.
- "Scene box" is `scene["box"]` = [x0, y0, x1, y1]; the floor "spans at least 80%" of it when its
  width and height are each at least 80% of the box's.
- "Within 2 grid cells": GRID_CELL_M below is a guess (the spec does not say if a cell is the
  editor's 20 scene units or metres); the unplaced block must be within 2 cells of at least ONE of
  its linked neighbours (its neighbours sit 60 m apart, so not of all).
- The partial-plan problem is a Problem with code W_VIEW_SETTING and fields["case"] ==
  "partial_plan", read from `validate_model_structured`; the spec's sentence is its `message`,
  and its plain line (`plainlines.plain`) is the short "<n> of <m> blocks have no plan place"
  (coordinator ruling: plain lines are at most 12 words, no full stop).
- `with_building(layout, pictures)` takes no view argument: the schematic view is
  `tape.default_view(layout) == "schematic"`. NOTE: the D1051 test in tests/test_player.py
  (a `building` with no blocks gets a floor) contradicts "unchanged in the schematic view" and
  must change with the fix.
"""
import copy
import json
import re
from pathlib import Path


from nagasim import api, player
from nagasim.core import plainlines, tape
from nagasim.core.schema.prepare import load_layout, validate_model_structured
from nagasim.core.trace import TraceRecorder
from nagasim.experiments import BASELINE

MODELS = Path(player.__file__).parent / "models"
GRID_CELL_M = 5.0           # assumption: see the module docstring
PLACES = {"create_1": [10, 30], "delay_fast": [70, 15], "delay_slow": [70, 45], "dispose_1": [130, 30]}
BUILDING = {"extent": [0, 0, 150, 60], "rooms": [{"name": "Hall", "rect": [0, 0, 150, 60]}]}
TABS = re.compile(r'<button type="button" class="tab" value="[^"<>]*">[^<>]*</button>')
WARNING = "{n} of {m} blocks have no plan place; the layout view places them near their neighbours."
PLAIN = "{n} of {m} blocks have no plan place"


def routing(*, places=PLACES, building=BUILDING) -> dict:
    layout = json.loads((MODELS / "decide_routing.json").read_text(encoding="utf-8"))
    for block in layout["blocks"]:
        if block["name"] in places:
            block["layout_position"] = list(places[block["name"]])
    if building:
        layout["building"] = copy.deepcopy(building)
    return layout


def page_data(model: dict, folder) -> tuple[dict, dict]:
    """(the loaded layout, the player's data block) of *model*, one short replication."""
    folder.mkdir(exist_ok=True)
    path = folder / "m.json"
    path.write_text(json.dumps(model), encoding="utf-8")
    recorder = TraceRecorder(None)
    api.run_model(str(path), replications=1, seed=0, warmup=0, run_length=40, trace=recorder)
    layout = load_layout(str(path))
    page = TABS.sub("", player.build_player(layout, {BASELINE: recorder}, samples=60))
    before, after = player.page_shell().split("__TAPE__")
    return layout, json.loads(page[len(before):len(page) - len(after)])


def partial_plan(model: dict) -> list:
    return [p for p in validate_model_structured(model) if p.code == "W_VIEW_SETTING"]


def test_a_building_with_some_plan_places_opens_on_the_floor_plan(tmp_path):
    """Goal 1: the view is "layout", the floor plan fills the scene, the unplaced DECIDE is
    drawn next to a neighbour with its links."""
    layout, data = page_data(routing(), tmp_path)
    assert tape.default_view(layout) == "layout"
    scene = data["runs"][BASELINE]["scene"]
    assert scene["view"] == "layout"
    x0, y0, x1, y1 = scene["box"]
    floor = data["art"]["floor"]
    assert floor["w"] >= 0.8 * (x1 - x0) and floor["h"] >= 0.8 * (y1 - y0)   # 150 x 60 m vs the box
    names = [b["name"] for b in scene["blocks"]]
    assert names == ["create_1", "decide_1", "delay_fast", "delay_slow", "dispose_1"]  # none dropped
    at = {b["name"]: (b["x"], b["y"]) for b in scene["blocks"]}
    assert at["create_1"] == (10.0, 30.0) and at["dispose_1"] == (130.0, 30.0)       # placed ones stay
    near = min(((at["decide_1"][0] - at[n][0]) ** 2 + (at["decide_1"][1] - at[n][1]) ** 2) ** 0.5
               for n in ("create_1", "delay_fast", "delay_slow"))
    assert near <= 2 * GRID_CELL_M
    links = {tuple(names[i] for i in pair) for pair in scene["links"]}
    assert links == {("create_1", "decide_1"), ("decide_1", "delay_fast"), ("decide_1", "delay_slow"),
                     ("delay_fast", "dispose_1"), ("delay_slow", "dispose_1")}


def test_a_partial_plan_warns_once():
    """Goal 2: 1 of 5 blocks unplaced -> exactly one W_VIEW_SETTING, case partial_plan."""
    found = partial_plan(routing())
    assert len(found) == 1 and found[0].severity == "warning"
    assert (found[0].fields or {}).get("case") == "partial_plan"
    assert found[0].message == WARNING.format(n=1, m=5)
    assert plainlines.plain(found[0]) == PLAIN.format(n=1, m=5)


def test_a_full_plan_or_no_plan_does_not_warn():
    """Every block placed, no block placed (Review Focus 2), and no building: no problem."""
    full = routing(places={**PLACES, "decide_1": [40, 30]})
    for model in (full, routing(places={}), routing(building=None)):
        assert not partial_plan(model)


def test_a_network_and_a_building_stay_on_the_layout_and_nothing_moves(tmp_path):
    """Review Focus 1: a model with both: "layout" as before, every block where it was."""
    model = json.loads((MODELS / "warehouse_forklifts.json").read_text(encoding="utf-8"))
    plain_model = copy.deepcopy(model)
    model["building"] = {"extent": [-10, -10, 90, 60], "rooms": [{"name": "Hall", "rect": [-10, -10, 90, 60]}]}
    layout, with_plan = page_data(model, tmp_path / "a")
    assert tape.default_view(layout) == "layout"
    _layout, without = page_data(plain_model, tmp_path / "b")
    a, b = with_plan["runs"][BASELINE]["scene"], without["runs"][BASELINE]["scene"]
    assert a["view"] == b["view"] == "layout"
    assert [(x["name"], x["x"], x["y"]) for x in a["blocks"]] == [(x["name"], x["x"], x["y"]) for x in b["blocks"]]
    assert a["links"] == b["links"]


def test_a_building_with_no_plan_place_stays_schematic(tmp_path):
    """Review Focus 2: no layout_position anywhere: "schematic", the pictures come back unchanged
    (no floor plan in pixel space), and no partial_plan warning."""
    model = routing(places={})
    layout, data = page_data(model, tmp_path)
    assert tape.default_view(layout) == "schematic"
    assert player.with_building(layout, None) is None
    given = {"entities": {}}
    assert player.with_building(layout, given) is given
    assert data["runs"][BASELINE]["scene"]["view"] == "schematic"
    assert "floor" not in data["art"]
    assert not partial_plan(model)
