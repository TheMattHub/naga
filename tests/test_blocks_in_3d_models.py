"""Blocks in 3D, Task 9: every bundled model is drawn in the editor's 3D view without a grey
box, without a tile or bumped block on top of another, and fast, built headless (no GPU) from
the rows the editor builds (`scene_inputs` -> `Scene3D.from_inputs`)."""
import time
from pathlib import Path

import pytest

import nagasim
from nagasim.core import schema
from nagasim.core.document import ModelDocument
from nagasim.scene import floorplace
from nagasim.scene.floorplace import Footprint
from nagasim.scene.gather import scene_inputs
from nagasim.scene.scene3d import Scene3D

MODELS = sorted((Path(nagasim.__file__).parent / "models").glob("*.json"))
# Ten times the local budget of 50 ms: a shared CI runner is several times slower.
PLACEMENT_BUDGET_S = 0.5


def _entities(scene, inputs):
    """(block, kind, footprint, placed) for every solid thing the view draws; `placed` is true
    when the model gives the block a floor place of its own."""
    out = []

    def add(row_name, kind, f, label=False):
        block = row_name.rsplit("#", 1)[0]
        placed = inputs.places.get(block) is not None and not label
        out.append((block, "label" if label else kind, f, placed))

    for t in scene.tiles:
        add(t.name, "tile", Footprint(t.name, t.x, t.z, t.w, t.d, t.yaw), bool(t.beside))
    for b in scene.belts:
        add(b.name, "belt", Footprint(b.name, b.x, b.z, b.length, b.width, b.yaw))
    belts = {b.name for b in scene.belts}
    for boxes in scene.kit_boxes.values():      # a typed piece's or transfer's chord boxes
        for b in boxes:
            if b.name not in belts:
                add(b.name, "kit", Footprint(b.name, b.x, b.z, b.length, b.width, b.yaw))
    for r in scene.robots:
        x, z = r.centre()
        add(r.name, "robot", Footprint(r.name, x, z, r.w, r.d, r.yaw))
    for a in scene.assets:
        add(a.name, "asset", Footprint(a.name, a.x, a.z, a.w, a.d, a.yaw))
    return out


def _allowed(a, b):
    """The controller's overlap rules: only deliberately placed things may overlap. A placed
    tile over a placed item stays on the floor there (D1432: no lift), the modeller's layout."""
    (ba, _, _, pa), (bb, _, _, pb) = a, b
    if ba == bb:
        return True             # a block's own tile, belt or mesh
    return pa and pb            # a label or bumped block never overlaps anything


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.stem)
def test_every_bundled_model_is_drawn_without_a_grey_box_or_an_overlap(path):
    document = ModelDocument(schema.load_layout(path))
    inputs = scene_inputs(document)
    start = time.perf_counter()
    scene = Scene3D.from_inputs(inputs, tiles=True)
    elapsed = time.perf_counter() - start
    assert elapsed < PLACEMENT_BUDGET_S, f"{path.stem}: placement took {elapsed:.2f} s"

    grey = [a.name for a in scene.assets if a.compact]
    assert not grey, f"{path.stem}: grey boxes for {grey}"

    # Every block is drawn: a tile (full, or a label beside its mesh) and its belt, robot or
    # mesh row, and a mover keeps its tile.
    names = set(document.blocks)
    assert set(scene.places) == names, f"{path.stem}: undrawn {sorted(names - set(scene.places))}"
    assert {t.name.rsplit("#", 1)[0] for t in scene.tiles} == names
    kinds = ([b.name.rsplit("#", 1)[0] for b in scene.belts] + [r.name for r in scene.robots]
             + [a.name for a in scene.assets])
    assert set(kinds) <= names

    things = _entities(scene, inputs)
    clashes = [f"{a[0]} ({a[1]}) / {b[0]} ({b[1]})"
               for i, a in enumerate(things) for b in things[i + 1:]
               if floorplace.overlaps(a[2], b[2]) and not _allowed(a, b)]
    assert not clashes, f"{path.stem}: overlapping {clashes[:5]}"


def test_there_are_70_bundled_models():
    assert len(MODELS) == 70
