"""D1502: `scene3d.pad_rooms` looks only at nearby shapes through a coarse grid, with the same rooms.

`tests/data/pad_rooms_fingerprint.json` holds every bundled model's pad rooms (and the bridge
line's), built as `View3D.reload` builds them and measured on the code before the grid (plan K1
Task 1, BASE bdf32f02). The grid is an index, not a rule: a room that moves means the index
missed a shape, so fix the index, never the file. Rewrite it only on a deliberate pad-rule change,
with `python tests/test_pad_rooms_index.py`, and say why in the commit.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ORACLE = Path(__file__).parent / "data" / "pad_rooms_fingerprint.json"


def _models() -> list[Path]:
    return (sorted((ROOT / "nagasim/models").glob("*.json"))
            + [ROOT / "docs/history/bridge-line-2026-11-25/bridge_line.json"])


def fingerprint() -> dict:
    from nagasim.core.document import ModelDocument
    from nagasim.scene.gather import scene_inputs
    from nagasim.scene import itemforms
    from nagasim.scene import scene3d

    out = {}
    for path in _models():
        document = ModelDocument.load(str(path))
        inputs = scene_inputs(document)
        scene = scene3d.Scene3D.from_inputs(inputs)
        layout = scene3d.queue_layouts(scene.footprints, document, inputs.graphics)
        pads = scene3d.document_pads(document, scene, layout, itemforms.item_forms(document))
        out[path.relative_to(ROOT).as_posix()] = sorted(
            [block, *(round(float(v), 6) for v in room)] for block, room in pads.items())
    return out


def test_pad_rooms_are_the_fingerprint():
    pytest.importorskip("product", reason="the oracle holds the product's library meshes")
    assert fingerprint() == json.loads(ORACLE.read_text(encoding="utf-8"))


def _grid(n: int):
    """The C2 probe's floor: *n* blocks 3 m apart in a square, each a 1.6 x 0.8 m footprint
    beside its anchor, every row stepping -x."""
    from nagasim.scene import floorplace

    side = int(math.sqrt(n))
    layout = {f"m{i}": (float(i % side) * 3.0, float(i // side) * 3.0, -1.0, 0.0) for i in range(n)}
    spots = {k: floorplace.Footprint(k, x + 0.8, z, 1.6, 0.8, 0.0)
             for k, (x, z, _a, _b) in layout.items()}
    return layout, spots


@pytest.mark.perf
@pytest.mark.slow
def test_pad_rooms_scale_near_linearly():
    """1,396 ms at 1,000 blocks and 5,526 ms at 2,000 before the grid (quiet CPU, 2026-11-26):
    each block scanned every shape and every other pad. With the grid and the lane's circle
    test, 88 ms and 175 ms. The best of three runs counts."""
    import time
    from nagasim.scene import scene3d

    def best(n):
        layout, spots = _grid(n)
        times = []
        for _ in range(3):
            started = time.perf_counter()
            scene3d.pad_rooms(layout, spots)
            times.append(time.perf_counter() - started)
        return min(times)

    one, two = best(1000), best(2000)
    assert one < 0.2, one
    assert two < 2.6 * one, (one, two)


if __name__ == "__main__":       # rewrite the oracle on purpose (see the module docstring)
    ORACLE.write_text(json.dumps(fingerprint(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    sys.exit(0)


def test_a_shape_at_no_place_is_left_out_not_an_error():
    """Checkpoint M4: a footprint with a NaN or infinite coordinate enters no lane, as at BASE."""
    import math

    from nagasim.scene import floorplace
    from nagasim.scene import scene3d

    footprints = {"a": floorplace.Footprint("a", 0.0, 0.0, 2.0, 1.0, 0.0)}
    layout = {"a": scene3d.queue_anchor(footprints["a"], "left")}
    clean = scene3d.pad_rooms(layout, footprints)
    for bad in (math.nan, math.inf):
        footprints["b"] = floorplace.Footprint("b", bad, 0.0, 2.0, 1.0, 0.0)
        assert scene3d.pad_rooms({**layout}, footprints) == clean
