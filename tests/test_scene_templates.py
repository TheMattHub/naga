"""The run template meshes in the engine (`nagasim.scene.templates`, engine 3D export phase 2,
Task 4): numpy primitives equal to pygfx's, and one `t<k>` node per template key under the null
provider, no product module."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nagasim.scene import provider as seam
from nagasim.scene import templates

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "nagasim" / "models" / "test_line.json"


# Leave the slot and the entry-point cache as they were: xdist orders tests freely.
pytestmark = pytest.mark.usefixtures("scene_provider_slot")


def test_cylinder_matches_pygfx():
    gfx = pytest.importorskip("pygfx")
    from nagasim.scene import scene3d

    for radius, height, sides in ((scene3d.TOKEN_RADIUS_M, 0.04, 20), (0.5, 1.0, 24)):
        geometry = gfx.cylinder_geometry(radius, radius, height, radial_segments=sides)
        want = (np.asarray(geometry.positions.data, np.float32),
                np.asarray(geometry.normals.data, np.float32),
                np.asarray(geometry.indices.data, np.uint32).reshape(-1, 3))
        got = templates.cylinder(radius, height, sides)
        for a, b in zip(got, want):
            assert a.dtype == b.dtype and np.array_equal(a, b)


def model_colours() -> set[str]:
    """Every entity colour of the bundled models, as the view resolves it and, when it is a hex
    or a CSS name, as written; the default palette's status colours and the template constants.
    Every theme's colours are `tests/test_scene_provider.py`'s (they are the product's)."""
    from nagasim.scene import runmaps, scene3d

    out = {scene3d.STACK_COLOR, scene3d.DEFAULT_COLOR, "#8F949A", *seam.DEFAULT_PALETTE.status.values()}
    for path in sorted((ROOT / "nagasim" / "models").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for row in data.get("entities") or []:
            if isinstance(row, dict) and isinstance(row.get("color"), str):
                out.add(runmaps.entity_color(row["color"]))
                if row["color"].startswith("#") or row["color"].islower():
                    out.add(row["color"])
    return out


def test_srgb_triple_matches_pygfx():
    gfx = pytest.importorskip("pygfx")
    colours = model_colours()
    assert any(not c.startswith("#") for c in colours)     # the CSS names are covered
    for colour in sorted(colours):
        assert templates.srgb_triple(colour) == tuple(float(v) for v in gfx.Color(colour).rgb), colour
    for colour in ("#abc", "#AbCdEf80", "#12345678"):
        assert templates.srgb_triple(colour) == tuple(float(v) for v in gfx.Color(colour).rgb), colour


def test_srgb_triple_refuses_an_unknown_name():
    with pytest.raises(ValueError, match=r"^The colour 'cornflower' is not a hex colour or a known name\.$"):
        templates.srgb_triple("cornflower")
    with pytest.raises(ValueError):
        templates.srgb_triple("#12")


_ALONE = r"""
import sys
from nagasim import experiments
from nagasim.core.document import ModelDocument
from nagasim.scene import templates
from nagasim.scene.motion import record_motion
from nagasim.scene.provider import NullProvider, set_provider

set_provider(NullProvider())            # None would fall back to an installed product
path = sys.argv[1]
trace, _results = experiments.record_run(path, seed=0)
document = ModelDocument.load(path)
start = float(document.simulation.get("warmup") or 0.0)
motion, sampler = record_motion(document, trace.events, start=start, length=60.0, rate=5, spu=1.0)
assert motion.templates, "no template"
assert not any(key[0] == "mesh" and key[1] is None for key in motion.templates), motion.templates
out = templates.Builder()
credits = set()
nodes = templates.template_nodes(out, sampler, list(motion.templates), templates.Plain(), credits)
assert [out.nodes[i]["name"] for i in nodes] == [f"t{k}" for k in range(len(motion.templates))]
assert all("mesh" in out.nodes[i] or out.nodes[i].get("children") for i in nodes)
assert credits == set(), credits
loaded = sorted(m for m in sys.modules if m.split(".")[0] in ("product", "PySide6", "pygfx", "wgpu"))
assert not loaded, f"product modules imported: {loaded[:5]}"
print("ok")
"""


@pytest.mark.slow       # a subprocess records the run: about 5 s
def test_template_nodes_engine_alone():
    """Under the null provider, in a fresh process so a product import cannot hide: one `t<k>`
    node per template of `test_line`'s motion, and no product module loaded."""
    out = subprocess.run([sys.executable, "-c", _ALONE, str(MODEL)],
                         capture_output=True, text=True, cwd=ROOT, timeout=300)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr[-1500:]


def test_null_provider_pad_fade_and_prop_path():
    null = seam.NullProvider()
    share, target = null.pad_fade()
    assert share == 0.6 and target == templates.srgb_triple("#8F949A")
    assert null.prop_mesh_path({"BOX": "box.glb"}, "BOX") is None
