"""The animated `.glb` of a recorded run (`nagasim.scene.animated`, engine 3D export phase 2, Task 6),
under the null provider: structure, `extras`, the no-motion and empty-window rules, the size cap,
the floor plan and the posed rig parts. No product module, but for the one test that the
product's provider confines no outside plan (skipped without it)."""
from __future__ import annotations

import contextlib
import json
import logging
import shutil
import struct
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import provider_slot

from nagasim.scene import animated
from nagasim.scene import gltf_anim as ga
from nagasim.scene import provider as seam
from nagasim.scene import scene_export
from nagasim.scene.glb import split_glb

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "nagasim" / "models"
TEST_LINE = MODELS / "test_line.json"
PICK = MODELS / "pick_and_place_line.json"
FLOOR_MODEL = ROOT / "tests" / "data" / "scene_move_floor" / "floor_plan_flow.json"
CLOCK = {"unit", "start", "end", "warmup", "seconds_per_unit", "rate"}


@contextlib.contextmanager
def _null():
    with provider_slot():       # the module-scoped fixtures below cannot take `scene_provider_slot`
        seam.set_provider(seam.NullProvider())
        yield


@pytest.fixture(autouse=True)
def _engine_alone(scene_provider_slot):
    """Every test under the null provider; the slot left as it was (xdist orders tests freely)."""
    scene_provider_slot.set_provider(scene_provider_slot.NullProvider())


def _record(model: Path):
    from nagasim import experiments
    from nagasim.core.document import ModelDocument

    trace, _results = experiments.record_run(str(model), seed=0)
    return trace, ModelDocument.load(str(model))


@pytest.fixture(scope="module")
def line(tmp_path_factory):
    """`test_line`'s run and its animated file over the default window."""
    with _null():
        trace, document = _record(TEST_LINE)
        path = animated.write_animated(document, trace.events, tmp_path_factory.mktemp("line") / "line.glb")
        yield SimpleNamespace(trace=trace, document=document, glb=path.read_bytes())


@pytest.fixture(scope="module")
def pick():
    with _null():
        yield _record(PICK)


def _nagasim(glb: bytes) -> dict:
    return split_glb(glb)[0]["scenes"][0]["extras"]["nagasim"]


def _read(doc, binary, index, dtype, width):
    acc = doc["accessors"][index]
    view = doc["bufferViews"][acc["bufferView"]]
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    data = np.frombuffer(binary[start:start + acc["count"] * width * np.dtype(dtype).itemsize], dtype)
    return data.reshape(-1, width) if width > 1 else data


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _strings(k)
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


@pytest.mark.slow       # the module's recording and file take about 5 s
def test_structure(line):
    from nagasim.scene.motion import record_motion

    doc, binary = split_glb(line.glb)
    nodes = doc["nodes"]
    anim = doc["animations"][0]
    assert anim["channels"] and all(0 <= ch["target"]["node"] < len(nodes) for ch in anim["channels"])
    for sampler in anim["samplers"]:
        times = _read(doc, binary, sampler["input"], np.float32, 1)
        assert times.size and np.all(np.diff(times) > 0)
    assert ga.check_graph(line.glb) == ""

    extras = _nagasim(line.glb)
    assert set(extras) == {"format", "title", "clock", "kpis", "states", "fills"}
    assert extras["format"] == animated.FORMAT == "nagasim-scene/1"
    clock = extras["clock"]
    assert set(clock) == CLOCK and clock["rate"] == 10 and clock["unit"] == "seconds"
    assert clock["start"] == clock["warmup"] == float(line.document.simulation["warmup"])
    assert [k["name"] for k in extras["kpis"]] == ["wip", "created", "completed"]
    assert all(set(k) == {"name", "unit", "times", "values"} for k in extras["kpis"])
    assert extras["states"] and all(set(v) == {"times", "states"} for v in extras["states"].values())
    assert all(set(v) == {"times", "permille"} for v in extras["fills"].values())
    every = list(_strings(extras)) + [s for n in nodes for s in _strings(n.get("extras", {}))]
    assert every and all(s.isprintable() and len(s) <= 120 for s in every)

    # Each id's departure (shown, then not), from the motion itself, is a STEP scale key to 0 on
    # an item node at that sample's time.
    motion, _sampler = record_motion(line.document, line.trace.events, start=clock["start"],
                                     length=clock["end"] - clock["start"], rate=clock["rate"], spu=1.0)
    rows = motion.rows
    departures = {k for k in range(1, len(rows)) for rid in rows[k - 1] if rid not in rows[k]}
    assert departures
    zeros = set()
    items = {i for i, n in enumerate(nodes) if n.get("extras", {}).get("kind") == "item"}
    for ch in anim["channels"]:
        if ch["target"]["node"] in items and ch["target"]["path"] == "scale":
            sampler = anim["samplers"][ch["sampler"]]
            assert sampler["interpolation"] == "STEP"
            times = _read(doc, binary, sampler["input"], np.float32, 1)
            values = _read(doc, binary, sampler["output"], np.float32, 3)
            zeros |= {int(round(float(t) * clock["rate"])) for t, v in zip(times, values) if not v.any()}
    assert departures <= zeros, sorted(departures - zeros)[:5]


@pytest.mark.slow
def test_kpis_are_the_recorded_runs_own(line):
    from nagasim.core.playback import Timeline, kpi_snapshot

    extras = _nagasim(line.glb)
    want = kpi_snapshot(Timeline(line.trace.events, view=""), extras["clock"]["end"])
    kpis = {k["name"]: k for k in extras["kpis"]}
    for name in ("completed", "created", "wip"):
        assert kpis[name]["values"][-1] == want[name]
        assert all(a != b for a, b in zip(kpis[name]["values"], kpis[name]["values"][1:]))
    assert kpis["completed"]["values"][-1] > kpis["completed"]["values"][0]


@pytest.mark.slow
def test_engine_alone_library_model_animates_tiles(line):
    doc, _binary = split_glb(line.glb)
    nodes = doc["nodes"]
    kinds = [n["extras"]["kind"] for n in nodes if "extras" in n]
    assert "mesh" not in kinds and {"tile", "item"} <= set(kinds)
    holder = next(n for n in nodes if n.get("name") == "templates")
    assert nodes.index(holder) not in doc["scenes"][0]["nodes"]
    # A one-mesh template (a box, disc or item), not a fleet mesh's `t<k>` with part children.
    solid = {nodes[t]["mesh"] for t in holder["children"]
             if "mesh" in nodes[t] and not nodes[t].get("children")}

    def meshes(i):
        node = nodes[i]
        own = [node["mesh"]] if "mesh" in node else []
        return own + [m for c in node.get("children", []) for m in meshes(c)]

    vehicles = [i for i, n in enumerate(nodes) if n.get("extras", {}).get("form") == "vehicle"]
    assert vehicles                         # test_line's fleets draw as boxes engine-alone
    for i in vehicles:
        assert meshes(i) and set(meshes(i)) <= solid


@pytest.mark.slow
def test_no_motion_writes_the_scene_alone(line, tmp_path, caplog):
    from nagasim.core.document import ModelDocument

    layout = line.document.to_layout()
    want = scene_export.write_scene(ModelDocument(layout), tmp_path / "scene.glb").read_bytes()
    scene_export.write_export(None, tmp_path / "none.glb", layout=layout, trace=None)
    assert (tmp_path / "none.glb").read_bytes() == want
    # A window of the trace in which nothing appears or moves: test_line creates its first
    # entity at 750 s, and its fleets stand unseen until then.
    assert min(e.t for e in line.trace.events if e.kind == "entity_created") > 600
    with caplog.at_level(logging.WARNING, logger="nagasim.scene.animated"):
        scene_export.write_export(None, tmp_path / "still.glb", layout=layout, trace=line.trace,
                                  window=(0.0, 600.0))
    assert (tmp_path / "still.glb").read_bytes() == want
    assert any("scene alone" in r.getMessage() for r in caplog.records)
    # With a notes list (an agent tool's), the sentence goes there and not to the log.
    caplog.clear()
    notes: list[str] = []
    with caplog.at_level(logging.WARNING, logger="nagasim.scene.animated"):
        animated.write_animated(line.document, line.trace.events, tmp_path / "noted.glb",
                                window=(0.0, 600.0), notes=notes)
    assert len(notes) == 1 and "scene alone" in notes[0] and not caplog.records


@pytest.mark.slow
def test_a_colour_the_file_cannot_hold_is_one_sentence(line, tmp_path, monkeypatch):
    """A colour no reader knows (a raw CSS name past validation) is a ValueError of one sentence,
    which `naga run --export` prints, never another exception's traceback."""
    from nagasim.scene.frames3d import ViewSampler

    monkeypatch.setattr(ViewSampler, "color", lambda self, e_type: "yellow")
    with pytest.raises(ValueError) as refused:
        animated.write_animated(line.document, line.trace.events, tmp_path / "c.glb",
                                window=(3600.0, 3610.0))
    assert str(refused.value) == "The colour 'yellow' is not a hex colour or a known name."
    assert not (tmp_path / "c.glb").exists()


def test_extras_keep_changes_only():
    """States and fills per block, KPIs per name: the first sample and each change, fills in
    permille; a block missing from a sample is skipped, not a change."""
    class Timeline:
        def created_until(self, t):
            return int(t >= 1.0) + int(t >= 2.0)

        def disposed_until(self, t):
            return int(t >= 2.0)

    motion = SimpleNamespace(times=[0.0, 1.0, 2.0, 3.0],
                             block_states=[{"A": "idle"}, {"A": "busy"}, {"A": "busy", "B": "down"},
                                           {"A": "idle"}],
                             block_fills=[{"T": 0.25}, {"T": 0.25}, {"T": 0.5}, {"T": None}])
    meta = {"title": "t\x07", "unit": "seconds", "warmup": 0.0, "spu": 1.0}
    out = animated._extras(motion, SimpleNamespace(timeline=Timeline()), 10, meta)
    assert out["states"] == {"A": {"times": [0.0, 1.0, 3.0], "states": ["idle", "busy", "idle"]},
                             "B": {"times": [2.0], "states": ["down"]}}
    assert out["fills"] == {"T": {"times": [0.0, 2.0], "permille": [250, 500]}}
    kpis = {k["name"]: (k["times"], k["values"]) for k in out["kpis"]}
    assert kpis == {"wip": ([0.0, 1.0], [0, 1]), "created": ([0.0, 1.0, 2.0], [0, 1, 2]),
                    "completed": ([0.0, 2.0], [0, 1])}
    assert out["title"] == "t?" and out["clock"]["start"] == 0.0 and out["clock"]["end"] == 3.0

    # Two names `_text` makes equal keep a key each.
    motion.block_states = [{"X\x07": "idle", "X\x08": "busy"}] * 4
    motion.block_fills = [{"Y" * 130 + "a": 0.1, "Y" * 130 + "b": 0.2}] * 4
    out = animated._extras(motion, SimpleNamespace(timeline=Timeline()), 10, meta)
    assert out["states"] == {"X?": {"times": [0.0], "states": ["idle"]},
                             "X? (2)": {"times": [0.0], "states": ["busy"]}}
    assert sorted(v["permille"][0] for v in out["fills"].values()) == [100, 200]
    assert len(out["fills"]) == 2 and all(len(k) <= 120 for k in out["fills"])


def test_empty_window_is_refused_in_one_sentence(tmp_path):
    from nagasim.core.document import ModelDocument

    document = ModelDocument.load(str(TEST_LINE))      # warm-up 3600 s
    events = [SimpleNamespace(t=7200.0)]
    cases = (((5, 5), events), ((9, 5), events), (None, [SimpleNamespace(t=100.0)]),
             ((8000.0, None), events))     # the CLI's `--from` alone
    for window, events_ in cases:
        with pytest.raises(ValueError) as refused:
            animated.write_animated(document, events_, tmp_path / "x.glb", window=window)
        text = str(refused.value)
        assert text.endswith(".") and ". " not in text and "\n" not in text, text
    assert not (tmp_path / "x.glb").exists()


@pytest.mark.slow       # pick_and_place_line's recording and three writes: about 30 s
def test_over_cap_shortens_and_says_so(pick, tmp_path, monkeypatch, caplog):
    trace, document = pick
    window = (0.0, 30.0)
    statics = []
    real = animated._build

    def kept(*args):
        glb, static = real(*args)
        statics.append(static)
        return glb, static

    monkeypatch.setattr(animated, "_build", kept)
    full = animated.write_animated(document, trace.events, tmp_path / "full.glb", window=window)
    size = full.stat().st_size
    full_clock = _nagasim(full.read_bytes())["clock"]
    assert full_clock["rate"] == 10 and statics[0] < size
    # Over the cap, but with room for the scene (else it is written without motion, M10).
    monkeypatch.setattr(animated, "MAX_EXPORT_BYTES", (statics[0] + size) // 2)
    notes: list[str] = []
    with caplog.at_level(logging.WARNING, logger="nagasim.scene.animated"):
        cut = animated.write_animated(document, trace.events, tmp_path / "cut.glb", window=window,
                                      notes=notes)
    assert cut.stat().st_size <= animated.MAX_EXPORT_BYTES
    clock = _nagasim(cut.read_bytes())["clock"]
    assert clock["rate"] == 5 or clock["end"] < full_clock["end"]
    assert not caplog.records and len(notes) == 1
    said = notes[0]
    assert "over" in said
    if clock["rate"] == 5:
        assert "5 samples a model second" in said
    if clock["end"] < full_clock["end"]:
        assert "the window's first" in said


def _png(width: int, height: int) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    raw = b"".join(b"\0" + b"\x80\x40\x20" * width for _ in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def test_floor_plan_png_is_embedded(tmp_path):
    layout = json.loads(FLOOR_MODEL.read_text(encoding="utf-8"))
    png = _png(4, 4)
    (tmp_path / "plan.png").write_bytes(png)
    (tmp_path / "plan.bmp").write_bytes(b"BM" + b"\0" * 60)
    shutil.copy(FLOOR_MODEL, tmp_path / "png.json")
    layout["background"]["path"] = "plan.bmp"
    (tmp_path / "bmp.json").write_text(json.dumps(layout), encoding="utf-8")
    trace, document = _record(tmp_path / "png.json")
    doc, binary = split_glb(animated.write_animated(document, trace.events, tmp_path / "png.glb",
                                                    window=(0.0, 2.0)).read_bytes())
    assert len(doc["images"]) == 1 and doc["images"][0]["mimeType"] == "image/png"
    view = doc["bufferViews"][doc["images"][0]["bufferView"]]
    assert binary[view["byteOffset"]:view["byteOffset"] + view["byteLength"]] == png
    floor = next(n for n in doc["nodes"] if n.get("name") == "floor")
    prim = doc["meshes"][floor["mesh"]]["primitives"][0]
    uv = _read(doc, binary, prim["attributes"]["TEXCOORD_0"], np.float32, 2)
    assert sorted(map(tuple, uv.round(6).tolist())) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert "baseColorTexture" in doc["materials"][prim["material"]]["pbrMetallicRoughness"]
    assert ga.check_graph(animated.write_animated(document, trace.events, tmp_path / "again.glb",
                                                  window=(0.0, 2.0)).read_bytes()) == ""

    trace, document = _record(tmp_path / "bmp.json")
    doc, _binary = split_glb(animated.write_animated(document, trace.events, tmp_path / "bmp.glb",
                                                     window=(0.0, 2.0)).read_bytes())
    assert "images" not in doc and "extras" in doc["scenes"][0]


def test_floor_plan_outside_the_model_folder_is_not_read(tmp_path):
    """The model names the plan's path, so the read is confined to the model's folder (as
    `player.background_from_disk`): an absolute path out of it, or a model with no folder,
    embeds nothing and raises nothing; a relative path inside it still embeds."""
    from nagasim.core.document import ModelDocument

    model, outside = tmp_path / "model", tmp_path / "outside"
    model.mkdir()
    outside.mkdir()
    (outside / "secret.png").write_bytes(_png(4, 4))
    layout = json.loads(FLOOR_MODEL.read_text(encoding="utf-8"))
    layout["background"]["path"] = str(outside / "secret.png")
    (model / "out.json").write_text(json.dumps(layout), encoding="utf-8")
    trace, document = _record(model / "out.json")
    glb = animated.write_animated(document, trace.events, tmp_path / "out.glb", window=(0.0, 2.0))
    doc, binary = split_glb(glb.read_bytes())
    assert "images" not in doc and "extras" in doc["scenes"][0]
    # Nor does the outside plan size the ground (checkpoint I4): the floor quad is the one the
    # model draws with no plan at all.
    plain = dict(layout)
    del plain["background"]
    (model / "plain.json").write_text(json.dumps(plain), encoding="utf-8")
    doc0, binary0 = split_glb(animated.write_animated(ModelDocument.load(str(model / "plain.json")),
                                                      trace.events, tmp_path / "plain.glb",
                                                      window=(0.0, 2.0)).read_bytes())

    def floor_quad(doc, binary):
        floor = next(n for n in doc["nodes"] if n.get("name") == "floor")
        prim = doc["meshes"][floor["mesh"]]["primitives"][0]
        return _read(doc, binary, prim["attributes"]["POSITION"], np.float32, 3).tolist()

    assert floor_quad(doc, binary) == floor_quad(doc0, binary0)

    (model / "plan.png").write_bytes(_png(4, 4))
    layout["background"]["path"] = "plan.png"
    loose = ModelDocument(layout)           # no path: no folder to confine to
    assert loose.path is None
    doc, _binary = split_glb(animated.write_animated(loose, trace.events, tmp_path / "loose.glb",
                                                     window=(0.0, 2.0)).read_bytes())
    assert "images" not in doc


def _floor_quads(tmp_path, prov):
    """The floor quads of the animated file under *prov*, for a 40 x 30 plan outside the model's
    folder, the same plan inside it, and no plan at all (final review I1)."""
    from nagasim.core.document import ModelDocument

    model, outside = tmp_path / "model", tmp_path / "outside"
    model.mkdir()
    outside.mkdir()
    for folder in (model, outside):
        (folder / "plan.png").write_bytes(_png(40, 30))
    layout = json.loads(FLOOR_MODEL.read_text(encoding="utf-8"))
    plain = {k: v for k, v in layout.items() if k != "background"}
    (model / "plain.json").write_text(json.dumps(plain), encoding="utf-8")
    for name, plan in (("out", str(outside / "plan.png")), ("in", "plan.png")):
        layout["background"]["path"] = plan
        (model / f"{name}.json").write_text(json.dumps(layout), encoding="utf-8")
    trace, _ = _record(model / "plain.json")
    seam.set_provider(prov)
    quads = {}
    for name in ("out", "in", "plain"):
        glb = animated.write_animated(ModelDocument.load(str(model / f"{name}.json")), trace.events,
                                      tmp_path / f"{name}.glb", window=(0.0, 2.0))
        doc, binary = split_glb(glb.read_bytes())
        floor = next(n for n in doc["nodes"] if n.get("name") == "floor")
        prim = doc["meshes"][floor["mesh"]]["primitives"][0]
        quads[name] = _read(doc, binary, prim["attributes"]["POSITION"], np.float32, 3).tolist()
    return quads, ModelDocument.load(str(model / "out.json"))


def test_an_outside_plan_is_never_asked_of_any_provider(tmp_path):
    """I1: the export's sampler confines the plan itself, so a provider that would size any plan
    (as the product's does, D1592) is not even asked for one outside the model's folder."""
    asked = []

    class Sized(seam.NullProvider):
        def floor_size(self, document):
            asked.append(document.background["path"])
            return (40, 30)

    quads, _outside = _floor_quads(tmp_path, Sized())
    assert quads["out"] == quads["plain"] != quads["in"]
    assert asked and all(path == "plan.png" for path in asked), asked


def test_an_outside_plan_does_not_size_the_floor_under_the_product(tmp_path):
    """I1 with the product installed: its provider still sizes any local plan for the view, the
    page and the films (D1592, unchanged), but the engine's export never hands it one outside the
    model's folder; a plan inside it still sizes the floor."""
    product = pytest.importorskip("product.scene.provider").ProductProvider()
    quads, outside = _floor_quads(tmp_path, product)
    assert product.floor_size(outside) == (40, 30)
    assert quads["out"] == quads["plain"] != quads["in"]


def test_one_sample_over_the_cap_names_the_cause(tmp_path, monkeypatch):
    trace, document = _record(FLOOR_MODEL)
    meta = {"title": "", "unit": "minutes", "warmup": 0.0, "spu": 60.0}
    _glb, static = animated._build(document, trace.events, 0.0, 0.5, 10, meta)
    monkeypatch.setattr(animated, "MAX_EXPORT_BYTES", static + 1)   # the scene fits, no motion does
    with pytest.raises(ValueError, match=r"^Even one sample of the run makes the file over the "
                                         rf"{static + 1:,}-byte cap, so no motion fits in it\.$"):
        animated.write_animated(document, trace.events, tmp_path / "tiny.glb", window=(0.0, 0.5))
    assert not (tmp_path / "tiny.glb").exists()


@pytest.mark.slow       # pick_and_place_line's recording and a sweep: about 20 s
def test_rig_parts_are_posed(pick, tmp_path, caplog):
    from nagasim.scene.motion import record_motion

    trace, document = pick
    with caplog.at_level(logging.INFO, logger="nagasim.scene.animated"):
        glb = animated.write_animated(document, trace.events, tmp_path / "rig.glb",
                                      window=(0.0, 20.0)).read_bytes()
    assert not any("no node to pose" in r.getMessage() for r in caplog.records)
    motion, _sampler = record_motion(document, trace.events, start=0.0, length=20.0, rate=10, spu=1.0)
    assert motion.rigs
    names = {i: name for name, i in motion.block_at.items()}
    doc, _binary = split_glb(glb)
    by_name = {n.get("name"): i for i, n in enumerate(doc["nodes"])}
    driven = {ch["target"]["node"] for ch in doc["animations"][0]["channels"]}
    for index, count in motion.rigs:
        for j in range(count):
            pose = by_name.get(f"pose:{names[index]}:{j}")
            assert pose is not None and pose in driven, (names[index], j)
            assert "matrix" not in doc["nodes"][pose]
            assert "matrix" in doc["nodes"][doc["nodes"][pose]["children"][0]]


def test_the_runs_own_warmup_starts_the_window(tmp_path, monkeypatch):
    """A run's warm-up (`naga run --warmup`, #1760) replaces the model's: the default window
    starts at its end and the clock states it."""
    trace, document = _record(FLOOR_MODEL)
    assert not document.simulation.get("warmup")
    monkeypatch.setattr(animated, "LOOP_MINUTES", 0.05)     # 3 real seconds: a short build
    clock = _nagasim(animated.write_animated(document, trace.events, tmp_path / "w.glb",
                                             warmup=5.0).read_bytes())["clock"]
    assert clock["start"] == clock["warmup"] == 5.0
    # The exporter's writer reads it from the results, as the player does (`player._warmup`).
    out = scene_export.write_export(SimpleNamespace(_warmup=4.0), tmp_path / "r.glb",
                                    layout=document.to_layout(), trace=trace)
    clock = _nagasim(out.read_bytes())["clock"]
    assert clock["start"] == clock["warmup"] == 4.0


def test_write_with_model_path_embeds_its_plan(tmp_path):
    """The exporter's writer, and `write_animated` itself, resolve the floor plan from the model's
    folder when given the model's path; without it the file embeds no plan."""
    from nagasim.core.document import ModelDocument

    trace, _document = _record(FLOOR_MODEL)
    layout = json.loads(FLOOR_MODEL.read_text(encoding="utf-8"))
    document = ModelDocument(layout)
    document.path = FLOOR_MODEL
    direct = animated.write_animated(document, trace.events, tmp_path / "d.glb", window=(0.0, 2.0))
    assert len(split_glb(direct.read_bytes())[0]["images"]) == 1
    for model_path, images in ((FLOOR_MODEL, 1), (None, 0)):
        out = scene_export.write_export(None, tmp_path / "w.glb", layout=layout, trace=trace,
                                        window=(0.0, 2.0), model_path=model_path)
        doc, _binary = split_glb(out.read_bytes())
        assert len(doc.get("images", [])) == images, model_path
    # The page's title rule (`player.page_title`, checkpoint M8): the model's info.title here.
    assert _nagasim(out.read_bytes())["title"] == layout["info"]["title"] != ""


def test_a_layer_hidden_in_the_view_still_animates(tmp_path):
    """The file is data, as `write_scene`'s is: it holds every block and item whatever the
    model's `view.layers` hide (checkpoint I1), so a hidden kind or user layer changes no row."""
    from nagasim.core.document import ModelDocument
    from nagasim.scene.motion import record_motion

    trace, document = _record(FLOOR_MODEL)
    layout = json.loads(FLOOR_MODEL.read_text(encoding="utf-8"))
    next(b for b in layout["blocks"] if b["name"] == "delay_1")["layer"] = "Flow logic"
    layout["view"] = {"layers": {"items": False, "Flow logic": False}}
    hidden = ModelDocument(layout)
    hidden.path = FLOOR_MODEL

    def rows(doc):
        return record_motion(doc, trace.events, start=0.0, length=2.0, rate=10, spu=60.0)[0].rows

    want = rows(document)
    assert any(want) and rows(hidden) == want
    doc, _binary = split_glb(animated.write_animated(hidden, trace.events, tmp_path / "h.glb",
                                                     window=(0.0, 2.0)).read_bytes())
    tags = [n.get("extras", {}) for n in doc["nodes"]]
    assert any(t.get("kind") == "item" for t in tags)
    assert any(t.get("block") == "delay_1" for t in tags)


def test_a_long_window_is_cut_before_the_first_build(tmp_path, monkeypatch):
    """A caller's window longer than the page's longest loop is cut to it before any build
    (checkpoint I3), with a sentence of its own, not the size cap's."""
    trace, document = _record(FLOOR_MODEL)          # minutes: 0.05 min is 3 real seconds
    monkeypatch.setattr(animated, "LOOP_RANGE", (1.0, 0.05))
    notes: list[str] = []
    glb = animated.write_animated(document, trace.events, tmp_path / "long.glb",
                                  window=(0.0, 100.0), notes=notes)
    clock = _nagasim(glb.read_bytes())["clock"]
    assert clock["start"] == 0.0 and clock["end"] == pytest.approx(0.05)
    assert notes == ["The window was longer than 0.05 minutes of real time, so the file plays its "
                     "first 0.05 minutes."]


def _plan_model(tmp_path) -> Path:
    shutil.copy(FLOOR_MODEL, tmp_path / "m.json")
    (tmp_path / "plan.png").write_bytes(_png(4, 4))
    return tmp_path / "m.json"


def test_a_root_named_floor_does_not_take_the_plan(tmp_path, monkeypatch):
    """A block named "floor" (an asset's or robot's root, which comes first and has no mesh)
    leaves the plan on the scene's own floor, the last node (checkpoint M1)."""
    real = animated.scene_nodes

    def with_a_floor_block(scene, blobs):
        nodes, meshes, credits = real(scene, blobs)
        shifted = [{**n, "children": [c + 1 for c in n["children"]]} if "children" in n else n
                   for n in nodes]
        return [{"name": "floor", "children": []}] + shifted, meshes, credits

    monkeypatch.setattr(animated, "scene_nodes", with_a_floor_block)
    trace, document = _record(_plan_model(tmp_path))
    doc, _binary = split_glb(animated.write_animated(document, trace.events, tmp_path / "f.glb",
                                                     window=(0.0, 2.0)).read_bytes())
    assert len(doc["images"]) == 1
    floors = [n for n in doc["nodes"] if n.get("name") == "floor"]
    assert len(floors) == 2 and "mesh" not in floors[0]
    prim = doc["meshes"][floors[1]["mesh"]]["primitives"][0]
    assert "TEXCOORD_0" in prim["attributes"]


def test_a_robot_named_like_a_kit_piece_is_its_own_block():
    """A block's own name wins over the `kit:` prefix (checkpoint M2)."""
    scene = SimpleNamespace(robots=[SimpleNamespace(name="kit:arm")], assets=[])
    document = SimpleNamespace(blocks={"kit:arm": SimpleNamespace(type="ROBOT")})
    nodes = [{"name": "kit:arm"}, {"name": "kit:belt:3"}]
    animated._tag_blocks(document, nodes, [0, 1], scene)
    assert nodes[0]["extras"] == {"block": "kit:arm", "type": "ROBOT", "kind": "robot"}
    assert nodes[1]["extras"]["kind"] == "belt" and nodes[1]["extras"]["block"] == "belt"


def test_a_scene_over_the_cap_alone_is_written_without_motion(tmp_path, monkeypatch):
    """When the scene and templates alone are over the cap, no shortening can help: the file is
    `write_scene`'s after one build, and says so (checkpoint M10)."""
    trace, document = _record(FLOOR_MODEL)
    builds = []
    real = animated._build

    def counted(*args, **kwargs):
        builds.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(animated, "_build", counted)
    monkeypatch.setattr(animated, "MAX_EXPORT_BYTES", 1000)
    notes: list[str] = []
    out = animated.write_animated(document, trace.events, tmp_path / "s.glb", window=(0.0, 0.5),
                                  notes=notes)
    want = scene_export.write_scene(document, tmp_path / "want.glb").read_bytes()
    assert out.read_bytes() == want and len(builds) == 1
    assert notes == ["The scene alone is over the 1,000-byte cap, so the file holds no motion."]


def test_a_relative_model_path_still_finds_its_plan(tmp_path, monkeypatch):
    """CR1: `ModelDocument.load` keeps the path as given, so a model loaded as `sub/m.json`
    names its plan inside `sub/`; the plan and the folder are both resolved before the confinement,
    which still refuses a plan outside the folder."""
    from nagasim.core.document import ModelDocument

    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "plan.png").write_bytes(_png(4, 4))
    (tmp_path / "secret.png").write_bytes(_png(4, 4))
    layout = json.loads(FLOOR_MODEL.read_text(encoding="utf-8"))
    layout["background"]["path"] = "plan.png"
    (sub / "model.json").write_text(json.dumps(layout), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    document = ModelDocument.load("sub/model.json")
    assert not document.path.is_absolute()
    assert seam.provider().floor_size(document) == (4, 4)
    trace, _ = _record(Path("sub/model.json"))
    doc, _binary = split_glb(animated.write_animated(document, trace.events, tmp_path / "r.glb",
                                                     window=(0.0, 2.0)).read_bytes())
    assert len(doc["images"]) == 1
    layout["background"]["path"] = "../secret.png"      # outside the model's folder: refused
    (sub / "out.json").write_text(json.dumps(layout), encoding="utf-8")
    outside = ModelDocument.load("sub/out.json")
    assert seam.provider().floor_size(outside) is None
    doc, _binary = split_glb(animated.write_animated(outside, trace.events, tmp_path / "o.glb",
                                                     window=(0.0, 2.0)).read_bytes())
    assert "images" not in doc


def test_a_unc_plan_is_refused_before_any_io(tmp_path, monkeypatch):
    """C1: a model naming `\\\\host\\share\\plan.png` must not make the engine touch the share (a
    stat or `resolve()` is already an SMB connection): the refusal comes before any I/O, in the
    provider's `floor_size` and in the animated writer's plan read."""
    import ntpath
    import os

    from nagasim.core.document import ModelDocument

    layout = json.loads(FLOOR_MODEL.read_text(encoding="utf-8"))
    layout["background"]["path"] = r"\\host\share\plan.png"
    (tmp_path / "unc.json").write_text(json.dumps(layout), encoding="utf-8")
    trace, _ = _record(FLOOR_MODEL)
    document = ModelDocument.load(str(tmp_path / "unc.json"))
    touched = []

    def spy(real):
        def wrapper(path, *args, **kwargs):
            if "host" in str(path):
                touched.append((real.__name__, str(path)))
            return real(path, *args, **kwargs)
        return wrapper

    for owner, name in ((os, "stat"), (os, "lstat"), (os, "open"), (ntpath, "_getfinalpathname"),
                        (ntpath, "realpath")):     # `_getfullpathname` is string-only: abspath uses it
        if hasattr(owner, name):
            monkeypatch.setattr(owner, name, spy(getattr(owner, name)))
    assert seam.provider().floor_size(document) is None
    doc, _binary = split_glb(animated.write_animated(document, trace.events, tmp_path / "u.glb",
                                                     window=(0.0, 2.0)).read_bytes())
    assert "images" not in doc
    assert touched == [], touched
