"""The engine's scene seam (`nagasim.scene.provider`) alone: the null default, the slot and the
entry-point resolution (D2093). It imports no product module, so the engine wheel ships it; the
product's side is `tests/test_scene_provider.py`. The boundary itself (no `nagasim/scene` module
imports the product, lazily or not) is `tests/test_packaging.py`'s walk."""
from __future__ import annotations

import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nagasim.scene import provider as seam

PNG = b"\x89PNG\r\n\x1a\n" + b"\0\0\0\rIHDR" + struct.pack(">II", 640, 480) + b"\0" * 9


def _jpeg(frame: int, w: int, h: int) -> bytes:
    """A JPEG header: SOI, an APP0 segment to skip, then a frame of type *frame* (0xC0/0xC2)."""
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\0" + b"\0" * 9
    return b"\xff\xd8" + app0 + bytes((0xFF, frame)) + struct.pack(">HBHH", 11, 8, h, w) + b"\0" * 6


# Leave the slot and the entry-point cache as they were: xdist orders tests freely.
pytestmark = pytest.mark.usefixtures("scene_provider_slot")


def _document(tmp_path: Path, name: str, data: bytes):
    """A stub model in *tmp_path* (its `path`, the folder a plan is confined to) whose plan
    *name* holds *data*."""
    path = tmp_path / name
    path.write_bytes(data)
    return SimpleNamespace(background={"image": name}, background_abs_path=lambda: path,
                           path=tmp_path / "model.json")


class Found(seam.NullProvider):
    """Stands in for an installed product's provider class."""


def fake_entry_points(monkeypatch, target, name="provider"):
    """Replace the installed entry points with one in `nagasim.scene` named *name* whose load
    gives *target* (or raises it); returns the list each load appends to."""
    loaded = []

    class EntryPoint:
        def __init__(self):
            self.name, self.value, self.group = name, "fake:Provider", "nagasim.scene"

        def load(self):
            loaded.append(1)
            if isinstance(target, Exception):
                raise target
            return target

    class EntryPoints(list):
        def select(self, group):
            return [ep for ep in self if ep.group == group]

    monkeypatch.setattr(seam.importlib.metadata, "entry_points", lambda: EntryPoints([EntryPoint()]))
    monkeypatch.delenv("NAGASIM_NO_PLUGINS", raising=False)
    seam._found = None
    return loaded


def test_null_provider_draws_no_mesh():
    seam.set_provider(seam.NullProvider())
    p = seam.provider()
    assert p.mesh_path(SimpleNamespace(), "machine") is None
    assert p.mesh_file("demo/machine", "studio_light") is None
    assert p.asset_3d_mesh("demo/machine") is None
    assert p.kit_mesh_path("roller/roller") is None
    assert p.discover() == []
    assert p.mesh_manifest() == {}
    assert p.find_asset("demo", "machine") == (None, None)
    assert p.shipped_mesh_entry("demo/carton") == {}


def test_null_floor_size_png_jpeg_only(tmp_path, monkeypatch):
    null = seam.NullProvider()
    assert null.floor_size(_document(tmp_path, "plan.png", PNG)) == (640, 480)
    assert null.floor_size(_document(tmp_path, "plan.jpg", _jpeg(0xC0, 300, 200))) == (300, 200)
    assert null.floor_size(_document(tmp_path, "plan.jpeg", _jpeg(0xC2, 30, 20))) == (30, 20)
    # Review Focus 5: any other format, a header that lies, no plan or no file: None, never raised.
    assert null.floor_size(_document(tmp_path, "plan.bmp", b"BM" + b"\0" * 40)) is None
    assert null.floor_size(_document(tmp_path, "plan.svg", b'<svg width="10" height="10"/>')) is None
    assert null.floor_size(_document(tmp_path, "fake.png", b"%PDF-1.7" + b"\0" * 30)) is None
    assert null.floor_size(_document(tmp_path, "cut.jpg", _jpeg(0xC0, 3, 2)[:10])) is None
    model = tmp_path / "model.json"
    assert null.floor_size(SimpleNamespace(background=None, background_abs_path=lambda: None,
                                           path=model)) is None
    missing = SimpleNamespace(background={"image": "x.png"}, background_abs_path=lambda: tmp_path / "x.png",
                              path=model)
    assert null.floor_size(missing) is None
    unc = SimpleNamespace(background={"image": "x.png"},
                          background_abs_path=lambda: Path(r"\\server\share\x.png"), path=model)
    assert null.floor_size(unc) is None
    # Checkpoint I4: the model names the path, so a plan outside its folder, or a model with no
    # folder, is not opened (as `player.background_from_disk`).
    inside = _document(tmp_path, "plan.png", PNG)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    assert null.floor_size(SimpleNamespace(**{**vars(inside), "path": outside / "model.json"})) is None
    assert null.floor_size(SimpleNamespace(**{**vars(inside), "path": None})) is None
    # Read through netguard.read_caller_file: a plan over the player's cap is refused, not sized.
    from nagasim import player
    monkeypatch.setattr(player, "MAX_FLOOR_BYTES", len(PNG) - 1)
    assert null.floor_size(_document(tmp_path, "big.png", PNG)) is None


def test_null_wall_colour_is_the_buildings_face():
    """No product: the building's own face colour, its palette token resolved, else the plan's
    default; a library finish is the product's to name, so it is ignored."""
    from nagasim import buildingplan

    null = seam.NullProvider()
    assert null.wall_colour({}) == buildingplan.WALL_DEFAULTS["face_color"]
    assert null.wall_colour({"walls": {"face_color": "#123456"}}, "brick") == "#123456"
    assert null.wall_colour({"walls": {"face_color": "stone"}, "palette": {"stone": "#ABCDEF"}}) == "#ABCDEF"


def test_null_textures():
    null = seam.NullProvider()
    assert null.decode_image(PNG, "image/png") is None
    assert null.encode_png(np.zeros((2, 2, 4), np.uint8)) is None


def test_set_provider_round_trip(monkeypatch):
    fake_entry_points(monkeypatch, Found, name="other")     # nothing installed under `provider`
    mine = Found()
    seam.set_provider(mine)
    assert seam.provider() is mine
    seam.set_provider(None)
    assert type(seam.provider()) is seam.NullProvider


def test_entry_point_resolution(monkeypatch):
    """An explicit choice wins; else the entry point's class, loaded once and instantiated; an
    entry point under another name is not the provider."""
    seam.set_provider(None)
    loaded = fake_entry_points(monkeypatch, Found)
    assert type(seam.provider()) is Found
    assert seam.provider() is seam.provider() and loaded == [1]
    null = seam.NullProvider()
    seam.set_provider(null)
    assert seam.provider() is null
    seam.set_provider(None)
    assert type(seam.provider()) is Found
    fake_entry_points(monkeypatch, Found, name="other")
    assert type(seam.provider()) is seam.NullProvider


def test_no_plugins_skips_the_entry_point(monkeypatch):
    """`naga --no-plugins` loads no installed code, the product's provider included; an explicit
    registration still holds."""
    seam.set_provider(None)
    loaded = fake_entry_points(monkeypatch, Found)
    monkeypatch.setenv("NAGASIM_NO_PLUGINS", "1")
    assert type(seam.provider()) is seam.NullProvider and loaded == []
    mine = Found()
    seam.set_provider(mine)
    assert seam.provider() is mine


def test_broken_entry_point_falls_back_to_null(monkeypatch, caplog):
    seam.set_provider(None)
    fake_entry_points(monkeypatch, ImportError("no product here"))
    assert type(seam.provider()) is seam.NullProvider
    assert "no product here" in caplog.text


_ALONE = r"""
import json, struct, sys
for name in ("product", "PySide6", "pygfx", "wgpu"):
    sys.modules[name] = None            # an import of any of them now fails: the engine alone
from nagasim.core.document import ModelDocument
from nagasim.scene import scene_export
from nagasim.scene.glb import parse_glb
from nagasim.scene.provider import NullProvider, set_provider
set_provider(NullProvider())            # None would fall back to an installed product
document = ModelDocument.load(sys.argv[1])
data = scene_export.write_scene(document, sys.argv[2]).read_bytes()
parse_glb(data)
doc = json.loads(data[20:20 + struct.unpack_from("<I", data, 12)[0]])
library = sorted(n for n, b in document.blocks.items() if b.type == "SUBMODEL")
print(json.dumps({"library": library, "nodes": doc["nodes"]}))
"""


def test_engine_alone_writes_tiles(tmp_path):
    """Step 3 (D2093): with no product, `write_scene` draws a library block as its tile and an
    asset as its box stand-in; no library mesh reaches the file, and nothing of the product,
    PySide6 or pygfx is imported."""
    import json
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    out = tmp_path / "line.glb"
    done = subprocess.run([sys.executable, "-c", _ALONE, str(root / "nagasim" / "models" / "test_line.json"),
                           str(out)], capture_output=True, text=True, cwd=root, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    found = json.loads(done.stdout.strip().splitlines()[-1])
    nodes = found["nodes"]
    names = {n.get("name") for n in nodes}
    assert found["library"] and all(f"{block}#tile" in names for block in found["library"])
    # An asset root's only child is its stand-in box: a library mesh would add its named parts.
    for block in found["library"]:
        roots = [n for n in nodes if n.get("name") == block and "children" in n]
        assert all([nodes[i]["name"] for i in root_node["children"]] == ["box"] for root_node in roots), block


def test_people3d_caches_follow_the_provider(monkeypatch, tmp_path):
    """A prop mesh or mesh-key table cached under one provider is not served after set_provider."""
    from nagasim.scene import people3d

    class Files(seam.NullProvider):
        def __init__(self, path):
            self.path = path

        def mesh_file(self, key, theme=""):
            return self.path

        def mesh_manifest(self):
            return {"meshes": {"bed": {}}}

    first, second = Files(tmp_path / "a.glb"), Files(tmp_path / "b.glb")
    try:
        seam.set_provider(first)
        assert set(people3d._mesh_keys().values()) == {"bed"}
        assert people3d._norm(tmp_path / "a.glb") in people3d._mesh_keys()
        assert people3d.prop_mesh("bed", 0.0) is None          # a.glb does not exist
        from nagasim.scene import glb
        quad = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32)
        glb.write_glb(tmp_path / "b.glb", [{"name": "bed", "mesh": 0}],
                      [[(quad, np.tile(np.float32([0, 0, 1]), (4, 1)), np.uint32([[0, 1, 2], [0, 2, 3]]),
                         {"color": (0.5, 0.5, 0.5, 1.0), "roughness": 0.5, "metalness": 0.0,
                          "double_sided": False})]])
        seam.set_provider(second)
        assert people3d.prop_mesh("bed", 0.0) is not None      # the new provider's file, not the cached None
        assert people3d._norm(tmp_path / "b.glb") in people3d._mesh_keys()
        assert people3d._norm(tmp_path / "a.glb") not in people3d._mesh_keys()
        seam.set_provider(seam.NullProvider())
        assert people3d._mesh_keys() == {}
    finally:
        seam.set_provider(None)


def test_item_forms_follow_the_provider():
    """`itemforms.item_forms` is cached per document, but the cache is keyed by provider as well:
    a switch of provider in one process does not return the first provider's forms (Review
    Focus 5)."""
    from nagasim.core.document import ModelDocument
    from nagasim.scene import itemforms

    class Meshes(seam.NullProvider):
        def shipped_mesh_entry(self, key: str) -> dict:
            return {"file": "x.glb", "size_m": [1.0, 0.5], "height_m": 1.0}

    class Other(seam.NullProvider):
        def shipped_mesh_entry(self, key: str) -> dict:
            return {"file": "y.glb", "size_m": [1.0, 0.5], "height_m": 1.0}

    document = ModelDocument({"blocks": [], "entities": [{"name": "STRETCHER"}]})
    try:
        seam.set_provider(seam.NullProvider())
        plain = itemforms.item_forms(document)
        seam.set_provider(Meshes())
        meshed = itemforms.item_forms(document)
        assert plain.meshes == {} and meshed.meshes
        # A second provider of another class, made after the first is freed (its id may be
        # reused): its own forms, never the first one's (checkpoint M3).
        seam.set_provider(Other())
        other = itemforms.item_forms(document).meshes
        assert other and other != meshed.meshes
    finally:
        seam.set_provider(None)


@pytest.mark.parametrize("frame", [0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB,
                                   0xCD, 0xCE, 0xCF])
def test_null_floor_size_reads_every_frame_marker(tmp_path, frame):
    """Baseline, extended, progressive and lossless frames, Huffman or arithmetic coded, all
    carry the size at the same offsets."""
    null = seam.NullProvider()
    assert null.floor_size(_document(tmp_path, "plan.jpg", _jpeg(frame, 300, 200))) == (300, 200)


def test_null_floor_size_skips_non_frame_markers(tmp_path):
    """0xC4 (a Huffman table), 0xC8 and 0xCC are not frames: no size, and no crash."""
    null = seam.NullProvider()
    for marker in (0xC4, 0xC8, 0xCC):
        assert null.floor_size(_document(tmp_path, f"m{marker}.jpg", _jpeg(marker, 300, 200))) is None


def test_second_provider_is_named_in_a_warning(monkeypatch, caplog):
    """Review Focus 5: two `provider` entry points name both in one WARNING, the first loads and
    is named at INFO."""
    import logging

    def entry(value):
        return SimpleNamespace(name="provider", value=value, group="nagasim.scene", load=lambda: Found)

    class EntryPoints(list):
        def select(self, group):
            return [ep for ep in self if ep.group == group]

    monkeypatch.setattr(seam.importlib.metadata, "entry_points",
                        lambda: EntryPoints([entry("one.mod:First"), entry("two.mod:Second")]))
    monkeypatch.delenv("NAGASIM_NO_PLUGINS", raising=False)
    seam._explicit, seam._found = None, None
    with caplog.at_level(logging.INFO, logger=seam.log.name):
        assert type(seam.provider()) is Found
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warned) == 1 and "one.mod:First" in warned[0] and "two.mod:Second" in warned[0]
    assert any(r.levelno == logging.INFO and "one.mod:First" in r.getMessage() for r in caplog.records)


def test_a_relative_model_path_confines_the_plan_by_its_resolved_folder(tmp_path, monkeypatch):
    """CR1: a model path kept relative sizes the plan inside its folder, and not one outside."""
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "plan.png").write_bytes(PNG)
    (tmp_path / "other.png").write_bytes(PNG)
    monkeypatch.chdir(tmp_path)
    null = seam.NullProvider()
    inside = SimpleNamespace(background={"image": "plan.png"}, path=Path("sub/model.json"),
                             background_abs_path=lambda: Path("sub/plan.png"))
    assert null.floor_size(inside) == (640, 480)
    outside = SimpleNamespace(background={"image": "other.png"}, path=Path("sub/model.json"),
                              background_abs_path=lambda: Path("other.png"))
    assert null.floor_size(outside) is None
