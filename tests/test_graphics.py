"""Plan O Task 1 (spec tests, written from the brief before the code): graphic kinds, the 2D and
3D places, the image checks, the counter value and text, W_GRAPHIC and the `graphics` kind layer
(D1550-D1552, D1554, D1555). Engine only (no PySide6), so the naga export carries it.

Assumptions where the brief leaves a detail open:
- `counter_value` finds an `expr` counter's series as `series["@" + source["id"]]`: the brief gives
  `counter_value(source, ...)` no other id, so the source dict handed in carries `id`.
- `of: "util"` (Matteo's ruling, ledger) on a resource is `busy / capacity * 100`.
- A refused image is either left out of `drawable` or kept without its `image` key (Task 3 draws
  it as an empty frame); the tests accept both.
- A block user layer named "graphics" warns (W_VIEW_SETTING or W_GRAPHIC, path naming "layer").
- Size limits are inclusive at 1000 m and 4096 px; the 512,000-character cap counts the whole
  data URI, and the cases here are far enough from the edge for either reading.
"""
import base64
import binascii
import copy
import json
import math
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

from nagasim.core import graphics
from nagasim.core.document import ModelDocument, block_layer, view_settings
from nagasim.core.schema.shape import LAYER_KINDS

MODELS = Path(__file__).resolve().parents[1] / "nagasim" / "models"
PNG_SIG = b"\x89PNG\r\n\x1a\n"
URI = "data:image/png;base64,"
STATE = {"counts": {"Buffer": 3}, "queues": {"Buffer": [1, 2]},
         "resources": {"Crane": {"busy": 1, "capacity": 2, "state": "busy"}}}
KPIS = {"wip": 5, "created": 9, "completed": 4}
SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="60"><rect width="10" height="10"/></svg>'
SCRIPT_SVG = '<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'


def _layout():
    return json.loads((MODELS / "single_server.json").read_text(encoding="utf-8"))


def _load(tmp_path, layout, name="m.json"):
    path = tmp_path / name
    path.write_text(json.dumps(layout), encoding="utf-8")
    return ModelDocument.load(str(path)), path


def _with(*notes):
    return {**_layout(), "annotations": [copy.deepcopy(n) for n in notes]}


def _header(w, h):
    """The 24 bytes a decoder-free check reads: signature, IHDR length, "IHDR", width, height."""
    return PNG_SIG + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", w, h)


def _tiny_png(w, h):
    """A real PNG of w x h grey pixels (all zero bytes, so it compresses to little)."""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    raw = b"".join(b"\x00" + b"\x00" * w for _ in range(h))
    return (PNG_SIG + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def _uri(raw):
    return URI + base64.b64encode(raw).decode("ascii")


def _padded(raw, n):
    return raw + b"\x00" * (n - len(raw))


# Hand-derived sizes. A 3-byte group is 4 characters, so 383,982 bytes (3 * 127,994) is 511,976
# characters and the URI 22 + 511,976 = 511,998 <= 512,000: the biggest an image may be here.
# 390,000 bytes (3 * 130,000) is 520,000 characters, 520,022 with the prefix: over either way.
FITS_URI = _uri(_padded(_tiny_png(2, 2), 383_982))
OVER_URI = _uri(_padded(_tiny_png(2, 2), 390_000))
JPEG_URI = _uri(b"\xff\xd8\xff\xe0" + b"\x00" * 40)         # a JPEG behind the PNG prefix


def _image(payload, ident="image_1", **extra):
    img = {"svg": payload} if payload.lstrip().startswith("<") else {"png": payload}
    return {"id": ident, "kind": "image", "rect": [0, 0, 100, 50], "image": img, **extra}


def _counter(of="count", ident="counter_1", **extra):
    source = {"of": of, **({"block": "Buffer"} if of in ("count", "queue") else {}),
              **({"resource": "Crane"} if of in ("busy", "util") else {}),
              **({"expr": "1+1"} if of == "expr" else {})}
    return {"id": ident, "kind": "counter", "position": [10, 10], "source": source, **extra}


EVERY_KIND = {
    "text": {"text": "Hi", "position": [5, 6]},
    "frame": {"title": "Zone A", "rect": [0, 0, 200, 120]},
    "counter": {"position": [1, 2], "label": "Count", "decimals": 1, "unit": "pcs",
                "source": {"of": "count", "block": "process_1"}},
    "image": {"rect": [0, 0, 100, 50], "image": {"svg": SVG}},
    "arrow": {"points": [[0, 0], [120, 0]]},
    "zone": {"rect": [0, 0, 160, 120], "opacity": 0.35, "place_3d": {"at": [1, 2], "size": [3, 4]}},
}


def _graphic_warnings(doc):
    return [p for p in doc.problems() if p.code == "W_GRAPHIC"]


def _errors(doc):
    return [p for p in doc.problems() if p.severity == "error"]


def _ids(items):
    return [i["id"] for i in items]


# -- the interface constants -------------------------------------------------------------------
def test_the_constants_are_the_briefs():
    assert graphics.GRAPHIC_KINDS == ("text", "frame", "counter", "image", "arrow", "zone")
    # Ruling (ledger): `util` joins the pick list before `expr`.
    assert graphics.COUNTER_SOURCES == ("count", "queue", "busy", "util", "wip", "created",
                                        "completed", "expr")
    assert (graphics.IMAGE_MAX_CHARS, graphics.IMAGES_MAX_CHARS, graphics.IMAGE_MAX_SIDE,
            graphics.COUNTER_PREFIX) == (512_000, 2_000_000, 4096, "@")


def test_graphics_is_the_ninth_kind_layer_and_hiding_it_is_a_kind(tmp_path):
    assert LAYER_KINDS[-1] == "graphics" and len(LAYER_KINDS) == 9
    doc, _ = _load(tmp_path, {**_layout(), "view": {"layers": {"graphics": False}}})
    assert view_settings(doc.view)["layers"]["graphics"] is False
    assert not [p for p in doc.problems() if p.code == "W_VIEW_SETTING"]


def test_update_block_refuses_graphics_as_a_user_layer_name(tmp_path):
    from nagasim import agent_tools as T

    T.use_workspace(T.Workspace(str(tmp_path)))
    assert T.call("new_model", name="m")["ok"]
    block = T.call("add_block", model="m", type="PROCESS")["block"]
    out = T.call("update_block", model="m", name=block, layer="graphics")
    # Agent tools refuse with {"error": ...} and no "ok" key (ruling, O Task 1).
    assert not out.get("ok") and "graphics" in json.dumps(out)


def test_the_module_imports_no_qt():
    code = ("import sys, nagasim.core.graphics; "
            "sys.exit(1 if any(m.startswith('PySide6') for m in sys.modules) else 0)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


# -- Review Focus 1: old notes are untouched ----------------------------------------------------
def test_a_model_with_text_and_frame_notes_round_trips_byte_identical_and_draws_nothing_in_3d(tmp_path):
    notes = [{"id": "text_1", "kind": "text", "text": "Press line", "position": [40, 30]},
             {"id": "frame_1", "kind": "frame", "title": "Cell", "rect": [10, 10, 300, 200]}]
    doc, _ = _load(tmp_path, _with(*notes))
    assert not _graphic_warnings(doc) and not _errors(doc)
    doc.save(str(tmp_path / "a.json"))
    ModelDocument.load(str(tmp_path / "a.json")).save(str(tmp_path / "b.json"))
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()
    saved = json.loads((tmp_path / "a.json").read_text(encoding="utf-8"))
    assert saved["annotations"] == notes                    # no key added by the round trip
    assert graphics.drawable(doc.annotations, "3d") == []
    two_d = graphics.drawable(doc.annotations, "2d")
    assert _ids(two_d) == ["text_1", "frame_1"]             # file order
    assert [{k: v for k, v in item.items() if k in n} for item, n in zip(two_d, notes)] == notes


# -- every kind: add_annotation and the file round trip ----------------------------------------
@pytest.mark.parametrize("kind", graphics.GRAPHIC_KINDS)
def test_each_kind_goes_through_add_annotation_and_save_load(tmp_path, kind):
    doc = ModelDocument.load(str(MODELS / "single_server.json"))
    before = len(doc.undo_labels())
    ann_id = doc.add_annotation(kind, **EVERY_KIND[kind])
    assert ann_id == f"{kind}_1"
    assert len(doc.undo_labels()) == before + 1             # one undo step
    entry = doc.annotations[-1]
    assert entry == {"id": ann_id, "kind": kind, **EVERY_KIND[kind]}
    assert not _graphic_warnings(doc) and not _errors(doc), [p.message for p in doc.problems()]
    doc.save(str(tmp_path / "s.json"))
    again = ModelDocument.load(str(tmp_path / "s.json"))
    assert again.annotations[-1] == entry
    assert not _graphic_warnings(again) and not _errors(again)
    if kind != "zone":                                      # the zone here has only a 3D place
        assert ann_id in _ids(graphics.drawable(again.annotations, "2d"))
    doc.undo()
    assert not any(a["id"] == ann_id for a in doc.annotations)


def test_add_annotation_still_refuses_an_unknown_kind():
    doc = ModelDocument.load(str(MODELS / "single_server.json"))
    with pytest.raises(ValueError):
        doc.add_annotation("bubble", position=[0, 0])


def test_an_item_with_only_a_3d_place_is_valid_and_shows_only_in_3d(tmp_path):
    place = {"at": [4, 5], "size": [2, 2]}
    counter = {**_counter(ident="counter_1"), "place_3d": place}
    del counter["position"]
    doc, _ = _load(tmp_path, _with({"id": "text_1", "kind": "text", "text": "T", "place_3d": place}, counter))
    assert not _graphic_warnings(doc) and not _errors(doc), [p.message for p in doc.problems()]
    assert graphics.drawable(doc.annotations, "2d") == []
    assert _ids(graphics.drawable(doc.annotations, "3d")) == ["text_1", "counter_1"]


def test_arrow_is_a_kind_now_and_an_unknown_kind_is_still_an_error(tmp_path):
    from nagasim.core.problems import PROBLEM_CODES

    assert "W_GRAPHIC" in PROBLEM_CODES
    doc, _ = _load(tmp_path, _with({"id": "a", "kind": "arrow", "points": [[0, 0], [1, 1]]},
                                   {"id": "b", "kind": "bubble", "position": [0, 0]}))
    kinds = [(p.code, p.path) for p in doc.problems() if p.code == "E_ANNOTATION_KIND"]
    assert kinds == [("E_ANNOTATION_KIND", "/annotations/1/kind")]


# -- place_3d: defaults and bad values ----------------------------------------------------------
def test_drawable_fills_the_defaults_in_a_copy():
    note = {"id": "frame_1", "kind": "frame", "rect": [0, 0, 5, 5], "place_3d": {"at": [1, 2], "size": [3, 4]}}
    counter = _counter()
    original = copy.deepcopy([note, counter])
    (frame3d,) = graphics.drawable([note], "3d")
    assert frame3d["place_3d"] == {"at": [1, 2], "size": [3, 4], "elevation": 0, "yaw": 0, "upright": False}
    (counter2d,) = graphics.drawable([counter], "2d")
    assert counter2d["decimals"] == 0
    assert [note, counter] == original                      # the model's own list is not edited
    frame3d["place_3d"]["at"][0] = 99
    assert note["place_3d"]["at"] == [1, 2]                 # a copy all the way down


BAD_PLACES = [{"at": [float("nan"), 0], "size": [1, 1]}, {"at": [float("inf"), 0], "size": [1, 1]},
              {"at": [0, 0], "size": [0, 1]}, {"at": [0, 0], "size": [-1, 1]},
              {"at": [0, 0], "size": [1001, 1]}, {"at": [0, 0], "size": [1, 1000.5]},
              {"at": [0, 0], "size": [1, 1], "yaw": "north"}]


@pytest.mark.parametrize("place", BAD_PLACES, ids=lambda p: json.dumps(p))
def test_a_bad_place_3d_warns_and_leaves_only_the_3d_drawing_out(tmp_path, place):
    note = {"id": "frame_1", "kind": "frame", "rect": [0, 0, 50, 50], "place_3d": place}
    doc, _ = _load(tmp_path, _with(note))
    warned = _graphic_warnings(doc)
    assert [p.severity for p in warned] == ["warning"], [p.message for p in doc.problems()]
    assert "/annotations/0" in warned[0].path
    assert not _errors(doc)
    assert graphics.drawable(doc.annotations, "3d") == []
    assert _ids(graphics.drawable(doc.annotations, "2d")) == ["frame_1"]
    assert graphics.check_graphic(doc.annotations[0]) != []     # plain reasons, so non-empty


def test_a_place_3d_at_the_limits_is_good():
    note = {"id": "zone_1", "kind": "zone", "rect": [0, 0, 5, 5],
            "place_3d": {"at": [-5, 1e6], "size": [1000, 0.001], "elevation": 12.5, "yaw": -270.5,
                         "upright": True}}
    assert graphics.check_graphic(note) == []
    assert graphics.drawable([note], "3d")[0]["place_3d"] == note["place_3d"]


def test_a_good_graphic_has_no_reasons():
    for kind, fields in EVERY_KIND.items():
        assert graphics.check_graphic({"id": f"{kind}_1", "kind": kind, **fields}) == [], kind


# -- counters ---------------------------------------------------------------------------------
@pytest.mark.parametrize("source, expected", [
    ({"of": "count", "block": "Buffer"}, 3), ({"of": "queue", "block": "Buffer"}, 2),
    ({"of": "busy", "resource": "Crane"}, 1), ({"of": "util", "resource": "Crane"}, 50),
    ({"of": "wip"}, 5), ({"of": "created"}, 9), ({"of": "completed"}, 4)])
def test_counter_value_reads_each_source_from_the_hand_made_state(source, expected):
    assert graphics.counter_value(source, STATE, KPIS, {}) == expected


def test_an_expr_counter_reads_its_series_and_a_missing_or_nan_one_is_none():
    src = {"of": "expr", "expr": "1+1", "id": "counter_1"}
    assert graphics.counter_value(src, STATE, KPIS, {"@counter_1": 7.5}) == 7.5
    assert graphics.counter_value(src, STATE, KPIS, {"@other": 7.5}) is None
    assert graphics.counter_value(src, STATE, KPIS, {}) is None
    assert graphics.counter_value(src, STATE, KPIS, {"@counter_1": math.nan}) is None


@pytest.mark.parametrize("source", [{"of": "count", "block": "Gone"}, {"of": "queue", "block": "Gone"},
                                    {"of": "busy", "resource": "Gone"}, {"of": "util", "resource": "Gone"}])
def test_an_unknown_block_or_resource_reads_none(source):
    assert graphics.counter_value(source, STATE, KPIS, {}) is None


def test_counter_text():
    assert graphics.counter_text({"label": "Out", "decimals": 1, "unit": "pcs"}, 4) == "Out 4.0 pcs"
    assert graphics.counter_text({"label": "Out", "decimals": 1, "unit": "pcs"}, None) == "Out -- pcs"
    assert graphics.counter_text({"label": "Out"}, 4) == "Out 4"                  # decimals default 0
    assert graphics.counter_text({"decimals": 2}, 3) == "3.00"                    # trimmed, no stray spaces
    assert graphics.counter_text({"label": "Out", "decimals": 1}, 4.26) == "Out 4.3"
    assert graphics.counter_text({}, None) == "--"
    # D1722: a counter's own word for no value, said after its label and without its unit.
    free = {"label": "Gate 7:", "unit": "min", "empty": "free"}
    assert graphics.counter_text(free, None) == "Gate 7: free"
    assert graphics.counter_text(free, 27) == "Gate 7: 27 min"
    assert graphics.counter_text({**free, "empty": " "}, None) == "Gate 7: -- min"
    assert graphics.check_graphic({**_counter(), "empty": 3}) != []


def test_decimals_beyond_four_warn_and_read_as_zero(tmp_path):
    doc, _ = _load(tmp_path, _with(_counter(decimals=7, label="Out")))
    assert len(_graphic_warnings(doc)) == 1 and not _errors(doc)
    (item,) = graphics.drawable(doc.annotations, "2d")
    assert item["decimals"] == 0
    assert graphics.counter_text(doc.annotations[0], 4) == "Out 4"
    for good in (0, 4):
        assert graphics.check_graphic(_counter(decimals=good)) == []


# -- images -----------------------------------------------------------------------------------
def test_checked_image_reads_the_size_from_a_png_header_and_an_svg_root():
    uri = _uri(_tiny_png(5, 7))
    assert graphics.checked_image({"png": uri}) == {"png": uri, "w": 5, "h": 7}
    assert graphics.checked_image({"svg": SVG}) == {"svg": SVG, "w": 120.0, "h": 60.0}
    short = _uri(_header(300, 200))                         # the header's size, not the pixels'
    assert graphics.checked_image({"png": short}) == {"png": short, "w": 300, "h": 200}
    assert graphics.checked_image({"png": _uri(_header(4096, 4096))})["w"] == 4096


@pytest.mark.parametrize("image", [
    {"png": JPEG_URI},
    {"png": "data:image/jpeg;base64," + base64.b64encode(_tiny_png(2, 2)).decode()},
    {"png": _uri(_header(4097, 10))}, {"png": _uri(_header(10, 4097))},
    {"png": _uri(_header(20_000, 20_000))}, {"png": _uri(_header(0, 5))},
    {"png": "data:image/png;base64,!!!not base64!!!"}, {"png": "http://example.com/a.png"},
    {"png": "C:/Users/x/a.png"}, {"png": ""}, {"png": 5}, {"png": OVER_URI},
    {"svg": SCRIPT_SVG}, {"svg": "not svg"}, {"svg": ""}, {}, None, "a.png", {"path": "a.png"}])
def test_checked_image_refuses_what_it_cannot_trust(image):
    assert graphics.checked_image(image) is None


def test_checked_image_takes_the_biggest_allowed_uri():
    assert len(FITS_URI) == 511_998 <= graphics.IMAGE_MAX_CHARS
    assert graphics.checked_image({"png": FITS_URI}) == {"png": FITS_URI, "w": 2, "h": 2}
    assert len(OVER_URI) == 520_022 > graphics.IMAGE_MAX_CHARS


@pytest.fixture
def decoder_spy(monkeypatch):
    """Records the length of every base64 input; a decoder may see only the 24 header bytes
    (32 characters; 40 leaves slack for padding)."""
    seen = []

    def spy(real):
        def wrapper(data, *args, **kwargs):
            seen.append(len(data))
            return real(data, *args, **kwargs)
        return wrapper

    monkeypatch.setattr(base64, "b64decode", spy(base64.b64decode))
    monkeypatch.setattr(base64, "decodebytes", spy(base64.decodebytes))
    monkeypatch.setattr(binascii, "a2b_base64", spy(binascii.a2b_base64))
    return seen


BAD_IMAGES = {
    "svg with a script": {"svg": SCRIPT_SVG},
    "oversize png": {"png": OVER_URI},
    "huge png header": {"png": _uri(_header(20_000, 20_000))},
    "non-png behind data:image/png": {"png": JPEG_URI},
}


@pytest.mark.parametrize("label", BAD_IMAGES)
def test_a_bad_image_warns_the_drawable_skips_or_marks_it_and_no_decoder_sees_it(tmp_path, decoder_spy, label):
    # Review Focus 2. The file is written by hand (json), as a hand edit would.
    doc, _ = _load(tmp_path, _with({**_image(SVG), "image": BAD_IMAGES[label]}))
    found = _graphic_warnings(doc)
    assert len(found) == 1 and found[0].severity == "warning" and "/annotations/0" in found[0].path
    assert not _errors(doc)                                 # it opens
    assert graphics.check_graphic(doc.annotations[0]) != []
    shown = {i["id"]: i for i in graphics.drawable(doc.annotations, "2d")}
    assert "image" not in shown.get("image_1", {})          # skipped, or kept without its image
    assert max(decoder_spy, default=0) <= 40, decoder_spy   # never the payload


def test_a_good_image_passes_its_header_check_with_at_most_the_header_decoded(decoder_spy):
    item = _image(FITS_URI)
    assert graphics.check_graphic(item) == []
    (shown,) = graphics.drawable([item], "2d")
    assert shown["image"] == {"png": FITS_URI}
    assert max(decoder_spy, default=0) <= 40, decoder_spy


def test_images_over_the_model_total_keep_their_place_but_lose_the_image():
    # Three 511,998-character URIs are 1,535,994 <= 2,000,000; the fourth would make 2,047,992.
    items = [_image(FITS_URI, ident=f"image_{n}") for n in range(1, 5)]
    shown = graphics.drawable(items, "2d")
    assert _ids(shown) == ["image_1", "image_2", "image_3", "image_4"]
    assert ["image" in s for s in shown] == [True, True, True, False]
    assert shown[3]["rect"] == [0, 0, 100, 50]


def test_an_svg_image_passes_check_graphic():
    assert graphics.check_graphic(_image(SVG)) == []


def test_a_hand_edited_file_with_bad_images_opens_and_runs_with_the_same_results(tmp_path):
    from nagasim import api

    layout = _with(_image(SCRIPT_SVG), _image(OVER_URI, ident="image_2"))
    doc, _ = _load(tmp_path, layout)
    assert len(_graphic_warnings(doc)) == 2 and not _errors(doc)
    base = api.run_model(_layout(), replications=1, seed=3, run_length=200)
    got = api.run_model(json.loads(json.dumps(layout)), replications=1, seed=3, run_length=200)
    assert set(got) == set(base)
    assert all(got[k].equals(base[k]) if hasattr(base[k], "equals") else got[k] == base[k] for k in base)


# -- Review Focus 4: a block user layer named "graphics" ---------------------------------------
def test_a_block_user_layer_named_graphics_warns_and_reads_as_none(tmp_path):
    layout = _layout()
    block = next(b for b in layout["blocks"] if str(b.get("type")).upper() == "PROCESS")
    block["layer"] = "graphics"
    doc, _ = _load(tmp_path, layout)
    found = [p for p in doc.problems() if p.code in ("W_VIEW_SETTING", "W_GRAPHIC") and "layer" in p.path]
    assert len(found) == 1 and found[0].severity == "warning", [(p.code, p.path) for p in doc.problems()]
    assert not _errors(doc)
    assert block_layer(doc.blocks[block["name"]]) == ""     # on no user layer: its blocks still show
    clean = ModelDocument.load(str(MODELS / "single_server.json"))
    assert not [p for p in clean.problems() if "layer" in p.path]


def test_hiding_the_graphics_kind_leaves_block_layers_alone(tmp_path):
    layout = {**_layout(), "view": {"layers": {"graphics": False, "Racks": True}}}
    block = next(b for b in layout["blocks"] if str(b.get("type")).upper() == "PROCESS")
    block["layer"] = "Racks"
    doc, _ = _load(tmp_path, layout)
    layers = view_settings(doc.view)["layers"]
    assert layers["graphics"] is False and layers["Racks"] is True
    assert block_layer(doc.blocks[block["name"]]) == "Racks"
    assert not _graphic_warnings(doc)


# -- the problem code's plain line -------------------------------------------------------------
def test_w_graphic_has_a_plain_line_that_names_the_item(tmp_path):
    from nagasim.core import plainlines

    doc, _ = _load(tmp_path, _with(_counter(decimals=7, ident="counter_9")))
    (found,) = _graphic_warnings(doc)
    line = plainlines.plain(found)
    assert line and "counter_9" in line and not line.startswith("W_GRAPHIC")


def test_a_blocks_utilisation_is_its_own_share_of_the_resource_it_seizes():
    # Coordinator ruling (b): Crane (capacity 2) is held by Press and Weld, one unit each, so the
    # resource is 2/2 = 100 % busy and Press, one entity in service, is 1/2 = 50 %.
    layout = {"blocks": [{"name": "Press", "type": "PROCESS", "params": {"resource_name": "Crane"}},
                         {"name": "Weld", "type": "PROCESS", "params": {"resource_name": "Crane"}},
                         {"name": "Buffer", "type": "HOLD"}]}
    blocks = graphics.block_resources(layout)
    assert blocks == {"Press": "Crane", "Weld": "Crane", "Buffer": ""}
    state = {"counts": {"Press": 1, "Weld": 1}, "in_service": {"Press": 1, "Weld": 1},
             "resources": {"Crane": {"busy": 2, "capacity": 2, "state": "busy"}}}
    assert graphics.counter_value({"of": "util", "block": "Press"}, state, KPIS, {}, blocks) == 50
    assert graphics.counter_value({"of": "util", "resource": "Crane"}, state, KPIS, {}, blocks) == 100
    assert graphics.counter_value({"of": "util", "block": "Buffer"}, state, KPIS, {}, blocks) is None
    assert graphics.counter_value({"of": "util", "block": "Press"}, state, KPIS, {}) is None
    # With the block list, an empty known block counts 0; an unknown one is still None.
    assert graphics.counter_value({"of": "count", "block": "Buffer"}, state, KPIS, {}, blocks) == 0
    assert graphics.counter_value({"of": "count", "block": "Gone"}, state, KPIS, {}, blocks) is None


# -- checkpoint review: style values warn, image budgets, the decode cache ----------------------
BAD_STYLE = [
    ("counter", "font_size", "big"), ("counter", "font_size", True), ("counter", "decimals", "two"),
    ("counter", "color", 5), ("counter", "position", "x"), ("counter", "label", 3),
    ("text", "font_size", "big"), ("text", "color", ["red"]), ("text", "text", 7),
    ("frame", "opacity", "x"), ("frame", "title", 4), ("frame", "rect", [0, 0, "w", 5]),
    ("arrow", "opacity", "x"), ("arrow", "color", 1.5),
    ("zone", "opacity", "0.5"), ("zone", "opacity", 3), ("zone", "title", 7), ("zone", "color", {}),
    ("zone", "rect", "x"),
    ("image", "opacity", []), ("image", "rect", [1, 2]),
]


@pytest.mark.parametrize("kind,key,value", BAD_STYLE)
def test_a_bad_style_value_warns_never_errors_and_the_drawers_use_their_default(tmp_path, kind, key, value):
    from nagasim import api

    entry = {"id": "g1", "kind": kind, **copy.deepcopy(EVERY_KIND[kind]), key: value}
    layout = _with(entry)
    doc, _ = _load(tmp_path, layout)
    assert not [p for p in _errors(doc) if p.code == "E_FIELD_TYPE"], _errors(doc)
    assert len(_graphic_warnings(doc)) == 1 and graphics.check_graphic(entry)
    for view in ("2d", "3d"):
        for item in graphics.drawable([entry], view):
            assert item.get(key) is None or (key == "decimals" and item[key] == 0)
    assert key not in graphics.clean(entry)
    if kind in ("text", "frame", "counter", "image", "arrow", "zone") and not _errors(doc):
        base = api.run_model(_layout(), replications=1, seed=3, run_length=200)
        got = api.run_model(json.loads(json.dumps(layout)), replications=1, seed=3, run_length=200)
        assert got.kpis().equals(base.kpis())


def test_a_good_old_note_has_no_new_reason_and_clean_keeps_it_whole():
    note = {"id": "n", "kind": "text", "text": "Hi", "position": [5, 6], "font_size": 12.5,
            "color": "#333333"}
    frame = {"id": "f", "kind": "frame", "rect": [0, 0, 9, 9], "title": "T", "color": "", "opacity": 0.15}
    for entry in (note, frame):
        assert graphics.check_graphic(entry) == [] and graphics.clean(entry) == entry


def _png_head(w, h):
    return _uri(_header(w, h))


def test_the_model_pixel_budget_counts_whole_images_in_file_order_whatever_the_view():
    full = _image(_png_head(4096, 4096), ident="a")
    extra = _image(_png_head(1, 1), ident="b")
    assert graphics.over_budget([full, extra]) == {1}
    assert "image" in graphics.drawable([full, extra], "2d")[0]
    assert "image" not in graphics.drawable([full, extra], "2d")[1]
    # Two images of 4096 x 2048 are 16,777,216 together: the budget's edge, both drawn.
    half = _image(_png_head(4096, 2048), ident="h1")
    assert graphics.over_budget([half, {**half, "id": "h2"}]) == set()
    assert graphics.over_budget([half, {**half, "id": "h2"}, extra]) == {2}


def test_images_drawn_only_in_3d_use_up_the_budget_of_the_2d_view():
    only_3d = [{**_image(FITS_URI, ident=f"v{n}"), "place_3d": {"at": [0, 0], "size": [1, 1]}}
               for n in range(3)]
    for item in only_3d:
        del item["rect"]
    last = _image(FITS_URI, ident="last")
    assert graphics.over_budget([*only_3d, last]) == {3}
    (shown,) = graphics.drawable([*only_3d, last], "2d")
    assert shown["id"] == "last" and "image" not in shown


def test_the_validator_says_the_same_image_is_left_out(tmp_path):
    items = [_image(FITS_URI, ident=f"i{n}") for n in range(4)]
    doc, _ = _load(tmp_path, _with(*items))
    (warning,) = _graphic_warnings(doc)
    assert "i3" in warning.message and "pixels" in warning.message


def test_an_svg_declared_huge_is_drawn_scaled_down_never_refused():
    big = '<svg xmlns="http://www.w3.org/2000/svg" width="1e9" height="5e8"/>'
    item = _image(big)
    assert graphics.check_graphic(item) == []
    checked = graphics.checked_image(item["image"])
    assert graphics.raster_size(checked) == (4096, 2048)
    assert graphics.raster_size(graphics.checked_image({"png": _png_head(30, 20)})) == (30, 20)
    # Its capped size is what the budget counts: one such SVG takes half of it, the second the rest.
    assert graphics.over_budget([item, {**item, "id": "x"}, {**item, "id": "y"}]) == {2}


def test_a_picture_is_judged_once_per_text(monkeypatch):
    calls = []
    real = graphics._svg_size
    monkeypatch.setattr(graphics, "_svg_size", lambda text: calls.append(1) or real(text))
    text = SVG.replace("120", "121")
    for _ in range(5):
        assert graphics.checked_image({"svg": text}) is not None
    assert len(calls) == 1


def test_a_png_file_cap_is_the_biggest_whose_data_uri_fits():
    assert graphics.PNG_FILE_MAX_BYTES == 383_982
    assert len(_uri(b"\x00" * graphics.PNG_FILE_MAX_BYTES)) <= graphics.IMAGE_MAX_CHARS
    assert len(_uri(b"\x00" * (graphics.PNG_FILE_MAX_BYTES + 3))) > graphics.IMAGE_MAX_CHARS


# Image path security review: SVG gaps the review closed (svgsafe serves model images too).
@pytest.mark.parametrize("svg", [
    # A child's tail is its parent's CSS text.
    '<svg xmlns="http://www.w3.org/2000/svg" width="9" height="9"><style><g/>'
    'rect{fill:url(https://example.invalid/x)}</style></svg>',
    # A CSS escape spells url( in a style attribute, and @import in a <style>.
    '<svg xmlns="http://www.w3.org/2000/svg" width="9" height="9">'
    r'<rect style="fill:u\72l(#a)"/></svg>',
    r'<svg xmlns="http://www.w3.org/2000/svg" width="9" height="9"><style>@\69mport "x.css";</style></svg>',
])
def test_an_svg_reference_in_a_tail_or_behind_a_css_escape_is_refused(svg):
    assert graphics.checked_image({"svg": svg}) is None


def test_a_lone_surrogate_in_an_svg_is_refused_and_validation_survives():
    from nagasim.core.schema import validate_model

    svg = json.loads('"<svg xmlns=\\"http://www.w3.org/2000/svg\\" width=\\"4\\" height=\\"4\\">'
                     '<text>\ud800</text></svg>"')
    assert graphics.checked_image({"svg": svg}) is None
    layout = _with(_image(svg))
    validate_model(layout)          # used to raise UnicodeEncodeError
    assert graphics.drawable(layout["annotations"], "2d")[0].get("image") is None


def test_a_model_sized_svg_is_not_kept_alive_by_the_svg_check_cache():
    from nagasim.core import svgsafe

    big = SVG.replace("</svg>", "<g/>" * 30_000 + "</svg>")
    before = svgsafe._check_svg.cache_info().currsize
    assert graphics.checked_image({"svg": big}) is not None
    assert svgsafe._check_svg.cache_info().currsize == before
