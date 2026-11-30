"""Plan O Task 6 (D1557): graphics in the HTML player, mailed and hosted. Engine only (no PySide6).

A model's `annotations` of the graphic kinds ride the page as `gx` (this view's place, only the keys
the page reads), pictures join `pics`, and each frame of the tape carries the counters' texts as `gv`.
A model without graphics builds the page and the site it always did (sha256 fixtures from BASE
b5f1715b in `tests/data/player_base/`: the site's is the hash of "path NUL body NUL" over its sorted
files).
"""
import base64
import copy
import hashlib
import json
import re
import struct
import zlib
from pathlib import Path

import pytest

from nagasim import api, netguard, player
from nagasim.core import graphics, tape
from nagasim.experiments import BASELINE
from test_player_site import TAPE_BLOCK
from test_tape import MODELS, recorded

HERE = Path(__file__).resolve().parent
SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20"><rect width="40" height="20" fill="#2a9d8f"/></svg>'
ITEMS = [
    {"id": "n1", "kind": "text", "position": [10, 10], "text": "Line A", "font_size": 12},
    {"id": "f1", "kind": "frame", "rect": [0, 0, 100, 50], "title": "Cell", "opacity": 0.2},
    {"id": "c1", "kind": "counter", "position": [20, 20], "label": "In cell 1", "unit": "parts",
     "source": {"of": "count", "block": "cell_1"}},
    {"id": "i1", "kind": "image", "rect": [30, 30, 40, 20], "image": {"svg": SVG}},
    {"id": "a1", "kind": "arrow", "points": [[0, 0], [50, 50]]},
    {"id": "z1", "kind": "zone", "rect": [60, 60, 30, 30], "title": "Keep out", "color": "#E53935"},
]


def png(side: int = 4) -> str:
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * side for _ in range(side))
    data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def with_items(model="two_cell_line.json", items=ITEMS):
    layout, recorder = recorded(model)
    layout = copy.deepcopy(layout)
    layout["annotations"] = copy.deepcopy(items)
    return layout, recorder


def data_of(page: str) -> dict:
    return json.loads(TAPE_BLOCK.search(page).group(1))


def site_hash(site: dict) -> str:
    digest = hashlib.sha256()
    for name in sorted(site):
        digest.update(name.encode() + b"\0" + site[name] + b"\0")
    return digest.hexdigest()


def test_each_kind_reaches_the_page_and_counters_ride_every_frame():
    layout, recorder = with_items()
    data = data_of(player.build_player(layout, {BASELINE: recorder}, view="schematic"))
    by_id = {item["id"]: item for item in data["gx"]}
    assert [item["kind"] for item in data["gx"]] == ["text", "frame", "counter", "image", "arrow", "zone"]
    assert by_id["n1"]["text"] == "Line A" and by_id["z1"]["color"] == "#E53935"
    assert "source" not in by_id["c1"] and "image" not in by_id["i1"]
    assert data["pics"][by_id["i1"]["i"]].startswith("data:image/svg+xml;base64,")
    frames = data["runs"][BASELINE]["frames"]
    assert all(set(frame["gv"]) == {"c1"} for frame in frames)
    texts = {frame["gv"]["c1"] for frame in frames}
    assert all(re.fullmatch(r"In cell 1 \d+ parts", text) for text in texts) and len(texts) > 1


def test_a_view_takes_only_its_own_place():
    layout, recorder = with_items(items=[
        {"id": "n2d", "kind": "text", "position": [1, 1], "text": "two"},
        {"id": "n3d", "kind": "text", "text": "three", "place_3d": {"at": [3, 3], "size": [4, 1]}},
        {"id": "both", "kind": "frame", "rect": [0, 0, 5, 5], "place_3d": {"at": [4, 4], "size": [2, 2]}}])
    flat = data_of(player.build_player(layout, {BASELINE: recorder}, view="schematic"))["gx"]
    floor = data_of(player.build_player(layout, {BASELINE: recorder}, view="layout"))["gx"]
    assert [i["id"] for i in flat] == ["n2d", "both"] and all("place_3d" not in i for i in flat)
    assert [i["id"] for i in floor] == ["n3d", "both"] and all("position" not in i and "rect" not in i for i in floor)
    assert floor[0]["place_3d"] == {"at": [3, 3], "size": [4, 1], "elevation": 0, "yaw": 0, "upright": False}


def test_an_expression_counter_reads_the_recorded_dashboard_rows():
    pd = pytest.importorskip("pandas")
    layout, recorder = with_items(items=[{"id": "e1", "kind": "counter", "position": [1, 1],
                                          "source": {"of": "expr", "expr": "1"}}])
    frame = {"dashboard": pd.DataFrame({"Widget": ["@e1"] * 2 + ["kpi"], "Series": [""] * 3,
                                        "Time": [0.0, 100.0, 0.0], "Value": [1.0, 7.0, 9.0], "Run": [1, 1, 1]})}
    series = player._counter_series(frame)
    assert series == {"@e1": ([0.0, 100.0], [1.0, 7.0])}
    texts = [f["gv"]["e1"] for f in tape.TapeWriter(layout, "schematic", series=series).run(recorder)["frames"]]
    assert texts[0] == "1" and texts[-1] == "7"
    bare = tape.TapeWriter(layout, "schematic").run(recorder)["frames"]
    assert {f["gv"]["e1"] for f in bare} == {"--"}


def test_an_expression_counter_of_a_run_below_series_carries_the_reason_once_for_the_page():
    layout, recorder = with_items(items=[{"id": "e1", "kind": "counter", "position": [1, 1],
                                          "source": {"of": "expr", "expr": "1"}},
                                         {"id": "w1", "kind": "counter", "position": [1, 9],
                                          "source": {"of": "wip"}}])
    page = player.build_player(layout, {BASELINE: recorder}, view="schematic")
    by_id = {item["id"]: item for item in data_of(page)["gx"]}
    assert by_id["e1"]["u"] == graphics.UNRECORDED_LINE and "u" not in by_id["w1"]


def test_player_text_is_never_below_a_block_label_and_only_scales_up():
    layout, recorder = with_items()
    page = player.build_player(layout, {BASELINE: recorder}, view="schematic")
    assert "Math.max(11, size * Math.max(1, Math.min(s, 3)))" in page
    assert "Math.max(11, Math.min(h * 0.8" in page and "Math.max(6," not in page


def test_a_refused_image_never_reaches_pics():
    bad = [{"id": "s", "kind": "image", "rect": [0, 0, 9, 9], "image": {"svg": "<svg onload='x()'></svg>"}},
           {"id": "p", "kind": "image", "rect": [0, 0, 9, 9], "image": {"png": "data:image/png;base64,AAAA"}},
           {"id": "q", "kind": "image", "rect": [0, 0, 9, 9], "image": {"path": "secret.png"}},
           {"id": "ok", "kind": "image", "rect": [0, 0, 9, 9], "image": {"png": png()}}]
    layout, recorder = with_items(items=bad)
    data = data_of(player.build_player(layout, {BASELINE: recorder}, view="schematic"))
    assert [item.get("i") for item in data["gx"]] == [None, None, None, 0]
    assert data["pics"] == [bad[3]["image"]["png"]]


def test_text_from_the_model_is_escaped_by_the_embed_rule():
    hostile = "</script><script>alert(1)</script> & <b>"
    layout, recorder = with_items(items=[
        {"id": "n", "kind": "text", "position": [1, 1], "text": hostile},
        {"id": "z", "kind": "zone", "rect": [0, 0, 5, 5], "title": "</script>"},
        {"id": "c", "kind": "counter", "position": [2, 2], "label": "</script>",
         "source": {"of": "wip"}}])
    page = player.build_player(layout, {BASELINE: recorder}, view="schematic")
    block = TAPE_BLOCK.search(page).group(1)
    assert "</script" not in block and "<script" not in block and "<b>" not in block
    assert page.count("</script>") == page.replace(block, "").count("</script>")
    assert data_of(page)["gx"][0]["text"] == hostile
    assert page.isascii()


def test_a_model_without_graphics_builds_the_page_it_always_did():
    for model in ("single_server.json", "two_cell_line.json"):
        layout, recorder = recorded(model)
        page = player.build_player(layout, {BASELINE: recorder}, title=model)
        assert "gx" not in data_of(page) and "gv" not in page and "function gdraw" not in page
        # annotations that are notes without a drawable place, or none at all, change nothing either
        quiet = copy.deepcopy(layout)
        quiet["annotations"] = [{"id": "x", "kind": "text", "text": "no place"}]
        assert player.build_player(quiet, {BASELINE: recorder}, title=model) == page


@pytest.mark.parametrize("model", ("single_server.json", "two_cell_line.json"))
def test_the_hosted_site_without_graphics_is_byte_identical_to_base(model):
    layout, recorder = recorded(model)
    site = player.build_player_site(layout, {BASELINE: recorder}, title=model)
    stored = (HERE / "data" / "player_base" / ("site_" + model[:-5] + ".sha256")).read_text().strip()
    assert site_hash(site) == stored


def test_the_hosted_site_draws_the_graphics_from_the_same_data_under_its_policy():
    layout, recorder = with_items(items=[*ITEMS, {"id": "p1", "kind": "image", "rect": [0, 0, 9, 9],
                                                  "image": {"png": png()}}])
    site = player.build_player_site(layout, {BASELINE: recorder}, view="schematic")
    page = site["index.html"].decode("ascii")
    joined = b"".join(body for name, body in sorted(site.items()) if name.startswith("data/")).decode("ascii")
    data = json.loads(joined)
    assert len(data["gx"]) == 7 and all("gv" in f for f in data["runs"][BASELINE]["frames"])
    assert "function gdraw" in page and "'sha256-%s'" % player.csp_hash(
        re.findall(r"<script>(.*?)</script>", page, re.S)[-1]) in page
    policy = re.search(r'Content-Security-Policy" content="([^"]*)"', page).group(1)
    assert "img-src data:" in policy and "default-src 'none'" in policy
    assert "unsafe" not in policy and "http" not in policy
    # no inline style, handler or second script block came with the drawer
    assert not re.search(r"\son[a-z]+\s*=|\sstyle\s*=", page.split("</head>")[1])
    plain, _ = recorded("two_cell_line.json")
    quiet = player.build_player_site(plain, {BASELINE: recorded("two_cell_line.json")[1]}, view="schematic")
    assert len(re.findall(r"<script", page)) == len(re.findall(r"<script", quiet["index.html"].decode("ascii")))


def test_two_largest_images_fit_the_mailed_page():
    # A PNG whose data URI is exactly 512,000 characters: the header is real, the rest is padding.
    head = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", 100, 100) + b"\x08\x02\x00\x00\x00"
    body = head + b"\x00" * ((512_000 - len("data:image/png;base64,")) // 4 * 3 - len(head))
    uri = "data:image/png;base64," + base64.b64encode(body).decode("ascii")
    assert 511_900 < len(uri) <= 512_000
    layout, recorder = with_items(items=[
        {"id": "b1", "kind": "image", "rect": [0, 0, 9, 9], "image": {"png": uri}},
        {"id": "b2", "kind": "image", "rect": [20, 0, 9, 9], "image": {"png": uri}}])
    page = player.build_player(layout, {BASELINE: recorder}, view="schematic")
    data = data_of(page)
    assert len(data["pics"]) == 2 and len(page) < player.MAX_BYTES


def test_naga_run_player_reads_no_file_for_graphics(tmp_path, monkeypatch):
    layout = json.loads((MODELS / "single_server.json").read_text(encoding="utf-8"))
    layout["annotations"] = [{"id": "p", "kind": "image", "rect": [0, 0, 9, 9], "image": {"path": "secret.svg"}},
                             {"id": "t", "kind": "text", "position": [5, 5], "text": "hello"}]
    (tmp_path / "secret.svg").write_text(SVG.replace("#2a9d8f", "#010203") + "<!--SENTINEL-->", encoding="utf-8")
    (tmp_path / "m.json").write_text(json.dumps(layout), encoding="utf-8")
    real = netguard.read_caller_file

    def watch(path, *args, **kwargs):
        assert Path(path).name != "secret.svg"
        return real(path, *args, **kwargs)

    monkeypatch.setattr(netguard, "read_caller_file", watch)
    out = tmp_path / "p.html"
    assert api.main([str(tmp_path / "m.json"), "--replications", "1", "--run-length", "20", "--warmup", "0",
                     "--player", str(out)]) == 0
    page = out.read_text(encoding="ascii")
    data = data_of(page)
    assert [item["id"] for item in data["gx"]] == ["p", "t"] and "i" not in data["gx"][0]
    assert "SENTINEL" not in page and "010203" not in page and data["pics"] == []
