"""Graphic items on the canvas and in the 3D view: the kinds, their places, the checks (images
included), a counter's value and text, and `drawable`, the one list every drawer reads.

A graphic is an entry of the model's `annotations` list. The run never reads one; a bad one is
the warning W_GRAPHIC and the drawers leave it (or its bad part) out, so it never blocks a run.

    check_graphic(entry)            plain reasons the item cannot be drawn as written ([] = good)
    checked_image(image)            {"svg", "w", "h"} or {"png", "w", "h"} from the header, or None
    drawable(annotations, view)     the items with a place in "2d" or "3d", checked, defaults filled
    clean(entry)                    a copy of an item without its bad style values (defaults apply)
    over_budget(annotations)        {index} of the images the model's budget leaves undrawn
    raster_size(image)              the (w, h) in whole px an image is decoded at, sides capped
    block_resources(layout)         {block: the resource it seizes, or ""}, for `counter_value`
    counter_value(entry, state, kpis, series, blocks=None)   a counter's value now, or None
    counter_text(entry, value)      "<label> <value> <unit>", "--" (or its `empty` text) for no value
    build_counter_exprs(layout)     the compiled `expr` counters, sampled as series "@<id>"

Images are embedded in the model (a PNG data URI or SVG text), so a model file names no file to
read. A PNG is judged from its first 24 bytes (the signature and the IHDR size): no decoder ever
sees the pixels here. No Qt; only `build_counter_exprs` reaches beyond `svgsafe` (the expression compiler).
"""
from __future__ import annotations

import base64
import copy
import hashlib
import math
import re
import struct
from typing import Mapping


__all__ = ["GRAPHIC_KINDS", "COUNTER_SOURCES", "IMAGE_MAX_CHARS", "IMAGES_MAX_CHARS",
           "IMAGE_MAX_SIDE", "IMAGES_MAX_PIXELS", "PNG_FILE_MAX_BYTES", "FONT_SIZE_MAX",
           "COUNTER_PREFIX", "UNRECORDED_LINE", "PLACE_MAX_SIZE", "DECIMALS_MAX", "check_graphic",
           "checked_image", "drawable", "clean", "over_budget", "raster_size", "block_resources", "counter_value", "counter_text",
           "build_counter_exprs"]

GRAPHIC_KINDS = ("text", "frame", "counter", "image", "arrow", "zone")
COUNTER_SOURCES = ("count", "queue", "busy", "util", "wip", "created", "completed", "expr")
IMAGE_MAX_CHARS = 512_000           # one image: the whole data URI, or the SVG text
IMAGES_MAX_CHARS = 2_000_000        # all the images of a model
IMAGE_MAX_SIDE = 4096               # px, read from a PNG's header
# All the images of a model, decoded: the sum of width*height of what is drawn (64 MB at 8 bits
# per channel, up to twice that at 16). An SVG counts at its declared size with each side capped at IMAGE_MAX_SIDE (`raster_size`).
IMAGES_MAX_PIXELS = IMAGE_MAX_SIDE * IMAGE_MAX_SIDE
FONT_SIZE_MAX = 200
UNRECORDED_LINE = "Run with series logging to record this value."
COUNTER_PREFIX = "@"                # an expression counter's series is "@<id>"
PLACE_MAX_SIZE = 1000.0             # m, either side of a 3D place
DECIMALS_MAX = 4

_PNG_URI = "data:image/png;base64,"
# The largest PNG file whose base64 data URI still fits IMAGE_MAX_CHARS.
PNG_FILE_MAX_BYTES = (IMAGE_MAX_CHARS - len(_PNG_URI)) // 4 * 3
_PNG_HEAD = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR"
_HEAD_CHARS = 32                    # 24 bytes of base64: signature, IHDR length and tag, w, h
_BASE64 = re.compile(r"[A-Za-z0-9+/]*={0,2}")
_LENGTH = re.compile(r"\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*(px)?\s*")
# The 2D place each kind reads; a 3D place is `place_3d` for every kind.
_PLACE_2D = {"text": "position", "counter": "position", "frame": "rect", "image": "rect",
             "zone": "rect", "arrow": "points"}
_NEEDS = {"count": "block", "queue": "block", "busy": "resource"}
_FROM_KPIS = ("wip", "created", "completed")


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _numbers(value, n: int) -> bool:
    return isinstance(value, (list, tuple)) and len(value) == n and all(_number(v) for v in value)


def _has_2d(entry: dict) -> bool:
    key = _PLACE_2D.get(entry.get("kind"))
    if key is None or key not in entry:
        return False
    value = entry[key]
    if key == "points":
        return isinstance(value, (list, tuple)) and len(value) == 2 \
            and all(_numbers(p, 2) for p in value)
    return _numbers(value, 2 if key == "position" else 4)


def _place_3d_reasons(place) -> list[str]:
    if not isinstance(place, dict):
        return ["its 3D place is not an object"]
    out = []
    if not _numbers(place.get("at"), 2):
        out.append("its 3D place needs at: two finite numbers")
    size = place.get("size")
    if not (_numbers(size, 2) and all(0 < s <= PLACE_MAX_SIZE for s in size)):
        out.append(f"its 3D size must be two numbers above 0 and at most {PLACE_MAX_SIZE:g} m")
    for key in ("elevation", "yaw"):
        if key in place and not _number(place[key]):
            out.append(f"its 3D {key} must be a number")
    if "upright" in place and not isinstance(place["upright"], bool):
        out.append("its 3D upright must be true or false")
    return out


def _decimals_ok(entry: dict) -> bool:
    d = entry.get("decimals", 0)
    return isinstance(d, int) and not isinstance(d, bool) and 0 <= d <= DECIMALS_MAX


_COLOUR = re.compile(r"#[0-9A-Fa-f]{3,8}|[A-Za-z]{3,24}")
# key -> (kinds that read it, test, the reason). A bad value is dropped by `clean`, so the
# drawers and Properties use their defaults; the run never reads any of them.
_STYLE = {
    "font_size": (("text", "counter"), lambda v: _number(v) and 1 <= v <= FONT_SIZE_MAX,
                  f"its font size must be a number from 1 to {FONT_SIZE_MAX}"),
    "opacity": (("frame", "image", "arrow", "zone"), lambda v: _number(v) and 0 <= v <= 1,
                "its opacity must be a number from 0 to 1"),
    "color": (GRAPHIC_KINDS, lambda v: isinstance(v, str) and (not v or _COLOUR.fullmatch(v)),
              "its colour must be text like #1E88E5"),
    "title": (("frame", "zone"), lambda v: isinstance(v, str), "its title is not text"),
    "text": (("text",), lambda v: isinstance(v, str), "its text is not text"),
    "label": (("counter",), lambda v: isinstance(v, str), "its label is not text"),
    "unit": (("counter",), lambda v: isinstance(v, str), "its unit is not text"),
    "empty": (("counter",), lambda v: isinstance(v, str), "its empty text is not text"),
}


def _bad_style(entry: dict) -> list[tuple[str, str]]:
    kind = entry.get("kind")
    return [(key, why) for key, (kinds, ok, why) in _STYLE.items()
            if kind in kinds and key in entry and not ok(entry[key])]


def clean(entry: dict) -> dict:
    """A shallow copy of *entry* without its bad style values (font size, opacity, colour,
    title, text, label, unit), a bad 2D place and a bad decimals, so a reader's `.get(key, default)` takes
    the default."""
    out = dict(entry)
    for key, _why in _bad_style(entry):
        del out[key]
    place = _PLACE_2D.get(entry.get("kind"))
    if place in out and not _has_2d(entry):
        del out[place]
    if entry.get("kind") == "counter" and not _decimals_ok(entry):
        out.pop("decimals", None)
    return out


def _source_reasons(source) -> list[str]:
    if not isinstance(source, dict):
        return ["it has no source"]
    of = source.get("of")
    if of not in COUNTER_SOURCES:
        return [f"its source must be one of {', '.join(COUNTER_SOURCES)}"]
    if of == "util":
        named = [k for k in ("resource", "block") if isinstance(source.get(k), str) and source[k]]
        return [] if len(named) == 1 else ["its utilisation needs a resource or a block"]
    if of == "expr":
        text = source.get("expr")
        if not (isinstance(text, str) and text.strip()):
            return ["its expression is empty"]
        from nagasim.core.expressions import ExpressionError, compile_expression   # lazy: heavy
        try:
            compile_expression(text)
        except ExpressionError:
            return ["its expression does not compile"]
        return []
    key = _NEEDS.get(of)
    if key and not (isinstance(source.get(key), str) and source[key]):
        return [f"its source needs a {key}"]
    return []


def _faults(entry: dict) -> tuple[list[str], list[str], list[str]]:
    """(reasons that keep it out of 2D, out of 3D, and the rest, which are repaired)."""
    two_d, three_d, other = [], [], []
    has_3d = "place_3d" in entry
    if has_3d:
        three_d += _place_3d_reasons(entry["place_3d"])
    if _PLACE_2D.get(entry.get("kind")) in entry and not _has_2d(entry):
        two_d.append(f"its {_PLACE_2D[entry['kind']]} is not valid")
    elif not has_3d and not _has_2d(entry):
        two_d.append("it has no place")
    kind = entry.get("kind")
    if kind == "counter":
        other += _source_reasons(entry.get("source"))
        if not _decimals_ok(entry):
            other.append(f"its decimals must be a whole number from 0 to {DECIMALS_MAX}")
    other += [why for _key, why in _bad_style(entry)]
    if kind == "image" and checked_image(entry.get("image")) is None:
        other.append("its picture is not a PNG or SVG it can trust, or is too large")
    return two_d, three_d, other


def check_graphic(entry: dict) -> list[str]:
    """Plain reasons *entry* cannot be drawn as written; [] when it can. An unknown kind is
    E_ANNOTATION_KIND's, not a reason here."""
    if not isinstance(entry, dict) or entry.get("kind") not in GRAPHIC_KINDS:
        return []
    two_d, three_d, other = _faults(entry)
    return two_d + three_d + other


def _png_size(uri: str) -> tuple[int, int] | None:
    if len(uri) > IMAGE_MAX_CHARS or not uri.startswith(_PNG_URI):
        return None
    payload = uri[len(_PNG_URI):]
    if len(payload) < _HEAD_CHARS or len(payload) % 4 or not _BASE64.fullmatch(payload):
        return None
    # Only the header's 32 characters are decoded; the pixels are never read here.
    head = base64.b64decode(payload[:_HEAD_CHARS], validate=True)
    if head[:16] != _PNG_HEAD:
        return None
    w, h = struct.unpack(">II", head[16:24])
    return (w, h) if 1 <= w <= IMAGE_MAX_SIDE and 1 <= h <= IMAGE_MAX_SIDE else None


def _length(text) -> float | None:
    found = _LENGTH.fullmatch(text) if isinstance(text, str) else None
    value = float(found.group(1)) if found else None
    return value if value and math.isfinite(value) else None


def _svg_size(text: str) -> tuple[float, float] | None:
    # A UTF-8 character is at most 4 bytes: the cap here is in characters, check_svg's in bytes.
    import xml.etree.ElementTree as ET

    from nagasim.core.svgsafe import check_svg

    if len(text) > IMAGE_MAX_CHARS or check_svg(text, max_bytes=4 * IMAGE_MAX_CHARS):
        return None
    root = ET.fromstring(text)      # safe: check_svg refused any doctype or entity
    w, h = _length(root.get("width")), _length(root.get("height"))
    if w and h:
        return w, h
    box = (root.get("viewBox") or "").replace(",", " ").split()
    try:
        bw, bh = (float(v) for v in box[2:4]) if len(box) == 4 else (0.0, 0.0)
    except ValueError:
        return None
    return (bw, bh) if bw > 0 and bh > 0 and math.isfinite(bw * bh) else None


def checked_image(image) -> dict | None:
    """`{"svg": text, "w", "h"}` (floats, from the root's width/height or viewBox) or
    `{"png": uri, "w", "h"}` (ints, from the PNG header), else None: not a dict of exactly one
    of `svg`/`png`, an SVG `check_svg` refuses, not a PNG data URI, over IMAGE_MAX_CHARS
    characters, or a side over IMAGE_MAX_SIDE px. Never decodes pixels."""
    if not isinstance(image, dict) or len(image) != 1:
        return None
    (key, value), = image.items()
    if not isinstance(value, str) or key not in ("svg", "png"):
        return None
    size = _sized(key, value)
    if size is None:
        return None
    return {key: value, "w": size[0], "h": size[1]}


_SIZES: dict[str, tuple | None] = {}


def _sized(key: str, value: str):
    # Validation, the canvas and Properties judge the same text on every refresh: remember the
    # verdict by the text's hash (a few entries; an SVG is a parse, a PNG a base64 check).
    token = hashlib.sha1(f"{key}:{value}".encode("utf-8", "surrogatepass")).hexdigest()
    if token not in _SIZES:
        if len(_SIZES) >= 64:
            _SIZES.pop(next(iter(_SIZES)))
        _SIZES[token] = _svg_size(value) if key == "svg" else _png_size(value)
    return _SIZES[token]


def raster_size(image: dict) -> tuple[int, int]:
    """The (w, h) in whole px a `checked_image` result is decoded or rasterised at: a PNG as it
    is, an SVG at its declared size scaled down so no side passes IMAGE_MAX_SIDE (a big
    declared size is never refused). This is the cost `over_budget` counts."""
    w, h = image["w"], image["h"]
    shrink = max(1.0, w / IMAGE_MAX_SIDE, h / IMAGE_MAX_SIDE)
    return max(1, int(w / shrink)), max(1, int(h / shrink))


def over_budget(annotations) -> set[int]:
    """The list positions of the images the model's budget leaves undrawn: in file order,
    whatever the view, an image that passes `checked_image` is taken while the characters stay
    within IMAGES_MAX_CHARS and the pixels within IMAGES_MAX_PIXELS in all."""
    out, chars, pixels = set(), 0, 0
    for index, entry in enumerate(annotations or ()):
        if not isinstance(entry, dict) or entry.get("kind") != "image":
            continue
        checked = checked_image(entry.get("image"))
        if checked is None:
            continue
        size = len(checked.get("png") or checked.get("svg"))
        w, h = raster_size(checked)
        if chars + size > IMAGES_MAX_CHARS or pixels + w * h > IMAGES_MAX_PIXELS:
            out.add(index)
        else:
            chars, pixels = chars + size, pixels + w * h
    return out


def drawable(annotations: list, view: str) -> list[dict]:
    """The items of *annotations* that have a good place for *view* ("2d" or "3d"), in file
    order, each a deep copy with its defaults filled: `place_3d` elevation 0, yaw 0, upright
    false; a bad style value or decimals left out (the drawer's default applies). An image that
    fails `checked_image`, or that the model's budget (`over_budget`, counted over the whole
    list whatever the view) leaves out, keeps its place but loses `image` (an empty frame)."""
    if view not in ("2d", "3d"):
        raise ValueError(f"view must be 2d or 3d, not {view!r}")
    skipped = over_budget(annotations)
    out = []
    for index, entry in enumerate(annotations or ()):
        if not isinstance(entry, dict) or entry.get("kind") not in GRAPHIC_KINDS:
            continue
        two_d, three_d, _other = _faults(entry)
        if view == "2d" and (two_d or not _has_2d(entry)):
            continue
        if view == "3d" and ("place_3d" not in entry or three_d):
            continue
        item = copy.deepcopy(clean(entry))
        if view == "3d":
            item["place_3d"] = {"elevation": 0, "yaw": 0, "upright": False, **item["place_3d"]}
        if item["kind"] == "counter":
            item["decimals"] = item.get("decimals", 0)
        if "image" in item and (item["kind"] != "image" or index in skipped
                                or checked_image(item["image"]) is None):
            del item["image"]
        out.append(item)
    return out


def block_resources(layout: dict) -> dict[str, str]:
    """`{block: the resource its resource_name seizes, or ""}` for the model's own blocks: what
    `counter_value` takes as *blocks* (a block's utilisation, an empty block's 0)."""
    out = {}
    for block in (layout or {}).get("blocks") or ():
        if isinstance(block, dict) and isinstance(block.get("name"), str):
            name = (block.get("params") or {}).get("resource_name")
            out[block["name"]] = name if isinstance(name, str) else ""
    return out


def counter_value(entry: dict, state: dict, kpis: dict, series: Mapping[str, float],
                  blocks: Mapping[str, str] | None = None) -> float | None:
    """A counter's value at a frame, or None: *entry* is the counter (its `source` and `id`) or
    its source itself (then carrying the counter's `id` for `expr`). *state* is
    `Timeline.state_at`, *kpis* `playback.kpi_snapshot`, *series* `{"@<id>": latest value}`.
    *blocks* (`block_resources`) names the model's blocks: without it an unknown block and an
    empty one both read None; with it an empty block reads 0, and a block's utilisation is its
    entities in service over the capacity of the resource it seizes, in percent."""
    source = entry.get("source") if isinstance(entry.get("source"), dict) else entry
    of = source.get("of")
    state = state or {}
    if of in _FROM_KPIS:
        value = (kpis or {}).get(of)
    elif of == "expr":
        value = series.get(COUNTER_PREFIX + str(entry.get("id", "")))
    elif of in ("count", "queue"):
        block = source.get("block")
        found = state.get("counts" if of == "count" else "queues", {}).get(block)
        if found is None and blocks is not None and block in blocks:
            found = 0
        value = len(found) if of == "queue" and isinstance(found, (list, tuple)) else found
    elif of == "busy" or (of == "util" and source.get("resource")):
        held = state.get("resources", {}).get(source.get("resource"))
        value = None if not isinstance(held, dict) else held.get("busy") if of == "busy" \
            else _percent(held.get("busy"), held.get("capacity"))
    elif of == "util" and blocks is not None and source.get("block") in blocks:
        block = source["block"]
        held = state.get("resources", {}).get(blocks[block])
        busy = state.get("in_service", {}).get(block, 0)
        value = _percent(busy, held.get("capacity")) if isinstance(held, dict) else None
    else:
        value = None
    return float(value) if _number(value) else None


def _percent(busy, capacity) -> float | None:
    return busy / capacity * 100 if _number(busy) and _number(capacity) and capacity > 0 else None


def counter_text(entry: dict, value: float | None) -> str:
    """`"<label> <value> <unit>"` without empty parts, the value with the counter's `decimals`
    (0 for a bad one), "--" for None, or `"<label> <empty>"` for None when the counter has an
    `empty` text. Never a format string from the file."""
    decimals = entry.get("decimals", 0) if _decimals_ok(entry) else 0
    empty = entry.get("empty")
    if value is None and isinstance(empty, str) and empty.strip():
        # D1722: a counter that names its no-value state ("free") shows that word alone.
        parts = [entry.get("label"), empty]
        return " ".join(p.strip() for p in parts if isinstance(p, str) and p.strip())
    shown = "--" if value is None else f"{value:.{decimals}f}"
    parts = [entry.get("label"), shown, entry.get("unit")]
    return " ".join(p.strip() for p in parts if isinstance(p, str) and p.strip())


def build_counter_exprs(layout: dict) -> list[tuple[str, list[tuple[str, object]]]]:
    """`[("@<id>", [("", compiled expression)])]` for each `expr` counter of the top-level
    `annotations`, the shape `timeseries.build_dashboard_widgets` returns so the sampler takes
    them with the widgets (D1553). An expression that does not compile is left out (the item
    then shows "--"); W_GRAPHIC warns of it (`_source_reasons`); an unknown name only logs once at run time."""
    from nagasim.core.expressions import ExpressionError, compile_expression
    out = []
    for entry in (layout or {}).get("annotations") or ():
        if not isinstance(entry, dict) or entry.get("kind") != "counter":
            continue
        source = entry.get("source")
        if not (isinstance(source, dict) and source.get("of") == "expr"
                and isinstance(entry.get("id"), str) and isinstance(source.get("expr"), str)):
            continue
        try:
            out.append((COUNTER_PREFIX + entry["id"], [("", compile_expression(source["expr"]))]))
        except ExpressionError:
            continue
    return out
