"""Carriers and tools for handling small parts (D1736-D1738, D1750-D1754): the one reading of a
carrier (an Entities row's `carrier`) and of a robot block's `tool`, shared by the engine (how
many parts a tool picks, where the pockets are) and the 3D view (what it draws). Pure: no Qt.

Both use one slot layout, in metres from the middle, x along the carrier (or the robot's x), y
across: `{"row": {"count", "pitch"}}` (centred); `{"grid": {"rows", "cols", "pitch": [along,
across]}}` (centred, row by row along x); `{"offsets": [[x, y], [x, y, angle_deg], ...]}`;
`{"ring": {"count", "radius" | "pitch" | "gap", "centre"}}` (`count` places on a circle, the
first on +x, counter-clockwise, with an optional extra place in the middle listed first); or
`{"layers": [layout, ...]}`, flat layouts filled bottom first. Each place carries an angle (0
unless an offset or a slot's `angle` names one).

A ring's `pitch` is the distance between neighbouring centres S: radius = S / (2 sin(pi / count))
(0 for one place), at least S with a centre place. `gap` is the clear space between neighbours,
S = place size + gap, the place size being a pocket's or a cup's diameter (a rect pocket's
diagonal, so a turned pocket never overlaps).

A carrier may size its outline from its layout (`outline: "rect" | "round"`): the outline wraps
every place's pocket (turned by its angle) and its pitch cell (a grid's or row's pitch square, a
ring's circle of diameter S), centred on the middle, plus `margin` (clearance inside the wall)
and `wall` on each side.
"""
from __future__ import annotations

import json
import math
from typing import NamedTuple

from nagasim.core.utils import is_finite_number

__all__ = ["SHAPES", "LAYOUT_SCHEMA", "CARRIER_SCHEMA", "TOOL_SCHEMA", "Slot", "Carrier", "Cup",
           "Tool", "layout_places", "read_carrier", "carriers_of", "read_tool", "reach_margin", "carrier_look",
           "carrier_form", "look_of_form", "family", "tool_cups", "tool_angle", "turned",
           "tool_look", "tool_form", "look_of_tool", "tool_size", "TOOL_PREFIX", "TOOL_PLATE_M",
           "TOOL_STEM_M", "SOLID_PREFIX"]

SHAPES = ("tray", "tote", "crate")
CARRIER_PREFIX = "carrier:"
TOOL_PREFIX = "tool:"
# An entity type whose `shape` names a solid (`entity_forms.SOLIDS`) draws as `solid:` and the
# solid (D1850); its layout is a carton's, so it is here beside the carrier prefix `family` reads.
SOLID_PREFIX = "solid:"
# A described tool's drawn plate thickness and the stem standing on it (D1804): drawn only.
TOOL_PLATE_M = 0.012
TOOL_STEM_M = 0.35
# The cup the 3D view draws when a tool names none.
CUP_RADIUS_M = 0.016
CUP_HEIGHT_M = 0.015

_NUMBER = {"type": "number"}
_LENGTH = {"type": "number", "minimum": 0}
SHAPE_SCHEMA = {
    "type": "object",
    "description": "A rectangle {rect: [length, width]} or a circle {round: radius}, in metres.",
    "properties": {"rect": {"type": "array", "items": _LENGTH, "minItems": 2, "maxItems": 2},
                   "round": _LENGTH},
    "minProperties": 1, "maxProperties": 1, "additionalProperties": False,
}
_FLAT_LAYOUTS = {
    "row": {"type": "object", "properties": {"count": {"type": "integer", "minimum": 1},
                                             "pitch": {"type": "number", "minimum": 0}},
            "required": ["count"], "additionalProperties": False},
    "grid": {"type": "object",
             "properties": {"rows": {"type": "integer", "minimum": 1},
                            "cols": {"type": "integer", "minimum": 1},
                            "pitch": {"type": "array", "items": _NUMBER,
                                      "minItems": 2, "maxItems": 2}},
             "required": ["rows", "cols", "pitch"], "additionalProperties": False},
    "offsets": {"type": "array", "minItems": 1,
                "items": {"type": "array", "items": _NUMBER, "minItems": 2, "maxItems": 3}},
    "ring": {"type": "object",
             "description": "count places on a circle, sized by one of radius, pitch (centre "
                            "to centre) or gap (edge to edge); centre adds a place in the middle.",
             "properties": {"count": {"type": "integer", "minimum": 1}, "radius": _LENGTH,
                            "pitch": _LENGTH, "gap": _LENGTH, "centre": {"type": "boolean"}},
             "required": ["count"], "additionalProperties": False,
             "oneOf": [{"required": [k]} for k in ("radius", "pitch", "gap")]},
}
LAYOUT_SCHEMA = {
    "type": "object",
    "description": "Places in metres from the middle (x along, y across): a centred row, a "
                   "centred grid listed row by row, explicit offsets [x, y] or [x, y, angle], "
                   "a ring, or layers of these filled bottom first.",
    "properties": {
        **_FLAT_LAYOUTS,
        "layers": {"type": "array", "minItems": 1,
                   "items": {"type": "object", "properties": _FLAT_LAYOUTS,
                             "minProperties": 1, "maxProperties": 1,
                             "additionalProperties": False}},
    },
    "additionalProperties": False,
}
CARRIER_SCHEMA = {
    "type": "object",
    "description": "Draw this type as a carrier (D1736): a tray, tote or crate at the row's "
                   "size, with pockets at `slots` (none: an open carrier). Empty or absent: the "
                   "type keeps its usual look. Optional: an `outline` given or sized from the "
                   "slots, `wall` and `margin`, a `pocket` shape, and each slot's `capacity`, "
                   "`type` and fill `priority` (D1750-D1752).",
    "properties": {
        "shape": {"type": "string", "enum": list(SHAPES)},
        "slots": LAYOUT_SCHEMA,
        "outline": {"description": "\"rect\" or \"round\": sized from the slots; or a given "
                                   "{rect: [length, width]} or {round: radius}.",
                    "anyOf": [{"type": "string", "enum": ["rect", "round"]}, SHAPE_SCHEMA]},
        "wall": {**_LENGTH, "description": "Wall thickness, metres (0)."},
        "margin": {**_LENGTH, "description": "Clearance between the slots and the wall, metres (0)."},
        "pocket": SHAPE_SCHEMA,
        "capacity": {"type": "integer", "minimum": 1,
                     "description": "Parts a slot holds, stacked (1)."},
        "type": {"type": ["string", "null"],
                 "description": "The part type a slot takes; null takes any (null)."},
        "per_slot": {"type": "array",
                     "description": "Per slot, by its index in load order: its own capacity, "
                                    "type, priority (lowest fills first; default its layer), "
                                    "angle and pocket.",
                     "items": {"type": "object",
                               "properties": {"index": {"type": "integer", "minimum": 0},
                                              "capacity": {"type": "integer", "minimum": 1},
                                              "type": {"type": ["string", "null"]},
                                              "priority": {"type": "integer"},
                                              "angle": _NUMBER, "pocket": SHAPE_SCHEMA},
                               "required": ["index"], "additionalProperties": False}},
    },
    "additionalProperties": False,
}
TOOL_SCHEMA = {
    "type": "object",
    "description": "The robot's tool (D1737, D1753): its cups as a layout (a third offset value "
                   "turns the part a cup holds), the tool's turn about the flange in degrees, "
                   "the tool centre `tcp` [x, y] the robot is commanded with, the cup's radius, "
                   "height and held height, and the plate. Empty: one part at a time, no tool "
                   "drawn.",
    "properties": {
        "cups": LAYOUT_SCHEMA, "angle": {"type": "number"},
        "tcp": {"type": "array", "items": _NUMBER, "minItems": 2, "maxItems": 2},
        "cup": {"type": "object",
                "properties": {
                    "radius": _LENGTH,
                    "height": {**_LENGTH, "description": "The cup's length when it holds nothing "
                               "(extended): its lip meets the part there."},
                    "held_height": {**_LENGTH, "description": "The cup's length while its vacuum "
                                    "holds a part (retracted), default half the height: the part "
                                    "rides up by the cup's stroke, height minus held_height, "
                                    "clear of the parts beside it (D1894). Drawn only."}},
                "additionalProperties": False},
        "plate": SHAPE_SCHEMA,
    },
    "additionalProperties": False,
}


class Slot(NamedTuple):
    """One pocket of a carrier, in load order."""
    x: float
    y: float
    angle: float
    capacity: int
    type: str | None
    priority: int
    pocket: tuple | None


class Carrier(NamedTuple):
    """A read `carrier`: `outline` is ("rect", (length, width)), ("round", radius) or None (the
    row's size rules); `pocket` ("rect", (l, w)), ("round", r) or None."""
    shape: str
    outline: tuple | None
    wall: float
    margin: float
    pocket: tuple | None
    slots: tuple


class Cup(NamedTuple):
    radius: float
    height: float
    held_height: float


class Tool(NamedTuple):
    """A read `tool`: cups `(x, y, angle_deg)` from the flange's middle before the tool's
    `angle`; `tcp` (x, y) in the same frame; `plate` as a pocket shape, None with no cups."""
    cups: tuple
    angle: float
    tcp: tuple
    cup: Cup
    plate: tuple | None


def _positive_int(value, what: str) -> int:
    if not (is_finite_number(value) and float(value) >= 1 and float(value) == int(value)):
        raise ValueError(f"{what} must be a whole number of 1 or more, not {value!r}")
    return int(value)


def _pitch(value, what: str) -> float:
    if not (is_finite_number(value) and float(value) >= 0):
        raise ValueError(f"{what} must be a number of 0 or more, not {value!r}")
    return float(value)


def _shape(spec, what: str) -> tuple:
    """("rect", (l, w)) or ("round", r) of a {rect: [l, w]} or {round: r}."""
    if not (isinstance(spec, dict) and len(spec) == 1 and set(spec) <= {"rect", "round"}):
        raise ValueError(f"{what} must be {{rect: [length, width]}} or {{round: radius}}")
    if "round" in spec:
        return ("round", _pitch(spec["round"], f"{what} radius"))
    rect = spec["rect"]
    if not (isinstance(rect, list) and len(rect) == 2):
        raise ValueError(f"{what} rect must be [length, width]")
    return ("rect", tuple(_pitch(v, f"{what} rect") for v in rect))


def _diameter(shape) -> float:
    kind, size = shape
    return 2.0 * size if kind == "round" else math.hypot(*size)


def _ring(body, size):
    if not isinstance(body, dict) or set(body) - {"count", "radius", "pitch", "gap", "centre"}:
        raise ValueError("ring must be {count, radius | pitch | gap, centre}")
    n = _positive_int(body.get("count"), "ring count")
    given = [k for k in ("radius", "pitch", "gap") if k in body]
    if len(given) != 1:
        raise ValueError("a ring takes one of radius, pitch or gap")
    centre = bool(body.get("centre", False))
    if given == ["radius"]:
        radius = _pitch(body["radius"], "ring radius")
        s = 2.0 * radius * math.sin(math.pi / n) if n > 1 else 0.0
    else:
        if given == ["pitch"]:
            s = _pitch(body["pitch"], "ring pitch")
        else:
            if size is None:
                raise ValueError("a ring by gap needs a place size (a pocket or a cup)")
            s = size + _pitch(body["gap"], "ring gap")
        radius = s / (2.0 * math.sin(math.pi / n)) if n > 1 else 0.0
        if centre:
            radius = max(radius, s)
    out = [(0.0, 0.0, 0.0)] if centre else []
    out += [(radius * math.cos(2 * math.pi * k / n), radius * math.sin(2 * math.pi * k / n), 0.0)
            for k in range(n)]
    return out, (("round", 0.5 * s) if s > 0 else None)


def _flat(kind, body, size):
    """The places of one flat layout and its pitch cell (None, or a shape about each place)."""
    if kind == "row":
        if not isinstance(body, dict):
            raise ValueError("row must be {count, pitch}")
        n = _positive_int(body.get("count"), "row count")
        p = _pitch(body.get("pitch", 0.0), "row pitch")
        return ([((k - (n - 1) / 2.0) * p, 0.0, 0.0) for k in range(n)],
                ("rect", (p, p)) if p > 0 else None)
    if kind == "grid":
        if not isinstance(body, dict):
            raise ValueError("grid must be {rows, cols, pitch: [along, across]}")
        rows = _positive_int(body.get("rows"), "grid rows")
        cols = _positive_int(body.get("cols"), "grid cols")
        pitch = body.get("pitch")
        if not (isinstance(pitch, list) and len(pitch) == 2):
            raise ValueError("grid pitch must be [along, across]")
        px, py = (_pitch(v, "grid pitch") for v in pitch)
        return ([((c - (cols - 1) / 2.0) * px, (r - (rows - 1) / 2.0) * py, 0.0)
                 for r in range(rows) for c in range(cols)],
                ("rect", (px, py)) if px > 0 or py > 0 else None)
    if kind == "offsets":
        if not isinstance(body, list) or not body:
            raise ValueError("offsets must be a list of [x, y] or [x, y, angle]")
        out = []
        for item in body:
            if not (isinstance(item, list) and len(item) in (2, 3)
                    and all(is_finite_number(v) for v in item)):
                raise ValueError(f"an offset is [x, y] or [x, y, angle], not {item!r}")
            out.append((float(item[0]), float(item[1]), float(item[2]) if len(item) == 3 else 0.0))
        return out, None
    if kind == "ring":
        return _ring(body, size)
    raise ValueError(f"unknown layout '{kind}'; known: row, grid, offsets, ring, layers")


def _one(spec):
    if not isinstance(spec, dict) or len(spec) != 1:
        raise ValueError("a layout is one of {row: ...}, {grid: ...}, {offsets: [...]}, "
                         "{ring: ...} or {layers: [...]}")
    (kind, body), = spec.items()
    return kind, body


def _layout(spec, size=None):
    """`[(x, y, angle, layer, cell), ...]` of a layout, in load order."""
    if not spec:
        return []
    kind, body = _one(spec)
    layers = body if kind == "layers" else None
    if layers is None:
        layers = [spec]
    elif not isinstance(layers, list) or not layers:
        raise ValueError("layers must be a list of layouts")
    out = []
    for level, layer in enumerate(layers):
        kind, body = _one(layer)
        if kind == "layers":
            raise ValueError("a layer is a row, grid, offsets or ring, not more layers")
        places, cell = _flat(kind, body, size)
        out += [(x, y, a, level, cell) for x, y, a in places]
    return out


def layout_places(spec, size: float | None = None) -> tuple[tuple[float, float, float], ...]:
    """The places `(x, y, angle_deg)` of a slot layout (module docstring), in load order; ()
    for an empty or absent one. *size* is a place's diameter, read by a ring's `gap`. Raises
    ValueError for a layout it cannot read."""
    return tuple((x, y, a) for x, y, a, _level, _cell in _layout(spec, size))


def _whole(value, what: str) -> int:
    if not (is_finite_number(value) and float(value) == int(value)):
        raise ValueError(f"{what} must be a whole number, not {value!r}")
    return int(value)


def _type(value, what: str):
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{what} must be a name or null, not {value!r}")
    return value


def _extent(x, y, angle, shape):
    """Half extents (along, across) and the farthest reach from the middle of *shape* placed
    at (x, y) turned by *angle* degrees."""
    kind, size = shape
    if kind == "round":
        return abs(x) + size, abs(y) + size, math.hypot(x, y) + size
    hl, hw = 0.5 * size[0], 0.5 * size[1]
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    ex, ey = abs(hl * c) + abs(hw * s), abs(hl * s) + abs(hw * c)
    far = max(math.hypot(x + i * hl * c - j * hw * s, y + i * hl * s + j * hw * c)
              for i in (-1, 1) for j in (-1, 1))
    return abs(x) + ex, abs(y) + ey, far


_PER_SLOT_KEYS = {"index", "capacity", "type", "priority", "angle", "pocket"}
_CARRIER_KEYS = {"shape", "slots", "outline", "wall", "margin", "pocket", "capacity", "type",
                 "per_slot"}


def carriers_of(layout: dict) -> dict:
    """{entity type, upper case: its `Carrier`} of the Entities rows with a `carrier`."""
    return {str(row["name"]).upper(): read_carrier(row["carrier"])
            for row in layout.get("entities") or []
            if isinstance(row, dict) and row.get("carrier")}


def read_carrier(spec) -> Carrier:
    """The `Carrier` of a carrier description (the `carrier` field of an Entities row; module
    docstring). Raises ValueError for one it cannot read."""
    if not isinstance(spec, dict) or set(spec) - _CARRIER_KEYS:
        raise ValueError("carrier must be {shape, slots, outline, wall, margin, pocket, "
                         "capacity, type, per_slot}")
    shape = str(spec.get("shape") or "tray")
    if shape not in SHAPES:
        raise ValueError(f"unknown carrier shape '{shape}'; known: {', '.join(SHAPES)}")
    pocket = _shape(spec["pocket"], "pocket") if spec.get("pocket") is not None else None
    places = _layout(spec.get("slots"), _diameter(pocket) if pocket else None)
    capacity = _positive_int(spec.get("capacity", 1), "carrier capacity")
    kind = _type(spec.get("type"), "carrier type")
    own = {}
    per_slot = spec.get("per_slot") or []
    if not isinstance(per_slot, list):
        raise ValueError("per_slot must be a list of {index, ...}")
    for item in per_slot:
        if not isinstance(item, dict) or set(item) - _PER_SLOT_KEYS:
            raise ValueError(f"a per_slot entry is {{{', '.join(sorted(_PER_SLOT_KEYS))}}}")
        i = _whole(item.get("index"), "per_slot index")
        if not 0 <= i < len(places) or i in own:
            raise ValueError(f"per_slot index {i} is not a slot, or is given twice")
        own[i] = item
    slots = []
    for i, (x, y, a, level, _cell) in enumerate(places):
        item = own.get(i, {})
        angle = item.get("angle", a)
        if not is_finite_number(angle):
            raise ValueError(f"slot {i} angle must be a number, not {angle!r}")
        slots.append(Slot(
            x, y, float(angle),
            _positive_int(item["capacity"], f"slot {i} capacity") if "capacity" in item else capacity,
            _type(item["type"], f"slot {i} type") if "type" in item else kind,
            _whole(item["priority"], f"slot {i} priority") if "priority" in item else level,
            _shape(item["pocket"], f"slot {i} pocket") if item.get("pocket") is not None else pocket))
    wall = _pitch(spec.get("wall", 0.0), "carrier wall")
    margin = _pitch(spec.get("margin", 0.0), "carrier margin")
    outline = spec.get("outline")
    if outline is None:
        pass
    elif outline in ("rect", "round"):
        reach = [(0.0, 0.0, 0.0)]
        for slot, (*_p, cell) in zip(slots, places):
            reach += [_extent(slot.x, slot.y, 0.0, cell)] if cell else []
            reach += [_extent(slot.x, slot.y, slot.angle, slot.pocket)] if slot.pocket else []
        pad = wall + margin
        if outline == "rect":
            outline = ("rect", (2.0 * (max(r[0] for r in reach) + pad),
                                2.0 * (max(r[1] for r in reach) + pad)))
        else:
            outline = ("round", max(r[2] for r in reach) + pad)
    else:
        outline = _shape(outline, "outline")
    return Carrier(shape, outline, wall, margin, pocket, tuple(slots))


def read_tool(tool) -> Tool:
    """The `Tool` of a robot block's `tool`; empty or absent: no cups. The cup defaults to the
    one the 3D view draws, held at half its height (D1753): `height` is its length extended
    (empty), `held_height` its length retracted while it holds a part, so the part rides up by
    the stroke `height - held_height` (D1894; the 3D's alone, the engine's moves do not read it). The plate defaults to the cups'
    span plus a cup's diameter, centred on the flange. Raises ValueError for a tool it cannot
    read."""
    tool = tool or {}
    if not isinstance(tool, dict) or set(tool) - {"cups", "angle", "tcp", "cup", "plate"}:
        raise ValueError("tool must be {cups, angle, tcp, cup, plate}")
    cup = tool.get("cup") or {}
    if not isinstance(cup, dict) or set(cup) - {"radius", "height", "held_height"}:
        raise ValueError("cup must be {radius, height, held_height}")
    radius = _pitch(cup.get("radius", CUP_RADIUS_M), "cup radius")
    height = _pitch(cup.get("height", CUP_HEIGHT_M), "cup height")
    held = _pitch(cup.get("held_height", 0.5 * height), "cup held_height")
    if held > height:
        raise ValueError(f"cup held_height {held} is more than its height {height}")
    cups = layout_places(tool.get("cups"), 2.0 * radius)
    tcp = tool.get("tcp", [0.0, 0.0])
    if not (isinstance(tcp, (list, tuple)) and len(tcp) == 2 and all(is_finite_number(v) for v in tcp)):
        raise ValueError(f"tcp must be [x, y], not {tcp!r}")
    if tool.get("plate") is not None:
        plate = _shape(tool["plate"], "plate")
    elif cups:
        plate = ("rect", (2.0 * (max(abs(c[0]) for c in cups) + radius),
                          2.0 * (max(abs(c[1]) for c in cups) + radius)))
    else:
        plate = None
    return Tool(cups, tool_angle(tool), (float(tcp[0]), float(tcp[1])),
                Cup(radius, height, held), plate)


def reach_margin(tool) -> float:
    """How far the tool reaches past its centre: the largest distance from `tcp` to a cup's
    centre (0 with no cups). An area widened by it keeps every cup inside (D1753)."""
    t = read_tool(tool)
    return max((math.hypot(x - t.tcp[0], y - t.tcp[1]) for x, y, _a in t.cups), default=0.0)


def _shape_list(shape):
    """A read shape as JSON: ["rect", [l, w]] or ["round", r], rounded to the micrometre."""
    if shape is None:
        return None
    kind, size = shape
    return [kind, [round(v, 6) for v in size] if kind == "rect" else round(size, 6)]


def carrier_look(row) -> dict | None:
    """`{"shape", "slots": ((x, y, angle), ...)}` of an Entities row's `carrier`, or None when
    the row has none. A description with an outline or a pocket (D1801) also gives `outline`
    (its shape, or None), `wall` and `pockets` (each slot's pocket shape or None), so the view
    draws it from the description; the rest of a description (capacity, type, priority) draws
    nothing and keeps the look as it was. Raises ValueError for one it cannot read."""
    spec = row.get("carrier") if isinstance(row, dict) else None
    if not spec:
        return None
    carrier = read_carrier(spec)
    look = {"shape": carrier.shape, "slots": tuple((s.x, s.y, s.angle) for s in carrier.slots)}
    if carrier.outline is not None or any(s.pocket is not None for s in carrier.slots):
        look.update(outline=_shape_list(carrier.outline), wall=round(carrier.wall, 6),
                    pockets=tuple(_shape_list(s.pocket) for s in carrier.slots))
    return look


def carrier_form(look: dict) -> str:
    """The item form a carrier look draws as: `carrier:` and the look, so the form alone says
    what to build and two looks never share a mesh. A look of a shape and slots only writes
    exactly what it wrote before the description grew (D1801)."""
    out = {"shape": look["shape"], "slots": [[round(v, 6) for v in place] for place in look["slots"]]}
    if "outline" in look:
        out.update(outline=look["outline"], wall=look["wall"],
                   pockets=list(look["pockets"]))
    return CARRIER_PREFIX + json.dumps(out, separators=(",", ":"), sort_keys=True)


def look_of_form(form) -> dict | None:
    """The look `carrier_form` wrote, or None for any other form."""
    if not (isinstance(form, str) and form.startswith(CARRIER_PREFIX)):
        return None
    look = json.loads(form[len(CARRIER_PREFIX):])
    out = {"shape": look["shape"], "slots": tuple(tuple(p) for p in look["slots"])}
    if "outline" in look:
        out.update(outline=look["outline"], wall=look["wall"], pockets=tuple(look["pockets"]))
    return out


def tool_look(tool) -> dict:
    """What the 3D view draws of a described tool (D1804): its cups `[x, y]` from the TCP, the
    cup's `radius`, `height` and `held` height, and its `plate` (`["rect", [l, w]]` or
    `["round", r]`) centred `at` the flange's middle, from the TCP; metres, rounded to the
    micrometre. Raises ValueError for a tool it cannot read."""
    t = read_tool(tool)
    tx, ty = t.tcp
    return {"cups": [[round(x - tx, 6), round(y - ty, 6)] for x, y, _a in t.cups],
            "radius": round(t.cup.radius, 6), "height": round(t.cup.height, 6),
            "held": round(t.cup.held_height, 6), "plate": _shape_list(t.plate),
            "at": [round(-tx, 6), round(-ty, 6)]}


def tool_form(look: dict, holding=(), extend=None) -> str:
    """The item form a tool draws as with the cups *holding* (indices) shortened: `tool:` and
    the look, so a tool holding other cups is another mesh. *extend* ({cup: share}, D1896)
    lets a holding cup's stroke back out by that share as it places; written only when some
    share is above 0, so every other form stays as it was."""
    out = {**look, "holding": sorted(int(c) for c in holding)}
    shares = sorted([int(c), float(s)] for c, s in (extend or {}).items() if s > 0)
    if shares:
        out["extend"] = shares
    return TOOL_PREFIX + json.dumps(out, separators=(",", ":"), sort_keys=True)


def look_of_tool(form) -> dict | None:
    """The look `tool_form` wrote, or None for any other form."""
    if not (isinstance(form, str) and form.startswith(TOOL_PREFIX)):
        return None
    return json.loads(form[len(TOOL_PREFIX):])


def tool_size(look: dict) -> tuple[float, float, float]:
    """(length, width, height) the tool `look` is drawn in, plate and cups, stem included (its
    `stem` when the look carries one, a cell hanging from a robot's flange, else `TOOL_STEM_M`)."""
    kind, size = look["plate"] or ["round", look["radius"]]
    l, w = size if kind == "rect" else (2.0 * size, 2.0 * size)
    return (round(float(l), 6), round(float(w), 6),
            round(look["height"] + TOOL_PLATE_M + float(look.get("stem", TOOL_STEM_M)), 6))


def family(form):
    """The form a layout rule reads for *form*: a carrier is laid out, cushioned and loaded as a
    pallet is, and a solid (D1850) as a carton is; only their meshes differ. Any other form is
    itself."""
    if isinstance(form, str):
        if form.startswith(CARRIER_PREFIX):
            return "pallet"
        if form.startswith(SOLID_PREFIX):
            return "carton"
    return form


def tool_cups(tool) -> tuple[tuple[float, float, float], ...]:
    """The cups `(x, y, angle_deg)` of a robot block's `tool`, in the tool's own frame before
    its `angle`; () for no tool. Raises ValueError for a tool it cannot read."""
    return read_tool(tool).cups if tool else ()


def tool_angle(tool) -> float:
    """The tool's turn about the flange, degrees (0 when unset)."""
    value = (tool or {}).get("angle", 0.0) if isinstance(tool, dict) else 0.0
    if not is_finite_number(value):
        raise ValueError(f"tool angle must be a number, not {value!r}")
    return float(value)


def turned(places, angle_deg: float):
    """*places* turned by *angle_deg* about the middle (counter-clockwise from above)."""
    c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    return tuple((x * c - y * s, x * s + y * c, a + angle_deg) for x, y, a in places)
