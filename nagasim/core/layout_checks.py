"""What the process canvas draws, sized without Qt, and where it sits (readable players, D1901).

The editor measures a block's name with Qt fonts; the engine cannot, so it estimates every size
from per-character advance tables and rounds up, never smaller than the editor's (a test builds
every bundled model in the editor scene and holds the two). The things on a canvas level are
blocks, frames, frame titles, text notes and counters, plus `other` graphics (images, zones,
arrows) that move with their frame but are never checked.
"""
from __future__ import annotations

import math
import re
from typing import NamedTuple

from nagasim.core import graphics
from nagasim.core.block_registry import BLOCK_REGISTRY
from nagasim.core.problems import Problem, problem

__all__ = ["GAP", "TITLE_H", "Box", "Thing", "block_size", "text_box", "things_from_layout",
           "things_from_level", "inside", "members", "overlap_problems", "report_lines",
           "GUIDELINE", "PAIRS_LISTED"]

# Copied from the editor (the engine never imports product): GRID, BLOCK_W/BLOCK_H and
# MAX_BLOCK_W from product/ui/style.py and blockshape.py, the text margins from
# style.text_span, PORT_PITCH and PORT_RADIUS from canvas.schematic_height.
GRID = 20.0
GAP = 20.0                      # one grid step between any two things on the canvas
BLOCK_W, BLOCK_H, MAX_BLOCK_W = 120.0, 60.0, 200.0
TEXT_LEAD, SEIZE_TEXT_LEAD = 44.0, 50.0
TEXT_TRAIL, NARROW_TEXT_TRAIL = 12.0, 22.0
LIBRARY_TEXT_LEAD, LIBRARY_TEXT_TRAIL = 47.0, 10.0
DIAMOND_TEXT_MARGIN = 46.0
PORT_PITCH, PORT_RADIUS = 14.0, 6.0
# A frame's title is drawn at +4, +2 (product/ui/annotations.py); the band it needs.
TITLE_H = 20.0
TITLE_INSET = 4.0
NOTE_MARGIN = 4.0               # QGraphicsTextItem's document margin, each side
NOTE_FONT, COUNTER_FONT, TITLE_FONT = 11, 14, 10   # point sizes when the entry gives none
COUNTER_SAMPLE = 88888.0        # a five-digit live value fits the counter's box

_AUTO_SUBMODEL_NAME = re.compile(r"^submodel_\d+$")     # canvas.display_label's rule

# Advances of ASCII 32..126, measured once with QFontMetricsF on the offscreen and the Windows
# platform and the larger of the two kept. A table, not a formula: the engine has no font
# engine, and a per-character table is what keeps the estimate within one grid step of the
# editor (an average character width overshoots short names and undershoots "WWW").
# Block name: Segoe UI 9 pt DemiBold; kind line: Segoe UI 8 pt; in scene units.
_NAME_ADV = [float(v) for v in (
    "3 4 5 7 7 10 9 3 4 4 5 8 3 5 3 5 7 5 7 7 7 7 7 6 7 7 3 3 8 8 8 5 11 8 7 7 9 6 6 8 9 4 5 7 "
    "6 11 9 9 7 9 7 7 7 8 8 12 7 7 7 4 5 4 8 5 3 6 7 6 7 6 4 7 7 3 3 6 3 11 7 7 7 7 4 5 4 7 6 9 "
    "6 6 6 4 3 4 8").split()]
_KIND_ADV = [float(v) for v in (
    "3 3 4 7 6 9 9 3 3 3 5 8 3 4 3 4 6 6 6 6 6 6 6 6 6 6 3 3 8 8 8 5 11 7 7 7 8 6 6 8 8 3 4 6 "
    "5 10 8 9 6 8 7 6 6 8 7 11 6 6 6 3 4 3 8 5 3 6 7 5 7 6 4 7 7 3 3 6 3 9 7 7 7 7 4 5 4 7 5 9 "
    "5 5 5 3 3 3 8").split()]
# Notes, counters and frame titles use the application font (IBM Plex Sans, product/ui/
# appfont.py) at any size: the largest advance per point between 8 and 72 pt, in hundredths.
_PLEX_PER_PT = [int(v) / 100 for v in (
    "38 42 63 100 88 129 100 38 50 50 65 88 40 58 40 56 88 88 88 88 88 88 88 88 88 88 45 45 88 "
    "88 88 67 125 91 91 88 93 82 79 100 100 58 75 91 75 113 100 100 88 100 91 82 82 95 88 125 88 "
    "88 82 46 56 46 88 79 88 75 82 75 82 78 50 75 82 38 38 75 40 125 82 79 82 82 55 67 50 82 67 "
    "110 75 72 67 50 46 50 88").split()]
_PLEX_BOLD_PER_PT = [int(v) / 100 for v in (
    "38 50 67 89 88 138 100 39 50 50 88 88 46 58 46 67 88 88 88 88 88 88 88 88 88 88 50 50 88 "
    "88 88 75 128 100 93 91 100 88 82 100 100 63 79 100 75 115 100 100 93 100 95 88 82 100 91 138 "
    "95 91 88 50 67 50 88 79 88 82 88 75 88 79 50 79 88 42 42 82 46 125 88 79 88 88 58 75 56 88 "
    "75 119 79 75 75 55 58 55 88").split()]
_PLEX_LINE_PER_PT = 1.82        # the taller of height() and lineSpacing() per point

Box = tuple[float, float, float, float]     # left, top, right, bottom


class Thing(NamedTuple):
    kind: str           # block, frame, title, text, counter, other
    key: str            # the block's name or the annotation's id
    label: str          # what a message calls it
    box: Box


def _advance(text: str, table: list[float], scale: float = 1.0) -> float:
    widest = max(table)
    return scale * sum(table[ord(c) - 32] if 32 <= ord(c) <= 126 else widest for c in text)


def _shape(type_name: str) -> str:
    """blockshape.shape_of without the product: a plugin block's own shape wins."""
    spec = BLOCK_REGISTRY.get(str(type_name).upper())
    if spec is None:
        return "rect"
    ui = getattr(spec, "ui", None)
    if ui is not None:
        return getattr(ui, "shape", "rect") or "rect"
    return spec.shape or "rect"


def block_size(name: str, type_name: str, description: str = "", library: bool = False,
               outputs: int = 1, kind: str | None = "", span: float = 1.0) -> tuple[float, float]:
    """A schematic block's (width, height), never smaller than the editor draws it.

    Width as `style.block_width`: the wider of the shown name and the kind line plus the
    shape's text margins, in grid steps from 120 to 200. A library block's kind line is *kind*
    (`library_kind`); None, a library the engine does not know, is 200 wide. Height 60, or
    for more than four output ports as `canvas.schematic_height`: *outputs* counts them, *span*
    is the share of the edge they spread over (a `{i}` anchor segment's dy, else 1)."""
    shown = description if description and _AUTO_SUBMODEL_NAME.match(str(name)) else str(name)
    if library and kind is None:
        width = MAX_BLOCK_W
    else:
        line = (kind or type_name) if library else type_name
        text = max(_advance(shown, _NAME_ADV), _advance(str(line), _KIND_ADV))
        shape = _shape(type_name)
        if library:
            margins = LIBRARY_TEXT_LEAD + LIBRARY_TEXT_TRAIL
        elif shape == "diamond":
            margins = DIAMOND_TEXT_MARGIN
        else:
            margins = ((SEIZE_TEXT_LEAD if shape == "seize" else TEXT_LEAD)
                       + (NARROW_TEXT_TRAIL if shape in ("pill", "release", "send") else TEXT_TRAIL))
        steps = math.ceil(round((text + margins) / GRID, 6))
        width = max(BLOCK_W, min(MAX_BLOCK_W, GRID * steps))
    height = BLOCK_H
    if outputs > 4 and span > 0:
        height = max(height, PORT_PITCH * (outputs - 1) / span + 2 * PORT_RADIUS)
    return width, height


def library_kind(info: dict, definition: str) -> str | None:
    """A library block's kind line as `ModelScene.block_kind` reads it: the bundled asset's
    name (`library_kinds.KINDS`), else the definition's name when the definition names no
    asset; None for an asset of a library the engine does not know (sized at 200)."""
    from nagasim.core.library_kinds import KINDS
    provenance = info.get("library") or {}
    if not provenance:
        return str(definition).split(" (")[0].upper() or None
    key = (str(provenance.get("library", "")), str(provenance.get("asset", "")))
    return KINDS.get(key)


def _ports_spread(level, name: str, graphic) -> tuple[int, float]:
    """(output ports, span) as `canvas.schematic_height` counts them: all the named outputs on
    the edge, or those a `{i}` anchor segment holds, over its dy."""
    ports = [p for p in level.instance_ports(name, "out") if p]
    anchors = (graphic or {}).get("ports") if isinstance(graphic, dict) else None
    for key, value in (anchors or {}).items():
        if "{i}" not in str(key):
            continue
        try:
            (_x1, y1), (_x2, y2) = value
            dy = abs(float(y2) - float(y1))
        except (TypeError, ValueError):
            continue
        if dy > 0:
            pattern = re.compile(re.escape(str(key)).replace(re.escape("{i}"), "([1-9][0-9]*)") + "$")
            return sum(1 for p in ports if pattern.match(p)), dy
    return len(ports), 1.0


def _plex_box(lines: list[str], size: float, bold: bool) -> tuple[float, float]:
    table = _PLEX_BOLD_PER_PT if bold else _PLEX_PER_PT
    width = max((_advance(line, table, size) for line in lines), default=0.0)
    return width, max(1, len(lines)) * _PLEX_LINE_PER_PT * size


def _size(entry: dict, default: int) -> float:
    value = entry.get("font_size", default)
    return float(value) if isinstance(value, (int, float)) and value > 0 else float(default)


def text_box(entry: dict) -> Box:
    """The box of a `text` note or a `counter`, its top-left at `position`."""
    x, y = (float(v) for v in entry["position"][:2])
    if entry.get("kind") == "counter":
        w, h = _plex_box([graphics.counter_text(entry, COUNTER_SAMPLE)],
                         _size(entry, COUNTER_FONT), True)
        return (x, y, x + w, y + h)
    lines = str(entry.get("text", "")).split("\n")
    w, h = _plex_box(lines, _size(entry, NOTE_FONT), False)
    return (x, y, x + w + 2 * NOTE_MARGIN, y + h + 2 * NOTE_MARGIN)


def _title_box(rect: Box, title: str) -> Box:
    left, top = rect[0], rect[1]
    width = _advance(title, _PLEX_PER_PT, TITLE_FONT)
    return (left, top, left + TITLE_INSET + width, top + TITLE_H)


def _numbers(value, n: int) -> bool:
    return (isinstance(value, (list, tuple)) and len(value) >= n
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value[:n]))


def _annotation_things(annotations) -> list[Thing]:
    out: list[Thing] = []
    for entry in graphics.drawable(list(annotations or ()), "2d"):
        kind, key = entry.get("kind"), str(entry.get("id", ""))
        if kind in ("text", "counter") and _numbers(entry.get("position"), 2):
            label = f"note {key}" if kind == "text" else f"counter {key}"
            out.append(Thing(kind, key, label, text_box(entry)))
        elif kind in ("frame", "image", "zone") and _numbers(entry.get("rect"), 4):
            x, y, w, h = (float(v) for v in entry["rect"][:4])
            rect = (x, y, x + w, y + h)
            if kind != "frame":
                out.append(Thing("other", key, f"{kind} {key}", rect))
                continue
            title = str(entry.get("title") or "")
            label = f"frame '{title}'" if title else f"frame {key}"
            out.append(Thing("frame", key, label, rect))
            if title:
                out.append(Thing("title", key, f"the title of {label}", _title_box(rect, title)))
        elif kind == "arrow" and isinstance(entry.get("points"), list) \
                and len(entry["points"]) >= 2 and all(_numbers(p, 2) for p in entry["points"][:2]):
            (x1, y1), (x2, y2) = ((float(p[0]), float(p[1])) for p in entry["points"][:2])
            out.append(Thing("other", key, f"arrow {key}",
                             (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))))
    return out


def things_from_level(level, placed=None) -> list[Thing]:
    """Every thing drawn on one canvas level (a ModelDocument or a DefinitionView): its blocks
    (only those in *placed* when given), then its 2D annotations. Only that level, never a
    definition's."""
    out: list[Thing] = []
    for name, block in level.blocks.items():
        position = getattr(block, "position", None)
        if (placed is not None and name not in placed) or not _numbers(position, 2):
            continue
        library, outputs, kind, span = False, 1, "", 1.0
        if block.type == "SUBMODEL":
            definition = str((block.params or {}).get("definition", ""))
            info = level.definition_info(definition)
            library = bool(info.get("graphics"))
            kind = library_kind(info, definition) if library else ""
            outputs, span = _ports_spread(level, name, info.get("graphics"))
        w, h = block_size(name, block.type, block.description or "", library, outputs, kind, span)
        x, y = float(position[0]), float(position[1])
        out.append(Thing("block", name, f"block {name}", (x - w / 2, y - h / 2, x + w / 2, y + h / 2)))
    return out + _annotation_things(level.annotations)


def things_from_layout(layout: dict) -> list[Thing]:
    """`things_from_level` of a layout's top-level canvas; [] for a layout the document cannot
    read (validation reports why). A block the file gives no `position` is unplaced and left
    out, and so are blocks stacked at exactly (0, 0): the document puts a missing position
    there and hand-written files and fixtures leave blocks there (D1903). One block alone at
    (0, 0) is placed: auto-layout starts at the origin."""
    from nagasim.core.document import ModelDocument
    try:
        given = [b for b in layout.get("blocks") or ()
                 if isinstance(b, dict) and _numbers(b.get("position"), 2)]
        origin = [b for b in given if all(float(v) == 0.0 for v in b["position"][:2])]
        placed = {b.get("name") for b in given if len(origin) < 2 or b not in origin}
        return things_from_level(ModelDocument(layout), placed)
    except Exception:       # a malformed file is the schema checks' to report, not this one's
        return []


def inside(box: Box, rect: Box) -> bool:
    """*box* lies within *rect*; the edges may touch."""
    return box[0] >= rect[0] and box[1] >= rect[1] and box[2] <= rect[2] and box[3] <= rect[3]


def members(frame: Thing, things: list[Thing]) -> list[Thing]:
    """The things whose box lies inside *frame*'s rect, its own title left out: the one rule of
    what a frame holds (frame drag, auto-layout, player groups)."""
    return [t for t in things if not (t.kind in ("frame", "title") and t.key == frame.key)
            and inside(t.box, frame.box)]


# -- the check: W_LAYOUT_OVERLAP (D1903) ---------------------------------------------------------
PAIRS_LISTED = 20
# The guideline, word for word wherever it appears (the agent guide, the skill, the docs page, D1907).
GUIDELINE = (
    "Group blocks into frames by department, area or work centre.",
    "A block is 120 x 60 and grows to 200 wide with its name; keep 20 units between things.",
    "Run auto_layout once, then move what check_layout still names (notes and counters by hand) "
    "until no W_LAYOUT_OVERLAP is left.",
)
_SMALL = ("block", "title", "text", "counter")


def gap(a: Box, b: Box) -> float:
    """The larger of the x and y gaps between two boxes; negative when they overlap."""
    return max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3])


def _margin(box: Box, rect: Box) -> float:
    """How far *box* sits inside *rect* at its nearest edge (negative when it crosses one)."""
    return min(box[0] - rect[0], box[1] - rect[1], rect[2] - box[2], rect[3] - box[3])


def _pair(a: Thing, b: Thing):
    """(case, distance) when *a* and *b* are too close, else None."""
    kinds = {a.kind, b.kind}
    if "other" in kinds:
        return None
    if a.kind in _SMALL and b.kind in _SMALL:
        if a.kind == "title" and b.kind == "title" and a.key == b.key:
            return None
        d = gap(a.box, b.box)
        return ("pair", d) if d < GAP else None
    if a.kind == "frame" and b.kind == "frame":
        if inside(a.box, b.box) or inside(b.box, a.box):
            return ("nested", gap(a.box, b.box))
        d = gap(a.box, b.box)
        return ("pair", d) if d < GAP else None
    frame, other = (a, b) if a.kind == "frame" else (b, a)
    if other.kind == "title":
        if other.key == frame.key:
            return None         # a title lies in its own frame
        d = gap(frame.box, other.box)
        return ("pair", d) if d < GAP else None
    d = gap(frame.box, other.box)
    if inside(other.box, frame.box):
        if other.kind != "block":
            return None         # a note in a frame's corner is how templates title a frame
        m = _margin(other.box, frame.box)
        return ("pair", m) if m < GAP else None
    return ("pair", d) if d < GAP else None


def _sweep(things: list[Thing]):
    """Every pair whose boxes come within GAP on the x axis: sorted by left edge, each thing
    meets the next ones until a left edge is past its right edge + GAP (no all-pairs test)."""
    order = sorted(range(len(things)), key=lambda i: (things[i].box[0], i))
    for n, i in enumerate(order):
        reach = things[i].box[2] + GAP
        for j in order[n + 1:]:
            if things[j].box[0] >= reach:
                break
            yield (i, j) if i < j else (j, i)


def _indexes(layout: dict) -> tuple[dict, dict]:
    blocks = {b.get("name"): i for i, b in enumerate(layout.get("blocks") or ()) if isinstance(b, dict)}
    notes = {a.get("id"): i for i, a in enumerate(layout.get("annotations") or ()) if isinstance(a, dict)}
    return blocks, notes


def overlap_problems(layout: dict) -> list[Problem]:
    """W_LAYOUT_OVERLAP on the top-level canvas: things that overlap or sit closer than GAP.
    Always a warning: a cosmetic overlap must never stop a run, also under `strict_checks`."""
    if not isinstance(layout, dict):
        return []
    things = things_from_layout(layout)
    if len(things) < 2:
        return []
    hits = []
    for i, j in _sweep(things):
        found = _pair(things[i], things[j])
        if found is not None:
            hits.append((i, j, *found))
    hits.sort(key=lambda h: (h[0], h[1]))
    block_index, note_index = _indexes(layout)
    out = []
    for i, j, case, distance in hits[:PAIRS_LISTED]:
        a, b = things[i], things[j]
        named = a if a.kind == "block" else b if b.kind == "block" else None
        # The path points at the thing to move: a block, else the smaller of the two.
        first = named or (b if a.kind == "frame" else a)
        path = (f"/blocks/{block_index.get(first.key, 0)}" if first.kind == "block"
                else f"/annotations/{note_index.get(first.key, 0)}")
        d = round(distance)
        if case == "nested":
            inner, outer = (a, b) if inside(a.box, b.box) else (b, a)
            out.append(problem("W_LAYOUT_OVERLAP", f"{inner.label} lies inside {outer.label}",
                               path, block=named.key if named else None,
                               hint="frames do not nest: move the inner frame out",
                               fields={"case": "nested", "a": inner.label, "b": outer.label}))
            continue
        out.append(problem("W_LAYOUT_OVERLAP",
                           f"{a.label} and {b.label} overlap" if distance < 0
                           else f"{a.label} and {b.label} are {d} units apart; keep 20",
                           path, block=named.key if named else None,
                           hint="move one of them, or run auto_layout",
                           fields={"case": "pair", "a": a.label, "b": b.label, "gap": d}))
    more = len(hits) - PAIRS_LISTED
    if more > 0:
        out.append(problem("W_LAYOUT_OVERLAP", f"{more} more pairs on the canvas are too close, "
                           "not listed", "/blocks", hint="fix the pairs listed first",
                           fields={"case": "more", "count": more}))
    return out


def report_lines(layout: dict, limit: int = 5) -> list[str]:
    """What a command that makes a model prints: [] when the canvas is clean, else a summary,
    up to *limit* plain lines and the guideline."""
    from nagasim.core import plainlines
    found = overlap_problems(layout)
    if not found:
        return []
    total = sum(p.fields.get("count", 0) if p.fields.get("case") == "more" else 1 for p in found)
    head = (f"Layout: {total} pair{'s' if total != 1 else ''} of things on the canvas "
            "closer than 20 units (W_LAYOUT_OVERLAP).")
    pairs = [plainlines.plain(p) for p in found if p.fields.get("case") != "more"][:max(0, limit)]
    return [head, *pairs, *GUIDELINE]
