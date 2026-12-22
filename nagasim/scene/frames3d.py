"""One frame recipe for the 3D view and the hosted 3D page (plan P2a, Task 1).

`scene_context` is what `View3D.reload` builds once per scene, `frame_rows` the frame it builds
per tick, and `ViewSampler` the view's picture of a recorded run with no widget and no player:
the page builder samples it, so the page shows what the editor draws. Nothing here creates a
QApplication and it loads no PySide6 (`tests/test_scene_layer.py`); a floor plan's raster
background is sized by Qt's image reader when the sampler meets one.
"""
from __future__ import annotations

import dataclasses
import functools
import math
import re
from dataclasses import dataclass

import numpy as np

from nagasim.core import graphics as graphic_items
from nagasim.core import handling, pallets, playback
from nagasim.core.document import LAYER_KINDS, block_layer, view_settings
from nagasim.core.grouping import Grouping
from nagasim.core.playback import Timeline
from nagasim.scene import beltpose, drawguard, itemforms, rigpose, runmaps, scene3d
from nagasim.scene.provider import model_plan, provider
from nagasim.scene.rigpose import part_matrices, part_matrices_many

__all__ = ["MAX_ARMS", "MeshReader", "Poser", "SceneContext", "ViewSampler", "carrier_boxes",
           "draws_load", "fill_limits", "frame_rows", "hidden_layers", "join_fleets",
           "length_to_m", "load_height", "load_top", "origin_boxes", "scene_context",
           "shown_rows", "stack_boxes", "svg_size"]

# Qt's SVG handler's pixels per unit (`QSvgHandler`'s `convertToPixels`, 90 dpi).
_SVG_UNITS = {"": 1.0, "px": 1.0, "pt": 1.25, "pc": 15.0, "mm": 3.543307, "cm": 35.43307,
              "in": 90.0}
_SVG_ROOT = re.compile(r"<svg\b([^>]*)>", re.IGNORECASE | re.DOTALL)
_SVG_LENGTH = re.compile(r"\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*([a-z%]*)\s*$", re.I)


def svg_size(text: str) -> tuple[int, int] | None:
    """(width, height) in pixels an SVG floor plan is drawn at, as Qt's reader sizes it (its
    `width` and `height`, else its `viewBox`), read from the text: a QPixmap needs a
    QGuiApplication, which a page build has not (C1 I6). None when it gives no size."""
    root = _SVG_ROOT.search(text)
    if root is None:
        return None
    attributes = dict((k.lower(), v) for k, _q, v in
                      re.findall(r"([\w:-]+)\s*=\s*(['\"])(.*?)\2", root.group(1), re.DOTALL))
    box = None
    try:
        numbers = [float(v) for v in re.split(r"[\s,]+", attributes.get("viewbox", "").strip()) if v]
        if len(numbers) == 4 and numbers[2] > 0 and numbers[3] > 0:
            box = numbers[2:]
    except ValueError:
        box = None

    def length(name: str, index: int):
        found = _SVG_LENGTH.match(attributes.get(name, "100%"))
        if found is None:
            return None
        value, unit = float(found.group(1)), found.group(2).lower()
        if unit == "%":
            return None if box is None else box[index] * value / 100.0
        factor = _SVG_UNITS.get(unit)
        return None if factor is None else value * factor

    w, h = length("width", 0), length("height", 1)
    if not w or not h or w <= 0 or h <= 0:
        return None
    return int(w), int(h)          # Qt's reader truncates to whole pixels


def length_to_m(layout: dict) -> float:
    """Metres per model length unit of a saved *layout* (`ModelDocument.to_layout()`)."""
    from nagasim.core.timeunits import conversion_factor

    return conversion_factor("length", str((layout.get("simulation") or {}).get(
        "length_unit") or "meters"), "meters")


def carrier_boxes(grouping, layout: dict, sizes, token, t: float, *, to_m: float | None = None,
                  colors: dict | None = None) -> list:
    """`origin_boxes` placed at *token* (its plan point, yaw and height): see there."""
    return scene3d.placed_boxes(origin_boxes(grouping, layout, sizes, token.id, token.e_type,
                                             token.size, t, to_m=to_m, colors=colors),
                                token.x, token.z, token.yaw or 0.0, token.y, block=token.block)


def draws_load(grouping, layout: dict, sizes, eid: int, e_type: str, size) -> bool:
    """Whether carrier *eid* (of *e_type*, drawn at *size*) draws its load as boxes: the one rule
    `origin_boxes` builds by and the draw guard counts by (final review I1), so a plain BATCH
    output, a vehicle or a person, whose members draw no box, adds nothing to the count. A
    `pallet` or `carton` carrier with a literal pattern, or with a size and either a pallet
    form or a declared size (D1448, D1465)."""
    form = handling.family(sizes.form(e_type))      # a carrier loads as a pallet (D1736)
    if eid not in grouping.members or form not in ("pallet", "carton"):
        return False
    if size is not None and (form == "pallet" or str(e_type).upper() in sizes.declared):
        return True
    _name, record, _chosen = grouping.pattern_of(eid, layout)
    return bool(record and pallets.slots(record))


def origin_boxes(grouping, layout: dict, sizes, eid: int, e_type: str, size, t: float, *,
                 to_m: float | None = None, colors: dict | None = None, flow=None) -> list:
    """The load boxes of carrier *eid* (of *e_type*, drawn at *size*) at *t*, built at the
    origin, yaw 0, base 0 (`scene3d.placed_boxes` puts them at the carrier's place): at the
    pattern's poses (`scene3d.stack_rows`) when it has one, else, for a sized
    carrier, on the grid cut from its first sized member (`scene3d.grid_stack_rows`, D1448).
    Only a `pallet` or `carton` carrier carries a stack: a vehicle's or a person's load rides
    inside it (D1465). The grid needs a pallet or a declared size: a default carton (an unsized
    BATCH output) keeps no tower of its members, as before the forms (`draws_load`, the rule the
    draw guard shares). *sizes* is `itemforms.item_forms`; `View3D._stack_boxes` and
    `load_height` share this one rule. A carrier a PICKCELL fills (*flow*, `flow3d.FlowScene`)
    holds its products in their pockets instead (D1805)."""
    if flow is not None and flow.carries(eid, t):
        return flow.pocket_boxes(eid, e_type, size, t, sizes, colors)
    if not draws_load(grouping, layout, sizes, eid, e_type, size):
        return []
    colors = colors or {}
    load = grouping.carrier_load(eid, t, layout)
    if load.get("item"):
        return scene3d.stack_rows(0.0, 0.0, 0.0, load,
                                  {**load["item"], "to_m": length_to_m(layout) if to_m is None else to_m},
                                  colors=colors, forms=sizes)
    if size is not None and load.get("slots") and (
            handling.family(sizes.form(e_type)) == "pallet" or str(e_type).upper() in sizes.declared):
        members = [(row["entity"], sizes.get(str(row.get("type", "")).upper()),
                    colors.get(str(row.get("type", "")).upper(), ""),
                    getattr(sizes, "form", lambda _k: "")(str(row.get("type", ""))))   # a solid stays one (D1850)
                   for row in load["slots"]]
        return scene3d.grid_stack_rows(0.0, 0.0, 0.0, size, members)
    return []


def load_top(boxes, size) -> float:
    """The top of *boxes* (`origin_boxes`) above their carrier's top, 0.0 for none (D1498)."""
    top = max((b.y + b.h / 2.0 for b in boxes), default=0.0)
    return max(0.0, top - (size[2] if size is not None else 0.0))


def load_height(grouping, layout: dict, sizes, eid: int, e_type: str, t: float) -> float:
    """The top of carrier *eid*'s load boxes above the carrier's top at *t*, in metres (D1498:
    a pad layer is the carrier's height plus this), 0.0 when it carries nothing or is not a
    `pallet` or `carton`. Measured above the top, not the base, because the frame build already
    counts the carrier's own height in the layer (checkpoint 2, I4)."""
    size = sizes.get(str(e_type).upper())
    return load_top(origin_boxes(grouping, layout, sizes, eid, e_type, size, t), size)


def hidden_layers(document) -> tuple[frozenset, frozenset]:
    """(hidden kinds, hidden blocks) of *document*'s `view.layers` (D1512-D1513): a missing name
    is shown; a block is hidden when its user layer is. The 3D view and the view_3d tool both
    read it, so the assistant sees what the user sees (checkpoint M6)."""
    if document is None:
        return frozenset(), frozenset()
    layers = view_settings(getattr(document, "view", None))["layers"]
    kinds = frozenset(k for k in LAYER_KINDS if layers.get(k, True) is False)
    off = {name for name, shown in layers.items() if shown is False}
    blocks = frozenset(name for name, block in document.blocks.items()
                       if block_layer(block) in off) if off else frozenset()
    return kinds, blocks


def join_fleets(scene: scene3d.Scene3D, document) -> dict:
    """A fleet's vehicles glow and pick with their block (D1349): *scene*'s glow set gets one
    `FLEET_GLOW_PREFIX` row per fleet. Returns each fleet's owner, the instance that scopes it
    before a TRANSPORT that names it."""
    from nagasim.scene.gather import block_fleets

    owner: dict = {}
    for block, fleets in block_fleets(document)[0].items():
        if block in scene.glow:
            color, rows = scene.glow[block]
            scene.glow[block] = (color, rows | {scene3d.FLEET_GLOW_PREFIX + f for f in fleets})
        for fleet in fleets:
            if fleet.split("/", 1)[0] == block or fleet not in owner:
                owner[fleet] = block
    return owner


@dataclass(slots=True)
class SceneContext:
    """What a scene's frames are built with, once per scene (`View3D.reload`'s block)."""

    scene: scene3d.Scene3D
    places: dict                # {block: (x, z)}
    queue_layout: dict
    queue_rooms: dict
    pad_rooms: dict
    pad_capacities: dict
    count_at: dict
    cell_at: dict
    label_clear: dict
    label_room: dict
    loading: dict               # {robot BATCH: carrier type}
    parks: dict = dataclasses.field(default_factory=dict)   # {block: (x, z, yaw)}, D1715
    # D1716: the placed assets whose mesh draws the items they hold (a test table's slots, a
    # rack's totes): the frame draws no token, row or pad for them.
    own_items: frozenset = frozenset()
    # D2079: {block: {state: theme status key}} of the placed assets whose mesh lamp shows a
    # state in another status colour (the Rotary test cell's spin in amber)
    lamp_looks: dict = dataclasses.field(default_factory=dict)
    padless: frozenset = frozenset()    # D2087: blocks whose queue_row turns the pad off
    agent_looks: dict = dataclasses.field(default_factory=dict)   # D2147: {population: look_3d}
    agent_memo: dict = dataclasses.field(default_factory=dict)    # #2430: `build_frame`'s agent rows


def park_slots(document, scene: scene3d.Scene3D, blocks: dict) -> dict:
    """`{block: (x, z, yaw)}` of each placed asset whose mesh has a `park` slot (an aircraft
    stand, D1715): where a prop parked in that block is drawn, in plan metres and degrees."""

    meshes = provider().mesh_manifest().get("meshes") or {}
    out = {}
    for row in scene.assets:
        info = blocks.get(row.name) or {}
        if not info.get("definition"):
            continue
        source = provider().provenance_of(document, info["definition"])
        slot = ((meshes.get(f"{source.get('library')}/{source.get('asset')}") or {}).get("slots")
                or {}).get("park")
        if slot:
            ox, oz = scene3d._rotate_y(float(slot["x"]), float(slot["z"]), row.yaw)
            out[row.name] = (row.x + ox, row.z + oz, row.yaw + float(slot.get("yaw", 0.0)))
    return out


def scene_context(document, scene: scene3d.Scene3D, inputs) -> SceneContext:
    """The per-scene maps of *scene* (built from *inputs*, `gather.scene_inputs`)."""
    graphics = inputs.graphics
    loading = {name: str(document.blocks[name].params.get("carrier_type") or "")
               for name in inputs.robots if document.blocks[name].type == "BATCH"}
    # What playback needs, rebuilt with the rows so the indices agree: every drawn block,
    # placed or shown beside the layout, holds its tokens (D1349).
    places = {n: (x, z) for n, (x, z, _yaw) in scene.places.items()}
    # D1089: the instance's own queue row over the graphic's, one rule for every view.
    queue_layout = scene3d.queue_layouts(scene.footprints, document, graphics)
    # #2073: each row's room to the first foreign footprint, once per scene, not per frame.
    queue_rooms = scene3d.queue_rooms(queue_layout, scene.footprints, scene.kit_boxes)
    # D1496: each block's pad, sized by the document's types and fixed per scene, so a pad
    # never reshapes when a neighbour's queue grows; only a block a link enters reserves one.
    pad_rooms = scene3d.document_pads(document, scene, queue_layout,
                                      itemforms.item_forms(document))
    pad_capacities = scene3d.pad_capacities(document)
    count_at = scene3d.count_offsets(document)      # D1507, per block, from queue_row
    cell_at = scene3d.cell_overrides(document)       # D1517
    label_clear = scene3d.own_mesh_corners(scene)    # a label clears its own mesh
    # D1510: and every other block's shapes and pad room, its own sign's width wide.
    sizes = itemforms.item_forms(document)
    label_room = scene3d.label_obstacles(scene, queue_layout, pad_rooms,
                                         scene3d.pad_extent(sizes, sizes.forms)[1])
    entries = _mesh_entries(document, scene, inputs)
    return SceneContext(scene=scene, places=places, queue_layout=queue_layout,
                        queue_rooms=queue_rooms, pad_rooms=pad_rooms,
                        pad_capacities=pad_capacities, count_at=count_at, cell_at=cell_at,
                        label_clear=label_clear, label_room=label_room, loading=loading,
                        parks=park_slots(document, scene, inputs.blocks),
                        own_items=frozenset(name for name, entry in entries if entry.get("draws_items")),
                        lamp_looks={name: dict(entry["lamp_looks"]) for name, entry in entries
                                    if entry.get("lamp_looks")},
                        padless=scene3d.padless_blocks(document),
                        agent_looks=scene3d.agent_looks(scene3d.agent_layout(document)))


def _mesh_entries(document, scene: scene3d.Scene3D, inputs) -> list:
    """(block, manifest entry) of each drawn asset with a mesh entry: its `draws_items`
    (D1716) and `lamp_looks` (D2079)."""

    meshes = provider().mesh_manifest().get("meshes") or {}
    out = []
    for row in scene.assets:
        definition = (inputs.blocks.get(row.name) or {}).get("definition")
        if definition:
            source = provider().provenance_of(document, definition)
            entry = meshes.get(f"{source.get('library')}/{source.get('asset')}")
            if entry:
                out.append((row.name, entry))
    return out


class AgentLives:
    """How often each agent slot of a recorded run was freed (#2394): the engine gives a dead
    agent's index to the next birth, and only the removals tell the two apart.
    ponytail: a live run keeps no events, so a slot freed and refilled between two of its frames
    still reads as one agent; it would take a count in `playback.Timeline`."""

    def __init__(self, timeline):
        self.timeline, self.events = timeline, len(timeline)
        self._ends: dict[tuple, list] = {}
        for e in getattr(timeline, "_events", None) or ():      # in time order
            if e.kind == "agent_removed":
                self._ends.setdefault((e.target, e.entity_id), []).append(e.t)

    def of(self, timeline) -> "AgentLives":
        """These, or fresh ones when *timeline* is another or has grown."""
        same = timeline is self.timeline and (timeline.live or len(timeline) == self.events)
        return self if same else AgentLives(timeline)

    def at(self, t: float) -> dict[tuple, int]:
        """{(population, index): removals up to and at *t*} of the slots ever freed."""
        return runmaps.counts_at(self._ends, t)


def frame_rows(state: dict, *, document, context: SceneContext, network, sizes, cells,
               tall: bool, asset_states: dict, fills: dict, fleet_lengths: dict,
               gantry_fleets: frozenset, load_height, hidden=(), items: bool = True,
               flow=None, t: float | None = None,
               lives: AgentLives | None = None) -> scene3d.FrameState:
    """The 3D frame of one `Timeline.state_at` *state* (`scene3d.build_frame` with the belts
    posed). *network* is the document's built network (possibly empty), *load_height* the
    `eid -> metres` of a carrier's load. *flow* (`flow3d.FlowScene`, None for a model with no
    FLOWBELT or PICKCELL) poses the items on flow belts and under cups and adds each cell's tool
    at *t* (D1800-D1806); *lives* gives the agent rows their `life` at *t*."""
    # Checkpoint N1: every belt is posed, hidden or not, so a part held on a hidden belt still
    # keeps out of the next block's queue and service (`on_belts`), as `draw_count` reads it;
    # the frame build drops the hidden belts' tokens itself (`row_hidden(ride)`).
    belts = (state.get("belts") or {}) if items else {}
    entities = state.get("entities") or {}
    back = beltpose.belt_backs(belts, entities, sizes)
    flowing = flow.points(state, t, sizes) if flow is not None and items else None
    decks: dict = {}
    poses = beltpose.belt_poses(
        document, network, belts, back=back,
        deck_loads=scene3d.deck_loads(context.scene, state, sizes),
        half_widths=beltpose.belt_widths(belts, entities, sizes), decks=decks)
    frame = scene3d.build_frame(
        state, scene=context.scene, network=network or None,
        places=context.places, link_points=link_points_of(document, network, context.places),
        asset_states=asset_states, fills=fills,
        queue_layout=context.queue_layout,
        gantry_fleets=gantry_fleets, crane_fleets=runmaps.crane_fleets(document, state),
        fleet_lengths=fleet_lengths,
        belt_points=poses, deck_points=decks,
        loading=context.loading, item_sizes=sizes, item_forms=sizes.forms,
        queue_rooms=context.queue_rooms, pads=context.pad_rooms,
        capacities=context.pad_capacities,
        cells=cells, tall=tall, max_tokens=None,       # D1504, D1505
        hidden=frozenset(hidden) | context.own_items, items=items, cell_at=context.cell_at,
        count_at=context.count_at, label_clear=context.label_clear,
        label_room=context.label_room, load_height=load_height, flow_points=flowing,
        parks=context.parks or None, padless=context.padless,
        agent_looks=context.agent_looks, agent_memo=context.agent_memo,
        agent_lives=lives.at(t) if lives is not None else None)
    if flow is not None and items:
        frame.tokens.extend(flow.tool_rows(t, hidden))
    return frame


# D1700's hide is reverted (D1707); the tolerance stays, another branch reads it.
LINK_GAP_M = 0.05      # a belt-end gap this small is a joint, not a jump (#2132)


def link_points_of(document, network, places: dict):
    """`link_points` for `build_frame`: a part on a link with no network path slides straight
    from where it leaves its source to where it joins its target, a belt's exit and entry
    (`beltpose.belt_end`) and any other block's place (#2123: from a belt's place, its entry,
    the part went back over the belt it had just ridden)."""
    ends: dict = {}

    def end(name, exit, half):
        if (name, exit, half) not in ends:
            point = beltpose.belt_end(document, network, name, exit, half)
            ends[(name, exit, half)] = point if point is not None else places.get(name)
        return ends[(name, exit, half)]

    def point(src, dst, _branch, progress, half=0.0):
        a, b = end(src, True, half), end(dst, False, half)
        if a is None or b is None:
            return None
        f = max(0.0, min(1.0, float(progress)))
        return (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)
    return point


def shown_rows(frame, hidden: tuple[frozenset, frozenset], fleet_owner: dict
               ) -> tuple[list, list, list, list]:
    """(tokens, vehicles, pads, agents) of *frame* the layers show (D1513-D1514): none with
    `items` hidden, and none of a hidden block's (a token by its `block`, its current one in
    transit; a vehicle by its fleet's block). Every layer shown: the frame's own rows."""
    hidden_kinds, blocks = hidden
    if "items" in hidden_kinds:
        return [], [], [row for row in frame.pads if row.block not in blocks], []
    if not blocks:
        return list(frame.tokens), list(frame.movers), list(frame.pads), frame.agents
    return ([t for t in frame.tokens if not scene3d.row_hidden(t.block, blocks)],
            [m for m in frame.movers if fleet_owner.get(m.fleet) not in blocks],
            [row for row in frame.pads if row.block not in blocks], frame.agents)


def stack_boxes(tokens, members, origin_load) -> list:
    """The load boxes of every drawn carrier among *tokens* (those in *members*), at the
    carrier token's place, turned with it; a load on a pale pad carrier is pale too (D1499).
    *origin_load(eid, e_type, size)* is the carrier's `origin_boxes`."""
    boxes = []
    for token in tokens:
        if token.id not in members:
            continue
        load = origin_load(token.id, token.e_type, token.size)
        boxes += scene3d.placed_boxes(load, token.x, token.z, token.yaw or 0.0, token.y,
                                      pale=token.pale, block=token.block)
    return boxes


class ViewSampler:
    """The 3D view's picture of a recorded run of *document*, with no widget and no player.

    Built once per run from the document and its trace *events*; `frame(t)` gives what the
    view draws at *t*. The player's per-load maps (fills, asset states, entity colours, fleet
    records) are rebuilt here from the document, by the player's own rules."""

    def __init__(self, document, events, hidden: tuple[frozenset, frozenset] | None = None,
                 confined: bool = False):
        """*hidden* replaces the model's `view.layers` (`hidden_layers`, (kinds, blocks)); None
        keeps them, as the view and the page draw. *confined* (an engine export, I1): a plan
        outside the model's folder (`provider.model_plan`) is never handed to the provider, so
        whichever provider is installed neither opens it nor sizes the floor by it; the view, the
        page and the films keep the product's own rule (D1592)."""
        from nagasim.scene.gather import editor_rows, scene_inputs

        self.document = document
        image_size = None if confined and model_plan(document) is None else provider().floor_size(document)
        self.inputs = scene_inputs(document, image_size=image_size)
        # The robots' solids in memory: a page builder writes no cache file.
        scene, self.blobs = editor_rows(document, inputs=self.inputs)
        self.fleet_owner = join_fleets(scene, document)
        self.context = scene_context(document, scene, self.inputs)
        self.sizes = itemforms.item_forms(document)
        self.hidden = hidden_layers(document) if hidden is None else hidden
        # D1655: the racks the layers show, as the view draws them; their warnings for the notes.
        problems: list = []
        self.racks = scene3d.shown_racks(scene3d.rack_loads(self.inputs, problems), scene, self.hidden)
        self.rack_notes = [found.message for found in problems]
        self.timeline = Timeline(events, view="")
        self.lives = AgentLives(self.timeline)
        self.grouping = Grouping(events)
        self.layout = document.to_layout()
        self._to_m = length_to_m(self.layout)
        # `TracePlayer._prepare`'s maps, by the player's own functions (`runmaps`).
        self._styles = runmaps.entity_styles(document.entities)
        self._colors = {key: style[1] for key, style in self._styles.items()}
        self._sources = playback.asset_state_sources(self.layout, document.definition_owns)
        self.fills = fill_limits(runmaps.level_fills(document))
        from nagasim.core.network import build_network

        self.network = build_network(getattr(document, "network", None))
        waits = scene3d.waiting_types(self.timeline)
        self.cells = None if waits is None else scene3d.override_cells(
            scene3d.pad_cells(waits, self.sizes, self.sizes.forms), self.context.cell_at)
        self._fleets: dict = {}
        self._counters = [i for i in scene.graphics if i["kind"] == "counter"
                          and isinstance(i.get("id"), str)]
        self._block_resources = graphic_items.block_resources(self.layout)
        self.poser = Poser(document, self.context, self.inputs, meshes=MeshReader(self.blobs))
        self.draw_guard = drawguard.draw_guard_of(document)[0]   # what the view applies (D1519)
        from nagasim.scene.flow3d import FlowScene

        self.flow = FlowScene.of(document, events)   # D1800: None with no flow belt
        self._pickups = belt_pickups(self.layout, events)     # D1958: {} with no belt pick-up
        self.poser.flow = self.flow
        from nagasim.scene.yard3d import Yard

        self.yard = Yard.of(document, events, self.context.places)   # D2073: None with no section
        self._vehicle_meshes: dict = {}     # the poser's per-fleet mesh lookups, kept per run

    def _fleet(self, fleet: str) -> dict:
        if fleet not in self._fleets:
            self._fleets[fleet] = runmaps.fleet_record(self.document.fleets, fleet)
        return self._fleets[fleet]

    def color(self, e_type: str) -> str:
        """"#rrggbb" of *e_type*: `TracePlayer._entity_style`'s colour, fallbacks included."""
        return runmaps.entity_style(self._styles, e_type, self.sizes)[1]

    def poses(self, t: float) -> dict:
        """{block: ({part: 4x4 pose}, hidden parts)} of the scene's jointed assets at *t*
        (`Poser.assets`). Sweep a sampler forward in time, as the view is played: a charging
        vehicle keeps its bay from the last sample."""
        return self.poser.assets(self.timeline.state_at(t), t, self.grouping)

    def frame(self, t: float) -> tuple[scene3d.FrameState, list]:
        """(the frame the layers show at *t*, the load boxes of its drawn carriers)."""
        state = self.timeline.state_at(t)
        tall = view_settings(getattr(self.document, "view", None))["queue_display"] == "tall"
        hidden_kinds, hidden_blocks = self.hidden
        yard, carried, rowed = self.yard, {}, hidden_blocks
        if yard is not None:        # D2074: a lift's load as the 2D views hold it; piles, no rows
            state, carried = yard.shown_state(state, t)
            rowed = hidden_blocks | yard.piles
        entities = state.get("entities") or {}
        loads: dict = {}
        colors = self._colors

        def origin_load(eid, e_type, size):
            key = (eid, size)
            if key not in loads:
                loads[key] = origin_boxes(self.grouping, self.layout, self.sizes, eid, e_type,
                                          size, t, to_m=self._to_m, colors=colors, flow=self.flow)
            return loads[key]

        def lift(eid):
            if eid not in self.grouping.members:
                return 0.0
            e_type = entities.get(eid, ("", ""))[1]
            size = self.sizes.get(str(e_type).upper())
            return load_top(origin_load(eid, e_type, size), size)

        movers = state.get("movers") or {}
        frame = frame_rows(
            state, document=self.document, context=self.context, network=self.network,
            sizes=self.sizes, cells=self.cells, tall=tall,
            asset_states=playback.asset_states(state, self._sources), fills=self.fills,
            fleet_lengths={f: float(self._fleet(f).get("length_m") or scene3d.MOVER_LENGTH_M)
                           for f, _unit in movers},
            gantry_fleets=frozenset(f for f, _unit in movers
                                    if self._fleet(f).get("motion") == "gantry"),
            load_height=lift, hidden=rowed, items="items" not in hidden_kinds,
            flow=self.flow, t=t, lives=self.lives)
        # Every layer's vehicles are posed and bayed before the layers filter them, as the view
        # does, so a hidden neighbour never moves a shown vehicle to another bay.
        frame.movers = self.poser.movers(frame.movers, state, self._vehicle_meshes, t, frame.tokens,
                                         timeline=self.timeline)
        frame.tokens = self.poser.tray_tokens(frame.tokens, frame.movers, state, self.sizes)
        frame.tokens = self.poser.belt_tokens(frame.tokens, state, t)    # D1691
        frame.tokens = at_belt_ends(frame.tokens, state, t, self._pickups, self._to_m)  # D1958
        frame.tokens, frame.movers = self.poser.people(frame.tokens, frame.movers, state)  # D1714
        yard_boxes = []
        if yard is not None:
            hooked, yard_boxes = yard.rows(t, carried, self.hidden)
            frame.tokens = frame.tokens + hooked
        tokens, shown_movers, pads, agents = shown_rows(frame, self.hidden, self.fleet_owner)
        frame = dataclasses.replace(frame, tokens=tokens, movers=shown_movers, pads=pads,
                                    agents=agents)
        return frame, stack_boxes(tokens, self.grouping.members, origin_load) + yard_boxes

    def counter_texts(self, t: float, series: dict | None = None) -> dict[str, str]:
        """{counter id: text} of the scene's counters at *t* (`tape.TapeWriter._counter_texts`).
        *series* is the run's `@<id>` rows ({name: (times, values)}), which the events do not
        hold; without it an expression counter shows no value."""
        state = self.timeline.state_at(t)
        kpis = playback.kpi_snapshot(self.timeline, t)
        latest = runmaps.series_values(series, t)
        return {e["id"]: graphic_items.counter_text(
            e, graphic_items.counter_value(e, state, kpis, latest, self._block_resources))
            for e in self._counters}

    def completed(self, t: float) -> int:
        """Entities disposed of by *t* (`Timeline.disposed_until`)."""
        return self.timeline.disposed_until(t)


# -- posing of jointed assets, robots and vehicles (plan P2a, Task 2; moved from `View3D`) --------

# A cell draws an arm per robot (rig `repeat`) at the rig's own spacing, so past the arms its
# floor was drawn for (`max`) the row runs past the cell's edge: a cell with that many robots
# is bigger than the asset. This only bounds the draw cost of a mistyped capacity.
MAX_ARMS = 24

# D1691: a belt box closes a hand-over or hold-back gap at its belt's speed on top of riding, so
# at 1x it moves at most twice its belt's step a sample; a gap over a metre is a new place, drawn
# at once (a part that left the view and came back).
BELT_CATCH_UP = 2.0
BELT_CATCH_UP_MAX_M = 1.0
# #2133: a sample further on than this much travel of the fastest belt is a seek, after which a
# box on a new block starts square to it. Wider than the catch-up so Studio's fast playback (up
# to 33 time units a frame) keeps the rule on ordinary belts.
BELT_TURN_JUMP_M = 4.0


def fill_limits(fills: dict) -> dict:
    """{level: (block, capacity, minimum)} of a run's level fills (`runmaps.level_fills`), the
    `fills` the frame build reads."""
    return {level: (block, info["capacity"], info.get("minimum") or 0.0)
            for level, (block, info) in fills.items()}


class MeshReader:
    """`{part: vertices (n, 3)}` of a mesh in the asset's own frame, read once per mesh, and the
    turn limits found on it. *blobs* are GLBs held in memory by key (the robots' solids of
    `gather.editor_rows`, which writes no file); any other mesh is read from its file. The
    view keeps one for its life (the meshes do not change while the editor runs), so a reload
    reads no file twice; a sampler builds one over its own blobs."""

    def __init__(self, blobs: dict | None = None):
        self.blobs = blobs or {}
        self.points: dict = {}          # mesh -> {part: vertices}
        self.turn_limits: dict = {}     # (mesh, size) -> `rigpose.turn_limits`

    def part_points(self, mesh: str) -> dict:
        """`{part: vertices (n, 3)}` of *mesh*; {} when it cannot be read."""
        if mesh not in self.points:
            from nagasim.scene.glb import parse_glb, read_glb

            try:
                nodes = (parse_glb(self.blobs[mesh]) if mesh in self.blobs
                         else read_glb(mesh) if mesh else [])
            except (OSError, ValueError):
                nodes = []
            out = {}
            for name, matrix, prims in nodes:
                matrix = np.asarray(matrix, float)
                out[name] = np.vstack([p[0] for p in prims]) @ matrix[:3, :3].T + matrix[:3, 3]
            self.points[mesh] = out
        return self.points[mesh]


def _matched_joints(record_rig: dict, mesh_rig: dict) -> dict | None:
    """{record joint: mesh joint} when a linked mesh's rig has the record's joints in number,
    order and kind (turn or slide; virtual display joints left out), else None."""
    def moving(rig):
        return [(name, j.get("type")) for name, j in (rig.get("joints") or {}).items()
                if isinstance(j, dict) and not j.get("virtual")]

    ours, theirs = moving(record_rig), moving(mesh_rig)
    if not ours or len(ours) != len(theirs) or any(a[1] != b[1] for a, b in zip(ours, theirs)):
        return None
    return {a[0]: b[0] for a, b in zip(ours, theirs)}


def belt_pickups(layout: dict, events) -> dict:
    """D1958: `{entity: [(t, vehicle block, (belt end pose, top) or None), ...]}`, each time a
    part enters a TRANSPORT, in time order; the belt's end when it came off a floor belt in that
    same instant (through a STATION and logic blocks), else None. A vehicle's TRANSPORT belongs to its
    fleet, so the view would draw a part waiting for the vehicle at the fleet's own place; a
    part off a belt is drawn at the belt's end instead (`at_belt_ends`). {} for a model with no
    such pick-up, so no other model's frames change."""
    from nagasim.core import conveyor_look, submodels
    from nagasim.core import conveyor_path as cp

    ends = {}
    for block in layout.get("blocks") or []:
        params = block.get("params") or {}
        if str(block.get("type", "")).upper() != "CONVEYOR" or not params.get("path") \
                or not block.get("layout_position"):
            continue
        try:
            start = cp.Pose(*block["layout_position"], float(block.get("layout_rotation") or 0.0))
            ports = cp.ports(block["name"], start, cp.parse_path(params["path"]),
                             params.get("diverts") or [])
            end = next(port.pose for port in ports if port.name == "out")
        except (ValueError, TypeError, KeyError, StopIteration):
            continue
        ends[block["name"]] = (end, float(conveyor_look.height_m(params) or 0.0))
    if not ends:
        return {}
    try:
        kinds = {b.get("name"): str(b.get("type", "")).upper()
                 for b in submodels.flatten(layout).get("blocks") or []}
    except submodels.SubmodelError:
        return {}
    out: dict = {}
    off: dict = {}          # entity -> (t, belt): the instant it came off a floor belt
    for e in events:
        if e.kind != "entity_moved":
            continue
        if e.block in ends:
            off[e.entity_id] = (e.t, e.block)
        if kinds.get(e.target) != "TRANSPORT":
            continue
        # Off the belt and into the vehicle's TRANSPORT in one instant, through logic blocks.
        t, belt = off.get(e.entity_id, (None, None))
        out.setdefault(e.entity_id, []).append(
            (e.t, playback.visible_name(e.target), ends[belt] if t == e.t else None))
    return out if any(end for entries in out.values() for _t, _b, end in entries) else {}


def at_belt_ends(tokens: list, state: dict, t: float | None, pickups: dict, to_m: float) -> list:
    """*tokens* with each part that came off a belt to wait for a vehicle (`belt_pickups`) drawn
    standing at that belt's end, half its length short of it, at the belt's top, until the
    vehicle has loaded it (D1958)."""
    if not pickups or t is None:
        return tokens
    gone = _loaded(state)
    entities = state.get("entities") or {}
    out = []
    for row in tokens:
        entries = pickups.get(row.id)
        if entries and row.id not in gone:
            entry = next((x for x in reversed(entries) if x[0] <= t), None)
            if entry is not None and entry[2] is not None \
                    and entities.get(row.id, ("", ""))[0] == entry[1]:
                (pose, top), half = entry[2], (row.size[0] / 2.0 if row.size else 0.0)
                rad = math.radians(pose.heading)
                row = dataclasses.replace(
                    row, x=pose.x * to_m - math.cos(rad) * half,
                    z=pose.y * to_m - math.sin(rad) * half, y=top, kind="belt",
                    yaw=scene3d.yaw_of(pose.heading) if row.size else row.yaw)
        out.append(row)
    return out


def _loaded(state: dict) -> set:
    """The parts a loaded vehicle holds by its seize (`carriers`). A vehicle whose rides are
    traced (`aboard`, D1959) says it part by part instead: on a tour the part that seized it
    may be its last pick-up, still waiting while the vehicle drives loaded with the others."""
    movers, aboard = state.get("movers") or {}, state.get("aboard") or {}
    return {eid for unit, eid in (state.get("carriers") or {}).items()
            if unit not in aboard and (movers.get(unit) or ((), 0.0, ""))[2] == "loaded"}


def _items_held(state: dict, block: str) -> int:
    """How many items *state* has in *block* that no vehicle has loaded yet (D1716): a load
    waiting at a station for its vehicle stays drawn there until the vehicle drives off with it."""
    gone = _loaded(state)
    return sum(1 for eid, (at, _type) in (state.get("entities") or {}).items()
               if at == block and eid not in gone)


def _running_plan(plans: list, loaded: int):
    """The plan of the slot a robot BATCH is working on, *loaded* being how many items its
    carrier holds (`Poser._carrier_load`); None past the pattern or for a slot whose plan has
    errors."""
    return plans[loaded] if 0 <= loaded < len(plans) else None


def _free(spots, taken: set):
    """The first of *spots* not in *taken* (which it joins), or None."""
    for spot in spots:
        key = (round(spot.x, 3), round(spot.z, 3))
        if key not in taken:
            taken.add(key)
            return spot
    return None


class Poser:
    """What poses a scene's jointed assets, robots and vehicles: one per scene, swept forward in
    time (a vehicle keeps its charger bay from one state to the next, `scene3d.keep_slots`).

    Built from the scene's *context* and *inputs* (`gather.scene_inputs`); it draws nothing:
    `assets` gives the arguments of `SceneRenderer.set_asset_pose`, `repeats` those of
    `repeat_parts`, and `movers` the vehicle rows with their meshes posed. *meshes* reads the
    assets' meshes (`MeshReader`)."""

    def __init__(self, document, context: SceneContext, inputs, *,
                 meshes: MeshReader | None = None):
        self.document = document
        self.context = context
        self.scene = context.scene
        self.meshes = meshes if meshes is not None else MeshReader()
        self.notes: list[str] = []
        self.repeats: dict[str, tuple[list, int]] = {}
        self.station_places: dict = {}  # station name -> (x, z) of the block that serves it
        self.bay_slots: dict = {}       # charger asset -> {(fleet, unit): bay} on charge there
        self.arrivals: dict = {}     # {unit: [(node, first seen standing there)], latest first} (D1689)
        self._seen_at: float | None = None
        self.belt_drawn: dict = {}   # {entity id: (x, z)} where each belt box was drawn last (D1691)
        self.belt_speeds: dict = {}  # {belt: metres a time unit}, the fastest front seen on it
        self._belt_of: dict = {}     # {entity id: the belt it rode last}
        self._belt_fronts: dict = {}  # {entity id: (belt, engine front)} at the last sample
        self._belt_seen_at: float | None = None
        # {entity id: (kind, block, yaw offset from that block's heading, world yaw)} of each
        # box last drawn on a belt, deck or link (#2133, D1704), kept while it is out of sight.
        self.belt_turns: dict = {}
        self._gap_links: dict = {}   # {(belt, belt): True for a link across a gap} (#2133, D1705)
        self._belt_rode: dict = {}   # {entity id: the block its belt row had at the last sample}
        self._runways: dict = {}     # {gantry fleet: (x, z, yaw) of its runway, or None} (D1713)
        self._robot_records = dict(inputs.robot_records)
        self.flow = None             # the run's `flow3d.FlowScene`: what moves a PICKCELL's arm (D1815)
        # A robot row with its own `asset_3d` mesh, as `Scene3D.from_inputs` gives one (by now
        # the other rows hold their generated solids, `gather.robot_solids`).
        self._linked_robots = {name for name, ref in inputs.asset_3d.items()
                               if inputs.meshes.get(ref, "")}
        self.rigged = self._build_rigs(document, inputs.blocks,
                                       {n for n, p in inputs.places.items() if p is not None})
        self.stands = self._build_stands(document, inputs.blocks)
        self.trays: dict = {}       # D1959: (fleet, unit) -> what its tray shows this frame

    @functools.cached_property
    def parts(self) -> dict[str, list[str]]:
        """Every part each asset poses, in a fixed order: the edit-time look names them all. Read
        on first use (the view never asks, so a reload poses no asset twice, C1 M5); the charger
        bays are kept, so a read mid-sweep moves no vehicle."""
        bays = self.bay_slots
        try:
            return {name: list(matrices)
                    for name, (matrices, _hidden) in self.assets(None, 0.0, None).items()}
        finally:
            self.bay_slots = bays

    def _build_rigs(self, document, blocks: dict, placed: set = frozenset()) -> dict:
        """{instance block -> what poses it} for every placed asset whose mesh ships a
        rig: the rig (aimed at the instance's neighbours), its MOTION block's segment
        kinds, its BATCH size, its charger, its STATION's name and how many arms it
        shows. The model is flattened only when there is such an asset, and only
        here: a frame reads this map. *placed* names the blocks with a real floor place: an arm
        aims only at those, never at a block shown beside the layout (display only)."""
        from nagasim.core import submodels

        meshes = provider().mesh_manifest().get("meshes") or {}
        rows = {row.name: row for row in self.scene.assets}
        places = self.scene.places          # every drawn block, a plain tile as much as a mesh
        # Where each station stands, for an arm on a vehicle to reach towards.
        self.station_places = {
            str(block.params.get("station") or name): places[name][:2]
            for name, block in document.blocks.items() if block.type == "STATION" and name in places}
        out, flat = {}, None
        for name, info in blocks.items():
            if not info["definition"] or name not in rows:
                continue
            source = provider().provenance_of(document, info["definition"])
            mesh_entry = meshes.get(f"{source.get('library')}/{source.get('asset')}") or {}
            rig = mesh_entry.get("rig")
            if not rig:
                continue
            if flat is None:
                try:
                    flat = submodels.flatten(document.to_layout())
                except submodels.SubmodelError:
                    flat = {}
            entry = {"rig": rig, "kinds": [], "batch": 0, "station": "", "arms": 1,
                     "charger": next((str(c.get("name")) for c in flat.get("chargers") or []
                                      if str(c.get("name", "")).startswith(name + "/")), "")}
            resource = ""
            for block in flat.get("blocks") or []:
                if not str(block.get("name", "")).startswith(name + "/"):
                    continue
                params = block.get("params") or {}
                if block.get("type") == "MOTION" and rig.get("cycles"):
                    # D1955: a rig drawing several MOTIONs keeps every one's kinds, in block order.
                    entry.setdefault("cycles", []).append(
                        [str(s.get("kind")) for s in params.get("segments") or []])
                if block.get("type") == "MOTION" and not entry["kinds"]:
                    entry["kinds"] = [str(s.get("kind")) for s in params.get("segments") or []]
                    resource = str(params.get("resource_name") or "")
                    self._robot_entry(entry, flat, block)
                elif block.get("type") == "BATCH" and isinstance(params.get("batch_size"), int):
                    entry["batch"] = params["batch_size"]
                elif block.get("type") == "STATION" and not entry["station"]:
                    entry["station"] = str(params.get("station") or "")
            if rig.get("repeat"):
                capacity = next((r.get("capacity") for r in flat.get("resources") or []
                                 if r.get("name") == resource), 1)
                if isinstance(capacity, int):
                    entry["arms"] = max(1, min(capacity, MAX_ARMS))
                # The view draws the copies (`SceneRenderer.repeat_parts`); a Poser draws nothing.
                self.repeats[name] = (list(rig["repeat"]["parts"]), entry["arms"] - 1)
            if rig.get("stack_by") == "chargers" and entry["charger"]:
                entry["node"] = next((str(c.get("node") or "") for c in flat.get("chargers") or []
                                      if c.get("name") == entry["charger"]), "")
                entry["bays"] = self._bay_centres(self.meshes.part_points(rows[name].mesh),
                                                  rig.get("stack") or [])
            if rig.get("aim"):
                # A table turns only as far as the cell's floor allows (`turn_limits`).
                size = mesh_entry.get("size_m") or (rows[name].w, rows[name].d)
                # Cached: a floor of identical cells would repeat the same search per cell.
                key = (rows[name].mesh, tuple(float(v) for v in size))
                if key not in self.meshes.turn_limits:
                    self.meshes.turn_limits[key] = rigpose.turn_limits(
                        rig, self.meshes.part_points(rows[name].mesh), size)
                limits = self.meshes.turn_limits[key]
                aim = self._aim(document, name, {n: p for n, p in places.items()
                                                 if n in placed or n == name})
                entry["rig"] = rigpose.aimed(rig, aim, limits)
            if entry["station"]:
                self.station_places[entry["station"]] = places[name][:2]
            out[name] = entry
        if self.scene.robots:
            if flat is None:
                try:
                    flat = submodels.flatten(document.to_layout())
                except submodels.SubmodelError:
                    flat = {}
            out.update(self._robot_rigs(document, flat or document.to_layout(), meshes))
        return out

    def _robot_rigs(self, document, layout: dict, meshes: dict) -> dict:
        """What poses each block's own robot (D1349): the rig of its generated solids
        (`robotassets.rig_from_robot`), its segment kinds, and the engine's plan -- a MOTION's
        one cycle plan through `_robot_entry`, a robot BATCH's per-slot plans
        (`pallets.slot_plans`), picked per frame by the running slot. A linked `asset_3d` is
        posed when its rig's joints match the record's in number, order and kind, else it is
        drawn still. A placed robot whose moves do not plan stands at home, with a note."""
        from nagasim.core import network, pallets
        from nagasim.core.robotics.records import robot_from_record
        from nagasim.scene import robotassets

        blocks = {str(b.get("name")): b for b in layout.get("blocks") or [] if isinstance(b, dict)}
        nodes = {n.get("name"): n for n in document.network_nodes()}
        out = {}
        for row in self.scene.robots:
            block, record = blocks.get(row.name), self._robot_records.get(row.name)
            own_block = document.blocks.get(row.name)
            if block is None or record is None or own_block is None:
                continue
            try:
                robot = robot_from_record(record)
            except (ValueError, TypeError, KeyError):
                continue            # `scene_inputs` left a note and drew no robot
            rig = robotassets.rig_from_robot(robot)
            ref = getattr(own_block, "asset_3d", "") or ""
            names = None
            if ref and row.name in self._linked_robots:
                own = (meshes.get(ref) or {}).get("rig") or {}
                names = _matched_joints(rig, own)
                if names is None:
                    self.notes.append(f"{row.name}: 3D asset '{ref}' does not match its robot's "
                                      "axes, so it is drawn still.")
                    continue
                rig = own
            params = block.get("params") or {}
            entry = {"rig": rig, "kinds": [str(s.get("kind")) for s in params.get("segments") or []
                                            if isinstance(s, dict)],
                     "batch": 0, "station": "", "arms": 1, "charger": "", "joint_names": names}
            if str(block.get("type", "")).upper() == "PICKCELL":
                # D1815: no plan; its tool's pose in the run (`FlowScene`) moves the arm.
                entry["robot"], entry["cell"] = robot, (row.x, row.z, row.yaw)
                out[row.name] = entry
                continue
            if str(block.get("type", "")).upper() == "MOTION":
                self._robot_entry(entry, layout, block)
                plans = [entry.get("plan")]
            else:                       # a robot BATCH (`gather.ROBOT_BLOCK_TYPES`)
                entry["robot"] = robot
                try:
                    entry["slots"] = pallets.slot_plans(layout, block)
                except (ValueError, TypeError, KeyError):
                    entry["slots"] = []
                plans = entry["slots"] or [None]
            # An unplaced robot's note is `scene_inputs`'s; this one is for a placed robot.
            placed = network.block_place(own_block.params, own_block.layout_position, nodes)
            if placed is not None and any(plan is None or getattr(plan, "errors", None)
                                          for plan in plans):
                self.notes.append(f"{row.name}: its robot's moves do not plan, so it stands at home.")
            out[row.name] = entry
        return out

    @staticmethod
    def _robot_entry(entry: dict, flat: dict, block: dict) -> None:
        """A MOTION block that names a robot of the flattened layout: the entry holds the
        Robot and the engine's cycle plan (base pose and floor-plan places as the run has
        them), so the arm plays the real joint trajectories. Built with the entry, which is
        rebuilt when the layout changes; a robot that does not build leaves the rig as is."""
        from nagasim.core import motion
        from nagasim.core.robotics.records import robot_from_record

        name = str((block.get("params") or {}).get("robot") or "")
        record = next((r for r in flat.get("robots") or []
                       if isinstance(r, dict) and r.get("name") == name), None) if name else None
        if record is None:
            return
        try:
            entry["robot"] = robot_from_record(record)
            entry["plan"] = motion.block_robot_plan(flat, block)
        except (ValueError, TypeError, KeyError):
            entry.pop("robot", None)

    def _carrier_load(self, state: dict, block: str, t: float, grouping) -> int:
        """How many items the carrier robot BATCH *block* is loading holds now: the slot its
        cycle is for. The engine plans slot `len(carrier.batch_elems)` and absorbs the items
        when the cycle ends; a layer at a time it traces the layer's first slot's plan, which
        is that same count (`blocks/batch.py`, `_next_slot`, `_phases_of`)."""
        if grouping is None:
            return 0
        return scene3d.loaded_count(state, grouping, t, block,
                                    self.context.loading.get(block, ""))

    @staticmethod
    def _bay_centres(points: dict, parts: list) -> list:
        """The (x, z) centre, in the asset's own frame, of each charger bay part (the plug,
        contact plate and cable drawn while a point is in use): where a vehicle on that
        point stands. Read from the mesh itself, so a user charger's bays work too; [] when
        a part is missing (the vehicle then stays on the charger's node)."""
        if not all(part in points for part in parts):
            return []
        out = []
        for part in parts:
            low, high = points[part].min(axis=0), points[part].max(axis=0)
            out.append((float(low[0] + high[0]) / 2.0, float(low[2] + high[2]) / 2.0))
        return out

    def charge_bays(self, state: dict) -> dict:
        """`{(fleet, unit): (AssetRow, bay)}` for the vehicles on charge at a charger asset
        with bays, and the slots in use per asset for `looks` (`self.bay_slots`). A
        vehicle keeps its bay while it charges (`scene3d.keep_slots`); it is at the charger
        whose node its last path ends at. The same state twice gives the same bays."""
        charging = state.get("charging") or ()
        movers = state.get("movers") or {}
        rows = {row.name: row for row in self.scene.assets}
        out, slots = {}, {}
        for name, entry in self.rigged.items():
            bays, node = entry.get("bays"), entry.get("node")
            if not bays or not node or name not in rows:
                continue
            here = [unit for unit in charging
                    if tuple((movers.get(unit) or ((),))[0])[-1:] == (node,)]
            slots[name] = scene3d.keep_slots(self.bay_slots.get(name, {}), here, len(bays))
            for unit, slot in slots[name].items():
                out[unit] = (rows[name], bays[slot])
        self.bay_slots = slots
        return out

    def _build_stands(self, document, blocks: dict) -> list:
        """`(row, service_spots)` for each placed asset whose mesh names where vehicles
        stand at it (the aircraft stand): `scene3d.at_service_spots` parks them there."""

        meshes = provider().mesh_manifest().get("meshes") or {}
        out = []
        for row in self.scene.assets:
            info = blocks.get(row.name) or {}
            if not info.get("definition"):
                continue
            source = provider().provenance_of(document, info["definition"])
            spots = (meshes.get(f"{source.get('library')}/{source.get('asset')}") or {}).get(
                "service_spots")
            if spots:
                out.append((row, spots))
        return out

    @staticmethod
    def _aim(document, name: str, places: dict) -> dict:
        """Where *name*'s parts come from and go to on the floor: the direction, in
        its own frame, of the first block of *places* ({block: (x, z, yaw)}, `Scene3D.places`)
        linked into it (`pick`) and out of it (`place`). A side with no such neighbour is left
        to the rig's default."""
        hx, hz, hyaw = places[name]

        def toward(other: str):
            there = places.get(other)
            yaw = None if there is None else scene3d._heading_yaw(hx, hz, there[0], there[1])
            return None if yaw is None else yaw - hyaw

        links = [(link[0], link[1]) for link in document.links]      # (source, target, ...)
        return {"pick": next((d for d in (toward(source) for source, target in links
                                          if target == name) if d is not None), None),
                "place": next((d for d in (toward(target) for source, target in links
                                           if source == name) if d is not None), None)}

    def looks(self, state: dict | None, t: float, grouping) -> list[tuple]:
        """`(block, rig, joint values per arm, hidden parts)` of every jointed asset for one
        playback *state* at *t* (*grouping* the run's `Grouping`, None for none); None is the
        edit-time look: `home`, nothing carried, an empty stack. The charger bays are brought
        to *state* first (`charge_bays`), so this needs no `movers` call before it."""
        state = state or {}
        self.charge_bays(state)
        phases, every = state.get("phases") or {}, state.get("phases_all") or {}
        placed = state.get("placed") or {}
        occupied = state.get("chargers") or {}
        tends = {station: (which, progress) for station, which, progress
                 in (state.get("tending") or {}).values()}
        out = []
        for name, entry in self.rigged.items():
            rig, kinds, batch = entry["rig"], entry["kinds"], entry["batch"]
            if "cycles" in entry:      # D1955: one rig over several MOTIONs, an indexing table
                values, hidden = rigpose.cycle_look(rig, entry["cycles"], phases.get(name),
                                                    placed.get(name, 0), batch)
                out.append((name, rig, [values], hidden))
                continue
            hidden = set()
            layers = rig.get("stack") or []
            if layers and rig.get("steps"):     # D1716: what each step of the cycle shows
                hidden.update(rigpose.step_hidden(rig, kinds, phases.get(name)))
            elif layers and rig.get("stack_by") == "items":
                # D1716: a part per item held here; an item a vehicle has loaded no longer counts.
                hidden.update(layers[min(len(layers), _items_held(state, name)):])
            elif layers and rig.get("stack_by") == "chargers":
                # A part per point in use: the bays the vehicles stand on, then (points whose
                # vehicle is not drawn) the lowest free ones.
                used = set(self.bay_slots.get(name, {}).values())
                free = [k for k in range(len(layers)) if k not in used]
                used.update(free[:max(0, occupied.get(entry["charger"], 0) - len(used))])
                hidden.update(part for k, part in enumerate(layers) if k not in used)
            elif layers:
                # The pallet fills over one batch and stays full until the next begins.
                done = placed.get(name, 0)
                units = (done - 1) % batch + 1 if (done and batch) else 0
                hidden.update(layers[math.ceil(len(layers) * units / batch) if batch else 0:])
            repeat = rig.get("repeat")
            arms = entry["arms"] if repeat else 1
            poses = []
            for k in range(arms):
                # One arm follows the block's latest segment; several follow a part each.
                phase = every.get(name, {}).get(k) if arms > 1 else phases.get(name)
                if entry["station"] in tends:   # a cobot at work on this asset's station (the door)
                    values = rigpose.timed_pose(rig, *tends[entry["station"]])
                elif "cell" in entry:
                    values = self._cell_values(name, entry, t, state)
                    if values is not None and entry.get("joint_names"):
                        values = {entry["joint_names"].get(j, j): v for j, v in values.items()}
                    if values is None:
                        values = rigpose.pose_values(rig, kinds, None)
                else:
                    plan = (_running_plan(entry["slots"], self._carrier_load(state, name, t, grouping))
                            if "slots" in entry else entry.get("plan"))
                    values = (rigpose.robot_values(entry["robot"], plan, kinds, phase)
                              if "robot" in entry else None)
                    if values is not None and entry.get("joint_names"):
                        values = {entry["joint_names"].get(j, j): v for j, v in values.items()}
                    if values is None:
                        values = rigpose.pose_values(rig, kinds, phase)
                if rig.get("carry") and not rigpose.carrying(kinds, phase):
                    hidden.add(rig["carry"] + (f"#{k}" if k else ""))
                poses.append(values)
            out.append((name, rig, poses, hidden))
        return out

    def _cell_values(self, name: str, entry: dict, t: float, state: dict) -> dict | None:
        """The rig values of PICKCELL *name*'s delta with its flange over its tool at *t*
        (`FlowScene.flange`, D1815): `delta_ik` at the flange in the robot's base frame, the
        flange turned with the tool. None at edit time (no run), for a robot that is not a delta,
        or for a flange the arms cannot reach (the arm then stands at home)."""
        from nagasim.core.robotics.delta import delta_ik
        from nagasim.scene.robotassets import rig_values

        flow, robot = self.flow, entry["robot"]
        if not state or flow is None or name not in flow.cells or robot.structure != "delta":
            return None
        bx, bz, byaw = entry["cell"]
        x, y, height, yaw = flow.flange(name, t)
        # World (X, Z) offset into the row's own glTF frame, then glTF (x, y up, z) to the
        # robot's base frame (x, -z, y), as `robotassets.to_gltf` maps it the other way.
        lx, lz = scene3d._rotate_y(x - bx, y - bz, -byaw)
        q = delta_ik(robot.params, (lx, -lz, height))
        if q is None:
            return None
        return rig_values(robot, [*q, yaw - byaw][:max(3, len(robot.axes))])

    @staticmethod
    def matrices(looks: list) -> dict:
        """{block: ({part: 4x4 pose in the asset's frame}, hidden parts)} of *looks* (`looks`, or
        the view's changed few of them)."""
        out = {}
        # Every arm of every cell that shares a mesh's joints is posed in one pass
        # (`part_matrices_many`): sixty busy two-robot cells cost one numpy call per joint.
        groups: dict[int, list] = {}
        for item in looks:
            groups.setdefault(id(item[1].get("joints")), []).append(item)
        for items in groups.values():
            stacked = part_matrices_many(items[0][1], [v for item in items for v in item[2]])
            row = 0
            for name, rig, poses, hidden in items:
                repeat = rig.get("repeat")
                matrices = {part: stack[row] for part, stack in stacked.items()}
                if repeat:              # the parts drawn once (tables) go with the first arm
                    arms = len(poses)
                    offset = np.asarray(repeat["offset"], float)
                    for k in range(arms):
                        shift = offset * (k - (arms - 1) / 2.0)
                        for part in repeat["parts"]:
                            matrix = stacked[part][row + k].copy()
                            matrix[:3, 3] += shift      # a pure translation: shift @ matrix
                            matrices[part + (f"#{k}" if k else "")] = matrix
                row += len(poses)
                out[name] = (matrices, frozenset(hidden))
        return out

    def assets(self, state: dict | None, t: float, grouping) -> dict:
        """{block: ({part: 4x4 pose in the asset's frame}, hidden parts)} of every jointed asset
        at *state*: the arguments of `SceneRenderer.set_asset_pose`."""
        return self.matrices(self.looks(state, t, grouping))

    def _vehicle_mesh(self, fleet: str, cache: dict):
        """`(GLB path, rig, metres per mesh metre, mesh name, drawn length in metres)` for a fleet
        a library draws with its own mesh, else None. The fleet is `<instance>/<name>`; the
        instance's library, that name and the vehicle class it was placed with (its preset) pick
        the mesh in the manifest's `vehicles` table, and the active theme its guise.
        A mesh is drawn at its own size unless the fleet gives a `length_m`."""
        key = ("mesh", fleet)
        if key not in cache:

            cache[key] = None
            instance, _, bare = fleet.partition("/")
            block = self.document.blocks.get(instance)
            if bare and block is not None and block.type == "SUBMODEL":
                manifest = provider().mesh_manifest()
                library = provider().provenance_of(
                    self.document, str(block.params.get("definition", ""))).get("library")
                presets = (manifest.get("vehicles") or {}).get(f"{library}/{bare}") or {}
                mesh = presets.get(str(block.params.get("preset") or ""), presets.get(""))
                entry = (manifest.get("meshes") or {}).get(mesh)
                path = provider().mesh_file(mesh, provider().palette().key) if entry else None
                if path is not None and entry.get("rig"):
                    # The record's own length, not the frame's default: no length, own size.
                    length = runmaps.fleet_record(self.document.fleets, fleet).get("length_m")
                    scale = float(length) / float(entry["size_m"][0]) if length else 1.0
                    cache[key] = (str(path), entry["rig"], scale, mesh.split("/", 1)[1],
                                  float(entry["size_m"][0]) * scale)
        return cache[key]

    def _meshed_movers(self, movers: list, state: dict, cache: dict, tokens=()) -> list:
        handling, tending = state.get("handling") or {}, state.get("tending") or {}
        charging = state.get("charging") or ()
        out, kinds = [], {}
        for mover in movers:
            found = self._vehicle_mesh(mover.fleet, cache)
            if found is None:
                out.append(mover)
                continue
            path, rig, scale, kinds[mover.fleet], drawn = found
            # D1729: the row's length is the mesh's as drawn, so vehicles on one spot are set
            # apart (D1680) by the length the viewer sees, not the 2.4 m default.
            mover = dataclasses.replace(mover, length_m=drawn)
            unit = (mover.fleet, mover.unit)
            gantry = self._gantry(mover, rig, scale, state) if rig.get("gantry") else None
            if gantry is not None:          # D1713: portal on its runway, trolley, hoist
                mover, values, carry = gantry
            else:
                tend = tending.get(unit)
                place = self.station_places.get(tend[0]) if (tend and rig.get("aim")) else None
                yaw = None if place is None else scene3d._heading_yaw(mover.x, mover.z, *place)
                if yaw is not None:     # reach towards the machine, wherever the vehicle stopped
                    rig = rigpose.aimed(rig, dict.fromkeys(("pick", "place"), yaw - mover.yaw))
                tray = self._tray(rig, unit, state, mover.state, handling.get(unit), tend, scale)
                if tray is not None:
                    values, carry = tray
                else:
                    values, carry = rigpose.vehicle_pose(rig, mover.state, handling.get(unit), tend)
            out.append(dataclasses.replace(
                mover, mesh=path, mesh_scale=scale,
                parts=tuple(part_matrices(rig, values).items()),
                hidden=frozenset(() if carry or not rig.get("carry") else (rig["carry"],)),
                charging=unit in charging))
        out = scene3d.at_service_spots(out, kinds, self.stands)    # display only
        return scene3d.hitch_tugs(out, kinds, self.stands, tokens, self.context.parks,   # D1721
                                  state.get("carriers"))

    def _tray(self, rig: dict, unit: tuple, state: dict, mover_state: str, handling, tend,
              scale: float):
        """`(joint values, load shown)` of a vehicle whose arm keeps its loads in a tray (D1959),
        and what `tray_tokens` draws in its nests this frame; None for any other rig, or a tray
        vehicle with nothing aboard and no load in hand (a trace with no rides on it)."""
        tray = rig.get("tray")
        if not tray:
            return None
        aboard = (state.get("aboard") or {}).get(unit) or {}
        in_arm = sorted(nest for nest, arm in aboard.values() if arm)
        which, progress = None, None
        if in_arm:
            which = "place"
        elif tend:
            which = tend[1]
        elif mover_state == "handling" and handling is not None:
            which = "pick"
        if which is not None:
            progress = tend[2] if tend else handling[1] if handling else None
        # A trace that names no rides (an older one, or a hand-made one) keeps the arm's hold.
        if not aboard and (progress is None or which != "pick"):
            return None
        taken = {nest for nest, _arm in aboard.values()}
        nest = in_arm[0] if in_arm else next(n for n in range(len(taken) + 1) if n not in taken)
        self.trays[unit] = (tray["nests"], scale, aboard,
                            progress is not None and which == "place"
                            and progress < rigpose.TRAY_REACH)
        if progress is None:
            return rigpose._pose(rig, rigpose.HOME), False
        return rigpose.tray_pose(rig, which, progress, nest, tended=tend is not None)

    def tray_tokens(self, tokens: list, movers: list, state: dict, sizes) -> list:
        """*tokens* with each part aboard a tray vehicle (D1959) standing in its nest, turned
        with the vehicle: the rows `_tray` noted while posing *movers* (their final places).
        A part in the arm is the arm's load, except while the arm is still reaching it."""
        trays, self.trays = self.trays, {}
        if not trays:
            return tokens
        transit = state.get("in_transit") or {}
        entities = state.get("entities") or {}
        out = list(tokens)
        for m in movers:
            found = trays.get((m.fleet, m.unit))
            if found is None:
                continue
            nests, scale, aboard, reaching = found
            for eid, (nest, arm) in sorted(aboard.items()):
                if (arm and not reaching) or nest >= len(nests):
                    continue
                nx, ny, nz = (float(v) * scale for v in nests[nest])
                dx, dz = scene3d._rotate_y(nx, nz, m.yaw or 0.0)
                entry = transit.get(eid)
                e_type = entry[3] if entry else entities.get(eid, ("", ""))[1]
                size = sizes.get(str(e_type).upper()) if sizes is not None else None
                out.append(scene3d.TokenRow(id=eid, e_type=e_type, x=m.x + dx, z=m.z + dz,
                                            kind="carried", yaw=m.yaw, y=ny, size=size,
                                            block=entry[0] if entry else None))
        return out

    def runway(self, fleet: str) -> tuple | None:
        """`(origin x, origin z, yaw)` of a gantry fleet's runway (D1713): the centre line along
        the long side of the drawn block that owns it (`<block>/<fleet name>`, a yard block),
        and the yaw that turns the crane's +x along it (the block's own yaw, or a quarter turn
        less when the block is deeper than it is wide). None when the fleet has no drawn
        block: such a crane keeps the D118 drawing, straight between its nodes."""
        if fleet not in self._runways:
            owner = fleet.partition("/")[0] if "/" in fleet else ""
            row = next((a for a in self.scene.assets if a.name == owner), None)
            self._runways[fleet] = None if row is None else (
                row.x, row.z, row.yaw if row.w >= row.d else row.yaw - 90.0)
        return self._runways[fleet]

    @functools.cached_property
    def _gantry_specs(self) -> tuple[dict, object]:
        """`({flattened fleet name: record}, model units)`: an instance's crane runs at the
        speeds its arguments give, which the document's own fleet record does not hold."""
        from nagasim.core import submodels
        from nagasim.core.timeunits import units_of

        layout = self.document.to_layout()
        try:
            layout = submodels.flatten(layout)
        except submodels.SubmodelError:     # drawn as the editor can: no instance's arguments
            pass
        return ({str(f.get("name", "")): f for f in layout.get("fleets") or []},
                units_of(layout.get("simulation")))

    def gantry_times(self, fleet: str, p, q) -> tuple[float, float, float] | None:
        """`(time along plan x, time along plan y, hoist)` of a gantry hop from plan point *p*
        to *q*, in model time units, as `MoverFleet._gantry_time` adds them up: the same
        fields and unit factors. None for a fleet that is not a gantry here."""
        from nagasim.core.quantities import SECTION_FIELDS, field_factor, param, scaled

        records, units = self._gantry_specs
        spec = records.get(fleet) or runmaps.fleet_record(self.document.fleets, fleet)
        if spec.get("motion") != "gantry":
            return None
        fields = SECTION_FIELDS["fleets"]
        f = field_factor(param(fields, "speed"), spec, units, fields)
        speeds = [scaled(float(spec.get(k) or 0.0), f) for k in ("speed_x", "speed_y")]
        times = [abs(b - a) / v if v > 0 else 0.0 for a, b, v in zip(p, q, speeds)]
        hoist = scaled(float(spec.get("hoist_time") or 0.0),
                       field_factor(param(fields, "hoist_time"), spec, units, fields))
        return times[0], times[1], hoist

    def _gantry(self, mover, rig: dict, scale: float, state: dict):
        """`(row, joint values, load shown)` of a gantry crane drawn with a `gantry` rig
        (D1713), else None. The portal stands on its runway at the hop's point along it; the
        trolley takes the cross part, within the rig's reach; the hoist and the timing follow
        `rigpose.gantry_phase`. The tyres are not turned (owner, 2026-12-07)."""
        record = self._gantry_specs[0].get(mover.fleet) or runmaps.fleet_record(
            self.document.fleets, mover.fleet)
        runway = self.runway(mover.fleet) if record.get("motion") == "gantry" else None
        path, progress, mover_state = (state.get("movers") or {}).get(
            (mover.fleet, mover.unit), ((), 0.0, ""))
        network = self._network
        ends = [network.point(n) for n in path if network.has(n)]
        if runway is None or not ends:
            return None
        ox, oz, yaw = runway
        theta = math.radians(yaw)
        ux, uz, nx, nz = math.cos(theta), -math.sin(theta), math.sin(theta), math.cos(theta)
        low, high = (float(v) * scale for v in rig["gantry"].get("reach") or (0.0, 0.0))
        a, b = ends[0], ends[-1]
        along = [(p[0] - ox) * ux + (p[1] - oz) * uz for p in (a, b)]
        cross = [min(max((p[0] - ox) * nx + (p[1] - oz) * nz, low), high) for p in (a, b)]
        portal, trolley, down = 1.0, 1.0, 1.0
        times = self.gantry_times(mover.fleet, a, b) if mover_state in ("empty", "loaded") else None
        if times is not None and len(ends) > 1:
            tx, ty, hoist = times
            # The portal's time is the plan axis its runway runs nearer to; the trolley's the other.
            portal, trolley, down = rigpose.gantry_phase(
                progress, *((tx, ty) if abs(ux) >= abs(uz) else (ty, tx)), hoist)
        s = along[0] + (along[1] - along[0]) * portal
        values, carry = rigpose.gantry_values(rig, mover_state, down)
        values[rig["gantry"]["trolley"]] = (cross[0] + (cross[1] - cross[0]) * trolley) / scale
        row = dataclasses.replace(mover, x=ox + ux * s, z=oz + uz * s, yaw=yaw)
        return row, values, carry

    def arrived(self, fleet: str, unit: int, node) -> tuple | None:
        """When the unit was first seen standing at *node* in this sweep of frames (D1689), then
        at the places it stood before, latest first: two that came together tie at *node* and keep
        the order they had where they stood before. Kept while it drives off; None when its last
        stand is not *node* (still on its way there). Read from the frames, so a live, a recorded
        and a growing timeline order units alike."""
        seen = self.arrivals.get((fleet, unit))
        return tuple(t for _node, t in seen) if seen and seen[0][0] == node else None

    def _see_arrivals(self, legs: dict, t: float | None) -> None:
        """Note each unit that stands at an end of its leg, where it was first seen standing
        (`arrivals`, `{unit: (node, time)}`); a sweep backward in time starts the record again,
        as `bay_slots` is started again for each sweep."""
        if t is None:
            return
        if self._seen_at is not None and t < self._seen_at:
            self.arrivals = {}
        self._seen_at = t
        for unit, leg in legs.items():
            node = (leg.ends[1] if leg.progress >= 1.0 - 1e-9 or leg.length <= 0.0
                    else leg.ends[0] if leg.progress <= 1e-9 else None)
            seen = self.arrivals.get(unit) or []
            if node is not None and (not seen or seen[0][0] != node):
                self.arrivals[unit] = [(node, t)] + seen[:7]

    def belt_tokens(self, tokens: list, state: dict, t: float | None) -> list:
        """*tokens* with each belt box drawn no further from where it was drawn last than
        `BELT_CATCH_UP` times its belt's travel since (D1691, #2127): the engine hands a box on
        when its front reaches a belt's end, where a transfer's deck or the belt it feeds draws its
        centre, and a box held back behind a neighbour is let go at once, so the drawn centre
        would jump up to a box length in one sample. Display only, read from the frames as
        `arrivals` is: a sweep backward in time starts again, and the first sample of a box on a
        belt, a gap over `BELT_CATCH_UP_MAX_M` or a step onto a belt across a link gap (#2133,
        D1705) is drawn where the frame has it. Each box keeps its world yaw across a hand-over
        and turns only with the belt it rides (`_keep_yaw`, #2133)."""
        if t is None:
            return tokens
        if self._belt_seen_at is None or t < self._belt_seen_at:
            self.belt_drawn, self.belt_speeds, self._belt_fronts, self._belt_of = {}, {}, {}, {}
            self.belt_turns, self._belt_rode = {}, {}
            dt = 0.0
        else:
            dt = t - self._belt_seen_at
        again = self._belt_seen_at == t
        self._belt_seen_at = t
        fronts = {eid: (belt, float(x)) for belt, parts in (state.get("belts") or {}).items()
                  for eid, x, _stage in parts}
        if dt > 0.0:
            # The engine's fronts never jump along one belt, so they give its speed in the run's
            # own units; the fastest seen, since a box that stops within a sample moved less.
            for eid, (belt, x) in fronts.items():
                was = self._belt_fronts.get(eid)
                if was is not None and was[0] == belt:
                    speed = abs(x - was[1]) / dt
                    if speed > self.belt_speeds.get(belt, 0.0):
                        self.belt_speeds[belt] = speed
        self._belt_fronts = fronts
        rode = self._belt_rode
        # A sample further on than `BELT_TURN_JUMP_M` of the fastest belt is a jump (a seek), not
        # a sweep: a box seen on another block after it has not been seen handed over (#2133).
        fastest = max(self.belt_speeds.values(), default=0.0)
        steady = dt == 0.0 or 0.0 < fastest * dt <= BELT_TURN_JUMP_M
        tokens = self._keep_yaw(tokens, state, steady)
        out, drawn, rode_now = [], {}, {}
        for row in tokens:
            if row.kind != "belt":
                out.append(row)
                continue
            was = self.belt_drawn.get(row.id)
            x, z = row.x, row.z
            if was is not None and again:
                x, z = was
            elif (was is not None and dt > 0.0 and self._pace(row.id) > 0.0
                  and not self._gap_link(rode.get(row.id), row.block)):
                step = math.hypot(x - was[0], z - was[1])
                room = BELT_CATCH_UP * self._pace(row.id) * dt
                if room < step <= BELT_CATCH_UP_MAX_M:
                    x = was[0] + (x - was[0]) * room / step
                    z = was[1] + (z - was[1]) * room / step
            drawn[row.id] = (x, z)
            rode_now[row.id] = row.block
            out.append(row if (x, z) == (row.x, row.z) else dataclasses.replace(row, x=x, z=z))
        self.belt_drawn, self._belt_rode = drawn, rode_now
        # A box closes its gap at the pace of the belt it rode at the last sample (the next belt's
        # may not be known yet); one on a deck (no belt stage) keeps it.
        self._belt_of.update({eid: belt for eid, (belt, _x) in fronts.items()})
        self._belt_of = {eid: belt for eid, belt in self._belt_of.items() if eid in drawn}
        return out

    def _keep_yaw(self, tokens: list, state: dict, steady: bool = True) -> list:
        """*tokens* with each sized box on a belt, a deck or a link at the world yaw it rode in
        with (#2133, D1704): a right-angle transfer, a divert or any other hand-over shifts a box
        without turning it, so it may go on long edge first; only the block it rides turns it
        (a curve), its yaw keeping the offset from the block's heading it had on entering. A box
        drawn as anything else (in a queue, at a service) is forgotten, and one out of sight is
        kept only while it rides a link (a box on a link turns with the link, then keeps it). A
        step from a link to another link (a person or pallet on a route) is not a hand-over.
        After a jump (*steady* False) a box on a new block starts square to it, as on its first
        sample."""
        drawn_ids = {row.id for row in tokens}
        riding = state.get("in_transit") or {}
        turns = {eid: turn for eid, turn in self.belt_turns.items()
                 if eid in drawn_ids or eid in riding}
        out = []
        for row in tokens:
            if row.kind not in ("belt", "transit") or row.size is None or row.yaw is None:
                turns.pop(row.id, None)
                out.append(row)
                continue
            heading = float(row.yaw)
            was = turns.get(row.id)
            if was is not None and was[:2] == (row.kind, row.block):
                offset = was[2]
            elif was is not None and steady and not was[0] == row.kind == "transit":
                offset = (was[3] - heading + 180.0) % 360.0 - 180.0
            else:
                offset = 0.0
            world = heading + offset
            turns[row.id] = (row.kind, row.block, offset, world)
            out.append(row if offset == 0.0 else dataclasses.replace(row, yaw=world))
        self.belt_turns = turns
        return out

    def _gap_link(self, src, dst) -> bool:
        """Whether a box going from belt *src* to belt *dst* crosses a link gap: their exit and
        entry over `LINK_GAP_M` apart, not a divert's spur or a merge (they leave or join along
        a belt). A gap link takes no time, so the box shows at the next entry at once (D1705)."""
        if src is None or dst is None or src == dst:
            return False
        key = (src, dst)
        if key not in self._gap_links:
            blocks = self.document.blocks
            gap = False
            if all(str(getattr(blocks.get(n), "type", "") or "") == "CONVEYOR" for n in key):
                merges = (getattr(blocks.get(dst), "params", None) or {}).get("merges") or ()
                records = getattr(self.document, "link_records", None)
                spur = callable(records) and any(
                    link.source == src and link.target == dst
                    and (link.ports or {}).get("source_port") not in (None, "", "out")
                    for link in records())
                merge = any(isinstance(m, dict) and str(m.get("from") or "").strip() == src
                            for m in merges)
                a = beltpose.belt_end(self.document, self._network, src, True)
                b = beltpose.belt_end(self.document, self._network, dst, False)
                gap = (not spur and not merge and a is not None and b is not None
                       and math.hypot(b[0] - a[0], b[1] - a[1]) > LINK_GAP_M)
            self._gap_links[key] = gap
        return self._gap_links[key]

    def _pace(self, eid) -> float:
        return self.belt_speeds.get(self._belt_of.get(eid), 0.0)

    def movers(self, movers: list, state: dict, cache: dict, t: float | None = None,
               tokens=(), timeline=None) -> list:
        """*movers* (a frame's `MoverRow`s, every layer's) with each library vehicle's mesh,
        scale, posed parts, hidden parts and charging filled, parked at a stand's service spots,
        stood on its charger bay and set apart from a vehicle on the same spot (display only).
        *cache* is the run's per-fleet map (the view's fleet lengths), which keeps each fleet's
        mesh under `("mesh", fleet)`. *tokens* are the frame's item rows: an aircraft pushed back
        takes its tug along (`scene3d.hitch_tugs`, D1721). With the run's *timeline*, a vehicle
        standing on a node shared by capacity under vehicle spacing takes its place in the
        node's area (`scene3d.in_areas`, D1849), and one driving a spaced leg is never moved by
        another's column: spacing already keeps it clear (#2143)."""
        spotted = self._meshed_movers(movers, state, cache, tokens)
        bays = self.charge_bays(state)
        # Display only: a vehicle on a charger bay or service spot already has its own place;
        # what still shares a point stands in a column (D1680).
        placed = {(m.fleet, m.unit) for m, n in zip(movers, spotted) if (m.x, m.z) != (n.x, n.z)}
        legs = self._legs(state)
        self._see_arrivals(legs, t)
        spotted = scene3d.on_bays(spotted, bays)
        if timeline is not None and self.areas and t is not None:
            spotted, on_area = scene3d.in_areas(spotted, self.areas,
                                                self._area_members(state, legs, t, timeline))
            placed |= on_area
        # A vehicle driving a spaced leg stays in its column, unmoved: the one behind it moves up
        # as it drives off, not onto it at once (#2148).
        driving = self._driving_spaced(state, timeline) if timeline is not None else set()
        placed |= set(bays)
        self.placed = placed | driving          # the units with a place of their own, this frame
        return scene3d.apart_on_one_spot(spotted, legs=legs, arrived=self.arrived,
                                         placed=placed, fixed=driving)

    @functools.cached_property
    def areas(self) -> dict:
        """`{node: scene3d.Area}` of the network's nodes shared by capacity (D1748), under
        vehicle spacing: a node with a `capacity` or a charger's `points` over 1, unless a
        charger asset with bays stands there (its vehicles stand on the bays; a fleet's own
        charger at its base has none, so its vehicles file, #2257). The file's places are the
        fleets' longest and widest vehicle and the spacing's gap apart, beside a road's lanes as the engine lays them
        (`spacing.Lanes`). D1849, #2143."""
        from nagasim.core import submodels
        from nagasim.core.network import build_network
        from nagasim.core.spacing import DEFAULT_LENGTH_M, WIDTH_SHARE, Lanes, spacing_spec

        layout = self.document.to_layout()
        try:
            layout = submodels.flatten(layout)
        except submodels.SubmodelError:
            return {}
        spec = spacing_spec(layout.get("network"))
        network = build_network(layout.get("network")) if spec is not None else None
        if not network:
            return {}
        sizes = []
        for fleet in layout.get("fleets") or []:
            if not isinstance(fleet, dict) or fleet.get("motion") == "gantry" \
                    or fleet.get("kind", "vehicle") != "vehicle":
                continue
            length = float(fleet.get("length_m") or DEFAULT_LENGTH_M)
            sizes.append((length, float(fleet.get("width_m") or length * WIDTH_SHARE)))
        if not sizes:
            return {}
        lanes = Lanes(network, spec, sizes)
        length, width = max(l for l, _w in sizes), max(w for _l, w in sizes)
        gap = max(float(spec.get("gap_m", 1.0) or 0.0), 0.0)
        points: dict = {}
        for c in layout.get("chargers") or []:
            if isinstance(c, dict) and c.get("node"):
                node = str(c["node"])
                points[node] = max(points.get(node, 1), int(c.get("points") or 1))
        bayed = {entry.get("node") for entry in self.rigged.values() if entry.get("bays")}
        out = {}
        for entry in (layout.get("network") or {}).get("nodes") or []:
            name = str(entry.get("name", "")) if isinstance(entry, dict) else ""
            slots = max(int(entry.get("capacity") or 1), points.get(name, 1)) if name else 1
            if slots < 2 or name in bayed or not network.has(name):
                continue
            roads = []
            for seg in network.segments:
                if name in (seg.a, seg.b) and seg.a != seg.b:
                    far = seg.b if seg.a == name else seg.a
                    offset = lanes.lane(seg)[0]        # plan units, as `lane_shift` draws it
                    roads.append((far, network.point(far), offset + width / 2.0))
            area = scene3d.node_area(name, network.point(name), roads, slots, length, width, gap)
            if area is not None:
                out[name] = area
        return out

    def _area_stops(self, timeline) -> dict:
        """`{(fleet, unit): {node: [(arrived, stood, left)]}}`: each time a vehicle reached an
        area's node in the trace, whether it stood there (a stop, not driving on at once) and
        when it left (math.inf while it stays). Kept per timeline and trace length."""
        events = getattr(timeline, "_events", None) or []
        key = (id(timeline), len(events))
        if getattr(self, "_stops_key", None) == key:
            return self._stops
        nodes, out, at, pending = set(self.areas), {}, {}, {}
        for e in events:
            if e.kind != "mover_moved":
                continue
            unit = (e.target, e.entity_id)
            moving = (len(e.path) > 1 and (e.travel or e.duration) > 0 and e.state != "handling"
                      and not (e.x0 == e.x1 and (e.x0 or e.x1)))
            if unit in pending:
                node, ta = pending.pop(unit)
                if moving and e.t <= ta + 1e-9 and e.path[0] == node:
                    out.setdefault(unit, {}).setdefault(node, []).append((ta, False, ta))
                else:
                    at[unit] = (node, ta)
            if unit in at and moving:
                node, ta = at.pop(unit)
                out.setdefault(unit, {}).setdefault(node, []).append((ta, True, e.t))
            if not moving and len(e.path) == 1 and e.path[0] in nodes and unit not in at:
                at[unit] = (e.path[0], e.t)
            if moving and not 0.0 < e.x1 < 1.0 and e.path[-1] in nodes:
                pending[unit] = (e.path[-1], e.t + (e.travel or e.duration))
        for unit, (node, ta) in list(at.items()) + list(pending.items()):
            out.setdefault(unit, {}).setdefault(node, []).append((ta, True, math.inf))
        self._stops_key, self._stops = key, out
        return out

    def _area_members(self, state: dict, legs: dict, t: float, timeline) -> dict:
        """`{(fleet, unit): (node, order, phase, share)}` for `scene3d.in_areas`: a vehicle
        standing on an area's node, on its way to a stop there or just off one."""
        stops = self._area_stops(timeline)
        moves = getattr(timeline, "_movers", {})
        out = {}
        for unit, (path, progress, _state) in (state.get("movers") or {}).items():
            here = stops.get(unit)
            leg = legs.get(unit)
            if not here or leg is None:
                continue
            t0, travel = (moves.get(unit) or (t, 0.0))[:2]
            path = tuple(path)
            for node, visits in here.items():
                area = self.areas[node]
                on_road = area.road in path
                if len(path) > 1 and path[-1] == node and t < t0 + travel - 1e-9:
                    nxt = next((v for v in visits if v[0] >= t - 1e-9), None)
                    if nxt is not None and nxt[1]:
                        left = (1.0 - leg.progress) * leg.length
                        out[unit] = (node, nxt[0], "arriving",
                                     None if on_road else max(0.0, 1.0 - left / area.pitch))
                        break
                stood = next((v for v in visits if v[1] and v[0] <= t + 1e-9 <= v[2] + 2e-9), None)
                if stood is not None and (len(path) < 2 or path[-1] == node or leg.progress >= 1.0 - 1e-9
                                          or leg.length <= 0.0) and t < stood[2] + 1e-9:
                    out[unit] = (node, stood[0], "standing", None)
                    break
                if len(path) > 1 and path[0] == node and leg.progress < 1.0 - 1e-9:
                    last = next((v for v in reversed(visits) if v[0] <= t + 1e-9), None)
                    if last is not None and last[1] and last[2] <= t + 1e-9:
                        out[unit] = (node, last[0], "leaving",
                                     None if on_road else max(0.0, 1.0 - leg.room / area.pitch))
                        break
        return out

    @staticmethod
    def _driving_spaced(state: dict, timeline) -> set:
        """The units driving a spaced leg (D1731) at this state: under way on a stretch, not
        standing or waiting. Spacing keeps them clear of every other vehicle."""
        spans = getattr(timeline, "_spans", {})
        return {unit for unit, (_path, progress, mover_state) in (state.get("movers") or {}).items()
                if unit in spans and spans[unit][0] != spans[unit][1] and mover_state != "handling"
                and progress < spans[unit][1] - 1e-9}

    @functools.cached_property
    def _people(self):
        """(`people3d.Places` of the scene, {TYPE: form}, {fleet: look or None}) for `people`."""
        from nagasim.scene import people3d

        return (people3d.Places(self.scene), itemforms.item_forms(self.document).forms, {},
                length_to_m(self.document.to_layout()))

    def people(self, tokens: list, movers: list, state: dict) -> tuple[list, list]:
        """(*tokens*, *movers*) with people posed by what they do (D1714, `people3d`), display
        only: a person served or queued at a place with a bed lies on it, at one with a patient
        seat sits there, one queueing at a block inside a waiting room takes its chairs, and one
        walking takes its gait phase (a unit by the metres along its leg, a token by x + z); a
        staff unit of a role the mesh manifest's `people` table dresses is drawn as a person:
        walking, sitting at a staff seat or standing
        at a bed's side where it parks, pushing its prop when it carries someone, who is drawn
        lying on the prop (a carried entity has no row of its own, #2075). A model with no such
        place and no dressed role gets its rows back unchanged."""
        from nagasim.scene import people3d

        places, forms, looks, to_m = self._people
        for fleet, _unit in (state.get("movers") or {}):
            if fleet not in looks:
                looks[fleet] = people3d.fleet_look(self.document, fleet)
        if not places and not any(looks.values()):
            return tokens, movers
        taken: set = set()
        out_tokens = []
        for row in tokens:
            if row.size is None or forms.get(str(row.e_type).upper()) != "person":
                out_tokens.append(row)
                continue
            if row.kind == "transit":
                out_tokens.append(dataclasses.replace(row, pose=people3d.gait_pose(row.x + row.z)))
                continue
            spot = None
            if row.kind == "service" and not row.seat:
                block = places.at(row.x, row.z)
                spot = _free([places.beds[block]] if block in places.beds else
                             places.patient_seats.get(block, ()), taken)
            elif row.kind == "queue" and not row.seat and row.block in self.context.places:
                block = places.at(*self.context.places[row.block])
                spot = _free(places.waiting_seats.get(block, ()), taken)
            out_tokens.append(row if spot is None else dataclasses.replace(
                row, x=spot.x, z=spot.z, y=spot.y if spot.pose == "lie" else 0.0, yaw=spot.yaw,
                pose=spot.pose))
        # A patient queued at a free bed (for its doctor, a report) has no row there: it lies on it.
        entities = state.get("entities") or {}
        for block, bed in places.beds.items():
            waiting = (state.get("queues") or {}).get(block) or ()
            e_type = str(entities.get(waiting[0], ("", ""))[1]) if waiting else ""
            if (not waiting or forms.get(e_type.upper()) != "person"
                    or (round(bed.x, 3), round(bed.z, 3)) in taken):
                continue
            taken.add((round(bed.x, 3), round(bed.z, 3)))
            out_tokens = [t for t in out_tokens if t.id != waiting[0]]
            out_tokens.append(scene3d.TokenRow(
                id=waiting[0], e_type=e_type, x=bed.x, z=bed.z, kind="queue", yaw=bed.yaw, y=bed.y,
                size=people3d.item3d_size(), block=block, pose="lie"))
        legs = self._legs(state)
        carried = people3d.carried_entities(state)
        out_movers = []
        for mover in movers:
            look = looks.get(mover.fleet)
            if not look or mover.mesh:
                out_movers.append(mover)
                continue
            leg = legs.get((mover.fleet, mover.unit))
            walking = leg is not None and leg.length > 0.0 and leg.progress < 1.0
            prop = str(look.get("push") or "") if mover.state == "loaded" else ""
            who = carried.get((mover.fleet, mover.unit)) if prop else None
            x, z, yaw = mover.x, mover.z, mover.yaw
            metres = leg.room * to_m if leg is not None else 0.0
            if prop and who is not None:
                pose = people3d.gait_pose(metres, "push") if walking else "push"
                dx, dz = scene3d._rotate_y(people3d.ahead(prop), 0.0, yaw)
                eid, e_type = who
                out_tokens.append(scene3d.TokenRow(
                    id=eid, e_type=str(e_type), x=x + dx, z=z + dz, kind="transit", yaw=yaw,
                    size=people3d.item3d_size(), pose=f"lie@{prop}"))
            elif walking:
                pose = people3d.gait_pose(metres)
            else:
                pose = "stand"
                block = places.at(x, z, margin=people3d.NEAR_M)
                spot = None
                if block is not None and mover.state != "held":
                    spot = _free(places.staff_seats.get(block, ()), taken) or _free(
                        places.sides.get(block, ()), taken)
                if spot is not None:
                    x, z, yaw, pose = spot.x, spot.z, spot.yaw, spot.pose
            out_movers.append(dataclasses.replace(
                mover, x=x, z=z, yaw=yaw, look=(look["top"], look["legs"], pose)))
        return out_tokens, out_movers

    @functools.cached_property
    def _network(self):
        from nagasim.core.network import build_network

        return build_network(getattr(self.document, "network", None))

    def _legs(self, state: dict) -> dict:
        """`{(fleet, unit): scene3d.Leg}` of each unit on the network, for
        `scene3d.apart_on_one_spot` (D1689): metres come along its leg (its progress of the
        drawn length), the leg's point at a progress and its two end nodes. A unit parked on
        one node has a leg of no length."""
        from nagasim.core.network import point_on_path

        network, out = self._network, {}
        for unit, (path, progress, _state) in (state.get("movers") or {}).items():
            nodes = tuple(n for n in path if network.has(n))
            if not nodes:
                continue
            points = [network.point(n) for n in nodes]
            length = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
            out[unit] = scene3d.Leg(
                room=float(progress) * length, length=length, progress=float(progress),
                point=functools.partial(point_on_path, network, nodes), ends=(nodes[0], nodes[-1]))
        return out
