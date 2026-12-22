"""Pure data behind the 3D view (PHASE4 M3D-1, D86; pygfx since PHASE5 O9, D97):
plan-frame model geometry turned into rows the renderer draws, the camera
arithmetic, and picking.

No Qt, no GPU, no pandas: everything here is arithmetic, so the whole 3D layer
-- picking included -- is tested headlessly (only `scene/render3d.py` needs a
renderer and only `ui/view3d.py` needs Qt).

FRAMES.  The plan frame (ARCHITECTURE 6.18) is +x EAST, +y SOUTH, metres, with
`layout_rotation` in degrees CLOCKWISE seen from above and 0 facing east.
The 3D world is right-handed with +y UP (pygfx and glTF alike), so the mapping is

    world X = x_layout,   world Y = up,   world Z = y_layout,
    yaw about +Y = -layout_rotation

and it is right-handed because East x Up = South: with X=east and Y=up, the
cross product X x Y points south, which is exactly Z=y_layout.  That sign flip
on the rotation is the ONLY conversion, and it lives here.  One world unit is
one metre.
"""

from __future__ import annotations

import functools
import math
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import NamedTuple

from nagasim import buildingplan
from nagasim.core import graphics as graphic_items
from nagasim.core import handling, queuerow
from nagasim.core.conveyor_path import Pose, path_length, pose_at
from nagasim.core.conveyor_types import TYPES as CONVEYOR_TYPES
from nagasim.core.entity_forms import DEFAULT_CARTON_M, EPAL_M
from nagasim.core.problems import problem
from nagasim.core.tape import block_label
from nagasim.scene import blockshape, conveyorkit, floorplace, item3d, rackfill
from nagasim.scene.geometry import queue_slots, seat_scale
from nagasim.scene.item3d import CARTON_COLOR

__all__ = [
    "token_draw", "box_draw", "mover_draw", "mover_lamp", "MOVER_LAMPS", "SEAT_TOKEN_Y",
    "lamp_color", "WORKING", "fill_minimums", "fill_look", "sign_size",
    "DISC_Y_M", "STACK_COLOR", "PAD_LABEL_LIFT_M", "pad_label_place", "pad_sign_yaw",
    "MAX_LINKS_3D", "DEFAULT_COLOR", "DEFAULT_UNITS_PER_METRE",
    "ARROW_Y", "ARROW_OPACITY", "ARROW_SHAFT_M", "ARROW_HEAD_M", "ARROW_HEAD_WIDTH_M",
    "arrow_triangles", "ConnectorRow", "connector_triangles", "CONNECTOR_WIDTH_M",
    "CONNECTOR_THICK_M", "CONNECTOR_COLOR", "CONNECTOR_RISER_COLOR", "CONNECTOR_HEAD_COLOR",
    "CONNECTOR_RISER_M", "connector_top", "connector_point", "riser_triangles", "ride_tops",
    "light_rig",
    "asset_label_at", "tile_label_at", "generic_lamp_at",
    "GENERIC_LAMP_RADIUS_M",
    "COMPACT_SIZE_M", "NODE_TAG_SIZE_M", "EMPTY_BOUNDS", "DEFAULT_FOV_DEG", "NODE_SIZE_M",
    "to_world", "from_world", "yaw_of", "asset_height_m",
    "bar_geometry",
    "AssetRow", "NodeRow", "SegmentRow", "LinkRow", "WallRow", "wall_rows", "Ground", "Scene3D",
    "TILE_SIZE_M", "TILE_HEIGHT_M", "LABEL_TILE_SCALE", "BELT_WIDTH_M", "BELT_HEIGHT_M",
    "PLACE_GAP_M", "ROBOT_HEIGHT_M", "CANVAS_UNITS_PER_METRE", "SceneInputs", "canvas_fit", "TileRow", "face_turned", "face_id", "BeltRow", "KitRow", "RobotRow", "ArrowRow",
    "Camera", "screen_ray", "project", "ray_pick", "declutter_labels", "label_box",
    "LABEL_MAX_DISTANCE", "LABEL_FONT_PX", "LABEL_CHAR_EM", "LABEL_PAD_PX", "LABEL_LINE_EM",
    "MAX_TOKENS", "QUEUE_SPACING_M", "QUEUE_MAX_DRAWN", "MOVER_LENGTH_M", "TOKEN_RADIUS_M",
    "MOVER_HEIGHT_M", "MOVER_WIDTH_SHARE", "TILE_SIDE_DARKER",
    "TokenRow", "BoxRow", "stack_rows", "grid_stack_rows", "MoverRow", "AgentRow", "agent_layout", "agent_looks", "agent_look_refs", "agent_pose", "AgentPose", "agent_variation", "agent_areas", "agent_top", "EFFECT_MESHES", "FrameState", "queue_anchor", "build_frame", "draw_count",
    "QUEUE_BOX_GAP_M", "SEAT_CUSHION_M", "row_offsets", "row_slot", "queue_rooms", "QUEUE_ROW_REACH_M",
    "PAD_FIRST_ROW_M", "PAD_MAX_DRAWN", "PAD_DISC_LAYER_M", "PAD_LIMITS", "PadRoom", "PadRow", "pad_extent", "pad_rooms", "reserve_starts", "service_reserve", "pad_capacities",
    "pad_starts", "document_pads", "pad_corners", "PadCell", "pad_cells", "waiting_types", "run_pad_cells",
    "cell_overrides", "override_cells",
    "SERVICE_EASE_M", "at_service_spots", "hitch_tugs", "apart_on_one_spot", "Leg", "SPOT_GAP_M", "SPOT_SHARED_M", "SPOT_SWING", "keep_slots", "on_bays", "deck_loads",
    "Area", "node_area", "in_areas", "AREA_STEP_M",
]

MAX_LINKS_3D = 200
DEFAULT_COLOR = "#7A8296"
# Mirrors ui/layoutview.DEFAULT_UNITS_PER_METRE; duplicated rather than imported
# because that module pulls in Qt and this one must stay importable without it.
DEFAULT_UNITS_PER_METRE = 6.0
# A block with no real-world footprint draws as a small name tag, not a full
# schematic cell (a 120 x 60 cell is 20 m wide at any honest warehouse scale).
COMPACT_SIZE_M = (1.0, 1.0, 0.5)
# A compact block placed on the path network (a STATION's `node`, a belt's middle) is a floor
# tag (w, h, d): a vehicle parked on the node, or a part riding the belt, passes over it
# instead of through a box.
NODE_TAG_SIZE_M = (1.0, 0.03, 1.0)
EMPTY_BOUNDS = (-10.0, -10.0, 10.0, 10.0)
# The fitted camera's margin round the items: room for the label tiles beside them (which
# stay out of the extent) without the ground's 10 m margin dwarfing a small model.
CONTENT_MARGIN_M = 2.0
DEFAULT_FOV_DEG = 60.0
# A path node's puck: 0.6 m across, 0.12 m tall (drawn and picked with the same numbers).
NODE_SIZE_M = (0.6, 0.12)

# Blocks in 3D (D1349): every block is a generated tile (w x d, h), a belt, a robot or a mesh
# with a smaller label tile beside it. Sizes are plausible at real scale: a tile is a floor
# sign a person steps over; a belt is a common roller-conveyor width and working height.
TILE_SIZE_M = (1.6, 0.8)
TILE_HEIGHT_M = 0.06
LABEL_TILE_SCALE = 0.6
# A block with no floor place and no placed block to fit against maps one canvas cell onto one
# tile (`canvas_fit`): 120 canvas units -> 1.6 m, 75 units a metre, so a flowchart-only model
# stands as a dense tile layout, not as specks 20 m apart.
CANVAS_UNITS_PER_METRE = blockshape.BLOCK_W / TILE_SIZE_M[0]
BELT_WIDTH_M = 0.8
BELT_HEIGHT_M = 0.75
PLACE_GAP_M = 0.3               # floorplace's clearance between any two footprints
# A belt's frame and its darker running top, and a robot's floor pad until its solids are
# drawn: the view and the GLB export use the same colours.
BELT_FRAME_COLOR, BELT_TOP_COLOR, ROBOT_PAD_COLOR = "#6B7280", "#2B2F36", "#59606B"
# A robot's height when its caller gives none (`build`'s `robots`): the view gives the
# generated solids' height; 1.5 m covers an arm's base and lower links.
ROBOT_HEIGHT_M = 1.5
# A `Scene3D.glow` row named with this prefix and a fleet's name stands for that fleet's
# vehicles, which the view draws per frame (they have no row of their own).
FLEET_GLOW_PREFIX = "fleet:"

# Playback (M3D-2, D88): the films' frame cap (`build_frame`'s default). The 3D view passes
# None and draws every item (D1505): an unbounded queue should look unbounded, and the draw
# guard (`draw_count`, D1506) pauses playback before a frame too large to draw.
MAX_TOKENS = 250
QUEUE_SPACING_M = queuerow.ROW_SPACING_M      # one row length for 3D and the layout check
TOKEN_RADIUS_M = 0.35       # an entity token's disc (`Renderer3D.set_tokens`)
QUEUE_MAX_DRAWN = queuerow.ROW_SHOWN
QUEUE_BOX_GAP_M = 0.1       # clear space between two boxes in a queue or service row (D1457)
SEAT_CUSHION_M = item3d.SEAT_CUSHION_M     # the seat height a sized carton or pallet sits at (D1468)
# What a person could put on a chair; a wheelchair, a van or a container on a seat stands on the
# floor at the seat point (checkpoint 1 review M2). An unlisted type draws as a carton.
_CUSHIONED_FORMS = frozenset({None, "carton", "pallet"})
# The forms with a front: in a queue or service row they face the block while waiting and face
# out of it in service, a van backed onto its dock (checkpoint 2 review I2, D1468).
_FRONTED_FORMS = frozenset({"person", "vehicle", "prop"})
MOVER_LENGTH_M = 2.4            # mirrors ui/animation.MOVER_LENGTH_M
# A vehicle with no mesh of its own is a box this tall and this share of its length wide: the
# view draws, glows and picks it at that size.
MOVER_HEIGHT_M, MOVER_WIDTH_SHARE = 1.8, 0.45
# A tile's sides are this much darker than its top, in the view and in the GLB export.
TILE_SIDE_DARKER = 0.3
# A vehicle within this many metres of a stand asset's centre eases towards its service spot
# (arriving, stopped, leaving). 12 m covers the longest spot offset on the shipped stand's
# lead-in without pulling a vehicle that is only driving past.
SERVICE_EASE_M = 12.0
SPOT_SHARED_M = 0.01           # two vehicles closer than this stand on one spot (D1680)
SPOT_GAP_M = 0.5               # between a vehicle and the one set back behind it (D1680)
SPOT_SWING = 2.0               # set-backs of travel a set-back unit takes to swing from ahead to behind (D1689)
SERVICE_ROW_M = 3.0             # a further unit of a type beyond its spots stands this much further out

_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
# D1631: the 3D view words a block id the way the 2D player does (`tape.block_label`:
# "pick_zone_A" -> "Pick zone A"; an auto `submodel_N` takes its description), because a
# client page shows these names. The editor canvas keeps the raw name.
def _display_label(name: str, description: str) -> str:
    return block_label(name, description)


def to_world(x_layout: float, y_layout: float, up: float = 0.0) -> tuple[float, float, float]:
    """Plan point (metres) -> 3D world point (x, up, z)."""
    return (float(x_layout), float(up), float(y_layout))


def from_world(x: float, z: float) -> tuple[float, float]:
    """Inverse of `to_world` on the ground plane: world (x, z) -> plan (x, y)."""
    return (float(x), float(z))


def yaw_of(layout_rotation: float) -> float:
    """The yaw about +Y for a clockwise plan rotation, in (-180, 180].

    Clockwise seen from above is negative about the up axis in a right-handed
    y-up frame, hence the single minus sign."""
    yaw = (-float(layout_rotation)) % 360.0
    return yaw - 360.0 if yaw > 180.0 else yaw


def asset_height_m(graphics: dict | None) -> float:
    """How tall to extrude an asset's footprint (D87).

    `graphics.height_m` wins when it is a positive number; otherwise half the
    smaller footprint side, clamped to 1..4 m, which keeps a 3 x 1.5 m machine
    from looking like a wall and a 30 m storage zone from looking like a tower.
    No footprint at all means 1 m."""
    graphics = graphics or {}
    declared = graphics.get("height_m")
    if isinstance(declared, (int, float)) and not isinstance(declared, bool) and declared > 0:
        return float(declared)
    size = _size_m(graphics)
    if size is None:
        return 1.0
    return max(1.0, min(4.0, min(size) / 2.0))


def _size_m(graphics: dict | None) -> tuple[float, float] | None:
    """`graphics.size_m` as a positive (width, depth) pair, or None."""
    size = (graphics or {}).get("size_m")
    if not isinstance(size, (list, tuple)) or len(size) < 2:
        return None
    try:
        w, d = float(size[0]), float(size[1])
    except (TypeError, ValueError):
        return None
    return (w, d) if w > 0 and d > 0 else None


def _color_of(graphics: dict | None) -> str:
    color = (graphics or {}).get("color")
    return color if isinstance(color, str) and _COLOR_RE.match(color) else DEFAULT_COLOR


def bar_geometry(x1: float, z1: float, x2: float, z2: float) -> tuple[float, float, float, float]:
    """`(mid x, mid z, length, yaw)` for a +X-aligned primitive stretched from
    (x1, z1) to (x2, z2) on the ground plane.

    One formula for every bar the scene draws -- segments, logic links and the
    segment-drawing preview -- because `Ry(yaw) * (1, 0, 0) = (cos yaw, 0,
    -sin yaw)`, so pointing +X along (dx, dz) needs `yaw = atan2(-dz, dx)`."""
    dx, dz = x2 - x1, z2 - z1
    return ((x1 + x2) / 2.0, (z1 + z2) / 2.0, math.hypot(dx, dz),
            math.degrees(math.atan2(-dz, dx)))


def _rotate_y(x: float, z: float, yaw_deg: float) -> tuple[float, float]:
    """Rotate a ground-plane offset about the up axis by *yaw_deg*.

    Ry(a) * (x, 0, z) = (x cos a + z sin a, 0, -x sin a + z cos a)."""
    rad = math.radians(yaw_deg)
    cos, sin = math.cos(rad), math.sin(rad)
    return (x * cos + z * sin, -x * sin + z * cos)


@dataclass(frozen=True, slots=True)
class AssetRow:
    """One drawn block: a box (or a GLB) standing on the floor."""

    name: str
    definition: str
    x: float
    z: float
    yaw: float
    w: float            # metres along the asset's own x (east at yaw 0)
    h: float            # height
    d: float            # metres along the asset's own z (south at yaw 0)
    color: str          # "#RRGGBB"
    mesh: str = ""      # GLB file path, "" for the box fallback
    state: str = "idle"
    fill: float | None = None
    selected: bool = False
    label: str = ""     # the block NAME (D82)
    compact: bool = False
    has_graphic: bool = False   # a library asset (any graphics dict, footprint or not) --
                                 # the "assets only" label mode's filter (PHASE5 O5)


@dataclass(frozen=True, slots=True)
class NodeRow:
    name: str
    x: float
    z: float


@dataclass(frozen=True, slots=True)
class SegmentRow:
    """One aisle. `length` is the DRAWN (Euclidean) distance: a segment's
    declared `length` is travel distance and may differ on purpose."""

    a: str
    b: str
    x: float            # midpoint
    z: float
    length: float
    yaw: float          # points a +X-aligned primitive from a to b
    two_way: bool


@dataclass(frozen=True, slots=True)
class LinkRow:
    source: str
    target: str
    x1: float
    z1: float
    x2: float
    z2: float


@dataclass(frozen=True, slots=True)
class WallRow:
    """One solid wall piece (D1037): a box `length` x `height` x `thickness` centred on (x, z)
    at ground level, turned by `yaw` like a segment bar. `finish` is a texture id or "";
    `color` the flat colour (a texture's mean colour when there is one)."""

    x: float
    z: float
    length: float
    yaw: float
    thickness: float
    height: float
    color: str
    finish: str = ""


@dataclass(frozen=True, slots=True)
class TileRow:
    """A block's generated tile: its outline (`shape`, `blockshape.outline`) extruded `h` high
    from height `y0`, `w` x `d` metres, centred on (x, z) and turned by `yaw`. `face_key`
    (block type, library definition or "", theme key) keys the cached face image on its top;
    `color` is the block's family fill, or a library item's own `graphics.color`. `beside`
    names the item a label tile labels; a full tile has "". `name` is f"{block}#tile"; its glow
    is `Scene3D.glow[block]`. `y0` is above 0 only for a placed tile lifted onto a placed item
    it overlaps."""

    name: str
    x: float
    z: float
    yaw: float
    w: float
    d: float
    h: float
    shape: str
    color: str
    face_key: tuple
    label: str
    beside: str = ""
    definition: str = ""
    y0: float = 0.0


def face_turned(yaw: float) -> bool:
    """A tile turned past a quarter turn shows its face half-turned (its texture coordinates
    and the turned face image, `face_id`), so the face stays upright."""
    return math.cos(math.radians(yaw)) < -1e-9


def face_id(row: "TileRow") -> tuple:
    """The key of the face image a tile shows: its `face_key`, plus "turned" when
    `face_turned`, whose image has its edge stroke painted half a turn to match the mesh."""
    return (*row.face_key, "turned") if face_turned(row.yaw) else row.face_key


@dataclass(frozen=True, slots=True)
class BeltRow:
    """A CONVEYOR's belt: a box `length` x `height` x `width` centred on (x, z), its length
    along the yaw (a +X primitive, as `bar_geometry` turns it). `name` is f"{block}#belt"."""

    name: str
    x: float
    z: float
    yaw: float
    length: float
    width: float
    height: float


@dataclass(frozen=True, slots=True)
class KitRow:
    """One part of the conveyor kit (`conveyorkit.PARTS`, its GLB `provider().kit_mesh_path(part)`) of
    floor piece or transfer `piece`, at world (x, z) with its origin `y` above the floor (the
    Placement's `up`), turned by `yaw`, scaled by `scale` (along its +X, up, across its +Z) and
    with `colors` replacing its named palette materials' colours, both from the piece's look
    (D1478; 1 and none by default). `_kit_row` makes it."""

    piece: str
    part: str
    x: float
    y: float
    z: float
    yaw: float
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    colors: tuple[tuple[str, tuple[float, float, float]], ...] = ()
    factors: tuple[tuple[str, float, float], ...] = ()      # Placement.factors (paint, D1484)


@dataclass(frozen=True, slots=True)
class RobotRow:
    """A robot of block `name` standing with its base at (x, z), turned by `yaw`: the view draws
    it there (its generated solids, or `mesh`: the block's `asset_3d` when it resolves). It
    stands at its block's place moved by the robot's offset (a palletizer BATCH's `robot_at`).
    Its footprint is `w` x `d` metres centred (cx, cz) from the base in the robot's own frame
    (`centre`): a gantry's beam runs to one side of its base."""

    name: str
    x: float
    z: float
    yaw: float
    w: float
    d: float
    mesh: str = ""
    h: float = ROBOT_HEIGHT_M   # the solids' (or the linked mesh's) height: what a pick hits
    cx: float = 0.0
    cz: float = 0.0
    # The generated solids a pick hits (`robotassets.record_pick_solids`), in the row's own
    # frame; empty for a linked mesh or a robot not drawn yet, which pick by the w x h x d box.
    solids: tuple = ()

    def centre(self) -> tuple[float, float]:
        """The footprint's centre on the floor."""
        ox, oz = _rotate_y(self.cx, self.cz, self.yaw)
        return self.x + ox, self.z + oz


@dataclass(frozen=True, slots=True)
class ArrowRow:
    """A link as a low arrow on the floor, from the edge of the source's drawn footprint to the
    edge of the target's."""

    source: str
    target: str
    x1: float
    z1: float
    x2: float
    z2: float
    color: str


# Blocks in 3D (D1349). A floor arrow lies just above the floor plan (0.005 m) and under
# everything that moves; its shaft and head in metres. The view's renderer and the hosted page's
# scene draw it by `arrow_triangles` (plan P2a, Task 4).
ARROW_Y, ARROW_OPACITY = 0.02, 0.7
ARROW_SHAFT_M, ARROW_HEAD_M, ARROW_HEAD_WIDTH_M = 0.12, 0.45, 0.4


def arrow_triangles(rows) -> tuple[list, list, list]:
    """`([(x, ARROW_Y, z)], [(i, j, k)], [((source, target), first vertex)])` of the link arrows
    *rows* (`ArrowRow`): each a flat shaft and head, a short arrow keeping a shaft; a
    zero-length one is left out."""
    positions, indices, starts = [], [], []
    for row in rows:
        dx, dz = row.x2 - row.x1, row.z2 - row.z1
        length = math.hypot(dx, dz)
        if length <= 1e-9:
            continue
        ux, uz = dx / length, dz / length
        px, pz = -uz, ux                        # across the arrow
        head = min(ARROW_HEAD_M, length * 0.6)  # a short arrow keeps a shaft
        half_head = ARROW_HEAD_WIDTH_M / 2.0 * head / ARROW_HEAD_M
        half = min(ARROW_SHAFT_M / 2.0, half_head * 0.6)
        bx, bz = row.x2 - ux * head, row.z2 - uz * head      # where the head starts
        base = len(positions)
        starts.append(((row.source, row.target), base))
        positions += [(row.x1 + px * half, row.z1 + pz * half),
                      (row.x1 - px * half, row.z1 - pz * half),
                      (bx - px * half, bz - pz * half), (bx + px * half, bz + pz * half),
                      (bx + px * half_head, bz + pz * half_head),
                      (bx - px * half_head, bz - pz * half_head), (row.x2, row.z2)]
        indices += [(base, base + 1, base + 2), (base, base + 2, base + 3),
                    (base + 4, base + 5, base + 6)]
    return [(x, ARROW_Y, z) for x, z in positions], indices, starts


# D1708-D1709: a link with a travel time is a slim slab on the floor, not a floor arrow, so
# the box gliding on it for that time reads as riding a separate element, not a conveyor. It
# runs from below the source's exit to below the target's entry (a belt's end, else the
# block's place), its top 4 cm over the floor; at a belt end a thin rod (a riser) joins the
# belt's top to the slab, and the box goes down it, along the slab and up the next one. Slab
# and risers are connector blues in every theme (stronger for the slab, the light theme's
# accent for the risers), distinct from a station tile's colour; the head on top is white.
CONNECTOR_WIDTH_M, CONNECTOR_THICK_M = 0.3, 0.04
CONNECTOR_RISER_M = 0.04            # the side of a riser's square section
CONNECTOR_HEAD_LIFT_M = 0.003       # the head over the top, clear of z-fighting
CONNECTOR_COLOR = "#1D4C9C"
CONNECTOR_RISER_COLOR = "#2A64CA"
CONNECTOR_HEAD_COLOR = "#FFFFFF"


@dataclass(frozen=True, slots=True)
class ConnectorRow:
    """A timed link drawn as a slab on the floor: (x1, z1) to (x2, z2), its top at y1 and y2;
    the link's path starts at height top1 over (x1, z1) and ends at top2 over (x2, z2) (a
    belt's top, joined to the slab by a riser, or the slab's top where the end is no belt)."""

    source: str
    target: str
    x1: float
    z1: float
    y1: float
    x2: float
    z2: float
    y2: float
    top1: float
    top2: float


def connector_top(row: ConnectorRow, x: float, z: float) -> float:
    """The height of *row*'s slab top under the plan point (x, z), projected onto its axis and
    clamped to its ends."""
    dx, dz = row.x2 - row.x1, row.z2 - row.z1
    n = dx * dx + dz * dz
    f = 0.0 if n <= 1e-12 else max(0.0, min(1.0, ((x - row.x1) * dx + (z - row.z1) * dz) / n))
    return row.y1 + (row.y2 - row.y1) * f


def connector_point(row: ConnectorRow, progress: float, start=None, end=None,
                    half: float = 0.0) -> tuple[float, float, float]:
    """`(x, y, z)` of a part *progress* (0..1) along *row*'s whole path at one speed; y is the
    part's base. From *start* (its plan point on the source belt, at `top1`) it slides clear of
    the belt's end (*half* its length past the exit), goes down beside the riser to the slab's
    top, along the slab, up beside the next riser *half* short of the entry and on to *end* (its
    plan point joining the target belt, at `top2`). An end that is no belt has no riser."""
    dx, dz = row.x2 - row.x1, row.z2 - row.z1
    length = math.hypot(dx, dz)
    ux, uz = (dx / length, dz / length) if length > 1e-9 else (0.0, 0.0)
    h = max(0.0, min(half, length / 2.0))
    rise1, rise2 = row.top1 > row.y1 + 1e-6, row.top2 > row.y2 + 1e-6
    a = (row.x1 + ux * h, row.z1 + uz * h) if rise1 else (row.x1, row.z1)
    b = (row.x2 - ux * h, row.z2 - uz * h) if rise2 else (row.x2, row.z2)
    pts = [] if start is None else [(float(start[0]), row.top1, float(start[1]))]
    pts += [(a[0], row.top1, a[1])] if rise1 else []
    pts += [(a[0], row.y1, a[1]), (b[0], row.y2, b[1])]
    pts += [(b[0], row.top2, b[1])] if rise2 else []
    pts += [] if end is None else [(float(end[0]), row.top2, float(end[1]))]
    legs = [math.dist(p, q) for p, q in zip(pts, pts[1:])]
    s = max(0.0, min(1.0, float(progress))) * sum(legs)
    for (p, q), leg in zip(zip(pts, pts[1:]), legs):
        if s <= leg and leg > 1e-12:
            f = s / leg
            return tuple(p[m] + (q[m] - p[m]) * f for m in range(3))
        s -= leg
    return pts[-1]


def _unit(v):
    n = math.sqrt(sum(c * c for c in v)) or 1.0
    return tuple(c / n for c in v)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _quad(pp, nn, ii, corners, normal) -> None:
    """Two triangles of the quad *corners*, wound to face *normal* (the page's materials are
    single-sided, so a face wound the other way would be culled)."""
    a, b, c = corners[0], corners[1], corners[2]
    face = _cross(tuple(b[m] - a[m] for m in range(3)), tuple(c[m] - a[m] for m in range(3)))
    if sum(face[m] * normal[m] for m in range(3)) < 0:
        corners = corners[::-1]
    base = len(pp)
    pp += corners
    nn += [normal] * 4
    ii += [(base, base + 1, base + 2), (base, base + 2, base + 3)]


def connector_triangles(rows) -> tuple[tuple, tuple, list]:
    """`((positions, normals, indices) of the slabs, (positions, normals, indices) of the heads,
    [((source, target), first slab vertex)])` of the connectors *rows*: each slab a box of
    `CONNECTOR_WIDTH_M` by `CONNECTOR_THICK_M` with a face per side (flat normals, sloped where
    its ends differ in height), each head a flat triangle on its top near the target end."""
    slab_p, slab_n, slab_i, head_p, head_n, head_i, starts = [], [], [], [], [], [], []
    quad = _quad
    for row in rows:
        dx, dz = row.x2 - row.x1, row.z2 - row.z1
        length = math.hypot(dx, dz)
        if length <= 1e-6:
            continue
        ux, uz = dx / length, dz / length
        px, pz = -uz * CONNECTOR_WIDTH_M / 2.0, ux * CONNECTOR_WIDTH_M / 2.0
        t = CONNECTOR_THICK_M
        # Corners: (end, side, top?) -> point; side +1 is +p.
        def at(end, side, top):
            x, z, y = (row.x1, row.z1, row.y1) if end == 0 else (row.x2, row.z2, row.y2)
            return (x + side * px, (y if top else y - t), z + side * pz)
        starts.append(((row.source, row.target), len(slab_p)))
        along = (dx, row.y2 - row.y1, dz)
        across = (px, 0.0, pz)
        up = _unit(_cross(across, along))
        if up[1] < 0:
            up = tuple(-c for c in up)
        quad(slab_p, slab_n, slab_i, [at(0, -1, True), at(0, 1, True), at(1, 1, True),
                                      at(1, -1, True)], up)
        quad(slab_p, slab_n, slab_i, [at(0, -1, False), at(1, -1, False), at(1, 1, False),
                                      at(0, 1, False)], tuple(-c for c in up))
        quad(slab_p, slab_n, slab_i, [at(0, 1, False), at(1, 1, False), at(1, 1, True),
                                      at(0, 1, True)], _unit(across))
        quad(slab_p, slab_n, slab_i, [at(0, -1, False), at(0, -1, True), at(1, -1, True),
                                      at(1, -1, False)], _unit((-px, 0.0, -pz)))
        quad(slab_p, slab_n, slab_i, [at(0, -1, False), at(0, 1, False), at(0, 1, True),
                                      at(0, -1, True)], (-ux, 0.0, -uz))
        quad(slab_p, slab_n, slab_i, [at(1, -1, False), at(1, -1, True), at(1, 1, True),
                                      at(1, 1, False)], (ux, 0.0, uz))
        # The head: a triangle on the top, its tip a little short of the target end.
        head = min(ARROW_HEAD_M, length * 0.6)
        half = CONNECTOR_WIDTH_M * 0.4
        tip = length - min(0.1, length * 0.1)

        def on_top(s_along, s_across):
            f = s_along / length
            y = row.y1 + (row.y2 - row.y1) * f + CONNECTOR_HEAD_LIFT_M
            return (row.x1 + ux * s_along - uz * s_across, y, row.z1 + uz * s_along + ux * s_across)
        base = len(head_p)
        head_p += [on_top(tip - head, -half), on_top(tip - head, half), on_top(tip, 0.0)]   # up-facing
        head_n += [up] * 3
        head_i += [(base, base + 1, base + 2)]
    return (slab_p, slab_n, slab_i), (head_p, head_n, head_i), starts


def riser_triangles(rows) -> tuple[list, list, list]:
    """`(positions, normals, indices)` of the connectors' risers (D1709): at each end whose path
    height is over the slab's top (a belt end), a square rod `CONNECTOR_RISER_M` across, from
    the floor to that height, centred on the end point and turned with the slab; four sides
    and a top cap."""
    pp, nn, ii = [], [], []
    half = CONNECTOR_RISER_M / 2.0
    for row in rows:
        dx, dz = row.x2 - row.x1, row.z2 - row.z1
        length = math.hypot(dx, dz)
        ux, uz = (dx / length, dz / length) if length > 1e-6 else (1.0, 0.0)
        vx, vz = -uz, ux
        for x, z, y, top in ((row.x1, row.z1, row.y1, row.top1), (row.x2, row.z2, row.y2, row.top2)):
            if top <= y + 1e-6:
                continue

            def c(a, b, h):
                return (x + (ux * a + vx * b) * half, h, z + (uz * a + vz * b) * half)
            for (a, b), normal in (((1, 0), (ux, 0.0, uz)), ((-1, 0), (-ux, 0.0, -uz)),
                                   ((0, 1), (vx, 0.0, vz)), ((0, -1), (-vx, 0.0, -vz))):
                # The side at a=+-1 (or b=+-1), spanning the other axis.
                if a:
                    corners = [c(a, -1, 0.0), c(a, 1, 0.0), c(a, 1, top), c(a, -1, top)]
                else:
                    corners = [c(-1, b, 0.0), c(1, b, 0.0), c(1, b, top), c(-1, b, top)]
                _quad(pp, nn, ii, corners, normal)
            _quad(pp, nn, ii, [c(-1, -1, top), c(1, -1, top), c(1, 1, top), c(-1, 1, top)],
                  (0.0, 1.0, 0.0))
    return pp, nn, ii


def light_rig(bounds) -> dict:
    """Where the view's lights stand for a scene of *bounds* (xmin, zmin, xmax, zmax): `target`
    (the centre on the floor), `key` (a warm light from the north-west, which casts the
    shadows), `fill` (a cool one from the opposite side) and `extent` (the longer side, at
    least 10 m), shared by the renderer and the hosted page's scene."""
    xmin, zmin, xmax, zmax = bounds
    cx, cz = (xmin + xmax) / 2.0, (zmin + zmax) / 2.0
    extent = max(xmax - xmin, zmax - zmin, 10.0)
    return {"target": (cx, 0.0, cz), "key": (cx - 0.45 * extent, extent, cz - 0.7 * extent),
            "fill": (cx + extent, extent * 0.5, cz + extent), "extent": extent}


GENERIC_LAMP_RADIUS_M = 0.125


def generic_lamp_at(row: "AssetRow") -> tuple[float, float, float] | None:
    """Where the generic status lamp of a full-size asset with no `lamp` node of its own stands,
    in the asset's frame, resting on what is drawn (#2102): on a mesh's highest point
    (`glb.mesh_peak`; the footprint's corner at the box's top was air over a stretch wrapper's
    turntable, its mast at the other end), at the footprint box's corner on its top when there
    is no mesh, and None (no generic lamp) when the mesh cannot be read. Studio's view and the
    3D page's scene file both place it here."""
    if row.mesh:
        from nagasim.scene.glb import mesh_peak

        peak = mesh_peak(row.mesh)
        if peak is None:
            return None
        return (peak[0], peak[1] + GENERIC_LAMP_RADIUS_M, peak[2])
    return (row.w / 2 - 0.25, row.h + GENERIC_LAMP_RADIUS_M, row.d / 2 - 0.25)


def asset_label_at(row: "AssetRow") -> tuple[float, float, float]:
    """Where an asset's name label stands: half a metre over its top."""
    return (row.x, row.h + 0.5, row.z)


def tile_label_at(row: "TileRow") -> tuple[float, float, float]:
    """Where a tile's name label stands: 0.35 m over its top."""
    return (row.x, row.y0 + row.h + 0.35, row.z)


LABEL_MODES = ("all", "assets", "none")     # View > Labels, as `canvas.LABEL_MODES`


def label_mode(info: Mapping | None) -> str:
    """The model's saved `View > Labels` mode (`document.info["labels"]`); unknown reads "all"."""
    mode = str((info or {}).get("labels") or "all")
    return mode if mode in LABEL_MODES else "all"


def label_shown(mode: str, has_graphic: bool) -> bool:
    """Whether a block's name label shows under label *mode*: every one under "all", a library
    item's (*has_graphic*) under "assets", none under "none". The view and the 3D page both ask."""
    return mode == "all" or (mode == "assets" and has_graphic)


def tile_has_graphic(row: "TileRow", graphic: Mapping[str, bool]) -> bool:
    """A tile label's "assets" filter: a label tile names its item, so it takes that item's
    `has_graphic` (*graphic*: {asset name: has_graphic}); another tile has one if it has a definition."""
    return graphic.get(row.beside, False) if row.beside else bool(row.definition)


def wall_rows(building: dict | None) -> list[WallRow]:
    """The building's walls as boxes: every run (`nagasim.core.building.wall_runs`) cut by its
    openings, the outer ends grown by half a thickness so corners close (the film's rule,
    `nagasim.scene.walls.wall_pieces`). A malformed building has none."""
    if not building:
        return []
    from nagasim.core.building import WALL_FINISHES, validate_building, wall_runs
    from nagasim.scene.provider import provider
    from nagasim.scene.walls import wall_pieces

    problems: list = []
    validate_building({"building": building}, problems)
    if any(p.severity == "error" for p in problems):
        return []
    rows = []
    for run in wall_runs(building):
        colour = provider().wall_colour(building, run["finish"])
        texture = run["finish"] if run["finish"] in WALL_FINISHES else ""
        for (ax, ay), (bx, by), t in wall_pieces(run, run["thickness"]):
            x1, _, z1 = to_world(ax, ay)
            x2, _, z2 = to_world(bx, by)
            x, z, length, yaw = bar_geometry(x1, z1, x2, z2)
            rows.append(WallRow(x=x, z=z, length=length, yaw=yaw, thickness=t,
                                height=float(run["height"]), color=colour, finish=texture))
    return rows


@dataclass(frozen=True, slots=True)
class Ground:
    """The floor plane. `x`, `z` are its centre; `w` runs along X, `d` along Z."""

    x: float
    z: float
    w: float
    d: float
    image: str = ""
    opacity: float = 1.0


@dataclass(slots=True)
class SceneInputs:
    """Everything `Scene3D.build` reads, as one object (its keyword arguments, same names and
    meanings). `gather.scene_inputs` fills it from a document; the Qt-side values
    (`family_colors`, `theme_key`, `link_color`) arrive here as plain strings."""

    blocks: dict = field(default_factory=dict)
    places: dict = field(default_factory=dict)
    graphics: dict = field(default_factory=dict)
    links: list = field(default_factory=list)
    network: dict | None = None
    meshes: dict = field(default_factory=dict)
    selected: frozenset = frozenset()
    background: dict | None = None
    image_size: tuple[int, int] | None = None
    building: dict | None = None
    block_types: dict = field(default_factory=dict)
    canvas_points: dict = field(default_factory=dict)
    movers: frozenset = frozenset()
    units_per_metre: float = CANVAS_UNITS_PER_METRE
    robots: dict = field(default_factory=dict)
    asset_3d: dict = field(default_factory=dict)
    asset_sizes: dict = field(default_factory=dict)
    family_colors: dict = field(default_factory=dict)
    theme_key: str = ""
    link_color: str = DEFAULT_COLOR
    notes: list = field(default_factory=list)
    # {block: its robot record}, for the view to draw and pose; `build` does not read it.
    robot_records: dict = field(default_factory=dict)
    # Plan C (D1427): {piece: {"kind", "start", "segments", "diverts"}} for every placed CONVEYOR
    # with a drawable `path` (kind "" when untyped), {transfer: {"transfer", "position",
    # "rotation", "line_type", "lift_height"}} for every placed CONVEYOR_TRANSFER.
    floor_pieces: dict = field(default_factory=dict)
    # The model's `annotations` list; the items with a `place_3d` become `Scene3D.graphics` (D1551).
    annotations: list = field(default_factory=list)
    # D1655: {block: {"rack", "size", "fill", "source", "rest", "item"}} of every block drawn as a
    # rack or with a `fill` (`rack_loads` reads it); `build` does not.
    racks: dict = field(default_factory=dict)
    # D1708: {(source, target): (exit point or None, entry point or None)} of every link with a
    # travel time; a point is a belt's end (`beltpose.belt_end`), None the block's place.
    link_ends: dict = field(default_factory=dict)
    # D2148: the agents' spaces on the floor (`agent_areas`) and the highest altitude their looks
    # fly at (`agent_top`). Set by a view that draws agents; empty, the scene is the blocks' alone.
    agent_areas: tuple = ()
    agent_top: float = 0.0


@dataclass(slots=True)
class Scene3D:
    """Everything the 3D view draws, built once per model change."""

    assets: list[AssetRow] = field(default_factory=list)
    nodes: list[NodeRow] = field(default_factory=list)
    segments: list[SegmentRow] = field(default_factory=list)
    links: list[LinkRow] = field(default_factory=list)
    walls: list[WallRow] = field(default_factory=list)
    ground: Ground = Ground(0.0, 0.0, 20.0, 20.0)
    bounds: tuple[float, float, float, float] = EMPTY_BOUNDS
    # What the camera fits (walk 2026-11-21, F4): the items with CONTENT_MARGIN_M, where
    # `bounds` keeps its wide margin for the ground. The wide one framed a 15 m line in 37 m.
    content_bounds: tuple[float, float, float, float] = EMPTY_BOUNDS
    content_margin: float = CONTENT_MARGIN_M
    # {("block", name) or ("kind", kind): the points `content_bounds` grew to}: `shown_bounds`.
    extent_points: dict[tuple[str, str], list[tuple[float, float]]] = field(default_factory=dict)
    hidden: int = 0             # blocks with no place on the floor
    hidden_links: int = 0       # links skipped because an end has no place
    dropped_links: int = 0      # links past MAX_LINKS_3D
    tiles: list[TileRow] = field(default_factory=list)
    belts: list[BeltRow] = field(default_factory=list)
    arrows: list[ArrowRow] = field(default_factory=list)
    # D1708: the links with a travel time, drawn as slabs in place of their arrows.
    connectors: list[ConnectorRow] = field(default_factory=list)
    # {block: (glow colour, names of the rows that glow with it)}; the view adds the rows it
    # draws itself (a fleet's vehicles).
    glow: dict[str, tuple[str, frozenset[str]]] = field(default_factory=dict)
    robots: list[RobotRow] = field(default_factory=list)
    # {block: (x, z, yaw)}: the final place of every drawn block, placed or bumped (a robot
    # block's own place, not its robot's).
    places: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)      # one plain sentence each, for the status bar
    # {block: footprint}: where the block's tokens queue and its lamp state applies -- its
    # mesh, full tile or belt, or for a robot block its own place (a palletizer's pallet).
    footprints: dict[str, floorplace.Footprint] = field(default_factory=dict)
    # Plan C: the floor pieces' and transfers' kit parts; {block: its chord boxes (a box per
    # straight, per CHORD_M arc chord, a transfer's deck) at its width and TOC}, which serve
    # picking, glow, the bump and an untyped piece's drawing (D1429); {block: its TOC}.
    kit: list[KitRow] = field(default_factory=list)
    kit_boxes: dict[str, list[BeltRow]] = field(default_factory=dict)
    ride_heights: dict[str, float] = field(default_factory=dict)
    # The graphics items with a 3D place (`graphic_items.drawable(.., "3d")`: checked, defaults
    # filled), drawn by `SceneRenderer.set_graphics` and picked by `ray_pick` (D1551).
    graphics: list[dict] = field(default_factory=list)
    # D2148: with agents drawn, the building's own `ground_3d` colours the whole floor ("" keeps
    # the theme's), and the camera's fit leaves room for agents flying this high.
    ground_color: str = ""
    agent_top: float = 0.0
    agent_areas: tuple = ()

    @classmethod
    def build(cls, *, blocks: dict[str, dict], places: dict[str, tuple[float, float] | None],
              graphics: dict[str, dict | None], links: list[tuple[str, str]],
              network: dict | None, meshes: dict[str, str] | None = None,
              selected: set[str] | frozenset[str] = frozenset(),
              background: dict | None = None,
              image_size: tuple[int, int] | None = None,
              building: dict | None = None,
              margin_m: float = 10.0,
              block_types: dict[str, str] | None = None,
              canvas_points: dict[str, tuple[float, float]] | None = None,
              movers: frozenset[str] = frozenset(),
              units_per_metre: float = CANVAS_UNITS_PER_METRE,
              robots: dict[str, tuple[float, float, float, float, float]] | None = None,
              asset_3d: dict[str, str] | None = None,
              asset_sizes: dict[str, tuple[float, float, float]] | None = None,
              family_colors: dict[str, str] | None = None,
              theme_key: str = "",
              link_color: str = DEFAULT_COLOR,
              notes: list[str] | None = None,
              floor_pieces: dict | None = None,
              annotations: list | None = None,
              link_ends: dict | None = None,
              agent_areas: Sequence = (),
              agent_top: float = 0.0,
              tiles: bool = False) -> "Scene3D":
        """Turn the layout view's inputs into draw rows.

        `blocks[name]` carries "definition", "layout_rotation", "description", "on_network" (a
        compact mesh on the path network is a floor tag, `NODE_TAG_SIZE_M`) and, for a
        CONVEYOR, "length" (metres) and "from_node"/"to_node"; `places[name]` is the plan point
        in metres or None; `graphics[name]` the asset graphics dict (`size_m`, `height_m`,
        `color`) or None. `meshes` maps a library definition, or an `asset_3d` name
        ("library/asset"; `asset_3d` is {block: name}), to its GLB path; `asset_sizes` maps
        such a name to its mesh's (w, d, h) metres, the size a linked mesh stands at.

        With `tiles` False (the default) every placed block is an `AssetRow`, compact where it
        has no footprint, and links are `LinkRow`s: the film, the USD export, rigderive and
        `tracks` read this build, and the arguments after `margin_m` are ignored. The editor,
        the GLB export and the `view_3d` tool build with `tiles` True (`from_inputs`).

        With `tiles` True each block becomes one of (D1349): a `BeltRow` (a CONVEYOR with a
        length and a place, or between two nodes; an `AssetRow` instead when its `asset_3d`
        resolves); a `RobotRow`; an `AssetRow` (a mesh or a library footprint); or else a full
        `TileRow`. The first three get a label tile beside them. A block in `movers` is always
        a full tile: its vehicles travel, so nothing is drawn beside them. A block with no place
        starts at `canvas_points[name] / units_per_metre` and is bumped clear
        (`floorplace.place`); one with neither is counted in `hidden`. Links are `ArrowRow`s,
        edge to edge. `family_colors` {block: "#RRGGBB"} and `theme_key` come from the Qt side,
        which this module may not import.

        `robots` is {block: (w, d, dx, dz, dyaw[, h[, cx, cz]])}: the robot's footprint and its offset from
        the block's place in the block's own frame (metres along the block's x and z, and a
        clockwise turn in degrees, as the engine applies a palletizer BATCH's `robot_at`;
        (0, 0, 0) for MOTION). A robot record has no footprint field: the caller gives (w, d)
        as the extent of the robot's generated solids, `h` its height (default
        `ROBOT_HEIGHT_M`) and (cx, cz) the footprint's centre from the base in the robot's own
        frame (default the base). A placed block's robot is fixed; an unplaced one is bumped as a unit,
        its label tile beside it. `notes` (the caller's own status sentences) start
        `Scene3D.notes`. `floor_pieces` is `SceneInputs.floor_pieces`: with `tiles` True a placed
        piece or transfer in it is drawn as kit rows and chord boxes, not a belt (plan C).
        `agent_areas` (`agent_areas`, D2148) grows the floor, the light and the camera's fit to
        the agents' spaces, and lets the building's `ground_3d` colour the floor.

        `places` ({block: (x, z, yaw)}) and `footprints` are filled in both modes."""
        meshes = meshes or {}
        upm = units_per_metre if units_per_metre > 0 else CANVAS_UNITS_PER_METRE
        scene = cls(ground=Ground(0.0, 0.0, 20.0, 20.0), notes=list(notes or ()))
        extent = _Extent()

        net = network or {}
        points: dict[str, tuple[float, float]] = {}
        for node in net.get("nodes") or []:
            name = str(node.get("name") or "")
            if not name:
                continue
            x, _, z = to_world(float(node.get("x") or 0.0), float(node.get("y") or 0.0))
            points[name] = (x, z)
            scene.nodes.append(NodeRow(name=name, x=x, z=z))
            # D1723: a node in the air (an aircraft's approach or climb-out, D1715) is no part
            # of the site, so fit-to-view and the page's whole-site stop frame the ground.
            if float(node.get("height") or 0.0) > 0.0:
                extent.airborne.append((x, z))
            else:
                extent.add(x, z, ("kind", "network"))
        for seg in net.get("segments") or []:
            a, b = str(seg.get("from") or ""), str(seg.get("to") or "")
            if a not in points or b not in points:
                continue
            x, z, length, yaw = bar_geometry(*points[a], *points[b])
            scene.segments.append(SegmentRow(
                a=a, b=b, x=x, z=z, length=length, yaw=yaw,
                two_way=bool(seg.get("two_way", True)),
            ))

        if not tiles:
            # The film, the USD export, rigderive and tracks read this build (spec non-goal:
            # they stay unchanged): every placed block is an AssetRow.
            for name in blocks:
                place = places.get(name)
                if place is None:
                    scene.hidden += 1
                    continue
                gfx = graphics.get(name)
                size = _size_m(gfx)
                rotation = float(blocks[name].get("layout_rotation") or 0.0)
                yaw = yaw_of(rotation)
                if size is not None:
                    w, h, d = size[0], asset_height_m(gfx), size[1]
                else:
                    w, h, d = NODE_TAG_SIZE_M if blocks[name].get("on_network") else COMPACT_SIZE_M
                x, _, z = to_world(place[0], place[1])
                definition = str(blocks[name].get("definition") or "")
                label = _display_label(name, str(blocks[name].get("description") or ""))
                scene.assets.append(AssetRow(
                    name=name, definition=definition, x=x, z=z, yaw=yaw,
                    w=w, h=h, d=d, color=_color_of(gfx), mesh=meshes.get(definition, ""),
                    selected=name in selected, label=label, compact=size is None,
                    has_graphic=gfx is not None,
                ))
                scene.places[name] = (x, z, yaw)
                scene.footprints[name] = floorplace.Footprint(name, x, z, w, d, yaw)
                for cx, cz in _corners(x, z, w, d, yaw):
                    extent.add(cx, cz, ("block", name))
            for source, target in links:
                a, b = places.get(source), places.get(target)
                if a is None or b is None:
                    scene.hidden_links += 1
                    continue
                if len(scene.links) >= MAX_LINKS_3D:
                    scene.dropped_links += 1
                    continue
                scene.links.append(LinkRow(source=source, target=target,
                                           x1=a[0], z1=a[1], x2=b[0], z2=b[1]))
        else:
            scene._tile_rows(extent, points, SceneInputs(
                blocks=blocks, places=places, graphics=graphics, links=links, network=network,
                meshes=meshes, selected=selected, block_types=block_types or {},
                canvas_points=canvas_points or {}, movers=movers, units_per_metre=upm,
                robots=robots or {}, asset_3d=asset_3d or {}, asset_sizes=asset_sizes or {},
                family_colors=family_colors or {},
                theme_key=theme_key, link_color=link_color, floor_pieces=floor_pieces or {},
                link_ends=link_ends or {}))

        if tiles:       # the film and the USD export (tiles False) draw no graphics items
            scene.graphics = graphic_items.drawable(annotations or [], "3d")
            for item in scene.graphics:
                for cx, cz in graphic_footprint(item):
                    extent.add(cx, cz, ("kind", "graphics"))
            for x0, z0, x1, z1 in agent_areas:      # D2148: they show with the `items` layer
                extent.add(x0, z0, ("kind", "items"))
                extent.add(x1, z1, ("kind", "items"))
            if agent_areas:
                scene.agent_areas, scene.agent_top = tuple(agent_areas), max(0.0, float(agent_top))
                walls = (building or {}).get("walls") or {}
                if walls.get("ground_3d"):
                    scene.ground_color = str(buildingplan.colour(building, walls["ground_3d"]))
        scene.walls = wall_rows(building)
        for row in scene.walls:
            for end in (-0.5, 0.5):
                ox, oz = _rotate_y(row.length * end, 0.0, row.yaw)
                extent.add(row.x + ox, row.z + oz, ("kind", "building"))
        image = _ground_image(background, image_size)
        if image is None and scene.walls:
            # No floor-plan image: the building's own floor (fills and door thresholds) is the
            # ground image, at its extent (D1037). "building" names it; the view draws it.
            x0, y0, x1, y1 = building["extent"]
            image = Ground(x=(x0 + x1) / 2.0, z=(y0 + y1) / 2.0, w=x1 - x0, d=y1 - y0,
                           image="building")
        if image is not None:
            extent.add(image.x - image.w / 2.0, image.z - image.d / 2.0, ("kind", "floor"))
            extent.add(image.x + image.w / 2.0, image.z + image.d / 2.0, ("kind", "floor"))

        scene.bounds = extent.bounds(margin_m)
        scene.content_bounds = extent.bounds(min(margin_m, CONTENT_MARGIN_M))
        scene.content_margin, scene.extent_points = min(margin_m, CONTENT_MARGIN_M), extent.points
        if image is not None:
            scene.ground = image
        else:
            xmin, zmin, xmax, zmax = scene.bounds
            scene.ground = Ground(x=(xmin + xmax) / 2.0, z=(zmin + zmax) / 2.0,
                                  w=xmax - xmin, d=zmax - zmin)
        return scene

    @classmethod
    def from_inputs(cls, inputs: "SceneInputs", *, tiles: bool = True) -> "Scene3D":
        """`build` from one gathered `SceneInputs` (`gather.scene_inputs`, the one
        function the editor, the GLB export and the `view_3d` agent tool share, D1298)."""
        return cls.build(**{f.name: getattr(inputs, f.name) for f in fields(inputs)
                            if f.name not in ("robot_records", "racks")}, tiles=tiles)

    def _tile_rows(self, extent: "_Extent", points: dict[str, tuple[float, float]],
                   inputs: "SceneInputs") -> None:
        """`build`'s rows with `tiles=True` (D1349): tiles, belts, robots, meshes with their
        label tiles, the bump and the floor arrows."""
        blocks, places, graphics, links = inputs.blocks, inputs.places, inputs.graphics, inputs.links
        meshes, selected, block_types = inputs.meshes, inputs.selected, inputs.block_types
        canvas_points, movers, upm, robots = (inputs.canvas_points, inputs.movers,
                                              inputs.units_per_metre, inputs.robots)
        asset_3d, family_colors = inputs.asset_3d, inputs.family_colors
        theme_key, link_color = inputs.theme_key, inputs.link_color
        floor = inputs.floor_pieces or {}
        covered = _covered_ends({n: e for n, e in floor.items() if places.get(n) is not None},
                                links)
        # {block: (kit rows, chord boxes, TOC, boxes drawn as belts)} of the kit items
        kit_of: dict[str, tuple[list[KitRow], list[BeltRow], float, bool]] = {}
        scene = self

        def classify(name: str, block: dict, placed: bool) -> tuple[_Item, str | None]:
            """What *name* is drawn as and its footprint, and a status note or None; a belt
            between two nodes is placed here."""
            rotation = float(block.get("layout_rotation") or 0.0)
            yaw = yaw_of(rotation)
            note, mesh = None, ""
            ref = asset_3d.get(name)
            if ref:
                mesh = meshes.get(ref, "")
                if not mesh:
                    note = f"{name}: 3D asset '{ref}' is not installed."
            if name in movers and not mesh:
                # A fleet's owner is a tile, unless the model links it a mesh of its own (D1714:
                # a staff pool's desk or station stands where its staff park).
                return _Item(name, "tile", *TILE_SIZE_M, yaw), note
            gfx = graphics.get(name)
            own_mesh = bool(mesh)       # the block's own asset_3d, not its library's mesh
            # A linked mesh stands at its own size (the manifest's), not at a compact tag's.
            own_size = inputs.asset_sizes.get(ref) if own_mesh else None
            definition = str(block.get("definition") or "")
            if not mesh and definition:
                mesh = meshes.get(definition, "")
            entry = floor.get(name)
            if entry is not None and placed and not own_mesh:
                # A floor piece or transfer is its kit, never the belt branch below (plan C).
                made = _kit_item(name, entry, covered.get(name, ()))
                if made is not None:
                    kit_of[name] = made[1:]
                    return made[0], note
            elif entry is not None and "segments" in entry and not own_mesh:
                # An unplaced piece is bumped as its whole path, not a tile, so the spot it gets
                # (`place_on_floor` writes it) leaves its run clear of its neighbours; its kit is
                # laid out at that spot after the bump. Its entry is the base, (fx, fz) the
                # footprint's centre from it.
                made = _kit_item(name, {**entry, "start": Pose(0.0, 0.0, entry["start"][2])}, ())
                if made is not None:
                    item = made[0]
                    item.fx, item.fz, item.ox, item.oz = item.ox, item.oz, 0.0, 0.0
                    item.x = item.z = None
                    return item, note
            if name in robots:
                w, d, dx, dz, dyaw, *rest = (float(v) for v in robots[name])
                ox, oz = _rotate_y(dx, dz, yaw)
                robot_yaw = yaw_of(rotation + dyaw)
                cx, cz = rest[1:3] if len(rest) >= 3 else (0.0, 0.0)
                fx, fz = _rotate_y(cx, cz, robot_yaw)
                return _Item(name, "robot", w, d, robot_yaw, h=rest[0] if rest else ROBOT_HEIGHT_M,
                             mesh=mesh, ox=ox, oz=oz, fx=fx, fz=fz, cx=cx, cz=cz), note
            size = _size_m(gfx)
            if str(block_types.get(name, "")).upper() == "CONVEYOR":
                run = None
                a = points.get(str(block.get("from_node") or ""))
                b = points.get(str(block.get("to_node") or ""))
                if a is not None and b is not None and a != b:
                    x, z, length, belt_yaw = bar_geometry(*a, *b)
                    run = (length, belt_yaw, x, z)
                else:
                    length = block.get("length")
                    # An unplaced belt has no floor line to run along: a tile at its canvas point.
                    if placed and isinstance(length, (int, float)) \
                            and not isinstance(length, bool) and length > 0:
                        run = (float(length), yaw, None, None)
                if run is not None:
                    length, belt_yaw, x, z = run
                    if own_mesh:
                        # The modeller's own conveyor mesh replaces the generated belt, laid
                        # along the belt's run, at the belt's size unless the asset has one.
                        if own_size is not None:
                            w, d, h = own_size
                        else:
                            w, h, d = (size[0], asset_height_m(gfx), size[1]) if size is not None \
                                else (length, BELT_HEIGHT_M, BELT_WIDTH_M)
                        return _Item(name, "asset", w, d, belt_yaw, h=h, mesh=mesh, x=x, z=z), note
                    return _Item(name, "belt", length, BELT_WIDTH_M, belt_yaw, h=BELT_HEIGHT_M,
                                 x=x, z=z), note
            if size is not None or mesh:
                if own_size is not None:
                    (w, d, h), size = own_size, own_size[:2]
                elif size is not None:
                    w, h, d = size[0], asset_height_m(gfx), size[1]
                else:
                    w, h, d = NODE_TAG_SIZE_M if block.get("on_network") else COMPACT_SIZE_M
                return _Item(name, "asset", w, d, yaw, h=h, mesh=mesh, compact=size is None), note
            return _Item(name, "tile", *TILE_SIZE_M, yaw), note

        # Where an unplaced block starts: its canvas point mapped onto the floor the way the
        # placed blocks' canvas points map onto theirs (`canvas_fit`), else at the default scale.
        fit = canvas_fit({n: canvas_points[n] for n in canvas_points if places.get(n) is not None},
                         {n: places[n] for n in canvas_points if places.get(n) is not None}, upm)
        items: list[_Item] = []
        for name, block in blocks.items():
            place = places.get(name)
            item, note = classify(name, block, place is not None)
            if note:
                scene.notes.append(note)
            if item.x is None:
                if place is not None:
                    bx, _, bz = to_world(place[0], place[1])
                    item.x, item.z = bx + item.ox, bz + item.oz
                elif name in canvas_points:
                    sx, sz = _on_floor(fit, canvas_points[name])
                    item.start = (sx + item.ox, sz + item.oz)
                else:
                    scene.hidden += 1
                    continue
            item.fixed = item.start is None
            items.append(item)

        # The real items stand where the model puts them; labels, then the unplaced blocks in
        # canvas reading order, are bumped around them (spec, "Builder's questions"). A placed
        # plain block is fixed too: its tokens and the modeller's layout anchor at its exact
        # place, so two placed tiles at one point stay where the modeller put them.
        placed = [i for i in items if i.fixed]
        unplaced = sorted((i for i in items if not i.fixed), key=lambda i: (i.start[1], i.start[0]))
        # A piece stands in the bump as its chord boxes, so a tile may stand inside its curve.
        fixed = [f for i in placed for f in (
            [floorplace.Footprint(b.name, b.x, b.z, b.length, b.width, b.yaw)
             for b in kit_of[i.name][1]] if i.kind == "kit" else [i.footprint()])]
        wanted = [floorplace.Footprint(i.name, i.start[0] + i.fx, i.start[1] + i.fz, i.w, i.d, i.yaw)
                  for i in unplaced]
        _place_labels(placed, fixed, ahead=wanted)
        spots = floorplace.place(fixed, wanted, gap_m=PLACE_GAP_M)
        for i in unplaced:
            # A robot is bumped as a unit, its block's place with it; the spot is its footprint's.
            i.x, i.z = spots[i.name][0] - i.fx, spots[i.name][1] - i.fz
            fixed.append(i.footprint())
        _place_labels(unplaced, fixed)

        # D1432: a placed plain tile stays on the floor whatever it overlaps (the D1 lift is gone).

        drawn: dict[str, _Item] = {}
        for item in items:
            name = item.name
            block = blocks[name]
            drawn[name] = item
            block_yaw = yaw_of(float(block.get("layout_rotation") or 0.0)) \
                if item.kind == "robot" else item.yaw
            scene.places[name] = (item.x - item.ox, item.z - item.oz, block_yaw)
            family = family_colors.get(name)
            family = family if isinstance(family, str) and _COLOR_RE.match(family) else DEFAULT_COLOR
            gfx = graphics.get(name)
            # A library item's tile and glow take its library's colour, a plain block's its
            # family fill.
            own = (gfx or {}).get("color")
            color = own if isinstance(own, str) and _COLOR_RE.match(own) else family
            btype = block_types.get(name, "")
            definition = str(block.get("definition") or "")
            label = _display_label(name, str(block.get("description") or ""))
            glowing = {f"{name}#tile"}
            if not extent.in_the_air(item.start or scene.places[name][:2]):     # D1723
                for cx, cz in floorplace.corners(item.footprint()):
                    extent.add(cx, cz, ("block", name))
            if item.kind == "belt":
                scene.belts.append(BeltRow(name=f"{name}#belt", x=item.x, z=item.z, yaw=item.yaw,
                                           length=item.w, width=item.d, height=BELT_HEIGHT_M))
                glowing.add(f"{name}#belt")
            elif item.kind == "kit":
                if name not in kit_of:          # bumped: laid out from its spot
                    px, py = from_world(item.x, item.z)
                    entry = floor[name]
                    kit_of[name] = _kit_item(name, {**entry, "start": Pose(
                        px, py, entry["start"][2])}, ())[1:]
                rows, boxes, toc, generated = kit_of[name]
                scene.kit.extend(rows)
                scene.kit_boxes[name] = boxes
                scene.ride_heights[name] = toc
                if generated:           # untyped (D1429): the boxes are what is drawn
                    scene.belts.extend(boxes)
                glowing.update(b.name for b in boxes)
            elif item.kind == "robot":
                scene.robots.append(RobotRow(name=name, x=item.x, z=item.z, yaw=item.yaw,
                                             w=item.w, d=item.d, mesh=item.mesh, h=item.h,
                                             cx=item.cx, cz=item.cz))
                glowing.add(name)
            elif item.kind == "asset":
                scene.assets.append(AssetRow(
                    name=name, definition=definition,
                    x=item.x, z=item.z, yaw=item.yaw, w=item.w, h=item.h, d=item.d,
                    color=_color_of(gfx), mesh=item.mesh, selected=name in selected,
                    label=label, compact=item.compact, has_graphic=gfx is not None))
                glowing.add(name)
            if item.kind == "robot":     # a robot block's own place: its tokens and pallet stand there
                bx, bz, _ = scene.places[name]
                scene.footprints[name] = floorplace.Footprint(name, bx, bz, *TILE_SIZE_M, block_yaw)
            else:
                scene.footprints[name] = item.footprint()
            shape = blockshape.shape_of(btype)
            face_key = (btype, definition, theme_key)
            if item.label_at is None:
                scene.tiles.append(TileRow(
                    name=f"{name}#tile", x=item.x, z=item.z, yaw=item.yaw, w=item.w, d=item.d,
                    h=TILE_HEIGHT_M, shape=shape, color=color, face_key=face_key, label=label,
                    definition=definition, y0=item.y0))
            else:
                lw, ld = _LABEL_SIZE_M
                scene.tiles.append(TileRow(
                    name=f"{name}#tile", x=item.label_at[0], z=item.label_at[1], yaw=0.0,
                    w=lw, d=ld, h=TILE_HEIGHT_M, shape=shape, color=color, face_key=face_key,
                    label=label, beside=name, definition=definition))
                # Labels stay out of the extent: they stand within a metre or two of their
                # item, inside the fit margin, and the bounds keep meaning "the model's items".
            scene.glow[name] = (color, frozenset(glowing))

        timed = inputs.link_ends or {}
        tops = ride_tops(scene)
        for (source, target), (exit_at, entry_at) in timed.items():
            a = exit_at if exit_at is not None else scene.places.get(source)
            b = entry_at if entry_at is not None else scene.places.get(target)
            if a is None or b is None or source == target:
                continue
            # D1709: the slab lies on the floor; a belt end's path starts at the belt's top.
            floor = CONNECTOR_THICK_M
            top1 = tops.get(source, BELT_HEIGHT_M) if exit_at is not None else floor
            top2 = tops.get(target, BELT_HEIGHT_M) if entry_at is not None else floor
            scene.connectors.append(ConnectorRow(
                source=source, target=target, x1=float(a[0]), z1=float(a[1]), y1=floor,
                x2=float(b[0]), z2=float(b[1]), y2=floor, top1=top1, top2=top2))
        for source, target in links:
            a, b = drawn.get(source), drawn.get(target)
            if a is None or b is None:
                scene.hidden_links += 1
                continue
            if source == target or (source, target) in timed:
                continue
            # Edge to edge, so the arrow lies between its two ends, not under them.
            (ax, az), (bx, bz) = a.centre(), b.centre()
            dx, dz = bx - ax, bz - az
            dist = math.hypot(dx, dz)
            if dist <= 1e-9:
                continue
            ux, uz = dx / dist, dz / dist
            ta, tb = a.reach(ux, uz), b.reach(-ux, -uz)
            if dist - ta - tb <= 1e-6:
                continue            # the two footprints meet along the line: nothing between
            if len(scene.arrows) >= MAX_LINKS_3D:
                scene.dropped_links += 1
                continue
            scene.arrows.append(ArrowRow(source=source, target=target,
                                         x1=ax + ux * ta, z1=az + uz * ta,
                                         x2=bx - ux * tb, z2=bz - uz * tb, color=link_color))


def ride_tops(scene: "Scene3D") -> dict[str, float]:
    """{block: the top a part rides on}: a floor piece's own top of conveyor (a typed piece
    draws no belt box, so only `ride_heights` knows it), else the generated belt's, else the
    block's own mesh's height."""
    tops = {row.name.rsplit("#", 1)[0]: BELT_HEIGHT_M for row in scene.belts}
    tops.update((row.name, row.h) for row in scene.assets if row.mesh and row.name not in tops)
    tops.update(scene.ride_heights)
    return tops


def canvas_fit(canvas: dict, floor: dict, units_per_metre: float = CANVAS_UNITS_PER_METRE
               ) -> tuple[float, float, float]:
    """(scale, dx, dz) mapping a canvas point (scene units) onto the floor (plan metres) as
    `scale * point + (dx, dz)`: a similarity (one uniform scale and a translation, no
    rotation) fitted to the placed blocks' {name: canvas point} -> {name: floor place}. With
    fewer than two distinct canvas points, or floor places that do not spread, the scale is
    `1 / units_per_metre` (`CANVAS_UNITS_PER_METRE` by default: a canvas cell onto a tile);
    the shift is then the one that maps the placed blocks' mean canvas point onto their mean
    floor place, so one placed block draws the rest around it, and nothing placed means none.

    The scale is the ratio of the two spreads (root-mean-square distance from the centroid),
    the shift then the least-squares one, mean(floor) - scale * mean(canvas). The
    least-squares scale itself is not used: in a model whose placed blocks run against their
    canvas order (palletizing_line) it is negative, a half turn the ruling excludes, and the
    unplaced blocks would start a canvas-scale 170 m away. Canvas y runs down as plan y does,
    so no axis flips."""
    unit = 1.0 / (units_per_metre if units_per_metre > 0 else CANVAS_UNITS_PER_METRE)
    names = [n for n in canvas if n in floor]
    if not names:
        return unit, 0.0, 0.0
    cs = [tuple(map(float, canvas[n][:2])) for n in names]
    ps = [tuple(map(float, floor[n][:2])) for n in names]
    cx, cy = sum(c[0] for c in cs) / len(cs), sum(c[1] for c in cs) / len(cs)
    px, py = sum(q[0] for q in ps) / len(ps), sum(q[1] for q in ps) / len(ps)
    default = (unit, px - unit * cx, py - unit * cy)
    if len(set(cs)) < 2:
        return default
    spread_c = sum((c[0] - cx) ** 2 + (c[1] - cy) ** 2 for c in cs)
    spread_p = sum((q[0] - px) ** 2 + (q[1] - py) ** 2 for q in ps)
    if spread_c < _MIN_CANVAS_SPREAD ** 2 * len(cs):
        return default          # canvas points all but on one spot: the ratio would blow up
    scale = math.sqrt(spread_p / spread_c)
    if not (scale > 1e-9 and math.isfinite(scale)):
        return default          # every placed block on one spot: nothing to scale by
    return scale, px - scale * cx, py - scale * cy


# Below this root-mean-square spread (canvas scene units; a block is 120 wide) the placed
# blocks' canvas points count as one spot.
_MIN_CANVAS_SPREAD = 1.0


def _on_floor(fit: tuple[float, float, float], point) -> tuple[float, float]:
    scale, dx, dz = fit
    return float(point[0]) * scale + dx, float(point[1]) * scale + dz


_LABEL_SIZE_M = (TILE_SIZE_M[0] * LABEL_TILE_SCALE, TILE_SIZE_M[1] * LABEL_TILE_SCALE)
# A label starts this far clear of its item's grown footprint, so its exact start is free and
# the bump moves it only when something else stands there.
_LABEL_MARGIN_M = 0.05
_LABEL_SIDE_STEP_M = 0.5        # floorplace.place's default step_m (#2307)


@dataclass(slots=True)
class _Item:
    """One block on its way to rows: its kind, its footprint (w x d metres, turned by yaw) and,
    once placed, its centre and its label tile's centre. (ox, oz) is a robot's offset from its
    block's place in world axes; `fixed` says the model placed it (else it is bumped)."""

    name: str
    kind: str               # "tile" | "belt" | "robot" | "asset" | "kit"
    w: float
    d: float
    yaw: float
    h: float = TILE_HEIGHT_M
    mesh: str = ""
    compact: bool = False
    x: float | None = None
    z: float | None = None
    ox: float = 0.0
    oz: float = 0.0
    fx: float = 0.0         # a robot's footprint centre from its base, world axes
    fz: float = 0.0
    cx: float = 0.0         # the same in the robot's own frame
    cz: float = 0.0
    fixed: bool = False
    start: tuple[float, float] | None = None
    label_at: tuple[float, float] | None = None
    y0: float = 0.0

    def centre(self) -> tuple[float, float]:
        return self.x + self.fx, self.z + self.fz

    def footprint(self) -> floorplace.Footprint:
        return floorplace.Footprint(self.name, *self.centre(), self.w, self.d, self.yaw)

    def reach(self, ux: float, uz: float) -> float:
        """How far from the centre, along the unit direction (ux, uz), the footprint's edge is."""
        lx, lz = _rotate_y(ux, uz, -self.yaw)
        out = math.inf
        if abs(lx) > 1e-12:
            out = min(out, self.w / 2.0 / abs(lx))
        if abs(lz) > 1e-12:
            out = min(out, self.d / 2.0 / abs(lz))
        return 0.0 if out == math.inf else out


def _corners(x, z, w, d, yaw) -> list[tuple[float, float]]:
    return floorplace.corners(floorplace.Footprint("", x, z, w, d, yaw))


# -- graphics items in 3D (D1551) ------------------------------------------------------------
#
# A drawable item (`graphics.drawable(.., "3d")`) stands at `place_3d.at` (plan x, y = world x, z)
# turned by its yaw. Flat (the default) it lies on the floor `elevation` m up, `size` = (width
# along its heading, depth across it); upright it stands on that height, `size` = (width, height).
GRAPHIC_PICK_FLAT_M = 0.02      # a flat item's pick box is this thick: a tile's top (0.06 m) still wins
GRAPHIC_PICK_EDGE_M = 0.3       # a frame is picked by its edge, this wide
GRAPHIC_PICK_THIN_M = 0.05      # an upright item's pick box is this deep


def graphic_footprint(item: dict) -> list[tuple[float, float]]:
    """The plan corners an item covers (an upright one is a line), for the camera's fit."""
    place = item["place_3d"]
    w, d = place["size"]
    x, z = to_world(*place["at"])[::2]
    return _corners(x, z, w, 0.0 if place["upright"] else d, yaw_of(place["yaw"]))


def _graphic_strips(item: dict) -> list[tuple[float, float, float, float]]:
    """`(centre u, centre v, size u, size v)` of the parts of the item's own plane that pick it:
    the whole plane, or for a frame its four edges."""
    w, d = item["place_3d"]["size"]
    if item["kind"] != "frame":
        return [(0.0, 0.0, w, d)]
    e = min(GRAPHIC_PICK_EDGE_M, w / 2.0, d / 2.0)
    return [(0.0, (d - e) / 2.0, w, e), (0.0, -(d - e) / 2.0, w, e),
            ((w - e) / 2.0, 0.0, e, d), (-(w - e) / 2.0, 0.0, e, d)]


def graphic_pick_boxes(items) -> list[tuple]:
    """`("graphic", id, x, z, yaw, w, h, d, y0)` boxes, the shape `ray_pick` tests, for the items
    that have an id."""
    boxes = []
    for item in items:
        name = item.get("id")
        if not isinstance(name, str):
            continue
        place = item["place_3d"]
        x, z = to_world(*place["at"])[::2]
        yaw, up, base = yaw_of(place["yaw"]), place["upright"], float(place["elevation"])
        for cu, cv, su, sv in _graphic_strips(item):
            if up:
                ox, oz = _rotate_y(cu, 0.0, yaw)
                boxes.append(("graphic", name, x + ox, z + oz, yaw, su, sv,
                              GRAPHIC_PICK_THIN_M, base + place["size"][1] / 2.0 + cv - sv / 2.0))
            else:
                ox, oz = _rotate_y(cu, -cv, yaw)
                boxes.append(("graphic", name, x + ox, z + oz, yaw, su, GRAPHIC_PICK_FLAT_M,
                              sv, base))
    return boxes


# -- the conveyor kit (plan C, D1427) ------------------------------------------------------------
#
# Orientation (ruling 2, checkpoint 1). A Placement is plan x, y (east, SOUTH) and a clockwise
# heading; `to_world` and `yaw_of` turn it into X = x, Z = y, yaw = -heading, a rotation with
# no mirror (FRAMES above), so a part's +X runs along its heading and its +Z lies on the plan's
# right, as `conveyorkit.PartSpec` assumes: the kit turns its side-specific parts itself.

def _kit_row(piece: str, p: "conveyorkit.Placement") -> KitRow:
    x, y, z = to_world(p.x, p.y, p.up)
    return KitRow(piece, p.part, x, y, z, yaw_of(p.heading), p.scale, p.colors, p.factors)


def _chord_boxes(name: str, start: Pose, segments, width: float, height: float) -> list[BeltRow]:
    """A box per straight and per arc chord of at most CHORD_M along the centre line, named
    f"{name}#belt<k>" (unique, and `rsplit("#", 1)` still gives the block)."""
    rows: list[BeltRow] = []
    a = 0.0
    for seg in segments:
        n = 1 if seg.kind == "straight" else max(1, math.ceil(seg.length / conveyorkit.CHORD_M
                                                              - 1e-9))
        ends = [pose_at(start, segments, a + seg.length * k / n) for k in range(n + 1)]
        for p0, p1 in zip(ends, ends[1:]):
            (x0, _, z0), (x1, _, z1) = to_world(p0.x, p0.y), to_world(p1.x, p1.y)
            x, z, length, yaw = bar_geometry(x0, z0, x1, z1)
            rows.append(BeltRow(f"{name}#belt{len(rows)}", x, z, yaw, length, width, height))
        a += seg.length
    return rows


def _covered_ends(floor: dict, links) -> dict[str, list[float]]:
    """{piece: the path distances (0 or its length) of its ends a transfer's deck covers}: its
    "out" linked into a transfer, or a transfer's exit linked into its "in" (ruling 1). A link
    from a divert's exit names the piece too, so only a deck within DECK_M of the end counts."""
    out: dict[str, list[float]] = {}
    for source, target in links:
        for name, other, at_out in ((source, target, True), (target, source, False)):
            piece, deck = floor.get(name), floor.get(other)
            if not (piece and "segments" in piece and deck and "transfer" in deck):
                continue
            s = path_length(piece["segments"]) if at_out else 0.0
            end = pose_at(Pose(*piece["start"]), piece["segments"], s)
            dx, dy = (float(v) for v in deck["position"][:2])
            if math.hypot(end.x - dx, end.y - dy) <= conveyorkit.DECK_M:
                out.setdefault(name, []).append(s)
    return out


def _cut(segments: list, rest: float) -> list:
    """*segments* less *rest* metres off their front: an end segment shorter than what is left
    to cut goes, the next is cut by the rest; a cut arc keeps its radius and loses angle."""
    out = list(segments)
    while out and rest > 1e-9:
        seg = out[0]
        if seg.length <= rest + 1e-9:
            rest -= seg.length
            out.pop(0)
            continue
        length = seg.length - rest
        angle = math.degrees(length / seg.radius) if seg.kind == "arc" else 0.0
        out[0] = seg._replace(length=length, angle=angle)
        rest = 0.0
    return out


def _trimmed(start: Pose, segments: list, diverts: list, ends, look=None) -> tuple | None:
    """(start, segments, diverts, look): the piece a transfer's deck leaves uncovered (fix
    round 2): DECK_M / 2 off the path at each end in *ends* (0 the "in", its length the "out"),
    so the kit's greedy fill and its end section stop at the deck's edge. The start moves
    forward to the cut; a divert in a cut part goes, the others shift with the start; the
    look's openings (metres) shift with it and are clamped to what is left, an empty one goes.
    None when nothing is left."""
    length = path_length(segments)
    half = conveyorkit.DECK_M / 2
    head = half if any(abs(e) <= 1e-9 for e in ends) else 0.0
    tail = half if any(abs(e - length) <= 1e-9 and e > 0 for e in ends) else 0.0
    look = dict(look or {})
    if not (head or tail):
        return start, segments, diverts, look
    if length <= head + tail + 1e-9:
        return None
    kept = length - head - tail
    cut = list(reversed(_cut(list(reversed(_cut(segments, head))), tail)))
    moved = []
    for d in diverts:
        at = d.get("at") if isinstance(d, dict) else None
        if isinstance(at, (int, float)) and not isinstance(at, bool):
            if not head - 1e-9 <= at <= length - tail + 1e-9:
                continue
            d = {**d, "at": max(0.0, min(kept, at - head))}
        moved.append(d)
    openings = []
    for o in look.get("openings") or ():
        a, b = max(0.0, o["start"] - head), min(kept, o["end"] - head)
        if b - a > 1e-9:
            openings.append({**o, "start": a, "end": b})
    if "openings" in look:
        look["openings"] = openings
    return pose_at(start, segments, head), cut, moved, look


def _kit_item(name: str, entry: dict, ends) -> tuple | None:
    """(its _Item, its kit rows, its chord boxes, its TOC, whether the boxes are drawn) of a
    floor piece or transfer, or None when it has nothing to draw. An untyped piece, or a
    transfer whose mechanism the kit does not know, draws its boxes at today's generated size
    (D1429); a transfer with no typed feeder is a belt-line deck (D1430)."""
    deck = conveyorkit.DECK_M
    if "transfer" in entry:
        line = str(entry.get("line_type") or "")
        # D1430: no feeder, or an untyped one, stands the deck at the belt type's TOC on belt legs.
        line = line if line in conveyorkit.KIT_TYPES else "belt"
        x, y = (float(v) for v in entry["position"][:2])
        rotation = float(entry.get("rotation") or 0.0)
        try:
            placements = conveyorkit.assemble_transfer(
                str(entry.get("transfer") or ""), (x, y), rotation, line,
                float(entry.get("lift_height") or 0.0), entry.get("top"))
        except ValueError:
            placements = []             # an unknown mechanism: validation names it
        typed = bool(placements)
        # Its top is the look height of the piece feeding it (D1472), else its type's.
        top = entry.get("top")
        toc = (CONVEYOR_TYPES[line].height if top is None else float(top)) if typed \
            else BELT_HEIGHT_M
        wx, _, wz = to_world(x, y)
        yaw = yaw_of(rotation)
        boxes = [BeltRow(f"{name}#deck", wx, wz, yaw, deck, deck, toc)]
        item = _Item(name, "kit", deck, deck, yaw, h=toc, x=wx, z=wz)
        return item, [_kit_row(name, p) for p in placements], boxes, toc, not typed
    kind = str(entry.get("kind") or "")
    typed = kind in conveyorkit.KIT_TYPES
    start, segments = Pose(*entry["start"]), list(entry.get("segments") or [])
    look = entry.get("look") or {}
    if typed:
        # The look's width and height (D1472); an entry without one is its type's.
        width = float(look.get("width", CONVEYOR_TYPES[kind].width))
        toc = float(look.get("height", CONVEYOR_TYPES[kind].height))
    else:
        width, toc = BELT_WIDTH_M, BELT_HEIGHT_M
    boxes = _chord_boxes(name, start, segments, width, toc)
    if not boxes:
        return None
    rows = []
    if typed:
        trimmed = _trimmed(start, segments, list(entry.get("diverts") or []), ends, look)
        if trimmed is not None:
            rows = [_kit_row(name, p) for p in conveyorkit.assemble_piece(kind, *trimmed)]
            # The boxes cover what the rows cover (checkpoint 1): under a deck they would take
            # its picks and glow through it. Too short to trim, the piece keeps them whole.
            boxes = _chord_boxes(name, trimmed[0], trimmed[1], width, toc) or boxes
    # Its one footprint (tokens, labels, arrows, a drag): the boxes' bounding rectangle turned
    # with its entry heading. Its place stays its entry, where layout_position puts it.
    yaw = yaw_of(start.heading)
    sx, _, sz = to_world(start.x, start.y)
    local = [_rotate_y(cx - sx, cz - sz, -yaw) for b in boxes
             for cx, cz in _corners(b.x, b.z, b.length, b.width, b.yaw)]
    us, vs = [u for u, _ in local], [v for _, v in local]
    ox, oz = _rotate_y((min(us) + max(us)) / 2, (min(vs) + max(vs)) / 2, yaw)
    item = _Item(name, "kit", max(us) - min(us), max(vs) - min(vs), yaw, h=toc,
                 x=sx + ox, z=sz + oz, ox=ox, oz=oz)
    if entry.get("centred"):        # D1595: a length belt's place is its centre, not its entry
        item.ox = item.oz = 0.0
    return item, rows, boxes, toc, not typed


def _label_spot(start: tuple[float, float], fixed: list) -> tuple[tuple[float, float], bool]:
    """Where `floorplace.place` would put a label tile starting at *start* clear of *fixed*, and
    whether that is its start (checked first, as the bump's grid costs more)."""
    lw, ld = _LABEL_SIZE_M
    grown = floorplace.Footprint("", start[0], start[1], lw + 2 * PLACE_GAP_M, ld + 2 * PLACE_GAP_M)
    if not any(floorplace.overlaps(grown, f) for f in fixed):
        return start, True
    return floorplace.place(fixed, [floorplace.Footprint("", start[0], start[1], lw, ld)],
                            gap_m=PLACE_GAP_M)[""], False


def _place_labels(items: list[_Item], fixed: list, ahead: list = ()) -> None:
    """Give each belt, robot and asset in *items* a label tile, bumped clear of *fixed*, which
    grows by the labels' footprints. *ahead* (the unplaced blocks' starts, still to be bumped)
    counts only for a side other than +z, so a label taken off +z does not take a block's start
    and an unplaced block never takes a label off +z. A label already given a side in this call
    counts like an item (#2327).

    A label starts just outside its item on one of the item's own sides (that side's normal
    turned by the item's yaw), so a long turned belt keeps its label beside it, not out at its
    bounding box's corner. The +z side comes first: unturned, it faces the default camera (yaw 0
    stands at +z, `Camera.position`), so the item does not hide its own label. #2307: where an
    item of *fixed* stands there, the label starts on the first free side of -z, +x, -x, or with
    none free on the side whose bumped spot is clearly nearest its item (+z on a near tie), as
    one bumped from +z could end up past its neighbour and that neighbour's label. The far side
    may be hidden behind a tall item, which beats a label beside the wrong one."""
    lw, ld = _LABEL_SIZE_M
    # A side is free if no item and no label this call has already put on a side (its start,
    # #2327) is there, so a label does not take the spot a later neighbour's own side would use.
    # With no side free, the nearest is ranked by the items alone, as before #2327.
    items_only, with_ahead = list(fixed), [*fixed, *ahead]
    taken_only, taken_ahead = list(fixed), [*fixed, *ahead]
    owners, wanted = {}, []
    for item in items:
        if item.kind == "tile":
            continue
        x, z = item.centre()
        starts = []
        for ux, uz, depth in ((0.0, 1.0, item.d), (0.0, -1.0, item.d),
                              (1.0, 0.0, item.w), (-1.0, 0.0, item.w)):
            nx, nz = _rotate_y(ux, uz, item.yaw)
            half = lw / 2.0 * abs(nx) + ld / 2.0 * abs(nz)     # the unturned label's half size along it
            reach = depth / 2.0 + PLACE_GAP_M + half + _LABEL_MARGIN_M
            starts.append((x + nx * reach, z + nz * reach))
        # The label's half size along the item's own x and z axes, for the gap between them.
        (ax, az), (bx, bz) = _rotate_y(1.0, 0.0, item.yaw), _rotate_y(0.0, 1.0, item.yaw)
        eu, ev = lw / 2.0 * abs(ax) + ld / 2.0 * abs(az), lw / 2.0 * abs(bx) + ld / 2.0 * abs(bz)
        best, on_free_side = None, False
        for k, start in enumerate(starts):
            _, free = _label_spot(start, taken_ahead if k else taken_only)
            if free:                # a free side ends the search
                best, on_free_side = (0.0, start), True
                break
            (px, pz), free = _label_spot(start, with_ahead if k else items_only)
            u, v = _rotate_y(px - x, pz - z, -item.yaw)        # in the item's own frame
            away = math.hypot(max(abs(u) - item.w / 2.0 - eu, 0.0),
                              max(abs(v) - item.d / 2.0 - ev, 0.0))
            # A later side must be nearer by more than the bump's lattice step, so the step's
            # rounding alone does not take a label off +z.
            if best is None or away < best[0] - _LABEL_SIDE_STEP_M:
                best = (away, start)
        sx, sz = best[1]
        f = floorplace.Footprint(f"{item.name}#tile", sx, sz, lw, ld, 0.0)
        owners[f.name] = item
        wanted.append(f)
        if on_free_side:        # a label bumped from a crowded item holds no side of its own
            taken_only.append(f)
            taken_ahead.append(f)
    spots = floorplace.place(fixed, wanted, gap_m=PLACE_GAP_M)
    for f in wanted:
        x, z = spots[f.name]
        owners[f.name].label_at = (x, z)
        fixed.append(floorplace.Footprint(f.name, x, z, lw, ld, 0.0))


def _ground_image(background: dict | None, image_size: tuple[int, int] | None) -> Ground | None:
    """The floor plan as a ground plane, or None if there is no usable one.

    `core/document.py` stores the image's TOP-LEFT at scene `position` with
    `scale` scene units per pixel, and `LayoutTransform` puts the plan origin
    at that same `position` -- so the image's top-left corner is plan (0, 0)
    and it covers `pixels * scale / units_per_metre` metres."""
    if not background or not image_size:
        return None
    path = background.get("path")
    if not path or image_size[0] <= 0 or image_size[1] <= 0:
        return None
    units = float(background.get("units_per_metre") or DEFAULT_UNITS_PER_METRE)
    if units <= 0:
        units = DEFAULT_UNITS_PER_METRE
    scale = float(background.get("scale") or 1.0)
    w = image_size[0] * scale / units
    d = image_size[1] * scale / units
    opacity = background.get("opacity")
    return Ground(x=w / 2.0, z=d / 2.0, w=w, d=d, image=str(path),
                  opacity=1.0 if opacity is None else max(0.0, min(1.0, float(opacity))))


class _Extent:
    """Running ground-plane bounding box; empty gives the default 20 m floor."""

    __slots__ = ("xmin", "zmin", "xmax", "zmax", "any", "points", "airborne")

    def __init__(self):
        self.xmin = self.zmin = self.xmax = self.zmax = 0.0
        self.any = False
        self.points: dict[tuple[str, str], list[tuple[float, float]]] = {}
        self.airborne: list[tuple[float, float]] = []     # D1723: nodes with a height, left out

    def in_the_air(self, point) -> bool:
        """Whether *point* (x, z) is on a node in the air: a block there (an approach fix's
        station) is no more part of the site than the node."""
        return any(math.hypot(point[0] - x, point[1] - z) < 1.0 for x, z in self.airborne)

    def add(self, x: float, z: float, owner: tuple[str, str] | None = None) -> None:
        """Grow to (x, z); an *owner* (("block", name) or ("kind", layer kind)) is recorded,
        so `shown_bounds` can leave a hidden layer's points out (D1515)."""
        if owner is not None:
            self.points.setdefault(owner, []).append((x, z))
        if not self.any:
            self.xmin = self.xmax = x
            self.zmin = self.zmax = z
            self.any = True
            return
        self.xmin, self.xmax = min(self.xmin, x), max(self.xmax, x)
        self.zmin, self.zmax = min(self.zmin, z), max(self.zmax, z)

    def bounds(self, margin: float) -> tuple[float, float, float, float]:
        if not self.any:
            return EMPTY_BOUNDS
        return (self.xmin - margin, self.zmin - margin,
                self.xmax + margin, self.zmax + margin)


@dataclass(slots=True)
class Camera:
    """An orbit camera over the floor, in metres.

    CONVENTION (fixed here, matched by `render3d.apply_camera`).  `euler()` is
    `(pitch, yaw, 0)` applied as pitch about X first, then yaw about Y, i.e. the
    rotation Ry(yaw) * Rx(pitch).  A camera looks down its own -Z, so

        forward = Ry(yaw) * Rx(pitch) * (0, 0, -1)
                = (-cos(pitch) sin(yaw), sin(pitch), -cos(pitch) cos(yaw))

    and the eye sits at `target - distance * forward` (`position()`).  Pitch
    -90 therefore looks straight down, and at yaw 0 the camera right vector is
    (1, 0, 0) and its up vector is (0, 0, -1): +X runs right across the screen
    and +Z runs DOWN it, which is exactly the 2D layout view (+x east/right,
    +y south/down).  That is why the top-down preset is yaw 0, pitch -90."""

    target_x: float = 0.0
    target_z: float = 0.0
    distance: float = 60.0
    yaw: float = 0.0
    pitch: float = -45.0
    ortho: bool = False
    # Metres above the floor of the point looked at: the follow camera's, which rides behind what
    # flies too (D2147). Every other view looks at the floor.
    target_y: float = 0.0

    MIN_DISTANCE = 2.0
    MAX_DISTANCE = 2000.0

    def orbit(self, dx_deg: float, dy_deg: float) -> None:
        """Turn the camera. A pure yaw change keeps a top-down (orthographic)
        camera top-down; touching the pitch drops back to perspective."""
        self.yaw = (self.yaw + float(dx_deg)) % 360.0
        if self.yaw > 180.0:
            self.yaw -= 360.0
        if dy_deg:
            self.pitch = max(-89.0, min(-5.0, self.pitch + float(dy_deg)))
            self.ortho = False

    def pan(self, dx_m: float, dz_m: float) -> None:
        """Slide the target in the ground plane along the SCREEN axes: `dx_m`
        follows the camera's right vector (cos yaw, 0, -sin yaw), `dz_m` runs
        down the screen (sin yaw, 0, cos yaw)."""
        rad = math.radians(self.yaw)
        cos, sin = math.cos(rad), math.sin(rad)
        self.target_x += dx_m * cos + dz_m * sin
        self.target_z += -dx_m * sin + dz_m * cos

    def zoom(self, steps: float) -> None:
        """One wheel notch is 12 % nearer; clamped to 2..2000 m."""
        self.distance = max(self.MIN_DISTANCE,
                            min(self.MAX_DISTANCE, self.distance * 1.12 ** -float(steps)))

    def fit(self, bounds: tuple[float, float, float, float],
            fov_deg: float = DEFAULT_FOV_DEG, aspect: float = 1.6, top: float = 0.0) -> None:
        """Centre on *bounds* and back off until both extents fit the frustum, and, with *top*,
        until the edges' middles *top* metres up (agents flying there, D2148) are in view too.
        `fov_deg` is the VERTICAL field of view; the horizontal half-extent
        visible at a distance is `aspect` times the vertical one (it is the
        tangent that scales with the aspect, not the angle). Leaves yaw,
        pitch and the projection alone."""
        xmin, zmin, xmax, zmax = bounds
        self.target_x = (xmin + xmax) / 2.0
        self.target_z = (zmin + zmax) / 2.0
        self.target_y = 0.0
        half_tan = math.tan(math.radians(max(1.0, min(179.0, float(fov_deg)))) / 2.0)
        need = max((xmax - xmin) / 2.0 / (half_tan * max(0.05, float(aspect))),
                   (zmax - zmin) / 2.0 / half_tan)
        if top > 0.0 and not self.ortho:
            pitch, yaw = math.radians(self.pitch), math.radians(self.yaw)
            sin_p, cos_p = math.sin(pitch), math.cos(pitch)
            half_w, half_d = (xmax - xmin) / 2.0, (zmax - zmin) / 2.0
            for dx, dz in ((half_w, 0.0), (-half_w, 0.0), (0.0, half_d), (0.0, -half_d)):
                right = dx * math.cos(yaw) - dz * math.sin(yaw)
                back = dx * math.sin(yaw) + dz * math.cos(yaw)      # toward the eye on the floor
                ahead = top * sin_p - back * cos_p
                up = top * cos_p + back * sin_p
                need = max(need, abs(right) / (half_tan * max(0.05, float(aspect))) - ahead,
                           abs(up) / half_tan - ahead)
        self.distance = max(self.MIN_DISTANCE, min(self.MAX_DISTANCE, need))

    def top_down(self, bounds: tuple[float, float, float, float], aspect: float = 1.6) -> None:
        """The 2D layout view as a camera: orthographic, straight down, north up."""
        self.pitch = -90.0
        self.yaw = 0.0
        self.ortho = True
        self.fit(bounds, aspect=aspect)

    def position(self) -> tuple[float, float, float]:
        """The eye point, `target - distance * forward` (see the class docstring)."""
        pitch, yaw = math.radians(self.pitch), math.radians(self.yaw)
        cos_p = math.cos(pitch)
        return (self.target_x + self.distance * cos_p * math.sin(yaw),
                self.target_y + self.distance * -math.sin(pitch),
                self.target_z + self.distance * cos_p * math.cos(yaw))

    def euler(self) -> tuple[float, float, float]:
        """(pitch about X, yaw about Y, 0) for the camera node."""
        return (self.pitch, self.yaw, 0.0)

    def view_height_m(self, width_px: float, height_px: float,
                      fov_deg: float = DEFAULT_FOV_DEG) -> float:
        """Metres visible top to bottom at the target: the orthographic view's
        height, and the perspective view's at `distance`.

        The renderer keeps a reference aspect of 1 and widens whichever side
        the viewport is longer on (pygfx's `maintain_aspect`), so `fov_deg` is
        the VERTICAL angle on a wide viewport and the horizontal one on a tall
        viewport -- hence the `max(1, h / w)`."""
        tan_v = math.tan(math.radians(fov_deg) / 2.0) * max(1.0, height_px / max(1.0, width_px))
        return 2.0 * self.distance * tan_v

    def basis(self) -> tuple[tuple, tuple, tuple]:
        """(forward, right, up) unit vectors of the view, see the class docstring."""
        pitch, yaw = math.radians(self.pitch), math.radians(self.yaw)
        fwd = (-math.cos(pitch) * math.sin(yaw), math.sin(pitch), -math.cos(pitch) * math.cos(yaw))
        right = (math.cos(yaw), 0.0, -math.sin(yaw))
        return fwd, right, _cross(right, fwd)


def _cross(a, b) -> tuple[float, float, float]:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


# -- picking (PHASE5 O9, D97) -------------------------------------------------
#
# A pick is a ray from the widget pixel through the scene against each drawn
# thing's box -- asset footprints, node pucks, segment bars -- in plain Python.
# That is the same answer the GPU pick gives for boxes, it needs no rendered
# frame (so every edit path is testable offscreen), and a rack zone with an
# aisle down its middle picks as the asset rather than the floor under it.

def screen_ray(camera: Camera, px: float, py: float, width_px: float, height_px: float,
               fov_deg: float = DEFAULT_FOV_DEG) -> tuple[tuple, tuple]:
    """`(origin, direction)` of the ray under widget pixel (px, py), y down."""
    fwd, right, up = camera.basis()
    half_v = camera.view_height_m(width_px, height_px, fov_deg) / 2.0 / camera.distance
    half_h = half_v * width_px / max(1.0, height_px)
    nx = (2.0 * px / max(1.0, width_px) - 1.0) * half_h
    ny = (1.0 - 2.0 * py / max(1.0, height_px)) * half_v
    eye = camera.position()
    if camera.ortho:        # parallel rays, the origin slides across the view plane
        d = camera.distance
        return (tuple(eye[i] + d * (nx * right[i] + ny * up[i]) for i in range(3)), fwd)
    ray = [fwd[i] + nx * right[i] + ny * up[i] for i in range(3)]
    norm = math.sqrt(sum(c * c for c in ray))
    return eye, tuple(c / norm for c in ray)


def project(camera: Camera, point: tuple, width_px: float, height_px: float,
            fov_deg: float = DEFAULT_FOV_DEG) -> tuple[float, float] | None:
    """World point -> widget pixel (the inverse of `screen_ray`), or None behind the eye."""
    fwd, right, up = camera.basis()
    eye = camera.position()
    v = [point[i] - eye[i] for i in range(3)]
    depth = sum(v[i] * fwd[i] for i in range(3))
    if not camera.ortho and depth <= 1e-9:
        return None
    half_v = camera.view_height_m(width_px, height_px, fov_deg) / 2.0 / camera.distance
    half_h = half_v * width_px / max(1.0, height_px)
    scale = camera.distance if camera.ortho else depth
    nx = sum(v[i] * right[i] for i in range(3)) / scale / half_h
    ny = sum(v[i] * up[i] for i in range(3)) / scale / half_v
    return (nx + 1.0) * width_px / 2.0, (1.0 - ny) * height_px / 2.0


# Past this camera distance the NAME labels are hidden: the 3D analogue of the 2D
# view's `style.DETAIL_MIN_ZOOM`, a fixed heuristic like that one. Screen-space text
# keeps its pixel size at any zoom, so the cut-off is about overlap, not legibility.
LABEL_MAX_DISTANCE = 150.0
LABEL_FONT_PX = 14          # a name label's size on screen, which its declutter box assumes
# The declutter box of a name label (`label_box`): half a character's width in ems, the padding
# each side in pixels and the line height in ems. The hosted page reads these (plan P2a, DL).
LABEL_CHAR_EM, LABEL_PAD_PX, LABEL_LINE_EM = 0.3, 2.0, 1.25


def label_box(text: str, x: float, y: float, px: float = LABEL_FONT_PX) -> tuple[float, float, float, float]:
    """The screen box `(x0, y0, x1, y1)` of a name label of *px* pixels anchored at its bottom
    centre (*x*, *y*): estimated from its text (0.6 em a character, 1.25 em tall), not from
    the glyph layout; an estimate is enough to keep names apart. The hosted page builds the
    same box from the scene's `label` numbers."""
    half = len(text) * px * LABEL_CHAR_EM + LABEL_PAD_PX
    return (x - half, y - px * LABEL_LINE_EM, x + half, y)


def declutter_labels(boxes) -> set:
    """Which screen labels to hide so none covers another (walk 2026-11-21, F3).

    *boxes* are `(key, x0, y0, x1, y1, depth, keep)`: a label's screen box in pixels, its
    distance from the eye, and whether it always shows (the selected block's name). Labels
    are taken nearest first, kept ones before all; one whose box overlaps a label already
    shown is hidden, so a hidden label never hides another. Returns the hidden keys.
    A grid of 64 px cells keeps it near linear: it runs on every camera move."""
    cell = 64.0
    grid: dict[tuple[int, int], list[tuple]] = {}
    hidden = set()
    for key, x0, y0, x1, y1, _depth, keep in sorted(boxes, key=lambda b: (not b[6], b[5])):
        cells = [(i, j) for i in range(math.floor(x0 / cell), math.floor(x1 / cell) + 1)
                 for j in range(math.floor(y0 / cell), math.floor(y1 / cell) + 1)]
        if not keep and any(x0 < b[2] and b[0] < x1 and y0 < b[3] and b[1] < y1
                            for c in cells for b in grid.get(c, ())):
            hidden.add(key)
            continue
        for c in cells:
            grid.setdefault(c, []).append((x0, y0, x1, y1))
    return hidden


def _hit_solids(origin, direction, row: "RobotRow") -> float | None:
    """Ray parameter of the first hit on *row*'s solids (oriented boxes in its own frame,
    placed at (x, z) turned by yaw), or None."""
    ox, oz = _rotate_y(origin[0] - row.x, origin[2] - row.z, -row.yaw)
    dx, dz = _rotate_y(direction[0], direction[2], -row.yaw)
    o, v = (ox, origin[1], oz), (dx, direction[1], dz)
    best = None
    for centre, inv in row.solids:
        rel = [o[i] - centre[i] for i in range(3)]
        uo = [sum(inv[r][i] * rel[i] for i in range(3)) for r in range(3)]
        uv = [sum(inv[r][i] * v[i] for i in range(3)) for r in range(3)]
        t0, t1 = 0.0, math.inf
        for i in range(3):
            if abs(uv[i]) < 1e-12:
                if not -1.0 <= uo[i] <= 1.0:
                    t0, t1 = 1.0, 0.0
                    break
                continue
            a, b = (-1.0 - uo[i]) / uv[i], (1.0 - uo[i]) / uv[i]
            t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
        if t0 <= t1 and (best is None or t0 < best):
            best = t0
    return best


def _hit_box(origin, direction, x, z, yaw, w, h, d, y0=0.0) -> float | None:
    """Ray parameter of the first hit on a box standing at plan (x, z), turned
    by *yaw*, `w` x `h` x `d` metres from height *y0*; None for a miss (slab test
    in the box's own frame)."""
    ox, oz = _rotate_y(origin[0] - x, origin[2] - z, -yaw)
    dx, dz = _rotate_y(direction[0], direction[2], -yaw)
    o, v = (ox, origin[1], oz), (dx, direction[1], dz)
    lo, hi = (-w / 2.0, y0, -d / 2.0), (w / 2.0, y0 + h, d / 2.0)
    t0, t1 = 0.0, math.inf
    for i in range(3):
        if abs(v[i]) < 1e-12:
            if not lo[i] <= o[i] <= hi[i]:
                return None
            continue
        a, b = (lo[i] - o[i]) / v[i], (hi[i] - o[i]) / v[i]
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
    return t0 if t0 <= t1 else None


def shown_bounds(scene: Scene3D, hidden_kinds: Collection[str] = (),
                 hidden_blocks: Collection[str] = ()) -> tuple[float, float, float, float]:
    """What fit-to-view frames with layers hidden (D1515): `content_bounds` grown only to the
    points of the shown blocks (a block counts while its equipment or its tile shows) and the
    shown network, walls and floor plan. Nothing hidden: `content_bounds` itself."""
    if not hidden_kinds and not hidden_blocks:
        return scene.content_bounds
    blocks_drawn = not {"equipment", "tiles"} <= set(hidden_kinds)
    extent = _Extent()
    for (what, name), points in scene.extent_points.items():
        if (name in hidden_kinds) if what == "kind" else (not blocks_drawn or name in hidden_blocks):
            continue
        for x, z in points:
            extent.add(x, z)
    return extent.bounds(scene.content_margin)


def ray_pick(scene: Scene3D, origin: tuple, direction: tuple, *, ground_only: bool = False,
             segment_width_m: float = 0.6, movers=(), agents=(), hidden_kinds: Collection[str] = (),
             hidden_blocks: Collection[str] = ()) -> tuple[str, str, tuple[float, float, float]] | None:
    """`(kind, name, world point)` of the nearest thing the ray hits: a "block",
    a "node", a "segment" (named "a|b"), a "graphic" (an item's id) or else the "ground" (name ""); None if
    the ray never reaches the floor. *ground_only* looks THROUGH everything,
    which is how a drag reads the floor under the thing being dragged.
    *segment_width_m* is the aisle's pick width: a segment is drawn as a line a
    few pixels wide, so the caller passes a few pixels' worth of metres. *movers* are boxes
    `(block, x, z, yaw, w, h, d)` drawn per frame (a fleet's vehicles), picked as their block, and
    *agents* boxes `("population#index", x, z, yaw, w, h, d, y0)`, picked as an "agent" at their height.
    A hidden layer's objects are not picked (D1515): *hidden_kinds* (`equipment`: meshes, belts,
    kit and robots; `tiles`; `network`: nodes and aisles; `items`: vehicles and agents) and the blocks of
    *hidden_blocks*."""
    best = None
    if not ground_only:
        hidden_kinds, hidden_blocks = set(hidden_kinds), set(hidden_blocks)
        equipment, network = "equipment" not in hidden_kinds, "network" not in hidden_kinds
        node_w, node_h = NODE_SIZE_M
        boxes = [("block", r.name, r.x, r.z, r.yaw, r.w, r.h, r.d)
                 for r in (scene.assets if equipment else ())]
        boxes += [("node", n.name, n.x, n.z, 0.0, node_w, node_h, node_w)
                  for n in (scene.nodes if network else ())]
        boxes = [(*b, 0.0) for b in boxes]
        if equipment:
            boxes += [("block", b.name.rsplit("#", 1)[0], b.x, b.z, b.yaw, b.length, b.height,
                       b.width, 0.0) for b in scene.belts]
            drawn_belts = {b.name for b in scene.belts}
            boxes += [("block", name, b.x, b.z, b.yaw, b.length, b.height, b.width, 0.0)
                      for name, rows in scene.kit_boxes.items() for b in rows
                      if b.name not in drawn_belts]
        if "items" not in hidden_kinds:
            boxes += [("block", *m, 0.0) for m in movers]
            boxes += [("agent", *a) for a in agents]
        if network:
            boxes += [("segment", f"{g.a}|{g.b}", g.x, g.z, g.yaw, g.length, 0.06, segment_width_m,
                       0.0) for g in scene.segments]
        tiles = [("block", t.name.rsplit("#", 1)[0], t.x, t.z, t.yaw, t.w, t.h, t.d, t.y0)
                 for t in (scene.tiles if "tiles" not in hidden_kinds else ())]
        if hidden_blocks:
            boxes = [b for b in boxes if b[0] != "block" or b[1] not in hidden_blocks]
            tiles = [t for t in tiles if t[1] not in hidden_blocks]
        tile_seen = False
        for i, box in enumerate(boxes + tiles):
            t = _hit_box(origin, direction, *box[2:])
            tile_seen = tile_seen or (t is not None and i >= len(boxes))
            if t is not None and (best is None or t < best[2]):
                best = (box[0], box[1], t)
        # Nearest real hit (walk 2026-11-21, F7 ruling): a robot with generated solids is hit
        # on those solids, so its body picks it and a tile seen through its open gantry picks
        # the tile. A robot without them (a linked mesh) has only its invisible w x h x d pick
        # box, which a tile the ray meets always beats.
        for r in (scene.robots if equipment else ()):
            if r.name in hidden_blocks:
                continue
            if r.solids:
                t = _hit_solids(origin, direction, r)
            elif tile_seen:
                continue
            else:
                t = _hit_box(origin, direction, *r.centre(), r.yaw, r.w, r.h, r.d, 0.0)
            if t is not None and (best is None or t < best[2]):
                best = ("block", r.name, t)
        # Graphics last, so a block at the same distance wins; a hidden `graphics` layer is not picked.
        if scene.graphics and "graphics" not in hidden_kinds:
            for box in graphic_pick_boxes(scene.graphics):
                t = _hit_box(origin, direction, *box[2:])
                if t is not None and (best is None or t < best[2]):
                    best = (box[0], box[1], t)
    if best is None:
        if direction[1] >= -1e-12:
            return None
        best = ("ground", "", -origin[1] / direction[1])
    kind, name, t = best
    return kind, name, tuple(origin[i] + t * direction[i] for i in range(3))


def nearest_box(origin: tuple, direction: tuple, boxes) -> tuple[int, float] | None:
    """`(index, ray parameter)` of the first of *boxes*, `(x, z, yaw, w, h, d, y0)` each, that
    the ray hits, or None."""
    hits = [(t, i) for i, box in enumerate(boxes)
            if (t := _hit_box(origin, direction, *box)) is not None]
    return min(hits)[::-1] if hits else None


# -- playback (M3D-2, D88) ---------------------------------------------------

@dataclass(frozen=True, slots=True)
class TokenRow:
    """One entity drawn on the floor. `kind` says where it came from, so the
    view can style a moving part differently from a waiting one later."""

    id: int
    e_type: str
    x: float
    z: float
    kind: str           # "transit" | "queue" | "service" | "belt"
    yaw: float | None = None    # a seated waiter's facing (D1057); None: no facing of its own
    seat: float = 0.0           # on a seat (D1057): the token's scale to the seat pitch, else 0
    y: float = 0.0              # what it stands on: a belt or floor piece top (`BELT_HEIGHT_M`, `ride_heights`), else the floor
    size: tuple[float, float, float] | None = None   # (length, width, height) m of a sized item (D1446); None: the disc
    pale: bool = False          # a pad item behind the next one out (D1497): drawn paler, a display not a stock
    # The block it waits at, is served at or rides (a belt token: the belt), so plan K2's user
    # layers filter by block (checkpoint I5); a token in transit: its current block, else None.
    block: str | None = None
    # D1714: a person's pose by state (`item3d.POSES` or a gait phase, `people3d`); "" is the
    # D1464 look, standing or on a seat. D1802: a carrier's fill state ("partial", "full").
    pose: str = ""
    # D1804: the form drawn instead of its type's (a PICKCELL's tool, `handling.tool_form`).
    form: str = ""


@dataclass(frozen=True, slots=True)
class BoxRow:
    """One item standing on a pallet: its centre (`y` is the height), yaw about +Y and
    `w` x `h` x `d` metres, as an asset box is drawn."""

    id: int
    x: float
    y: float
    z: float
    yaw: float
    w: float
    h: float
    d: float
    color: str = ""     # "" is the renderer's default
    pale: bool = False  # the load of a pale pad carrier (D1499): drawn paler
    block: str | None = None    # its carrier's `TokenRow.block` (checkpoint I5, for plan K2's layers)
    form: str = ""      # a solid member's form (D1850); "" is the carton every other box is


def stack_rows(x: float, z: float, yaw_deg: float, load: dict, item: dict,
               base: float = 0.0, colors: dict[str, str] | None = None,
               forms=None) -> list[BoxRow]:
    """One box per posed member of a pallet at plan point (*x*, *z*) turned *yaw_deg*.

    *load* is `Grouping.carrier_load`; a row's `pose` [x, y, z, rotation] is the slot's
    place on the pallet (plan frame, rotation clockwise from above, the centre height z) and
    *item* the pattern's `length`, `width` and `height`. Both are in the model's length unit
    and *item* may carry `to_m` (metres per unit, default 1); *x* and *z* are metres.
    Members without a pose (no pattern) give no row. *base* lifts the whole stack (a pallet
    riding on a belt). *colors* maps an upper-case entity type to its colour, *forms*
    (`ItemForms`, optional) gives a member its type's solid (D1850)."""
    to_m = float(item.get("to_m") or 1.0)
    form_of = getattr(forms, "form", None)
    w, h, d = (float(item[k]) * to_m for k in ("length", "height", "width"))
    out = []
    for row in load.get("slots", ()):
        pose = row.get("pose")
        if not pose:
            continue
        dx, dz = _rotate_y(pose[0] * to_m, pose[1] * to_m, yaw_deg)
        out.append(BoxRow(id=row["entity"], x=x + dx, y=base + pose[2] * to_m, z=z + dz,
                          yaw=yaw_of(pose[3]) + yaw_deg,
                          w=w, h=h, d=d,
                          color=(colors or {}).get(str(row.get("type", "")).upper(), ""),
                          form=_solid_form((form_of(str(row.get("type", ""))),) if form_of else ())))
    return out


def grid_stack_rows(x: float, z: float, yaw_deg: float, carrier: tuple[float, float, float],
                    members: list[tuple[int, tuple[float, float, float] | None, str]],
                    base: float = 0.0) -> list[BoxRow]:
    """Boxes on a carrier with no pattern (D1448): a grid cut from the first sized member.

    *carrier* is (length, width, height) m and *members* `(entity id, size m or None, colour)`,
    optionally with the member's form after them (a solid draws as itself, D1850), in load order; an unsized member is skipped and takes no cell. The grid has
    `nx = max(1, floor(L / l))` (with a rounding tolerance, so an exact fit keeps its last cell) cells along the length and `ny = max(1, W // w)` across, is centred
    on (*x*, *z*) and turned *yaw_deg*; members fill a layer along the length first, then the
    next layer up, the first layer standing on the carrier's top (`base + carrier[2]`). A
    member keeps its own size and sits at the middle of its cell, on the layer floor."""
    sized = [m for m in members if m[1] is not None]
    if not sized:
        return []
    length, width, height = carrier
    cl, cw, ch = sized[0][1]
    # cl, cw > 0 is guaranteed by itemforms.full_sizes (D1445). The tolerance keeps an exact fit: 1.2 // 0.4 is 2.0 in floats.
    nx, ny = max(1, int(length / cl + 1e-9)), max(1, int(width / cw + 1e-9))
    per_layer = nx * ny
    out = []
    for k, (eid, size, color, *form) in enumerate(sized):
        layer, cell = divmod(k, per_layer)
        row, col = divmod(cell, nx)
        dx, dz = _rotate_y((col - (nx - 1) / 2.0) * cl, (row - (ny - 1) / 2.0) * cw, yaw_deg)
        length_m, width_m, height_m = size
        # Summed off the base, so a stack built at the origin and placed (`placed_boxes`) is this.
        out.append(BoxRow(id=eid, x=x + dx, y=base + (height + layer * ch + height_m / 2.0), z=z + dz,
                          yaw=yaw_deg, w=length_m, h=height_m, d=width_m, color=color,
                          form=_solid_form(form)))
    return out


def _solid_form(form) -> str:
    """A member's form as a box keeps it: a solid's, else "" (a carton)."""
    form = form[0] if form else ""
    return form if isinstance(form, str) and form.startswith(handling.SOLID_PREFIX) else ""


def placed_boxes(boxes: Sequence["BoxRow"], x: float, z: float, yaw_deg: float, base: float = 0.0,
                 *, pale: bool = False, block: str | None = None) -> list["BoxRow"]:
    """*boxes* built at the origin (yaw 0, base 0) moved to plan point (*x*, *z*), turned
    *yaw_deg* and lifted *base*: the same floats `stack_rows` and `grid_stack_rows` give at that
    place, so a frame builds each carrier's load once and places it (checkpoint I2)."""
    out = []
    for b in boxes:
        dx, dz = _rotate_y(b.x, b.z, yaw_deg)
        out.append(BoxRow(id=b.id, x=x + dx, y=b.y + base, z=z + dz, yaw=b.yaw + yaw_deg,
                          w=b.w, h=b.h, d=b.d, color=b.color, pale=pale, block=block, form=b.form))
    return out


@dataclass(frozen=True, slots=True)
class MoverRow:
    """One fleet vehicle, oriented along its own path."""

    fleet: str
    unit: int
    x: float
    z: float
    yaw: float
    state: str
    length_m: float
    # A fleet drawn with its own mesh (D178): the GLB, its scale to `length_m`, the
    # jointed parts' matrices `((part, 4x4), ...)`, the parts not shown, and whether
    # the unit is on a charger point. "" keeps the box.
    mesh: str = ""
    mesh_scale: float = 1.0
    parts: tuple = ()
    hidden: frozenset = frozenset()
    charging: bool = False
    # D1714: a staff unit drawn as a person in its role's colours: `(top, legs, pose)`, the colours
    # "#rrggbb", the pose as a token's (`item3d.POSES` or a gait phase). () keeps the box.
    look: tuple = ()


@dataclass(frozen=True, slots=True)
class AgentRow:
    """One agent token (PHASE5 AB-3): a small marker at its current position,
    coloured by its statechart state (`Renderer3D.set_agents`).

    D2147: with its type's `look_3d`, *asset* is the "library/asset" mesh drawn (the state's
    own, else the type's; "" draws the marker), *y* its altitude in metres, *yaw* its heading
    about +Y (the vehicles' convention, a +X-facing mesh) and *scale* the look's uniform scale.
    D2148: *tint* multiplies the mesh by the state's colour (else it keeps its own), and *effect* ("fire") is what is drawn
    over it."""

    population: str
    index: int
    x: float
    z: float
    state: str
    y: float = 0.0
    yaw: float = 0.0
    asset: str = ""
    scale: float = 1.0
    tint: bool = False
    effect: str = ""
    life: int = 0       # #2394: agents that died in this slot before it (`frames3d.AgentLives`)


# D2148: the library mesh each `look_3d` effect draws over the agent's own.
EFFECT_MESHES = {"fire": "agents/flame"}
# The agent actions that change a place; a type with none of them never moves.
_AGENT_MOVES = frozenset({"move_to", "step", "move_random", "forward", "python"})
AGENT_SIZE_SPREAD = 0.12


def agent_layout(document) -> dict:
    """*document*'s `agent_types` and `populations` as a run names them (#2389): a submodel's
    population is "base/Drones" in the trace, so every map keyed by population is built from
    this. A model that cannot be expanded yet gives its own level's."""
    own = {"agent_types": getattr(document, "agent_types", None) or [],
           "populations": getattr(document, "populations", None) or []}
    if own["populations"] and getattr(document, "submodels", None):
        from nagasim.core.submodels import SubmodelError, flatten

        try:
            flat = flatten(document.to_layout())
        except SubmodelError:
            return own
        return {key: flat.get(key) or [] for key in own}
    return own


def agent_looks(layout: Mapping) -> dict[str, dict]:
    """`{population: its agent type's look_3d}` (D2147: the look is the type's, and each
    population repeats it) for the populations whose type has a look object. A composite
    state's override reaches its sub-states (the trace names the leaf), the nearest wins.
    `"_still"` says the type has no action that moves an agent (`agent_variation`, D2148)."""
    looks = {str(kind.get("name")): _inherited_look(kind)
             for kind in layout.get("agent_types") or []
             if isinstance(kind, dict) and isinstance(kind.get("look_3d"), dict)}
    return {str(pop.get("name")): looks[str(pop.get("type"))]
            for pop in layout.get("populations") or []
            if isinstance(pop, dict) and str(pop.get("type")) in looks}


def _inherited_look(kind: Mapping) -> dict:
    look = dict(kind["look_3d"])
    own = look.get("states") if isinstance(look.get("states"), dict) else {}
    parents = {str(st.get("name")): st.get("parent") for st in kind.get("states") or []
               if isinstance(st, dict) and st.get("name")}
    states = {}
    for name in parents:
        merged, at, seen = {}, name, set()
        while at and at not in seen:        # nearest first: a field already set is kept
            seen.add(at)
            if isinstance(own.get(at), dict):
                merged = {**own[at], **merged}
            at = parents.get(at)
        if merged:
            states[name] = merged
    look["states"] = {**own, **states}
    look["_still"] = not agent_moves(kind)
    return look


def agent_moves(kind: Mapping) -> bool:
    """Whether an agent type has an action that moves its agents; a tree has none."""
    return _moves([kind.get(k) for k in ("states", "transitions", "on_tick")])


def _moves(part) -> bool:
    if isinstance(part, dict):
        return not _AGENT_MOVES.isdisjoint(part) or any(_moves(v) for v in part.values())
    return isinstance(part, (list, tuple)) and any(_moves(v) for v in part)


@functools.lru_cache(maxsize=1 << 16)      # asked for every agent of every frame
def agent_variation(index: int) -> tuple[float, float]:
    """(turn in degrees, size factor within `AGENT_SIZE_SPREAD` of 1) of the still agent *index*
    (D2148), so a planted grid does not look stamped. A hash of the index, never a random stream:
    the same on every frame and run, and a run's own draws are untouched."""
    h = (int(index) + 1) * 0x9E3779B97F4A7C15 & 0xFFFFFFFFFFFFFFFF
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 27
    return ((h & 0xFFFF) * 360.0 / 0x10000,
            1.0 + AGENT_SIZE_SPREAD * (((h >> 16) & 0xFFFF) / 32767.5 - 1.0))


def agent_areas(layout: Mapping) -> tuple[tuple[float, float, float, float], ...]:
    """The floor (x0, z0, x1, z1) of every populated agent type's own space (D2148): a continuous
    space's bounds, a grid's cells. A network space adds none: its nodes are in the scene."""
    used = {str(p.get("type")) for p in layout.get("populations") or [] if isinstance(p, dict)}
    out = []
    for kind in layout.get("agent_types") or []:
        space = kind.get("space") if isinstance(kind, dict) else None
        if not isinstance(space, dict) or str(kind.get("name")) not in used:
            continue
        box = space.get("bounds")
        if space.get("kind") == "grid":
            size, cell = space.get("size"), _number(space.get("cell"), 1.0)
            box = ([0.0, 0.0, *(_number(n, 0.0) * cell for n in size)]
                   if isinstance(size, (list, tuple)) else None)
        elif space.get("kind") != "continuous":
            continue
        if isinstance(box, (list, tuple)) and len(box) == 4:
            x0, z0, x1, z1 = (_number(v, math.nan) for v in box)
            if x1 > x0 and z1 > z0:         # False for a malformed (nan) edge too
                out.append((x0, z0, x1, z1))
    return tuple(dict.fromkeys(out))


def agent_top(looks: Mapping[str, Mapping]) -> float:
    """The highest altitude any of *looks* (`agent_looks`) puts an agent at, metres (D2148)."""
    return max((agent_pose(look, state).altitude for look in looks.values()
                for state in ("", *(look.get("states") or {}))), default=0.0)


def agent_look_refs(looks: Mapping[str, Mapping]) -> set[str]:
    """Every "library/asset" mesh *looks* (`agent_looks`) name, the type's and the states', and
    the mesh of each effect they use (`EFFECT_MESHES`)."""
    refs = set()
    for look in looks.values():
        for part in (look, *((look.get("states") or {}).values()
                             if isinstance(look.get("states"), dict) else ())):
            if isinstance(part, dict) and isinstance(part.get("asset"), str) and part["asset"]:
                refs.add(part["asset"])
            effect = part.get("effect") if isinstance(part, dict) else None
            if isinstance(effect, str) and effect in EFFECT_MESHES:
                refs.add(EFFECT_MESHES[effect])
    return refs


def _number(value, default: float) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) \
        and math.isfinite(value) else default


class AgentPose(NamedTuple):
    asset: str = ""
    altitude: float = 0.0
    scale: float = 1.0
    tint: bool = False
    effect: str = ""


def agent_pose(look: Mapping | None, state: str) -> AgentPose:
    """How an agent in statechart *state* is drawn under *look* (`look_3d`): the state's own
    asset, altitude and tint over the type's, and the state's effect; the defaults without one."""
    if not look:
        return AgentPose()
    states = look.get("states") if isinstance(look.get("states"), dict) else {}
    own = states.get(state) if isinstance(states.get(state), dict) else {}
    asset = own.get("asset") or look.get("asset") or ""
    altitude = _number(own.get("altitude"), _number(look.get("altitude"), 0.0))
    scale = _number(look.get("scale"), 1.0)
    tint = own.get("tint", look.get("tint", False))
    effect = own.get("effect")
    return AgentPose(str(asset), max(altitude, 0.0), scale if scale > 0 else 1.0,
                     tint is True, effect if effect in tuple(EFFECT_MESHES) else "")


@dataclass(slots=True)
class FrameState:
    """What one `Timeline.state_at(t)` draws in 3D."""

    tokens: list[TokenRow] = field(default_factory=list)
    movers: list[MoverRow] = field(default_factory=list)
    agents: list[AgentRow] = field(default_factory=list)
    states: dict[str, str] = field(default_factory=dict)     # block -> lamp state
    fills: dict[str, float] = field(default_factory=dict)    # block -> fraction
    dropped_tokens: int = 0
    pads: list["PadRow"] = field(default_factory=list)       # one per block with waiting items (D1495)


@dataclass(frozen=True, slots=True)
class PadRow:
    """One block's compact queue pad (D1495-D1498), for `render3d` to outline and label.

    The drawn rectangle is *length* across the block's edge by *depth* outward, centred on
    (*x*, *z*) and turned *yaw* (the anchor, 0 by 0, when no slot fits). *height* is the top of
    the slots laid out, *count* the block's queue length in the state (seated, held and
    belt-standing members included; spec builder check 4), *drawn* the pad slots laid out
    (under a tight `max_tokens` fewer of them reach the frame's tokens), *capacity* the block's
    finite capacity or None, *pack* `"layers"`, `"rows"` or `"lane"`, and *slot* the
    `(across, out, layer height)` every slot of this frame takes (0s with nothing scanned): an
    item whose queue prefix holds keeps its point while *slot* holds (D1497)."""

    block: str
    x: float
    z: float
    yaw: float
    length: float
    depth: float
    height: float
    count: int
    drawn: int
    capacity: int | None
    pack: str
    slot: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # D1507: the count label's centre `(x, h, z)` and letter size in metres; it reads along the
    # edge, its top toward *yaw* (outward). h 0 is a floor sign, above 0 a raised annotation.
    label_at: tuple[float, float, float] | None = None
    label_size: float = 0.0



# -- what a drawn row is drawn with (plan P2a, Task 3) ---------------------------------------------
# One key per row kind, which `render3d` groups its pools by and the page's run file names its
# templates by, so a key means the same mesh in Studio and on the page.
DISC_Y_M = 0.3              # a disc token's height over what it stands on
SEAT_TOKEN_Y = 0.6          # a token on a seat (D1057) clears a 0.5 m cushion; the floor row stays at 0.3
STACK_COLOR = CARTON_COLOR   # a stacked box whose member has no entity colour: plain carton


def token_draw(token: TokenRow, forms) -> tuple[tuple, float, float]:
    """`(template key, drawn y, scale)` of *token*: `("disc", TYPE, pale)` 0.3 m up, or on a seat
    at `SEAT_TOKEN_Y` shrunk to the seat pitch (the scale applies across, not up); a sized row
    `("item", TYPE, size, form, seated, pale)` with its bottom on its `y`. *forms* is
    `ItemForms.forms` ({TYPE: form}); a type it does not list is a carton."""
    e_type = str(token.e_type)
    if token.size is None:
        return (("disc", e_type, bool(token.pale)),
                token.y + (SEAT_TOKEN_Y if token.seat else DISC_Y_M), token.seat or 1.0)
    forms = forms or {}
    form = token.form or forms.get(e_type.upper(), forms.get(e_type, "carton"))
    size = tuple(round(float(v), 4) for v in token.size)
    # D1714: a posed person names its pose where a seated one says True; D1802: a carrier its
    # fill state.
    pose = token.pose if token.pose and form == "person" else bool(token.seat) and form == "person"
    if token.pose and form.startswith(handling.CARRIER_PREFIX):
        pose = token.pose
    return ("item", e_type, size, form, pose, bool(token.pale)), token.y, 1.0


def box_draw(box: BoxRow) -> tuple[tuple, float]:
    """`(template key, drawn y)` of a load *box*: `("box", colour, w, h, d, pale)` (the plain
    carton colour when it has none), and the solid's form after them for a solid member (D1850,
    so every carton's key is as it was), standing up from its centre minus half its height."""
    key = ("box", box.color or STACK_COLOR, round(box.w, 4), round(box.h, 4), round(box.d, 4),
           box.pale)
    return (key + (box.form,) if box.form else key), box.y - 0.5 * box.h


def mover_draw(mover: MoverRow) -> tuple:
    """The template key of a vehicle: `("mesh", file, scale)` for a fleet with its own mesh,
    `("person", top, legs, pose)` for a staff unit drawn as a person (D1714), else
    `("vehicle", state, length_m)`, the state-coloured body box. A mesh that does not load is the
    caller's to fall back on (`render3d` draws the box)."""
    if mover.mesh:
        return ("mesh", mover.mesh, float(mover.mesh_scale))
    if mover.look:          # D1714: a staff unit drawn as a person (`people3d.look_mesh`)
        return ("person", *mover.look)
    return ("vehicle", str(mover.state), float(mover.length_m))


# A vehicle mesh's `lamp` part by state (D178): a charging unit shows "blocked".
MOVER_LAMPS = {"loaded": "busy", "handling": "busy", "held": "busy", "empty": "idle", "idle": "off"}


def mover_lamp(mover: MoverRow) -> str:
    """The theme status key of *mover*'s mesh lamp, as `render3d` colours it."""
    return "blocked" if mover.charging else MOVER_LAMPS.get(mover.state, "off")


# -- the looks the renderer and the page's run file both apply (plan P2a, C1 M4 and I3) -------------

WORKING = ("busy", "handling")     # the states that count as working (a 3D page's station use)


def lamp_color(status: Mapping, state: str | None, looks: Mapping | None = None) -> str:
    """An asset lamp's colour for resource *state* (None: idle) in the theme's *status* colours;
    an unknown state is "off", as `style.status_color`. A working state with no colour of its
    own takes busy's, so a lamp never reads "off" while a 3D page counts it as working.
    *looks* is the asset's own `{state: status key}` (its mesh's `lamp_looks`, D2079): only the
    colour changes, so the state, and what counts as working, stay the run's."""
    if looks and state in looks:
        state = looks[state]
    if state is None:
        return status["idle"]
    if state not in status and state in WORKING:
        return status["busy"]
    return status.get(state, status["off"])


def fill_minimums(fills: Mapping) -> dict:
    """{block: minimum as a fraction of capacity} of a run's level fills
    (`frames3d.fill_limits`, `{level: (block, capacity, minimum)}`)."""
    return {block: (minimum / capacity if capacity else 0.0)
            for block, capacity, minimum in fills.values()}


def fill_look(fraction: float | None, minimum: float = 0.0) -> tuple[float | None, bool]:
    """(the gauge's drawn fraction, clamped to 0..1, or None for the edit-time look; whether it
    warns: over full or under its *minimum*)."""
    if fraction is None:
        return None, False
    return max(0.0, min(1.0, fraction)), fraction > 1.0 or fraction < minimum


# -- rack loads (D1655): static per rack, the shown count from the fills the frames carry ----------

PALLET_STACK_M = (1.2, 0.8, 1.0)    # the carton stack on a rack's default pallet: length, width, height
LOAD_YAW = 90.0                     # a load's length runs across the rack's depth (a pallet's long side)


class RackLoads(NamedTuple):
    """One rack's loads: its slots (`rackfill.Slot`, the rack's own frame) in fill order, and
    either the block whose `FrameState.fills` entry drives the count (*source*) or a *fixed*
    fraction. *draw* is the load's parts `(key, lift, yaw, colour)`: a `token_draw` key for an
    item, else `box_draw`-style keys of the rack's default load, merged into one mesh
    (`rack_load_mesh`)."""

    block: str
    source: str | None
    fixed: float | None
    slots: list
    order: list[int]
    draw: tuple


def _rack_draw(load: str, item: tuple | None) -> tuple:
    """The parts of one load: the stocked *item* `(TYPE, (l, w, h), form, colour)` at its real
    size, else the rack's *load* default (a pallet with its carton stack, or one carton)."""
    if item is not None:
        e_type, size, form, color = item
        key = ("item", e_type, tuple(round(float(v), 4) for v in size), form, False, False)
        return ((key, 0.0, LOAD_YAW, color),)
    if load == "carton":
        length, width, height = DEFAULT_CARTON_M
        return ((("box", STACK_COLOR, length, height, width, False), 0.0, LOAD_YAW, STACK_COLOR),)
    length, width, height = PALLET_STACK_M
    return ((("item", "", EPAL_M, "pallet", False, False), 0.0, LOAD_YAW, STACK_COLOR),
            (("box", STACK_COLOR, length, height, width, False), EPAL_M[2], LOAD_YAW, STACK_COLOR))


def _draw_extent(draw: tuple) -> tuple[float, float]:
    """(along the rack's length, up) of a load, its parts turned as drawn."""
    along = up = 0.0
    for key, lift, yaw, _color in draw:
        if key[0] == "item":
            length, width, height = key[2]
        else:
            length, height, width = key[2], key[3], key[4]
        turned = abs(round(yaw / 90.0)) % 2 == 1
        along = max(along, width if turned else length)
        up = max(up, lift + height)
    return along, up


def rack_loads(inputs: "SceneInputs", problems: list | None = None) -> list[RackLoads]:
    """The loads of every rack in *inputs* (`SceneInputs.racks`), sorted by block. Each of these
    adds one W_VIEW_SETTING naming the block to *problems*, and never raises:
    - a rack whose declared slots are refused (`placing.rack_fault`): nothing is drawn;
    - a `fill` on a block whose drawn asset has no slots: nothing is drawn;
    - a stored `fill` that E_FILL refuses: the default is drawn;
    - a fill following a level the product cannot read (`unread`, or stock with no level):
      nothing is drawn, never a made-up amount;
    - an item wider or taller than its slot: drawn at its real size."""
    said: list = [] if problems is None else problems
    out = []
    for name in sorted(inputs.racks):
        entry = inputs.racks[name]
        rack, fault = entry.get("rack"), entry.get("fault")
        if fault is not None:
            said.append(problem("W_VIEW_SETTING", f"{name}: its rack slots {fault}; no load is drawn",
                                block=name, fields={"case": "rack_slots", "block": name,
                                                    "reason": fault}))
            continue
        if rack is None:
            said.append(problem("W_VIEW_SETTING", f"{name}: fill is set but its drawn asset has no rack "
                                "slots; nothing is drawn", block=name,
                                fields={"case": "fill_no_rack", "block": name}))
            continue
        slots = rackfill.rack_slots(rack, entry["size"])
        if not slots:
            continue
        source = entry.get("source")
        unread = bool(entry.get("unread"))
        amount = rackfill.amount_of(entry.get("fill"), source is not None or unread)
        if amount is None:
            said.append(problem("W_VIEW_SETTING", f"{name}: fill is not valid; the default is drawn",
                                block=name, fields={"case": "fill_bad", "block": name}))
            amount = rackfill.amount_of(None, source is not None or unread)
        if amount == "stock" and source is None:
            said.append(problem("W_VIEW_SETTING", f"{name}: fill follows a level the 3D view cannot "
                                "read; no load is drawn", block=name,
                                fields={"case": "fill_unread", "block": name}))
            continue
        fixed = None if amount == "stock" else float(amount)
        draw = _rack_draw(str(rack.get("load") or "pallet"), entry.get("item"))
        if entry.get("item") is not None:
            levels = sorted(float(v) for v in rack["levels_m"])
            gaps = [b - a for a, b in zip(levels, levels[1:])]
            along, up = _draw_extent(draw)
            pitch = float(entry["size"][0]) / (int(rack["bays"]) * int(rack["slots_per_bay"]))
            if along > pitch + 1e-6 or (gaps and up > min(gaps) + 1e-6):
                said.append(problem("W_VIEW_SETTING", f"{name}: fill item {entry['item'][0]} is larger "
                                    "than a rack slot; it is drawn at its real size", block=name,
                                    fields={"case": "fill_item_size", "block": name}))
        out.append(RackLoads(block=name, source=source if fixed is None else None, fixed=fixed,
                             slots=slots, order=rackfill.fill_order(slots, name), draw=draw))
    return out


def shown_count(loads: RackLoads, fills: Mapping[str, float]) -> int:
    """How many of *loads*' slots hold a load: the fill rule (`rackfill.shown`) on its source's
    fraction in *fills* (none there: none shown), or on its fixed fraction."""
    return rackfill.shown(loads.fixed if loads.source is None else fills.get(loads.source),
                          len(loads.slots))


def drawn_fills(fills: Mapping[str, float], minimums: Mapping[str, float]) -> dict[str, float]:
    """{block: the gauge's drawn fraction} of a frame's *fills* (`fill_look` with the block's
    minimum): the one input the racks count from in Studio, as the page's run file writes it."""
    return {block: fill_look(f, minimums.get(block, 0.0))[0] for block, f in fills.items()
            if f is not None}


def edit_fills(inputs: "SceneInputs") -> dict[str, float]:
    """{source block: its level's initial fraction}: what a stock rack shows with no run, as the
    2D canvas shows the level's `initial` while editing."""
    return {e["source"]: float(e["rest"]) for e in inputs.racks.values()
            if e.get("source") is not None and e.get("rest") is not None}


def shown_racks(racks: Sequence[RackLoads], scene: "Scene3D", hidden: tuple) -> list[RackLoads]:
    """*racks* drawn on an asset row the layers show (*hidden* `(kinds, blocks)`): a rack drawn
    as a tile, or hidden with its block or the `equipment` kind, has no loads."""
    kinds, blocks = hidden
    if "equipment" in kinds:
        return []
    assets = {row.name for row in scene.assets}
    return [r for r in racks if r.block in assets and r.block not in blocks]


def rack_load_mesh(draw: tuple) -> "item3d.ItemMesh":
    """One mesh of a load's parts (`RackLoads.draw`), each built as the renderer builds that
    key, turned by its yaw and lifted, standing on y = 0 at the slot's centre."""
    import numpy as np

    pos, nor, col, idx = [], [], [], []
    base = 0
    for key, lift, yaw, color in draw:
        found = re.fullmatch(r"#([0-9a-fA-F]{6})", str(color or ""))
        value = (found.group(1) if found else STACK_COLOR[1:])
        rgb = tuple(int(value[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
        if key[0] == "item":
            mesh = item3d.item_mesh(key[3], key[2], rgb, bool(key[4]))
        else:
            mesh = item3d.stack_mesh(key[2], key[3], key[4], rgb)
        rad = math.radians(yaw)
        c, s = math.cos(rad), math.sin(rad)
        turn = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]], np.float32)   # `_rotate_y`
        pos.append(mesh.positions @ turn + np.array([0.0, lift, 0.0], np.float32))
        nor.append(mesh.normals @ turn)
        col.append(mesh.colors)
        idx.append(mesh.indices + base)
        base += len(mesh.positions)
    return item3d.ItemMesh(np.concatenate(pos).astype(np.float32), np.concatenate(nor).astype(np.float32),
                           np.concatenate(col).astype(np.float32), np.concatenate(idx).astype(np.uint32))


def sign_size(text: str, w: float, d: float) -> float:
    """A sign's letter height in metres on a *w* by *d* plate: the plate's height, or less when
    the text would run past its width (a character is about 0.6 em wide)."""
    return max(0.01, min(d, w / max(1.0, 0.6 * len(text))))

def queue_layouts(footprints: Mapping, document, graphics: Mapping) -> dict:
    """`{block: queue_anchor(...)}` for every footprint, as the 3D view frames its rows: the
    instance's own `queue_row` over the graphic's (D1089, `queuerow.resolve`) and the graphic's
    `queue_slots`. One helper for the view and the tests that sweep its rows (final review M6)."""
    blocks = getattr(document, "blocks", None) or {}
    out = {}
    for name, spot in footprints.items():
        block = blocks.get(name)
        anchor, direction = queuerow.resolve(graphics.get(name), block.queue_row if block else None)
        out[name] = queue_anchor(spot, direction, queue_slots(graphics.get(name)), anchor)
    return out


def queue_anchor(row: AssetRow, queue_direction="left", slots=(), anchor=None) -> tuple:
    """`(anchor x, anchor z, step x, step z)` in metres for an asset's queue, plus a fifth item,
    the seats `((x, z, yaw or None), ...)`, when *slots* (the graphic's parsed `queue_slots`,
    `nagasim.scene.geometry.queue_slots`, D1057) has any: a slot normalised over the footprint, turned by the
    asset's yaw, its facing (clockwise on the plan) turned with it.

    *queue_direction* is a word (`left`, ...) or degrees clockwise on the plan, and *anchor* the
    row's start normalised over the footprint, both as `queuerow.resolve` gives them (D1089: the
    instance's own `queue_row` over the graphic's). With no anchor the row starts at the middle
    of the footprint edge it leaves by -- the asset's own -x edge for the usual `left` -- and
    walks outward `QUEUE_SPACING_M` per step, the whole thing turned by the asset's yaw, so a
    rotated machine keeps its queue behind it (the 2D rule, `BlockItem.queue_rows`, stated in
    metres instead of scene units)."""
    degrees = (queuerow.DIRECTIONS.get(str(queue_direction or "left"), 180.0)
               if isinstance(queue_direction, str) or queue_direction is None
               else float(queue_direction))
    dx, dz = queuerow.direction_vector(degrees)
    u, v = queuerow.default_anchor(degrees) if anchor is None else anchor
    edge_x, edge_z = (float(u) - 0.5) * row.w, (float(v) - 0.5) * row.d
    ox, oz = _rotate_y(edge_x, edge_z, row.yaw)
    sx, sz = _rotate_y(dx, dz, row.yaw)
    if not slots:
        return (row.x + ox, row.z + oz, sx, sz)
    seats = []
    for u, v, facing in slots:
        px, pz = _rotate_y((u - 0.5) * row.w, (v - 0.5) * row.d, row.yaw)
        seats.append((row.x + px, row.z + pz,
                      None if facing is None else yaw_of(-(yaw_of(facing) + row.yaw))))
    return (row.x + ox, row.z + oz, sx, sz, tuple(seats))


def _heading_yaw(x0: float, z0: float, x1: float, z1: float) -> float | None:
    """The yaw about +Y that points a +X-aligned primitive from (x0, z0) to
    (x1, z1), or None when the two points coincide."""
    if (x1, z1) == (x0, z0):
        return None
    return yaw_of(math.degrees(math.atan2(z1 - z0, x1 - x0)))


def row_slot(size, form: str | None) -> float:
    """The length one element takes in a queue or service row (D1457, D1468): `QUEUE_SPACING_M`
    for a disc (no *size*) or a person, else the item's length plus `QUEUE_BOX_GAP_M`."""
    return QUEUE_SPACING_M if size is None or form == "person" else size[0] + QUEUE_BOX_GAP_M


# How far out a queue row may run (D1457): the layout row `W_QUEUE_ROW_CROSSING` measures.
QUEUE_ROW_REACH_M = QUEUE_SPACING_M / 2 + queuerow.ROW_SPACING_M * queuerow.ROW_SHOWN


def row_offsets(slots: Sequence[float], limit: float | None = None, *,
                capped: bool = True) -> list[float]:
    """The centre distances from the anchor of the elements a row draws (D1457), one per slot.

    Element k sits `QUEUE_SPACING_M / 2 + sum(slots before k) + slot_k / 2` out. Element 0 always
    draws (D1468); a later one only while k is under `QUEUE_MAX_DRAWN` and its far edge,
    `QUEUE_SPACING_M / 2 + sum(slots up to k)`, is within `QUEUE_ROW_REACH_M` (8.4 m) and within
    *limit*, a distance from the anchor too (#2073: the row's room, `queue_rooms`). With
    *capped* False (the 3D view's service row, D1505's "nothing capped") only *limit* cuts."""
    reach = QUEUE_ROW_REACH_M if capped else math.inf
    reach = reach if limit is None else min(reach, float(limit))
    reach += 1e-9
    out: list[float] = []
    used = QUEUE_SPACING_M / 2
    for k, slot in enumerate(slots):
        if k and ((capped and k >= QUEUE_MAX_DRAWN) or used + slot > reach):
            break
        out.append(used + slot / 2)
        used += slot
    return out


def _lane_entry(ax: float, az: float, ux: float, uz: float, half: float, corners) -> float | None:
    """Where a lane from (ax, az) along the unit step (ux, uz), *half* wide each side, first
    enters the convex polygon *corners*: the distance along the step (0 when the polygon is
    already across the lane at the anchor), or None when the polygon misses the lane or lies
    wholly behind the anchor. The polygon is clipped to the lane in the lane's own frame."""
    us = _lane_us(ax, az, ux, uz, half, corners)
    if not us or max(us) <= 1e-9:
        return None
    return max(0.0, min(us))


def _lane_us(ax: float, az: float, ux: float, uz: float, half: float, corners) -> list[float]:
    """The distances along the step of the convex polygon *corners* clipped to the lane of
    `_lane_entry` ([] when it misses the lane), so a caller can ask for the span it covers."""
    poly = [((px - ax) * ux + (pz - az) * uz, (pz - az) * ux - (px - ax) * uz) for px, pz in corners]
    edge = half - 1e-9          # a polygon touching the lane's side is clear of it
    for sign in (1.0, -1.0):
        clipped = []
        for i, (u0, v0) in enumerate(poly):
            u1, v1 = poly[(i + 1) % len(poly)]
            in0, in1 = sign * v0 <= edge, sign * v1 <= edge
            if in0:
                clipped.append((u0, v0))
            if in0 != in1:
                f = (sign * edge - v0) / (v1 - v0)
                clipped.append((u0 + (u1 - u0) * f, sign * edge))
        poly = clipped
        if not poly:
            return []
    return [u for u, _v in poly]


def _rect_corners(x: float, z: float, length: float, width: float, yaw: float):
    """The four plan corners of a `length` x `width` rectangle centred on (x, z), its length
    along *yaw* (the frame of `_rotate_y`, `floorplace.corners`)."""
    ux, uz = _rotate_y(1.0, 0.0, yaw)
    hl, hw = length / 2.0, width / 2.0
    return [(x + a * hl * ux - b * hw * uz, z + a * hl * uz + b * hw * ux)
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def _inside(point, corners) -> bool:
    """True when *point* is strictly inside the convex polygon *corners*."""
    px, pz = point
    signs = set()
    for i, (x0, z0) in enumerate(corners):
        x1, z1 = corners[(i + 1) % len(corners)]
        cross = (x1 - x0) * (pz - z0) - (z1 - z0) * (px - x0)
        if abs(cross) <= 1e-12:
            return False
        signs.add(cross > 0)
    return len(signs) == 1


def queue_rooms(queue_layout: Mapping[str, tuple], footprints: Mapping[str, object],
                kit_boxes: Mapping[str, Sequence[BeltRow]] | None = None,
                half: float = QUEUE_SPACING_M / 2) -> dict[str, tuple[float, float]]:
    """`{block: (room out, depth in)}` for each block of *queue_layout* (#2073), once per scene.

    *room out* is the distance from the anchor at which the block's waiting lane (*half* wide each
    side: the widest default item, a 0.8 m pallet) first enters another block's footprint or kit
    box, `math.inf` when nothing is within `QUEUE_ROW_REACH_M`. A footprint that holds the block's
    own centre is laid over the block, not in its way, so it does not count: an area or a building,
    a twin tile sharing the footprint, or a transfer deck over its own belt (the bridge's gates). *depth in* is
    how far the block's own footprint runs inward from the anchor, which bounds its service row
    (`math.inf` when the block has no footprint). The block's own footprint and kit never count."""
    kit_boxes = kit_boxes or {}
    shapes = []         # (owner, corners, centre x, centre z, radius)
    for name, f in footprints.items():
        shapes.append((name, floorplace.corners(f), f.x, f.z, math.hypot(f.w, f.d) / 2))
    for name, boxes in kit_boxes.items():
        for b in boxes:
            shapes.append((name, _rect_corners(b.x, b.z, b.length, b.width, b.yaw), b.x, b.z,
                           math.hypot(b.length, b.width) / 2))
    reach = QUEUE_ROW_REACH_M + half
    out: dict[str, tuple[float, float]] = {}
    for block, layout in queue_layout.items():
        ax, az, sx, sz = (float(v) for v in layout[:4])
        norm = math.hypot(sx, sz) or 1.0
        ux, uz = sx / norm, sz / norm
        room = math.inf
        own = footprints.get(block)
        for owner, corners, cx, cz, radius in shapes:
            if owner == block or math.hypot(cx - ax, cz - az) - radius > reach:
                continue
            if own is not None and _inside((own.x, own.z), corners):
                continue
            entry = _lane_entry(ax, az, ux, uz, half, corners)
            if entry is not None and entry < room:
                room = entry
        out[block] = (room, _depth_in(ax, az, ux, uz, own))
    return out


def _depth_in(ax: float, az: float, ux: float, uz: float, own) -> float:
    """How far the footprint *own* runs inward from the anchor against the unit step (u),
    `math.inf` with no footprint: what bounds a block's service row (#2073)."""
    if own is None:
        return math.inf
    return max(0.0, max(-((px - ax) * ux + (pz - az) * uz) for px, pz in floorplace.corners(own)))


def service_reserve(slot: float, depth_in: float) -> float:
    """How far past its usual start a waiting row or pad begins so that a boxed item of row slot
    *slot* in service, centred on a footprint *depth_in* deep when it is longer (#2074, M1),
    leaves it room: `slot / 2 - depth_in / 2 - QUEUE_SPACING_M / 2`, at least 0."""
    if not math.isfinite(depth_in):
        return 0.0
    return max(0.0, slot / 2 - depth_in / 2 - QUEUE_SPACING_M / 2)


# Compact pads (plan J, D1496-D1500): the waiting items of a block sit on a rectangle beside its
# queue anchor, not in a row. These are the drawing-side numbers; the rooms are fixed per scene.
PAD_FIRST_ROW_M = 1.3       # the strip every pad keeps for itself: one pallet slot deep
# D1507: the count label, a floor sign past the pad (else in the anchor gap). Its letters tilt up
# from the floor so they read at a low camera. Their size scales with the pad (final fix round
# ruling): up to PAD_LABEL_EDGE_SHARE of the pad's edge, at least PAD_LABEL_MIN_M, within a share
# of the place's depth. A place is tested with a sign of PAD_LABEL_DIGITS digits, so neither the
# size nor the place moves when the count gains a digit (a longer count is a little wider). The text box at letter size 1 is PAD_LABEL_EM: (width of " waiting", width of a digit,
# height), as pygfx 0.17 lays out "N waiting" (`test_render3d` holds the drawn text to it).
PAD_LABEL_TILT_DEG = 20.0
PAD_LABEL_MIN_M = 0.3
PAD_LABEL_EDGE_SHARE = 0.4
# #2111: the edge share alone made a 6 m dock pad's "3 waiting" 2.4 m tall, 8 times the other pads'
# floor counts. The share applies to a one-slot-wide pad at most, so no sign grows past that
# (0.52 m); a wider pad only gets room for more items, not for bigger letters.
PAD_LABEL_MAX_M = PAD_LABEL_EDGE_SHARE * PAD_FIRST_ROW_M
PAD_LABEL_DIGITS = 3
PAD_LABEL_FILL = 0.9
PAD_LABEL_EM = (3.72, 0.57, 1.36)
# A label-only pad has no floor of its own: its anchor is on the block's edge, where a floor sign
# would be cut by the block, so it keeps plan J's raised label this high over the anchor.
PAD_LABEL_RAISE_M = 0.4
PAD_LABEL_GAP_M = 0.05          # between a pad's outer edge and a label placed past it
PAD_MAX_DRAWN = 48          # waiting ids one pad reads per frame under a `max_tokens` cap
PAD_DISC_LAYER_M = 0.1      # a disc layer's height
# (rows, layers) a pad may stack per item form; the smallest over the forms present rules (D1498).
PAD_LIMITS: dict[str, tuple[int, int]] = {
    "carton": (3, 4), "disc": (3, 4), "pallet": (3, 3), "container": (2, 3),
    "prop": (2, 2), "person": (3, 1), "vehicle": (4, 1),
}


class PadRoom(NamedTuple):
    """The room one block's pad may take: *edge* along the block's edge, *depth* the far end of
    the edge-wide pad and *one* the far end of a lane one slot wide, both from the anchor, and
    *start* where its first slot begins (`pad_starts`, #2085)."""

    edge: float
    depth: float
    one: float
    start: float = QUEUE_SPACING_M / 2


def pad_extent(sizes: Mapping[str, tuple | None], forms: Mapping[str, str]) -> tuple[float, float]:
    """`(reach, width)` of the pads of a document (D1496). *width* is the widest slot across the
    edge (at least `QUEUE_SPACING_M`); *reach* covers the longest row slot 1.5 times over, so one
    waiting 40 ft container still fits beside the one in service (the shift of #2074 is under
    half a slot)."""
    longest, width = QUEUE_SPACING_M, QUEUE_SPACING_M
    for name, size in sizes.items():
        if size is None:
            continue
        longest = max(longest, row_slot(size, forms.get(name)))
        width = max(width, size[1] + QUEUE_BOX_GAP_M)
    return max(QUEUE_ROW_REACH_M, QUEUE_SPACING_M / 2 + 1.5 * longest), width


def _pad_shape(ax: float, az: float, ux: float, uz: float, start: float, end: float, width: float):
    """A pad's reserved strip from *start* to *end* out along the unit step, as a shape tuple
    `(corners, cx, cz, radius)`, or None when it is empty."""
    length = end - start
    if length <= 1e-9:
        return None
    mid = (start + end) / 2
    cx, cz = ax + ux * mid, az + uz * mid
    yaw = math.degrees(math.atan2(-uz, ux))       # `_rotate_y(1, 0, yaw)` is (ux, uz)
    return _rect_corners(cx, cz, length, width, yaw), cx, cz, math.hypot(length, width) / 2


def _first_entry(ax, az, ux, uz, half, shapes, limit):
    """The nearest `_lane_entry` over *shapes* (corners, cx, cz, radius), capped at *limit*;
    a shape farther off than the limit is not looked at."""
    best = limit
    for corners, cx, cz, radius in shapes:
        if math.hypot(cx - ax, cz - az) - radius > limit + half:
            continue
        # Every corner lies within *radius* of the centre, so a shape whose circle is wholly
        # beside the lane, behind the anchor or past the best entry so far cannot win; the
        # 1e-6 margin keeps rounding from skipping one that `_lane_entry` would keep (D1502).
        u = (cx - ax) * ux + (cz - az) * uz
        v = (cz - az) * ux - (cx - ax) * uz
        if abs(v) - radius > half + 1e-6 or u + radius < -1e-6 or u - radius - 1e-6 >= best:
            continue
        entry = _lane_entry(ax, az, ux, uz, half, corners)
        if entry is not None and entry < best:
            best = entry
    return best


def pad_starts(queue_layout: Mapping[str, tuple], footprints: Mapping[str, object],
               belts: Collection[str], apron: float) -> dict[str, float]:
    """`{block: start}` for each conveyor block in *belts* (#2085, D1496). A part that has just
    moved onto a belt is drawn about its centre, half a length behind its front (D1460), so it
    reaches up to one item length back past the entry: a pad whose row leaves against the belt's
    heading starts *apron* out (`row_slot` of the document's longest carton or pallet). The dot
    product of the unit queue step with the belt's heading at its entry (the footprint's +x,
    turned by its yaw) scales that, so a row turned sideways or along the belt (an author's
    `queue_row`) keeps `QUEUE_SPACING_M / 2`."""
    out = {}
    for block in belts:
        layout, own = queue_layout.get(block), footprints.get(block)
        if layout is None or own is None:
            continue
        sx, sz = float(layout[2]), float(layout[3])
        norm = math.hypot(sx, sz) or 1.0
        rad = math.radians(own.yaw)
        hx, hz = math.cos(rad), -math.sin(rad)          # floorplace's own x axis
        against = -(sx * hx + sz * hz) / norm
        out[block] = max(QUEUE_SPACING_M / 2, apron * max(0.0, against))
    return out


def reserve_starts(queue_layout: Mapping[str, tuple], footprints: Mapping[str, object],
                   slot: float, starts: Mapping[str, float] | None = None) -> dict[str, float]:
    """*starts* (`pad_starts`; default `QUEUE_SPACING_M / 2`) with each block's
    `service_reserve` for a boxed item of row slot *slot* added, once per scene (D1496, final
    review I5): a pad begins past the longest item its block could hold in service."""
    out = dict(starts or {})
    for block, layout in queue_layout.items():
        ax, az, sx, sz = (float(v) for v in layout[:4])
        norm = math.hypot(sx, sz) or 1.0
        shift = service_reserve(slot, _depth_in(ax, az, sx / norm, sz / norm, footprints.get(block)))
        if shift > 0.0:
            out[block] = out.get(block, QUEUE_SPACING_M / 2) + shift
    return out


class _ShapeGrid:
    """Shapes `(owner, corners, centre x, centre z, radius)` in square cells *cell* wide, so a
    lane looks only at the shapes near its anchor (D1502, as `build_frame`'s lane grid).

    A shape wider than a cell (a building, a long belt) is kept apart and always returned: the
    query span grows with the widest indexed radius, and one big shape must not widen every
    query. `near` returns every shape `_first_entry` could keep and some it then skips."""

    def __init__(self, cell: float):
        self.cell = cell
        self.cells: dict[tuple[int, int], list[tuple]] = {}
        self.big: dict[str, list[tuple]] = {}
        self.widest = 0.0           # never lowered by `drop`: a wider span only costs time
        self.keys: dict[str, set] = {}

    def add(self, owner: str, shape) -> None:
        corners, cx, cz, radius = shape
        if not (math.isfinite(cx) and math.isfinite(cz) and math.isfinite(radius)):
            return      # checkpoint M4: no lane can enter a shape at no place (BASE kept none)
        entry = (owner, corners, cx, cz, radius)
        if radius > self.cell:
            self.big.setdefault(owner, []).append(entry)
            return
        self.widest = max(self.widest, radius)
        key = (math.floor(cx / self.cell), math.floor(cz / self.cell))
        self.cells.setdefault(key, []).append(entry)
        self.keys.setdefault(owner, set()).add(key)

    def drop(self, owner: str) -> None:
        for key in self.keys.pop(owner, ()):
            self.cells[key] = [e for e in self.cells[key] if e[0] != owner]
        self.big.pop(owner, None)

    def near(self, x: float, z: float, reach: float) -> list[tuple]:
        """The shapes `_first_entry` would look at from `(x, z)` with *reach* = limit + half:
        its own distance test, run here so the costlier tests after it see only those."""
        # floor + 1, not ceil: a centre exactly on the bound still falls inside the span.
        span = math.floor((reach + self.widest) / self.cell) + 1
        gx, gz = math.floor(x / self.cell), math.floor(z / self.cell)
        hypot, get = math.hypot, self.cells.get
        found = [e for i in range(gx - span, gx + span + 1) for j in range(gz - span, gz + span + 1)
                 for e in get((i, j), ()) if not hypot(e[2] - x, e[3] - z) - e[4] > reach]
        for entries in self.big.values():
            found.extend(e for e in entries if not hypot(e[2] - x, e[3] - z) - e[4] > reach)
        return found


def pad_rooms(queue_layout: Mapping[str, tuple], footprints: Mapping[str, object],
              kit_boxes: Mapping[str, Sequence[BeltRow]] | None = None,
              belts: Sequence[BeltRow] = (), *, entered: Collection[str] | None = None,
              reach: float = QUEUE_ROW_REACH_M,
              width: float = QUEUE_SPACING_M,
              starts: Mapping[str, float] | None = None) -> dict[str, PadRoom]:
    """`{block: PadRoom}` for each block of *queue_layout*, once per scene (D1496).

    A block outside *entered* (`None`: all) reserves nothing and gets `PadRoom(width, 0, 0)`.
    Otherwise `edge` is its footprint's width across the queue step (at least *width*), and the
    depths are where a lane that wide, and one *width* wide, first meet a foreign footprint, kit
    box or belt box (the block's own, and any holding its centre, never count; as `queue_rooms`),
    capped at *reach*. A label tile (`TileRow.beside`) is not an obstacle: a pad may stand on a
    neighbour's flat tile (D1496, Matteo 2026-11-26), so tiles are not read here. Each pad begins at its *starts* entry (`pad_starts`; default
    `QUEUE_SPACING_M / 2`). Pads then share room in block-name order: each first keeps a strip
    `PAD_FIRST_ROW_M` deep past its start, then grows and stops at every other pad's strip and
    anchor gap and every earlier pad's rectangle. Both the wide rectangle and the narrow lane are
    reserved, so a later pad stops at either. A pad whose lane holds nothing past its start
    reserves nothing at all (checkpoint 2, I1).

    Shapes and pads sit in a coarse grid (`_ShapeGrid`, D1502), so the work grows with the
    blocks, not their square; `_first_entry` keeps the nearest entry, so the order the grid
    hands shapes over does not change a room."""
    kit_boxes = kit_boxes or {}
    cell = max(reach, QUEUE_SPACING_M)
    shapes = _ShapeGrid(cell)
    for name, f in footprints.items():
        shapes.add(name, (floorplace.corners(f), f.x, f.z, math.hypot(f.w, f.d) / 2))
    for name, boxes in kit_boxes.items():
        for b in boxes:
            shapes.add(name, (_rect_corners(b.x, b.z, b.length, b.width, b.yaw), b.x, b.z,
                              math.hypot(b.length, b.width) / 2))
    for b in belts:
        shapes.add(b.name.split("#")[0], (_rect_corners(b.x, b.z, b.length, b.width, b.yaw),
                                          b.x, b.z, math.hypot(b.length, b.width) / 2))
    starts = starts or {}
    out: dict[str, PadRoom] = {}
    lanes = {}          # block -> (ax, az, ux, uz, edge, depth, one) against the fixed shapes
    for block, layout in queue_layout.items():
        if entered is not None and block not in entered:
            out[block] = PadRoom(width, 0.0, 0.0)
            continue
        own = footprints.get(block)
        ax, az, sx, sz = (float(v) for v in layout[:4])
        norm = math.hypot(sx, sz) or 1.0
        ux, uz = sx / norm, sz / norm
        edge = width
        if own is not None:
            across = [(pz - az) * ux - (px - ax) * uz for px, pz in floorplace.corners(own)]
            edge = max(width, max(across) - min(across))
        mine = [(c, cx, cz, r) for owner, c, cx, cz, r in shapes.near(ax, az, reach + edge / 2)
                if owner != block and not (own is not None and _inside((own.x, own.z), c))]
        lanes[block] = (ax, az, ux, uz, edge,
                        _first_entry(ax, az, ux, uz, edge / 2, mine, reach),
                        _first_entry(ax, az, ux, uz, width / 2, mine, reach))

    def begin(block):
        return starts.get(block, QUEUE_SPACING_M / 2)

    def strips(block, depth, one):
        ax, az, ux, uz, edge = lanes[block][:5]
        return [s for s in (_pad_shape(ax, az, ux, uz, begin(block), depth, edge),
                            _pad_shape(ax, az, ux, uz, begin(block), one, width)) if s]

    reserved = {b: strips(b, min(g[5], begin(b) + PAD_FIRST_ROW_M),
                          min(g[6], begin(b) + PAD_FIRST_ROW_M)) for b, g in lanes.items()}
    # The gap between each anchor and its pad's start is kept too: with no footprint in the
    # way, an earlier pad would otherwise grow over a later block's anchor and leave it no room.
    # A boxed-in block, whose lane holds nothing past its start, keeps no gap: it could never
    # draw there, and the gap only took floor from its neighbours (checkpoint 2, I1).
    gaps = {b: _pad_shape(*g[:4], 0.0, begin(b), g[4]) for b, g in lanes.items()
            if max(g[5], g[6]) > begin(b) + 1e-9}
    held = _ShapeGrid(cell)       # every pad's strips and every anchor gap, by owning block
    for b, ss in reserved.items():
        for s in ss:
            held.add(b, s)
    for b, s in gaps.items():
        if s:
            held.add(b, s)
    for block in sorted(lanes):
        ax, az, ux, uz, edge, depth, one = lanes[block]
        others = [(c, cx, cz, r) for owner, c, cx, cz, r in held.near(ax, az, max(depth, one) + edge / 2)
                  if owner != block]
        depth = _first_entry(ax, az, ux, uz, edge / 2, others, depth)
        one = _first_entry(ax, az, ux, uz, width / 2, others, one)
        reserved[block] = strips(block, depth, one)     # later pads stop at the grown pad
        held.drop(block)
        for s in reserved[block]:
            held.add(block, s)
        if gaps.get(block):
            held.add(block, gaps[block])
        out[block] = PadRoom(edge, depth, one, begin(block))
    return {block: out[block] for block in queue_layout}


def pad_capacities(document) -> dict[str, int]:
    """`{block: n}` for the fill bar (D1500): a BUFFER's `capacity`, a PROCESS's or SEIZE's
    `queue_capacity`, when the stored value is an int literal above 0. Anything else (0, an
    expression, a parameter, nothing) draws no bar."""
    key = {"BUFFER": "capacity", "PROCESS": "queue_capacity", "SEIZE": "queue_capacity"}
    out: dict[str, int] = {}
    for name, block in document.blocks.items():
        value = (block.params or {}).get(key.get(block.type, ""))
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            out[name] = value
    return out


def document_pads(document, scene: Scene3D, queue_layout: Mapping[str, tuple],
                  sizes) -> dict[str, PadRoom]:
    """The pad rooms of *document*'s scene (D1496), the one recipe `View3D.reload` and the
    sweeps that check its picture both call, so a test never frames a pad the view does not
    draw (checkpoint 2, I6). *sizes* is `itemforms.item_forms(document)`: the extent comes from
    its types, the belt starts from its longest carton or pallet (#2085), and only a block a
    link enters reserves a pad. Each start also reserves the service shift of the document's
    longest boxed type (`service_reserve`; final review I5, Matteo 2026-11-26), whether or not
    that type ever reaches the block: the pad never hops, at the cost of room at a block whose
    footprint is shallower than that item."""
    forms = sizes.forms
    reach, width = pad_extent(sizes, forms)
    apron = max((row_slot(size, forms.get(name)) for name, size in sizes.items()
                 if size is not None and handling.family(forms.get(name, "carton")) in ("carton", "pallet")),
                default=0.0)
    boxed = max((row_slot(size, forms.get(name)) for name, size in sizes.items()
                 if size is not None and forms.get(name) != "person"), default=0.0)
    belts = {name for name, block in document.blocks.items() if block.type == "CONVEYOR"}
    starts = reserve_starts(queue_layout, scene.footprints, boxed,
                            pad_starts(queue_layout, scene.footprints, belts, apron))
    padless = padless_blocks(document)      # D2087: a block with its pad off reserves no room
    return pad_rooms(queue_layout, scene.footprints, scene.kit_boxes, scene.belts,
                     entered={link.target for link in document.link_records()} - padless,
                     reach=reach, width=width, starts=starts)


class PadCell(NamedTuple):
    """One block's fixed pad slot for a loaded run (D1503): *w* across the edge (gap included),
    *d* out (`row_slot`), *h* a layer's item height, *pack* the rule and *rows*, *layers* the
    smallest per-form limits (D1498), all over the types that ever wait there in the run."""

    w: float
    d: float
    h: float
    pack: str
    rows: int
    layers: int


def pad_cells(waits: Mapping[str, Collection[str]], sizes, forms) -> dict[str, PadCell]:
    """`{block: PadCell}` from `waits` (`{block: {type as the state names it}}`, `waiting_types`)
    and `sizes`, `forms` keyed by the upper-case type as `build_frame` reads them (D1503). The
    cell is the elementwise largest slot of the types and the pack rule and limits of their
    forms, the per-frame rule of D1497-D1498 taken over the run, so no later arrival respaces
    the pad. A block with no waiting type has no cell."""
    out: dict[str, PadCell] = {}
    for block, types in waits.items():
        present, w, d, h = set(), 0.0, 0.0, 0.0
        for e_type in types:
            key = str(e_type).upper()
            size, form = sizes.get(key), handling.family(forms.get(key))
            present.add(_pad_form(form, size))
            w = max(w, QUEUE_SPACING_M if size is None or form == "person" else size[1] + QUEUE_BOX_GAP_M)
            d = max(d, row_slot(size, form))
            h = max(h, PAD_DISC_LAYER_M if size is None else size[2])
        if not present:
            continue
        pack = "lane" if "vehicle" in present else "rows" if "person" in present else "layers"
        out[block] = PadCell(w, d, h, pack, min(PAD_LIMITS[f][0] for f in present),
                             min(PAD_LIMITS[f][1] for f in present) if pack == "layers" else 1)
    return out


def waiting_types(timeline) -> dict[str, set[str]] | None:
    """`{block: {entity type}}` of the entities that ever wait in a block of *timeline*'s run:
    in it, not in service, at the end of an instant (or between an arrival and the next instant),
    as `state_at`'s `queues` would list them. None for a live timeline, which keeps no log.

    One replay of a shallow copy, hooked on `_enter`, instead of a `state_at` per step: the
    copy's `_rewind` gives it its own state, so the caller's cursor is untouched, and the
    replay is the Timeline's own (submodel attribution, delayed and area links). Belt riders are
    kept: a superset only widens a cell, a missing type would outgrow it."""
    import copy

    if timeline is None or getattr(timeline, "live", False):
        return None
    probe = copy.copy(timeline)
    probe._rewind()
    touched: dict[int, None] = {}
    enter = probe._enter

    def hooked(entity_id, e_type, block):
        enter(entity_id, e_type, block)
        touched[entity_id] = None

    probe._enter = hooked
    out: dict[str, set[str]] = {}

    def settle():
        for eid in touched:
            where = probe._entities.get(eid)
            if where is not None and eid not in probe._in_service:
                out.setdefault(where[0], set()).add(where[1])
        touched.clear()

    events, times, i = probe._events, probe._times, 0
    while i < len(events):
        t = times[i]
        # An arrival strictly before this instant waited there, whatever this instant does.
        probe._fire_arrivals(math.nextafter(t, -math.inf))
        settle()
        while i < len(events) and times[i] == t:
            probe._fire_arrivals(t)
            probe._apply(events[i])
            i += 1
        probe._fire_arrivals(t)
        settle()
    probe._fire_arrivals(math.inf)
    settle()
    return out


def run_pad_cells(timeline, sizes, overrides: Mapping[str, tuple] | None = None
                  ) -> dict[str, PadCell] | None:
    """The pad cells of a loaded run (D1503), the one recipe `View3D` and the sweeps that check
    its picture both call. *sizes* is `itemforms.item_forms(document)`; *overrides*
    (`cell_overrides`) replaces a block's cell (D1517). None (the per-frame rule of D1497) for a
    live timeline."""
    waits = waiting_types(timeline)
    return None if waits is None else override_cells(pad_cells(waits, sizes, sizes.forms), overrides)


def cell_overrides(document) -> dict[str, tuple[float, float, float]]:
    """`{block: (w, d, h)}` of the blocks whose valid `queue_row` `cell` sets their pad cell
    (D1517); an invalid one is left out, so the run's cell applies."""
    out = {}
    for name, block in (getattr(document, "blocks", None) or {}).items():
        cell = queuerow.cell_of(getattr(block, "queue_row", None))
        if cell is not None:
            out[name] = cell
    return out


def padless_blocks(document) -> frozenset[str]:
    """The blocks whose valid `queue_row` turns their 3D pad off (`"pad": false`, D2087)."""
    return frozenset(name for name, block in (getattr(document, "blocks", None) or {}).items()
                     if not queuerow.pad_of(getattr(block, "queue_row", None)))


def override_cells(cells: Mapping[str, PadCell], overrides: Mapping[str, tuple] | None
                   ) -> dict[str, PadCell]:
    """*cells* with each overridden block's slot size replaced (D1517). The pack rule and limits
    stay the run's: they come from the forms that wait, which the modeller's size does not
    change. A block with no run cell keeps none, as nothing ever waits there."""
    if not overrides:
        return dict(cells)
    return {block: cell if overrides.get(block) is None
            else cell._replace(w=overrides[block][0], d=overrides[block][1], h=overrides[block][2])
            for block, cell in cells.items()}


def pad_corners(row: PadRow) -> list[tuple[float, float]]:
    """The four plan corners of *row*'s rectangle, as `render3d` outlines it. `PadRow.yaw` is
    the outward heading, so the rectangle's length along it is the pad's *depth* and its width
    across is *length* (the edge)."""
    return _rect_corners(row.x, row.z, row.depth, row.length, row.yaw)


def pad_label_text(count: int) -> str:
    """The count label's text (D1499)."""
    return f"{count} waiting"


def pad_sign_yaw(yaw: float) -> float:
    """The heading a floor count label is drawn at for a pad of heading *yaw*: *yaw* (the letters'
    tops outward, D1507), turned half a circle when those tops would point at the default camera
    (+z, the near side of the plan), so the label never reads upside down under a turned block. A
    pad's outline is symmetric, so only the label turns; the page script mirrors this
    (`padSignYaw` in `page3d.page`)."""
    return (yaw + 180.0) % 360.0 if math.sin(math.radians(yaw)) < -1e-9 else yaw



PAD_LABEL_LIFT_M = 0.4      # a pad with no label place (an old PadRow): above its stack top


def pad_label_place(row: PadRow) -> tuple[float, float, float]:
    """`(x, h, z)` of *row*'s count label: its own place, else raised over its stack's top."""
    return row.label_at or (row.x, row.height + PAD_LABEL_LIFT_M, row.z)

def _label_box(text: str, size: float) -> tuple[float, float]:
    """`(width along the edge, depth outward)` in metres of the floor sign *text* at letter
    *size*: its tilted text box seen from above."""
    rest, digit, height = PAD_LABEL_EM
    digits = len(text) - len(pad_label_text(0)) + 1
    return ((rest + digit * digits) * size,
            height * size * math.cos(math.radians(PAD_LABEL_TILT_DEG)))


def _budget_box(size: float) -> tuple[float, float]:
    """`_label_box` of a `PAD_LABEL_DIGITS`-digit sign at letter *size*: what a place is tested
    with, so it does not depend on the count (final review M6)."""
    return _label_box(pad_label_text(10 ** (PAD_LABEL_DIGITS - 1)), size)


def pad_label_size(gap: float, edge: float) -> float:
    """The letter size of a floor sign in a place *gap* deep beside a pad whose edge is *edge*
    long (D1507, D1510): up to `PAD_LABEL_EDGE_SHARE` of the edge and a share of the place's
    depth, at least `PAD_LABEL_MIN_M`. The count's digits play no part."""
    fit = min(PAD_LABEL_FILL * gap / _budget_box(1.0)[1], PAD_LABEL_EDGE_SHARE * edge)
    return max(PAD_LABEL_MIN_M, min(PAD_LABEL_MAX_M, fit))


def label_obstacles(scene: "Scene3D", queue_layout: Mapping[str, tuple], pads: Mapping[str, "PadRoom"],
                    width: float = QUEUE_SPACING_M) -> dict[str, list]:
    """`{block: [plan corners]}` a block's floor count label must clear (final review M6, D1510):
    the foreign footprints, kit boxes and belt boxes near its pad (by `pad_rooms`' rule: the
    block's own, and any holding its centre, never count) and every other block's reserved pad
    room and anchor gap (*width* the narrow lane's, as `pad_rooms` took it). Once per scene, as
    `label_clear`; only shapes within the widest sign the room could take are kept."""
    grid = _ShapeGrid(QUEUE_ROW_REACH_M)        # D1502: indexed, so a reload stays linear

    def add(owner, corners):
        xs, zs = [c[0] for c in corners], [c[1] for c in corners]
        cx, cz = (min(xs) + max(xs)) / 2, (min(zs) + max(zs)) / 2
        grid.add(owner, (corners, cx, cz, max(math.hypot(px - cx, pz - cz) for px, pz in corners)))

    for name, f in scene.footprints.items():
        add(name, floorplace.corners(f))
    for name, boxes in scene.kit_boxes.items():
        for b in boxes:
            add(name, _rect_corners(b.x, b.z, b.length, b.width, b.yaw))
    for b in scene.belts:
        add(b.name.split("#")[0], _rect_corners(b.x, b.z, b.length, b.width, b.yaw))
    for block, room in pads.items():
        layout = queue_layout.get(block)
        if layout is None:
            continue
        ax, az, sx, sz = (float(v) for v in layout[:4])
        norm = math.hypot(sx, sz) or 1.0
        strips = [(room.start, room.depth, room.edge), (room.start, room.one, width)]
        # As `pad_rooms`: only a block whose lane holds something past its start keeps its gap.
        if max(room.depth, room.one) > room.start + 1e-9:
            strips.append((0.0, room.start, room.edge))
        for start, end, wide in strips:
            strip = _pad_shape(ax, az, sx / norm, sz / norm, start, end, wide)
            if strip:
                add(block, strip[0])
    out: dict[str, list] = {}
    for block, room in pads.items():
        layout = queue_layout.get(block)
        if layout is None or max(room.depth, room.one) <= 0.0:
            continue
        ax, az = float(layout[0]), float(layout[1])
        own = scene.footprints.get(block)
        size = max(PAD_LABEL_MIN_M, min(PAD_LABEL_EDGE_SHARE * room.edge,
                                        PAD_LABEL_FILL * max(room.depth, room.one) / _budget_box(1.0)[1]))
        reach = max(room.depth, room.one) + math.hypot(*_budget_box(size))
        out[block] = [c for owner, c, _cx, _cz, _r in grid.near(ax, az, reach)
                      if owner != block and not (own is not None and _inside((own.x, own.z), c))
                      and min(math.hypot(px - ax, pz - az) for px, pz in c) <= reach]
    return out


def pad_label_corners(row: PadRow) -> list[tuple[float, float]]:
    """The plan corners of *row*'s floor count label (D1507), as `render3d` draws it; [] when
    it is raised or has no place."""
    if row.label_at is None or row.label_at[1] > 0.0:
        return []
    width, depth = _label_box(pad_label_text(row.count), row.label_size)
    return _rect_corners(row.label_at[0], row.label_at[2], depth, width, row.yaw)


def _label_place(room: PadRoom, start: float, depth: float, edge: float,
                 own=None, foreign=None) -> tuple[float, float, bool]:
    """`(outward from the anchor, letter size, raised)` of a pad's default count label (D1507).
    *depth* and *edge* are the pad's at its fixed cell, items on it or not (final review M4), so
    with a run's fixed cells (D1503) the place and size are decided once per scene and never
    hop, neither when a queue crosses its seats nor at a new digit; a live run's per-frame cell
    (`cells` None) may still move them. First the floor just past the pad's outer edge,
    centred, reading outward: the viewer side, so the pad's own stack never stands between the
    camera and the sign (pre-final ruling); then the middle of the anchor gap, unless the room's
    start was lengthened (a service reserve #2074 or a belt's apron #2085, where the block's own
    long item or belt part stands at times); else, as for a block with no cell (*depth* 0),
    raised over the anchor. A place takes the sign at the size `pad_label_size` gives, else at
    `PAD_LABEL_MIN_M`, when its depth holds a `PAD_LABEL_DIGITS`-digit sign and that sign's own
    strip, its width by its depth, is clear (final review M6, D1510): of *foreign*
    (`label_obstacles`: other blocks' shapes and pad rooms), and of *own*'s mesh.
    *own* `(ax, az, ux, uz, [corners])` is the pad's anchor frame and the plan of its block's
    drawn mesh (`own_mesh_corners`): a place whose strip meets that mesh is skipped for the next
    (checkpoint fix, a mesh that overhangs its footprint). With neither, as for a caller with no
    scene, a place is tested against its lane: the sign may be no wider than *room*'s edge."""
    raised = max(PAD_LABEL_MIN_M, PAD_LABEL_EDGE_SHARE * edge)
    if depth <= 0.0:
        return 0.0, raised, True

    frame = own[:4] if own is not None else None
    blocking = list(own[4]) if own is not None else []
    blocking += list(foreign or ())

    def clear(near: float, far: float, across: float, lane: float) -> bool:
        if foreign is None and across > lane + 1e-9:
            return False        # no `label_room` to test with: the sign keeps to its lane
        if frame is None:
            return True
        ax, az, ux, uz = frame
        for corners in blocking:
            us = _lane_us(ax, az, ux, uz, across / 2, corners)
            if us and min(us) < far - 1e-9 and max(us) > near + 1e-9:
                return False
        return True

    def place(near: float, gap: float, lane: float, centred: bool):
        """`(outward, size)` of the first size, the ruled one then the least, that fits."""
        for size in dict.fromkeys((pad_label_size(gap, edge), PAD_LABEL_MIN_M)):
            width, deep = _budget_box(size)
            mid = near + gap / 2 if centred else near + deep / 2
            if deep <= gap + 1e-9 and clear(mid - deep / 2, mid + deep / 2, width, lane):
                return mid, size
        return None

    end = start + depth + PAD_LABEL_GAP_M
    for far, lane in ((room.depth, room.edge), (room.one, min(room.edge, QUEUE_SPACING_M))):
        found = place(end, far - end, lane, False)
        if found:
            return found[0], found[1], False
    if start <= QUEUE_SPACING_M / 2 + 1e-9:
        lane = room.edge if room.depth + 1e-9 >= start else min(room.edge, QUEUE_SPACING_M)
        found = place(0.0, start, lane, True)
        if found:
            return found[0], found[1], False
    return 0.0, raised, True


def own_mesh_corners(scene: "Scene3D", plan_box: Callable | None = None) -> dict[str, list]:
    """`{block: [plan corners]}` of each drawn mesh asset of *scene*, as `render3d` stands it:
    the mesh file's own plan box (`glb.plan_box`, or *plan_box*) turned with the asset and moved
    to its place. A box asset draws its footprint, which `pad_rooms` already keeps clear, so it
    has no entry; nor has a mesh that cannot be read. Once per scene, for `build_frame`'s
    `label_clear`."""
    if plan_box is None:
        from nagasim.scene.glb import plan_box
    out: dict[str, list] = {}
    for row in scene.assets:
        box = plan_box(row.mesh) if row.mesh else None
        if box is None:
            continue
        x0, z0, x1, z1 = box
        corners = []
        for lx, lz in ((x0, z0), (x1, z0), (x1, z1), (x0, z1)):
            dx, dz = _rotate_y(lx, lz, row.yaw)
            corners.append((row.x + dx, row.z + dz))
        out.setdefault(row.name, []).append(corners)
    return out


def count_offsets(document) -> dict[str, tuple[float, float, float]]:
    """`{block: (dx, dz, h)}` of the blocks whose `queue_row` moves its count label (D1507)."""
    out = {}
    for name, block in (getattr(document, "blocks", None) or {}).items():
        at = queuerow.count_at_of(getattr(block, "queue_row", None))
        if at is not None:
            out[name] = at
    return out


def _pad_slot(rank: int, cols: int, rows: int, slot_w: float, slot_d: float, layer_h: float,
              start: float) -> tuple[float, float, float]:
    """`(along, out, y)` of pad item *rank* (D1497): across the edge, then outward rows, then
    layers. Column 0 is at the `-v` end; a slot from the rank alone keeps an item still while
    nobody ahead of it leaves."""
    layer, within = divmod(rank, cols * rows)
    row, col = divmod(within, cols)
    return (col + 0.5) * slot_w - cols * slot_w / 2, start + (row + 0.5) * slot_d, layer * layer_h


def _type_info(sizes: Mapping, forms: Mapping) -> Callable:
    """`info(e_type)` -> (size, slot, is a person, sits on a seat's cushion, faces the block in a
    row, form) of an entity type, memoised: one upper-case and one lookup per type, not per token
    (checkpoint 1 review, I2). A person, a vehicle and a prop have a front (I2)."""
    found_of: dict = {}

    def info(e_type) -> tuple:
        found = found_of.get(e_type)
        if found is None:
            key = str(e_type).upper()
            size, form = sizes.get(key), handling.family(forms.get(key))
            found = found_of[e_type] = (size, row_slot(size, form), form == "person",
                                        form in _CUSHIONED_FORMS, form in _FRONTED_FORMS, form)
        return found
    return info


LANE_PROP_M = 10.0      # a prop this long or longer (an aircraft) waits in a lane, as a vehicle (D1715)


def _pad_form(form, size) -> str:
    """The `PAD_LIMITS` form a waiting item packs as: its own, a disc or a carton when it has
    none, and a vehicle for a prop at least `LANE_PROP_M` long, which nothing stacks."""
    if form == "prop" and size is not None and size[0] >= LANE_PROP_M:
        return "vehicle"
    return form if form in PAD_LIMITS else "disc" if size is None else "carton"


def _frame_cell(types, info, own: tuple | None = None) -> tuple:
    """`(slot_w, slot_d, top, disc, pack, limit, layers)` of a pad laid out from the waiting
    *types* a frame scans (the per-frame rule of D1497-D1498, films and live runs): the slot fits
    the largest item, so no two neighbours overlap; the pack and limits come from the forms.
    *own* `(w, d, h)`, the block's `queue_row` cell (D1517), replaces the slot and layer height."""
    present, slot_w, slot_d, top, disc = set(), 0.0, 0.0, 0.0, False
    for e_type in dict.fromkeys(types):
        size, slot, person, _cushioned, _fronted, form = info(e_type)
        present.add(_pad_form(form, size))
        slot_w = max(slot_w, QUEUE_SPACING_M if size is None or person else size[1] + QUEUE_BOX_GAP_M)
        slot_d = max(slot_d, slot)
        if size is None:
            disc = True
        else:
            top = max(top, size[2])
    pack = "lane" if "vehicle" in present else "rows" if "person" in present else "layers"
    limit = min((PAD_LIMITS[f][0] for f in present), default=0)
    layers = min((PAD_LIMITS[f][1] for f in present), default=1) if pack == "layers" else 1
    if own is not None and present:
        # Not with nothing scanned: the pad then has no grid, so the label place stays as without.
        slot_w, slot_d, top = own
        disc = False        # the modeller's h is the layer height, discs or not
    return slot_w, slot_d, top, disc, pack, limit, layers


def _pad_grid(spot: PadRoom, pack: str, slot_w: float, slot_d: float, limit: int, layers: int,
              n: int, tall: bool) -> tuple[int, int, int, int]:
    """`(cols, rows, layers, count)` of a pad of *n* waiting items in room *spot* (D1497,
    D1504): the one sizing `build_frame` lays a pad out by and `draw_count` counts it by, so the
    draw guard's pre-count is what the frame draws (checkpoint I1). *count* is the items drawn."""
    if tall and pack == "layers":
        # D1504: as many layers as items, an int (an inf would give 0 * inf = nan).
        layers = max(1, n)
    cols = rows = 0
    if n:
        cols = 1 if pack == "lane" else max(1, int(spot.edge / slot_w + 1e-9))
        # The tolerance keeps an exact fit: 2.6 / 1.3 is 1.999... in floats.
        rows = min(limit, math.floor((spot.depth - spot.start) / slot_d + 1e-9))
        if rows < 1:
            # Not one row across the edge: one slot in the narrow lane, growing up, or nothing.
            cols = rows = 1 if spot.one - spot.start + 1e-9 >= slot_d else 0
    return cols, rows, layers, min(n, cols * rows * layers)


def _held_carriers(scene: "Scene3D", state: dict, on_belts, info, loading) -> tuple[list, list]:
    """`(decked, loaded)` of a frame: each sized load on a transfer's deck `(eid, block, e_type,
    deck, size)` and each carrier a robot BATCH is loading `(eid, block)`. They hold no queue or
    service place, so `build_frame` and `draw_count` find them by this one rule (final review M5)."""
    decked: list[tuple] = []
    decks: dict = {}
    for eid, (block, e_type) in (state.get("entities") or {}).items():
        if eid in on_belts or block not in scene.kit_boxes:
            continue
        if block not in decks:
            decks[block] = _deck_of(scene, block)
        size = info(e_type)[0] if decks[block] is not None else None
        if size is not None:
            decked.append((eid, block, e_type, decks[block], size))
    loaded: list[tuple[int, str]] = []
    for block, carrier_type in (loading or {}).items():
        eid = loading_carrier(state, block, carrier_type)
        if eid is not None and eid not in on_belts and block in scene.places:
            loaded.append((eid, block))
    return decked, loaded


def _boxed(ids, entities: Mapping, info) -> bool:
    """True when a row holds a box: a sized element that is not a person."""
    return any(found[0] is not None and not found[2]
               for found in (info(entities.get(e, ("", ""))[1]) for e in ids))


def _service_row(serving: list, entities: Mapping, info, depth_in: float,
                 capped: bool) -> tuple[list, list[float], list[float]]:
    """`(ids, offsets, slots)` of a block's service row (D1457, #2073): the one cut `build_frame`
    draws it by and `draw_count` counts it by (final review M5). Uncapped (the 3D view, D1511)
    no count cuts it, so a block with more than `QUEUE_MAX_DRAWN` in service draws them all
    (Matteo: nothing capped; films keep ten); a row of discs or people is not cut by distance
    either, while a boxed row still ends at `QUEUE_ROW_REACH_M` and its footprint's depth, the
    geometric bound #2073 set (past it a 12 m container would stand on the next block)."""
    ids = serving[:QUEUE_MAX_DRAWN] if capped else serving
    sized = _boxed(ids, entities, info)
    slots = [info(entities.get(e, ("", ""))[1])[1] for e in ids]
    limit = depth_in if sized else None
    if sized and not capped:
        limit = min(QUEUE_ROW_REACH_M, depth_in)
    offsets = row_offsets(slots, limit, capped=capped)
    if sized and offsets and offsets[0] + slots[0] / 2 > depth_in:
        # M1: a box longer than the footprint is deep sits centred on it, not past its far edge.
        offsets[0] = depth_in / 2
    if not sized and offsets and math.isfinite(depth_in):
        offsets = _within_depth(offsets, slots, [_row_body(info(entities.get(e, ("", ""))[1])[0])
                                                 for e in ids[:len(offsets)]], depth_in)
    return ids[:len(offsets)], offsets, slots


def _row_body(size) -> float:
    """The length a disc (*size* None) or a person takes along a row, body only."""
    return 2 * TOKEN_RADIUS_M if size is None else size[0]


def _within_depth(offsets: list, slots: list, bodies: list, depth_in: float) -> list[float]:
    """The centre distances of a service row of discs and people on a footprint *depth_in* deep
    (#2086): *offsets* as they are while the last body ends on it; else the row closes up from
    the block's edge, each slot shrunk by one share towards its body (a person's plus
    `QUEUE_BOX_GAP_M`). All are drawn, so a row that is too long even body to body still runs
    past the far edge, by the least it can."""
    if offsets[-1] + bodies[-1] / 2 <= depth_in + 1e-9:
        return offsets
    slots = slots[:len(offsets)]
    least = [min(slot, body if body >= 2 * TOKEN_RADIUS_M else body + QUEUE_BOX_GAP_M)
             for slot, body in zip(slots, bodies)]
    spare = sum(slots) - sum(least)
    share = min(1.0, max(0.0, (depth_in - sum(least)) / spare)) if spare > 0 else 0.0
    out, used = [], 0.0
    if sum(slots) < depth_in:       # room for every slot, not for the lead before the first
        used = (depth_in - sum(slots)) / 2
    for slot, low in zip(slots, least):
        slot = low + (slot - low) * share
        out.append(used + slot / 2)
        used += slot
    return out


def row_hidden(block: str | None, hidden: Collection[str]) -> bool:
    """True when a row of *block* belongs to a hidden block (D1513): the block itself, or for a
    flattened submodel row `Inst/Inner` its instance `Inst`, whose user layer it shares
    (checkpoint M4; the instance is the part before the first "/", as `playback` reads it)."""
    return bool(block) and bool(hidden) and (block in hidden or block.split("/", 1)[0] in hidden)


def shown_links(rows, hidden: Collection[str]) -> list:
    """The link *rows* (`ArrowRow`, `ConnectorRow`) with neither end on a *hidden* block: an arrow
    into a hidden block would end on empty floor (#2101)."""
    if not hidden:
        return list(rows)
    return [r for r in rows if not (row_hidden(r.source, hidden) or row_hidden(r.target, hidden))]


def draw_count(state: dict, *, scene: "Scene3D", queue_layout: Mapping[str, tuple],
               pads: Mapping[str, PadRoom], cells: Mapping[str, PadCell] | None = None,
               tall: bool = False, item_sizes: Mapping | None = None,
               item_forms: Mapping | None = None,
               queue_rooms: Mapping[str, tuple[float, float]] | None = None,
               loading: Mapping[str, str] | None = None,
               load_count: Callable[[int, str], int] | None = None,
               hidden: Collection[str] = (),
               cell_at: Mapping[str, tuple[float, float, float]] | None = None) -> int:
    """The items one 3D-view frame of *state* would draw, without building it (D1506's
    pre-count, checkpoint I1): per drawn block with a queue row, its seated waiters plus the pad
    items `_pad_grid` lays out (a Compact pad's capacity at most, a Tall one's whole queue, none
    without a cell or a room), every part on a belt (`state["belts"]`, drawn uncapped) and every
    token in transit, every service row (`_service_row`, uncapped) and every held carrier (a deck
    load, the carrier a robot loads: `_held_carriers`; final review M5); with *load_count*
    (`(eid, type) -> boxes`, at least the boxes `view3d.origin_boxes` draws) also the load boxes
    of those items. Arguments as `build_frame`'s. Each entity is read once to find the service
    rows; past that no waiting id is scanned past what draws, except on a live run (`cells`
    None), whose per-frame rule reads the waiting types. An upper bound of the
    tokens a frame draws (a belt part its belt does not place draws in a row instead, counted
    once), held to real frames of every bundled model by the pad sweep. It matches
    `build_frame` only for `max_tokens=None` (the 3D view, D1505): under a cap a frame draws
    fewer items than this counts (re-review N3). The items of the *hidden* blocks (a hidden user
    layer's, D1515) are not drawn, so not counted: a row's block as `TokenRow.block` names it.
    *cell_at* (`cell_overrides`, D1517) sets a live run's cells as `build_frame`'s; a loaded run's
    `cells` carry it already (`run_pad_cells`)."""
    info = _type_info(item_sizes or {}, item_forms or {})
    hidden = set(hidden)
    drawn = (set(scene.footprints) | {row.name for row in scene.assets}) - hidden
    entities = state.get("entities") or {}
    belts = state.get("belts") or {}
    on_belt = {part[0] for parts in belts.values() for part in parts}
    counted: list[int] = list(dict.fromkeys(part[0] for name, parts in belts.items()
                                            if not row_hidden(name, hidden) for part in parts))
    decked, loaded = _held_carriers(scene, state, on_belt, info, loading)
    held = {row[0] for row in decked} | {eid for eid, _block in loaded}
    counted += [row[0] for row in decked if not row_hidden(row[1], hidden)]
    counted += [eid for eid, block in loaded if not row_hidden(block, hidden)]
    rooms = queue_rooms or {}
    queues = state.get("queues") or {}
    waiting_ids = {e for ids in queues.values() for e in ids}
    occupants: dict[str, list[int]] = {}
    for eid, (block, _e_type) in entities.items():
        if eid not in on_belt and eid not in held and eid not in waiting_ids:
            occupants.setdefault(block, []).append(eid)
    for block, serving in occupants.items():
        if queue_layout.get(block) is not None and block in drawn:
            depth_in = rooms.get(block, (math.inf, math.inf))[1]
            counted += _service_row(serving, entities, info, depth_in, capped=False)[0]
    for block, ids in queues.items():
        layout = queue_layout.get(block)
        ids = [e for e in ids if e not in on_belt and e not in held]
        if layout is None or block not in drawn or not ids:
            continue
        seats = min(len(ids), len(layout[4]) if len(layout) > 4 else 0)
        counted += ids[:seats]
        if cells is None:
            slot_w, slot_d, _top, _disc, pack, limit, layers = _frame_cell(
                [entities.get(e, ("", ""))[1] for e in ids[seats:]], info, (cell_at or {}).get(block))
        elif block in cells:
            slot_w, slot_d, _h, pack, limit, layers = cells[block]
        else:
            continue
        spot = pads.get(block) or PadRoom(QUEUE_SPACING_M, 0.0, 0.0)
        count = _pad_grid(spot, pack, slot_w, slot_d, limit, layers, len(ids) - seats, tall)[3]
        counted += ids[seats:seats + count]
    transit = state.get("in_transit") or {}
    counted += [eid for eid in transit if eid not in entities
                or not row_hidden(entities[eid][0], hidden)]     # D1514: its current block
    if not load_count:
        return len(counted)
    types = {eid: entry[3] for eid, entry in transit.items()}
    return len(counted) + sum(load_count(eid, types.get(eid) or entities.get(eid, ("", ""))[1])
                              for eid in counted)


def build_frame(state: dict, *, scene: Scene3D, network=None,
                places: dict[str, tuple[float, float]] | None = None,
                link_points=None,
                asset_states: dict[str, str] | None = None,
                fills: dict[str, tuple[str, float, float]] | None = None,
                queue_layout: dict[str, tuple[float, float, float, float]] | None = None,
                fleet_lengths: dict[str, float] | None = None,
                gantry_fleets: frozenset[str] = frozenset(),
                crane_fleets: frozenset[str] = frozenset(),
                belt_points: dict[int, tuple[float, ...]] | None = None,
                deck_points: Mapping[str, tuple[float, float]] | None = None,
                loading: dict[str, str] | None = None,
                item_sizes: Mapping[str, tuple[float, float, float]] | None = None,
                item_forms: Mapping[str, str] | None = None,
                queue_rooms: Mapping[str, tuple[float, float]] | None = None,
                pads: Mapping[str, PadRoom] | None = None,
                capacities: Mapping[str, int] | None = None,
                load_height: Callable[[int], float] | None = None,
                cells: Mapping[str, PadCell] | None = None,
                tall: bool = False,
                count_at: Mapping[str, tuple[float, float, float]] | None = None,
                label_clear: Mapping[str, Sequence] | None = None,
                label_room: Mapping[str, Sequence] | None = None,
                max_tokens: int | None = MAX_TOKENS,
                hidden: Collection[str] = (), items: bool = True,
                cell_at: Mapping[str, tuple[float, float, float]] | None = None,
                flow_points: Mapping[int, tuple] | None = None,
                parks: Mapping[str, tuple[float, float, float]] | None = None,
                padless: Collection[str] = (),
                agent_looks: Mapping[str, Mapping] | None = None,
                agent_lives: Mapping[tuple, int] | None = None,
                agent_memo: dict | None = None) -> FrameState:
    """One `Timeline.state_at(t)` dict turned into draw rows (D88).

    Nothing here reads the document or the player: the caller passes the maps
    it already built -- `asset_states` (instance block -> picture state for
    this frame, `TracePlayer.asset_states`, shared with the 2D canvas), `fills`
    (flattened level name -> (block, capacity, minimum)), `queue_layout`
    (block -> `queue_anchor(...)`) and `fleet_lengths` (fleet -> `length_m`); a fleet in `gantry_fleets` keeps yaw 0 (#652).
    `belt_points` (entity id -> plan point, `beltpose.belt_points`) places the parts on a
    belt along it, as the floor plan does; a belt it does not place keeps the queue row.
    `loading` ({robot BATCH: carrier type}) draws the carrier being loaded there
    (`loading_carrier`) at the block's own place, turned with it, where the robot places its
    boxes; the other carriers and the boxes queue beside it as usual.
    A `belt_points` value may carry a heading as a third item; with it, a part whose type is in
    `item_sizes` ({TYPE: (l, w, h) m}, `itemforms.item_forms`) becomes a box row (`size`, belt
    yaw), as does the loading carrier (`size`, its block's yaw), a load on a transfer's deck (the
    deck's centre, or its plan point in `deck_points` (`belt_poses(decks=)`), yaw and top) and a part riding a link with no network path (along its way, its
    height blended from the source's ride height to the target's; #2061). Queue and service rows
    and a vehicle's hop draw a sized item as a box too (D1456): a row's slot is the item's length plus
    `QUEUE_BOX_GAP_M` (a disc or a person keeps `QUEUE_SPACING_M`), see `row_offsets`; a person
    (`item_forms`, {TYPE: form}) faces the block, any other form turns along the row, a seat's
    facing wins, and a seated carton or pallet sits at `SEAT_CUSHION_M`. A belt row stands on the belt
    `state["belts"]` puts it on.
    `queue_rooms` (`{block: (room out, depth in)}`, the function of that name, once per scene)
    bounds a boxed service row by its own footprint's depth (#2073); its first element always
    draws, centred on the footprint when it is longer than the footprint is deep, and the waiting
    items start past it (#2074).
    With `pads` (`pad_rooms`, once per scene) the waiting items after the seats sit on each
    block's compact pad (D1495-D1498): an item's slot comes from its rank (`_pad_slot`), across
    the edge, then outward rows, then layers, by the pack rule of the forms waiting; under a
    `max_tokens` cap the pad reads at most `PAD_MAX_DRAWN` ids, and one `PadRow` per block states the full count, with
    its `capacities` entry. `load_height(eid)` (None: no item carries a load), the top of a
    carrier's load above the carrier's top, lifts a layer over the tallest one of the drawn ids.
    With `cells` (`run_pad_cells`, once per loaded run) a pad takes its block's fixed cell, so a
    larger arrival never respaces it (D1503); a block with no cell draws no pad items and its
    `PadRow` states the count with length 0. Without `cells` the slot, pack and limits come from
    the ids the frame scans (D1497, films and old callers), and *cell_at* (`cell_overrides`,
    D1517) replaces a block's slot and layer height there; `run_pad_cells` puts it in `cells`. `tall` (the model's queue display,
    D1504) lifts the layer limit of a pack that stacks: the queue grows as a tower on its cell.
    `max_tokens=None` (the 3D view, D1505) draws every token and every waiting item.
    Each `PadRow` places its count label (D1507) by `_label_place` (past its outer edge, the
    viewer side; else the middle of its anchor gap, unless the gap holds a service reserve or a
    belt apron; else raised over the anchor), moved by the block's `count_at` entry (`count_offsets`); a place that
    meets the block's own drawn mesh (`label_clear`, `own_mesh_corners`) or, with `label_room`
    (`label_obstacles`), another block's shape or pad room is skipped for the next (D1510).
    A pad starts at its room's `start`, which holds the service shift (D1496). Each pad's next-out item is kept under `max_tokens` before any
    other token. Without `pads` the waiting row is the plain D1457 row, uncut (films keep it).

    `link_points(src, dst, branch, progress, half) -> (x, y)` places an entity on a
    plain logic link (*half*: half a sized item's length, else 0, so a belt's end can hold its
    centre as the belt does, #2123); without one, or when it gives None, the entity slides
    straight between the two blocks' places.

    *agent_looks* (`agent_looks`, once per scene) gives each agent row of a population with a
    `look_3d` its mesh, altitude and scale (`agent_pose`), and `state["agent_yaw"]` its yaw (D2147);
    an agent whose type never moves gets a turn and size of its own (`agent_variation`, D2148).
    *agent_memo* is a dict kept from frame to frame under one *agent_looks*: an agent that has not
    changed keeps its row object, so a standing forest is neither built nor compared again (#2430).
    *agent_lives* (`frames3d.AgentLives.at`) gives each its `life`.

    *hidden* blocks (a hidden user layer's, D1513) get no row, pad or token, and with *items*
    False (the `items` layer hidden) no token, vehicle or agent is built and the pads are laid
    out without their items: what is built is what is drawn and what `draw_count` counts, so a
    hidden layer never builds an unguarded frame (checkpoint I1). Their states and fills stay.

    *padless* blocks (`padless_blocks`, D2087) draw no pad, count label or waiting row, seats
    included; their service row and their tokens in transit still draw.

    `flow_points` (`flow3d.FlowScene.points`, D1800) are the items a FLOWBELT holds, `{entity
    id: (x, z, yaw, y, block, pose)}` in world metres: each is a `flow` row there, not in its
    block's queue, a sized one turned *yaw*, a carrier with its fill state as its *pose*.
    """
    places = places or {}
    queue_layout = queue_layout or {}
    fleet_lengths = fleet_lengths or {}
    # Every drawn block, a plain tile as much as a mesh, holds its tokens (D1349).
    drawn = set(scene.footprints) | {row.name for row in scene.assets}
    rowed = drawn - set(hidden)         # the blocks whose rows and pads are built
    belts = ride_tops(scene)        # a part rides on top of its belt
    connectors = {(row.source, row.target): row for row in scene.connectors}
    frame = FrameState()
    uncapped = max_tokens is None
    room = math.inf if uncapped else max(0, int(max_tokens))
    kept = 0            # tokens held back for each pad's next-out item (D1497)

    def add(token: TokenRow, next_out: bool = False) -> None:
        nonlocal room, kept
        if next_out and kept > 0:
            kept -= 1
            frame.tokens.append(token)
            return
        if room <= 0:
            frame.dropped_tokens += 1
            return
        room -= 1
        frame.tokens.append(token)

    sizes = {} if item_sizes is None else item_sizes
    forms = {} if item_forms is None else item_forms
    rooms = queue_rooms or {}
    info = _type_info(sizes, forms)

    decks: dict = {}

    def deck_at(block):
        """`_deck_of`, probed only for a block with kit boxes, once per block per frame."""
        if block not in scene.kit_boxes:
            return None
        if block not in decks:
            decks[block] = _deck_of(scene, block)
        return decks[block]

    def transit_point(src, dst, progress, path, branch, half=0.0):
        point = None
        if network is not None and path:
            on_net = [n for n in path if network.has(n)]
            if on_net:
                from nagasim.core.network import point_on_path

                point = point_on_path(network, on_net, progress)
        if point is None and link_points is not None:
            point = link_points(src, dst, branch, progress, half)
        if point is None:
            a, b = places.get(src), places.get(dst)
            if a is None or b is None:
                return None     # the trace names a block this model cannot place
            f = max(0.0, min(1.0, float(progress)))
            point = (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)
        return point

    queues = state.get("queues") or {}
    entities = state.get("entities") or {}
    on_belts = belt_points or {}
    flowing = flow_points or {}
    # A flow item is drawn where its belt or cup has it: out of every queue, as a belt's (D1800).
    off_queue = {**flowing, **on_belts} if flowing else on_belts
    # The deck loads and the carriers being loaded are found before any token is added: they
    # hold no queue place, and the pads below must know their waiting items before the transit
    # tokens take the cap (D1497). Their tokens are still added in the order they always were.
    decked, loaded = _held_carriers(scene, state, off_queue, info, loading)
    occupants: dict[str, list[int]] = {}
    for eid, (block, _e_type) in entities.items():
        if eid not in off_queue:
            occupants.setdefault(block, []).append(eid)
    # Under vehicle spacing a vehicle's leg is one segment of the load's route, so path and
    # progress no longer match; the unit the load holds (#1470) says it rides all the same.
    movers_now = state.get("movers") or {}
    # Only a unit carrying a load counts, driving it ("loaded") or picking it up or setting it
    # down ("handling", #2205): an aircraft also holds its pushback tug (D1721), which drove
    # there empty and stays where it was called, and the aircraft is drawn as itself.
    # A unit whose rides are traced (`aboard`, D1959) says its parts one by one instead: on a tour
    # the part that seized it may be its last pick-up, still waiting (`frames3d._loaded`'s rule).
    aboard_now = state.get("aboard") or {}
    riders = {eid for key, eid in (state.get("carriers") or {}).items()
              if key in movers_now and key not in aboard_now
              and movers_now[key][2] in ("loaded", "handling")}
    # D1959: every part riding a vehicle (a tour's too), which the vehicle's row draws.
    riders.update(eid for held in aboard_now.values() for eid in held)
    # #2360: a stacker crane (`crane_fleets`, motion "crane") that is on its way empty to the load it
    # holds, in its own aisle block `<block>/<fleet>`: the load waits for the crane, which draws it from
    # the pick-up on, so its block's service row skips it as it does a rider.
    awaited = {eid for (fleet, unit), eid in (state.get("carriers") or {}).items()
               if fleet in crane_fleets and (fleet, unit) in movers_now and (fleet, unit) not in aboard_now
               and movers_now[fleet, unit][2] == "empty"
               and entities.get(eid, ("", ""))[0] == fleet.partition("/")[0]}

    # #2344: a load a mover holds is drawn by the mover's mesh, so its block's service row skips it.
    # Drawn already: no queue or service row of their block.
    held = {row[0] for row in decked} | {eid for eid, _block in loaded}

    def boxed(ids) -> bool:
        return _boxed(ids, entities, info)

    def service_shift(block, waiting) -> float:
        """How far *block*'s waiting items move out past their usual start (#2074), once per block.

        A boxed service row's first element longer than the footprint is deep sits centred on it
        (checkpoint 1's M1), so it reaches `slot / 2 - depth / 2` past the anchor; the waiting row,
        discs and people too, starts beyond that rather than under a 12 m container."""
        depth = rooms.get(block, (math.inf, math.inf))[1]
        if not math.isfinite(depth):
            return 0.0
        waiting_set = set(waiting)
        serving = [e for e in occupants.get(block, []) if e not in waiting_set and e not in held
                   and e not in riders and e not in awaited]
        if not serving or not boxed(serving[:QUEUE_MAX_DRAWN]):
            return 0.0
        return service_reserve(info(entities.get(serving[0], ("", ""))[1])[1], depth)

    def pad(block, layout, waiting) -> tuple[PadRow, list[TokenRow]]:
        """*block*'s `PadRow` and its drawn items, rank 0 first (D1495-D1498)."""
        ax, az, sx, sz = (float(v) for v in layout[:4])
        norm = math.hypot(sx, sz) or 1.0
        ux, uz = sx / norm, sz / norm
        seats = len(layout[4]) if len(layout) > 4 else 0
        scanned = waiting[seats:] if uncapped else waiting[seats:seats + PAD_MAX_DRAWN]
        cell = None if cells is None else cells.get(block)
        disc = False
        if cells is None:
            # Without cells the slot, pack and limits come from every id scanned (D1497).
            types = [entities.get(e, ("", ""))[1] for e in scanned]
            slot_w, slot_d, top, disc, pack, limit, layers = _frame_cell(
                types, info, (cell_at or {}).get(block))
        elif cell is None:
            # D1503: nothing waits here in the run (or not this run's types): no pad, the count only.
            scanned, types = [], []
            slot_w, slot_d, top, pack, limit, layers = 0.0, 0.0, 0.0, "layers", 0, 1
        else:
            # The disc layer height is in `cell.h` already, so `disc` stays False here.
            slot_w, slot_d, top, pack, limit, layers = cell
        spot = pads.get(block) or PadRoom(QUEUE_SPACING_M, 0.0, 0.0)
        # The service shift is in the room's start, reserved per scene (D1496), so the pad
        # never hops when a long item enters or leaves service (final review I5).
        start = spot.start
        cols, rows, layers, count = _pad_grid(spot, pack, slot_w, slot_d, limit, layers,
                                              len(scanned), tall)
        if cell is not None and items:
            # Checkpoint M8: with a fixed cell only the drawn ids are read, not the whole queue.
            types = [entities.get(e, ("", ""))[1] for e in scanned[:count]]
        # The layer height moves no slot count, so the load is asked for the drawn ids only: an
        # undrawn carrier far down the queue neither costs a load build nor lifts the layers (I5).
        load = 0.0
        if load_height is not None and pack == "layers" and count and items:
            load = max(load_height(e) for e in scanned[:count])
        # A layer clears the tallest item plus the tallest load above its carrier's top (D1498).
        layer_h = max(top + load, PAD_DISC_LAYER_M if disc else 0.0)
        along_yaw, facing = _heading_yaw(0, 0, sx, sz), _heading_yaw(0, 0, -sx, -sz)
        vx, vz = -uz, ux
        tokens = []
        for k in range(count if items else 0):
            along, out, y = _pad_slot(k, cols, rows, slot_w, slot_d, layer_h, start)
            size, _slot, _person, _cushioned, fronted, _form = info(types[k])
            tokens.append(TokenRow(id=scanned[k], e_type=types[k], x=ax + ux * out + vx * along,
                                  z=az + uz * out + vz * along, kind="queue",
                                  yaw=None if size is None else (facing if fronted else along_yaw),
                                  size=size, y=y, pale=k > 0 or seats > 0, block=block))
        length, depth, x, z, height = 0.0, 0.0, ax, az, 0.0
        if rows:
            length, depth = cols * slot_w, rows * slot_d
            x, z = ax + ux * (start + depth / 2), az + uz * (start + depth / 2)
            height = math.ceil(count / (cols * rows)) * layer_h
        yaw = _heading_yaw(0, 0, ux, uz)
        dx, dz, lift = (count_at or {}).get(block, (0.0, 0.0, 0.0))
        meshes = (label_clear or {}).get(block) or ()
        foreign = None if label_room is None else label_room.get(block, ())
        # M4: the label's place reads the cell's grid as if one item were on the pad, so a queue
        # that is all seated keeps the floor sign it has with one more waiting.
        at_cols, at_rows = (_pad_grid(spot, pack, slot_w, slot_d, limit, layers, 1, tall)[:2]
                            if slot_w > 0 and slot_d > 0 else (0, 0))
        outward, size, raised = _label_place(spot, start, at_rows * slot_d, at_cols * slot_w,
                                             own=(ax, az, ux, uz, meshes), foreign=foreign)
        lift += PAD_LABEL_RAISE_M if raised else 0.0
        outward += dz
        return PadRow(block=block, x=x, z=z, yaw=0.0 if yaw is None else yaw, length=length,
                      depth=depth, height=height, count=len(queues[block]), drawn=count,
                      capacity=(capacities or {}).get(block), pack=pack,
                      slot=(slot_w, slot_d, layer_h),
                      label_at=(ax + ux * outward + vx * dx, lift, az + uz * outward + vz * dx),
                      label_size=size), tokens

    # D1715: a prop at a block whose mesh has a `park` slot (an aircraft on its stand) is drawn
    # there, at the slot's heading, not in the block's rows; the first one only, the rest queue.
    for block, (px, pz, pyaw) in sorted((parks or {}).items()) if items else ():
        if block not in rowed:
            continue
        ids = [e for e in occupants.get(block, []) if e not in held and info(entities[e][1])[5] == "prop"]
        if ids:
            add(TokenRow(id=ids[0], e_type=entities[ids[0]][1], x=px, z=pz, kind="service", yaw=pyaw,
                         size=info(entities[ids[0]][1])[0], block=block))
            held.add(ids[0])
    # The waiting items of every block, once per frame. With `pads`, each block's pad is laid out
    # here, and one token of the cap is held back per pad that draws, for its next-out item.
    waitings = {block: [eid for eid in ids if eid not in off_queue and eid not in held]
                for block, ids in queues.items() if block in rowed}
    pad_rows: dict[str, tuple] = {}
    if pads is not None:
        for block in sorted(waitings):
            layout = queue_layout.get(block)
            if layout is not None and block in rowed and waitings[block] and block not in padless:
                pad_rows[block] = pad(block, layout, waitings[block])
        frame.pads = [row for row, _items in pad_rows.values()]
        kept = min(room, sum(1 for _row, tokens in pad_rows.values() if tokens))
        room -= kept

    # #2075: a load on a vehicle's hop is where its vehicle is, and the vehicle's mesh already
    # shows a load, so it draws no row of its own (lifting it onto the vehicle would need a carry
    # height per fleet mesh). A hop with no mover there, such as a person walking, keeps its row.
    carried: dict = {}
    for path_, progress_, _mover_state in (state.get("movers") or {}).values():
        carried.setdefault(tuple(path_), []).append(float(progress_))
    for entity_id, entry in ((state.get("in_transit") or {}).items() if items else ()):
        src, dst, progress, e_type, path, branch = entry
        at = entities[entity_id][0] if entity_id in entities else None
        if row_hidden(at, hidden):
            continue                    # D1514: a transit token is its current block's
        if path and (entity_id in riders
                     or any(abs(float(progress) - p) < 1e-6 for p in carried.get(tuple(path), ()))):
            continue
        size, yaw, y = info(e_type)[0], None, 0.0
        half = size[0] / 2.0 if size is not None else 0.0
        point = transit_point(src, dst, progress, path, branch, half)
        if point is None:
            continue
        if size is not None:
            # #2061: a sized part riding a link (an area link's belts are not drawn) stays a
            # box between two belts, turned along its way (a step on, or back at the end) and
            # going from one end's top to the other's, so it does not drop to the floor. A
            # hop with no vehicle (a person walking a network path) stands on the floor (D1456).
            f = max(0.0, min(1.0, float(progress)))
            if not path:
                y = belts.get(src, 0.0) + (belts.get(dst, 0.0) - belts.get(src, 0.0)) * f
            on = transit_point(src, dst, min(float(progress) + 0.01, 1.0), path, branch, half)
            yaw = _heading_yaw(float(point[0]), float(point[1]), float(on[0]), float(on[1]))
            if yaw is None:
                back = transit_point(src, dst, max(float(progress) - 0.01, 0.0), path, branch, half)
                yaw = _heading_yaw(float(back[0]), float(back[1]), float(point[0]), float(point[1]))
            yaw = 0.0 if yaw is None else yaw
            if path and parks:
                # D1715: a hop that leaves a park slot backwards is a push back, tail first. The
                # slot is found by place: a push may be the hop out of the stand into the flow
                # after it (D1721), whose block is not the stand.
                first = transit_point(src, dst, 0.0, path, branch, half)
                park = next((p for p in parks.values()
                             if math.hypot(first[0] - p[0], first[1] - p[1]) < 1.0), None)
                if park is not None and math.cos(math.radians(yaw - park[2])) < 0.0:
                    yaw = park[2]
        if path and network is not None and getattr(network, "heights", None):
            from nagasim.core.network import height_on_path

            y = height_on_path(network, [n for n in path if network.has(n)], float(progress))
        on = connectors.get((src, dst)) if not path else None
        if on is not None:
            # D1709: on a timed link the part goes down a riser, along the slab's top and up
            # the next riser at one speed, sized or not.
            px_, y, pz_ = connector_point(
                on, float(progress), transit_point(src, dst, 0.0, path, branch, half),
                transit_point(src, dst, 1.0, path, branch, half), half)
            point = (px_, pz_)
        add(TokenRow(id=entity_id, e_type=e_type, x=float(point[0]), z=float(point[1]),
                     kind="transit", size=size, yaw=yaw, y=y, block=at))

    # The belt each part is on: a part its belt holds at the end until the next block takes it
    # (D78) is already in that block, but stands on this belt's top.
    belt_of = {part[0]: name for name, parts in (state.get("belts") or {}).items() for part in parts}
    for eid, point in (on_belts.items() if items else ()):
        # A part rides on the belt's top where the belt is drawn as one (spec, "Belt").
        block, e_type = entities.get(eid, ("", ""))
        ride = belt_of.get(eid, block)
        if row_hidden(ride, hidden):
            continue
        size = info(e_type)[0] if len(point) > 2 else None
        add(TokenRow(id=eid, e_type=e_type, x=float(point[0]), z=float(point[1]), kind="belt",
                     y=belts.get(ride, 0.0), size=size,
                     yaw=None if size is None else yaw_of(point[2]), block=ride or None))
    for eid, (x, z, yaw, y, block, pose) in (flowing.items() if items else ()):
        if row_hidden(block, hidden):
            continue
        e_type = entities.get(eid, ("", ""))[1]
        size = info(e_type)[0]
        add(TokenRow(id=eid, e_type=e_type, x=float(x), z=float(z), kind="flow", y=float(y),
                     size=size, yaw=None if size is None else float(yaw), block=block,
                     pose=pose))
    for eid, block, e_type, deck, size in (decked if items else ()):
        if row_hidden(block, hidden):
            continue
        # #2061: a sized load on a transfer's deck (it writes no belt stage) is a box on the
        # deck, at its centre and heading, not a service disc between its two belts.
        # D2155 (#2069): set back while the load before it is still leaving the deck.
        at = (deck_points or {}).get(block)
        x, z = (deck.x, deck.z) if at is None else to_world(*at)[::2]
        add(TokenRow(id=eid, e_type=e_type, x=x, z=z, kind="belt",
                     y=scene.ride_heights.get(block, deck.height), size=size, yaw=deck.yaw,
                     block=block))
    for eid, block in (loaded if items else ()):
        if row_hidden(block, hidden):
            continue
        x, z, yaw = scene.places[block]
        add(TokenRow(id=eid, e_type=entities[eid][1], x=x, z=z, kind="service", yaw=yaw,
                     size=info(entities[eid][1])[0], block=block))

    for block in sorted(set(queues) | set(occupants)):
        layout = queue_layout.get(block)
        if layout is None or block not in rowed or not items:
            continue
        ax, az, sx, sz = layout[:4]
        seats = layout[4] if len(layout) > 4 else ()
        waiting = waitings.get(block, [])
        waiting_set = set(waiting)
        serving = [eid for eid in occupants.get(block, [])
                   if eid not in waiting_set and eid not in held and eid not in riders
                   and eid not in awaited]
        if block in padless:
            waiting = []        # D2087: still kept out of the service row above
        # Waiting walks OUT from the edge, in service walks IN over the
        # footprint: a part being worked on sits on the machine, not in the row.
        # Seats first (D1057): waiting entity i takes seat i, the rest continue the row from
        # its first place, as `animation.seat_point` does on the canvas.
        scale = seat_scale([s[:2] for s in seats], 2 * TOKEN_RADIUS_M) if waiting and seats else 1.0
        # The row's yaw, once per block (I2): a form with a front (a person, a vehicle, a prop)
        # faces the block while it waits and faces out of it in service, so a van is backed in;
        # any other form turns along the step, and a service row walks the other way.
        yaws: list = []          # (along, facing), filled by the first sized element
        depth_in = rooms.get(block, (math.inf, math.inf))[1]

        def drawn_row(ids, limit=None):
            """The row's elements, their centre offsets (`row_offsets`, once per block) and slots."""
            ids = ids[:QUEUE_MAX_DRAWN]
            slots = [info(entities.get(e, ("", ""))[1])[1] for e in ids]
            offsets = row_offsets(slots, limit)
            return ids[:len(offsets)], offsets, slots

        def row_token(eid, offset, sign, kind, seat_at=None, pale=False):
            e_type = entities.get(eid, ("", ""))[1]
            size, _slot, _person, cushioned, faces_block, _form = info(e_type)
            if seat_at is not None:
                x, z, yaw = seat_at
            else:
                x, z = ax + sign * sx * offset, az + sign * sz * offset
                yaw = None
            y = 0.0
            if size is not None:
                if yaw is None:
                    if not yaws:
                        yaws.extend((_heading_yaw(0, 0, sx, sz), _heading_yaw(0, 0, -sx, -sz)))
                    along, facing = yaws
                    yaw = ((facing if faces_block else along) if sign > 0
                           else (along if faces_block else facing))
                if seat_at is not None and cushioned:
                    y = SEAT_CUSHION_M
            add(TokenRow(id=eid, e_type=e_type, x=x, z=z, kind=kind, yaw=yaw, size=size, y=y,
                         seat=(1.0 if size is not None else scale) if seat_at is not None else 0.0,
                         pale=pale, block=block))

        # With pads, the next one out is the item on seat 0: it keeps full colour, and the other
        # seats and the whole pad are pale (D1499, Matteo 2026-11-26). Films keep no pale items.
        for k, (eid, seat) in enumerate(zip(waiting, seats)):
            row_token(eid, 0.0, 1.0, "queue", seat_at=tuple(seat[:3]), pale=pads is not None and k > 0)
        if pads is not None:
            for k, token in enumerate(pad_rows[block][1] if block in pad_rows else ()):
                add(token, next_out=k == 0)
        else:
            # D1495: without pads (films, USD) the plain D1457 row, past the service shift, uncut.
            ids, offsets, _slots = drawn_row(waiting[len(seats):])
            shift = service_shift(block, waiting) if sizes else 0.0
            for eid, offset in zip(ids, offsets):
                row_token(eid, offset + shift, 1.0, "queue")
        # Uncapped (the 3D view) the whole service row draws (Matteo: nothing capped).
        ids, offsets, _slots = _service_row(serving, entities, info, depth_in, capped=not uncapped)
        for eid, offset in zip(ids, offsets):
            row_token(eid, offset, -1.0, "service")

    if network is not None and items:
        from nagasim.core.network import point_on_path
        from nagasim.core.spacing import lane_shift

        lanes = state.get("lanes") or {}
        for (fleet, unit), (path, progress, mover_state) in (state.get("movers") or {}).items():
            on_net = [n for n in path if network.has(n)]
            if not on_net:
                continue
            x, z = point_on_path(network, on_net, progress)
            ahead = point_on_path(network, on_net, min(progress + 0.01, 1.0))
            if (fleet, unit) in lanes:          # D1742: its lane of a two-lane segment
                dx, dz = lane_shift(network, on_net, progress, lanes[fleet, unit])
                x, z, ahead = x + dx, z + dz, (ahead[0] + dx, ahead[1] + dz)
            yaw = None if fleet in gantry_fleets else _heading_yaw(x, z, ahead[0], ahead[1])
            if yaw is None and fleet not in gantry_fleets:     # parked at the end: keep the heading it arrived with
                back = point_on_path(network, on_net, max(progress - 0.01, 0.0))
                yaw = _heading_yaw(back[0], back[1], x, z)
            frame.movers.append(MoverRow(
                fleet=fleet, unit=unit, x=x, z=z, yaw=0.0 if yaw is None else yaw,
                state=mover_state,
                length_m=float(fleet_lengths.get(fleet) or MOVER_LENGTH_M)))

    agent_yaw = state.get("agent_yaw") or {}
    poses: dict[tuple, AgentPose] = {}      # many agents share a (population, state)
    for (pop, index), (x, z, agent_state, category) in ((state.get("agents") or {}).items()
                                                        if items else ()):
        turned = float(agent_yaw.get((pop, index), 0.0))
        life = (agent_lives or {}).get((pop, index), 0)
        seen = (x, z, agent_state, category, turned, life)
        if agent_memo is not None:
            kept = agent_memo.get((pop, index))
            if kept is not None and kept[0] == seen:
                frame.agents.append(kept[1])
                continue
        # PHASE6 A2: a color_by category shares the state -> colour dict (2D's
        # own simplification, see AnimationPlayer._build_agent_colors), so the
        # 3D renderer needs no change -- just which name it is handed here.
        # D2147: the look's mesh and altitude follow the statechart state, never the category.
        look = (agent_looks or {}).get(pop)
        pose = poses.get((pop, agent_state))
        if pose is None:
            pose = poses[(pop, agent_state)] = agent_pose(look, agent_state)
        yaw, scale = turned, pose.scale
        if pose.asset and look.get("_still"):
            turn, size = agent_variation(index)
            yaw, scale = yaw + turn, scale * size
        frame.agents.append(AgentRow(population=pop, index=index, x=float(x), z=float(z),
                                     state=category or agent_state, y=pose.altitude,
                                     yaw=yaw, asset=pose.asset, scale=scale, tint=pose.tint,
                                     effect=pose.effect, life=life))
        if agent_memo is not None:
            agent_memo[pop, index] = (seen, frame.agents[-1])

    frame.states = {block: s for block, s in (asset_states or {}).items() if block in drawn}

    for level, value in (state.get("levels") or {}).items():
        entry = (fills or {}).get(level)
        if entry is None or value is None:
            continue
        block, capacity, _minimum = entry
        if block in drawn and capacity:
            frame.fills[block] = float(value) / float(capacity)

    return frame


def _deck_of(scene: Scene3D, block: str) -> BeltRow | None:
    """The deck box of a CONVEYOR_TRANSFER drawn as its kit (`_kit_item`), else None."""
    return next((box for box in scene.kit_boxes.get(block, ()) if box.name.endswith("#deck")), None)


def deck_loads(scene: Scene3D, state: dict, sizes: dict) -> dict[str, tuple[float, float, float, float]]:
    """`{transfer block: (x, y, half length, half width)}` in plan metres for `beltpose.belt_poses`
    (D1460): the load `build_frame` draws on each deck, so the feeding belt's parts are drawn
    behind its tail. It is the first entity, in state order, in a block with a deck, on no belt
    and of a sized type."""
    out: dict[str, tuple[float, float, float, float]] = {}
    if not sizes or not scene.kit_boxes:
        return out
    on_belts = {part[0] for parts in (state.get("belts") or {}).values() for part in parts}
    for eid, (block, e_type) in (state.get("entities") or {}).items():
        if block in out or eid in on_belts or block not in scene.kit_boxes:
            continue
        size = sizes.get(str(e_type).upper())
        deck = _deck_of(scene, block) if size is not None else None
        if deck is not None:
            x, y = from_world(deck.x, deck.z)
            out[block] = (x, y, size[0] / 2.0, size[1] / 2.0)
    return out


def loading_carrier(state: dict, block: str, carrier_type: str) -> int | None:
    """The carrier a robot BATCH is loading at *state*: the first entity of *carrier_type* in
    the block, in queue order (a robot works one pallet place, which its carriers take in
    turn), else in entry order; None when there is none."""
    entities = state.get("entities") or {}
    wanted = str(carrier_type).upper()
    order = list((state.get("queues") or {}).get(block, [])) + list(entities)
    return next((eid for eid in order if entities.get(eid, ("", ""))[0] == block
                 and str(entities[eid][1]).upper() == wanted), None)


def loaded_count(state: dict, grouping, t: float, block: str, carrier_type: str) -> int:
    """How many items the carrier robot BATCH *block* is loading holds at *t*
    (`loading_carrier`, `Grouping.load`); 0 with no carrier there."""
    carrier = loading_carrier(state, block, carrier_type)
    return 0 if carrier is None else len(grouping.load(carrier, t))


def at_service_spots(movers: list, kinds: dict, stands: list) -> list:
    """Park the vehicles that are at a stand where the stand's mesh says they work (display only).

    `kinds` maps a fleet to its vehicle mesh name ("belt_loader"); `stands` is a list of
    `(AssetRow, service_spots)` where `service_spots` is the manifest's `{kind: [{x, z, yaw}]}` in
    the asset's own frame. A mover within `SERVICE_EASE_M` of a stand whose spots name its kind is
    drawn between where it is and its spot, all the way at the spot on the stand's centre node --
    so it eases in on arrival and out on departure. Units of one kind at one stand take the spots
    in order of (fleet, unit); the ones past the last spot stand in a second row. A mover of an
    unknown kind, or away from every stand, is returned as it is. The simulation is not touched."""
    if not stands:
        return movers
    present: dict[tuple, list] = {}
    for i, m in enumerate(movers):
        kind = kinds.get(m.fleet)
        if kind is None:
            continue
        near = [(math.hypot(m.x - row.x, m.z - row.z), n) for n, (row, spots) in enumerate(stands)
                if spots.get(kind)]
        if not near or min(near)[0] > SERVICE_EASE_M:
            continue
        present.setdefault((min(near)[1], kind), []).append(i)
    out = list(movers)
    for (n, kind), indices in present.items():
        row, spots = stands[n]
        spots = spots[kind]
        for rank, i in enumerate(sorted(indices, key=lambda k: (movers[k].fleet, movers[k].unit))):
            m = movers[i]
            spot = spots[rank % len(spots)]
            lx, lz = spot["x"], spot["z"] + math.copysign(SERVICE_ROW_M * (rank // len(spots)),
                                                          spot["z"] or 1.0)
            ox, oz = _rotate_y(lx, lz, row.yaw)
            k = 1.0 - min(1.0, math.hypot(m.x - row.x, m.z - row.z) / SERVICE_EASE_M)
            k = k * k * (3.0 - 2.0 * k)                 # smoothstep: no kink at either end
            turn = (row.yaw + spot["yaw"] - m.yaw + 180.0) % 360.0 - 180.0
            out[i] = replace(
                m, x=m.x + (row.x + ox - m.x) * k, z=m.z + (row.z + oz - m.z) * k,
                yaw=m.yaw + turn * k)
    return out


def hitch_tugs(movers: list, kinds: dict, stands: list, tokens, parks: dict,
               carriers: dict | None = None) -> list:
    """D1721: a pushback tug that an aircraft holds is drawn at that aircraft's nose gear while it
    is pushed back (display only).

    The engine leaves a held worker where it was called (the stand's centre node) while the
    aircraft moves, so the tug would stay behind. A mover of kind "pushback" (`kinds`), not idle,
    on a stand of `stands` (within half its larger side of its centre) and held by an aircraft
    (`carriers`, the timeline's `{(fleet, unit): entity id}`) that is a sized token in transit,
    near the stand and still headed as parked (a push is tail first, D1715), is drawn at the
    stand's pushback spot moved with the aircraft: the spot's offset from the park slot
    (`parks`) added to the aircraft's place. Any other mover is returned as it is."""
    if not stands or not parks or not carriers:
        return movers
    moving = {row.id: row for row in tokens if row.kind == "transit" and row.size is not None}
    if not moving:
        return movers
    out = list(movers)
    for i, m in enumerate(movers):
        if kinds.get(m.fleet) != "pushback" or m.state == "idle":
            continue
        plane = moving.get(carriers.get((m.fleet, m.unit)))
        if plane is None:
            continue
        for row, spots in stands:
            if not spots.get("pushback") or row.name not in parks \
                    or math.hypot(m.x - row.x, m.z - row.z) > max(row.w, row.d) / 2.0:
                continue            # not on this stand (its service spot may be well off-centre)
            px, pz, park_yaw = parks[row.name]
            if math.hypot(plane.x - row.x, plane.z - row.z) > max(row.w, row.d) \
                    or plane.yaw is None or math.cos(math.radians(plane.yaw - park_yaw)) < 0.999:
                continue            # away from the stand, or taxiing nose first: the push is over
            spot = spots["pushback"][0]
            sx, sz = _rotate_y(spot["x"], spot["z"], row.yaw)
            out[i] = replace(m, x=plane.x + row.x + sx - px, z=plane.z + row.z + sz - pz,
                             yaw=row.yaw + spot["yaw"])
            break
    return out


@dataclass(frozen=True)
class Leg:
    """A vehicle's place on its current leg (D1680, D1689): `room` metres come of `length`,
    `progress` the same as a fraction, `point(progress)` the leg's `(x, z)` there and `ends` its
    first and last node."""

    room: float
    length: float
    progress: float
    point: object
    ends: tuple


def _turned(a: float, b: float, f: float) -> float:
    """The yaw *f* of the way from *a* to *b*, the short way round."""
    return a + ((b - a + 180.0) % 360.0 - 180.0) * f


def _swing(room: float, length: float, back: float) -> float:
    """0 while a unit just set off stands ahead on its leg, 1 once it stands behind, smooth
    between: over `SPOT_SWING` set-backs of travel past the first, shortened on a short leg
    so a unit is behind by the leg's end (D1689)."""
    first = min(back, length / 3.0)
    last = min(first + SPOT_SWING * back, length)
    if room <= first or last <= first:
        return 0.0 if room <= first else 1.0
    f = min(1.0, (room - first) / (last - first))
    return f * f * (3.0 - 2.0 * f)


def _leg_offset(m, leg: Leg, back: float) -> tuple[float, float, float]:
    """(dx, dz, yaw) of a unit set *back* metres apart on its own leg (D1689): ahead on its
    way while it has just set off, behind on the leg once it has come further, the two blended
    by `_swing` round the side (half a turn at the set-back's radius), so it never passes
    through the unit it stands apart from. On the leg, not along the heading, so a set-back
    unit follows a corner the way the first one took it."""
    step = back / leg.length
    here = leg.point(leg.progress)

    def at(q: float, sign: float) -> tuple[float, float, float]:
        q = max(0.0, min(1.0, q))
        x, z = leg.point(q)
        nx, nz = leg.point(max(0.0, min(1.0, q + sign * 0.01)))
        yaw = _heading_yaw(x, z, nx, nz) if sign > 0 else _heading_yaw(nx, nz, x, z)
        return x - here[0], z - here[1], m.yaw if yaw is None else yaw

    s = _swing(leg.room, leg.length, back)
    ax, az, ayaw = at(leg.progress + step, 1.0)
    bx, bz, byaw = at(leg.progress - step, -1.0)
    sx, sz = _rotate_y(0.0, back * math.sin(math.pi * s), m.yaw)
    return ax + (bx - ax) * s + sx, az + (bz - az) * s + sz, _turned(ayaw, byaw, s)


def _joined(a, b, legs: dict | None):
    """Two units stand apart (D1680) when they share a point; with *legs* (D1689) only when
    they set off from one node and are as far along (one leg, or two sharing their start), or
    their legs meet at an end (one arriving where the other stands, or leaving it; a unit that
    never left its node has that node for both ends), so a unit only driving through a node
    another stands on is left as it is. The answer is False, or the node they meet at (True without *legs*)."""
    if legs is None:
        return math.hypot(a.x - b.x, a.z - b.z) < SPOT_SHARED_M
    la, lb = legs.get((a.fleet, a.unit)), legs.get((b.fleet, b.unit))
    if la is None or lb is None:
        return math.hypot(a.x - b.x, a.z - b.z) < SPOT_SHARED_M
    apart = math.hypot(a.x - b.x, a.z - b.z)
    reach = (a.length_m + b.length_m) / 2.0 + SPOT_GAP_M
    if apart >= reach:
        return False
    if (la.ends[0] == lb.ends[0] and la.length > 0.0 and lb.length > 0.0
            and abs(la.room - lb.room) < SPOT_SHARED_M):
        # Set off from one node together, as far along: one leg, or two that share their start
        # and part at a branch, where the set-back fades as they draw apart. Who leads is who
        # stood there first: at the start, or at the end once both stand there.
        return la.ends[1] if min(la.progress, lb.progress) >= 1.0 - 1e-9 else la.ends[0]
    # A unit parked on a node it never left has a leg of no length: that node is both its ends,
    # so one arriving there joins it (#2122 again otherwise).
    def near(node):
        x, z = la.point(0.0 if la.ends[0] == node else 1.0)
        return math.hypot(a.x - x, a.z - z), x, z

    # The shared end nearest them, so who is first is told at the one place they meet.
    for node in sorted(set(la.ends) & set(lb.ends), key=lambda n: (near(n)[0], str(n))):
        # Near that end, both of them: two units passing on legs between the same two nodes
        # are not standing apart.
        _d, x, z = near(node)
        if math.hypot(a.x - x, a.z - z) < reach and math.hypot(b.x - x, b.z - z) < reach:
            return node
    return False


def apart_on_one_spot(movers: list, room: dict | None = None, legs: dict | None = None,
                      arrived=None, placed=frozenset(), fixed=frozenset()) -> list:
    """D1680 (#2122): vehicles drawn on one spot, such as two units of a fleet sent on one leg
    at one time, stand in a column instead: in order of (fleet, unit) the first keeps its place
    and each next one stands the lengths ahead of it plus `SPOT_GAP_M` each from it. Without
    *legs* that is behind along its own heading, or ahead when *room* (`{(fleet, unit):
    metres}` come along its leg) is less than its set-back (a unit missing from *room* is set
    back), and only for units closer than `SPOT_SHARED_M`.

    With *legs* (`{(fleet, unit): Leg}`, D1689) the column moves without a jump, a pure
    function of the frame: a unit stands apart on its own leg (`_leg_offset`: ahead while it
    has just set off, then round the side to behind, following corners), and units whose legs
    meet at an end stand apart by a share that falls from whole on one point to none once they
    are a set-back apart (`_joined`), so one arriving stops behind the other and one left
    standing moves up behind the one driving off. *arrived(fleet, unit, node)* (the trace's time
    the unit reached, or will reach, the node the group meets at) puts the one there first ahead
    of a later one (one never seen there comes after), so the unit already standing keeps its
    place whatever its number. A unit in *placed* (on a charger bay or a service spot) has its
    own place and joins none. A unit in *fixed* (driving a spaced leg) joins but is never moved,
    so the one behind it moves up only as it drives off (#2148). Display only: the simulation is
    not touched."""
    room = room or {}
    parent = list(range(len(movers)))
    meets: dict[int, object] = {}       # a group's root -> the node its units meet at

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(movers)):
        for j in range(i + 1, len(movers)):
            if (movers[i].fleet, movers[i].unit) in placed or (movers[j].fleet, movers[j].unit) in placed:
                continue
            node = _joined(movers[i], movers[j], legs)
            if node is not False:
                ri, rj = root(i), root(j)
                parent[rj] = ri
                found = meets.pop(rj, None)
                if node is not True:
                    meets[ri] = node
                elif found is not None:
                    meets[ri] = found
    groups: dict[int, list[int]] = {}
    for i in range(len(movers)):
        groups.setdefault(root(i), []).append(i)
    out = list(movers)
    for key, group in groups.items():
        if len(group) < 2:
            continue
        back = 0.0
        node = meets.get(key)

        def first_there(k: int) -> tuple:
            m = movers[k]
            when = arrived(m.fleet, m.unit, node) if arrived is not None and node is not None else None
            return ((math.inf,) if when is None else tuple(when), m.fleet, m.unit)

        ranked = sorted(group, key=first_there)
        for ahead, i in zip(ranked, ranked[1:]):
            m, lead = movers[i], movers[ahead]
            step = (lead.length_m + m.length_m) / 2.0 + SPOT_GAP_M
            back += step
            if (m.fleet, m.unit) in fixed:
                continue
            leg = (legs or {}).get((m.fleet, m.unit))
            if legs is None or leg is None or leg.length <= 0.0:
                along = back if back > room.get((m.fleet, m.unit), math.inf) else -back
                dx, dz = _rotate_y(along, 0.0, m.yaw)
                yaw = m.yaw
            else:
                dx, dz, yaw = _leg_offset(m, leg, back)
            share = 1.0 if legs is None else max(0.0, 1.0 - math.hypot(m.x - lead.x, m.z - lead.z) / step)
            sx = sz = 0.0
            if 0.0 < share < 1.0 and (lead.x - m.x) * dx + (lead.z - m.z) * dz > 0.0:
                # The one ahead drives off through this one's place: it steps round the side
                # while it moves up, so the two never stand on one point (D1689).
                sx, sz = _rotate_y(0.0, step * math.sin(math.pi * (1.0 - share)), m.yaw)
                if (lead.x - m.x) * sx + (lead.z - m.z) * sz > 0.0:
                    sx, sz = -sx, -sz       # round the side away from it, not into its way (#2148)
            out[i] = replace(m, x=m.x + dx * share + sx, z=m.z + dz * share + sz,
                             yaw=_turned(m.yaw, yaw, share))
    return out


AREA_STEP_M = 4.0       # how far along the road a vehicle drives while it steps into its place (D1849)


@dataclass(frozen=True)
class Area:
    """Where the vehicles standing on a node shared by capacity are drawn (D1849, #2143): a file
    beside the road to `road` (its first incident road whose file clears the others), `slots`
    places of `pitch`, the first `length` / 2 from the node, `off` from the road's centre line
    on the side `(nx, nz)`; `(ux, uz)` runs along the road away from the node."""

    node: str
    x: float
    z: float
    ux: float
    uz: float
    nx: float
    nz: float
    off: float
    pitch: float
    length: float
    slots: int
    road: str


def _boxes_apart(a: tuple, b: tuple) -> bool:
    """Two plan rectangles `(cx, cz, ux, uz, half length, half width)` (unit axis `u`) are apart
    on some axis (separating axes; touching is apart)."""
    def corners(r):
        cx, cz, ux, uz, hl, hw = r
        return [(cx + sl * hl * ux - sw * hw * uz, cz + sl * hl * uz + sw * hw * ux)
                for sl, sw in ((1, 1), (1, -1), (-1, -1), (-1, 1))]

    p, q = corners(a), corners(b)
    for _cx, _cz, ux, uz, _hl, _hw in (a, b):
        for ax, az in ((ux, uz), (-uz, ux)):
            da, db = [ax * x + az * z for x, z in p], [ax * x + az * z for x, z in q]
            if max(da) <= min(db) + 1e-6 or max(db) <= min(da) + 1e-6:
                return True
    return False


def node_area(node: str, point: tuple, roads: list, slots: int, length: float, width: float,
              gap: float) -> "Area | None":
    """The `Area` of *node* at *point* (D1849): *roads* are its incident roads `(far node, far
    point, half band)`, the half band being how far from the centre line a vehicle on it reaches
    (its lane's offset plus half a vehicle). Its *slots* places, *length* by *width* and *gap*
    apart, stand in a file beside the first road (the longest first), on its left, else its
    right, where no place reaches into any road's band within the file's length of the node and
    the file is no longer than its road; None when no side of any road has room."""
    pitch = length + gap
    reach = slots * pitch + length
    x0, z0 = point
    bands = []
    for far, (fx, fz), half in roads:
        d = math.hypot(fx - x0, fz - z0)
        if d > 0.0:
            bands.append((far, (fx - x0) / d, (fz - z0) / d, d, half))
    for far, ux, uz, d, half in sorted(bands, key=lambda b: (-b[3], str(b[0]))):
        if slots * pitch - gap > d:         # the file must lie beside its road
            continue
        for side in (1.0, -1.0):
            nx, nz = -uz * side, ux * side
            off = half + gap + width / 2.0
            places = [(x0 + ux * (length / 2.0 + i * pitch) + nx * off,
                       z0 + uz * (length / 2.0 + i * pitch) + nz * off, ux, uz, length / 2.0,
                       width / 2.0) for i in range(slots)]
            strips = [(x0 + bx * min(bd, reach) / 2.0, z0 + bz * min(bd, reach) / 2.0, bx, bz,
                       min(bd, reach) / 2.0, bhalf) for _f, bx, bz, bd, bhalf in bands]
            if all(_boxes_apart(p, q) for p in places for q in strips):
                return Area(node, x0, z0, ux, uz, nx, nz, off, pitch, length, slots, far)
    return None


def _ease(f: float) -> float:
    f = min(1.0, max(0.0, f))
    return f * f * (3.0 - 2.0 * f)


def in_areas(movers: list, areas: dict, members: dict) -> tuple[list, set]:
    """(*movers* with each vehicle of an area in its place, the units drawn so), display only
    (D1849, #2143). *members* is `{(fleet, unit): (node, order, phase, share)}`: *phase*
    "standing" on the node, "arriving" on a leg ending there or "leaving" on one starting there
    (from a stop, not driving through), *order* who came first, *share* how far a vehicle on
    another road than the area's has eased in (0 to 1, its leg's metres from the node).

    In order of arrival the vehicles take the places from the far end of the file; one that
    leaves frees its place, and the ones after it move up once it is out of the file. On the
    area's road a vehicle drives on its lane until level with its place and steps into it
    sideways while the engine has it drive the next `AREA_STEP_M` on towards the node; leaving,
    it stands until the engine has it that far short of its place, steps out sideways onto its
    lane as it comes level, and drives on. From
    another road it eases between its leg and its place by *share*."""
    by_area: dict = {}
    for key, (node, order, phase, share) in members.items():
        if node in areas:
            by_area.setdefault(node, []).append((order, key, phase, share))
    if not by_area:
        return movers, set()
    index = {(m.fleet, m.unit): i for i, m in enumerate(movers)}
    out, drawn = list(movers), set()
    for node, rows in by_area.items():
        a = areas[node]
        place = float(a.slots - 1)
        for _order, key, phase, share in sorted(rows, key=lambda r: (r[0], r[1])):
            i = index.get(key)
            if i is None:
                continue
            m = movers[i]
            dx, dz = m.x - a.x, m.z - a.z
            along, across = dx * a.ux + dz * a.uz, dx * a.nx + dz * a.nz
            at = a.length / 2.0 + place * a.pitch
            if share is not None:           # from another road: eased by its leg's metres
                s = _ease(share)
                along = along + (at - along) * s
            elif phase == "standing":
                s, along = 1.0, at
            elif phase == "arriving":       # level with its place, it steps in sideways
                s, along = _ease((at - along) / AREA_STEP_M), max(along, at)
            else:                           # it steps out sideways, then drives on
                drive, along = along, max(along, at)
                s = 1.0 - _ease((drive - at + AREA_STEP_M) / AREA_STEP_M)
                # Its step crosses the near lane (a two-way road's lanes mirror): one driving in
                # on it that meets it while it steps (they meet half way, `(n_along + drive) / 2`,
                # at like speeds) holds it beside the road until past, so it never lags; they part
                # at twice its speed, so it steps out over twice the step (#2240).
                for n in movers:
                    n_along = (n.x - a.x) * a.ux + (n.z - a.z) * a.uz
                    reach = (m.length_m + n.length_m) / 2.0
                    if n is not m and abs((n.x - a.x) * a.nx + (n.z - a.z) * a.nz + across) < 0.5 \
                            and at - (AREA_STEP_M + reach) / 2.0 < (n_along + drive) / 2.0 < at + reach / 2.0:
                        s = max(s, 1.0 - _ease((drive - n_along - reach) / (2.0 * AREA_STEP_M)))
            if s <= 0.0:
                continue                    # still on its road: drawn where it is
            across = across + (a.off - across) * s
            out[i] = replace(m, x=a.x + along * a.ux + across * a.nx,
                             z=a.z + along * a.uz + across * a.nz)
            drawn.add(key)
            # The ones after move up only once this one is half way out (clear of the file).
            place -= _ease(s / 0.5)
    return out, drawn


def keep_slots(previous: dict, present, count: int) -> dict:
    """`{unit: slot}` for the units in *present* on *count* slots (a charger's bays): a unit
    keeps the slot it had in *previous*, a new one takes the lowest free slot, and a unit
    past the last free slot gets none. Units are taken in sorted order, so a frame drawn
    without a previous one is the same every time."""
    present = sorted(present)
    out = {u: previous[u] for u in present if u in previous and previous[u] < count}
    free = [k for k in range(count) if k not in out.values()]
    for unit in present:
        if unit not in out and free:
            out[unit] = free.pop(0)
    return out


def on_bays(movers: list, bays: dict) -> list:
    """Stand each vehicle in *bays* on its charger bay (display only): `bays[(fleet, unit)]`
    is `(AssetRow, (x, z))`, the bay's centre in the asset's own frame. The vehicle faces
    the asset's -z side, where the charge cabinet stands. The simulation is not touched."""
    if not bays:
        return movers
    out = []
    for m in movers:
        found = bays.get((m.fleet, m.unit))
        if found is None:
            out.append(m)
            continue
        row, (bx, bz) = found
        ox, oz = _rotate_y(bx, bz, row.yaw)
        yaw = (row.yaw + 90.0 + 180.0) % 360.0 - 180.0
        out.append(replace(m, x=row.x + ox, z=row.z + oz, yaw=yaw))
    return out
