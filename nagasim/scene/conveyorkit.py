"""Conveyor 3D kit: a piece's floor geometry as placements of modelled parts (plan C, D1427).

Pure maths on the standard library and `nagasim.core.conveyor_path` / `conveyor_types` /
`conveyor_look`, so the Blender script that models the parts can import it too. A length is
made from the 1.0, 0.5, 0.25 and 0.1 m modules (D1428). A placement is a translation and a
heading; a piece's look (plan H) may also scale a part where it is a prism, across its width,
up its height or over a roller's section, and recolour a named palette material (D1478,
amending D640 for the kit). With the default look every scale is 1 and no colour is set.
Side guides, extra chain strands, a resized belt pulley and pallet legs use parts of their own
(D1479), drawn only away from the default, so an untouched line keeps today's parts.
Frame as `Pose`: x east, y SOUTH, metres, heading in degrees clockwise.
A Placement is in that true floor-plan frame (checkpoint 1 ruling): the 3D view maps it with a
rotation only (`scene/scene3d.py`, X = x, Z = y, yaw = -heading), so a part's +X runs along its
heading and its glTF +Z lies on the plan's right of it (see PartSpec).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, NamedTuple

from nagasim.core import conveyor_look, look_materials
from nagasim.core.look_materials import linear_rgb  # noqa: F401  (re-exported: renderers import it here)
from nagasim.core.conveyor_path import Pose, path_length, pose_at, ports
from nagasim.core.conveyor_types import TYPES

KIT_TYPES = ("belt", "roller", "chain", "pallet", "mdr")
MODULE_LENGTHS_M = (1.0, 0.5, 0.25, 0.1)
END_M = 0.1
CHORD_M = 0.1
LEG_INSET_M = 0.05
LEG_MIN_GAP_M = 0.3
PROUD_M = 0.002             # end sections stand this far proud of the rails, so no z-fighting
DECK_M = 1.2
MAST_M = 0.5

_EPS = 1e-9
# Nominal sizes of the parts below. Only the tops must land on TOC, so a part is never taller
# than the type's height (a pallet conveyor is 0.095 m high).
_RAIL_H = conveyor_look.FRAME_HEIGHT_M      # the engine's, so the validator's rules match
RAIL_D = conveyor_look.RAIL_DEPTH_M         # a rail's depth inboard of its outer face (PARTS width)
KIT_MAX_MB = 5              # D1426: the kit's GLBs together
_FLAT_H = 0.05              # bed, roller and divert module
DRIVE_SIDE_GAP_M = 0.01     # D1461: a side drive stands this far outboard of the frame
_LEG_L = 0.05
_DRIVE_L = 0.3
DRIVE_H = 0.25              # D1434: a drive is a motor and gearbox hanging under the bed, not a tower
_DIVERT_L = 0.2
_DECK_H = 0.1
_MAST_W = 0.1
# D1479's look-only parts. A guide module is 1 m long and cut to its run; a post and a panel are
# GUIDE_REF_H tall and stretched up to the guide height; a pallet leg is stretched to its rise.
GUIDE_M = 1.0
GUIDE_REF_H = 0.1
POST_INSET_M = 0.05
POST_EVERY_M = 1.0
GUIDE_STYLES = {"round": (0.025, 0.025), "flat": (0.006, 0.05), "panel": (0.003, GUIDE_REF_H)}
STRAND_W = conveyor_look.STRAND_WIDTH_M     # one chain strand on its wear strip
SPROCKET_R = 0.035          # the chain's wrap round a tail sprocket, as on the baked chain end
SPROCKET_IN_M = 0.04        # the sprocket's centre from the open end
SPROCKET_L = 0.095          # wrap and the chain run on to the end section's inner edge
PULLEY_IN_M = 0.024         # the belt pulley's centre from the open end
PALLET_LEG_H = 0.5


class PartSpec(NamedTuple):
    """A part's size. Its origin is its centre bottom, except a rail's: on its outer face (the
    bolt heads, facing glTF +Z), the rail lying RAIL_D inboard of it towards -Z. A Placement's
    heading turns +X along the path, which puts +Z on the plan's RIGHT: the right rail stands
    at its heading, the left rail half a turn round, and a lift deck (its mast shoe on +Z)
    half a turn round, so the mast on the left meets it."""
    length: float           # along +X
    width: float            # along Z
    height: float           # up from the part's origin


@dataclass(frozen=True)
class Placement:
    part: str
    x: float
    y: float
    up: float               # height of the part's origin above the floor
    heading: float          # degrees, as Pose.heading
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)     # along +X, up, across +Z
    colors: tuple[tuple[str, tuple[float, float, float]], ...] = ()   # material, linear RGB
    # material, metallic, roughness: only where the look's material is not the slot's baked
    # one (a coloured frame is paint, D1484); a renderer applies them with the colour.
    factors: tuple[tuple[str, float, float], ...] = ()


# The look's colours are the engine's material table (D1482); the kit keeps none of its own, and
# tests/test_look_colours_single_source.py keeps it that way.
def _override(field: str, value) -> tuple[tuple, tuple]:
    """The (slot, linear RGB) colour override of a look *value* and its (slot, metallic,
    roughness) factors, the latter () where they are the slot's baked ones. Both () for the
    field's default, which keeps the GLB's own, and for a value the
    table does not know (a look handed in unchecked never stops the drawing)."""
    table = look_materials.MATERIALS[field]
    default = table[conveyor_look.default("belt", field)]
    if value == conveyor_look.default("belt", field):
        return (), ()
    try:
        m = look_materials.material(field, value)
    except (ValueError, TypeError):
        return (), ()
    slot = look_materials.SLOTS[field]
    factors = (() if (m.metallic, m.roughness) == (default.metallic, default.roughness)
               else ((slot, m.metallic, m.roughness),))
    return ((slot, linear_rgb(look_materials.srgb(m.color))),), factors


def _build_parts() -> dict[str, PartSpec]:
    parts: dict[str, PartSpec] = {}
    for kind in KIT_TYPES:
        t = TYPES[kind]
        rail_h, flat_h = min(t.height, _RAIL_H), min(t.height, _FLAT_H)
        for m in MODULE_LENGTHS_M:
            parts[f"{kind}/rail_{m}"] = PartSpec(m, RAIL_D, rail_h)
        # Proud of the rails on every exposed face (width and top), so overlaps never z-fight.
        parts[f"{kind}/end"] = PartSpec(END_M, t.width + 2 * PROUD_M, rail_h + PROUD_M)
        parts[f"{kind}/divert"] = PartSpec(_DIVERT_L, t.width, flat_h)
        if t.roller_pitch > 0:
            # The look's default diameter (0.05, or a heavy 0.089 pallet roller, D1461); a
            # roller never outgrows its pitch or its type's height.
            d = conveyor_look.ROLLER_DIAMETER_M[kind]
            parts[f"{kind}/roller"] = PartSpec(min(d, t.roller_pitch), t.width, min(t.height, d))
        else:
            for m in MODULE_LENGTHS_M:
                parts[f"{kind}/bed_{m}"] = PartSpec(m, t.width, flat_h)
        if kind == "mdr":
            parts["mdr/motor_roller"] = parts["mdr/roller"]
        else:
            parts[f"{kind}/drive"] = PartSpec(_DRIVE_L, min(_DRIVE_L, t.width),
                                               min(DRIVE_H, 0.8 * (t.height - flat_h)))
        # A pallet line at its own height stands on the floor; its leg exists for a raised look
        # only (above conveyor_look.RAISED_PALLET_M, D1486), stretched.
        parts[f"{kind}/leg"] = PartSpec(_LEG_L, t.width,
                                        PALLET_LEG_H if kind == "pallet" else t.height - rail_h)
    chain, belt = TYPES["chain"], TYPES["belt"]
    for m in MODULE_LENGTHS_M:
        parts[f"chain/frame_{m}"] = PartSpec(m, chain.width, min(chain.height, _FLAT_H))
        parts[f"chain/strand_{m}"] = PartSpec(m, STRAND_W, min(chain.height, _FLAT_H))
    parts["chain/end_plain"] = parts["chain/end"]
    parts["chain/sprocket"] = PartSpec(SPROCKET_L, 0.034, 2 * SPROCKET_R)
    parts["belt/end_frame"] = parts["belt/end"]
    d = conveyor_look.PULLEY_DIAMETER_M
    parts["belt/pulley"] = PartSpec(d, belt.width - 0.108, d)
    for style, (w, h) in GUIDE_STYLES.items():
        parts[f"guide/{style}"] = PartSpec(GUIDE_M, w, h)
    parts["guide/post"] = PartSpec(0.02, 0.02, GUIDE_REF_H)
    for name in ("popup_chain", "popup_roller", "turntable", "lift_deck"):
        parts[f"transfer/{name}"] = PartSpec(DECK_M, DECK_M, _DECK_H)
    parts["transfer/lift_mast"] = PartSpec(_MAST_W, _MAST_W, MAST_M)
    return parts


PARTS: dict[str, PartSpec] = _build_parts()
# The parts' GLBs are product assets (D2093): `provider().kit_mesh_path(part)` finds them.


def _lateral(pose: Pose, offset: float) -> tuple[float, float]:
    """The point *offset* metres to the right of the pose (y points south)."""
    h = math.radians(pose.heading)
    return pose.x - offset * math.sin(h), pose.y + offset * math.cos(h)


class _Dress:
    """A piece's look turned into each part's height, scale and colours (D1478). W0, H0 and d0
    are the type's width, height and roller diameter (the PARTS sizes), W, H and d the look's;
    with the default look every ratio is x / x, exactly 1.0."""

    def __init__(self, kind: str, look: Mapping | None):
        t = TYPES[kind]
        # A partial look still gets the defaults that depend on it, such as a raised pallet's
        # legs (D1486); openings are in metres here, so look_of never reads them.
        given = {k: v for k, v in (look or {}).items() if k != "openings"}
        resolved = conveyor_look.look_of({"type": kind, "look": given}) \
            or conveyor_look.look_of({"type": kind})
        resolved.update(look or {})
        self.kind, self.look = kind, resolved
        self.width, self.height = float(resolved["width"]), float(resolved["height"])
        self.across = self.width / t.width
        self.rail_h = PARTS[f"{kind}/rail_1.0"].height
        d0 = conveyor_look.ROLLER_DIAMETER_M.get(kind)
        self.d = float(resolved.get("roller_diameter", d0 or 0.0))
        self.section = self.d / d0 if d0 else 1.0
        self.steel, steel = _override("frame_color", resolved.get("frame_color"))
        self.rubber, rubber = (_override("belt_kind", resolved.get("belt_kind"))
                               if kind == "belt" else ((), ()))
        self.galv, galv = _override("roller_finish", resolved.get("roller_finish"))
        self._factors = {f[0]: f for f in steel + rubber + galv}
        # A chain off its baked two strands draws its frame and each strand (D1479).
        self.strands = None
        if kind == "chain":
            n = int(resolved.get("chain_strands", 2))
            spacing = float(resolved.get("strand_spacing", conveyor_look.CHAIN_STRAND_SPACING_M))
            if (n, spacing, self.width) != (2, conveyor_look.CHAIN_STRAND_SPACING_M, t.width):
                self.strands = [(k - (n - 1) / 2) * spacing for k in range(n)]
        pulley = float(resolved.get("pulley_diameter", conveyor_look.PULLEY_DIAMETER_M))
        self.pulley = pulley if kind == "belt" and pulley != conveyor_look.PULLEY_DIAMETER_M \
            else None
        self.end = "end_plain" if self.strands is not None else \
            "end_frame" if self.pulley is not None else "end"

    def up(self, part: str) -> float:
        """Where the part's origin stands: its top on the look's TOC (an end PROUD_M above it,
        a roller's on it at its own diameter)."""
        if part in ("roller", "motor_roller"):
            return self.height - self.d
        if part == "pulley":
            return self.height - self.pulley
        return self.height + (PROUD_M if part in ("end", "end_plain", "end_frame") else 0.0) \
            - PARTS[f"{self.kind}/{part}"].height

    def leg_rise(self) -> float:
        return self.height - self.rail_h

    def at(self, part: str, pose: Pose, up: float, turn: float = 0.0,
           offset: float = 0.0) -> Placement:
        x, y = _lateral(pose, offset)
        return self.place(part, x, y, up, pose.heading + turn)

    def place(self, part: str, x: float, y: float, up: float, heading: float) -> Placement:
        scale, colors = (1.0, 1.0, 1.0), ()
        if part.startswith("rail_"):
            colors = self.steel
        elif part in ("end", "end_plain", "end_frame"):
            w0 = TYPES[self.kind].width
            scale = (1.0, 1.0, (self.width + 2 * PROUD_M) / (w0 + 2 * PROUD_M))
            colors = self.steel + self.rubber
        elif part.startswith("bed_"):
            scale, colors = (1.0, 1.0, self.across), self.rubber
        elif part == "divert" or part.startswith("frame_"):
            scale = (1.0, 1.0, self.across)
        elif part == "pulley":
            k = self.pulley / conveyor_look.PULLEY_DIAMETER_M
            scale, colors = (k, k, self.across), self.rubber
        elif part in ("roller", "motor_roller"):
            scale, colors = (self.section, self.section, self.across), self.galv
        elif part == "leg":
            scale = (1.0, self.leg_rise() / PARTS[f"{self.kind}/leg"].height, self.across)
            colors = self.steel
        return self.placement(f"{self.kind}/{part}", x, y, up, heading, scale, colors)

    def placement(self, part, x, y, up, heading, scale, colors) -> Placement:
        """A Placement whose painted slots (those *colors* names) carry their factors."""
        factors = tuple(self._factors[m] for m, _rgb in colors if m in self._factors)
        return Placement(part, x, y, up, heading, scale, colors, factors)


def _straight_run(dress, start, segments, a, b, out) -> None:
    """Fill [a, b] of a straight with the largest modules that fit; a leftover under 0.1 m gets
    one more 0.1 m module after the run (D1428)."""
    half = dress.width / 2
    has_bed = TYPES[dress.kind].roller_pitch <= 0
    s = a
    while b - s > _EPS:
        m = next((m for m in MODULE_LENGTHS_M if m <= b - s + _EPS), MODULE_LENGTHS_M[-1])
        pose = pose_at(start, segments, s + m / 2)
        rail = f"rail_{m}"
        # +Z is the right (PartSpec): the left rail turns half round to face its outer side out.
        out.append(dress.at(rail, pose, dress.up(rail), 180.0, -half))
        out.append(dress.at(rail, pose, dress.up(rail), 0.0, half))
        if has_bed and dress.strands is None:
            out.append(dress.at(f"bed_{m}", pose, dress.up(f"bed_{m}")))
        elif has_bed:
            out.append(dress.at(f"frame_{m}", pose, dress.up(f"frame_{m}")))
            out.extend(dress.at(f"strand_{m}", pose, dress.up(f"strand_{m}"), 0.0, off)
                       for off in dress.strands)
        s += m


def _arc_run(dress, start, segments, a, seg, out) -> None:
    """Chords of at most 0.1 m on each rail side's own offset radius, and on the centre line."""
    turn = 1.0 if seg.turn == "right" else -1.0
    sides = [(-dress.width / 2, "rail_0.1", 180.0), (dress.width / 2, "rail_0.1", 0.0)]
    if TYPES[dress.kind].roller_pitch <= 0 and dress.strands is None:
        sides.append((0.0, "bed_0.1", 0.0))
    elif TYPES[dress.kind].roller_pitch <= 0:
        sides.append((0.0, "frame_0.1", 0.0))
        sides += [(off, "strand_0.1", 0.0) for off in dress.strands]
    for offset, part, flip in sides:
        radius = seg.radius - turn * offset
        if radius <= 0:
            continue                    # tighter than half the width: no inner rail
        n = math.ceil(radius * math.radians(seg.angle) / CHORD_M - _EPS)
        for j in range(n):
            p0, p1 = (pose_at(start, segments, a + seg.length * k / n) for k in (j, j + 1))
            mid = pose_at(start, segments, a + seg.length * (j + 0.5) / n)
            (x0, y0), (x1, y1) = _lateral(p0, offset), _lateral(p1, offset)
            # The chord's midpoint, not the arc point: the straight module spans the chord.
            out.append(dress.place(part, (x0 + x1) / 2, (y0 + y1) / 2, dress.up(part),
                                   mid.heading + flip))


def _end(dress, start, segments, s, turn, out) -> None:
    """The end section centred *s* along the path, its open end outward (turn 180 at the head),
    with a resized pulley or a sprocket per strand where the look needs them (D1479)."""
    out.append(dress.at(dress.end, pose_at(start, segments, s), dress.up(dress.end), turn))
    inward = 1.0 if turn == 0.0 else -1.0       # from the open end towards the piece
    open_end = s - inward * END_M / 2
    if dress.pulley is not None:
        pose = pose_at(start, segments, open_end + inward * PULLEY_IN_M)
        out.append(dress.at("pulley", pose, dress.up("pulley"), turn))
    if dress.strands is not None:
        # The part's middle: its wrap is SPROCKET_IN_M in, its chain runs to the end's edge.
        at = SPROCKET_IN_M - SPROCKET_R + SPROCKET_L / 2
        pose = pose_at(start, segments, open_end + inward * at)
        out.extend(dress.at("sprocket", pose, dress.up("sprocket"), turn, off)
                   for off in dress.strands)


def _guide_posts(a: float, b: float) -> list[float]:
    """Posts POST_INSET_M in from a run's ends and evenly between, at most POST_EVERY_M apart;
    one in the middle of a run too short for two."""
    first, last = a + POST_INSET_M, b - POST_INSET_M
    if last - first <= _EPS:
        return [(a + b) / 2]
    n = math.ceil((last - first) / POST_EVERY_M - _EPS)
    return [first + (last - first) * k / n for k in range(n + 1)]


def _offset_radius(seg, offset: float) -> float:
    """The radius a line *offset* to the right of the path runs at on *seg* (inf on a straight)."""
    if seg.kind == "straight":
        return math.inf
    return seg.radius - (1.0 if seg.turn == "right" else -1.0) * offset


def _segment_at(segments: list, s: float):
    a = 0.0
    for seg in segments:
        if s <= a + seg.length + _EPS:
            return seg
        a += seg.length
    return segments[-1]


def _guides(dress, start, segments, length, out) -> None:
    """Each side's guide (D1479) over the runs between its openings, cut exactly at their ends:
    1 m modules cut to equal chunks on a straight, chords of at most CHORD_M on an arc's offset
    radius (none where that radius is 0 or less, as with rails), standing on the rail's top."""
    style = dress.look.get("guide_style", "round")
    part = f"guide/{style}"
    if part not in PARTS:
        return
    spec = PARTS[part]
    openings = dress.look.get("openings") or []
    for side, sign in (("left", -1.0), ("right", 1.0)):
        g = float(dress.look.get(f"guide_{side}", 0) or 0)
        if g <= 0:
            continue
        offset = sign * (dress.width / 2 - RAIL_D / 2)
        flip = 180.0 if side == "left" else 0.0         # its +Z outboard, as the rails
        up, rise = (dress.height, g / GUIDE_REF_H) if style == "panel" \
            else (dress.height + g - spec.height, 1.0)
        colors = dress.steel if style == "panel" else ()     # guide_material: a panel is the frame
        for a, b in conveyor_look.guide_runs(length, openings, side):
            s0 = 0.0
            for seg in segments:
                s1 = s0 + seg.length
                lo, hi = max(a, s0), min(b, s1)
                radius = _offset_radius(seg, offset)
                if hi - lo > _EPS and radius > 0:
                    if seg.kind == "straight":
                        n = math.ceil((hi - lo) / GUIDE_M - _EPS)
                    else:
                        n = math.ceil(radius * math.radians(seg.angle) * (hi - lo) / seg.length
                                      / CHORD_M - _EPS)
                    for j in range(n):
                        p0, p1 = (pose_at(start, segments, lo + (hi - lo) * k / n)
                                  for k in (j, j + 1))
                        mid = pose_at(start, segments, lo + (hi - lo) * (j + 0.5) / n)
                        (x0, y0), (x1, y1) = _lateral(p0, offset), _lateral(p1, offset)
                        chord = math.hypot(x1 - x0, y1 - y0)
                        out.append(dress.placement(part, (x0 + x1) / 2, (y0 + y1) / 2, up,
                                                   mid.heading + flip,
                                                   (chord / spec.length, rise, 1.0), colors))
                s0 = s1
            if style == "panel":
                continue
            for s in _guide_posts(a, b):
                if _offset_radius(_segment_at(segments, s), offset) <= 0:
                    continue
                pose = pose_at(start, segments, s)
                x, y = _lateral(pose, offset)
                out.append(dress.placement("guide/post", x, y, dress.height,
                                           pose.heading + flip, (1.0, g / GUIDE_REF_H, 1.0),
                                           dress.steel))


def assemble_piece(kind: str, start: Pose, segments: list, diverts: list,
                   look: Mapping | None = None) -> list[Placement]:
    """The placements of one conveyor piece of type *kind* laid out from *start* along
    *segments*, drawn with *look* (`conveyor_look.look_of`'s fields, openings in metres; a
    field it lacks, or None, is the type default)."""
    if kind not in KIT_TYPES:
        raise ValueError(f"unknown conveyor type {kind!r}")
    t = TYPES[kind]
    start = Pose(*start)
    length = path_length(segments)
    if length <= 0:
        return []
    dress = _Dress(kind, look)
    up_of = dress.up

    out: list[Placement] = []
    # The tail end section always; the head only when the piece has room for both.
    _end(dress, start, segments, END_M / 2, 0.0, out)
    if length >= 2 * END_M:
        _end(dress, start, segments, length - END_M / 2, 180.0, out)
        a = 0.0
        for seg in segments:
            b = a + seg.length
            if seg.kind == "straight":
                _straight_run(dress, start, segments, max(a, END_M), min(b, length - END_M), out)
            else:
                _arc_run(dress, start, segments, a, seg, out)
            a = b

    pitch = float(dress.look.get("roller_pitch", 0.0)) if t.roller_pitch > 0 else 0.0
    if pitch > 0:
        centres = []
        while pitch / 2 + len(centres) * pitch <= length - pitch / 2 + _EPS:
            centres.append(pitch / 2 + len(centres) * pitch)
        motors = set()
        if kind == "mdr":
            j = 0
            while t.zone_length > 0 and j * t.zone_length <= length + _EPS:
                first = next((i for i, c in enumerate(centres)
                              if c >= j * t.zone_length - _EPS), None)
                if first is not None:
                    motors.add(first)
                j += 1
        for i, c in enumerate(centres):
            part = "motor_roller" if i in motors else "roller"
            out.append(dress.at(part, pose_at(start, segments, c), up_of(part)))

    # No legs at a spacing of 0, under a frame too low for one, or on a type the kit has no
    # leg for (a pallet line at 0.2 m or lower stands on the floor: its default spacing is 0).
    spacing = float(dress.look.get("leg_spacing", 0.0))
    if spacing > 0 and dress.leg_rise() > 0.001 and f"{kind}/leg" in PARTS:
        legs = []
        s = LEG_INSET_M
        while s <= length - LEG_INSET_M + _EPS:
            legs.append(s)
            s += spacing
        end_leg = length - LEG_INSET_M
        if legs and end_leg - legs[-1] > LEG_MIN_GAP_M:
            legs.append(end_leg)
        out.extend(dress.at("leg", pose_at(start, segments, s), 0.0) for s in legs)

    _guides(dress, start, segments, length, out)

    side = dress.look.get("drive_side", "under")
    if f"{kind}/drive" in PARTS and side != "none":
        drive = PARTS[f"{kind}/drive"]
        # The drive hangs just under the bed or rollers. A pallet's drive is always beside the
        # frame, never under (D1461): under the middle it would cut through the 0.089 m rollers.
        # A low pallet line stands it on the floor; a raised one hangs it at the others' height
        # (D1486).
        if kind == "pallet":
            side = "left" if side == "left" else "right"
        if kind == "pallet" and dress.height <= conveyor_look.RAISED_PALLET_M:
            drive_up = 0.0
        else:
            drive_up = max(0.0, dress.height - min(t.height, _FLAT_H) - drive.height)
        at = max(length - 0.15, 0.0) if kind in ("belt", "chain") else length / 2
        pose = pose_at(start, segments, at)
        beside = dress.width / 2 + DRIVE_SIDE_GAP_M + drive.width / 2
        if side == "left":      # half a turn, so its guard faces the frame
            out.append(dress.at("drive", pose, drive_up, 180.0, -beside))
        elif side == "right":
            out.append(dress.at("drive", pose, drive_up, offset=beside))
        else:
            out.append(dress.at("drive", pose, drive_up))

    # A divert module faces its exit: the d<k> port, one rule with the floor checks.
    for port in ports("", start, segments, diverts or []):
        if port.name.startswith("d"):
            out.append(dress.place("divert", port.pose.x, port.pose.y, up_of("divert"),
                                   port.pose.heading))
    return out


def assemble_transfer(mechanism: str, position: tuple[float, float], rotation: float,
                      line_type: str, lift_height: float = 0.0,
                      top: float | None = None) -> list[Placement]:
    """A transfer's deck (and the line's leg under it, and a lift's mast beside it) at
    *position*, its top at *top* (the look height of the piece feeding it; None: the line
    type's height); the pop-up is the chain variant on a chain or pallet line and the roller
    variant otherwise (D1430)."""
    if line_type not in KIT_TYPES:
        raise ValueError(f"unknown conveyor type {line_type!r}")
    if mechanism == "popup":
        deck = "popup_chain" if line_type in ("chain", "pallet") else "popup_roller"
    elif mechanism == "turntable":
        deck = "turntable"
    elif mechanism == "lift":
        deck = "lift_deck"
    else:
        raise ValueError(f"unknown transfer mechanism {mechanism!r}")
    x, y = float(position[0]), float(position[1])
    top = TYPES[line_type].height if top is None else float(top)
    # A lift deck's mast shoe is on its +Z, the right (PartSpec): half a turn puts it on the
    # left, where the mast stands. The other decks are the same either way round.
    turn = 180.0 if deck == "lift_deck" else 0.0
    out = [Placement(f"transfer/{deck}", x, y, top - PARTS[f"transfer/{deck}"].height,
                     rotation + turn)]
    leg = PARTS.get(f"{line_type}/leg")
    rise = top - PARTS[f"{line_type}/rail_1.0"].height
    if leg is not None and rise > 0.001:    # up to the deck, as a piece's leg reaches its rails
        out.append(Placement(f"{line_type}/leg", x, y, 0.0, rotation,
                             (1.0, rise / leg.height, 1.0)))
    if mechanism == "lift":
        # The mast stands beside the deck on the floor, on the left of the heading (the left
        # rail's side), tall enough for the deck's top to travel lift_height above the TOC: a
        # mast over the deck would stand in the load's way (Task 3 fix 1, controller ruling).
        mx, my = _lateral(Pose(x, y, rotation), -(DECK_M / 2 + _MAST_W / 2))
        for k in range(math.ceil((top + lift_height) / MAST_M - _EPS)):
            out.append(Placement("transfer/lift_mast", mx, my, k * MAST_M, rotation))
    return out
