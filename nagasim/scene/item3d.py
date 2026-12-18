"""Item meshes built at their drawn real size, vertex colours only (D1459).

Each (entity type, size, form) gets one mesh, built once by the renderer, so tape and
edges keep their real width whatever the box size: a unit box scaled per row would
stretch them. Frame: x along the length, centred; y up from 0; z across the width,
centred (the renderer's box frame). Pure numpy, so it is tested without a GPU."""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from nagasim.core import handling
from nagasim.core.entity_forms import solid_of

__all__ = ["ItemMesh", "carton_mesh", "EDGE_M", "EDGE_SHADE", "TAPE_W_M", "TAPE_DROP_M", "SEAM_W_M",
           "SEAM_SHADE", "TAPE_RGB", "TAPE_MIX", "TAPE_MIN_DL", "tape_rgb", "shade_rgb", "CARTON_COLOR",
           "DECAL_LIFT_M", "LOOKS",
           "EPAL_PARTS", "PINE_RGB", "STAMP_SHADE", "pallet_mesh", "HEAD_RGB", "LEG_SHADE", "CAB_SHADE",
           "GLASS_RGB", "TYRE_RGB", "person_mesh", "vehicle_mesh", "ITEM_SEAM_M", "seamed", "item_mesh",
           "stack_mesh", "faded", "SEAT_CUSHION_M", "POSES", "GAIT_PHASES", "LEG_SWING_DEG",
           "PUSH_HANDLE", "split_pose", "carrier_mesh", "CARRIER_WALL_M",
           "CARRIER_FLOOR", "POCKET_SHADE", "CRATE_SLATS", "described_carrier_mesh", "tool_mesh",
           "FILL_TINT", "ROUND_SIDES", "solid_mesh", "box_mesh", "SOLID_SIDES", "SOLID_RINGS",
           "TORUS_TUBE"]

EDGE_M = 0.01           # the chamfer on every edge, at most 0.1 of the smallest side
EDGE_SHADE = 0.6        # chamfers and corners at this share of the body colour: the edges a box is read by
TAPE_W_M = 0.048        # packing tape, at most a quarter of the width
TAPE_DROP_M = 0.06      # how far the tape runs down each end face, at most 0.3 of the height
SEAM_W_M = 0.003        # the flap seam along the tape's middle
SEAM_SHADE = 0.45
TAPE_RGB = (0.82, 0.68, 0.45)
TAPE_MIX = 0.6          # tape = 0.6 x TAPE_RGB + 0.4 x body, so it follows a coloured carton
# The least luminance step between tape and body. The mix alone is a 1-2% step on a brown carton,
# where the tape vanishes (checkpoint 1 review I4), so it is pushed toward white until it shows.
TAPE_MIN_DL = 0.08
DECAL_LIFT_M = 0.0008   # nothing stands further off its face than this (a lid sits at exactly this)
# The tape and the seam stack below the lid's lift, a third apart, so no two decals share a plane
# and z-fight: the seam lies on the tape, and a graphic lid lies over both.
_TAPE_LIFT_M = DECAL_LIFT_M / 3.0
_SEAM_LIFT_M = 2.0 * DECAL_LIFT_M / 3.0
LOOKS = ("carton", "plain")
# A carton-form type with no Entities row: plain cardboard, the colour stacked boxes already use,
# not the black default on which a carton's edges and seam are lost (final review I5).
CARTON_COLOR = "#B8925A"


def _luma(rgb) -> float:
    return float(0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2])


def tape_rgb(body) -> tuple[float, float, float]:
    """The tape colour on a carton of colour *body* (0..1): the D1459 mix, `TAPE_MIX` x
    `TAPE_RGB` + the rest of *body*, then, when its luminance is within `TAPE_MIN_DL` of the
    body's, pushed toward white (clear tape catches the light) until it is that much lighter, or
    toward black on a body too light for that. 2D's tape uses it too, so the views cannot drift."""
    body = np.asarray(body, float)[:3]
    tape = TAPE_MIX * np.asarray(TAPE_RGB) + (1.0 - TAPE_MIX) * body
    lb, lt = _luma(body), _luma(tape)
    if abs(lt - lb) < TAPE_MIN_DL:
        if lb + TAPE_MIN_DL <= 1.0:
            tape = tape + (lb + TAPE_MIN_DL - lt) / (1.0 - lt) * (1.0 - tape)
        else:
            tape = tape * ((lb - TAPE_MIN_DL) / lt)
    return tuple(float(v) for v in np.clip(tape, 0.0, 1.0))


def shade_rgb(body, k: float) -> tuple[float, float, float]:
    """*body* (0..1) at *k* of itself, an edge or a seam, kept at least `TAPE_MIN_DL` in luminance
    from *body* as `tape_rgb` is: darker when the body allows it, else lifted toward white, so the
    edges of a black carton still show (final review I5). 2D's shades use it too."""
    body = np.asarray(body, float)[:3]
    shade = k * body
    lb, ls = _luma(body), _luma(shade)
    if lb - ls < TAPE_MIN_DL:
        if lb >= TAPE_MIN_DL:
            shade = body * ((lb - TAPE_MIN_DL) / lb)
        else:
            shade = body + TAPE_MIN_DL / (1.0 - lb) * (1.0 - body)
    return tuple(float(v) for v in np.clip(shade, 0.0, 1.0))


class ItemMesh(NamedTuple):
    positions: np.ndarray   # (n, 3) float32
    normals: np.ndarray     # (n, 3) float32
    colors: np.ndarray      # (n, 4) float32
    indices: np.ndarray     # (m, 3) uint32


class _Builder:
    """Flat-shaded polygons: every polygon has its own vertices and its given normal."""

    def __init__(self):
        self.positions, self.normals, self.colors, self.indices = [], [], [], []

    def polygon(self, points, normal, rgb) -> None:
        points = [tuple(map(float, p)) for p in points]
        a, b, c = (np.asarray(p) for p in points[:3])
        # Wound counter-clockwise seen from outside, whatever order the caller listed.
        if float(np.dot(np.cross(b - a, c - a), normal)) < 0.0:
            points.reverse()
        base = len(self.positions)
        self.positions.extend(points)
        self.normals.extend([tuple(normal)] * len(points))
        self.colors.extend([(*rgb, 1.0)] * len(points))
        self.indices.extend((base, base + i, base + i + 1) for i in range(1, len(points) - 1))

    def mesh(self) -> ItemMesh:
        return ItemMesh(np.asarray(self.positions, np.float32).reshape(-1, 3),
                        np.asarray(self.normals, np.float32).reshape(-1, 3),
                        np.asarray(self.colors, np.float32).reshape(-1, 4),
                        np.asarray(self.indices, np.uint32).reshape(-1, 3))


def _point(axes, values, centre):
    p = list(centre)
    for axis, value in zip(axes, values):
        p[axis] += value
    return p


def _box(out: _Builder, half, centre, rgb, edge_rgb=None) -> float:
    """A box of half extents `half` (x, y, z) about `centre`. With `edge_rgb` it is chamfered:
    six inset faces, 12 edge quads and 8 corner triangles in that colour (44 triangles); without
    it, a plain box of 12 triangles. Returns the chamfer used."""
    c = min(EDGE_M, 0.2 * min(half)) if edge_rgb is not None else 0.0     # 0.1 of the smallest side
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        for s in (-1.0, 1.0):
            hj, hk = half[j] - c, half[k] - c
            normal = [0.0, 0.0, 0.0]
            normal[i] = s
            out.polygon([_point((i, j, k), (s * half[i], u, v), centre)
                         for u, v in ((-hj, -hk), (hj, -hk), (hj, hk), (-hj, hk))], normal, rgb)
    if edge_rgb is None:
        return c
    r2, r3 = 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(3.0)
    for k in range(3):                       # the edges running along axis k
        i, j = (k + 1) % 3, (k + 2) % 3
        hk = half[k] - c
        for si in (-1.0, 1.0):
            for sj in (-1.0, 1.0):
                normal = [0.0, 0.0, 0.0]
                normal[i], normal[j] = si * r2, sj * r2
                on_i = (si * half[i], sj * (half[j] - c))
                on_j = (si * (half[i] - c), sj * half[j])
                out.polygon([_point((i, j, k), (*on_i, -hk), centre), _point((i, j, k), (*on_i, hk), centre),
                             _point((i, j, k), (*on_j, hk), centre), _point((i, j, k), (*on_j, -hk), centre)],
                            normal, edge_rgb)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                s = (sx, sy, sz)
                corner = [[s[a] * (half[a] if a == b else half[a] - c) for a in range(3)] for b in range(3)]
                out.polygon([_point((0, 1, 2), p, centre) for p in corner], [v * r3 for v in s], edge_rgb)
    return c


def carton_mesh(length: float, width: float, height: float, rgb, look: str = "carton") -> ItemMesh:
    """A carton `length` x `width` x `height` m in `rgb` (0..1): chamfered edges at `EDGE_SHADE`;
    the "carton" look adds the tape over the top and down both end faces, with the flap seam on
    it (56 triangles, 120 vertices); "plain" is the chamfered box alone (44, 96)."""
    if look not in LOOKS:
        raise ValueError(f"unknown look {look!r}")
    body = np.asarray(rgb, float)[:3]
    out = _Builder()
    half = (0.5 * length, 0.5 * height, 0.5 * width)
    c = _box(out, half, (0.0, half[1], 0.0), tuple(body), shade_rgb(body, EDGE_SHADE))
    if look == "carton":
        tape = tape_rgb(body)
        seam = shade_rgb(body, SEAM_SHADE)
        run, top = half[0] - c, height - c
        drop = min(TAPE_DROP_M, 0.3 * height)
        for strip, rgb_, lift in ((0.5 * min(TAPE_W_M, 0.25 * width), tape, _TAPE_LIFT_M),
                                  (0.5 * SEAM_W_M, seam, _SEAM_LIFT_M)):
            y = height + lift
            out.polygon([(-run, y, -strip), (run, y, -strip), (run, y, strip), (-run, y, strip)],
                        (0.0, 1.0, 0.0), rgb_)
            for s in (-1.0, 1.0):
                x = s * (half[0] + lift)
                out.polygon([(x, top - drop, -strip), (x, top, -strip), (x, top, strip), (x, top - drop, strip)],
                            (s, 0.0, 0.0), rgb_)
    return out.mesh()


PINE_RGB = (0.86, 0.73, 0.53)   # an EUR pallet is pine whatever its type's colour (D1463)
STAMP_SHADE = 0.85              # the four corner blocks, which carry the EPAL stamps


def _epal_parts():
    """EPAL 1 (EN 13698-1), 1200 x 800 x 144 mm: x along the length, y up, z across."""
    deck = ((-0.4, -0.255), (-0.21375, -0.11375), (-0.0725, 0.0725), (0.11375, 0.21375), (0.255, 0.4))
    rows_x = ((-0.6, -0.455), (-0.0725, 0.0725), (0.455, 0.6))      # under the stringer boards
    rows_z = ((-0.4, -0.3), (-0.0725, 0.0725), (0.3, 0.4))          # 100, 145, 100 mm
    parts = [("deck", -0.6, 0.6, 0.122, 0.144, *z) for z in deck]
    parts += [("stringer", *x, 0.100, 0.122, -0.4, 0.4) for x in rows_x]
    parts += [("corner" if i != 1 and j != 1 else "block", *x, 0.022, 0.100, *z)
              for i, x in enumerate(rows_x) for j, z in enumerate(rows_z)]
    parts += [("bottom", -0.6, 0.6, 0.0, 0.022, *z) for z in rows_z]
    return tuple(parts)


EPAL_PARTS = _epal_parts()


def pallet_mesh(length: float, width: float, height: float) -> ItemMesh:
    """An EUR pallet: the 20 `EPAL_PARTS` as plain boxes (240 triangles, 480 vertices), scaled per
    axis to `length` x `width` x `height`, so any pallet size keeps the boards, gaps and blocks
    that make it read as a pallet. Pine, with the corner blocks at `STAMP_SHADE`."""
    sx, sy, sz = length / 1.2, height / 0.144, width / 0.8
    pine = np.asarray(PINE_RGB)
    out = _Builder()
    for kind, x0, x1, y0, y1, z0, z1 in EPAL_PARTS:
        rgb = tuple(STAMP_SHADE * pine) if kind == "corner" else PINE_RGB
        _box(out, (0.5 * sx * (x1 - x0), 0.5 * sy * (y1 - y0), 0.5 * sz * (z1 - z0)),
             (0.5 * sx * (x0 + x1), 0.5 * sy * (y0 + y1), 0.5 * sz * (z0 + z1)), rgb)
    return out.mesh()


# A neutral head and neck, so a generic person needs no chosen skin tone (D1464).
HEAD_RGB = (0.80, 0.78, 0.74)
LEG_SHADE = 0.55        # trousers darker than the shirt in the type colour
CAB_SHADE = 0.85        # a vehicle's cab against its cargo body (D1465)
GLASS_RGB = (0.16, 0.19, 0.23)
TYRE_RGB = (0.12, 0.12, 0.12)


def person_mesh(length: float, width: float, height: float, rgb, seated: bool = False,
                seat_y: float = 0.5, *, pose: str | None = None, wear=None) -> ItemMesh:
    """A mannequin `length` deep, `width` across the shoulders and `height` tall, facing +x
    (D1464): the torso in `rgb`, the legs at `LEG_SHADE` of it, the neck and head in `HEAD_RGB`.
    Standing it is 124 triangles; *seated*, its hips rest at *seat_y* with thighs forward and
    shins down to the floor (148), so the seat height comes in as a number, not a scene import.

    D1714: *pose* (`POSES`, or a gait phase `walk<k>` / `push<k>`, k < `GAIT_PHASES`) poses it by
    state: `lie` on its back along +x, head at +x and back on y = 0 (a bed's `lie` slot); `walk<k>`
    swings the legs about the hips; `push<k>` swings them too and holds both arms forward to a
    handle `PUSH_HANDLE` ahead. *wear* `(top, legs)` (0..1 each) dresses a role (scrubs, a gown) in
    place of the type colour. With neither, the mesh is the D1464 one, unchanged."""
    if pose in (None, "stand", "sit") and wear is None:
        return _mannequin(length, width, height, rgb, seated or pose == "sit", seat_y)
    kind, phase = split_pose(pose, seated)
    top = np.asarray(rgb if wear is None else wear[0], float)[:3]
    legs = LEG_SHADE * top if wear is None else np.asarray(wear[1], float)[:3]
    if kind == "sit":
        return _mannequin(length, width, height, top, True, seat_y, legs)
    if kind == "lie":
        # Stood up, then laid on its back: up (+y) becomes +x (the head), front (+x) becomes up.
        mesh = _mannequin(length, width, height, top, False, seat_y, legs)
        turn = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], np.float32)
        lift = np.array([-0.5 * height, 0.5 * length, 0.0], np.float32)
        return _turned(mesh, turn, lift, flip=True)
    swing = LEG_SWING_DEG * math.sin(2.0 * math.pi * phase / GAIT_PHASES) if kind in ("walk", "push") else 0.0
    return _mannequin(length, width, height, top, False, seat_y, legs, swing=swing, arms=kind == "push")


# D1714: the poses a person is drawn in by state, and the gait's phases (a flipbook of leg swings,
# picked by distance walked, so no joint row is written to a page's run file).
POSES = ("stand", "sit", "lie", "walk", "push")
GAIT_PHASES = 8
LEG_SWING_DEG = 24.0
PUSH_HANDLE = (0.45, 1.0)       # where a pusher's hands are: metres ahead of its origin, and up
ARM_RGB = HEAD_RGB              # bare forearms in short sleeves


def split_pose(pose, seated: bool = False) -> tuple[str, int]:
    """`(kind, phase)` of a pose name: `walk3` is ("walk", 3); None is "sit" or "stand"."""
    if pose is None or pose is True or pose is False:
        return ("sit" if (seated or pose is True) else "stand"), 0
    pose = str(pose)
    for kind in ("walk", "push"):
        if pose.startswith(kind) and pose[len(kind):].isdigit():
            return kind, int(pose[len(kind):]) % GAIT_PHASES
    if pose not in POSES:
        raise ValueError(f"unknown pose {pose!r}")
    return pose, 0


def _turned(mesh: ItemMesh, turn: np.ndarray, shift, flip: bool = False) -> ItemMesh:
    """*mesh* with each point p at `turn @ p + shift` and normals turned; *flip* rewinds the
    triangles when *turn* mirrors (a determinant of -1), so they still face outward."""
    positions = mesh.positions @ turn.T + np.asarray(shift, np.float32)
    indices = mesh.indices[:, ::-1].copy() if flip else mesh.indices
    return ItemMesh(positions.astype(np.float32), (mesh.normals @ turn.T).astype(np.float32),
                    mesh.colors, indices)


def _merged(parts) -> ItemMesh:
    base, idx = 0, []
    for part in parts:
        idx.append(part.indices + base)
        base += len(part.positions)
    return ItemMesh(np.concatenate([p.positions for p in parts]).astype(np.float32),
                    np.concatenate([p.normals for p in parts]).astype(np.float32),
                    np.concatenate([p.colors for p in parts]).astype(np.float32),
                    np.concatenate(idx).astype(np.uint32))


def _swung(mesh: ItemMesh, degrees: float, pivot) -> ItemMesh:
    """*mesh* turned *degrees* about the z axis through *pivot* (x, y): positive swings its
    lower end forward (+x)."""
    rad = math.radians(degrees)
    c, s = math.cos(rad), math.sin(rad)
    turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], np.float32)
    p = np.array([pivot[0], pivot[1], 0.0], np.float32)
    return _turned(ItemMesh(mesh.positions - p, mesh.normals, mesh.colors, mesh.indices), turn, p)


def _mannequin(length, width, height, rgb, seated, seat_y, legs=None, *, swing: float = 0.0,
               arms: bool = False) -> ItemMesh:
    """The D1464 mannequin; *legs* (0..1) overrides the trousers' `LEG_SHADE`, *swing* turns the
    legs about the hips (one forward, one back) and *arms* adds two held forward to
    `PUSH_HANDLE`. With none of them, the D1464 mesh exactly."""
    if legs is None and not swing and not arms:
        return _d1464(length, width, height, rgb, seated, seat_y)
    l, w, h = length, width, height
    body = np.asarray(rgb, float)[:3]
    leg = tuple(np.asarray(legs, float)[:3]) if legs is not None else tuple(LEG_SHADE * body)
    hip = 0.47 * h
    parts = []
    if not seated:
        for z, sign in ((-0.23 * w, 1.0), (0.23 * w, -1.0)):
            one = _Builder()
            _box(one, (0.4 * l, 0.235 * h, 0.19 * w), (0.0, 0.235 * h, z), leg)
            mesh = one.mesh()
            # One foot forward, the other back: a positive turn about z swings the foot to +x.
            parts.append(_swung(mesh, -sign * swing, (0.0, hip)) if swing else mesh)
    rest = _d1464(l, w, h, body, seated, seat_y, leg, legs_drawn=seated)
    parts.append(rest)
    if arms:
        shoulder = np.array([0.0, hip + 0.30 * h])
        hand = np.array(PUSH_HANDLE)
        reach = float(np.linalg.norm(hand - shoulder))
        pitch = math.degrees(math.atan2(hand[1] - shoulder[1], hand[0] - shoulder[0]))
        for z in (-0.42 * w, 0.42 * w):
            one = _Builder()
            _box(one, (0.5 * reach, 0.035 * h, 0.07 * w), (0.5 * reach, 0.0, z), ARM_RGB)
            mesh = _swung(one.mesh(), pitch, (0.0, 0.0))
            parts.append(ItemMesh(mesh.positions + np.array([*shoulder, 0.0], np.float32),
                                  mesh.normals, mesh.colors, mesh.indices))
    return _merged(parts)


def _d1464(length: float, width: float, height: float, rgb, seated: bool = False,
           seat_y: float = 0.5, leg=None, *, legs_drawn: bool = True) -> ItemMesh:
    """The D1464 mannequin's own build; *leg* overrides the trousers' colour and *legs_drawn*
    False leaves the standing legs out (a swung pair is added by the caller)."""
    l, w, h = length, width, height
    body = np.asarray(rgb, float)[:3]
    leg = tuple(LEG_SHADE * body) if leg is None else tuple(leg)
    out = _Builder()
    base = seat_y if seated else 0.47 * h       # where the torso starts
    for z in (-0.23 * w, 0.23 * w):
        if seated:
            knee = -0.4 * l + 0.25 * h
            thigh = (seat_y - 0.08 * h, seat_y)
            _box(out, (0.125 * h, 0.04 * h, 0.19 * w), (-0.4 * l + 0.125 * h, sum(thigh) / 2, z), leg)
            _box(out, (0.03 * h, 0.5 * thigh[0], 0.19 * w), (knee - 0.03 * h, 0.5 * thigh[0], z), leg)
        elif legs_drawn:
            _box(out, (0.4 * l, 0.235 * h, 0.19 * w), (0.0, 0.235 * h, z), leg)
    _box(out, (0.5 * l, 0.165 * h, 0.5 * w), (0.0, base + 0.165 * h, 0.0), tuple(body), shade_rgb(body, EDGE_SHADE))
    head = np.asarray(HEAD_RGB)
    _box(out, (0.2 * l, 0.03 * h, 0.1 * w), (0.0, base + 0.36 * h, 0.0), HEAD_RGB)
    _box(out, (0.5 * min(l, 0.14 * h), 0.07 * h, 0.07 * h), (0.0, base + 0.46 * h, 0.0), HEAD_RGB,
         shade_rgb(head, EDGE_SHADE))
    return out.mesh()


def vehicle_mesh(length: float, width: float, height: float, rgb) -> ItemMesh:
    """A van `length` x `width` x `height`, front at +x (D1465): four wheels, a dark chassis, a
    cargo body over the rear 0.7 in `rgb`, a cab over the front at `CAB_SHADE` and a windscreen
    on the cab's face (150 triangles, 316 vertices)."""
    l, w, h = length, width, height
    body = np.asarray(rgb, float)[:3]
    cab = CAB_SHADE * body
    out = _Builder()
    for x in (-0.32 * l, 0.32 * l):
        for z in (-(0.5 * w - 0.06 * w), 0.5 * w - 0.06 * w):
            _box(out, (0.12 * h, 0.12 * h, 0.06 * w), (x, 0.12 * h, z), TYRE_RGB)
    _box(out, (0.5 * l, 0.09 * h, 0.45 * w), (0.0, 0.21 * h, 0.0), tuple(0.35 * body))
    _box(out, (0.35 * l, 0.35 * h, 0.5 * w), (-0.15 * l, 0.65 * h, 0.0), tuple(body), shade_rgb(body, EDGE_SHADE))
    _box(out, (0.14 * l, 0.24 * h, 0.47 * w), (0.36 * l, 0.54 * h, 0.0), tuple(cab), shade_rgb(cab, EDGE_SHADE))
    x, gz = 0.5 * l + DECAL_LIFT_M, 0.38 * w
    out.polygon([(x, 0.5 * h, -gz), (x, 0.72 * h, -gz), (x, 0.72 * h, gz), (x, 0.5 * h, gz)],
                (1.0, 0.0, 0.0), GLASS_RGB)
    return out.mesh()


# A carrier (D1736): a moulded tray, a tote or a slatted crate in its type's colour, with pockets.
CARRIER_WALL_M = 0.012       # rim and wall thickness, at most a tenth of the smaller side
CARRIER_FLOOR = {"tray": 0.4, "tote": 0.12, "crate": 0.12}   # floor height, share of the height
POCKET_SHADE = 0.7           # a pocket's floor against the body
CRATE_SLATS = 3              # a crate's side is this many slats with gaps between


def _pocket_lines(values, half: float) -> list[float]:
    """The ribs between neighbouring pocket centres *values* along one axis: their midpoints."""
    v = sorted({round(x, 6) for x in values})
    return [0.5 * (a + b) for a, b in zip(v, v[1:]) if abs(b - a) > 1e-6 and abs(a) < half]


# D1802: a carrier a cell fills is tinted toward these by its state (empty keeps its colour).
FILL_TINT = {"partial": ((0.96, 0.72, 0.18), 0.45), "full": ((0.25, 0.68, 0.32), 0.55)}
ROUND_SIDES = 32            # a round outline, pocket or cup: a multiple of 4, a vertex on each axis


def _tinted(rgb, state) -> np.ndarray:
    body = np.asarray(rgb, float)[:3]
    if state in FILL_TINT:
        target, share = FILL_TINT[state]
        body = body + (np.asarray(target) - body) * share
    return body


def _ring_points(r: float, sides: int = ROUND_SIDES):
    a = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    return [(r * math.cos(v), r * math.sin(v)) for v in a]


def _cylinder(out: _Builder, cx: float, cz: float, r: float, y0: float, y1: float, rgb,
              sides: int = ROUND_SIDES, inner: float = 0.0) -> None:
    """An upright cylinder (a tube from radius *inner* when above 0) about (*cx*, *cz*)."""
    ring = _ring_points(r, sides)
    if inner <= 0.0:
        for y, n in ((y0, -1.0), (y1, 1.0)):
            out.polygon([(cx + u, y, cz + v) for u, v in ring], (0.0, n, 0.0), rgb)
    else:
        hole = _ring_points(inner, sides)
        for k in range(sides):
            j = (k + 1) % sides
            for y, n in ((y0, -1.0), (y1, 1.0)):
                out.polygon([(cx + ring[k][0], y, cz + ring[k][1]), (cx + ring[j][0], y, cz + ring[j][1]),
                             (cx + hole[j][0], y, cz + hole[j][1]), (cx + hole[k][0], y, cz + hole[k][1])],
                            (0.0, n, 0.0), rgb)
    for pts, sign in ((ring, 1.0), (_ring_points(inner, sides) if inner > 0 else None, -1.0)):
        if pts is None:
            continue
        for k in range(sides):
            j = (k + 1) % sides
            mx, mz = pts[k][0] + pts[j][0], pts[k][1] + pts[j][1]
            norm = math.hypot(mx, mz) or 1.0
            normal = (sign * mx / norm, 0.0, sign * mz / norm)
            out.polygon([(cx + pts[k][0], y0, cz + pts[k][1]), (cx + pts[j][0], y0, cz + pts[j][1]),
                         (cx + pts[j][0], y1, cz + pts[j][1]), (cx + pts[k][0], y1, cz + pts[k][1])],
                        normal, rgb)


def _pocket_outline(shape, x: float, z: float, angle: float) -> list:
    """The corners (x, z) of a pocket *shape* (`["rect", [l, w]]` or `["round", r]`) at mesh
    (*x*, *z*), turned *angle* degrees counter-clockwise seen from above (the cell's turn)."""
    kind, size = shape
    pts = _ring_points(size) if kind == "round" else [
        (-size[0] / 2, -size[1] / 2), (size[0] / 2, -size[1] / 2),
        (size[0] / 2, size[1] / 2), (-size[0] / 2, size[1] / 2)]
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    # The cell's (u, v) with v to the left is mesh (u, -v); turned in the cell's frame first.
    return [(x + u * c - v * s, z - (u * s + v * c)) for u, v in pts]


def described_carrier_mesh(length: float, width: float, height: float, rgb, look: dict,
                           state: str = "") -> ItemMesh:
    """A carrier drawn from its description (D1801-D1802): its outline (`["rect", [l, w]]`, or
    `["round", r]`; None: the row's *length* x *width*), a floor `CARRIER_FLOOR` of *height*
    and walls of its `wall` (none given: `CARRIER_WALL_M`) up to *height*, a crate's in slats,
    and each slot's pocket outline (its shape, turned by the slot's angle) as a darker floor.
    A slot's y is to the left of the carrier's x, as the cell places it: mesh z = -y. Tinted
    by *state* (`FILL_TINT`)."""
    body = _tinted(rgb, state)
    edge = shade_rgb(body, EDGE_SHADE)
    pocket_rgb = shade_rgb(body, POCKET_SHADE)
    kind, size = look.get("outline") or ["rect", [length, width]]
    floor = CARRIER_FLOOR[look["shape"]] * height
    out = _Builder()
    if kind == "round":
        r = float(size)
        t = float(look.get("wall") or min(CARRIER_WALL_M, 0.1 * r))
        _cylinder(out, 0.0, 0.0, r, 0.0, floor, tuple(body))
        if height > floor:
            _cylinder(out, 0.0, 0.0, r, floor, height, tuple(body), inner=max(r - t, 0.0))
    else:
        hl, hw = 0.5 * float(size[0]), 0.5 * float(size[1])
        t = float(look.get("wall") or min(CARRIER_WALL_M, 0.1 * min(hl, hw) * 2))
        _box(out, (hl, 0.5 * floor, hw), (0.0, 0.5 * floor, 0.0), tuple(body), edge)
        wall_h = height - floor
        if look["shape"] == "crate":
            gap = wall_h / (2 * CRATE_SLATS - 1)
            bands = [(floor + (2 * k) * gap, floor + (2 * k + 1) * gap) for k in range(CRATE_SLATS)]
            for z in (-hw + 0.5 * t, hw - 0.5 * t):
                for x in (-hl + 0.5 * t, hl - 0.5 * t):
                    _box(out, (0.5 * t, 0.5 * wall_h, 0.5 * t), (x, floor + 0.5 * wall_h, z), edge)
        else:
            bands = [(floor, height)] if wall_h > 0 else []
        for y0, y1 in bands:
            cy, hy = 0.5 * (y0 + y1), 0.5 * (y1 - y0)
            for z in (-hw + 0.5 * t, hw - 0.5 * t):
                _box(out, (hl, hy, 0.5 * t), (0.0, cy, z), tuple(body))
            for x in (-hl + 0.5 * t, hl - 0.5 * t):
                _box(out, (0.5 * t, hy, hw - t), (x, cy, 0.0), tuple(body))
    y = floor + DECAL_LIFT_M
    pockets = look.get("pockets") or ()
    for k, (x, v, angle) in enumerate(look["slots"]):
        shape = pockets[k] if k < len(pockets) else None
        if shape is None:
            continue                # a slot with no pocket shape is a place only
        corners = _pocket_outline(shape, float(x), -float(v), float(angle))
        out.polygon([(px, y, pz) for px, pz in corners], (0.0, 1.0, 0.0), pocket_rgb)
    return out.mesh()


TOOL_PLATE_RGB, TOOL_CUP_RGB, TOOL_STEM_RGB = (0.86, 0.87, 0.88), (0.08, 0.08, 0.09), (0.62, 0.64, 0.66)
TOOL_STEM_RADIUS_M = 0.02


def tool_mesh(look: dict, holding=()) -> ItemMesh:
    """A described tool (D1804, `handling.tool_look`): its origin the TCP at its cups' lips, y
    up. Each cup a cylinder of its radius and height, a cup in *holding* shortened to its
    `held` height (its lip raised); the plate on the cups, `handling.TOOL_PLATE_M` thick, of
    its shape about the flange's middle; a stem up from the plate's middle. A cup's y is to
    the left of the tool's x, as the cell turns it: mesh z = -y."""
    from nagasim.core.handling import TOOL_PLATE_M, TOOL_STEM_M

    out = _Builder()
    h, held, r = float(look["height"]), float(look["held"]), float(look["radius"])
    out_share = {int(c): float(s) for c, s in look.get("extend") or ()}    # D1896: placing
    for k, (x, y) in enumerate(look["cups"]):
        bottom = (h - held) * (1.0 - out_share.get(k, 0.0)) if k in holding else 0.0
        _cylinder(out, float(x), -float(y), r, bottom, h, TOOL_CUP_RGB, 16)
    ax, az = float(look["at"][0]), -float(look["at"][1])
    kind, size = look["plate"] or ["round", r]
    if kind == "round":
        _cylinder(out, ax, az, float(size), h, h + TOOL_PLATE_M, TOOL_PLATE_RGB)
    else:
        _box(out, (0.5 * float(size[0]), 0.5 * TOOL_PLATE_M, 0.5 * float(size[1])),
             (ax, h + 0.5 * TOOL_PLATE_M, az), TOOL_PLATE_RGB, shade_rgb(TOOL_PLATE_RGB, EDGE_SHADE))
    stem = float(look.get("stem", TOOL_STEM_M))     # D1815: up to a robot's flange when it has one
    if stem > 0:
        _cylinder(out, ax, az, TOOL_STEM_RADIUS_M, h + TOOL_PLATE_M, h + TOOL_PLATE_M + stem,
                  TOOL_STEM_RGB, 16)
    return out.mesh()


def carrier_mesh(length: float, width: float, height: float, rgb, look: dict) -> ItemMesh:
    """A carrier `length` x `width` x `height` in `rgb` (D1736), *look* as
    `nagasim.core.handling.carrier_look` gives it. A tray is a deep floor with a rim and ribs
    between its pockets; a tote a thin floor and full walls; a crate a thin floor and slatted
    walls. Each slot (x along, y across, from the middle) is a darker pocket floor; ribs run
    between the pockets of a full grid only, so loose offsets get floors and no ribs."""
    body = np.asarray(rgb, float)[:3]
    edge = shade_rgb(body, EDGE_SHADE)
    pocket = shade_rgb(body, POCKET_SHADE)
    hl, hw = 0.5 * length, 0.5 * width
    t = min(CARRIER_WALL_M, 0.1 * min(length, width))
    floor = CARRIER_FLOOR[look["shape"]] * height
    out = _Builder()
    _box(out, (hl, 0.5 * floor, hw), (0.0, 0.5 * floor, 0.0), tuple(body), edge)
    wall_h = height - floor
    if look["shape"] == "crate":
        gap = wall_h / (2 * CRATE_SLATS - 1)
        bands = [(floor + (2 * k) * gap, floor + (2 * k + 1) * gap) for k in range(CRATE_SLATS)]
        for z in (-hw + 0.5 * t, hw - 0.5 * t):        # corner posts keep the slats standing
            for x in (-hl + 0.5 * t, hl - 0.5 * t):
                _box(out, (0.5 * t, 0.5 * wall_h, 0.5 * t), (x, floor + 0.5 * wall_h, z), edge)
    else:
        bands = [(floor, height)]
    for y0, y1 in bands:
        cy, hy = 0.5 * (y0 + y1), 0.5 * (y1 - y0)
        for z in (-hw + 0.5 * t, hw - 0.5 * t):
            _box(out, (hl, hy, 0.5 * t), (0.0, cy, z), tuple(body))
        for x in (-hl + 0.5 * t, hl - 0.5 * t):
            _box(out, (0.5 * t, hy, hw - t), (x, cy, 0.0), tuple(body))
    slots = look.get("slots") or ()
    xs, zs = {round(s[0], 6) for s in slots}, {round(s[1], 6) for s in slots}
    if slots and len(xs) * len(zs) == len(slots):      # a full grid: ribs, and pockets between them
        rx, rz = _pocket_lines(xs, hl), _pocket_lines(zs, hw)
        rib = min(t, *(abs(b - a) * 0.25 for a, b in zip(sorted(xs), sorted(xs)[1:])),
                  *(abs(b - a) * 0.25 for a, b in zip(sorted(zs), sorted(zs)[1:])))
        rib_h = (height - floor) if look["shape"] == "tray" else 0.0
        if rib_h > 0:
            for x in rx:
                _box(out, (0.5 * rib, 0.5 * rib_h, hw - t), (x, floor + 0.5 * rib_h, 0.0), tuple(body))
            for z in rz:
                _box(out, (hl - t, 0.5 * rib_h, 0.5 * rib), (0.0, floor + 0.5 * rib_h, z), tuple(body))
        px = min((abs(b - a) for a, b in zip(sorted(xs), sorted(xs)[1:])), default=length - 2 * t)
        pz = min((abs(b - a) for a, b in zip(sorted(zs), sorted(zs)[1:])), default=width - 2 * t)
    else:
        px = pz = None
        rib = 0.0
    for x, z, _angle in slots:
        # A loose slot's pocket is a fifth of the carrier's smaller side: it marks the place only.
        sx = 0.5 * ((px - rib) if px is not None else 0.2 * min(length, width))
        sz = 0.5 * ((pz - rib) if pz is not None else 0.2 * min(length, width))
        sx, sz = min(sx, hl - t - abs(x)), min(sz, hw - t - abs(z))
        if sx <= 0 or sz <= 0:
            continue
        y = floor + DECAL_LIFT_M
        out.polygon([(x - sx, y, z - sz), (x + sx, y, z - sz), (x + sx, y, z + sz), (x - sx, y, z + sz)],
                    (0.0, 1.0, 0.0), pocket)
    return out.mesh()


# -- solids (D1850): an entity type whose `shape` is a solid fills its size with it ----------------

SOLID_SIDES = 24        # around the axis; the page bakes each solid type once, so its bytes stay small
SOLID_RINGS = 12        # from pole to pole of a sphere (half that on a dome, a capsule's caps)
TORUS_TUBE = 0.35       # a torus tube's radius as a share of the outer radius: the hole is 0.3 of it


def _grid_mesh(grid: np.ndarray, rgb, closed_rings: bool = False) -> ItemMesh:
    """Smooth-shaded quads between the rings of *grid* (rings, sides, 3), wrapped around the
    sides (and from the last ring to the first with *closed_rings*). Normals are the area
    weighted average of each vertex's faces, so an ellipsoid shades as one."""
    rings, sides = grid.shape[:2]
    pos = grid.reshape(-1, 3).astype(np.float64)
    tris = []
    last = rings if closed_rings else rings - 1
    for i in range(last):
        i2 = (i + 1) % rings
        for k in range(sides):
            k2 = (k + 1) % sides
            a, b, c, d = i * sides + k, i * sides + k2, i2 * sides + k2, i2 * sides + k
            tris.append((a, b, c))
            tris.append((a, c, d))
    idx = np.asarray(tris, np.int64)
    face = np.cross(pos[idx[:, 1]] - pos[idx[:, 0]], pos[idx[:, 2]] - pos[idx[:, 0]])
    normals = np.zeros_like(pos)
    for corner in range(3):
        np.add.at(normals, idx[:, corner], face)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(length > 1e-12, normals / np.maximum(length, 1e-12), (0.0, 1.0, 0.0))
    colors = np.tile((*np.asarray(rgb, float)[:3], 1.0), (len(pos), 1))
    return ItemMesh(pos.astype(np.float32), normals.astype(np.float32), colors.astype(np.float32),
                    idx.astype(np.uint32))


def _lathe(profile, half_x: float, half_z: float, rgb, closed_rings: bool = False) -> ItemMesh:
    """An upright solid of revolution: *profile* is `(y, share)` from the bottom up, *share* of
    the half length along x and of the half width along z, so the outline is an ellipse."""
    theta = np.linspace(0.0, 2.0 * math.pi, SOLID_SIDES, endpoint=False)
    ys = np.array([float(y) for y, _r in profile])[:, None]
    rs = np.array([float(r) for _y, r in profile])[:, None]
    grid = np.stack([rs * half_x * np.cos(theta), np.broadcast_to(ys, (len(profile), SOLID_SIDES)),
                     -rs * half_z * np.sin(theta)], axis=-1)
    return _grid_mesh(grid, rgb, closed_rings)


def _disc(y: float, half_x: float, half_z: float, up: bool, rgb) -> ItemMesh:
    """A flat ellipse at height *y*, facing up or down."""
    theta = np.linspace(0.0, 2.0 * math.pi, SOLID_SIDES, endpoint=False)
    ring = np.stack([half_x * np.cos(theta), np.full_like(theta, y), -half_z * np.sin(theta)], axis=-1)
    pos = np.vstack([(0.0, y, 0.0), ring])
    n = len(theta)
    idx = np.array([(0, 1 + k, 1 + (k + 1) % n) for k in range(n)], np.int64)
    if not up:
        idx = idx[:, ::-1]
    normals = np.tile((0.0, 1.0 if up else -1.0, 0.0), (len(pos), 1))
    colors = np.tile((*np.asarray(rgb, float)[:3], 1.0), (len(pos), 1))
    return ItemMesh(pos.astype(np.float32), normals.astype(np.float32), colors.astype(np.float32),
                    idx.astype(np.uint32))


def _arc(start: float, end: float, steps: int) -> np.ndarray:
    return np.linspace(start, end, max(2, steps) + 1)


def solid_mesh(shape: str, length: float, width: float, height: float, rgb) -> ItemMesh:
    """The solid *shape* (`entity_forms.SOLIDS`) filling *length* x *width* x *height* m in *rgb*,
    in the item frame (x along the length, y up from 0, z across). A round solid fills its full
    size: it touches a neighbour at a point or a line only, so it needs no seam (a 0.07 m product
    seamed is 0.04 m). The cube is the plain chamfered box, seamed as a carton is. The sphere and
    dome rest on their lowest point, the capsule lies along the length, the torus lies flat."""
    hx, hz, h = 0.5 * float(length), 0.5 * float(width), float(height)
    if shape == "cube":
        return carton_mesh(seamed(length), seamed(width), h, rgb, "plain")
    if shape == "sphere":
        phi = _arc(-0.5 * math.pi, 0.5 * math.pi, SOLID_RINGS)
        return _lathe([(0.5 * h * (1.0 + math.sin(a)), math.cos(a)) for a in phi], hx, hz, rgb)
    if shape == "hemisphere":           # a dome, flat side down
        phi = _arc(0.0, 0.5 * math.pi, SOLID_RINGS // 2)
        return _merged([_lathe([(h * math.sin(a), math.cos(a)) for a in phi], hx, hz, rgb),
                        _disc(0.0, hx, hz, False, rgb)])
    if shape == "cylinder":
        return _merged([_lathe([(0.0, 1.0), (h, 1.0)], hx, hz, rgb),
                        _disc(0.0, hx, hz, False, rgb), _disc(h, hx, hz, True, rgb)])
    if shape == "cone":
        return _merged([_lathe([(0.0, 1.0), (h, 0.0)], hx, hz, rgb), _disc(0.0, hx, hz, False, rgb)])
    if shape == "torus":
        tube = _arc(-math.pi, math.pi, SOLID_RINGS)[:-1]     # closed: the last ring is the first
        return _lathe([(0.5 * h * (1.0 + math.sin(a)), (1.0 - TORUS_TUBE) + TORUS_TUBE * math.cos(a))
                       for a in tube], hx, hz, rgb, closed_rings=True)
    if shape == "capsule":              # lying along x: round across, its ends half ellipsoids
        cap = min(hx, max(hz, 0.5 * h))
        straight = hx - cap
        rings = [(-straight - cap * math.cos(a), math.sin(a)) for a in _arc(0.0, 0.5 * math.pi, SOLID_RINGS // 2)]
        rings += [(straight + cap * math.sin(a), math.cos(a)) for a in _arc(0.0, 0.5 * math.pi, SOLID_RINGS // 2)]
        theta = np.linspace(0.0, 2.0 * math.pi, SOLID_SIDES, endpoint=False)
        xs = np.array([x for x, _r in rings])[:, None]
        rs = np.array([r for _x, r in rings])[:, None]
        grid = np.stack([np.broadcast_to(xs, (len(rings), SOLID_SIDES)),
                         0.5 * h + rs * 0.5 * h * np.sin(theta), -rs * hz * np.cos(theta)], axis=-1)
        return _grid_mesh(grid, rgb)
    raise ValueError(f"unknown solid {str(shape)[:20]!r}")


def box_mesh(w: float, h: float, d: float, rgb, form: str = "") -> ItemMesh:
    """A load box (`scene3d.BoxRow`): the carton `stack_mesh` draws, or, for a solid *form*
    (D1850), that solid at the box's size (*w* along x, *h* up, *d* across)."""
    solid = solid_of(form)
    if solid is not None:
        return solid_mesh(solid, w, d, h, rgb)
    return stack_mesh(w, h, d, rgb)


# -- the renderer's item meshes, shared with the hosted 3D page (plan P2a, Task 4) -----------------

ITEM_SEAM_M = 0.015   # each drawn item box is this much smaller per side in length and width: a visible seam; positions stay real (D1447)
SEAT_CUSHION_M = 0.5        # the seat height a sized carton or pallet sits at on a seat (D1468)


def seamed(d: float) -> float:
    """A box dimension drawn with a seam on both sides, never under half the real size."""
    return max(d - 2.0 * ITEM_SEAM_M, 0.5 * d)


def item_mesh(form: str | None, size, rgb, seated=False, wear=None) -> ItemMesh:
    """The mesh of a sized item of *form* (`ItemForms.forms`) at *size* (length, width,
    height) in *rgb* (0..1), as the 3D view draws it (D1459): a pallet in pine, a person or a
    van at its full size, else a carton (a `prop` with no mesh of its own, or any other form,
    a plain box), seamed on length and width. A prop's shipped mesh is the caller's. For a
    person, *seated* may be a pose name (`POSES`, D1714), or `lie@<mesh key>` lying on that
    shipped mesh (a stretcher, `people3d.on_prop`), and *wear* its role's `(top, legs)`."""
    length, width, height = (float(v) for v in size)
    tool = handling.look_of_tool(form)
    if tool is not None:        # a PICKCELL's tool, its holding cups shortened (D1804)
        return tool_mesh(tool, tuple(tool.get("holding") or ()))
    carrier = handling.look_of_form(form)
    if carrier is not None:     # a carrier keeps its pockets where the slots are: no seam (D1736)
        state = seated if isinstance(seated, str) else ""      # its fill state (D1802)
        if "outline" in carrier:
            return described_carrier_mesh(length, width, height, rgb, carrier, state)
        return carrier_mesh(length, width, height, _tinted(rgb, state) if state else rgb, carrier)
    solid = solid_of(form)
    if solid is not None:       # D1850: the type's own solid, at its full size
        return solid_mesh(solid, length, width, height, rgb)
    if form == "pallet":  # an EUR pallet in pine, whatever the type's colour; no lid (D1463)
        return pallet_mesh(seamed(length), seamed(width), height)
    # People and vans are built at their full size: no seam, since they never stand
    # end to end on a belt, and a mannequin's height is the point of drawing one.
    if form == "person":
        if isinstance(seated, str) and "@" in seated:     # D1714: lying on a prop, baked once
            from nagasim.scene import people3d

            pose, prop = seated.split("@", 1)
            return people3d.on_prop(person_mesh(length, width, height, rgb, pose=pose, wear=wear), prop)
        if isinstance(seated, str) or wear is not None:
            return person_mesh(length, width, height, rgb, seated is True, SEAT_CUSHION_M,
                               pose=seated if isinstance(seated, str) else None, wear=wear)
        return person_mesh(length, width, height, rgb, bool(seated), SEAT_CUSHION_M)
    if form == "vehicle":
        return vehicle_mesh(length, width, height, rgb)
    look = "carton" if form == "carton" else "plain"
    return carton_mesh(seamed(length), seamed(width), height, rgb, look)


def stack_mesh(w: float, h: float, d: float, rgb) -> ItemMesh:
    """A carton standing on a pallet (`scene3d.stack_rows`): *w* along x, *d* across, *h* up,
    seamed on length and width; height stays so tops and layers keep their real place."""
    return carton_mesh(seamed(w), seamed(d), h, rgb, "carton")


def faded(rgb, share: float, target) -> np.ndarray:
    """*rgb* (a 0..1 triple or rows of them) mixed *share* of the way toward *target* (D1499)."""
    rgb = np.asarray(rgb, np.float32)
    return rgb + (np.asarray(target, np.float32) - rgb) * share
