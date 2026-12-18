"""People drawn by state in the 3D view and on the hosted 3D page (D1714). Display only.

A person token or a staff unit drawn as a person takes a pose from what it is doing, read off the
frame and the asset meshes' `slots` (the manifest's, which the offline film reads too):

- a patient served or queued at a place whose mesh has a `lie` slot lies on it (the first one: a
  queued one has no row of its own there, so it is added);
  at a place with a `patient_seat` slot it sits there;
- a person queueing at a block placed inside a waiting room (a mesh with `r<row>c<col>_seat_<k>`
  slots) takes its chairs in order;
- a staff unit standing at a place with a `lie` slot stands at the bed's side facing it (one side,
  then the other, then the foot); at a place with a staff seat (`STAFF_SEAT`) it sits;
- a unit carrying an entity whose role pushes a prop (the manifest's `people` table, `push`) is
  drawn pushing, and the carried person is drawn lying on the prop ahead of it, the prop baked into
  that one template (`on_prop`, pose `lie@<prop>`), so the gait phases stay small (a carried entity
  has no row of its own otherwise, #2075);
- anyone walking swings its legs by the metres walked on its leg (`gait_pose`): a flipbook of
  `item3d.GAIT_PHASES` meshes, so no joint row is written to a page's run file.

Role colours are library data: the mesh manifest's `people` table, keyed `"<library>/<fleet>"` for
a staff pool placed from a library and `"<library>/<ENTITY TYPE>"` for an entity type of a
library the model places assets from. Pure: numpy and the GLB reader, no Qt.
"""
from __future__ import annotations

import dataclasses
import functools
import re

import numpy as np

from nagasim.scene import item3d, scene3d
from nagasim.scene.provider import provider

__all__ = ["STRIDE_M", "STAFF_SEAT", "PATIENT_SEAT", "BED_SIDE_M", "HEAD_SHIFT_M", "Places",
           "gait_pose", "people_table", "fleet_look", "entity_looks", "look_mesh", "hex_rgb",
           "carried_entities", "NEAR_M", "WAITING_SEAT", "on_prop"]

STRIDE_M = 1.4              # one gait cycle (two steps) at a walk
# The offline film's bed-side spots (`film3d.trace_plan`): a side is this far from the bed's axis,
# level with a point this far from the lie slot toward the head.
BED_SIDE_M, HEAD_SHIFT_M = 0.85, 0.3
NEAR_M = 1.0                # a staff unit parked this close to a place's footprint takes its seats
FOOT_M = 1.5                # the foot spot, past the lie slot's centre away from the head
STAFF_SEAT = re.compile(r"^(chair_\d+_seat|nurse_seat|clerk_seat|console_seat|seat)$")
PATIENT_SEAT = re.compile(r"^patient_seat(_\d+)?$")
WAITING_SEAT = re.compile(r"^r\d+c\d+_seat_\d+$")     # a waiting room's chairs, row and column


def hex_rgb(text: str) -> tuple[float, float, float]:
    value = str(text).lstrip("#")
    return tuple(int(value[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def gait_pose(metres: float, kind: str = "walk") -> str:
    """The gait phase of someone *metres* along its way: `walk<k>` (or `push<k>`), one phase per
    eighth of `STRIDE_M` (any sign: the cycle wraps). Read from the distance, not the clock, so a
    seek, a slower sample rate and both runs of a page show the same stride at the same place."""
    k = int(float(metres) // (STRIDE_M / item3d.GAIT_PHASES)) % item3d.GAIT_PHASES
    return f"{kind}{k}"


def people_table() -> dict:
    return provider().mesh_manifest().get("people") or {}


def _library_of(document, instance: str) -> str | None:
    block = getattr(document, "blocks", {}).get(instance)
    if block is None or block.type != "SUBMODEL":
        return None
    return provider().provenance_of(document, str(block.params.get("definition", ""))).get("library")


def fleet_look(document, fleet: str, table: dict | None = None) -> dict | None:
    """The `people` entry of *fleet* (`<instance>/<name>`), a staff pool placed from a library,
    or None: a fleet of the model's own keeps its box."""
    instance, _, bare = str(fleet).partition("/")
    if not bare:
        return None
    library = _library_of(document, instance)
    return None if library is None else (people_table() if table is None else table).get(
        f"{library}/{bare}")


def entity_looks(document, table: dict | None = None) -> dict:
    """`{TYPE: (top rgb, legs rgb)}` of the model's entity types a library it places assets from
    dresses (a patient's gown)."""
    table = people_table() if table is None else table
    if not table:
        return {}
    libraries = {_library_of(document, name) for name, block in
                 (getattr(document, "blocks", None) or {}).items() if block.type == "SUBMODEL"}
    out = {}
    for row in getattr(document, "entities", None) or ():
        name = str(row.get("name", "")).upper() if isinstance(row, dict) else ""
        for library in libraries - {None}:
            look = table.get(f"{library}/{name}")
            if look:
                out[name] = (hex_rgb(look["top"]), hex_rgb(look["legs"]))
    return out


@functools.lru_cache(maxsize=None)
def look_mesh(key: tuple) -> item3d.ItemMesh:
    """The mesh of a staff unit's template key `("person", top, legs, pose)`: the mannequin in its
    role's colours and pose."""
    _kind, top, legs, pose = key
    return item3d.person_mesh(*item3d_size(), hex_rgb(top), pose=pose,
                              wear=(hex_rgb(top), hex_rgb(legs)))


def on_prop(person: item3d.ItemMesh, prop: str) -> item3d.ItemMesh:
    """*person* (lying, head toward +x) on the shipped mesh *prop*'s `lie` slot, feet first: its
    head toward the prop's `push_handle` (-x), and the prop under it, its origin the template's.
    The person alone when the prop does not load."""
    lie = _slots(prop).get("lie") or {}
    turned = item3d._turned(person, np.diag([-1.0, 1.0, -1.0]).astype(np.float32),
                            (float(lie.get("x", 0.0)), float(lie.get("y", 0.0)), float(lie.get("z", 0.0))))
    baked = prop_mesh(prop, 0.0)
    return turned if baked is None else item3d._merged([baked, turned])


def item3d_size() -> tuple[float, float, float]:
    from nagasim.core.entity_forms import PERSON_M

    return tuple(float(v) for v in PERSON_M)


def ahead(prop: str) -> float:
    """How far ahead of its pusher a pushed *prop*'s origin is: its `push_handle` at the hands."""
    handle = _slots(prop).get("push_handle") or {"x": 0.0}
    return item3d.PUSH_HANDLE[0] - float(handle["x"])


def _slots(key: str) -> dict:
    return ((provider().mesh_manifest().get("meshes") or {}).get(key) or {}).get("slots") or {}


def prop_mesh(key: str, shift: float) -> item3d.ItemMesh | None:
    """The shipped mesh *key* as one vertex-coloured mesh, moved *shift* metres along +x, without
    its `lamp` node (a prop has no state to show); None when it does not load."""
    return _prop_mesh(provider(), key, shift)


# Keyed by the provider so a cache filled under one provider is not served after set_provider.
@functools.lru_cache(maxsize=None)
def _prop_mesh(source, key: str, shift: float) -> item3d.ItemMesh | None:
    from nagasim.scene.glb import read_glb

    path = source.mesh_file(key)
    try:
        nodes = read_glb(path) if path is not None else []
    except (OSError, ValueError):
        return None
    parts = []
    for name, matrix, prims in nodes:
        if name == "lamp":
            continue
        matrix = np.asarray(matrix, float)
        for positions, normals, indices, material in prims:
            p = np.asarray(positions, float) @ matrix[:3, :3].T + matrix[:3, 3] + (shift, 0.0, 0.0)
            n = np.asarray(normals, float) @ matrix[:3, :3].T
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
            rgb = [encode_srgb(c) for c in material["color"][:3]]
            colors = np.tile([*rgb, 1.0], (len(p), 1))
            parts.append(item3d.ItemMesh(p.astype(np.float32), n.astype(np.float32),
                                         colors.astype(np.float32),
                                         np.asarray(indices, np.uint32).reshape(-1, 3)))
    return item3d._merged(parts) if parts else None


def encode_srgb(c: float) -> float:
    c = min(max(float(c), 0.0), 1.0)
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1.0 / 2.4) - 0.055


def carried_entities(state: dict) -> dict:
    """`{(fleet, unit): (entity id, e_type)}` of the units carrying an entity: an entity in
    transit on the same path, at the same progress, as the unit (the #2075 rule)."""
    by_path: dict = {}
    for eid, (_src, _dst, progress, e_type, path, _branch) in (state.get("in_transit") or {}).items():
        if path:
            by_path.setdefault(tuple(path), []).append((float(progress), eid, e_type))
    out = {}
    for unit, (path, progress, mover_state) in (state.get("movers") or {}).items():
        if mover_state != "loaded":
            continue
        for p, eid, e_type in by_path.get(tuple(path), ()):
            if abs(p - float(progress)) < 1e-6:
                out[unit] = (eid, e_type)
                break
    return out


@dataclasses.dataclass(frozen=True)
class Spot:
    """A place a person takes at an asset: plan point, height, yaw and what it does there."""

    x: float
    z: float
    y: float
    yaw: float
    pose: str


class Places:
    """Where people lie, sit and stand at the scene's drawn assets, from their meshes' slots."""

    def __init__(self, scene):
        manifest = provider().mesh_manifest()
        files = _mesh_keys()
        self.beds: dict = {}         # block -> lie Spot
        self.patient_seats: dict = {}  # block -> [Spot]
        self.staff_seats: dict = {}    # block -> [Spot]
        self.waiting_seats: dict = {}  # block -> [Spot], front row first
        self.sides: dict = {}        # block -> [Spot] round its bed
        self.rows: dict = {}         # block -> AssetRow
        for row in scene.assets:
            key = files.get(_norm(row.mesh)) if row.mesh else None
            slots = ((manifest.get("meshes") or {}).get(key) or {}).get("slots") or {} if key else {}
            if not slots:
                continue
            self.rows[row.name] = row
            for name, slot in slots.items():
                spot = _placed(row, slot)
                if name == "lie" or name.endswith("_lie"):
                    self.beds.setdefault(row.name, dataclasses.replace(spot, pose="lie"))
                elif PATIENT_SEAT.match(name):
                    self.patient_seats.setdefault(row.name, []).append(dataclasses.replace(spot, pose="sit"))
                elif WAITING_SEAT.match(name):
                    self.waiting_seats.setdefault(row.name, []).append(dataclasses.replace(spot, pose="sit"))
                elif STAFF_SEAT.match(name):
                    self.staff_seats.setdefault(row.name, []).append(dataclasses.replace(spot, pose="sit"))
            bed = self.beds.get(row.name)
            if bed is not None:
                self.sides[row.name] = _bed_sides(bed)

    def __bool__(self) -> bool:
        return bool(self.beds or self.patient_seats or self.staff_seats or self.waiting_seats)

    def at(self, x: float, z: float, margin: float = 0.0) -> str | None:
        """The block whose drawn footprint, grown by *margin* metres, holds plan point (*x*, *z*),
        if it has slots."""
        for name, row in self.rows.items():
            dx, dz = scene3d._rotate_y(x - row.x, z - row.z, -row.yaw)
            if abs(dx) <= 0.5 * row.w + margin and abs(dz) <= 0.5 * row.d + margin:
                return name
        return None


def _norm(path) -> str:
    from pathlib import Path

    try:
        return str(Path(path).resolve()).lower()
    except (OSError, ValueError):
        return str(path).lower()


def _mesh_keys() -> dict:
    """`{resolved GLB path: manifest key}` of every shipped mesh and its themed guises."""
    return _mesh_keys_of(provider())


# Keyed by the provider, as `_prop_mesh`; one entry, so a switch drops the old provider's table.
@functools.lru_cache(maxsize=1)
def _mesh_keys_of(source) -> dict:
    manifest = source.mesh_manifest()
    out = {}
    themes = [""] + list(manifest.get("themes") or {})
    for key in manifest.get("meshes") or {}:
        for theme in themes:
            path = source.mesh_file(key, theme)
            if path is not None:
                out.setdefault(_norm(path), key)
    return out


def _placed(row, slot: dict) -> Spot:
    """A manifest slot (the mesh's own x, height, z and yaw) of the asset drawn as *row*."""
    ox, oz = scene3d._rotate_y(float(slot.get("x", 0.0)), float(slot.get("z", 0.0)), row.yaw)
    return Spot(row.x + ox, row.z + oz, float(slot.get("y", 0.0)),
                row.yaw + float(slot.get("yaw", 0.0)), "")


def _bed_sides(bed: Spot) -> list[Spot]:
    """The film's bed-side spots of a lie slot (head toward its yaw): both sides level with a
    point `HEAD_SHIFT_M` toward the head, facing the bed, then the foot, facing the head. The side
    toward the slot's local -z comes first: the exam bay's open side, where its `hand` slot is."""
    ax, az = scene3d._rotate_y(1.0, 0.0, bed.yaw)
    cx, cz = bed.x + ax * HEAD_SHIFT_M, bed.z + az * HEAD_SHIFT_M
    out = []
    for sign in (-1.0, 1.0):
        px, pz = cx - az * BED_SIDE_M * sign, cz + ax * BED_SIDE_M * sign
        out.append(Spot(px, pz, 0.0, scene3d._heading_yaw(px, pz, cx, cz) or 0.0, "stand"))
    fx, fz = bed.x - ax * FOOT_M, bed.z - az * FOOT_M
    out.append(Spot(fx, fz, 0.0, bed.yaw, "stand"))
    return out
