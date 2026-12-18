"""The 3D run's frame producer (engine 3D export, phase 2): a recorded run swept at a fixed rate
into rows and part rows with stable ids, and a shared template table.

`sample` sweeps a `ViewSampler` forward; `Motion` turns the samples into per-sample rows
(`{id: (template, x, y, z, yaw_deg, scale)}`) and part rows (`{(owner, part): (4x4, shown,
colour + 1)}`), ids as the page's run file writes them: an entity row's id is its place of first
appearance, `1 << 30` marks a vehicle (`fleet << 12 | unit`), `2 << 30` a load box or tool and
`3 << 30` a posed asset (its block's index). The page's encoder (`product.page3d.run`) quantises
these; `Motion.frames` gives them unquantised, in `read_run`'s shape, for the glTF writer.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from nagasim.scene import scene3d
from nagasim.scene import yard3d
from nagasim.scene.frames3d import ViewSampler
from nagasim.scene.provider import provider
from nagasim.scene.slice import RATES

__all__ = ["ASSET", "COLOUR_SHIFT", "LOAD", "LOW", "Motion", "SHOWN", "Sample", "Tables", "VEHICLE",
           "mesh_nodes", "quaternion", "record_motion", "rigid", "sample", "tables"]

SHOWN = 1               # a part row's flags: bit 0 shown, the lamp colour + 1 from bit 8
COLOUR_SHIFT = 8

VEHICLE, LOAD, ASSET = 1, 2, 3      # an id's kind, `id >> 30`; an entity's is 0
LOW = (1 << 30) - 1     # an id's n, below its kind
_ASSET = ASSET << 30
_RIGID_TOL = 1e-4
_EYE = np.eye(4)


@dataclass(frozen=True)
class Tables:
    blocks: tuple[str, ...]
    pads: tuple[str, ...]
    counters: tuple[str, ...]


def tables(sampler) -> Tables:
    """The drawn blocks (sorted), the blocks with a pad room (sorted) and the counter graphics'
    ids in list order: what the file's indices point into. The file never holds these names.
    A kind Studio hides by its group has none: no pad with `pads` hidden, no counter
    with `graphics` hidden."""
    context = sampler.context
    kinds = sampler.hidden[0]
    counters = () if "graphics" in kinds else tuple(
        item["id"] for item in context.scene.graphics
        if item["kind"] == "counter" and isinstance(item.get("id"), str))
    pads = () if "pads" in kinds else tuple(sorted(context.pad_rooms))
    return Tables(blocks=tuple(sorted(context.places)), pads=pads, counters=counters)


# -- sampling -------------------------------------------------------------------------------------

@dataclass
class Sample:
    tokens: list        # (id, key, x, y, z, yaw, scale)
    movers: list        # MoverRow
    poses: dict         # {block: ({part: 4x4}, hidden)}
    states: dict
    fills: dict
    pads: dict          # {block: PadRow}
    signs: dict
    agents: bool
    load: dict          # {block: entity rows at it}
    t: float = 0.0      # its model time
    # #2211, D1897: the grips since the sample before: (time, {row id: (x, y, z, yaw)}, poses)
    keys: list = field(default_factory=list)


def sample(sampler, start: float, length: float, spu: float, counters: bool,
           limit: int | None, series: dict | None = None,
           count: int | None = None, step: float | None = None, posed: bool = True) -> list[Sample]:
    """One sweep forward at `RATES[0]` samples a model second (*step* model time units apart
    instead for the coarse pass; *count* samples, default the window's). The view would pause on
    a frame over the draw guard; the page cannot, so such a loop is refused (*limit* None: no
    guard). *posed* False leaves the jointed assets out (the coarse pass draws no part). Each
    sweep starts with no charger bay held (C1 M1), so a sampler used before gives the same bytes."""
    sampler.poser.bay_slots = {}
    sampler.poser.arrivals, sampler.poser._seen_at = {}, None     # D1689: who stood first, this sweep
    sampler.poser._belt_seen_at = None                            # D1691: no catch-up carried over
    if step is None:
        step = 1.0 / (RATES[0] * spu)
    if count is None:
        count = int(math.floor(length / step + 1e-9)) + 1
    forms = sampler.sizes.forms
    out = []
    flow = getattr(sampler, "flow", None)
    grips = sorted((g[0], eid, g[1]) for eid, g in (flow.grips.items() if flow is not None else ())
                   if start < g[0] < start + (count - 1) * step) if posed else []
    g = 0
    for k in range(count):
        t = start + k * step
        keys = []
        # #2211, D1897: each grip inside the step to this sample, posed at its own time (before
        # this sample's, so the poser goes forward in time): the product row, its cell's tool
        # row and its cell's parts, so the page meets the product before it lifts it.
        while g < len(grips) and grips[g][0] < t:
            tg, eid, cell = grips[g]
            g += 1
            if tg <= t - step:
                continue
            at, _boxes = sampler.frame(tg)
            rows = {}
            for row in at.tokens:
                if row.id == eid or (row.kind == "tool" and row.block == cell):
                    _key, y, _scale = scene3d.token_draw(row, forms)
                    rows[2 << 30 | row.id if row.kind == "tool" else row.id] = (
                        row.x, y, row.z, row.yaw or 0.0)
            pose = sampler.poses(tg).get(cell)
            keys.append((tg, rows, {cell: pose} if pose is not None else {}))
        frame, boxes = sampler.frame(t)
        poses = sampler.poses(t) if posed else {}
        drawn = len(frame.tokens) + len(boxes)
        if limit is not None and drawn > limit:
            raise ValueError(f"At {t:g} the loop draws {drawn} items, over the draw guard's {limit}.")
        if (any(not 0 <= row.id < 1 << 30 for row in frame.tokens)
                or any(not 0 <= box.id < 1 << 30 for box in boxes)):
            raise ValueError(f"An entity id of {1 << 30:,} or more cannot be written.")
        tokens = []
        load: dict[str, int] = {}
        for row in frame.tokens:
            key, y, scale = scene3d.token_draw(row, forms)
            # D1806: a PICKCELL's tool is no entity: it rides as a load box does, out of the heat.
            rid = 2 << 30 | row.id if row.kind == "tool" else row.id
            tokens.append((rid, key, row.x, y, row.z, row.yaw or 0.0, scale))
            if row.block:
                load[row.block] = load.get(row.block, 0) + 1
        yard = getattr(sampler, "yard", None)
        if yard is not None and "items" not in sampler.hidden[0]:
            # D2075: a pile block draws slabs, not rows; its tap card counts what lies on its piles.
            for block, counts in yard.counts(t).items():
                if block not in sampler.hidden[1]:
                    load[block] = load.get(block, 0) + sum(counts)
        for box in boxes:
            key, y = scene3d.box_draw(box)
            tokens.append((2 << 30 | box.id, key, box.x, y, box.z, box.yaw, 1.0))
        out.append(Sample(tokens=tokens, movers=list(frame.movers), poses=poses,
                          states=dict(frame.states), fills=dict(frame.fills),
                          pads={row.block: row for row in frame.pads},
                          signs=sampler.counter_texts(t, series) if counters else {},
                          agents=bool(frame.agents), load=load, t=t, keys=keys))
    return out


def rigid(matrix) -> bool:
    r = np.asarray(matrix, float)[:3, :3]
    return bool(np.allclose(r.T @ r, np.eye(3), atol=_RIGID_TOL, rtol=0.0)
                and np.linalg.det(r) > 0.0)


def quaternion(matrix) -> tuple[float, float, float, float]:
    """(qx, qy, qz, qw) of a rotation matrix's 3x3, unit length, `qw >= 0`."""
    m = np.asarray(matrix, float)
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = (float(v) for v in m[:3, :3].ravel())
    trace = m00 + m11 + m22
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = ((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s)
    elif m00 > m11 and m00 > m22:
        s = 2.0 * math.sqrt(1.0 + m00 - m11 - m22)
        q = (0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
    elif m11 > m22:
        s = 2.0 * math.sqrt(1.0 + m11 - m00 - m22)
        q = ((m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s)
    else:
        s = 2.0 * math.sqrt(1.0 + m22 - m00 - m11)
        q = ((m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s)
    n = math.sqrt(sum(v * v for v in q))
    q = tuple(v / n for v in q)
    return tuple(-v for v in q) if q[3] < 0.0 else q


def mesh_nodes(path: str) -> list[str] | None:
    """The node names of the GLB at *path* in file order (a part row's index), None when it
    does not load."""
    from nagasim.scene.glb import read_glb

    try:
        return [node[0] for node in read_glb(path)]
    except (OSError, ValueError):
        return None


# -- the motion: ids, templates, poses ------------------------------------------------------------

class Motion:
    """Every sample's rows and part rows with ids and template indices. A *seed*'s templates come
    first with their indices, so several runs share one template table (plan P2c). A subclass
    adds its own per-sample state in `_sampled`, called inside the sweep so its colours take
    their indices in the order they are first met."""

    def __init__(self, samples: list[Sample], blocks: Sequence[str], poser, status: dict,
                 hidden: tuple = (frozenset(), frozenset()), seed: Motion | None = None):
        self.templates: list[tuple] = list(seed.templates) if seed else []
        self.template_parts: list[int] = list(seed.template_parts) if seed else []
        self._template_at: dict = dict(seed._template_at) if seed else {}
        self.colors: list[str] = []
        self._color_at: dict = {}
        self.most: dict[int, int] = {}
        # The block indices and the hidden rule, read by a subclass too (`unposed` None: every block).
        block_at = self.block_at = {name: i for i, name in enumerate(blocks)}
        fleets = sorted({m.fleet for s in samples for m in s.movers})
        if len(fleets) >= 1 << 18:
            raise ValueError(f"A loop of {1 << 18:,} fleets or more cannot be written.")
        fleet_at = {name: i for i, name in enumerate(fleets)}
        self.fleets = fleets            # a vehicle row's fleet index points into this (D1702)
        nodes: dict[str, list[str] | None] = {}
        rig_parts: dict[int, int] = {}
        unrigid: set[int] = set()
        self.rows: list[dict] = []      # {id: (template, x, y, z, yaw, scale)}
        self.parts: list[dict] = []     # {(owner, part): (4x4, shown, colour + 1)}
        self.times: list[float] = []    # each sample's model time
        # #2211, D1897: per sample, the grips since the sample before: (time, {row id: (x, y, z,
        # yaw)}, {(owner, part): 4x4}), ids as the rows'
        self.keys: list[list] = []
        # Each sample's block states and fills ({block: fraction}), for the animated file's extras.
        self.block_states: list[dict] = [one.states for one in samples]
        self.block_fills: list[dict] = [one.fills for one in samples]
        unposed = self.unposed = hidden[1] if "equipment" not in hidden[0] else None
        self.moved: list[int] = []      # per sample: entity rows and load boxes moved (D1629)
        self.stirred: list[int] = []    # per sample: rows moved, vehicles too, and rows drawn
        serial: dict[int, int] = {}     # an entity's id -> its place of first appearance (M1)
        self.fixtures: set[int] = set()     # the rows of crane parts and pile footprints (D2073)
        before: dict = {}
        for one in samples:
            rows, parts = {}, {}
            for rid, key, x, y, z, yaw, scale in one.tokens:
                low = rid & LOW
                rid = rid >> 30 << 30 | serial.setdefault(low, len(serial))
                rows[rid] = (self._template(key, 0), x, y, z, yaw, scale)
                if rid >> 30 == 2 and yard3d.is_fixture(low):
                    self.fixtures.add(rid)
            for mover in one.movers:
                if not 0 <= mover.unit < 1 << 12:
                    raise ValueError(f"A fleet of {1 << 12:,} vehicles or more cannot be written.")
                rid = 1 << 30 | fleet_at[mover.fleet] << 12 | mover.unit
                key = scene3d.mover_draw(mover)
                names = None
                if key[0] == "mesh":
                    if key[1] not in nodes:
                        nodes[key[1]] = mesh_nodes(key[1])
                    names = nodes[key[1]]
                    if names is None:       # as `render3d`: a mesh that does not load is a box
                        key = ("vehicle", str(mover.state), float(mover.length_m))
                rows[rid] = (self._template(key, len(names or ())), mover.x, 0.0, mover.z,
                             mover.yaw, 1.0)
                if names:
                    posed = dict(mover.parts)
                    lamp = self._color(status.get(scene3d.mover_lamp(mover), status["off"]))
                    for p, name in enumerate(names):
                        matrix = posed.get(name, _EYE)
                        if not rigid(matrix):
                            unrigid.add(rid)
                        parts[(rid, p)] = (matrix, name not in mover.hidden,
                                           lamp + 1 if name == "lamp" else 0)
            for block, (matrices, hidden_parts) in one.poses.items():
                order = poser.parts.get(block)
                if block not in block_at or not order or unposed is None or block in unposed:
                    continue
                owner = _ASSET | block_at[block]
                rig_parts[owner] = len(order)
                for p, name in enumerate(order):
                    matrix = matrices.get(name, _EYE)
                    if not rigid(matrix):
                        unrigid.add(owner)
                    parts[(owner, p)] = (matrix, name not in hidden_parts, 0)
            counts: dict[int, int] = {}
            for row in rows.values():
                counts[row[0]] = counts.get(row[0], 0) + 1
            for template, n in counts.items():
                self.most[template] = max(self.most.get(template, 0), n)
            # D1629: an item seen moving is an entity row or load box (no vehicle) whose place
            # changed since the sample before.
            stirred = 0
            went = []                   # those rows, in row order
            for rid, row in rows.items():
                was = before.get(rid)
                if was is not None and (was[1] != row[1] or was[3] != row[3]):
                    stirred += 1
                    if rid >> 30 != 1 and rid not in self.fixtures:
                        went.append(row)
            self.moved.append(len(went))
            self.stirred.append(stirred * (1 << 20) + len(rows))
            before = rows
            self.rows.append(rows)
            self.parts.append(parts)
            self.times.append(one.t)
            keyed = []
            for tg, key_rows, key_poses in one.keys:
                mapped = {rid >> 30 << 30 | serial[rid & LOW]: v for rid, v in key_rows.items()
                          if rid & LOW in serial}
                key_parts = {}
                for block, (matrices, _hidden) in key_poses.items():
                    order = poser.parts.get(block)
                    if block not in block_at or not order or unposed is None or block in unposed:
                        continue
                    owner = _ASSET | block_at[block]
                    for p, name in enumerate(order):
                        key_parts[(owner, p)] = matrices.get(name, _EYE)
                keyed.append((tg, mapped, key_parts))
            self.keys.append(keyed)
            self._sampled(one, rows, went)
        # A pose that is no rigid move at any sample leaves its owner unposed for the whole loop.
        self.unrigid = len(unrigid)
        for parts in self.parts:
            for key in [k for k in parts if k[0] in unrigid]:
                del parts[key]
        for keyed in self.keys:
            for _tg, _rows, key_parts in keyed:
                for key in [k for k in key_parts if k[0] in unrigid or not rigid(key_parts[k])]:
                    del key_parts[key]
        self.rigs = [[owner & ~_ASSET, n] for owner, n in sorted(rig_parts.items())
                     if owner not in unrigid]

    def _sampled(self, one: Sample, rows: dict, went: list) -> None:
        """A subclass's per-sample state: *rows* this sample's, *went* those of them moved."""

    def frames(self) -> list[dict]:
        """`read_run`'s frames, unquantised: `[{"rows": {id: (template, x, y, z, yaw_deg,
        scale)}, "parts": {(owner, part): (tx, ty, tz, qx, qy, qz, qw, flags)}}]`."""
        out = []
        for rows, parts in zip(self.rows, self.parts):
            out.append({"rows": dict(rows), "parts": {
                key: (*(float(v) for v in np.asarray(matrix, float)[:3, 3]), *quaternion(matrix),
                      (SHOWN if shown else 0) | colour << COLOUR_SHIFT)
                for key, (matrix, shown, colour) in parts.items()}})
        return out

    def _template(self, key: tuple, parts: int) -> int:
        if key not in self._template_at:
            self._template_at[key] = len(self.templates)
            self.templates.append(key)
            self.template_parts.append(parts)
        return self._template_at[key]

    def _color(self, color: str) -> int:
        if color not in self._color_at:
            self._color_at[color] = len(self.colors)
            self.colors.append(color)
        return self._color_at[color]


def record_motion(document, events, *, start: float, length: float, rate: int,
                  spu: float) -> tuple[Motion, ViewSampler]:
    """The motion of *document*'s recorded run (its trace *events*) over [*start*, *start* +
    *length*] model time units, *rate* samples a model second (*spu* model seconds a unit),
    lamp colours from the provider's palette. No draw guard: a file has no frame to pause on.
    No layer is hidden: the file is data and holds every block, as `write_scene`'s does, so a
    layer hidden in the view neither drops items nor leaves a block drawn with nothing moving.
    The floor plan is read only from the model's folder, whichever provider is installed."""
    # confined: the model names the plan and an engine export may run with the product's provider
    sampler = ViewSampler(document, events, hidden=(frozenset(), frozenset()), confined=True)
    tab = tables(sampler)
    samples = sample(sampler, start, length, spu, False, None, step=1.0 / (rate * spu))
    motion = Motion(samples, tab.blocks, sampler.poser, provider().palette().status, sampler.hidden)
    return motion, sampler
