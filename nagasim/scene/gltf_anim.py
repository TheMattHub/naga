"""Turn recorded frames into glTF 2.0 animation channels and add them to an existing `.glb`
(engine 3D export, lifted from the phase 0 trial, D2095).

`frames` is a list of `{"rows": {id: (template, x, y, z, yaw_deg, scale)}, "parts": {(owner, part):
(tx, ty, tz, qx, qy, qz, qw, flags)}}`. Pure numpy and stdlib; the container is read and written
by `nagasim.scene.glb` (`split_glb`, `pack_glb`). Animation time is `k / rate` seconds for frame
`k` (real time, D1685). The encoding rules are in `docs/history/engine-3d-export-trial-2026-12/gltf-facts.md`.
"""

from __future__ import annotations

import heapq
import math
import re
from dataclasses import dataclass

import numpy as np

from nagasim.scene.glb import pack_glb, split_glb

__all__ = ["TOL_M", "TOL_DEG", "POOL_GAP", "Track", "PartTrack", "Channel", "Unit", "tracks",
           "part_tracks", "yaw_quat", "pool", "changes", "reduce", "add_animation",
           "slot_unit", "clone", "step_keys", "channels_for", "check_graph"]

TOL_M = 0.02        # D1686's 2 cm
TOL_DEG = 1.0

# A slot taken over by a later id needs one hidden frame between the two ids: the node's
# translation is LINEAR and its scale STEP, so without that frame the node would slide, shown,
# from the old id's last place to the new id's first.
POOL_GAP = 2

_FLOAT = 5126
_SHORT = 5122


@dataclass
class Track:
    id: int
    times: np.ndarray       # float32, seconds
    pos: np.ndarray         # n x 3 float32, metres
    yaw: np.ndarray         # n, degrees
    across: np.ndarray      # n, the row's x/z scale
    template: np.ndarray    # n, int
    shown: np.ndarray       # n, bool


@dataclass
class PartTrack:
    times: np.ndarray       # float32, seconds
    pos: np.ndarray         # n x 3 float32, the part pose's translation
    quat: np.ndarray        # n x 4 float32, xyzw
    shown: np.ndarray       # n, bool (flags bit 0)


@dataclass
class Channel:
    node: int               # absolute index in the final document's nodes
    path: str               # translation, rotation or scale
    times: np.ndarray
    values: np.ndarray
    interpolation: str = "LINEAR"     # LINEAR or STEP


def _times(n: int, rate: int) -> np.ndarray:
    return (np.arange(n, dtype=np.float64) / float(rate)).astype(np.float32)


def _fill(values: list, first: int):
    """Back-fill the samples before `first` with the first known one, so a hidden lead-in key
    sits where the item appears; later gaps already repeat the last sample."""
    for k in range(first):
        values[k] = values[first]
    return values


def tracks(frames: list[dict], rate: int) -> dict[int, Track]:
    """One track per row id, sampled at every frame; where the id is gone, `shown` is False and
    the other values repeat the last shown sample (the first one before it appears)."""
    n = len(frames)
    seen: dict[int, list] = {}
    for k, frame in enumerate(frames):
        for rid, row in frame["rows"].items():
            if rid not in seen:
                seen[rid] = [k, [None] * n]
            seen[rid][1][k] = row
    times = _times(n, rate)
    out: dict[int, Track] = {}
    for rid, (first, rows) in seen.items():
        shown = np.array([r is not None for r in rows], bool)
        last = None
        for k in range(first, n):
            if rows[k] is None:
                rows[k] = last
            last = rows[k]
        _fill(rows, first)
        arr = np.array(rows, np.float64)
        out[rid] = Track(id=rid, times=times, pos=arr[:, 1:4].astype(np.float32),
                         yaw=arr[:, 4].copy(), across=arr[:, 5].copy(),
                         template=arr[:, 0].astype(np.int64), shown=shown)
    return out


def part_tracks(frames: list[dict], rate: int) -> dict[tuple[int, int], PartTrack]:
    """The same for part rows. A part with no row in a frame keeps its last value, `shown`
    included: that happens only when its owner is gone, and the owner's node hides it then.
    Before its first row it holds that row's pose, hidden. A part never listed has no track."""
    n = len(frames)
    seen: dict[tuple[int, int], list] = {}
    for k, frame in enumerate(frames):
        for key, part in frame["parts"].items():
            if key not in seen:
                seen[key] = [k, [None] * n]
            seen[key][1][k] = part
    times = _times(n, rate)
    out: dict[tuple[int, int], PartTrack] = {}
    for key, (first, parts) in seen.items():
        last = None
        for k in range(first, n):
            if parts[k] is None:
                parts[k] = last
            last = parts[k]
        arr = np.array(_fill(parts, first), np.float64)
        # Bit 0 is `motion.SHOWN`; this module stays numpy-only, so the test pins the value.
        shown = (arr[:, 7].astype(np.int64) & 1).astype(bool)
        shown[:first] = False
        out[key] = PartTrack(times=times, pos=arr[:, 0:3].astype(np.float32),
                             quat=arr[:, 3:7].astype(np.float32), shown=shown)
    return out


def yaw_quat(yaw_deg: np.ndarray) -> np.ndarray:
    """n x 4 xyzw about +y, as `product/page3d/scene.py::_yaw_quat`."""
    half = np.radians(np.asarray(yaw_deg, np.float64)) / 2.0
    out = np.zeros((half.size, 4), np.float64)
    out[:, 1] = np.sin(half)
    out[:, 3] = np.cos(half)
    return out


def pool(tracks: dict[int, Track]) -> dict[int, int]:
    """id to slot. Ids share a slot only if they use the same set of templates (a slot's node
    has one child per template); greedy over first appearance, a slot reusable `POOL_GAP`
    frames after its id's last shown frame."""
    spans = []
    for rid, track in tracks.items():
        idx = np.flatnonzero(track.shown)
        if idx.size == 0:
            continue
        form = frozenset(np.unique(track.template[track.shown]).tolist())
        spans.append((int(idx[0]), int(idx[-1]), rid, form))
    spans.sort(key=lambda s: (s[0], s[2]))
    free: dict[frozenset, list] = {}     # form -> heap of (frame it is free from, slot)
    out: dict[int, int] = {}
    count = 0
    for first, last, rid, form in spans:
        heap = free.setdefault(form, [])
        if heap and heap[0][0] <= first:
            _, slot = heapq.heappop(heap)
        else:
            slot, count = count, count + 1
        out[rid] = slot
        heapq.heappush(heap, (last + POOL_GAP, slot))
    return out


def changes(*arrays: np.ndarray) -> np.ndarray:
    """Forced keys for `reduce`: both keys around every step where one of `arrays` (shown,
    template) changes, so a LINEAR channel cannot drift across the step."""
    n = len(arrays[0])
    step = np.zeros(max(n - 1, 0), bool)
    for a in arrays:
        a = np.asarray(a)
        step |= a[1:] != a[:-1]
    k = np.flatnonzero(step)
    return np.unique(np.concatenate([k, k + 1]))


def _slerp(q0: np.ndarray, q1: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Slerp from `q0` to `q1` (already in one hemisphere): viewers play rotations by slerp."""
    theta = math.acos(min(1.0, float(np.dot(q0, q1))))
    if theta < 1e-6:
        q = q0[None, :] * (1.0 - u)[:, None] + q1[None, :] * u[:, None]
        return q / np.linalg.norm(q, axis=1, keepdims=True)
    s = math.sin(theta)
    a = np.sin((1.0 - u) * theta) / s
    b = np.sin(u * theta) / s
    return q0[None, :] * a[:, None] + q1[None, :] * b[:, None]


def _fits(times, values, i, j, tol, kind) -> bool:
    if j - i < 2:
        return True
    u = (times[i + 1:j] - times[i]) / (times[j] - times[i])
    mid = values[i + 1:j]
    if kind == "vec":
        line = values[i][None, :] + (values[j] - values[i])[None, :] * u[:, None]
        return bool(np.all(np.linalg.norm(mid - line, axis=1) <= tol))
    q1 = values[j] if np.dot(values[i], values[j]) >= 0 else -values[j]
    line = _slerp(values[i], q1, u)
    dot = np.clip(np.abs(np.sum(line * mid, axis=1)), 0.0, 1.0)
    return bool(np.all(np.degrees(2.0 * np.arccos(dot)) <= tol))


def reduce(times: np.ndarray, values: np.ndarray, tol: float, kind: str, *,
           forced: np.ndarray | None = None) -> np.ndarray:
    """Indices of the keys kept. Greedy: from anchor `i`, extend `j` while every key strictly
    between lies within `tol` of the value interpolated between `i` and `j` (`vec`: Euclidean
    distance, `tol` in metres; `quat`: angle against slerp, `tol` in degrees), keep `j - 1` as
    the next anchor. The first, last and `forced` keys are always kept.

    The extension is an exponential search then a bisection, so a long still or straight
    stretch costs O(n log n) rather than O(n^2). The error is not monotone in `j`, so the anchor
    found may stop short of the linear scan's; every dropped key is still within `tol`."""
    if kind not in ("vec", "quat"):
        raise ValueError(f"kind must be 'vec' or 'quat', not {kind!r}")
    t = np.asarray(times, np.float64)
    v = np.asarray(values, np.float64).reshape(len(t), -1)
    n = len(t)
    if n <= 2:
        return np.arange(n)
    if kind == "quat":
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
    stops = np.zeros(n, bool)
    stops[[0, n - 1]] = True
    if forced is not None and len(forced):
        stops[np.asarray(forced, np.int64)] = True
    next_stop = np.empty(n, np.int64)     # the first forced key after each index
    nxt = n - 1
    for k in range(n - 1, -1, -1):
        next_stop[k] = nxt
        if stops[k]:
            nxt = k
    kept = [0]
    i = 0
    while i < n - 1:
        cap = int(next_stop[i])
        lo, hi, step = i + 1, None, 1
        while lo < cap:
            cand = min(lo + step, cap)
            if _fits(t, v, i, cand, tol, kind):
                lo, step = cand, step * 2
            else:
                hi = cand
                break
        while hi is not None and hi - lo > 1:
            mid = (lo + hi) // 2
            if _fits(t, v, i, mid, tol, kind):
                lo = mid
            else:
                hi = mid
        kept.append(lo)
        i = lo
    return np.array(kept, np.int64)


# -- packing -------------------------------------------------------------------------------


def _quantise(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    return np.round(q * 32767.0).astype(np.int16)


def _continuous(q: np.ndarray) -> np.ndarray:
    """Flip signs so neighbouring keys lie in one hemisphere: viewers slerp between stored
    values, and the run file's `qw >= 0` or a yaw wrap would otherwise spin the long way."""
    q = np.array(q, np.float64)
    for k in range(1, len(q)):
        if np.dot(q[k - 1], q[k]) < 0:
            q[k] = -q[k]
    return q


def add_animation(glb: bytes, channels: list[Channel]) -> bytes:
    """Append the channels' accessors and buffer views and one animation `run`.

    `Channel.node` is an index of a node already in the document. The existing BIN bytes stay an
    untouched prefix. Rotations are normalised SHORT (D2095), which the core spec allows for
    rotation sampler outputs. Channels given the very same `times` and `values` arrays share one
    sampler (a fire's flicker, whatever number of agents burn)."""
    doc, binary = split_glb(glb)
    binary = bytearray(binary)
    doc_nodes = doc.setdefault("nodes", [])
    # A channel with no keys is not valid glTF (the sampler input needs a count of 1 or more):
    # drop it, and write no `animations` entry when nothing is left.
    channels = [ch for ch in channels if np.size(ch.times)]
    if not channels:
        return pack_glb(doc, bytes(binary))
    views = doc.setdefault("bufferViews", [])
    accessors = doc.setdefault("accessors", [])

    def put(data: bytes) -> int:
        binary.extend(b"\0" * (-len(binary) % 4))
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)})
        binary.extend(data)
        return len(views) - 1

    targets = [(ch.node, ch.path) for ch in channels]
    if len(set(targets)) != len(targets):
        raise ValueError("two channels target the same node and path")
    buffers = doc.setdefault("buffers", [])
    if buffers and "uri" in buffers[0]:
        raise ValueError("buffer 0 names a uri; the animation data would go in the BIN chunk")
    time_acc: dict[bytes, int] = {}
    samplers: list[dict] = []
    shared: dict[tuple, int] = {}       # by identity: equal arrays of two items stay two samplers
    out_channels: list[dict] = []
    for ch in channels:
        if ch.path not in ("translation", "rotation", "scale"):
            raise ValueError(f"channel path {ch.path!r}")
        if ch.interpolation not in ("LINEAR", "STEP"):
            raise ValueError(f"interpolation {ch.interpolation!r}")
        if "matrix" in doc_nodes[ch.node]:
            raise ValueError(f"node {ch.node} has a matrix, which glTF forbids animating")
        same = (id(ch.times), id(ch.values), ch.path, ch.interpolation)
        if same in shared:
            out_channels.append({"sampler": shared[same],
                                 "target": {"node": ch.node, "path": ch.path}})
            continue
        t = np.ascontiguousarray(ch.times, np.float32).reshape(-1)
        if np.any(np.diff(t) <= 0):
            raise ValueError(f"channel on node {ch.node}: times are not strictly increasing")
        key = t.tobytes()
        if key not in time_acc:
            accessors.append({"bufferView": put(key), "componentType": _FLOAT,
                              "count": int(t.size), "type": "SCALAR",
                              "min": [float(t.min())], "max": [float(t.max())]})
            time_acc[key] = len(accessors) - 1
        vals = np.asarray(ch.values, np.float64)
        if ch.path == "rotation":
            vals = _continuous(vals.reshape(-1, 4))
            data = np.ascontiguousarray(_quantise(vals))
            acc = {"componentType": _SHORT, "normalized": True, "type": "VEC4"}
        else:
            data = np.ascontiguousarray(vals.reshape(-1, 3), np.float32)
            acc = {"componentType": _FLOAT, "type": "VEC3"}
        if len(data) != t.size:
            raise ValueError(f"channel on node {ch.node}: {len(data)} values for {t.size} times")
        accessors.append({"bufferView": put(data.tobytes()), "count": int(t.size), **acc})
        samplers.append({"input": time_acc[key], "output": len(accessors) - 1,
                         "interpolation": ch.interpolation})
        shared[same] = len(samplers) - 1
        out_channels.append({"sampler": len(samplers) - 1,
                             "target": {"node": ch.node, "path": ch.path}})
    doc.setdefault("animations", []).append(
        {"name": "run", "samplers": samplers, "channels": out_channels})
    if not buffers:
        buffers.append({})
    buffers[0]["byteLength"] = len(binary)
    return pack_glb(doc, bytes(binary))


# -- the units an animation drives ---------------------------------------------------------


class Unit:
    """What one animated item node plays: per sample its place, yaw, across scale, template and
    shown flag, and per vehicle part `j` a pose `(pos, quat, shown)`."""

    def __init__(self, times, pos, yaw, across, template, shown, parts):
        self.times, self.pos, self.yaw, self.across = times, pos, yaw, across
        self.template, self.shown, self.parts = template, shown, parts
        self.form = sorted(set(np.unique(template[shown]).tolist())) if shown.any() else []


def slot_unit(ids: list[int], trs: dict, ptracks: dict) -> Unit:
    """The ids of one slot as one unit: each sample takes the id that appeared last at or
    before it (the first id before any), so after an id leaves its node holds there, hidden,
    until the next id's first sample (`POOL_GAP` keeps one such frame between them)."""
    ids = sorted(ids, key=lambda r: (int(np.flatnonzero(trs[r].shown)[0]), r))
    firsts = np.array([int(np.flatnonzero(trs[r].shown)[0]) for r in ids])
    n = len(trs[ids[0]].times)
    owner = np.clip(np.searchsorted(firsts, np.arange(n), side="right") - 1, 0, None)

    def pick(name):
        return np.stack([getattr(trs[r], name) for r in ids])[owner, np.arange(n)]

    parts: dict = {}
    js = {j for (o, j) in ptracks if o in set(ids)}
    for j in js:
        pos = np.zeros((n, 3), np.float32)
        quat = np.tile(np.array([0, 0, 0, 1], np.float32), (n, 1))
        shown = np.ones(n, bool)
        for k, rid in enumerate(ids):
            span = owner == k
            t = ptracks.get((rid, j))
            if t is not None:
                pos[span], quat[span], shown[span] = t.pos[span], t.quat[span], t.shown[span]
        parts[j] = (pos, quat, shown)
    return Unit(trs[ids[0]].times, pick("pos"), pick("yaw"), pick("across"), pick("template"),
                pick("shown"), parts)


# -- the scene graph -----------------------------------------------------------------------

_TPART = re.compile(r"^t(\d+):(\d+)$")


def clone(nodes: list, src: int, parted: set, poses: dict) -> int:
    """A copy of the subtree at *src* (meshes shared, nodes new); each `t<k>:<j>` in *parted*
    gets a TRS pose node above its copy, listed in *poses* by `j`."""
    node = {k: v for k, v in nodes[src].items() if k not in ("children", "name")}
    out = len(nodes)
    nodes.append(node)
    kids = [clone(nodes, c, parted, poses) for c in nodes[src].get("children", [])]
    if kids:
        node["children"] = kids
    m = _TPART.match(nodes[src].get("name", ""))
    if m and int(m.group(2)) in parted:
        pose = len(nodes)
        nodes.append({"children": [out]})
        poses[int(m.group(2))] = pose
        return pose
    return out


def step_keys(values: np.ndarray) -> np.ndarray:
    """Indices of the first sample and of every sample that differs from the one before:
    a STEP channel cut to its changes is lossless."""
    v = values.reshape(len(values), -1)
    change = np.any(v[1:] != v[:-1], axis=1)
    return np.concatenate([[0], np.flatnonzero(change) + 1])


def channels_for(node: int, times, pos, quat, scale, forced_by) -> list[Channel]:
    """Translation and rotation LINEAR, scale STEP: translation and rotation within D1686's
    tolerances with the keys around every step of the `forced_by` arrays (shown, template) kept,
    scale at its changes only."""
    forced = changes(*forced_by)
    kt = reduce(times, pos, TOL_M, "vec", forced=forced)
    kr = reduce(times, quat, TOL_DEG, "quat", forced=forced)
    ks = step_keys(scale)
    return [Channel(node, "translation", times[kt], pos[kt], "LINEAR"),
            Channel(node, "rotation", times[kr], quat[kr], "LINEAR"),
            Channel(node, "scale", times[ks], scale[ks], "STEP")]


def check_graph(glb: bytes) -> str:
    """'' when every node has at most one parent, no root is a child, the default scene reaches
    no node twice and no animated node holds a matrix; else what is wrong."""
    doc, binary = split_glb(glb)
    nodes = doc["nodes"]
    parents: dict[int, int] = {}
    for i, node in enumerate(nodes):
        for c in node.get("children", []):
            if c in parents or not 0 <= c < len(nodes):
                return f"node {c} has two parents or is out of range"
            parents[c] = i
    roots = doc["scenes"][doc.get("scene", 0)]["nodes"]
    if any(r in parents for r in roots) or len(set(roots)) != len(roots):
        return "a scene root is also a child"
    for anim in doc.get("animations", []):
        for ch in anim["channels"]:
            if "matrix" in nodes[ch["target"]["node"]]:
                return f"animated node {ch['target']['node']} has a matrix"
    if doc["buffers"][0]["byteLength"] > len(binary):
        return "buffer longer than the BIN chunk"
    return ""
