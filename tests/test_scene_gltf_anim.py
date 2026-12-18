"""glTF animation codec (`nagasim.scene.gltf_anim`) on hand-built frames; no model run, no product."""
from __future__ import annotations

import numpy as np

from nagasim.scene import gltf_anim as ga
from nagasim.scene.glb import pack_glb, split_glb

RATE = 10


def _frames(rows_by_frame, parts_by_frame=None):
    parts_by_frame = parts_by_frame or [{}] * len(rows_by_frame)
    return [{"rows": r, "parts": p} for r, p in zip(rows_by_frame, parts_by_frame)]


def _row(template=0, x=0.0, z=0.0, yaw=0.0, scale=1.0):
    return (template, x, 0.0, z, yaw, scale)


def _base(templates=2) -> bytes:
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": []}],
           "nodes": [{"name": f"t{k}"} for k in range(templates)]}
    return pack_glb(doc, b"")


def _build(frames, rate=RATE):
    """A small writer on the codec's pieces: pooled units, template children, reduced channels."""
    glb = _base()
    doc, binary = split_glb(glb)
    nodes = doc["nodes"]
    trs = ga.tracks(frames, rate)
    ptr = ga.part_tracks(frames, rate)
    by_slot: dict[int, list[int]] = {}
    for rid, slot in ga.pool(trs).items():
        by_slot.setdefault(slot, []).append(rid)
    channels = []
    roots = []
    for ids in by_slot.values():
        unit = ga.slot_unit(ids, trs, ptr)
        me = len(nodes)
        nodes.append({"children": []})
        roots.append(me)
        quat = ga.yaw_quat(unit.yaw)
        s = np.where(unit.shown, unit.across, 0.0)
        scale = np.stack([s, unit.shown.astype(float), s], axis=1).astype(np.float32)
        channels += ga.channels_for(me, unit.times, unit.pos, quat, scale, (unit.shown, unit.template))
        for k in unit.form:
            child = ga.clone(nodes, k, set(), {})
            if len(unit.form) > 1:
                wrap = len(nodes)
                nodes.append({"children": [child]})
                on = (unit.template == k).astype(np.float64)
                keys = ga.step_keys(on)
                vals = np.stack([on, on, on], axis=1).astype(np.float32)
                channels.append(ga.Channel(wrap, "scale", unit.times[keys], vals[keys], "STEP"))
                child = wrap
            nodes[me]["children"].append(child)
    doc["scenes"][0]["nodes"] = roots
    out = ga.add_animation(pack_glb(doc, binary), channels)
    return out, roots


def _channel_of(doc, node, path):
    anim = doc["animations"][0]
    for ch in anim["channels"]:
        if ch["target"] == {"node": node, "path": path}:
            sampler = anim["samplers"][ch["sampler"]]
            return sampler, doc["accessors"][sampler["input"]], doc["accessors"][sampler["output"]]
    raise AssertionError(f"no channel for node {node} {path}")


def _read(doc, binary, accessor, dtype, width):
    view = doc["bufferViews"][accessor["bufferView"]]
    raw = binary[view["byteOffset"]:view["byteOffset"] + view["byteLength"]]
    return np.frombuffer(raw, dtype).reshape(-1, width) if width > 1 else np.frombuffer(raw, dtype)


def test_pack_split_round_trip():
    doc = {"asset": {"version": "2.0"}, "name": "x"}
    glb = pack_glb(doc, b"abcde")
    back, binary = split_glb(glb)
    assert back == doc
    assert binary == b"abcde\0\0\0"
    json_len = int.from_bytes(glb[12:16], "little")
    assert json_len % 4 == 0 and glb[20:20 + json_len].endswith(b" ")
    assert len(glb) % 4 == 0
    assert split_glb(pack_glb(doc, b""))[1] == b""


def test_reduce_keeps_error_within_tolerance():
    t = np.arange(63) / 10.0
    pos = np.stack([3 * np.cos(t), np.zeros_like(t), 3 * np.sin(t)], axis=1)
    keep = ga.reduce(t, pos, ga.TOL_M, "vec")
    assert 2 < len(keep) < len(t)
    back = np.stack([np.interp(t, t[keep], pos[keep, a]) for a in range(3)], axis=1)
    assert np.linalg.norm(back - pos, axis=1).max() <= ga.TOL_M + 1e-9

    yaw = 90.0 * np.sin(t)
    quat = ga.yaw_quat(yaw)
    keep = ga.reduce(t, quat, ga.TOL_DEG, "quat")
    assert 2 < len(keep) < len(t)
    worst = 0.0
    for k in range(len(t)):
        j = int(np.searchsorted(keep, k, side="right")) - 1
        j = min(j, len(keep) - 2)
        a, b = quat[keep[j]], quat[keep[j + 1]]
        if a @ b < 0:
            b = -b
        u = (t[k] - t[keep[j]]) / (t[keep[j + 1]] - t[keep[j]])
        theta = np.arccos(min(1.0, a @ b))
        q = a if theta < 1e-9 else (np.sin((1 - u) * theta) * a + np.sin(u * theta) * b) / np.sin(theta)
        worst = max(worst, np.degrees(2 * np.arccos(min(1.0, abs(q @ quat[k])))))
    assert worst <= ga.TOL_DEG + 1e-6


def test_pool_reuses_after_gap():
    def run(b_first):
        rows = []
        for k in range(12):
            r = {}
            if k <= 4:
                r[1] = _row()
            if k >= b_first:
                r[2] = _row()
            rows.append(r)
        return ga.pool(ga.tracks(_frames(rows), RATE))

    shared = run(7)
    assert shared[1] == shared[2]
    assert ga.POOL_GAP == 2
    early = run(5)
    assert early[1] != early[2]


def test_template_switch_scales_inactive_to_zero():
    rows = [{1: _row(template=0 if k < 3 else 1, x=float(k))} for k in range(6)]
    glb, roots = _build(_frames(rows))
    doc, _ = split_glb(glb)
    me = roots[0]
    wraps = doc["nodes"][me]["children"]
    assert len(wraps) == 2
    by_template = {}
    for w in wraps:
        sampler, t_acc, o_acc = _channel_of(doc, w, "scale")
        assert sampler["interpolation"] == "STEP"
        by_template[w] = (t_acc["count"], sampler)
    # both wrappers change once at sample 3: keys at 0 and 3
    assert all(count == 2 for count, _ in by_template.values())


def _scale_values(glb, node):
    doc, binary = split_glb(glb)
    sampler, t_acc, o_acc = _channel_of(doc, node, "scale")
    return (_read(doc, binary, t_acc, np.float32, 1), _read(doc, binary, o_acc, np.float32, 3),
            sampler["interpolation"])


def test_template_switch_values():
    rows = [{1: _row(template=0 if k < 3 else 1, x=float(k))} for k in range(6)]
    glb, roots = _build(_frames(rows))
    doc, _ = split_glb(glb)
    first, second = doc["nodes"][roots[0]]["children"]
    t0, v0, i0 = _scale_values(glb, first)
    t1, v1, i1 = _scale_values(glb, second)
    assert i0 == i1 == "STEP"
    assert np.allclose(t0, [0.0, 0.3]) and np.allclose(t1, [0.0, 0.3])
    assert v0[0, 0] == 1 and v0[1, 0] == 0
    assert v1[0, 0] == 0 and v1[1, 0] == 1


def test_leaving_is_a_step_scale_to_zero():
    rows = [({1: _row(x=float(k))} if k < 4 else {}) for k in range(8)]
    glb, roots = _build(_frames(rows))
    t, v, interp = _scale_values(glb, roots[0])
    assert interp == "STEP"
    assert np.isclose(t[-1], np.float32(0.4)) and np.all(v[-1] == 0)
    assert v[0, 0] == 1 and len(t) == 2


def test_empty_channel_is_dropped():
    doc = {"asset": {"version": "2.0"}, "scenes": [{"nodes": [0]}], "scene": 0, "nodes": [{}]}
    glb = pack_glb(doc, b"")
    empty = ga.Channel(0, "translation", np.zeros(0, np.float32), np.zeros((0, 3)), "LINEAR")
    out = ga.add_animation(glb, [empty])
    assert "animations" not in split_glb(out)[0]
    real = ga.Channel(0, "translation", np.array([0, 1], np.float32), np.zeros((2, 3)), "LINEAR")
    out = ga.add_animation(glb, [empty, real])
    anim = split_glb(out)[0]["animations"][0]
    assert len(anim["channels"]) == 1 and len(anim["samplers"]) == 1


def test_check_graph_rejects_two_parents():
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 1]}],
           "nodes": [{"children": [2]}, {"children": [2]}, {}], "buffers": [{"byteLength": 0}]}
    assert "two parents" in ga.check_graph(pack_glb(doc, b""))
    doc["nodes"][1] = {}
    assert ga.check_graph(pack_glb(doc, b"")) == ""


def test_int16_rotation_is_normalised():
    rows = [{1: _row(x=float(k), yaw=20.0 * k)} for k in range(5)]
    glb, roots = _build(_frames(rows))
    doc, _ = split_glb(glb)
    _, _, rot = _channel_of(doc, roots[0], "rotation")
    assert rot["componentType"] == 5122 and rot["normalized"] is True
    for path in ("translation", "scale"):
        _, _, acc = _channel_of(doc, roots[0], path)
        assert acc["componentType"] == 5126 and "normalized" not in acc
    assert ga.check_graph(glb) == ""


def test_slot_unit_carries_each_ids_vehicle_parts():
    """Two vehicles pooled into one slot: part 0 follows whichever id holds the slot, and a part
    the later id lacks (part 1) keeps the defaults, shown, under the hidden slot node."""
    a, b = 1 << 30 | 1, 1 << 30 | 2
    rows, parts = [], []
    for k in range(9):
        r, p = {}, {}
        if k <= 2:
            r[a] = _row(x=float(k))
            p[(a, 0)] = (1.0, 0, 0, 0, 0, 0, 1, 1)
            p[(a, 1)] = (0, 5.0, 0, 0, 0, 0, 1, 0)
        if k >= 5:
            r[b] = _row(x=float(k))
            p[(b, 0)] = (2.0, 0, 0, 0, 0, 0, 1, 1)
        rows.append(r)
        parts.append(p)
    trs = ga.tracks(_frames(rows, parts), RATE)
    ptr = ga.part_tracks(_frames(rows, parts), RATE)
    slots = ga.pool(trs)
    assert slots[a] == slots[b]
    unit = ga.slot_unit([b, a], trs, ptr)
    assert sorted(unit.parts) == [0, 1]
    pos, quat, shown = unit.parts[0]
    assert pos[:5, 0].tolist() == [1.0] * 5 and pos[5:, 0].tolist() == [2.0] * 4
    assert shown.all() and np.allclose(quat, [0, 0, 0, 1])
    pos1, _quat1, shown1 = unit.parts[1]
    assert pos1[:5, 1].tolist() == [5.0] * 5 and not shown1[:5].any()
    assert pos1[5:].tolist() == [[0.0, 0.0, 0.0]] * 4 and shown1[5:].all()
    assert unit.shown.tolist() == [True] * 3 + [False] * 2 + [True] * 4


def test_clone_poses_only_the_parted_parts():
    """`clone` copies a template's subtree (meshes shared, names dropped) and puts a TRS pose
    node above each listed part, its copy keeping the rest matrix."""
    rest = [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, 0.5, 0, 0, 1.0]
    nodes = [{"name": "t0", "children": [1, 2], "scale": [2.0] * 3},
             {"name": "t0:0", "mesh": 0, "matrix": rest},
             {"name": "t0:1", "mesh": 1, "matrix": rest}]
    poses: dict = {}
    top = ga.clone(nodes, 0, {1}, poses)
    assert list(poses) == [1] and len(nodes) == 7
    copy = nodes[top]
    assert "name" not in copy and copy["scale"] == [2.0] * 3
    first, posed = copy["children"]
    assert nodes[first] == {"mesh": 0, "matrix": rest}
    assert posed == poses[1] and set(nodes[posed]) == {"children"}
    assert nodes[nodes[posed]["children"][0]] == {"mesh": 1, "matrix": rest}
    assert nodes[0]["children"] == [1, 2]        # the template itself is left as it was
    again: dict = {}
    ga.clone(nodes, 0, set(), again)
    assert again == {}


def test_part_tracks_hold_and_hide():
    parts = [{}, {(1, 0): (0, 0, 0, 0, 0, 0, 1, 1)}, {(1, 0): (1, 0, 0, 0, 0, 0, 1, 1)}, {}]
    ptr = ga.part_tracks(_frames([{}] * 4, parts), RATE)
    t = ptr[(1, 0)]
    assert t.shown.tolist() == [False, True, True, True]
    assert t.pos[3, 0] == 1.0 and t.pos[0, 0] == 0.0


def test_part_flags_shown_bit_is_motions():
    """`part_tracks` reads bit 0 as shown; `motion.SHOWN` defines it (this module stays numpy-only)."""
    from nagasim.scene import motion

    assert motion.SHOWN == 1
