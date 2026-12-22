"""The animated `.glb` of a recorded run (engine 3D export phase 2, Task 6): the scene the editor
draws (`scene_export.scene_nodes`), the run's items and vehicles as pooled item nodes with one
child per template (`templates.template_nodes`), its agents as one node each (`agent_nodes`), the
jointed assets' parts posed, and the clock, KPIs, block states and fills in `extras`, written by the engine alone.

    from nagasim.scene.animated import write_animated
    write_animated(document, trace.events, "run.glb")

The window starts at the warm-up's end and lasts the page's real-time default (D1685), cut to the
run's end; a given `window` replaces both. The motion is sampled at `slice.RATES[0]` and encoded
by `gltf_anim` (STEP scale keys for appearing and leaving, reduced LINEAR keys, int16 rotation).
The model's hidden layers (`view.layers`) are not applied: the file holds every block and item,
as `write_scene`'s does. A window longer than the page's longest loop (`slice.LOOP_RANGE`) is cut
to it before the first build. A file over `MAX_EXPORT_BYTES` is redone at `RATES[1]`, then its
window is halved from its start until it fits (plan ruling P6). A window in which nothing appears
or moves and no agent stands writes the scene alone, the bytes `write_scene` writes. Each cut is
said in one sentence, and so is a population of which the run recorded only a part.

Time base (D2130, `nagasim-scene/1`): animation time 0 is `clock.start`, and one animation second is
one model second, whatever the model's time unit; `clock.seconds_per_unit` converts.

`extras` (the names the engine docs page documents): `scenes[0].extras.nagasim` holds `format`,
`title`, `clock` (`unit`, `start`, `end`, `warmup`, `seconds_per_unit`, `rate`; model time, the
window actually written), `kpis` (`wip`, `created`, `completed`: `name`, `unit`, `times`,
`values`), `states` and `fills` (per block, change times only). A block root has `block`,
`type` and `kind` (`tile`, `belt`, `robot` or `mesh`); an item node has `kind` `item` and `form`; an
agent node `kind` `agent`, `population` and `index`.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np

from nagasim.scene import agent_nodes
from nagasim.scene import gltf_anim as ga
from nagasim.scene.glb import dump_glb, pack_glb, split_glb
from nagasim.scene.motion import ASSET, LOW, VEHICLE, record_motion
from nagasim.scene.provider import JPEG_SUFFIXES, PNG_MAGIC, model_plan
from nagasim.scene.scene_export import agents_floor, credit_note, scene_nodes, write_scene
from nagasim.scene.slice import LOOP_MINUTES, LOOP_RANGE, RATES
from nagasim.scene.templates import Builder, Plain, template_nodes

__all__ = ["FORMAT", "MAX_EXPORT_BYTES", "write_animated"]

log = logging.getLogger(__name__)

FORMAT = "nagasim-scene/1"
MAX_EXPORT_BYTES = 25_000_000       # the spec's 25 MB
TEXT_MAX = 120                      # D1618: a page shows these names

_TEMPLATES = "templates"
_MIME = {".png": ("image/png", PNG_MAGIC), **{s: ("image/jpeg", b"\xff\xd8\xff") for s in JPEG_SUFFIXES}}
_FLOAT, _ARRAY_BUFFER = 5126, 34962


def write_animated(document, events, path, *,
                   window: tuple[float, float | None] | None = None,
                   title: str = "", warmup: float | None = None,
                   notes: list[str] | None = None, capped: str | None = None) -> Path:
    """Write the animated `.glb` of *document*'s recorded run (its trace *events*) to *path*.
    *window* `(from, to)` in model time units replaces the default window (a None end: the
    recording's end; a window past the recording is cut to it). *warmup* is the one the run used
    (None: the model's). *title* is the page's (`player.page_title`; the exporter's writer passes it).
    The model's own files (meshes, floor plan) are read from the folder of `document.path`.
    What was cut, or a file that holds the scene alone, is a
    sentence appended to *notes* when given (an agent tool shows it), else a WARNING log line.
    An empty or reversed window is a ValueError of one sentence; so is a colour or template the
    file cannot hold. *capped* is the caller's sentence for a recording that reached its cap
    (`_cli.cap_line`; a command names `--max-events`): it ends a refusal, and a file that ends
    where the recording stopped says so (final review M2)."""
    from nagasim.core.timeunits import UNITS, units_of

    events = list(events or [])
    simulation = dict(getattr(document, "simulation", None) or {})
    unit = units_of(simulation).time
    if unit not in UNITS:
        raise ValueError("The model's time unit is not one the animated file can name.")
    spu = float(UNITS[unit])
    warmup = float(simulation.get("warmup") or 0.0) if warmup is None else float(warmup)
    if not events:
        raise ValueError("The run recorded no event, so there is no motion to write.")
    # A recorder that reached its cap ends early, so the last event is the recording's end.
    run_end = float(events[-1].t)
    why = f" {capped}" if capped else ""
    if window is None and run_end <= warmup:
        raise ValueError(f"The recording ends at {run_end:g} {unit}, at or before the warm-up "
                         f"({warmup:g} {unit}), so nothing after it is left to write.{why}")
    if window is None:
        start, wanted = warmup, warmup + LOOP_MINUTES * 60.0 / spu
    else:       # the CLI's `--from` alone gives (T, None): the recording's end
        start = float(window[0])
        wanted = math.inf if window[1] is None else float(window[1])
    end = min(wanted, run_end)
    stopped = bool(capped) and wanted > run_end     # the file ends where the recording stopped
    if not (math.isfinite(start) and math.isfinite(end)) or end <= start:
        raise ValueError(f"The window from {start:g} to {end:g} {unit} holds no time of the run, "
                         f"as the recording ends at {run_end:g}.{why}")
    meta = {"title": title, "unit": unit, "warmup": warmup, "spu": spu}

    # A window is bounded before any build (60 real minutes, 36,000 samples): `--from T` alone
    # asks for the rest of the run, which the size cap would otherwise meet only after building it.
    longest = LOOP_RANGE[1] * 60.0 / spu
    if end - start > longest:
        end, stopped = start + longest, False
        _say(notes, f"The window was longer than {LOOP_RANGE[1]:g} minutes of real time, so the "
                    f"file plays its first {longest:g} {unit}.")
    rate, length = RATES[0], end - start
    glb, static = _build(document, events, start, length, rate, meta)
    cap = f"{MAX_EXPORT_BYTES:,}"
    if glb is not None and static > MAX_EXPORT_BYTES:
        # Only the motion can be shortened: a scene and templates over the cap alone fit no motion.
        _say(notes, f"The scene alone is over the {cap}-byte cap, so the file holds no motion.")
        return write_scene(document, path)
    cut = []
    if glb is not None and len(glb) > MAX_EXPORT_BYTES:
        rate = RATES[1]
        cut.append(f"{rate} samples a model second")
        glb, _static = _build(document, events, start, length, rate, meta)
    while glb is not None and len(glb) > MAX_EXPORT_BYTES:
        if length / 2.0 < 1.0 / (rate * spu):
            # The last file built held a single step of the run: the cap leaves no room for motion.
            raise ValueError(f"Even one sample of the run makes the file over the "
                             f"{MAX_EXPORT_BYTES:,}-byte cap, so no motion fits in it.")
        length /= 2.0
        glb, _static = _build(document, events, start, length, rate, meta)
    if length < end - start:
        cut.append(f"the window's first {length:g} of {end - start:g} {unit}")
        stopped = False
    if glb is None:
        if cut:
            _say(notes, f"The animated file was over {cap} bytes, so it was cut to {' and '.join(cut)}, "
                        "where nothing appears or moves, and the file holds the scene alone.")
        else:
            _say(notes, f"Nothing appears or moves from {start:g} to {start + length:g} {unit}, so the "
                        "file holds the scene alone.")
        return write_scene(document, path)
    if cut:
        _say(notes, f"The animated file was over {cap} bytes, so it plays {' and '.join(cut)}.")
    if stopped:
        _say(notes, f"The file ends at {run_end:g} {unit}, where the recording stopped. {capped}")
    for sentence in agent_nodes.thinned(events):
        _say(notes, sentence)
    Path(path).write_bytes(glb)
    return Path(path)


def _say(notes: list[str] | None, sentence: str) -> None:
    """A sentence reaches its caller once: in *notes* when given, else the log."""
    if notes is None:
        log.warning("%s", sentence)
    else:
        notes.append(sentence)


def _build(document, events, start: float, length: float, rate: int,
           meta: dict) -> tuple[bytes | None, int]:
    """The file's bytes for one window and rate, or None when nothing appears or moves in it and
    no agent stands, and the size of its scene and templates alone (0 with None)."""
    motion, sampler = record_motion(document, events, start=start, length=length, rate=rate,
                                    spu=meta["spu"])
    frames = motion.frames()
    trs = ga.tracks(frames, rate)
    ptr = ga.part_tracks(frames, rate)
    rig = {key: t for key, t in ptr.items() if key[0] >> 30 == ASSET}
    vehicle = {key: t for key, t in ptr.items() if key[0] >> 30 == VEHICLE}
    from nagasim.scene import scene3d

    plain, more = Plain(), set()
    meshes = agent_nodes.AgentMeshes(plain, more)
    agents, looks = agent_nodes.agent_tracks(events, motion.times, scene3d.agent_layout(document), meshes.asset)
    if not trs and not agents and not any(_moves(t) for t in rig.values()):
        return None, 0

    scene = sampler.context.scene
    agents_floor(document, sampler.inputs, scene)
    gl_nodes, gl_meshes, credits = scene_nodes(scene, sampler.blobs)
    out = Builder()
    made = template_nodes(out, sampler, list(motion.templates), plain, more)
    base, mesh_base = len(gl_nodes), len(gl_meshes)
    for node in out.nodes:
        node = dict(node)
        if "children" in node:
            node["children"] = [base + c for c in node["children"]]
        if "mesh" in node:
            node["mesh"] += mesh_base
        gl_nodes.append(node)
    holder = len(gl_nodes)
    gl_nodes.append({"name": _TEMPLATES, "children": [base + i for i in made]})
    template_at = [base + i for i in made]
    drawn = [meshes.mesh(look) for look in looks]
    agent_base = mesh_base + len(out.meshes)
    glb = dump_glb(gl_nodes, gl_meshes + out.meshes + meshes.prims, credit_note(sorted(set(credits) | more)))
    static = len(glb)

    # Every edit from here is on the parsed copy: `scene_nodes`' own dicts are never touched.
    doc, binary = split_glb(glb)
    nodes = doc["nodes"]
    roots = doc["scenes"][0]["nodes"]
    roots.remove(holder)            # the templates are cloned, never drawn where they stand
    _tag_blocks(document, nodes, roots, scene)
    channels: list[ga.Channel] = []

    names = {i: name for name, i in motion.block_at.items()}
    poses, unmapped = _pose_rigs(nodes, roots, rig, names, sampler.poser.parts)
    if unmapped:
        log.info("%d jointed part(s) have no node to pose in the scene and stand still.", unmapped)
    for key, track in rig.items():
        for pose in poses.get(key, []):
            channels += ga.channels_for(pose, track.times, track.pos, track.quat,
                                        _scale3(track.shown.astype(float)), (track.shown,))

    by_slot: dict[int, list[int]] = {}
    for rid, slot in ga.pool(trs).items():
        by_slot.setdefault(slot, []).append(rid)
    for slot in sorted(by_slot):
        unit = ga.slot_unit(by_slot[slot], trs, vehicle)
        if not unit.form:
            continue
        me = len(nodes)
        nodes.append({"name": f"item{slot}", "children": [],
                      "extras": {"kind": "item", "form": _form(motion.templates, unit.form)}})
        roots.append(me)
        shown = unit.shown
        across = np.where(shown, unit.across, 0.0)
        channels += ga.channels_for(me, unit.times, unit.pos, ga.yaw_quat(unit.yaw),
                                    _scale3(across, shown.astype(float)), (shown, unit.template))
        for k in unit.form:
            parted = set(unit.parts) if motion.template_parts[k] else set()
            part_poses: dict = {}
            child = ga.clone(nodes, template_at[k], parted, part_poses)
            if len(unit.form) > 1:      # a template switch: the inactive templates scale to 0
                wrap = len(nodes)
                nodes.append({"children": [child]})
                on = (unit.template == k).astype(np.float64)
                keys = ga.step_keys(on)
                channels.append(ga.Channel(wrap, "scale", unit.times[keys], _scale3(on)[keys], "STEP"))
                child = wrap
            nodes[me]["children"].append(child)
            for j, pose in part_poses.items():
                pos, quat, part_shown = unit.parts[j]
                channels += ga.channels_for(pose, unit.times, pos, quat,
                                            _scale3(part_shown.astype(float)), (part_shown,))

    _add_agents(nodes, roots, channels, agents, looks,
                [tuple(None if m is None else agent_base + m for m in pair) for pair in drawn],
                np.arange(len(motion.times)) / float(rate))

    # `scene_nodes` ends with its floor: a root that a block named "floor" also names comes first.
    binary = _floor_plan(document, doc, bytearray(binary), scene, base - 1)
    doc["scenes"][0]["extras"] = {"nagasim": _extras(motion, sampler, rate, meta)}
    glb = ga.add_animation(pack_glb(doc, bytes(binary)), channels)
    problem = ga.check_graph(glb)
    if problem:
        raise RuntimeError(f"The animated file's node graph is wrong ({problem}), a writer bug.")
    return glb, static


def _add_agents(nodes: list, roots: list, channels: list, agents: list, looks: list, meshes: list,
                times: np.ndarray) -> None:
    """One root node per agent, turning and moving only in the channels it needs: a still agent of
    one look is a node with no channel. Core glTF cannot animate a material, so an agent that
    changes its look has a child per look, all but one scaled to 0 by a STEP channel, as an
    item's templates are. *meshes* are the looks' (mesh, fire mesh or None)."""
    times = np.asarray(times, np.float32)
    flickers = agent_nodes.flicker(float(times[-1])) if len(times) > 1 else []

    def body(node: dict, look: int, one) -> dict:
        """*node* drawing the look, its fire a child so the flicker's scale is its own."""
        mesh, fire = meshes[look]
        node["mesh"] = mesh
        if fire is not None:
            nodes.append({"name": "fire", "mesh": fire})
            node["children"] = [len(nodes) - 1]
            if flickers:
                when, scale = flickers[one.index % len(flickers)]
                channels.append(ga.Channel(len(nodes) - 1, "scale", when, scale))
        return node

    def show(at: int, scale: float, on: np.ndarray) -> None:
        nodes[at]["scale"] = [scale * float(on[0])] * 3
        if on.all():
            return
        keys = np.union1d(ga.step_keys(on), [len(on) - 1])     # the last one: the file keeps its length
        channels.append(ga.Channel(at, "scale", times[keys], _scale3(on * scale)[keys], "STEP"))

    for one in agents:
        there = one.look >= 0
        quat = ga.yaw_quat(one.yaw)
        me = len(nodes)
        nodes.append({"name": _text(f"agent:{one.population}#{one.index}"),
                      "translation": [float(v) for v in one.pos[0]], "rotation": quat[0].tolist(),
                      "extras": {"kind": "agent", "population": _text(one.population), "index": one.index}})
        roots.append(me)
        used = np.unique(one.look[there])
        if len(used) == 1:
            body(nodes[me], used[0], one)
            show(me, looks[used[0]].scale, there.astype(float))
        else:
            kids = []
            for k in used:
                kids.append(len(nodes))
                nodes.append({})
                body(nodes[kids[-1]], k, one)
                show(kids[-1], looks[k].scale, (one.look == k).astype(float))
            nodes[me]["children"] = kids
        forced = ga.changes(there)
        if np.ptp(one.pos, axis=0).any():
            keys = ga.reduce(times, one.pos, ga.TOL_M, "vec", forced=forced)
            channels.append(ga.Channel(me, "translation", times[keys], one.pos[keys]))
        if np.ptp(one.yaw):
            keys = ga.reduce(times, quat, ga.TOL_DEG, "quat", forced=forced)
            channels.append(ga.Channel(me, "rotation", times[keys], quat[keys]))


def _moves(track: ga.PartTrack) -> bool:
    return bool(np.ptp(track.pos, axis=0).any() or np.ptp(track.quat, axis=0).any()
                or track.shown.any() != track.shown.all())


def _scale3(s: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
    return np.stack([s, s if y is None else y, s], axis=1).astype(np.float32)


def _text(value) -> str:
    """D1618: printable and at most `TEXT_MAX` characters."""
    return "".join(c if c.isprintable() else "?" for c in str(value))[:TEXT_MAX]


def _key(taken: dict, block) -> str:
    """*block* as a `_text` key not yet in *taken*: two names `_text` makes equal (a control
    character, a cut at `TEXT_MAX`) get " (2)", " (3)" and so on, never one over the other."""
    key = _text(block)
    n = 2
    while key in taken:
        suffix = f" ({n})"
        key = _text(block)[:TEXT_MAX - len(suffix)] + suffix
        n += 1
    return key


def _form(templates: list, keys: list[int]) -> str:
    """The item node's `form`: its templates' forms (an item's generated form, else the
    template's kind: disc, box, vehicle, person, mesh), "+" between several. A form that carries
    its spec (`carrier:{...}`, `tool:{...}`) is named by its kind alone."""
    forms = []
    for k in keys:
        key = templates[k]
        form = str(key[3]).split(":{", 1)[0] if key[0] == "item" else str(key[0])
        if form not in forms:
            forms.append(form)
    return _text("+".join(forms))


def _tag_blocks(document, nodes: list, roots: list, scene) -> None:
    """`{"block", "type", "kind"}` on each block's root: a placed asset is `mesh` when its mesh
    loaded (its children carry the mesh's matrices), else its stand-in box is a `tile`."""
    robots = {row.name for row in scene.robots}
    assets = {row.name for row in scene.assets}
    blocks = getattr(document, "blocks", {}) or {}
    for r in roots:
        name = str(nodes[r].get("name", ""))
        # A block's own name first: a robot or asset may be named "kit:...", a kit piece not.
        if name in robots:
            block, kind = name, "robot"
        elif name in assets:
            meshed = any("matrix" in nodes[c] for c in nodes[r].get("children", []))
            block, kind = name, "mesh" if meshed else "tile"
        elif name.startswith("kit:"):
            block, kind = name[4:].rsplit(":", 1)[0], "belt"
        elif "#" in name:
            block, suffix = name.rsplit("#", 1)
            kind = "tile" if suffix.startswith("tile") else "belt"
        else:
            continue
        found = blocks.get(block)
        nodes[r]["extras"] = {"block": _text(block), "type": _text(getattr(found, "type", "") or ""),
                              "kind": kind}


def _pose_rigs(nodes: list, roots: list, rig: dict, names: dict, parts: dict) -> tuple[dict, int]:
    """A TRS `pose:<block>:<j>` node above each jointed part (its rest `matrix` cannot be
    animated), found by name under the root named for its block (plan P2). Returns
    ({(owner, j): [pose nodes]}, how many parts had no node)."""
    by_name: dict[str, list[int]] = {}
    for r in roots:
        by_name.setdefault(str(nodes[r].get("name", "")), []).append(r)
    poses: dict = {}
    unmapped = 0
    for owner, j in sorted(rig):
        block = names.get(owner & LOW)
        order = parts.get(block) or ()
        found = False
        for r in by_name.get(block, []) if j < len(order) else []:
            kids = nodes[r].get("children", [])
            for at, c in enumerate(kids):
                if nodes[c].get("name") != order[j]:
                    continue
                pose = len(nodes)
                nodes.append({"name": _text(f"pose:{block}:{j}"), "children": [c]})
                kids[at] = pose
                poses.setdefault((owner, j), []).append(pose)
                found = True
        unmapped += not found
    return poses, unmapped


def _changes(times: list[float], values: list) -> tuple[list, list]:
    """The first sample and each later one whose value differs from the one before."""
    kept_t, kept_v = [], []
    for t, v in zip(times, values):
        if not kept_v or v != kept_v[-1]:
            kept_t.append(float(t))
            kept_v.append(v)
    return kept_t, kept_v


def _extras(motion, sampler, rate: int, meta: dict) -> dict:
    from nagasim.core.playback import kpi_snapshot

    times = list(motion.times)
    snaps = [kpi_snapshot(sampler.timeline, t) for t in times]
    kpis = []
    for name in ("wip", "created", "completed"):
        t, v = _changes(times, [int(s[name]) for s in snaps])
        kpis.append({"name": name, "unit": "entities", "times": t, "values": v})
    states: dict = {}
    for block in sorted({b for one in motion.block_states for b in one}):
        seen = [(t, str(one[block])) for t, one in zip(times, motion.block_states) if block in one]
        t, v = _changes([s[0] for s in seen], [_text(s[1]) for s in seen])
        states[_key(states, block)] = {"times": t, "states": v}
    fills: dict = {}
    for block in sorted({b for one in motion.block_fills for b in one}):
        seen = [(t, one[block]) for t, one in zip(times, motion.block_fills)
                if block in one and one[block] is not None and math.isfinite(float(one[block]))]
        t, v = _changes([s[0] for s in seen], [int(round(float(s[1]) * 1000)) for s in seen])
        fills[_key(fills, block)] = {"times": t, "permille": v}
    return {"format": FORMAT, "title": _text(meta["title"]),
            "clock": {"unit": meta["unit"], "start": float(times[0]), "end": float(times[-1]),
                      "warmup": meta["warmup"], "seconds_per_unit": meta["spu"], "rate": rate},
            "kpis": kpis, "states": states, "fills": fills}


def _floor_plan(document, doc: dict, binary: bytearray, scene, floor: int) -> bytearray:
    """The floor plan's PNG or JPEG bytes, as they are, as the base colour texture of the floor
    node at index *floor*, when the provider sized the ground to it (`ground.image` with a
    width). The model names the path, so the read is confined to the model's folder
    (`provider.model_plan`, the one rule of every plan read) and goes through
    `netguard.read_caller_file` (a UNC or device path, a link, a stream or a non-plain file
    refused) under `player.MAX_FLOOR_BYTES`."""
    from nagasim import netguard
    from nagasim.player import MAX_FLOOR_BYTES

    ground = scene.ground
    if not ground.image or ground.image == "building" or ground.w <= 0 or ground.d <= 0:
        return binary
    path = model_plan(document)     # None: no plan, no model folder, or a path outside it
    kind = _MIME.get(path.suffix.lower()) if path is not None else None
    if kind is None:
        return binary
    try:
        data = netguard.read_caller_file(path, max_bytes=MAX_FLOOR_BYTES, what="the floor plan")
    except (netguard.GuardError, OSError) as exc:
        log.info("floor plan %s not embedded: %s", _text(str(path)), exc)
        return binary
    if not data.startswith(kind[1]):
        return binary
    prim = doc["meshes"][doc["nodes"][floor]["mesh"]]["primitives"][0]
    views, accessors = doc["bufferViews"], doc["accessors"]

    def put(raw: bytes, **view) -> int:
        binary.extend(b"\0" * (-len(binary) % 4))
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(raw), **view})
        binary.extend(raw)
        return len(views) - 1

    acc = accessors[prim["attributes"]["POSITION"]]
    view = views[acc["bufferView"]]
    start = int(view.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    corners = np.frombuffer(bytes(binary[start:start + 12 * acc["count"]]), np.float32).reshape(-1, 3)
    # The plan's top-left is at (x0, z0) and its rows run along +z (`scene3d._ground_image`).
    uv = np.stack([(corners[:, 0] - (ground.x - ground.w / 2.0)) / ground.w,
                   (corners[:, 2] - (ground.z - ground.d / 2.0)) / ground.d], axis=1).astype(np.float32)
    accessors.append({"bufferView": put(uv.tobytes(), target=_ARRAY_BUFFER), "componentType": _FLOAT,
                      "count": len(uv), "type": "VEC2"})
    prim["attributes"]["TEXCOORD_0"] = len(accessors) - 1
    images = doc.setdefault("images", [])
    images.append({"bufferView": put(data), "mimeType": kind[0]})
    textures = doc.setdefault("textures", [])
    textures.append({"source": len(images) - 1})
    # A material of its own: materials are shared by equal factors, the floor's may be another's.
    material = dict(doc["materials"][prim["material"]])
    material["pbrMetallicRoughness"] = {**material.get("pbrMetallicRoughness", {}),
                                        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                                        "baseColorTexture": {"index": len(textures) - 1}}
    doc["materials"].append(material)
    prim["material"] = len(doc["materials"]) - 1
    binary.extend(b"\0" * (-len(binary) % 4))
    doc["buffers"][0]["byteLength"] = len(binary)
    return binary
