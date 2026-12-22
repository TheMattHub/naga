"""A recorded run's agents for the animated `.glb` (D2147, D2148; `nagasim.scene.animated`): where
each agent is and how it looks at every sample, and the meshes those looks draw.

The places and headings follow `Timeline.state_at`'s rules (its `agents` and `agent_yaw`), read
from the trace once per agent instead of once per sample, so 2,000 trees over 6,000 samples cost
arrays and not twelve million rows. The look is `scene3d.build_frame`'s own row.

A look's mesh comes from the installed provider; with none, or for an agent with no look, the
agent is a `MARKER_M` cube in its state's colour. A mesh is written once however many agents draw
it, a tinted one once per colour, and the fire of an effect once per mesh it burns on.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from nagasim.scene.glb import vertex_normals
from nagasim.scene.templates import baked

__all__ = ["AgentLook", "AgentMeshes", "AgentTrack", "FLICKERS", "agent_tracks", "fire_prims",
           "flicker", "painted", "thinned"]

MARKER_M = 1.0                  # the editor's disc for an agent with no mesh is as wide
MARKER_COLOR = "#4A90D9"        # a state that declares no colour


# -- where each agent is ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AgentLook:
    """What one node draws: a mesh (`asset` "" the marker) in its *finish* ("own", "tint",
    "scorched"), *color* its state's when that shows, burning or not, at *scale*."""

    asset: str
    finish: str
    color: str
    fire: bool
    scale: float


@dataclass
class AgentTrack:
    """One agent over the samples; where it is not there, `look` is -1 and the rest holds the
    last sample it was there (the first one before it appears)."""

    population: str
    index: int
    pos: np.ndarray         # n x 3, metres; y is its look's altitude
    yaw: np.ndarray         # n, degrees, its own turn included
    look: np.ndarray        # n, an index into the looks, -1 where it is not there


def agent_tracks(events, times, layout: dict, asset_of=lambda ref: ref) -> tuple[list[AgentTrack], list[AgentLook]]:
    """The agents of the trace *events* there at one of the sample *times* (model time), by
    population then index, and the looks they show. *asset_of* gives the mesh a "library/asset"
    is drawn with, "" for none (the marker)."""
    from nagasim.core.playback import state_colors
    from nagasim.scene import scene3d

    times = np.asarray(times, np.float64)
    looks_3d, colors = scene3d.agent_looks(layout), state_colors(layout)
    now: dict[tuple, dict] = {}             # what `Timeline` holds of each agent
    seen: dict[tuple, list] = {}            # its value after each of its events
    for e in sorted(events, key=lambda e: e.t):
        if e.t > times[-1]:
            break
        if e.kind not in ("agent_moved", "agent_state", "agent_removed"):
            continue
        key = (e.target, e.entity_id)
        one = now.setdefault(key, {"move": None, "yaw": 0.0, "state": ("", ""), "life": 0})
        if e.kind == "agent_moved":
            one["move"] = (e.t, e.duration, e.x0, e.y0, e.x1, e.y1)
            if (e.x1, e.y1) != (e.x0, e.y0):
                one["yaw"] = math.degrees(math.atan2(-(e.y1 - e.y0), e.x1 - e.x0))
        elif e.kind == "agent_state":
            one["state"] = (e.state, e.resource or "")
        else:
            one = now[key] = {"move": None, "yaw": 0.0, "state": ("", ""), "life": one["life"] + 1}
        seen.setdefault(key, []).append((e.t, one["move"], one["yaw"], one["state"], one["life"]))

    looks: dict[AgentLook, int] = {}
    empty = scene3d.Scene3D()

    def drawn(key, state) -> tuple[int, float, float]:
        """(look, altitude, own turn) of the agent *key* in *state*, by the frame build's rule."""
        row, = scene3d.build_frame({"agents": {key: (0.0, 0.0, *state)}}, scene=empty,
                                   agent_looks=looks_3d).agents
        asset = asset_of(row.asset) if row.asset else ""
        fire = bool(asset) and row.effect == "fire"
        finish = "tint" if row.tint or not asset else "scorched" if fire else "own"
        color = colors.get(row.state, MARKER_COLOR) if finish == "tint" else ""
        look = AgentLook(asset, finish, color, fire, row.scale)
        return looks.setdefault(look, len(looks)), row.y, row.yaw

    tracks = []
    for key in sorted(seen, key=lambda k: (str(k[0]), k[1])):
        steps = seen[key]
        at = np.searchsorted([s[0] for s in steps], times, side="right") - 1
        there = np.array([s[1] is not None for s in steps])[at] & (at >= 0)
        if not there.any():
            continue
        # The engine gives a dead agent's index to the next birth (#2394). Born again before the
        # next sample, it hides for that one step, or it would slide from the death to the birth.
        life = np.array([s[4] for s in steps])[at]
        there[:-1] &= ~(there[1:] & (life[1:] != life[:-1]))
        # The samples it is away for hold its last place, so a hidden node never slides in.
        hold = np.maximum.accumulate(np.where(there, np.arange(len(times)), -1))
        hold[hold < 0] = np.flatnonzero(there)[0]
        at = at[hold]
        rows: dict = {}
        used = np.unique(at)
        for i in used:
            state = steps[i][3]
            if state not in rows:
                rows[state] = drawn(key, state)
        place = np.zeros((len(steps), 6))
        yaw, look, high = np.zeros(len(steps)), np.zeros(len(steps), np.int64), np.zeros(len(steps))
        for i in used:
            place[i] = steps[i][1]
            look[i], high[i], turn = rows[steps[i][3]]
            yaw[i] = steps[i][2] + turn
        t0, span, x0, z0, x1, z1 = place[at].T
        moving = span > 0
        f = np.where(moving, np.clip((times[hold] - t0) / np.where(moving, span, 1.0), 0.0, 1.0), 1.0)
        pos = np.stack([x0 + (x1 - x0) * f, high[at], z0 + (z1 - z0) * f], axis=1)
        tracks.append(AgentTrack(str(key[0]), int(key[1]), pos, yaw[at], np.where(there, look[at], -1)))
    return tracks, list(looks)


def thinned(events) -> list[str]:
    """One sentence per population the run recorded only a part of. Such a run also records the
    population's live count (#2381), so no count in the model has to be trusted."""
    recorded: dict[str, set] = {}
    most: dict[str, int] = {}
    for e in events:
        if e.kind == "agent_moved":
            recorded.setdefault(str(e.target), set()).add(e.entity_id)
        elif e.kind == "agent_count":
            most[str(e.target)] = max(most.get(str(e.target), 0), int(e.value))
    return [f"The run recorded only {len(recorded.get(name, ())):,} of the up to {count:,} agents of {name[:60]}, "
            "so the file holds only those (simulation.agents.trace_agents sets how many a run records)."
            for name, count in sorted(most.items()) if len(recorded.get(name, ())) < count]


# -- what it looks like ------------------------------------------------------------------------------
# The editor's finishes and fire (`product.scene.agentfx`, D2148), at one instant and in numpy
# alone; `tests/test_scene_agent_nodes.py` checks the numbers have not drifted.
TINT_FLOOR, TINT_GAMMA, TINT_CHROMA = 0.22, 0.6, 0.12
SCORCH, CHAR = np.array([0.42, 0.24, 0.16]), np.array([0.018, 0.010, 0.006])
LUMA = np.array([0.2126, 0.7152, 0.0722])
TONGUES = ((-0.05, 0.50, 0.80, 0.00), (-0.04, 0.38, 0.60, 0.80), (-0.04, 0.34, 0.55, 0.90),
           (0.20, 0.68, 0.58, 0.60), (0.30, 0.80, 0.50, 0.85), (0.46, 1.02, 0.44, 0.75),
           (0.54, 1.08, 0.38, 0.85), (0.66, 1.20, 0.40, 0.00))
REACH_MIN = 0.62
HEAT = {"outer": 1.0, "mid": 1.12, "core": 1.32}

FLICKERS = 4                # how many different flickers a file holds, shared by its burning agents
FLICKER_RATE = 4            # keys a second


def painted(prims: list, finish: str, tint=(1.0, 1.0, 1.0)) -> list:
    """*prims* (`Plain.prims`) in *finish*: "tint" is a light grey of the mesh times the linear
    *tint*, "scorched" its own light over char. A part that glows keeps its own colours."""
    def color_of(mat):
        base, vertex = np.array(mat["color"][:3], float), mat.get("vertex_color")
        return base[None, :] if vertex is None else base * np.asarray(vertex, float)[:, :3]

    if finish == "own":
        return prims
    glows = [any(mat.get("emissive") or ()) for *_g, mat in prims]
    top = max((float((color_of(p[3]) @ LUMA).max()) for p, glow in zip(prims, glows) if not glow),
              default=1.0) or 1.0
    out = []
    for (positions, normals, indices, mat), glow in zip(prims, glows):
        if not glow:
            color, factor = color_of(mat), (1.0, 1.0, 1.0)
            if finish == "tint":
                luma = np.maximum(color @ LUMA, 1e-6)[:, None]
                light = TINT_FLOOR + (1.0 - TINT_FLOOR) * (luma / top) ** TINT_GAMMA
                color, factor = light * ((1.0 - TINT_CHROMA) + TINT_CHROMA * color / luma), tint
            else:
                color = color * SCORCH + CHAR
            color = np.clip(color, 0.0, 1.0)
            vertex = mat.get("vertex_color")
            if vertex is None:
                mat = {**mat, "color": (*(float(c) for c in color[0] * factor), mat["color"][3])}
            else:
                mat = {**mat, "color": (*(float(c) for c in factor), mat["color"][3]),
                       "vertex_color": np.hstack([color, np.asarray(vertex, float)[:, 3:4]])}
        out.append((positions, normals, indices, mat))
    return out


def _box(nodes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.concatenate([baked(p[0], None, matrix)[0] for _name, matrix, prims in nodes for p in prims])
    return points, points.min(0), points.max(0)


def fire_prims(flame: list, body: list) -> list:
    """The fire of a burning mesh, in the mesh's own frame: the `flame` file's nodes, one primitive
    per material, each repeated as the editor's `TONGUES` stand round the *body* file's mesh at one
    instant (its `flame_worlds` at clock 0). Both are `read_glb`'s nodes."""
    points, low, high = _box(body)
    height, width = high[1] - low[1], max(high[0] - low[0], high[2] - low[2])
    radius, share = np.hypot(points[:, 0], points[:, 2]), (points[:, 1] - low[1]) / max(height, 1e-9)
    _points, f_low, f_high = _box(flame)
    unit = np.diag([1.0 / max(f_high[0] - f_low[0], f_high[2] - f_low[2]), 1.0 / (f_high[1] - f_low[1]),
                    1.0 / max(f_high[0] - f_low[0], f_high[2] - f_low[2]), 1.0])
    out = []
    for n, (name, matrix, prims) in enumerate(flame):
        heat = HEAT.get(name, 1.0)
        for positions, _normals, indices, mat in prims:
            placed, faces, colors = [], [], []
            for k, (foot, tip, wide, far) in enumerate(TONGUES):
                near = np.abs(share - (foot + 0.35 * (tip - foot))) < 0.08
                reach = np.percentile(radius[near], 90) / max(radius.max(), 1e-9) if near.any() else 0.0
                away = far * 0.5 * width * min(max(reach, REACH_MIN if foot <= 0.0 else 0.0), 1.0)
                p = math.fmod(k * 0.38197, 1.0) * 2.0 * math.pi
                q, around = p + n * 1.9, p * 2.0 + k * 2.4
                stretch = 1.0 + 0.13 * math.sin(q) + 0.09 * math.sin(2.3 * q)
                thin = 1.0 - 0.45 * (stretch - 1.0) + 0.06 * math.sin(1.7 * q)
                across, tall = heat * wide * width * thin, (tip - foot) * height
                c, s = math.cos(q), math.sin(q)
                world = np.array([
                    [c * across, 0.10 * tall * math.sin(q), s * across, away * math.cos(around)],
                    [0.0, heat * tall * stretch, 0.0, foot * height],
                    [-s * across, 0.10 * tall * math.sin(1.3 * q), c * across, away * math.sin(around)],
                    [0.0, 0.0, 0.0, 1.0]])
                faces.append(np.asarray(indices) + k * len(positions))
                placed.append(baked(positions, None, world @ unit @ np.asarray(matrix, float))[0])
                if mat.get("vertex_color") is not None:
                    colors.append(mat["vertex_color"])
            every, tris = np.concatenate(placed), np.concatenate(faces).astype(np.uint32)
            out.append((every, vertex_normals(every.astype(float), tris).astype(np.float32), tris,
                        {**mat, "vertex_color": np.concatenate(colors) if colors else None}))
    return out


def flicker(seconds: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """`FLICKERS` scale tracks (times, n x 3) over *seconds*: a fire that rises and thins. Core
    glTF has no loop inside an animation, so each is written once over the whole file and every
    fire plays one of them; the cost does not grow with the agents that burn."""
    times = np.append(np.arange(0.0, seconds, 1.0 / FLICKER_RATE), seconds).astype(np.float32)
    times = times[np.append(np.diff(times) > 0, True)]
    out = []
    for k in range(FLICKERS):
        p = k * 2.0 * math.pi / FLICKERS
        tall = 1.0 + 0.10 * np.sin(6.3 * times + p) + 0.07 * np.sin(7.9 * times + 2.3 * p)
        wide = 1.0 - 0.45 * (tall - 1.0)
        out.append((times, np.stack([wide, tall, wide], axis=1).astype(np.float32)))
    return out


class AgentMeshes:
    """The meshes of the agents' looks, each built once: `asset` resolves a look's "library/asset"
    and `mesh` gives the indices of what `prims` holds."""

    def __init__(self, plain, credits: set):
        self.prims: list[list[tuple]] = []
        self._plain, self._credits = plain, credits
        self._files: dict[str, list | None] = {}
        self._built: dict[tuple, int | None] = {}

    def _nodes(self, ref: str) -> list | None:
        """`read_glb`'s nodes of "library/asset" *ref*, None when it does not resolve or load."""
        from nagasim.scene.glb import read_glb
        from nagasim.scene.provider import provider

        if ref not in self._files:
            seam = provider()
            path = seam.asset_3d_mesh(ref, seam.palette().key)
            nodes = None
            if path is not None:
                try:
                    nodes = [(name, matrix, self._plain.prims(prims)) for name, matrix, prims in read_glb(path)]
                except (OSError, ValueError):
                    nodes = None
            if nodes and (credit := seam.thirdparty_credit(path)):
                self._credits.add(credit)
            self._files[ref] = nodes or None
        return self._files[ref]

    def asset(self, ref: str) -> str:
        return ref if self._nodes(ref) else ""

    def _once(self, key: tuple, make) -> int | None:
        if key not in self._built:
            prims = make()
            if prims:
                self.prims.append(prims)
            self._built[key] = len(self.prims) - 1 if prims else None
        return self._built[key]

    def mesh(self, look: AgentLook) -> tuple[int, int | None]:
        """(the look's mesh, its fire's or None)."""
        from nagasim.scene.scene3d import EFFECT_MESHES
        from nagasim.scene.scene_export import floor_box, linear_rgba

        if not look.asset:
            return self._once(("marker", look.color), lambda: [floor_box(*(MARKER_M,) * 3, look.color)]), None
        nodes = self._nodes(look.asset)

        def body():
            tint = linear_rgba(look.color)[:3] if look.color else (1.0, 1.0, 1.0)
            prims = [(*baked(p, n, matrix), i, m) for _name, matrix, part in nodes for p, n, i, m in part]
            return painted(prims, look.finish, tint)

        def fire():
            flame = self._nodes(EFFECT_MESHES["fire"])
            return fire_prims(flame, nodes) if flame else None

        return (self._once((look.asset, look.finish, look.color), body),
                self._once((look.asset, "fire"), fire) if look.fire else None)
