"""Poses of a jointed 3D mesh (D175-D177): pure functions of a manifest rig and
the playback state, with no Qt and no pygfx, so they are tested with numbers.

A rig (docs/ASSET_GRAPHICS.md section 15) names the mesh's moving parts as
joints -- parent, pivot, axis, `turn` (degrees) / `slide` (metres) / `fixed` --
and a few named poses. A MOTION block's cycle segment picks the pose: a timed
segment holds its own (dipping to grip on a pick or a place), a `move` goes
from the pose before it to the pose after it over the move's real duration.
The part matrices (`part_matrices`) place each part for a set of joint values;
the robot asset checks (robotassets.py) pose a rig with them too, without the editor.
"""
from __future__ import annotations

import math

import numpy as np


def joint_matrices(joint: dict, values: np.ndarray) -> np.ndarray:
    """`(n, 4, 4)`: the joint's transform for each of *values* at once."""
    matrices = np.broadcast_to(np.eye(4), (len(values), 4, 4)).copy()
    axis = np.asarray(joint.get("axis", (0.0, 1.0, 0.0)), float)
    kind = joint.get("type", "turn")
    if kind == "slide":
        matrices[:, :3, 3] = values[:, None] * axis
    elif kind == "turn":
        # Rodrigues, about the axis through the pivot.
        angles = np.radians(values)[:, None, None]
        x, y, z = axis
        skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        turn = np.eye(3) + np.sin(angles) * skew + (1.0 - np.cos(angles)) * (skew @ skew)
        pivot = np.asarray(joint.get("pivot", (0.0, 0.0, 0.0)), float)
        matrices[:, :3, :3] = turn
        matrices[:, :3, 3] = pivot - turn @ pivot
    return matrices


def joint_matrix(joint: dict, value: float) -> np.ndarray:
    return joint_matrices(joint, np.array([float(value)]))[0]


def part_matrices(rig: dict, values: dict) -> dict[str, np.ndarray]:
    """{part: 4x4} (column vectors) placing each jointed part, modelled in the
    rest pose in asset coordinates, for the joint *values*: a part's own joint
    first, then its parent's chain."""
    return {part: stack[0] for part, stack in part_matrices_many(rig, [values]).items()}


def part_matrices_many(rig: dict, poses: list) -> dict[str, np.ndarray]:
    """`part_matrices` for several sets of joint values of one rig at once, `{part: (n, 4, 4)}`
    in the order of *poses*: a floor of busy cells poses all its arms in one pass per joint
    instead of one small matrix product per joint per arm (Phase 15 FC)."""
    joints = rig.get("joints") or {}
    done: dict[str, np.ndarray] = {}

    def world(name: str, seen=()) -> np.ndarray:
        if name not in done:
            joint = joints[name]
            own = joint_matrices(joint, np.array([float(v.get(name, 0.0)) for v in poses]))
            parent = joint.get("parent")
            if parent in joints and parent not in seen:        # a loop is the manifest test's job
                own = world(parent, (*seen, name)) @ own
            done[name] = own
        return done[name]

    # A `virtual` joint moves its children but has no part of its own to place.
    return {name: world(name) for name, joint in joints.items() if not joint.get("virtual")}


HOME = "home"
MOVE = "move"
EARLY = 0.15        # the share of a move in which an `early` joint does all its turning
DOWN = "down"       # a gantry rig's set-down pose (D1713)
# A gantry's axes accelerate and brake over this share of their run; the 3D plugin's yard film
# reads `RAMP` and `trapezoid` from here (packages/render3d, yard.py).
RAMP = 0.08


def ease(f: float) -> float:
    """Smooth start and stop over 0..1 (0.5 stays 0.5)."""
    f = min(max(float(f), 0.0), 1.0)
    return f * f * (3.0 - 2.0 * f)


def _pose(rig: dict, name: str | None) -> dict[str, float]:
    """Every joint's value in pose *name*; a joint the pose leaves out is 0."""
    values = (rig.get("poses") or {}).get(name or HOME) or {}
    return {joint: float(values.get(joint, 0.0)) for joint in rig.get("joints") or {}}


def _blend(a: dict, b: dict, f: float) -> dict[str, float]:
    return {joint: a[joint] + (b[joint] - a[joint]) * f for joint in a}


def timed_pose(rig: dict, kind: str, progress: float) -> dict[str, float]:
    """A timed segment: its pose, by way of its `dip` pose at the middle."""
    held = _pose(rig, (rig.get("phases") or {}).get(kind))
    dip = (rig.get("dip") or {}).get(kind)
    if dip is None:
        return held
    return _blend(held, _pose(rig, dip), ease(1.0 - abs(2.0 * min(max(progress, 0.0), 1.0) - 1.0)))


def _step_pose(rig: dict, step: dict, progress: float) -> dict[str, float]:
    """A timed segment's values under a `steps` rig (D1716): the step's `pose` (a pose name or
    joint values), blended to its `to` over the segment, or reaching its `dip` at the middle
    and back; a `spin` adds whole turns to its `joints`, speeding up and braking (`trapezoid`), so a
    table that spins ends where it started."""
    def values_of(pose):
        if isinstance(pose, dict):
            return {joint: float(pose.get(joint, 0.0)) for joint in rig.get("joints") or {}}
        return _pose(rig, pose)

    f = min(max(float(progress), 0.0), 1.0)
    values = values_of(step.get("pose"))
    if "to" in step:
        values = _blend(values, values_of(step["to"]), ease(f))
    elif "dip" in step:
        values = _blend(values, values_of(step["dip"]), ease(1.0 - abs(2.0 * f - 1.0)))
    spin = step.get("spin") or {}
    turned = 360.0 * float(spin.get("turns", 0)) * trapezoid(f, 0.25)
    for joint in spin.get("joints") or ():
        if joint in values:
            values[joint] += turned
    return values


def _steps_pose(rig: dict, kinds, index: int, progress: float) -> dict[str, float]:
    """{joint: value} of segment *index* of a cycle drawn step by step (D1716): a timed segment
    is its step (`_step_pose`); a run of moves sweeps from where the step before it ends to
    where the step after it starts, home before the first and after the last."""
    steps = rig["steps"]
    if kinds[index] != MOVE:
        return _step_pose(rig, steps[index], progress)
    first, last = index, index
    while first > 0 and kinds[first - 1] == MOVE:
        first -= 1
    while last + 1 < len(kinds) and kinds[last + 1] == MOVE:
        last += 1
    start = _step_pose(rig, steps[first - 1], 1.0) if first > 0 else _pose(rig, HOME)
    end = _step_pose(rig, steps[last + 1], 0.0) if last + 1 < len(kinds) else _pose(rig, HOME)
    f = min(max((index - first + progress) / (last - first + 1), 0.0), 1.0)
    return _blend(start, end, ease(f))


def step_hidden(rig: dict, kinds, phase) -> set[str]:
    """The `stack` parts a `steps` rig hides at *phase* (D1716): those its step does not `show`
    (a move's step lists what stays in place while the arm travels). Idle, or with a phase that
    does not fit, every one: an empty table and an empty nest."""
    parts = set(rig.get("stack") or ())
    steps = rig.get("steps") or []
    if phase is None or len(steps) != len(kinds):
        return parts
    kind, index, _progress = phase
    if not 0 <= index < len(kinds) or kinds[index] != kind:
        return parts
    return parts - set(steps[index].get("show") or ())


def pose_values(rig: dict, kinds, phase) -> dict[str, float]:
    """{joint: value} for the cycle segment *phase* = `(kind, index, progress)`
    of a block whose segment kinds are *kinds*; `home` with no phase, or with
    one that does not fit *kinds* (a model edited after the trace was recorded).
    A rig with one `steps` entry per segment (D1716) poses each segment by its index, so one
    cycle can reach several places and turn a table between them."""
    if phase is None:
        return _pose(rig, HOME)
    kind, index, progress = phase
    if not 0 <= index < len(kinds) or kinds[index] != kind:
        return _pose(rig, HOME)
    if len(rig.get("steps") or ()) == len(kinds):
        values = _steps_pose(rig, kinds, index, progress)
    elif kind != MOVE:
        values = timed_pose(rig, kind, progress)
    else:
        values = _move_pose(rig, kinds, index, progress)
    if rig.get("carry_pose") and carrying(kinds, phase):
        values.update({joint: float(v) for joint, v in rig["carry_pose"].items()})
    return values


def robot_values(robot, plan, kinds, phase) -> dict[str, float] | None:
    """{joint: value} of a robot asset's rig (`robotassets.rig_from_robot`) for the cycle
    segment *phase*, from the engine's plan: a robot move plays `joints_at` at its
    progress, a timed segment holds the axis values the plan keeps there. None when
    *phase* does not fit *kinds*, or the plan has no move for that segment (it has
    errors); the caller then falls back to `pose_values`. Inverse kinematics reaches the
    view only through the plan, which the engine computed once."""
    from nagasim.core.robotics.moves import ROBOT_KINDS, joints_at
    from nagasim.scene.robotassets import rig_values

    if phase is None or plan is None:
        return None
    kind, index, progress = phase
    if not 0 <= index < len(kinds) or kinds[index] != kind or index >= len(plan.held):
        return None
    if kind in ROBOT_KINDS:
        move = plan.moves.get(index)
        if move is None:
            return None
        return rig_values(robot, joints_at(move, progress))
    return rig_values(robot, plan.held[index])


def _move_pose(rig: dict, kinds, index: int, progress: float) -> dict[str, float]:
    """A run of consecutive moves shares one sweep between the timed segments
    around it; before the first and after the last of the cycle is `home`.

    Two optional refinements, both data in the rig: an `early` joint does its
    whole change at the start of the sweep (a figure turns round, then walks),
    and a `gait` swings joints with the distance covered by one slide joint
    (legs and arms of a walker), fading in and out so it stands still at both ends."""
    first = index
    while first > 0 and kinds[first - 1] == MOVE:
        first -= 1
    last = index
    while last + 1 < len(kinds) and kinds[last + 1] == MOVE:
        last += 1
    start = timed_pose(rig, kinds[first - 1], 1.0) if first > 0 else _pose(rig, HOME)
    end = timed_pose(rig, kinds[last + 1], 0.0) if last + 1 < len(kinds) else _pose(rig, HOME)
    f = min(max((index - first + progress) / (last - first + 1), 0.0), 1.0)
    values = _blend(start, end, ease(f))
    for joint in rig.get("early") or ():
        if joint in values:
            values[joint] = start[joint] + (end[joint] - start[joint]) * ease(f / EARLY)
    gait = rig.get("gait")
    if gait and gait.get("by") in values and gait.get("stride"):
        swing = math.sin(math.pi * f) * math.sin(
            2.0 * math.pi * values[gait["by"]] / float(gait["stride"]))
        for joint, amplitude in (gait.get("joints") or {}).items():
            if joint in values:
                values[joint] += float(amplitude) * swing
    return values


def aimed(rig: dict, directions: dict, limits: dict | None = None) -> dict:
    """A copy of *rig* reaching where the model says. The rig's `aim` names, per
    segment kind, the joint that swings the arm round, the direction it points
    in by default and the parts that stand where it reaches (`with`: a table).
    *directions* gives the wanted direction per kind, in degrees about the up
    axis in the asset's own frame; a kind left out (or None) keeps its default.
    *limits* (`turn_limits`) caps each kind's turn `(below, above)` zero so
    its table stays on the cell's floor: a neighbour beyond that is reached as far
    round as the cell allows."""
    poses = {name: dict(pose) for name, pose in (rig.get("poses") or {}).items()}
    for kind, spec in (rig.get("aim") or {}).items():
        if directions.get(kind) is None:
            continue
        delta = (float(directions[kind]) - float(spec.get("default", 0.0)) + 180.0) % 360.0 - 180.0
        if limits and kind in limits:
            low, high = limits[kind]
            delta = min(max(delta, -low), high)
        for name in ((rig.get("phases") or {}).get(kind), (rig.get("dip") or {}).get(kind)):
            if name in poses:
                poses[name][spec["joint"]] = float(poses[name].get(spec["joint"], 0.0)) + delta
        for part in spec.get("with") or ():
            for pose in poses.values():
                pose[part] = delta
    return {**rig, "poses": poses}


def turn_limits(rig: dict, points: dict, size: tuple[float, float], step: float = 1.0) -> dict:
    """`{kind: (below, above)}`: how far, in whole *step* degrees either way, each aimed
    kind's `with` parts can turn from their rest place before one of them leaves the
    footprint *size* `(w along x, d along z)` centred on the asset (or, for a part that
    already overhangs it at rest, that overhang). *points* maps a part to its vertices
    `(n, 3)` in the asset's frame. A kind with no `with` part is not capped.
    On the shipped cells the footprint is what keeps a table clear of the fixture and the
    tool rack beside the arm, which stand at a quarter turn."""
    floor = np.array([size[0] / 2.0, size[1] / 2.0]) + 1e-6
    joints = rig.get("joints") or {}
    out = {}
    for kind, spec in (rig.get("aim") or {}).items():
        parts = [p for p in spec.get("with") or () if p in points and p in joints]
        if not parts:
            continue
        half = np.maximum(floor, np.vstack([np.abs(points[p][:, [0, 2]]) for p in parts]).max(axis=0))

        def fits(angle: float) -> bool:
            for part in parts:
                matrix = joint_matrix(joints[part], angle)
                moved = points[part] @ matrix[:3, :3].T + matrix[:3, 3]
                if (np.abs(moved[:, [0, 2]]) > half).any():
                    return False
            return True

        limit = []
        for sign in (-1.0, 1.0):
            reach = 0.0
            while reach + step <= 180.0 and fits(sign * (reach + step)):
                reach += step
            limit.append(reach)
        out[kind] = tuple(limit)
    return out


def carrying(kinds, phase) -> bool:
    """Whether the arm holds a part: from the middle of a `pick` to the middle
    of the next `place`."""
    if phase is None:
        return False
    kind, index, progress = phase
    if not 0 <= index < len(kinds) or kinds[index] != kind:
        return False
    if kind == "pick":
        return progress >= 0.5
    held = next((k == "pick" for k in reversed(kinds[:index]) if k in ("pick", "place")), False)
    return held and (kind != "place" or progress < 0.5)


def vehicle_pose(rig: dict, mover_state: str, handling=None, tend=None) -> tuple[dict, bool]:
    """`(joint values, load shown)` of a fleet vehicle. Its `loaded` pose (forks
    up) holds while it drives loaded and is reached / left over a *handling* leg
    `(unloading, progress)`. An arm on board follows *tend* `(station, "pick" |
    "place", progress)` like a timed segment of that kind."""
    lift = 1.0 if mover_state == "loaded" else 0.0
    carry = mover_state == "loaded"
    if mover_state == "handling" and handling is not None and tend is None:
        unloading, progress = handling
        lift = 1.0 - progress if unloading else progress
        carry = True
    values = _blend(_pose(rig, HOME), _pose(rig, "loaded" if "loaded" in (rig.get("poses") or {})
                                            else HOME), ease(lift))
    if tend is not None:
        _station, which, progress = tend
        values = timed_pose(rig, which, progress)
        carry = progress >= 0.5 if which == "pick" else progress < 0.5
    return values, carry


def tray_pose(rig: dict, which: str, progress: float, nest: int, tended: bool = False
              ) -> tuple[dict, bool]:
    """`(joint values, load shown)` of a vehicle's arm that keeps its loads in a tray's nests
    (D1959, the rig's `tray`), handling the part of nest *nest* at *progress* (0..1). A pick
    reaches out from `home` (first third), grips (its timed pose, the part in hand from the
    dip), and brings the part to its nest's pose `tray_<k>` (last third), where the part is
    then drawn in the nest. A place reaches its nest from `home`, takes the part (from a third
    on) to the place pose and sets it down; at a tending station (*tended*) the station holds
    the part from the dip, elsewhere the arm holds it until the vehicle has unloaded it."""
    poses = (rig.get("tray") or {}).get("poses") or []
    at_nest = _pose(rig, poses[min(max(int(nest), 0), len(poses) - 1)]) if poses else _pose(rig, HOME)
    home = _pose(rig, HOME)
    p = min(max(float(progress), 0.0), 1.0)
    third = min(int(p * 3.0), 2)
    f = p * 3.0 - third
    if which == "pick":
        if third == 0:
            return _blend(home, timed_pose(rig, "pick", 0.0), ease(f)), False
        if third == 1:
            return timed_pose(rig, "pick", f), f >= 0.5
        return _blend(timed_pose(rig, "pick", 1.0), at_nest, ease(f)), True
    if third == 0:
        return _blend(home, at_nest, ease(f)), False
    if third == 1:
        return _blend(at_nest, timed_pose(rig, "place", 0.0), ease(f)), True
    return timed_pose(rig, "place", f), (f < 0.5) if tended else True


TRAY_REACH = 1.0 / 3.0      # the share of a place in which the arm reaches its nest (`tray_pose`)


def trapezoid(u: float, ramp: float = RAMP) -> float:
    """Share of the way covered at time share *u* (0..1), accelerating and braking over *ramp*
    of the time at one cruise speed: the film engine's rule (`yard.trapezoid`, D1109)."""
    u = min(max(float(u), 0.0), 1.0)
    if ramp <= 0:
        return u
    v = 1.0 / (1.0 - ramp)
    if u < ramp:
        return v * u * u / (2 * ramp)
    if u > 1 - ramp:
        return 1 - v * (1 - u) * (1 - u) / (2 * ramp)
    return v * (u - ramp / 2)


def gantry_phase(progress: float, portal: float, trolley: float, hoist: float
                 ) -> tuple[float, float, float]:
    """`(portal share, trolley share, down share)` of a gantry's hop at *progress* (D1713).
    The engine times a hop as max(portal, trolley) + hoist (`MoverFleet._gantry_time`); the
    picture spends half the hoist lifting where it starts, then the portal and the trolley run
    together, each over its own time (`trapezoid`), then the other half setting down where it
    ends. The down share is 1 with the spreader set down and 0 at its travel height. Only the
    split is drawn: the hop starts and ends at its traced times."""
    travel = max(float(portal), float(trolley), 0.0)
    half = max(float(hoist), 0.0) / 2.0
    total = travel + 2.0 * half
    if total <= 0.0:
        return 1.0, 1.0, 1.0
    u = min(max(float(progress), 0.0), 1.0) * total
    if u < half:
        return 0.0, 0.0, 1.0 - ease(u / half)
    u -= half
    if u <= travel:
        return (trapezoid(u / portal) if portal > 0 else 1.0,
                trapezoid(u / trolley) if trolley > 0 else 1.0, 0.0)
    return 1.0, 1.0, ease((u - travel) / half) if half > 0 else 1.0


def gantry_values(rig: dict, mover_state: str, down: float) -> tuple[dict, bool]:
    """`(joint values, load shown)` of a gantry rig's hoist (D1713): between its travel height
    (`loaded` with a box, else `home`) and its `down` pose by the share *down*. A crane
    handling a box holds it set down; standing idle it keeps its spreader down where it set it,
    so the next hop starts by lifting and nothing jumps. The box shows while it drives loaded
    or handles. The trolley is the caller's: it is a place, not a pose."""
    poses = rig.get("poses") or {}
    travel = _pose(rig, "loaded" if mover_state == "loaded" and "loaded" in poses else HOME)
    if mover_state not in ("empty", "loaded"):
        down = 1.0
    values = _blend(travel, _pose(rig, DOWN if DOWN in poses else HOME), min(max(down, 0.0), 1.0))
    return values, mover_state in ("loaded", "handling")


def cycle_look(rig: dict, cycles, phase, placed: int, batch: int) -> tuple[dict, set]:
    """`(joint values, parts hidden)` of an asset with several MOTIONs drawn by one rig (D1955):
    `cycles` holds one `steps` list per MOTION, *cycles* their segment kinds in block order, and a
    phase belongs to the first MOTION whose kind at its index fits (so each starts with a kind of
    its own). An `index_table` rig turns its table and shows its slot parts from *placed*, the
    place segments the asset has begun (`Timeline` `placed`), *batch* parts a lot: a lot loads
    every slot one by one (a place each, the table turning a `step` in the load's `dwell`), spins
    `turns` whole turns in the test, and unloads them in the same order (the table turning on in
    the move after each pick). The `in` part shows the part the arm is taking off the belt, an
    unload's `out` part the one it has just set down there."""
    table = rig.get("index_table") or {}
    slots = list(table.get("slots") or ())
    which = None
    if phase is not None:
        kind, index, progress = phase
        which = next((c for c, kinds in enumerate(cycles)
                      if 0 <= index < len(kinds) and kinds[index] == kind), None)
    if which is None:
        values, kinds, held = _pose(rig, HOME), (), False
    else:
        kinds = list(cycles[which])
        values = pose_values({**rig, "steps": rig["cycles"][which]}, kinds, phase)
        held = carrying(kinds, phase)
    shown = set()
    if table:
        lot = max(1, int(batch or len(slots)))
        step = float(table.get("step", -90.0))
        r = int(placed) % (2 * lot)
        loaded, unloaded = (r, 0) if r <= lot else (lot, r - lot)
        unloads = {int(c): part for c, part in (table.get("unload") or {}).items()}
        angle = step * (lot + unloaded if r > lot else loaded)
        if which == table.get("load"):
            _kind, index, progress = phase
            if kinds[index] == "place":
                angle = step * (loaded - 1)
            elif kinds[index] == "dwell":
                angle = step * (loaded - 1 + ease(progress))
            elif index <= 1 and not held:
                shown.add(table.get("in"))
        elif which == table.get("test"):
            _kind, _index, progress = phase
            angle = step * loaded + (step * (lot - loaded) - 360.0 * float(table.get("turns", 0))) \
                * trapezoid(progress, 0.25)
        elif which in unloads:
            _kind, index, progress = phase
            angle = step * (lot + unloaded)
            picked = next((k for k, s in enumerate(kinds) if s == "pick"), len(kinds))
            placing = next((k for k, s in enumerate(kinds) if s == "place"), len(kinds))
            if picked < index < placing:
                angle += step * ease(progress)
            if held:
                unloaded += 1
            if index > placing or (index == placing and progress >= 0.5):
                shown.add(unloads[which])
        values[table["joint"]] = angle
        shown.update(slots[k] for k in range(unloaded, min(loaded, len(slots))))
    hidden = set(rig.get("stack") or ()) - shown
    if rig.get("carry") and not held:
        hidden.add(rig["carry"])
    return values, hidden
