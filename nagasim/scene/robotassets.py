"""Robot assets: a library asset from a datasheet spec, and the 3D rig derived from its robot.

One source: the `robots` record in the model holds the chain, limits and tool, and the rig
the 3D view poses is computed from it here. The rig's joints are named like the chain's
joints, with the same pivots and axes at q = 0, converted once from the engine frame (Z up,
X forward) to the asset's glTF frame (Y up, X forward) by `to_gltf`. The mesh is drawn at
q = 0; `home` is only a pose.

A datasheet spec (`SPEC_SCHEMA`) becomes an asset automatically only when it is complete:
the structure, a reach, a payload, a footprint, every axis's range and speed and every
dimension of the template are given, and the scripted checks pass (the computed reach
agrees with the stated one, the record reads back with the spec's ranges and speeds, no two
links overlap at home). A missing acceleration is an assumption (full speed in 0.5 s,
stated); a missing dimension is proposed from the reach and asked; any other gap is a
question. Numbers in other units are asked, never converted here.

Installing the asset (`make_from_spec`, `asset_entry`) and writing a model's robot to the user
cache (`record_glb`) are the product's (`product/robotbuild.py`); nothing here writes a file.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field

import numpy as np

from nagasim.core.robotics.chain import Robot
from nagasim.core.robotics.delta import ARM_ANGLES, delta_fk
from nagasim.core.robotics.moves import display_values
from nagasim.core.robotics.templates import PARAMS, STRUCTURES, reach
from nagasim.core.utils import is_finite_number

__all__ = ["to_gltf", "points_to_gltf", "rig_from_robot", "rig_values", "SPEC_SCHEMA", "Proposal", "propose_from_spec",
           "run_checks", "link_solids", "solids_glb", "ACCEL_RAMP_S", "base_name", "base_solid", "rod_gap",
           "solid_parts", "record_base_m", "record_extent", "record_glb_bytes", "record_pick_solids", "frame_solids",
           "MEMORY_PREFIX", "record_fingerprint"]

ACCEL_RAMP_S = 0.5          # a missing acceleration: full speed in this many seconds, stated as assumed


def to_gltf(v) -> list:
    """Engine (x, y, z), Z up, to the asset's glTF frame, Y up: (x, z, -y). A proper
    rotation, so a turn keeps its sign."""
    x, y, z = (float(c) for c in v)
    return [x, z, -y]


def points_to_gltf(points) -> np.ndarray:
    """`to_gltf` of every row of an `(n, 3)` array at once. Column picks, not a matrix product,
    so each value is exactly `to_gltf`'s (0 * inf would spread a NaN)."""
    p = np.asarray(points, float)
    return np.column_stack([p[:, 0], p[:, 2], -p[:, 1]])


def _joint(kind: str, pivot, axis, parent=None, virtual=False) -> dict:
    out = {"parent": parent, "type": kind, "pivot": to_gltf(pivot), "axis": to_gltf(axis)}
    if virtual:
        out["virtual"] = True
    return out


def rod_gap(params: dict) -> float:
    """Half the spacing of a delta forearm's two parallel rods, along the elbow's axis."""
    return 0.5 * float(params["effector_radius"])


def _delta_joints(robot: Robot) -> dict:
    """Per arm: the upper arm `a{i}` about its pivot; at the elbow a universal joint, the
    virtual `f{i}_a` about the pivot's own axis, then the forearm's two rods `f{i}_b` and
    `f{i}_c` (`rod_gap` either side of the elbow) each about the radial axis that follows;
    the effector on two virtual slides (`ex`, `ey`) and its own vertical slide, so it stays
    level; the optional `a4` turns the flange on it."""
    # D1717: a rod per joint, not both rods on one part: one part tilted by f_b would carry the
    # pair's spacing off the elbow axis, so its lower ends miss the effector by up to 2 cm.
    p = robot.params
    h, rb, ua, gap = p["mount_height"], p["base_radius"], p["upper_arm"], rod_gap(p)
    joints = {}
    for i, deg in enumerate(ARM_ANGLES):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        radial, along = np.array([c, s, 0.0]), np.array([-s, c, 0.0])
        n = i + 1
        joints[f"a{n}"] = _joint("turn", radial * rb + [0, 0, h], along)
        elbow = radial * (rb + ua) + [0, 0, h]
        joints[f"f{n}_a"] = _joint("turn", elbow, along, f"a{n}", virtual=True)
        joints[f"f{n}_b"] = _joint("turn", elbow + along * gap, radial, f"f{n}_a")
        joints[f"f{n}_c"] = _joint("turn", elbow - along * gap, radial, f"f{n}_a")
    rest = delta_fk(p, robot.home)
    joints["ex"] = _joint("slide", rest, (1, 0, 0), virtual=True)
    joints["ey"] = _joint("slide", rest, (0, 1, 0), "ex", virtual=True)
    joints["effector"] = _joint("slide", rest, (0, 0, 1), "ey")
    if len(robot.axes) > 3:
        joints["a4"] = _joint("turn", rest, (0, 0, 1), "effector")
    return joints


def rig_values(robot: Robot, q) -> dict:
    """{rig joint: value} at axis values *q*: the chain's joint values (`display_values`),
    and for a delta its effector's offset from where it is drawn (at home)."""
    values = display_values(robot, q)
    if robot.structure == "delta":
        moved = delta_fk(robot.params, np.asarray(q, float)[:3]) - delta_fk(robot.params, robot.home)
        values.update({"ex": float(moved[0]), "ey": float(moved[1]), "effector": float(moved[2])})
        values.update({f"f{n}_c": values[f"f{n}_b"] for n in (1, 2, 3)})     # the rods stay parallel
    return values


def rig_from_robot(robot: Robot, phases: dict | None = None) -> dict:
    """The user rig (`check_user_rig` shape) of *robot*: a joint per chain joint (turn or
    slide, pivot and axis in glTF at q = 0, its parent), a delta's display joints, and the
    pose `home`. *phases* ties steps to saved poses, as an imported rig's do."""
    if robot.structure == "delta":
        joints = _delta_joints(robot)
    else:
        joints = {j.name: _joint("turn" if j.kind == "revolute" else "slide", j.origin, j.axis, j.parent)
                  for j in robot.joints}
    return {"joints": joints, "poses": {"home": rig_values(robot, robot.home)}, "phases": dict(phases or {})}


# ---------------------------------------------------------------- the datasheet spec
_STRUCTURE_ENUM = [*STRUCTURES, "chain"]
_UNITS = ("Units are fixed: metres, kilograms, degrees, degrees per second (metres and metres per second "
          "for a sliding axis). A datasheet in other units (millimetres, radians, rad/s) is converted by "
          "you before the call; numbers that look like other units are asked about, never converted here.")

SPEC_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "Robot datasheet spec",
    "description": "What a robot's datasheet says, for making a robot asset. Fill what the datasheet says "
                   "and leave out what it does not. " + _UNITS,
    "type": "object",
    "additionalProperties": False,
    "required": ["structure", "name"],
    "properties": {
        "structure": {"enum": _STRUCTURE_ENUM,
                      "description": "The robot's kind: serial6 (six-axis arm), palletizer4 (four-axis "
                                     "parallelogram), scara4, delta, gantry, serial7 (seven-axis arm), or "
                                     "chain (any serial joint chain given in `joints`: a turntable, a lift "
                                     "table, a wrapper ring)."},
        "name": {"type": "string", "description": "The robot's name, also its record's name."},
        "maker": {"type": "string", "description": "The maker, as the datasheet gives it."},
        "model": {"type": "string", "description": "The model and variant, as the datasheet gives it."},
        "reach_m": {"type": "number", "exclusiveMinimum": 0,
                    "description": "Reach in metres: the wrist centre or flange horizontally from axis 1; "
                                   "the working radius for a delta; left out for a gantry (its strokes are "
                                   "its axis ranges)."},
        "payload_kg": {"type": "number", "exclusiveMinimum": 0,
                       "description": "Handling capacity (rated payload) in kilograms."},
        "footprint_m": {"type": "array", "items": {"type": "number", "exclusiveMinimum": 0},
                        "minItems": 2, "maxItems": 2,
                        "description": "The base's size on the floor, [width along X, depth along Y] in metres."},
        "dimensions": {"type": "object", "additionalProperties": {"type": "number", "minimum": 0},
                       "description": "The structure's dimensions in metres, from the dimension drawing "
                                      "(robot_spec_schema names them per structure); not for chain."},
        "joints": {"type": "array", "items": {"type": "object"},
                   "description": "For structure chain only: the joints at the zero pose, each {name, type: "
                                  "revolute|prismatic, origin: [x, y, z] m, axis: [x, y, z], parent?}, Z up, "
                                  "X forward."},
        "axes": {"type": "array",
                 "items": {"type": "object", "additionalProperties": False, "required": ["range", "speed"],
                           "properties": {
                               "range": {"type": "array", "items": {"type": "number"}, "minItems": 2,
                                         "maxItems": 2,
                                         "description": "[low, high] in degrees (metres for a sliding axis), "
                                                        "in the structure's convention of zero and sign."},
                               "speed": {"type": "number", "exclusiveMinimum": 0,
                                         "description": "Top speed in degrees per second (metres per second "
                                                        "for a sliding axis)."},
                               "accel": {"type": "number", "exclusiveMinimum": 0,
                                         "description": "Acceleration in degrees per second squared (metres "
                                                        "per second squared); left out when not given, and "
                                                        "full speed in 0.5 s is assumed and stated."}}},
                 "description": "One entry per actuated axis, in the structure's axis order."},
        "tcp_speed": {"type": "number", "exclusiveMinimum": 0, "description": "Top tool speed in m/s."},
        "source": {"type": "string", "description": "Where the numbers come from (the datasheet's title)."},
        "approximate": {"type": "boolean",
                        "description": "True when some numbers are estimates (dimensions read off a drawing)."},
    },
}


@dataclass
class Proposal:
    complete: bool
    record: dict
    questions: list = field(default_factory=list)
    assumptions: list = field(default_factory=list)
    checks: list = field(default_factory=list)         # {"name", "ok", "detail"}
    preview: list = field(default_factory=list)        # per joint {"name", "type", "pivot", "axis", "range", "speed"}


# Plausibility bounds. A value outside them is asked about, never installed silently: the usual
# cause is a wrong unit (millimetres for metres, radians for degrees, grams for kilograms), and
# the scripted checks cannot see it because the record is consistent with itself. The bounds are
# generous so that real industrial robots pass: lengths to a 20 m gantry, payloads to a 10 t
# palletizer, axes from 10 to 720 degrees of travel and 5 to 2000 deg/s. A genuine outlier (a
# slow axis, a multi-turn axis) installs after a person confirms it (`confirm_unusual`).
MAX_LENGTH_M = 20.0
MAX_PAYLOAD_KG = 10000.0
TRAVEL_DEG = (10.0, 720.0)
SPEED_DEG_S = (5.0, 2000.0)
MAX_SLIDE_SPEED = 10.0                                 # m/s


def _axis_plan(spec: dict, structure: str, questions: list):
    """(names, kinds) of the actuated axes the spec must give, or None."""
    if structure == "chain":
        joints = spec.get("joints")
        if not isinstance(joints, list) or not joints or not all(isinstance(j, dict) for j in joints):
            questions.append("chain: the joints are not given; list each as {name, type, origin, axis}")
            return None
        own = [j for j in joints if not j.get("passive") and not j.get("coupled")]
        return ([str(j.get("name", "")) for j in own],
                ["prismatic" if j.get("type") == "prismatic" else "revolute" for j in own])
    tpl = STRUCTURES[structure]
    names, kinds = list(tpl.axes), list(tpl.axis_kinds)
    if tpl.optional_axis and len(spec.get("axes") or []) == len(names) + 1:
        names.append(tpl.optional_axis)
        kinds.append("revolute")
    return names, kinds


def _axes(spec: dict, names, kinds, questions: list, assumptions: list, unusual: list) -> list:
    given = spec.get("axes")
    if not isinstance(given, list) or len(given) != len(names):
        n = len(given) if isinstance(given, list) else 0
        questions.append(f"{len(names)} axes are needed ({', '.join(names)}); the spec gives {n}")
        return []
    out = []
    for i, (a, name, kind) in enumerate(zip(given, names, kinds), start=1):
        a = a if isinstance(a, dict) else {}
        unit, speed_unit = ("m", "m/s") if kind == "prismatic" else ("degrees", "deg/s")
        rng, speed, accel = a.get("range"), a.get("speed"), a.get("accel")
        if not (isinstance(rng, list) and len(rng) == 2 and all(is_finite_number(v) for v in rng) and rng[0] < rng[1]):
            questions.append(f"axis {i}: range is not given as [low, high] in {unit}")
            rng = None
        elif kind == "revolute" and not TRAVEL_DEG[0] <= rng[1] - rng[0] <= TRAVEL_DEG[1]:
            unusual.append(f"axis {i} range {rng[0]:g} to {rng[1]:g} spans {rng[1] - rng[0]:g} degrees: "
                           "another unit? enter degrees")
        elif kind == "prismatic" and rng[1] - rng[0] > MAX_LENGTH_M:
            unusual.append(f"axis {i} range {rng[0]:g} to {rng[1]:g} spans over {MAX_LENGTH_M:g} m: "
                           "millimetres? enter metres")
        if not is_finite_number(speed) or speed <= 0:
            questions.append(f"axis {i}: speed is not given in {speed_unit}")
            speed = None
        elif kind == "revolute" and not SPEED_DEG_S[0] <= speed <= SPEED_DEG_S[1]:
            unusual.append(f"axis {i} speed {speed:g} deg/s: radians per second? enter degrees per second")
        elif kind == "prismatic" and speed > MAX_SLIDE_SPEED:
            unusual.append(f"axis {i} speed {speed:g} m/s: millimetres per second? enter metres per second")
        if accel is None and speed is not None:
            accel = speed / ACCEL_RAMP_S
            assumptions.append(f"axis {i}: acceleration not given; {accel:g} assumed (full speed in 0.5 s)")
        elif accel is not None and (not is_finite_number(accel) or accel <= 0):
            questions.append(f"axis {i}: acceleration must be a number above 0")
            accel = None
        entry = {"name": name, "range": list(rng) if rng else None, "speed": speed, "accel": accel}
        out.append({k: v for k, v in entry.items() if v is not None})
    return out


def _scale(structure: str, reach_m, axes: list):
    """The length the template's default proportions are scaled by: the reach, or a
    gantry's longest stroke."""
    if structure == "gantry":
        strokes = [a["range"][1] - a["range"][0] for a in axes if a.get("range")]
        return max(strokes) if strokes else None
    return reach_m


def propose_from_spec(spec: dict, confirm_unusual: bool = False) -> Proposal:
    """The robot record a datasheet spec makes, with the questions still open, the stated
    assumptions, the scripted checks and a per-joint preview. Pure: nothing is written.
    A value outside the plausibility bounds is a question, unless a person passed
    `confirm_unusual` (the CLI flag, the dialog's confirm); it is then listed as an assumption.
    No agent tool passes it: an AI never confirms on a person's behalf."""
    from nagasim.core.robotics.records import robot_from_record

    spec = copy.deepcopy(spec) if isinstance(spec, dict) else {}
    questions: list = []
    assumptions: list = []
    unusual: list = []
    structure = spec.get("structure")
    if structure not in _STRUCTURE_ENUM:
        questions.append(f"the structure is not given or not known ({structure!r}); it is one of "
                         + ", ".join(_STRUCTURE_ENUM))
        return Proposal(False, {}, questions, assumptions)
    name = str(spec.get("name") or "").strip()
    if not name:
        questions.append("the robot has no name")
    reach_m = spec.get("reach_m")
    if reach_m is None:
        if structure != "gantry":
            what = "the working radius" if structure == "delta" else "the reach"
            questions.append(f"reach_m is not given; give {what} in metres")
    elif not is_finite_number(reach_m) or reach_m <= 0:
        questions.append("reach_m must be a number of metres above 0")
        reach_m = None
    elif reach_m > MAX_LENGTH_M:
        unusual.append(f"reach_m {reach_m:g}: millimetres? enter metres")
    payload = spec.get("payload_kg")
    if not is_finite_number(payload) or payload <= 0:
        questions.append("payload_kg is not given; give the handling capacity in kilograms")
        payload = None
    elif payload > MAX_PAYLOAD_KG:
        unusual.append(f"payload_kg {payload:g}: grams? enter kilograms")
    foot = spec.get("footprint_m")
    if not (isinstance(foot, list) and len(foot) == 2 and all(is_finite_number(v) and v > 0 for v in foot)):
        questions.append("footprint_m is not given; give the base's [width, depth] in metres")
    elif max(foot) > MAX_LENGTH_M:
        unusual.append(f"footprint_m {foot[0]:g} x {foot[1]:g}: millimetres? enter metres")
    plan = _axis_plan(spec, structure, questions)
    axes = _axes(spec, *plan, questions, assumptions, unusual) if plan else []
    record = {"name": name, "structure": structure}
    if spec.get("maker") or spec.get("model"):
        record["description"] = " ".join(str(spec[k]) for k in ("maker", "model") if spec.get(k))
    if structure == "chain":
        record["joints"] = copy.deepcopy(spec.get("joints") or [])
    else:
        dims = spec.get("dimensions") if isinstance(spec.get("dimensions"), dict) else {}
        scale = _scale(structure, reach_m, axes)
        params = {}
        for key in PARAMS[structure]:
            value = dims.get(key)
            if value is None:
                if scale:
                    value = round(STRUCTURES[structure].defaults[key] * scale, 4)
                    questions.append(f"{structure}: {key} is not given; {value:g} m is proposed from the reach; "
                                     "confirm it or give the datasheet's dimension drawing value")
                else:
                    questions.append(f"{structure}: {key} is not given; give the datasheet's dimension "
                                     "drawing value in metres")
                    continue
            elif not is_finite_number(value) or value < 0:
                questions.append(f"{structure}: {key} must be a number of metres")
                continue
            elif value > MAX_LENGTH_M:
                unusual.append(f"{key} {value:g}: millimetres? enter metres")
            params[key] = value
        record["params"] = params
    record["axes"] = axes
    if confirm_unusual:
        assumptions += [f"confirmed by the person: {u}" for u in unusual]
    else:
        questions += unusual
    for key, out in (("reach_m", reach_m), ("payload_max", payload)):
        if out is not None:
            record[key] = out
    if is_finite_number(spec.get("tcp_speed")) and spec["tcp_speed"] > 0:
        record["tcp_speed"] = spec["tcp_speed"]
    record["approximate"] = bool(spec.get("approximate", False))
    if spec.get("source"):
        record["source"] = str(spec["source"])
    try:
        robot = robot_from_record(record)
    except (ValueError, TypeError, KeyError) as exc:
        if not questions:
            questions.append(str(exc))
        return Proposal(False, record, questions, assumptions)
    checks = run_checks(record, spec, link_solids(robot))
    return Proposal(not questions and all(c["ok"] for c in checks), record, questions, assumptions, checks,
                    _preview(robot))


def _preview(robot: Robot) -> list:
    axes = {a.name: a for a in robot.axes}
    out = []
    for j in robot.joints:
        a = axes.get(j.name) if j.coupled is None else None
        out.append({"name": j.name, "type": j.kind, "pivot": [round(float(v), 4) for v in j.origin],
                    "axis": [round(float(v), 4) for v in j.axis],
                    "range": None if a is None else [a.lo, a.hi], "speed": None if a is None else a.speed})
    return out


# ---------------------------------------------------------------- the scripted checks
def run_checks(record: dict, spec: dict, solids) -> list:
    """The asset checks: the computed reach within max(0.02 m, 1 %) of the stated one; the
    record, read back through JSON, has the spec's ranges and speeds; no two link solids
    that are not parent and child overlap at home (oriented boxes, 1 mm shrink)."""
    from nagasim.core.robotics.records import robot_from_record

    robot = robot_from_record(json.loads(json.dumps(record)))
    out = []
    if robot.structure == "chain":
        # #1983: reach() of a chain is its stated reach_m, so the check compared it with itself.
        # The geometry gives an upper bound instead: the chain fully stretched.
        longest = _stretched_length(robot)
        stated = spec.get("reach_m") if is_finite_number(spec.get("reach_m")) else longest
        out.append({"name": "reach", "ok": bool(stated <= longest + max(0.02, 0.01 * longest)),
                    "detail": f"stated {stated:.3f} m, the chain stretched is {longest:.3f} m at most"})
    else:
        try:
            computed = reach(robot)
        except ValueError:
            computed = None
        stated = spec.get("reach_m") if is_finite_number(spec.get("reach_m")) else computed
        if computed is None or stated is None:
            out.append({"name": "reach", "ok": stated is not None, "detail": "the reach is the stated one"})
        else:
            tol = max(0.02, 0.01 * stated)
            out.append({"name": "reach", "ok": bool(abs(computed - stated) <= tol),
                        "detail": f"computed {computed:.3f} m, stated {stated:.3f} m (tolerance {tol:.3f} m)"})
    given = [a for a in spec.get("axes") or [] if isinstance(a, dict)]

    def same(key):
        if len(given) != len(robot.axes):
            return False
        for a, g in zip(robot.axes, given):
            want = g.get(key)
            have = [a.lo, a.hi] if key == "range" else [a.speed]
            want = want if key == "range" else [want]
            if not (isinstance(want, list) and len(want) == len(have) and all(is_finite_number(v) for v in want)
                    and all(abs(x - y) < 1e-9 for x, y in zip(have, want))):
                return False
        return True

    for name, key in (("ranges", "range"), ("speeds", "speed")):
        ok = same(key)
        out.append({"name": name, "ok": ok, "detail": f"the installed {name} are the spec's" if ok
                    else f"an installed {key} differs from the spec"})
    foot = spec.get("footprint_m")
    if not (isinstance(foot, list) and len(foot) == 2 and all(is_finite_number(v) for v in foot)):
        foot = [0.5, 0.5]           # its own question says why; float() of it may overflow (#2007)
    clash = _overlaps(robot, list(solids) + [base_solid(robot, foot)])
    out.append({"name": "overlap", "ok": not clash,
                "detail": "no links overlap at home" if not clash else
                "links overlap at home: " + ", ".join(f"{a} and {b}" for a, b in clash)})
    return out


def _stretched_length(robot: Robot) -> float:
    """The chain's length from the base through each joint origin and the tool, plus every prismatic
    stroke: the most any reach can be."""
    pts = [np.zeros(3)] + [np.asarray(j.origin, float) for j in robot.joints]
    total = sum(float(np.linalg.norm(b - a)) for a, b in zip(pts, pts[1:]))
    total += float(np.linalg.norm(robot.tool[:3, 3]))
    return total + sum(a.hi - a.lo for a in robot.axes if a.kind == "prismatic")


def _box(p0, p1, width, along=None):
    """(centre, half-axes as columns) of a box from p0 to p1, *width* square across."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    length = float(np.linalg.norm(d))
    u = d / length
    ref = np.asarray(along if along is not None else (0, 0, 1), float)
    v = ref - np.dot(ref, u) * u
    if np.linalg.norm(v) < 1e-6:
        v = np.array([1.0, 0, 0]) - u[0] * u
        if np.linalg.norm(v) < 1e-6:
            v = np.array([0, 1.0, 0]) - u[1] * u
    v = v / np.linalg.norm(v)
    w = np.cross(u, v)
    return (p0 + p1) / 2.0, np.stack([u * length / 2, v * width / 2, w * width / 2], axis=1)


def _cube(centre, half, axes=np.eye(3)):
    return np.asarray(centre, float), np.asarray(axes, float) * np.asarray(half, float)


def _size(robot: Robot) -> float:
    if robot.reach_m:
        return float(robot.reach_m)
    try:
        return float(reach(robot))
    except ValueError:
        pts = [j.origin for j in robot.joints]
        return max(sum(float(np.linalg.norm(b - a)) for a, b in zip(pts, pts[1:])), 0.25)


def base_name(robot: Robot) -> str:
    names = {j.name for j in robot.joints}
    return next(n for n in ("base", "robot_base", "robot_base_0") if n not in names)


def base_solid(robot: Robot, footprint) -> tuple:
    """The base, sized to the footprint: on the floor up to the first joint, or for a delta
    the plate it hangs from."""
    fw, fd = (float(v) for v in footprint)
    scale = _size(robot)
    if robot.structure == "delta":
        h, t = robot.params["mount_height"], 0.05 * (robot.params["upper_arm"] + robot.params["forearm"])
        return (base_name(robot), *_cube((0, 0, h + t / 2), (fw / 2, fd / 2, t / 2)))
    first = float(robot.joints[0].origin[2]) if robot.structure == "chain" else 0.0
    height = first if first > 0.02 else min(max(0.1 * scale, 0.02), 0.3)
    if robot.structure == "gantry":
        # #2094: a gantry stands on its frame's posts (`frame_solids`); its base is only the
        # rig's root, a thin disc under the column's rest, which is often over the belt it
        # picks from, so a footprint-wide plate there would cut the belt.
        w = min(max(0.08 * scale, 0.02), 0.3)
        return (base_name(robot), *_cube((0, 0, 0.005), (0.3 * w, 0.3 * w, 0.005)))
    return (base_name(robot), *_cube((0, 0, height / 2), (fw / 2, fd / 2, height / 2)))


def link_solids(robot: Robot) -> list:
    """One oriented box per moving part, at q = 0 in the engine frame: (part name, centre,
    half-axes as columns). A link runs from its joint's origin to the next one's (the last
    to the flange, drawn as a disc); a link of no length is a cube at its joint."""
    scale = _size(robot)
    w = min(max(0.08 * scale, 0.02), 0.3)
    p = robot.params
    if robot.structure == "delta":
        h, rb, re, ua, fa = (p[k] for k in ("mount_height", "base_radius", "effector_radius", "upper_arm",
                                            "forearm"))
        out = []
        for i, deg in enumerate(ARM_ANGLES):
            radial = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg)), 0.0])
            pivot, elbow = radial * rb + [0, 0, h], radial * (rb + ua) + [0, 0, h]
            out.append((f"a{i + 1}", *_box(pivot, elbow, 0.25 * ua)))
            along, gap = np.array([-radial[1], radial[0], 0.0]), rod_gap(p)
            for rod, side in (("b", 1.0), ("c", -1.0)):
                top = elbow + side * gap * along
                out.append((f"f{i + 1}_{rod}", *_box(top, top - [0, 0, fa], min(0.06 * fa, gap),
                                                     along=radial)))
        rest = delta_fk(p, robot.home)
        te = 0.3 * re
        out.append(("effector", *_cube(rest, (re, re, te / 2))))
        if len(robot.axes) > 3:
            out.append(("a4", *_cube(rest - [0, 0, te], (0.5 * re, 0.5 * re, te / 2))))
        return out
    if robot.structure == "gantry":
        h = p["mount_height"]
        x, y, z = robot.axes[:3]
        zs = z.hi - z.lo
        # #2094: the bridge and its carriage sit just over the flange's top (mount_height), and
        # the column is the stroke plus the carriage long, so at full stroke its top is still in
        # the carriage; at rest it stands up out of it, as a real z axis does. The bridge spans
        # the runway rails `frame_solids` holds it on.
        out = [("x", *_cube((-1.5 * w, (y.lo + y.hi) / 2, h + w),
                            (w / 2, (y.hi - y.lo) / 2 + _runway_gap(w) + w / 2, w / 2))),
               ("y", *_cube((-0.5 * w, 0, h + w), (w / 2, w / 2, w / 2))),
               ("z", *_box((0, 0, h), (0, 0, h + zs + 1.5 * w), 0.6 * w, along=(1, 0, 0)))]
        if len(robot.axes) > 3:
            out.append(("yaw", *_cube((0, 0, h - 0.05 * w), (0.4 * w, 0.4 * w, 0.05 * w))))
        return out
    flange = robot.flange
    out = []
    for k, j in enumerate(robot.joints):
        end = robot.joints[k + 1].origin if k + 1 < len(robot.joints) else (
            flange[:3, 3] if flange is not None else j.origin)
        if np.linalg.norm(end - j.origin) > 1e-6:
            out.append((j.name, *_box(j.origin, end, w, along=j.axis)))
        elif k + 1 == len(robot.joints):
            n = flange[:3, 2] if flange is not None else j.axis
            out.append((j.name, *_box(end, end + n * 0.25 * w, w)))
        else:
            out.append((j.name, *_cube(j.origin, (w / 2, w / 2, w / 2))))
    return out


def _runway_gap(w: float) -> float:
    """How far a gantry's runway rail stands outside its y stroke: two link widths, so its posts
    clear a belt the robot picks from at either end of the stroke."""
    return 2.0 * w


def frame_solids(robot: Robot) -> list:
    """The fixed frame a gantry's bridge rides on (#2094), in the base's frame: a runway rail
    along x at each end of the bridge, under it, as long as the bridge's travel, and a post
    under each rail end down to the floor. (name, centre, half-axes) like `link_solids`; [] for
    any other structure. Drawn in the base node: the frame does not move."""
    if robot.structure != "gantry":
        return []
    w = min(max(0.08 * _size(robot), 0.02), 0.3)
    h = robot.params["mount_height"]
    x, y = robot.axes[:2]
    x0, x1 = x.lo - 2.5 * w, x.hi - 0.5 * w     # the bridge's back and front edges, plus w / 2
    rail_z, post_top = h, h - 0.5 * w           # a rail's top is the bridge's underside
    out = []
    for k, ry in enumerate((y.lo - _runway_gap(w), y.hi + _runway_gap(w))):
        out.append((f"rail_{k + 1}", *_cube(((x0 + x1) / 2, ry, rail_z), ((x1 - x0) / 2, w / 2, w / 2))))
        for j, px in enumerate((x0 + w / 2, x1 - w / 2)):
            out.append((f"post_{k + 1}{j + 1}", *_cube((px, ry, post_top / 2), (w / 2, w / 2, post_top / 2))))
    return out


_G = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])      # to_gltf as a matrix


def _posed(robot: Robot, solids, q) -> dict:
    """{part: (centre, half-axes)} of the solids at axis values *q*, through the rig (glTF frame)."""
    from nagasim.scene.rigpose import part_matrices

    parts = part_matrices(rig_from_robot(robot), rig_values(robot, q))
    out = {}
    for name, centre, axes in solids:
        m = parts.get(name, np.eye(4))
        out[name] = (m[:3, :3] @ (_G @ centre) + m[:3, 3], m[:3, :3] @ (_G @ axes))
    return out


def _adjacent(robot: Robot) -> set:
    """Pairs of parts that touch by design: parent and child (through virtual joints),
    the base and the root parts, a delta's effector and its forearms."""
    rig = rig_from_robot(robot)["joints"]
    base = base_name(robot)

    def owner(name):
        while name is not None and rig[name].get("virtual"):
            name = rig[name].get("parent")
        return name or base

    pairs = {frozenset((name, owner(joint.get("parent")))) for name, joint in rig.items()
             if not joint.get("virtual")}
    if robot.structure == "delta":
        pairs |= {frozenset(("effector", f"f{i}_{rod}")) for i in (1, 2, 3) for rod in "bc"}
    return pairs


def _separated(a, b, shrink=0.001) -> bool:
    """The separating-axis test of two oriented boxes, each shrunk by *shrink*: 15 axes."""
    (ca, ha), (cb, hb) = a, b

    def shrunk(h):
        n = np.linalg.norm(h, axis=0)
        return h * (np.maximum(n - shrink, 0.0) / np.where(n > 0, n, 1.0))

    def units(h):
        n = np.linalg.norm(h, axis=0)
        return [h[:, i] / n[i] if n[i] > 1e-12 else np.eye(3)[i] for i in range(3)]

    ha, hb = shrunk(ha), shrunk(hb)
    ua, ub = units(ha), units(hb)
    d = cb - ca
    for axis in [*ua, *ub, *(np.cross(x, y) for x in ua for y in ub)]:
        n = np.linalg.norm(axis)
        if n < 1e-9:
            continue
        axis = axis / n
        if abs(float(d @ axis)) > np.abs(ha.T @ axis).sum() + np.abs(hb.T @ axis).sum():
            return True
    return False


def _overlaps(robot: Robot, solids) -> list:
    posed = _posed(robot, solids, robot.home)
    adjacent = _adjacent(robot)
    names = list(posed)
    return [(a, b) for i, a in enumerate(names) for b in names[i + 1:]
            if frozenset((a, b)) not in adjacent and not _separated(posed[a], posed[b])]


# ---------------------------------------------------------------- the mesh and the asset
_LINK_RGB = (0.93, 0.55, 0.13)       # sRGB: a painted casting
_BASE_RGB = (0.36, 0.38, 0.42)
_TRIS = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def _box_mesh(centre, axes) -> tuple:
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    corners = centre + signs @ axes.T
    tris = _TRIS if np.linalg.det(axes) > 0 else _TRIS[:, ::-1]
    return points_to_gltf(corners), tris


def _cylinder_mesh(centre, half, sides=24) -> tuple:
    """An elliptic cylinder filling the box (centre, half extents along X, Y, Z)."""
    rx, ry, hz = half
    angles = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = np.stack([rx * np.cos(angles), ry * np.sin(angles)], axis=1)
    low = np.column_stack([ring, np.full(sides, -hz)]) + centre
    high = np.column_stack([ring, np.full(sides, hz)]) + centre
    pts = np.vstack([low, high, [centre - [0, 0, hz]], [centre + [0, 0, hz]]])
    tris = []
    for i in range(sides):
        j = (i + 1) % sides
        tris += [[i, j, sides + j], [i, sides + j, sides + i], [2 * sides, j, i],
                 [2 * sides + 1, sides + i, sides + j]]
    return points_to_gltf(pts), np.array(tris)


def solid_parts(robot: Robot, footprint) -> list:
    from nagasim.scene.glb import make_material, to_linear

    link = make_material((*to_linear(_LINK_RGB), 1.0), roughness=0.45)
    base_mat = make_material((*to_linear(_BASE_RGB), 1.0), roughness=0.7)
    name, centre, axes = base_solid(robot, footprint)
    pos, tris = _cylinder_mesh(centre, np.linalg.norm(axes, axis=0))
    base = [(pos, None, tris, base_mat)]
    for _part, centre, axes in frame_solids(robot):
        pos, tris = _box_mesh(centre, axes)
        base.append((pos, None, tris, base_mat))
    parts = [(name, base)]
    for part, centre, axes in link_solids(robot):
        pos, tris = _box_mesh(centre, axes)
        parts.append((part, [(pos, None, tris, link)]))
    return parts


def solids_glb(robot: Robot, footprint_m) -> bytes:
    """The plain-solid GLB of *robot* at q = 0, real scale, glTF frame: a base cylinder sized
    to the footprint and one box per moving part, each node named like its rig joint."""
    from nagasim.scene.glb import build_glb

    return build_glb(solid_parts(robot, footprint_m))


# -------------------------------------------------- a model's own robot, drawn in the 3D view

# Bumped whenever `solid_parts` draws differently, so a cached GLB of the old look is not reused.
_RECORD_GLB_VERSION = 2
_EXTENTS: dict[str, tuple] = {}
_EXTENTS_KEPT = 256


def record_base_m(record: dict) -> tuple[float, float]:
    """The square base plate a model's robot record is drawn on: a record has no footprint
    field, so the base is a third of the robot's size, kept between 0.3 and 1 m. Raises
    ValueError (or TypeError, KeyError) for a record the engine refuses."""
    from nagasim.core.robotics.records import robot_from_record

    side = min(max(0.3 * _size(robot_from_record(record)), 0.3), 1.0)
    return side, side


def record_fingerprint(record: dict, footprint_m) -> str:
    from nagasim.core.utils import cache_key, sha256_text

    return sha256_text(cache_key([_RECORD_GLB_VERSION, record,
                                  [round(float(v), 6) for v in footprint_m]]))


def record_extent(record: dict, footprint_m) -> tuple[float, float, float, float, float]:
    """(w, d, h, cx, cz) metres of the robot's generated solids at q = 0 (`solid_parts`): the
    extent along the asset's x (w) and z (d), the height, and the extent's centre from the
    base (a gantry's beam runs to one side of it). In memory only, cached by the record's
    fingerprint; raises like `record_base_m` for a record the engine refuses."""
    from nagasim.core.robotics.records import robot_from_record

    key = record_fingerprint(record, footprint_m)
    if key not in _EXTENTS:
        pts = np.vstack([pos for _n, prims in solid_parts(robot_from_record(record), footprint_m)
                         for pos, *_ in prims])
        if len(_EXTENTS) >= _EXTENTS_KEPT:
            _EXTENTS.clear()
        low, high = pts.min(axis=0), pts.max(axis=0)
        _EXTENTS[key] = (float(high[0] - low[0]), float(high[2] - low[2]), float(high[1]),
                         float(high[0] + low[0]) / 2.0, float(high[2] + low[2]) / 2.0)
    return _EXTENTS[key]


def record_pick_solids(record: dict, footprint_m) -> tuple:
    """The robot's drawn solids at q = 0 (`solid_parts`'s base and link boxes), for picking:
    one `(centre, inverse half-axes)` per solid in the GLB's frame (y up, origin at the base),
    as plain tuples. A point p is inside a solid when every |inverse @ (p - centre)| <= 1; the
    base cylinder is picked as the box it fills. A solid of no volume is left out. Raises
    like `record_base_m` for a record the engine refuses."""
    from nagasim.core.robotics.records import robot_from_record

    robot = robot_from_record(record)
    to_g = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])   # `points_to_gltf`
    _name, centre, axes = base_solid(robot, footprint_m)
    out = []
    for centre, axes in [(centre, axes)] + [(c, a) for _p, c, a in (*frame_solids(robot), *link_solids(robot))]:
        axes_g = to_g @ np.asarray(axes, float)
        if abs(float(np.linalg.det(axes_g))) < 1e-12:
            continue
        out.append((tuple(float(v) for v in to_g @ np.asarray(centre, float)),
                    tuple(tuple(float(v) for v in row) for row in np.linalg.inv(axes_g))))
    return tuple(out)


# A robot's in-memory solids are named by this prefix and the record's fingerprint: never a path.
MEMORY_PREFIX = "memory:robot/"


def record_glb_bytes(record: dict, footprint_m) -> tuple[str, bytes]:
    """`(key, GLB bytes)` of `robotbuild.record_glb`'s solids, built in memory and written nowhere: for
    the read-only `view_3d` tool and the GLB export. *key* (`MEMORY_PREFIX` + the fingerprint)
    names the mesh in place of a path; raises like `record_base_m`."""
    from nagasim.core.robotics.records import robot_from_record

    return (MEMORY_PREFIX + record_fingerprint(record, footprint_m),
            solids_glb(robot_from_record(record), footprint_m))
