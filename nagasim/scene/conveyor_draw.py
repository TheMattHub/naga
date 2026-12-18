"""Floor geometry for drawing conveyor pieces in the editor (conveyor plan B, Task 2).

Qt-free: metres on the floor, the D1354 frame (x east, y south, heading in degrees clockwise on
screen). Pose maths goes through `nagasim.core.conveyor_path`; this module only adds what the
pointer needs: the nearest point on a path, a straight's length, an arc's sweep and port capture.
"""
from __future__ import annotations

import math

from nagasim.core import conveyor_path
from nagasim.core.conveyor_path import Pose
# The move rule is the engine's (`nagasim.core.floor`, agent tool gaps Task 4), so the agent's set_layout moves a
# piece the way the editor does; the names stay importable here for the editor's callers.
from nagasim.core.floor import (  # noqa: F401
    belt_width_m, capture, drop_delta, drop_merges, floor_geometry, is_join, is_piece,
    length_factor, link_keys, meets, merge_joined, merge_meets, move_floor, piece_joins,
    point_refusal, relink, stale_merges, unlink)

__all__ = ["MIN_PIECE_M", "floor_geometry", "belt_factor", "new_belt_factor", "nearest_on_path",
           "offset_polyline", "guide_polylines", "straight_length", "arc_sweep", "capture",
           "to_belt_path", "is_piece",
           "link_keys", "is_join", "piece_joins", "unlink", "drop_delta", "relink", "belt_width_m",
           "point_refusal", "remove_divert", "point_at", "divert_spot", "merge_point",
           "meets", "merge_meets", "merge_joined", "stale_merges", "drop_merges", "side_drop",
           "move_floor"]

MIN_PIECE_M = 0.05      # the shortest straight the pointer can draw


def belt_factor(document, name: str) -> float:
    """Metres per unit of the belt's `length_unit` (the model's unit when the belt sets none)."""
    return length_factor(document, document.blocks[name].params or {})


def new_belt_factor(document) -> float:
    """`belt_factor` of a belt not yet added: a new belt sets no unit, so the model's."""
    return length_factor(document, {})


def _left(heading: float, dx: float, dy: float) -> float:
    """The part of (dx, dy) to the left of *heading* on screen (positive = left)."""
    h = math.radians(heading)
    return dx * math.sin(h) - dy * math.cos(h)


def _round_angle(pose: Pose, point, radius: float, sign: float) -> float:
    """Radians swept round the turn's centre from *pose* to *point*, in [0, 2 pi); *sign* is +1
    for a right turn (clockwise on screen), -1 for a left."""
    h = math.radians(pose.heading)
    cx, cy = pose.x - sign * radius * math.sin(h), pose.y + sign * radius * math.cos(h)
    start = math.atan2(-sign * math.cos(h), sign * math.sin(h))
    here = math.atan2(point[1] - cy, point[0] - cx)
    return (sign * (here - start)) % (2.0 * math.pi)


def nearest_on_path(start: Pose, segments, point) -> tuple[float, str, float]:
    """(s, side, offset): the distance along the path of the point nearest *point*, the side of
    the path it lies on ("left" / "right" of travel on screen) and the distance in metres.
    Closed form per piece (projection on a straight, angle round an arc's centre), not sampled."""
    best = None
    pose, run = Pose(*start), 0.0
    for seg in segments:
        if seg.kind == "straight":
            h = math.radians(pose.heading)
            local = ((point[0] - pose.x) * math.cos(h) + (point[1] - pose.y) * math.sin(h))
            local = min(max(local, 0.0), seg.length)
        else:
            sign = -1.0 if seg.turn == "left" else 1.0
            sweep = math.radians(seg.angle)
            theta = _round_angle(pose, point, seg.radius, sign)
            if theta > sweep:   # past the end: the nearer end of the piece
                theta = sweep if theta - sweep < 2.0 * math.pi - theta else 0.0
            local = theta * seg.radius
        there = conveyor_path.pose_at(pose, [seg], local)
        dx, dy = point[0] - there.x, point[1] - there.y
        dist = math.hypot(dx, dy)
        if best is None or dist < best[0] - 1e-12:
            best = (dist, run + local, "left" if _left(there.heading, dx, dy) > 0 else "right")
        pose = conveyor_path.pose_at(pose, [seg], seg.length)
        run += seg.length
    if best is None:
        return 0.0, "right", math.hypot(point[0] - start.x, point[1] - start.y)
    return best[1], best[2], best[0]


def offset_polyline(start: Pose, segments, a: float, b: float, offset: float,
                    step_deg: float = 10.0) -> list[tuple[float, float]]:
    """The points of the path stretch [*a*, *b*] (metres along it) moved *offset* metres to the
    left of travel (negative: the right); an arc's part in chords of at most *step_deg*."""
    points: list[tuple[float, float]] = []

    def add(s: float) -> None:
        pose = conveyor_path.pose_at(start, segments, s)
        h = math.radians(pose.heading)
        point = (pose.x + offset * math.sin(h), pose.y - offset * math.cos(h))
        if not points or math.hypot(point[0] - points[-1][0], point[1] - points[-1][1]) > 1e-12:
            points.append(point)
    s0 = 0.0
    for seg in segments:
        lo, hi = max(a, s0), min(b, s0 + seg.length)
        if hi > lo:
            steps = 1 if seg.kind == "straight" else \
                max(1, math.ceil(seg.angle * (hi - lo) / seg.length / step_deg - 1e-9))
            add(lo)
            for k in range(1, steps + 1):
                add(lo + (hi - lo) * k / steps)
        s0 += seg.length
    return points


def guide_polylines(start: Pose, segments, runs, offset: float) -> list[list[tuple[float, float]]]:
    """One polyline per stretch of a guide *offset* metres to the left (negative: right) over
    *runs* ((a, b) in metres): the 3D kit's rule, so a part of an arc whose radius on that side
    is 0 or less has no guide and breaks the line there."""
    lines: list[list[tuple[float, float]]] = []
    for a, b in runs:
        s0, joined = 0.0, False
        for seg in segments:
            lo, hi = max(a, s0), min(b, s0 + seg.length)
            # A left turn's centre is on the left, so a left offset shrinks its radius.
            radius = math.inf if seg.kind == "straight" else \
                seg.radius - offset if seg.turn == "left" else seg.radius + offset
            if hi - lo > 1e-9 and radius > 0:
                points = offset_polyline(start, segments, lo, hi, offset)
                if joined:
                    lines[-1].extend(points[1:])
                else:
                    lines.append(points)
                joined = True
            elif hi - lo > 1e-9:
                joined = False
            s0 += seg.length
    return [line for line in lines if len(line) > 1]


def straight_length(start: Pose, point) -> float:
    """The pointer's projection on the start heading, at least `MIN_PIECE_M`."""
    h = math.radians(start.heading)
    run = (point[0] - start.x) * math.cos(h) + (point[1] - start.y) * math.sin(h)
    return max(run, MIN_PIECE_M)


def arc_sweep(start: Pose, point, radius: float, step_deg: float = 15.0,
              turn: str | None = None) -> dict:
    """The arc piece of *radius* that turns from *start* towards *point*: the turn is the pointer's
    side of the heading (or *turn* when given: an arc that keeps its side), the angle is the sweep
    round the centre to the pointer, rounded to *step_deg* and held between one step and 360.
    *step_deg* 0 rounds to 0.01 deg instead (Alt: free)."""
    if turn in ("left", "right"):
        sign = -1.0 if turn == "left" else 1.0
    else:
        sign = -1.0 if _left(start.heading, point[0] - start.x, point[1] - start.y) > 0 else 1.0
    deg = math.degrees(_round_angle(start, point, radius, sign))
    if step_deg:
        angle = min(360.0, max(step_deg, round(deg / step_deg) * step_deg))
    else:
        angle = min(360.0, max(0.01, round(deg, 2)))
    return {"arc": {"radius": radius, "angle": int(angle) if angle == int(angle) else angle,
                    "turn": "left" if sign < 0 else "right"}}


def to_belt_path(segments_m: list, factor: float) -> list[dict]:
    """The belt's `path` param from segments in metres: lengths and radii in the belt's unit
    (*factor* metres per unit), rounded by `conveyor_path.round_length`."""
    out = []
    for seg in segments_m:
        if seg.kind == "straight":
            out.append({"straight": conveyor_path.round_length(seg.length / factor, factor)})
        else:
            angle = int(seg.angle) if float(seg.angle).is_integer() else seg.angle
            out.append({"arc": {"radius": conveyor_path.round_length(seg.radius / factor, factor),
                                "angle": angle,
                                "turn": seg.turn}})
    return out


# -- moving a piece (Task 5, O10: a move unlinks, a drop inside capture re-links) ------------
# The rules live in `nagasim.core.document` (agent tool gaps Task 4, imported above).


# -- diverts and merges on the floor (Task 6, O6 a) --------------------------------------------

def remove_divert(document, name: str, index: int) -> bool:
    """Remove divert *index* of belt *name* in the caller's transaction (#2038): its entry, the
    link that leaves by its port d<index>, and that port in the other diverts' rule exits; a
    later divert's port moves down one (d<j> -> d<j-1>) on its links, a link that took its slot
    by order included (it is pinned), and in the rules. False when there is no such divert."""
    from nagasim.core.conveyor_checks import exit_links
    block = document.blocks.get(name)
    params = (block.params or {}) if block is not None else {}
    diverts = params.get("diverts")
    if (block is None or block.type != "CONVEYOR" or not isinstance(diverts, list)
            or not 0 <= index < len(diverts)):
        return False
    gone = f"d{index}"

    def renumber(port: str) -> str:
        number = port[1:] if port.startswith("d") else ""
        return f"d{int(number) - 1}" if number.isdigit() and int(number) > index else port

    def rule_without(divert):
        rule = divert.get("rule") if isinstance(divert, dict) else None
        if not isinstance(rule, dict) or not isinstance(rule.get("exits"), list):
            return divert
        exits = []
        for spec in rule["exits"]:
            port, colon, target = spec.partition(":") if isinstance(spec, str) else (spec, "", "")
            if port != gone:
                exits.append(renumber(port) + colon + target if isinstance(port, str) else spec)
        return {**divert, "rule": {**rule, "exits": exits}}

    records = document.link_records()
    mine = [(key, link) for key, link in zip(link_keys(records), records) if link.source == name]
    rows = [{"source": name, "target": link.target,
             "source_port": (link.ports or {}).get("source_port")} for _key, link in mine]
    key_of = {id(row): key for row, (key, _link) in zip(rows, mine)}
    leaving = {key_of[id(row)]: port for port, row in
               exit_links({"name": name, "type": block.type, "params": params}, rows).items()}
    document.set_params(name, {**params, "diverts": [
        rule_without(d) for k, d in enumerate(diverts) if k != index]})
    # Pins first: they keep every key, and unlink then removes one link of its own pair.
    for (src, tgt, n), port in leaving.items():
        if renumber(port) != port:
            document.set_link_ports(src, tgt, index=n, source_port=renumber(port))
    unlink(document, [key for key, port in leaving.items() if port == gone])
    return True


def point_at(document, name: str, s_m: float) -> float:
    """*s_m* metres along belt *name* in its own unit, rounded by `conveyor_path.round_length`
    (a kilometre belt keeps its centimetres; 0.01 of its unit would be 10 m)."""
    factor = belt_factor(document, name)
    return conveyor_path.round_length(s_m / factor, factor)


def divert_spot(document, name: str, point) -> tuple[float, str]:
    """(at in the belt's unit, side) of a divert at floor *point* (metres) on belt *name*:
    the nearest point of its path (`point_at`), on the pointer's side."""
    start, segments, _diverts = floor_geometry(document, name)
    s_m, side, _offset = nearest_on_path(start, segments, point)
    return point_at(document, name, s_m), side


def merge_point(document, trunk: str, at: float):
    """The floor point (metres) on belt *trunk*'s centreline at *at* (its unit), or None (the
    engine's `floor.merge_point`, which `place_feeder` shares)."""
    from nagasim.core.floor import merge_point as engine_merge_point
    there = engine_merge_point(document, trunk, at)
    return None if there is None else (there.x, there.y)


def side_drop(document, name: str, end, in_tol_m: float):
    """(trunk, s in metres) when belt *name*'s end at floor *end* lies on another floor belt's
    band (inside its width) and not within *in_tol_m* of that belt's in port: the merge a
    drop there makes (O6 a). The nearest band wins; None when there is none."""
    best = None
    for trunk, block in document.blocks.items():
        if trunk == name or not is_piece(document, trunk) or block.type != "CONVEYOR":
            continue
        geometry = floor_geometry(document, trunk)
        if geometry is None or not geometry[1]:
            continue
        start = geometry[0]
        if math.hypot(end[0] - start.x, end[1] - start.y) <= in_tol_m:
            continue
        s_m, _side, offset = nearest_on_path(start, geometry[1], end)
        # Past either end the nearest point is the end itself: that is no side of the belt,
        # so the drop is no merge at all (not a refused one).
        if offset > belt_width_m(block.params) / 2.0 \
                or not 0.0 < s_m < conveyor_path.path_length(geometry[1]):
            continue
        if best is None or offset < best[0]:
            best = (offset, trunk, s_m)
    return None if best is None else (best[1], best[2])

