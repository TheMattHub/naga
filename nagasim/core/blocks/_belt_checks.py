"""A CONVEYOR's and a CONVEYOR_TRANSFER's own validation checks, moved out of
`core/schema/sections_validation.py` (audit B2, D2045). They stay called from
`_validate_travel` where they ran, not from `BlockSpec.check`: the order the validators run
is the order problems are reported in, and `SPEC.check` runs later, in the per-block loop."""
from __future__ import annotations

from nagasim.core.blocks.transfer_piece import MECHANISMS as TRANSFER_MECHANISMS
from nagasim.core import conveyor_look
from nagasim.core.conveyor_path import parse_path, path_length
from nagasim.core.conveyor_types import TYPES as CONVEYOR_TYPES
from nagasim.core.problems import problem
from nagasim.core.routing import (RouteRule, divert_exits, divert_groups, divert_slots, rule_spec,
                                  validate_rule)
from nagasim.core.timeunits import UNITS as TIME_UNITS
from nagasim.core.utils import is_finite_number

__all__ = ["check_conveyor", "check_transfer"]


def check_conveyor(problems: list, name: str, params: dict, at: str, nodes: set, known_nodes: str,
                   resources: set) -> None:
    """A CONVEYOR's own checks, at `/blocks/i/params`: `_validate_travel` calls this where its
    belt branch was, so the problems keep their order (D2045). *nodes*: the network's node
    names; *known_nodes*: them listed for a hint; *resources*: the declared resources, sets
    and fleets."""
    for field in ("speed", "spacing"):
        value = params.get(field, 1.0)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
            problems.append(problem(
                "E_CONVEYOR_PARAM", f"{name}: {field} must be a number > 0",
                f"{at}/{field}", block=name,
                hint="speed is belt length per time unit; spacing is the belt one "
                     "entity takes",
                fields={"case": "number", "field": field}))
    for field in ("gap", "cell"):
        value = params.get(field, 0.0)
        if not is_finite_number(value) or value < 0:
            problems.append(problem(
                "E_CONVEYOR_PARAM", f"{name}: {field} must be a number >= 0",
                f"{at}/{field}", block=name,
                hint="gap is a typed belt's free length per item; cell its cell "
                     "length, 0 for 1 cm",
                fields={"case": "at_least_0", "field": field}))
    belt_type = params.get("type", "")
    if belt_type and belt_type not in CONVEYOR_TYPES:
        problems.append(problem(
            "E_CONVEYOR_PARAM", f"{name}: unknown conveyor type {belt_type!r}",
            f"{at}/type", block=name,
            hint=f"a type is one of {', '.join(CONVEYOR_TYPES)}, or empty for an "
                 "untyped belt",
            fields={"case": "type", "type": str(belt_type)}))
    length = params.get("length", 0.0)
    if not isinstance(length, (int, float)) or isinstance(length, bool) or length < 0:
        problems.append(problem(
            "E_CONVEYOR_PARAM", f"{name}: length must be a number >= 0", f"{at}/length",
            block=name, hint="0 takes the network distance between the two nodes",
            fields={"case": "length"}))
    ends = [str(params.get(f, "") or "").strip() for f in ("from_node", "to_node")]
    for field, node in zip(("from_node", "to_node"), ends):
        if node and node not in nodes:
            problems.append(problem(
                "E_CONVEYOR_PARAM", f"{name}: unknown network node '{node}'",
                f"{at}/{field}", block=name, hint=f"declared nodes: {known_nodes}",
                fields={"case": "node", "node": node}))
    path = params.get("path")
    has_path = bool(path)
    if has_path:
        _check_belt_path(problems, name, params, at, path, length, ends)
    if (not length) and not all(ends) and not has_path:
        problems.append(problem(
            "E_CONVEYOR_PARAM",
            f"{name}: no length: set `length`, or both `from_node` and `to_node`",
            f"{at}/length", block=name,
            hint="a belt needs a length before it can have a capacity or a travel time",
            fields={"case": "no_length"}))
    exit_resource = str(params.get("exit_resource", "") or "").strip()
    if exit_resource and exit_resource not in resources:
        problems.append(problem(
            "E_CONVEYOR_PARAM", f"{name}: unknown resource '{exit_resource}'",
            f"{at}/exit_resource", block=name,
            hint="the end stop is an ordinary resource; declare it under \"resources\"",
            fields={"case": "resource", "resource": exit_resource}))
    _check_belt_stops(problems, name, params, at, resources)
    _check_belt_diverts(problems, name, params, at)
    _check_belt_eyes(problems, name, params, at)
    _check_belt_merges(problems, name, params, at)
    _check_belt_zones(problems, name, params, at)
    _check_belt_release(problems, name, params, at)
    _check_belt_reverse(problems, name, params, at)
    problems.extend(conveyor_look.look_problems(name, params, at))


def _check_belt_stops(problems: list, name: str, params: dict, at: str, resources: set) -> None:
    """A CONVEYOR's `stops` (D732): each a point strictly on the belt with a time of 0 or
    more (an expression is checked with the others) and, when named, a declared resource.
    A belt whose length comes from the network has its `at` checked when it is built."""
    stops = params.get("stops") or []
    if not isinstance(stops, list):
        stops = [stops]
    length = params.get("length", 0.0)
    known = isinstance(length, (int, float)) and not isinstance(length, bool) and length > 0

    for index, stop in enumerate(stops):
        where = f"{at}/stops/{index}"
        if not isinstance(stop, dict) or set(stop) - {"at", "time", "resource"}:
            problems.append(problem(
                "E_CONVEYOR_STOP", f"{name}: stop {index} must be {{\"at\", \"time\", "
                f"\"resource\"?}}", where, block=name,
                hint="at is a distance from the belt's entry; time a number or an expression",
                fields={"case": "shape", "index": index}))
            continue
        place = stop.get("at")
        if not is_finite_number(place) or place <= 0 or (known and place >= length):
            problems.append(problem(
                "E_CONVEYOR_STOP", f"{name}: stop {index} at {place!r} is not on the belt",
                f"{where}/at", block=name,
                hint="at is between 0 and the belt's length, both excluded: the end is the "
                     "belt's own stop (exit_resource)",
                fields={"case": "off", "index": index}))
        time = stop.get("time", 0)
        if not (isinstance(time, str) and time.strip()) and not (is_finite_number(time) and time >= 0):
            problems.append(problem(
                "E_CONVEYOR_STOP", f"{name}: stop {index} time must be a number >= 0 or an "
                f"expression", f"{where}/time", block=name,
                hint="the time the part halts there, in the model's time unit",
                fields={"case": "time", "index": index}))
        resource = stop.get("resource", "")
        if resource and (not isinstance(resource, str) or resource.strip() not in resources):
            problems.append(problem(
                "E_CONVEYOR_STOP", f"{name}: stop {index}: unknown resource {resource!r}",
                f"{where}/resource", block=name,
                hint="the stop seizes an ordinary resource or set; declare it under "
                     "\"resources\"",
                fields={"case": "resource", "index": index, "resource": resource}))


def _belt_places(params: dict, *fields: str) -> list:
    """The `at` of every stop, divert or merge already on the belt (the fields named)."""
    return [p.get("at") for field in fields
            for p in (params.get(field) if isinstance(params.get(field), list) else [])
            if isinstance(p, dict) and is_finite_number(p.get("at"))]


def _check_belt_at(problems: list, name: str, params: dict, code: str, label: str, index: int,
                   item: dict, where: str, taken: list, off_hint: str, taken_hint: str) -> None:
    """The `at` of a divert or merge: strictly on the belt and not on another point (D851,
    D854). Records the point in *taken* when it is fine."""
    length = params.get("length", 0.0)
    known = isinstance(length, (int, float)) and not isinstance(length, bool) and length > 0
    place = item.get("at")
    if not is_finite_number(place) or place <= 0 or (known and place >= length):
        problems.append(problem(
            code, f"{name}: {label} {index} at {place!r} is not on the belt",
            f"{where}/at", block=name, hint=off_hint,
            fields={"case": "a2_off", "index": index}))
    elif any(abs(place - other) <= 1e-9 for other in taken):
        problems.append(problem(
            code, f"{name}: {label} {index} at {place!r} is on another point of the belt",
            f"{where}/at", block=name, hint=taken_hint,
            fields={"case": "a2_taken", "index": index}))
    else:
        taken.append(place)


def _check_points_on_path(problems: list, name: str, params: dict, at: str, total: float) -> None:
    """A11 (D1371): a path belt has no `length`, so the point checks bound `at` by 0 only; each
    stop, divert, merge and eye must also lie before the path's end (both in length_unit)."""
    for field, label in (("stops", "stop"), ("diverts", "divert"), ("merges", "merge"),
                         ("eyes", "eye")):
        points = params.get(field)
        for index, point in enumerate(points if isinstance(points, list) else []):
            place = point.get("at") if isinstance(point, dict) else None
            if is_finite_number(place) and place >= total:
                problems.append(problem(
                    "E_CONVEYOR_PARAM", f"{name}: {label} {index} at {place!r} is past the end "
                    f"of the belt's path ({total:g})", f"{at}/{field}/{index}/at", block=name,
                    hint="at is a distance from the belt's entry, less than the path's length",
                    fields={"case": "path_at", "what": f"{label} {index}"}))


def _check_belt_path(problems: list, name: str, params: dict, at: str, path, length,
                     ends: list) -> None:
    """A CONVEYOR's `path` (conveyor system A): well-formed pieces, and the only source of the
    belt's length, so a length or end nodes beside it are two answers to one question."""
    try:
        total = path_length(parse_path(path))
    except ValueError as exc:
        total = None
        problems.append(problem(
            "E_CONVEYOR_PATH", f"{name}: {exc}", f"{at}/path", block=name,
            hint="a piece is {\"straight\": length} or {\"arc\": {\"radius\", \"angle\", \"turn\"}}",
            fields={"case": "piece"}))
    if total is not None:
        _check_points_on_path(problems, name, params, at, total)
    if ((isinstance(length, (int, float)) and not isinstance(length, bool) and length > 0)
            or any(ends)):
        problems.append(problem(
            "E_CONVEYOR_PATH", f"{name}: a belt with a path takes its length from the path",
            f"{at}/path", block=name,
            hint="set `length` to 0 and clear from_node and to_node, or empty the path",
            fields={"case": "both"}))


def _check_belt_diverts(problems: list, name: str, params: dict, at: str) -> None:
    """A CONVEYOR's `diverts` (D851, D852): each a point strictly on the belt, not on another
    point, with a condition, a push time of 0 or more (expressions are checked with the
    others) and a when_full of "wait" or "pass". Its links are checked with the graph."""
    diverts = params.get("diverts") or []
    if not isinstance(diverts, list):
        diverts = [diverts]
    taken = _belt_places(params, "stops")
    for index, divert in enumerate(diverts):
        where = f"{at}/diverts/{index}"
        if not isinstance(divert, dict) or set(divert) - {
                "at", "condition", "time", "when_full", "intercept", "on_late", "side",
                "angle", "rule", "rule_group"} \
                or not isinstance(divert.get("intercept", False), bool) \
                or ("on_late" in divert and not divert.get("intercept")):
            problems.append(problem(
                "E_CONVEYOR_DIVERT", f"{name}: divert {index} must be {{\"at\", \"condition\" or "
                f"\"rule\"/\"rule_group\", \"time\"?, \"when_full\"?, \"intercept\"?, "
                f"\"on_late\"?, \"side\"?, \"angle\"?}}", where,
                block=name,
                hint="at is a distance from the belt's entry; condition an expression; "
                     "on_late only with intercept",
                fields={"case": "a2_shape", "index": index}))
            continue
        _check_belt_at(problems, name, params, "E_CONVEYOR_DIVERT", "divert", index, divert,
                       where, taken,
                       "at is between 0 and the belt's length, both excluded: the end is link 0",
                       "move it, or the stop or divert already there")
        condition = divert.get("condition", "")
        routed = "rule" in divert or "rule_group" in divert       # A7: routed by its rule
        if not routed and not (isinstance(condition, bool)
                               or (isinstance(condition, str) and condition.strip())):
            problems.append(problem(
                "E_CONVEYOR_DIVERT", f"{name}: divert {index} needs a condition",
                f"{where}/condition", block=name,
                hint="an expression read as the part reaches it, e.g. entity.lane == 2",
                fields={"case": "a2_condition", "index": index}))
        time = divert.get("time", 0)
        if (not (isinstance(time, str) and time.strip())
                and not (is_finite_number(time) and time >= 0)):
            problems.append(problem(
                "E_CONVEYOR_DIVERT", f"{name}: divert {index} time must be a number >= 0 or "
                f"an expression", f"{where}/time", block=name,
                hint="the push time, in the model's time unit",
                fields={"case": "a2_time", "index": index}))
        if divert.get("when_full", "wait") not in ("wait", "pass"):
            problems.append(problem(
                "E_CONVEYOR_DIVERT", f"{name}: divert {index} when_full must be \"wait\" or "
                f"\"pass\"", f"{where}/when_full", block=name,
                hint="wait: the part stays until its target has room; pass: it rides on",
                fields={"case": "a2_full", "index": index}))
        if divert.get("side", "left") not in ("left", "right"):
            problems.append(problem(
                "E_CONVEYOR_DIVERT", f"{name}: divert {index} side must be \"left\" or "
                f"\"right\"", f"{where}/side", block=name,
                hint="the side of the belt's heading its exit port faces on the floor plan",
                fields={"case": "a3_side", "index": index}))
        angle = divert.get("angle", 90)
        if not (is_finite_number(angle) and 0 < angle < 180):
            problems.append(problem(
                "E_CONVEYOR_PARAM", f"{name}: divert {index} angle must be a number above 0 "
                f"and below 180", f"{where}/angle", block=name,
                hint="degrees from the belt's travel to the branch: 90 square, 45 leaning "
                     "forward",
                fields={"case": "divert_angle", "index": index}))
        if divert.get("intercept"):
            _check_belt_intercept(problems, name, divert, index, where)
    _check_belt_routes(problems, name, diverts, at)
    _check_merges_in_groups(problems, name, diverts, params.get("merges"), at)


def _group_rule(members: list) -> RouteRule | None:
    """The RouteRule of a divert group, its exits the diverts' ports when it names none; None
    when the group or its rule is not usable (reported by `_check_belt_routes`)."""
    rule = members[0][1].get("rule")
    if not isinstance(rule, dict):
        return None
    spec = rule_spec(rule, divert_exits(index for index, _divert in members))
    try:
        return RouteRule.from_dict(spec)
    except ValueError:
        return None


def _check_merges_in_groups(problems: list, name: str, diverts: list, merges, at: str) -> None:
    """R38: a part that joins at a merge between a rule group's first and last divert never
    meets the group's rule, which runs at its first divert, so it rides past every divert of
    the group: a warning."""
    if not isinstance(merges, list):
        return
    for key, members in divert_groups(diverts).items():
        ats = [d.get("at") for _index, d in members if is_finite_number(d.get("at"))]
        if len(ats) < 2:
            continue
        for index, merge in enumerate(merges):
            point = merge.get("at") if isinstance(merge, dict) else None
            if is_finite_number(point) and min(ats) < point < max(ats):
                problems.append(problem(
                    "W_ROUTE_RULE", f"{name}: merge {index} joins inside rule group "
                    f"{key!r}, past its first divert, so its parts are never routed",
                    f"{at}/merges/{index}/at", block=name,
                    hint="move the merge before the group's first divert, or after its last",
                    fields={"case": "merge_in_group", "index": index, "group": key}))


def _check_belt_routes(problems: list, name: str, diverts: list, at: str) -> None:
    """A CONVEYOR's routed diverts (A7, D1359): a `rule` on the first divert of its group
    along the belt and only there, a usable RouteRule with one exit per divert of the group,
    and no condition, robot pick or "pass" beside it."""
    for key, members in divert_groups(diverts).items():
        first, divert = members[0]
        where = f"{at}/diverts/{first}"
        for index, member in members:
            group = member.get("rule_group", "")
            condition = member.get("condition", "")
            if not isinstance(group, str) or ("rule_group" in member and not group.strip()):
                problems.append(problem(
                    "E_CONVEYOR_DIVERT", f"{name}: divert {index} rule_group must be a name",
                    f"{at}/diverts/{index}/rule_group", block=name,
                    hint="the diverts that share one rule name the same group",
                    fields={"case": "route_group", "index": index}))
            if (condition not in ("", None)) or member.get("intercept") \
                    or member.get("when_full", "wait") == "pass":
                problems.append(problem(
                    "E_CONVEYOR_DIVERT", f"{name}: divert {index} is routed by a rule, so it "
                    f"takes no condition, robot pick or when_full \"pass\"",
                    f"{at}/diverts/{index}", block=name,
                    hint="remove the condition, intercept or when_full: the rule picks the exit",
                    fields={"case": "route_mix", "index": index}))
        if "rule" not in divert or any("rule" in member for _i, member in members[1:]):
            problems.append(problem(
                "E_CONVEYOR_DIVERT", f"{name}: divert {first} is the first of rule group "
                f"{key!r} along the belt, so it carries the rule, and only it",
                where, block=name,
                hint="give the rule once, on the group's first divert; the others name the group",
                fields={"case": "route_group", "index": first}))
            continue
        spec = rule_spec(divert["rule"], divert_exits(index for index, _member in members))
        try:
            validate_rule(spec)
        except ValueError as exc:
            problems.append(problem(
                "E_CONVEYOR_DIVERT", f"{name}: divert {first} rule: {exc}", f"{where}/rule",
                block=name, hint="kind is one of fixed, sequential, cyclic, round_robin, "
                                 "least_loaded, condition, attribute, item",
                fields={"case": "route_rule", "index": first}))
            continue
        try:
            divert_slots(spec["exits"], len(members))
        except ValueError as exc:
            problems.append(problem(
                "E_CONVEYOR_DIVERT", f"{name}: divert {first} rule: {exc}", f"{where}/rule/exits",
                block=name, hint="one exit per divert of the group, in belt order, and at most "
                                 "one exit named out (the belt's end)",
                fields={"case": "route_rule", "index": first}))


def _check_belt_intercept(problems: list, name: str, divert: dict, index: int,
                          where: str) -> None:
    """An intercept divert (D1343) hands the part to a robot that meets it on the move: it
    has no push time and no places to be full (the robot's readiness is its room), and its
    on_late is "wait", "pass" or an expression."""
    time = divert.get("time", 0)
    timed = not (isinstance(time, (int, float)) and not isinstance(time, bool) and time == 0)
    if "when_full" in divert or timed:
        field = "when_full" if "when_full" in divert else "time"
        problems.append(problem(
            "E_CONVEYOR_DIVERT", f"{name}: divert {index} meets a robot, so it takes no push "
            f"time and no when_full", f"{where}/{field}", block=name,
            hint="remove time and when_full: the robot's readiness is the room",
            fields={"case": "a2_intercept", "index": index}))
    late = divert.get("on_late", "wait")
    if not isinstance(late, str) or not late.strip():
        problems.append(problem(
            "E_CONVEYOR_DIVERT", f"{name}: divert {index} on_late must be wait, pass or an "
            f"expression", f"{where}/on_late", block=name,
            hint="wait: the part stands for the robot; pass: it rides on; else an expression "
                 "read per part, true to wait",
            fields={"case": "a2_late", "index": index}))


def _check_belt_eyes(problems: list, name: str, params: dict, at: str) -> None:
    """A CONVEYOR's `eyes` (D1347): each {at, edge?, assign?, signal?} on the belt, not on
    another point (a back eye at its `at` plus the part length), and `part_length` no longer
    than the spacing. Expressions of the assign rows are checked with the others."""
    length = params.get("length", 0.0)
    known = is_finite_number(length) and length > 0
    spacing = params.get("spacing", 1.0)
    part = params.get("part_length", 0.0)
    # Lengths are compared only in one unit; the engine checks the rest at build.
    units = {k: params.get(k + "_unit", "base") for k in ("length", "spacing", "part_length")}
    if is_finite_number(part) and part > 0:
        same_unit = units["part_length"] == units["length"]
        with_spacing = units["part_length"] == units["spacing"]
    else:
        same_unit = with_spacing = units["spacing"] == units["length"]
    # A typed belt ignores `spacing`; the engine checks its cell at build.
    if with_spacing and not params.get("type") and is_finite_number(part) \
            and is_finite_number(spacing) and part > spacing + 1e-9:
        problems.append(problem(
            "E_CONVEYOR_EYE", f"{name}: part_length {part!r} is longer than the spacing "
            f"{spacing!r}", f"{at}/part_length", block=name,
            hint="a part is no longer than the distance between two parts",
            fields={"case": "a2_length"}))
    eyes = params.get("eyes") or []
    if not isinstance(eyes, list):
        eyes = [eyes]
    taken = _belt_places(params, "stops", "diverts", "merges")
    back = part if is_finite_number(part) and part > 0 else spacing
    for index, eye in enumerate(eyes):
        where = f"{at}/eyes/{index}"
        if not isinstance(eye, dict) or set(eye) - {"at", "edge", "assign", "signal"}:
            problems.append(problem(
                "E_CONVEYOR_EYE", f"{name}: eye {index} must be {{\"at\", \"edge\"?, "
                f"\"assign\"?, \"signal\"?}}", where, block=name,
                hint="at is a distance from the belt's entry",
                fields={"case": "a2_shape", "index": index}))
            continue
        edge = eye.get("edge", "front")
        if edge not in ("front", "back"):
            problems.append(problem(
                "E_CONVEYOR_EYE", f"{name}: eye {index} edge {edge!r} is not front or back",
                f"{where}/edge", block=name,
                hint="front: as the part's front reaches `at`; back: as its back clears it",
                fields={"case": "a2_edge", "index": index}))
        place = eye.get("at")
        on_belt = is_finite_number(place) and place > 0 and (not known or place < length)
        # A typed belt's item lengths come from the entity types, which the engine checks.
        if (edge == "back" and on_belt and same_unit and is_finite_number(back)
                and not params.get("type")):
            place += back       # the front's place when the back clears `at`
            if known and place >= length - 1e-9:
                problems.append(problem(
                    "E_CONVEYOR_EYE", f"{name}: eye {index}'s back edge is at {place:g}, past "
                    f"the end", f"{where}/at", block=name,
                    hint="a back eye needs a part length of room before the end",
                    fields={"case": "a2_back", "index": index}))
                continue
        # A typed back eye is placed per item length at build: only its sensor is checked here.
        clear = [] if edge == "back" and params.get("type") else taken
        _check_belt_at(problems, name, params, "E_CONVEYOR_EYE", "eye", index, {"at": place},
                       where, clear, "at is between 0 and the belt's length, both excluded",
                       "move it, or the point already there")
        assign = eye.get("assign", [])
        for row, entry in enumerate(assign if isinstance(assign, list) else [None]):
            target = entry.get("target") if isinstance(entry, dict) else None
            expr = entry.get("expr") if isinstance(entry, dict) else None
            ok = isinstance(target, str) and bool(target.strip()) and not isinstance(expr, bool) \
                and ((isinstance(expr, str) and bool(expr.strip())) or is_finite_number(expr)) \
                and not set(entry) - {"target", "expr"}
            if not ok:
                problems.append(problem(
                    "E_CONVEYOR_EYE", f"{name}: eye {index} assignment {row} needs a target "
                    f"and an expression", f"{where}/assign/{row}", block=name,
                    hint="a row is {\"target\": \"entity.x\", \"expr\": \"1\"}",
                    fields={"case": "a2_assign", "index": index, "row": row}))
        if not isinstance(eye.get("signal", ""), str):
            problems.append(problem(
                "E_CONVEYOR_EYE", f"{name}: eye {index} signal must be a name",
                f"{where}/signal", block=name, hint="the name of the signal the eye raises",
                fields={"case": "a2_signal", "index": index}))


# A CONVEYOR_TRANSFER's numbers: 0 is a real value for these, not for a speed or a rate
_TRANSFER_AT_LEAST_0 = ("lift_time", "transfer_speed", "cross_length", "entry_length",
                        "turn_ramp", "lift_height")
_TRANSFER_ABOVE_0 = ("turn_rate", "lift_speed")


def check_transfer(problems: list, name: str, params: dict, at: str) -> None:
    """A CONVEYOR_TRANSFER's mechanism, its exits {port, angle} with distinct ports, and its
    times, lengths and speeds (conveyor system A8)."""
    mechanism = params.get("mechanism", "popup")
    if mechanism not in TRANSFER_MECHANISMS:
        problems.append(problem(
            "E_CONVEYOR_PARAM", f"{name}: mechanism {mechanism!r} is not one of "
            f"{', '.join(TRANSFER_MECHANISMS)}", f"{at}/mechanism", block=name,
            hint="a pop-up transfer, a turntable or a lift",
            fields={"case": "transfer_mechanism", "mechanism": str(mechanism)}))
    exits = params.get("exits", [])
    seen = set()
    for index, spec in enumerate(exits if isinstance(exits, list) else [None]):
        port = spec.get("port") if isinstance(spec, dict) else None
        if not (isinstance(port, str) and port.strip() and is_finite_number(spec.get("angle"))
                and not set(spec) - {"port", "angle"}):
            problems.append(problem(
                "E_CONVEYOR_PARAM", f"{name}: exit {index} needs a port name and an angle",
                f"{at}/exits/{index}", block=name,
                hint="each exit is {\"port\": <name>, \"angle\": <degrees from the entry "
                     "heading>}",
                fields={"case": "transfer_exit", "index": index}))
        elif ":" in port:
            problems.append(problem(
                "E_CONVEYOR_PARAM", f"{name}: exit {index} port {port!r} has a ':'",
                f"{at}/exits/{index}/port", block=name,
                hint="a routing rule reads \"name:target\" in an exit name; use another "
                     "character in the port",
                fields={"case": "transfer_port_colon", "index": index, "port": port}))
        elif port.strip() in seen:
            problems.append(problem(
                "E_CONVEYOR_PARAM", f"{name}: two exits share the port {port!r}",
                f"{at}/exits/{index}/port", block=name,
                hint="give each exit its own port name: links name their exit by it",
                fields={"case": "transfer_exit_twice", "port": port}))
        else:
            seen.add(port.strip())
    for field in _TRANSFER_AT_LEAST_0 + _TRANSFER_ABOVE_0:
        value = params.get(field)
        if value is None:
            continue
        hint = "times, lengths and speeds of the module are in the units next to them"
        if field in _TRANSFER_ABOVE_0:
            if not is_finite_number(value) or value <= 0:
                problems.append(problem(
                    "E_CONVEYOR_PARAM", f"{name}: {field} must be a number > 0",
                    f"{at}/{field}", block=name, hint=hint,
                    fields={"case": "number", "field": field}))
        elif not is_finite_number(value) or value < 0:
            problems.append(problem(
                "E_CONVEYOR_PARAM", f"{name}: {field} must be a number >= 0",
                f"{at}/{field}", block=name, hint=hint,
                fields={"case": "transfer_number", "field": field}))


def _check_belt_zones(problems: list, name: str, params: dict, at: str) -> None:
    """A CONVEYOR's `zones` (D1356): {"count": a whole number >= 1, "release_delay"?: a
    number >= 0, "time_unit"?}, on an accumulating belt with no stop or merge (R24: the
    cascade runs at the exit only); {} is none."""
    zones = params.get("zones")
    if zones in (None, {}):
        return
    count = zones.get("count") if isinstance(zones, dict) else None
    delay = zones.get("release_delay", 0) if isinstance(zones, dict) else None
    unit = zones.get("time_unit", "base") if isinstance(zones, dict) else None
    if not isinstance(zones, dict) or set(zones) - {"count", "release_delay", "time_unit"} \
            or not isinstance(count, int) or isinstance(count, bool) or count < 1 \
            or not isinstance(delay, (int, float)) or isinstance(delay, bool) or delay < 0 \
            or unit not in ("base", *TIME_UNITS):
        problems.append(problem(
            "E_CONVEYOR_PARAM", f"{name}: zones must be {{\"count\": <whole number >= 1>, "
            f"\"release_delay\"?: <number >= 0>, \"time_unit\"?}}", f"{at}/zones",
            block=name, hint="count splits the belt into equal zones, zone 1 at the exit",
            fields={"case": "zones"}))
    elif params.get("accumulating", True) is False:
        problems.append(problem(
            "E_CONVEYOR_PARAM", f"{name}: zones need an accumulating belt", f"{at}/zones",
            block=name, hint="set accumulating to true, or remove the zones",
            fields={"case": "zones_belt"}))
    elif params.get("stops") or params.get("merges"):
        problems.append(problem(
            "E_CONVEYOR_PARAM", f"{name}: zones on a belt with stops or merges are not "
            f"supported yet", f"{at}/zones", block=name,
            hint="split the belt at the stop or merge, or remove the zones",
            fields={"case": "zones_points"}))
    elif any(rule is not None and rule.can_hold() for rule in map(
            _group_rule, divert_groups(params.get("diverts") or []).values())):
        # R24 (A7, D1359): a held part would stand inside a zone's cascade
        problems.append(problem(
            "E_CONVEYOR_PARAM", f"{name}: zones on a belt with a routing rule that can hold a "
            f"part are not supported yet", f"{at}/zones", block=name,
            hint="give the rule no limit, or put the diverts on a belt without zones",
            fields={"case": "zones_hold"}))
    if params.get("diverts") and params.get("accumulating", True) is not False:
        # R40: a divert bounds a section (and its eyes stay points), so the cascade runs only
        # past the last divert or eye; allowed, but its zone times are not modelled
        problems.append(problem(
            "W_ROUTE_RULE", f"{name}: zones on a belt with diverts: zone timing is not "
            f"modelled behind the last divert or eye", f"{at}/diverts", block=name,
            hint="put the diverts on a belt without zones, before or after the zoned one",
            fields={"case": "zones_divert"}))


def _release_rule_ok(form, rule) -> bool:
    """One `release` form's settings (D1357): metering {gap} or {interval}, singulation
    {gap}, slug {count, timeout, time_unit?}; lengths and the timeout numbers >= 0."""
    def number(value):
        return is_finite_number(value) and value >= 0
    if not isinstance(rule, dict):
        return False
    if form == "metering":
        return len(rule) == 1 and set(rule) <= {"gap", "interval"} \
            and number(next(iter(rule.values())))
    if form == "singulation":
        return set(rule) == {"gap"} and number(rule["gap"])
    if form == "slug":
        count = rule.get("count")
        return {"count", "timeout"} <= set(rule) <= {"count", "timeout", "time_unit"} \
            and isinstance(count, int) and not isinstance(count, bool) and count >= 1 \
            and number(rule.get("timeout")) \
            and rule.get("time_unit", "base") in ("base", *TIME_UNITS)
    return False


def _check_belt_release(problems: list, name: str, params: dict, at: str) -> None:
    """A CONVEYOR's `release` (D1357): exactly one form with its settings, on an accumulating
    belt without zones; {} is none."""
    release = params.get("release")
    if release in (None, {}):
        return
    if not isinstance(release, dict) or len(release) != 1 \
            or not _release_rule_ok(*next(iter(release.items()))):
        problems.append(problem(
            "E_CONVEYOR_RELEASE", f"{name}: release must be one of {{\"metering\": {{\"gap\" or "
            f"\"interval\": <length>}}}}, {{\"singulation\": {{\"gap\": <length>}}}} or "
            f"{{\"slug\": {{\"count\": <whole number >= 1>, \"timeout\": <time>}}}}",
            f"{at}/release", block=name, hint="give one form; lengths and the timeout are >= 0",
            fields={"case": "shape"}))
    elif params.get("accumulating", True) is False:
        problems.append(problem(
            "E_CONVEYOR_RELEASE", f"{name}: a release rule needs an accumulating belt",
            f"{at}/release", block=name, hint="set accumulating to true, or remove the rule",
            fields={"case": "belt"}))
    elif params.get("zones"):
        problems.append(problem(
            "E_CONVEYOR_RELEASE", f"{name}: a release rule and zones on one belt are not "
            f"supported", f"{at}/release", block=name,
            hint="put the rule on its own belt after the zoned one, or remove the zones",
            fields={"case": "zones"}))


# D1368, R44: what a reversible belt may not have, (case, field, words)
_REVERSE_REFUSED = (("stops", "stops", "stops"), ("diverts", "diverts", "diverts"),
                    ("picks", "diverts", "robot picks"), ("merges", "merges", "merges"),
                    ("eyes", "eyes", "photo-eyes"), ("zones", "zones", "zones"),
                    ("release", "release", "a release rule"))


def _check_belt_reverse(problems: list, name: str, params: dict, at: str) -> None:
    """A reversible CONVEYOR (D1368) has no stops, diverts, robot picks, merges, photo-eyes,
    zones or release rule: their meaning in the other direction is not defined. Two-way lines
    are plain reversible pieces between mechanisms. Its exits are checked with the graph."""
    flag = params.get("reversible", False)
    if not isinstance(flag, bool):
        problems.append(problem(
            "E_CONVEYOR_REVERSE", f"{name}: reversible must be true or false, not {flag!r}",
            f"{at}/reversible", block=name, hint="write true or false, without quotes",
            fields={"case": "flag"}))
        return
    if not flag:
        return
    diverts = [d for d in params.get("diverts") or [] if isinstance(d, dict)] \
        if isinstance(params.get("diverts"), list) else []
    picks = any(d.get("intercept") is True for d in diverts)
    has = {"stops": params.get("stops"), "picks": picks,
           "diverts": params.get("diverts") and not picks, "merges": params.get("merges"),
           "eyes": params.get("eyes"), "zones": params.get("zones"),
           "release": params.get("release")}
    for case, field, words in _REVERSE_REFUSED:
        if has[case]:
            problems.append(problem(
                "E_CONVEYOR_REVERSE", f"{name}: a reversible belt cannot have {words}",
                f"{at}/{field}", block=name,
                hint=f"put the {words} on a belt of its own before or after this one, or set "
                     f"reversible to false",
                fields={"case": "mechanism", "what": words}))


def _check_belt_merges(problems: list, name: str, params: dict, at: str) -> None:
    """A CONVEYOR's `merges` (D854): each a point strictly on the belt, not on another
    point, naming its source block once, with a priority of "belt" or "merge", on an
    accumulating belt. That the source links to the belt is checked with the graph."""
    merges = params.get("merges") or []
    if not isinstance(merges, list):
        merges = [merges]
    if not merges:
        return
    if params.get("accumulating", True) is False:
        problems.append(problem(
            "E_CONVEYOR_MERGE", f"{name}: merges need an accumulating belt", f"{at}/merges",
            block=name, hint="set accumulating to true, or feed the belt at its entry",
            fields={"case": "a2_belt"}))
    taken = _belt_places(params, "stops", "diverts")
    sources = set()
    for index, merge in enumerate(merges):
        where = f"{at}/merges/{index}"
        if not isinstance(merge, dict) or set(merge) - {"at", "from", "priority"}:
            problems.append(problem(
                "E_CONVEYOR_MERGE", f"{name}: merge {index} must be {{\"at\", \"from\", "
                f"\"priority\"?}}", where, block=name,
                hint="at is a distance from the belt's entry; from the block whose parts join",
                fields={"case": "a2_shape", "index": index}))
            continue
        _check_belt_at(problems, name, params, "E_CONVEYOR_MERGE", "merge", index, merge,
                       where, taken,
                       "at is between 0 and the belt's length, both excluded: the entry is 0",
                       "move it, or the stop, divert or merge already there")
        source = merge.get("from")
        if not isinstance(source, str) or not source.strip() or source in sources:
            problems.append(problem(
                "E_CONVEYOR_MERGE", f"{name}: merge {index} needs its own `from` block",
                f"{where}/from", block=name,
                hint="the block linking to this belt whose parts join here, one merge each",
                fields={"case": "a2_from", "index": index}))
        else:
            sources.add(source)
        if merge.get("priority", "belt") not in ("belt", "merge"):
            problems.append(problem(
                "E_CONVEYOR_MERGE", f"{name}: merge {index} priority must be \"belt\" or "
                f"\"merge\"", f"{where}/priority", block=name,
                hint="belt: merging parts wait for a gap; merge: the belt makes room",
                fields={"case": "a2_priority", "index": index}))
