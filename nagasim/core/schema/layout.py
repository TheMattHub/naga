"""Layout-level structured validation (ROADMAP 3.1): `validate_layout_structured`
runs every section validator -- the owners' own (`validate_<section>_structured`
in their modules) and this package's -- then checks every block's params,
expressions, distributions and time units, and the links' endpoints and delays."""
from __future__ import annotations

import dataclasses
from importlib import import_module

from nagasim.core import agents, blocking, graphics, itemlogic, sd, submodels, units
from nagasim.core.arealink import is_area_link
from nagasim.core.utils import is_number
from nagasim.core.block_registry import BLOCK_REGISTRY, duration_types, validate_params
from nagasim.core.blocks.conveyor import exposed_variables
from nagasim.core.blocks import process
from nagasim.core.blocks.create import ARRIVAL_MODES, LANES_MODE, RELEASE_MODE
from nagasim.core.release import RELEASE_RULES, plan_faults
from nagasim.core.flowbelt import check_lanes
from nagasim.core.calendar import run_horizon, validate_calendar_structured
from nagasim.core.conversions import (validate_conversion_expressions,
                                      validate_conversions_structured)
from nagasim.core.distributions import DISTRIBUTION_REGISTRY
from nagasim.core.costs import validate_energy_price_structured, validate_fixed_costs_structured
from nagasim.core.expressions import (LOOKUP_SECTION, RESERVED_NAMES, ExpressionError, functions_with,
                                      is_variable_name, parse_target)
from nagasim.core.initial_state_validation import validate_initial_state_structured
from nagasim.core.levels import TRANSFER_MODES
from nagasim.core.blocks.charge import SHARING_RULES
from nagasim.core.levels_validation import validate_levels_structured
from nagasim.core.movers import (validate_fleets_structured, validate_vehicle_holds_structured,
                                  validate_workers_structured)
from nagasim.core.network import block_nodes, validate_network_structured
from nagasim.core.orders import validate_orders_structured
from nagasim.core.problems import Problem, problem
from nagasim.core.resource_manager import validate_resources_structured
from nagasim.core.schedules import validate_schedules_structured
from nagasim.core.loglevels import NAMES as LOG_LEVEL_NAMES
from nagasim.core.schema.common import (_check_deterministic_mean, _check_dist_param_keys, _check_expression, _dist_hint,
                                        _known_distributions, _link_pairs)
from nagasim.core.schema.sections_validation import (_validate_assertions, _validate_dashboard,
                                                     _validate_reality_checks,
                                                     _validate_scenarios, _validate_travel)
from nagasim.core.sections import SECTIONS
from nagasim.core.suggest import did_you_mean
from nagasim.core.seizing import ON_PREEMPT_MODES, QUEUEING_BLOCK_TYPES
from nagasim.core.sequences import validate_sequences_structured
from nagasim.core.stats import RECORD_KINDS
from nagasim.core.tables import validate_tables_structured
from nagasim.core.timeseries_inputs import validate_timeseries_inputs_structured
from nagasim.core.quantities import check_bounds, check_units
from nagasim.core.timeunits import LENGTH_UNITS, UNITS
from nagasim.settings import color_palette as palette


def _hint_sections(function: str) -> str:
    """The section names a lookup function reads, spelled for the unknown-name
    hint (inside the quotes the hint adds): `levels`, or `resources", "fleets" or "chargers`."""
    names = LOOKUP_SECTION[function]
    return '", "'.join(names[:-1]) + '" or "' + names[-1] if len(names) > 1 else names[0]


def _validate_variables(layout: dict, problems: list) -> set[str]:
    """Check the "variables" section and return the declared names."""
    declared: set[str] = set()
    for index, entry in enumerate(layout.get("variables", [])):
        at = f"/variables/{index}"
        name = entry.get("name", "")
        # A scoped `<instance>/name` is legal too: it is what flattening writes
        # for an asset's `$variable` (D72), and only an expression's VAR() or a
        # threshold can name it.
        if not isinstance(name, str) or not is_variable_name(name):
            problems.append(problem("E_VARIABLE_NAME", f"variable '{name}': not a valid identifier",
                                    f"{at}/name",
                                    hint="use a Python identifier: letters, digits and _, not "
                                         "starting with a digit",
                                    fields={"case": "name", "name": name}))
        elif name in RESERVED_NAMES:
            problems.append(problem("E_VARIABLE_RESERVED", f"variable '{name}': reserved name",
                                    f"{at}/name",
                                    hint=f"pick a name that is not one of: "
                                         f"{', '.join(sorted(RESERVED_NAMES))}",
                                    fields={"case": "reserved", "name": name}))
        elif name in declared:
            problems.append(problem("E_DUPLICATE_VARIABLE", f"duplicate variable name: {name}",
                                    f"{at}/name", hint="rename one of the two variables",
                                    fields={"case": "twice", "name": name}))
        else:
            declared.add(name)
        if not isinstance(entry.get("initial", 0), (int, float, str, bool)):
            problems.append(problem(
                "E_VARIABLE_INITIAL",
                f"variable '{name}': initial value must be a number, string or boolean",
                f"{at}/initial", hint="give the variable a scalar initial value, e.g. 0",
                fields={"case": "initial", "name": name}))
    return declared


_ANNOTATION_KINDS = graphics.GRAPHIC_KINDS      # a tuple: the message lists them (#263)


def _validate_annotations(layout: dict, problems: list) -> None:
    """Shape only (ROADMAP 2.3 part A #4): the engine never reads this
    section, so there is nothing to cross-check against blocks/links -- just
    that each entry has a unique id, a known kind, and that a text note or a
    frame has its geometry (or a 3D place). Everything else a graphic holds is
    editor-only: what `graphics.check_graphic` finds is one W_GRAPHIC warning
    per item, and the drawers leave the bad part out."""
    seen: set[str] = set()
    over = graphics.over_budget(layout.get("annotations", []))
    for index, entry in enumerate(layout.get("annotations", [])):
        at = f"/annotations/{index}"
        ann_id = entry.get("id", "")
        if not ann_id:
            problems.append(problem("E_ANNOTATION_ID", "annotation: id must not be empty",
                                    f"{at}/id", hint="give every annotation a unique id",
                                    fields={"case": "empty"}))
        elif ann_id in seen:
            problems.append(problem("E_DUPLICATE_ANNOTATION", f"duplicate annotation id: {ann_id}",
                                    f"{at}/id", hint="rename one of the two annotations",
                                    fields={"case": "twice", "id": ann_id}))
        seen.add(ann_id)
        kind = entry.get("kind")
        if kind not in _ANNOTATION_KINDS:
            problems.append(problem(
                "E_ANNOTATION_KIND",
                f"annotation '{ann_id}': unknown kind '{kind}' "
                f"(expected one of {', '.join(_ANNOTATION_KINDS)})",
                f"{at}/kind", hint=f"use one of: {', '.join(_ANNOTATION_KINDS)}",
                fields={"case": "kind", "id": ann_id}))
            continue
        placed_3d = "place_3d" in entry
        if kind == "text" and not placed_3d:
            pos = entry.get("position")
            if not (isinstance(pos, (list, tuple)) and len(pos) == 2):
                problems.append(problem(
                    "E_ANNOTATION_SHAPE", f"annotation '{ann_id}': text needs a 2-element position",
                    f"{at}/position", hint="set \"position\": [x, y]",
                    fields={"case": "text", "id": ann_id}))
                continue
        elif kind == "frame" and not placed_3d:
            rect = entry.get("rect")
            if not (isinstance(rect, (list, tuple)) and len(rect) == 4):
                problems.append(problem(
                    "E_ANNOTATION_SHAPE",
                    f"annotation '{ann_id}': frame needs a 4-element rect [x, y, w, h]",
                    f"{at}/rect", hint="set \"rect\": [x, y, width, height]",
                    fields={"case": "frame", "id": ann_id}))
                continue
        reasons = graphics.check_graphic(entry)
        if index in over:
            reasons.append(f"the model's images pass {graphics.IMAGES_MAX_CHARS:,} characters or "
                           f"{graphics.IMAGES_MAX_PIXELS:,} pixels in all, so it is drawn "
                           "without its picture")
        if reasons:
            problems.append(problem(
                "W_GRAPHIC", f"graphic '{ann_id}': {'; '.join(reasons)}; the view leaves that "
                "part out"[:300], at, hint="fix it in Properties, or remove the item",
                fields={"case": "item", "id": ann_id, "reason": reasons[0]}))


def _validate_background(layout: dict, problems: list) -> None:
    """Shape only (P2.3a item 1): an optional top-level "background" key, no
    version bump (absent/None == "no background", exactly today's behaviour).
    The engine never reads this key; existence of the image file is a
    Problems-dock WARNING raised by ModelDocument.problems(), not here (this
    function has no filesystem access, by design -- core/schema/ works on
    plain dicts)."""
    bg = layout.get("background")
    if bg is None:
        return
    if not isinstance(bg, dict):
        problems.append(problem("E_BACKGROUND", "background: must be an object", "/background",
                                hint="use null for no background, or an object with a \"path\"",
                                fields={"case": "object"}))
        return
    if not bg.get("path"):
        problems.append(problem("E_BACKGROUND", "background: path must not be empty",
                                "/background/path", hint="point \"path\" at the floor-plan image",
                                fields={"case": "path"}))
    position = bg.get("position", [0, 0])
    if not (isinstance(position, (list, tuple)) and len(position) == 2):
        problems.append(problem("E_BACKGROUND", "background: position must be a 2-element [x, y]",
                                "/background/position", hint="set \"position\": [x, y]",
                                fields={"case": "position"}))
    scale = bg.get("scale", 1.0)
    if not isinstance(scale, (int, float)) or isinstance(scale, bool) or scale <= 0:
        problems.append(problem("E_BACKGROUND", "background: scale must be a number > 0",
                                "/background/scale", hint="use 1.0 for the image's natural size",
                                fields={"case": "scale"}))
    opacity = bg.get("opacity", 1.0)
    if not isinstance(opacity, (int, float)) or isinstance(opacity, bool) or not (0 <= opacity <= 1):
        problems.append(problem("E_BACKGROUND", "background: opacity must be a number in [0, 1]",
                                "/background/opacity", hint="0 is invisible, 1 fully opaque",
                                fields={"case": "opacity"}))
    if "locked" in bg and not isinstance(bg["locked"], bool):
        problems.append(problem("E_BACKGROUND", "background: locked must be a boolean",
                                "/background/locked", hint="use true or false",
                                fields={"case": "locked"}))
    units_per_metre = bg.get("units_per_metre")
    if units_per_metre is not None and (
            not isinstance(units_per_metre, (int, float)) or isinstance(units_per_metre, bool)
            or units_per_metre <= 0):
        problems.append(problem("E_BACKGROUND",
                                "background: units_per_metre must be a number > 0 or null",
                                "/background/units_per_metre",
                                hint="scene units per real-world metre, or null for no scale",
                                fields={"case": "units"}))


def _validate_initial_state(layout: dict, problems: list) -> None:
    problems.extend(validate_initial_state_structured(layout))


def _validate_simulation(layout: dict, problems: list) -> None:
    # The model's own units (D160) name a real unit, never "base" (#306).
    sim = layout.get("simulation", {})
    for key, table, code in (("time_unit", UNITS, "E_TIME_UNIT"),
                             ("length_unit", LENGTH_UNITS, "E_UNIT")):
        unit = sim.get(key)
        if unit is not None and unit not in table:
            problems.append(problem(code, f"simulation: unknown {key} '{unit}'",
                                    f"/simulation/{key}", hint=f"one of: {', '.join(table)}",
                                    fields={"case": "model", "unit": unit}))
    # D1395: a run log level is one of the levels or profiles.
    level = sim.get("log_level")
    if level is not None and level not in LOG_LEVEL_NAMES:
        problems.append(problem("E_LOG_LEVEL", f"simulation: log_level must be one of "
                                f"{', '.join(LOG_LEVEL_NAMES)}; got {level!r}", "/simulation/log_level",
                                hint=f"one of: {', '.join(LOG_LEVEL_NAMES)}",
                                fields={"case": "unknown", "level": level}))
    # #1720: a warm-up that reaches the run's end leaves only zeros to report.
    limit, warmup = sim.get("time_limit"), sim.get("warmup")
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (limit, warmup)) \
            and 0 < limit <= warmup:
        problems.append(problem("E_WARMUP_PAST_END", f"simulation: the warm-up {warmup:g} reaches "
                                f"the run length {limit:g}, so nothing would be observed",
                                "/simulation/warmup", hint="shorten the warm-up or lengthen the run",
                                fields={"case": "past", "warmup": warmup, "limit": limit}))
    # The blocks whose departures are sampled (PHASE7 7.14, D290): names of blocks there
    # are. An authored model with submodels is judged again flattened, and its counted
    # names are the flattened ones: here they are only judged as a list.
    counted = sim.get("timeseries_counts")
    if counted is not None:
        names = {b.get("name") for b in layout.get("blocks", [])}
        nested = any(str(b.get("type", "")).upper() == "SUBMODEL" for b in layout.get("blocks", []))
        if not isinstance(counted, list) or len(counted) > 1000 or len(set(map(str, counted))) \
                != len(counted) or not all(isinstance(name, str) and name for name in counted):
            problems.append(problem(
                "E_TIMESERIES_COUNTS", "simulation: timeseries_counts must be a list of at most "
                "1000 different block names", "/simulation/timeseries_counts",
                hint="for example [\"Drill\", \"Pack\"]: the series block/<name>/out",
                fields={"case": "list"}))
        elif not nested:
            for name in counted:
                if name not in names:
                    problems.append(problem(
                        "E_TIMESERIES_COUNTS", f"simulation: timeseries_counts names '{name[:80]}'"
                        f", which is no block of the model", "/simulation/timeseries_counts",
                        hint=f"its blocks: {', '.join(sorted(map(str, names))[:20]) or '(none)'}",
                        fields={"case": "unknown", "name": name}))
    _validate_log_resources(layout, sim.get("log_resources"), problems)
    # Every other field's unit, from the metadata (units spec): blocks, links,
    # failures and each section's own unit keys, once per layout.
    check_units(layout, problems)


# The stores a block owns, by type: what `GraphModel.attach_stores` registers.
_STORE_SUFFIX = {"HOLD": "_hold", "BATCH": "_batch"}


def _validate_log_resources(layout: dict, kept, problems: list) -> None:
    """#2105, D1626: `simulation.log_resources` names what keeps a snapshot log: a resource
    (declared, a fleet's, or one a block names undeclared), a resource set, a store or the
    HOLD/BATCH/MATCH block that owns it. Like timeseries_counts, a model with submodels is
    judged by name only once flattened."""
    if kept is None:
        return
    if (not isinstance(kept, list) or not kept or len(set(map(str, kept))) != len(kept)
            or not all(isinstance(name, str) and name for name in kept)):
        problems.append(problem(
            "E_LOG_RESOURCES", "simulation: log_resources must be a list of different resource, "
            "resource set or store names; name at least one", "/simulation/log_resources",
            hint="for example [\"Machine\"]; null keeps every log; use simulation.log_level or "
                 "record_logs to log nothing", fields={"case": "list"}))
        return
    blocks = [b for b in layout.get("blocks", []) if isinstance(b, dict)]
    if any(str(b.get("type", "")).upper() == "SUBMODEL" for b in blocks):
        return
    names = {str(entry.get("name")) for key in ("resources", "resource_sets", "fleets")
             for entry in layout.get(key) or [] if isinstance(entry, dict)}
    names |= {str(name) for b in blocks if (name := (b.get("params") or {}).get("resource_name"))}
    for b in blocks:
        kind, name = str(b.get("type", "")).upper(), str(b.get("name"))
        if kind in _STORE_SUFFIX:
            names |= {name, name + _STORE_SUFFIX[kind]}
        elif kind == "MATCH":
            count = (b.get("params") or {}).get("number_to_match", 2)
            count = count if isinstance(count, int) and not isinstance(count, bool) else 2
            names |= {name, *(f"{name}_match_store_{i}" for i in range(min(count, 1000)))}
    for name in kept:
        if name not in names:
            problems.append(problem(
                "E_LOG_RESOURCES", f"simulation: log_resources names '{name[:80]}', which is no "
                f"resource, resource set or store of the model", "/simulation/log_resources",
                hint=f"its resources: {', '.join(sorted(names)[:20]) or '(none)'}",
                fields={"case": "unknown", "name": name}))


def _validate_link_delays(layout: dict, problems: list) -> None:
    """A link's optional transfer delay (ROADMAP 1.5): a known distribution
    and a known time_unit, same shape as any other duration spec."""
    deterministic = bool(layout.get("simulation", {}).get("deterministic"))
    for index, link in enumerate(layout.get("links", [])):
        if not isinstance(link, dict):
            continue
        delay = link.get("delay")
        label = f"link {link.get('source', '?')}->{link.get('target', '?')}"
        capacity = link.get("capacity", 0)
        if is_number(capacity) and capacity > 0 and not delay:
            # R52: a capacity is read only on a link with a delay
            problems.append(problem(
                "W_UNKNOWN_KEY", f"{label}: capacity is read only with a delay, so this link "
                f"passes parts at once", f"/links/{index}/capacity",
                hint="give the link a delay, or drop the capacity",
                fields={"case": "unread", "key": "capacity", "where": label.removeprefix("link ")}))
        if "transfer_time" in link:
            # D1391: the migration moves an old transfer_time into the delay; one left over
            # sits beside a delay (or is no number), and the run would read neither as written
            problems.append(problem(
                "E_LINK_AREA", f"{label}: has a transfer_time, an old field the migration to "
                f"schema 32 could not move into the delay", f"/links/{index}/transfer_time",
                hint="keep one time: put it in the delay and drop transfer_time",
                fields={"case": "migrate", "where": label.removeprefix("link ")}))
        if not delay:
            continue
        at = f"/links/{index}/delay"
        dist = delay.get("distribution")
        if dist is None:
            problems.append(problem("E_DISTRIBUTION_MISSING", f"{label}: delay has no distribution",
                                    f"{at}/distribution",
                                    hint="drop the delay, or name a distribution: " + _dist_hint(),
                                    fields={"case": "link", "where": label}))
        elif dist not in _known_distributions():
            problems.append(problem("E_UNKNOWN_DISTRIBUTION",
                                    f"{label}: unknown delay distribution '{dist}'",
                                    f"{at}/distribution", hint=_dist_hint(),
                                    fields={"name": dist, "where": label}))
        _check_deterministic_mean(problems, deterministic, dist, delay.get("dist_params", {}),
                                  label, f"{at}/dist_params")
        _check_dist_param_keys(problems, dist, delay.get("dist_params"), label, f"{at}/dist_params")


def _validate_failures(layout: dict, problems: list) -> None:
    """Failures (ROADMAP 1.4): named resources must exist, both uptime and
    downtime must name a known distribution (and a known time_unit, ROADMAP 1.5)."""
    deterministic = bool(layout.get("simulation", {}).get("deterministic"))
    # A mover fleet IS a resource under its own name (PHASE4 E1), so a failure
    # may break down a forklift pool exactly as it breaks down a machine.
    resources = {r.get("name") for r in layout.get("resources", [])}
    resources |= {f.get("name") for f in layout.get("fleets", []) or [] if isinstance(f, dict)}
    seen: set[str] = set()
    for index, entry in enumerate(layout.get("failures", [])):
        at = f"/failures/{index}"
        name = entry.get("name", "")
        if not name:
            problems.append(problem("E_FAILURE_NAME", "failure: name must not be empty",
                                    f"{at}/name", hint="give every failure a unique name",
                                    fields={"case": "empty"}))
            continue
        if name in seen:
            problems.append(problem("E_DUPLICATE_FAILURE", f"duplicate failure name: {name}",
                                    f"{at}/name", hint="rename one of the two failures",
                                    fields={"case": "twice", "name": name}))
        seen.add(name)
        if not entry.get("resources"):
            problems.append(problem("E_FAILURE_RESOURCES", f"failure '{name}': no resources",
                                    f"{at}/resources",
                                    hint="list the resources this failure takes down",
                                    fields={"case": "none", "name": name}))
        for resource in entry.get("resources", []):
            if resource not in resources:
                problems.append(problem(
                    "E_FAILURE_RESOURCE_UNKNOWN", f"failure '{name}': unknown resource '{resource}'",
                    f"{at}/resources",
                    hint=f"declare the resource first; declared: "
                         f"{', '.join(sorted(str(r) for r in resources)) or '(none)'}",
                    fields={"case": "unknown", "name": name, "resource": resource}))
        for key in ("uptime", "downtime"):
            dist = entry.get(key, {}).get("distribution")
            if dist is None:
                problems.append(problem("E_DISTRIBUTION_MISSING",
                                        f"failure '{name}': {key} has no distribution",
                                        f"{at}/{key}/distribution",
                                        hint="uptime and downtime are both duration specs: "
                                             + _dist_hint(),
                                        fields={"case": "failure", "name": name, "key": key}))
            elif dist not in _known_distributions():
                problems.append(problem("E_UNKNOWN_DISTRIBUTION",
                                        f"failure '{name}': unknown {key} distribution '{dist}'",
                                        f"{at}/{key}/distribution", hint=_dist_hint(),
                                        fields={"name": dist, "where": f"failure {name}"}))
            _check_deterministic_mean(problems, deterministic, dist, entry.get(key, {}).get("dist_params", {}),
                                      f"failure '{name}': {key}", f"{at}/{key}/dist_params")
            _check_dist_param_keys(problems, dist, entry.get(key, {}).get("dist_params"),
                                   f"failure '{name}': {key}", f"{at}/{key}/dist_params")
        _check_failure_options(layout, entry, name, at, problems)


def _check_failure_options(layout: dict, entry: dict, name: str, at: str, problems: list) -> None:
    """The options of D1978-D1980: known values; a repair by one declared resource; busy time
    per unit (capacity 1, no fleet); no warm start of a busy-time clock, whose `next` is a clock
    time."""
    from nagasim.core.resource_manager import FAILURE_ACCRUE, FAILURE_INTERRUPT

    def bad(text, key):
        problems.append(problem("E_FAILURE_OPTION", f"failure '{name}': {text}", f"{at}/{key}",
                                hint="see the failures section: accrue, interrupt, repair_by, "
                                     "repair_fixed, repair_priority",
                                fields={"case": "option", "name": name, "why": text}))
    accrue = entry.get("accrue", "clock")
    if accrue not in FAILURE_ACCRUE:
        bad(f"accrue must be one of {', '.join(FAILURE_ACCRUE)}", "accrue")
    if entry.get("interrupt", "none") not in FAILURE_INTERRUPT:
        bad(f"interrupt must be one of {', '.join(FAILURE_INTERRUPT)}", "interrupt")
    records = {r.get("name"): r for r in layout.get("resources", []) or [] if isinstance(r, dict)}
    fleets = {f.get("name") for f in layout.get("fleets", []) or [] if isinstance(f, dict)}
    repairer = entry.get("repair_by")
    if repairer not in (None, "") and repairer not in records:
        bad(f"repair_by '{repairer}' is not a declared resource (one resource, not a set or "
            f"a fleet)", "repair_by")
    elif repairer and repairer in (entry.get("resources") or []):
        bad(f"repair_by '{repairer}' is a resource this failure takes down: its repair would "
            f"wait for itself", "repair_by")
    fixed = entry.get("repair_fixed", 0.0)
    if not isinstance(fixed, (int, float)) or isinstance(fixed, bool) \
            or not 0 <= fixed < float("inf"):
        bad("repair_fixed must be a finite number, 0 or more", "repair_fixed")
    rank = entry.get("repair_priority", -1)
    if not isinstance(rank, int) or isinstance(rank, bool):
        bad("repair_priority must be a whole number (lower goes first)", "repair_priority")
    options = ("accrue", "interrupt", "repair_by", "repair_fixed", "repair_priority")
    for resource in entry.get("resources", []) or []:
        if resource in fleets and any(k in entry for k in options):
            bad(f"'{resource}' is a fleet: the failure options are for resources", "resources")
        elif accrue == "busy" and _units(layout, records.get(resource) or {}) not in (None, 1):
            bad(f"accrue \"busy\" counts the busy time of one unit: '{resource}' has more",
                "accrue")
    if entry.get("interrupt", "none") in ("leave", "hold"):
        _warn_seized_outside_service(layout, entry, name, at, problems)
    state = layout.get("initial_state")
    if accrue == "busy" and isinstance(state, dict):
        for resource in entry.get("resources", []) or []:
            held = (((state.get("resources") or {}).get(resource) or {}).get("failures") or {})
            if isinstance(held, dict) and name in held:
                bad(f"a warm start of '{resource}' cannot set a busy-time clock", "accrue")


def _units(layout: dict, record: dict):
    """A resource's units as the run builds them: its `capacity`, else its schedule's highest
    value, else 1 (`ResourceManager`); None when it is no number, which E_FIELD_TYPE reports."""
    if "capacity" in record:
        value = record["capacity"]
        return value if is_number(value) else None
    schedule = next((s for s in layout.get("schedules") or [] if isinstance(s, dict)
                     and s.get("name") == record.get("capacity_schedule")), None)
    if schedule is None:
        return 1
    values = [p[1] for p in schedule.get("points") or []
              if isinstance(p, (list, tuple)) and len(p) == 2 and is_number(p[1])]
    return max(values, default=1)


def _warn_seized_outside_service(layout: dict, entry: dict, name: str, at: str,
                                 problems: list) -> None:
    """Review m3: interrupt reaches a job only in a PROCESS service; a SEIZE that takes a unit
    of the failure (itself, or through a set) leaves its holder running through the failure."""
    sets = {s.get("name"): set(s.get("members") or []) for s in layout.get("resource_sets") or []
            if isinstance(s, dict)}
    failing = set(entry.get("resources") or [])
    for blk in layout.get("blocks") or []:
        if not isinstance(blk, dict) or str(blk.get("type", "")).upper() != "SEIZE":
            continue
        params = blk.get("params") or {}
        names = [params.get("resource_name"), *(params.get("with_resources") or [])]
        taken = {n for n in names if isinstance(n, str)}
        taken |= {m for n in taken for m in sets.get(n, ())}
        for resource in sorted(taken & failing):
            problems.append(problem(
                "W_FAILURE_INTERRUPT",
                f"failure '{name}': SEIZE block '{blk.get('name')}' takes '{resource}': a job "
                f"holding it outside a PROCESS service is not interrupted",
                f"{at}/interrupt", block=blk.get("name"),
                hint="seize it in a PROCESS (with_resources), or set interrupt to none",
                fields={"case": "seize", "name": name, "block": blk.get("name"),
                        "resource": resource}))


def _validate_entities(layout: dict, problems: list) -> None:
    """Entity types (ROADMAP 2.2): `holding_cost` (WIP cost per model base time
    unit) must be a non-negative number when declared."""
    for index, entry in enumerate(layout.get("entities", [])):
        name = entry.get("name", "")
        cost = entry.get("holding_cost", 0.0)
        if not isinstance(cost, (int, float)) or isinstance(cost, bool) or cost < 0:
            problems.append(problem("E_ENTITY_COST",
                                    f"entity '{name}': holding_cost must be a number >= 0",
                                    f"/entities/{index}/holding_cost",
                                    hint="use 0 when WIP costs nothing to hold",
                                    fields={"case": "cost", "name": name}))
        color = entry.get("color")
        # An unknown name drew black in 3D (#2107); a warning, so a model that has one still loads.
        if isinstance(color, str) and color.strip() and not palette.is_colour(color):
            problems.append(problem(
                "W_ENTITY_COLOR",
                f"entity '{name}': colour '{color}' is no palette name (use one of "
                f"{', '.join(sorted(palette.COLORS))}, or #rrggbb); it draws grey",
                f"/entities/{index}/color",
                hint="pick a name from the Colour list or write #rrggbb",
                fields={"case": "unknown", "name": name, "color": color}))


def _validate_record_stats(layout: dict, problems: list) -> None:
    """RECORD blocks (ROADMAP 1.3): `stat_name` non-empty, `kind` known, and
    every RECORD sharing a `stat_name` agrees on `kind` (they share one
    collector at run time, `stats.UserStat`)."""
    kinds: dict[str, str] = {}
    for index, block in enumerate(layout.get("blocks", [])):
        if block.get("type", "").upper() != "RECORD":
            continue
        at = f"/blocks/{index}/params"
        name = block.get("name", "<unnamed>")
        params = block.get("params", {})
        stat_name = params.get("stat_name", "")
        kind = params.get("kind", "count")
        if not stat_name:
            problems.append(problem("E_RECORD_STAT_NAME", f"{name}: stat_name must not be empty",
                                    f"{at}/stat_name", block=name,
                                    hint="name the statistic this RECORD collects",
                                    fields={"case": "empty"}))
            continue
        if kind not in RECORD_KINDS:
            problems.append(problem(
                "E_RECORD_KIND",
                f"{name}: unknown kind '{kind}' (expected one of {', '.join(RECORD_KINDS)})",
                f"{at}/kind", block=name, hint=f"use one of: {', '.join(RECORD_KINDS)}",
                fields={"case": "kind", "kind": kind}))
            continue
        prior = kinds.get(stat_name)
        if prior is not None and prior != kind:
            problems.append(problem(
                "E_RECORD_KIND_CONFLICT",
                f"{name}: statistic '{stat_name}' is already kind '{prior}', "
                f"cannot also be '{kind}'",
                f"{at}/kind", block=name,
                hint=f"use kind '{prior}' here, or record into a different stat_name",
                fields={"case": "conflict", "stat": stat_name, "prior": prior}))
        else:
            kinds[stat_name] = kind


def _check_arrival_mode(problems: list, name: str, params: dict,
                        schedule_kinds: dict, at: str) -> None:
    """CREATE's `arrival_mode` (ROADMAP 1.4): "Schedule" needs a declared
    arrival schedule; "Interarrival" keeps using `distribution`."""
    mode = params.get("arrival_mode", "Interarrival")
    if mode not in ARRIVAL_MODES:
        problems.append(problem(
            "E_ARRIVAL_MODE",
            f"{name}: unknown arrival_mode '{mode}' (expected one of {', '.join(ARRIVAL_MODES)})",
            f"{at}/arrival_mode", block=name, hint=f"use one of: {', '.join(ARRIVAL_MODES)}",
            fields={"case": "mode", "mode": mode}))
        return
    if mode == RELEASE_MODE:
        rule = params.get("release_rule", RELEASE_RULES[0])
        where = "release_rule" if rule not in RELEASE_RULES else "release_plan"
        for fault in plan_faults(rule, params.get("release_plan")):
            problems.append(problem(
                "E_RELEASE_PLAN", f"{name}: {fault}", f"{at}/{where}", block=name,
                hint="one row per type: e_type and target, per_day for Levelled, wip_cap for "
                     "CONWIP; release_rule Levelled or CONWIP",
                fields={"case": "fault", "fault": fault}))
        return
    if mode == LANES_MODE:
        for fault in check_lanes(params.get("lanes")):
            problems.append(problem(
                "E_ARRIVAL_LANES", f"{name}: {fault}", f"{at}/lanes", block=name,
                hint="each lane needs \"intervals\", a list of times not all 0; see the "
                     "CREATE reference for the other keys",
                fields={"case": "lane", "fault": fault}))
        return
    if mode != "Schedule":
        return
    arrivals = [n for n, k in schedule_kinds.items() if k == "arrival"]
    schedule_name = params.get("schedule_name", "")
    if not schedule_name:
        problems.append(problem(
            "E_ARRIVAL_SCHEDULE", f"{name}: arrival_mode 'Schedule' needs a schedule_name",
            f"{at}/schedule_name", block=name,
            hint=f"name a declared arrival schedule: {', '.join(arrivals) or '(none declared)'}",
            fields={"case": "missing"}))
    elif schedule_kinds.get(schedule_name) != "arrival":
        problems.append(problem(
            "E_ARRIVAL_SCHEDULE",
            f"{name}: schedule_name '{schedule_name}' is not a declared "
            f"schedule of kind 'arrival'",
            f"{at}/schedule_name", block=name,
            hint=f"declare it under \"schedules\" with \"kind\": \"arrival\"; declared: "
                 f"{', '.join(arrivals) or '(none)'}",
            fields={"case": "undeclared", "schedule": schedule_name}))


def _check_sequence_names(problems: list, name: str, btype: str, params: dict,
                          sequences: dict, at: str) -> None:
    """A LITERAL sequence name must be one the model declares (PHASE4 A2).

    CREATE's `sequence` is always a literal. An ASSIGN to `entity.sequence` is a
    full expression, so only a plain string constant can be checked here -- a
    computed one (`"Widget" if ... else "Gadget"`) fails at run time instead,
    the same rule literal TABLE() names follow.
    """
    known = ", ".join(sorted(sequences)) or "(none)"

    def check(value, path):
        if value and value not in sequences:
            problems.append(problem(
                "E_SEQUENCE_UNKNOWN", f"{name}: unknown sequence '{value}'", path, block=name,
                hint=f"declare it under \"sequences\"; declared: {known}",
                fields={"case": "a3_unknown", "sequence": value}))

    if btype == "CREATE":
        check(params.get("sequence", ""), f"{at}/sequence")
    elif btype == "ASSIGN":
        for index, assignment in enumerate(params.get("assignments", [])):
            if str(assignment.get("target", "")).strip() != "entity.sequence":
                continue
            text = str(assignment.get("expr", "")).strip()
            if len(text) > 1 and text[0] == text[-1] and text[0] in "'\"" and text[0] not in text[1:-1]:
                check(text[1:-1], f"{at}/assignments/{index}/expr")


# The keys of an ASSIGN entry: exactly what `Assign._rows` (core/blocks/assign.py)
# reads. Any other key would be dropped silently, so validation names it (D911).
ASSIGN_ENTRY_KEYS = ("target", "expr")

# Names a block makes visible to ONE of its own expressions and nothing else
# (PHASE4 A2): ROUTE's transfer time sees where the entity is coming from and
# going to, a PROCESS setup sees the two keys it is changing over between.
# Mirrors what `BaseProcess.expression_scope(extra=...)` supplies at run time.
_EXTRA_SCOPE = {"ROUTE": frozenset({"from_station", "to_station"})}
_SETUP_SCOPE = frozenset({"previous_key", "key"})
# `balk_if` sees the queue the entity would join (PHASE4 A4).
_BALK_SCOPE = frozenset({"queue_length"})


def _check_block_expressions(problems: list, name: str, btype: str, params: dict,
                             variables: set[str], at: str, tables: dict | None = None,
                             refs: dict | None = None, constants: dict | None = None) -> None:
    """Compile every expression a block carries, so a typo is a load-time
    problem in the Problems dock, never a crash mid-run. *tables* is
    {name: dimensions}, checked against every literal TABLE() call. *constants*
    is the block's `locals` (#692): a bare-name argument bound there is checked."""
    def check(*args, **kwargs):
        _check_expression(*args, constants=constants, **kwargs)

    def rule_conditions(rule, path):
        """A routing rule's conditions (A7, D1359), read per part like a DECIDE's."""
        conditions = rule.get("conditions") if isinstance(rule, dict) else None
        for index, text in enumerate(conditions if isinstance(conditions, list) else []):
            if isinstance(text, str) and text.strip():
                check(problems, name, text, variables, f"{path}/conditions/{index}",
                      tables=tables, refs=refs)

    if btype == "CREATE" and params.get("release_when"):     # a pull, read with no entity (D1969)
        check(problems, name, params["release_when"], variables, f"{at}/release_when",
              tables=tables, refs=refs)
    if btype in blocking.PROCESS_TYPES:
        # The setup expression (PHASE4 A2) is the one place `previous_key` and
        # `key` are legal names; `setup_key` is an ordinary expression.
        if params.get("setup"):
            check(problems, name, params["setup"], variables | _SETUP_SCOPE,
                              f"{at}/setup", tables=tables, refs=refs)
        # PHASE4 T3: the changeover COST sees the same two keys as the duration.
        if params.get("setup_cost"):
            check(problems, name, params["setup_cost"], variables | _SETUP_SCOPE,
                              f"{at}/setup_cost", tables=tables, refs=refs)
        if params.get("setup_key"):
            check(problems, name, params["setup_key"], variables,
                              f"{at}/setup_key", tables=tables, refs=refs)
    # D156: a segment's `time` is an ordinary expression (TRIA(...), a submodel
    # parameter); a move has none. A STATION's tending cycles (D169) are MOTION
    # segments too.
    cycles = ({"segments": params.get("segments")} if btype == "MOTION"
              else {f"tending/{w}": (params.get("tending") or {}).get(w) for w in ("place", "pick")}
              if btype == "STATION" and isinstance(params.get("tending"), dict) else {})
    for key, segments in cycles.items():
        for index, segment in enumerate(segments or []):
            text = segment.get("time") if isinstance(segment, dict) else None
            # ptp/lin take a number only (validate_segment says so, D1343)
            if isinstance(text, str) and text.strip() and segment.get("kind") not in (
                    "move", "ptp", "lin"):
                check(problems, name, text, variables,
                                  f"{at}/{key}/{index}/time", tables=tables, refs=refs)
    if btype == "CONVEYOR":         # D732: a stop's time, per part
        for index, stop in enumerate(params.get("stops") or [] if isinstance(
                params.get("stops"), list) else []):
            text = stop.get("time") if isinstance(stop, dict) else None
            if isinstance(text, str) and text.strip():
                check(problems, name, text, variables, f"{at}/stops/{index}/time",
                      tables=tables, refs=refs)
        # D851: a divert's condition and push time, per part
        diverts = params.get("diverts")
        for index, divert in enumerate(diverts if isinstance(diverts, list) else []):
            for field in ("condition", "time", "on_late"):
                text = divert.get(field) if isinstance(divert, dict) else None
                if field == "on_late" and text in ("wait", "pass"):
                    continue        # D1343: the two words are not expressions
                if isinstance(text, str) and text.strip():
                    check(problems, name, text, variables, f"{at}/diverts/{index}/{field}",
                          tables=tables, refs=refs)
            rule = divert.get("rule") if isinstance(divert, dict) else None
            rule_conditions(rule, f"{at}/diverts/{index}/rule")
        # D1347: an eye's assign rows, as ASSIGN reads them
        eyes = params.get("eyes")
        for index, eye in enumerate(eyes if isinstance(eyes, list) else []):
            rows = eye.get("assign") if isinstance(eye, dict) else None
            for row, entry in enumerate(rows if isinstance(rows, list) else []):
                where = f"{at}/eyes/{index}/assign/{row}"
                expr = entry.get("expr") if isinstance(entry, dict) else None
                if isinstance(expr, str) and expr.strip():
                    check(problems, name, expr, variables, f"{where}/expr",
                          tables=tables, refs=refs)
                target = entry.get("target") if isinstance(entry, dict) else None
                if not (isinstance(target, str) and target.strip()):
                    continue        # a2_assign says so
                try:
                    kind, target_name = parse_target(target)
                    if kind == "self":
                        raise ExpressionError("self.<attribute> is only valid in an agent action")
                    if kind == "variable" and target_name not in variables:
                        problems.append(problem(
                            "E_UNDECLARED_VARIABLE", f"{name}: {target}: undeclared variable",
                            f"{where}/target", block=name,
                            hint=f"add '{target_name}' to the model's \"variables\", or assign "
                                 f"to entity.{target_name} instead",
                            fields={"case": "assign", "variable": target_name}))
                except ExpressionError as exc:
                    problems.append(problem(
                        "E_ASSIGN_TARGET", f"{name}: {target}: {exc}", f"{where}/target",
                        block=name, hint="a target is `entity.<attr>` or a declared variable name",
                        fields={"case": "target", "target": target}))
    if btype in QUEUEING_BLOCK_TYPES:
        # PHASE4 A4: balk_if is the one place `queue_length` is a legal name.
        if params.get("balk_if"):
            check(problems, name, params["balk_if"], variables | _BALK_SCOPE,
                              f"{at}/balk_if", tables=tables, refs=refs)
        if params.get("renege_after"):
            check(problems, name, params["renege_after"], variables,
                              f"{at}/renege_after", tables=tables, refs=refs)
    if btype == "BATCH" and params.get("max_wait"):     # PHASE4 B6
        check(problems, name, params["max_wait"], variables, f"{at}/max_wait",
                          tables=tables, refs=refs)
    # Phase 15 M2 (D819): a carrier's per-member time and a carrier's own capacity.
    for key in ("member_time", "carrier_capacity"):
        text = params.get(key) if btype in ("BATCH", "SEPARATE") else None
        if isinstance(text, str) and text.strip():
            check(problems, name, text, variables, f"{at}/{key}", tables=tables, refs=refs)
    if btype == "ASSIGN":
        for index, assignment in enumerate(params.get("assignments", [])):
            where = f"{at}/assignments/{index}"
            unknown = [key for key in assignment if key not in ASSIGN_ENTRY_KEYS]
            if unknown:     # D911: the block reads target and expr only; the rest is lost
                said = did_you_mean(unknown[0], ASSIGN_ENTRY_KEYS)
                problems.append(problem(
                    "E_ASSIGN_KEY", f"{name}: assignment {index}: unknown key(s) "
                    f"{', '.join(repr(key) for key in unknown)}", f"{where}/{unknown[0]}",
                    block=name, hint=(f"{said} " if said else "") + "an ASSIGN entry takes: "
                    + ", ".join(ASSIGN_ENTRY_KEYS),
                    fields={"case": "key", "index": index}))
            # Only what the entry does carry is checked once a key is misspelt: a missing
            # target or expr then is that misspelt key, not a second problem.
            if "expr" in assignment or not unknown:
                check(problems, name, assignment.get("expr", ""), variables,
                      f"{where}/expr", tables=tables, refs=refs)
            if unknown and "target" not in assignment:
                continue
            target = assignment.get("target", "")
            try:
                kind, target_name = parse_target(target)
                if kind == "self":      # an agent action's target (PHASE5 AB-2)
                    raise ExpressionError("self.<attribute> is only valid in an agent action")
                if kind == "variable" and target_name not in variables:
                    problems.append(problem(
                        "E_UNDECLARED_VARIABLE", f"{name}: {target}: undeclared variable",
                        f"{where}/target", block=name,
                        hint=f"add '{target_name}' to the model's \"variables\", or assign to "
                             f"entity.{target_name} instead",
                        fields={"case": "assign", "variable": target_name}))
            except ExpressionError as exc:
                problems.append(problem("E_ASSIGN_TARGET", f"{name}: {target}: {exc}",
                                        f"{where}/target", block=name,
                                        hint="a target is `entity.<attr>` or a declared variable name",
                                        fields={"case": "target", "target": target}))
    elif btype in ("DECIDE", "HOLD") and params.get("mode") == "Condition":
        for index, condition in enumerate(params.get("conditions", [])):
            check(problems, name, condition, variables, f"{at}/conditions/{index}", tables=tables, refs=refs)
    elif btype == "DECIDE" and params.get("mode") == "Rule":         # D1359
        rule_conditions(params.get("rule"), f"{at}/rule")
    elif btype == "DECIDE" and params.get("mode") == "Policy":
        for index, expr in enumerate(params.get("observation", [])):
            check(problems, name, expr, variables, f"{at}/observation/{index}", tables=tables, refs=refs)
        if params.get("fallback", "first") == "shortest":
            for index, expr in enumerate(params.get("queue_exprs", [])):
                check(problems, name, expr, variables,
                                  f"{at}/queue_exprs/{index}", tables=tables, refs=refs)
    elif btype == "RECORD" and params.get("kind", "count") != "time_between":
        check(problems, name, params.get("expr", "1"), variables, f"{at}/expr", tables=tables, refs=refs)
    elif btype == "ROUTE" and params.get("speed"):       # PHASE4 E1
        check(problems, name, params["speed"], variables, f"{at}/speed",
                          tables=tables, refs=refs)

    in_scope = variables | _EXTRA_SCOPE.get(btype, frozenset())
    dist = params.get("distribution")
    spec = DISTRIBUTION_REGISTRY.get(dist) if isinstance(dist, str) else None
    words = {p.name for p in spec.params if p.kind == "choice"} if spec else set()
    for key, value in params.get("dist_params", {}).items():
        if isinstance(value, str) and key not in words:      # an expression-valued parameter
            check(problems, name, value, in_scope, f"{at}/dist_params/{key}", tables=tables, refs=refs)


# validate_params problem strings -> a stable code plus a hint (ROADMAP 3.1).
def _param_problem(text: str, name: str, btype: str, at: str,
                   plugin_types: frozenset = frozenset()) -> Problem:
    if text.startswith("unknown block type: ") and btype in plugin_types:     # D1117
        return problem("E_PLUGIN_NOT_LOADED", f"{name}: {btype} comes from a plugin that is not "
                       "loaded", f"/blocks/{at}/type", block=name,
                       hint="trust and enable the plugin folder that provides it (Settings > "
                            "Plugins in the editor, or NAGASIM_PLUGIN_PATH), then reopen the model")
    if text.startswith("unknown block type: "):
        # #1893: a near miss names the one type meant; the whole list only when none is close.
        said = did_you_mean(btype, BLOCK_REGISTRY)
        return problem("E_UNKNOWN_BLOCK_TYPE", f"{name}: {text}", f"/blocks/{at}/type", block=name,
                       hint=said or f"use one of: {', '.join(sorted(BLOCK_REGISTRY))}",
                       fields={"case": "type", "btype": text.removeprefix("unknown block type: ")})
    spec = BLOCK_REGISTRY.get(btype)
    declared = ", ".join(p.name for p in spec.params) if spec else ""
    if text.startswith("unknown key: "):
        key = text.split(": ", 1)[1]
        said = did_you_mean(key, (p.name for p in spec.params) if spec else ())
        return problem("E_PARAM_UNKNOWN", f"{name}: {text}", f"/blocks/{at}/params/{key}",
                       block=name, hint=(f"{said} " if said else "")
                       + f"{btype} takes: {declared or '(no parameters)'}",
                       fields={"case": "key", "key": key})
    if text.startswith("missing required key: "):
        key = text.split(": ", 1)[1]
        return problem("E_PARAM_MISSING", f"{name}: {text}", f"/blocks/{at}/params/{key}",
                       block=name, hint=f"set \"{key}\" on this block",
                       fields={"case": "key", "key": key})
    if text.startswith("wrong type for key "):
        key = text.split("'", 2)[1]
        return problem("E_PARAM_TYPE", f"{name}: {text}", f"/blocks/{at}/params/{key}",
                       block=name, hint=f"{btype} takes: {declared or '(no parameters)'}",
                       fields={"case": "key", "key": key})
    return problem("E_PARAM_TYPE", f"{name}: {text}", f"/blocks/{at}/params", block=name,
                   fields={"case": "other"})


def _service_owner(block: dict) -> bool:
    """Whether *block* holds its resource inside one block, start to finish.

    Only such a block can be preempted safely: the SimPy process that made the
    request is still alive to receive the interrupt, and there is a remaining
    service time to give back. A SEIZE (or a "Seize Delay" PROCESS) hands the
    hold to a later RELEASE, with arbitrary blocks in between (ARCHITECTURE D55).
    """
    params = block.get("params", {})
    return block.get("type", "").upper() in blocking.PROCESS_TYPES and process.seizes(params) and process.releases(params)


_RESOURCE_NAME_BLOCK_TYPES = (*QUEUEING_BLOCK_TYPES, "RELEASE")


def _validate_resource_refs(layout: dict, problems: list) -> None:
    """#284: a SEIZE/PROCESS/RELEASE naming a resource that does not exist used
    to produce no validation Problem -- only the fail-soft runtime warning in
    core/blocks/{seize,process,release}.py, which auto-registers a capacity-1
    resource so the run does not crash. That fallback stays (a model already
    running on it keeps working); this only makes the mistake visible before
    a run, like E_FAILURE_RESOURCE_UNKNOWN does for failures.

    A fleet (PHASE6 W3-M3) registers itself as a resource of the same name at
    run time (`movers.Fleet.__init__`), so RELEASE naming a fleet to give a
    worker back (there is no separate `worker_fleet` param on RELEASE) is
    equally valid -- fleet names count as declared too."""
    declared = ({r.get("name") for r in layout.get("resources", []) or []}
                | {s.get("name") for s in layout.get("resource_sets", []) or []}
                | {f.get("name") for f in layout.get("fleets", []) or []})
    for index, block in enumerate(layout.get("blocks", [])):
        if block.get("type", "").upper() not in _RESOURCE_NAME_BLOCK_TYPES:
            continue
        params = block.get("params") or {}
        name = params.get("resource_name")
        # DEVLOG #411: a block that seizes or releases with nothing to name used to
        # validate and then raise in the run (the blocks' own "has no resource" check).
        btype = block.get("type", "").upper()
        uses = btype != "PROCESS" or process.seizes(params) or process.releases(params)
        if not name and uses and not (params.get("worker_fleet") and btype != "RELEASE"):
            problems.append(problem(
                "E_RESOURCE_UNKNOWN",
                f"{block.get('name')}: {btype} has no resource_name",
                f"/blocks/{index}/params/resource_name", block=block.get("name"),
                hint="set resource_name to a declared resource or resource set"
                     + ("; or use action \"Delay\" if it should only wait"
                        if btype == "PROCESS" else ""),
                fields={"case": "none"}))
        if name and name not in declared:
            said = did_you_mean(name, (d for d in declared if d))     # #1893: name the one meant
            problems.append(problem(
                "E_RESOURCE_UNKNOWN",
                f"{block.get('name')}: resource_name '{name}' names no declared resource or "
                f"resource set",
                f"/blocks/{index}/params/resource_name", block=block.get("name"),
                hint=(f"{said} " if said else "")
                + "declare it under \"resources\"/\"resource_sets\", or fix the typo",
                fields={"case": "undeclared", "resource": name}))
        together = params.get("with_resources") or []
        if btype != "RELEASE" and isinstance(together, list):
            for k, other in enumerate(together):
                if isinstance(other, str) and other and other not in declared:
                    said = did_you_mean(other, (d for d in declared if d))
                    problems.append(problem(
                        "E_RESOURCE_UNKNOWN",
                        f"{block.get('name')}: with_resources '{other}' names no declared "
                        f"resource or resource set",
                        f"/blocks/{index}/params/with_resources/{k}", block=block.get("name"),
                        hint=(f"{said} " if said else "")
                        + "declare it under \"resources\"/\"resource_sets\", or fix the typo",
                        fields={"case": "undeclared", "resource": other}))
            _check_together(layout, block, index, btype, params, together, problems,
                            units_by_name(layout))
    _check_together_model(layout, problems)


def units_by_name(layout: dict) -> dict:
    """{set name: its member names}; a resource's units are its own name."""
    return {s.get("name"): [m for m in s.get("members") or [] if isinstance(m, str)]
            for s in layout.get("resource_sets", []) or [] if isinstance(s, dict)}


def _check_together(layout, block, index, btype, params, together, problems,
                    sets) -> None:
    """What a seize together does not do: it takes one unit of each, never preempts, and no two
    of its names can give the same unit (a set gives one member; list it twice for two)."""
    if not together:
        return
    name = block.get("name")
    main = params.get("resource_name")
    why = ("with_resources must list resource or set names"
           if not all(isinstance(n, str) and n for n in together)
           else shared_unit([main, *together], sets) or odd_unit(layout, [main, *together], sets))
    if why is not None:
        pass
    elif int(params.get("quantity", 1) or 1) != 1:
        why = "a seize together takes one unit of each resource: quantity must be 1"
    elif params.get("preempt"):
        why = "a seize together cannot preempt"
    elif btype == "PROCESS" and not process.seizes(params):
        why = f"action \"{params.get('action')}\" seizes nothing, so with_resources has nothing to join"
    if why is not None:
        problems.append(problem(
            "E_SEIZE_TOGETHER", f"{name}: {why}", f"/blocks/{index}/params/with_resources",
            block=name, hint="drop the option the seize together does not support, or empty "
                             "with_resources", fields={"case": "why", "why": why}))


def shared_unit(names, sets):
    """Why two of *names* could be offered the same unit (review probe 2), or None."""
    owner = {}
    for n in names:
        if names.count(n) > 1:
            return f"with_resources repeats '{n}' (resource_name included)"
        shared = next((u for u in sets.get(n, [n]) if u in owner), None)
        if shared is not None:
            return f"'{shared}' could be taken twice: it is in both '{owner[shared]}' and '{n}'"
        owner.update((u, n) for u in sets.get(n, [n]))
    return None


def odd_unit(layout, names, sets):
    """Why a unit of *names* cannot wait in a group, or None. A group waits at rank 0 in one
    order on every unit (D1967): a ranking discipline would put singles ahead of it for ever,
    and a fleet hands out vehicles by its own dispatch."""
    fleets = {f.get("name") for f in layout.get("fleets", []) or [] if isinstance(f, dict)}
    rules = {r.get("name"): r.get("discipline") or "FIFO"
             for r in layout.get("resources", []) or [] if isinstance(r, dict)}
    for n in names:
        if n in fleets:
            return f"'{n}' is a fleet: a seize together takes FIFO resources only, no fleets"
        for unit in sets.get(n, [n]):
            if rules.get(unit, "FIFO") != "FIFO":
                return (f"'{unit}' queues by \"{rules[unit]}\": a seize together takes FIFO "
                        f"resources only, no fleets")
    return None


def _check_together_model(layout: dict, problems: list) -> None:
    """Rulings R4 and R5 (D1965): a preempted group member, and a warm start into a group, are
    not restored yet, so a model with a seize together allows neither."""
    blocks = [b for b in layout.get("blocks", []) or [] if isinstance(b, dict)]
    sets = units_by_name(layout)
    grouped = {}          # unit -> the block that takes it in a group
    for block in blocks:
        params = block.get("params") or {}
        together = params.get("with_resources")
        if not together or not isinstance(together, list):
            continue
        for n in [params.get("resource_name"), *together]:
            if isinstance(n, str):
                for unit in sets.get(n, [n]):
                    grouped.setdefault(unit, block.get("name"))
    if not grouped:
        return
    for index, block in enumerate(blocks):
        params = block.get("params") or {}
        target = params.get("resource_name")
        if not params.get("preempt") or not isinstance(target, str):
            continue
        unit = next((u for u in sets.get(target, [target]) if u in grouped), None)
        if unit is None or params.get("with_resources"):    # its own preempt: `_check_together`
            continue
        why = (f"it would preempt '{unit}', which '{grouped[unit]}' seizes together with "
               f"other resources; a preempted group cannot be resumed yet")
        problems.append(problem(
            "E_SEIZE_TOGETHER", f"{block.get('name')}: {why}", f"/blocks/{index}/params/preempt",
            block=block.get("name"), hint="turn preempt off, or seize that resource alone",
            fields={"case": "why", "why": why}))
    state = layout.get("initial_state")
    if isinstance(state, dict) and state.get("entities"):
        name = next(iter(grouped.values()))
        index = next(i for i, b in enumerate(blocks) if b.get("name") == name)
        why = ("initial_state entities are refused in any model with a seize together, "
               "wherever they start: a warm start restores one resource per entity")
        problems.append(problem(
            "E_SEIZE_TOGETHER", f"{name}: {why}", f"/blocks/{index}/params/with_resources",
            block=name, hint="drop initial_state entities, or empty with_resources",
            fields={"case": "why", "why": why}))


def _validate_queue_behaviour(layout: dict, problems: list) -> None:
    """Preemption's scope rules (PHASE4 A4); the link rules live in
    validate_graph_structured, which is where outgoing links are known."""
    blocks = layout.get("blocks", [])
    sets = {s.get("name") for s in layout.get("resource_sets", []) or []}
    seizers: dict[str, list[dict]] = {}
    for block in blocks:
        params = block.get("params", {})
        if block.get("type", "").upper() in QUEUEING_BLOCK_TYPES and params.get("resource_name"):
            if block.get("type", "").upper() == "SEIZE" or process.seizes(params):
                seizers.setdefault(params["resource_name"], []).append(block)

    for index, block in enumerate(blocks):
        params = block.get("params", {})
        name = block.get("name", "<unnamed>")
        at = f"/blocks/{index}"
        action = params.get("action")
        # #2313: an action the block does not know ran as a plain Delay (a null one is
        # E_PARAM_TYPE's, from the param types)
        if block.get("type", "").upper() == "PROCESS" and isinstance(action, str) \
                and action not in process.ACTIONS:
            problems.append(problem(
                "E_PROCESS_ACTION", f"{name}: unknown action '{action}'", f"{at}/params/action",
                block=name, hint=f"use one of: {', '.join(process.ACTIONS)}",
                fields={"case": "action", "action": action}))
        # `on_preempt` belongs to the block whose job is INTERRUPTED, so it is
        # checked on every block that sets it, not only on preempting ones.
        mode = params.get("on_preempt") or ON_PREEMPT_MODES[0]
        if mode not in ON_PREEMPT_MODES:
            problems.append(problem("E_ON_PREEMPT", f"{name}: unknown on_preempt '{mode}'",
                                    f"{at}/params/on_preempt", block=name,
                                    hint=f"use one of: {', '.join(ON_PREEMPT_MODES)}",
                                    fields={"case": "mode", "mode": mode}))
        if not params.get("preempt"):
            continue
        if not _service_owner(block):
            problems.append(problem(
                "E_PREEMPT_SCOPE",
                f"{name}: preempt needs action \"Seize Delay Release\"",
                f"{at}/params/preempt", block=name,
                hint="only a PROCESS that seizes, serves and releases in one block can hand the "
                     "interrupted job its remaining service back; use that action, or drop preempt",
                fields={"case": "action"}))
            continue
        resource = params.get("resource_name", "")
        if resource in sets:
            problems.append(problem(
                "E_PREEMPT_RESOURCE_SET",
                f"{name}: preempt on resource set '{resource}'",
                f"{at}/params/resource_name", block=name,
                hint="preemption interrupts a job on ONE resource: name a member instead of the set",
                fields={"case": "set"}))
            continue
        others = [b for b in seizers.get(resource, []) if b is not block]
        across = [b.get("name") for b in others if not _service_owner(b)]
        if across:
            problems.append(problem(
                "E_PREEMPT_SCOPE",
                f"{name}: preempt on '{resource}', which {across[0]} holds across blocks",
                f"{at}/params/preempt", block=name,
                hint=f"a job seized in {across[0]} and released elsewhere cannot be interrupted "
                     f"safely: make it a PROCESS \"Seize Delay Release\", or drop preempt",
                fields={"case": "across", "resource": resource, "other": across[0]}))
        own = params.get("priority", 0)
        if not any(b.get("params", {}).get("priority", 0) != own for b in others):
            problems.append(problem(
                "W_PREEMPT_NO_PRIORITY",
                f"{name}: preempt is set but every block seizing '{resource}' uses "
                f"priority {own}, so nothing is ever preempted",
                f"{at}/params/preempt", block=name,
                hint="give the interrupting block a LOWER priority number than the jobs it should "
                     "interrupt",
                fields={"case": "same", "resource": resource}))


def _validate_belt_stop_holds(layout: dict, problems: list) -> None:
    """W_CONVEYOR_STOP_HELD (D796): a part still holding a stop's resource when it reaches the
    stop asks for it again, which `seizing.acquire` refuses mid-run whatever the capacity.

    A hold starts at a SEIZE, a PROCESS "Seize Delay" or a belt's `exit_resource` and ends at a
    RELEASE or a PROCESS "Delay Release" of the same name; the walk follows the drawn links
    from each start. A warning, as W_BLOCKING_LOOP is: the path may sit behind a DECIDE branch
    no part takes. Names are matched exactly, so a member held through its set is not traced."""
    blocks = layout.get("blocks", [])
    out_links: dict[str, list[str]] = {}
    for src, tgt in _link_pairs(layout):
        out_links.setdefault(src, []).append(tgt)
    by_name = {b.get("name"): b for b in blocks}
    index_of = {b.get("name"): i for i, b in enumerate(blocks)}

    def held_from(block: dict) -> str:
        params = block.get("params") or {}
        btype = block.get("type", "").upper()
        if btype == "CONVEYOR":
            return str(params.get("exit_resource") or "")
        if btype == "SEIZE" or (btype == "PROCESS" and process.seizes(params) and not process.releases(params)):
            return str(params.get("resource_name") or "")
        return ""

    def releases(block: dict, resource: str) -> bool:
        params = block.get("params") or {}
        btype = block.get("type", "").upper()
        return params.get("resource_name") == resource and (
            btype == "RELEASE" or (btype == "PROCESS" and process.releases(params) and not process.seizes(params)))

    reported: set[tuple[str, int]] = set()
    for start in blocks:
        resource = held_from(start)
        if not resource:
            continue
        seen, todo = {start.get("name")}, list(out_links.get(start.get("name"), []))
        while todo:
            name = todo.pop()
            block = by_name.get(name)
            if name in seen or block is None or releases(block, resource):
                continue
            seen.add(name)
            if block.get("type", "").upper() == "CONVEYOR":
                stops = (block.get("params") or {}).get("stops") or []
                for index, stop in enumerate(stops if isinstance(stops, list) else []):
                    if not isinstance(stop, dict) or stop.get("resource") != resource \
                            or (name, index) in reported:
                        continue
                    reported.add((name, index))
                    problems.append(problem(
                        "W_CONVEYOR_STOP_HELD",
                        f"{name}: stop {index} seizes '{resource}', which a part still holds "
                        f"from {start.get('name')}; the run stops with an error when one "
                        f"gets there",
                        f"/blocks/{index_of[name]}/params/stops/{index}/resource", block=name,
                        hint=f"release '{resource}' before the belt, or drop the stop's "
                             f"resource: the part already has it",
                        fields={"case": "held", "index": index, "resource": resource}))
            todo.extend(out_links.get(name, []))


def _validate_match(layout: dict, problems: list) -> None:
    """MATCH by attribute (PHASE5 O4): `match_on` must name an attribute."""
    for index, block in enumerate(layout.get("blocks", [])):
        if block.get("type", "").upper() != "MATCH":
            continue
        value = (block.get("params") or {}).get("match_on", "")
        attr = value[len("entity."):] if isinstance(value, str) and value.startswith("entity.") else value
        if not isinstance(attr, str) or (attr and (not attr.isidentifier() or attr.startswith("_"))):
            name = block.get("name")
            problems.append(problem(
                "E_MATCH_ATTRIBUTE", f"{name}: match_on {value!r} is not an attribute name",
                f"/blocks/{index}/params/match_on", block=name,
                hint="write the attribute's name, e.g. \"order\" (or \"entity.order\"); empty "
                     "matches by type alone",
                fields={"case": "attribute"}))


def _validate_blocking(layout: dict, problems: list, levels: set) -> None:
    """Finite buffers and blocking after service (PHASE4 T5, ARCHITECTURE D78).

    Three checks: a capacity that is not a count, a BUFFER's mirror level, and
    the one that matters -- a closed LOOP of finite buffers, where every
    station could end up holding a part with nowhere to put it. The loop is a
    warning, not an error, because a big enough buffer may make it unreachable;
    at run time a loop that really closes ends the run with an error.
    """
    blocks = layout.get("blocks", [])
    conveyors = {l.get("name") for l in layout.get("levels", []) or []
                 if isinstance(l, dict) and l.get("conveyor") is not None}
    for index, block in enumerate(blocks):
        name = block.get("name", "<unnamed>")
        btype = block.get("type", "").upper()
        params = block.get("params", {}) or {}
        at = f"/blocks/{index}"
        key = "capacity" if btype == "BUFFER" else "queue_capacity"
        if btype == "BUFFER" or btype in QUEUEING_BLOCK_TYPES:
            value = params.get(key, 0)
            if isinstance(value, bool) or (isinstance(value, int) and value < 0):
                problems.append(problem(
                    "E_BUFFER_CAPACITY", f"{name}: {key} must be a count (0 or more), got {value!r}",
                    f"{at}/params/{key}", block=name,
                    hint="0 places is a legal buffer (pure blocking after service); for an "
                         "unlimited queue leave queue_capacity at 0 and draw no BUFFER",
                    fields={"case": "count"}))
        if btype == "BUFFER" and params.get("level") and params["level"] not in levels:
            problems.append(problem(
                "E_BUFFER_LEVEL", f"{name}: no level named '{params['level']}'",
                f"{at}/params/level", block=name,
                hint="declare the level in the \"levels\" section, or clear the field",
                fields={"case": "level", "level": params["level"]}))
        elif btype == "BUFFER" and params.get("level") in conveyors:     # DEVLOG #240
            problems.append(problem(
                "E_CONVEYOR_WRITE", f"{name}: '{params['level']}' is a conveyor; a BUFFER "
                f"cannot mirror its content into it", f"{at}/params/level", block=name,
                hint="mirror into an ordinary level",
                fields={"case": "a3_buffer", "level": params["level"]}))

    out_links: dict[str, list[str]] = {}
    for src, tgt in _link_pairs(layout):
        out_links.setdefault(src, []).append(tgt)
    edges, spaces = blocking.layout_blocking_graph(blocks, out_links)
    index_of = {b.get("name"): i for i, b in enumerate(blocks)}

    for loop in blocking.cycles(edges):
        chain = " -> ".join(loop) + f" -> {loop[0]}"
        head = loop[0]
        problems.append(problem(
            "W_BLOCKING_LOOP",
            f"finite buffers form a closed loop: {chain}; if every one fills, nothing "
            f"in the loop can move again", f"/blocks/{index_of.get(head, 0)}", block=head,
            hint="give one buffer in the loop enough places to never fill, or send one station's "
                 "output somewhere with an unlimited queue",
            fields={"case": "loop", "chain": chain}))

    # Blocking BEFORE service (PHASE5 O4) reserves a place in a real space.
    by_name = {b.get("name"): b for b in blocks}
    for index, block in enumerate(blocks):
        params = block.get("params", {}) or {}
        if block.get("type", "").upper() not in QUEUEING_BLOCK_TYPES or not params.get("hold_until_space"):
            continue
        name = block.get("name")
        target = blocking.hold_target(str(params.get("space_of") or ""), out_links.get(name, []))
        if not params.get("space_of") and is_area_link(next(
                (k for k in layout.get("links") or [] if isinstance(k, dict)
                 and k.get("source") == name), None)):
            # D1369: the run would reserve in the hidden link, which takes no reservation
            problems.append(problem(
                "E_HOLD_SPACE_TARGET",
                f"{name}: hold_until_space reserves a place in the next block, but its link to "
                f"'{target}' is an area link, so no place is reserved across it",
                f"/blocks/{index}/params/hold_until_space", block=name,
                hint="name the block in space_of, or drop the link's capacity",
                fields={"case": "area", "target": target}))
            continue
        other = by_name.get(target) or {}
        kind = other.get("type", "").upper()
        places = (other.get("params") or {}).get("capacity" if kind == "BUFFER" else "queue_capacity",
                  1 if kind == "BUFFER" else 0)
        if kind not in ("BUFFER", *QUEUEING_BLOCK_TYPES) or not isinstance(places, int) or places <= 0:
            problems.append(problem(
                "E_HOLD_SPACE_TARGET",
                f"{name}: hold_until_space reserves a place in '{target or '(no link)'}', which has "
                f"no places", f"/blocks/{index}/params/hold_until_space", block=name,
                hint="link this block to (or name in space_of) a BUFFER with capacity > 0 or a "
                     "SEIZE/PROCESS with queue_capacity > 0",
                fields={"case": "target", "target": target or "(no link)"}))

    # A part that is blocked is finished: there is no remaining service to hand
    # back, so it must not be preempted (ARCHITECTURE D55 and D78).
    blockers = {src for src, targets in edges.items()
                if src not in spaces and any(t in spaces for t in targets)}
    resources_held = {(b.get("params", {}) or {}).get("resource_name")
                      for b in blocks if b.get("name") in blockers}
    for index, block in enumerate(blocks):
        params = block.get("params", {}) or {}
        if params.get("preempt") and params.get("resource_name") in resources_held:
            problems.append(problem(
                "E_PREEMPT_BLOCKING",
                f"{block.get('name')}: preempt on '{params.get('resource_name')}', which a station "
                f"holds while blocked after service",
                f"/blocks/{index}/params/preempt", block=block.get("name"),
                hint="a finished part waiting for room has no service left to give back: drop "
                     "preempt, or give the downstream buffer enough places that nothing blocks",
                fields={"case": "blocked", "resource": params.get("resource_name")}))


def _validate_flow_expressions(layout: dict, problems: list, variables: set[str],
                               tables: dict, refs: dict) -> None:
    """Every expression the "flows" section carries -- rate, price and the
    impact factor (PHASE4 D1). No `entity` is in scope: a flow is not on an
    entity's path, so its rate reads variables, TS(), TABLE(), LEVEL() and
    FLOW() and nothing else."""
    for index, entry in enumerate(layout.get("flows", []) or []):
        name = entry.get("name", "")
        if entry.get("hidden"):
            continue        # a delay stage (SD-2): its delay's own fields are checked
        # A `$`-cloned flow carries its instance's submodel parameters (PHASE4
        # D3), which are in scope for its own expressions and nothing else --
        # the flow twin of an expanded block's "locals".
        in_scope = variables | set(_locals(entry))
        for field in ("rate", "price", "emission_factor"):
            text = entry.get(field)
            if text not in (None, ""):
                _check_expression(problems, f"flow '{name}'", text, in_scope,
                                  f"/flows/{index}/{field}", tables=tables, refs=refs, constants=_locals(entry))
        # A component share may be an expression too (Bio-1 G2): a conversion's
        # live blend, a level's own fraction, a variable.
        components = entry.get("components")
        for key, text in (components.items() if isinstance(components, dict) else ()):
            if isinstance(text, str) and text:
                _check_expression(problems, f"flow '{name}' component '{key}'", text, in_scope,
                                  f"/flows/{index}/components/{key}", tables=tables, refs=refs, constants=_locals(entry))
        leak = entry.get("leak")        # a conveyor's leak fraction (C1)
        if isinstance(leak, dict) and isinstance(leak.get("fraction"), str) and leak["fraction"]:
            _check_expression(problems, f"flow '{name}' leak", leak["fraction"], in_scope,
                              f"/flows/{index}/leak/fraction", tables=tables, refs=refs, constants=_locals(entry))


def _validate_sd_expressions(layout: dict, problems: list, variables: set[str],
                             tables: dict, refs: dict) -> None:
    """The expressions of the SD sections (PHASE5 SD-2): each auxiliary, each
    delay's input/delay_time/initial, each level's `initial` expression. Like a
    flow, none of them has an entity in scope."""
    def check(who, text, entry, path):
        if isinstance(text, str) and text:
            _check_expression(problems, who, text, variables | set(_locals(entry)),
                              path, tables=tables, refs=refs, constants=_locals(entry))
    for index, entry in enumerate(layout.get("auxiliaries") or []):
        check(f"auxiliary '{entry.get('name', '')}'", entry.get("expr", ""), entry,
              f"/auxiliaries/{index}/expr")
    for index, entry in enumerate(layout.get("delays") or []):
        for field in ("input", "delay_time", "initial"):
            check(f"delay '{entry.get('name', '')}'", entry.get(field), entry,
                  f"/delays/{index}/{field}")
    for index, entry in enumerate(layout.get("levels") or []):
        if not entry.get("hidden"):
            check(f"level '{entry.get('name', '')}'", entry.get("initial"), entry,
                  f"/levels/{index}/initial")
        belt = entry.get("conveyor")        # C1
        for field in ("transit_time", "capacity", "in_limit", "arrest"):
            if isinstance(belt, dict):
                check(f"conveyor '{entry.get('name', '')}' {field}", belt.get(field), entry,
                      f"/levels/{index}/conveyor/{field}")


def _check_send(problems: list, name: str, params: dict, layout: dict, variables: set[str],
                tables, refs, at: str) -> None:
    """A SEND block's recipients and payload (PHASE5 AB-2)."""
    types = {e.get("name"): e for e in layout.get("agent_types") or [] if isinstance(e, dict)}
    pops = {p.get("name"): types.get(p.get("type")) for p in layout.get("populations") or []
            if isinstance(p, dict)}
    if not pops:
        problems.append(problem("E_SEND_TARGET", f"{name}: the model declares no populations",
                                f"{at}/to", block=name, hint="declare a population to send to",
                                fields={"case": "a3_none"}))
        return

    def check(text, path):
        _check_expression(problems, name, text, variables, path, tables=tables, refs=refs)

    def check_where(who, text, names, path):      # self = the recipient (DEVLOG #133)
        _check_expression(problems, who, text, names, path, tables=tables, refs=refs,
                          allow_self=True)
    problems.extend(agents.target_problems(params.get("to", "entity.agent"), name, f"{at}/to",
                                           pops, variables, False, check, check_where))
    if params.get("payload"):
        check(params["payload"], f"{at}/payload")


def _check_transfer(problems: list, name: str, params: dict, levels: set, conveyors: set,
                    variables: set[str], tables: dict, refs: dict, at: str) -> None:
    """A TRANSFER block's level, amount expression and mode (PHASE4 D1); C2:
    a conveyor's own value is the sum of its cohorts, so a TRANSFER writing it
    would be silently overwritten at the next grid step -- refused instead."""
    level = params.get("level", "")
    if level in conveyors:
        problems.append(problem(
            "E_CONVEYOR_WRITE", f"{name}: '{level}' is a conveyor; a TRANSFER cannot move "
            f"material into or out of it", f"{at}/level", block=name,
            hint="TRANSFER only ordinary levels; a conveyor's inflow/outflow are its own flows",
            fields={"case": "a3_transfer", "level": level}))
    elif not level or level not in levels:
        problems.append(problem(
            "E_LEVEL_UNKNOWN", f"{name}: unknown level '{level}'", f"{at}/level", block=name,
            hint=f"declare it under \"levels\"; declared: {', '.join(sorted(levels)) or '(none)'}",
            fields={"case": "a3_unknown", "level": level}))
    if params.get("mode", "remove") not in TRANSFER_MODES:
        problems.append(problem(
            "E_TRANSFER_MODE", f"{name}: unknown mode '{params.get('mode')}'", f"{at}/mode",
            block=name, hint=f"use one of: {', '.join(TRANSFER_MODES)}",
            fields={"case": "a3_unknown", "mode": params.get("mode")}))
    _check_expression(problems, name, params.get("amount", "1"), variables, f"{at}/amount",
                      tables=tables, refs=refs)


def _check_charge(problems: list, name: str, params: dict, variables: set[str], tables: dict,
                  refs: dict, at: str) -> None:
    """A CHARGE block's expressions, sharing rule, stay rule and power
    variable (Phase 15 M4, D825-D829)."""
    for key, default in (("energy", "0"), ("max_power", "0"), ("time_limit", ""),
                         ("time_limit_from", "")):
        text = str(params.get(key, default) or "")
        if text.strip():
            _check_expression(problems, name, text, variables, f"{at}/{key}", tables=tables,
                              refs=refs)
    if params.get("sharing", "equal") not in SHARING_RULES:
        problems.append(problem(
            "E_CHARGE", f"{name}: unknown sharing rule '{params.get('sharing')}'",
            f"{at}/sharing", block=name, hint=f"use one of: {', '.join(SHARING_RULES)}",
            fields={"case": "sharing", "sharing": params.get("sharing")}))
    if params.get("leave_when_full", True) is False \
            and not str(params.get("time_limit") or "").strip():
        problems.append(problem(
            "E_CHARGE", f"{name}: an entity that stays after it is full needs a time limit",
            f"{at}/time_limit", block=name,
            hint="set time_limit (e.g. the dwell), or turn leave_when_full back on",
            fields={"case": "stay"}))
    efficiency = params.get("efficiency", 1.0)
    if not (isinstance(efficiency, (int, float)) and not isinstance(efficiency, bool)
            and 0 < efficiency <= 1):
        problems.append(problem(
            "E_CHARGE", f"{name}: efficiency must be above 0 and at most 1", f"{at}/efficiency",
            block=name, hint="stored kWh per grid kWh, e.g. 0.92; 1 = no charger losses",
            fields={"case": "efficiency"}))
    variable = str(params.get("power_variable") or "")
    if variable and variable not in variables:
        problems.append(problem(
            "E_UNDECLARED_VARIABLE", f"{name}: power_variable '{variable}': undeclared variable",
            f"{at}/power_variable", block=name,
            hint=f"add '{variable}' to the model's \"variables\"",
            fields={"case": "power", "variable": variable}))


def _without_stray_structural_args(layout: dict, problems: list) -> dict:
    """A `{"$arg": ...}` is legal only inside a submodel definition, where
    flattening replaces it. One that reaches this validator (a top-level block,
    a hand-edited or agent-written file) has no parameter to read: report it
    and drop the key so the checks below see the param's default instead of a
    dict they would choke on (DEVLOG #101)."""
    blocks = layout.get("blocks", [])
    if not any(isinstance(v, dict) and len(v) == 1 and submodels.ARG_KEY in v
               for b in blocks for v in (b.get("params") or {}).values()):
        return layout
    cleaned = []
    for index, block in enumerate(blocks):
        params = dict(block.get("params") or {})
        for key, value in list(params.items()):
            if isinstance(value, dict) and len(value) == 1 and submodels.ARG_KEY in value:
                problems.append(problem(
                    "E_SUBMODEL_ARG_UNKNOWN",
                    f"{block.get('name')}: '{key}' is bound to parameter "
                    f"'{value[submodels.ARG_KEY]}', but this block is not inside a submodel definition",
                    f"/blocks/{index}/params/{key}", block=block.get("name"),
                    hint="give the param a plain value, or move the block into a definition "
                         "that declares the parameter",
                    fields={"case": "a3_outside", "parameter": value[submodels.ARG_KEY]}))
                del params[key]
        cleaned.append({**block, "params": params})
    return {**layout, "blocks": cleaned}


def _locals(record: dict) -> dict:
    """A record's submodel parameters; anything but a dict (hand-written) has none."""
    value = record.get("locals")
    return value if isinstance(value, dict) else {}


def validate_layout_structured(layout: dict) -> list[Problem]:
    """Check every block's params against its registry schema, distribution
    names against the catalogue, links against declared block names, every
    section and every expression in the model, as coded Problems (ROADMAP 3.1
    item 1)."""
    problems: list[Problem] = []
    layout = _without_stray_structural_args(layout, problems)
    blocks = layout.get("blocks", [])
    names = {b["name"] for b in blocks}
    variables = _validate_variables(layout, problems)
    # D1378: what an exposed belt or transfer writes is read by VAR() only (never assigned)
    exposed = {name for block in blocks if isinstance(block, dict)
               for name in exposed_variables(block)}
    # The calendar first (PHASE4 T10): every dated field below resolves through
    # it, and a model without one skips all of that at zero cost.
    calendar_problems, calendar = validate_calendar_structured(layout)
    problems.extend(calendar_problems)
    horizon = run_horizon(layout, calendar) if calendar is not None else None
    schedule_problems, schedule_kinds = validate_schedules_structured(layout, calendar, horizon)
    problems.extend(schedule_problems)
    table_problems, table_dims = validate_tables_structured(layout)
    problems.extend(table_problems)
    series_problems, series_names = validate_timeseries_inputs_structured(layout, calendar, horizon)
    problems.extend(series_problems)
    level_problems, level_names, flow_names = validate_levels_structured(layout)
    problems.extend(level_problems)
    # C2: TRANSFER and an agent transfer action may not target a conveyor --
    # its value is the sum of its own cohorts, silently overwritten otherwise.
    conveyor_names = {l.get("name") for l in layout.get("levels", []) or []
                      if isinstance(l, dict) and l.get("conveyor")}
    sd_problems, aux_names, delay_names = sd.validate_structured(layout)     # PHASE5 SD-2
    problems.extend(sd_problems)
    problems.extend(units.check(layout))       # PHASE5 SD-3/PHASE6 S9: warn by default, off/strict
    conversion_problems, conversion_names, _components = validate_conversions_structured(
        layout)                                                             # Bio-1 G1
    problems.extend(conversion_problems)
    problems.extend(validate_fixed_costs_structured(layout))   # PHASE4 D5
    problems.extend(validate_energy_price_structured(layout, variables))   # PHASE6 W3 M1
    # What a literal TS()/LEVEL()/FLOW() call in any expression is checked
    # against (PHASE4 D1/D2), in the same shape as `table_dims` above.
    network_problems, node_names = validate_network_structured(layout)     # PHASE4 E1
    problems.extend(network_problems)
    fleet_problems, fleet_names = validate_fleets_structured(layout, node_names,
                                                            schedule_kinds)
    problems.extend(fleet_problems)
    places = set(block_nodes(layout))
    refs = {"TS": (series_names, "E_SERIES_UNKNOWN", _hint_sections("TS"), "time series"),
            "LEVEL": (level_names, "E_LEVEL_UNKNOWN", _hint_sections("LEVEL"), "level"),
            "FLOW": (flow_names, "E_FLOW_UNKNOWN", _hint_sections("FLOW"), "flow"),
            "CONV": (conversion_names, "E_CONVERSION_UNKNOWN", _hint_sections("CONV"), "conversion"),
            # VAR("name") reads a variable the bare name cannot spell (D72).
            "VAR": (variables | exposed, "E_VARIABLE_UNKNOWN", _hint_sections("VAR"),
                    "variable"),
            # DISTANCE("a", "b") names a station, an alias or a node (PHASE4 E1).
            "DISTANCE": (places, "E_DISTANCE_UNKNOWN", _hint_sections("DISTANCE"), "place"),
            "AUX": (aux_names, "E_AUX_UNKNOWN", _hint_sections("AUX"), "auxiliary"),     # PHASE5 SD-2
            "DELAY": (delay_names, "E_DELAY_UNKNOWN", _hint_sections("DELAY"), "delay"),
            # POWER("name") (D600): the hint's section reads "resources", "fleets" or "chargers".
            "POWER": ({str(r.get("name")) for key in LOOKUP_SECTION["POWER"]
                       for r in layout.get(key) or [] if isinstance(r, dict) and r.get("name")},
                      "E_POWER_UNKNOWN", _hint_sections("POWER"),
                      "resource, fleet or charger")}
    # COUNT/SUM/MEAN("population", ...) (PHASE5 AB-1): population -> its type
    # entry, so `_check_expression` also checks a literal state/attribute (#134).
    agent_types = {e.get("name"): e for e in layout.get("agent_types") or [] if isinstance(e, dict)}
    population_names = {p.get("name"): agent_types.get(p.get("type"))
                        for p in layout.get("populations") or [] if isinstance(p, dict)}
    for func in functions_with("population"):
        refs[func] = (population_names, "E_POPULATION_UNKNOWN", "populations", "population")
    problems.extend(agents.validate_structured(
        layout, variables,
        lambda who, text, names, path: _check_expression(problems, who, text, names, path,
                                                         tables=table_dims, refs=refs,
                                                         allow_self=True)))
    _validate_travel(layout, problems, node_names, fleet_names)            # PHASE4 E1
    problems.extend(validate_workers_structured(layout))                   # PHASE6 W3-M3
    problems.extend(validate_vehicle_holds_structured(layout))             # Phase 15 M6
    _validate_flow_expressions(layout, problems, variables, table_dims, refs)
    _validate_sd_expressions(layout, problems, variables, table_dims, refs)
    validate_conversion_expressions(
        layout, variables,
        lambda who, text, names, path: _check_expression(problems, who, text, names, path,
                                                         tables=table_dims, refs=refs))
    sequence_problems, sequence_steps = validate_sequences_structured(layout)
    problems.extend(sequence_problems)
    state = layout.get("initial_state") if isinstance(layout.get("initial_state"), dict) else {}
    if isinstance(state.get("order_book"), list):
        # D484: a state's book is the run's orders, judged as the section is, at its own path.
        problems.extend(dataclasses.replace(p, path=p.path.replace(
            "/orders", "/initial_state/order_book", 1)) for p in validate_orders_structured(
                {**layout, "orders": state["order_book"]}, sequence_steps, calendar))
    else:
        problems.extend(validate_orders_structured(layout, sequence_steps, calendar))
    problems.extend(validate_resources_structured(layout, schedule_kinds))
    _validate_entities(layout, problems)
    _validate_failures(layout, problems)
    _validate_record_stats(layout, problems)
    _validate_resource_refs(layout, problems)                             # #284
    _validate_queue_behaviour(layout, problems)
    _validate_blocking(layout, problems, level_names)                     # PHASE4 T5
    _validate_belt_stop_holds(layout, problems)                           # D796
    _validate_match(layout, problems)                                     # PHASE5 O4
    problems.extend(itemlogic.hook_block_problems(layout))                # D1344: hook LOGIC blocks
    _validate_scenarios(layout, problems)
    _validate_reality_checks(layout, problems, variables, table_dims, refs)   # PHASE6 S8
    _validate_assertions(layout, problems)                                   # PHASE6 W7 Q3
    _validate_dashboard(layout, problems, variables, table_dims, refs)       # PHASE6 G1
    # The sections' own hooks (core/sections.py), in row order. Everything
    # above stays wired by hand: those validators read other sections' names
    # (variables, calendar, schedule kinds, tables, refs, ...), and moving them
    # into row order would change the order problems are reported in.
    for section in SECTIONS:
        if section.validate:
            module, _, function = section.validate.partition(":")
            getattr(import_module(module), function)(layout, problems)
    deterministic = bool(layout.get("simulation", {}).get("deterministic"))   # PHASE6 W4 P1, D119

    info = layout.get("info")
    declared = info.get("requires_plugins") if isinstance(info, dict) else None
    plugin_types = frozenset(str(t).upper() for t in declared or () if isinstance(t, str))
    seen_names = set()
    for index, block in enumerate(blocks):
        name = block.get("name", "<unnamed>")
        btype = block.get("type", "").upper()
        params = block.get("params", {})
        at = f"/blocks/{index}"

        for text in validate_params(btype, params):
            problems.append(_param_problem(text, name, btype, str(index), plugin_types))
        # A `distribution` that is not a name or a `dist_params` that is not a mapping is
        # reported just above; the checks below read them as what they should be (#407).
        misshapen = [key for key, kind in (("distribution", str), ("dist_params", dict))
                     if key in params and not isinstance(params[key], kind)]
        if misshapen:
            params = {key: value for key, value in params.items() if key not in misshapen}
        # A block expanded out of a submodel instance carries its parameters in
        # "locals" (ROADMAP 2.3 part B); they are legal names in its expressions.
        in_scope = variables | set(_locals(block))
        _check_block_expressions(problems, name, btype, params, in_scope, f"{at}/params",
                                 tables=table_dims, refs=refs, constants=_locals(block))
        if btype == "TRANSFER":
            _check_transfer(problems, name, params, level_names, conveyor_names, in_scope,
                            table_dims, refs, f"{at}/params")
        elif btype == "CHARGE":                                             # Phase 15 M4
            _check_charge(problems, name, params, in_scope, table_dims, refs, f"{at}/params")
        elif btype == "SEND":                                               # PHASE5 AB-2
            _check_send(problems, name, params, layout, in_scope, table_dims, refs,
                        f"{at}/params")

        if btype == "CREATE":
            _check_arrival_mode(problems, name, params, schedule_kinds, f"{at}/params")
            pop_name = params.get("population", "")           # H2, D130
            if pop_name and pop_name not in population_names:
                problems.append(problem(
                    "E_POPULATION_UNKNOWN", f"{name}: unknown population '{pop_name}'",
                    f"{at}/params/population", block=name,
                    hint=f"declared: {', '.join(sorted(map(str, population_names))) or '(none)'}",
                    fields={"case": "a3_unknown", "population": pop_name}))
        check = getattr(BLOCK_REGISTRY.get(btype), "check", None)
        if check is not None:                  # a block's own checks (FLOWBELT, PICKCELL; D1935)
            check(problems, name, params, f"{at}/params", layout)
        _check_sequence_names(problems, name, btype, params, sequence_steps, f"{at}/params")

        dist = params.get("distribution")
        if dist is not None and dist not in _known_distributions():
            problems.append(problem("E_UNKNOWN_DISTRIBUTION", f"{name}: unknown distribution '{dist}'",
                                    f"{at}/params/distribution", block=name, hint=_dist_hint(),
                                    fields={"name": dist, "where": name}))
        if btype in _DURATION_BLOCK_TYPES and dist in _UNBOUNDED_BELOW_DISTRIBUTIONS:
            problems.append(problem(
                "W_UNBOUNDED_DURATION",
                f"{name}: {dist} can produce negative durations; they are truncated to 0",
                f"{at}/params/distribution", block=name,
                hint="use BoundedNormal, Lognormal or Gamma for a strictly positive duration",
                fields={"case": "negative", "dist": dist}))
        if btype in _DURATION_BLOCK_TYPES and dist is not None:
            _check_deterministic_mean(problems, deterministic, dist, params.get("dist_params", {}),
                                      name, f"{at}/params/dist_params", block=name)
        if "dist_params" in params:     # read with the block's default distribution when none is named
            spec = BLOCK_REGISTRY.get(btype)
            named = dist if dist is not None else next(
                (p.default for p in (spec.params if spec else ()) if p.name == "distribution"), None)
            _check_dist_param_keys(problems, named, params["dist_params"], name,
                                   f"{at}/params/dist_params", block=name)
        if dist == "EmpiricalContinuous":
            dp = params.get("dist_params", {})
            values, probs = dp.get("values", []), dp.get("probs", [])
            if values and probs and len(values) == len(probs):
                problems.append(problem(
                    "W_EMPIRICAL_CONTINUOUS",
                    f"{name}: EmpiricalContinuous with len(values) == len(probs) samples "
                    f"discrete points (pre-1.8 behaviour); use EmpiricalDiscrete, or give "
                    f"len(values) == len(probs) + 1 bin edges for true continuous sampling",
                    f"{at}/params/dist_params", block=name,
                    hint="switch to EmpiricalDiscrete, or add one more bin edge to \"values\"",
                    fields={"case": "discrete"}))

        if name in seen_names:
            problems.append(problem("E_DUPLICATE_BLOCK", f"duplicate block name: {name}",
                                    f"{at}/name", block=name,
                                    hint="block names are the model's identifiers: rename one",
                                    fields={"case": "twice"}))
        seen_names.add(name)

    for index, (src, tgt) in enumerate(_link_pairs(layout)):
        for side, other in (("source", src), ("target", tgt)):
            if other not in names:
                problems.append(problem(
                    "E_LINK_UNKNOWN_BLOCK", f"link references unknown block: {other}",
                    f"/links/{index}/{side}",
                    hint=f"add a block named '{other}', or point the link at an existing one: "
                         f"{', '.join(sorted(names)) or '(no blocks)'}",
                    fields={"case": "unknown", "other": other}))

    _validate_link_delays(layout, problems)
    check_bounds(layout, problems)       # last: a section its own check refused is left to it

    return problems


# Block types whose "distribution" param is sampled as a SimPy timeout
# (BaseProcess.sample_duration truncates a negative sample to 0 at run time).
_DURATION_BLOCK_TYPES = set(duration_types())   # from each SPEC.duration flag (E2)
# Distributions that can sample below 0 -- a duration warning is advisory, not
# a hard error, since a mean far enough above 0 rarely truncates in practice.
_UNBOUNDED_BELOW_DISTRIBUTIONS = {"Normal", "Cauchy", "JohnsonSU"}
