"""A plant as a timeline (PHASE7 7.11, D252 to D259).

A plant says "this key has this value at this time" (`live.Event`). A PLANT MAPPING, a
`*.plantmap.json`, says what each key asserts about a model: which block an item is in, how
many units of a resource are busy, what a level holds. `Mapper` turns the observations into
`TraceEvent`s of the engine's own kinds, and the one `Timeline` (ARCHITECTURE section 6,
rule 13) reduces them, so every view of a run shows the plant with no view code changed:

    mapping, problems = plant.load("line.plantmap.json")
    events, mapper = plant.replay(mapping, model, plant.read_log("line.jsonl")[0])
    Timeline(events).state_at(mapper.now)

* The mapper is STATE-BASED (D253): it holds what each key last asserted and emits the
  minimal events that take the timeline there, so an observation delivered twice emits
  nothing, and delivery at least once is harmless.
* What the plant did not name is SYNTHETIC and marked by construction (D254): an anonymous
  member of a queue has an id below -1, a busy or blocked unit is held by entity -1 from no
  block.
* A contradiction or a hole is a counted, coded Problem with a stated rule (D256), never a
  repair. Every bound has a ceiling in `LIMITS`; what is over one is dropped and counted.
* Nothing from a log is text in an output: an id becomes an integer of the mapper's own, and
  every name comes from the mapping, checked against the model. The one exception is an
  order's id (D482), which the plant, a record and the KPI frame all name the order by: it
  is kept only when it is a plain id.

A mapping and a log are data: they name no file, host or connection and select no code.
Stdlib and `nagasim.core` only.
"""
from __future__ import annotations

import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from nagasim.core import schema as model_schema, submodels
from nagasim.core.blocks.conveyor import geometry_of, occupied, typed_belts
from nagasim.core.initial_state_validation import OWN
from nagasim.core.movers import start_nodes
from nagasim.core.network import build_network
from nagasim.core.problems import Problem, problem
from nagasim.core.timeunits import UNITS, units_of
from nagasim.core.trace import DEFAULT_MAX_EVENTS, TraceEvent, TraceRecorder
from nagasim.core.utils import is_finite_number
from nagasim import netguard, readers
from nagasim.live import MAX_TEXT, SKEW_SECONDS, Feed, stamp
from nagasim.sources import ReadError

__all__ = ["FORMAT", "LIMITS", "KINDS", "STATES", "ORDER_FIELDS", "ORDER_STATES", "PlantError",
           "load", "check", "schema",
           "scaffold", "Mapper", "UNTYPED",
           "read_log", "write_log", "in_order", "replay", "Watch", "Recorder", "log_of", "main"]

FORMAT = 1
LIMITS = {
    "map_bytes": 2 ** 20,           # a mapping file
    "signals": 2000,                # signals of a mapping
    "entries": 10_000,              # entries of one table of a signal
    "log_bytes": 256 * 2 ** 20,     # a recorded log
    "line_bytes": 64 * 2 ** 10,     # one line of it
    "lines": 1_000_000,            # observations of it
    "events": DEFAULT_MAX_EVENTS,   # mapped events of a recording: the trace's own cap
    "entities": 100_000,            # entities known at once (`state.MAX_ENTITIES`)
    "keys": 100_000,                # keys a mapper remembers the last stamp of
    "left": 10_000,                 # items that left, remembered so that none comes back (#372)
    "count": 10_000,                # a queue length or a unit count
    "seconds": 100 * 365 * 86400,   # model time, from the epoch
    "attributes": 256,              # attributes an "at" signal reads (D459)
    "orders": 100_000,              # orders known at once (D481)
}
# as -> (the field naming what it speaks of, the other fields it may carry)
KINDS = {
    "state": ("resource", ("states",)),
    "capacity": ("resource", ()),
    "busy": ("resource", ()),
    "blocked": ("resource", ()),
    "job": ("resource", ()),
    "queue": ("block", ("type",)),
    "at": ("blocks", ("gone", "merged", "away", "type", "type_field", "types", "attributes",
                      "batch_field", "order_field")),
    # An order of the plant's book, one row a key (D481): no name of the model, so its
    # "target" is the table of the cells it reads.
    "order": ("fields", ("types", "sequences", "statuses")),
    "seen": ("block", ("leaves", "type")),
    "level": ("level", ("scale",)),
    "counter": ("block", ("rollover",)),
    # A vehicle of a fleet (D387): the node it last reported, and the item it carries.
    "vehicle": ("fleet", ("unit", "nodes")),
    "load": ("fleet", ("unit",)),
    # A cobot's pick or place running, since when it said so (D463); the segment a MOTION
    # block's job runs, since when (D464): what a robot controller publishes as its step.
    "tend": ("fleet", ("unit", "cycles")),
    "step": ("block", ()),
}
CYCLES = ("pick", "place", "idle")
# D481: what an order row says, and what its status may mean.
ORDER_FIELDS = ("type", "quantity", "done", "due", "priority", "release", "status")
ORDER_STATES = ("waiting", "held", "released", "done", "gone")
# D482: an order's id is the one plant text kept as text, so it must be a plain id.
_ORDER_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,63}")
STATES = ("busy", "idle", "blocked", "down", "up")
_UNITS_STATES = frozenset({"busy", "idle", "blocked"})     # the ones that hold or free a unit
UNTYPED = "Unknown"             # the type of an entity nothing gives one (as a trace writes it)
_SCALARS = (bool, int, float, str, type(None))
_COMMON = ("source", "key", "field", "as")
_HINT = "see the plant mapping page of the documentation, or start from `naga plant init`"


class PlantError(Exception):
    """A mapping that may not be used; `.problems` says why."""

    def __init__(self, problems):
        super().__init__("; ".join(p.message for p in problems))
        self.problems = list(problems)


def _text(value) -> str:
    """A value as the text a table of the mapping is keyed by: `true`, `false`, `null`, a
    whole number with no fraction (an enumeration read as 2.0 is 2)."""
    if isinstance(value, str):
        return value
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return json.dumps(value)


def flat_layout(layout) -> dict:
    """The model as a run sees it: migrated, every submodel instance expanded."""
    model = model_schema.load_layout(layout)
    return submodels.flatten(model) if submodels.has_submodels(model) else model


def layout_names(layout) -> dict:
    flat = flat_layout(layout)

    def of(section):
        return [str(r["name"]) for r in flat.get(section) or [] if r.get("name")]
    types = {str(e).upper() for e in of("entities")}
    types |= {str((b.get("params") or {}).get(key)).upper() for b in flat.get("blocks") or []
              for key in ("e_type", "batched_entity_type")          # #482
              if (b.get("params") or {}).get(key)}
    network = flat.get("network") if isinstance(flat.get("network"), dict) else {}
    assigned = {str(a.get("target"))[len("entity."):] for b in flat.get("blocks") or []
                if str(b.get("type", "")).upper() == "ASSIGN"
                for a in (b.get("params") or {}).get("assignments") or []
                if isinstance(a, dict) and str(a.get("target", "")).startswith("entity.")}
    return {"attributes": sorted(filter(_attribute, assigned))[:LIMITS["attributes"]],
            "motion": [str(b["name"]) for b in flat.get("blocks") or []
                       if str(b.get("type", "")).upper() == "MOTION" and b.get("name")],
            "arms": [str(f["name"]) for f in flat.get("fleets") or []
                     if f.get("name") and str(f.get("arm") or "").strip()],
            "block": of("blocks"), "resource": of("resources") + of("fleets"),
            "fleet": of("fleets"), "node": [str(n["name"]) for n in network.get("nodes") or []
                                            if isinstance(n, dict) and n.get("name")],
            "units": {str(f["name"]): len(f.get("units") or []) or _whole(f.get("count", 1))
                      for f in flat.get("fleets") or [] if f.get("name")},
            "level": of("levels"), "sequence": of("sequences"), "types": sorted(types),
            "unit": units_of(flat.get("simulation")).time}


# ---------------------------------------------------------------- the mapping file
def load(path) -> tuple:
    """(the mapping in the file *path*, or None; the problems of reading it). Bounded before
    it is parsed; what it holds is then judged by `check`."""
    try:
        if Path(path).stat().st_size > LIMITS["map_bytes"]:
            return None, [problem("E_PLANTMAP_SIZE", f"the mapping file is over "
                                  f"{LIMITS['map_bytes']} bytes", "/", hint=_HINT,
                                  fields={"case": "size"})]
        return json.loads(Path(path).read_text(encoding="utf-8")), []
    except (OSError, ValueError, RecursionError) as exc:
        return None, [problem("E_PLANTMAP_FORMAT", f"the mapping file cannot be read "
                              f"({type(exc).__name__})", "/", hint=_HINT,
                              fields={"case": "unread"})]


_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}")
_ROUTING = frozenset({"station", "sequence", "step"})
_CELLS = frozenset({"at", "type", "batch"})        # the scaffold's own cells of an "at" row


def _attribute(name) -> bool:
    """D459: an attribute a plant may set: a plain name the engine does not own."""
    return isinstance(name, str) and bool(_NAME.fullmatch(name)) and name not in OWN \
        and name not in _ROUTING


def _table(value, allowed=None) -> str | None:
    """Why *value* is not a table of text to text (None: it is one)."""
    if not isinstance(value, dict) or not all(isinstance(v, str) for v in value.values()):
        return "must be an object of text to text"
    if allowed is not None and not set(value.values()) <= set(allowed):
        return f"may only name {', '.join(allowed)}"
    return None


PLACEHOLDER_EPOCH = "1970-01-01T00:00:00+00:00"


def epoch_hint(mapping) -> list[Problem]:
    """One warning while the mapping's epoch is the placeholder `scaffold` writes. Kept out of
    `check` so a mapping with a placeholder epoch stays usable and `check` stays [] for it."""
    time = mapping.get("time") if isinstance(mapping, dict) else None
    if isinstance(time, dict) and time.get("epoch") == PLACEHOLDER_EPOCH:
        return [problem("W_PLANT_EPOCH", "mapping: time.epoch is still the 1970 placeholder; set "
                        "it to the plant's real start", "/time/epoch",
                        hint="edit time.epoch in the mapping")]
    return []


def check(mapping, layout=None) -> list[Problem]:
    """The problems of *mapping*; with *layout*, also against that model's names. [] when a
    `Mapper` may use it."""
    found: list[Problem] = []

    def bad(message, at="/", code="E_PLANTMAP_FORMAT", hint=_HINT, fields=None):
        found.append(problem(code, f"mapping: {message}", at, hint=hint, fields=fields))

    if not isinstance(mapping, dict) or mapping.get("format") != FORMAT:
        bad(f"this is not a plant mapping of format {FORMAT}", fields={"case": "unread"})
        return found
    for key in mapping.keys() - {"format", "description", "time", "signals"}:
        bad(f"unknown key '{str(key)[:80]}'", f"/{str(key)[:80]}", fields={"case": "mapping"})
    time = mapping.get("time")
    epoch = _instant(time["epoch"]) if isinstance(time, dict) \
        and isinstance(time.get("epoch"), str) else None
    if epoch is None or not 0 <= epoch <= _LAST_EPOCH:
        # Bounded: an instant outside what the platform's clock can name would make every
        # stamp of the timeline raise (Windows refuses a date before 1970).
        bad("time.epoch must be an ISO 8601 instant from 1970 to 2200: what model time 0 "
            "stands for", "/time/epoch", fields={"case": "mapping"})
        time = {}
    if time.get("unit", "minutes") not in UNITS:
        bad(f"time.unit must be one of {', '.join(UNITS)}", "/time/unit", fields={"case": "mapping"})
    if time.get("stamp", "source") not in ("source", "received"):
        bad("time.stamp must be \"source\" or \"received\"", "/time/stamp", fields={"case": "mapping"})
    for key in time.keys() - {"epoch", "unit", "stamp"}:
        bad(f"unknown key 'time.{str(key)[:80]}'", "/time", fields={"case": "mapping"})
    signals = mapping.get("signals", [])
    if not isinstance(signals, list):
        bad("signals must be a list", "/signals", fields={"case": "mapping"})
        return found
    if len(signals) > LIMITS["signals"]:
        bad(f"over the bound of {LIMITS['signals']} signals", "/signals", "E_PLANTMAP_SIZE",
            fields={"case": "signals"})
        return found
    names = layout_names(layout) if layout is not None else None
    drivers: dict[str, set] = {}        # resource -> what holds its units
    members: dict[str, set] = {}        # block -> how its content is told
    told: dict[str, int] = {}           # a thing only one signal may tell -> how many do
    for index, signal in enumerate(signals):
        at = f"/signals/{index}"
        kind = signal.get("as") if isinstance(signal, dict) else None
        if kind not in KINDS:
            bad(f"signal {index}: \"as\" must be one of {', '.join(KINDS)}", f"{at}/as", fields={"case": "signal", "index": index})
            continue
        target, extra = KINDS[kind]
        for key in signal.keys() - {*_COMMON, target, *extra}:
            bad(f"signal {index}: unknown key '{str(key)[:80]}' for \"{kind}\"", at, fields={"case": "signal", "index": index})
        key = signal.get("key")
        if not isinstance(key, str) or not key:
            bad(f"signal {index}: key must be a text", f"{at}/key", fields={"case": "signal", "index": index})
            continue
        if len(key.encode("utf-8", "replace")) > MAX_TEXT:
            bad(f"signal {index}: key is over {MAX_TEXT} bytes", f"{at}/key", "E_PLANTMAP_SIZE", fields={"case": "signal", "index": index})
            continue
        if key.count("{id}") != (kind in ("at", "order")) or key.count("*") > (kind == "job"):
            bad(f"signal {index}: an \"at\" or \"order\" key holds one {{id}}, a \"job\" key "
                f"may hold one *, and no other key holds either", f"{at}/key", fields={"case": "signal", "index": index})
        for name in ("source", "field", "type", "type_field", "batch_field", "order_field"):
            if name in signal and not (isinstance(signal[name], str) and signal[name]
                                       and len(signal[name]) <= 200):
                bad(f"signal {index}: {name} must be a text of at most 200 characters",
                    f"{at}/{name}", fields={"case": "signal", "index": index})
        tables = {"states": STATES, "blocks": None, "types": None, "nodes": None,
                  "attributes": None, "cycles": CYCLES, "fields": None, "sequences": None,
                  "statuses": ORDER_STATES}
        for name, allowed in tables.items():
            if name in signal or (name, kind) in (("states", "state"), ("blocks", "at"),
                                                  ("nodes", "vehicle"), ("cycles", "tend"),
                                                  ("fields", "order"), ("statuses", "order")):
                reason = _table(signal.get(name), allowed)
                bound = LIMITS["attributes" if name == "attributes" else "entries"]
                if reason:
                    bad(f"signal {index}: {name} {reason}", f"{at}/{name}", fields={"case": "signal", "index": index})
                elif len(signal[name]) > bound:
                    bad(f"signal {index}: {name} is over {bound} entries",
                        f"{at}/{name}", "E_PLANTMAP_SIZE", fields={"case": "signal", "index": index})
                elif name == "attributes" and not all(map(_attribute, signal[name].values())):
                    # D459: what the plant gives is a number the model reads; the routing
                    # and what the engine keeps on an entity are never the plant's (D458)
                    bad(f"signal {index}: attributes names an attribute that is not a name "
                        f"of at most 64 letters, digits and _, or that the engine owns",
                        f"{at}/attributes", fields={"case": "signal", "index": index})
                elif name == "fields" and not (set(signal[name]) <= set(ORDER_FIELDS)
                                               and "status" in signal[name]):
                    bad(f"signal {index}: fields names the cell of each of "
                        f"{', '.join(ORDER_FIELDS)}, status always", f"{at}/fields", fields={"case": "signal", "index": index})
        for name in ("gone", "merged", "away"):
            codes = signal.get(name, [])
            if not isinstance(codes, list) or len(codes) > LIMITS["entries"] or not all(
                    isinstance(c, (str, int, float, bool, type(None))) for c in codes):
                bad(f"signal {index}: {name} must be a list of values", f"{at}/{name}", fields={"case": "signal", "index": index})
        scale = signal.get("scale", 1.0)
        if not is_finite_number(scale) or scale == 0:
            bad(f"signal {index}: scale must be a number other than 0", f"{at}/scale", fields={"case": "signal", "index": index})
        roll = signal.get("rollover", 2)
        if isinstance(roll, bool) or not is_finite_number(roll) or roll < 2 or not float(roll).is_integer():
            bad(f"signal {index}: rollover must be a whole number of at least 2: the value "
                f"the counter returns to 0 at", f"{at}/rollover", fields={"case": "signal", "index": index})
        if "leaves" in signal and not isinstance(signal["leaves"], bool):
            bad(f"signal {index}: leaves must be true or false", f"{at}/leaves", fields={"case": "signal", "index": index})
        unit = signal.get("unit", 0 if kind in ("vehicle", "load", "tend") else None)
        if unit is not None and (isinstance(unit, bool) or not isinstance(unit, int)
                                 or not 0 <= unit < LIMITS["count"]):
            bad(f"signal {index}: unit must be the index of a vehicle of the fleet, from 0",
                f"{at}/unit", fields={"case": "signal", "index": index})
            continue
        if kind == "order":         # D481: the book; it names no block, only routings
            told["\"order\" book"] = told.get("\"order\" book", 0) + 1
            for sequence in (signal["sequences"].values()
                             if names is not None and isinstance(signal.get("sequences"), dict)
                             else ()):
                if sequence not in names["sequence"]:
                    bad(f"signal {index}: the model has no sequence '{sequence[:80]}'",
                        f"{at}/sequences", "E_PLANTMAP_NAME", "its sequences: "
                        f"{', '.join(sorted(names['sequence'])[:20]) or '(none)'}",
                        fields={"case": "missing", "index": index, "what": "sequence",
                                "name": sequence})
            continue
        # What it speaks of: one name, a table of them, or (seen) a way out.
        if kind == "at":
            named = list(signal["blocks"].values()) if isinstance(signal.get("blocks"), dict) else []
        elif kind == "seen" and signal.get("leaves"):
            named = []
        else:
            named = [signal.get(target)]
            if not isinstance(named[0], str) or not named[0]:
                bad(f"signal {index}: \"{kind}\" needs \"{target}\"", f"{at}/{target}", fields={"case": "signal", "index": index})
                continue
        group = "block" if target == "blocks" else target
        if names is not None:
            for name in named:
                if isinstance(name, str) and name not in names[group]:
                    bad(f"signal {index}: the model has no {group} '{name[:80]}'", f"{at}/{target}",
                        "E_PLANTMAP_NAME", f"its {group}s: "
                        f"{', '.join(sorted(names[group])[:20]) or '(none)'}",
                        fields={"case": "missing", "index": index, "what": group, "name": name})
            if group == "fleet" and named[0] in names["units"] and unit >= names["units"][named[0]]:
                bad(f"signal {index}: fleet '{named[0][:80]}' has no vehicle {unit}", f"{at}/unit",
                    "E_PLANTMAP_NAME", f"its vehicles are 0 to {names['units'][named[0]] - 1}",
                    fields={"case": "vehicle", "index": index, "name": named[0], "unit": unit})
            for node in (signal["nodes"].values() if isinstance(signal.get("nodes"), dict) else ()):
                if isinstance(node, str) and node not in names["node"]:
                    bad(f"signal {index}: the model's network has no node '{node[:80]}'",
                        f"{at}/nodes", "E_PLANTMAP_NAME",
                        f"its nodes: {', '.join(sorted(names['node'])[:20]) or '(none)'}",
                        fields={"case": "missing", "index": index, "what": "network node",
                                "name": node})
            if kind == "step" and named[0] in names["block"] and named[0] not in names["motion"]:
                bad(f"signal {index}: block '{named[0][:80]}' is no MOTION block, which a step "
                    f"belongs to", f"{at}/block", "E_PLANTMAP_NAME",
                    f"its MOTION blocks: {', '.join(sorted(names['motion'])[:20]) or '(none)'}",
                    fields={"case": "motion", "index": index, "name": named[0]})
        if kind in ("job", "busy", "blocked") or (
                kind == "state" and isinstance(signal.get("states"), dict)
                and _UNITS_STATES & set(signal["states"].values())):
            held = ("blocked",) if kind == "blocked" else ("busy",) if kind in ("job", "busy") \
                else ("busy", "blocked")
            for what in held:
                drivers.setdefault(f"{what} units of resource '{named[0]}'", set()).add(kind)
        if kind not in ("job", "at", "seen"):
            # Two keys for one count, state or level would undo each other's events at every
            # change; several jobs, and several ways to see an item, are what a plant has.
            what = f"\"{kind}\" of {group} '{named[0]}'" + ("" if unit is None else f" {unit}")
            told[what] = told.get(what, 0) + 1
        if group == "block" and kind not in ("counter", "step"):   # neither tells what is there
            for name in named:
                if isinstance(name, str):
                    members.setdefault(f"content of block '{name}'", set()).add(
                        "queue" if kind == "queue" else "identities")
    for what, kinds in sorted({**drivers, **members}.items()):
        if len(kinds) > 1:
            bad(f"the {what[:120]} are told twice, by {' and '.join(sorted(kinds))}", "/signals",
                "E_PLANTMAP_DOUBLE", "keep one: the engine does not choose between two reports")
    for what, signals_ in sorted(told.items()):
        if signals_ > 1:
            bad(f"the {what[:120]} is told by {signals_} signals", "/signals",
                "E_PLANTMAP_DOUBLE", "keep one: the engine does not choose between two reports")
    return found


def schema() -> dict:
    """The JSON Schema of a `*.plantmap.json`, for the reference. `check` is the judge: it
    also knows which fields go with which kind, and the model."""
    text = {"type": "string", "minLength": 1}
    table = {"type": "object", "additionalProperties": {"type": "string"}}
    values = {"type": "array", "items": {"type": ["string", "number", "boolean", "null"]}}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Naga plant mapping",
        "type": "object", "additionalProperties": False, "required": ["format", "time"],
        "properties": {
            "format": {"const": FORMAT},
            "description": {"type": "string"},
            "time": {
                "type": "object", "additionalProperties": False, "required": ["epoch"],
                "properties": {
                    "epoch": {"type": "string", "description": "ISO 8601 instant that model "
                              "time 0 stands for; with no offset it is UTC."},
                    "unit": {"enum": list(UNITS), "description": "The model's time unit "
                             "(default: the model's own)."},
                    "stamp": {"enum": ["source", "received"], "description": "Which stamp of "
                              "an observation is its time (default: the source's)."}}},
            "signals": {
                "type": "array", "maxItems": LIMITS["signals"],
                "items": {
                    "type": "object", "additionalProperties": False, "required": ["key", "as"],
                    "properties": {
                        "source": {**text, "description": "Only observations of this data source."},
                        "key": {**text, "description": "The observation's key. An \"at\" or "
                                "\"order\" key holds one {id}; a \"job\" key may hold one *."},
                        "field": {**text, "description": "The cell to read when the value is a row."},
                        "as": {"enum": list(KINDS), "description": "What the key asserts."},
                        "resource": {**text, "description": "A resource or a fleet of the model."},
                        "block": {**text, "description": "A block of the flattened model (\"step\": "
                                  "a MOTION block, whose value is the segment its job runs, "
                                  "from 0; null when idle)."},
                        "level": {**text, "description": "A level of the model."},
                        "fleet": {**text, "description": "\"vehicle\", \"load\", \"tend\": a "
                                  "fleet of the model."},
                        "unit": {"type": "integer", "minimum": 0, "description": "\"vehicle\", "
                                 "\"load\", \"tend\": which vehicle of the fleet, from 0 "
                                 "(default 0)."},
                        "cycles": {**table, "description": "\"tend\": plant value -> "
                                   + ", ".join(CYCLES) + "."},
                        "nodes": {**table, "description": "\"vehicle\": plant value -> the "
                                  "network node the vehicle is at."},
                        "states": {**table, "description": "Plant value -> "
                                   + ", ".join(STATES) + "."},
                        "blocks": {**table, "description": "Plant value -> block."},
                        "gone": {**values, "description": "Values that end the entity (a null always does)."},
                        "merged": {**values, "description": "Values that take it into a batch."},
                        "away": {**values, "description": "Values that say it is in no block for "
                                 "now, as a case between two activities of an event log."},
                        "type": {**text, "description": "The entity type of what this signal names."},
                        "type_field": {**text, "description": "The cell of a row that holds the product."},
                        "attributes": {**table, "maxProperties": LIMITS["attributes"],
                                       "description": "\"at\": cell of a row -> the entity "
                                       "attribute its number sets."},
                        "batch_field": {**text, "description": "\"at\": the cell of a merged "
                                        "member's row that holds the id of its batch."},
                        "types": {**table, "description": "Product -> entity type."},
                        "order_field": {**text, "description": "\"at\": the cell of a row that "
                                        "holds the id of the item's order."},
                        "fields": {**table, "description": "\"order\": "
                                   + ", ".join(ORDER_FIELDS) + " -> the cell of the order's "
                                   "row that holds it (status always)."},
                        "sequences": {**table, "description": "\"order\": product -> a "
                                      "sequence of the model."},
                        "statuses": {**table, "description": "\"order\": plant status -> "
                                     + ", ".join(ORDER_STATES) + "."},
                        "leaves": {"type": "boolean", "description": "\"seen\": the entity has left."},
                        "scale": {"type": "number", "description": "\"level\": model value = value * scale."},
                        "rollover": {"type": "integer", "minimum": 2, "description": "\"counter\": "
                                     "the value the plant's counter returns to 0 at."}}}}}}


def scaffold(layout, anonymous: bool = False, counters: bool = False) -> dict:
    """The mapping that names every block, resource and level of the model *layout* by its
    own name: a file to start from, and the mapping the exit check inverts (D257).
    *anonymous*: queue lengths and unit counts instead of identities and jobs. *counters*:
    also a running total of what left each block (D288)."""
    names = layout_names(layout)
    signals = []
    for name in names["resource"]:
        signals += [
            {"key": f"resource/{name}/down", "as": "state", "resource": name,
             "states": {"true": "down", "false": "up"}},
            {"key": f"resource/{name}/capacity", "as": "capacity", "resource": name},
            {"key": f"resource/{name}/blocked", "as": "blocked", "resource": name},
            {"key": f"resource/{name}/busy", "as": "busy", "resource": name} if anonymous
            else {"key": f"resource/{name}/job/*", "as": "job", "resource": name}]
    if anonymous:
        signals += [{"key": f"block/{name}/count", "as": "queue", "block": name}
                    for name in names["block"]]
    elif names["block"]:
        signals.append({"key": "entity/{id}", "field": "at", "as": "at",
                        "blocks": {name: name for name in names["block"]}, "merged": ["+"],
                        "batch_field": "batch",
                        "type_field": "type", "types": {name: name for name in names["types"]},
                        **({"attributes": {name: name for name in names["attributes"]
                                           if name not in _CELLS}}
                           if set(names["attributes"]) - _CELLS else {})})
    signals += [{"key": f"level/{name}", "as": "level", "level": name} for name in names["level"]]
    if not anonymous:       # D457: where each vehicle is and what it carries
        for fleet in names["fleet"]:
            for unit in range(names["units"].get(fleet, 0)):
                signals += [{"key": f"fleet/{fleet}/{unit}/node", "as": "vehicle", "fleet": fleet,
                             "unit": unit, "nodes": {node: node for node in names["node"]}},
                            {"key": f"fleet/{fleet}/{unit}/load", "as": "load", "fleet": fleet,
                             "unit": unit}]
                if fleet in names["arms"]:      # D463: the cobot's cycle
                    signals.append({"key": f"fleet/{fleet}/{unit}/cycle", "as": "tend",
                                    "fleet": fleet, "unit": unit,
                                    "cycles": {"pick": "pick", "place": "place"}})
        signals += [{"key": f"block/{name}/step", "as": "step", "block": name}   # D464
                    for name in names["motion"]]
    if counters:
        signals += [{"key": f"block/{name}/out", "as": "counter", "block": name}
                    for name in names["block"]]
    return {"format": FORMAT, "description": "Set time.epoch to the plant's real start; 1970 is a "
            "placeholder.", "time": {"epoch": PLACEHOLDER_EPOCH, "unit": names["unit"]},
            "signals": signals}


# ---------------------------------------------------------------- observations into events
_WHOLE = 2 ** 53        # the largest count a float holds exactly
_READING = ("value", "total", "since", "resets", "at")      # of a counter (`Mapper.readings`)


def _whole(value) -> int:
    """A model's own count as an int (0 when it is none: the model's validation says why)."""
    return int(value) if _count(value) is not None else 0


def _count(value) -> int | None:
    """A whole number of items or units within the bound, else None."""
    if is_finite_number(value) and float(value).is_integer() and 0 <= value <= LIMITS["count"]:
        return int(value)
    return None


def _fits(value) -> bool:
    return not isinstance(value, str) or len(value.encode("utf-8", "replace")) <= MAX_TEXT


_LAST_EPOCH = 7258118400.0          # 2200-01-01T00:00:00Z


def _instant(value) -> float | None:
    """Seconds since 1970 of a stamp as the feed reads one (`live.stamp`): a number, or ISO
    8601 text of a sane length. None for anything else, a date no clock can name included."""
    if isinstance(value, str) and len(value) > 64:
        return None
    try:
        seconds = stamp(value)
    except (OverflowError, OSError, ValueError):
        return None
    return seconds if seconds is not None and math.isfinite(seconds) else None  # a float


def _event(t, kind, entity=-1, e_type="", block="", target=None, **more) -> TraceEvent:
    return TraceEvent(t=t, kind=kind, entity_id=entity, e_type=e_type, block=block, target=target,
                      **more)


class _Entity:
    """A named entity: where it is, whether it is there or inside a batch, since when, and
    the block it was seen in before (`came`, D457)."""
    __slots__ = ("id", "block", "present", "e_type", "since", "order", "came", "entered",
                 "attributes", "batch", "order_id")

    def __init__(self, ident, block, e_type, since, order):
        self.id, self.block, self.present, self.e_type = ident, block, True, e_type
        self.since, self.order, self.came, self.entered = since, order, None, None
        self.attributes = self.batch = self.order_id = None


# code -> the reasons it reports, with how each reads
_REPORTED = {
    "W_PLANT_DROPPED": {
        "value": "a value its signal cannot read", "field": "a row without the signal's field",
        "type": "a key or a value that is not data", "oversize": "a text over 1024 bytes",
        "stale": "older than what its key already said", "time_range": "a time before the epoch "
        "or past the bound", "no_time": "no usable time", "keys": "over the bound of keys",
        "entities": "over the bound of entities", "orders": "over the bound of orders",
        "ceiling": "after the event ceiling",
        "forgotten": "the key longest silent was forgotten to make room (an old value of it "
        "would now read as new)"},
    "W_PLANT_TIME": {
        "no_stamp": "no source stamp, the receipt time was used", "ahead": "a source stamp "
        "ahead of its receipt, the receipt time was used", "late": "late, applied at the "
        "timeline's last instant"},
    "W_PLANT_SYNTHETIC": {"synthetic": "events for items and units the plant did not name"},
    "W_PLANT_CONTRADICTION": {
        "job_unseen": "a job for an entity seen nowhere: the resource is busy, nobody is in "
        "service", "retyped": "another type for a known entity: the first stands",
        "job_elsewhere": "a job for an entity in a block that does not seize that resource: "
        "shown as said, in service where it is", "over_capacity": "work started on a resource "
        "with no unit free: shown as said", "level_range": "a level outside its "
        "declared bounds: shown as said", "counter_back": "a counter that went backwards "
        "with no rollover declared: nothing was added and it counts on from the new value "
        "(its total is a lower bound)"},
}
_HINTS = {
    "W_PLANT_DROPPED": "check the mapping's tables against what the plant sends",
    "W_PLANT_TIME": "synchronise the clocks; a recorded log is sorted before it is mapped",
    "W_PLANT_SYNTHETIC": "map identities (\"at\", \"seen\", \"job\") where the plant has them",
    "W_PLANT_CONTRADICTION": "the plant says two things that do not agree",
}


class Mapper:
    """Observations in, `TraceEvent`s out, in time order (D253). One per timeline.

    *max_events*: stop after that many events (`truncated`), for a recording; a live
    timeline keeps no log and needs none."""

    def __init__(self, mapping, layout=None, *, max_events: int | None = None):
        refused = check(mapping, layout)
        if refused:
            raise PlantError(refused)
        time = mapping["time"]
        self._epoch = stamp(time["epoch"])
        unit = time.get("unit") or (layout_names(layout)["unit"] if layout is not None else "minutes")
        self._unit = float(UNITS[unit])
        self._received = time.get("stamp") == "received"
        # With a model: which blocks seize each resource (a set's members with it, a fleet
        # by its TRANSPORT), and each level's declared bounds. Without one, neither is judged.
        self._seizes: dict[str, set] = {}
        self._bounds: dict[str, tuple] = {}
        # D460: an accumulating belt's (cells, entry spacing in model time), the entry of the
        # last part on it, the parts with a cell and those waiting for one, first come first.
        # A part enters when it has a cell, at the latest a spacing after the part before it
        # (the belt's own rule), so a log of a run gives each part's entry.
        self._gaps: dict[str, tuple] = {}
        self._entered: dict[str, float] = {}
        self._cells: dict[str, list] = {}           # belt -> [parts with a cell, [waiting]]
        # D1576: a typed belt counts cells per part (`occupied`): its built belt, the gap the
        # last part to board leaves the next, what each part holds, the length the last out took
        self._typed: dict = {}
        self._next_gap: dict[str, float] = {}
        self._held: dict[tuple, int] = {}
        self._exit_occ: dict[str, float] = {}
        self._segments: dict[str, int] = {}         # MOTION block -> its segment count (a step's bound)
        network = None
        if layout is not None:
            flat = flat_layout(layout)
            units = units_of(flat.get("simulation"))
            try:
                network = build_network(flat.get("network"), units)
            except Exception:       # a broken network is the network section's own problem
                network = None
            for block in flat.get("blocks") or []:
                params = block.get("params") or {}
                geometry = geometry_of(params, units, network) if str(block.get(
                    "type", "")).upper() == "CONVEYOR" and params.get("accumulating", True) \
                    is not False else None
                if geometry is not None:
                    self._gaps[block.get("name")] = geometry[:2]
                if str(block.get("type", "")).upper() == "MOTION":
                    self._segments[block.get("name")] = len(params.get("segments") or ())
            self._typed = typed_belts(flat)
            for name, belt in self._typed.items():
                self._gaps[name] = (belt.capacity, 0.0)
            sets = {str(r.get("name")): r.get("members") or [] for r in flat.get("resource_sets") or []}
            for block in flat.get("blocks") or []:
                for key in ("resource_name", "fleet"):
                    target = (block.get("params") or {}).get(key)
                    for name in [target, *sets.get(target, ())] if target else ():
                        self._seizes.setdefault(name, set()).add(block.get("name"))
            for level in flat.get("levels") or []:
                self._bounds[level.get("name")] = tuple(
                    level.get(key) if is_finite_number(level.get(key)) else None for key in ("min", "capacity"))
        self._exact: dict[str, list] = {}
        self._patterns: list = []
        for signal in mapping.get("signals", []):
            key = signal["key"]
            if "{id}" in key or "*" in key:
                # Literal text around one capture: no pattern of the file's is ever compiled.
                text = re.escape(key).replace(re.escape("{id}"), "(.+)").replace(re.escape("*"), ".*")
                self._patterns.append((re.compile(text, re.DOTALL), signal))
            else:
                self._exact.setdefault(key, []).append(signal)
        self._max = max_events
        self.now = 0.0
        self.truncated = False
        self.ids: dict[str, int] = {}               # plant id -> the entity id the events carry
        self._entities: dict[int, _Entity] = {}
        self._anonymous: dict[str, list] = {}       # block -> ids, oldest first
        self._anonymous_type: dict[str, str] = {}
        self._alive = 0                             # anonymous entities
        self._next, self._next_anonymous, self._order = 1, -2, 0
        self._said: dict[tuple, tuple] = {}         # (source, key) -> (its last time, value)
        self._left: dict[tuple, float] = {}         # (source, key) of an item that left -> when
        self._jobs: dict[tuple, tuple] = {}         # (source, key) -> (resource, entity id)
        self._working: dict[str, int] = {}          # resource -> the jobs it holds
        self._merged: dict[int, str] = {}           # entities inside a batch, oldest first
        self._exits: dict[str, float] = {}          # block -> when an item last left it (D460)
        self._units = {"busy": {}, "blocked": {}}   # resource -> units nobody names
        self._down: dict[str, bool] = {}
        self._capacity: dict[str, float] = {}
        self._vehicles: dict[tuple, list] = {}      # (fleet, unit) -> [node, the entity it carries]
        self._cycles: dict[tuple, tuple] = {}       # (fleet, unit) -> (pick or place, since)
        self._steps: dict[str, tuple] = {}          # MOTION block -> (segment, since)
        # D481: order id -> what its row last said, first seen first; None: no order signal
        self._orders: dict[str, dict] | None = {} if any(
            s.get("as") == "order" for s in mapping.get("signals", [])) else None
        self._levels: dict[str, tuple] = {}         # level -> (time, value) last said
        self._assumed: set = set()                  # (fleet, unit) at its start node, unreported
        if layout is not None and network is not None:
            # #2118 (D1675): a vehicle the mapping observes stands where a run has it at time
            # 0 until it reports a node, said as assumed; one the mapping does not observe
            # stays unknown.
            homes = {spec.get("name"): start_nodes(spec, network.nodes)
                     for spec in flat.get("fleets") or []}
            for signal in mapping.get("signals", []):
                home = homes.get(signal["fleet"], []) if signal.get("as") == "vehicle" else []
                if 0 <= signal.get("unit", 0) < len(home) and home[signal.get("unit", 0)]:
                    self._vehicles.setdefault((signal["fleet"], signal.get("unit", 0)),
                                              [home[signal.get("unit", 0)], None])
                    self._assumed.add((signal["fleet"], signal.get("unit", 0)))
        # block -> [last value, total, since, resets, when it last spoke]
        self._counters: dict[str, list] = {}
        self._carried: dict[str, list] = {}         # the same, of a mapper before this one
        self._carry_age = 0.0
        self._counted = {s["block"] for s in mapping.get("signals", []) if s.get("as") == "counter"}
        self._counts: dict[str, int] = {}
        self._holes: list = []                      # the first 1000, for a report
        self._hole_totals = [0, 0, 0]               # holes, events lost, breaks: exact
        self._emitted = self._observed = 0

    # ------------------------------------------------------------ in
    def feed(self, observations) -> list:
        """The events these observations make, in time order: ready for `Timeline.append`.
        An observation is a `live.Event` or its dict; a `{"lost": n}` or `{"gap": true}`
        dict is a hole of the log."""
        out: list = []
        for observation in observations:
            if isinstance(observation, dict) and "key" not in observation:
                self.hole(observation.get("lost", 0), bool(observation.get("gap")))
                continue
            self._observed += 1
            self._one(*_fields(observation), out)
        self._emitted += len(out)
        return out

    def hole(self, lost=0, gap: bool = False) -> None:
        """The feed dropped *lost* events, or its stream broke (*gap*): recorded with the
        time it happened at. The next assertions put the timeline right again; an entity
        whose leaving was missed stays until it is seen again."""
        lost = int(lost) if is_finite_number(lost) and lost > 0 else 0
        if lost or gap:
            for index, more in enumerate((1, lost, bool(gap))):
                self._hole_totals[index] += more
            if len(self._holes) < 1000:
                self._holes.append((self.now, lost, bool(gap)))

    def _drop(self, reason: str) -> None:
        self._counts[reason] = self._counts.get(reason, 0) + 1

    def _full(self, out) -> bool:
        """Whether the event ceiling is reached, here and now: a single queue length may
        ask for thousands of events."""
        if self._max is None or self._emitted + len(out) < self._max:
            return False
        self.truncated = True
        self._drop("ceiling")
        return True

    def _over(self, resource) -> None:
        """A unit started work on a resource with none free: shown as said, counted. Asked
        only when work starts: a capacity that falls under the units still busy is a shift
        ending while jobs finish, which a correct plant and a correct run both do."""
        capacity = self._capacity.get(resource)
        if capacity is not None and capacity < self._units["busy"].get(resource, 0) \
                + self._working.get(resource, 0):
            self._drop("over_capacity")

    def at(self, seconds: float) -> float:
        """The model time of an instant given in seconds since 1970."""
        return (seconds - self._epoch) / self._unit

    def seconds(self, source_time, received) -> tuple:
        """(the instant an observation stands for, in seconds since 1970, or None; why it
        is not the source's own stamp, or None). D255."""
        source_time, received = _instant(source_time), _instant(received)
        if self._received:
            return received, None
        if source_time is None:
            return received, "no_stamp"
        if received is not None and source_time > received + SKEW_SECONDS:
            return received, "ahead"
        return source_time, None

    def _one(self, source, key, value, source_time, received, out) -> None:
        if self._full(out):
            return None
        row = isinstance(value, dict)
        if not isinstance(key, str) or not key or not (
                isinstance(value, _SCALARS) if not row else all(
                    isinstance(k, str) and isinstance(v, _SCALARS) for k, v in value.items())):
            return self._drop("type")
        if not _fits(key) or not all(_fits(v) for v in (value.values() if row else (value,))):
            return self._drop("oversize")
        signals = [(s, None) for s in self._exact.get(key, ())]
        for pattern, signal in self._patterns:
            match = pattern.fullmatch(key)
            if match:
                signals.append((signal, match.group(1) if match.groups() else None))
        signals = [(s, ident) for s, ident in signals if s.get("source", source) == source]
        if not signals:
            return self._drop("unread")
        seconds, why = self.seconds(source_time, received)
        if why:
            self._drop(why)
        if seconds is None:
            return self._drop("no_time")
        t = (seconds - self._epoch) / self._unit
        if not 0 <= t <= LIMITS["seconds"] / self._unit:
            return self._drop("time_range")
        said = self._said.pop((source, key), None)
        if said is None and t <= self._left.get((source, key), -math.inf):
            # What an item said before it left, delivered again (#372): not a new item.
            return self._drop("stale" if t < self._left[(source, key)] else "duplicate")
        if said is not None and (t < said[0] or said == (t, value)):
            # Older than what the key already said, or the same thing again (at least once).
            self._said[(source, key)] = said
            return self._drop("stale" if t < said[0] else "duplicate")
        if said is None and len(self._said) >= LIMITS["keys"]:
            # A watch runs for weeks: the key longest silent makes room, counted. What it
            # holds in the timeline stays; only "is this older than what it said" is lost.
            del self._said[next(iter(self._said))]
            self._drop("forgotten")
        self._said[(source, key)] = (t, value)      # last said, last in the table
        if t < self.now:
            self._drop("late")
            t = self.now
        self.now = t
        for signal, ident in signals:
            if value is None or signal["as"] == "order" or not ("field" in signal or row):
                cell = value                # an order reads its whole row (D481)
            elif row and signal.get("field") in value:
                cell = value[signal["field"]]
            else:
                self._drop("field")
                continue
            getattr(self, "_as_" + signal["as"])(signal, (source, key), ident, cell, value, t, out)

    # ------------------------------------------------------------ resources
    def _hold(self, out, t, resource, which, units) -> None:
        """*units* of *resource* are busy or blocked with nobody named (D254)."""
        held = self._units[which].get(resource, 0)
        step = 1 if units > held else -1
        while held != units and not self._full(out):
            if which == "busy":
                out.append(_event(t, "entity_seized" if step > 0 else "entity_released",
                                  target=resource))
            else:
                out.append(_event(t, "resource_state", resource=resource, state="blocked",
                                  value=1.0 if step > 0 else 0.0))
            held += step
            self._drop("synthetic")
        self._units[which][resource] = held         # what was told, also when cut short
        if which == "busy" and step > 0:
            self._over(resource)

    def _as_state(self, signal, _key, _ident, cell, _row, t, out) -> None:
        state, resource = signal["states"].get(_text(cell)), signal["resource"]
        if state is None:
            return self._drop("value")
        if (state == "down") != self._down.get(resource, False):
            self._down[resource] = state == "down"
            out.append(_event(t, "resource_state", resource=resource, state=state if
                              state == "down" else "up", value=1.0 if state == "down" else 0.0))
        if state == "busy":
            self._hold(out, t, resource, "busy", max(1, self._units["busy"].get(resource, 0)))
        if state == "blocked":
            self._hold(out, t, resource, "blocked", max(1, self._units["blocked"].get(resource, 0)))
        if state == "idle":
            self._hold(out, t, resource, "busy", 0)
        if state in ("busy", "idle"):
            self._hold(out, t, resource, "blocked", 0)

    def _as_capacity(self, signal, _key, _ident, cell, _row, t, out) -> None:
        if not is_finite_number(cell) or not 0 <= cell <= LIMITS["count"]:
            return self._drop("value")
        if self._capacity.get(signal["resource"]) != cell:
            self._capacity[signal["resource"]] = cell
            out.append(_event(t, "resource_state", resource=signal["resource"], state="capacity",
                              value=float(cell)))

    def _as_busy(self, signal, _key, _ident, cell, _row, t, out) -> None:
        units = _count(cell)
        if units is None:
            return self._drop("value")
        self._hold(out, t, signal["resource"], signal["as"], units)

    _as_blocked = _as_busy

    def _as_job(self, signal, key, _ident, cell, _row, t, out) -> None:
        resource, held = signal["resource"], self._jobs.get(key)
        if cell is None or cell == "":
            entity = None
        elif isinstance(cell, bool) or isinstance(cell, float) and not cell.is_integer():
            return self._drop("value")
        else:
            entity = self.ids.get(_text(cell), -1)
            if entity == -1 and (held is None or held[1] != -1):
                self._drop("job_unseen")
        if (held[1] if held else None) == entity:
            return None                 # the same job, or an idle position saying so again
        if held is None and len(self._jobs) >= LIMITS["keys"]:
            return self._drop("keys")   # a held job is state: none is evicted for a new one
        for kind, who in (("entity_released", held[1] if held else None), ("entity_seized", entity)):
            if who is not None:
                known = self._entities.get(who)
                out.append(_event(t, kind, who, known.e_type if known else "",
                                  known.block if known and known.present else "", resource))
        if held is not None:
            self._working[resource] -= 1
            del self._jobs[key]
        if entity is not None:
            self._jobs[key] = (resource, entity)
            self._working[resource] = self._working.get(resource, 0) + 1
            known = self._entities.get(entity)
            if known is not None and known.present and resource in self._seizes \
                    and known.block not in self._seizes[resource]:
                self._drop("job_elsewhere")
            self._over(resource)

    # ------------------------------------------------------------ entities
    def _as_queue(self, signal, _key, _ident, cell, _row, t, out) -> None:
        length, block = _count(cell), signal["block"]
        if length is None:
            return self._drop("value")
        members = self._anonymous.setdefault(block, [])
        e_type = self._anonymous_type[block] = signal.get("type", UNTYPED)
        while len(members) > length and not self._full(out):
            out.append(_event(t, "entity_disposed", members.pop(0), e_type, block))
            self._alive -= 1
            self._drop("synthetic")
        while len(members) < length and not self._full(out):
            if len(self.ids) + self._alive >= LIMITS["entities"]:
                return self._drop("entities")
            members.append(self._next_anonymous)
            out.append(_event(t, "entity_created", self._next_anonymous, e_type, block))
            self._next_anonymous -= 1
            self._alive += 1
            self._drop("synthetic")

    def _as_at(self, signal, key, ident, cell, row, t, out) -> None:
        code = _text(cell)
        if cell is None or code in map(_text, signal.get("gone", ())):
            # Its key is forgotten with it: a plant makes new ids for ever, and the table of
            # keys must not fill with the dead. The newest of the dead keep the time they
            # left at, so that an old value delivered again is still old (#372).
            said = self._said.pop(key, None)
            if said is not None:
                self._left.pop(key, None)
                self._left[key] = said[0]
                if len(self._left) > LIMITS["left"]:
                    del self._left[next(iter(self._left))]
            return self._gone(ident, t, out)
        entity = self._entities.get(self.ids.get(ident, 0))
        if code in map(_text, signal.get("merged", ())):
            if entity is not None and entity.present:
                self._leave(entity, t)      # a belt's cell is free for the part waiting for one
                entity.present = False
                self._merged[entity.id] = ident
                out.append(_event(t, "entity_absorbed", entity.id, entity.e_type, entity.block))
                # D461: the batch it went into, by the id the plant gives that batch
                batch = row.get(signal["batch_field"]) if "batch_field" in signal \
                    and isinstance(row, dict) else None
                if isinstance(batch, bool) or isinstance(batch, float) and not batch.is_integer():
                    self._drop("value")
                elif batch is not None and batch != "":
                    entity.batch = _text(batch)
                self._attributes(signal, entity, row)
            return None
        if code in map(_text, signal.get("away", ())):
            # D2113: in no block for now (a case between two activities of an event log): it
            # leaves for no block, which the timeline draws as no trip; not gone, not merged.
            if entity is not None and entity.present:
                self._leave(entity, t)
                entity.present = False
                entity.batch = None
                out.append(_event(t, "entity_moved", entity.id, entity.e_type, entity.block, ""))
            return None
        block = signal["blocks"].get(code)
        if block is None:
            return self._drop("value")
        product = row.get(signal.get("type_field")) if isinstance(row, dict) else None
        e_type = signal.get("types", {}).get(_text(product)) if product is not None else None
        self._place(ident, block, e_type or signal.get("type"), t, out)
        entity = self._entities.get(self.ids.get(ident, 0))
        self._attributes(signal, entity, row)
        if entity is not None and isinstance(row, dict) and signal.get("order_field") in row:
            # D483: the order it is a job of, by the order's own id (D482)
            of = row[signal["order_field"]]
            if isinstance(of, str) and _ORDER_ID.fullmatch(of):
                entity.order_id = of
            elif of not in (None, ""):
                self._drop("value")

    def _attributes(self, signal, entity, row) -> None:
        """D459: the numbers a row gives the attributes its signal names; anything else in
        such a cell is no value of it."""
        if entity is None or not isinstance(row, dict) or not signal.get("attributes"):
            return
        for cell, name in signal["attributes"].items():
            if cell not in row:
                continue
            if not is_finite_number(row[cell]):
                self._drop("value")
                continue
            if entity.attributes is None:
                entity.attributes = {}
            entity.attributes[name] = row[cell]

    def _as_seen(self, signal, _key, _ident, cell, _row, t, out) -> None:
        if cell is None or cell == "":
            return None                 # nobody at the reader: says nothing of who was
        if isinstance(cell, bool) or isinstance(cell, float) and not cell.is_integer():
            return self._drop("value")
        if signal.get("leaves"):
            return self._gone(_text(cell), t, out)
        self._place(_text(cell), signal["block"], signal.get("type"), t, out)

    def _place(self, ident, block, e_type, t, out) -> None:
        """Entity *ident* is in *block*: created there when it is new, moved when it was
        elsewhere, nothing when it is known to be there."""
        entity = self._entities.get(self.ids.get(ident, 0))
        self._order += 1
        if entity is None:
            if len(self.ids) + self._alive >= LIMITS["entities"] and self._merged:
                # A part taken into a batch and never heard of again makes room, oldest first.
                self._entities.pop(self.ids.pop(self._merged.pop(next(iter(self._merged))), 0), None)
            if len(self.ids) + self._alive >= LIMITS["entities"]:
                return self._drop("entities")
            entity = _Entity(self._next, block, e_type or UNTYPED, t, self._order)
            self.ids[ident] = self._next
            self._entities[self._next] = entity
            self._next += 1
            self._enter(entity, block, t)
            out.append(_event(t, "entity_created", entity.id, entity.e_type, block))
            return None
        if e_type and e_type != entity.e_type:
            self._drop("retyped")
        if entity.present and entity.block == block:
            return None
        # Back out of a batch it comes from no block: a move from the block it is in would
        # read as one inside an instance, which the timeline does not show.
        out.append(_event(t, "entity_moved", entity.id, entity.e_type,
                          entity.block if entity.present else "", block))
        if entity.present:
            self._leave(entity, t)
        entity.came = entity.block if entity.present else None
        entity.block, entity.present, entity.since, entity.order = block, True, t, self._order
        entity.batch = None
        self._merged.pop(entity.id, None)
        self._enter(entity, block, t)

    def _enter(self, entity, block, t) -> None:
        """D460: a part first seen at a belt takes a cell, or waits for one."""
        entity.entered = None
        if block in self._gaps:
            cells = self._cells.setdefault(block, [0, []])
            if not cells[1] and self._fits(entity, block, cells):
                self._board(entity, block, t)
            elif len(cells[1]) < LIMITS["entities"]:
                cells[1].append(entity)

    def _fits(self, entity, block, cells) -> bool:
        """A cell for *entity* now: one on an untyped belt, its own cells on a typed one
        (D1576). A part waits whole, first come first: the caller asks only with nobody
        before it waiting."""
        belt = self._typed.get(block)
        if belt is None:
            return cells[0] < self._gaps[block][0]
        return cells[0] + occupied(belt, entity.e_type)[0] <= belt.capacity

    def _board(self, entity, block, t) -> None:
        last, belt = self._entered.get(block), self._typed.get(block)
        held = 1 if belt is None else occupied(belt, entity.e_type)[0]
        self._held[block, entity.id] = held
        self._cells[block][0] += held
        gap = self._next_gap.get(block, self._gaps[block][1])
        entity.entered = self._entered[block] = t if last is None else max(t, last + gap)
        if belt is not None:        # the next boards once this one's own length is on
            self._next_gap[block] = occupied(belt, entity.e_type)[1] / belt.speed

    def _leave(self, entity, t) -> None:
        """*entity* left the block it was in: a belt's cell goes to the part waiting longest."""
        block = entity.block
        cells = self._cells.get(block)
        if cells is None:
            self._exits[block] = t
            return
        if entity in cells[1]:
            cells[1].remove(entity)        # it never boarded: nothing left the belt's end (M3)
            return
        self._exits[block] = t
        cells[0] = max(cells[0] - self._held.pop((block, entity.id), 1), 0)
        belt = self._typed.get(block)
        if belt is not None:
            self._exit_occ[block] = occupied(belt, entity.e_type)[1]
        while cells[1] and self._fits(cells[1][0], block, cells):
            self._board(cells[1].pop(0), block, t)

    def _gone(self, ident, t, out) -> None:
        entity = self._entities.pop(self.ids.pop(ident, 0), None)
        if entity is not None:
            self._merged.pop(entity.id, None)
        if entity is not None and entity.present:
            self._leave(entity, t)
            out.append(_event(t, "entity_disposed", entity.id, entity.e_type, entity.block))

    # ------------------------------------------------------------ vehicles (D387)
    def _as_vehicle(self, signal, _key, _ident, cell, _row, t, out) -> None:
        """Where a vehicle is: the node it last reported. Its progress along a segment,
        its battery and what it is on its way to are not observed."""
        node, which = signal["nodes"].get(_text(cell)), (signal["fleet"], signal.get("unit", 0))
        if node is None:
            return self._drop("value")
        seen = self._vehicles.setdefault(which, [None, None])
        assumed = which in self._assumed            # an assumption is no observation (D1675)
        self._assumed.discard(which)
        if seen[0] != node or assumed:
            seen[0] = node
            out.append(_event(t, "mover_moved", which[1], target=which[0], resource=which[0],
                              state="idle" if seen[1] is None else "loaded", path=(node,)))

    def _as_load(self, signal, _key, _ident, cell, _row, _t, _out) -> None:
        """The item a vehicle carries, by the id its `at` or `seen` signal gave it; none
        when the value is null or empty. An item seen nowhere is a load all the same."""
        if isinstance(cell, bool) or isinstance(cell, float) and not cell.is_integer():
            return self._drop("value")
        entity = None if cell is None or cell == "" else self.ids.get(_text(cell), -1)
        if entity == -1:
            self._drop("job_unseen")
        self._vehicles.setdefault((signal["fleet"], signal.get("unit", 0)), [None, None])[1] = entity

    def _as_tend(self, signal, _key, _ident, cell, _row, t, _out) -> None:
        """A cobot's pick or place, since when it was first said (D463): a state asserted
        again is not a new cycle. Null, empty or "idle": none runs."""
        what = "idle" if cell is None or cell == "" else signal["cycles"].get(_text(cell))
        if what is None:
            return self._drop("value")
        which, held = (signal["fleet"], signal.get("unit", 0)), self._cycles.get(
            (signal["fleet"], signal.get("unit", 0)))
        if what == "idle":
            self._cycles.pop(which, None)
        elif held is None or held[0] != what:
            self._cycles[which] = (what, t)

    def _as_step(self, signal, _key, _ident, cell, _row, t, _out) -> None:
        """The segment a MOTION block's job runs, from 0, since when it was first said
        (D464); null or empty: idle."""
        if cell is None or cell == "":
            self._steps.pop(signal["block"], None)
            return None
        step = _count(cell)
        # Out of the block's segments (when the model is known): no step, so the job runs
        # afresh (D464) rather than `start` refusing the whole forecast for one bad word.
        if step is None or step >= self._segments.get(signal["block"], LIMITS["count"] + 1):
            return self._drop("value")
        held = self._steps.get(signal["block"])
        if held is None or held[0] != step:
            self._steps[signal["block"]] = (step, t)

    # ------------------------------------------------------------ levels
    # ------------------------------------------------------------ orders (D481)
    def _as_order(self, signal, _key, ident, row, _row, t, _out) -> None:
        """An order of the plant's book, as its row says now: the whole row is read, or the
        order is not (an order is never half read). A row gone, or a status that means
        gone, forgets it. No event: an order is no item; its jobs are (D483)."""
        if row is None:
            self._orders.pop(ident, None)
            return None
        fields = signal["fields"]

        def cell(name):
            value = row.get(fields[name]) if name in fields else None
            return None if value == "" else value
        status = signal["statuses"].get(_text(cell("status"))) if isinstance(row, dict) else None
        if status is None or not isinstance(ident, str) or not _ORDER_ID.fullmatch(ident):
            return self._drop("value")
        if status == "gone":
            self._orders.pop(ident, None)
            return None
        said = {"status": status, "quantity": 1, "done": 0}
        for name, least in (("quantity", 1), ("done", 0)):
            if cell(name) is not None:
                said[name] = _count(cell(name))
                if said[name] is None or said[name] < least:
                    return self._drop("value")
        for name in ("due", "release"):
            if cell(name) is not None:
                seconds = _instant(cell(name))
                moment = None if seconds is None else self.at(seconds)
                if moment is None or not 0 <= moment <= LIMITS["seconds"] / self._unit:
                    return self._drop("value")
                said[name] = moment
        if cell("priority") is not None:
            if not is_finite_number(cell("priority")):
                return self._drop("value")
            said["priority"] = cell("priority")
        product = cell("type")
        if product is not None:
            said["e_type"] = signal.get("types", {}).get(_text(product))
            said["sequence"] = signal.get("sequences", {}).get(_text(product))
            if "types" in signal and said["e_type"] is None:
                return self._drop("value")
        before = self._orders.get(ident)
        if before is None and len(self._orders) >= LIMITS["orders"]:
            return self._drop("orders")
        # since when it has had this status, and when the plant last said more were done
        said["since"] = before["since"] if before and before["status"] == status else t
        said["done_at"] = (before["done_at"] if before and before["done"] >= said["done"]
                           else t) if said["done"] else None
        self._orders[ident] = said
        return None

    def _as_level(self, signal, _key, _ident, cell, _row, t, out) -> None:
        if not is_finite_number(cell):
            return self._drop("value")
        said = (t, cell * signal.get("scale", 1.0))
        if self._levels.get(signal["level"]) != said:
            self._levels[signal["level"]] = said
            low, high = self._bounds.get(signal["level"], (None, None))
            if (low is not None and said[1] < low) or (high is not None and said[1] > high):
                self._drop("level_range")
            out.append(_event(t, "level_changed", resource=signal["level"], value=float(said[1])))

    # ------------------------------------------------------------ counters
    def _as_counter(self, signal, _key, _ident, cell, _row, t, _out) -> None:
        """The plant's running total of what left a block (D288, D289). The first value is
        a baseline; an increase adds; a decrease wraps with `rollover` and is otherwise a
        restart that adds nothing. No event: a count is not an item."""
        if not is_finite_number(cell) or not 0 <= cell <= _WHOLE or not float(cell).is_integer():
            return self._drop("value")      # no count, or one no float holds exactly (#373)
        held = self._counters.get(signal["block"])
        if held is None:
            # The count of a mapper before this one goes on (`carry`) when this is its next
            # reading: not an earlier one (this mapper is told the past itself and counts
            # it) and not one later than the stated age. Judged once, at the first value.
            before = self._carried.pop(signal["block"], None)
            held = self._counters[signal["block"]] = (before if before is not None
                    and before[4] <= t <= before[4] + self._carry_age else [cell, 0, t, 0, t])
        step, roll = cell - held[0], signal.get("rollover")
        if step < 0 and roll and max(cell, held[0]) < roll:
            step += roll
        elif step < 0:
            step, held[3] = 0, held[3] + 1
            self._drop("counter_back")
        held[0], held[1], held[4] = cell, held[1] + int(step), t

    def carry(self, readings, max_age: float) -> None:
        """Go on from the counts of a mapper before this one (a twin started again, D378).
        *readings* is what its `readings()` gave and is read back from a file: an entry
        that is not a sound reading of a counted block is no reading. A count goes on only
        if its counter next speaks within *max_age* (model time) of what is carried; a
        value under the carried one is then a reset, or a declared rollover, as within
        one mapper. A reset that has counted past the carried value again cannot be told
        from an increase, as between any two readings."""
        self._carry_age = float(max_age) if is_finite_number(max_age) and max_age > 0 else 0.0
        self._carried = {}
        for block in self._counted.intersection(readings if isinstance(readings, dict) else ()):
            said = readings[block]
            row = [said.get(key) for key in _READING] if isinstance(said, dict) else [None]
            if all(is_finite_number(v) for v in row) and row[2] <= row[4] and all(
                    0 <= row[i] <= _WHOLE and float(row[i]).is_integer() for i in (0, 1, 3)):
                self._carried[block] = [int(row[0]), int(row[1]), float(row[2]), int(row[3]),
                                        float(row[4])]

    def readings(self) -> dict:
        """block -> the last raw reading of its counter and the count it stands in:
        `value`, `total`, `since`, `resets` and `at`, the model time the counter last
        spoke at. What `carry` takes. A carried count whose counter has not spoken yet is
        still given, so a quiet counter is not lost by one mapper that never heard it."""
        return {block: dict(zip(_READING, held))
                for block, held in sorted({**self._carried, **self._counters}.items())}

    def counters(self) -> dict:
        """block -> what its counter has counted since this mapper first saw it: `total`,
        `since` (model time) and `resets` (times it went back and the total lost count)."""
        return {block: {"total": held[1], "since": held[2], "resets": held[3]}
                for block, held in sorted(self._counters.items())}

    # ------------------------------------------------------------ out
    def snapshot(self) -> dict:
        """What the plant looks like now, as plain data: what this mapper has told the
        timeline, under the FLATTENED model's names (a timeline viewed from the top shows an
        asset, not the block inside it). `state.from_plant` makes a state document of it."""
        units = self._units["busy"]
        busy = {name: units.get(name, 0) + self._working.get(name, 0)
                for name in {*units, *self._working}}
        holds: dict[int, list] = {}
        for resource, entity in self._jobs.values():
            holds.setdefault(entity, []).append(resource)
        present = sorted((e for e in self._entities.values() if e.present), key=lambda e: e.order)
        def typed(e_type):
            return None if e_type in (UNTYPED, "", None) else e_type
        riding = {entity: [fleet, unit] for (fleet, unit), (_node, entity)
                  in self._vehicles.items() if entity is not None}
        members: dict[int, list] = {}       # D461: a batch's members, in the order merged
        for entity in map(self._entities.get, self._merged):
            batch = self.ids.get(entity.batch) if entity is not None and entity.batch else None
            if batch is not None:
                members.setdefault(batch, []).append({
                    "e_type": typed(entity.e_type), "holds": holds.get(entity.id, []),
                    **({"attributes": dict(entity.attributes)} if entity.attributes else {})})
        entities = [{"block": e.block, "e_type": typed(e.e_type),
                     "since": e.since, "holds": holds.get(e.id, []), "came": e.came,
                     **({"on": riding[e.id]} if e.id in riding else {}),
                     **({"entered": e.entered} if e.entered is not None else {}),
                     **({"attributes": dict(e.attributes)} if e.attributes else {}),
                     **({"members": members[e.id]} if e.id in members else {}),
                     **({"order": e.order_id} if e.order_id is not None else {})}
                    for e in present]
        vehicles: dict = {}
        for fleet, unit in sorted({*self._vehicles, *self._cycles}):
            node, entity = self._vehicles.get((fleet, unit), (None, None))
            # `load`: True with an item on it; "unseen" when that item is nowhere to be found
            vehicles.setdefault(fleet, []).append({
                "unit": unit, "node": node, **({"assumed": True} if (fleet, unit) in self._assumed
                                               else {}),
                "load": entity is not None and (
                    True if entity in self._entities and self._entities[entity].present
                    else "unseen"),
                **({"cycle": list(self._cycles[fleet, unit])} if (fleet, unit) in self._cycles
                   else {})})
        entities += [{"block": block, "e_type": typed(self._anonymous_type.get(block)),
                      "since": None, "holds": [], "came": None}
                     for block, members in self._anonymous.items() for _ in members]
        return {"at": self.now, "stamp": self.stamp(), "entities": entities,
                # `units`: the part of `busy` nobody is named for (a count, not a job).
                "resources": {name: {"busy": busy.get(name, 0), "units": units.get(name, 0),
                                     "down": self._down.get(name, False)}
                              for name in sorted({*busy, *self._down, *self._capacity})},
                "levels": {name: said[1] for name, said in self._levels.items()},
                "vehicles": vehicles, "exits": dict(self._exits),
                "exit_occ": dict(self._exit_occ),       # D1576: a typed belt's last part out
                "steps": {block: list(said) for block, said in self._steps.items()},
                "counters": self.counters(),
                # D481: the book, first seen first; None when the mapping reads no orders
                "orders": None if self._orders is None else [
                    {"id": ident, **said} for ident, said in self._orders.items()]}

    def stamp(self) -> str | None:
        """The instant `now` stands for, ISO 8601 in UTC; None when no clock can name it
        (`check` bounds the epoch and `feed` the time, so only a caller's own `now` can)."""
        try:
            return datetime.fromtimestamp(self._epoch + self.now * self._unit,
                                          timezone.utc).isoformat(timespec="seconds")
        except (OverflowError, OSError, ValueError):
            return None

    def report(self) -> dict:
        """Plain counts: what came in, what went out, what was dropped or repaired and why."""
        return {"observations": self._observed, "events": self._emitted, "now": self.now,
                "truncated": self.truncated, "entities": len(self.ids) + self._alive,
                "counts": dict(self._counts), "holes": list(self._holes)}

    def problems(self) -> list[Problem]:
        """One Problem per code that happened, with the count of each reason."""
        found = []
        for code, reasons in _REPORTED.items():
            said = [f"{self._counts[reason]} {text}" for reason, text in reasons.items()
                    if self._counts.get(reason)]
            if said:
                found.append(problem(code, "plant: " + "; ".join(said), "/signals",
                                     hint=_HINTS[code]))
        if self._holes:
            holes, lost, breaks = self._hole_totals
            found.append(problem(
                "W_PLANT_GAP", f"plant: the log has {holes} holes ({lost} events "
                f"lost, {breaks} breaks), the first at t = "
                f"{self._holes[0][0]:g}", "/signals",
                hint="what was missed is not shown; the next values put the timeline right",
                fields={"holes": holes, "lost": lost}))
        return found


def _fields(observation) -> tuple:
    """(source, key, value, source time, receipt time) of a `live.Event` or its dict."""
    if isinstance(observation, dict):
        get = observation.get
    else:
        def get(name):
            return getattr(observation, name, None)
    return get("source"), get("key"), get("value"), get("source_time"), get("received")


# ---------------------------------------------------------------- recorded logs
def read_log(path) -> tuple:
    """(the observations and holes of the recorded log *path*, in file order; the problems
    of reading it). The file `naga watch --record` writes: one JSON object a line. Bounded
    as it is read; a line that is no object, or too long, is skipped and counted."""
    observations, skipped = [], 0
    try:
        if Path(path).stat().st_size > LIMITS["log_bytes"]:
            raise ValueError("size")
        with open(path, "rb") as handle:
            while line := handle.readline(LIMITS["line_bytes"] + 1):
                if len(line) > LIMITS["line_bytes"]:
                    while line and not line.endswith(b"\n"):    # the rest of that line
                        line = handle.readline(LIMITS["line_bytes"])
                    skipped += 1
                    continue
                try:
                    record = json.loads(line)
                except (ValueError, RecursionError):
                    record = None
                if not isinstance(record, dict):
                    skipped += bool(line.strip())
                elif len(observations) >= LIMITS["lines"]:
                    raise ValueError("lines")
                else:
                    observations.append(record)
    except (OSError, ValueError) as exc:
        return [], [problem("E_PLANT_LOG", f"the log cannot be read ({type(exc).__name__}), or is "
                            f"over {LIMITS['log_bytes']} bytes or {LIMITS['lines']} lines", "/",
                            hint="record one with `naga watch --record`, or cut it",
                            fields={"case": "unread"})]
    found = [problem("W_PLANT_DROPPED", f"plant: {skipped} lines of the log are not an "
                     f"observation, or are over {LIMITS['line_bytes']} bytes", "/",
                     hint="one JSON object a line, as `naga watch --record` writes",
                     fields={"case": "lines", "n": skipped})] if skipped else []
    return observations, found


def write_log(path, observations) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for observation in observations:
            handle.write(json.dumps(observation) + "\n")


def in_order(mapper: "Mapper", observations) -> list:
    """*observations* by the instant each stands for (D255), ties and what has no time in
    the order given: what a recording is sorted by, and one step of several live sources."""
    keyed, last = [], (-math.inf, 0)
    for index, observation in enumerate(observations):
        if not (isinstance(observation, dict) and "key" not in observation):
            seconds = mapper.seconds(*_fields(observation)[3:])[0]
            seq = observation.get("seq") if isinstance(observation, dict) \
                else getattr(observation, "seq", None)
            # Within one instant the feed's own count is the order things happened in.
            last = (last[0] if seconds is None else seconds, seq if is_finite_number(seq) else last[1])
        keyed.append((*last, index))
    return [observations[key[2]] for key in sorted(keyed)]


def replay(mapping, layout, observations, *, max_events: int | None = None) -> tuple:
    """(the trace events of a recorded log, the mapper that made them). *max_events*
    defaults to the recorder's own cap; `mapper.truncated` says it was reached."""
    mapper = Mapper(mapping, layout,
                    max_events=LIMITS["events"] if max_events is None else max_events)
    return mapper.feed(in_order(mapper, list(observations))), mapper


# ---------------------------------------------------------------- live
class Watch:
    """A live feed as an observed timeline, one pull at a time (rule 12): `step()` asks the
    feed what changed since and returns the events for a `Timeline(live=True)`, or for the
    editor's `TracePlayer.follow(events, watch.now)`. The feed, with its connections, is the
    caller's; *sources* defaults to every live source of the model."""

    def __init__(self, mapping, layout, feed, sources=None):
        self.mapper = Mapper(mapping, layout)
        self._feed = feed
        if sources is None:
            sources = [s.get("name") for s in flat_layout(layout).get("data_sources") or []
                       if s.get("kind") in readers.KINDS]
        self.cursors: dict = dict.fromkeys(sources)
        self.rows: dict[str, dict] = {}     # per source: its state and age at the last pull, and what it lost
        self.problems: list = []            # of the last step

    @property
    def now(self) -> float:
        return self.mapper.now

    def step(self, pull: int | None = None, pulls: int = 1, tolerant: bool = False) -> list:
        """The events of one step. A source is pulled up to *pulls* times, *pull* events each,
        while a pull comes back full (a busy plant is caught up with, up to that ceiling, so
        that one step always ends; `problems` says when it was reached). A source the feed
        refuses raises, or with *tolerant* is said in `problems` and the others are still read."""
        self.problems, batch, holes = [], [], []
        for name, cursor in self.cursors.items():
            row = self.rows.setdefault(name, {"name": name, "state": "unopened", "age": None,
                                              "lost": 0, "gaps": 0})
            try:
                for _ in range(pulls):
                    got = self._feed.changes(name, cursor, *(() if pull is None else (pull,)))
                    cursor = self.cursors[name] = got.cursor
                    if got.state == "down":
                        holes.append((got.lost, got.gap))
                    else:
                        self.mapper.hole(got.lost, got.gap)
                    batch += got.events
                    self.problems += got.problems
                    row.update(state=got.state, age=got.age, lost=row["lost"] + got.lost,
                               gaps=row["gaps"] + bool(got.gap))
                    if pull is None or len(got.events) < pull:
                        break
                else:
                    self.problems.append(problem(
                        "W_TWIN_CUT", f"source '{name}' had over {pulls * pull} events waiting: "
                        f"the rest is read at the next step", f"/data_sources/{name}",
                        hint="the view is behind the plant until the twin has caught up",
                        fields={"case": "events", "source": name}))
            except (ReadError, netguard.GuardError) as exc:
                if not tolerant:
                    raise
                # Refused before any socket (no connection, a kind that is not live).
                row["state"] = "refused"
                self.problems.append(problem(exc.code, f"source '{name}': {exc.message}",
                                             f"/data_sources/{name}", hint=exc.hint,
                                             fields={"source": name}))
        # Several sources' events of one pull, by their own time: only what is late is clamped.
        out = self.mapper.feed(in_order(self.mapper, batch))
        # #1907: an answer from a source that is down holds only what came before its break, so
        # the break is dated after those events (the last word before it), not at the previous
        # pull's last instant. A live answer's hole is a reconnect, which may come before the
        # events it returns: dated before them, as it always was.
        for lost, gap in holes:
            self.mapper.hole(lost, gap)
        return out


# ---------------------------------------------------------------- the inverse (D257)
_VALUES = {"true": True, "false": False, "null": None}


class Recorder(TraceRecorder):
    """A trace recorder that also keeps, for each entity event it records, the attributes of
    the entity that are numbers (`attributes`, by the event's index): what `log_of` writes
    through an `at` signal's `attributes` (D459). For a log made from a run."""

    def __init__(self, max_events: int | None = None):
        super().__init__(max_events)
        self.attributes: dict[int, dict] = {}

    def __call__(self, name, *, entity=None, **payload):
        index = len(self.events)
        super().__call__(name, entity=entity, **payload)
        if entity is not None and len(self.events) > index \
                and name in ("entity_created", "entity_moved"):
            values = {}
            for key, value in vars(entity).items():
                value = value.item() if getattr(value, "shape", None) == () else value
                if not key.startswith("_") and is_finite_number(value):
                    values[key] = value
            self.attributes[index] = values


def log_of(events, mapping, source: str = "plant", attributes=None) -> list[dict]:
    """The plant log a recorded run would have left, through *mapping* read backwards: one
    observation, in the feed's event shape, for what each trace event changes. Mapped back
    (`replay`) it gives the run's timeline, but for what a mapping cannot say (the spec's
    section 3). It writes through `at`, `queue`, `job`, `busy`, `blocked`, `capacity`,
    `state`, `level`, `counter`, `vehicle` and `load`; an event nothing of the mapping
    speaks of leaves no line. *attributes*: a `Recorder`'s, for an `at` signal's own."""
    refused = check(mapping)
    if refused:
        raise PlantError(refused)
    epoch = stamp(mapping["time"]["epoch"])
    unit = float(UNITS[mapping["time"].get("unit", "minutes")])
    by: dict[tuple, object] = {}
    for signal in mapping.get("signals", []):
        kind = signal["as"]
        if kind == "at":
            for code, block in signal["blocks"].items():
                by.setdefault(("at", block), (signal, code))
        elif kind == "state":
            for code, state in signal["states"].items():
                by.setdefault((f"state:{state}", signal["resource"]), (signal, code))
        elif kind in ("vehicle", "load", "tend"):
            by.setdefault((kind, signal["fleet"], signal.get("unit", 0)), signal)
        elif kind == "step":
            by.setdefault(("step", signal["block"], None), signal)
        elif kind not in ("seen", "order"):     # #505: no run event is an order's row
            by.setdefault((kind, signal[KINDS[kind][0]]), signal)
    lines: list = []
    where: dict[int, str] = {}                      # entity -> the block it is in
    inside: dict[str, int] = {}                     # block -> items, for a queue signal
    slots: dict[str, dict[int, int]] = {}           # resource -> position -> entity
    units = {"busy": {}, "blocked": {}}

    def say(t, signal, key, cell, **row) -> None:
        at = epoch + t * unit
        lines.append({
            "source": signal.get("source", source), "key": key,
            "value": {signal["field"]: cell, **row} if "field" in signal else cell,
            "source_time": at, "received": at})

    def leave(t, entity, ending, batch=None) -> None:
        block = where.pop(entity, None)
        if ("queue", block) in by:
            inside[block] = max(inside.get(block, 0) - 1, 0)
            say(t, by["queue", block], by["queue", block]["key"], inside[block])
        elif ("at", block) in by and ending is not None:
            signal = by["at", block][0]
            codes = signal.get(ending) or signal.get("gone") or [None]
            row = {signal["batch_field"]: str(batch)} if batch is not None \
                and "batch_field" in signal and ending == "merged" else {}
            say(t, signal, signal["key"].replace("{id}", str(entity)), codes[0], **row)

    def enter(t, entity, e_type, block, n) -> None:
        old = where.get(entity)
        if ("at", block) not in by:
            # Out of what the identities cover: it is gone for them (and one more in a queue).
            leave(t, entity, "gone" if ("at", old) in by else None)
        elif ("queue", old) in by:
            leave(t, entity, None)
        where[entity] = block
        if ("queue", block) in by:
            inside[block] = inside.get(block, 0) + 1
            say(t, by["queue", block], by["queue", block]["key"], inside[block])
        elif ("at", block) in by:
            signal, code = by["at", block]
            product = next((text for text, name in signal.get("types", {}).items()
                            if name == e_type), None)
            row = {signal["type_field"]: product} if "type_field" in signal and product else {}
            had = (attributes or {}).get(n) or {}       # D459: the numbers the run's item had
            row.update({cell: had[name] for cell, name in signal.get("attributes", {}).items()
                        if name in had})
            say(t, signal, signal["key"].replace("{id}", str(entity)), code, **row)

    def hold(t, resource, which, change) -> None:
        held = units[which].get(resource, 0)
        units[which][resource] = now = max(held + change, 0)
        if (which, resource) in by:
            say(t, by[which, resource], by[which, resource]["key"], now)
        elif bool(held) != bool(now):       # a plant that says a state, not a count
            state = which if now else "idle" if which == "busy" else "busy"
            if (f"state:{state}", resource) in by:
                signal, code = by[f"state:{state}", resource]
                say(t, signal, signal["key"], _VALUES.get(code, code))

    # In the order a plant would see it. A move over a timed link shows when it ARRIVES (the
    # ride is not mappable now): before whatever else that instant holds, as the timeline
    # has it (#231), and not at all when the entity moved on first (#336).
    steps: list = []
    riding: dict[int, tuple] = {}                   # entity -> (its ride's step, its arrival)
    passed: dict[str, int] = {}                     # block -> what its counter shows
    for key, signal in list(by.items()) if events else ():
        if key[0] == "counter":                     # a counter is there before the first part
            say(events[0].t, signal, signal["key"], 0)
    # D457: a vehicle says the node it sets out from and the one it arrives at (not when a
    # later leg set out first: it was diverted), and the item it carries from the start of
    # its loaded drive (the TRANSPORT's ride, emitted just before it) to the ride's end.
    driving: dict[tuple, tuple] = {}                # (fleet, unit) -> (its arrival's step, when)
    ride_of = None                                  # (block, t, entity, its end) of the last ride
    vehicles: dict[tuple, object] = {}              # (kind, fleet, unit) -> what it last said

    def tell(t, kind, fleet, unit, cell) -> None:
        signal = by.get((kind, fleet, unit))
        if signal is None or vehicles.get((kind, fleet, unit), ()) == cell:
            return
        vehicles[kind, fleet, unit] = cell
        if kind in ("vehicle", "tend"):         # the plant's own code for it
            table = signal["nodes" if kind == "vehicle" else "cycles"]
            code = next((code for code, value in table.items() if value == (cell or "idle")), None)
            if code is None and cell is not None:
                return
            cell = code
        say(t, signal, signal["key"], cell)

    # D461: the members a BATCH (or a MATCH) absorbs are followed by the batch's creation, in
    # the same block and instant (`make_batch_entity`); a SEPARATE's absorbed batch is not.
    # A member loaded onto a carrier (Phase 15 M2) names the carrier in `value` instead.
    into: dict[int, int] = {}                       # a member's absorption -> its batch
    gathering: list = []
    for n, e in enumerate(events):
        at = e.t
        if e.kind == "entity_absorbed" and e.value > 0:
            into[n] = int(e.value)
        elif e.kind == "entity_absorbed":
            gathering.append((n, e.block, e.t))
        elif e.kind == "entity_created":
            into.update((m, e.entity_id) for m, block, t in gathering if (block, t) == (e.block, e.t))
            gathering = []
        # D464: a MOTION job's segment as it starts, idle once the job leaves; D463: a
        # cobot's pick or place from its start to its end
        if e.kind == "cycle_phase":
            steps.append((e.t, True, n, ("step", e.block, None, int(e.value))))
            continue
        if e.kind in ("entity_moved", "entity_disposed") and ("step", e.block, None) in by \
                and e.target != e.block:
            steps.append((e.t, True, n, ("step", e.block, None, None)))
        if e.kind == "tend":
            steps.append((e.t, True, n, ("tend", e.target, e.entity_id, e.state)))
            steps.append((e.t + e.duration, False, n, ("tend", e.target, e.entity_id, None)))
            continue
        if e.kind == "mover_moved" and e.path:
            which = (e.target, e.entity_id)
            arriving = driving.pop(which, None)
            if arriving is not None and e.t < arriving[1]:
                steps[arriving[0]] = None
            travel = e.travel or e.duration
            # D1731: a spaced leg ending short of its far node (`x1` < 1) arrives nowhere.
            arrives = len(e.path) > 1 and not 0.0 < e.x1 < 1.0
            if arrives:
                driving[which] = (len(steps) + 1, e.t + travel)
            steps.append((e.t, True, n, ("vehicle", *which, e.path[0])))
            if arrives:
                steps.append((e.t + travel, False, n, ("vehicle", *which, e.path[-1])))
            if ride_of is not None and ride_of[:2] == (e.block, e.t):
                steps.append((e.t, True, n, ("load", *which, str(ride_of[2]))))
                steps.append((ride_of[3], False, n, ("load", *which, None)))
            ride_of = None
            continue
        if e.kind == "entity_moved" and e.path and e.target and e.target != e.block:
            ride_of = (e.block, e.t, e.entity_id, e.t + e.duration)
        if ("counter", e.block) in by and (e.kind == "entity_disposed" or (
                e.kind == "entity_moved" and e.target and e.target != e.block)):
            # When it leaves, a ride included: what `block/<name>/out` counts in a run.
            passed[e.block] = passed.get(e.block, 0) + 1
            say(e.t, by["counter", e.block], by["counter", e.block]["key"], passed[e.block])
        if e.kind in ("entity_moved", "entity_disposed", "entity_absorbed"):
            ride = riding.pop(e.entity_id, None)
            if ride is not None and e.t < ride[1]:
                steps[ride[0]] = None
            if e.kind == "entity_moved" and e.duration > 0 and e.target and e.target != e.block:
                at = e.t + e.duration
                riding[e.entity_id] = (len(steps), at)
        steps.append((at, at == e.t, n, e))
    # #2359: a ride, drive or tend still under way when the run stopped never ended in it.
    end = max((e.t for e in events), default=0.0)
    for t, _on_time, n, e in sorted(
            (step for step in steps if step is not None and step[0] <= end), key=lambda step: step[:3]):
        if isinstance(e, tuple):
            tell(t, *e)
        elif e.kind == "entity_created":
            enter(e.t, e.entity_id, e.e_type, e.block, n)
        elif e.kind == "entity_moved" and e.target and e.target != e.block:
            enter(t, e.entity_id, e.e_type, e.target, n)
        elif e.kind in ("entity_disposed", "entity_absorbed"):
            leave(e.t, e.entity_id, "gone" if e.kind == "entity_disposed" else "merged",
                  into.get(n))
        elif e.kind == "entity_seized" and ("job", e.target) in by:
            taken = slots.setdefault(e.target, {})
            slot = next(n for n in range(1, len(taken) + 2) if n not in taken)
            taken[slot] = e.entity_id
            say(e.t, by["job", e.target], by["job", e.target]["key"].replace("*", str(slot)),
                str(e.entity_id))
        elif e.kind == "entity_released" and ("job", e.target) in by:
            taken = slots.get(e.target, {})
            slot = next((n for n in sorted(taken) if taken[n] == e.entity_id), None)
            if slot is not None:
                del taken[slot]
                say(e.t, by["job", e.target], by["job", e.target]["key"].replace("*", str(slot)),
                    None)
        elif e.kind in ("entity_seized", "entity_released"):
            hold(e.t, e.target, "busy", 1 if e.kind == "entity_seized" else -1)
        elif e.kind == "resource_state" and e.state == "blocked":
            hold(e.t, e.resource, "blocked", 1 if e.value else -1)
        elif e.kind == "resource_state" and e.state == "capacity" and ("capacity", e.resource) in by:
            say(e.t, by["capacity", e.resource], by["capacity", e.resource]["key"], e.value)
        elif e.kind == "resource_state" and (f"state:{e.state}", e.resource) in by:
            signal, code = by[f"state:{e.state}", e.resource]
            say(e.t, signal, signal["key"], _VALUES.get(code, code))
        elif e.kind == "level_changed" and ("level", e.resource) in by:
            signal = by["level", e.resource]
            say(e.t, signal, signal["key"], e.value / signal.get("scale", 1.0))
    return [{**line, "seq": seq} for seq, line in enumerate(lines, 1)]


# ---------------------------------------------------------------- the CLI
def _say(problems) -> int:
    """Print each problem; 1 when one refuses, 0 for warnings only."""
    for found in problems:
        print(f"{found.code}: {found.message}")
    return 1 if any(found.severity == "error" for found in problems) else 0


def _picture(timeline, t) -> str:
    """One line of what the observed timeline shows at *t*: names of the model, numbers."""
    state = timeline.state_at(t)
    blocks = ", ".join(f"{name} {n}" for name, n in sorted(state["counts"].items()))
    resources = ", ".join(f"{name} {info['state']}" for name, info in sorted(state["resources"].items()))
    return f"t = {t:g}  blocks: {blocks or '-'}  resources: {resources or '-'}"


def _finish(mapper, layout, model_path, state_out) -> int:
    """The summary, the problems, and the state of now when one is asked for."""
    report = mapper.report()
    print(f"{report['observations']} observations, {report['events']} events, "
          f"{report['entities']} entities, now t = {report['now']:g} ({mapper.stamp()})"
          + (", stopped at the event ceiling" if report["truncated"] else ""))
    problems = mapper.problems()
    if state_out:
        from nagasim import state       # the run path: loaded only when a state is asked for

        doc, found = state.from_plant(layout, mapper.snapshot(), name=Path(model_path).stem)
        problems += found
        Path(state_out).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        print(f"state {doc['hash']} written to {state_out}")
    return _say(problems)


def _usable(path, layout):
    """(mapping, problems): the mapping read, with the model's time unit as its default, and
    the errors that stop it being used with *layout* (an empty list when it may be)."""
    mapping, problems = load(path)
    problems = problems or [p for p in check(mapping, layout) if p.severity == "error"]
    if not problems:
        mapping["time"].setdefault("unit", layout_names(layout)["unit"])
    return mapping, problems


def watch(layout, args) -> int:
    """`naga watch MODEL --map FILE`: the model's live sources as an observed timeline, one
    picture per change. *args* is `live.main`'s namespace (map, connections, source, seconds,
    state, model)."""
    from nagasim.core.playback import Timeline
    from nagasim.live import watch_specs

    mapping, problems = _usable(args.map, layout)
    if problems:
        return _say(problems)
    connections = netguard.load_connections(args.connections)
    specs = watch_specs(layout, connections, args.source)
    if not specs:
        return 1
    failed, timeline, observed = False, Timeline([], live=True), None
    try:
        with Feed(specs, network=netguard.NetworkPolicy(connections=connections)) as feed:
            observed = Watch(mapping, layout, feed, [s["name"] for s in specs])
            deadline = time.monotonic() + (args.seconds or math.inf)
            while not failed and time.monotonic() < deadline:
                try:
                    events = observed.step()
                except (ReadError, netguard.GuardError) as exc:
                    print(f"{exc.code}: {exc.message}")
                    failed = True
                    continue
                if events:
                    timeline.append(events)
                    print(_picture(timeline, observed.now))
                feed.wait(min(1.0, max(0.0, deadline - time.monotonic())))
    except KeyboardInterrupt:
        pass
    if observed is None:
        return 1
    return _finish(observed.mapper, layout, args.model, args.state) or int(failed)


def main(argv=None) -> int:
    """`naga plant check | init | mock | replay` (the live view is `naga watch --map`)."""
    import argparse
    import dataclasses
    import sys
    import types

    from nagasim import api
    from nagasim._cli import add_model_argument, setup_cli
    from nagasim.core.playback import Timeline

    setup_cli()
    if (sys.argv[1:] if argv is None else list(argv))[:1] == ["watch"]:
        print("naga plant watch is now: naga watch MODEL --connections FILE --map MAPPING "
              "[--state FILE]")
        return 2
    parser = argparse.ArgumentParser(
        prog="naga plant",
        description="A plant as a timeline: a plant mapping (*.plantmap.json) says what each key "
                    "a plant sends asserts about a model, and the views of a run then show the "
                    "plant. Read-only: nothing is sent to a plant.")
    verbs = parser.add_subparsers(dest="verb", required=True)
    check_ = verbs.add_parser("check", help="say whether a mapping may be used with a model; "
                                           "exit 1 with the reasons when not")
    init_ = verbs.add_parser("init", help="write a starter mapping that names every block, "
                                         "resource and level of the model by its own name")
    add_model_argument(init_)
    init_.add_argument("--anonymous", action="store_true",
                       help="queue lengths and unit counts instead of identities and jobs")
    init_.add_argument("--counters", action="store_true",
                       help="also a counter of what left each block (parts made, scrapped)")
    init_.add_argument("--out", default=None, metavar="FILE", help="default: print it")
    mock_ = verbs.add_parser("mock", help="run the model and write the plant log that run would "
                                         "have left, through the mapping read backwards")
    add_model_argument(mock_)
    mock_.add_argument("--map", required=True, metavar="FILE", help="the plant mapping")
    mock_.add_argument("--out", required=True, metavar="FILE", help="the log, one JSON object a line")
    mock_.add_argument("--seed", type=int, default=0)
    replay_ = verbs.add_parser("replay", help="map a recorded log (naga watch --record) into an "
                                             "observed timeline")
    for verb in (check_, replay_):
        verb.add_argument("mapping", help="path to the plant mapping")
        add_model_argument(verb)
    replay_.add_argument("log", help="path to the recorded log")
    replay_.add_argument("--player", default=None, metavar="FILE",
                         help="write the observed timeline as a self-contained HTML player")
    replay_.add_argument("--trace", default=None, metavar="FILE",
                         help="write the trace events, one JSON object a line")
    replay_.add_argument("--state", default=None, metavar="FILE",
                         help="write the state of the plant at the last instant, for "
                              "naga run MODEL --state FILE")
    args = parser.parse_args(argv)

    layout = api.load_layout(Path(args.model))
    if args.verb == "init":
        text = json.dumps(scaffold(layout, anonymous=args.anonymous, counters=args.counters),
                          indent=1)
        if args.out:
            Path(args.out).write_text(text + "\n", encoding="utf-8")
            text = f"mapping written to {args.out}"
        print(text)
        return 0
    mapping, problems = _usable(args.map if args.verb == "mock" else args.mapping, layout)
    if problems:
        return _say(problems)
    if args.verb == "check":
        _say(epoch_hint(mapping))
        print(f"the mapping reads {len(mapping.get('signals', []))} signals of this model")
        return 0
    if args.verb == "mock":
        recorder = Recorder()
        api.run_model(layout, replications=1, seed=args.seed, trace=recorder, record_logs=False)
        lines = log_of(recorder.events, mapping, attributes=recorder.attributes)
        write_log(args.out, lines)
        print(f"{len(lines)} observations of a run with seed {args.seed} written to {args.out}")
        return 0
    if args.verb == "replay":
        observations, problems = read_log(args.log)
        if _say(problems):
            return 1
        events, mapper = replay(mapping, layout, observations)
        if events:
            print(_picture(Timeline(events), mapper.now))
        if args.trace:
            with open(args.trace, "w", encoding="utf-8") as handle:
                for event in events:
                    handle.write(json.dumps(dataclasses.asdict(event)) + "\n")
        if args.player and events:
            from nagasim import player
            from nagasim.experiments import BASELINE

            player.build_player(layout, {BASELINE: types.SimpleNamespace(
                events=events, truncated=mapper.truncated)}, path=args.player)
            print(f"player written to {args.player}")
        return _finish(mapper, layout, args.model, args.state)


if __name__ == "__main__":
    raise SystemExit(main())
