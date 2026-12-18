"""The decisions of a LOT_DISPATCH block: which machine, which waiting group, which variant, which
area, and whether a short lot may run. Pure and deterministic (no random draw, so the random
streams of two scenarios stay in step); `blocks/lotdispatch.py` holds the buffers and the run.

Words: an item waits in an AREA's buffer for its PHASE; items of one type and phase form a
GROUP; a VARIANT row says that a phase may run in an area on some of its stations (machines)
with one unit of each listed equipment pool, `lot_size` items at a time, taking `time` per lot.
"""
from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["Waiting", "Variant", "Area", "machine_order", "group_order", "choose_variant",
           "choose_area", "short_lot_allowed", "fit_duration", "config_faults", "VARIANT_KEYS",
           "AREA_KEYS", "FIT_KEYS", "STATION_KINDS"]

# What the calendar fit reads (D1976): times in the model's base unit, like `time`.
FIT_KEYS = ("setup", "per_item", "changeover", "unload", "handling", "walk")
STATION_KINDS = ("manual", "automated")
VARIANT_KEYS = frozenset({"phase", "area", "stations", "equipment", "lot_size", "time", "kind",
                          "attended", *FIT_KEYS})
AREA_KEYS = frozenset({"name", "stations", "plates"})
OPERATOR_KEYS = frozenset({"e_type", "pools"})


@dataclass
class Waiting:
    """One item in an area buffer: since when it waits there and its arrival order; *plated*
    False while an area with plates is still plating it (it joins no lot until then, D1987)."""
    entity: object
    e_type: str
    phase: str
    rank: int
    since: float
    seq: int
    plated: bool = True


@dataclass
class Variant:
    row: int
    phase: str
    area: int
    machines: tuple
    equipment: tuple
    lot_size: int
    time: float
    kind: str = "manual"
    attended: bool = False
    setup: float = 0.0
    per_item: float = 0.0
    changeover: float = 0.0
    unload: float = 0.0
    handling: float = 0.0
    walk: float = 0.0

    @property
    def load_per_item(self) -> float:
        return self.time / self.lot_size


@dataclass
class Area:
    name: str
    stations: str           # the resource set whose members are its machines
    machines: tuple = ()
    buffer: list = field(default_factory=list)
    plates: str = ""        # the resource that is the area's plate pool, "" for none (D1986)


def _eligible(item: Waiting, machine: str, variants) -> bool:
    return any(v.phase == item.phase and machine in v.machines for v in variants)


def machine_order(machines, buffer, variants) -> list:
    """The machines that have an eligible waiting item, the one with the oldest such item first
    (plain list order starved the last machines); machine order on a tie."""
    keyed = []
    for k, machine in enumerate(machines):
        oldest = min(((w.since, w.seq) for w in buffer if _eligible(w, machine, variants)),
                     default=None)
        if oldest is not None:
            keyed.append((oldest, k, machine))
    return [machine for _, _, machine in sorted(keyed)]


def group_order(machine, buffer, variants) -> list:
    """The (type, phase) groups that may run on *machine*, in the order they are tried: across
    types the oldest wait first, within a type the most advanced phase first (otherwise an
    upstream phase starves a downstream one on the same machine). Each group's items oldest
    first."""
    groups: dict = {}
    for w in buffer:
        if _eligible(w, machine, variants):
            groups.setdefault((w.e_type, w.phase), []).append(w)
    oldest_of_type: dict = {}
    for (e_type, _phase), items in groups.items():
        first = min((w.since, w.seq) for w in items)
        oldest_of_type[e_type] = min(oldest_of_type.get(e_type, first), first)
    ordered = sorted(groups.items(),
                     key=lambda kv: (oldest_of_type[kv[0][0]], -kv[1][0].rank))
    return [(key, sorted(items, key=lambda w: (w.since, w.seq))) for key, items in ordered]


def choose_variant(phase, area, machine, count, variants, contention, short_ok):
    """(variant, lot size) for *count* items of *phase* on *machine*, or None.

    Admissible first: the variant runs here and *count* fills its lot; a short lot only when
    *short_ok* (the partial-lot rules) and then from every variant here. Among those: the least
    contention (*contention(variant)*: distinct items queued now elsewhere that need its
    equipment), then the lowest load per item, then the lowest row. Never random."""
    here = [v for v in variants if v.phase == phase and v.area == area and machine in v.machines]
    full = [v for v in here if count >= v.lot_size]
    pool = full or (here if short_ok and count > 0 else [])
    if not pool:
        return None
    best = min(pool, key=lambda v: (contention(v), v.load_per_item, v.row))
    return best, min(best.lot_size, count)


def choose_area(e_type, phase, areas, variants) -> int:
    """The area an item of (*e_type*, *phase*) waits in: one already holding a short group of
    the same type and phase (fewest missing first), else the least loaded (items waiting per
    machine of the phase there); area order on a tie. Sticky, so a lot cannot split for ever."""
    candidates = []
    for i, area in enumerate(areas):
        mine = [v for v in variants if v.phase == phase and v.area == i]
        if not mine:
            continue
        lot = max(v.lot_size for v in mine)
        machines = {m for v in mine for m in v.machines}
        same = sum(1 for w in area.buffer if w.e_type == e_type and w.phase == phase)
        missing = (lot - same % lot) if same % lot else None
        load = len(area.buffer) / max(len(machines), 1)
        candidates.append((missing is None, missing or 0, load, i))
    if not candidates:
        raise ValueError(f"no variant runs phase '{phase}'")
    return min(candidates)[3]


def short_lot_allowed(count, lot_size, others, fully_started, oldest_wait, wait_limit) -> bool:
    """Whether *count* items may run as a short lot of a *lot_size* phase: (a) the *others* of
    their type still in the plant that could reach this phase cannot fill it and the type's
    target is fully started (clears the end-of-run tail, where rework breaks cohorts), or (b)
    the oldest has waited *wait_limit* (0 = off: short lots on a bottleneck cost throughput)."""
    if count >= lot_size:
        return True
    if fully_started and count + others < lot_size:
        return True
    return wait_limit > 0 and oldest_wait >= wait_limit


def fit_duration(variant, count, switching, stay_under=0.0):
    """The work a lot of *count* items must finish before the operators' calendar closes, or None
    when nothing is checked (the source AnyLogic model's rule, D1976).

    The test is `time` + `per_item` x count, + `changeover` when the machine switches type
    (*switching*). Manual, the operator stays (an attended test, or one shorter than
    *stay_under*, kept to unload): setup, test, unload, the handling of every item past the first
    and the walk. Manual, the operator leaves: setup, two thirds of that handling (the load's
    share) and the walk; the test runs on alone. Automated: the test if attended, else no check
    (the machine runs alone overnight, e.g. a long burn-in)."""
    test = variant.time + variant.per_item * count + (variant.changeover if switching else 0.0)
    if variant.kind == "automated":
        return test if variant.attended else None
    handling = variant.handling * max(count - 1, 0)
    if variant.attended or test < stay_under:
        return variant.setup + test + variant.unload + handling + variant.walk
    return variant.setup + handling * 2.0 / 3.0 + variant.walk


def config_faults(phases, areas, variants, operators) -> list[tuple[str, str]]:
    """(reason, where) for each way the block's tables cannot run, *where* the row's path under
    the block's params (`variants/2`); empty when they can. Names of resources and sets are
    checked by the block's model check, which knows the model."""
    faults = []
    if not isinstance(phases, list) or not phases or not all(isinstance(p, str) and p for p in phases):
        faults.append(("phases must list the phase names, first to last", "phases"))
        phases = []
    if len(set(phases)) < len(phases):
        faults.append(("phases names a phase twice", "phases"))
    names = []
    if not isinstance(areas, list) or not areas:
        faults.append(("areas needs one row per area", "areas"))
        areas = []
    for i, area in enumerate(areas):
        if not isinstance(area, dict) or not area.get("name") or not area.get("stations"):
            faults.append((f"areas row {i} needs a name and a stations resource set", f"areas/{i}"))
            continue
        unknown = sorted(set(area) - AREA_KEYS)
        if unknown:
            faults.append((f"areas row {i}: unknown key {unknown[0]}", f"areas/{i}"))
        if "plates" in area and not (isinstance(area["plates"], str) and area["plates"]):
            faults.append((f"areas row {i}: plates must name a resource", f"areas/{i}/plates"))
        if area["name"] in names:
            faults.append((f"areas row {i}: area name '{area['name']}' is used twice",
                           f"areas/{i}"))
        names.append(area["name"])
    if not isinstance(variants, list) or not variants:
        faults.append(("variants needs one row per way a phase can run", "variants"))
        variants = []
    for i, v in enumerate(variants):
        at = f"variants/{i}"
        if not isinstance(v, dict):
            faults.append((f"variants row {i} is not an object", at))
            continue
        unknown = sorted(set(v) - VARIANT_KEYS)
        if unknown:
            faults.append((f"variants row {i}: unknown key {unknown[0]}", at))
        if v.get("phase") not in phases:
            faults.append((f"variants row {i}: phase '{v.get('phase')}' is not in phases", at))
        if v.get("area") not in names:
            faults.append((f"variants row {i}: area '{v.get('area')}' is not in areas", at))
        size = v.get("lot_size", 1)
        if not isinstance(size, int) or isinstance(size, bool) or size < 1:
            faults.append((f"variants row {i}: lot_size must be a whole number, 1 or more", at))
        for key in ("time", *FIT_KEYS):
            value = v.get(key, 0.0)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not value >= 0 \
                    or value == float("inf"):
                faults.append((f"variants row {i}: {key} must be a finite number, 0 or more",
                               at))
        if v.get("kind", "manual") not in STATION_KINDS:
            faults.append((f"variants row {i}: kind must be one of {', '.join(STATION_KINDS)}",
                           at))
        if not isinstance(v.get("attended", False), bool):
            faults.append((f"variants row {i}: attended must be true or false", at))
        for key in ("stations", "equipment"):
            value = v.get(key, [])
            if not isinstance(value, list) or not all(isinstance(n, str) and n for n in value):
                faults.append((f"variants row {i}: {key} must list names", f"{at}/{key}"))
    for phase in phases:
        if not any(isinstance(v, dict) and v.get("phase") == phase for v in variants):
            faults.append((f"phase '{phase}' has no variant", "phases"))
    if not isinstance(operators, list):
        faults.append(("operators must be a list of rows", "operators"))
        operators = []
    for i, row in enumerate(operators):
        if (not isinstance(row, dict) or not isinstance(row.get("e_type"), str)
                or not isinstance(row.get("pools"), list) or not row["pools"]
                or set(row) - OPERATOR_KEYS):
            faults.append((f"operators row {i} needs e_type and a list of pools",
                           f"operators/{i}"))
    return faults
