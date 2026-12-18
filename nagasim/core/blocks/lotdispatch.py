"""LOT_DISPATCH: area buffers that form single-type lots at dispatch and start them on a machine.

An item arrives carrying its next phase (the attribute `phase_attribute`, e.g. a sequence step's
value). It waits in the buffer of one area that runs the phase (`lots.choose_area`). Whenever a
machine, an equipment unit or an operator changes, an item arrives, or a released item leaves,
the block tries each area: machines in order of their oldest eligible item, a machine with a lot
in flight skipped; for each, the (type, phase) groups in `lots.group_order`; for a group, the
variant by `lots.choose_variant`, a short lot only by `lots.short_lot_allowed`; an idle operator
of the type's pools (checked, not reserved) and `fits` (the calendar fit on `shift_schedule`,
D1976) must agree. The lot is
then one entity holding its items (as a BATCH makes it, so a SEPARATE splits it), and it seizes
the machine (a member of the area's station set) and one unit of each equipment pool together
(`seizing.acquire_together`); once it holds them it leaves by the area's link, with `station`,
`area`, `variant`, `lot_type` (the items' type), `lot_size` and `lot_time` set. A RELEASE of the area's station set frees the
machine and the equipment.

Plates (D1986-D1988): in an area whose row names `plates` (a resource, the area's plate pool) an
arriving item takes a plate (with `plate_limit`, one unit of the pool: it waits for a free one),
then `plate_by` for `plate_time`, and only then may it join a lot. It holds the plate under the
pool's name, so a RELEASE of the pool unplates it; an item that comes back holding one (a
recycle) waits in that plate's area again and is not plated twice.

The variant (and so the lot size) is chosen before the lot forms, which is why a BATCH block
cannot do this.
"""
from __future__ import annotations

import logging
import math

from nagasim.core import lots
from nagasim.core.base_process import BaseProcess
from nagasim.core.block_spec import BlockSpec, ParamSpec, renamed
from nagasim.core.blocks._common import make_batch_entity
from nagasim.core.blocks.create import arrived_at
from nagasim.core.quantities import param, to_base
from nagasim.core.resource_manager import ResourceSet
from nagasim.core.schedules import WorkCalendar
from nagasim.core.seizing import acquire, acquire_together, release
from nagasim.core.stats import TimeWeighted

log = logging.getLogger(__name__)

__all__ = ["LotDispatch", "SPEC"]


class LotDispatch(BaseProcess):
    """Holds waiting parts in area buffers and starts single-type lots on test stations: picks the machine, the variant (station and test equipment) and the lot size, and seizes the station and its equipment together."""

    def __init__(self, env, block, next_process=None):
        super().__init__(env, block, next_process)
        self.phase_attribute = "phase"
        self.phases: list = []
        self.areas: list = []
        self.variants: list = []
        self.operators: dict = {}
        self.wait_limit = 0.0
        self.release_from = ""
        self.lot_entity_type = "LOT"
        self.shift_schedule = ""
        self.pause_max = 60.0
        self.pause_min = 15.0
        self.fit_margin = 0.0
        self.stay_under = 0.0
        self.plate_by = ""
        self.plate_time = 0.0
        self.plate_limit = False
        self.plates_in_use: dict = {}   # area index -> TimeWeighted plates held (D1988)
        self.calendar = None            # a WorkCalendar once shift_schedule names one
        self._last_type: dict = {}      # machine -> the type of the lot it last started
        self._refused = False           # a lot did not fit: wake at the next shift start
        self._never_warned: set = set()
        self._ledger = None
        self._rank: dict = {}
        self._in_flight: set = set()
        self._seq = 0
        self._wake = None
        self._loop = None

    # -- params ------------------------------------------------------------------------------
    def get_params_dict(self):
        return {"phase_attribute": self.phase_attribute, "phases": list(self.phases),
                "areas": [{"name": a.name, "stations": a.stations,
                           **({"plates": a.plates} if a.plates else {})} for a in self.areas],
                "variants": [{"phase": v.phase, "area": self.areas[v.area].name,
                              "stations": list(v.machines), "equipment": list(v.equipment),
                              "lot_size": v.lot_size, "time": v.time} for v in self.variants],
                "operators": [{"e_type": t, "pools": list(p)} for t, p in self.operators.items()],
                "wait_limit": self.wait_limit, "release_from": self.release_from,
                "lot_entity_type": self.lot_entity_type, "shift_schedule": self.shift_schedule,
                "pause_max": self.pause_max, "pause_max_unit": self.ctx.units.time,
                "pause_min": self.pause_min, "pause_min_unit": self.ctx.units.time,
                "fit_margin": self.fit_margin, "stay_under": self.stay_under,
                "plate_by": self.plate_by, "plate_time": self.plate_time,
                "plate_time_unit": self.ctx.units.time, "plate_limit": self.plate_limit}

    def set_params_from_dict(self, param_dict):
        self.phase_attribute = str(param_dict.get("phase_attribute") or "phase")
        self.phases = [str(p) for p in param_dict.get("phases") or []]
        self._rank = {p: i for i, p in enumerate(self.phases)}
        rm = self.ctx.resource_manager
        self.areas = []
        for row in param_dict.get("areas") or []:
            stations = rm.resolve(row["stations"])
            members = (tuple(m.name for m in stations.members) if isinstance(stations, ResourceSet)
                       else ())
            self.areas.append(lots.Area(str(row["name"]), str(row["stations"]), members,
                                        plates=str(row.get("plates") or "")))
        index = {a.name: i for i, a in enumerate(self.areas)}
        self.variants = []
        for k, row in enumerate(param_dict.get("variants") or []):
            area = index[row["area"]]
            machines = tuple(row.get("stations") or self.areas[area].machines)
            self.variants.append(lots.Variant(
                k, str(row["phase"]), area, machines, tuple(row.get("equipment") or ()),
                int(row.get("lot_size", 1)), float(row.get("time", 1.0)),
                str(row.get("kind") or "manual"), bool(row.get("attended", False)),
                *(float(row.get(key, 0.0)) for key in lots.FIT_KEYS)))
        self.operators = {str(r["e_type"]): tuple(r["pools"])
                          for r in param_dict.get("operators") or []}
        self.wait_limit = float(to_base(param(SPEC, "wait_limit"), param_dict, self.ctx.units,
                                        SPEC.params) or 0.0)
        self.release_from = str(param_dict.get("release_from") or "")
        self.lot_entity_type = str(param_dict.get("lot_entity_type") or "LOT")
        units = self.ctx.units
        self.pause_max, self.pause_min, self.fit_margin, self.stay_under, self.plate_time = (
            float(to_base(param(SPEC, key), param_dict, units, SPEC.params) or 0.0)
            for key in ("pause_max", "pause_min", "fit_margin", "stay_under", "plate_time"))
        self.plate_by = str(param_dict.get("plate_by") or "")
        self.plate_limit = bool(param_dict.get("plate_limit", False))
        self.plates_in_use = {i: TimeWeighted(self.env.now) for i, a in enumerate(self.areas)
                              if a.plates}
        if self.plates_in_use and self not in self.ctx.plate_dispatchers:
            self.ctx.plate_dispatchers.append(self)
        self.shift_schedule = str(param_dict.get("shift_schedule") or "")
        self.calendar = None
        if self.shift_schedule:
            schedule = (self.ctx.schedules or {}).get(self.shift_schedule)
            if schedule is None or schedule.kind != "capacity":
                raise ValueError(f"LOT_DISPATCH '{self.name}': shift_schedule "
                                 f"'{self.shift_schedule}' is no capacity schedule")
            self.calendar = WorkCalendar(schedule, self.pause_max, self.pause_min)

    def wire(self, blocks: dict, layout: dict) -> None:
        """The releasing CREATE's ledger, for the partial-lot rule (a); its exits wake us."""
        if self.release_from:
            source = blocks.get(self.release_from)
            self._ledger = getattr(source, "release_ledger", None)
            if self._ledger is None:
                raise ValueError(f"LOT_DISPATCH '{self.name}': release_from "
                                 f"'{self.release_from}' is no CREATE in arrival mode Release")
            self._ledger.listeners.append(self.wake)

    # -- the calendar hook --------------------------------------------------------------------
    def fits(self, items, variant, machine) -> bool:
        """Whether the lot's checked work (`lots.fit_duration`) plus `fit_margin` ends before the
        next barrier of the shift calendar, pauses left out (D1976). A lot that does not fit
        stays in the buffer and dispatch is tried again at the next shift start. With no
        `shift_schedule` every lot fits."""
        if self.calendar is None:
            return True
        e_type = items[0].e_type
        last = self._last_type.get(machine)
        work = lots.fit_duration(variant, len(items), last is not None and last != e_type,
                                 self.stay_under)
        if work is None:
            return True
        work += self.fit_margin
        if work > self.calendar.longest_window + WorkCalendar._EPS:
            if variant.row not in self._never_warned:
                self._never_warned.add(variant.row)
                log.warning("LOT_DISPATCH '%s': a lot of variants row %s needs %s of work, more "
                            "than the longest shift window (%s): it never fits and never starts.",
                            self.name, variant.row, work, self.calendar.longest_window)
            return False
        if self.calendar.fits(work, self.env.now):
            return True
        self._refused = True
        return False

    # -- arrivals -----------------------------------------------------------------------------
    def self_run(self, entity):
        self.self_process(entity)

    def self_process(self, entity):
        """An item joins an area buffer at once (an item holding a plate, that plate's area);
        lots leave from the dispatch loop. In an area with plates an item without one is plated
        first, waiting in the buffer (D1987)."""
        if self.ctx.release_sources:
            arrived_at(self.ctx, entity, self.name)
        phase = str(getattr(entity, self.phase_attribute, ""))
        if phase not in self._rank:
            raise ValueError(f"LOT_DISPATCH '{self.name}': entity {entity.id} has "
                             f"{self.phase_attribute} '{phase}', which is not in phases")
        area = self._plate_area(entity) if self.plates_in_use else None
        if area is None:
            area = lots.choose_area(entity.e_type, phase, self.areas, self.variants)
            plated = not self.areas[area].plates
        elif not any(v.phase == phase and v.area == area for v in self.variants):
            raise ValueError(f"LOT_DISPATCH '{self.name}': entity {entity.id} holds a plate of "
                             f"area '{self.areas[area].name}', which runs no phase '{phase}'")
        else:
            plated = True
        self._seq += 1
        waiting = lots.Waiting(entity, entity.e_type, phase, self._rank[phase], self.env.now,
                               self._seq, plated)
        self.areas[area].buffer.append(waiting)
        if not plated:
            self.env.process(self._plate(area, waiting))
        if self._loop is None:
            self._loop = self.env.process(self._run())
        else:
            self.wake()

    # -- plates (D1986-D1988) ------------------------------------------------------------------
    def _plate_area(self, entity):
        """The area whose plate *entity* holds, or None."""
        for info in (entity.__dict__.get("req_params") or {}).values():
            plate = info.get("plate")
            if plate is not None and plate[0] is self:
                return plate[1]
        return None

    def _plate(self, i, waiting):
        """Take a plate of area *i* (with `plate_limit` a unit of its pool, waiting for one;
        else a hold of no unit, so the capacity limits nothing), then `plate_by` for
        `plate_time`; the item may then join a lot. Not gated by the calendar fit."""
        entity, pool = waiting.entity, self.areas[i].plates
        if self.plate_limit:
            yield from acquire(self, entity, pool)
            entity.req_params[pool]["plate"] = (self, i)
        else:
            if not hasattr(entity, "req_params"):
                entity.req_params = {}
            # No unit and no resource: a failure of the pool finds no holder in it (h17 N1)
            entity.req_params[pool] = {"resource": None, "requests": [], "set": None,
                                       "seized_at": self.env.now, "plate": (self, i)}
        self.plates_in_use[i].add(1, self.env.now)
        if self.plate_by:
            yield from acquire(self, entity, self.plate_by)
            yield self.env.timeout(self.plate_time)
            release(self, entity, self.plate_by)
        elif self.plate_time > 0:
            yield self.env.timeout(self.plate_time)
        waiting.plated = True
        self.wake()

    def unplated(self, i) -> None:
        """A RELEASE of area *i*'s plate pool gave a plate back (`seizing._release_one`)."""
        self.plates_in_use[i].add(-1, self.env.now)

    def _ready(self, area) -> list:
        """The items of *area* that may join a lot: all, or with plates the plated ones."""
        return [w for w in area.buffer if w.plated] if area.plates else area.buffer

    # -- a pull on an area (CREATE release_on, D2015) ------------------------------------------
    def area_index(self, name):
        return next((i for i, area in enumerate(self.areas) if area.name == name), None)

    def pull_stations(self, i) -> tuple:
        """The stations of area *i*, whose changes a pulling CREATE waits on."""
        return self.areas[i].machines

    def pull_room(self, i) -> int:
        """Items area *i* can still be sent: its free stations (a station seizing a lot is not
        free) x its largest lot, less the items waiting in its buffer."""
        area = self.areas[i]
        free = sum(1 for m in area.machines if m not in self._in_flight and self._idle(m))
        lot = max((v.lot_size for v in self.variants if v.area == i), default=1)
        return free * lot - len(area.buffer)

    def wake(self, *_args) -> None:
        if self._wake is not None and not self._wake.triggered:
            self._wake.succeed()

    # -- the loop -----------------------------------------------------------------------------
    def _run(self):
        while True:
            self._dispatch()
            yield self._next_change()

    def _next_change(self):
        """Any unit a waiting lot could use changes, an item arrives, a short lot's wait limit
        passes, or a released item leaves the plant."""
        self._wake = self.env.event()
        events = [self._wake]
        watched = self.ctx.watched
        for name in self._watched_names():
            key = ("res", name)
            if key not in watched:
                watched[key] = self.env.event()
            events.append(watched[key])
        due = self._next_wait_limit()
        if due is not None:
            events.append(self.env.timeout(max(due - self.env.now, 0.0)))
        if self._refused:
            # A refused lot is tried again when the next window opens, not on whatever unit
            # changes first: the operators' pool may have no schedule of its own.
            self._refused = False
            opens = self.calendar.next_open(self.env.now)
            if opens != math.inf:
                events.append(self.env.timeout(opens - self.env.now))
        return self.env.any_of(events)

    def _watched_names(self):
        rm = self.ctx.resource_manager
        names = set()
        for area in self.areas:
            if area.buffer:
                names.update(area.machines)
        for variant in self.variants:
            for pool in variant.equipment:
                names.update(_unit_names(rm.resolve(pool)))
        for pools in self.operators.values():
            for pool in pools:
                names.update(_unit_names(rm.resolve(pool)))
        return sorted(names)

    def _next_wait_limit(self):
        if self.wait_limit <= 0:
            return None
        due = [w.since + self.wait_limit for a in self.areas for w in a.buffer
               if w.since + self.wait_limit > self.env.now]
        return min(due, default=None)

    def _dispatch(self) -> None:
        for i, area in enumerate(self.areas):
            if not area.buffer:
                continue
            free = [m for m in area.machines if m not in self._in_flight and self._idle(m)]
            for machine in lots.machine_order(free, self._ready(area), self.variants):
                self._try_machine(i, area, machine)

    def _try_machine(self, i, area, machine) -> bool:
        for (e_type, phase), items in lots.group_order(machine, self._ready(area), self.variants):
            if not self._operator_idle(e_type):
                continue
            biggest = max(v.lot_size for v in self.variants
                          if v.phase == phase and v.area == i and machine in v.machines)
            short_ok = lots.short_lot_allowed(
                len(items), biggest, self._others(e_type, phase, items),
                self._plan_done(e_type),
                self.env.now - items[0].since, self.wait_limit)
            choice = lots.choose_variant(phase, i, machine, len(items), self.variants,
                                         lambda v: self._contention(v, machine, items), short_ok)
            if choice is None:
                continue
            variant, size = choice
            lot = items[:size]
            if not self.fits(lot, variant, machine):
                continue
            for w in lot:
                area.buffer.remove(w)
            before = self._last_type.get(machine)
            self._last_type[machine] = e_type
            self._in_flight.add(machine)
            self.env.process(self._start(i, area, machine, variant, lot, before))
            return True
        return False

    def _start(self, i, area, machine, variant, waiting, before=None):
        items = [w.entity for w in waiting]
        # Its own type, so a lot never counts as an output of its items' type; `lot_type`
        # (the items' type) is what a changeover reads (PROCESS setup_key "entity.lot_type").
        lot = make_batch_entity(self, items, self.lot_entity_type)
        lot.lot_type = items[0].e_type
        lot.station, lot.area, lot.variant = machine, area.name, variant.row
        lot.lot_size, lot.lot_time = len(items), variant.time
        setattr(lot, self.phase_attribute, variant.phase)
        unit = self.ctx.resource_manager.resolve(machine)
        down = unit.down_signal()
        try:
            # A machine that fails before the lot holds it gives the lot back to the buffer,
            # or it would keep the shared equipment idle for the whole repair (#2265).
            held = yield from acquire_together(self, lot, [area.stations, *variant.equipment],
                                               forced={area.stations: machine},
                                               give_up=down)
        finally:
            self._in_flight.discard(machine)
        if held:
            if down in unit.down_waiters:     # it no longer listens (review m1)
                unit.down_waiters.remove(down)
            self.forward(lot, i)
            return
        self._withdraw(lot, area, waiting)
        if before is None:
            self._last_type.pop(machine, None)
        else:
            self._last_type[machine] = before
        self.wake()

    def _withdraw(self, lot, area, waiting) -> None:
        """Undo a lot that never started: its items wait again, as they waited before (#2265)."""
        ctx = self.ctx
        ctx.live_entities.remove(lot)
        if lot in ctx.all_entities:
            ctx.all_entities.remove(lot)
        self.emit("entity_absorbed", entity=lot)
        for item in lot.batch_elems:
            item.in_batch = None
            ctx.live_entities.append(item)
        area.buffer.extend(waiting)

    # -- what the rules read ------------------------------------------------------------------
    def _plan_done(self, e_type) -> bool:
        """Rule (a)'s "the type's target is fully started": only for a type of the release plan
        (h12 I2); a type the plan does not name may still come from elsewhere."""
        ledger = self._ledger
        return ledger is not None and e_type in ledger.index and ledger.fully_started(e_type)

    def _idle(self, machine) -> bool:
        unit = self.ctx.resource_manager.resolve(machine)
        return unit is not None and unit.free >= 1

    def _operator_idle(self, e_type) -> bool:
        pools = self.operators.get(e_type)
        if not pools:
            return True
        rm = self.ctx.resource_manager
        return any((unit := rm.resolve(pool)) is not None and unit.free >= 1 for pool in pools)

    def _contention(self, variant, machine, group) -> int:
        """Distinct items queued now, outside *group*, that another machine could run with any
        of *variant*'s equipment pools (counted once however many variants they have)."""
        pools = set(variant.equipment)
        if not pools:
            return 0
        mine = {id(w) for w in group}
        count = 0
        for k, area in enumerate(self.areas):
            for w in area.buffer:
                if id(w) in mine or not w.plated:
                    continue
                if any(v.phase == w.phase and v.area == k and pools & set(v.equipment)
                       and any(m != machine for m in v.machines) for v in self.variants):
                    count += 1
        return count

    def _others(self, e_type, phase, group) -> int:
        """Items of *e_type* still in the plant that could yet reach *phase* here: at an earlier
        phase, or at this one but not ready in a buffer (in a test that may recycle, or being
        plated, D1987)."""
        if self._ledger is None:
            return 0
        rank = self._rank[phase]
        waiting = {id(w.entity) for a in self.areas for w in a.buffer if w.plated}
        count = 0
        for entity in self.ctx.live_entities:
            for item in getattr(entity, "batch_elems", None) or (entity,):
                if item.e_type != e_type or id(item) in waiting:
                    continue
                own = self._rank.get(str(getattr(item, self.phase_attribute, "")), -1)
                if own <= rank:
                    count += 1
        return count


def _unit_names(target):
    if target is None:
        return ()
    if isinstance(target, ResourceSet):
        return tuple(m.name for m in target.members)
    return (target.name,)


def _literal_phases(layout: dict, attribute: str) -> set:
    """The values the model gives *attribute* as written: a sequence step's value, or an ASSIGN
    of a quoted string. Computed values are only known in the run."""
    found = set()
    for entry in layout.get("sequences") or []:
        for step in (entry.get("steps") or []) if isinstance(entry, dict) else []:
            values = step.get("values") if isinstance(step, dict) else None
            if isinstance(values, dict) and isinstance(values.get(attribute), str):
                found.add(values[attribute])
    for block in layout.get("blocks") or []:
        if not isinstance(block, dict) or str(block.get("type", "")).upper() != "ASSIGN":
            continue
        for row in (block.get("params") or {}).get("assignments") or []:
            if not isinstance(row, dict) or row.get("target") != f"entity.{attribute}":
                continue
            text = str(row.get("expr", "")).strip()
            if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'" \
                    and text[0] not in text[1:-1]:
                found.add(text[1:-1])
    return found


def check_params(problems: list, name: str, params: dict, at: str, layout: dict) -> None:
    """The tables as `lots.config_faults` reads them, and every name they give a declared
    resource or set (each area's stations a set), and `release_from` a CREATE."""
    from nagasim.core.problems import problem

    def fault(text, where):
        problems.append(problem("E_LOT_DISPATCH", f"{name}: {text}", f"{at}/{where}", block=name,
                                hint="see the LOT_DISPATCH reference: phases, areas (a name and "
                                     "a stations resource set), variants and operators",
                                fields={"case": "fault", "fault": text}))
    for text, where in lots.config_faults(params.get("phases"), params.get("areas"),
                                          params.get("variants"), params.get("operators") or []):
        fault(text, where)
    for key in ("wait_limit", "pause_max", "pause_min", "fit_margin", "stay_under", "plate_time"):
        value = params.get(key, 0.0)
        # a value that is no number at all is E_PARAM_TYPE's to report
        if isinstance(value, (int, float)) and not isinstance(value, bool) \
                and not 0 <= value < float("inf"):
            fault(f"{key} must be a finite number, 0 or more", key)
    resources = {r.get("name") for r in layout.get("resources") or []}
    sets = {s.get("name") for s in layout.get("resource_sets") or []}
    for k, area in enumerate(params.get("areas") or []):
        if isinstance(area, dict) and area.get("stations") and area["stations"] not in sets:
            fault(f"area '{area.get('name')}': stations '{area['stations']}' is not a resource "
                  f"set", f"areas/{k}/stations")
    _check_plates(problems, name, params, at, layout, resources | sets, fault)
    from nagasim.core.schema.layout import odd_unit, shared_unit, units_by_name
    members = units_by_name(layout)
    by_area = {a.get("name"): a.get("stations") for a in params.get("areas") or []
               if isinstance(a, dict)}
    for k, row in enumerate(params.get("variants") or []):
        stations = row.get("stations") if isinstance(row, dict) else None
        machines = (members.get(by_area.get(row.get("area")))
                    if isinstance(row, dict) else None)
        if isinstance(stations, list) and machines is not None:
            for station in stations:
                if station not in machines:
                    fault(f"variants row {k}: station '{station}' is not a member of "
                          f"'{by_area.get(row.get('area'))}', the set of area "
                          f"'{row.get('area')}'",
                          f"variants/{k}/stations")
        if isinstance(row, dict) and isinstance(row.get("equipment"), list):
            for pool in row["equipment"]:
                if pool not in resources | sets:
                    fault(f"variants row {k}: equipment '{pool}' is not a declared resource or "
                          f"set", f"variants/{k}/equipment")
    # A lot is a seize together of its station set and equipment: the same refusals (D1965)
    grouped = set()
    for k, row in enumerate(params.get("variants") or []):
        area = next((a for a in params.get("areas") or [] if isinstance(a, dict)
                     and isinstance(row, dict) and a.get("name") == row.get("area")), None)
        equipment = row.get("equipment") if isinstance(row, dict) else None
        if area is None or not isinstance(equipment, list) or not area.get("stations"):
            continue
        names = [area["stations"], *equipment]
        why = shared_unit(names, members) or odd_unit(layout, names, members)
        if why:
            fault(f"variants row {k}: {why}", f"variants/{k}/equipment")
        grouped.update(u for n in names if isinstance(n, str) for u in members.get(n, [n]))
    for block in layout.get("blocks") or []:
        bp = block.get("params") or {}
        target = bp.get("resource_name")
        if bp.get("preempt") and isinstance(target, str) \
                and grouped & set(members.get(target, [target])):
            fault(f"block '{block.get('name')}' would preempt a unit a lot holds; a preempted "
                  f"lot cannot be resumed yet", "variants")
    state = layout.get("initial_state")
    if grouped and isinstance(state, dict) and state.get("entities"):
        fault("initial_state entities are refused in a model with a LOT_DISPATCH: a warm start "
              "restores one resource per entity", "areas")
    for k, row in enumerate(params.get("operators") or []):
        if isinstance(row, dict) and isinstance(row.get("pools"), list):
            for pool in row["pools"]:
                if pool not in resources | sets:
                    fault(f"operators row {k}: pool '{pool}' is not a declared resource or set",
                          f"operators/{k}/pools")
    areas = params.get("areas")
    links = sum(1 for k in layout.get("links") or [] if isinstance(k, dict)
                and k.get("source") == name)
    if isinstance(areas, list) and areas and links < len(areas):
        fault(f"{len(areas)} areas but {links} outgoing links: a lot leaves by its area's link, "
              f"one per area in row order", "areas")
    phases = params.get("phases")
    if isinstance(phases, list):
        attribute = str(params.get("phase_attribute") or "phase")
        for value in sorted(_literal_phases(layout, attribute) - set(phases)):
            fault(f"the model sets {attribute} to '{value}', which is not in phases",
                  "phase_attribute")
    _check_fit(problems, name, params, at, layout, fault)
    source = params.get("release_from")
    if source:
        kinds = {b.get("name"): b for b in layout.get("blocks") or []}
        other = kinds.get(source) or {}
        if (str(other.get("type", "")).upper() != "CREATE"
                or (other.get("params") or {}).get("arrival_mode") != "Release"):
            fault(f"release_from '{source}' is not a CREATE in arrival mode Release",
                  "release_from")


def _check_plates(problems, name, params, at, layout, names, fault) -> None:
    """Each area's `plates` a declared resource of its own (no other area's or dispatcher's, no
    station, equipment or operator), `plate_by` a resource or set that is no plate pool, the
    plate_* params only with a plated area, and with `plate_limit` no variant whose lot needs
    more plates than its area's pool has (its full lot never forms, D1986). Warnings
    (W_LOT_DISPATCH_PLATES, review h17): a pool no RELEASE names (its plates leak), and a
    limit with no `wait_limit` (plates held by groups that each fall short of a lot stall for
    ever)."""
    from nagasim.core.problems import problem
    from nagasim.core.schema.layout import _units, units_by_name
    records = {r.get("name"): r for r in layout.get("resources") or [] if isinstance(r, dict)}
    members = units_by_name(layout)
    taken = {u for a in params.get("areas") or [] if isinstance(a, dict)
             for u in members.get(a.get("stations"), [])}
    for row in params.get("variants") or []:
        if isinstance(row, dict) and isinstance(row.get("equipment"), list):
            taken.update(u for n in row["equipment"] if isinstance(n, str)
                         for u in members.get(n, [n]))
    for row in params.get("operators") or []:
        if isinstance(row, dict) and isinstance(row.get("pools"), list):
            taken.update(u for n in row["pools"] if isinstance(n, str)
                         for u in members.get(n, [n]))
    elsewhere = {area.get("plates") for blk in layout.get("blocks") or []
                 if isinstance(blk, dict) and blk.get("name") != name
                 and str(blk.get("type", "")).upper() == "LOT_DISPATCH"
                 for area in (blk.get("params") or {}).get("areas") or []
                 if isinstance(area, dict)}
    pools = {}
    for k, area in enumerate(params.get("areas") or []):
        pool = area.get("plates") if isinstance(area, dict) else None
        if not (isinstance(pool, str) and pool):
            continue
        where, label = f"areas/{k}/plates", f"area '{area.get('name')}': plates '{pool}'"
        if pool not in records:
            fault(f"{label} is not a declared resource", where)
        elif pool in pools.values():
            fault(f"{label} is another area's pool; each area counts its own", where)
        elif pool in elsewhere:
            fault(f"{label} is also another LOT_DISPATCH's pool; each counts its own", where)
        elif pool in taken:
            fault(f"{label} is a station, equipment or operator of the block", where)
        else:
            pools[area.get("name")] = pool
    by = params.get("plate_by")
    if by and by not in names:
        fault(f"plate_by '{by}' is not a declared resource or set", "plate_by")
    elif by and by in pools.values():
        fault(f"plate_by '{by}' is a plate pool: an item holding its plate cannot seize it "
              f"again", "plate_by")
    if not any(isinstance(a, dict) and a.get("plates") for a in params.get("areas") or []):
        for key in ("plate_by", "plate_time", "plate_limit"):
            if params.get(key):
                fault(f"{key} is set but no area names plates", key)
        return
    released = {(b.get("params") or {}).get("resource_name") for b in layout.get("blocks") or []
                if isinstance(b, dict) and str(b.get("type", "")).upper() == "RELEASE"}
    for k, area in enumerate(params.get("areas") or []):
        pool = area.get("plates") if isinstance(area, dict) else None
        if pool in pools.values() and pool not in released:
            problems.append(problem(
                "W_LOT_DISPATCH_PLATES",
                f"{name}: no RELEASE names '{pool}', the plates of area '{area.get('name')}': "
                f"a plate is never given back, so with plate_limit the area stops",
                f"{at}/areas/{k}/plates", block=name,
                hint="put a RELEASE of the pool where an item passes and where it leaves for "
                     "rework",
                fields={"case": "leak", "pool": pool, "area": area.get("name")}))
    if not params.get("plate_limit"):
        return
    if (not isinstance(params.get("wait_limit", 0.0), (int, float))
            or params.get("wait_limit", 0.0) <= 0) \
            and any(isinstance(v, dict) and v.get("area") in pools
                    and isinstance(v.get("lot_size", 1), int) and v.get("lot_size", 1) > 1
                    for v in params.get("variants") or []):
        problems.append(problem(
            "W_LOT_DISPATCH_PLATES",
            f"{name}: plate_limit with no wait_limit: plates held by items of different types or "
            f"phases that each fall short of a lot are never given back, and the area stops",
            f"{at}/plate_limit", block=name,
            hint="set a wait_limit, so a short lot runs and gives its plates back",
            fields={"case": "stall"}))
    for k, row in enumerate(params.get("variants") or []):
        pool = pools.get(row.get("area")) if isinstance(row, dict) else None
        size = row.get("lot_size", 1) if pool else None
        # the units the run builds: the capacity, else the schedule's highest value (h17 M3)
        limit = _units(layout, records[pool]) if pool else None
        if isinstance(size, int) and isinstance(limit, (int, float)) and size > limit:
            fault(f"variants row {k}: a lot of {size} needs more plates than the {limit:g} of "
                  f"'{pool}' (plate_limit): its full lot never forms", f"variants/{k}")


def _check_fit(problems, name, params, at, layout, fault) -> None:
    """`shift_schedule` a capacity schedule, `pause_min` not above `pause_max`, and a warning
    (W_LOT_DISPATCH_FIT) for a variant whose lot needs more work than the longest window holds,
    so it would never start."""
    from nagasim.core import calendar as cal
    from nagasim.core.problems import problem
    from nagasim.core.quantities import field_factor
    from nagasim.core.schedules import build_schedule
    from nagasim.core.timeunits import units_of
    shift = params.get("shift_schedule")
    if not shift:
        return
    entry = next((e for e in layout.get("schedules") or [] if isinstance(e, dict)
                  and e.get("name") == shift), None)
    if entry is None or entry.get("kind", "arrival") != "capacity":
        fault(f"shift_schedule '{shift}' is not a declared schedule of kind capacity",
              "shift_schedule")
        return
    units = units_of(layout.get("simulation"))
    try:
        factors = {k: field_factor(param(SPEC, k), params, units, SPEC.params)
                   for k in ("pause_max", "pause_min", "fit_margin", "stay_under")}
        values = {k: float(params.get(k, param(SPEC, k).default)) * f for k, f in factors.items()}
    except (TypeError, ValueError):
        return                  # a bad number or unit: the parameter checks report it
    if not all(0 <= v < math.inf for v in values.values()):
        return                  # the parameter checks report it
    if values["pause_min"] > values["pause_max"] + 1e-9:
        fault("pause_min is above pause_max: no gap could be a pause", "pause_min")
        return
    try:
        calendar = cal.model_calendar(layout)
        schedule = build_schedule(entry, units.time, 0.0, calendar,
                                  cal.run_horizon(layout, calendar))
    except (ValueError, TypeError):
        return                  # the schedule's own checks report it
    longest = WorkCalendar(schedule, values["pause_max"], values["pause_min"]).longest_window
    for k, row in enumerate(params.get("variants") or []):
        if not isinstance(row, dict):
            continue
        try:
            variant = lots.Variant(k, "", 0, (), (), int(row.get("lot_size", 1)),
                                   float(row.get("time", 1.0)), str(row.get("kind") or "manual"),
                                   bool(row.get("attended", False)),
                                   *(float(row.get(key, 0.0)) for key in lots.FIT_KEYS))
        except (TypeError, ValueError):
            continue
        # A lot that switches type adds the changeover: when only that case is too long, the
        # lots that keep the machine's type still start, so the warning says less (review A2).
        for switch, what in ((False, "its lots never start"),
                             (True, "its lots that switch type never start")):
            if switch and variant.changeover <= 0:
                break
            work = lots.fit_duration(variant, variant.lot_size, switch, values["stay_under"])
            if work is None or work + values["fit_margin"] <= longest + 1e-9:
                continue
            problems.append(problem(
                "W_LOT_DISPATCH_FIT",
                f"{name}: variants row {k} needs {work + values['fit_margin']:g} of work"
                f"{' with its changeover' if switch else ''}, more than the longest window of "
                f"'{shift}' ({longest:g}): {what}",
                f"{at}/variants/{k}", block=name,
                hint="shorten the lot or its times, lengthen the shift, or raise pause_max or "
                     "lower pause_min so a short break is a pause",
                fields={"case": "switch" if switch else "never", "row": k, "work": work, "longest": longest}))
            break


def rename_refs(params: dict, names: dict, keep=None, resources=None) -> dict:
    """Block names through *names*; with *resources* (old -> new resource or set names, an
    editor rename), the names the tables give: areas' stations, variants' stations and
    equipment, operators' pools, areas' plates and plate_by. The same dict when nothing
    changes."""
    new = renamed(params.get("release_from"), names)
    out = {**params, "release_from": new} if new else params
    if not resources:
        return out
    by = params.get("plate_by")
    if isinstance(by, str) and resources.get(by, by) != by:
        out = {**out, "plate_by": resources[by]}

    def swap(rows, key, listed):
        changed, result = False, []
        for row in rows if isinstance(rows, list) else []:
            if isinstance(row, dict) and key in row:
                value = row[key]
                after = ([resources.get(n, n) for n in value] if listed and isinstance(value, list)
                         else resources.get(value, value) if isinstance(value, str) else value)
                if after != value:
                    row, changed = {**row, key: after}, True
            result.append(row)
        return result if changed else rows
    for table, keys in (("areas", (("stations", False), ("plates", False))),
                        ("variants", (("stations", True), ("equipment", True))),
                        ("operators", (("pools", True),))):
        rows = out.get(table)
        for key, listed in keys:
            rows = swap(rows, key, listed)
        if rows is not out.get(table):
            out = {**out, table: rows}
    return out


SPEC = BlockSpec(
    type_name="LOT_DISPATCH", cls=LotDispatch,
    params=(
        ParamSpec("phase_attribute", str, "phase",
                  description="The entity attribute that names the phase an arriving item waits "
                              "for (a sequence step's value, or an ASSIGN).", quantity="none"),
        ParamSpec("phases", list, [],
                  description="Phase names, first to last: within a type the most advanced "
                              "phase is dispatched first.", quantity="none"),
        ParamSpec("areas", list, [],
                  description="One row per area: {\"name\", \"stations\": a resource set whose "
                              "members are the area's machines, \"plates\"?: a resource, the "
                              "area's plate pool}. A lot leaves by the outgoing "
                              "link of its area's row, holding its machine under the set's name "
                              "and its equipment, until a RELEASE of the set. In an area with "
                              "plates an item is plated before it joins a lot and holds its plate "
                              "until a RELEASE of the pool (unplate); an item that comes back "
                              "holding one waits in its area again, not plated twice.",
                  quantity="none", kinds=("table",)),
        ParamSpec("variants", list, [],
                  description="One row per way a phase runs: {\"phase\", \"area\", \"stations\"?: "
                              "machines of the area (default all), \"equipment\"?: resources or "
                              "sets, one unit of each seized with the machine, \"lot_size\": "
                              "items per lot (default 1), \"time\": time per lot, for the load "
                              "per item and the lot's `lot_time`; for the calendar fit (with "
                              "shift_schedule): \"kind\"? \"manual\" (default) or "
                              "\"automated\", \"attended\"? (default false), and times in the "
                              "model's unit \"setup\", \"per_item\" (test time per item, added "
                              "to time), \"changeover\" (when the machine switches type), "
                              "\"unload\", \"handling\" (per item past the first), \"walk\"}. "
                              "The fit only checks these times; the flow after the block spends "
                              "its own.",
                  quantity="none", kinds=("table",)),
        ParamSpec("operators", list, [],
                  description="Optional, one row per entity type: {\"e_type\", \"pools\": "
                              "resources or sets}. A lot of that type starts only while some "
                              "pool has an idle unit (checked, not seized).",
                  quantity="none", kinds=("table",)),
        ParamSpec("wait_limit", float, 0.0,
                  description="A short lot may start once its oldest item has waited this "
                              "long; 0 (the default) = never on time alone.",
                  quantity="time", min=0),
        ParamSpec("wait_limit_unit", str, "base", quantity="none", kinds=("choice",),
                  description="Unit of `wait_limit`: \"base\" (the model's) or one of its "
                              "quantity's units."),
        ParamSpec("release_from", str, "",
                  description="A CREATE in arrival mode Release. With it, a short lot also starts "
                              "when its type's target is fully released and no item of the type "
                              "still in the plant could fill the lot.", quantity="none"),
        ParamSpec("lot_entity_type", str, "LOT",
                  description="Entity type of a lot. The items' own type is the lot's "
                              "`lot_type`.", quantity="none"),
        ParamSpec("shift_schedule", str, "",
                  description="A capacity schedule, usually the operators' shifts. A lot starts "
                              "only when its checked work (from the variant's kind, attended, "
                              "setup, per_item, changeover, unload, handling and walk) fits before "
                              "the next barrier: a gap (value 0) shorter than pause_min or longer "
                              "than pause_max. A gap between the two is a pause, not counted as "
                              "work. A lot that does not fit waits for the next shift start. Empty "
                              "(the default) = no calendar check.",
                  quantity="none"),
        ParamSpec("pause_max", float, 60.0,
                  description="The longest gap of shift_schedule that is a pause (a meal "
                              "break); any longer gap is a barrier (a night, a weekend).",
                  quantity="time", min=0),
        ParamSpec("pause_max_unit", str, "minutes", quantity="none", kinds=("choice",),
                  description="Unit of `pause_max`."),
        ParamSpec("pause_min", float, 15.0,
                  description="The shortest gap of shift_schedule that is a pause; a shorter "
                              "one (a 10 minute shift change) is a barrier, as the source model "
                              "reads it.",
                  quantity="time", min=0),
        ParamSpec("pause_min_unit", str, "minutes", quantity="none", kinds=("choice",),
                  description="Unit of `pause_min`."),
        ParamSpec("fit_margin", float, 0.0,
                  description="Time added to a lot's checked work before the calendar fit.",
                  quantity="time", min=0),
        ParamSpec("fit_margin_unit", str, "base", quantity="none", kinds=("choice",),
                  description="Unit of `fit_margin`: \"base\" (the model's) or one of its "
                              "quantity's units."),
        ParamSpec("stay_under", float, 0.0,
                  description="A manual test shorter than this keeps its operator to unload, as "
                              "an attended one does, so the calendar fit checks the whole lot; "
                              "0 = only attended tests.", quantity="time", min=0),
        ParamSpec("stay_under_unit", str, "base", quantity="none", kinds=("choice",),
                  description="Unit of `stay_under`: \"base\" (the model's) or one of its "
                              "quantity's units."),
        ParamSpec("plate_by", str, "",
                  description="The resource or set whose unit plates an item, seized for "
                              "plate_time once the item holds its plate; empty = no operator.",
                  quantity="none"),
        ParamSpec("plate_time", float, 0.0,
                  description="Time to plate an item in an area with plates.",
                  quantity="time", min=0),
        ParamSpec("plate_time_unit", str, "base", quantity="none", kinds=("choice",),
                  description="Unit of `plate_time`: \"base\" (the model's) or one of its "
                              "quantity's units."),
        ParamSpec("plate_limit", bool, False,
                  description="True: each area's plate pool holds as many plates as its "
                              "capacity, and an item waits for a free one. False (the default): "
                              "no limit, the capacity is not read; the peak in use is reported.",
                  quantity="none"),
    ),
    factory=lambda env, block: LotDispatch(env, block),
    family="control",
    multi_output=True,
    check=check_params,
    rename_refs=rename_refs,
    wire_stage=1,
)
