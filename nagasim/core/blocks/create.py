import dataclasses
import heapq
import logging
import math
from bisect import bisect_right

from nagasim.core.agents import AgentRef
from nagasim.core.base_process import BaseProcess
from nagasim.core.block_spec import BlockSpec, DIST_PARAMS, ParamSpec, renamed
from nagasim.core.distributions import StochasticDistribution
from nagasim.core.flowbelt import check_lanes, lane_draw, lane_times
from nagasim.core.orders import ORDERS_MODE
from nagasim.core.quantities import param, to_base
from nagasim.core.release import Ledger, RELEASE_RULES
from nagasim.core.schedules import Schedule
from nagasim.core.sim_classes import spawn_entity
from nagasim.core.timeunits import base_factor
from nagasim.core.utils import timeout_at

log = logging.getLogger(__name__)

__all__ = ["Create", "SPEC", "ARRIVAL_MODES", "LANES_MODE", "RELEASE_MODE", "release_exit", "arrived_at"]

# "Interarrival": sample the gap from `distribution` (the classic behaviour).
# "Schedule": a non-homogeneous Poisson process driven by an arrival schedule
# whose values are rates per time unit (ROADMAP 1.4).
# "Orders": one release per order this block owns, at the order's own release
# time, carrying its due date and routing (PHASE4 A3, ARCHITECTURE D53).
# "Lanes": products across a flow belt, one cyclic list of intervals per lane, with jitter,
# missing products and a score (D1770).
LANES_MODE = "Lanes"
# "Release": the types of a plan, started by a release rule with the material always on hand
# (core/release.py): levelled against a daily plan, or CONWIP under a cap per type.
RELEASE_MODE = "Release"
ARRIVAL_MODES = ("Interarrival", "Schedule", ORDERS_MODE, LANES_MODE, RELEASE_MODE)

# Rejected thinning candidates between two hand-backs to the event loop: large
# enough that the extra events do not matter, small enough that a closed
# stretch reaches the end of the run in bounded work per event.
_THINNING_YIELD = 256


class Create(BaseProcess):
    """Source of arrivals: creates parts, orders, customers or jobs at random intervals or on an hourly arrival schedule.

    Either samples the inter-arrival gap from `distribution`
    (`arrival_mode = "Interarrival"`, the classic behaviour) or drives a
    non-homogeneous Poisson process from an arrival `Schedule` by thinning
    (`arrival_mode = "Schedule"`). Every model needs at least one
    CREATE block."""

    def __init__(self, env, block, time_between_arrivals, max_arrivals, entities_per_arrival=1, next_process=None, attributes=None, start_time=0, population=""):
        super().__init__(env, block, next_process)
        self.max_arrivals = max_arrivals
        # A population every entity this block creates also gets an agent in
        # (H2, D130): the same `entity.agent` an agent's own `enter` action
        # sets (AgentSystem.spawn), so SEND/COUNT/... treat either source the
        # same way. Empty = off (unchanged behaviour).
        self.population = population
        self.time_between_arrivals = (
            time_between_arrivals if isinstance(time_between_arrivals, StochasticDistribution)
            else StochasticDistribution("Constant", {"value": time_between_arrivals})
        )
        self.entities_per_arrival = entities_per_arrival
        self.attributes = attributes.copy() if attributes else {}
        self.start_time = start_time
        self.arrival_mode = "Interarrival"
        self.schedule_name = ""
        # Routing (PHASE4 A2): the name of a declared sequence, stamped on every
        # entity this block creates along with `step = 0`. Empty = no routing.
        self.sequence = ""

        self.counter_arrivals = 0
        self.created_entities = 0
        self.next_at = None     # D235: the time of the next arrival, once one is drawn
        # #467: when it was drawn, which orders two arrivals due at one instant (SimPy
        # serves equal times in the order they were scheduled); a state carries it.
        self.scheduled_at = None
        # #472: that arrival's event; its place in SimPy's queue breaks a tie on
        # scheduled_at (two drawn in one instant), and `rank` carries it
        self.pending, self.rank = None, None
        self._walk = None       # D455: deterministic thinning's place on the schedule
        self.lanes = []         # arrival_mode "Lanes" (D1770)
        self.release_ledger = None      # arrival_mode "Release": the rule's counts
        self._release_wake = None
        self._pull = None       # release_on (D2015): (the LOT_DISPATCH, its area's index)
        self._on_way = 0        # items it released not yet arrived in that dispatcher

    def self_process(self):
        if self.arrival_mode == ORDERS_MODE:
            yield from self._release_orders()
            return
        if self.arrival_mode == LANES_MODE:
            yield from self._lane_arrivals()
            return
        if self.arrival_mode == RELEASE_MODE:
            yield from self._release_by_rule()
            return

                # wait until first creation time
        if self.env.now < self.start_time:
            self.next_at = self.start_time
            if self.scheduled_at is None:       # not put back by a state
                self.scheduled_at = self.env.now
            # Absolute: a state hands back the very instant an arrival was due (D232).
            self.pending = timeout_at(self.env, self.start_time)
            yield self.pending

        while self.counter_arrivals < self.max_arrivals or self.max_arrivals == 0:

            if self.arrival_mode == "Schedule":
                if not (yield from self._wait_for_thinned_arrival()):
                    break
            # Wait before each batch, but skip if it's the first round and we're at start_time.
            # A FixedSchedule never skips: it arrives at its listed times only, and those
            # before start_time are dropped (#1396).
            elif (self.created_entities > 0 or self.env.now > self.start_time
                  or self.time_between_arrivals.dist_type == "FixedSchedule"):
                if self.time_between_arrivals.dist_type == "FixedSchedule":
                    next_time = self.time_between_arrivals.sample(
                        self.rng, current=self.env.now, scope=self.expression_scope(),
                        deterministic=self.ctx.deterministic)     # drops a jitter (D1125)
                    if next_time is None:
                        break  # no more arrivals
                    self.next_at, self.scheduled_at = next_time, self.env.now
                    self.pending = self.env.timeout(next_time - self.env.now)
                    yield self.pending
                else:
                    iat = self.sample_duration(self.time_between_arrivals)  # inter-arrival time
                    now = self.env._now      # the clock without the property (speed review R3)
                    self.next_at, self.scheduled_at = now + iat, now
                    self.pending = self.env.timeout(iat)
                    yield self.pending

            self._spawn_batch()
            self.counter_arrivals += 1 # An arrival can be a batch of entities

    def _wait_for_thinned_arrival(self):
        """Advance to the next arrival of the non-homogeneous Poisson process.

        Thinning (Lewis-Shedler): candidates come from an exponential with the
        schedule's maximum rate and are kept with probability
        rate(t) / max_rate, which needs exactly one extra uniform per candidate
        and no integration of the rate function.

        Candidate times are summed here and only the accepted one is waited
        for, so a rejected candidate costs two draws and no event. That is
        sound because nothing changes an arrival schedule during a run and the
        block's random stream is its own: the draws, their order and each
        float sum are what one wait per candidate gave. A zero-rate stretch
        still cannot spin: every `_THINNING_YIELD` rejections the clock is
        moved to the candidate reached, which lets the run end and other
        processes go.

        Returns False when the block can never produce another arrival, so the
        caller stops.
        """
        schedule = self.ctx.schedules.get(self.schedule_name)
        if schedule is None:
            raise RuntimeError(f"Block '{self.name}': unknown arrival schedule "
                               f"'{self.schedule_name}'")
        max_rate = schedule.max_value
        if max_rate <= 0:
            return False
        if self.ctx.deterministic:
            return (yield from self._fluid_arrival(schedule))
        t = self.env.now
        rejected = 0
        # `Schedule.value_at` and `_index_at` written out for a plain Schedule (speed review
        # R10): four calls per candidate, and a busy schedule draws several per arrival. The
        # attributes are read per candidate, as the method reads them.
        plain = type(schedule) is Schedule
        while True:
            t += float(self.rng.exponential(1.0 / max_rate))
            if plain:
                at = t + schedule.offset
                if schedule.repeat:
                    at = math.fmod(at, schedule.cycle_length)
                    if at < 0:
                        at += schedule.cycle_length
                values = schedule.values
                index, last = bisect_right(schedule.bounds, at), len(values) - 1
                rate = values[index if index < last else last]
            else:
                rate = schedule.value_at(t)
            if self.rng.random() * max_rate <= rate:
                yield timeout_at(self.env, t)   # absolute: now + (t - now) can miss t (#341)
                return True
            rejected += 1
            if rejected % _THINNING_YIELD == 0:
                yield timeout_at(self.env, t)

    def _fluid_arrival(self, schedule):
        """Deterministic mode (D119, D455): arrival k comes when the schedule's
        integrated rate, from `start_time`, reaches k. No draw, so a run started
        from a state's arrival count walks the same segments to the same times.
        `_walk` keeps (segment start, area there) between arrivals.

        The walk hands the clock back as the stochastic path does (#475): past the run's
        horizon (the run ends before that event is served) and every `_THINNING_YIELD`
        segments, so a tiny rate cannot spin it. Its locals survive the yield, and a state
        taken then carries the count only, from which a started run walks the same segments.
        """
        target = self.counter_arrivals + 1
        t, area = self._walk or (float(self.start_time), 0.0)
        horizon, segments = self.ctx.sim_horizon or math.inf, 0
        while True:
            end = schedule.next_change_after(t)
            # The rate over (t, end), read inside it: a folded bound one ulp off t (#476)
            # gives t the value of the segment before.
            rate = schedule.value_at(t if math.isinf(end) else t + (end - t) / 2)
            if rate > 0 and area + rate * (end - t) >= target:
                break
            if math.isinf(end):
                return False                    # the rate is 0 for ever
            area += rate * (end - t)
            t = end
            segments += 1
            if t > horizon or segments % _THINNING_YIELD == 0:
                yield timeout_at(self.env, t)
                horizon = self.ctx.sim_horizon or math.inf
        self._walk = (t, area)
        self.next_at, self.scheduled_at = t + (target - area) / rate, self.env.now
        yield timeout_at(self.env, self.next_at)
        return True

    def _release_orders(self):
        """Arrival mode "Orders" (PHASE4 A3): one release per order this block
        owns, at the order's own release time, in release order. The block's
        `distribution`, `max_arrivals` and `entities_per_arrival` are ignored
        -- the order book is the arrival process. `start_time` still holds: an
        order released before it waits for it, so the block's own switch-on
        time stays meaningful.
        """
        mine = sorted((o for o in self.ctx.orders.values() if o.block == self.name),
                      key=lambda o: (o.release, o.id))
        # D485: a state with order counters says WHICH were released (a plant releases out
        # of order); an older one only how many (`initial_state.arrivals`); 0 otherwise.
        released = self.ctx.released_orders
        todo = mine[self.counter_arrivals:] if released is None \
            else [o for o in mine if o.id not in released]
        for order in (o for o in todo if not o.held):
            at = max(float(order.release), float(self.start_time))
            if at > self.env.now:
                self.next_at = at       # D235: a state is not taken on a release
                yield self.env.timeout(at - self.env.now)
            for _ in range(order.quantity):
                self._spawn_batch(order=order)
            order.created += order.quantity
            self.counter_arrivals += 1

    def _lane_arrivals(self):
        """Arrival mode "Lanes" (D1770): each lane arrives at `start_time` + its `start`, then
        after each of its `intervals` in turn, cycling, until `start_time` + its `end`; lanes due
        at one instant come in list order. Every arrival draws five values (`flowbelt.lane_draw`)
        and may be a missing product; one that is not becomes one entity carrying `lane`,
        `along`, `lateral`, `yaw` and `score`, its type the lane's next of `types` (else the
        block's), or `reject_type` below `reject_below`. `max_arrivals` counts products."""
        faults = check_lanes(self.lanes)
        if faults:
            raise ValueError(f"CREATE '{self.name}': {faults[0]} (E_ARRIVAL_LANES)")
        base = float(self.start_time)
        heap = []
        for index, lane in enumerate(self.lanes):
            end = lane.get("end")
            times = lane_times(lane["intervals"], base + float(lane.get("start", 0.0) or 0.0),
                               None if end is None else base + float(end))
            first = next(times, None)
            if first is not None:
                heap.append((first, index, times))
        heapq.heapify(heap)
        made = [0] * len(self.lanes)
        while heap and (self.max_arrivals == 0 or self.counter_arrivals < self.max_arrivals):
            t, index, times = heapq.heappop(heap)
            if t > self.env.now:
                self.next_at, self.scheduled_at = t, self.env.now
                self.pending = timeout_at(self.env, t)
                yield self.pending
            lane = self.lanes[index]
            drawn = lane_draw(self.rng, lane, self.ctx.deterministic)
            if drawn is not None:
                types = lane.get("types") or []
                e_type = types[made[index] % len(types)] if types else self.attributes.get("e_type")
                if drawn["score"] < float(lane.get("reject_below", 0.0) or 0.0):
                    e_type = lane.get("reject_type", "REJECT")
                made[index] += 1
                self._spawn_batch(extra={**drawn, "lane": index, "e_type": e_type})
                self.counter_arrivals += 1
            following = next(times, None)
            if following is not None:
                heapq.heappush(heap, (following, index, times))

    def _release_by_rule(self):
        """Arrival mode "Release": start the plan's items as its rule allows, at `start_time`,
        at each day's start (Levelled), at each exit of an item it started, and every
        `release_check` if set; until every target is started."""
        ledger = self.release_ledger
        if self.env.now < self.start_time:
            yield timeout_at(self.env, self.start_time)
        while True:
            if self._release_now(ledger):
                # A pull is read again once the lot has moved on in this instant (second
                # review finding 4): one lot per reading of `release_when`.
                yield self.env.timeout(0)
                continue
            if ledger.done():
                return
            self._release_wake = self.env.event()
            events = [self._release_wake]
            if ledger.rule == "Levelled":
                events.append(timeout_at(self.env, ledger.next_day(self.env.now)))
            if self.release_check > 0:
                events.append(self.env.timeout(self.release_check))
            if self._pull is not None:
                # A station that frees (or is seized, fails, is repaired) is read at once.
                watched = self.ctx.watched
                for name in self._pull[0].pull_stations(self._pull[1]):
                    key = ("res", name)
                    if key not in watched:
                        watched[key] = self.env.event()
                    events.append(watched[key])
            yield self.env.any_of(events)

    def _release_now(self, ledger) -> bool:
        """Release what the rule allows now; True when a lot went in under `release_when`,
        which is then read again before the next."""
        now = self.env.now
        if ledger.rule == "CONWIP":
            while (i := ledger.next_admission()) is not None:
                self._release_items(ledger, i, 1)
            if self.stall_after > 0:
                for e_type in ledger.stalled(now, self.stall_after):
                    # Only a warning: a stall at a low cap is the correct reading of that cap.
                    log.warning("CREATE '%s': type '%s' has stalled at its WIP cap: no item "
                                "admitted or left for %s.", self.name, e_type, self.stall_after)
            return False
        if self.release_when or self._pull is not None:
            due = ledger.next_lot(now) if self._release_allowed() else None
            if due is not None:
                self._release_items(ledger, *due)
            return due is not None
        while (due := ledger.next_lot(now)) is not None:
            self._release_items(ledger, *due)
        return False

    def _release_allowed(self) -> bool:
        if self._pull is not None and self._pull[0].pull_room(self._pull[1]) <= self._on_way:
            return False
        if not self.release_when:
            return True
        from nagasim.core.blocks._common import evaluate_expression
        return bool(evaluate_expression(self, self.release_when, None))

    def _release_items(self, ledger, i, n) -> None:
        ledger.started(i, n, self.env.now)
        extra = {"e_type": ledger.rows[i]["e_type"], "_released": (self.name, i)}
        if self._pull is not None:
            extra["_on_way"] = self.name
            self._on_way += n
        for _ in range(n):
            self._spawn_batch(extra=extra)
        self.counter_arrivals += 1

    def wire(self, blocks: dict, layout: dict) -> None:
        """`release_on`: the LOT_DISPATCH and area whose free stations pull the release."""
        if not self.release_on or self.release_ledger is None:
            return
        lots = blocks.get(self.release_on)
        area = lots.area_index(self.release_on_area) if hasattr(lots, "area_index") else None
        if area is None:
            raise ValueError(f"CREATE '{self.name}': release_on '{self.release_on}' area "
                             f"'{self.release_on_area}' is no area of a LOT_DISPATCH")
        self._pull = (lots, area)

    def arrived(self) -> None:
        """An item it released reached the `release_on` dispatcher, or left before it did."""
        self._on_way -= 1

    def released_exit(self, i) -> None:
        """An item this block started left the plant (`release_exit`)."""
        self.release_ledger.exited(i, self.env.now)
        if self._release_wake is not None and not self._release_wake.triggered:
            self._release_wake.succeed()
        for listener in self.release_ledger.listeners:
            listener()

    def _spawn_batch(self, order=None, extra=None):
        attrs = self.attributes if extra is None else {**self.attributes, **extra}
        if order is not None and order.entity_type:
            # typed before it enters, so a count per type (D1982) files it under its own
            attrs = {**attrs, "e_type": order.entity_type}
        for _ in range(1 if order is not None or extra is not None else self.entities_per_arrival):
            entity = spawn_entity(self.ctx, attrs=attrs)
            sequence = self.sequence
            if order is not None:
                sequence = order.sequence or sequence
                entity.order_id = order.id
                if order.entity_type:
                    entity.e_type = order.entity_type
                if order.due is not None:
                    entity.due_date = float(order.due)
                if order.priority is not None:
                    entity.priority = order.priority
                for key, value in order.attributes.items():
                    setattr(entity, key, value)
                if order.plan:
                    entity.plan = dict(order.plan)     # PHASE6 W4 P4, D122
            if sequence:
                entity.sequence = sequence
                entity.step = 0
            if self.population:
                self._spawn_agent(entity)
            self.created_entities += 1
            if self.ctx.bus._subscribers:      # as `emit`, tested here (speed review R7)
                self.emit("entity_created", entity=entity)
            if self.ctx.debug:
                log.debug("Entity %s has been created at time %s.", entity.id, self.env.now)
            self.forward(entity, 0)

    def self_run(self):
        return self.env.process(self.self_process())

    def _spawn_agent(self, entity) -> None:
        """`population` (D130): a C5 birth, then `entity.agent` as `enter` sets
        it; `from_block` because this runs outside AgentSystem._run (#224)."""
        system = self.ctx.agent_system
        if system is None:
            raise ValueError(f"CREATE '{self.name}': population '{self.population}' "
                             f"is not declared")
        pop = system.population(self.population)
        i = system.from_block(system.add_agent, pop)
        entity.agent = AgentRef(pop.name, i, int(pop.gen[i]))

    def get_params_dict(self):
        return {
            "e_type": self.attributes.get("e_type", "DEFAULT"),
            "arrival_mode": self.arrival_mode,
            "schedule_name": self.schedule_name,
            "distribution": getattr(self, "distribution", self.time_between_arrivals.dist_type),
            "dist_params": getattr(self, "dist_params", self.time_between_arrivals.params),
            "time_unit": self.time_between_arrivals.time_unit,
            "entities_per_arrival": self.entities_per_arrival,
            "max_arrivals": self.max_arrivals,
            "start_time": self.start_time,
            "start_time_unit": self.ctx.units.time,   # the attribute is in the model unit
            "sequence": self.sequence,
            "population": self.population,
            "lanes": self.lanes,
            "release_rule": self.release_rule,
            "release_plan": self.release_plan,
            # In days, its unit's default: a left-out day is then its published 1 (#496)
            "release_day": self.release_day / base_factor("time", "days", self.ctx.units),
            "release_day_unit": "days",
            "workdays_per_week": self.workdays_per_week,
            "release_check": self.release_check,
            "release_check_unit": self.ctx.units.time,
            "release_when": self.release_when,
            "release_on": self.release_on,
            "release_on_area": self.release_on_area,
            "stall_after": self.stall_after,
            "stall_after_unit": self.ctx.units.time,
        }

    def set_params_from_dict(self, param_dict): #Not really needed but ok
        self.distribution = param_dict.get("distribution", "Constant")
        self.distribution_params = param_dict.get("dist_params", {"value": 1})
        time_unit = param_dict.get("time_unit", "base")
        self.time_between_arrivals = StochasticDistribution(
            self.distribution, self.distribution_params, time_unit=time_unit)

        self.arrival_mode = param_dict.get("arrival_mode", "Interarrival")
        self.schedule_name = param_dict.get("schedule_name", "")
        self.entities_per_arrival = param_dict.get("entities_per_arrival", 1)
        self.max_arrivals = param_dict.get("max_arrivals", 0)
        self.start_time = to_base(param(SPEC, "start_time"), param_dict, self.ctx.units,
                                  SPEC.params)
        self.sequence = param_dict.get("sequence", "")
        self.population = param_dict.get("population", "")
        self.lanes = list(param_dict.get("lanes") or [])
        self.release_rule = param_dict.get("release_rule", RELEASE_RULES[0])
        self.release_plan = [dict(r) for r in param_dict.get("release_plan") or []]
        self.release_day = to_base(param(SPEC, "release_day"), param_dict, self.ctx.units,
                                   SPEC.params)
        self.workdays_per_week = int(param_dict.get("workdays_per_week", 7))
        self.release_check = to_base(param(SPEC, "release_check"), param_dict, self.ctx.units,
                                     SPEC.params)
        self.release_when = str(param_dict.get("release_when") or "")
        self.release_on = str(param_dict.get("release_on") or "").strip()
        self.release_on_area = str(param_dict.get("release_on_area") or "").strip()
        self.stall_after = to_base(param(SPEC, "stall_after"), param_dict, self.ctx.units,
                                   SPEC.params)
        if self.arrival_mode == RELEASE_MODE:
            self.release_ledger = Ledger(self.release_rule, self.release_plan, self.release_day,
                                         self.workdays_per_week, self.start_time)
            self.ctx.release_sources[self.name] = self

        e_type = param_dict.get("e_type", "A")
        self.attributes = {"e_type": e_type}


def check_release_on(problems: list, name: str, params: dict, at: str, layout: dict) -> None:
    """`release_on` names a LOT_DISPATCH and `release_on_area` one of its areas, under a
    Levelled release (D2015)."""
    on = str(params.get("release_on") or "").strip()
    area = str(params.get("release_on_area") or "").strip()
    if not (on or area):
        return
    from nagasim.core.problems import problem

    def fault(text, where):
        problems.append(problem("E_RELEASE_ON", f"{name}: {text}", f"{at}/{where}", block=name,
                                hint="Name a LOT_DISPATCH in release_on and one of its areas in "
                                     "release_on_area, under arrival_mode Release and "
                                     "release_rule Levelled.",
                                fields={"case": "fault", "fault": text}))
    if params.get("arrival_mode") != RELEASE_MODE:
        fault("release_on needs arrival_mode Release", "release_on")
        return
    if params.get("release_rule", RELEASE_RULES[0]) != "Levelled":
        fault("release_on needs release_rule Levelled", "release_on")
    if not on:
        fault("release_on_area needs release_on", "release_on")
        return
    blocks = {b.get("name"): b for b in layout.get("blocks") or []}
    other = blocks.get(on) or {}
    if str(other.get("type", "")).upper() != "LOT_DISPATCH":
        fault(f"release_on '{on}' is not a LOT_DISPATCH", "release_on")
        return
    names = [a.get("name") for a in (other.get("params") or {}).get("areas") or []
             if isinstance(a, dict)]
    if area not in names:
        fault(f"release_on_area '{area}' is not an area of '{on}'", "release_on_area")


def rename_refs(params: dict, names: dict, keep=None, resources=None) -> dict:
    """`release_on` follows a rename of its LOT_DISPATCH; the same dict when nothing changes."""
    new = renamed(params.get("release_on"), names)
    return {**params, "release_on": new} if new else params


SPEC = BlockSpec(
    type_name="CREATE", cls=Create,
    params=(
        ParamSpec("e_type", str, "DEFAULT", description="Entity type assigned to every entity this block creates.", quantity="none"),
        # Declared before the distribution so the properties form can let one
        # editor own the pair (ui/properties.py swaps them by mode).
        ParamSpec("arrival_mode", str, "Interarrival",
                  description="\"Interarrival\": sample the gap from `distribution`. \"Schedule\": a "
                              "non-homogeneous Poisson process driven by `schedule_name`. "
                              "\"Orders\": release the model's declared orders, each at its own "
                              "release time with its due date, quantity and routing. \"Lanes\": "
                              "products across a FLOWBELT in lanes, each with its own intervals "
                              "(`lanes`). \"Release\": the types of `release_plan` started by "
                              "`release_rule`.", quantity="none"),
        ParamSpec("schedule_name", str, "",
                  description="Name of an arrival Schedule to drive from, when arrival_mode is \"Schedule\".", quantity="none"),
        # Not the shared {"value": 0.0}: a zero gap with unlimited arrivals never
        # lets time advance (DEVLOG #88).
        *(dataclasses.replace(p, default={"value": 1.0})
          if p.name == "dist_params" else p for p in DIST_PARAMS),
        ParamSpec("entities_per_arrival", int, 1, description="Number of entities created per arrival event.", quantity="count", min=1),
        ParamSpec("max_arrivals", int, 0, description="Number of arrival events before this block stops; 0 = unlimited.", quantity="count", min=0),
        ParamSpec("start_time", float, 0, description="Simulation time of the first possible arrival.", quantity="time", min=0),
        ParamSpec("start_time_unit", str, "base", quantity="none", kinds=("choice",),
                  description="Unit of `start_time`: \"base\" (the model's) or one of its quantity's units."),
        ParamSpec("sequence", str, "",
                  description="Name of a declared routing sequence: every entity "
                              "created here starts it at step 0. Empty = no routing. It is a "
                              "literal name, not an expression -- use an ASSIGN to "
                              "entity.sequence when the routing depends on the entity.", quantity="none"),
        ParamSpec("population", str, "",
                  description="Name of a declared population. When set, every entity created "
                              "here also gets a new agent there (its statechart starts), and "
                              "entity.agent points to it. Empty = off. A full population raises "
                              "the same error a spawn action would.", quantity="none"),
        ParamSpec("lanes", list, [],
                  description="Arrival mode \"Lanes\": products across a FLOWBELT, one row per "
                              "lane: {\"lateral\": offset left of the belt's centre line, "
                              "\"intervals\": [times between arrivals, used in turn and "
                              "repeated], \"start\"?: first arrival after start_time, "
                              "\"end\"?: none from start_time + end on, \"missing\"?: "
                              "probability a product is missing, \"yaw\"?: degrees, "
                              "\"jitter\"?: {\"along\", \"lateral\", \"yaw\"}: uniform "
                              "half-widths, \"types\"?: entity types in turn, \"score\"?: "
                              "{\"mean\", \"sd\"}: a normal score clamped to [0, 1], "
                              "\"reject_below\"?: a score below it makes the product "
                              "\"reject_type\" (default REJECT)}. Times in the model's time "
                              "unit, lengths in its length unit. Each product carries lane, "
                              "along, lateral, yaw and score.",
                  quantity="none", kinds=("table",)),
        ParamSpec("release_rule", str, RELEASE_RULES[0],
                  description="Arrival mode \"Release\": \"Levelled\" (push: each working day "
                              "a type's entitlement grows by its per_day, capped at its target; "
                              "whole lots go in while the backlog covers one, the largest "
                              "backlog first, never ahead of it) or \"CONWIP\" (a type goes in "
                              "while its items in process are under its wip_cap; an item counts "
                              "until it is disposed, rework loops included).", quantity="none"),
        ParamSpec("release_plan", list, [],
                  description="Arrival mode \"Release\": one row per entity type: {\"e_type\", "
                              "\"target\": how many in all, \"per_day\" (Levelled), \"lot\"?: "
                              "items per release (Levelled, default 1; the last may be short), "
                              "\"wip_cap\" (CONWIP)}. Rows are tried in order on a tie.",
                  quantity="none", kinds=("table",)),
        ParamSpec("release_day", float, 1.0,
                  description="Arrival mode \"Release\": the length of a day of the plan.",
                  quantity="time", min=0, min_exclusive=True),
        ParamSpec("release_day_unit", str, "days", quantity="none", kinds=("choice",),
                  description="Unit of `release_day`, days unless set; \"base\" also means "
                              "days here: a missing or \"base\" unit takes this default."),
        ParamSpec("workdays_per_week", int, 7,
                  description="Arrival mode \"Release\", Levelled: the first this many days of "
                              "each week of 7 add to the entitlement.",
                  quantity="count", min=1, max=7),
        ParamSpec("release_check", float, 0.0,
                  description="Arrival mode \"Release\": also try a release this often; 0 (the "
                              "default) = only at day starts and exits.", quantity="time", min=0),
        ParamSpec("release_check_unit", str, "base", quantity="none", kinds=("choice",),
                  description="Unit of `release_check`: \"base\" (the model's) or one of its "
                              "quantity's units."),
        ParamSpec("release_when", str, "",
                  description="Arrival mode \"Release\", Levelled: a lot goes in only while this "
                              "condition is true (a pull, e.g. a first station idle), tried at "
                              "the same moments. Empty = always.", quantity="none",
                  kinds=("expression",)),
        ParamSpec("release_on", str, "",
                  description="Arrival mode \"Release\", Levelled: a LOT_DISPATCH whose area "
                              "(`release_on_area`) pulls the release, as a push on a free "
                              "first-phase station. A lot goes in only while the items "
                              "committed to the area (released and not yet in the dispatcher, "
                              "or waiting in the area's buffer) are fewer than its free stations "
                              "x its largest lot; a station seizing a lot is not free. A station "
                              "that changes is read at once. A station counts as free whenever "
                              "its own unit is, even off shift or with its equipment or operator "
                              "busy: give it a capacity schedule, or add a `release_when`, to "
                              "hold the release outside its hours. Empty = no pull.",
                  quantity="none"),
        ParamSpec("release_on_area", str, "",
                  description="Arrival mode \"Release\": the area of `release_on` it watches.",
                  quantity="none"),
        ParamSpec("stall_after", float, 0.0,
                  description="Arrival mode \"Release\", CONWIP: warn once of a type at its cap "
                              "with no item in or out for this long; 0 (the default) = off.",
                  quantity="time", min=0),
        ParamSpec("stall_after_unit", str, "base", quantity="none", kinds=("choice",),
                  description="Unit of `stall_after`: \"base\" (the model's) or one of its "
                              "quantity's units."),
    ),
    factory=lambda env, block: Create(env, block, time_between_arrivals=1, max_arrivals=0),
    family="source", shape="pill",
    duration=True,
    check=check_release_on,
    rename_refs=rename_refs,
    wire_stage=2,           # after the LOT_DISPATCH blocks it may pull for (stage 1)
)


def arrived_at(ctx, entity, dispatcher: str) -> None:
    """*entity* reached the LOT_DISPATCH *dispatcher*: it and anything inside it (a batch made
    on the way, #2292) stop counting as on their way for a CREATE that pulls for it (D2015)."""
    for item in getattr(entity, "batch_elems", None) or ():
        arrived_at(ctx, item, dispatcher)
    mark = entity.__dict__.get("_on_way")
    if mark is not None:
        source = ctx.release_sources.get(mark)
        if source is not None and source.release_on == dispatcher:
            del entity._on_way
            source.arrived()


def release_exit(ctx, entity) -> None:
    """*entity* is disposed: if a releasing CREATE started it (or anything inside it), that
    item leaves its work in process."""
    for item in getattr(entity, "batch_elems", None) or ():
        release_exit(ctx, item)
    on_way = entity.__dict__.pop("_on_way", None)
    if on_way is not None and (source := ctx.release_sources.get(on_way)) is not None:
        source.arrived()
    mark = getattr(entity, "_released", None)
    if mark is not None:
        source = ctx.release_sources.get(mark[0])
        if source is not None:
            del entity._released
            source.released_exit(mark[1])
