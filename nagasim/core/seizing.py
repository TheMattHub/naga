"""Seize/release mechanics shared by SEIZE, RELEASE and PROCESS (ROADMAP 1.2).

One place owns: resolving a name to a resource or a set, the queue discipline's
rank, the wait-for-any over a set's members, what the entity records as held,
and the `entity_seized` / `entity_released` events (always naming the member
actually seized, never the set).

PHASE4 A4 puts the three queue behaviours here too, because all three are
things that happen to a REQUEST: balking (never join), reneging (leave after a
patience) and the release half of a preemption. `QueueBehaviour` carries the
params and counters the two queueing blocks (SEIZE, PROCESS) share; the
semantics are in ARCHITECTURE D54/D55.
"""
from __future__ import annotations

import itertools
import logging

import simpy

from nagasim.core import blocking
from nagasim.core.expressions import ExpressionError, compile_expression
from nagasim.core.resource_manager import LoggedSimpyResource, ResourceSet, _Resource
from nagasim.core.stats import StationStats, Tally
from nagasim.core.block_spec import QUEUE_PARAMS
from nagasim.core.quantities import field_factor, param, scaled
from nagasim.core.timeunits import base_factor
from nagasim.core.utils import timeout_at

log = logging.getLogger(__name__)

__all__ = ["acquire", "acquire_plain", "plain_target", "acquire_worker", "acquire_together", "release", "QueueBehaviour", "balks", "patience_of", "leave",
           "preempt_release", "raise_if_cut", "ON_PREEMPT_MODES", "LEAVE_OUTPUT", "QUEUEING_BLOCK_TYPES"]

# The blocks that queue for a resource, and so carry the queue behaviours.
# Kept as a literal: blocks import this module, so it cannot import the block
# registry; tests/test_block_registry.py checks it equals the SPEC.queueing flags.
QUEUEING_BLOCK_TYPES = ("SEIZE", "PROCESS", "MOTION")

# Outgoing link a balking or reneging entity takes (ARCHITECTURE D54): branch
# index is link order, exactly as for DECIDE, and index 1 is "left without
# service". schema.validate_graph_structured requires it wherever either option is set.
LEAVE_OUTPUT = 1

# What happens to the remaining service of a preempted job (ARCHITECTURE D55).
ON_PREEMPT_MODES = ("resume", "restart")


class QueueBehaviour:
    """Balking/reneging params, counters and the leave path, mixed into the two
    blocks that queue for a resource (SEIZE and PROCESS). PROCESS adds
    `preempt`/`on_preempt` of its own -- only a block that owns the whole
    service can offer the interrupted job a resume (ARCHITECTURE D55)."""

    def init_queue_behaviour(self) -> None:
        self.balk_if = ""
        self.renege_after = ""
        self.renege_time_unit = "base"
        self._renege_factor = 1.0
        self.balked_count = 0
        self.reneged_count = 0
        self.preempted_count = 0
        self.renege_wait = Tally()

    @property
    def target_name(self) -> str:
        """The resource or set this block queues for (PROCESS keeps the name,
        SEIZE the resolved object)."""
        return getattr(self, "resource_name", "") or getattr(getattr(self, "resource", None), "name", "")

    @property
    def queue_behaviour(self) -> bool:
        """True once the block declares any of the three behaviours -- what
        earns it a row in the `queue_summary` frame, and what makes its second
        outgoing link mandatory."""
        return bool(self.balk_if or self.renege_after or getattr(self, "preempt", False))

    def queue_params_dict(self) -> dict:
        return {"balk_if": self.balk_if, "renege_after": self.renege_after,
                "renege_time_unit": self.renege_time_unit}

    def set_queue_params(self, param_dict: dict) -> None:
        self.balk_if = param_dict.get("balk_if", "")
        self.renege_after = param_dict.get("renege_after", "")
        self.renege_time_unit = param_dict.get("renege_time_unit", "base")
        self._renege_factor = field_factor(param(QUEUE_PARAMS, "renege_after"), param_dict,
                                           self.ctx.units, QUEUE_PARAMS)

    def reset_queue_stats(self) -> None:
        """Warm-up hook (called by sim_runner.reset_statistics)."""
        self.balked_count = 0
        self.reneged_count = 0
        self.preempted_count = 0
        self.renege_wait.reset()


def _queue_length(target) -> int:
    """Entities waiting on *target* right now -- a set counts an entity once,
    however many member queues its requests sit in."""
    if target is None:
        return 0
    if isinstance(target, ResourceSet):
        return int(target.queue_len.level)
    return target.waiting


def balks(block, entity) -> bool:
    """Whether *entity* turns away on arrival instead of joining the queue.

    `balk_if` sees the queue it would join as `queue_length`, on top of the
    entity's attributes, the model's variables and TABLE() -- the usual
    expression scope.
    """
    expr = getattr(block, "balk_if", "")
    if not expr:
        return False
    space = getattr(block, "space", None)
    if space is not None:
        # A finite input queue IS the queue this entity would join, so `queue_length`
        # is the places taken -- which is how a loss system is written (D78).
        length = int(space.content.level)
    else:
        length = _queue_length(block.ctx.resource_manager.resolve(block.target_name))
    scope = block.expression_scope(entity, extra={"queue_length": length})
    try:
        return bool(compile_expression(expr).evaluate(scope))
    except ExpressionError as exc:
        raise ExpressionError(f"Block '{block.name}': balk_if: {exc}") from None


def patience_of(block, entity):
    """How long *entity* is willing to wait, or None when it waits for ever.

    An expression in `renege_time_unit` (default the model's base unit), so
    EXPO(15), a per-entity attribute or TABLE("Patience", entity.e_type) all
    work -- the same shape as PROCESS's setup time (PHASE4 A2).
    """
    expr = getattr(block, "renege_after", "")
    if not expr:
        return None
    if "_renege_at" in entity.__dict__:
        return 0.0      # a warm-started wait: `acquire` keeps the deadline it carries (D261)
    try:
        value = float(compile_expression(expr).evaluate(block.expression_scope(entity)))
    except (ExpressionError, TypeError, ValueError) as exc:
        raise ExpressionError(f"Block '{block.name}': renege_after: {exc}") from None
    value = scaled(value, getattr(block, "_renege_factor", 1.0))
    return max(value, 0.0)


def leave(block, entity, reason: str) -> None:
    """Send *entity* out of the block's SECOND output, unserved (D54).

    `entity.left_reason` is an ordinary attribute, so a DECIDE downstream can
    branch on it and the entity log carries it like any other.
    """
    entity.left_reason = reason
    if block.space_aware:
        blocking.drop_reservation(entity)   # PHASE5 O4: a place it will never use
    if reason == "balk":
        block.balked_count += 1
    else:
        block.reneged_count += 1
    block.emit("entity_left_queue", entity=entity, resource=block.target_name, reason=reason)
    if block.ctx.debug:
        log.debug("Entity %s left '%s' (%s) at time %s.", entity.id, block.name, reason, block.env.now)
    try:
        block.forward(entity, LEAVE_OUTPUT)
    except RuntimeError:
        raise RuntimeError(
            f"Block '{block.name}': an entity {reason}ed but the block has no second outgoing "
            f"link; link it to where entities that leave without service go.") from None


def preempt_release(block, entity, target_name) -> None:
    """The units this entity held were taken by a higher-priority job: give
    them back and count the interruption (PHASE4 A4).

    Releasing here is what keeps utilization and busy cost exact -- the entity
    is charged for the time it actually held the resource, and the re-request
    that follows is marked `resumed` so `cost_per_use` is charged once per job.
    """
    block.preempted_count += 1
    block.emit("entity_preempted", entity=entity, resource=target_name)
    release(block, entity, target_name)


def _note_cut(entity, requests, interrupt) -> None:
    """#2020: an interrupt that reached a job at its seize. When one of its *requests* was granted
    and has lost its unit again, the job was preempted in the instant of its grant, before its
    process resumed: noted on the entity for `raise_if_cut`. Any other is a second interrupt of
    the hold it has already given back (two preemptions of one group job in one instant), which
    says nothing about this seize."""
    if any(r.triggered and r not in r.resource.users for r in requests):
        entity._cut = interrupt.cause


def raise_if_cut(entity) -> None:
    """Called first inside a service's own `try`: a job preempted in the instant of its grant
    (#2020) is interrupted here, so it takes the way of a job preempted just after it started."""
    if "_cut" in entity.__dict__:
        raise simpy.Interrupt(entity.__dict__.pop("_cut"))


def _granted_whole(entity, requests):
    """Generator: wait for every one of *requests*, a preemption in the grant's instant noted
    (#2020) rather than raised, so the seize is recorded before the unit is given back."""
    for request in requests:
        while True:
            try:
                yield request
                break
            except simpy.Interrupt as interrupt:
                _note_cut(entity, requests, interrupt)


def acquire(block, entity, target_name, quantity=1, priority=0, *,
            patience=None, preempt=False, resumed=False, member=None, held_since=None):
    """Generator: hold *quantity* units of the resource or set *target_name*.

    Records what the entity actually holds under *target_name*, so a Release
    naming the same set releases the member that was chosen here.

    Returns True once the entity holds the units, False when *patience* ran out
    first and it left the queue with nothing (PHASE4 A4). *member*: of a set,
    the one a warm-started job in service already had (D262), taken without
    asking the set's rule. *preempt* lets the
    request interrupt a lower-priority job in service; *resumed* marks the
    re-request of a job that was itself preempted, which is not a new seize.
    *held_since*: a warm-started job in service holds its units as of then (#362), from
    the moment its requests are made: a preempting request made in the same instant must
    not pick it as its victim (#468).
    """
    target = block.ctx.resource_manager.resolve(target_name)
    if target is None:
        raise RuntimeError(f"Block '{block.name}' has no resource; set resource_name in its params.")

    # Read, do not create: `release` deletes the dict once it empties, and with
    # blocking after service that can happen WHILE this request is still queued
    # (the upstream machine is freed the moment this entity is accepted). The
    # dict is created below, right before it is written to.
    if target_name in getattr(entity, "req_params", {}):
        raise RuntimeError(f"Entity {entity.id} already requested resource '{target_name}'.")

    # Queue discipline "Plan" (PHASE6 W4 P4, D122): None unless a resource of
    # this model uses it, so every other model skips this in one test.
    gates = block.ctx.plan_gates
    if gates is not None and not _plans(target):
        gates = None
    if gates is not None:
        # The gate wait is part of the patience (#210): a renege, at the gate
        # or in the queue, gives the entity's turn up so the rest still run.
        joined = block.env.now
        if not (yield from gates.wait(entity, patience)):
            gates.started(entity)
            return False
        if patience is not None:
            patience = max(patience - (block.env.now - joined), 0.0)

    # Only a ranking resource reads the scope (a set always may: its members
    # decide), so a plain FIFO seize does not build one.
    if block.ctx.bus._subscribers:      # #349: the queue's own order, for a state
        entity._queued = next(block.ctx.queue_seq)
    until = None
    if patience is not None:
        # D261: when this wait gives up, for a state to read; a warm-started wait
        # brings its own and is timed to that very instant.
        until = entity.__dict__.pop("_renege_at", None)
        entity._deadline = block.env.now + patience if until is None else until
    scope = block.expression_scope(entity) if getattr(target, "needs_scope", True) else None
    since = entity._since           # None but for a warm-started entity's first wait
    asked = block.env.now
    if since is not None:
        entity._since = None
    if block.ctx.bus._subscribers:      # D383: when it asked, for a state (not when it arrived:
        entity._asked = block.env.now if since is None else since   # a place may come first)
    if isinstance(target, ResourceSet):
        member, requests = yield from _acquire_from_set(block, target, quantity, priority, scope,
                                                        patience, since, member, until,
                                                        held_since, charged=not resumed)
        granted = member is not None
    else:
        member = target
        # The no-op cases are tested here, not called to find out (speed review A): FIFO's
        # rank is 0, one unit is one plain request, and only a warm start re-keys it.
        rank = 0 if target.discipline == "FIFO" else target.rank_for(scope, since)
        if quantity == 1:
            requests = [target.request(priority=priority, rank=rank, preempt=preempt,
                                       charged=not resumed, scope=scope, since=since)]
        else:
            # D857: more than one unit is granted all at once, so a waiting seize holds nothing.
            requests = target.request_units(quantity, priority=priority, rank=rank,
                                            preempt=preempt, charged=not resumed, scope=scope,
                                            since=since)
        as_of = since if held_since is None else held_since
        if as_of is not None:
            _as_of(target, requests, as_of)
        if patience is None:
            # Waited for here, not in `_wait`: the usual seize has no patience
            # and does not need a second generator to yield through.
            try:
                for request in requests:
                    yield request
            except simpy.Interrupt as interrupt:
                _note_cut(entity, requests, interrupt)
                yield from _granted_whole(entity, requests)
            granted = True
        else:
            try:
                granted = yield from _wait(block, target, requests, patience, until)
            except simpy.Interrupt as interrupt:    # only a granted job is preempted
                _note_cut(entity, requests, interrupt)
                yield from _granted_whole(entity, requests)
                granted = True
    if block.ctx.entity_waits:      # D1232: a granted or a given-up wait is queue time alike
        entity._total_wait = (getattr(entity, "_total_wait", 0.0) + block.env.now
                              - (asked if since is None else since))
    if not granted:
        if gates is not None:
            gates.started(entity)
        return False
    if gates is not None:
        gates.started(entity)

    if block.space_aware:
        # The station has the part now, so whatever machine was still holding it
        # is free -- the zero-buffer case of blocking after service (D78).
        blocking.accept(entity)

    if block.ctx.station_kpis is not None:
        _operator_granted(block.ctx, entity, block.env.now)
    if not hasattr(entity, "req_params"):
        entity.req_params = {}
    entity.req_params[target_name] = {
        "resource": member,
        "requests": requests,
        "set": target if isinstance(target, ResourceSet) else None,
        "seized_at": block.env.now,   # ROADMAP 2.2: start of the busy-cost holding period
    }
    if not resumed and getattr(member, "cost_per_use", 0.0):
        _accrue_usage_cost(block, entity, member, len(requests))
    if block.ctx.debug:
        log.debug("Entity %s acquired '%s' at time %s.", entity.id, member.name, block.env.now)
    if block.ctx.bus._subscribers:      # as `emit`, before the keywords are built
        block.emit("entity_seized", entity=entity, resource=member.name, value=len(requests))  # units (#748)
    if block.space_aware:
        # D169: the station holds the part, but a cobot still placing it
        # finishes its cycle before the job starts.
        yield from blocking.placed(entity)
    return True


def plain_target(block):
    """The resource *block* (a PROCESS) may seize down `acquire_plain`, or None for the full
    path (speed review B). Plain: one unit of a resource (not a set), FIFO, on SimPy's own
    core (no rerank, no fleet dispatch), with no patience, no preemption by this block, no
    finite space in the model and no POWER() reader. Asked once per block, at its first
    entity: the space, the level system and the plan gates are all set up by then. A
    warm-started entity and a resumed job take the full path on their own (`_since`,
    `resumed`)."""
    ctx = block.ctx
    target = ctx.resource_manager.resolve(block.resource_name)
    system = ctx.level_system
    if (type(target) is not LoggedSimpyResource
            or type(target._core) is not _Resource or target.discipline != "FIFO"
            or block.quantity != 1 or block.renege_after or block.preempt or block.space_aware
            or block.with_resources
            or (system is not None and system.reads_power)):
        return None
    return target


def acquire_plain(block, entity, target_name, resource, priority):
    """Generator: `acquire` for a plain resource (`plain_target`) and an entity that is not
    warm-started. The same request, collectors, record in `req_params`, costs and events in
    the same order; only the options `acquire` tests for, and their calls, are left out.
    Always returns True: with no patience the entity waits until it is served."""
    if target_name in getattr(entity, "req_params", {}):
        raise RuntimeError(f"Entity {entity.id} already requested resource '{target_name}'.")
    ctx = block.ctx
    env = block.env
    asked = env._now      # the clock without the property (speed review R3)
    if ctx.bus._subscribers:
        entity._queued = next(ctx.queue_seq)      # #349
        entity._asked = asked                     # D383
    request = resource.request_plain(priority)
    try:
        yield request
    except simpy.Interrupt as interrupt:
        _note_cut(entity, [request], interrupt)
        yield from _granted_whole(entity, [request])
    now = env._now
    if ctx.entity_waits:      # D1232
        entity._total_wait = getattr(entity, "_total_wait", 0.0) + now - asked
    if ctx.station_kpis is not None:
        _operator_granted(ctx, entity, now)
    if not hasattr(entity, "req_params"):
        entity.req_params = {}
    entity.req_params[target_name] = {"resource": resource, "requests": [request], "set": None,
                                      "seized_at": now}
    if resource.cost_per_use:
        _accrue_usage_cost(block, entity, resource, 1)
    if ctx.debug:
        log.debug("Entity %s acquired '%s' at time %s.", entity.id, resource.name, now)
    if ctx.bus._subscribers:
        block.emit("entity_seized", entity=entity, resource=resource.name, value=1)
    return True


def acquire_together(block, entity, names, priority=0, *, patience=None, forced=None,
                     give_up=None):
    """Generator: one unit of every resource or set in *names*, all in the same instant, or
    none while it waits (D1965). The first name is the main resource: a RELEASE naming it gives
    the whole group back.

    The entity waits in the queue of every unit of its main resource, in (priority, arrival)
    order with the seizes of one resource there: one queue per unit (D1967). Its placeholder at
    the head of a queue with a unit free keeps that unit for the group and wakes this process.
    Only once the main resource is kept for it does it join the queues of the other names, as
    of its arrival; until then their units go to whoever asks, a later group included (ruling
    on h10 point 1). It takes the whole group once every name has such a unit. Everything is requested, chosen and
    granted here, in the entity's own process (R1). A placeholder holds no unit; a set's rule
    is asked only at the grant, and the placeholders not chosen are then withdrawn (R2: no
    unit is granted and given back). *forced*: {set name: member name}, that member only, the
    set's rule not asked (as D262). *give_up*: an event on which the wait ends unserved, as
    when *patience* runs out (a lot whose machine fails, #2265). Returns True once held, False
    when *patience* ran out or *give_up* fired first."""
    ctx = block.ctx
    env = block.env
    held = getattr(entity, "req_params", {})
    resolved = []
    for name in names:
        target = ctx.resource_manager.resolve(name)
        if target is None:
            raise RuntimeError(f"Block '{block.name}': unknown resource '{name}'.")
        if name in held:
            raise RuntimeError(f"Entity {entity.id} already requested resource '{name}'.")
        members = None
        if isinstance(target, ResourceSet):
            member = (forced or {}).get(name)
            members = (target.members if member is None
                       else [m for m in target.members if m.name == member])
        resolved.append((name, target, members))
    entity._since = None        # a warm-started wait starts again here
    asked = env.now
    if ctx.bus._subscribers:
        entity._queued = next(ctx.queue_seq)     # #349
        entity._asked = asked                    # D383
    waiter = _Waiter(env)
    places = [_join(resolved[0], priority, waiter, None)]
    deadline = None if patience is None else asked + patience
    while True:
        if len(places) < len(resolved) and _all_grantable(places):
            places += [_join(r, priority, waiter, asked) for r in resolved[1:]]
        if len(places) == len(resolved) and _all_grantable(places):
            break
        waiter.event = env.event()
        if give_up is not None:
            yield waiter.event | give_up
            if waiter.event.triggered or not give_up.triggered:
                continue
            _withdraw(places)
            if ctx.entity_waits:
                entity._total_wait = getattr(entity, "_total_wait", 0.0) + env.now - asked
            return False
        if deadline is None:
            yield waiter.event
            continue
        yield waiter.event | timeout_at(env, deadline)
        if waiter.event.triggered:
            continue
        yield env.timeout(0)        # a unit freed in the expiry instant still wins (D54)
        if len(places) < len(resolved) or not _all_grantable(places):
            _withdraw(places)
            if ctx.entity_waits:
                entity._total_wait = getattr(entity, "_total_wait", 0.0) + env.now - asked
            return False
    picks = _grant(block, places)
    yield env.all_of([request for *_, request in picks])
    now = env.now
    if ctx.entity_waits:      # D1232
        entity._total_wait = getattr(entity, "_total_wait", 0.0) + now - asked
    if block.space_aware:
        blocking.accept(entity)         # the station has the part now (D78)
    if not hasattr(entity, "req_params"):
        entity.req_params = {}
    for name, target, member, request in picks:
        entity.req_params[name] = {"resource": member, "requests": [request],
                                   "set": target if isinstance(target, ResourceSet) else None,
                                   "seized_at": now}
        if getattr(member, "cost_per_use", 0.0):
            _accrue_usage_cost(block, entity, member, 1)
        if ctx.bus._subscribers:
            block.emit("entity_seized", entity=entity, resource=member.name, value=1)
    entity.req_params[picks[0][0]]["together"] = [name for name, *_ in picks[1:]]
    stations = ctx.station_kpis
    if stations is not None:        # D1983, D1984: the main unit is a station
        main = picks[0][2].name
        if main not in stations:
            stations[main] = StationStats(now)
        entity.req_params[picks[0][0]]["group_at"] = now
    if ctx.debug:
        log.debug("Entity %s acquired %s together at time %s.", entity.id,
                  [p[2].name for p in picks], now)
    if block.space_aware:
        yield from blocking.placed(entity)      # D169
    return True


# One number per seize together, the last part of every placeholder's key: two groups that
# arrive in the same instant then have the same order in every queue (second review critical 1).
_GROUP_NUMBERS = itertools.count()


class _Waiter:
    """What a seize together's placeholders wake: `event` is replaced at every new wait."""
    __slots__ = ("event", "number")

    def __init__(self, env):
        self.event = env.event()
        self.number = next(_GROUP_NUMBERS)


def _join(resolved, priority, waiter, since):
    """Placeholders on every unit *resolved* (name, target, its set members or None) may give. Rank 0 on every resource:
    one order for every group in every queue, so two groups never each keep a unit the other
    waits for. *since*: the group's arrival, for names joined once its main resource is kept,
    so they wait in arrival order (D1967)."""
    name, target, members = resolved
    if members is not None:
        mark = target.enqueue(since)    # the set owns its queue statistics, as in a set seize
        units = [(m, m.request(priority=priority, counted=False, waiter=waiter, since=since))
                 for m in members]
    else:
        mark = None
        units = [(target, target.request(priority=priority, waiter=waiter, since=since))]
    for unit, request in units:
        # (priority, arrival, not preempt, group number): a single, with no number, goes first
        # on an exact tie; groups go by number
        request.time = request.time if since is None else since
        request.key = (request.priority, request.time, not request.preempt, waiter.number)
        queue = unit._core.put_queue
        if request in queue:
            queue.remove(request)
            queue.append(request)
    return name, target, units, mark


def _all_grantable(places) -> bool:
    return all(any(unit.grantable(request) for unit, request in units)
               for _name, _target, units, _mark in places)


def _grant(block, places) -> list:
    """Choose a unit per name (a set by its rule, among its grantable members), grant it,
    withdraw the other placeholders and offer every queue touched to its next request."""
    picks = []
    for name, target, units, mark in places:
        if isinstance(target, ResourceSet):
            # One placeholder (a forced member, a set of one): nothing for the rule to choose
            member = (units[0][0] if len(units) == 1
                      else target.choose([u for u, r in units if u.grantable(r)], block.rng))
            target.granted(mark, 1)
        else:
            member = target
        for unit, request in units:
            if unit is member:
                unit.grant_waiting(request)
                picks.append((name, target, member, request))
            else:
                unit.cancel(request)
    for _name, _target, units, _mark in places:
        for unit, _request in units:
            unit.reoffer()
    return picks


def _withdraw(places) -> None:
    """Patience ran out: every placeholder leaves its queue, which may free a head for the
    request behind it."""
    for _name, target, units, mark in places:
        for unit, request in units:
            unit.cancel(request)
        for unit, _request in units:
            unit.reoffer()
        if mark is not None:
            target.left(mark)


def _as_of(resource, requests, since) -> None:
    """#362, #468: the requests of a warm-started entity keep, as their key's time, when it
    seized (a job in service) or asked (a waiting one), not the clock: a preempting request
    made in the same instant neither picks a job in service as its victim nor goes ahead of
    the waiting ones that asked before it, which SimPy's key would order by the preempt flag."""
    if since is None:
        return
    queue = resource._core.put_queue
    for request in requests:
        request.time = since
        request.key = (request.priority, since, not request.preempt)
        if request in queue:        # still waiting: back in its place by the new key
            queue.remove(request)
            queue.append(request)


def _plans(target) -> bool:
    """Whether *target* (a resource, or any member of a set) uses "Plan"."""
    members = target.members if isinstance(target, ResourceSet) else (target,)
    return any(member.discipline == "Plan" for member in members)


def acquire_worker(block, entity, priority=0):
    """Generator (PHASE6 W3-M3, D114): a worker from *block*'s `worker_fleet`
    -- one with `worker_skill` when set -- walks EMPTY on the network to the
    block's `node` and stays there, 'handling', until `release` names the fleet.

    Requested only AFTER the block's own resource, so no worker ever idles at a
    station waiting for its machine. The hold is recorded like any seize, so
    busy cost runs from the grant (the walk is part of the job) and a RELEASE
    naming the fleet ends it.
    """
    fleet = block.ctx.fleets.get(block.worker_fleet)
    if fleet is None:
        raise RuntimeError(f"Block '{block.name}': unknown worker fleet '{block.worker_fleet}'. "
                           f"Declare it under \"fleets\" with kind \"worker\".")
    if not block.node:
        raise RuntimeError(f"Block '{block.name}': a worker needs the block's `node` to walk to.")
    if fleet.name in getattr(entity, "req_params", {}):
        raise RuntimeError(f"Entity {entity.id} already requested resource '{fleet.name}'.")
    request, mover = yield from fleet.acquire(block, entity, block.node, priority,
                                              skill=block.worker_skill or None)
    seized_at = block.env.now
    if block.space_aware:
        blocking.accept(entity)      # a worker-only station takes the part here (D78)
        yield from blocking.placed(entity)    # ... once a cobot has put it down (D169)
    _accrue_usage_cost(block, entity, fleet.resource, 1)
    yield from fleet.drive(mover, block.node, loaded=False, block=block)
    mover.enter("handling", block.env.now)
    if block.ctx.station_kpis is not None:
        _operator_granted(block.ctx, entity, seized_at)
    if not hasattr(entity, "req_params"):
        entity.req_params = {}
    entity.req_params[fleet.name] = {"resource": fleet.resource, "requests": [request],
                                     "set": None, "seized_at": seized_at,
                                     "mover": mover, "fleet": fleet}


def _operator_granted(ctx, entity, now) -> None:
    """The job's first seize after its group's grant ends the group's wait for the operator
    (D1984); a later seize, the operator again for the unload, is not counted."""
    for info in (entity.__dict__.get("req_params") or {}).values():
        since = info.pop("group_at", None)
        if since is not None:
            ctx.station_kpis[info["resource"].name].waits.add(now - since)


def _wait(block, resource, requests, patience, until=None):
    """Wait for every request, giving up after *patience* (a number: `acquire`
    waits for ever itself).

    Tie rule (ARCHITECTURE D54): a grant that lands in the SAME instant as the
    patience expiry wins, which is what the zero-delay re-check buys -- without
    it the winner would depend on which of the two events SimPy happened to
    schedule first.

    ponytail: a patience timer that is never needed stays in SimPy's event
    queue as a no-op (SimPy has no cancel), so a run with no time limit can
    drain up to one patience later than it otherwise would. Cheap to avoid
    where it matters (the timer is only armed when the entity actually waits);
    give a reneging model a run length.
    """
    env = block.env
    if _granted(requests):       # a free unit: granted in this instant, no wait at all
        yield env.all_of(requests)
        return True
    yield env.all_of(requests) | (env.timeout(patience) if until is None
                                  else timeout_at(env, until))
    if not _granted(requests):
        yield env.timeout(0)     # the tie rule: let this instant finish first
    if _granted(requests):
        # A FRESH condition every time: when the timer wins the race above,
        # SimPy strips the old one's callbacks off the requests recursively
        # (Condition._remove_check_callbacks), so reusing it would wait for an
        # event that can no longer fire.
        yield env.all_of(requests)
        return True
    resource.cancel_all(requests)
    return False


def _granted(requests) -> bool:
    """Whether every request has been given its unit.

    The REQUESTS, not the AllOf over them: a request that SimPy granted earlier
    in this same instant is already `triggered`, while the condition only fires
    once that request is processed. Waiting for the condition here would make
    the tie rule depend on the order SimPy happened to schedule two events at
    the same timestamp (ARCHITECTURE D54).
    """
    return all(request.triggered for request in requests)


def _acquire_from_set(block, rset, quantity, priority, scope, patience=None, since=None,
                      forced=None, until=None, held_since=None, charged=True):
    """Pick a member with enough free units; if there is none, queue on ALL of
    them and take the first that comes through.

    The set owns the queue statistics for both paths (member requests are made
    with counted=False), so an entity queued on three members is one entity in
    one queue, and the losing requests leave no trace (D860): a request granted
    in the same instant as the winner is released with no seize and no busy
    time, one still queued is cancelled through the wrapper, which un-counts it.

    With quantity > 1 each member's requests are one group, granted all at once
    (D856), so the entity holds no unit of any member until one member can serve
    it whole. *charged* False: a preempted job resuming, not a new seize (#1284).

    Returns (None, []) when *patience* ran out while the entity was pending on
    every member (PHASE4 A4): all the pending halves are cancelled, so a renege
    against a set leaves no more trace than a losing half does.
    """
    enqueued_at = rset.enqueue(since)
    # *forced* (D262): neither the rule, its cursor nor its random draw is touched.
    member = (rset.pick(quantity, block.rng) if forced is None
              else next(m for m in rset.members if m.name == forced))

    if member is not None:
        requests = member.request_units(quantity, priority=priority,
                                        rank=member.rank_for(scope, since), counted=False,
                                        charged=charged, scope=scope)
        _as_of(member, requests, held_since)
        for request in requests:
            yield request
    else:
        pending = {m: m.request_units(quantity, priority=priority, rank=m.rank_for(scope, since),
                                      counted=False, charged=charged, scope=scope)
                   for m in rset.members}
        groups = {m: block.env.all_of(reqs) for m, reqs in pending.items()}
        if patience is None:
            yield block.env.any_of(list(groups.values()))
        else:
            yield block.env.any_of(list(groups.values()) + [
                block.env.timeout(patience) if until is None else timeout_at(block.env, until)])
            if not any(_granted(reqs) for reqs in pending.values()):
                yield block.env.timeout(0)      # same tie rule as _wait
            if not any(_granted(reqs) for reqs in pending.values()):
                for loser, reqs in pending.items():
                    loser.cancel_all(reqs)
                rset.left(enqueued_at)
                return None, []
        # Member order breaks a tie when two members come free in the same instant.
        member = next(m for m in rset.members if _granted(pending[m]))
        requests = pending.pop(member)
        for loser, reqs in pending.items():
            loser.cancel_all(reqs)

    rset.granted(enqueued_at, quantity)
    return member, requests


def _accrue_usage_cost(block, entity, member, quantity):
    """Entity's share of `cost_per_use` (ROADMAP 2.2, one unit per granted
    request, mirroring how the resource's own `seize_count` counts). Clipped to
    the post-warm-up period the same way the resource's own counter is (it
    resets to 0 at warm-up), so the entity shares stay in conservation with it."""
    rate = getattr(member, "cost_per_use", 0.0)
    if rate and block.env.now >= block.ctx.warmup:
        entity.add_cost(rate * quantity)


def _accrue_busy_cost(block, entity, member, quantity, seized_at):
    """Entity's share of `cost_busy` for the time it held *quantity* units of
    *member*, from *seized_at* (ROADMAP 2.2). Clipped to start no earlier than
    warm-up, exactly like the resource's own `busy` collector (reset at
    warm-up, keeping its level) -- so entity shares sum to the resource's own
    Busy Cost when no entity is still mid-service at report time."""
    rate = getattr(member, "cost_busy", 0.0)
    if not rate:
        return
    start = max(seized_at, block.ctx.warmup)
    end = block.env.now
    if end <= start:
        return
    # The conversion is fixed once the model is built (the resource's
    # `cost_time_unit` is set when it is created, the model's units before
    # that), so it is worked out at the resource's first charge and kept.
    conv = member.busy_cost_conv
    if conv is None:
        conv = member.busy_cost_conv = base_factor("time", member.cost_time_unit, block.ctx.units)
    entity.add_cost(rate * quantity * (end - start) / conv)


def release(block, entity, target_name):
    """Release everything the entity holds under *target_name*, and, for the main resource of a
    seize together, every unit of the group it still holds."""
    info = getattr(entity, "req_params", {}).get(target_name)
    if info is None:
        raise ValueError(f"Entity {entity.id} has no resource '{target_name}' to be released.")
    together = info.get("together")
    if together:
        _release_one(block, entity, target_name, info)
        for name in together:
            if name in getattr(entity, "req_params", {}):
                _release_one(block, entity, name, entity.req_params[name])
        return
    _release_one(block, entity, target_name, info)


def _release_one(block, entity, target_name, info):
    if info.get("vehicle"):
        # D839: a vehicle a TRANSPORT kept (D835) is not a seize: no busy cost, no
        # schedule-log row, as for every TRANSPORT; freed where it stands.
        del entity.req_params[target_name]
        if not entity.req_params:
            del entity.req_params
        info["fleet"].release_held(info, block, entity)
        return

    plate = info.get("plate")
    if plate is not None:       # a LOT_DISPATCH's plate (D1986): its count drops
        plate[0].unplated(plate[1])
        if not info["requests"]:
            # No limit: it held no unit, so no seize to close: no cost, no released event, no
            # schedule row (review h17 N1).
            del entity.req_params[target_name]
            if not entity.req_params:
                del entity.req_params
            return
    member = info["resource"]
    if getattr(member, "cost_busy", 0.0):       # tested here, not called to find out (review A)
        _accrue_busy_cost(block, entity, member, len(info["requests"]),
                          info.get("seized_at", block.env.now))
    mover = info.get("mover")
    if mover is not None:
        # A worker (W3-M3): its fleet puts it back among the idle and parks it.
        fleet = info["fleet"]
        fleet.free(info["requests"][0], mover, block=block, entity=entity)
        fleet.park_home(mover, block=block)
    else:
        for request in info["requests"]:
            member.release(request)
        if info["set"] is not None:
            info["set"].released(len(info["requests"]))
        if block.ctx.bus._subscribers:
            block.emit("entity_released", entity=entity, resource=member.name,
                       value=len(info["requests"]))   # units (#748)
    if block.ctx.debug:
        log.debug("Entity %s released resource '%s' at time %s.", entity.id, member.name, block.env.now)

    if block.ctx.schedule_log is not None:
        # PHASE6 W4 P2, ARCHITECTURE D120: one row per hold, recorded here so
        # SEIZE, PROCESS and a worker fleet's release (D114) all feed the same
        # log through the one place a hold actually ends. *member* is always
        # the resolved resource, so a set names the member, never the set
        # (matching `entity_seized`/`entity_released`); "Setup" is 0.0 unless
        # PROCESS's `_changeover` stashed this hold's changeover share on
        # `info["setup"]`.
        block.ctx.schedule_log.append({
            "Order": getattr(entity, "order_id", None),
            "Entity": entity.id,
            "Entity Type": entity.e_type,
            "Block": block.name,
            "Resource": member.name,
            "Unit": mover.unit if mover is not None else None,
            "Start": info.get("seized_at", block.env.now),
            "End": block.env.now,
            "Setup": info.get("setup", 0.0),
        })

    del entity.req_params[target_name]
    if not entity.req_params:      # remove the dict entirely once it is empty
        del entity.req_params
