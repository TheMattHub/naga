"""Entity-lifecycle trace recorder (M4a): a bus subscriber that stores
`entity_created` / `entity_moved` / `entity_disposed` / `entity_seized` /
`entity_released` / `resource_state` events for later playback (ARCHITECTURE
10.2 - the engine emits, listeners are pure consumers). Stdlib only, no UI
toolkit/pandas dependency.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

__all__ = ["DEFAULT_MAX_EVENTS", "MAX_EVENTS_RANGE", "WINDOW_MAX_EVENTS", "SPACED_CAP_FACTOR", "TraceEvent", "TraceRecorder", "cap_for"]

# The post-game recording's cap (PHASE6 L1): a named constant, not a bare
# literal on the default argument, so a test can monkeypatch it to force
# truncation without waiting for that many real events.
# 250k since 2026-10-05 (was 50k): an animated floor writes a cycle phase per arm
# segment, and 50k was under six simulated hours of the automation floor template.
# Measured at 250k: about 40 MB more, a second to load, 0.1-0.2 s for a backward seek.
DEFAULT_MAX_EVENTS = 250_000
# Agents of one population a run records (`simulation.agents.trace_agents`, D75; 200 until
# D2143 measured the bundled models: 2,000 trees take 3% of the event budget).
DEFAULT_TRACE_AGENTS = 2000
# The caps a person may choose for a recording: the film's and the Run dialog's range, and the
# player's `--max-events` (D1888). Past the top a recording holds gigabytes.
MAX_EVENTS_RANGE = (DEFAULT_MAX_EVENTS, 4_000_000)
# A player's window (`--from/--to`, D1900) records from 0 to its end, so the state at its start is
# the run's own: without `--max-events` it may hold this many (about 250 MB in memory).
WINDOW_MAX_EVENTS = 1_000_000
# #2146 (D1840): a model with vehicle spacing records each wait as a stop and a start again, and
# a stretch to the next segment as its own leg: terminal_quay_to_yard writes 287k events (241k
# without spacing) even with a leg's stretches merged, so its standard recording is twice as long.
SPACED_CAP_FACTOR = 2

_RECORDED_EVENTS = {
    "entity_created", "entity_moved", "entity_disposed", "entity_absorbed",
    "entity_seized", "entity_released", "resource_state",
    # PHASE4 E1: where each vehicle of a mover fleet is driving, so playback
    # animates it along the real polyline without any live engine state.
    "mover_moved",
    # PHASE4 T2 (D75): one trajectory BREAKPOINT per level per re-evaluation.
    # A level is piecewise linear between two of them, so playback draws the
    # exact curve from the corners alone.
    "level_changed",
    # PHASE5 AB-3: an agent's state (every firing) and its current motion
    # segment (every placement and move_to), capped at `trace_agents`;
    # PHASE6 C5: a removal, so playback drops the token.
    "agent_state", "agent_moved", "agent_removed",
    # PHASE6 A5: a link made or dropped between two traced agents of one
    # population (`entity_id` and `value` the two indices).
    "agent_linked", "agent_unlinked",
    # #2381: `value` agents of population `target` are alive, whenever that changes in a
    # population the budget records only a part of.
    "agent_count",
    # Automation sub-project 1 (D156): one MOTION segment start; read by 3D,
    # sub-project 5.
    "cycle_phase",
    # Automation sub-project 2 (D164-D165): a vehicle's state of charge when it
    # is released, and when a charge starts and ends -- a stepped SoC bar and
    # the occupied points of a charger in playback.
    "battery", "charge_start", "charge_end",
    # Automation sub-project 3 (D169): a cobot's pick or place cycle starting
    # at a station; read by 3D, sub-project 5.
    "tend",
    # D608: a variable an asset's picture follows, at each write (`resource` its
    # name, `value` its new value).
    "variable_changed",
    # D734: a part's stage on a CONVEYOR (`x0` -> `x1` along the belt in
    # `duration`, `value` the spacing), so playback places it without the belt.
    "belt_stage",
    # D1347: a CONVEYOR photo-eye fired for a part (`state` the edge, `value` the eye's index).
    "eye",
    # #2061: a part enters an area link (D1369) and rides it for `duration` from `block` (the
    # source) to `target`; its `entity_moved` came with zero duration when it was forwarded.
    "link_transit",
    # #2062: a part waits at an area link from `block` to `target`: `state` "in", at the source
    # until the full link has a place; "out", at the link's end, its delay over, until the target
    # takes it; "taken", the target did.
    "link_wait",
    # D1785: a PICKCELL's cup takes a product off a belt or puts it into a pocket.
    "grip", "release",
    # D1800: an item put on a FLOWBELT (its abscissa, lateral offset and yaw) or the belt's speed
    # changing (no entity), so playback poses every item from the odometer.
    "belt_pose",
}
_AGENT_EVENTS = ("agent_state", "agent_moved", "agent_removed", "agent_linked", "agent_unlinked",
                 "agent_count")


def trace_cap(layout) -> int:
    """How many agents of one population *layout*'s runs record (D75, D2143)."""
    simulation = layout.get("simulation") if isinstance(layout, dict) else None
    agents = (simulation or {}).get("agents") or {}
    cap = agents.get("trace_agents")
    return DEFAULT_TRACE_AGENTS if cap is None else int(cap)     # null is the default (#2377)


def cap_for(layout, max_events: int | None = None) -> int:
    """The recording cap for *layout*: *max_events* (None: `DEFAULT_MAX_EVENTS`); the standard
    cap, given or by default, is `SPACED_CAP_FACTOR` times larger when the layout's path network
    turns vehicle spacing on (#2146, D1840). A longer cap the caller chose stands as it is."""
    from nagasim.core.spacing import spacing_spec

    cap = DEFAULT_MAX_EVENTS if max_events is None else max_events
    network = layout.get("network") if isinstance(layout, dict) else None
    if cap == DEFAULT_MAX_EVENTS and spacing_spec(network) is not None:
        return cap * SPACED_CAP_FACTOR
    return cap


@dataclass(frozen=True, slots=True)
class TraceEvent:
    t: float
    kind: str
    entity_id: int
    e_type: str
    block: str
    target: str | None
    # Link transfer delay (ROADMAP 1.5): 0.0 means an instant move, exactly as
    # before; > 0.0 means the entity is in transit from `block` to `target`
    # during (t, t + duration) -- see playback.Timeline.
    duration: float = 0.0
    # resource_state only (ROADMAP 2.3 part C, core/resource_manager.py
    # `emit_state`): the resource named, its new state ("capacity"/"down"/
    # "up") and the value that goes with it (a capacity number, or 1/0 for
    # down/up). Defaulted so an older trace (pickled, or built by hand in a
    # test) still loads with no resource_state events in it.
    # entity_absorbed: the carrier's id when a carrier BATCH loads the member
    # (D819, `_common.absorb_member`), else 0.0. The plant log (D461) reads any
    # value > 0 as that id, so no other emitter may set `value` on an absorption.
    resource: str | None = None
    state: str | None = None
    value: float = 0.0
    # Geometry (PHASE4 E1): the network node list this move follows, and the
    # part of `duration` actually spent driving along it (the rest is loading
    # or unloading at the far end). Empty/0.0 on every event of a model with no
    # path network -- and on every trace recorded before this -- in which case
    # `travel` means the whole duration, exactly as before.
    path: tuple = ()
    travel: float = 0.0
    # entity_moved only (PHASE4 T4, D77): which OUTGOING branch of `block` the
    # entity took. Two parallel links to the same target differ only by this,
    # so playback animates each along the curve it belongs to. -1 on an older
    # trace and on every other event kind.
    branch: int = -1
    # mover_moved under vehicle spacing (D1731): `x0`, `x1` are the fractions of the path's
    # length the leg starts and ends at; both 0.0 (every other leg) is the whole path. On a
    # two-lane segment (D1742) `y0` is how far right of its direction the vehicle drives (plan
    # units) and `y1` the share of the segment it eases in and out over at each end, plus 2 when
    # it keeps its lane at its start and 4 at its end, driving straight on there (#2306).
    # agent_moved only (PHASE5 AB-3): the motion segment's endpoints; `target`
    # carries the population name, `entity_id` the agent's index, `duration`
    # (t1 - t0) and `path` (a network mover's node list, empty for a straight
    # line) are the existing fields. agent_state reuses `state` (the agent's
    # new state name), `e_type` (its agent type name) and, PHASE6 A2, `resource`
    # for the population's own color_by category (None with no color_by).
    x0: float = 0.0
    y0: float = 0.0
    x1: float = 0.0
    y1: float = 0.0
    # belt_stage only, state "merge" (D854): the id of the part a merged part lands
    # behind on the belt, -1 for none or any other event.
    ahead: int = -1
    # entity_seized / entity_released of a fleet only (#1470): the unit seized or released, so
    # playback knows which unit carries which entity; on an entity_moved ride on a fleet's
    # vehicle (D1959, `resource` the fleet) the unit it rides; -1 for any other event.
    unit: int = -1


class TraceRecorder:
    """`env.ctx.bus.subscribe(recorder)`; then read `.events`.

    Stops recording silently past `max_events` instead of growing without
    bound over a long or runaway replication; `.truncated` flags that it happened.

    *max_events* None (the default) uses `DEFAULT_MAX_EVENTS`, looked up here
    rather than bound as the parameter's default so a test can monkeypatch the
    module constant and have it take effect on the next plain `TraceRecorder()`
    (used e.g. by the live game's post-game recording, PHASE6 L1).

    *until* keeps no event after that time (a player's window, D1900): the run goes on, the
    recording ends there, and that is not `truncated`.
    """

    def __init__(self, max_events: int | None = None, until: float | None = None):
        self.max_events = DEFAULT_MAX_EVENTS if max_events is None else max_events
        self.until = until
        self.events: list[TraceEvent] = []
        self.truncated = False
        # #2146: each vehicle's last spaced stretch and where it sits in `events`, to extend.
        self._stretches: dict[tuple, tuple[int, TraceEvent]] = {}

    def __call__(self, name, *, block=None, entity=None, t=0.0, target=None, resource=None,
                 duration=0.0, state=None, value=0.0, path=(), travel=None, unit=-1,
                 next_index=-1, pop=None, index=-1, e_type="", x0=0.0, y0=0.0, x1=0.0, y1=0.0,
                 color=None, fleet=None, ahead=-1, **_):
        if name not in _RECORDED_EVENTS:
            return
        if self.until is not None and t > self.until:
            return
        if len(self.events) >= self.max_events:
            self.truncated = True
            return
        if name in _AGENT_EVENTS:
            # PHASE5 AB-3: `pop`/`index` name the agent (AgentSystem.py has no
            # `block`/`entity`, so these ride the existing target/entity_id
            # fields under their own kwargs); PHASE6 A2's `color` rides the
            # otherwise-unused `resource` field (agent_state only).
            self.events.append(TraceEvent(
                t=t, kind=name, entity_id=index, e_type=e_type, block="", target=pop,
                resource=color, state=state, duration=duration, path=tuple(path),
                travel=duration if travel is None else travel, x0=x0, y0=y0, x1=x1, y1=y1,
                value=value))
            return
        if name == "mover_moved":
            # One vehicle of a fleet (PHASE4 E1): `entity_id` is the unit index
            # within the fleet, `target` the fleet name, so the existing fields
            # carry it with no new ones.
            event = TraceEvent(
                t=t, kind=name, entity_id=unit, e_type="", block=block.name if block else "",
                target=resource, resource=resource, state=state, duration=duration,
                path=tuple(path), travel=duration if travel is None else travel, x0=x0, x1=x1,
                y0=y0, y1=y1)
            key = (resource, unit)
            last = self._stretches.get(key)
            if last is not None and _continues(last[1], event):
                index, before = last
                # The list may have been handed over and replaced (a live feed drains it):
                # then the stretch is recorded on its own, as before.
                if index < len(self.events) and self.events[index] is before:
                    end = event.t + event.duration
                    merged = replace(before, x1=event.x1, duration=end - before.t,
                                     travel=end - before.t)
                    self.events[index] = merged
                    self._stretches[key] = (index, merged)
                    return
            self._stretches[key] = (len(self.events), event)
            self.events.append(event)
            return
        if name in ("battery", "charge_start", "charge_end"):
            # `entity_id` is the unit index, `target` the fleet, `value` the
            # SoC; `resource` is the charger (the fleet itself for "battery").
            self.events.append(TraceEvent(
                t=t, kind=name, entity_id=unit, e_type="", block="", target=fleet,
                resource=resource, value=value))
            return
        if name == "tend":
            # `entity_id` is the unit index, `target` the fleet, `resource` the
            # station and `state` "pick" or "place".
            self.events.append(TraceEvent(
                t=t, kind=name, entity_id=unit, e_type="", block="", target=fleet,
                resource=resource, state=state, duration=duration))
            return
        if name == "cycle_phase":
            # `state` is the segment kind, `value` its index in the cycle. A PICKCELL (D1785)
            # also gives the tool's pose when the segment ends: `x0`, `y0` on the floor plan,
            # `x1` its height, `y1` its yaw (metres, degrees); every other emitter leaves 0.
            self.events.append(TraceEvent(
                t=t, kind=name, entity_id=entity.id, e_type=getattr(entity, "e_type", "Unknown"),
                block=block.name, target=None, duration=duration, state=state, value=value,
                x0=x0, y0=y0, x1=x1, y1=y1))
            return
        if name in ("grip", "release"):
            # D1785: `value` the cup, `unit` the pocket and `ahead` the carrier's id (-1 on a
            # grip), `x0`, `y0`, `x1` the cup on the floor plan and its height, `y1` the yaw.
            self.events.append(TraceEvent(
                t=t, kind=name, entity_id=entity.id, e_type=getattr(entity, "e_type", "Unknown"),
                block=block.name, target=None, state=name, value=value, unit=unit, ahead=ahead,
                x0=x0, y0=y0, x1=x1, y1=y1))
            return
        if name == "belt_pose":
            # D1800: `x0` the item's abscissa and `y0` its lateral offset (metres), `y1` its yaw
            # (degrees, clockwise as the floor's), `value` the belt's speed from now (metres per
            # model time unit); entity_id -1 is a speed change of the belt alone.
            self.events.append(TraceEvent(
                t=t, kind=name, entity_id=entity.id if entity is not None else -1,
                e_type=getattr(entity, "e_type", "") if entity is not None else "",
                block=block.name, target=None, value=value, x0=x0, y0=y0, y1=y1))
            return
        section = getattr(block, "trace_as", None) if name in ("belt_stage", "eye") else None
        if name == "belt_stage":
            # `state` is the stage, `x0`/`x1` distances from the belt's entry (D734).
            belt_name = block.name
            if section is not None:
                # D1861: a station's belt section rides on its parent belt; a part handed to
                # the station stays drawn where it stands until the next section takes it.
                if state == "off" and not section["last"]:
                    return
                belt_name, x0, x1 = section["belt"], x0 + section["offset"], x1 + section["offset"]
            self.events.append(TraceEvent(
                t=t, kind=name, entity_id=entity.id, e_type=getattr(entity, "e_type", "Unknown"),
                block=belt_name, target=None, duration=duration, state=state, value=value,
                x0=x0, x1=x1, ahead=ahead))
            return
        if name == "eye":
            if section is not None:         # the parent belt's own eye index
                value = float(section["eyes"][int(value)])
            self.events.append(TraceEvent(
                t=t, kind=name, entity_id=entity.id, e_type=getattr(entity, "e_type", "Unknown"),
                block=section["belt"] if section is not None else block.name, target=None,
                state=state, value=value))
            return
        if name == "link_wait":            # #2062
            self.events.append(TraceEvent(
                t=t, kind=name, entity_id=entity.id, e_type=getattr(entity, "e_type", "Unknown"),
                block=block.name, target=target, state=state, branch=next_index))
            return
        if name in ("resource_state", "level_changed", "variable_changed"):
            # Both are emitted with block=None (core/resource_manager.py,
            # core/levels.py): no entity, no block, just the record named by
            # `resource` and its new state or value.
            self.events.append(TraceEvent(
                t=t, kind=name, entity_id=-1, e_type="", block="", target=None,
                resource=resource, state=state, value=value))
            return
        # Seize/Release name the resource via `resource=`, not `target=` (that
        # kwarg is entity_moved's next-block name); TraceEvent.target carries
        # either, so playback has one field to read regardless of event kind.
        # PHASE6 H4: entity_created never otherwise sets target/value, so an
        # entity created with `entity.agent` set (CREATE `population`, or an
        # agent's `enter`) rides its (population, index) there -- letting
        # playback colour that entity's token by its agent's state, with no
        # change to a trace for an entity with no agent.
        agent = getattr(entity, "agent", None) if name == "entity_created" else None
        self.events.append(TraceEvent(
            t=t,
            kind=name,
            entity_id=entity.id if entity is not None else -1,
            e_type=getattr(entity, "e_type", "Unknown"),
            block=block.name,
            target=agent[0] if agent is not None else (target if target is not None else resource),
            # D1959: a ride on a fleet's vehicle names the fleet here (and the unit below).
            resource=resource if target is not None and name == "entity_moved" else None,
            duration=duration,
            path=tuple(path),
            travel=duration if travel is None else travel,
            branch=next_index,
            value=float(agent[1]) if agent is not None else value,
            unit=unit,
        ))


def _continues(before: TraceEvent, event: TraceEvent) -> bool:
    """#2146: *event* is the next stretch of the spaced leg *before* (D1731) on the same segment,
    lane, state and order, starting where and when *before* ends: the vehicle drove on without
    stopping, at the segment's one speed, so one leg from `before.x0` to `event.x1` draws it at
    the same place at every instant. A stop between them is its own stationary event, so never
    merged; a leg with no span (spacing off, a gantry) is never merged either."""
    return (before.x1 > before.x0 and event.x1 > event.x0 and before.path == event.path
            and before.state == event.state and before.block == event.block
            and before.y0 == event.y0 and before.y1 == event.y1
            and abs(event.x0 - before.x1) <= 1e-9
            and abs(event.t - (before.t + before.duration)) <= 1e-9 * max(1.0, abs(event.t)))
