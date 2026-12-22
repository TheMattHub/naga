"""The tape of a run (PHASE7 7.7, D197): what a view draws, sampled at a fixed step,
with every coordinate resolved.

A renderer that cannot run the engine (the HTML player) draws from a tape and from
nothing else. Everything in it is read from `Timeline.state_at` and the derivations
beside it (`core/playback.py`): this module reduces no trace event itself
(ARCHITECTURE section 6, rule 13). Between two samples the renderer may only hold a
discrete value and blend a position or a level, so a count is at most one step old.

    run = TapeWriter(layout, "schematic").run(recorder)
    run["scene"]      what does not move: blocks, links, segments, the name tables
    run["t"]          the sample times, duration * k / samples
    run["frames"]     one dict per sample (keys below); names are indices into the scene

Frame keys, each left out when empty:
    n, s    per drawn block: entities in it, and in service
    st      per drawn block: its lamp ("" for none)
    u       {block: [[label, units], ...]}              unit counts
    q       {block: [[type, ...], [type, ...]]}         first ROW (+ seats) waiting, first ROW serving
    qi      {block: [[id, ...], [id, ...]]}             the same rows' entity ids (a click follows one)
    r       [[resource, state, busy, capacity], ...]
    lv      {level: value}
    k       [created, completed]
    tok     [[id, type, x, y], ...]                     entities on a delayed link (tokx: the rest)
    veh     [[fleet, unit, x, y, heading, state(, id)], ...]   id: the entity holding the unit (#1470)
    ag      [[population, index, x, y, colour], ...]    layout view only (agx: the rest)
    mv      [[type, source block, target block, t], ...]   moves since the sample before,
            each at its own time t (mvx: their number, when over MAX_MOVES)
    cr      [[floor x, floor y, hook x, hook y, carrying], ...]   per scene crane (layout view)

What the 2D drawing added for stock yards and cranes (Q2) is read once per run by the display modules the
editor draws with, and written into the scene as exact series and intervals, so the player
only looks a time up in them: `slots` (queue-row slots, `queuerow.held_series` and
`overflow_instants`, D1113), `piles` (stock areas, each entity's stay on its pile from its
landing to its leaving, `stockpiles`, D1111/D1146), `cranes` (`cranes.hook_at` per frame,
D1110/D1112) and `grp` (who is inside what, `grouping.Grouping`, D1147/D1148). A crane lift
changes the drawn rows as the editor's does: the load stays in its source row until the grab
and is in its target row from the landing (`n` and `s` stay the run's).
"""
from __future__ import annotations

import bisect
import math
import re

import nagasim.settings.color_palette as cp
from nagasim.core import cranes as cr
from nagasim.core import graphics, playback, queuerow
from nagasim.core import stockpiles as sp
from nagasim.core import pallets
from nagasim.core.grouping import Grouping
from nagasim.core.network import (block_place, build_network, near_neighbours, on_plan, plan_place,
                                  point_on_path)
from nagasim.core.playback import Timeline
from nagasim.core.seizing import QUEUEING_BLOCK_TYPES

__all__ = ["SAMPLES", "MIN_SAMPLES", "MAX_TOKENS", "MAX_MOVES", "ROW", "VIEWS", "TapeWriter",
           "default_view"]

SAMPLES = 2000          # steps of a tape; a 60 s playback shows about 33 a second
MIN_SAMPLES = 250       # the fewest the size limit may leave (`player.MAX_BYTES`)
MAX_TOKENS = 250        # moving entities, and agents, listed per frame; past it a count
MAX_MOVES = 200         # moves listed per step; past it the badges alone carry the step
ROW = 12                # entities shown in a queue or service row; past it "+N"
VIEWS = ("schematic", "layout")

# A block's box: the schematic's cell in canvas units, a name-tag sized place on the
# floor plan in layout units (metres once the model declares a scale).
_BOX = {"schematic": (120.0, 60.0), "layout": (6.0, 3.0)}
# `instantiate` names a whole-model asset "submodel_N"; its description reads better
# (the rule of the editor's canvas, which the engine cannot import).
_AUTO_NAME = re.compile(r"submodel_\d+")


def block_label(name: str, description: str = "") -> str:
    """What a block is called on the page (a name tag, a bottleneck callout): the description
    of an auto-named submodel; a snake_case id ("get_bay") as words ("Get bay"), since a
    viewer's reader is not the modeller; any other name as written. Blocks have no label
    field of their own, and a description is a sentence, not a label."""
    if description and _AUTO_NAME.fullmatch(name):
        return description
    if "_" in name:
        words = name.replace("_", " ").strip()
        return words[:1].upper() + words[1:] if words else name
    return name


_STORING = ("BUFFER", "STORE")
# The editor's crane and pile look (`product/ui/cranes2d.py`, which the engine cannot
# import): the oblique "up", the trolley's height and the default paints.
OBLIQUE = (-0.5, -0.866)
TROLLEY_HEIGHT_M, TROLLEY_HEIGHT_SHARE = 1.8, 0.35
CRANE_COLOUR, PILE_COLOUR = "#F2C14E", "#8A939E"


def trolley_height(crane: dict) -> float:
    """A crane's trolley height in plan metres: TROLLEY_HEIGHT_M, less on a short bridge."""
    x0, y0, x1, y1 = crane["runway"]
    span = (y1 - y0) if cr.crane_axis(crane) == "x" else (x1 - x0)
    return min(TROLLEY_HEIGHT_M, TROLLEY_HEIGHT_SHARE * span)


def _buffer(block: dict, layout: dict) -> tuple[bool, float | None]:
    """(is *block* one that only holds entities between two others, its capacity when a
    number says it): a BUFFER or STORE, or an asset whose one block past its entry and
    exit is one (its capacity an argument of the asset, or that argument's default)."""
    params = block.get("params") or {}
    kind = str(block.get("type", "")).upper()
    if kind == "SUBMODEL":
        definition = (layout.get("submodels") or {}).get(params.get("definition")) or {}
        inner = [b for b in definition.get("blocks") or ()
                 if str(b.get("type", "")).upper() not in ("SUB_ENTRY", "SUB_EXIT")]
        if len(inner) != 1:
            return False, None
        kind, capacity = str(inner[0].get("type", "")).upper(), (inner[0].get("params") or {}).get("capacity")
        if isinstance(capacity, dict) and "$arg" in capacity:
            defaults = {p.get("name"): p.get("default") for p in definition.get("parameters") or ()}
            capacity = (params.get("arguments") or {}).get(capacity["$arg"], defaults.get(capacity["$arg"]))
    else:
        capacity = params.get("capacity")
    numeric = isinstance(capacity, (int, float)) and not isinstance(capacity, bool) and capacity >= 0
    return kind in _STORING, float(capacity) if numeric else None


def default_view(layout: dict) -> str:
    """"layout" for a model drawn on a floor plan (network nodes, agents in a space, or a
    `building` with blocks placed on it, #2092), else "schematic"."""
    if (layout.get("network") or {}).get("nodes"):
        return "layout"
    if on_plan(layout):
        return "layout"
    if any(kind.get("space") for kind in layout.get("agent_types") or []):
        return "layout"
    return "schematic"


def _clipped(derived: dict, lo: float, hi: float) -> dict:
    """*derived* (`TapeWriter._prepare`'s slot rows, piles and groups) with only what a window from
    *lo* to *hi* draws (D1900): a step series keeps its last step before *lo*, an interval its
    overlap, so the page's size follows the window and not the run before it."""
    def steps(series):
        before = [row for row in series if row[0] <= lo]
        return before[-1:] + [row for row in series if lo < row[0] <= hi]
    out = dict(derived)
    if "slots" in out:
        out["slots"] = [{**row, "held": steps(row["held"]), "ovf": [t for t in row["ovf"] if lo <= t <= hi]}
                        for row in out["slots"]]
    if "piles" in out:
        out["piles"] = {**out["piles"], "areas": [
            {**area, "stays": [s for s in area["stays"] if s[2] <= hi and (s[3] is None or s[3] > lo)]}
            for area in out["piles"]["areas"]]}
    if "grp" in out:
        stays = [s for s in out["grp"]["st"] if s[3] <= hi and s[4] > lo]
        groups = {str(s[1]) for s in stays}
        grp = {"st": stays, "lifo": {g: steps(c) for g, c in out["grp"]["lifo"].items() if g in groups}}
        if "pat" in out["grp"]:
            grp["pat"] = {g: p for g, p in out["grp"]["pat"].items() if g in groups}
        if stays:
            out["grp"] = grp
        else:
            out.pop("grp")
    return out


def _r(value: float) -> float:
    """A coordinate as written: 3 decimals (a millimetre on a floor plan)."""
    return round(float(value), 3)


class _Names:
    """A name table of the scene: frames hold the index, the scene the names."""

    def __init__(self):
        self.names: list = []
        self._index: dict = {}

    def index(self, name) -> int:
        found = self._index.get(name)
        if found is None:
            found = self._index[name] = len(self.names)
            self.names.append(name)
        return found


_GOLDEN = 0.6180339887498949     # the engine's trace spread (D2144), so a frame keeps the same agents


def _shared(agents: dict, budget: int) -> list:
    """D2143: the agents a frame draws when there are more than *budget*: a small population
    whole, the larger ones an equal share of what is left, each share scattered evenly over
    its indices and the same from frame to frame. Sorted by (population, index)."""
    if len(agents) <= budget:
        return sorted(agents.items())
    by_pop: dict = {}
    for key, value in agents.items():
        by_pop.setdefault(key[0], []).append((key, value))
    kept, left = [], budget
    for n, (pop, rows) in enumerate(sorted(by_pop.items(), key=lambda item: (len(item[1]), item[0]))):
        give = min(len(rows), left // (len(by_pop) - n))
        rows.sort(key=lambda row: ((row[0][1] * _GOLDEN) % 1.0, row[0][1]))
        kept += rows[:give]
        left -= give
    return sorted(kept)


class TapeWriter:
    """Writes the tape of one run of *layout* as seen in *view*.

    Built once per run: the scene and the lookup maps come from the layout, the
    frames from a `Timeline` asked at rising times (a vehicle keeps the heading it
    last drove with, so the writer remembers one per vehicle)."""

    def __init__(self, layout: dict, view: str, seats: dict | None = None, *,
                 max_tokens: int | None = None, max_moves: int | None = None,
                 series: dict | None = None):
        """*seats* is `{block: number of seats}` (D1057): a block's waiting row lists that many
        more than ROW, so a player draws everyone on a seat as well as the row after them.
        *max_tokens* and *max_moves* are the per-frame caps: the mailed file's (MAX_TOKENS,
        MAX_MOVES) by default, the hosted site's higher ones (`player.HOSTED_TOKENS`,
        `player.HOSTED_MOVES`, D1541). *series* is `{"@<id>": (times, values)}`, the recorded
        dashboard rows of the expression counters (D1557): a frame's `gv` is `{id: counter text}`
        of the counters the view draws, "--" where there is no value."""
        if view not in VIEWS:
            raise ValueError(f"unknown view '{view}'; use one of: {', '.join(VIEWS)}")
        self.view = view
        # None reads the module's caps when the writer is made, not when the module loads.
        self._max_tokens = MAX_TOKENS if max_tokens is None else int(max_tokens)
        self._max_moves = MAX_MOVES if max_moves is None else int(max_moves)
        self._seats = dict(seats or {})
        self._floor = view == "layout"
        network_section = layout.get("network") or {}
        nodes = {node.get("name"): node for node in network_section.get("nodes") or []}
        self._network = build_network(network_section)
        width, height = _BOX[view]
        # A building-only plan draws a block with no plan place near its neighbours (#2092).
        nearby = near_neighbours(layout) if self._floor else {}

        self._blocks: dict[str, int] = {}       # drawn block -> its index
        self._centres: list[tuple[float, float]] = []
        blocks = []
        lamps: dict[str, str] = {}
        for block in layout.get("blocks") or []:
            name = str(block.get("name", ""))
            params = block.get("params") or {}
            if self._floor:
                # A bad layout_position ("x", NaN) is no place, as the plan's rule reads it.
                own = plan_place(block.get("layout_position"))
                place = block_place(params, own, nodes) or nearby.get(name)
            else:
                place = block.get("position") or (0.0, 0.0)
            if place is None:
                continue        # no place on the floor plan: not drawn
            description = str(block.get("description") or "")
            label = block_label(name, description)
            self._blocks[name] = len(blocks)
            self._centres.append((float(place[0]), float(place[1])))
            entry = {"name": name, "label": label, "x": _r(place[0]), "y": _r(place[1]),
                     "w": width, "h": height}
            if str(block.get("type", "")).upper() in QUEUEING_BLOCK_TYPES:
                entry["q"] = 1      # badge "serving|waiting"
            storing, capacity = _buffer(block, layout)
            if storing:             # drawn as a tray between its neighbours (#842)
                entry["buf"] = 1
                if capacity is not None:
                    entry["cap"] = capacity
            blocks.append(entry)
            if params.get("resource_name"):
                lamps[name] = str(params["resource_name"])

        links = []
        for link in layout.get("links") or []:
            source, target = ((link.get("source"), link.get("target")) if isinstance(link, dict)
                              else (link[0], link[1]))
            if source in self._blocks and target in self._blocks:
                links.append([self._blocks[source], self._blocks[target]])
        segments = []
        if self._floor:
            for segment in self._network.segments:
                (x0, y0), (x1, y1) = self._network.point(segment.a), self._network.point(segment.b)
                segments.append([_r(x0), _r(y0), _r(x1), _r(y1)])
        self._counters = [e for e in graphics.drawable(layout.get("annotations"),
                                                       "3d" if self._floor else "2d")
                          if e["kind"] == "counter" and isinstance(e.get("id"), str)]
        self._series = series or {}
        self._block_resources = graphics.block_resources(layout)
        self._static = {"view": view, "blocks": blocks, "links": links, "segments": segments}

        self._sources = playback.asset_state_sources(layout)
        self._units = playback.unit_sources(layout, self._sources)
        self._lamps = lamps
        self._node_blocks = playback.node_blocks(layout)
        self._colors = playback.state_colors(layout)
        # A palette name or a #rrggbb (what set_entity_types writes, #2053), else black when
        # empty and grey when unknown: the editor's `entity_color`, one rule (`cp.resolve`, #2107).
        self._styles = {str(row.get("name", "")).upper():
                        (str(row.get("shape", "circle")).lower(), cp.resolve(row.get("color")).lower())
                        for row in layout.get("entities") or []}
        self._capacities = {str(level.get("name", "")): level.get("capacity")
                            for level in layout.get("levels") or []}
        self._types, self._resources, self._levels = _Names(), _Names(), _Names()
        self._fleets, self._pops, self._palette = _Names(), _Names(), _Names()
        self._headings: dict[tuple, float] = {}

        # Q2: slot rows on any drawn block; cranes and piles have plan metres, so only on the
        # floor plan (as in the editor). A malformed section draws nothing rather than failing.
        self._layout = layout
        self._slot_rows = {}
        for block in layout.get("blocks") or []:
            row = queuerow.slots_of(block.get(queuerow.KEY)) if isinstance(block, dict) else None
            if row is not None and block.get("name") in self._blocks:
                self._slot_rows[block["name"]] = row
        problems: list = []
        cr.validate_cranes(layout, problems)
        sp.validate_stockpiles(layout, problems)
        bad = {p.code for p in problems}
        self._cranes = ([c for c in layout.get("cranes") or [] if c.get("serves")]
                        if self._floor and "E_CRANE" not in bad else [])
        section = (layout.get("stockpiles") or {}) if self._floor and "E_STOCKPILE" not in bad else {}
        self._pile_section = section
        self._areas = [a for a in section.get("areas") or [] if a.get("block") in self._blocks]
        self._lifts: dict = {}
        self._pile_keys: dict = {}
        self._derived: dict | None = None      # set by `run`: the series and intervals above

    # -- one sample -------------------------------------------------------------------
    def frame(self, timeline: Timeline, t: float, t_prev: float | None = None) -> dict:
        """What to draw at *t*. *t_prev* is the sample before: its moves up to *t*
        are listed with their times, so a renderer can show each one leaving and
        arriving when it happened (#851)."""
        state = timeline.state_at(t)
        counts, serving = state["counts"], state["in_service"]
        names = list(self._blocks)
        frame = {"n": [counts.get(name, 0) for name in names],
                 "s": [serving.get(name, 0) for name in names],
                 "k": [timeline.created_until(t), timeline.disposed_until(t)]}

        resources = state.get("resources") or {}
        lamps = playback.asset_states(state, self._sources)
        shown = [lamps.get(name) or (resources.get(self._lamps.get(name)) or {}).get("state", "")
                 for name in names]
        if any(shown):
            frame["st"] = shown
        units = {str(self._blocks[block]): [[label, count] for label, count in rows]
                 for block, rows in playback.unit_counts(state, self._units).items()
                 if block in self._blocks}
        if units:
            frame["u"] = units
        raw_transit = state.get("in_transit") or {}
        carried: dict = {}
        if self._cranes and self._derived is not None:
            state, frame["cr"], carried = self._lifted(state, t)
        rows, ids = self._rows(state)
        if rows:
            frame["q"], frame["qi"] = rows, ids
        if resources:
            frame["r"] = [[self._resources.index(row["name"]), row["state"], row["busy"],
                           row["capacity"]] for row in playback.resource_rows(state)]
        levels = {str(self._levels.index(name)): round(value, 6)
                  for name, value in (state.get("levels") or {}).items() if value is not None}
        if levels:
            frame["lv"] = levels

        in_transit = state.get("in_transit") or {}
        tokens = [entry for entry in (
            self._token(entity, *transit) for entity, transit in sorted(in_transit.items()))
            if entry is not None]
        tokens += [[entity, self._type(e_type), x, y] for entity, (e_type, x, y) in sorted(carried.items())]
        self._capped(frame, "tok", tokens)
        holders = state.get("carriers") or {}
        vehicles = [entry + ([holders[key]] if key in holders else []) for key, entry in (
            (key, self._vehicle(key, *mover)) for key, mover in sorted((state.get("movers") or {}).items()))
            if entry is not None]
        if vehicles:
            frame["veh"] = vehicles
        if self._floor:
            agents = _shared(state.get("agents") or {}, self._max_tokens)
            self._capped(frame, "ag", [
                [self._pops.index(pop), index, _r(x), _r(y),
                 self._color(self._colors.get(category or status))]
                for (pop, index), (x, y, status, category) in agents])
            if len(agents) < len(state.get("agents") or {}):
                frame["agx"] = len(state["agents"]) - len(agents)
            if thinned := self._thinned(state.get("agents") or {}, agents,
                                        state.get("agent_totals") or {}):
                frame["agn"] = thinned
        if self._counters:
            frame["gv"] = self._counter_texts(state, timeline, t)
        if t_prev is not None:
            moves = [[self._type(e_type), self._blocks[source], self._blocks[target], when]
                     for entity, e_type, source, target, when, _branch
                     in timeline.moves_between(t_prev, t)
                     # A delayed link draws its entity itself (`tok`), not as a hop.
                     if entity not in raw_transit and source in self._blocks
                     and target in self._blocks]
            if len(moves) > self._max_moves:
                frame["mvx"] = len(moves)
            elif moves:
                frame["mv"] = moves
        return frame

    def _counter_texts(self, state: dict, timeline: Timeline, t: float) -> dict:
        kpis = playback.kpi_snapshot(timeline, t)
        latest = {}
        for name, (times, values) in self._series.items():
            i = bisect.bisect_right(times, t) - 1
            if i >= 0 and values[i] == values[i]:       # a NaN sample reads as no value
                latest[name] = float(values[i])
        return {e["id"]: graphics.counter_text(
            e, graphics.counter_value(e, state, kpis, latest, self._block_resources))
            for e in self._counters}

    def _capped(self, frame: dict, key: str, entries: list) -> None:
        if entries:
            frame[key] = entries[:self._max_tokens]
        if len(entries) > self._max_tokens:
            frame[key + "x"] = len(entries) - self._max_tokens

    def _thinned(self, recorded: dict, drawn: list, totals: dict) -> list:
        """[[population, drawn, how many there are]] for each population this frame draws
        fewer of than are alive (D2143). *totals* is the run's own count of a population it
        recorded in part (#2381); any other was recorded whole."""
        counts: dict = {}
        for pop, _index in recorded:
            counts[pop] = counts.get(pop, 0) + 1
        counts.update(totals)
        shown: dict = {}
        for (pop, _index), _row in drawn:
            shown[pop] = shown.get(pop, 0) + 1
        return [[self._pops.index(pop), shown.get(pop, 0), total]
                for pop, total in sorted(counts.items()) if shown.get(pop, 0) < total]

    def _type(self, e_type) -> int:
        return self._types.index(str(e_type).upper())

    def _color(self, color) -> int:
        return -1 if color is None else self._palette.index(color)

    def _rows(self, state: dict) -> tuple[dict, dict]:
        """{block: [waiting types, serving types]}, the first ROW of each (and the seats), and
        the same rows as entity ids."""
        queues = state.get("queues") or {}
        occupants: dict[str, list] = {}
        types: dict[int, str] = {}
        for entity, (block, e_type) in state["entities"].items():
            if block in self._blocks:
                occupants.setdefault(block, []).append(entity)
                types[entity] = e_type
        out, ids = {}, {}
        for block, inside in occupants.items():
            waiting = queues.get(block, [])
            queued = set(waiting)
            serving = [entity for entity in inside if entity not in queued][:ROW]
            waiting = [entity for entity in waiting[:ROW + self._seats.get(block, 0)] if entity in types]
            key = str(self._blocks[block])
            out[key] = [[self._type(types[entity]) for entity in waiting],
                        [self._type(types[entity]) for entity in serving]]
            ids[key] = [waiting, serving]
        return out, ids

    # -- Q2: cranes, piles, slot rows and groups -------------------------------------
    def _point(self, block: str, entity: int, home):
        """Where a crane picks from or sets down in *block*: its entity's pile, else the block's
        place. Not the row slot: the player spaces a row in screen pixels, the tape is in plan
        units (D1166)."""
        area = next((a for a in self._areas if a["block"] == block), None)
        if area is not None:
            x0, y0, x1, y1 = area["piles"][sp.pile_of(area, self._pile_keys[block].get(entity))]["rect"]
            return (x0 + x1) / 2, (y0 + y1) / 2
        index = self._blocks.get(block)
        return self._centres[index] if index is not None else home

    def _lifted(self, state: dict, t: float):
        """(a copy of *state* with each crane lift drawn as the editor draws it, the cranes'
        `cr` entries, {entity: (type, x, y)} of the loads on a hook): the rule of
        `product/ui/cranes2d.CraneLayer.adjust` -- a load stays in its source row until the
        grab and is in its target row from the landing; counts are not changed."""
        state = dict(state, entities=dict(state["entities"]),
                     in_transit=dict(state.get("in_transit") or {}),
                     queues={b: list(ids) for b, ids in (state.get("queues") or {}).items()})
        hooks, carried = [], {}
        for crane in self._cranes:
            lifts = self._lifts.get(crane["name"], [])
            home = cr.home_of(crane)
            after, speed = cr.park_options(crane)
            x, y, height, carrying, _lift, _phase = cr.hook_at(
                lifts, t, home, lambda lf: (self._point(lf.src, lf.entity_id, home),
                                            self._point(lf.dst, lf.entity_id, home)),
                park=(after, speed))
            drop = height * trolley_height(crane)
            hx, hy = x + OBLIQUE[0] * drop, y + OBLIQUE[1] * drop
            hooks.append([_r(x), _r(y), _r(hx), _r(hy), int(carrying is not None)])
            for lift in lifts:
                if not (min(lift.t0, lift.s0) <= t < max(lift.t1, lift.s1)):
                    continue
                eid = lift.entity_id
                u = (t - lift.s0) / max(lift.s1 - lift.s0, 1e-12)
                state["in_transit"].pop(eid, None)
                block = state["entities"].pop(eid, (None,))[0]
                if eid in state["queues"].get(block, ()):
                    state["queues"][block].remove(eid)
                if u < cr.GRAB:
                    if lift.src_slot is not None:      # else it rides a carrier until the grab
                        self._insert(state, lift.src, eid, lift.e_type, lift.src_slot)
                elif u >= cr.LAND:
                    self._insert(state, lift.dst, eid, lift.e_type, lift.dst_slot)
                else:
                    carried[eid] = (lift.e_type, _r(hx), _r(hy))
        return state, hooks, carried

    @staticmethod
    def _insert(state, block, eid, e_type, slot):
        row = state["queues"].setdefault(block, [])
        row.insert(min(len(row), slot if slot is not None else len(row)), eid)
        state["entities"][eid] = (block, e_type)

    def _prepare(self, events) -> None:
        """Read what the scene's slot rows, piles, cranes and groups need from *events*."""
        self._lifts = cr.lifts(events, self._cranes) if self._cranes else {}
        self._pile_keys = {a["block"]: sp.pile_keys(events, self._pile_section, a) for a in self._areas}
        derived: dict = {}
        if self._slot_rows:
            derived["slots"] = [
                {"b": self._blocks[name], "n": row["slots"], "label": row["label"],
                 "held": [[t, h] for t, h in queuerow.held_series(events, name, row["frees"])],
                 "ovf": queuerow.overflow_instants(events, name, row["slots"], row["frees"])}
                for name, row in self._slot_rows.items()]
        if self._areas:
            derived["piles"] = {
                "max": int(self._pile_section.get("max_layers", sp.MAX_LAYERS)),
                "areas": [{"b": self._blocks[a["block"]], "label": str(a.get("label") or ""),
                           "at": a.get("label_at"), "colour": a.get("colour") or PILE_COLOUR,
                           "piles": [{"rect": [_r(v) for v in p["rect"]], "label": str(p.get("label") or "")}
                                     for p in a["piles"]],
                           "stays": [list(s) for s in sp.stays(events, a, self._pile_keys[a["block"]],
                                                                 self._lifts)]}
                          for a in self._areas]}
        if self._cranes:
            derived["cranes"] = [{"name": c["name"], "runway": [_r(v) for v in c["runway"]],
                                  "axis": cr.crane_axis(c), "colour": c.get("colour") or CRANE_COLOUR,
                                  "th": _r(trolley_height(c))} for c in self._cranes]
        grouping = Grouping(events)
        stays, lifo, pats = [], {}, {}
        for group, members in grouping.members.items():
            _name, record, _per = grouping.pattern_of(group, self._layout)
            if record is not None:      # a pallet's slot poses, for the carrier panel's layer lines
                pats[str(group)] = [[s.layer, _r(s.x), _r(s.y), _r(s.z), s.rotation]
                                    for s in pallets.slots(record)]
            for s in members:
                if s.t1 > s.t0:          # in and out in one instant: never inside
                    stays.append([s.entity, s.group, s.slot, s.t0, s.t1, self._type(s.e_type)])
            # The unload order changes only where the group enters a block (`unload_order`).
            changes, last = [], None
            for t in sorted({t for t, _block in grouping.blocks.get(group) or ()}):
                order = int(grouping.unload_order(group, t, self._layout) in ("lifo", "pattern"))
                if order != last:
                    changes.append([t, order])
                    last = order
            if any(order for _t, order in changes):
                lifo[str(group)] = changes
        if stays:
            derived["grp"] = {"st": stays, "lifo": lifo}
            if pats:
                derived["grp"]["pat"] = pats
        self._derived = derived

    def _between(self, source, target, progress: float):
        """The point *progress* of the way from one drawn block to another."""
        a, b = self._blocks.get(source), self._blocks.get(target)
        if a is None and b is None:
            return None
        (x0, y0), (x1, y1) = self._centres[b if a is None else a], self._centres[a if b is None else b]
        share = min(max(progress, 0.0), 1.0)
        return x0 + (x1 - x0) * share, y0 + (y1 - y0) * share

    def _on_path(self, path, progress: float):
        path = [node for node in path if self._network.has(node)]
        return point_on_path(self._network, path, progress) if path else None

    def _token(self, entity, source, target, progress, e_type, path, _branch):
        point = self._on_path(path, progress) if (self._floor and path) else None
        if point is None:
            if source not in self._blocks or target not in self._blocks:
                return None     # the trace names a block this view does not draw
            point = self._between(source, target, progress)
        return [entity, self._type(e_type), _r(point[0]), _r(point[1])]

    def _vehicle(self, key, path, progress, mover_state):
        heading = None
        if self._floor:
            point = self._on_path(path, progress)
            if point is None:
                return None
            ahead = self._on_path(path, min(progress + 0.01, 1.0))
            if ahead != point:
                heading = math.degrees(math.atan2(ahead[1] - point[1], ahead[0] - point[0]))
            elif progress >= 1.0:
                # D1900: standing at the end of its path, it faces the way it arrived, read from
                # the path itself, so a frame's heading does not hang on which samples came before.
                behind = self._on_path(path, 0.99)
                if behind is not None and behind != point:
                    heading = math.degrees(math.atan2(point[1] - behind[1], point[0] - behind[0]))
        else:
            ends = [self._node_blocks.get(node) for node in (path[0], path[-1])] if path else []
            point = self._between(*ends, progress) if ends else None
            if point is None:
                return None
            a, b = self._between(*ends, 0.0), self._between(*ends, 1.0)
            if a != b:
                heading = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        # A vehicle standing still keeps the heading it arrived with.
        if heading is None:
            heading = self._headings.get(key, 0.0)
        self._headings[key] = heading
        return [self._fleets.index(key[0]), key[1], _r(point[0]), _r(point[1]),
                round(heading, 1), mover_state]

    # -- a whole run ------------------------------------------------------------------
    def run(self, trace, samples: int = SAMPLES, start: float | None = None,
            end: float | None = None) -> dict:
        """The tape of *trace* (a `TraceRecorder` or an event list): `samples` equal
        steps from 0 to the last event. A truncated trace ends at its last event.

        *start* and *end* make it a window of the run (D1900): every sample falls between them,
        the state at *start* is the one the events before it leave, and the first frame lists
        the moves of the step before it, as a sample there in a longer tape would. What the
        scene derives from all events (slot rows, piles, groups) is cut to the window, so the
        tape's size follows the window, not the run before it. A truncated trace's window ends
        at its last event."""
        events = getattr(trace, "events", trace)
        truncated = bool(getattr(trace, "truncated", False))
        self._prepare(events)
        timeline = Timeline(events)
        window = start is not None or end is not None
        lo = 0.0 if start is None else float(start)
        hi = timeline.duration if end is None or (truncated and timeline.duration < end) else float(end)
        hi = max(hi, lo)
        steps = max(int(samples), 1) if hi > lo else 0
        times = [lo + (hi - lo) * k / steps for k in range(steps)] + [hi]
        previous = None
        if window:
            self._derived = _clipped(self._derived, lo, hi)
            if steps and lo > 0:
                previous = max(lo - (hi - lo) / steps, 0.0)
        frames = []
        for t in times:
            frames.append(self.frame(timeline, t, previous))
            previous = t
        out = {"scene": self.scene(frames), "t": times, "frames": frames,
               "truncated": truncated, "events": len(events)}
        if window:
            out["window"] = [_r(lo), _r(float(end) if end is not None else hi)]
        if getattr(trace, "observed", False):
            out["observed"] = True      # D2113: replayed from an event log, not simulated
        return out

    def scene(self, frames: list) -> dict:
        """The scene with the name tables the frames filled, and the box that holds
        everything drawn in them."""
        xs, ys = [], []
        for block in self._static["blocks"]:
            xs += [block["x"] - block["w"] / 2, block["x"] + block["w"] / 2]
            ys += [block["y"] - block["h"] / 2, block["y"] + block["h"] / 2]
        for x0, y0, x1, y1 in self._static["segments"]:
            xs += [x0, x1]
            ys += [y0, y1]
        peaks: dict[str, float] = {}
        for frame in frames:
            for key in ("tok", "veh", "ag"):
                for entry in frame.get(key, ()):
                    xs.append(entry[2])
                    ys.append(entry[3])
            for level, value in frame.get("lv", {}).items():
                peaks[level] = max(peaks.get(level, 0.0), value)
        derived = self._derived or {}
        for crane in derived.get("cranes", ()):
            xs += crane["runway"][0::2]
            ys += crane["runway"][1::2]
        for area in derived.get("piles", {}).get("areas", ()):
            for pile in area["piles"]:
                xs += pile["rect"][0::2]
                ys += pile["rect"][1::2]
        box = [min(xs), min(ys), max(xs), max(ys)] if xs else [0.0, 0.0, 1.0, 1.0]
        levels = []
        for index, name in enumerate(self._levels.names):
            capacity = self._capacities.get(name)
            numeric = isinstance(capacity, (int, float)) and not isinstance(capacity, bool)
            # A bar needs a full scale: the declared capacity, else the largest sample.
            levels.append({"name": name, "cap": float(capacity) if numeric and capacity > 0
                           else peaks.get(str(index), 0.0)})
        default = ("circle", cp.BLACK.lower())
        types = [dict(zip(("name", "shape", "color"), (name, *self._styles.get(name, default))))
                 for name in self._types.names]
        return {**self._static, "box": [_r(v) for v in box], "types": types,
                "resources": self._resources.names, "levels": levels,
                "fleets": self._fleets.names, "pops": self._pops.names,
                "colors": self._palette.names, **derived}
