"""Flow belts and pick cells in the 3D view and the hosted page (catalogue port wave 5, D1800-D1809).

`FlowScene` reads a recorded run once: each FLOWBELT's track (`blocks.flowbelt.track_of`, the
run's own rule) and odometer from the trace's `belt_pose` rows, each item's entry on a belt,
each PICKCELL's tool segments (`cycle_phase`) and each cup's `grip` and `release`. A frame then
asks it where things are at time t, with no state of its own, so a seek backwards costs nothing:

- an item on a belt is at s0 + S(t) - S(t0) along its track, its lateral offset to the left of
  travel, turned by its yaw from the track's heading (`points`);
- a gripped item hangs under its cup until its release, turned with the tool by the angle it
  had to the tool at its grip; then it is in its carrier's pocket (`pocket_boxes`);
- a PICKCELL's tool is its own row (`tool_rows`), posed between the ends of its segments,
  its holding cups shortened (`handling.tool_form`);
- a carrier a cell fills carries its fill state (empty, partial, full) for its colour.

Heights (D1803): every FLOWBELT's top is the kit belt's (`DECK_M`) and a cell's heights are
above it, so a tool at height z has its cup lips at that top plus z. Frames: plan (x, y south,
heading clockwise) to world (X = x, Z = y, yaw = -heading); the cell's yaw is counter-clockwise
with y north, so it is the world yaw as it is. Pure: no Qt, so the page builder uses it too.
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field

from nagasim.core import conveyor_look, handling
from nagasim.core.flowbelt import Odometer


__all__ = ["FlowScene", "DECK_M", "TOOL_ID_BASE", "tcp_drop"]

# Every FLOWBELT's top: it is drawn as the kit's belt at its own look height (D1803).
DECK_M = float(conveyor_look.look_of({"type": "belt"})["height"])
# A tool row's id counts down from the top of the entity ids a run file can hold, so it never
# meets a real entity's (the page writes it as a load box's kind, out of the floor heat, D1806).
TOOL_ID_BASE = (1 << 30) - 1


def tcp_drop(record: dict) -> float:
    """Metres from a robot record's flange down to its TCP (its `tool.xyz` z, 0 with none): where
    a cell's tool hangs its cups' lips (D1815)."""
    try:
        return max(0.0, float(((record.get("tool") or {}).get("xyz") or (0, 0, 0))[2]))
    except (TypeError, ValueError, IndexError, AttributeError):
        return 0.0


def _solid(sizes, e_type) -> str:
    """The form of *e_type* when it is a solid (D1850), else "": a pocket's product draws as its
    type's solid, any other product as the carton it always was."""
    form = getattr(sizes, "form", lambda _k: "")(e_type)
    return form if isinstance(form, str) and form.startswith(handling.SOLID_PREFIX) else ""


def _ease(f: float) -> float:
    """Smoothstep over 0..1: no speed of its own at either end (`rigpose.ease`'s rule)."""
    f = min(max(float(f), 0.0), 1.0)
    return f * f * (3.0 - 2.0 * f)


def _link_follows(cell, contacts: dict) -> None:
    """D1870: tie each track segment that starts at a grip or release of *contacts* ({time:
    (kind, target id)}) to it, with the descend just before and the lift just after. #2210,
    D1896: a release's follow starts one segment earlier, on the hover or wait before its
    descend (when that is at least as long as the descend), so the tool already moves with the
    pocket as it goes down instead of standing over the moving tray."""
    for k, kind in enumerate(cell.kinds):
        if kind != "track":
            continue
        tc = cell.phases[k][0]
        contact = contacts.get(tc)
        if contact is None:
            continue
        follow = (tc, contact[0], contact[1])
        cell.follows[k] = follow
        if k > 0 and cell.kinds[k - 1] == "descend":
            cell.follows[k - 1] = follow
            before = k - 2
            if (contact[0] == "release" and before >= 0
                    and cell.kinds[before] in ("hover", "wait")
                    and cell.phases[before][1] >= cell.phases[k - 1][1] > 0):
                cell.follows[before] = follow
                cell.approaches.add(before)
        if k + 1 < len(cell.kinds) and cell.kinds[k + 1] == "lift":
            cell.follows[k + 1] = follow


@dataclass
class _Cell:
    tool: handling.Tool
    form: dict                  # handling.tool_look of its tool
    start: tuple                # (x, y plan, z, yaw) before its first segment
    phases: list = field(default_factory=list)     # (t, duration, x, y, z, yaw), time order
    starts: list = field(default_factory=list)     # the phases' start times, for bisect
    kinds: list = field(default_factory=list)      # each phase's segment kind
    index: int = 0              # its row's place among the cells
    # D1870: {phase index: (contact time, kind, target id)} for the descend, track and lift
    # around each grip and release, which follow the item or carrier on its belt.
    follows: dict = field(default_factory=dict)
    # #2210, D1896: the hover or wait segments a release's follow starts on (eased in there)
    approaches: set = field(default_factory=set)


class FlowScene:
    """The flow belts and pick cells of one recorded run (module docstring). Build it with
    `of`, which gives None for a model with neither, so every other model's frame is as before."""

    def __init__(self, document, events):
        from nagasim.core.blocks.flowbelt import track_of
        from nagasim.core.network import normalise_rotation
        from nagasim.core.timeunits import units_of

        units = units_of(getattr(document, "simulation", None))
        self.tracks: dict = {}
        for name, block in document.blocks.items():
            if block.type != "FLOWBELT":
                continue
            try:
                self.tracks[name] = track_of(block.params or {}, block.layout_position,
                                             normalise_rotation(block.layout_rotation), units)
            except (ValueError, KeyError, TypeError):
                continue                # the run refused it: nothing of it is drawn
        self.odometers: dict[str, Odometer] = {}
        self.entries: dict[int, list] = {}      # eid -> [(t, belt, s0, lateral, yaw)]
        self.grips: dict[int, tuple] = {}       # eid -> (t, cell, cup, yaw offset to the tool)
        self.releases: dict[int, tuple] = {}    # eid -> (t, cell, cup, carrier, slot)
        self.placed: dict[int, list] = {}       # carrier id -> [(t, slot, eid, e_type)]
        self.types: dict[int, str] = {}         # eid -> its type, of every item put on a belt
        self.cells: dict[str, _Cell] = {}
        self._read_cells(document)
        contacts: dict[str, dict] = {}          # cell -> {time: (grip | release, target)}
        for e in sorted(events, key=lambda e: e.t):
            if e.kind == "belt_pose":
                if e.block in self.odometers:
                    self.odometers[e.block].replay(e.t, e.value)
                else:
                    self.odometers[e.block] = Odometer(e.t, e.value)
                if e.entity_id >= 0:
                    self.types[e.entity_id] = e.e_type
                    self.entries.setdefault(e.entity_id, []).append(
                        (e.t, e.block, e.x0, e.y0, e.y1))
            elif e.kind == "cycle_phase" and e.block in self.cells:
                cell = self.cells[e.block]
                if e.state == "replan" and cell.phases:
                    # D1812: the segment under way was cut here; it ends at this pose and now.
                    t0, span, *_end = cell.phases[-1]
                    cell.phases[-1] = (t0, max(0.0, min(span, e.t - t0)), e.x0, e.y0, e.x1, e.y1)
                    continue
                cell.phases.append((e.t, e.duration, e.x0, e.y0, e.x1, e.y1))
                cell.starts.append(e.t)
                cell.kinds.append(e.state)
            elif e.kind == "grip" and e.block in self.cells:
                plan = self.plan_pose(e.entity_id, e.t)
                offset = 0.0 if plan is None else (-plan[2] - e.y1)
                self.grips[e.entity_id] = (e.t, e.block, int(e.value), offset)
                contacts.setdefault(e.block, {}).setdefault(e.t, ("grip", e.entity_id))
            elif e.kind == "release" and e.block in self.cells:
                carrier = int(e.ahead)
                contacts.setdefault(e.block, {}).setdefault(e.t, ("release", carrier))
                self.releases[e.entity_id] = (e.t, e.block, int(e.value), carrier, int(e.unit))
                self.placed.setdefault(carrier, []).append((e.t, int(e.unit), e.entity_id,
                                                            e.e_type))
        for name, cell in self.cells.items():
            _link_follows(cell, contacts.get(name) or {})
        self.shapes: dict[str, handling.Carrier] = {}
        for row in getattr(document, "entities", None) or ():
            if isinstance(row, dict) and row.get("name") and row.get("carrier"):
                try:
                    self.shapes[str(row["name"]).upper()] = handling.read_carrier(row["carrier"])
                except ValueError:
                    continue

    @classmethod
    def of(cls, document, events) -> "FlowScene | None":
        """The run's `FlowScene`, or None when the model has no FLOWBELT or PICKCELL."""
        if not any(b.type in ("FLOWBELT", "PICKCELL") for b in document.blocks.values()):
            return None
        return cls(document, events)

    def _read_cells(self, document) -> None:
        from nagasim.core.blocks.pickcell import read_settings
        from nagasim.core.motion import robot_records

        records = robot_records({"robots": getattr(document, "robots", None) or []})
        for name, block in document.blocks.items():
            if block.type != "PICKCELL":
                continue
            try:
                settings = read_settings(block.params or {})
            except (ValueError, TypeError, KeyError):
                continue
            tool = settings["tool"]
            if settings["home"]:
                x, y, z = settings["home"]
                start = (x, y, z, 0.0)
            else:                       # the cell's own start: over its first pick area's middle
                area = settings["pick_areas"][0] if settings["pick_areas"] else None
                track = self.tracks.get(area.belt) if area is not None else None
                if track is None:
                    start = (0.0, 0.0, settings["moves"].lift, 0.0)
                else:
                    p = track.pose((area.start + area.end) / 2.0, area.lateral)
                    start = (p.x, p.y, area.height + settings["moves"].lift, 0.0)
            form = handling.tool_look(settings["tool_spec"])
            record = records.get(settings["robot"]) if settings["robot"] else None
            if record is not None:
                # D1815: a cell with a robot hangs its tool from the robot's flange, the cups'
                # lips at the robot's TCP, so the stem is only what lies between plate and flange.
                form["stem"] = round(max(0.0, tcp_drop(record) - form["height"]
                                         - handling.TOOL_PLATE_M), 6)
            self.cells[name] = _Cell(tool, form, start, index=len(self.cells))

    # -- items -------------------------------------------------------------------------------

    def _entry(self, eid: int, t: float):
        entries = self.entries.get(eid)
        if not entries:
            return None
        found = None
        for entry in entries:
            if entry[0] <= t:
                found = entry
        return found

    def plan_pose(self, eid: int, t: float):
        """(x, y, heading) on the floor plan of item *eid* riding its belt at *t* (heading its
        own: the track's plus its yaw, clockwise), or None when it is on no belt then."""
        entry = self._entry(eid, t)
        if entry is None:
            return None
        t0, belt, s0, lateral, yaw = entry
        track, odo = self.tracks.get(belt), self.odometers.get(belt)
        if track is None or odo is None:
            return None
        p = track.pose(s0 + odo.travel(max(t, odo.start)) - odo.travel(max(t0, odo.start)), lateral)
        return (p.x, p.y, p.heading + yaw)

    def points(self, state: dict, t: float, sizes) -> dict:
        """`{entity id: (x, z, yaw, y, block, pose)}` in world metres and degrees of every item
        a FLOWBELT holds at *t* (riding it, or held under a cup of a cell): `build_frame`'s
        `flow_points`. *pose* is a carrier's fill state ("" empty, "partial", "full")."""
        out = {}
        for eid, (block, e_type) in (state.get("entities") or {}).items():
            if block not in self.tracks:
                continue
            grip = self.grips.get(eid)
            if grip is not None and grip[0] <= t:
                held = self._held_point(eid, grip, t, sizes.get(str(e_type).upper()))
                if held is not None:
                    out[eid] = held
                continue
            plan = self.plan_pose(eid, t)
            if plan is None:
                continue
            out[eid] = (plan[0], plan[1], -plan[2], DECK_M, block, self.fill_state(eid, t))
        return out

    def _held_point(self, eid, grip, t, size):
        _t, name, cup, offset = grip
        cell = self.cells.get(name)
        if cell is None or not 0 <= cup < len(cell.tool.cups):
            return None
        x, y, z, yaw = self.tool_pose(name, t)
        cx, cy = self._cup_plan(cell, cup, x, y, yaw)
        c = cell.tool.cup
        out = self.extended(name, t).get(cup, 0.0)          # D1896: extending to place it
        # the shortened cup's lip (D1804), let back down over a place's descend
        top = DECK_M + z + (c.height - c.held_height) * (1.0 - out)
        h = size[2] if size else 0.0
        return (cx, cy, yaw + offset, top - h, name, "")

    @staticmethod
    def _cup_plan(cell: _Cell, cup: int, x: float, y: float, yaw: float) -> tuple:
        """The plan point of *cup* with the tool's centre at plan (*x*, *y*) turned *yaw* (the
        cell's counter-clockwise, y north): the cell's own `cup_at`."""
        dx = cell.tool.cups[cup][0] - cell.tool.tcp[0]
        dy = cell.tool.cups[cup][1] - cell.tool.tcp[1]
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        return (x + dx * c - dy * s, y - (dx * s + dy * c))

    # -- tools -------------------------------------------------------------------------------

    def _segment_pose(self, cell: _Cell, k: int, t: float) -> tuple:
        """The engine's tool pose in segment *k* at *t*: straight between the ends of its
        segments, the yaw the short way round."""
        if k < 0:
            return cell.start
        t0, span, *end = cell.phases[k]
        begin = cell.phases[k - 1][2:] if k > 0 else cell.start
        f = 1.0 if span <= 0 else min(1.0, max(0.0, (t - t0) / span))
        turn = (end[3] - begin[3] + 180.0) % 360.0 - 180.0
        return (begin[0] + (end[0] - begin[0]) * f, begin[1] + (end[1] - begin[1]) * f,
                begin[2] + (end[2] - begin[2]) * f, begin[3] + turn * f)

    def tool_pose(self, name: str, t: float) -> tuple:
        """(x, y plan, z above the deck, yaw counter-clockwise) of cell *name*'s tool centre at
        *t*: the engine's segments (`_segment_pose`), and around each grip and release the
        follow of D1870, display only. The engine's descend is vertical and its lift too, the
        item sliding under a still cup; drawn, the cup eases onto the moving item over the
        descend (or the carrier, at a release), rides with it through the track and eases off
        over the lift, so its speed at the grip and at the release is the belt's. The ends of
        every segment stay the engine's poses."""
        cell = self.cells[name]
        k = bisect.bisect_right(cell.starts, t) - 1
        x, y, z, yaw = self._segment_pose(cell, k, t)
        follow = cell.follows.get(k)
        if follow is None:
            return (x, y, z, yaw)
        tc, kind, target = follow
        t0, span = cell.phases[k][:2]
        f = 1.0 if span <= 0 else min(1.0, max(0.0, (t - t0) / span))
        if k in cell.approaches:
            weight = _ease(f)
        elif cell.kinds[k] == "descend" and k - 1 in cell.approaches:
            weight = 1.0            # D1896: eased in over the approach, on the pocket throughout
        else:
            weight = {"descend": _ease(f), "track": 1.0, "lift": 1.0 - _ease(f)}[cell.kinds[k]]
        here, then = self.plan_pose(target, t), self.plan_pose(target, tc)
        if not weight or here is None or then is None:
            return (x, y, z, yaw)
        kc = bisect.bisect_right(cell.starts, tc) - 1
        ex, ey = self._segment_pose(cell, kc, tc)[:2]
        # The target's way since the contact less the engine tool's: 0 at the contact, the
        # track's chord against the belt's own motion (a belt that changes speed or indexes).
        dx = (here[0] - then[0]) - (x - ex)
        dy = (here[1] - then[1]) - (y - ey)
        return (x + weight * dx, y + weight * dy, z, yaw)

    def flange(self, name: str, t: float) -> tuple:
        """(x, y plan, height above the floor, yaw counter-clockwise) of the flange cell *name*'s
        tool hangs from at *t*: over the tool centre, at the top of its stem (D1815)."""
        x, y, z, yaw = self.tool_pose(name, t)
        return (x, y, DECK_M + z + handling.tool_size(self.cells[name].form)[2], yaw)

    def extended(self, name: str, t: float) -> dict:
        """#2210, D1896: {cup: share 0..1 of its stroke let out} of cell *name*'s holding cups
        at *t*: a held cup is retracted (D1894); over a place's descend the cups about to
        release extend back, so the product they hold reaches its pocket exactly at the
        release; and (#2211, D1897) a cup that has just gripped stays out through the track and
        retracts over the lift. Empty otherwise. Display only."""
        cell = self.cells[name]
        k = bisect.bisect_right(cell.starts, t) - 1
        follow = cell.follows.get(k)
        if follow is None:
            return {}
        t0, span = cell.phases[k][:2]
        f = _ease(1.0 if span <= 0 else min(1.0, max(0.0, (t - t0) / span)))
        tc, kind = follow[0], cell.kinds[k]
        if follow[1] == "release" and kind == "descend":
            return {r[2]: f for r in self.releases.values()
                    if r[1] == name and abs(r[0] - tc) < 1e-9}
        # #2211, D1897: a cup that has just gripped stays extended through the track (its
        # product still on the belt) and retracts over the lift, so the product rises with it.
        if follow[1] == "grip" and kind in ("track", "lift"):
            share = 1.0 if kind == "track" else 1.0 - f
            return {g[2]: share for g in self.grips.values()
                    if g[1] == name and abs(g[0] - tc) < 1e-9}
        return {}

    def holding(self, name: str, t: float) -> tuple:
        """The cups of cell *name* holding a product at *t*, in order."""
        cups = set()
        for eid, (tg, cell, cup, _o) in self.grips.items():
            if cell == name and tg <= t:
                release = self.releases.get(eid)
                if release is None or release[0] > t:
                    cups.add(cup)
        return tuple(sorted(cups))

    def tool_rows(self, t: float, hidden=()) -> list:
        """A `TokenRow` per cell's tool at *t* (kind "tool", the form `handling.tool_form` with
        its holding cups), its id `TOOL_ID_BASE` minus the cell's place."""
        from nagasim.scene.scene3d import TokenRow, row_hidden

        rows = []
        for name, cell in self.cells.items():
            if row_hidden(name, hidden):
                continue
            x, y, z, yaw = self.tool_pose(name, t)
            # D1896, D1897: the mesh steps a cup's extension by quarters (1 cm of a 4 cm stroke
            # over a 0.1 s move), so a page holds few tool meshes; the product keeps the exact share
            out = {c: round(s * 4.0) / 4.0 for c, s in self.extended(name, t).items()}
            form = handling.tool_form(cell.form, self.holding(name, t), out)
            rows.append(TokenRow(id=TOOL_ID_BASE - cell.index, e_type="TOOL", x=x, z=y,
                                 kind="tool", yaw=yaw, y=DECK_M + z,
                                 size=handling.tool_size(cell.form), block=name, form=form))
        return rows

    # -- carriers ----------------------------------------------------------------------------

    def fill_state(self, carrier: int, t: float) -> str:
        """"partial" or "full" for a carrier a cell has put something into by *t*, else ""."""
        placed = [p for p in self.placed.get(carrier, ()) if p[0] <= t]
        if not placed:
            return ""
        shape = self.shapes.get(str(self.types.get(carrier, "")).upper())
        capacity = sum(s.capacity for s in shape.slots) if shape is not None else 0
        return "full" if capacity and len(placed) >= capacity else "partial"

    def carries(self, carrier: int, t: float) -> bool:
        """Whether a cell has put anything into *carrier* by *t*."""
        return any(p[0] <= t for p in self.placed.get(carrier, ()))

    def pocket_boxes(self, carrier: int, e_type: str, size, t: float, sizes, colors) -> list:
        """The products in *carrier*'s pockets at *t* as `BoxRow`s at its origin (yaw 0, base
        0): each in its slot, turned by the slot's angle, standing on the carrier's floor and
        stacked in the order they came (D1805)."""
        from nagasim.scene import item3d
        from nagasim.scene.scene3d import BoxRow

        shape = self.shapes.get(str(e_type).upper())
        if shape is None or size is None:
            return []
        floor = item3d.CARRIER_FLOOR.get(shape.shape, 0.4) * float(size[2])
        level: dict[int, float] = {}
        out = []
        for tp, slot, eid, p_type in sorted(self.placed.get(carrier, ())):
            if tp > t or not 0 <= slot < len(shape.slots):
                continue
            dims = sizes.get(str(p_type).upper())
            if dims is None:
                continue
            l, w, h = (float(v) for v in dims)
            s = shape.slots[slot]
            base = floor + level.get(slot, 0.0)
            level[slot] = level.get(slot, 0.0) + h
            # A slot's y is to the left of the carrier's x, as the cell turns it (y north): -z.
            out.append(BoxRow(id=eid, x=s.x, y=base + h / 2.0, z=-s.y, yaw=s.angle, w=l, h=h,
                              d=w, color=(colors or {}).get(str(p_type), "")
                              or (colors or {}).get(str(p_type).upper(), ""),
                              form=_solid(sizes, p_type)))
        return out
