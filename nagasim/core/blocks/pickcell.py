"""PICKCELL: one robot that picks products off flow belts and places them into carriers
(D1777-D1788).

The block has no links: it reads and changes FLOWBELT blocks by name. Its pure parts live in
`nagasim.core.pickplace` (it reads the settings and keeps the clock, ranks candidates and
places a multi-cup tool, `pickplace.align`); this module is the process.

Geometry is in the robot cell frame (`moves.cell_point`: x east, y north, Z up, metres, yaws
counter-clockwise in degrees), which is the frame `flowbelt.Track.as_track` hands out; the
floor plan's y is south, so a floor point (x, y) is (x, -y) here. Times are seconds inside a
decision and the model's time unit on the clock of the run.

The robot decides on events, never on a poll: when nothing can be done it sleeps until a
product or a carrier enters one of its search windows, a belt of its changes speed, or another
cell gives back a product or fills a pocket (D1782). A target the robot could meet only by
moving outside the area is marked and left alone while its belt moves; a belt that stops makes
its marked targets candidates again (D1783).

Products and pockets are claimed when a move is planned, in state shared by every cell of the
run, so two robots never take one product or fill one pocket twice (D1784). A placed product
is loaded into its carrier (`absorb_member`), so it leaves the run with the carrier.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np

from nagasim.core import conveyor_look, handling
from nagasim.core.base_process import BaseProcess
from nagasim.core.block_spec import BlockSpec, ParamSpec, renamed
from nagasim.core.blocks._common import absorb_member
from nagasim.core import pickplace
from nagasim.core.robotics.intercept import meet, on_track
from nagasim.core.timeunits import conversion_factor

log = logging.getLogger(__name__)

__all__ = ["PickCell", "Shared", "read_settings", "SPEC"]

_TOOL_DEFAULT = {"cups": {"row": {"count": 1, "pitch": 0.05}}}
_CANDIDATES = 30            # ranked targets tried per area and decision
_EPS = 1e-9
_DECK_M = float(conveyor_look.look_of({"type": "belt"})["height"])   # D1803


@dataclass
class Shared:
    """What every cell of a run sees: products claimed, pocket counts and reservations."""
    claimed: set = field(default_factory=set)
    reserved: dict = field(default_factory=dict)    # (carrier id, slot) -> pockets promised
    cells: list = field(default_factory=list)

    def poke_all(self, but=None):
        for c in self.cells:
            if c is not but:
                c.poke()


def shared(ctx) -> Shared:
    if ctx.pick_cells is None:
        ctx.pick_cells = Shared()
    return ctx.pick_cells


@dataclass
class _Lane:
    """An area wired to its belt: the read area, the belt block, factor metres per belt unit."""
    area: pickplace.Area
    belt: object
    factor: float
    window: object = None
    key: tuple = ()             # its line-control request, with `area.speed_adjust` (D1793)
    carrier: object = None      # the carrier its request is about


@dataclass
class _Target:
    """A product or a pocket at the decision instant: its belt item, its point now (cell
    frame, at the area's height) and what select ranked it as."""
    lane: _Lane
    item: object                # flowbelt.BeltItem (the product, or the carrier of a pocket)
    point: np.ndarray
    ranked: object              # pickplace.Item or pickplace.Pocket


@dataclass
class _Move:
    hover: float                # seconds
    wait: float
    descend: float
    meet: float                 # seconds from now to the meeting
    yaw: float
    tcp: np.ndarray             # TCP at the meeting
    after: np.ndarray           # TCP when tracking ends


def _turn(a: float, b: float) -> float:
    return abs((b - a + 180.0) % 360.0 - 180.0)


def _rot(v, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([v[0] * c - v[1] * s, v[0] * s + v[1] * c, 0.0])


class PickCell(BaseProcess):
    """Robot that picks products off flow belts into carriers.

    One robot with a multi-cup tool, its pick and place areas, a strategy, and gated moves
    timed by a timing table or the robot's speed. Use it for a delta or other picker over FLOWBELT belts; it takes no links. For a robot that
    loads a carrier waiting at a station, use BATCH with a robot."""

    def __init__(self, env, block, next_process=None):
        super().__init__(env, block, next_process)
        self.params = {}
        self.robot = ""
        self.tool = handling.read_tool(_TOOL_DEFAULT)
        self.tool_spec = {}
        self.cup_order = "lookahead"
        self.pick_areas, self.place_areas = [], []
        self.plan = pickplace.Plan()
        self.pick_mode = self.place_mode = "sequential"
        self.same_carrier = False
        self.pick_policy = pickplace.policy("exit", "pick")
        self.place_policy = pickplace.policy("exit", "place")
        self.moves = pickplace.Moves()
        self.timing = {}
        self.reach = None               # [x, y] of the robot's base when reach is checked
        self.home = []
        self.reject_type, self.wildcard_type = "REJECT", "ANY"
        # Run state
        self.held: dict = {}            # cup -> product entity
        self.breached: dict = {}        # id(belt) -> {product BeltItem, (carrier BeltItem, slot)}
        self.log: list = []             # one row per move, read by the KPI frame (D1795)
        self.first_move = None          # when the first move started (model time)
        self._wake = None
        self._moving = None             # the belt of the move under way, while approaching
        self._changed = None            # fires on that belt's next speed change
        self._hovered = 0.0
        self._mirrors = {}              # turn -> `pickplace.mirror` of the tool (D1898)
        self._placing = False
        self._cycle_from = None
        self._index = 0

    # -- the pieces the run reads ------------------------------------------------------------

    def self_process(self, entity):
        yield from ()

    def self_run(self, entity):
        raise RuntimeError(f"PICKCELL '{self.name}' takes no links: it reads its belts by name")

    def poke(self):
        if self._wake is not None and not self._wake.triggered:
            self._wake.succeed()

    # -- params ------------------------------------------------------------------------------

    def get_params_dict(self):
        return dict(self.params)

    def set_params_from_dict(self, param_dict):
        self.params = dict(param_dict)
        try:
            settings = read_settings(param_dict)
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"PICKCELL '{self.name}': {exc} (E_PICKCELL)") from None
        for key, value in settings.items():
            setattr(self, key, value)

    # -- wiring (graph_model, once every block is built) -----------------------------------------

    def wire(self, blocks: dict, layout: dict) -> None:
        """Find the belts, the robot and the carriers, open the search windows and start
        (graph_model, after the belts: wire_stage 2)."""
        where = f"PICKCELL '{self.name}'"
        self.carriers = handling.carriers_of(layout)
        robots = {r.get("name"): r for r in layout.get("robots") or [] if isinstance(r, dict)}
        self._sec = conversion_factor("time", self.ctx.time_unit, "seconds")
        record = robots.get(self.robot) if self.robot else None
        if self.robot and record is None:
            raise ValueError(f"{where}: no robot record '{self.robot}' (E_PICKCELL)")
        self.robot_model = None
        if record is not None:
            from nagasim.core.robotics.records import robot_from_record
            self.robot_model = robot_from_record(record)
        try:
            self.clock = pickplace.read_clock(self.timing, self.robot_model)
        except ValueError as exc:
            raise ValueError(f"{where}: {exc} (E_PICKCELL)") from None
        self._mirrors = {}
        if self.reach is not None and self.robot_model is None:
            raise ValueError(f"{where}: a reach check needs a robot (E_PICKCELL)")
        if not self.pick_areas or not self.place_areas:
            raise ValueError(f"{where}: a cell needs a pick area and a place area (E_PICKCELL)")
        self.shared = shared(self.ctx)
        self.shared.cells.append(self)
        self.lanes = {"pick": [], "place": []}
        for side, areas in (("pick", self.pick_areas), ("place", self.place_areas)):
            for area in areas:
                proc = blocks.get(area.belt)
                if proc is None or getattr(proc.block, "block_type", "") != "FLOWBELT":
                    raise ValueError(f"{where}: {side} area belt '{area.belt}' is not a FLOWBELT "
                                     f"(E_PICKCELL)")
                belt = proc.belt
                lane = _Lane(area, belt, belt.track.factor)
                a, b = area.window
                lane.window = belt.add_window(a / lane.factor, b / lane.factor,
                                              on_enter=lambda _i, _t: self.poke())
                if side == "place" and area.speed_adjust:
                    from nagasim.core import linecontrol
                    linecontrol.line_for(self.env, belt)
                    lane.key = (self.name, "area", len(self.lanes[side]))
                    belt.add_window(area.start / lane.factor, area.end / lane.factor,
                                    on_exit=lambda i, _t, ln=lane: self._left(ln, i),
                                    on_remove=lambda i, _t, ln=lane: self._left(ln, i))
                self.lanes[side].append(lane)
                if self._on_speed not in belt.speed_listeners:
                    belt.speed_listeners.append(self._on_speed)
                    belt.speed_listeners.append(lambda _t, _v, b=belt: self._belt_changed(b))
        if self.home:
            self.tcp = np.array([self.home[0], -self.home[1], self.home[2]])
        else:
            lane = self.lanes["pick"][0]
            mid = (lane.area.start + lane.area.end) / 2.0 / lane.factor
            pt, _tan = self._track_point(lane, mid, lane.area.lateral)
            self.tcp = np.array([pt[0], pt[1], lane.area.height + self.moves.lift])
        self.yaw = 0.0
        self.env.process(self._run())

    # -- belts -------------------------------------------------------------------------------

    def _left(self, lane, item):
        """The carrier of *lane*'s area request left the area: the request lapses (D1793)."""
        if item is lane.carrier:
            lane.carrier = None
            from nagasim.core.linecontrol import IDLE
            lane.belt.line.post(lane.key, IDLE)

    def _area_request(self, lane, carrier_item, drop):
        """After a place on an area with `speed_adjust`: the drop point's third asks for
        (1 + a), 1 or (1 - a) of nominal while the carrier is in the area and not full."""
        from nagasim.core import linecontrol
        area = lane.area
        desc = self.carriers.get(getattr(carrier_item.entity, "e_type", None))
        fill = linecontrol.fill_ratio(self.ctx.carrier_fill[carrier_item.entity.id],
                                      [s.capacity for s in desc.slots])
        if fill >= 1.0:
            lane.carrier = None
            request = linecontrol.IDLE
        else:
            lane.carrier = carrier_item
            along = self._along(lane, carrier_item, drop)
            request = linecontrol.Request(
                linecontrol.third_fraction(along, area.start, area.length, area.speed_adjust), True)
        lane.belt.line.post(lane.key, request)

    def _belt_changed(self, belt):
        """The belt of the move under way changed speed: cut the move (D1810)."""
        if self._moving is belt and not self._changed.triggered:
            self._changed.succeed()

    def _on_speed(self, _t, v):
        if v == 0:
            for lanes in self.lanes.values():
                for lane in lanes:
                    if lane.belt.speed == 0:
                        self.breached.pop(id(lane.belt), None)
        self.poke()

    @staticmethod
    def _track_point(lane, s, lateral_m=0.0):
        point, tangent = lane.belt.track.as_track()(s)
        if lateral_m:
            point = point + lateral_m * np.array([-tangent[1], tangent[0], 0.0])
        return point, tangent

    def _v(self, lane) -> float:
        """The belt's speed in belt units a second."""
        return lane.belt.speed / self._sec

    def _item_path(self, lane, item, offset):
        """path(t), t in seconds from now: the point *offset* (cell frame, from the item's
        centre now) rides with *item*, turning with the track."""
        s0 = lane.belt.s(item)
        lat = item.lateral * lane.factor
        centre = on_track(lane.belt.track.as_track(), s0, self._v(lane), lat)
        _p0, tan0 = lane.belt.track.as_track()(s0)
        h0 = math.degrees(math.atan2(tan0[1], tan0[0]))
        z = np.array([0.0, 0.0, lane.area.height])

        def path(t):
            p = centre(t)
            if not offset.any():
                return p + z
            _pt, tan = lane.belt.track.as_track()(s0 + self._v(lane) * t)
            dh = math.degrees(math.atan2(tan[1], tan[0])) - h0
            return p + _rot(offset, dh) + z
        return path

    def _along(self, lane, item, point, t=0.0):
        """Metres along the belt of *point* near *item*, *t* seconds from now: the item's
        abscissa plus the point's offset along the track's tangent there."""
        s = lane.belt.s(item) + self._v(lane) * t
        centre, tan = self._track_point(lane, s, item.lateral * lane.factor)
        return s * lane.factor + float(np.dot(point[:2] - centre[:2], tan[:2]))

    def _across(self, lane, item, point, t=0.0):
        s = lane.belt.s(item) + self._v(lane) * t
        centre, tan = self._track_point(lane, s)
        return float(np.dot(point[:2] - centre[:2], [-tan[1], tan[0]]))

    def _heading(self, lane, item) -> float:
        _p, tan = lane.belt.track.as_track()(lane.belt.s(item))
        return math.degrees(math.atan2(tan[1], tan[0])) % 360.0

    # -- candidates --------------------------------------------------------------------------

    def _types(self):
        return {"wildcard": self.wildcard_type, "reject": self.reject_type}

    def _products(self, lane, want):
        out = []
        breached = self.breached.get(id(lane.belt), ())
        for item in lane.window.items:
            if item in self.shared.claimed or item in breached:
                continue
            if not lane.area.across(item.lateral * lane.factor):
                continue
            kind = getattr(item.entity, "e_type", None)
            if not pickplace.compatible(kind, want, **self._types()):
                continue
            point, _tan = self._track_point(lane, lane.belt.s(item), item.lateral * lane.factor)
            point = np.array([point[0], point[1], lane.area.height])
            to_exit = lane.area.end - lane.belt.s(item) * lane.factor
            ranked = pickplace.Item(item, float(point[0]), float(point[1]), to_exit, kind, item.yaw)
            out.append(_Target(lane, item, point, ranked))
        return out

    def _pockets(self, lane, kind=...):
        """The open pockets of the carriers in *lane*'s window (claims counted), as targets;
        with *kind*, only those a product of that type may go into."""
        out = []
        breached = self.breached.get(id(lane.belt), ())
        for item in lane.window.items:
            desc = self.carriers.get(getattr(item.entity, "e_type", None))
            if desc is None or not desc.slots:
                continue
            cid = item.entity.id
            fill = self.ctx.carrier_fill.setdefault(cid, [0] * len(desc.slots))
            counts = [n + self.shared.reserved.get((cid, k), 0) for k, n in enumerate(fill)]
            centre, tan = self._track_point(lane, lane.belt.s(item), item.lateral * lane.factor)
            heading = math.degrees(math.atan2(tan[1], tan[0]))
            yaw = heading - item.yaw            # the item's yaw is clockwise, as the floor's
            to_exit = lane.area.end - lane.belt.s(item) * lane.factor
            pockets = pickplace.carrier_pockets(cid, desc.slots, float(centre[0]), float(centre[1]),
                                             yaw, to_exit, heading=heading, counts=counts)
            for p in pickplace.open_pockets(pockets, kind, **self._types()):
                if (item, p.index) in breached:
                    continue
                point = np.array([p.x, p.y, lane.area.height])
                if not lane.area.across(self._across(lane, item, point)):
                    continue
                out.append(_Target(lane, item, point, p))
        return out

    def _ranked(self, side, targets_of):
        """[(lane, ranked targets)] in the order the areas are served (D1761)."""
        pol = self.pick_policy if side == "pick" else self.place_policy
        rows = []
        for lane in self.lanes[side]:
            targets = targets_of(lane)
            by = {id(t.ranked): t for t in targets}
            order = pickplace.rank([t.ranked for t in targets], pol, tuple(self.tcp[:2]))
            rows.append((lane, [by[id(r)] for r in order]))
        urg = [pickplace.urgency([t.ranked for t in ts], lane.belt.speed) for lane, ts in rows]
        return [rows[i] for i in pickplace.serve_order(urg)]

    # -- one move ----------------------------------------------------------------------------

    def _plan(self, lane, anchor: _Target, cup: int, yaw: float, seq: str, tracking: float):
        """The move putting *cup* on *anchor* at *yaw*: a `_Move`, "limit" (it can be made only
        outside the area, or out of reach) or "wait" (on a stopped belt, short of the area)."""
        cx, cy, _a = self.tool.cups[cup]
        off = _rot((cx - self.tool.tcp[0], cy - self.tool.tcp[1]), yaw)
        loaded = bool(self.held)
        start = self.tcp.copy()
        dyaw = _turn(self.yaw, yaw)
        target = self._item_path(lane, anchor.item, anchor.point - self._centre(lane, anchor.item))

        def tcp_at(t):
            return target(t) - off

        def seconds(_s, end):
            return (self.clock.hover(float(np.hypot(*(end[:2] - start[:2]))), dyaw, loaded, seq)
                    + self.clock.vertical(start[2] - end[2], loaded, seq))

        area, v = lane.area, self._v(lane) * lane.factor           # m/s
        along_now = self._along(lane, anchor.item, tcp_at(0.0))
        if not area.across(self._across(lane, anchor.item, tcp_at(0.0))):
            return "limit"
        if v <= 0:
            if not area.start - _EPS <= along_now <= area.end + _EPS:
                return "wait"
            t_meet = seconds(start, tcp_at(0.0))
        else:
            t_max = (area.end - along_now) / v
            if t_max < 0:
                return "limit"
            got = meet(seconds, start, tcp_at, t_max)
            if got is None:
                return "limit"
            t_meet = max(got.t, (area.start - along_now) / v)
            if along_now + v * (t_meet + tracking) > area.end + _EPS:
                return "limit"
        tcp = tcp_at(t_meet)
        after = tcp_at(t_meet + tracking)
        if self.reach is not None and not (self._reachable(tcp, yaw) and self._reachable(after, yaw)):
            return "limit"
        hover = self.clock.hover(float(np.hypot(*(tcp[:2] - start[:2]))), dyaw, loaded, seq)
        descend = self.clock.vertical(start[2] - tcp[2], loaded, seq)
        # `meet` bisects to 1e-6 s: a slack below that is the solver's, not a wait over the belt.
        wait = t_meet - hover - descend
        wait = wait if wait > 1e-5 else 0.0
        return _Move(hover, wait, descend, hover + wait + descend, yaw, tcp, after)

    def _centre(self, lane, item):
        p, _t = self._track_point(lane, lane.belt.s(item), item.lateral * lane.factor)
        return np.array([p[0], p[1], lane.area.height])

    def _reachable(self, tcp, yaw) -> bool:
        from nagasim.core.robotics.chain import _DOWN, _rot as rot3, ik
        # #2202, D1877: an area's height is above the belt's deck (D1803) and the robot's base
        # stands on the floor, so the meeting is the kit belt's deck height higher than `tcp`.
        base = np.eye(4)
        base[:3, 3] = [self.reach[0], -self.reach[1], -_DECK_M]
        frame = np.eye(4)
        frame[:3, :3] = rot3((0, 0, 1), math.radians(yaw)) @ _DOWN
        frame[:3, 3] = tcp
        return ik(self.robot_model, np.linalg.inv(base) @ frame, self.robot_model.home) is not None

    def _breach(self, target: _Target):
        if target.lane.belt.speed <= 0:
            return
        if self.moves.on_limit == "stop":
            raise RuntimeError(f"PICKCELL '{self.name}': entity {target.item.entity.id} would take "
                               f"the robot outside its area (moves.on_limit stop)")
        key = target.item if isinstance(target.ranked, pickplace.Item) else (
            target.item, target.ranked.index)           # a pocket, not its whole carrier
        self.breached.setdefault(id(target.lane.belt), set()).add(key)

    def _yaws(self, lane, target, side):
        offsets = self.moves.pick_angles if side == "pick" else self.moves.place_angles
        return pickplace.yaw_candidates(self._heading(lane, target.item), offsets, self.yaw)

    def _poses(self, cups, yaws, usable):
        """(cup, yaw) for one sequential pick or place, cups outer and yaws inner as given, each
        replaced by the pose nearest the current yaw that puts the same cups over the same
        places (#2212, D1898): a turn the tool's symmetry makes the same pose (`pickplace.mirror`)
        whose held cups land where held cups were, each holding the same type, and whose cup
        is in *usable*. Only the listed yaws are taken, so the pick and place angles hold."""
        held = {c: getattr(p, "e_type", None) for c, p in self.held.items()}
        out = []
        for cup in cups:
            for yaw in yaws:
                best = (cup, yaw)
                for other in yaws:
                    if _turn(self.yaw, other) >= _turn(self.yaw, best[1]) - _EPS:
                        continue
                    p = self._mirror(other - yaw)
                    if (p is not None and p[cup] in usable
                            and all(p[c] in held and held[p[c]] == kind for c, kind in held.items())):
                        best = (p[cup], other)
                if best not in out:
                    out.append(best)
        return out

    def _mirror(self, turn):
        key = round(turn % 360.0, 6)
        if key not in self._mirrors:
            self._mirrors[key] = pickplace.mirror(self.tool.cups, self.tool.tcp, key)
        return self._mirrors[key]

    def _execute(self, lane, move: _Move, pairs, side: str, lift: float, tracking: float):
        """Run *move*: hover, wait, descend, grip or release each (cup, target) of *pairs*,
        track, lift; trace each segment (D1785) and log the move."""
        seq, sec = side, self._sec
        first = pairs[0][1]
        subject = first.item.entity if side == "pick" else self.held[pairs[0][0]]
        if self._cycle_from is None:
            self._cycle_from = self.first_move = self.env.now
        start = self.tcp.copy()
        self._hovered = 0.0
        move = yield from self._approach(lane, move, pairs, side, tracking, subject)
        if move is None:
            return
        emptied = False
        for cup, target in pairs:
            cup_at = self.tcp + _rot(np.array(self.tool.cups[cup][:2]) - self.tool.tcp, self.yaw)
            if side == "pick":
                self.shared.claimed.discard(target.item)
                if not target.item.on_belt:             # gone during the move: nothing to grip
                    continue
                target.lane.belt.remove(target.item)
                self.held[cup] = target.item.entity
                self._grip("grip", target.item.entity, cup, -1, -1, cup_at)
            else:
                key = (target.ranked.carrier, target.ranked.index)
                self.shared.reserved[key] -= 1
                if not self.shared.reserved[key]:
                    del self.shared.reserved[key]
                if not target.item.on_belt:     # the carrier left the belt during the move
                    continue
                product = self.held.pop(cup)
                self.ctx.carrier_fill[key[0]][key[1]] += 1
                absorb_member(self, product, target.item.entity)
                self._grip("release", product, cup, key[1], key[0], cup_at)
                emptied = not self.held
                if target.lane.key:
                    self._area_request(target.lane, target.item, cup_at)
                for listener in list(self.ctx.fill_listeners):
                    listener()
        cycle = None
        if emptied:
            cycle = (self.env.now - self._cycle_from) * sec
            self._cycle_from = self.env.now
        self.shared.poke_all(self)
        loaded = bool(self.held)
        self._phase(subject, "track", tracking, move.after, self.yaw)
        yield self.env.timeout(tracking / sec)
        tracked = float(np.linalg.norm(move.after - self.tcp))
        self.tcp = move.after.copy()
        up = self.tcp + np.array([0.0, 0.0, lift])
        dz = self.clock.vertical(lift, loaded, seq)
        self._phase(subject, "lift", dz, up, self.yaw)
        yield self.env.timeout(dz / sec)
        self.tcp = up
        self.log.append({"t": self.env.now - (tracking + dz) / sec, "kind": side, "cups": len(pairs),
                         "path": pickplace.move_path(self._hovered, start[2] - move.tcp[2], tracked, lift),
                         "cycle": cycle})

    def _approach(self, lane, move: _Move, pairs, side, tracking, subject):
        """Hover, wait and descend to the meeting of *move*. A speed change of *lane*'s belt
        on the way cuts the segment where the tool is (a `replan` phase at its pose) and the
        meeting is solved again from there with the belt's new motion (D1810): a new move, a
        hold while the belt is stopped short of the area, or, with no meeting left inside the
        area, the move given up as `moves.on_limit` says (D1811). Returns the move made, or
        None when given up."""
        sec = self._sec
        cup, anchor = pairs[0]
        # The target's point rides with its item: its offset from the item's centre now, turned
        # with the track as the item moves on, gives the point at a later instant.
        offset = anchor.point - self._centre(lane, anchor.item)
        heading = self._heading(lane, anchor.item)
        while True:
            self._changed = self.env.event()
            self._moving = lane.belt
            cut = False
            for kind, dt, flat in (("hover", move.hover, True), ("wait", move.wait, None),
                                   ("descend", move.descend, False)):
                if kind == "wait" and dt <= _EPS:
                    continue
                begin, t0, yaw0 = self.tcp.copy(), self.env.now, self.yaw
                end = (begin if flat is None else
                       np.array([move.tcp[0], move.tcp[1], begin[2]]) if flat else move.tcp.copy())
                self._phase(subject, kind, dt, end, move.yaw)
                timer = self.env.timeout(dt / sec)
                done = yield timer | self._changed
                if timer in done:
                    self._hovered += float(np.hypot(*(end[:2] - begin[:2])))
                    self.tcp, self.yaw = np.array(end, dtype=float), move.yaw
                    continue
                k = min(1.0, (self.env.now - t0) * sec / dt) if dt > 0 else 1.0
                self.tcp = begin + (end - begin) * k
                self._hovered += float(np.hypot(*(self.tcp[:2] - begin[:2])))
                if kind == "hover":
                    turn = (move.yaw - yaw0 + 180.0) % 360.0 - 180.0
                    self.yaw = yaw0 + turn * k
                self._phase(subject, "replan", 0.0, self.tcp, self.yaw)
                cut = True
                break
            self._moving = None
            if not cut:
                return move
            while True:
                turn = self._heading(lane, anchor.item) - heading
                now = _Target(lane, anchor.item,
                              self._centre(lane, anchor.item) + _rot(offset, turn), anchor.ranked)
                again = self._plan(lane, now, cup, move.yaw, side, tracking)
                if again != "wait":
                    break
                self._changed = self.env.event()     # stopped short of the area: hold
                self._moving = lane.belt
                yield self._changed
                self._moving = None
            if isinstance(again, _Move):
                move = again
                continue
            self._give_up(pairs, side)
            return None

    def _give_up(self, pairs, side):
        """No meeting is left inside the area after a speed change: the targets go back to
        every cell, marked for this one as `_breach` marks them (D1811)."""
        for _cup, t in pairs:
            if side == "pick":
                self.shared.claimed.discard(t.item)
            else:
                key = (t.ranked.carrier, t.ranked.index)
                self.shared.reserved[key] -= 1
                if not self.shared.reserved[key]:
                    del self.shared.reserved[key]
        self._breach(pairs[0][1])
        self.shared.poke_all(self)

    def _phase(self, subject, kind, seconds, end, yaw):
        self._index += 1
        self.emit("cycle_phase", entity=subject, state=kind, value=float(self._index),
                  duration=seconds / self._sec, x0=float(end[0]), y0=float(-end[1]),
                  x1=float(end[2]), y1=float(yaw))

    def _grip(self, kind, product, cup, pocket, carrier, at):
        self.emit(kind, entity=product, value=float(cup), unit=int(pocket), ahead=int(carrier),
                  x0=float(at[0]), y0=float(-at[1]), x1=float(at[2]), y1=float(self.yaw))

    # -- picking -----------------------------------------------------------------------------

    def _free_cups(self):
        order = range(len(self.tool.cups)) if self.cup_order == "lookahead" else self.cup_order
        return [c for c in order if c not in self.held]

    def _pick(self, want, need):
        """One pick move (sequential: one product; concurrent: *need* at once). False when
        nothing can be picked now."""
        free = self._free_cups()
        last = len(self.held) + 1 >= need
        for lane, targets in self._ranked("pick", lambda ln: self._products(ln, want)):
            if self.pick_mode == "concurrent" and need - len(self.held) > 1:
                done = yield from self._concurrent(lane, targets, free[:need - len(self.held)], "pick")
                if done:
                    return True
                continue
            tracking = self.moves.tracking_pick
            lift = self.moves.lift if last else self.moves.multi_pick_lift
            for k, target in enumerate(targets[:_CANDIDATES]):
                nxt = targets[k + 1].point[:2] if k + 1 < len(targets) else None
                limited = False
                cups = pickplace.cup_order(self.tool.cups, free, target.point[:2], nxt, self.yaw,
                                       order=self.cup_order, tcp=self.tool.tcp)
                for cup, yaw in self._poses(cups, self._yaws(lane, target, "pick"), free):
                    move = self._plan(lane, target, cup, yaw, "pick", tracking)
                    if isinstance(move, _Move):
                        self.shared.claimed.add(target.item)
                        yield from self._execute(lane, move, [(cup, target)], "pick", lift, tracking)
                        return True
                    limited = limited or move == "limit"
                if limited:
                    self._breach(target)
        return False

    def _concurrent(self, lane, targets, cups, side):
        """One move serving every cup of *cups* at once on *lane* (`pickplace.align`)."""
        if not cups:
            return False
        tol = self.moves.tolerance_pick if side == "pick" else self.moves.tolerance_place
        tracking = self.moves.tracking_pick if side == "pick" else self.moves.tracking_place
        groups = [targets[:_CANDIDATES]]
        if side == "place" and self.same_carrier:
            by = {}
            for t in targets:
                by.setdefault(t.ranked.carrier, []).append(t)
            groups = [g[:_CANDIDATES] for g in by.values()]
        pol = self.pick_policy if side == "pick" else self.place_policy
        bias = (pol.keys[0].by, pol.keys[0].ascending) if pol.keys[0].by in ("x", "y") else None
        offsets = [self.tool.cups[c] for c in cups]
        for group in groups:
            if len(group) < len(cups):
                continue
            ranked = [t.ranked for t in group]

            def accept(k, t, group=group):
                if side == "pick":
                    return True
                kind = getattr(self.held[cups[k]], "e_type", None)
                return pickplace.compatible(kind, group[t].ranked.type, **self._types())
            yaws = self._yaws(lane, group[0], side)
            fit = pickplace.align(offsets, ranked, yaws, tol, tcp=self.tool.tcp, accept_pair=accept,
                              bias=bias)
            if fit is None:
                continue
            pairs = [(cups[k], group[t]) for k, t in fit.pairs]
            move = self._plan(lane, pairs[0][1], pairs[0][0], fit.yaw, side, tracking)
            if not isinstance(move, _Move):
                if move == "limit":
                    self._breach(min((t for _c, t in pairs), key=lambda t: t.ranked.to_exit))
                continue
            self._claim(pairs, side)
            yield from self._execute(lane, move, pairs, side, self.moves.lift, tracking)
            return True
        return False

    def _claim(self, pairs, side):
        for _cup, t in pairs:
            if side == "pick":
                self.shared.claimed.add(t.item)
            else:
                key = (t.ranked.carrier, t.ranked.index)
                self.shared.reserved[key] = self.shared.reserved.get(key, 0) + 1

    # -- placing -----------------------------------------------------------------------------

    def _place(self):
        """One place move (sequential: one product; concurrent: every held one). False when
        nothing can be placed now."""
        held_types = {getattr(p, "e_type", None) for p in self.held.values()}
        for lane, targets in self._ranked("place", self._pockets):
            if self.place_mode == "concurrent" and len(self.held) > 1:
                cups = [c for c in range(len(self.tool.cups)) if c in self.held]
                done = yield from self._concurrent(lane, targets, cups, "place")
                if done:
                    return True
                continue
            tracking = self.moves.tracking_place
            for k, target in enumerate(targets[:_CANDIDATES]):
                if not any(pickplace.compatible(t, target.ranked.type, **self._types()) for t in held_types):
                    continue
                nxt = targets[k + 1].point[:2] if k + 1 < len(targets) else None
                full = [c for c in range(len(self.tool.cups)) if c in self.held
                        and pickplace.compatible(getattr(self.held[c], "e_type", None),
                                              target.ranked.type, **self._types())]
                limited = False
                cups = pickplace.cup_order(self.tool.cups, full, target.point[:2], nxt, self.yaw,
                                       order=self.cup_order, tcp=self.tool.tcp)
                for cup, yaw in self._poses(cups, self._yaws(lane, target, "place"), full):
                    move = self._plan(lane, target, cup, yaw, "place", tracking)
                    if isinstance(move, _Move):
                        self._claim([(cup, target)], "place")
                        yield from self._execute(lane, move, [(cup, target)], "place",
                                                 self.moves.lift, tracking)
                        return True
                    limited = limited or move == "limit"
                if limited:
                    self._breach(target)
        return False

    # -- the loop ----------------------------------------------------------------------------

    def _need(self):
        n = len(self.tool.cups)
        return min(self.plan.count or n, n) if self.plan.strategy == "plan_first" else n

    def _step(self):
        """One decision: a move made (True) or nothing to do now (False)."""
        need = self._need()
        placing = bool(self.held) and (len(self.held) >= need or self._placing)
        if placing:
            self._placing = True
            done = yield from self._place()
            if not self.held:
                self._placing = False
            return done
        want = self.plan.type if self.plan.strategy == "plan_first" else None
        if self.plan.strategy == "plan_first" and not self.held:
            if not any(ts for _lane, ts in self._ranked(
                    "place", lambda ln: self._pockets(ln, want if want else ...))):
                return False
        done = yield from self._pick(want, need)
        return done

    def _run(self):
        while True:
            done = yield from self._step()
            if not done:
                self._wake = self.env.event()
                yield self._wake
                self._wake = None



def read_settings(params: dict) -> dict:
    """A PICKCELL's parameters as the block keeps them (attribute name: value); the schema
    reads them the same way (D1777). Raises ValueError for one it cannot read."""
    out = {"robot": str(params.get("robot", "") or "").strip()}
    out["tool_spec"] = dict(params.get("tool") or _TOOL_DEFAULT)
    tool = out["tool"] = handling.read_tool(out["tool_spec"])
    if not tool.cups:
        raise ValueError("the tool has no cups")
    order = params.get("cup_order") or "lookahead"
    if order != "lookahead" and not (isinstance(order, list)
                                     and sorted(order) == list(range(len(tool.cups)))):
        raise ValueError("cup_order is \"lookahead\" or a list naming every cup once")
    out["cup_order"] = order
    out["pick_areas"] = [pickplace.read_area(a, f"pick area {k}")
                         for k, a in enumerate(params.get("pick_areas") or [])]
    out["place_areas"] = [pickplace.read_area(a, f"place area {k}")
                          for k, a in enumerate(params.get("place_areas") or [])]
    for k, a in enumerate(out["pick_areas"]):
        if a.speed_adjust:
            raise ValueError(f"pick area {k}: speed_adjust is for place areas")
    out["plan"] = pickplace.read_plan(params.get("strategy", "pick_first"), params.get("plan"))
    for key in ("pick_mode", "place_mode"):
        mode = params.get(key, "sequential")
        if mode not in pickplace.MODES:
            raise ValueError(f"{key} is one of {', '.join(pickplace.MODES)}, not {mode!r}")
        out[key] = mode
    out["same_carrier"] = bool(params.get("same_carrier", False))
    out["pick_policy"] = pickplace.policy(params.get("pick_policy") or "exit", "pick")
    out["place_policy"] = pickplace.policy(params.get("place_policy") or "exit", "place")
    out["moves"] = pickplace.read_moves(params.get("moves"))
    out["timing"] = dict(params.get("timing") or {})
    pickplace.read_clock(out["timing"], _Profiled())       # the robot itself is read when wired
    reach = params.get("reach") or {}
    if not isinstance(reach, dict) or set(reach) - {"at"}:
        raise ValueError("reach must be {at: [x, y]}, or empty")
    at = reach.get("at")
    if reach and not (isinstance(at, list) and len(at) == 2):
        raise ValueError("reach at must be [x, y], the robot's base in metres on the floor plan")
    out["reach"] = [float(at[0]), float(at[1])] if reach else None
    home = params.get("home") or []
    if home and not (isinstance(home, list) and len(home) == 3):
        raise ValueError("home must be [x, y, z] in metres (floor plan x and y), or empty")
    out["home"] = [float(v) for v in home]
    types = params.get("types") or {}
    if not isinstance(types, dict) or set(types) - {"reject", "wildcard"}:
        raise ValueError("types must be {reject, wildcard}")
    out["reject_type"] = str(types.get("reject") or "REJECT")
    out["wildcard_type"] = str(types.get("wildcard") or "ANY")
    return out

class _Profiled:
    """A stand-in robot for checking `timing` before the robot record is read."""
    tcp_speed = 1.0
    tcp_accel = 1.0


# -- what the model check and submodel flattening ask of the block (D1935) --------------

_PICKCELL_HINTS = {
    "setting": "see the PICKCELL reference for its areas, tool, moves and timing",
    "belt": "name a FLOWBELT block of the model in every area's \"belt\"",
    "links": "delete the links to and from the cell: it reads its belts by name",
    "robot": "add the robot to \"robots\", or clear `robot` and give a timing table",
    "clock": "give timing.table, or a robot whose record has tcp_speed and tcp_accel",
    "carrier": "give that entity type a `carrier` description in the model's entities",
    "reach": "name the robot, or clear `reach`",
}


def check_params(problems: list, name: str, params: dict, at: str, layout: dict) -> None:
    """A PICKCELL's settings as the block reads them, its belts (FLOWBELT blocks of the model)
    and its robot (a `robots` record) (D1777): what the run refuses when it is built."""
    from nagasim.core.problems import problem
    blocks = {b.get("name"): str(b.get("type", "")).upper() for b in layout.get("blocks", [])}

    def fault(case, text, where):
        problems.append(problem("E_PICKCELL", f"{name}: {text}", f"{at}/{where}".rstrip("/"),
                                block=name, hint=_PICKCELL_HINTS[case],
                                fields={"case": case, "fault": text}))
    try:
        cell = read_settings(params)
    except (ValueError, TypeError, KeyError) as exc:
        fault("setting", str(exc), "")
        return
    for side in ("pick", "place"):
        if not cell[f"{side}_areas"]:
            fault("setting", f"a cell needs at least one {side} area", f"{side}_areas")
        for k, a in enumerate(cell[f"{side}_areas"]):
            if blocks.get(a.belt) != "FLOWBELT":
                fault("belt", f"{side} area {k}: '{a.belt}' is not a FLOWBELT block",
                      f"{side}_areas/{k}/belt")
    _check_place_carriers(problems, name, cell, at, layout)
    if any(name in (link.get("source"), link.get("target")) for link in layout.get("links") or []
           if isinstance(link, dict)):
        fault("links", "a PICKCELL takes no links: it reads its belts by name", "")
    robots = {r.get("name") for r in layout.get("robots") or [] if isinstance(r, dict)}
    if cell["robot"] and cell["robot"] not in robots:
        fault("robot", f"no robot record '{cell['robot']}'", "robot")
    if not cell["timing"].get("table"):
        # #2221: a named robot is a clock only when its record has both speeds
        record = next((r for r in layout.get("robots") or []
                       if isinstance(r, dict) and r.get("name") == cell["robot"]), None)
        if not cell["robot"]:
            fault("clock", "give timing.table or a robot with tcp_speed and tcp_accel", "timing")
        elif record is not None and not (record.get("tcp_speed") and record.get("tcp_accel")):
            fault("clock", f"robot '{cell['robot']}' has no tcp_speed and tcp_accel, and no "
                           "timing.table is given", "timing")
    if cell["reach"] is not None and not cell["robot"]:
        fault("reach", "a reach check needs a robot", "reach")


def _check_place_carriers(problems: list, name: str, cell: dict, at: str, layout: dict) -> None:
    """W_PICKCELL_CARRIER (#2222): a place area on a belt whose chain pitch brings an entity type
    with no `carrier` description has no pockets to fill: the cell runs, places nothing and
    every product is missed, with nothing saying why."""
    from nagasim.core.problems import problem
    carriers = {str(r.get("name")).upper() for r in layout.get("entities") or []
                if isinstance(r, dict) and r.get("carrier")}
    belts = {b.get("name"): b.get("params") or {} for b in layout.get("blocks", [])
             if isinstance(b, dict) and str(b.get("type", "")).upper() == "FLOWBELT"}
    said = set()
    for k, area in enumerate(cell["place_areas"]):
        belt = belts.get(area.belt)
        if belt is None or not belt.get("pitch") or area.belt in said:
            continue
        kind = str(belt.get("pitch_type") or "CARRIER")
        if kind.upper() in carriers:
            continue
        said.add(area.belt)
        problems.append(problem(
            "W_PICKCELL_CARRIER",
            f"{name}: place area {k}: belt '{area.belt}' brings '{kind}' entities, which have no "
            "`carrier` description, so there are no pockets to fill",
            f"{at}/place_areas/{k}/belt", block=name, hint=_PICKCELL_HINTS["carrier"],
            fields={"case": "carrier", "belt": area.belt, "entity_type": kind}))


def rename_refs(params: dict, names: dict, keep=None) -> dict:
    """*params* with each pick and place area's `belt` renamed through *names* (D1777,
    #2213); the same dict when nothing changes."""
    out = dict(params)
    for key in ("pick_areas", "place_areas"):
        if isinstance(params.get(key), list):
            out[key] = [{**a, "belt": renamed(a.get("belt"), names)}
                        if isinstance(a, dict) and renamed(a.get("belt"), names) else a
                        for a in params[key]]
    return params if out == params else out


SPEC = BlockSpec(
    type_name="PICKCELL", cls=PickCell,
    params=(
        ParamSpec("robot", str, "",
                  description="Name of a record in \"robots\": its tcp_speed and tcp_accel time "
                              "the moves when there is no timing table, and a reach check uses "
                              "its joints. Empty: a timing table is needed.", quantity="none"),
        ParamSpec("tool", dict, {},
                  description="The tool: {\"cups\": a layout in metres, "
                              "\"angle\", \"tcp\": [x, y], \"cup\": {radius, height (extended), "
                              "held_height (retracted while holding)}, \"plate\"}. Empty: one cup.",
                  quantity="none"),
        ParamSpec("cup_order", list, [],
                  description="Cups to use for one-at-a-time moves: \"lookahead\" (the cup "
                              "that leaves another free cup nearest the next target) or a fixed "
                              "list naming every cup once. Empty: lookahead.",
                  quantity="none", kinds=("table",)),
        ParamSpec("pick_areas", list, [],
                  description="Where the robot picks: [{\"belt\": a FLOWBELT, \"from\", \"length\", "
                              "\"width\", \"lateral\"?, \"height\"?, \"search\"?: {\"start\", "
                              "\"length\"}, \"speed_adjust\"? (place areas)}], metres along the "
                              "belt from its entry and across it; "
                              "the area is the robot's software limit, the search stretch (from "
                              "`from`, may start upstream or run past the exit) holds its candidates.",
                  quantity="none", kinds=("table",)),
        ParamSpec("place_areas", list, [],
                  description="Where the robot places, as pick_areas: the carriers on those belts "
                              "whose entity type has a `carrier` description. speed_adjust a: a "
                              "drop in the area's upstream, middle or downstream third asks the "
                              "belt's line for (1 + a), 1 or (1 - a) of its speed until the "
                              "carrier is full or leaves.",
                  quantity="none", kinds=("table",)),
        ParamSpec("strategy", str, "pick_first", quantity="none", kinds=("choice",),
                  description="\"pick_first\": fill the tool, then empty it. \"plan_first\": wait for "
                              "a free pocket of the plan's type, then pick the plan's count."),
        ParamSpec("plan", dict, {},
                  description="With plan_first: {\"count\": products per cycle (0: one per cup), "
                              "\"type\": the product type (absent: any good product)}.",
                  quantity="none"),
        ParamSpec("pick_mode", str, "sequential", quantity="none", kinds=("choice",),
                  description="\"sequential\": one product per move. \"concurrent\": one move fills "
                              "every cup it needs, the tool turned and placed so each cup meets a "
                              "product within tolerance_pick."),
        ParamSpec("place_mode", str, "sequential", quantity="none", kinds=("choice",),
                  description="\"sequential\": one pocket per move. \"concurrent\": one move empties "
                              "the tool."),
        ParamSpec("same_carrier", bool, False, quantity="none",
                  description="With a concurrent place: every product of the move goes into one carrier."),
        ParamSpec("pick_policy", dict, {},
                  description="How pick candidates are ranked: {\"preset\"?, \"filter\"?, \"key\"?, "
                              "\"then\"?} (presets: exit, x_low_first, x_high_first, y_low_first, "
                              "y_high_first, band, band_else_exit). Empty: exit.", quantity="none"),
        ParamSpec("place_policy", dict, {},
                  description="How pockets are ranked, as pick_policy (presets: exit, x_low_first, "
                              "x_high_first, y_low_first, y_high_first, emptiest_carrier, "
                              "only_empty, fill_limit). Empty: exit.", quantity="none"),
        ParamSpec("moves", dict, {},
                  description="{\"lift\", \"multi_pick_lift\" (between picks of one sequential "
                              "pick), \"tracking_pick\", \"tracking_place\" (seconds the tool follows "
                              "the belt), \"tolerance_pick\", \"tolerance_place\", \"pick_angles\", "
                              "\"place_angles\" (degrees from the belt's heading), \"on_limit\": "
                              "\"drop\" or \"stop\"}, metres and seconds.", quantity="none"),
        ParamSpec("timing", dict, {},
                  description="{\"table\"?: {\"name\", \"rows\": [[\"ptp\" or \"lift\", \"empty\" "
                              "or \"loaded\", mm, s], ...], \"at_override\"}, \"override_pick\", "
                              "\"override_place\", \"rule\": \"linear\" or \"fixed\", \"yaw_speed\": "
                              "degrees a second (default: the robot's yaw axis speed, else 1200)}. No table: the "
                              "robot's tcp_speed and tcp_accel.",
                  quantity="none"),
        ParamSpec("reach", dict, {},
                  description="{\"at\": [x, y]}: the robot's base on the floor plan, metres; a "
                              "meeting its joints cannot reach is refused (needs `robot`). "
                              "Empty: no check.", quantity="none"),
        ParamSpec("home", list, [],
                  description="Where the tool starts, [x, y, z] in metres (floor plan x and y). "
                              "Empty: over the first pick area's middle, a lift above it.",
                  quantity="none"),
        ParamSpec("types", dict, {},
                  description="{\"reject\": the product type never picked (REJECT), "
                              "\"wildcard\": the type that matches any other (ANY)}; names "
                              "compare without case.", quantity="none"),
    ),
    factory=lambda env, block: PickCell(env, block),
    family="move",
    unlinked=True,          # D1777: no flow of its own; it reads its belts by name
    changes_count=True,     # #2191: products ride out inside their carriers
    check=check_params,
    rename_refs=rename_refs,
    wire_stage=2,           # after the belts, whose lines its areas join
)
