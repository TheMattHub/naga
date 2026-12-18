"""Vehicle spacing on the path network (D1729, D1731-D1735, D1742-D1748): opt-in room per vehicle.

The network section's `traffic` turns it on:

    "network": {..., "traffic": {"spacing": true, "gap_m": 1.0}}

Off (the default) nothing here is built and every model runs as before. On, every vehicle of a
network-motion fleet (not a gantry, not a worker fleet) holds room on the floor:

* **Slots.** Each node is a slot, and each segment has interior slots at most half a pitch apart,
  where the pitch is the longest vehicle (`length_m`, default 2.4 m) plus `gap_m`. A vehicle
  stands on one slot and, while it drives, holds the slots it is between.
* **Room.** Two slots conflict when the footprints of a vehicle on each would overlap: a node is
  a disc a pitch across (a dead end, such as a bay, a rectangle along its one segment), an
  interior slot a rectangle a pitch long and the widest vehicle
  (`width_m`, default 0.45 of its length) plus the gap wide, along its segment. A slot is free
  for a vehicle when no slot conflicting with it is held by another one (a node's own
  `capacity`, or the points of a charger on it, lets that many stand on it, and while it has room
  they keep its approach free, D1748). So a vehicle keeps
  a pitch behind the one ahead, queues behind a busy stop on its approach and never stands on
  another one.
* **Lanes.** A `two_way` segment is two lanes, one each way, each half the room's width to the
  right of its direction: the two never conflict, so vehicles pass on it (D1742). A segment
  marked `single_track` is one lane: a vehicle reserves a run of consecutive single-track
  segments whole, its far node and every slot of its approach that would block the run's entry,
  before it moves onto the approach; others wait outside, and passing happens at nodes. Two
  one-way segments joining the same nodes in opposite directions are two lanes as well.
* **Nodes are taken with their room.** A node's approach (the slots overlapping it or a slot of
  another segment ending there) is taken with the node, all or none; leaving a node, the slots
  still touching it are passed in one go; a node driven through is taken with the stretch beyond
  it that touches it, on through the next node when that stretch ends on its approach (D1743,
  D1747). A drive into a dead end whose spur has no slot clear of both ends takes the room of
  the junction in front of it with the spur and the bay, so it never shuts in the vehicle there;
  one that starts on that junction turns off it and back first, off the bay vehicle's way out,
  and may wait on a dead end it turns back at (`MoverFleet._clear_junction`, #2256, D2025-D2026).
* **Idle vehicles yield.** A free idle vehicle standing in the way of a request (when the wait
  begins, or when it goes idle later) heads for the nearest free node clear of the room asked
  for, by a way that does not cross the asker's own room, and stops at the first node on that
  way clear of the room asked for (it waits for each node it passes anyway), idle there
  (D1831). Vehicles sharing a node by capacity do not keep its approach, so none is asked aside
  for it.
* **Start.** Each vehicle starts on its node; one whose node is taken stands on the nearest free
  node, else on the nearest free slot along a lane, from which its first drive goes on (D1746).
* **Deadlock.** When a request waits, the wait-for graph of the waiting vehicles is checked: a
  cycle of vehicles that each wait for room another one in the cycle holds can never move, and
  the run ends naming it, as D117 does for segment capacities. An idle vehicle in the way whose
  every way out is kept by such vehicles is part of the cycle (D1744).

`Spacing.grant` is the one decision point (which slots a vehicle may take now): a replaceable
policy, so a later agent-based rule (vehicles that sense, yield and negotiate) can stand in for
it without touching the drive.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["Lanes", "Spacing", "lane_shift", "Stop", "DEFAULT_LENGTH_M", "WIDTH_SHARE", "spacing_spec",
           "lane_problems"]

DEFAULT_LENGTH_M = 2.4      # a fleet's `length_m` when it gives none (the floor plan's marker)
WIDTH_SHARE = 0.45          # a fleet's width when it gives no `width_m`, as the 3D box is drawn
_EPS = 1e-6
# #2306: two segments meet straight on where their directions differ by less than this.
STRAIGHT_COS = math.cos(math.radians(5.0))
# #2306: a leg's taper (`y1`) plus these marks an end where the vehicle keeps its lane.
KEEP_IN, KEEP_OUT = 2.0, 4.0


def spacing_spec(section) -> dict | None:
    """The network section's `traffic` when it turns spacing on, else None."""
    traffic = (section or {}).get("traffic") if isinstance(section, dict) else None
    if isinstance(traffic, dict) and traffic.get("spacing"):
        return traffic
    return None


@dataclass(frozen=True)
class Stop:
    """One place along a drive: its slot, the index of the path's segment it lies on (the
    segment ending there, for a node; -1 for the start), its distance from the start and, for a
    node, its name."""
    slot: tuple
    j: int
    d: float
    node: str | None


class Lanes:
    """The geometry of spacing, with no run: the pitch, the room's width, the slots per segment
    and where a two-lane segment's lanes lie. The 3D view draws by it too."""

    def __init__(self, network, spec: dict, sizes: list[tuple[float, float]]):
        self.network = network
        gap = max(float(spec.get("gap_m", 1.0) or 0.0), 0.0)
        longest = max((s[0] for s in sizes), default=DEFAULT_LENGTH_M)
        widest = max((s[1] for s in sizes), default=DEFAULT_LENGTH_M * WIDTH_SHARE)
        self.pitch = longest + gap
        self.width = widest + gap
        self.step = self.pitch / 2.0
        # Plan units per length unit: a segment's length over its drawn length (the network's
        # `length_factor` for every segment that declares no length of its own).
        ratios = sorted(seg.length / d for seg in network.segments
                        if (d := math.dist(network.point(seg.a), network.point(seg.b))) > 0)
        self.scale = ratios[len(ratios) // 2] if ratios else 1.0
        self.cuts = {seg.index: max(1, math.ceil(seg.length / self.step - _EPS))
                     for seg in network.segments}
        # D1832: each lane of a two-lane segment is its own `lane_width_m`, else the network's,
        # else the room's width (the widest vehicle plus the gap), so by default it always fits.
        default = spec.get("lane_width_m")
        default = float(default) if _positive(default) else self.width
        self.lane_width = {seg.index: getattr(seg, "lane_width", None) or default
                           for seg in network.segments if self.two_lane(seg)}

    @staticmethod
    def two_lane(seg) -> bool:
        return seg.two_way and not seg.single_track

    def lane(self, seg) -> tuple[float, float]:
        """`(offset, taper)` of a leg on *seg* for the trace (`y0`, `y1`): how far to the right
        of its direction a vehicle drives, in plan units, and the share of the segment over
        which it eases in from a node and out to one (its first and last slot); (0, 0) on a
        segment of one lane."""
        if not self.two_lane(seg):
            return 0.0, 0.0
        return self.lane_width[seg.index] / 2.0 / self.scale, 1.0 / self.cuts[seg.index]

    def lane_on(self, path, segments, j: int) -> tuple[float, float]:
        """`lane` of the leg on segment *j* of a drive along *path*, its taper plus `KEEP_IN`
        and `KEEP_OUT` where the drive comes in or goes on straight, in a lane of the same
        offset: the vehicle keeps its lane through that node and eases only where it turns,
        starts or stops (#2306; eased at every node, it wove along an aisle of junctions)."""
        offset, taper = self.lane(segments[j])
        if not offset:
            return offset, taper
        if j > 0 and self._straight(path, segments, j - 1, offset):
            taper += KEEP_IN
        if j + 1 < len(segments) and self._straight(path, segments, j, offset):
            taper += KEEP_OUT
        return offset, taper

    def _straight(self, path, segments, j: int, offset: float) -> bool:
        """Whether segments *j* and *j* + 1 of *path* meet straight on, both in lanes *offset*
        to the right."""
        if any(abs(self.lane(seg)[0] - offset) > _EPS for seg in segments[j:j + 2]):
            return False
        (ax, ay), (bx, by), (cx, cy) = (self.network.point(n) for n in path[j:j + 3])
        ux, uy, vx, vy = bx - ax, by - ay, cx - bx, cy - by
        norm = math.hypot(ux, uy) * math.hypot(vx, vy)
        return norm > 0.0 and (ux * vx + uy * vy) / norm >= STRAIGHT_COS


class Spacing(Lanes):
    """The room every spaced vehicle holds on the network (see the module's docstring)."""

    def __init__(self, env, network, spec: dict, sizes: list[tuple[float, float]],
                 node_capacity: dict | None = None):
        super().__init__(network, spec, sizes)
        self.env = env
        self.node_capacity = dict(node_capacity or {})
        self._shapes = self._build_shapes()
        self.conflicts = self._build_conflicts()
        self._incident: dict = {}              # node -> {index of a segment ending there}
        for seg in network.segments:
            self._incident.setdefault(seg.a, set()).add(seg.index)
            self._incident.setdefault(seg.b, set()).add(seg.index)
        self.holders: dict = {}                # slot -> [mover]
        self.held: dict = {}                   # mover -> {slot}
        self.waiters: list = []                # [mover, [slot], prefix, event, since]
        self.waiting: dict = {}                # mover -> its entry in waiters
        self.starts: dict = {}                 # mover -> (segment, far node): placed on a lane
        self.fleet_of = None                   # mover -> its fleet, set by `build_fleets`
        self.waits = None                      # the run's `TrafficWaits`, set by `build_fleets`
        self._nudge_due = False

    # -- geometry ------------------------------------------------------------------------------
    def _build_shapes(self) -> dict:
        net, out = self.network, {}
        ends: dict = {}
        for seg in net.segments:
            ends.setdefault(seg.a, []).append(seg.b)
            ends.setdefault(seg.b, []).append(seg.a)
        for name, (x, y) in net.nodes.items():
            # A dead end (a bay, a spur's end) is entered and left along its one segment, so a
            # vehicle there stands along it: a rectangle, and bays side by side do not conflict.
            # Any other node may be left in several directions: a disc.
            near = set(ends.get(name, ()))
            if len(near) == 1:
                ox, oy = net.point(next(iter(near)))
                length = math.hypot(x - ox, y - oy) or 1.0
                out[("n", name)] = ("rect", (x * self.scale, y * self.scale),
                                    ((x - ox) / length, (y - oy) / length))
            else:
                out[("n", name)] = ("disc", (x * self.scale, y * self.scale), None)
        for seg in net.segments:
            (ax, ay), (bx, by) = net.point(seg.a), net.point(seg.b)
            ax, ay, bx, by = ax * self.scale, ay * self.scale, bx * self.scale, by * self.scale
            length = math.hypot(bx - ax, by - ay) or 1.0
            u = ((bx - ax) / length, (by - ay) / length)
            n = self.cuts[seg.index]
            side = self.lane_width.get(seg.index, self.width) / 2.0
            right = (u[1] * side, -u[0] * side)      # to the right of a -> b
            for k in range(1, n):
                f = k / n
                x, y = ax + (bx - ax) * f, ay + (by - ay) * f
                if self.two_lane(seg):
                    out[("s", seg.index, k, 1)] = ("rect", (x + right[0], y + right[1]), u)
                    out[("s", seg.index, k, -1)] = ("rect", (x - right[0], y - right[1]), u)
                else:
                    out[("s", seg.index, k)] = ("rect", (x, y), u)
        return out

    def _overlap(self, p, q) -> bool:
        (kp, cp, up), (kq, cq, uq) = p, q
        half = self.pitch / 2.0
        if kp == "disc" and kq == "disc":
            return math.dist(cp, cq) < self.pitch - _EPS
        if kp == "disc" or kq == "disc":
            (_k, centre, _u), (_r, middle, axis) = (p, q) if kp == "disc" else (q, p)
            dx, dy = centre[0] - middle[0], centre[1] - middle[1]
            along, across = dx * axis[0] + dy * axis[1], -dx * axis[1] + dy * axis[0]
            ox = max(abs(along) - half, 0.0)
            oy = max(abs(across) - self.width / 2.0, 0.0)
            return math.hypot(ox, oy) < half - _EPS
        return _rects_overlap(cp, up, cq, uq, half, self.width / 2.0)

    def _build_conflicts(self) -> dict:
        cell = self.pitch
        grid: dict = {}
        for slot, (_k, (x, y), _u) in self._shapes.items():
            grid.setdefault((math.floor(x / cell), math.floor(y / cell)), []).append(slot)
        # Two one-way segments joining the same nodes in opposite directions are the two lanes of
        # one road (D1734): their interior slots lie side by side, not on each other.
        by_ends = {(seg.a, seg.b): seg.index for seg in self.network.segments if not seg.two_way}
        lanes = {i: by_ends.get((b, a)) for (a, b), i in by_ends.items()}
        out: dict = {}
        for slot, shape in self._shapes.items():
            x, y = shape[1]
            gx, gy = math.floor(x / cell), math.floor(y / cell)
            near = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for other in grid.get((gx + dx, gy + dy), ()):
                        if (slot[0] == other[0] == "s" and other != slot
                                and lanes.get(slot[1]) == other[1]):
                            continue
                        if (len(slot) == len(other) == 4 and slot[1] == other[1]
                                and slot[3] != other[3]):
                            # The two lanes of one segment pass each other, set apart by its
                            # lane width (D1742); one narrower than the room is warned of (D1832).
                            continue
                        if other == slot or self._overlap(shape, self._shapes[other]):
                            near.append(other)
            out[slot] = tuple(near)
        return out

    def dead_end(self, node) -> bool:
        """Whether *node* is a dead end, entered and left along its one segment."""
        return self._shapes[("n", node)][0] == "rect"

    def bay_room(self, stops) -> int | None:
        """D1747: a drive into a dead end whose spur has no slot clear of both its ends takes the
        room of the junction in front of it with the spur and the bay, all or none. The index of
        the first stop of that room (the stops touching the junction that run up to it), or None
        when the rule does not apply."""
        if len(stops) <= 2 or not self.dead_end(stops[-1].node):
            return None
        jn = max(m for m in range(len(stops) - 1) if stops[m].node is not None)
        junction, bay = ("n", stops[jn].node), ("n", stops[-1].node)
        if any(junction not in self.conflicts[stops[m].slot] and bay not in self.conflicts[stops[m].slot]
               for m in range(jn + 1, len(stops) - 1)):      # a place to wait on the spur
            return None
        # Back from the junction, not on from the start: a drive that turns off the junction and
        # comes back (#2256) takes the room on its way back.
        m = jn
        while m > 0 and junction in self.conflicts[stops[m - 1].slot]:
            m -= 1
        return m

    def shuts_in(self, mover, stops) -> bool:
        """#2256: whether a drive into a dead end starts inside the room it must take with the
        spur and the bay (D1747) while another vehicle keeps the bay: that vehicle leaves only
        through the junction, so waiting there would lock the two for good."""
        return self.bay_room(stops) == 0 and bool(self.blockers(mover, [stops[-1].slot]))

    def free_for(self, mover, slot) -> bool:
        """Whether no other vehicle keeps *mover* off *slot*."""
        return self._free(mover, slot)

    def approaches(self, slot, node) -> bool:
        """Whether *slot* (inside a segment) is part of *node*'s approach: it overlaps the
        node, or a slot of another segment ending there. Lanes merging at a sharp angle touch
        well before the node, and a vehicle holding such a slot keeps the other lane's
        vehicle off the node it waits for (D1747)."""
        near = self.conflicts[slot]
        if ("n", node) in near:
            return True
        segs = self._incident.get(node, ())
        return any(o[0] == "s" and o[1] != slot[1] and o[1] in segs for o in near)

    # -- the route of a drive ------------------------------------------------------------------
    def route(self, path, segments) -> list[Stop]:
        """The stops of a drive along *path*: its first node, then each segment's interior slots
        and end node, by distance."""
        stops = [Stop(("n", path[0]), -1, 0.0, path[0])]
        done = 0.0
        for j, (a, b, seg) in enumerate(zip(path, path[1:], segments)):
            n = self.cuts[seg.index]
            forward = seg.a == a
            for k in range(1, n):
                kk = k if forward else n - k
                slot = (("s", seg.index, kk, 1 if forward else -1) if self.two_lane(seg)
                        else ("s", seg.index, kk))
                stops.append(Stop(slot, j, done + seg.length * k / n, None))
            done += seg.length
            stops.append(Stop(("n", b), j, done, b))
        return stops

    def run_from(self, stops: list[Stop], segments, k: int) -> list[int] | None:
        """The stop indices a vehicle about to move onto stop *k* must reserve at once: from *k*
        through the far node of the next one-lane run (consecutive `single_track` segments, up to
        where the drive turns back), when
        stop *k* lies on that run or on its approach where it would block the run's entry node;
        None otherwise."""
        start = None
        for i in range(k, len(stops)):
            stop = stops[i]
            if stop.node is None and segments[stop.j].single_track:
                start = i
                break
            if stop.node is not None and i + 1 < len(stops) and segments[stops[i + 1].j].single_track:
                start = i
                break
            if stop.d - stops[k].d > 2.0 * self.pitch:
                break
        if start is None:
            return None
        entry = stops[start].slot
        if start > k and not any(entry in self.conflicts[stops[i].slot] for i in range(k, start)):
            return None
        end = start
        while end + 1 < len(stops) and segments[stops[end + 1].j].single_track:
            if stops[end].node is not None and segments[stops[end + 1].j] is segments[stops[end].j]:
                # The drive turns back here (out and back off a junction, #2256): the way back is
                # a run of its own, or the vehicle would hold its way back, and so the junction
                # it left, before it set off.
                break
            end += 1
        return list(range(k, end + 1))

    # -- holds -----------------------------------------------------------------------------------
    def _free(self, mover, slot) -> bool:
        return next(self._keeping(mover, slot), None) is None

    def _keeping(self, mover, slot):
        """The vehicles that keep *mover* off *slot*, one list per conflicting slot they hold.
        `blockers` asks this too, so a vehicle that does not keep the room (on a node shared by
        capacity, D1748) is never sent aside for it (#2144)."""
        cap = self.node_capacity.get(slot[1], 1) if slot[0] == "n" else 1
        mine = self.held.get(mover, ())
        for other in self.conflicts[slot]:
            others = [h for h in self.holders.get(other, ()) if h is not mover]
            if not others or (other == slot and len(others) < cap):
                continue
            if other[0] == "n" and len(others) < self.node_capacity.get(other[1], 1):
                # A node shared by capacity stands for an area (an apron, a bank of charge
                # points): while it has room, those on it keep its approach free (D1748).
                continue
            if other in mine:
                # A node shared by capacity: its other occupants stand there with this one by
                # design, so they keep it from no slot, or none of them could ever leave.
                continue
            yield others

    def grant(self, mover, slots: list, prefix: bool) -> int:
        """The policy: how many of *slots* (in order) *mover* takes now. All or none, or with
        *prefix* the longest free run from the first. The slots granted are held."""
        mine = self.held.setdefault(mover, set())
        count = 0
        for slot in slots:
            if slot in mine or self._free(mover, slot):
                count += 1
                if not prefix:
                    continue
                self._take(mover, slot)
            else:
                break
        if not prefix:
            if count < len(slots):
                return 0
            for slot in slots:
                self._take(mover, slot)
        return count

    def _take(self, mover, slot) -> None:
        mine = self.held.setdefault(mover, set())
        if slot not in mine:
            mine.add(slot)
            self.holders.setdefault(slot, []).append(mover)

    def holds(self, mover, slot) -> bool:
        return slot in self.held.get(mover, ())

    def release(self, mover, slot) -> None:
        mine = self.held.get(mover)
        if mine and slot in mine:
            mine.discard(slot)
            self.holders[slot].remove(mover)
            self._retry()

    def keep_only(self, mover, slot) -> None:
        """Release every slot *mover* holds but *slot*."""
        for other in list(self.held.get(mover, ())):
            if other != slot:
                self.release(mover, other)

    def place(self, movers) -> list:
        """At time 0: each vehicle on its start node, in order; one whose node is taken stands
        on the nearest free node instead (by network distance, then name), and when every node
        is taken on the nearest free slot of a lane (by the distance left along it to its far
        node and on to the start node): `starts` keeps its segment, and its first drive leaves
        from there (D1746). Returns the moved."""
        moved = []
        for mover in movers:
            slot = ("n", mover.node)
            if not self._free(mover, slot):
                found = self._nearest_free(mover, mover.node)
                if found is not None:
                    mover.node = found
                else:
                    slot = self._nearest_free_slot(mover, mover.node)
                    if slot is None:
                        raise RuntimeError(
                            f"vehicle spacing: no free room for {mover.name} at the start; the "
                            f"network has more vehicles than room (D1731).")
                moved.append(mover)
            self._take(mover, slot if slot[0] == "s" else ("n", mover.node))
        return moved

    def _nearest_free(self, mover, origin: str) -> str | None:
        net = self.network
        order = sorted(net.nodes, key=lambda n: (net.distance(origin, n), n))
        return next((n for n in order if math.isfinite(net.distance(origin, n))
                     and self._free(mover, ("n", n))), None)

    def _nearest_free_slot(self, mover, origin: str):
        net, found = self.network, []
        for seg in net.segments:
            if seg.single_track:
                continue                            # it would close the track
            n = self.cuts[seg.index]
            ways = [(seg.a, seg.b, 1)] + ([(seg.b, seg.a, -1)] if seg.two_way else [])
            for start, end, sign in ways:
                onward = net.distance(end, origin)
                if not math.isfinite(onward):
                    continue
                for k in range(1, n):
                    kk = k if sign == 1 else n - k
                    slot = (("s", seg.index, kk, sign) if self.two_lane(seg)
                            else ("s", seg.index, kk))
                    found.append((seg.length * (n - k) / n + onward, str(slot), slot, seg,
                                  start, end))
        for _d, _name, slot, seg, start, end in sorted(found, key=lambda f: f[:2]):
            if self._free(mover, slot):
                mover.node = start
                self.starts[mover] = (seg, end)
                return slot
        return None

    # -- waiting ---------------------------------------------------------------------------------
    def wait(self, mover, slots: list, prefix: bool, segment=None):
        """Generator: wait until *mover* may take *slots* (see `grant`); returns how many. The
        wait is counted against *segment*, the one the vehicle waits to drive along (D2110)."""
        event = self.env.event()
        entry = [mover, list(slots), prefix, event, self.env.now]
        if self.waits is not None and segment is not None:
            self.waits.begin(mover, segment, self.env.now, self.passing(mover, slots))
        self.waiters.append(entry)
        self.waiting[mover] = entry
        self._blocked(mover, slots)
        try:
            count = yield event
        finally:
            if self.waits is not None:
                self.waits.end(mover, self.env.now)
        return count

    def passing(self, mover, slots) -> bool:
        """D2110: whether *mover*, about to wait for *slots*, waits for vehicles that are moving.
        A vehicle keeping the room that is itself waiting is followed to what it waits for; the
        wait is for passing traffic when every vehicle reached so is driving, and a queue behind
        a stopped one when any stands still (working, held, idle, or a cycle of waits)."""
        seen, todo, moving = {mover}, list(self.blockers(mover, slots)), False
        while todo:
            other = todo.pop()
            if other in seen:
                continue
            seen.add(other)
            entry = self.waiting.get(other)
            if entry is not None and not entry[3].triggered:
                todo.extend(self.blockers(other, entry[1]))
                continue
            if not other.driving:
                return False
            moving = True
        return moving

    def _retry(self) -> None:
        for entry in list(self.waiters):
            mover, slots, prefix, event, _since = entry
            if event.triggered:
                continue
            count = self.grant(mover, slots, prefix)
            if count:
                self.waiters.remove(entry)
                self.waiting.pop(mover, None)
                event.succeed(count)

    def blockers(self, mover, slots) -> list:
        """The vehicles holding room that keeps *mover* off any of *slots*."""
        out = []
        for slot in slots:
            if slot in self.held.get(mover, ()):
                continue
            for others in self._keeping(mover, slot):
                for holder in others:
                    if holder not in out:
                        out.append(holder)
        return out

    def went_idle(self) -> None:
        """A vehicle went idle: once this instant is done (it is free by then), any idle
        vehicle in the way of a waiting request steps aside, as at the start of a wait."""
        if self._nudge_due or not self.waiters:
            return
        self._nudge_due = True
        self.env.timeout(0).callbacks.append(self._nudge)

    def _nudge(self, _event) -> None:
        self._nudge_due = False
        for mover, slots, _prefix, event, _since in list(self.waiters):
            if event.triggered:
                continue
            for holder in self.blockers(mover, slots):
                fleet = self.fleet_of(holder) if self.fleet_of else None
                if fleet is not None:
                    fleet.step_aside(holder, mover)
        for mover, _slots, _prefix, event, _since in list(self.waiters):
            if not event.triggered:
                self._check_deadlock(mover)

    def _blocked(self, root, slots) -> None:
        for holder in self.blockers(root, slots):
            fleet = self.fleet_of(holder) if self.fleet_of else None
            if fleet is not None:
                fleet.step_aside(holder, root)
        self._check_deadlock(root)

    def _check_deadlock(self, root) -> None:
        # Greatest fixed point, as D117's: a waiting vehicle is stuck when every vehicle holding
        # room it waits for is stuck too. One driving, handling, charging or yielding moves on;
        # an idle one in the way is stuck when every way out of it is kept by stuck vehicles
        # (D1744: it cannot step aside, and a job would not get it out either).
        def ahead(m):
            entry = self.waiting.get(m)
            if entry is not None:
                return self.blockers(m, entry[1][:1] if entry[2] else entry[1])
            return [h for n in self._ways(m) for h in self.blockers(m, [("n", n)])]

        for waiter, entry in list(self.waiting.items()):     # whoever can step aside does
            if not entry[3].triggered:
                for holder in self.blockers(waiter, entry[1]):
                    if self._parked(holder):
                        self.fleet_of(holder).step_aside(holder, waiter)
        stuck = {m for m, entry in self.waiting.items() if not entry[3].triggered}
        stuck |= {m for m in self.held if m not in self.waiting and self._parked(m)}
        changed = True
        while changed and root in stuck:
            changed = False
            for m in list(stuck):
                if m in self.waiting:
                    found = ahead(m)
                    free = not found or any(h not in stuck for h in found)
                else:
                    # It could not step aside: only a vehicle moving off its way out helps it.
                    free = any(h not in stuck for n in self._ways(m)
                               for h in self.blockers(m, [("n", n)]))
                if free:
                    stuck.discard(m)
                    changed = True
        if root not in stuck:
            return
        links, m, seen = [], root, set()
        while m not in seen:
            seen.add(m)
            holder = next((h for h in ahead(m) if h in stuck), None)
            if holder is None:
                links.append(f"{m.name} stands idle at {self.where(self.held_at(m))} with no way "
                             f"out")
                break
            if m in self.waiting:
                links.append(f"{m.name} at {self.where(self.held_at(m))} waits for room "
                             f"{holder.name} holds at {self.where(self.held_at(holder))}")
            else:
                links.append(f"{m.name} stands idle at {self.where(self.held_at(m))}, its way "
                             f"out kept by {holder.name} at {self.where(self.held_at(holder))}")
            m = holder
        raise RuntimeError(
            f"deadlock at t={self.env.now:g}: vehicle spacing is locked -- {'; '.join(links)}. "
            f"Mark a single-track segment two-way, add a passing node or a parking place, or "
            f"give the vehicles more room (D1733).")

    def _parked(self, mover) -> bool:
        fleet = self.fleet_of(mover) if self.fleet_of else None
        return fleet is not None and fleet.parked(mover)

    def _ways(self, mover) -> list:
        """The nodes *mover* could leave its place for: the far end of the lane it started on,
        else its node's neighbours."""
        if mover in self.starts:
            return [self.starts[mover][1]]
        return [nxt for nxt, _length, _seg in self.network.adjacency.get(mover.node, ())]

    def held_at(self, mover):
        """One slot *mover* holds (where it stands, when it holds one), for a message."""
        mine = sorted(self.held.get(mover, ()), key=str)
        return next((slot for slot in mine if slot[0] == "n"), mine[0] if mine else None)

    def where(self, slot) -> str:
        """A slot in words: its node, or the segment it lies on."""
        if slot is None:
            return "nowhere"
        if slot[0] == "n":
            return f"node '{slot[1]}'"
        seg = next((s for s in self.network.segments if s.index == slot[1]), None)
        return f"segment {seg.name}" if seg is not None else f"segment {slot[1]}"

    def yield_target(self, mover, making_room_for=None) -> str | None:
        """Where an idle vehicle in the way (of *making_room_for*) moves on to (D1732, D1831):
        the first node clear of the room asked for on the way to the nearest node it could stand
        on that clears it, by a route that does not cross the asker; else the first neighbouring node only idle vehicles keep it off (its drive
        waits there and they step aside in turn); None when there is neither."""
        entry = self.waiting.get(making_room_for)
        needed = set(entry[1]) if entry is not None else set()

        held = set(self.held.get(making_room_for, ()))

        def clear(n) -> bool:
            return not needed.intersection(self.conflicts[("n", n)])

        def passable(n) -> bool:            # it may drive through room only asked for, ahead
            return not held.intersection(self.conflicts[("n", n)])  # of the asker on a one-way run

        net, here = self.network, mover.node
        if mover in self.starts:                    # part-way along a lane: on to its end first
            end = self.starts[mover][1]
            return end if self._free(mover, ("n", end)) else None
        near = sorted((d, n) for n in net.nodes
                      if n != here and math.isfinite(d := net.distance(here, n)))
        for _d, n in near:
            route = net.path(here, n)
            if clear(n) and self._free(mover, ("n", n)) and all(passable(k) for k in route[1:-1]):
                # #2144: only as far as the asker needs. The drive passes every node on the
                # way and waits for each one as it would to stand there, so it stops at the
                # first one clear of the room asked for: a node merely taken now (a vehicle
                # driving through or waiting on it) sent it on to the next block and back.
                return next(k for k in route[1:] if clear(k))
        for n in self._ways(mover):
            holders = self.blockers(mover, [("n", n)])
            if holders and clear(n) and all(h is not making_room_for and h.state == "idle"
                                            and not h.driving for h in holders):
                return n
        return None


def _positive(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def spaced_sizes(layout: dict) -> list[tuple[str, float, float]]:
    """`(fleet, length, width)` in metres of every fleet record spacing gives room to: a vehicle
    fleet on the network (not a gantry, not a worker fleet)."""
    out = []
    for record in layout.get("fleets", []) or []:
        if not isinstance(record, dict) or record.get("kind", "vehicle") not in (None, "", "vehicle"):
            continue
        if record.get("motion", "network") not in (None, "", "network"):
            continue
        length = float(record["length_m"]) if _positive(record.get("length_m")) else DEFAULT_LENGTH_M
        width = float(record["width_m"]) if _positive(record.get("width_m")) else length * WIDTH_SHARE
        out.append((str(record.get("name", "")), length, width))
    return out


def lane_problems(layout: dict) -> list:
    """W_NETWORK_LANE_NARROW (D1832): under vehicle spacing, a two-lane segment whose lanes are
    narrower than the widest vehicle plus the gap. Vehicles still pass on it, and are drawn
    overlapping: the modeller is told the lane size it needs."""
    from nagasim.core.problems import problem

    section = layout.get("network") if isinstance(layout, dict) else None
    spec = spacing_spec(section)
    sizes = spaced_sizes(layout) if spec is not None else []
    if not sizes:
        return []
    gap = spec.get("gap_m", 1.0)                    # as `Lanes` reads it
    gap = max(float(gap or 0.0), 0.0) if isinstance(gap, (int, float)) else 1.0
    fleet, _length, widest = max(sizes, key=lambda s: s[2])
    need = round(widest + gap, 3)
    default = float(spec["lane_width_m"]) if _positive(spec.get("lane_width_m")) else None

    out, inherit = [], []
    for index, entry in enumerate(section.get("segments") or []):
        if (not isinstance(entry, dict) or entry.get("two_way", True) is False
                or entry.get("single_track") is True):
            continue
        label = f"{entry.get('from')}<->{entry.get('to')}"
        own = entry.get("lane_width_m")
        if _positive(own):
            if own < need - _EPS:
                out.append(problem(
                    "W_NETWORK_LANE_NARROW",
                    f"network segment {label}: its two lanes are {own:g} m wide, narrower than "
                    f"fleet '{fleet}' needs ({widest:g} m wide plus the {gap:g} m gap): vehicles "
                    f"passing there are drawn overlapping",
                    f"/network/segments/{index}/lane_width_m",
                    hint=f"increase the lane size: lane_width_m at least {need:g} m, or mark the "
                         f"segment single_track",
                    fields={"case": "segment", "segment": label, "fleet": fleet, "need": f"{need:g}"}))
        elif default is not None and default < need - _EPS:
            inherit.append(label)
    if inherit:
        count = len(inherit)
        named = ", ".join(inherit[:3]) + (f" and {count - 3} more" if count > 3 else "")
        out.insert(0, problem(
            "W_NETWORK_LANE_NARROW",
            f"network traffic: lanes of {default:g} m on {count} two-lane segment"
            f"{'s' if count > 1 else ''} ({named}), narrower than fleet '{fleet}' needs "
            f"({widest:g} m wide plus the {gap:g} m gap): vehicles passing there are drawn "
            f"overlapping",
            "/network/traffic/lane_width_m",
            hint=f"increase the lane size: lane_width_m at least {need:g} m, or mark the "
                 f"segments single_track",
            fields={"case": "network", "count": count, "fleet": fleet, "need": f"{need:g}"}))
    return out


def lane_shift(network, path, progress: float, lane: tuple) -> tuple[float, float]:
    """Where a vehicle on a two-lane segment is drawn, as a shift from the segment's centre line
    (plan units): *lane* `(offset, taper)` from its leg (`y0`, `y1`) to the right of *path*'s
    direction, eased in from 0 over the taper's share of the segment at each end, so a vehicle
    on a node stands on it (D1742), but at an end the taper marks `KEEP_IN` or `KEEP_OUT`
    (`Lanes.lane_on`), where it drives straight on in its lane (#2306)."""
    offset, taper = lane
    if not offset or len(path) < 2:
        return 0.0, 0.0
    (ax, ay), (bx, by) = network.point(path[0]), network.point(path[-1])
    length = math.hypot(bx - ax, by - ay)
    if length <= 0.0:
        return 0.0, 0.0
    keep = int(taper // KEEP_IN) if taper > 1.0 else 0      # the taper itself is at most 1
    taper -= KEEP_IN * keep
    ease = 1.0
    if taper > 0:
        if not keep & 1:
            ease = min(ease, progress / taper)
        if not keep & 2:
            ease = min(ease, (1.0 - progress) / taper)
    ease = max(ease, 0.0) * offset / length
    return (by - ay) * ease, -(bx - ax) * ease


def _rects_overlap(c1, u1, c2, u2, half_length, half_width) -> bool:
    def corners(c, u):
        vx, vy = -u[1], u[0]
        return [(c[0] + sx * half_length * u[0] + sy * half_width * vx,
                 c[1] + sx * half_length * u[1] + sy * half_width * vy)
                for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]

    p, q = corners(c1, u1), corners(c2, u2)
    for axis in (u1, (-u1[1], u1[0]), u2, (-u2[1], u2[0])):
        a = [axis[0] * x + axis[1] * y for x, y in p]
        b = [axis[0] * x + axis[1] * y for x, y in q]
        if max(a) <= min(b) + _EPS or max(b) <= min(a) + _EPS:
            return False
    return True

