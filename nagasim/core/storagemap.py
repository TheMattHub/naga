"""The storage map: where slot n of an aisle is, and which slot comes next (D2116).

An aisle is one flat `storage` row: `bays` x `slots_per_bay` slots along the rack on each of
`levels` levels, every slot `slot_length_m` long and `slot_height_m` high. Slots are numbered
level by level from the bottom, then along the rack -- the order the drawn rack fill uses
(`nagasim.scene.rackfill.rack_slots`), which its tests depend on. A slot's place is its centre in
the aisle's own frame: x along the aisle from the input/output point, z up from the bottom of the
bottom level; the input/output point is (0, 0), the aisle's end on the bottom level.

The storage rule picks the slot a store goes to:

* `random`: a free slot, uniformly, from the aisle's own stream;
* `class`: the entity's class (0, 1, ...) picks a band of the slots ordered by one-way travel time
  from the input/output point, the bands following the `classes` shares, fastest band first; a
  free slot within the band, uniformly;
* `turnover`: the entity's rank in [0, 1] picks the free slot nearest that quantile of the same
  order (0 = nearest the input/output point).

Retrieval: `random` takes a full slot uniformly; `class` and `turnover` take the full slot nearest
the input/output point, since the stock level counts units, not items.

In deterministic mode (`simulation.deterministic`) the rules draw nothing: `MEDIAN` stands in for
the stream and picks what a uniform of 0.5 would, so a state needs no stream (D233 stays whole).

Pure: no simulation, no I/O. Travel time is the caller's (`time(p, q)`), so the crane's motion
stays in `core/movers.py`.
"""
from __future__ import annotations

import math

from nagasim.core.numbers import is_finite_number
from nagasim.core.problems import problem

__all__ = ["STORAGE_RULES", "SLOT_STATES", "slot_count", "slots", "point", "io_point",
           "travel_order", "class_bands", "MEDIAN", "StorageState", "validate_storage"]

STORAGE_RULES = ("random", "class", "turnover")
SLOT_STATES = ("free", "incoming", "full", "outgoing")


def _per_level(aisle: dict) -> int:
    return int(aisle["bays"]) * int(aisle["slots_per_bay"])


def slot_count(aisle: dict) -> int:
    return _per_level(aisle) * int(aisle["levels"])


def point(aisle: dict, n: int) -> tuple[float, float]:
    """(x along the aisle, z up) of slot *n*'s centre."""
    per_level = _per_level(aisle)
    if not 0 <= n < per_level * int(aisle["levels"]):
        raise IndexError(f"aisle '{aisle.get('name', '')}' has no slot {n}")
    level, i = divmod(n, per_level)
    return ((i + 0.5) * float(aisle["slot_length_m"]), (level + 0.5) * float(aisle["slot_height_m"]))


def io_point(_aisle: dict) -> tuple[float, float]:
    return (0.0, 0.0)


def slots(aisle: dict) -> list[tuple[float, float, int]]:
    """(x, z, level) of every slot, in slot order."""
    per_level = _per_level(aisle)
    return [(*point(aisle, n), n // per_level) for n in range(slot_count(aisle))]


def travel_order(aisle: dict, time) -> list[int]:
    """Slot indices by one-way travel time from the input/output point, ties by index."""
    io = io_point(aisle)
    return sorted(range(slot_count(aisle)), key=lambda n: (time(io, point(aisle, n)), n))


def _shares(classes) -> list[float]:
    if isinstance(classes, str):
        parts = [p for p in classes.replace(";", ",").split(",") if p.strip()]
        values = [float(p) for p in parts]
    else:
        values = [float(v) for v in classes or ()]
    if not values or any(v <= 0 for v in values):
        raise ValueError(f"classes must be positive shares, e.g. \"0.2,0.3,0.5\"; got {classes!r}")
    return values


def class_bands(aisle: dict, order: list[int]) -> list[list[int]]:
    """The travel order cut into the `classes` shares, fastest band first. Cuts round half up
    on the running share, so the bands always cover every slot exactly once."""
    shares = _shares(aisle.get("classes"))
    total, n = sum(shares), len(order)
    cuts, running = [0], 0.0
    for share in shares:
        running += share
        cuts.append(min(n, math.floor(running / total * n + 0.5)))
    cuts[-1] = n
    return [order[a:b] for a, b in zip(cuts, cuts[1:])]


class _Median:
    """The stream's stand-in in deterministic mode: each draw is what numpy would return for a
    uniform of 0.5, as UNIF gives its mean there. Stateless on purpose, so a state carries no
    position for it and a resumed run picks the slots the uninterrupted one does."""

    @staticmethod
    def integers(n: int) -> int:
        return n // 2

    @staticmethod
    def random() -> float:
        return 0.5

    @staticmethod
    def choice(n: int, p) -> int:
        # The class the cumulative share 0.5 falls in: the first whose running share exceeds it
        # (numpy's choice searches its cdf from the right).
        running = 0.0
        for k, share in enumerate(p):
            running += share
            if running > 0.5:
                return k
        return n - 1


MEDIAN = _Median()


class StorageState:
    """Where the pallets of one aisle are: each slot free, incoming, full or outgoing.

    A store reserves a free slot (incoming) and commits it full; a retrieval reserves a full slot
    (outgoing) and commits it free. A slot reserved for a store is offered to no retrieval until
    it commits. *rng* is the aisle's own stream (numpy Generator), so no other draw moves, or
    `MEDIAN` in deterministic mode; *time* is the one-way travel time between two points, which orders the slots.
    """

    def __init__(self, aisle: dict, rng, time):
        self.aisle = aisle
        self.name = str(aisle.get("name", ""))
        self.rule = str(aisle.get("rule") or "random")
        if self.rule not in STORAGE_RULES:
            raise ValueError(f"aisle '{self.name}': unknown rule '{self.rule}'")
        self.class_attr = str(aisle.get("class_attr") or "")
        self.rng = rng
        self.state = ["free"] * slot_count(aisle)
        self.order = travel_order(aisle, time)
        self.rank = {n: k for k, n in enumerate(self.order)}       # position in travel order
        self.bands = class_bands(aisle, self.order) if self.rule == "class" else []

    # -- counts --------------------------------------------------------------
    def count(self, state: str) -> int:
        return self.state.count(state)

    def _of(self, state: str) -> list[int]:
        return [n for n, s in enumerate(self.state) if s == state]

    # -- the rule ------------------------------------------------------------
    def _key(self, value) -> float:
        if value is None:
            raise ValueError(f"aisle '{self.name}': rule '{self.rule}' needs the entity's "
                             f"'{self.class_attr}' attribute")
        return float(value)

    def _pick_store(self, free: list[int], value) -> int:
        if self.rule == "random":
            return free[int(self.rng.integers(len(free)))]
        if self.rule == "class":
            k = int(self._key(value))
            if not 0 <= k < len(self.bands):
                raise ValueError(f"aisle '{self.name}': class {k} is not one of 0..{len(self.bands) - 1}")
            band = [n for n in self.bands[k] if self.state[n] == "free"]
            if band:
                return band[int(self.rng.integers(len(band)))]
            # A full band: the nearest free slot outside it, slower bands first, then faster ones.
            lo = sum(len(b) for b in self.bands[:k])
            hi = lo + len(self.bands[k])
            slower = [n for n in self.order[hi:] if self.state[n] == "free"]
            if slower:
                return slower[0]
            return [n for n in self.order[:lo] if self.state[n] == "free"][-1]
        r = self._key(value)
        if not 0.0 <= r <= 1.0:
            raise ValueError(f"aisle '{self.name}': a turnover rank must be in [0, 1]; got {r:g}")
        target = r * (len(self.order) - 1)
        return min(free, key=lambda n: (abs(self.rank[n] - target), self.rank[n]))

    def reserve_store(self, value=None) -> int:
        """A free slot for a store, now incoming. *value*: the entity's `class_attr`."""
        free = self._of("free")
        if not free:
            raise RuntimeError(f"aisle '{self.name}': no free slot for a store. Claim a position "
                               "before the crane is asked, so a store waits while the rack is full.")
        n = self._pick_store(free, value)
        self.state[n] = "incoming"
        return n

    def reserve_retrieve(self) -> int:
        """A full slot for a retrieval, now outgoing."""
        full = self._of("full")
        if not full:
            raise RuntimeError(f"aisle '{self.name}': no full slot to retrieve. Take a unit of "
                               "the rack's stock first, so a retrieval waits while the rack is empty.")
        if self.rule == "random":
            n = full[int(self.rng.integers(len(full)))]
        else:
            n = min(full, key=lambda m: self.rank[m])
        self.state[n] = "outgoing"
        return n

    def commit(self, n: int) -> None:
        """The crane finished at slot *n*: a store is full, a retrieval free."""
        s = self.state[n]
        if s == "incoming":
            self.state[n] = "full"
        elif s == "outgoing":
            self.state[n] = "free"
        else:
            raise RuntimeError(f"aisle '{self.name}': slot {n} is {s}, not reserved")

    def fill(self, count: int, classes=None) -> None:
        """The opening stock: *count* pallets placed by the rule from the aisle's stream. A
        class or turnover rule has no entity to read here, so each opening pallet draws its class
        by the shares, or its rank uniformly."""
        if abs(count - round(count)) > 1e-9 or not 0 <= round(count) <= len(self.state):
            # #2346: never clamp, or the level and the rack disagree from the start.
            raise ValueError(f"Storage aisle '{self.aisle.get('name', '')}': an opening stock of "
                             f"{count} is not a whole number of pallets from 0 to the "
                             f"{len(self.state)} slots.")
        count = round(count)
        for _ in range(count):
            value = None
            if self.rule == "class":
                shares = _shares(self.aisle.get("classes"))
                value = int(self.rng.choice(len(shares), p=[s / sum(shares) for s in shares]))
            elif self.rule == "turnover":
                value = float(self.rng.random())
            self.commit(self.reserve_store(value))


_INTS = ("bays", "levels", "slots_per_bay")
_SIZES = ("slot_length_m", "slot_height_m")


def validate_storage(layout: dict, problems: list) -> None:
    """The `storage` section's hook (core/sections.py): each aisle's geometry and rule, a crane
    fleet named by exactly one aisle whose home is the aisle's input/output node, and the two
    nodes and the stock level it names."""
    network = layout.get("network") if isinstance(layout.get("network"), dict) else {}
    nodes = {str(n.get("name", "")).strip() for n in network.get("nodes") or []
             if isinstance(n, dict)}
    fleets = {str(f.get("name", "")).strip(): f for f in layout.get("fleets") or []
              if isinstance(f, dict)}
    levels = {str(v.get("name", "")).strip(): v for v in layout.get("levels") or []
              if isinstance(v, dict)}
    names, served, stocked = set(), {}, {}
    for index, row in enumerate(layout.get("storage") or []):
        at = f"/storage/{index}"
        name = str(row.get("name", "")).strip() if isinstance(row, dict) else ""
        if not name or name in names:
            problems.append(problem("E_STORAGE", f"aisle {index}: empty or duplicate name "
                                    f"'{name}'", f"{at}/name", hint="give every aisle its own name",
                                    fields={"case": "name", "index": index, "name": name}))
            continue
        names.add(name)

        def bad(field, text, hint, name=name, at=at):
            problems.append(problem("E_STORAGE", f"aisle '{name}': {text}", f"{at}/{field}",
                                    hint=hint, fields={"case": "said"}))

        for field in _INTS:
            value = row.get(field)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                bad(field, f"{field} must be an integer >= 1", "a count of slots or levels")
        for field in _SIZES:
            value = row.get(field)
            if not is_finite_number(value) or value <= 0:
                bad(field, f"{field} must be a number > 0", "metres")
        rule = row.get("rule", "random")
        if rule not in STORAGE_RULES:
            bad("rule", f"unknown rule '{rule}'", f"one of: {', '.join(STORAGE_RULES)}")
        if rule == "class":
            try:
                _shares(row.get("classes"))
            except (TypeError, ValueError):
                bad("classes", "classes must be positive shares", "e.g. \"0.2,0.3,0.5\"")
        if rule in ("class", "turnover") and not str(row.get("class_attr") or "").strip():
            bad("class_attr", f"rule '{rule}' needs class_attr", "the entity attribute it reads")
        io, rack = str(row.get("io_node", "")).strip(), str(row.get("node", "")).strip()
        for field, node in (("io_node", io), ("node", rack)):
            if node not in nodes:
                bad(field, f"unknown node '{node}'",
                    f"name a declared network node: {', '.join(sorted(nodes)) or '(none)'}")
        if io and io == rack:
            bad("node", "the rack node and the input/output node are the same",
                "two nodes: where pallets come and go, and the rack")
        level = str(row.get("stock_level") or "").strip()
        if level and level not in levels:
            bad("stock_level", f"unknown level '{level}'", "name a declared level, or leave it empty")
        elif level in stocked:
            # #2346: each aisle fills from its level, so a shared level would stock both racks.
            bad("stock_level", f"level '{level}' is already aisle '{stocked[level]}' stock",
                "give every aisle its own stock level")
        elif level:
            stocked[level] = name
            start = levels[level].get("initial", 0)
            slots = [row.get(f) for f in _INTS]
            if is_finite_number(start) and all(is_finite_number(s) and s == int(s) and s >= 1
                                               for s in slots):
                count = int(slots[0]) * int(slots[1]) * int(slots[2])
                if start != int(start) or not 0 <= start <= count:
                    bad("stock_level", f"level '{level}' starts at {start}, not a whole number "
                        f"of pallets from 0 to the {count} slots", "start the level within the rack")
        fleet_name = str(row.get("fleet", "")).strip()
        fleet = fleets.get(fleet_name)
        if fleet is None or fleet.get("motion") != "crane":
            bad("fleet", f"'{fleet_name}' is not a fleet with motion \"crane\"",
                "name the aisle's crane fleet")
            continue
        if fleet_name in served:
            bad("fleet", f"crane '{fleet_name}' already serves aisle '{served[fleet_name]}'",
                "one crane fleet per aisle")
        served[fleet_name] = name
        if fleet.get("speed_y") is None and row.get("levels") != 1:
            bad("levels", f"crane '{fleet_name}' has no speed_y, so it serves one level",
                "give the aisle levels 1, or the crane a speed_y")
        if str(fleet.get("home") or "").strip() != io:
            bad("fleet", f"crane '{fleet_name}' must have its home at '{io}'",
                "a crane parks at its aisle's input/output node")
    _check_crane_trips(layout, problems, served)
    for fleet_name, fleet in fleets.items():
        if fleet.get("motion") == "crane" and fleet_name not in served:
            problems.append(problem("E_STORAGE", f"crane fleet '{fleet_name}' serves no aisle",
                                    "/storage", hint="add a storage aisle naming it",
                                    fields={"case": "said"}))


def _check_crane_trips(layout: dict, problems: list, served: dict) -> None:
    """A TRANSPORT on a crane fleet carries to one of its aisle's two nodes (D2117): a literal
    destination station at any other node would stop the run halfway."""
    rows = {str(r.get("name", "")).strip(): r for r in layout.get("storage") or []
            if isinstance(r, dict)}
    blocks = [b for b in layout.get("blocks") or [] if isinstance(b, dict)]
    nodes = {}
    for b in blocks:
        if str(b.get("type", "")).upper() == "STATION":
            params = b.get("params") or {}
            for key in (b.get("name"), params.get("station")):
                if key:
                    nodes[str(key)] = str(params.get("node") or "")
    for b in blocks:
        params = b.get("params") or {}
        if str(b.get("type", "")).upper() != "TRANSPORT":
            continue
        row = rows.get(served.get(str(params.get("fleet") or "").strip(), ""))
        destination = str(params.get("destination") or "").strip()
        if row is None or not destination or destination not in nodes:
            continue
        if nodes[destination] not in (row.get("io_node"), row.get("node")):
            problems.append(problem(
                "E_STORAGE", f"TRANSPORT '{b.get('name')}': crane '{params.get('fleet')}' cannot "
                f"carry to '{destination}' at node '{nodes[destination]}'",
                f"/blocks/{blocks.index(b)}/params/destination",
                hint=f"a crane goes only to '{row.get('io_node')}' and '{row.get('node')}'",
                fields={"case": "said"}))
