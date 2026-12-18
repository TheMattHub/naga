"""Cranes and stock piles in the 3D view and on the hosted 3D page (D2073-D2076).

The `cranes` and `stockpiles` sections (D1110-D1112, D1146; layout only) drawn in 3D by the 2D
player's own rules, read once per run from the trace:

- a crane's hook is `cranes.hook_at` over `cranes.lifts`, with `home_of` and `park_options`
  (D1112's parking), its pick and drop the tape's points (`tape.TapeWriter._point`): an entity's
  pile centre in a pile block, else the block's 3D place. The bridge stands over the hook along
  the crane's `axis`, the trolley over the hook across it, a rope drops to the hook block, and
  the load hangs under the hook from the grab to the landing (`cranes.GRAB`, `LAND`);
- a pile shows one slab per entity on it up to `max_layers`, counted from `stockpiles.stays`
  (the HTML player's `pileCounts`), so a load leaves its pile at the grab and lands at the end of
  "set". A pile block's own tokens, rows and pads are not drawn (the 2D rule, D1111), and a
  lifted load is held at its source until the grab and put in its target row from the landing
  (`cranes2d.CraneLayer.adjust`, `tape.TapeWriter._lifted`). Held, it stands where the hook
  picks it (its slab on a pile; else a token at the pick point, since a DECIDE or an empty
  block draws no row the hook could come to in 3D).

Every part is a `scene3d.BoxRow` in the frame's load boxes, so the view's stack pools and the
page's run file draw it with no row kind of their own. Ids count down from YARD_ID_BASE, under
`flow3d.TOOL_ID_BASE`'s range: crane parts and pile footprints in FIXTURE_IDS (fixed things, out
of the page's item counts), slabs below them. Pure: no Qt, so the page builder uses it too.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass

from nagasim.core import cranes as cr
from nagasim.core import stockpiles as sp
from nagasim.scene.itemforms import item_forms
from nagasim.scene.scene3d import DISC_Y_M, BoxRow, TokenRow

__all__ = ["Yard", "YARD_ID_BASE", "FIXTURE_IDS", "SLAB_M", "rail_height", "is_fixture"]

YARD_ID_BASE = (1 << 30) - (1 << 20)
FIXTURE_IDS = 1 << 19           # crane parts and pile footprints: YARD_ID_BASE down this many
CRANE_COLOUR = "#F2C14E"        # cranes2d.CRANE_COLOUR, tape.CRANE_COLOUR
PILE_COLOUR = "#8A939E"         # tape.PILE_COLOUR
STEEL = "#6E7681"               # runway columns and girders
TROLLEY = "#4A4F60"             # cranes2d's trolley
INK = "#25283D"                 # rope and hook block, cranes2d.INK
CUBE, ROPE = "solid:cube", "solid:cylinder"
# Sizes after the plugin's Blender yard (its crane runway and moving parts):
# a 10 m rail on a 24 m span there, lower on a short bridge here.
RAIL_M, RAIL_MIN_M, RAIL_SHARE = 10.0, 4.0, 0.4
COLUMN_M, COLUMN_STEP_M = 0.5, 10.0
RUNWAY_W_M, RUNWAY_H_M = 0.6, 0.8
TRUCK_M = (5.2, 0.84, 0.9)      # along the axis, across, up
GIRDER_GAP_M, GIRDER_W_M, GIRDER_H_M, GIRDER_LIFT_M = 1.15, 0.5, 1.5, 0.3
TROLLEY_M = (3.2, 2.6, 0.9)     # along the axis, across, up
HOOK_M = (0.7, 0.7, 0.8)
ROPE_W_M = 0.12
# A rope's drawn length is rounded up to ROPE_STEP_M (its top hides in the trolley), so a lift
# adds a few templates to the page, not one per sample.
ROPE_STEP_M = 0.5
DISC_M = 0.04                   # a disc token's thickness (`render3d.set_tokens`' puck)
SLAB_M = 0.5                    # one entity's slab on a pile
PLATE_M = 0.03                  # a pile's footprint on the floor, seen when it is empty
PLATE_FADE = 0.6                # its colour mixed this far toward white


def rail_height(crane: dict) -> float:
    """Metres from the floor to the top of a crane's runway girders: RAIL_M, lower on a short
    bridge (RAIL_SHARE of its span), never under RAIL_MIN_M."""
    x0, y0, x1, y1 = crane["runway"]
    span = (y1 - y0) if cr.crane_axis(crane) == "x" else (x1 - x0)
    return min(RAIL_M, max(RAIL_MIN_M, RAIL_SHARE * span))


def is_fixture(box_id: int) -> bool:
    """Whether a load box id is a crane part or a pile footprint, not an item (`run`'s counts)."""
    return YARD_ID_BASE - FIXTURE_IDS < box_id <= YARD_ID_BASE


def _shade(colour: str, factor: float) -> str:
    """*colour* scaled toward black by 100 / *factor* percent, QColor.darker's rule (cranes2d)."""
    rgb = [int(colour[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{max(0, min(255, round(v * 100.0 / factor))):02X}" for v in rgb)


def _faded(colour: str, share: float) -> str:
    rgb = [int(colour[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(v + (255 - v) * share):02X}" for v in rgb)


class _Series:
    """A pile's count over time from its stays: `at(t)` counts the stays with landed <= t < left,
    the HTML player's `onPile`; `before(t)` the count just before t."""

    def __init__(self, stays):
        changes = sorted([(s[2], 1) for s in stays] + [(s[3], -1) for s in stays if s[3] is not None])
        self.times = [t for t, _d in changes]
        self.counts = [0]
        for _t, d in changes:
            self.counts.append(self.counts[-1] + d)

    def at(self, t: float) -> int:
        return self.counts[bisect.bisect_right(self.times, t)]

    def before(self, t: float) -> int:
        return self.counts[bisect.bisect_left(self.times, t)]


@dataclass(frozen=True)
class Hook:
    """A crane's hook at a time: the floor point it hangs over (world x, z), its block's bottom
    `y` in metres."""

    x: float
    z: float
    y: float


class Yard:
    """The cranes and piles of a document for one recorded run (*events*, () at edit time).
    *places* is `SceneContext.places` ({block: (x, z)}), where a lift picks from or sets down
    in a block that is not a pile."""

    def __init__(self, document, events, places: dict):
        events = list(events)
        self.cranes = [c for c in (getattr(document, "cranes", None) or [])
                       if isinstance(c, dict) and c.get("runway") and c.get("serves")]
        self.lifts = cr.lifts(events, self.cranes)
        section = getattr(document, "stockpiles", None) or {}
        self.areas = [a for a in section.get("areas", []) if a.get("block") and a.get("piles")]
        self.max_layers = int(section.get("max_layers", sp.MAX_LAYERS))
        self.keys = {a["block"]: sp.pile_keys(events, section, a) for a in self.areas}
        self.series = {}            # (block, pile) -> _Series
        for a in self.areas:
            stays = sp.stays(events, a, self.keys[a["block"]], self.lifts)
            for j in range(len(a["piles"])):
                self.series[(a["block"], j)] = _Series([s for s in stays if s[1] == j])
        # A live run keeps no events to count piles by: its stores keep their rows (D2074).
        self.piles = frozenset(a["block"] for a in self.areas) if events else frozenset()
        self._crane_of = {c["name"]: c for c in self.cranes}
        self._area = {a["block"]: a for a in self.areas}
        self.places = places
        self.sizes = item_forms(document)
        self._levels: dict = {}     # lift -> (pick level, drop level), metres
        # Per crane the lifts' display starts (`hook_at`'s bisect) and, for `shown_state`, their
        # window starts and the longest window, so a frame scans the few lifts near t, not all.
        self._starts = {n: [lf.s0 for lf in lfs] for n, lfs in self.lifts.items()}
        self._window = {n: ([min(lf.t0, lf.s0) for lf in lfs],
                            max(max(lf.t1, lf.s1) - min(lf.t0, lf.s0) for lf in lfs))
                        for n, lfs in self.lifts.items() if lfs}

    @classmethod
    def of(cls, document, events, places: dict) -> "Yard | None":
        """The yard of *document*, None when it sets neither section: every other model's frame
        is built exactly as before."""
        if not (getattr(document, "cranes", None) or getattr(document, "stockpiles", None)):
            return None
        return cls(document, events, places)

    # -- where things are ---------------------------------------------------------------------
    def _point(self, block: str, entity: int, home) -> tuple[float, float]:
        """Where a crane picks from or sets down in *block* (`tape.TapeWriter._point`): its
        entity's pile centre, else the block's place, else the crane's home."""
        area = self._area.get(block)
        if area is not None:
            x0, y0, x1, y1 = area["piles"][self._pile(block, entity)]["rect"]
            return (x0 + x1) / 2, (y0 + y1) / 2
        place = self.places.get(block)
        return (float(place[0]), float(place[1])) if place is not None else home

    def _pile(self, block: str, entity: int) -> int:
        return sp.pile_of(self._area[block], self.keys[block].get(entity))

    def _level(self, block: str, entity: int, t: float, landing: bool) -> float:
        """The height a load stands at in *block* at its grab or landing *t*: its slab's in a pile
        (the others on it, at most max_layers - 1 under it, cranes2d's `_pile_top`), else the floor."""
        if block not in self._area:
            return 0.0
        series = self.series[(block, self._pile(block, entity))]
        on = series.at(t) if landing else series.before(t)
        return min(max(on - 1, 0), self.max_layers - 1) * SLAB_M

    def levels(self, lift) -> tuple[float, float]:
        if lift not in self._levels:
            span = lift.s1 - lift.s0
            self._levels[lift] = (
                self._level(lift.src, lift.entity_id, lift.s0 + cr.GRAB * span, False),
                self._level(lift.dst, lift.entity_id, lift.s0 + cr.LAND * span, True))
        return self._levels[lift]

    def drop(self, e_type: str) -> float:
        """Metres from the hook block's bottom down to a hung load's base: its own height."""
        size = self.sizes.get(str(e_type).upper())
        return float(size[2]) if size is not None else DISC_Y_M + DISC_M

    def hook(self, crane: dict, t: float) -> Hook:
        """*crane*'s hook at *t*: `cranes.hook_at` over its lifts with the tape's points. Its height
        runs from the load's level plus its height (height 0, the grab or landing: the load stands
        there) to HOIST of the rail height while it travels (height HOIST), the 2D shares in metres."""
        lifts = self.lifts.get(crane["name"], [])
        home = cr.home_of(crane)
        x, z, height, _carrying, lift, phase = cr.hook_at(
            lifts, t, home, lambda lf: (self._point(lf.src, lf.entity_id, home),
                                        self._point(lf.dst, lf.entity_id, home)),
            park=cr.park_options(crane), starts=self._starts.get(crane["name"]))
        top = cr.HOIST * rail_height(crane)
        base = top
        if lift is not None and phase in ("lower", "hoist", "set", "release"):
            base = self.levels(lift)[0 if phase in ("lower", "hoist") else 1] + self.drop(lift.e_type)
        return Hook(x, z, base + (height / cr.HOIST) * (top - base))

    def counts(self, t: float) -> dict[str, list[int]]:
        """{pile block: each pile's count at *t*}, the HTML player's `pileCounts`."""
        return {a["block"]: [self.series[(a["block"], j)].at(t) for j in range(len(a["piles"]))]
                for a in self.areas}

    # -- the frame ----------------------------------------------------------------------------
    def shown_state(self, state: dict, t: float | None) -> tuple[dict, dict]:
        """(a copy of *state* with each lift drawn as the 2D views draw it, {entity: lift} of the
        loads `rows` draws itself): a load is at its source until the grab (`rows` stands it at
        the pick point, a pile counts it as a slab), on the hook until the landing, then in its
        target row (`tape.TapeWriter._lifted`). A pile block's rows are not drawn at all (the
        frame hides `piles`), so only rows of other blocks change. Counts are the run's."""
        if t is None or not self.lifts:
            return state, {}
        state = dict(state, entities=dict(state.get("entities") or {}),
                     in_transit=dict(state.get("in_transit") or {}),
                     queues={b: list(ids) for b, ids in (state.get("queues") or {}).items()})
        carried = {}
        for name, lifts in self.lifts.items():
            if name not in self._window:
                continue
            begins, longest = self._window[name]       # window starts rise with the lift order
            for lift in lifts[bisect.bisect_left(begins, t - longest):bisect.bisect_right(begins, t)]:
                if not (min(lift.t0, lift.s0) <= t < max(lift.t1, lift.s1)):
                    continue
                eid = lift.entity_id
                u = (t - lift.s0) / max(lift.s1 - lift.s0, 1e-12)
                state["in_transit"].pop(eid, None)
                block = state["entities"].pop(eid, (None,))[0]
                if eid in state["queues"].get(block, ()):
                    state["queues"][block].remove(eid)
                if u >= cr.LAND:
                    self._insert(state, lift.dst, eid, lift.e_type, lift.dst_slot)
                elif u >= cr.GRAB or (lift.src_slot is not None and lift.src not in self.piles):
                    carried[eid] = lift     # else a slab until the grab, or on a carrier (2D)
        return state, carried

    @staticmethod
    def _insert(state, block, eid, e_type, slot):
        row = state["queues"].setdefault(block, [])
        row.insert(min(len(row), slot if slot is not None else len(row)), eid)
        state["entities"][eid] = (block, e_type)

    def rows(self, t: float | None, carried: dict, hidden=(frozenset(), frozenset())
             ) -> tuple[list[TokenRow], list[BoxRow]]:
        """(the carried loads' tokens, the crane parts' and slabs' boxes) at *t* (None: the edit-time
        look, every hook home and every pile empty). *hidden* is `frames3d.hidden_layers`: the
        cranes go with `equipment`, the piles and carried loads with `items` or their block."""
        kinds, blocks = hidden
        tokens, boxes, hooks = [], [], {}
        n = 0
        for crane in self.cranes:
            parts, n, hooks[crane["name"]] = self._crane(crane, t, n)
            if "equipment" not in kinds:
                boxes += parts
        for eid, lift in carried.items():
            u = (t - lift.s0) / max(lift.s1 - lift.s0, 1e-12)
            if u < cr.GRAB:
                x, z = self._point(lift.src, eid, cr.home_of(self._crane_of[lift.crane]))
                y, kind = self.levels(lift)[0], "queue"
            else:
                x, z, y = hooks[lift.crane]
                y, kind = y - self.drop(lift.e_type), "transit"
            tokens.append(TokenRow(id=eid, e_type=lift.e_type, x=x, z=z, kind=kind, y=y,
                                   size=self.sizes.get(str(lift.e_type).upper()),
                                   block=lift.src if kind == "queue" else None))
        slab_id = YARD_ID_BASE - FIXTURE_IDS
        counts = self.counts(t) if t is not None else {}
        for area in self.areas:
            block = area["block"]
            colour = area.get("colour") or PILE_COLOUR
            for j, pile in enumerate(area["piles"]):
                x0, y0, x1, y1 = (float(v) for v in pile["rect"])
                cx, cz, w, d = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
                plate = YARD_ID_BASE - n
                n += 1
                layers = min(counts.get(block, [0] * (j + 1))[j], self.max_layers)
                base, slab_id = slab_id, slab_id - self.max_layers
                if "items" in kinds or block in blocks:
                    continue
                boxes.append(BoxRow(id=plate, x=cx, y=PLATE_M / 2, z=cz, yaw=0.0, w=w, h=PLATE_M,
                                    d=d, color=_faded(colour, PLATE_FADE), block=block, form=CUBE))
                for k in range(layers):
                    # darker with height, as the 2D slabs: 0 % at the floor to 45 % at max_layers
                    shade = _shade(colour, 100 + int(45 * k / max(self.max_layers - 1, 1)))
                    boxes.append(BoxRow(id=base - k, x=cx, y=(k + 0.5) * SLAB_M, z=cz, yaw=0.0, w=w,
                                        h=SLAB_M, d=d, color=shade, block=block, form=CUBE))
        if "items" in kinds:
            tokens = []
        return [tok for tok in tokens if tok.block not in blocks], boxes

    def _crane(self, crane: dict, t: float | None, n: int):
        """(*crane*'s boxes, the next free fixture id offset, its drawn hook (x, z, y)). Plan
        (x, y) is world (x, z); `a` runs along the axis, `c` across it."""
        along_x = cr.crane_axis(crane) == "x"
        x0, y0, x1, y1 = (float(v) for v in crane["runway"])
        a0, a1, c0, c1 = (x0, x1, y0, y1) if along_x else (y0, y1, x0, x1)
        rail = rail_height(crane)
        colour = crane.get("colour") or CRANE_COLOUR
        out = []

        def box(a, y, c, la, h, lc, colour, form=CUBE):
            nonlocal n
            x, z, w, d = (a, c, la, lc) if along_x else (c, a, lc, la)
            out.append(BoxRow(id=YARD_ID_BASE - n, x=x, y=y, z=z, yaw=0.0, w=w, h=h, d=d,
                              color=colour, form=form))
            n += 1

        # The runway: columns and a girder along each long side, fixed.
        count = max(2, round((a1 - a0) / COLUMN_STEP_M) + 1)
        column = rail - RUNWAY_H_M
        for c in (c0, c1):
            for k in range(count):
                a = a0 + (a1 - a0) * k / (count - 1)
                box(a, column / 2, c, COLUMN_M, column, COLUMN_M, STEEL)
            box((a0 + a1) / 2, rail - RUNWAY_H_M / 2, c, a1 - a0 + COLUMN_M, RUNWAY_H_M, RUNWAY_W_M, STEEL)
        hook = self.hook(crane, t) if t is not None else None
        if hook is None:
            hx, hz = cr.home_of(crane)
            hy = cr.HOIST * rail
        else:
            hx, hz, hy = hook.x, hook.z, hook.y
        ha, hc = (hx, hz) if along_x else (hz, hx)
        # The bridge over the hook along the axis, the trolley over it across (the Blender yard's
        # `crane_parts`), each kept on the runway.
        a, c = min(max(ha, a0), a1), min(max(hc, c0), c1)
        truck = TRUCK_M
        for side in (c0, c1):
            box(a, rail + truck[2] / 2, side, truck[0], truck[2], truck[1], colour)
        girder = rail + GIRDER_LIFT_M
        for s in (-1, 1):
            box(a + s * GIRDER_GAP_M, girder + GIRDER_H_M / 2, (c0 + c1) / 2, GIRDER_W_M, GIRDER_H_M,
                c1 - c0 + 0.4, colour)
        top = girder + GIRDER_H_M
        box(a, top + TROLLEY_M[2] / 2, c, TROLLEY_M[0], TROLLEY_M[2], TROLLEY_M[1], TROLLEY)
        hook_top = hy + HOOK_M[2]
        box(a, hy + HOOK_M[2] / 2, c, HOOK_M[0], HOOK_M[2], HOOK_M[1], INK)
        rope = max(ROPE_STEP_M, ROPE_STEP_M * -(-(top - hook_top) // ROPE_STEP_M))
        box(a, hook_top + rope / 2, c, ROPE_W_M, rope, ROPE_W_M, INK, ROPE)
        return out, n, ((a, c, hy) if along_x else (c, a, hy))
