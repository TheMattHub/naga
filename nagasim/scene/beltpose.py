"""Where the parts on a drawn belt are: one rule for the 2D plan, the 3D view and the 3D page.

Moved out of `ui/animation.py` (M3 C1) so a headless caller (the 3D page's sampler, the glTF
export) places a belt's parts and ends exactly as the editor does, without Qt.
"""
from __future__ import annotations

import math
import weakref



# {document: {belt name: (key, floor geometry)}}: `belt_points` runs every frame, the parsed
# path does not change between edits. Weak, so a closed model's entries go with it.
_BELT_GEOMETRY: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _belt_geometry(document, name: str, block, units):
    """`conveyor_draw.floor_geometry` of belt *name*, kept until the model changes: any change
    the document announces clears the model's entries, and an entry also checks the block
    record, its params and its pose (an edit replaces the record; an undo rebuilds them all)."""
    from nagasim.scene.conveyor_draw import floor_geometry

    kept = _BELT_GEOMETRY.get(document)
    if kept is None:
        kept = {}
        try:
            _BELT_GEOMETRY[document] = kept
        except TypeError:           # a stand-in that cannot be weakly referenced: no cache
            return floor_geometry(document, name)
        subscribe = getattr(document, "subscribe", None)
        if subscribe is not None:
            subscribe(lambda _kind, **_info: kept.clear())
    key = (block, block.params, tuple(block.layout_position or ()), block.layout_rotation, units)
    entry = kept.get(name)
    if entry is not None and len(entry[0]) == len(key) and all(
            a is b if i < 2 else a == b for i, (a, b) in enumerate(zip(entry[0], key))):
        return entry[1]
    geometry = floor_geometry(document, name)
    kept[name] = (key, geometry)
    return geometry


# {document: {"links": (belt_exits(), deck-fed belts)}}: where each belt leads changes only
# with an edit.
_BELT_EXITS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
# A next belt starting this close to a belt's end is drawn as joined to it (D1460).
JOINT_M = 0.05


def _belt_links(document) -> tuple[dict, frozenset]:
    """`(belt_exits, the CONVEYORs a CONVEYOR_TRANSFER links to)`, kept until the document
    announces any change."""
    try:
        kept = _BELT_EXITS.get(document)
    except TypeError:               # a stand-in that cannot be weakly referenced (final review M5)
        kept = None
    if kept is not None and "links" in kept:
        return kept["links"]
    records = getattr(document, "link_records", None)
    if callable(records):
        links = [(link.source, link.target, (link.ports or {}).get("source_port"))
                 for link in records()]
    else:                       # a stand-in with only (source, target) pairs
        links = [(source, target, None) for source, target in getattr(document, "links", ())]
    outs: dict[str, list] = {}
    for source, target, port in links:
        outs.setdefault(source, []).append((target, port))
    blocks = document.blocks

    def type_of(name):
        return str(getattr(blocks.get(name), "type", "") or "")

    def spurs(belt):
        # A divert's exit off the next belt: its parts can reach back over this belt's end
        # (#2071), so the hold-back reads them too.
        return [("spur", after) for after, port in outs.get(belt, ())
                if port and port != "out" and type_of(after) == "CONVEYOR"]

    exits = {}
    for name in blocks:
        if type_of(name) != "CONVEYOR":
            continue
        found = []
        for target, port in outs.get(name, ()):
            if port and port != "out":
                continue                    # a divert's exit: not the belt's end
            merges = (getattr(blocks.get(target), "params", None) or {}).get("merges") or ()
            if any(isinstance(m, dict) and str(m.get("from") or "").strip() == name for m in merges):
                found.append(("merge", target))
            elif type_of(target) == "CONVEYOR":
                found.append(("belt", target))
                found.extend(spurs(target))
            elif type_of(target) == "CONVEYOR_TRANSFER":
                found.append(("deck", target))
                found.extend(("belt", after) for after, _port in outs.get(target, ())
                             if type_of(after) == "CONVEYOR")
        if found:
            exits[name] = tuple(found)
    fed = frozenset(target for source, target, _port in links
                    if type_of(source) == "CONVEYOR_TRANSFER" and type_of(target) == "CONVEYOR")
    if kept is None:
        kept = {}
        try:
            _BELT_EXITS[document] = kept
        except TypeError:           # a stand-in that cannot be weakly referenced: no cache
            return exits, fed
        subscribe = getattr(document, "subscribe", None)
        if subscribe is not None:
            subscribe(lambda _kind, **_info: kept.clear())
    kept["links"] = (exits, fed)
    return exits, fed


def belt_exits(document) -> dict:
    """`{CONVEYOR name: ((kind, block), ...)}`: what each belt's `out` port (or a link with no
    `source_port`) leads to, for the hold-back at a belt's end (D1460). `("merge", M)` when M's
    `merges` names this belt as `from`, else `("belt", B)` for a CONVEYOR, followed by
    `("spur", S)` for each CONVEYOR a divert port of B links to, and `("deck", T)` for a
    CONVEYOR_TRANSFER plus `("belt", C)` for each CONVEYOR that T links to. This belt's own
    divert ports are skipped. Kept until the document announces any change."""
    return _belt_links(document)[0]


def _belt_placer(document, network, name: str, units):
    """`(length, place)` of belt *name*, where `place(centre)` is the `(x, y, heading)` of a part
    whose centre is *centre* metres from the entry, held at the exit; a centre below 0 is set
    back along the entry heading, straddling the joint (D1460). None when the belt is not drawn."""
    from nagasim.core.blocks.conveyor import SPEC
    from nagasim.core.conveyor_path import path_length, pose_at
    from nagasim.core.network import point_on_path
    from nagasim.core.quantities import field_factor, param

    block = document.blocks.get(name)
    params = getattr(block, "params", None) or {}
    if params.get("path"):
        # The engine's order: a path sets the length (`Conveyor.belt_length`). A belt with no
        # floor place has no piece drawn (`conveyoritems.piece_item`): its parts stay off it.
        if getattr(block, "layout_position", None) is None:
            return None
        geometry = _belt_geometry(document, name, block, units)
        if geometry is None or not geometry[1]:
            return None             # an unknown unit or a refused path: the run refused it
        start, segments, _diverts = geometry
        total = path_length(segments)

        def place(at):
            if at < 0.0:
                pose = pose_at(start, segments, 0.0)
                h = math.radians(pose.heading)
                return (pose.x + at * math.cos(h), pose.y + at * math.sin(h), pose.heading)
            pose = pose_at(start, segments, min(at, total))
            return (pose.x, pose.y, pose.heading)
        return total, place
    ends = [params.get("from_node"), params.get("to_node")]
    position = getattr(block, "layout_position", None)
    if not all(ends) and position is not None:
        # D1595: a placed belt with a length and no path or nodes runs straight through its
        # place, its centre (as the engine's robot picks read it, `moves.places_of`), along
        # its layout rotation, as Studio's 3D view draws it.
        from nagasim.core.network import normalise_rotation

        try:
            length = float(params.get("length") or 0.0) * field_factor(
                param(SPEC, "length"), params, units, SPEC.params)
        except (TypeError, ValueError, KeyError):
            return None             # an expression or an unknown unit: its parts stay off it
        if not length > 0:
            return None
        h = math.radians(normalise_rotation(getattr(block, "layout_rotation", 0.0) or 0.0))
        x0 = float(position[0]) - length / 2.0 * math.cos(h)
        y0 = float(position[1]) - length / 2.0 * math.sin(h)

        def place(at):
            at = min(at, length)
            return (x0 + at * math.cos(h), y0 + at * math.sin(h), math.degrees(h))
        return length, place
    if not network or not all(ends) or not all(network.has(n) for n in ends):
        return None
    path = network.path(*ends)
    if not path:
        return None
    try:
        length = float(params.get("length") or 0.0) * field_factor(
            param(SPEC, "length"), params, units, SPEC.params)
    except (TypeError, ValueError):
        return None                 # an unknown unit: validation reports it, the run refused it
    length = length or network.distance(*ends)

    def place(at):
        if at < 0.0 and length > 0:
            px, py = point_on_path(network, path, 0.0)
            qx, qy = point_on_path(network, path, 0.01)
            norm = math.hypot(qx - px, qy - py) or 1.0
            ux, uy = (qx - px) / norm, (qy - py) / norm
            return (px + at * ux, py + at * uy, math.degrees(math.atan2(uy, ux)))
        share = min(max(at / length, 0.0), 1.0) if length > 0 else 1.0
        px, py = point_on_path(network, path, share)
        if share < 1.0:
            qx, qy = point_on_path(network, path, min(share + 0.01, 1.0))
            dx, dy = qx - px, qy - py
        else:
            qx, qy = point_on_path(network, path, share - 0.01)
            dx, dy = px - qx, py - qy
        return (px, py, math.degrees(math.atan2(dy, dx)))
    return length, place


def belt_end(document, network, name: str, exit: bool, half: float = 0.0) -> tuple[float, float] | None:
    """The plan point `(x, y)` in metres of the centre of a part *half* its length long as it
    leaves (*exit*) or joins belt *name*, as `belt_poses` places it (front at the end, so the
    centre *half* back along the belt); None when *name* is no drawn CONVEYOR. A link out of a
    belt starts at its exit, not at the block's place, which for a path belt is its entry
    (#2123)."""
    from nagasim.core.timeunits import units_of

    block = document.blocks.get(name)
    if str(getattr(block, "type", "") or "") != "CONVEYOR":
        return None
    placer = _belt_placer(document, network, name, units_of(getattr(document, "simulation", None)))
    if placer is None:
        return None
    length, place = placer
    x, y, _heading = place((length if exit else 0.0) - half)
    return (x, y)


def _belt_width(block) -> float:
    """A main belt's width in metres: its type's, else the untyped belt's."""
    from nagasim.core.floor import belt_width_m

    return belt_width_m(getattr(block, "params", None) or {})


def _tail(end, lane: float, pose, half_length: float, half_width: float) -> float | None:
    """Where the tail of a box at *pose* `(x, y, heading)` is, in metres past a belt's *end*
    `(x, y, heading)` along that belt's heading (below 0: back over the belt), while the box
    crosses the belt's lane (*lane*, half its width); None once it has left the lane."""
    ex, ey, eh = end
    ux, uy = math.cos(math.radians(eh)), math.sin(math.radians(eh))
    cx, cy, h = pose
    bx, by = math.cos(math.radians(h)), math.sin(math.radians(h))
    along, across = [], []
    for a in (-half_length, half_length):
        for b in (-half_width, half_width):
            px, py = cx + a * bx - b * by - ex, cy + a * by + b * bx - ey
            along.append(px * ux + py * uy)
            across.append(py * ux - px * uy)
    if min(across) >= lane or max(across) <= -lane:
        return None
    return min(along)


def _overhang(end, lane: float, pose, half_length: float, half_width: float) -> float:
    """How far that box reaches back over the belt (D1460, #2070): its tail at a straight
    joint, half its width at a square turn, 0 once it has left the lane."""
    tail = _tail(end, lane, pose, half_length, half_width)
    return 0.0 if tail is None else max(0.0, -tail)


def _deck_links(document) -> dict:
    """`{CONVEYOR_TRANSFER: (the CONVEYORs that feed it, the CONVEYORs it feeds)}`, from
    `belt_exits`' own rows and kept as long; a deck no belt feeds is not in it (its loads stay on its centre)."""
    rows_of = belt_exits(document)
    try:
        kept = _BELT_EXITS.get(document)
    except TypeError:           # a stand-in that cannot be weakly referenced: no cache
        kept = None
    if kept is not None and "decks" in kept:
        return kept["decks"]
    out: dict[str, tuple[list, list]] = {}
    for belt, rows in rows_of.items():
        deck = None
        for kind, other in rows:
            if kind == "deck":
                deck = other
                out.setdefault(deck, ([], []))[0].append(belt)
            elif kind == "belt" and deck is not None and other not in out[deck][1]:
                out[deck][1].append(other)
    if kept is not None:
        kept["decks"] = out
    return out


def belt_poses(document, network, belts: dict, back: dict | None = None,
               deck_loads: dict | None = None, half_widths: dict | None = None,
               decks: dict | None = None) -> dict:
    """`{entity id: (x, y, heading)}` in plan metres and degrees (clockwise on screen) for the parts on each belt drawn on the floor
    (`Timeline.state_at()["belts"]`, D734), shared by the floor plan and the 3D view. A part's
    position is in the engine's base unit, metres, as the engine's belt length is.

    A belt with a `path` and a floor place (conveyor plan B) is placed along it whatever the
    network (None or empty included): the path sets the engine's length, so x is the distance
    along the drawn path from the entry, held at the exit. A belt between two network nodes takes its declared
    `length`, converted from its own `length_unit` (#1160), or the network distance; a part is
    drawn at the same share of the drawn path, so a belt declared longer or shorter than its
    two nodes stretches. A belt in an unknown unit is not placed (validation reports it).

    A belt reports a part's FRONT (`Conveyor._occ`), so *back* (`{entity id: metres}`, half the
    part's length) steps the centre back from it; ids missing from it step back 0. A centre
    before the entry straddles the joint, set back along the entry heading (D1460), except on a
    belt a transfer feeds: there it is held at the entry, the deck's centre, where the load was
    drawn on the deck, so it does not step back as it leaves. While the tail of a part that
    left the deck before it is still over the deck, the load on the deck, or the part just
    leaving, is drawn that much further back along the feeding belt (D2155, #2069): to the
    engine a part's front is at the joint as it boards, so there the two never meet. *decks*,
    when given, is filled with `{transfer: (x, y)}`, the centre of each deck load. The sized parts (ids in *back*)
    are drawn front to back, none past `end - reach` and each behind the one ahead. The reach
    is what sticks back over the belt's end along its heading, while it crosses the belt's lane:
    the rearmost drawn box of the next belt or of a divert spur off it (*half_widths*,
    `{entity id: metres}`, `belt_widths`; missing: square), a load on a deck (*deck_loads*,
    `{transfer: (x, y, half length, half width)}` from `scene3d.deck_loads`) or half the main belt's width
    at a merge. Belts resolve downstream first, so a hold-back cascades; a belt met again on a
    cycle uses its engine fronts. This is display only: the engine is unchanged. The heading is
    the path's own along a drawn path (an arc turns it), and on a node belt the direction of a
    step of 0.01 of the belt (back from the end when parked there)."""
    from nagasim.core.timeunits import units_of

    back = back or {}
    deck_loads = deck_loads or {}
    half_widths = half_widths or {}
    out = {}
    if not belts:
        return out
    units = units_of(getattr(document, "simulation", None))
    placers = {}
    for name in belts:
        placer = _belt_placer(document, network, name, units)
        if placer is not None:
            placers[name] = placer
    exits, fed = _belt_links(document) if back else ({}, frozenset())
    deck_links = _deck_links(document) if fed else {}
    deck_places = {name: load[:2] for name, load in deck_loads.items()}
    moved: dict[int, tuple] = {}            # {part just leaving a deck: its pose, set back}
    settled = set()

    def settle(deck):
        """Set the loads still on *deck* back behind the tails of the parts that left it."""
        if deck in settled:
            return
        settled.add(deck)
        feeders, outs = deck_links.get(deck, ((), ()))
        load = deck_loads.get(deck)
        rows = []
        for belt in outs:
            if belt in placers:
                fronts = drawn[belt] if belt in drawn else engine_fronts(belt)
                engine = engine_fronts(belt)
                rows += [(engine[eid], eid, placers[belt][1](max(0.0, front - back[eid])),
                          max(0.0, front - back[eid]))
                         for eid, front in fronts.items()]
        if not rows or len(rows) + (load is not None) < 2:
            return
        placer = next((found for found in (
            placers.get(belt) or _belt_placer(document, network, belt, units)
            for belt in feeders) if found is not None), None)
        if placer is None:
            return
        heading = placer[1](placer[0])[2]
        ux, uy = math.cos(math.radians(heading)), math.sin(math.radians(heading))
        rows.sort(key=lambda row: row[0], reverse=True)         # the first to leave is ahead
        boxes = [(eid, pose, at, back[eid], half_widths.get(eid, back[eid]))
                 for _front, eid, pose, at in rows]
        if load is not None:
            half, wide = load[2], (load[3] if len(load) > 3 else load[2])
            boxes.append((None, (load[0], load[1], heading), 0.0, half, wide))
        ahead = []
        for eid, pose, at, half, wide in boxes:
            if at < half:               # still on the deck: behind every part ahead of it
                turn = math.radians(pose[2] - heading)
                cos, sin = abs(math.cos(turn)), abs(math.sin(turn))
                front, lane = half * cos + wide * sin, half * sin + wide * cos
                tails = [_tail((pose[0], pose[1], heading), lane, *box) for box in ahead]
                shift = max([front - tail for tail in tails if tail is not None] + [0.0])
                if shift > 0.0:
                    pose = (pose[0] - shift * ux, pose[1] - shift * uy, pose[2])
                    if eid is None:
                        deck_places[deck] = pose[:2]
                    else:
                        moved[eid] = pose
            ahead.append((pose, half, wide))

    def ahead_of(name):
        return iter([b for kind, b in exits.get(name, ())
                     if kind in ("belt", "spur") and b in placers])

    def engine_fronts(name):
        return {eid: float(x) for eid, x, _stage in belts.get(name, ()) if eid in back}

    def reach_of(name, length, place, drawn):
        reach, end, lane = 0.0, None, None
        for kind, other in exits.get(name, ()):
            if kind == "deck":
                settle(other)
            if end is None:
                end = place(length)
            r = 0.0
            if kind in ("belt", "spur") and other in placers:
                fronts = drawn[other] if other in drawn else engine_fronts(other)
                if not fronts:
                    continue
                eid = min(fronts, key=fronts.get)
                other_place = placers[other][1]
                entry = other_place(0.0)
                # A next belt joins at this end; a spur leaves the next belt within a box of it.
                near = JOINT_M if kind == "belt" else 2.0 * back[eid]
                if math.hypot(entry[0] - end[0], entry[1] - end[1]) > near:
                    continue
                if lane is None:
                    lane = _belt_width(document.blocks.get(name)) / 2.0
                pose = moved.get(eid) or other_place(fronts[eid] - back[eid])
                r = _overhang(end, lane, pose, back[eid],
                              half_widths.get(eid, back[eid]))
            elif kind == "deck" and other in deck_loads:
                h = math.radians(end[2])
                (x, y), half = deck_places[other], deck_loads[other][2]
                r = half - (x - end[0]) * math.cos(h) - (y - end[1]) * math.sin(h)
            elif kind == "merge":
                r = _belt_width(document.blocks.get(other)) / 2.0
            reach = max(reach, r)
        return reach

    def held_back(name, drawn):
        length, place = placers[name]
        sized = sorted(((float(x), eid) for eid, x, _stage in belts[name] if eid in back),
                       key=lambda row: row[0], reverse=True)
        fronts = {}
        if sized:
            on_deck_exit = name in fed
            limit = length - reach_of(name, length, place, drawn)
            for x, eid in sized:
                front = min(x, limit)
                fronts[eid] = max(front, back[eid]) if on_deck_exit else front
                limit = fronts[eid] - 2.0 * back[eid]
        return fronts

    # Downstream first, depth first on an explicit stack (a line may have thousands of
    # pieces). A belt still on the stack when met again closes a cycle: its engine fronts stand.
    drawn: dict[str, dict] = {}
    seen = set()
    for root in placers:
        if root in seen:
            continue
        seen.add(root)
        stack = [(root, ahead_of(root))]
        while stack:
            name, ahead = stack[-1]
            nxt = next(ahead, None)
            if nxt is not None:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append((nxt, ahead_of(nxt)))
                continue
            stack.pop()
            drawn[name] = held_back(name, drawn)
    for deck in deck_links:
        settle(deck)
    if decks is not None:
        decks.update(deck_places)
    for name, (_length, place) in placers.items():
        fronts = drawn.get(name, {})
        floor_at = 0.0 if name in fed else -math.inf
        for entity_id, x, _stage in belts[name]:
            at = fronts.get(entity_id, float(x)) - back.get(entity_id, 0.0)
            out[entity_id] = moved.get(entity_id) or place(max(at, floor_at))
    return out


def belt_backs(belts: dict, entities: dict, sizes: dict) -> dict:
    """`{entity id: metres}` for `belt_poses(back=)`: half the length of each sized part on a belt,
    because a belt reports a part's front and the box is drawn about its centre (D1447). One rule
    for the 2D plan, the 3D view and the tests; *entities* is `state["entities"]`
    (`{id: (block, type)}`) and *sizes* is an `itemforms.ItemForms` or a plain sizes dict."""
    out = {}
    if not sizes:
        return out
    for parts in belts.values():
        for part in parts:
            size = sizes.get(str(entities.get(part[0], ("", ""))[1]).upper())
            if size is not None:
                out[part[0]] = size[0] / 2.0
    return out


def belt_widths(belts: dict, entities: dict, sizes: dict) -> dict:
    """`{entity id: metres}` for `belt_poses(half_widths=)`: half the width of each sized part
    on a belt, for the reach at a turned joint (#2070); the same inputs as `belt_backs`."""
    out = {}
    if not sizes:
        return out
    for parts in belts.values():
        for part in parts:
            size = sizes.get(str(entities.get(part[0], ("", ""))[1]).upper())
            if size is not None:
                out[part[0]] = size[1] / 2.0
    return out


def belt_points(document, network, belts: dict) -> dict:
    """`{entity id: (x, y)}`: `belt_poses` without the heading or any step back."""
    return {i: (x, y) for i, (x, y, _h) in belt_poses(document, network, belts).items()}
