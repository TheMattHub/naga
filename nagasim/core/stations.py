"""Stations on conveyors (D1861-D1866, `docs/design/stations-on-conveyors.md`).

A PROCESS, DELAY or carrier BATCH block with `params.on` = {"belt", "at", "length", "mode",
"side"} sits on a CONVEYOR: the belt's own items reach it at `at` (a distance from the belt's
entry, in the belt's length unit) and ride on from `at + length`. The station has no outgoing
link; other inputs (a robot's products) stay ordinary links. Capacity is one item (D1862). No
mode holds an item on a running belt with items packing behind it (Matteo, 9 Dec, D1865).

**"stop_belt"** (the default): the whole belt halts while the station holds an item. `expand`
splits the belt when the model is built into non-accumulating sections joined through each
station (option B, D1861): section `<belt>/<k>`, ending where the item's front stands at the
station's end, with the end stop `<station>/stop` (capacity 1); the station; the RELEASE
`<station>/leave`; then section `<belt>/<k + 1>`, starting at that same point. Every section
stands from the hand-over to the station until the release (`wire`), so nothing moves under a
held item. Each section carries `section_of` ({belt, offset, last}): the trace puts its parts on
the parent belt and keeps a held item drawn where it stands (`TraceRecorder`).

**"pass"** (carrier BATCH only, D1864): the carrier keeps riding the one belt at belt speed. Two
front eyes of the belt open and close the station's window (the carrier's centre at `at` and at
`at + length`); the BATCH loads the carrier while it is in the window (`Batch.take_passing`), so
a carrier leaves with what it got.

**"side"** (accumulating belts): a divert at `at` takes the item off into the station's side
area when the station is free (`<station>/take` seizes `<station>/stop`), and an item that finds
it busy rides on past; the RELEASE `<station>/leave` puts it back by a merge at `at + length`,
when there is room. The belt keeps running. The station stands beside the belt, on `side`.

`problems` checks the layout before `expand`; `pose` is the station's derived floor pose, which
the editor caches in `layout_position` and the 3D scene reads.
"""
from __future__ import annotations

import copy
import math

from nagasim.core import conveyor_path
from nagasim.core.problems import Problem, problem

__all__ = ["STATION_TYPES", "MODES", "SECTION_KEY", "FLAT_KEY", "on_of", "is_station", "mode_of",
           "belt_length", "default_length", "span", "has_stations", "stations_on", "problems",
           "expand", "pose", "placed", "wire", "snap", "last_end"]

STATION_TYPES = ("PROCESS", "DELAY", "BATCH")
MODES = ("stop_belt", "pass", "side")
SECTION_KEY = "section_of"      # written only by `expand`, on a section block
FLAT_KEY = "belt_stations"      # written only by `expand`: {belt: {...}} for `wire`
_EPS = 1e-9


def on_of(block: dict) -> dict | None:
    """The `on` record of a block dict, or None when it sits on no belt."""
    params = block.get("params") if isinstance(block, dict) else None
    on = params.get("on") if isinstance(params, dict) else None
    return on if isinstance(on, dict) and on else None


def is_station(block: dict) -> bool:
    return on_of(block) is not None


def mode_of(on: dict) -> str:
    """The station's mode: "stop_belt" (the default), "pass" or "side" (D1865)."""
    mode = on.get("mode")
    return "stop_belt" if mode in (None, "") else str(mode)


def _side(on: dict) -> str:
    return "right" if on.get("side") == "right" else "left"


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def belt_length(belt: dict) -> float | None:
    """A CONVEYOR block dict's length in its own unit: its path's, else `length`; None when it
    has neither (a belt between network nodes)."""
    params = belt.get("params") or {}
    if params.get("path"):
        try:
            return conveyor_path.path_length(conveyor_path.parse_path(params["path"]))
        except ValueError:
            return None
    length = _number(params.get("length"))
    return length if length is not None and length > 0 else None


def default_length(belt: dict) -> float:
    """How much belt a station covers when `on` says no `length`: one spacing, or the type's
    cell on a typed belt (design, Model file)."""
    params = belt.get("params") or {}
    if str(params.get("type") or "").strip():
        cell = _number(params.get("cell"))
        return cell if cell and cell > 0 else 0.01
    spacing = _number(params.get("spacing"))
    return spacing if spacing and spacing > 0 else 1.0


def span(on: dict, belt: dict) -> tuple[float | None, float | None]:
    """(at, length) of a station on *belt*, in the belt's unit; None for a value that is not a
    number."""
    at = _number(on.get("at"))
    length = on.get("length")
    length = default_length(belt) if length is None else _number(length)
    return at, length


def has_stations(layout: dict) -> bool:
    return any(is_station(b) for b in layout.get("blocks") or [] if isinstance(b, dict))


def stations_on(layout: dict, belt: str) -> list[dict]:
    """The station block dicts on *belt*, by `at`."""
    found = [b for b in layout.get("blocks") or []
             if isinstance(b, dict) and (on_of(b) or {}).get("belt") == belt]
    return sorted(found, key=lambda b: _number(on_of(b).get("at")) or 0.0)


# -- checks ------------------------------------------------------------------------------
def problems(layout: dict) -> list[Problem]:
    """Every problem of the stations of *layout* (its top-level blocks)."""
    blocks = [b for b in layout.get("blocks") or [] if isinstance(b, dict)]
    by_name = {b.get("name"): b for b in blocks}
    links = [k for k in layout.get("links") or [] if isinstance(k, dict)]
    found: list[Problem] = []
    placed_on: dict[str, list] = {}
    for index, block in enumerate(blocks):
        on = on_of(block)
        if on is None:
            continue
        name, kind = block.get("name", ""), str(block.get("type", "")).upper()
        where = f"/blocks/{index}/params/on"
        params = block.get("params") or {}
        mode = mode_of(on)
        carrier = kind == "BATCH" and str(params.get("carrier_type") or "").strip()
        if kind not in STATION_TYPES or (kind == "BATCH" and not carrier):
            found.append(problem(
                "E_STATION_BLOCK", f"Block '{name}': a {kind or 'block'} cannot be a station on a "
                f"belt; a station is a PROCESS, a DELAY or a BATCH with a carrier_type", where,
                block=name, hint="remove `on`, or use a PROCESS, DELAY or carrier BATCH",
                fields={"case": "type", "kind": kind}))
            continue
        if mode not in MODES or (mode == "pass" and kind != "BATCH"):
            found.append(problem(
                "E_STATION_BLOCK", f"Block '{name}': on.mode {on.get('mode')!r} is not one a "
                f"{kind} takes: stop_belt or side, and pass for a carrier BATCH", where + "/mode",
                block=name, hint="set mode to stop_belt, side or (a carrier BATCH) pass",
                fields={"case": "mode", "kind": kind}))
            continue
        belt_name = on.get("belt")
        belt = by_name.get(belt_name) if isinstance(belt_name, str) else None
        if belt is None or str(belt.get("type", "")).upper() != "CONVEYOR":
            found.append(problem(
                "E_STATION_BELT", f"Block '{name}': on.belt {belt_name!r} names no CONVEYOR",
                where + "/belt", block=name, hint="name a CONVEYOR block of this model",
                fields={"case": "unknown", "belt": belt_name}))
            continue
        bp = belt.get("params") or {}
        refused = [key for key in ("reversible", "one_load") if bp.get(key) is True]
        if mode == "stop_belt":
            # The split belt rewrites no divert, merge, zone or release rule (D1861).
            refused += [key for key in ("diverts", "merges", "zones", "release") if bp.get(key)]
        if mode == "side":
            refused += [key for key in ("zones",) if bp.get(key)]
            if bp.get("accumulating", True) is False:
                refused.append("accumulating false (a side station merges back)")
        if refused:
            found.append(problem(
                "E_STATION_BELT", f"Block '{name}': belt '{belt_name}' has {', '.join(refused)}, "
                f"which a {mode} station on it does not take", where + "/belt", block=name,
                hint="put the station on a belt without them, or change its mode",
                fields={"case": "feature", "belt": belt_name}))
            continue
        total = belt_length(belt)
        at, length = span(on, belt)
        if total is None or at is None or length is None or length <= 0 \
                or at <= _EPS or at + length >= total - _EPS:
            found.append(problem(
                "E_STATION_PLACE", f"Block '{name}': on belt '{belt_name}' at {on.get('at')!r} "
                f"with length {on.get('length')!r} is not strictly inside the belt"
                + (f" (0 to {total:g})" if total is not None else ""), where, block=name,
                hint="set at > 0, length > 0 and at + length below the belt's length",
                fields={"case": "inside", "belt": belt_name}))
            continue
        for key in ("stops", "diverts", "merges", "eyes"):
            for k, point in enumerate(bp.get(key) or []):
                p = _number(point.get("at")) if isinstance(point, dict) else None
                if p is not None and at - _EPS <= p <= at + length + _EPS:
                    found.append(problem(
                        "E_STATION_PLACE", f"Block '{name}': on belt '{belt_name}' from {at:g} to "
                        f"{at + length:g} covers its {key}[{k}] at {p:g}", where, block=name,
                        hint="move the station or the point", fields={"case": "point",
                                                                      "belt": belt_name}))
        placed_on.setdefault(belt_name, []).append((at, length, name, where))
        if any(link.get("source") == name for link in links):
            found.append(problem(
                "E_STATION_LINK", f"Block '{name}': a station on belt '{belt_name}' gives its "
                f"item back to the belt, so it has no outgoing link", where, block=name,
                hint="delete the station's outgoing link; a reject leaves by a divert further on",
                fields={"case": "out"}))
        if any(link.get("source") == belt_name and link.get("target") == name for link in links):
            found.append(problem(
                "E_STATION_LINK", f"Block '{name}': belt '{belt_name}' needs no link to a station "
                f"on it", where, block=name, hint="delete the link from the belt to the station",
                fields={"case": "in"}))
    for belt_name, spans in placed_on.items():
        spans.sort()
        for (a0, l0, n0, _w0), (a1, _l1, n1, w1) in zip(spans, spans[1:]):
            if a1 < a0 + l0 + _EPS:
                found.append(problem(
                    "E_STATION_PLACE", f"Block '{n1}': on belt '{belt_name}' it overlaps station "
                    f"'{n0}'", w1, block=n1, hint="move one of the two stations",
                    fields={"case": "overlap", "belt": belt_name}))
        modes = {mode_of(on_of(by_name[n])) for _a, _l, n, _w in spans}
        if len(modes) > 1:
            found.append(problem(
                "E_STATION_PLACE", f"Belt '{belt_name}': its stations have different modes "
                f"({', '.join(sorted(modes))}); use one mode per belt", spans[0][3],
                block=spans[0][2], hint="give every station on the belt the same mode",
                fields={"case": "modes", "belt": belt_name}))
    return found


# -- geometry ----------------------------------------------------------------------------
def _factor(params: dict, units) -> float:
    from nagasim.core.blocks.conveyor import length_factor
    return length_factor(params, units)


def _units(layout: dict):
    from nagasim.core.timeunits import units_of
    return units_of(layout.get("simulation") or {})


def _place_at(belt: dict, s: float, units) -> tuple[float, float, float]:
    """(x, y, heading) on the floor (metres) of the point *s* (belt unit) along *belt*: a path
    belt from its start pose, a straight one through its place, its centre (D1595)."""
    from nagasim.core.blocks.conveyor import belt_geometry
    from nagasim.core.network import normalise_rotation
    params = belt.get("params") or {}
    factor = _factor(params, units)
    if params.get("path"):
        start, segments, _d = belt_geometry(belt, units)
        p = conveyor_path.pose_at(start, segments, s * factor)
        return p.x, p.y, p.heading
    length = (belt_length(belt) or 0.0) * factor
    h = normalise_rotation(belt.get("layout_rotation") or 0.0)
    x, y = belt.get("layout_position") or (0.0, 0.0)
    r = math.radians(h)
    d = s * factor - length / 2.0
    return float(x) + d * math.cos(r), float(y) + d * math.sin(r), h


def _belt_of(layout: dict, on: dict) -> dict | None:
    return next((b for b in layout.get("blocks") or [] if isinstance(b, dict)
                 and b.get("name") == on.get("belt")
                 and str(b.get("type", "")).upper() == "CONVEYOR"), None)


def pose(layout: dict, block: dict) -> tuple[float, float, float] | None:
    """The derived floor pose (x, y, heading) of station *block*: the belt's at the station's
    centre, `at + length / 2`; a side station's a belt width to its side. None when it sits on
    no placed belt."""
    on = on_of(block)
    if on is None:
        return None
    belt = _belt_of(layout, on)
    if belt is None or belt.get("layout_position") is None:
        return None
    at, length = span(on, belt)
    if at is None or length is None:
        return None
    try:
        x, y, h = _place_at(belt, at + length / 2.0, _units(layout))
    except (ValueError, TypeError, KeyError):
        return None
    if mode_of(on) == "side":
        from nagasim.core.floor import belt_width_m
        # Left of the travel, as a divert's side: the heading turns clockwise on screen (y south)
        r = math.radians(h + (90.0 if _side(on) == "right" else -90.0))
        w = belt_width_m(belt.get("params") or {})
        x, y = x + w * math.cos(r), y + w * math.sin(r)
    return x, y, h


def placed(layout: dict) -> dict:
    """*layout* with every station's `layout_position` and `layout_rotation` set from its belt
    (the file keeps them only as a cache); *layout* itself when it has no station."""
    if not has_stations(layout):
        return layout
    out = dict(layout)
    blocks = []
    for block in layout.get("blocks") or []:
        found = pose(layout, block) if isinstance(block, dict) else None
        if found is not None:
            block = {**block, "layout_position": [round(found[0], 6), round(found[1], 6)],
                     "layout_rotation": round(found[2] % 360.0, 6)}
        blocks.append(block)
    out["blocks"] = blocks
    return out


# -- the build-time transform ------------------------------------------------------------
def _cut_path(raw: list, a: float, b: float, decimals: int) -> list:
    """The pieces of path *raw* (belt unit) from *a* to *b*."""
    out, s = [], 0.0
    for seg in conveyor_path.parse_path(raw):
        lo, hi = max(a, s), min(b, s + seg.length)
        if hi - lo > _EPS:
            if seg.kind == "straight":
                out.append({"straight": round(hi - lo, decimals)})
            else:
                out.append({"arc": {"radius": seg.radius,
                                    "angle": round(seg.angle * (hi - lo) / seg.length, 9),
                                    "turn": seg.turn}})
        s += seg.length
    return out


def _within(p, a: float, b: float, last: bool) -> bool:
    return p is not None and a - _EPS <= p and (p < b - _EPS or (last and p <= b + _EPS))


def _carrier_half(layout: dict, station: dict, factor: float, units) -> float:
    """Half the carrier type's length in the belt's unit (0 when the type has no size). The
    size is in the model's length unit; *factor* is the belt's metres per unit (#2214)."""
    from nagasim.core.timeunits import conversion_factor
    kind = str((station.get("params") or {}).get("carrier_type") or "").strip().upper()
    for row in layout.get("entities") or []:
        if isinstance(row, dict) and str(row.get("name", "")).upper() == kind:
            size = row.get("size") or {}
            length = _number(size.get("length")) if isinstance(size, dict) else None
            if not length:
                return 0.0
            return length * conversion_factor("length", units.length, "meters") / 2.0 / factor
    return 0.0


def expand(layout: dict) -> dict:
    """*layout* with every station put on its belt (module docstring); *layout* itself when
    it has none. Run `problems` first: a layout with a fatal one is not expanded."""
    if not has_stations(layout):
        return layout
    out = copy.deepcopy(layout)
    units = _units(out)
    blocks = out.get("blocks") or []
    by_name = {b.get("name"): b for b in blocks if isinstance(b, dict)}
    belts: dict[str, list] = {}
    for block in blocks:
        on = on_of(block)
        if on is not None:
            belts.setdefault(on["belt"], []).append(block)
    flat_info = out.setdefault(FLAT_KEY, {})
    new_blocks, new_links = [], []
    resources = out.setdefault("resources", [])
    replaced = {}
    for belt_name, stations in belts.items():
        belt = by_name[belt_name]
        bp = belt.setdefault("params", {})
        stations.sort(key=lambda b: span(on_of(b), belt)[0])
        mode = mode_of(on_of(stations[0]))
        factor = _factor(bp, units)
        decimals = conveyor_path.length_decimals(factor)
        unit_step = 10.0 ** -decimals
        total = belt_length(belt)
        spans = []
        for st in stations:
            at, length = span(on_of(st), belt)
            found = pose(layout, st)
            if found is not None:
                st["layout_position"] = [round(found[0], 6), round(found[1], 6)]
                st["layout_rotation"] = round(found[2] % 360.0, 6)
            st["params"] = {k: v for k, v in st["params"].items() if k != "on"}
            spans.append((st, at, length))
        info = {"mode": mode, "stations": [st["name"] for st, _a, _l in spans]}
        flat_info[belt_name] = info
        if mode == "pass":
            # D1864: one belt; two front eyes per station bound its window, by the carrier's
            # centre (half the carrier type's length further on, when it has a size).
            eyes = list(bp.get("eyes") or [])
            windows = []
            for st, at, length in spans:
                st["passing"] = True        # no outgoing link: its members end in the carriers
                half = _carrier_half(out, st, factor, units)
                enter = round(min(at + half, total - 2 * unit_step), decimals)
                leave = round(min(at + length + half, total - unit_step), decimals)
                windows.append({"station": st["name"], "enter": len(eyes), "leave": len(eyes) + 1})
                eyes += [{"at": enter}, {"at": leave}]
            bp["eyes"] = eyes
            info["windows"] = windows
            continue
        if mode == "side":
            diverts, merges = list(bp.get("diverts") or []), list(bp.get("merges") or [])
            for st, at, length in spans:
                name = st["name"]
                stop, take, leave = f"{name}/stop", f"{name}/take", f"{name}/leave"
                resources.append({"name": stop, "capacity": 1, "discipline": "FIFO"})
                diverts.append({"at": at, "condition": f'IDLE("{stop}") > 0',
                                "side": _side(on_of_original(layout, name))})
                merges.append({"at": round(at + length, decimals), "from": leave})
                where = {k: st[k] for k in ("position", "layout_position") if k in st}
                new_blocks += [{"name": take, "type": "SEIZE", **where,
                                "params": {"resource_name": stop}},
                               {"name": leave, "type": "RELEASE", **where,
                                "params": {"resource_name": stop}}]
                # the belt's diverts take its links after the end's, in order (link k + 1)
                new_links += [{"source": belt_name, "target": take},
                              {"source": take, "target": name},
                              {"source": name, "target": leave},
                              {"source": leave, "target": belt_name}]
            bp["diverts"], bp["merges"] = diverts, merges
            continue
        # stop_belt (D1861, D1865): sections cut where the held item's front stands, at the
        # station's end, so the next section starts under the held item and nothing jumps.
        cuts = [0.0] + [at + length for _st, at, length in spans] + [total]
        names = [f"{belt_name}/{k + 1}" for k in range(len(spans) + 1)]
        info["sections"] = names
        parent_eyes = bp.get("eyes") or []
        for k, name in enumerate(names):
            a, b = cuts[k], cuts[k + 1]
            last = k == len(names) - 1
            params = {key: value for key, value in bp.items()
                      if key not in ("length", "path", "stops", "eyes", "exit_resource",
                                     "accumulating")}
            # Nothing moves while a station holds an item, so nothing packs behind it (D1865).
            params["accumulating"] = False
            if bp.get("path"):
                params["path"] = _cut_path(bp["path"], a, b, decimals)
            else:
                params["length"] = round(b - a, decimals)
            for key in ("stops", "eyes"):
                rows = [{**row, "at": round(row["at"] - a, decimals)} for row in bp.get(key) or []
                        if _within(_number(row.get("at")), a, b, last)]
                if rows:
                    params[key] = rows
            exit_resource = bp.get("exit_resource") if last else f"{spans[k][0]['name']}/stop"
            if exit_resource:
                params["exit_resource"] = exit_resource
            section = {key: value for key, value in belt.items()
                       if key not in ("name", "params", "layout_position", "layout_rotation")}
            section.update(name=name, params=params)
            section[SECTION_KEY] = {
                "belt": belt_name, "offset": a * factor, "last": last,
                "eyes": [i for i, row in enumerate(parent_eyes)
                         if _within(_number(row.get("at")), a, b, last)]}
            if belt.get("layout_position") is not None:
                x, y, h = _place_at(belt, a if bp.get("path") else (a + b) / 2.0, units)
                section["layout_position"] = [x, y]
                section["layout_rotation"] = h if bp.get("path") else belt.get("layout_rotation", 0.0)
            new_blocks.append(section)
        for k, (st, _at, _length) in enumerate(spans):
            stop, leave = f"{st['name']}/stop", f"{st['name']}/leave"
            resources.append({"name": stop, "capacity": 1, "discipline": "FIFO"})
            new_blocks.append({"name": leave, "type": "RELEASE",
                               **{key: st[key] for key in ("position", "layout_position") if key in st},
                               "params": {"resource_name": stop}})
            new_links += [{"source": names[k], "target": st["name"]},
                          {"source": st["name"], "target": leave},
                          {"source": leave, "target": names[k + 1]}]
        replaced[belt_name] = (names[0], names[-1])
    rewired = []
    for link in out.get("links") or []:
        link = dict(link)
        if link.get("target") in replaced:
            link["target"] = replaced[link["target"]][0]
        if link.get("source") in replaced:
            link["source"] = replaced[link["source"]][1]
        rewired.append(link)
    out["links"] = rewired + new_links
    out["blocks"] = [b for b in blocks if b.get("name") not in replaced] + new_blocks
    return out


def on_of_original(layout: dict, name: str) -> dict:
    block = next(b for b in layout.get("blocks") or [] if isinstance(b, dict) and b.get("name") == name)
    return on_of(block)


# -- the run's wiring --------------------------------------------------------------------
def wire(layout: dict, block_map: dict) -> None:
    """Once every block is linked: a pass station's window eyes call its BATCH (D1864), and a
    stop_belt belt stands whole while a station holds an item (D1865)."""
    for belt_name, info in (layout.get(FLAT_KEY) or {}).items():
        if info["mode"] == "pass":
            belt = block_map.get(belt_name)
            for window in info.get("windows") or []:
                _wire_window(belt, block_map[window["station"]], window["enter"],
                             window["leave"])
        elif info["mode"] == "stop_belt":
            sections = [block_map[n] for n in info["sections"]]
            for k, station in enumerate(info["stations"]):
                _hold_on(sections[k], sections)
                _restart_on(block_map[f"{station}/leave"], sections, k)


def _hold_on(section, sections) -> None:
    """*section* stops every section as it hands an item to its station (a section hands on
    only to its station, so every forward of it is one)."""
    forward = section.forward

    def holding_forward(entity, index=0):
        for each in sections:
            each._hold(+1)
        return forward(entity, index)
    section.forward = holding_forward


def _restart_on(leave, sections, k: int) -> None:
    """The RELEASE after station *k* restarts the belt as it lets the item go; the section
    before the station stays stopped until the item is on the section after it, so nothing
    reaches the station's place while the item still stands there (a full next section)."""
    forward, after, before = leave.forward, sections[k + 1], sections[k]
    waiting: set = set()

    def restarting_forward(entity, index=0):
        for each in sections:
            if each is not before:
                each._hold(-1)
        waiting.add(entity.id)
        return forward(entity, index)

    on_belt = after._on_belt

    def boarding(entity, *args, **kwargs):
        if entity.id in waiting:
            waiting.discard(entity.id)
            before._hold(-1)
        return on_belt(entity, *args, **kwargs)
    leave.forward = restarting_forward
    after._on_belt = boarding


def _wire_window(belt, batch, enter: int, leave: int) -> None:
    """The belt's eyes *enter* and *leave* open and close *batch*'s window for each carrier."""
    gone: dict = {}
    hooks = belt._eye_hooks

    def opened(entity):
        if entity.e_type == batch.carrier_type and entity.id not in gone:
            gone[entity.id] = event = belt.env.event()
            batch.take_passing(entity, event)

    def closed(entity):
        event = gone.pop(entity.id, None)
        if event is not None and not event.triggered:
            event.succeed()
    hooks[enter] = opened
    hooks[leave] = closed


# -- editing (D1868) ---------------------------------------------------------------------
def snap(layout: dict, name: str, point, tolerance_m: float) -> dict | None:
    """The `on` that puts block *name* on the belt nearest the floor *point* (x, y metres),
    when a belt's centre line passes within *tolerance_m* of it: `at` so the station's centre
    is the point's projection, rounded as `conveyor_path.round_length` rounds, the block's
    own length and mode if it sits on a belt already, else the default length; None when no
    belt is near, the block cannot be a station, or the belt is too short for it."""
    blocks = {b.get("name"): b for b in layout.get("blocks") or [] if isinstance(b, dict)}
    block = blocks.get(name)
    if block is None or str(block.get("type", "")).upper() not in STATION_TYPES:
        return None
    if str(block.get("type")).upper() == "BATCH" and not str(
            (block.get("params") or {}).get("carrier_type") or "").strip():
        return None
    units = _units(layout)
    best = None
    for belt in blocks.values():
        if str(belt.get("type", "")).upper() != "CONVEYOR" or belt.get("layout_position") is None:
            continue
        total = belt_length(belt)
        if total is None:
            continue
        try:
            factor = _factor(belt.get("params") or {}, units)
        except (ValueError, TypeError, KeyError):
            continue
        steps = max(int(total * factor / 0.01), 1)        # 1 cm along the belt
        for k in range(steps + 1):
            s = total * k / steps
            x, y, _h = _place_at(belt, s, units)
            d = math.hypot(x - point[0], y - point[1])
            if d <= tolerance_m and (best is None or d < best[0]):
                best = (d, belt, s, factor)
    if best is None:
        return None
    _d, belt, s, factor = best
    own = on_of(block) or {}
    keep = own if own.get("belt") == belt.get("name") else {}
    length = _number(keep.get("length")) or _number(own.get("length")) or default_length(belt)
    total = belt_length(belt)
    if length >= total:
        return None
    step = 10.0 ** -conveyor_path.length_decimals(factor)
    at = conveyor_path.round_length(min(max(s - length / 2.0, step), total - length - step), factor)
    out = {"belt": belt["name"], "at": at, "length": length}
    for key in ("mode", "side"):
        if key in own:
            out[key] = own[key]
    return out


def last_end(layout: dict, belt: str) -> tuple[float, str]:
    """The furthest station end on *belt*, in its unit, and the station's name ((0, "") with
    none): a belt's end cannot come before it."""
    best = (0.0, "")
    by_name = {b.get("name"): b for b in layout.get("blocks") or [] if isinstance(b, dict)}
    for block in stations_on(layout, belt):
        at, length = span(on_of(block), by_name.get(belt) or {})
        if at is not None and length is not None and at + length > best[0]:
            best = (at + length, block.get("name", ""))
    return best
