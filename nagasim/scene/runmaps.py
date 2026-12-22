"""The per-load maps a recorded run is drawn with: entity styles, fleet records and level fills.

The 2D player (`animation.TracePlayer`) and the 3D page's sampler (`frames3d.ViewSampler`) both
call these, so the page colours and fills a run as the editor does (plan P2a, Task 2). No Qt.
"""
from __future__ import annotations

import bisect

import nagasim.settings.color_palette as cp
from nagasim.scene import item3d
from nagasim.scene.provider import provider

__all__ = ["counts_at", "entity_color", "entity_style", "entity_styles", "fleet_record", "level_fills",
           "series_values"]


def entity_color(value) -> str:
    """An Entities-table colour as "#rrggbb": a palette name, else the hex `set_entity_types`
    and the bundled conveyor line write (#2050: read as a name only, it drew black). The 3D
    view hands this string to its material as is, so it stays hex, never a Qt colour. One rule
    for every view: `color_palette.resolve` (a name that is none draws grey, #2107)."""
    return cp.resolve(value)


def entity_styles(entities) -> dict[str, tuple]:
    """{TYPE: (shape, colour, icon, graphic)} of a document's Entities table."""
    return {str(row.get("name", "")).upper():
            (str(row.get("shape", "circle")).lower(),
             entity_color(row.get("color")),
             str(row.get("icon", "")), str(row.get("graphic", "")))
            for row in entities}


def entity_style(styles: dict, e_type, forms, *, carton: bool = True) -> tuple:
    """(shape, colour, icon, graphic) of *e_type* in *styles* (`entity_styles`). A type with no
    row is a black circle, or plain cardboard when its form (*forms*, `itemforms.item_forms`) is
    a carton and *carton* holds (final review I5; a film passes False, it is frozen, D962)."""
    key = str(e_type).upper()
    found = styles.get(key)
    if found is None:
        cardboard = carton and forms.form(key) == "carton"
        found = ("circle", item3d.CARTON_COLOR if cardboard else cp.BLACK, "", "")
    return found


def fleet_record(fleets, fleet: str) -> dict:
    """The fleet record behind a flattened fleet name: `zone/Log Forklifts`
    is the document's `Log Forklifts` cloned per instance (D70)."""
    by_name = {str(f.get("name", "")): f for f in fleets}
    name = fleet
    while name:
        if name in by_name:
            return by_name[name]
        name = name.split("/", 1)[1] if "/" in name else ""
    return {}


def crane_fleets(document, state: dict) -> frozenset:
    """The flattened names of the stacker-crane fleets (`motion` "crane") with a unit in *state*:
    the one place every frame builder (the view, the page, USD and films) reads them from (#2360)."""
    return frozenset(f for f, _unit in (state.get("movers") or {})
                     if fleet_record(document.fleets, f).get("motion") == "crane")


def level_fills(document) -> dict:
    """{flattened level name -> (instance block, its fill record)} for every
    asset instance whose graphics nominate a `fill_source`.

    `<instance>/Nrg Battery` is what the trace calls the level, so a frame
    costs one dict lookup per recorded level."""
    out = {}
    for name, block in document.blocks.items():
        if block.type != "SUBMODEL":
            continue
        info = provider().level_fill(document, name)
        if info is not None:
            out[info["level"]] = (name, info)
    return out


def counts_at(times: dict, t: float) -> dict:
    """{key: how many of its *times* (sorted) are at or before *t*}."""
    return {key: bisect.bisect_right(at, t) for key, at in times.items()}


def series_values(series: dict, t: float) -> dict[str, float]:
    """{name: latest value at or before *t*} of a run's recorded *series* ({name: (times,
    values)}, the counters' `@<id>` rows); a NaN sample reads as no value. The engine's tape
    keeps its own copy (`nagasim` imports nothing of the product)."""
    out = {}
    for name, (times, values) in (series or {}).items():
        i = bisect.bisect_right(times, t) - 1
        if i >= 0 and values[i] == values[i]:
            out[name] = float(values[i])
    return out
