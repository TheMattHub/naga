"""Chart cards without Qt (D1881, D1884): what a model can pin, the default cards, one
card's data cut from a run's frames, and a card drawn at a replay time as SVG or text.

The editor's floating cards and the agent tools (`list_chart_cards`, `view_chart`) both
read through here, so a card looks the same to a person and to an assistant.

The replayed run is the first replication, the rows with `Run == Run.min()` (the rule of
`window_playback._load_dashboard_frame`): the trace belongs to that run, so a chart that
followed another one would disagree with what moves on the canvas.

The results frames are pandas DataFrames, so they are read with DataFrame methods (a
boolean mask, one groupby); everything after that is plain lists.
"""
from __future__ import annotations

import math

from nagasim.core.schema.shape import checked_chart_cards
from nagasim.core.sections import capabilities
from nagasim.svgcharts import LIGHT_PALETTE, fmt_tick, gantt, line_chart, sankey, split_at

__all__ = ["pinnable", "default_cards", "stale", "card_data", "card_title", "first_run", "agent_series",
           "split_at", "flow_rows", "FlowTally", "flow_subtitle", "card_svg", "card_text",
           "CARD_STACK_STEP"]

# The default cards stack down the right-hand edge: a card is 180 high, plus a gap.
CARD_STACK_STEP = 180 + 8
_TREND_SPAN = 0.10      # "rising or falling" is judged over this share of the run before t


def _names(layout: dict, section: str) -> list[str]:
    return [str(r["name"]) for r in layout.get(section) or []
            if isinstance(r, dict) and r.get("name")]


def _widgets(layout: dict) -> list[str]:
    widgets = (layout.get("dashboard") or {}).get("widgets") or []
    return [str(w["name"]) for w in widgets if isinstance(w, dict) and w.get("name")]


def _series_names(results: dict | None) -> list[str]:
    frame = (results or {}).get("timeseries")
    if frame is None or frame.empty:
        return []
    return [str(s) for s in frame["Series"].drop_duplicates()]


def card_title(card: dict) -> str:
    """A card's display title: its own `title` when it has one, else made from its source and
    series. A card with several series is titled by their names joined (the editor's cards, the
    Results window's and Stock and flow tab's card bodies and the agent tools all use this)."""
    if card.get("title"):
        return str(card["title"])
    source, series = card.get("source"), [str(s) for s in card.get("series") or []]
    if source == "sd":
        return ", ".join(bare + (" (auxiliary)" if kind == "aux" else "")
                         for kind, _, bare in (s.partition("/") for s in series))
    if source == "agents":
        return f"{', '.join(series) or 'Agents'} over time"
    if source == "schedule":
        return "Schedule"
    if source == "material_flow":
        return "Material flow"
    return ", ".join(series) or "Time series"


def _card(source: str, series: list[str]) -> dict:
    return {"source": source, "series": series,
            "title": card_title({"source": source, "series": series})}


def _filled(cards: list[dict]) -> list[dict]:
    """*cards* with the schema's defaults filled and the display title kept."""
    return [{**c, "title": raw["title"]}
            for c, raw in zip(checked_chart_cards(cards), cards)]


def pinnable(layout: dict, results: dict | None) -> list[dict]:
    """Every card the model can pin, filled, each with a display `title`
    (`checked_chart_cards` drops it, so a listed card can be pinned as it is)."""
    cards = [_card("sd", [f"level/{n}"]) for n in _names(layout, "levels")]
    cards += [_card("sd", [f"aux/{n}"]) for n in _names(layout, "auxiliaries")]
    cards += [_card("agents", [n]) for n in _names(layout, "populations")]
    cards += [_card("dashboard", [n]) for n in _widgets(layout)]
    schedule = (results or {}).get("schedule_log")
    if schedule is not None and not schedule.empty:
        cards.append(_card("schedule", []))
    if "process" in capabilities(layout):
        cards.append(_card("material_flow", []))
    # Levels, auxiliaries and agent states are listed once, as their own sd/agents cards.
    cards += [_card("timeseries", [s]) for s in _series_names(results)
              if not s.startswith(("level/", "aux/", "agents/"))]
    return _filled(cards)


def default_cards(layout: dict, results: dict | None) -> list[dict]:
    """The cards an SD or agent-based model opens with (D1884): none when it has process
    blocks (tokens move there), up to three levels, up to three populations, or two
    levels and one population. *results* is not read: whether anything was recorded is
    the caller's question, answered by bringing the Results window forward."""
    if "process" in capabilities(layout):
        return []
    levels, pops = _names(layout, "levels"), _names(layout, "populations")
    if levels and pops:
        picked = [_card("sd", [f"level/{n}"]) for n in levels[:2]] + [_card("agents", [pops[0]])]
    elif levels:
        picked = [_card("sd", [f"level/{n}"]) for n in levels[:3]]
    else:
        picked = [_card("agents", [n]) for n in pops[:3]]
    for i, card in enumerate(picked):
        card["offset"] = [16, 16 + i * CARD_STACK_STEP]
    return [{**c, "title": raw["title"]}
            for c, raw in zip(checked_chart_cards(picked), picked)]


def stale(layout: dict, results: dict | None, cards: list) -> list[int]:
    """Indices of *cards* whose source or series no longer exists. A `timeseries` card is
    stale only when results are given and lack its series: with no run yet, it is just
    not drawable, not wrong."""
    levels, auxes = set(_names(layout, "levels")), set(_names(layout, "auxiliaries"))
    pops, widgets = set(_names(layout, "populations")), set(_widgets(layout))
    recorded = set(_series_names(results)) if results is not None else None
    out = []
    for i, card in enumerate(cards):
        source, series = card.get("source"), card.get("series") or []
        if source == "sd":
            known = {"level": levels, "aux": auxes}
            gone = any(s.partition("/")[2] not in known.get(s.partition("/")[0], ())
                       for s in series)
        elif source == "agents":
            gone = any(s not in pops for s in series)
        elif source == "dashboard":
            gone = any(s not in widgets for s in series)
        elif source == "timeseries":
            gone = recorded is not None and any(s not in recorded for s in series)
        else:
            gone = False
        if gone:
            out.append(i)
    return out


def agent_series(name: str) -> tuple[str, str] | None:
    """(population, state) of a recorded `agents/<population>/<state>` series, or None for any
    other series. A population inside a submodel instance is recorded as
    `agents/<instance>/<population>/<state>` (agents_sir_agents); it is given by its bare name,
    as the layout and a card name it, as a level is."""
    if not name.startswith("agents/"):
        return None
    path, _, state = name.removeprefix("agents/").rpartition("/")
    return path.rpartition("/")[2], state


def first_run(frame):
    """The rows of the replayed run, the first replication (`Run == Run.min()`)."""
    return frame[frame["Run"] == frame["Run"].min()]


def _lines_of(frame, wanted) -> dict[str, tuple[list, list]]:
    """`{series: (times, values)}` for the series *wanted* accepts, in time order, first run."""
    if frame is None or frame.empty:
        return {}
    sub = first_run(frame).sort_values("Time", kind="stable")
    out = {}
    for name, rows in sub.groupby("Series", sort=False):
        label = wanted(str(name))
        if label is not None:
            out[label] = ([float(t) for t in rows["Time"]], [float(v) for v in rows["Value"]])
    return out


def _faint(results: dict, names) -> dict[str, tuple[list, list, list]]:
    """The mean over replications behind each series, and its confidence band. Empty with
    one replication: the mean would lie exactly under the line."""
    frame = results.get("timeseries")
    if frame is None or frame.empty or frame["Run"].nunique() < 2:
        return {}
    means = results.get("timeseries_mean")
    if means is None:
        from nagasim.core.outputs import timeseries_mean     # the one place pandas math lives
        means = timeseries_mean(results)
    out = {}
    for name in names:
        rows = means[means["Series"] == name].sort_values("Time", kind="stable")
        if rows.empty:
            continue
        xs = [float(t) for t in rows["Time"]]
        out[f"{name} (band)"] = (xs, [float(v) for v in rows["LB"]], [float(v) for v in rows["UB"]])
        mean = [float(v) for v in rows["Mean"]]
        out[f"{name} (mean)"] = (xs, mean, mean)
    return out


def _is_flow(e) -> bool:
    # The raw trace's events, not a player's level-attributed ones: blocks are named by path
    # (`station_2/machine`), as `material_flow_summary` names them, so a card counts the same
    # rows whichever submodel is open. The test is `Timeline`'s own for a move.
    return e.kind == "entity_moved" and bool(e.target) and e.target != e.block


def _rows(counts: dict) -> list[tuple[str, str, int]]:
    return [(a, b, n) for (a, b), n in sorted(counts.items())]


def flow_rows(events, t: float) -> list[tuple[str, str, int]]:
    """Counts of `entity_moved` events between two blocks with `e.t <= t`, as sorted
    `(block, target, count)`."""
    counts: dict[tuple[str, str], int] = {}
    for e in events or ():
        if e.t <= t and _is_flow(e):
            key = (str(e.block), str(e.target))
            counts[key] = counts.get(key, 0) + 1
    return _rows(counts)


class FlowTally:
    """`flow_rows(events, t)` for a replay clock over time-sorted *events* (a trace's, sorted):
    a step forward counts only the events since the last call, a seek back counts again
    from the start, so a frame of a playing replay costs a few events, not the trace."""

    def __init__(self, events):
        self.events = events
        self._start()

    def _start(self) -> None:
        self._next, self._t, self._counts = 0, -math.inf, {}

    def at(self, t: float) -> list[tuple[str, str, int]]:
        if t < self._t:
            self._start()
        events, counts = self.events, self._counts
        while self._next < len(events) and events[self._next].t <= t:
            e = events[self._next]
            if _is_flow(e):
                key = (str(e.block), str(e.target))
                counts[key] = counts.get(key, 0) + 1
            self._next += 1
        self._t = t
        return _rows(counts)


def card_data(card: dict, results: dict, events=None, t_end=None) -> dict:
    """One card's data. `kind` is `lines`, `gantt`, `sankey` or `widget`.

    - `lines`: `{name: (times, values)}` of the first run. `timeseries` and `sd` name a line
      by its series; `agents` by its state (`population/state` with several populations).
    - `faint`: `timeseries` cards only, see `_faint`: per series a `"<name> (band)"` entry
      `(times, LB, UB)` and a `"<name> (mean)"` entry `(times, mean, mean)`; `svgcharts.line_chart`
      draws the second as a faint line because its two bounds are equal.
    - `rows`: gantt rows (the `schedule_log` dicts) or the sankey's `(From, To, count)` over the
      whole trace; `flow_rows(events, t)` cuts them.
    - `truncated_at`: *t_end*, the time a cut trace stops, for `material_flow`; else None.
    """
    source, series = card["source"], list(card.get("series") or [])
    out = {"kind": "lines", "lines": {}, "faint": {}, "rows": [], "truncated_at": None}
    if source in ("timeseries", "sd"):
        frame = results.get("timeseries")
        def named(s: str):
            if s in series:
                return s
            # A level inside a submodel instance is recorded as `level/<instance>/<name>`
            # (sd_sir: `level/sir_1/SD Infected`) while the layout lists it as `<name>`.
            kind, _, rest = s.partition("/")
            _, sep, bare = rest.rpartition("/")
            return s if source == "sd" and sep and f"{kind}/{bare}" in series else None
        out["lines"] = _lines_of(frame, named)
        if source == "timeseries":
            out["faint"] = _faint(results, out["lines"])
    elif source == "agents":
        def state_of(s: str):
            pop, state = agent_series(s) or (None, None)
            if pop not in series:
                return None
            return f"{pop}/{state}" if len(series) > 1 else state
        out["lines"] = _lines_of(results.get("timeseries"), state_of)
    elif source == "dashboard":
        frame = results.get("dashboard")
        if frame is not None and not frame.empty:
            frame = frame[frame["Widget"].astype(str) == series[0]]
        out["kind"] = "widget"
        out["lines"] = _lines_of(frame, str)
    elif source == "schedule":
        frame = results.get("schedule_log")
        rows = first_run(frame).to_dict("records") if frame is not None and not frame.empty else []
        out["kind"] = "gantt"
        out["rows"] = [r for r in rows if all(
            isinstance(r.get(k), (int, float)) and math.isfinite(r[k]) for k in ("Start", "End"))]
    elif source == "material_flow":
        out["kind"] = "sankey"
        out["rows"] = flow_rows(events, math.inf)
        out["truncated_at"] = t_end
    else:
        raise ValueError(f"unknown chart source {source!r}")
    return out


def _common_axis(lines: dict) -> tuple[list[float], dict[str, list[float]]]:
    """One x list for `line_chart`. Series are sampled on one grid, so normally the first
    series' times; a series on another grid is lined up with NaN gaps."""
    grids = [xs for xs, _ in lines.values()]
    if not grids:
        return [], {}
    if all(g == grids[0] for g in grids):
        return grids[0], {k: ys for k, (_, ys) in lines.items()}
    axis = sorted({x for g in grids for x in g})
    return axis, {k: [dict(zip(xs, ys)).get(x, math.nan) for x in axis]
                  for k, (xs, ys) in lines.items()}


def card_svg(card: dict, results: dict, t: float | None = None, events=None, palette=None,
             t_end=None) -> str:
    """The card at replay time *t* as an SVG string: colour up to *t*, muted after, a time
    line. *t* None draws the whole run with no time line (no trace to replay).
    *t_end* is where a cut trace stops (the material flow's subtitle says so)."""
    title = card_title(card)
    data = card_data(card, results, events, t_end)
    if data["kind"] == "gantt":
        return gantt(data["rows"], by="resource", title=title, palette=palette or LIGHT_PALETTE,
                     upto=t)
    if data["kind"] == "sankey":
        return sankey(flow_rows(events, math.inf if t is None else t), title,
                      palette=palette or LIGHT_PALETTE, subtitle=flow_subtitle(data["truncated_at"]))
    axis, series = _common_axis(data["lines"])
    return line_chart(title, axis, series, "Time", "", upto=t, faint=data["faint"] or None,
                      palette=palette)


def flow_subtitle(t_end) -> str:
    """The material flow's subtitle: its counts come from the trace, so they start at time 0
    (not the warm-up) and stop where a cut trace stops."""
    return "replayed run, from time 0" + (
        f" (trace cut at {fmt_tick(t_end)})" if t_end is not None else "")


def _at(xs: list[float], ys: list[float], t: float) -> float:
    if t <= xs[0]:
        return ys[0]
    if t >= xs[-1]:
        return ys[-1]
    px, py, _fx, _fy = split_at(xs, ys, t)
    return py[-1]


def _say(v: float) -> str:
    return f"{v:g}"


def _line_text(name: str, xs: list[float], ys: list[float], t: float | None) -> str:
    finite = [v for v in ys if math.isfinite(v)]
    if not xs or not finite:
        return f"{name}: no data"
    at = xs[-1] if t is None else t
    now = _at(xs, ys, at)
    before = _at(xs, ys, at - _TREND_SPAN * (xs[-1] - xs[0]))
    lo, hi = min(finite), max(finite)
    flat = abs(now - before) <= 0.01 * (hi - lo)       # 1% of the range is noise, not a trend
    trend = "flat" if flat else "rising" if now > before else "falling"
    return (f"{name}: {_say(now)} at {_say(at)} ({_say(lo)} .. {_say(hi)} over the run; "
            f"{trend} over the last {_TREND_SPAN:.0%} before {_say(at)})")


def card_text(card: dict, results: dict, t: float | None = None, events=None,
              t_end=None) -> str:
    """The card read as text: one line per series with its value at *t*, its range over the
    run and its recent trend; for a Gantt the bars active at *t*; for a sankey the rows up to *t*."""
    data = card_data(card, results, events, t_end)
    if data["kind"] == "gantt":
        at = math.inf if t is None else t
        bars = [r for r in data["rows"] if t is None or r["Start"] <= at < r["End"]]
        lines = [f"{r['Resource']}: order {r.get('Order')} ({_say(r['Start'])} .. {_say(r['End'])})"
                 for r in bars]
        return "\n".join(lines) or "no bar active" + ("" if t is None else f" at {_say(t)}")
    if data["kind"] == "sankey":
        rows = flow_rows(events, math.inf if t is None else t)
        lines = [f"{a} -> {b}: {n}" for a, b, n in rows]
        return "\n".join([flow_subtitle(data["truncated_at"])] + (lines or ["no moves yet"]))
    return "\n".join(_line_text(name, xs, ys, t) for name, (xs, ys) in data["lines"].items()
                     ) or "no data"
