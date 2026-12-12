"""list_chart_cards and view_chart: the chart cards a model shows beside its canvas, for an
agent that cannot see the editor (D1885). The drawing is `nagasim.chartcards`, the same code
the editor's cards use."""
from __future__ import annotations

from nagasim.chartcards import card_data, card_svg, card_text, default_cards, pinnable, stale

from .core import (CHARTS_HINT, ToolError, _checked_cards, _document_args, _results_of,
                   not_recorded_error, tool, workspace)

_document_args("list_chart_cards", model="Workspace model name.")
_document_args("view_chart", model="Workspace model name.", card="A card or its index.",
               t="Time to read at (clamped to the run's end); omit for the whole run.",
               format="text (default) or svg.")


def _shown(ws, model: str):
    """The model's layout, the cards it shows (the defaults until the first set_view) and
    whether those are the defaults."""
    doc = ws.document(model)
    layout = doc.to_layout()
    charts = (doc.view or {}).get("charts")
    cards = default_cards(layout, ws.results.get(model)) if charts is None else charts
    return layout, cards, charts is None


@tool(read_only=True, reads_frames=("timeseries",), returns={"cards": list, "auto": bool, "pinnable": list, "stale": list, "note": str})
def list_chart_cards(model: str) -> dict:
    """List the model's chart cards and what it could pin.

    A card is {"source": sd|agents|timeseries|dashboard|schedule|material_flow, "series": [...],
    "corner": ..., "offset": [x, y] pixels from that canvas corner, "size": [w, h]}.
    set_view(charts=...) replaces the list; view_chart shows what a card draws.
    """
    ws = workspace()
    layout, cards, auto = _shown(ws, model)
    results = ws.results.get(model)
    frame = (results or {}).get("timeseries")
    note = ""
    if results is None:
        note = "no time series yet: run_model, then list again for the recorded series"
    elif frame is None:
        # A run below log_level series: say so, so the agent does not take it for a model with none.
        missing = not_recorded_error(results, "timeseries")
        note = missing.message if missing else "the run recorded no time series"
    return {"cards": cards, "auto": auto, "pinnable": pinnable(layout, results),
            "stale": stale(layout, results, cards), "note": note}


def _end_of(data: dict, results: dict) -> float | None:
    """Where the run's data stops: the card's own last time, else the recorded series'."""
    if data["kind"] == "gantt":
        ends = [r["End"] for r in data["rows"]]
    else:
        ends = [xs[-1] for xs, _ in data["lines"].values() if xs]
    frame = results.get("timeseries")
    if not ends and frame is not None and not frame.empty:
        ends = [float(frame["Time"].max())]
    return max(ends) if ends else None


@tool(read_only=True, reads_frames=("timeseries", "dashboard"), returns={"model": str, "format": str, "text": str, "svg": str,
                               "t": float, "end": float})
def view_chart(model: str, card: dict | int, t: float | None = None, format: str = "text") -> dict:
    """Read a chart card at time t of the last run: text (value, range, trend per series) or svg."""
    if format not in ("text", "svg"):
        raise ToolError("E_BAD_ARGUMENT", f"format must be text or svg, not {format!r}",
                        "send text or svg")
    ws = workspace()
    layout, cards, _ = _shown(ws, model)
    if isinstance(card, int) and not isinstance(card, bool):
        if not 0 <= card < len(cards):
            raise ToolError("E_VIEW", f"no card {card}: the model shows {len(cards)}", CHARTS_HINT)
        card = cards[card]
    else:
        card = _checked_cards(layout, [card])[0]
    results = _results_of(model)       # E_NO_RESULTS, hint "call run_model first"
    frame = {"sd": "timeseries", "agents": "timeseries", "timeseries": "timeseries",
             "dashboard": "dashboard"}.get(card["source"])
    if frame is not None and results.get(frame) is None and (
            missing := not_recorded_error(results, frame)) is not None:
        raise missing
    # No tool keeps a run's trace (run_model reads results only), so the material flow
    # cannot be counted here; the editor draws it from the trace it recorded.
    if card["source"] == "material_flow":
        return {"model": model, "format": format, "t": t, "end": None,
                format: "the material flow needs a recorded trace; open the run in the editor"
                if format == "text" else ""}
    end = _end_of(card_data(card, results), results)
    if t is not None and end is not None:
        t = min(float(t), end)
    out = {"model": model, "format": format, "t": t, "end": end}
    if format == "svg":
        out["svg"] = card_svg(card, results, t)
    else:
        out["text"] = card_text(card, results, t)
    return out
