"""The bundled coil yard sets both layout sections, `cranes` and `stockpiles` (M4, D2067): it
validates, runs headless, and its trace gives the crane lifts and the pile landings they draw."""
from pathlib import Path

import nagasim
from nagasim import api
from nagasim.core import cranes, schema, stockpiles
from nagasim.core.trace import TraceRecorder

PATH = Path(nagasim.__file__).parent / "models" / "coil_yard_cranes.json"


def test_the_coil_yard_sets_cranes_and_stockpiles_and_validates():
    layout = schema.load_layout(PATH)
    assert layout["cranes"] and layout["stockpiles"]["areas"]
    assert not [p for p in schema.validate_model_structured(layout) if p.severity == "error"]
    blocks = {b["name"] for b in layout["blocks"]}
    assert set(layout["cranes"][0]["serves"]) <= blocks
    assert {a["block"] for a in layout["stockpiles"]["areas"]} <= blocks


def test_the_coil_yard_runs_and_the_trace_gives_lifts_and_piles():
    layout = schema.load_layout(PATH)
    trace = TraceRecorder()
    results = api.run_model(layout, replications=1, trace=trace)
    assert results.kpi("system/Total Entities Completed") > 100
    section = layout["stockpiles"]
    lifts = cranes.lifts(trace.events, layout["cranes"])["Gantry crane"]
    assert len(lifts) > 100 and {lf.dst for lf in lifts} == {"Hot coil store", "Cold coil store"}
    # every coil created has a pile key, so none falls on the area's last pile by default
    created = [e for e in trace.events if e.kind == "entity_created" and e.block == section["source"]]
    assert len(stockpiles.pile_keys(trace.events, section)) == len(created)
    landed = stockpiles.landings(trace.events, [a["block"] for a in section["areas"]])
    assert all(landed[a["block"]] for a in section["areas"])
