"""Plates (test plant library item 7, D1986-D1988): a per-area count of fixtures. An item that
joins an area of a LOT_DISPATCH whose row names `plates` is plated there (it takes a plate, then
`plate_by` for `plate_time`) before it can join a lot; it keeps its plate when it comes back to
the block (a recycle) and gives it up at a RELEASE of the plate pool (unplate). `plate_limit`
makes the pool's capacity the area's limit. Expected values are worked out by hand in each
docstring; every run is 100 long."""
import copy
import math

import pytest

from nagasim.api import run_model
from nagasim.core.blocks import lotdispatch

from conftest import block, chain, create, decide, dispose, layout, problem_codes, resource_record


def _arrivals(n, e_type="A", start=0.0, name="in"):
    return create(name, e_type=e_type, max_arrivals=n, start_time=start,
                  distribution="Constant", dist_params={"value": 1000.0},
                  entities_per_arrival=n)


def _tag(name, phase):
    return block(name, "ASSIGN", {"assignments": [{"target": "entity.phase",
                                                   "expr": f'"{phase}"'},
                                                  {"target": "entity.tries", "expr": "0"}]})


def _plant(params, sources, resources, sets, recycle=False):
    """Each (source, phase) through its tag to LOT_DISPATCH; per area: test (lot_time) ->
    RELEASE of the station set -> SEPARATE -> [count a try; the first goes back to the block
    holding its plate] -> RELEASE of the area's plates (unplate) -> DISPOSE."""
    blocks, links = [], []
    disp = block("lots", "LOT_DISPATCH", params)
    for k, (source, phase) in enumerate(sources):
        tag = _tag(f"tag{k}", phase)
        blocks += [source, tag]
        links += chain(source, tag) + [{"source": tag["name"], "target": "lots"}]
    blocks.append(disp)
    for k, area in enumerate(params["areas"]):
        test = block(f"test{k}", "PROCESS", {"action": "Delay", "distribution": "CustomExpression",
                                             "dist_params": {"expression": "entity.lot_time"}})
        rel = block(f"rel{k}", "RELEASE", {"resource_name": area["stations"],
                                           "distribution": "Constant",
                                           "dist_params": {"value": 0.0}})
        sep = block(f"sep{k}", "SEPARATE", {})
        unplate = block(f"unplate{k}", "RELEASE", {"resource_name": area.get("plates", "none"),
                                                   "distribution": "Constant",
                                                   "dist_params": {"value": 0.0}})
        out = dispose(f"out{k}")
        links.append({"source": "lots", "target": f"test{k}"})
        if recycle:
            count = block(f"count{k}", "ASSIGN", {"assignments": [
                {"target": "entity.tries", "expr": "entity.tries + 1"}]})
            again = decide(f"again{k}", "Condition", conditions=["entity.tries < 2"])
            blocks += [test, rel, sep, count, again, unplate, out]
            links += chain(test, rel, sep, count, again)
            links += [{"source": f"again{k}", "target": "lots"}] + chain(again, unplate, out)
        else:
            blocks += [test, rel, sep, unplate, out]
            links += chain(test, rel, sep, unplate, out)
    return layout(blocks, links, resources=[resource_record(n, c) for n, c in resources],
                  resource_sets=sets,
                  simulation={"time_limit": 100, "warmup": 0, "replications": 1})


def _run(model):
    return run_model(model, replications=1, run_length=100, warmup=0)


def _exits(results, e_type="A"):
    log = results["entity_log"]
    rows = log[(log["Type"].str.upper() == e_type) & log["In Batch"].isna()]
    return sorted(float(t) for t in rows["Exited At"].dropna())


def _plates(results):
    frame = results["plate_summary"]
    return {row["Area"]: row for _, row in frame.iterrows()}


def _seizes(results, name):
    frame = results["resource_summary"]
    return int(dict(zip(frame["Resource"], frame["Total Seizes"]))[name])


BAY = [{"name": "Bay", "members": ["M1", "M2"]}]


def _params(**over):
    base = {"phases": ["P"], "areas": [{"name": "bay", "stations": "Bay", "plates": "Plates"}],
            "variants": [{"phase": "P", "area": "bay", "lot_size": 2, "time": 5.0}],
            "plate_by": "Ops", "plate_time": 1.0}
    return {**base, **over}


def test_an_item_is_plated_by_an_operator_before_it_joins_a_lot():
    """Two A at 0, one operator, plating takes 1: A1 0-1, A2 1-2; only then is the pair a lot,
    on M1 2-7. Both take a plate at 0 (no limit), so 2 plates are in use 0-7: peak 2, average
    2 x 7 / 100 = 0.14, no limit and no use %."""
    model = _plant(_params(), [(_arrivals(2), "P")],
                   [("M1", 1), ("M2", 1), ("Ops", 1), ("Plates", 1)], BAY)
    assert problem_codes(model) == set()
    results = _run(model)
    assert _exits(results) == [7.0, 7.0]
    assert _seizes(results, "Ops") == 2
    row = _plates(results)["bay"]
    assert row["Dispatcher"] == "lots" and row["Peak Plates"] == 2
    assert row["Avg Plates"] == pytest.approx(0.14)
    assert math.isnan(row["Plates"]) and math.isnan(row["Plate Use %"])


def test_with_a_limit_an_item_waits_for_a_free_plate():
    """Four A at 0, plating 1 with no operator, 2 plates and plate_limit: A1, A2 plated 0-1,
    their lot on M1 1-6; A3, A4 wait for the plates the first pair gives back at 6, plated
    6-7, lot 7-12. In use 2 from 0 to 12: average 0.24, use % 0.24 / 2 = 12. Without the limit
    all four are plated 0-1 and both lots run 1-6, peak 4."""
    params = _params(plate_by="", plate_limit=True)
    resources = [("M1", 1), ("M2", 1), ("Plates", 2)]
    results = _run(_plant(params, [(_arrivals(4), "P")], resources, BAY))
    assert _exits(results) == [6.0, 6.0, 12.0, 12.0]
    row = _plates(results)["bay"]
    assert (row["Plates"], row["Peak Plates"]) == (2, 2)
    assert row["Plate Use %"] == pytest.approx(12.0)
    results = _run(_plant({**params, "plate_limit": False}, [(_arrivals(4), "P")], resources,
                          BAY))
    assert _exits(results) == [6.0, 6.0, 6.0, 6.0]
    assert _plates(results)["bay"]["Peak Plates"] == 4


def test_a_recycled_item_keeps_its_plate_and_its_area():
    """Areas bay (M1, Plates1) and bay2 (M2, Plates2) both run P in lots of 2; Q runs only in
    bay, in lots of 3. Two A (phase P) at 0 go to bay (a tie, then sticky), plated by the one
    operator 0-1 and 1-2, lot on M1 2-7. Two B (phase Q) at 1 wait in bay for ever (a lot of
    3), plated 2-3 and 3-4. At 7 the A come back (a recycle): bay holds 2 waiting, bay2 none,
    so a new item would go to bay2; theirs are bay's plates, so they wait in bay, are not
    plated again, and run on M1 7-12, unplated by bay's RELEASE of Plates1 (bay2's would fail).
    Four plating seizes of the operator; bay's peak 4, bay2's 0."""
    params = {"phases": ["P", "Q"],
              "areas": [{"name": "bay", "stations": "Bay", "plates": "Plates1"},
                        {"name": "bay2", "stations": "Bay2", "plates": "Plates2"}],
              "variants": [{"phase": "P", "area": "bay", "lot_size": 2, "time": 5.0},
                           {"phase": "P", "area": "bay2", "lot_size": 2, "time": 5.0},
                           {"phase": "Q", "area": "bay", "lot_size": 3, "time": 5.0}],
              "plate_by": "Ops", "plate_time": 1.0}
    model = _plant(params, [(_arrivals(2), "P"), (_arrivals(2, "B", start=1.0, name="inb"), "Q")],
                   [("M1", 1), ("M2", 1), ("Ops", 1), ("Plates1", 1), ("Plates2", 1)],
                   [{"name": "Bay", "members": ["M1"]}, {"name": "Bay2", "members": ["M2"]}],
                   recycle=True)
    assert problem_codes(model) == set()
    results = _run(model)
    assert _exits(results) == [12.0, 12.0]
    assert _seizes(results, "Ops") == 4
    plates = _plates(results)
    assert (plates["bay"]["Peak Plates"], plates["bay2"]["Peak Plates"]) == (4, 0)


def test_an_item_being_plated_can_still_fill_the_lot():
    """A Release source of 2 A (all started at 0), one operator: A1 is plated at 1 while A2
    waits for the operator in the buffer. Rule (a) must count A2 as one that can still fill
    the lot, so A1 does not run alone at 1; the pair runs 2-7."""
    source = block("in", "CREATE", {"arrival_mode": "Release", "release_rule": "CONWIP",
                                    "release_plan": [{"e_type": "A", "target": 2, "wip_cap": 2}]})
    model = _plant(_params(release_from="in"), [(source, "P")],
                   [("M1", 1), ("M2", 1), ("Ops", 1), ("Plates", 1)], BAY)
    assert _exits(_run(model)) == [7.0, 7.0]


def test_the_plate_count_restarts_at_the_warm_up():
    """As the first test, the pair holds two plates 0-7; from a warm-up of 5 they count 5-7:
    average 2 x 2 / 95, peak 2."""
    model = _plant(_params(), [(_arrivals(2), "P")],
                   [("M1", 1), ("M2", 1), ("Ops", 1), ("Plates", 1)], BAY)
    row = _plates(run_model(model, replications=1, run_length=100, warmup=5))["bay"]
    assert row["Avg Plates"] == pytest.approx(4 / 95, abs=1e-6) and row["Peak Plates"] == 2


def test_no_plate_frame_without_plates():
    params = {k: v for k, v in _params().items() if k not in ("plate_by", "plate_time")}
    params["areas"] = [{"name": "bay", "stations": "Bay"}]
    model = _plant(params, [(_arrivals(2), "P")], [("M1", 1), ("M2", 1)], BAY)
    model["blocks"] = [b for b in model["blocks"] if b["name"] != "unplate0"]
    model["links"] = [k for k in model["links"] if "unplate0" not in (k["source"], k["target"])]
    model["links"].append({"source": "sep0", "target": "out0"})
    results = _run(model)
    assert _exits(results) == [5.0, 5.0] and "plate_summary" not in results


def _codes_at(model):
    from nagasim.core.schema import validate_model_structured
    return {(p.code, p.path.split("/params/")[-1]) for p in validate_model_structured(model)
            if p.severity == "error"}


@pytest.mark.parametrize("change, where", [
    ({"areas": [{"name": "bay", "stations": "Bay", "plates": "Ghost"}]}, "areas/0/plates"),
    ({"areas": [{"name": "bay", "stations": "Bay", "plates": "Bay"}]}, "areas/0/plates"),
    ({"plate_by": "Ghost"}, "plate_by"),
    ({"plate_limit": True}, "variants/0"),            # 1 plate, lots of 2: never a full lot
    ({"plate_time": -1}, "plate_time"),
    ({"plate_by": "Plates"}, "plate_by"),             # the item would seize its own plate again
    ({"areas": [{"name": "bay", "stations": "Bay", "plates": "Plates"},
                {"name": "bay2", "stations": "Bay", "plates": "Plates"}]}, "areas/1/plates"),
])
def test_validation_names_what_plating_cannot_run(change, where):
    model = _plant(_params(), [(_arrivals(2), "P")],
                   [("M1", 1), ("M2", 1), ("Ops", 1), ("Plates", 1)], BAY)
    model["blocks"][2]["params"].update(change)
    assert ("E_LOT_DISPATCH", where) in _codes_at(model)


def test_the_schema_and_renames_know_the_plates():
    from nagasim.modelschema import build_json_schema
    text = str(build_json_schema())
    assert "'plates'" in text and "'plate_by'" in text and "'plate_limit'" in text
    params = _params()
    for old, new in (("Plates", "Fixtures"), ("Ops", "Crew")):
        params = lotdispatch.rename_refs(params, {}, resources={old: new})
    assert params["areas"][0]["plates"] == "Fixtures" and params["plate_by"] == "Crew"


def test_the_plates_reach_the_run_model_digest_and_get_kpi_table(tmp_path):
    import json
    from nagasim import agent_tools as T
    model = _plant(_params(plate_by="", plate_limit=True), [(_arrivals(4), "P")],
                   [("M1", 1), ("M2", 1), ("Plates", 2)], BAY)
    path = tmp_path / "plates.json"
    path.write_text(json.dumps(model), encoding="utf-8")
    T.use_workspace(T.Workspace(tmp_path))
    assert "error" not in T.call("open_model", path=str(path), name="m")
    digest = T.call("run_model", model="m", replications=1, run_length=100, warmup=0)
    assert "plate_summary" in digest["frames"]
    assert digest["plates"]["lots/bay"]["Peak Plates"]["mean"] == 2
    assert digest["plates"]["lots/bay"]["Plate Use %"]["mean"] == pytest.approx(12.0)
    assert T.call("get_kpi_table", model="m", frame="plate_summary")["total"] == 1


# ---------------------------------------------------------------- review h17
def _warnings(model, code="W_LOT_DISPATCH_PLATES"):
    from nagasim.core.schema import validate_model_structured
    return {p.fields.get("case") for p in validate_model_structured(model) if p.code == code}


def _ab(wait_limit):
    """H17 M1: A, B at 0 and A, B at 0.5, lots of 2, 2 plates with the limit: A1 and B1 take
    both plates and neither can make a lot."""
    params = _params(plate_by="", plate_limit=True, wait_limit=wait_limit)
    sources = [(_arrivals(1, "A", name="a1"), "P"), (_arrivals(1, "B", name="b1"), "P"),
               (_arrivals(1, "A", start=0.5, name="a2"), "P"),
               (_arrivals(1, "B", start=0.5, name="b2"), "P")]
    return _plant(params, sources, [("M1", 1), ("M2", 1), ("Plates", 2)], BAY)


def test_a_limit_with_no_wait_limit_warns_that_it_can_stall_for_ever():
    """With wait_limit 0 nothing ever exits, and validation passes with the warning; with 20,
    A1 and B1 run short lots once they have waited 20, and every item leaves."""
    model = _ab(0.0)
    assert problem_codes(model) == set() and "stall" in _warnings(model)
    results = _run(model)
    assert _exits(results, "A") == [] and _exits(results, "B") == []
    model = _ab(20.0)
    assert "stall" not in _warnings(model)
    results = _run(model)
    assert len(_exits(results, "A")) == 2 and len(_exits(results, "B")) == 2


def test_a_pool_no_release_names_warns_that_plates_leak():
    """H17 M2: no RELEASE of Plates: the plates are never given back."""
    model = _plant(_params(), [(_arrivals(2), "P")],
                   [("M1", 1), ("M2", 1), ("Ops", 1), ("Plates", 1)], BAY)
    assert "leak" not in _warnings(model)
    model["blocks"] = [b for b in model["blocks"] if b["name"] != "unplate0"]
    model["links"] = [k for k in model["links"] if "unplate0" not in (k["source"], k["target"])]
    model["links"].append({"source": "sep0", "target": "out0"})
    assert problem_codes(model) == set() and "leak" in _warnings(model)


def test_a_pool_sized_by_its_schedule_reads_the_schedules_maximum():
    """H17 M3: Plates has no capacity, its schedule's highest value is 2, as the run takes it:
    a lot of 2 fits the limit."""
    model = _plant(_params(plate_limit=True), [(_arrivals(2), "P")],
                   [("M1", 1), ("M2", 1), ("Ops", 1), ("Plates", 1)], BAY)
    pool = next(r for r in model["resources"] if r["name"] == "Plates")
    del pool["capacity"]
    pool["capacity_schedule"] = "plates"
    model["schedules"] = [{"name": "plates", "kind": "capacity", "points": [[0, 2]]}]
    assert ("E_LOT_DISPATCH", "variants/0") not in _codes_at(model)


def test_an_unlimited_plate_leaves_no_trace_of_a_seize():
    """H17 N1: a plate with no limit holds no unit, so its release writes no schedule row."""
    model = _plant(_params(), [(_arrivals(2), "P")],
                   [("M1", 1), ("M2", 1), ("Ops", 1), ("Plates", 1)], BAY)
    model["outputs"] = {"schedule": True}
    log = _run(model)["schedule_log"]
    assert "Plates" not in set(log["Resource"]) and "Ops" in set(log["Resource"])


@pytest.mark.parametrize("change, where", [
    ({"areas": [{"name": "bay", "stations": "Bay", "plates": "M1"}]}, "areas/0/plates"),
    ({"areas": [{"name": "bay", "stations": "Bay", "plates": "Ops"}],
      "operators": [{"e_type": "A", "pools": ["Ops"]}]}, "areas/0/plates"),
    ({"areas": [{"name": "bay", "stations": "Bay", "plates": "Ops"}],
      "variants": [{"phase": "P", "area": "bay", "lot_size": 2, "time": 5.0,
                    "equipment": ["Ops"]}]}, "areas/0/plates"),
    ({"areas": [{"name": "bay", "stations": "Bay"}]}, "plate_by"),     # plate_* with no plates
])
def test_h17_plate_names_that_cannot_run_are_refused(change, where):
    model = _plant(_params(), [(_arrivals(2), "P")],
                   [("M1", 1), ("M2", 1), ("Ops", 1), ("Plates", 1)], BAY)
    model["blocks"][2]["params"].update(change)
    assert ("E_LOT_DISPATCH", where) in _codes_at(model)


def test_a_pool_two_dispatchers_name_is_refused():
    model = _plant(_params(), [(_arrivals(2), "P")],
                   [("M1", 1), ("M2", 1), ("Ops", 1), ("Plates", 1)], BAY)
    other = copy.deepcopy(model["blocks"][2])
    other["name"] = "lots2"
    model["blocks"].append(other)
    assert ("E_LOT_DISPATCH", "areas/0/plates") in _codes_at(model)


def test_without_a_limit_the_digest_has_the_peak_and_no_use(tmp_path):
    """H17 N7: Plates and Plate Use % are NaN, so no keys; the peak is there."""
    import json
    from nagasim import agent_tools as T
    model = _plant(_params(plate_by=""), [(_arrivals(4), "P")],
                   [("M1", 1), ("M2", 1), ("Plates", 1)], BAY)
    path = tmp_path / "plates.json"
    path.write_text(json.dumps(model), encoding="utf-8")
    T.use_workspace(T.Workspace(tmp_path))
    assert "error" not in T.call("open_model", path=str(path), name="m")
    row = T.call("run_model", model="m", replications=1, run_length=100, warmup=0)["plates"]
    assert row["lots/bay"]["Peak Plates"]["mean"] == 4 and "Plate Use %" not in row["lots/bay"]
