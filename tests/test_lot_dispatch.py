"""LOT_DISPATCH: area buffers, single-type lots formed at dispatch, machine/group/variant/area
choice by fixed rules, short lots only by rule, and the machine and its equipment seized together.

The rules are tested as tables on `core/lots.py`; the block in small runs. In a run, a lot leaves
holding its machine and equipment, waits `lot_time` (a PROCESS "Delay"), RELEASEs the area's
station set (the machine and the equipment together) and is split by a SEPARATE. Expected values
are worked out by hand in each docstring."""
import pytest

from nagasim.api import run_model
from nagasim.core import lots
from nagasim.core.blocks import lotdispatch

from conftest import block, chain, create, dispose, layout, problem_codes, resource_record


# ---------------------------------------------------------------- the rules, as tables
def _w(e_type, phase, rank, since, seq):
    return lots.Waiting(None, e_type, phase, rank, since, seq)


def _v(row, phase, area, machines, equipment=(), lot_size=1, time=1.0):
    return lots.Variant(row, phase, area, tuple(machines), tuple(equipment), lot_size, time)


def test_machines_go_by_their_oldest_eligible_item():
    """M2's eligible item waits since 1, M1's since 3: M2 first; M3 has none."""
    variants = [_v(0, "P", 0, ["M1"]), _v(1, "Q", 0, ["M2"])]
    buffer = [_w("A", "P", 0, 3.0, 1), _w("A", "Q", 1, 1.0, 2)]
    assert lots.machine_order(["M1", "M2", "M3"], buffer, variants) == ["M2", "M1"]


def test_groups_go_by_oldest_type_then_most_advanced_phase():
    """A's oldest waits since 1 (phase P), B's since 2: A first, and within A the later phase Q
    (rank 1) before P; then B."""
    variants = [_v(0, "P", 0, ["M"]), _v(1, "Q", 0, ["M"])]
    buffer = [_w("A", "P", 0, 1.0, 1), _w("B", "P", 0, 2.0, 2), _w("A", "Q", 1, 3.0, 3)]
    order = [key for key, _ in lots.group_order("M", buffer, variants)]
    assert order == [("A", "Q"), ("A", "P"), ("B", "P")]


def test_variant_choice_is_admissible_then_contention_then_load_then_row():
    here = [_v(0, "P", 0, ["M"], ["X"], lot_size=4, time=4.0),      # needs 4 items
            _v(1, "P", 0, ["M"], ["X"], lot_size=2, time=4.0),      # 2 per item
            _v(2, "P", 0, ["M"], ["Y"], lot_size=2, time=2.0),      # 1 per item
            _v(3, "P", 0, ["M"], ["Z"], lot_size=2, time=2.0)]
    rivals = {"X": 0, "Y": 3, "Z": 0}
    contention = lambda v: sum(rivals[p] for p in v.equipment)
    # 3 items: row 0 is not admissible; rows 1 and 3 have no rivals; row 3 has the lower load
    assert lots.choose_variant("P", 0, "M", 3, here, contention, False)[0].row == 3
    # with no rivals anywhere, rows 2 and 3 tie on load: the lower row
    assert lots.choose_variant("P", 0, "M", 3, here, lambda v: 0, False)[0].row == 2
    # one item and no short lot allowed: none; allowed: a short lot of 1
    assert lots.choose_variant("P", 0, "M", 1, here, contention, False) is None
    assert lots.choose_variant("P", 0, "M", 1, here, contention, True)[1] == 1


def test_area_choice_is_sticky_then_least_loaded():
    variants = [_v(0, "P", 0, ["M1"], lot_size=2), _v(1, "P", 1, ["M2", "M3"], lot_size=2)]
    a0 = lots.Area("a0", "S0", ("M1",), [_w("B", "Q", 1, 0.0, 1)])
    a1 = lots.Area("a1", "S1", ("M2", "M3"), [_w("A", "P", 0, 0.0, 2), _w("B", "Q", 1, 0.0, 3)])
    # a1 holds one A|P of a lot of 2: the next A|P joins it although a1 is the more loaded
    assert lots.choose_area("A", "P", [a0, a1], variants) == 1
    # no short group of B|P anywhere: least loaded, a0 1/1 against a1 2/2: a tie, area order
    assert lots.choose_area("B", "P", [a0, a1], variants) == 0


@pytest.mark.parametrize("count, others, started, waited, limit, allowed", [
    (2, 0, False, 0, 0, True),          # a full lot always
    (1, 0, True, 0, 0, True),           # (a): nothing can fill it and the target is all started
    (1, 1, True, 0, 0, False),          # (a): one more could still come
    (1, 0, False, 0, 0, False),         # (a): more of the type will be released
    (1, 5, False, 9, 10, False),        # (b): not waited long enough
    (1, 5, False, 10, 10, True),        # (b): waited the limit
])
def test_short_lot_rules(count, others, started, waited, limit, allowed):
    assert lots.short_lot_allowed(count, 2, others, started, waited, limit) is allowed


# ---------------------------------------------------------------- the block in a run
def _arrivals(n, e_type="A", phase="P", start=0.0, gap=0.0, name="in"):
    return create(name, e_type=e_type, max_arrivals=n, start_time=start,
                  distribution="Constant", dist_params={"value": gap or 1000.0},
                  entities_per_arrival=1 if gap else n)


def _plant(params, sources, resources, sets, time_limit=100, area_count=1, tag=None):
    """sources -> (tag phase) -> LOT_DISPATCH -> per area: test (lot_time) -> RELEASE set ->
    SEPARATE -> DISPOSE."""
    blocks, links = [], []
    tag = tag or block("tag", "ASSIGN", {"assignments": [{"target": "entity.phase",
                                                          "expr": '"P"'}]})
    disp = block("lots", "LOT_DISPATCH", params)
    blocks += [*sources, tag, disp]
    links += [{"source": s["name"], "target": "tag"} for s in sources]
    links.append({"source": "tag", "target": "lots"})
    for k, area in enumerate(params["areas"][:area_count]):
        test = block(f"test{k}", "PROCESS", {"action": "Delay", "distribution": "CustomExpression",
                                             "dist_params": {"expression": "entity.lot_time"}})
        rel = block(f"rel{k}", "RELEASE", {"resource_name": area["stations"],
                                           "distribution": "Constant",
                                           "dist_params": {"value": 0.0}})
        sep = block(f"sep{k}", "SEPARATE", {})
        out = dispose(f"out{k}")
        blocks += [test, rel, sep, out]
        links += [{"source": "lots", "target": f"test{k}"}] + chain(test, rel, sep, out)
    model = layout(blocks, links, resources=[resource_record(n, c) for n, c in resources],
                   resource_sets=sets,
                   simulation={"time_limit": time_limit, "warmup": 0, "replications": 1})
    return model


def _run(model, time_limit=100):
    return run_model(model, replications=1, run_length=time_limit, warmup=0)


def _exits(results, e_type="A"):
    log = results["entity_log"]
    rows = log[(log["Type"].str.upper() == e_type) & log["In Batch"].isna()]
    return sorted(float(t) for t in rows["Exited At"].dropna())


BAY = [{"name": "Bay", "members": ["M1", "M2"]}]


def _params(**over):
    base = {"phases": ["P"], "areas": [{"name": "bay", "stations": "Bay"}],
            "variants": [{"phase": "P", "area": "bay", "equipment": ["Scope"], "lot_size": 2,
                          "time": 5.0}]}
    return {**base, **over}


def test_lots_take_the_machine_and_equipment_together_and_skip_a_machine_in_flight():
    """Six A at 0, lots of 2, one Scope. Lot 1 on M1 with the Scope, 0-5. Lot 2 goes to M2, which
    is kept for it while it waits for the Scope (M2 is in flight, so lot 3 is not sent there). At 5 the
    Scope frees: lot 2 runs on M2 5-10, and lot 3 goes to the freed M1 and waits for the Scope,
    10-15."""
    model = _plant(_params(), [_arrivals(6)], [("M1", 1), ("M2", 1), ("Scope", 1)], BAY)
    assert problem_codes(model) == set()
    results = _run(model)
    assert _exits(results) == [5.0, 5.0, 10.0, 10.0, 15.0, 15.0]
    frame = results["resource_summary"]
    seizes = dict(zip(frame["Resource"], frame["Total Seizes"]))
    assert (seizes["M1"], seizes["M2"], seizes["Scope"]) == (2, 1, 3)


def test_an_odd_item_waits_for_a_full_lot_unless_a_wait_limit_is_set():
    """Three A at 0, lots of 2, no Scope needed. Lot 1 on M1 0-5; the third waits for ever.
    With a wait limit of 8 it runs alone on M2 from 8 to 13."""
    params = _params(variants=[{"phase": "P", "area": "bay", "lot_size": 2, "time": 5.0}])
    model = _plant(params, [_arrivals(3)], [("M1", 1), ("M2", 1)], BAY)
    assert _exits(_run(model)) == [5.0, 5.0]
    model = _plant({**params, "wait_limit": 8}, [_arrivals(3)], [("M1", 1), ("M2", 1)], BAY)
    assert _exits(_run(model)) == [5.0, 5.0, 13.0]


def test_a_short_last_lot_runs_once_the_target_is_released_and_nothing_can_fill_it():
    """A CONWIP source of 3 A (cap 3). Lot 1 (2 items) on M1 0-5; the third cannot run alone
    while lot 1's two items are in the plant at the same phase (a recycle could bring one back).
    They leave at 5, and the third runs alone 5-10."""
    source = block("in", "CREATE", {"arrival_mode": "Release", "release_rule": "CONWIP",
                                    "release_plan": [{"e_type": "A", "target": 3, "wip_cap": 3}]})
    params = _params(variants=[{"phase": "P", "area": "bay", "lot_size": 2, "time": 5.0}],
                     release_from="in")
    model = _plant(params, [source], [("M1", 1), ("M2", 1)], BAY)
    assert problem_codes(model) == set()
    assert _exits(_run(model)) == [5.0, 5.0, 10.0]


def test_a_lot_starts_only_with_an_idle_operator_of_its_type():
    """The type's operator pool is busy 0-3 (another job); two A arrive at 1: the lot starts
    at 3, 3-8."""
    params = _params(variants=[{"phase": "P", "area": "bay", "lot_size": 2, "time": 5.0}],
                     operators=[{"e_type": "A", "pools": ["Ops"]}])
    busy = [create("job_in", e_type="J", max_arrivals=1),
            block("job", "PROCESS", {"action": "Seize Delay Release", "resource_name": "Ops",
                                     "distribution": "Constant", "dist_params": {"value": 3.0}}),
            dispose("job_out")]
    model = _plant(params, [_arrivals(2, start=1.0)], [("M1", 1), ("M2", 1), ("Ops", 1)], BAY)
    model["blocks"] += busy
    model["links"] += chain(*busy)
    assert _exits(_run(model)) == [8.0, 8.0]


def test_the_calendar_hook_keeps_a_lot_in_the_buffer(monkeypatch):
    monkeypatch.setattr(lotdispatch.LotDispatch, "fits", lambda self, items, variant, machine: False)
    params = _params(variants=[{"phase": "P", "area": "bay", "lot_size": 2, "time": 5.0}])
    model = _plant(params, [_arrivals(2)], [("M1", 1), ("M2", 1)], BAY)
    assert _exits(_run(model)) == []


def test_lot_type_and_phase_never_mix():
    """Two A and two B at 0, lots of 2 on one machine: an A lot 0-5, then a B lot 5-10; no lot
    holds both types."""
    params = _params(variants=[{"phase": "P", "area": "bay", "lot_size": 2, "time": 5.0}])
    model = _plant(params, [_arrivals(2, "A", name="ina"), _arrivals(2, "B", name="inb")],
                   [("M1", 1)], [{"name": "Bay", "members": ["M1"]}])
    results = _run(model)
    assert _exits(results, "A") == [5.0, 5.0] and _exits(results, "B") == [10.0, 10.0]


@pytest.mark.parametrize("change", [
    {"phases": []},
    {"areas": [{"name": "bay", "stations": "M1"}]},                       # not a set
    {"variants": [{"phase": "Z", "area": "bay"}]},
    {"variants": [{"phase": "P", "area": "bay", "equipment": ["Ghost"]}]},
    {"variants": [{"phase": "P", "area": "bay", "lot_size": 0}]},
    {"operators": [{"e_type": "A", "pools": ["Ghost"]}]},
    {"release_from": "tag"},
    {"variants": [{"phase": "P", "area": "bay", "equipment": ["Scope", "Scope"]}]},
    {"variants": [{"phase": "P", "area": "bay", "equipment": ["M1"]}]},    # a unit of Bay
])
def test_validation_names_what_the_dispatcher_cannot_run(change):
    model = _plant(_params(), [_arrivals(2)], [("M1", 1), ("M2", 1), ("Scope", 1)], BAY)
    assert problem_codes(model) == set()
    model["blocks"][2]["params"].update(change)
    assert "E_LOT_DISPATCH" in problem_codes(model)


def test_a_preempting_block_or_a_warm_start_on_a_lots_units_is_refused():
    """As for every seize together (D1965 R4, R5): a lot that held its units cannot be put
    back."""
    model = _plant(_params(), [_arrivals(2)], [("M1", 1), ("M2", 1), ("Scope", 1)], BAY)
    rush = [create("rush_in", e_type="R", max_arrivals=1),
            block("rush", "PROCESS", {"resource_name": "Scope", "preempt": True, "priority": -1,
                                      "distribution": "Constant", "dist_params": {"value": 1.0}}),
            dispose("rush_out")]
    model["blocks"] += rush
    model["links"] += chain(*rush)
    assert "E_LOT_DISPATCH" in problem_codes(model)
    model = _plant(_params(), [_arrivals(2)], [("M1", 1), ("M2", 1), ("Scope", 1)], BAY)
    model["initial_state"] = {"entities": [{"block": "lots", "e_type": "A", "count": 1}]}
    assert "E_LOT_DISPATCH" in problem_codes(model)


def test_an_agent_reads_the_block_in_the_model_format():
    from nagasim.agent_tools.wholemodel import get_model_format
    text = get_model_format(blocks=["LOT_DISPATCH"])["format"]
    assert "variants" in text and "release_from" in text


# ---------------------------------------------------------------- review h12
def _codes_at(model):
    from nagasim.core.schema import validate_model_structured
    return {(p.code, p.path.split("/params/")[-1]) for p in validate_model_structured(model)
            if p.severity == "error"}


@pytest.mark.parametrize("station", ["M3", "Ghost"])
def test_a_variant_station_outside_its_areas_set_is_refused(station):
    """h12 I1: M3 belongs to another area's set, Ghost to none; before, the run stalled."""
    params = _params(variants=[{"phase": "P", "area": "bay", "stations": [station],
                                "lot_size": 2, "time": 5.0}])
    model = _plant(params, [_arrivals(4)], [("M1", 1), ("M2", 1), ("M3", 1)],
                   BAY + [{"name": "Bay2", "members": ["M3"]}])
    assert ("E_LOT_DISPATCH", "variants/0/stations") in _codes_at(model)


def test_a_type_outside_the_release_plan_waits_for_a_full_lot():
    """h12 I2: the plan has A only; B comes every 6 from a plain CREATE, lots of 2. Rule (a)
    is for plan types, so B runs in pairs: 6-11, 18-23, 30-35 (before, each B ran alone)."""
    source = block("in", "CREATE", {"arrival_mode": "Release", "release_rule": "CONWIP",
                                    "release_plan": [{"e_type": "A", "target": 2, "wip_cap": 2}]})
    params = _params(variants=[{"phase": "P", "area": "bay", "lot_size": 2, "time": 5.0}],
                     release_from="in")
    model = _plant(params, [source, _arrivals(6, "B", gap=6.0, name="inb")],
                   [("M1", 1), ("M2", 1)], BAY)
    assert _exits(_run(model), "B") == [11.0, 11.0, 23.0, 23.0, 35.0, 35.0]


def test_the_schema_types_the_tables_rows():
    """h12 I4."""
    from nagasim.modelschema import build_json_schema
    block_schema = build_json_schema()["$defs"]
    found = {}

    def walk(node):
        if isinstance(node, dict):
            props = node.get("properties")
            if isinstance(props, dict) and "lot_entity_type" in props:
                found.update({k: props[k] for k in ("areas", "variants", "operators")})
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(block_schema)
    assert set(found) == {"areas", "variants", "operators"}
    for name, table in found.items():
        table = next(t for t in table.get("anyOf", [table]) if t.get("type") == "array")
        assert table["items"]["additionalProperties"] is False, name
        assert table["items"]["required"], name


@pytest.mark.parametrize("change, where", [
    ({"variants": [{"phase": "P", "area": "bay", "time": -1}]}, "variants/0"),
    ({"variants": [{"phase": "P", "area": "nope"}]}, "variants/0"),
    ({"areas": [{"name": "bay"}]}, "areas/0"),
    ({"operators": [{"e_type": "A"}]}, "operators/0"),
    ({"phases": ["P", "P"]}, "phases"),
    ({"areas": [{"name": "bay", "stations": "Bay"}, {"name": "bay", "stations": "Bay"}]},
     "areas/1"),
    ({"variants": [{"phase": "P", "area": "bay", "time": float("nan")}]}, "variants/0"),
    ({"variants": [{"phase": "P", "area": "bay", "time": float("inf")}]}, "variants/0"),
])
def test_a_table_fault_is_reported_at_its_row(change, where):
    """h12 m1, m2."""
    model = _plant(_params(), [_arrivals(2)], [("M1", 1), ("M2", 1), ("Scope", 1)], BAY)
    model["blocks"][2]["params"].update(change)
    assert ("E_LOT_DISPATCH", where) in _codes_at(model)


def test_a_negative_wait_limit_is_refused():
    """h12 m2."""
    model = _plant(_params(wait_limit=-3), [_arrivals(2)], [("M1", 1), ("M2", 1), ("Scope", 1)],
                   BAY)
    assert problem_codes(model)


def test_every_area_needs_its_outgoing_link():
    """h12 m3: two areas, one link: refused at validation, not "no outgoing link #1" in a run."""
    params = _params(areas=[{"name": "bay", "stations": "Bay"}, {"name": "bay2", "stations": "Bay2"}],
                     variants=[{"phase": "P", "area": "bay", "lot_size": 2, "time": 5.0},
                               {"phase": "P", "area": "bay2", "lot_size": 2, "time": 5.0}])
    model = _plant(params, [_arrivals(8)], [("M1", 1), ("M2", 1), ("M3", 1)],
                   BAY + [{"name": "Bay2", "members": ["M3"]}], area_count=1)
    assert ("E_LOT_DISPATCH", "areas") in _codes_at(model)
    model = _plant(params, [_arrivals(8)], [("M1", 1), ("M2", 1), ("M3", 1)],
                   BAY + [{"name": "Bay2", "members": ["M3"]}], area_count=2)
    assert problem_codes(model) == set()


def test_resource_renames_follow_the_tables():
    """h12 m4, through the block's rename_refs: areas.stations, variants.stations and
    equipment, operators.pools."""
    params = _params(variants=[{"phase": "P", "area": "bay", "stations": ["M1"],
                                "equipment": ["Scope"]}],
                     operators=[{"e_type": "A", "pools": ["Scope", "Ops"]}])
    for old, new in (("Bay", "Hall"), ("M1", "T1"), ("Scope", "Probe")):
        params = lotdispatch.rename_refs(params, {}, resources={old: new})
    assert params["areas"] == [{"name": "bay", "stations": "Hall"}]
    assert params["variants"][0]["stations"] == ["T1"]
    assert params["variants"][0]["equipment"] == ["Probe"]
    assert params["operators"][0]["pools"] == ["Probe", "Ops"]
    same = lotdispatch.rename_refs(params, {}, resources={"Nope": "X"})
    assert same is params


def test_a_literal_phase_outside_phases_is_refused():
    """h12 m8: the ASSIGN gives every item phase "Z", which no variant runs: refused at
    validation instead of a ValueError in the run."""
    tag = block("tag", "ASSIGN", {"assignments": [{"target": "entity.phase", "expr": '"Z"'}]})
    model = _plant(_params(), [_arrivals(2)], [("M1", 1), ("M2", 1), ("Scope", 1)], BAY, tag=tag)
    assert ("E_LOT_DISPATCH", "phase_attribute") in _codes_at(model)


def test_the_dispatcher_keeps_no_unreported_counters():
    """h12 m5, m6: no counters nothing reports, no event kind nothing reads."""
    import inspect
    source = inspect.getsource(lotdispatch)
    assert "lots_started" not in source and "entity_queued" not in source
