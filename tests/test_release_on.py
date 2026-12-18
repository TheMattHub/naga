"""CREATE arrival mode "Release", Levelled, with `release_on` (D2015): a push released when a
first-phase station frees. `release_on` names a LOT_DISPATCH and `release_on_area` one of its
areas; a lot goes in, the largest backlog first and never ahead of the entitlement, only while
the items committed to the area (released and not yet arrived in the dispatcher, waiting in the
area's buffer) are fewer than its free stations x the area's largest lot. A station seizing a
lot is not free. A change of a station wakes the release.

Plant: in (Release) -> carry (Delay) -> phase P -> LOT_DISPATCH "lots", area "bay" -> test
(lot_time) -> RELEASE the set -> SEPARATE -> DISPOSE. Times in minutes; expected values worked out
by hand in each docstring."""
import pytest

from nagasim.api import run_model

from conftest import block, chain, dispose, layout, problem_codes, resource_record


def _model(plan, stations=("M1",), carry=1.0, lot_size=2, time=5.0, day=100.0, linger=0.0,
           batch=0, equipment=(), **extra):
    """*linger*: a Delay between SEPARATE and DISPOSE, so an item's exit comes after its station
    frees; *batch*: a BATCH of that many between the carry and the dispatcher; *equipment*:
    (pool, capacity) pairs every lot needs a unit of."""
    src = block("in", "CREATE", {"arrival_mode": "Release", "release_rule": "Levelled",
                                 "release_plan": plan, "release_day": day,
                                 "release_day_unit": "minutes", "release_on": "lots",
                                 "release_on_area": "bay", **extra})
    move = block("carry", "PROCESS", {"action": "Delay", "distribution": "Constant",
                                      "dist_params": {"value": carry}})
    tag = block("tag", "ASSIGN", {"assignments": [{"target": "entity.phase", "expr": '"P"'}]})
    lots = block("lots", "LOT_DISPATCH", {
        "phases": ["P"], "areas": [{"name": "bay", "stations": "Bay"}],
        "variants": [{"phase": "P", "area": "bay", "lot_size": lot_size, "time": time,
                      "equipment": [name for name, _ in equipment]}]})
    test = block("test", "PROCESS", {"action": "Delay", "distribution": "CustomExpression",
                                     "dist_params": {"expression": "entity.lot_time"}})
    rel = block("rel", "RELEASE", {"resource_name": "Bay", "distribution": "Constant",
                                   "dist_params": {"value": 0.0}})
    sep = block("sep", "SEPARATE", {})
    out = dispose("out")
    blocks = [src, move, tag, lots, test, rel, sep, out]
    if linger:
        blocks.insert(-1, block("linger", "PROCESS", {"action": "Delay", "distribution": "Constant",
                                                      "dist_params": {"value": linger}}))
    if batch:
        blocks.insert(2, block("bat", "BATCH", {"batch_size": batch}))
    return layout(blocks, chain(*blocks),
                  resources=[resource_record(s, 1) for s in stations]
                  + [resource_record(name, c) for name, c in equipment],
                  resource_sets=[{"name": "Bay", "members": list(stations)}],
                  simulation={"time_limit": 100, "warmup": 0, "replications": 1})


def _created(model):
    results = run_model(model, replications=1, run_length=100, warmup=0)
    log = results["entity_log"]
    rows = log[log["Type"].str.upper() == "A"].sort_values("Entity ID")
    return [float(c) for c in rows["Created At"]]


SIX = [{"e_type": "A", "per_day": 6, "target": 6, "lot": 2}]


def test_the_options_validate_clean():
    assert problem_codes(_model(SIX), severity=None) == set()


def test_a_freed_station_releases_exactly_one_lot():
    """All six entitled at 0, lots of 2, one station, carry 1, test 5, no periodic check. Lot 1
    at 0 (2 committed, 1 station x lot 2: no more), on M1 1-6. M1 frees at 6: lot 2 at 6, on M1
    7-12; lot 3 at 12. Without release_on all six go in at 0."""
    assert _created(_model(SIX)) == [0.0, 0.0, 6.0, 6.0, 12.0, 12.0]
    plain = _model(SIX)
    del plain["blocks"][0]["params"]["release_on"], plain["blocks"][0]["params"]["release_on_area"]
    assert _created(plain) == [0.0] * 6


def test_a_station_that_frees_wakes_the_release_before_its_lot_leaves():
    """H18 M1: the lot lingers 3 after its station frees, so its exit (9, 18) wakes nothing in
    time; the station's own change at 6 and 12 does. Without that watch: 0, 9, 18."""
    assert _created(_model(SIX, linger=3.0)) == [0.0, 0.0, 6.0, 6.0, 12.0, 12.0]


def test_a_station_seizing_its_lot_is_not_free():
    """H18 M2: two stations, one Scope, a check every 1. Lots 1 and 2 at 0 (room 2 x 2); at 1
    lot 1 takes M1 and the Scope (1-6), lot 2 holds M2 in flight waiting for the Scope: no room,
    so no check releases more. At 6 M1 frees: lot 3 at 6 (it waits on M1 for the Scope, 11-16)."""
    model = _model(SIX, stations=("M1", "M2"), equipment=[("Scope", 1)], release_check=1,
                   release_check_unit="base")
    assert _created(model) == [0.0] * 4 + [6.0, 6.0]


def test_each_free_station_takes_one_lot():
    """Two stations: two lots at 0 (0 < 4, 2 < 4, then 4); both free at 6, the last lot at 6."""
    assert _created(_model(SIX, stations=("M1", "M2"))) == [0.0] * 4 + [6.0, 6.0]


def test_a_free_station_never_pulls_ahead_of_the_entitlement():
    """2 a day (a day is 10), lots of 2. Lot 1 at 0, on M1 1-6. M1 frees at 6 with no backlog:
    nothing until day 1 at 10, then day 2 at 20."""
    plan = [{"e_type": "A", "per_day": 2, "target": 6, "lot": 2}]
    assert _created(_model(plan, day=10.0)) == [0.0, 0.0, 10.0, 10.0, 20.0, 20.0]


def test_items_on_their_way_count_as_committed():
    """Carry 20, a check every 1. Lot 1 at 0; M1 stays free while it is carried, but its 2 items
    are committed, so no check releases more. It arrives at 20, runs 20-25: lot 2 at 25."""
    model = _model(SIX, carry=20.0, release_check=1, release_check_unit="base")
    assert _created(model) == [0.0, 0.0, 25.0, 25.0, 50.0, 50.0]


def test_a_station_is_spoken_for_by_a_full_lot_of_its_own():
    """Releases of 1, lots of 2 at the station: A1 at 0 (0 < 2), A2 at 0 (1 < 2), then 2 is not
    under 2. They run 1-6 together; A3 and A4 at 6, A5 and A6 at 12."""
    plan = [{"e_type": "A", "per_day": 6, "target": 6, "lot": 1}]
    assert _created(_model(plan)) == [0.0, 0.0, 6.0, 6.0, 12.0, 12.0]


@pytest.mark.parametrize("change", [
    {"release_on": "carry"},                                    # not a LOT_DISPATCH
    {"release_on": "nope"},                                     # no such block
    {"release_on_area": "dock"},                                # not an area of it
    {"release_on_area": ""},                                    # the area is needed
    {"release_on": ""},                                         # an area with no dispatcher
    {"arrival_mode": "Interarrival"},                           # not a releasing CREATE
    {"release_rule": "CONWIP",
     "release_plan": [{"e_type": "A", "target": 6, "wip_cap": 2}]},   # Levelled only
])
def test_validation_refuses_what_release_on_cannot_watch(change):
    model = _model(SIX)
    model["blocks"][0]["params"].update(change)
    assert "E_RELEASE_ON" in problem_codes(model)


def test_an_area_without_its_dispatcher_says_so():
    """Review h18 N1."""
    from nagasim.core.schema import validate_model_structured
    model = _model(SIX)
    model["blocks"][0]["params"]["release_on"] = ""
    texts = [p.message for p in validate_model_structured(model) if p.code == "E_RELEASE_ON"]
    assert texts == ["in: release_on_area needs release_on"]


def test_a_rename_of_the_dispatcher_follows():
    from nagasim.core.blocks.create import SPEC
    params = {"arrival_mode": "Release", "release_on": "lots", "release_on_area": "bay"}
    assert SPEC.rename_refs(params, {"lots": "buffers"})["release_on"] == "buffers"
    assert SPEC.rename_refs(params, {"other": "x"}) is params


def test_an_agent_reads_the_option_in_the_model_format():
    from nagasim.agent_tools.wholemodel import get_model_format
    assert "release_on" in get_model_format(blocks=["CREATE"])["format"]
