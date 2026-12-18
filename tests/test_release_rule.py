"""CREATE arrival mode "Release": a plan of entity types released by a rule, with the material
always on hand. "Levelled" (push): each working day a type's entitlement grows by its daily
quantity (cumulative, capped at its target), and whole lots are released while a type's backlog
against it covers one, the largest backlog first, never ahead of the entitlement. "CONWIP": each
type is admitted while its work in process is under its own cap, at each exit and on a periodic
check; an item stays in process until it is disposed, rework loops included.

Expected values are worked out by hand in each docstring. Times are in the model's unit (minutes);
a "day" is `release_day` = 10 of them."""
import logging

import pytest

from nagasim.api import run_model

from conftest import block, chain, dispose, layout, problem_codes, process, resource_record


def _source(rule, plan, **extra):
    params = {"arrival_mode": "Release", "release_rule": rule, "release_plan": plan,
              "release_day": 10, "release_day_unit": "minutes", **extra}
    return block("src", "CREATE", params)


def _run(src, middle=None, resources=None, time_limit=100, extra_links=(), extra_blocks=()):
    middle = middle or [process("p", resource="S", value=1.0)]
    out = dispose("out")
    blocks = [src, *middle, out, *extra_blocks]
    model = layout(blocks, chain(src, *middle, out) + list(extra_links),
                   resources=resources or [resource_record("S", 100)],
                   simulation={"time_limit": time_limit, "warmup": 0, "replications": 1})
    return model, run_model(model, replications=1, run_length=time_limit, warmup=0)


def _created(results):
    """(type, created at) of every entity, in creation order."""
    log = results["entity_log"].sort_values("Entity ID")
    return [(t.upper(), float(c)) for t, c in zip(log["Type"], log["Created At"])]


def _per_day(results, e_type):
    counts: dict = {}
    for t, at in _created(results):
        if t == e_type:
            counts[at] = counts.get(at, 0) + 1
    return counts


def test_levelled_release_follows_the_cumulative_entitlement():
    """A: 3 a day to 7; B: 1.5 a day to 3; lots of 1. Day 0: entitlements 3 and 1.5, released
    by largest backlog (row order on a tie): A (3 v 1.5), A (2 v 1.5), B (1 v 1.5), A (1 v 0.5);
    B's 0.5 is no lot. Day 1: A 6, B 3: A (3 v 2), A (2 v 2, row order), B (1 v 2), A, B.
    Day 2: A is capped at 7, one more; B is done."""
    plan = [{"e_type": "A", "per_day": 3, "target": 7},
            {"e_type": "B", "per_day": 1.5, "target": 3}]
    _, results = _run(_source("Levelled", plan))
    assert _created(results)[:4] == [("A", 0.0), ("A", 0.0), ("B", 0.0), ("A", 0.0)]
    assert [t for t, at in _created(results) if at == 10.0] == ["A", "A", "B", "A", "B"]
    assert _per_day(results, "A") == {0.0: 3, 10.0: 3, 20.0: 1}
    assert _per_day(results, "B") == {0.0: 1, 10.0: 2}


def test_levelled_release_takes_whole_lots_and_a_short_last_one():
    """A: 3 a day to 7 in lots of 2. Day 0: 2 (a second lot would pass the entitlement of 3).
    Day 1 (6): 2 + 2. Day 2 (7, the target): the last item alone, as a short lot."""
    plan = [{"e_type": "A", "per_day": 3, "target": 7, "lot": 2}]
    _, results = _run(_source("Levelled", plan))
    assert _per_day(results, "A") == {0.0: 2, 10.0: 4, 20.0: 1}


def test_only_working_days_add_to_the_entitlement():
    """1 a day to 7, five working days a week: days 0-4 release one each, days 5 and 6 none,
    days 7 and 8 the last two."""
    plan = [{"e_type": "A", "per_day": 1, "target": 7}]
    _, results = _run(_source("Levelled", plan, workdays_per_week=5))
    assert [at for _, at in _created(results)] == [0.0, 10.0, 20.0, 30.0, 40.0, 70.0, 80.0]


def test_release_when_holds_a_levelled_release_until_it_is_true():
    """The entitlement allows all three at 0, but `release_when` is false until 5; the
    periodic check (every 1) finds it true at 5 and releases them then."""
    plan = [{"e_type": "A", "per_day": 10, "target": 3}]
    _, results = _run(_source("Levelled", plan, release_when="TNOW >= 5", release_check=1,
                              release_check_unit="base"))
    assert [at for _, at in _created(results)] == [5.0, 5.0, 5.0]


def _wip_at(results, e_type, t):
    log = results["entity_log"]
    rows = log[log["Type"].str.upper() == e_type]
    return int(((rows["Created At"] <= t) & ((rows["Exited At"] > t) | rows["Exited At"].isna())).sum())


def test_conwip_admits_each_type_under_its_own_cap_at_each_exit():
    """A (cap 2, target 5) and B (cap 1, target 2) share one server, 3 each, FIFO. At 0: A1, A2,
    B1 queue. A1 0-3 exits: A3 at 3. A2 3-6: A4 at 6. B1 6-9: B2 at 9. A3 9-12: A5 at 12."""
    plan = [{"e_type": "A", "target": 5, "wip_cap": 2}, {"e_type": "B", "target": 2, "wip_cap": 1}]
    _, results = _run(_source("CONWIP", plan), [process("p", resource="S", value=3.0)],
                      [resource_record("S", 1)])
    assert _per_day(results, "A") == {0.0: 2, 3.0: 1, 6.0: 1, 12.0: 1}
    assert _per_day(results, "B") == {0.0: 1, 9.0: 1}
    for t in range(0, 30):
        assert _wip_at(results, "A", t + 0.5) <= 2 and _wip_at(results, "B", t + 0.5) <= 1


def test_a_rework_loop_stays_in_process():
    """Cap 1, target 2: item 1 passes the station twice (0-2, 2-4) before it is disposed at 4,
    so item 2 is admitted at 4, not when it first left the station at 2."""
    plan = [{"e_type": "A", "target": 2, "wip_cap": 1}]
    zero = block("zero", "ASSIGN", {"assignments": [{"target": "entity.passes", "expr": "0"}]})
    station = process("p", resource="S", value=2.0)
    count = block("count", "ASSIGN", {"assignments": [{"target": "entity.passes",
                                                       "expr": "entity.passes + 1"}]})
    again = block("again", "DECIDE", {"mode": "Condition", "conditions": ["entity.passes >= 2"]})
    _, results = _run(_source("CONWIP", plan), [zero, station, count, again],
                      [resource_record("S", 1)], extra_links=[{"source": "again", "target": "p"}])
    assert [at for _, at in _created(results)] == [0.0, 4.0]


def test_a_stalled_type_is_warned_of_once(caplog):
    """Cap 1 and an item held for ever: after 5 with no exit and a full cap, one warning."""
    plan = [{"e_type": "A", "target": 3, "wip_cap": 1}]
    held = block("held", "HOLD", {"mode": "Infinite"})
    with caplog.at_level(logging.WARNING):
        _, results = _run(_source("CONWIP", plan, stall_after=5, stall_after_unit="base",
                                  release_check=1, release_check_unit="base"), [held],
                          time_limit=30)
    stalls = [r for r in caplog.records if "stall" in r.getMessage()]
    assert len(stalls) == 1 and "'A'" in stalls[0].getMessage()
    assert len(_created(results)) == 1


@pytest.mark.parametrize("change", [
    {"release_rule": "Random"},
    {"release_plan": [{"per_day": 1, "target": 2}]},
    {"release_plan": [{"e_type": "A", "per_day": -1, "target": 2}]},
    {"release_plan": [{"e_type": "A", "target": 2}]},                       # Levelled needs per_day
    {"release_rule": "CONWIP", "release_plan": [{"e_type": "A", "target": 2}]},   # needs wip_cap
    {"release_plan": [{"e_type": "A", "per_day": 1, "target": 2, "lot": 0}]},
    {"release_plan": []},
])
def test_validation_refuses_a_bad_release_plan(change):
    plan = [{"e_type": "A", "per_day": 1, "target": 2}]
    model, _ = _run(_source("Levelled", plan), time_limit=5)
    assert problem_codes(model) == set()
    model["blocks"][0]["params"].update(change)
    assert "E_RELEASE_PLAN" in problem_codes(model)


def test_a_duplicate_of_a_released_item_is_not_counted():
    """#2266, second review finding 3: cap 2, each item duplicated once. Only the plan's own items count:
    2 at 0, 2 more when they leave at 1, 2 at 2, each with its copy. Before, a copy's exit freed
    a place too and the cap was lost."""
    plan = [{"e_type": "A", "target": 6, "wip_cap": 2}]
    dup = block("dup", "DUPLICATE", {"number_of_duplicates": 1})
    _, results = _run(_source("CONWIP", plan), [dup, process("p", resource="S", value=1.0)])
    assert _per_day(results, "A") == {0.0: 4, 1.0: 4, 2.0: 4}


def test_release_when_is_read_again_after_each_lot():
    """#2267, second review finding 4: lots of 1, all 3 due at 0, but only while S is not in use. A1
    goes in at 0 and seizes S; the condition is read again in the same instant and holds A2
    back until A1 leaves at 1; A3 goes in at 2."""
    plan = [{"e_type": "A", "per_day": 10, "target": 3}]
    src = _source("Levelled", plan, release_when='NR("S") == 0', release_check=0.25,
                  release_check_unit="base")
    _, results = _run(src, [process("p", resource="S", value=1.0)], [resource_record("S", 1)])
    assert [at for _, at in _created(results)] == [0.0, 1.0, 2.0]


def test_the_entitlement_counts_from_the_start_time():
    """Second review finding 9: 2 a day from day 0.3 (start_time 3): 2 at 3, 2 at 13, 2 at 23,
    not 2 x (days since 0) at once."""
    plan = [{"e_type": "A", "per_day": 2, "target": 6}]
    _, results = _run(_source("Levelled", plan, start_time=3), time_limit=30)
    assert _per_day(results, "A") == {3.0: 2, 13.0: 2, 23.0: 2}


@pytest.mark.parametrize("row", [{"e_type": "A", "per_day": 1, "target": float("inf")},
                                 {"e_type": "A", "per_day": float("nan"), "target": 2},
                                 {"e_type": "A", "per_day": 1, "target": float("nan")}])
def test_a_number_that_is_not_finite_is_refused_not_a_crash(row):
    """Second review finding 6."""
    model, _ = _run(_source("Levelled", [{"e_type": "A", "per_day": 1, "target": 2}]),
                    time_limit=5)
    model["blocks"][0]["params"]["release_plan"] = [row]
    assert "E_RELEASE_PLAN" in problem_codes(model)


def test_a_bad_release_when_and_rule_are_reported_where_they_are():
    """Second review findings 7 and 8."""
    from nagasim.core.schema import validate_model_structured
    model, _ = _run(_source("Levelled", [{"e_type": "A", "per_day": 1, "target": 2}]),
                    time_limit=5)
    model["blocks"][0]["params"]["release_when"] = "NQ(nope) =="
    assert any(p.path.endswith("/release_when") for p in validate_model_structured(model))
    model["blocks"][0]["params"]["release_when"] = ""
    model["blocks"][0]["params"]["release_rule"] = "Push"
    paths = [p.path for p in validate_model_structured(model) if p.code == "E_RELEASE_PLAN"]
    assert paths and all(p.endswith("/release_rule") for p in paths)


def test_the_schema_types_the_plan_rows():
    """#2268, second review finding 5."""
    from nagasim.modelschema import build_json_schema
    found = []

    def walk(node):
        if isinstance(node, dict):
            if "release_plan" in node:
                found.append(node["release_plan"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(build_json_schema())
    arrays = [b for f in found for b in f.get("anyOf", [f]) if b.get("type") == "array"]
    assert arrays
    for a in arrays:
        row = a["items"]
        assert row["additionalProperties"] is False and row["required"] == ["e_type", "target"]
        assert row["properties"]["target"] == {"type": "integer", "minimum": 1}


def test_an_agent_reads_the_mode_in_the_model_format():
    from nagasim.agent_tools.wholemodel import get_model_format
    text = get_model_format(blocks=["CREATE"])["format"]
    assert "release_plan" in text and "Release" in text
