"""Seizing several resources together (`with_resources` on SEIZE and PROCESS): one seize takes
the block's resource and one unit of each listed resource or set in the same instant, or waits
holding none of them; a RELEASE of the block's resource gives the whole group back. A set's
"LeastBusyTime" rule takes the free member with the least busy time per unit, so equal units
share the work instead of the first one taking it all.

Every expected value is worked out by hand from the timeline in the docstring. A job is CREATE
(one arrival at `start`) -> the seizing block(s) -> DISPOSE."""
import pytest

from nagasim.api import run_model

from conftest import block, chain, create, dispose, layout, problem_codes, process, resource_record
from nagasim.core.schema import validate_model_structured


def _arrival(name, start):
    return create(name + "_in", max_arrivals=1, start_time=start, distribution="Constant",
                  dist_params={"value": 1000.0}, e_type=name)


def _job(name, start, delay, resource, together=(), **extra):
    """One entity at *start* through a PROCESS on *resource* (+ *together*) for *delay*."""
    work = process(name, resource=resource, value=delay, **extra)
    if together:
        work["params"]["with_resources"] = list(together)
    return [_arrival(name, start), work, dispose(name + "_out")]


def _seize_job(name, start, delay, resource, together):
    """SEIZE (resource + together, delay) -> RELEASE (resource only) -> DISPOSE."""
    seize = block(name, "SEIZE", {"resource_name": resource, "with_resources": list(together),
                                  "distribution": "Constant", "dist_params": {"value": delay}})
    release = block(name + "_rel", "RELEASE", {"resource_name": resource,
                                               "distribution": "Constant",
                                               "dist_params": {"value": 0.0}})
    return [_arrival(name, start), seize, release, dispose(name + "_out")]


def _model(jobs, resources, sets=(), time_limit=100):
    blocks, links = [], []
    for job in jobs:
        blocks += job
        links += chain(*job)
    return layout(blocks, links, resources=[resource_record(n, c) for n, c in resources],
                  resource_sets=list(sets),
                  simulation={"time_limit": time_limit, "warmup": 0, "replications": 1})


def _run(jobs, resources, sets=(), time_limit=100):
    model = _model(jobs, resources, sets, time_limit)
    return model, run_model(model, replications=1, run_length=time_limit, warmup=0)


def _exit(results, name):
    log = results["entity_log"]
    return float(log[log["Type"].str.lower() == name.lower()].iloc[0]["Exited At"])


def _res(results, name):
    frame = results["resource_summary"]
    return frame[frame["Resource"] == name].iloc[0]


def _seizes(results, name) -> int:
    """Total Seizes, 0 for a resource never used (it has no row)."""
    frame = results["resource_summary"]
    rows = frame[frame["Resource"] == name]
    return 0 if rows.empty else int(rows.iloc[0]["Total Seizes"])


def test_a_waiting_group_holds_no_unit_but_keeps_its_place_in_each_queue():
    """E is busy 0-5 (job j). X at 1 wants S + E for 2: S is free, but X is first in S's queue
    and holds no unit while it waits, so Y (S alone, at 2) queues behind it. At 5 both are
    free: X runs 5-7, then Y 7-9 (one queue per unit, groups and singles by arrival)."""
    _, results = _run([_job("j", 0, 5, "E"), _job("x", 1, 2, "S", ["E"]), _job("y", 2, 2, "S")],
                      [("S", 1), ("E", 1)])
    assert _exit(results, "x") == pytest.approx(7.0)
    assert _exit(results, "y") == pytest.approx(9.0)
    assert _res(results, "S")["Total Seizes"] == 2
    assert _res(results, "E")["Total Seizes"] == 2


def test_the_wait_shows_on_the_resources_and_the_release_frees_the_group():
    """X waits 1-5 for S + E and holds both 5-7; Y waits 2-7 for S and holds it 7-9. The run ends
    with its last event at 9. Busy: S 2 + 2 = 4 of 9, E 5 + 2 = 7 of 9; E's waits 0 (j) and 4
    (x)."""
    _, results = _run([_job("j", 0, 5, "E"), _job("x", 1, 2, "S", ["E"]), _job("y", 2, 2, "S")],
                      [("S", 1), ("E", 1)], time_limit=10)
    assert _res(results, "S")["Usage % (snapshot)"] == pytest.approx(44.44, abs=0.01)
    assert _res(results, "E")["Usage % (snapshot)"] == pytest.approx(77.78, abs=0.01)
    assert _res(results, "E")["Time in Queue Avg"] == pytest.approx(2.0)     # (0 + 4) / 2


def test_a_group_is_not_starved_by_singles():
    """#2262, review probe 3: singles on E every 1 from 0 (service 1.5, so E is never idle); X at 0.5
    wants S + E for 2. X is second in E's queue (after the single of 0), so it is served when
    that one ends at 1.5 and leaves at 3.5; the singles go on after it."""
    singles = [create("s_in", e_type="s", max_arrivals=40, distribution="Constant",
                      dist_params={"value": 1.0}),
               process("s", resource="E", value=1.5), dispose("s_out")]
    _, results = _run([singles, _job("x", 0.5, 2, "S", ["E"])], [("S", 1), ("E", 1)],
                      time_limit=100)
    assert _exit(results, "x") == pytest.approx(3.5)
    log = results["entity_log"]
    assert int((log["Type"].str.lower() == "s").sum()) == 40


def test_requests_are_made_in_the_waiting_entitys_own_process(monkeypatch):
    """#2260, review ruling R1: every request of a group is made by the entity's own process (a
    preempting request reads `proc`), never from a callback of another entity's release."""
    from nagasim.core import resource_manager
    seen = []
    original = resource_manager.LoggedSimpyResource.request

    def spy(self, *args, **kwargs):
        request = original(self, *args, **kwargs)
        seen.append(request.proc is not None)
        return request
    monkeypatch.setattr(resource_manager.LoggedSimpyResource, "request", spy)
    _run([_job("j", 0, 5, "E"), _job("x", 1, 2, "S", ["E"])], [("S", 1), ("E", 1)])
    assert seen and all(seen)


def test_seize_then_release_of_the_main_resource_frees_every_unit():
    """X at 0 seizes S + E for 3 then RELEASEs S: E is free at 3 too, so z (E only, at 1) runs
    3-4."""
    _, results = _run([_seize_job("x", 0, 3, "S", ["E"]), _job("z", 1, 1, "E")],
                      [("S", 1), ("E", 1)])
    assert _exit(results, "x") == pytest.approx(3.0)
    assert _exit(results, "z") == pytest.approx(4.0)


def test_a_set_in_the_group_gives_its_free_member():
    """Pool {E1, E2}: j holds E1 0-5, so X at 1 (S + Pool) gets E2 at once: 1-3."""
    sets = [{"name": "Pool", "members": ["E1", "E2"]}]
    _, results = _run([_job("j", 0, 5, "E1"), _job("x", 1, 2, "S", ["Pool"])],
                      [("S", 1), ("E1", 1), ("E2", 1)], sets)
    assert _exit(results, "x") == pytest.approx(3.0)
    assert _res(results, "E2")["Total Seizes"] == 1


def test_a_later_waiter_whose_group_is_free_goes_first():
    """j holds E 0-10. X at 1 waits for S1 + E; W at 2 wants S2 + F, all free: it runs 2-4
    without waiting behind X (a waiting group holds nothing, so nothing is gained by idling)."""
    _, results = _run([_job("j", 0, 10, "E"), _job("x", 1, 1, "S1", ["E"]),
                       _job("w", 2, 2, "S2", ["F"])],
                      [("S1", 1), ("S2", 1), ("E", 1), ("F", 1)])
    assert _exit(results, "w") == pytest.approx(4.0)
    assert _exit(results, "x") == pytest.approx(11.0)


def test_waiters_for_the_same_units_go_by_priority_then_arrival():
    """j holds E 0-4. A at 1 (priority 1), B at 2 (priority 0), C at 3 (priority 0) all want
    S + E for 1. At 4 B goes (4-5), then C (5-6), then A (6-7)."""
    jobs = [_job("j", 0, 4, "E"), _job("a", 1, 1, "S", ["E"], priority=1),
            _job("b", 2, 1, "S", ["E"]), _job("c", 3, 1, "S", ["E"])]
    _, results = _run(jobs, [("S", 1), ("E", 1)])
    assert [_exit(results, n) for n in "bca"] == pytest.approx([5.0, 6.0, 7.0])


def test_a_waiter_reneges_with_nothing_held():
    """j holds E 0-10. X at 1 (S + E) gives up after 2: it leaves by the second link at 3 and
    S was never seized by it."""
    jobs = _job("j", 0, 10, "E") + _job("x", 1, 1, "S", ["E"], renege_after="2")
    left = dispose("x_left")
    blocks, links = list(jobs) + [left], chain(*jobs[:3]) + chain(*jobs[3:])
    links.append({"source": "x", "target": "x_left"})
    model = layout(blocks, links, resources=[resource_record("S"), resource_record("E")],
                   simulation={"time_limit": 20, "warmup": 0, "replications": 1})
    results = run_model(model, replications=1, run_length=20, warmup=0)
    assert _exit(results, "x") == pytest.approx(3.0)
    assert _seizes(results, "S") == 0


def test_least_busy_time_spreads_equal_units():
    """Nine jobs one after another (start 0, 2, ..., 16; 1 each) on a set of three equal units:
    PreferredOrder gives all nine to U1; LeastBusyTime gives the idle unit with the least busy
    time, member order on a tie: U1, U2, U3, U1, ... three each."""
    def counts(rule):
        sets = [{"name": "Pool", "members": ["U1", "U2", "U3"], "rule": rule}]
        jobs = [_job(f"j{i}", 2 * i, 1, "Pool") for i in range(9)]
        _, results = _run(jobs, [("U1", 1), ("U2", 1), ("U3", 1)], sets, time_limit=30)
        return [_seizes(results, u) for u in ("U1", "U2", "U3")]
    assert counts("PreferredOrder") == [9, 0, 0]
    assert counts("LeastBusyTime") == [3, 3, 3]


def test_a_together_seize_through_least_busy_pools():
    """Pool {E1, E2} on LeastBusyTime: four jobs on S + Pool, one after another, alternate the
    units."""
    sets = [{"name": "Pool", "members": ["E1", "E2"], "rule": "LeastBusyTime"}]
    jobs = [_job(f"j{i}", 2 * i, 1, "S", ["Pool"]) for i in range(4)]
    _, results = _run(jobs, [("S", 1), ("E1", 1), ("E2", 1)], sets)
    assert [int(_res(results, e)["Total Seizes"]) for e in ("E1", "E2")] == [2, 2]


def test_validation_names_an_undeclared_resource_in_the_group():
    model, _ = _run([_job("x", 0, 1, "S", ["E"])], [("S", 1), ("E", 1)])
    model["blocks"][1]["params"]["with_resources"] = ["Nope"]
    assert "E_RESOURCE_UNKNOWN" in problem_codes(model)


@pytest.mark.parametrize("change", [{"preempt": True}, {"quantity": 2},
                                    {"with_resources": ["S"]}])
def test_validation_refuses_what_a_together_seize_does_not_do(change):
    """Preemption, more than one unit, or the block's own resource listed again."""
    model, _ = _run([_job("x", 0, 1, "S", ["E"])], [("S", 2), ("E", 2)])
    model["blocks"][1]["params"].update(change)
    assert "E_SEIZE_TOGETHER" in problem_codes(model)


def _messages(model):
    return [p.message for p in validate_model_structured(model) if p.code == "E_SEIZE_TOGETHER"]


def test_the_message_names_the_repeated_resource():
    model, _ = _run([_job("x", 0, 1, "S", ["E"])], [("S", 1), ("E", 1)])
    model["blocks"][1]["params"]["with_resources"] = ["E", "E"]
    assert any("'E'" in m for m in _messages(model))


def test_a_set_that_shares_a_unit_with_another_target_is_refused():
    """#2261, review probe 2: A + [Pool] with Pool = {A, B} could take A twice."""
    sets = [{"name": "Pool", "members": ["A", "B"]}]
    model = _model([_job("x", 0, 1, "A", ["Pool"])], [("A", 1), ("B", 1)], sets)
    assert any("'A'" in m for m in _messages(model))


def test_preempting_a_resource_of_a_group_is_refused():
    """Review probe 1 (ruling R4): a PROCESS that preempts a resource some seize takes in a
    group, here a member of a set in the group."""
    sets = [{"name": "Pool", "members": ["E1", "E2"]}]
    jobs = [_job("x", 0.5, 10, "A", ["Pool"]), _job("p", 2, 1, "E2", preempt=True, priority=-1)]
    model = _model(jobs, [("A", 1), ("E1", 1), ("E2", 1)], sets)
    assert any("preempt" in m for m in _messages(model))


def test_preempting_the_main_resource_of_a_group_is_refused():
    """#2260, review probe 1 as given: j holds E 0-1, x at 0.5 wants A + [E] for 10, p at 2 preempts A.
    It used to crash the run (a request made from another entity's process had no `proc`)."""
    jobs = [_job("j", 0, 1, "E"), _job("x", 0.5, 10, "A", ["E"]),
            _job("p", 2, 1, "A", preempt=True, priority=-1)]
    assert any("preempt" in m for m in _messages(_model(jobs, [("A", 1), ("E", 1)])))


def test_two_groups_that_share_units_across_blocks_both_run():
    """Review probe 2's other half, allowed: B is busy 0-5 (j); x at 1 wants A + Pool (B or C)
    and takes A + C at once (1-3); y at 2 wants C + B and waits for both, holding none: C comes
    free at 3, B at 5, so y runs 5-7. No instant repeats itself, the run ends."""
    sets = [{"name": "Pool", "members": ["B", "C"]}]
    _, results = _run([_job("j", 0, 5, "B"), _job("x", 1, 2, "A", ["Pool"]),
                       _job("y", 2, 2, "C", ["B"])], [("A", 1), ("B", 1), ("C", 1)], sets)
    assert _exit(results, "x") == pytest.approx(3.0)
    assert _exit(results, "y") == pytest.approx(7.0)


def test_two_groups_arriving_together_in_opposite_order_both_run():
    """#2264, second review critical 1: A is busy 0-5, B 0-6; g1 = A + [B] and g2 = B + [A] both
    at 1, for 1. g1 is first by its group number on every unit: A is kept for it at 5, it joins
    B's queue ahead of g2 and runs 6-7; then g2 runs 7-8. Before, each was first in one queue
    and neither ran."""
    _, results = _run([_job("ja", 0, 5, "A"), _job("jb", 0, 6, "B"),
                       _job("g1", 1, 1, "A", ["B"]), _job("g2", 1, 1, "B", ["A"])],
                      [("A", 1), ("B", 1)])
    assert _exit(results, "g1") == pytest.approx(7.0)
    assert _exit(results, "g2") == pytest.approx(8.0)


def test_a_group_keeps_one_unit_of_a_resource_with_more():
    """#2264, second review critical 2: S has 3 units, E is busy 0-10. x at 1 wants S + [E] for
    2 and keeps one S unit; singles on S at 2, 3, 4 (5 long) take the other two at 2 and 3, the
    third at 7 when one frees. x runs 10-12."""
    singles = [create("s_in", e_type="s", max_arrivals=3, start_time=2.0,
                      distribution="Constant", dist_params={"value": 1.0}),
               process("s", resource="S", value=5.0), dispose("s_out")]
    _, results = _run([_job("j", 0, 10, "E"), _job("x", 1, 2, "S", ["E"]), singles],
                      [("S", 3), ("E", 1)])
    assert _exit(results, "x") == pytest.approx(12.0)
    log = results["entity_log"]
    exits = sorted(float(t) for t in log[log["Type"].str.lower() == "s"]["Exited At"])
    assert exits == pytest.approx([7.0, 8.0, 12.0])


def test_a_second_group_takes_a_second_free_unit():
    """#2264: S has 2 units; x at 1 wants S + [E] with E busy 0-10, y at 2 wants S + [F] with F
    free. x keeps one S unit, y takes the other at once and runs 2-4."""
    _, results = _run([_job("j", 0, 10, "E"), _job("x", 1, 2, "S", ["E"]),
                       _job("y", 2, 2, "S", ["F"])], [("S", 2), ("E", 1), ("F", 1)])
    assert _exit(results, "y") == pytest.approx(4.0)
    assert _exit(results, "x") == pytest.approx(12.0)


def test_a_unit_that_does_not_queue_fifo_is_refused():
    """A group waits at rank 0 on every unit: under LIFO every later single would rank ahead."""
    model = _model([_job("x", 0, 1, "S", ["E"])], [("S", 1), ("E", 1)])
    model["resources"][1]["discipline"] = "LIFO"
    assert any("FIFO" in m for m in _messages(model))


def test_a_later_group_with_a_free_station_takes_free_members_first():
    """Ruling on h10 point 1: A is busy 0-5 (j); x at 1 wants A + Pool (P1, P2). A is not kept
    for x, so x waits in A's queue only. y at 2 wants B + Pool with B free: it takes B + P1 at
    2 and leaves at 4. At 5 A is x's, then P1 (free again): x runs 5-7."""
    sets = [{"name": "Pool", "members": ["P1", "P2"]}]
    _, results = _run([_job("j", 0, 5, "A"), _job("x", 1, 2, "A", ["Pool"]),
                       _job("y", 2, 2, "B", ["Pool"])],
                      [("A", 1), ("B", 1), ("P1", 1), ("P2", 1)], sets)
    assert _exit(results, "y") == pytest.approx(4.0)
    assert _exit(results, "x") == pytest.approx(7.0)


def test_once_its_station_is_kept_a_group_keeps_freed_members_in_arrival_order():
    """Starvation stays fixed: P is busy 0-5 (k). x at 1 wants A + Pool (P): A is free, so A is
    kept for x and x queues for P as of 1. y at 2 wants B + Pool (P), B free, and queues for P
    behind x. At 5 P goes to x (5-7), then to y (7-9)."""
    sets = [{"name": "Pool", "members": ["P"]}]
    _, results = _run([_job("k", 0, 5, "P"), _job("x", 1, 2, "A", ["Pool"]),
                       _job("y", 2, 2, "B", ["Pool"])],
                      [("A", 1), ("B", 1), ("P", 1)], sets)
    assert _exit(results, "x") == pytest.approx(7.0)
    assert _exit(results, "y") == pytest.approx(9.0)


def test_waking_a_waiting_group_does_not_turn_a_cyclical_set():
    """Review finding 8: x at 1 keeps S and waits for Pool (Cyclical P1, P2), both busy 0-5 (j1,
    j2). Singles on S at 2, 3 and 4 queue behind x and wake it each time; only the grant at 5
    asks the rule, whose untouched cursor gives P1. The singles then run 7-8, 8-9, 9-10."""
    sets = [{"name": "Pool", "members": ["P1", "P2"], "rule": "Cyclical"}]
    singles = [create("s_in", e_type="s", max_arrivals=3, start_time=2.0,
                      distribution="Constant", dist_params={"value": 1.0}),
               process("s", resource="S", value=1.0), dispose("s_out")]
    _, results = _run([_job("j1", 0, 5, "P1"), _job("j2", 0, 5, "P2"),
                       _job("x", 1, 2, "S", ["Pool"]), singles],
                      [("S", 1), ("P1", 1), ("P2", 1)], sets)
    assert _exit(results, "x") == pytest.approx(7.0)
    assert _seizes(results, "P1") == 2
    assert _seizes(results, "P2") == 1
    log = results["entity_log"]
    assert float(log[log["Type"].str.lower() == "s"]["Exited At"].max()) == pytest.approx(10.0)


def test_an_initial_state_entity_in_a_group_seize_is_refused():
    """#2263, ruling R5: a warm start does not restore a group yet."""
    model, _ = _run([_job("x", 0, 1, "S", ["E"])], [("S", 1), ("E", 1)])
    model["initial_state"] = {"entities": [{"block": "x", "e_type": "x", "count": 1}]}
    assert any("initial_state" in m for m in _messages(model))


def test_the_schema_says_the_list_holds_names():
    from nagasim.modelschema import build_json_schema
    text = str(build_json_schema())
    assert "with_resources" in text
    seize = build_json_schema()["$defs"]
    found = [d for d in _walk(seize) if isinstance(d, dict) and "with_resources" in d]
    arrays = [b for f in found for b in f["with_resources"]["anyOf"] if b.get("type") == "array"]
    assert len(arrays) == len(found) and all(a["items"] == {"type": "string"} for a in arrays)


def _walk(node):
    yield node
    if isinstance(node, dict):
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk(value)


def test_an_agent_reads_the_option_in_the_model_format():
    from nagasim.agent_tools.wholemodel import get_model_format
    assert "with_resources" in get_model_format(blocks=["SEIZE", "PROCESS"])["format"]
    assert "LeastBusyTime" in get_model_format(sections=["resource_sets"])["format"]
