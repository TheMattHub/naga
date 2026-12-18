"""Failures on working time and with interruption (test plant library item 5, D1978-D1981).

A `failures` entry may set `accrue: "busy"` (time to failure counts only while the unit is in
service), `interrupt` ("leave": the job in service on the unit ends at once and moves on marked
with `failed`; "hold": the job keeps its units, waits for the repair and runs its whole service
again) and `repair_by` (a resource whose unit does the repair: the one the job already holds, else
one seized at `repair_priority`), with `repair_fixed` added to each drawn downtime. With none of
them a failure behaves as before (bundled models unchanged). Expected values are worked out by
hand in each docstring."""
import pytest

from nagasim.api import run_model

from conftest import (block, chain, create, dispose, layout, problem_codes, process,
                      resource_record)


def _const(v, **extra):
    return {"distribution": "Constant", "dist_params": {"value": v}, **extra}


def _failure(up, down, resources=("M",), **options):
    return {"name": "f", "resources": list(resources), "uptime": _const(up),
            "downtime": _const(down), **options}


def _line(arrivals, service, failures, resources=(("M", 1),), extra_blocks=(), time_limit=70,
          gap=10.0, start=0.0, **process_params):
    src = create("in", max_arrivals=arrivals, start_time=start, dist_params={"value": gap})
    work = process("work", resource="M", value=service, **process_params)
    out = dispose("out")
    blocks = [src, work, out, *extra_blocks]
    links = chain(src, work, out)
    for k in range(0, len(extra_blocks), 3):
        links += chain(*extra_blocks[k:k + 3])
    return layout(blocks, links, resources=[resource_record(n, c) for n, c in resources],
                  failures=failures,
                  simulation={"time_limit": time_limit, "warmup": 0, "replications": 1})


def _run(model):
    return run_model(model, replications=1, run_length=model["simulation"]["time_limit"],
                     warmup=0)


def _exits(results, e_type="DEFAULT"):
    log = results["entity_log"]
    rows = log[(log["Type"].str.upper() == e_type.upper()) & log["In Batch"].isna()]
    return sorted(round(float(t), 9) for t in rows["Exited At"].dropna())


# ---------------------------------------------------------------- time to failure on busy time
def test_time_to_failure_accrues_only_while_busy():
    """Jobs every 10, 2 long; up 5 of busy time, down 9. Busy 0-2, 10-12, 20-21: it fails at 21,
    waits for the job (22), down 22-31, so the job of 30 runs 31-33. Busy time counts again from
    31: 31-33, 40-42, 50-51: fails at 51, down 52-61, the job of 60 runs 61-63."""
    model = _line(7, 2.0, [_failure(5, 9, accrue="busy")])
    assert problem_codes(model) == set()
    assert _exits(_run(model)) == [2, 12, 22, 33, 42, 52, 63]


def test_on_clock_time_it_fails_while_idle():
    """The same with clock time (the default): down 5-14, the job of 10 runs 14-16; up 14-19,
    down 19-28, the job of 20 runs 28-30; the job of 30 runs 30-32; up 28-33, down 33-42, the
    job of 40 runs 42-44."""
    model = _line(5, 2.0, [_failure(5, 9)], time_limit=45)
    assert _exits(_run(model)) == [2, 16, 30, 32, 44]


def test_busy_time_counts_a_unit_seized_together():
    """M is seized with E together (D1965), jobs every 10, 2 long, M fails after 3 busy, holding
    the job for a 5 long repair: busy 0-2, 10-11, fails at 11, repair 11-16, the job again
    16-18; busy 16-18, 20-21, fails at 21, repair 21-26, again 26-28. On clock time: down 3-8
    (idle), fails at 11 (repair 11-16, again 16-18), down 19-24 (idle), the job of 20 runs
    24-26."""
    model = _line(3, 2.0, [_failure(3, 5, accrue="busy", interrupt="hold")],
                  resources=(("M", 1), ("E", 1)), time_limit=30, with_resources=["E"])
    assert _exits(_run(model)) == [2, 18, 28]
    model["failures"] = [_failure(3, 5, interrupt="hold")]
    assert _exits(_run(model)) == [2, 18, 26]


# ---------------------------------------------------------------- interruption
def test_a_leaving_job_ends_at_the_failure_marked_failed():
    """One job at 1, 2.5 long; M fails at 3 (up 3, down 4, leave): the job leaves at 3 marked
    failed, and a DECIDE on `failed` sends it to `scrap`. The next, at 4, waits for the repair
    at 7 and runs 7-9.5 to `out`."""
    model = _line(2, 2.5, [_failure(3, 4, interrupt="leave")], start=1.0, gap=3.0,
                  time_limit=9.9)
    route = block("route", "DECIDE", {"mode": "Condition", "probs": [], "observation": [],
                                      "conditions": ['entity.failed == "f"'], "policy": "",
                                      "fallback": "first", "queue_exprs": []})
    # no ASSIGN of `failed` first: a job no failure touched reads "" (review I1)
    model["blocks"] += [route, dispose("scrap")]
    model["links"] = [{"source": "in", "target": "work"},
                      {"source": "work", "target": "route"},
                      {"source": "route", "target": "scrap"}, {"source": "route", "target": "out"}]
    assert problem_codes(model) == set()
    results = _run(model)
    assert _exits(results) == [3.0, 9.5]
    flow = results["material_flow_summary"]
    assert set(flow[flow["From"] == "route"]["To"]) == {"scrap", "out"}


def test_a_held_job_keeps_its_unit_and_runs_again_after_the_repair():
    """The job at 1, 2.5 long; M fails at 3 (hold): the job keeps M, the repair is 3-7, and the
    whole service runs again 7-9.5."""
    model = _line(1, 2.5, [_failure(3, 4, interrupt="hold")], start=1.0, time_limit=9.9)
    assert _exits(_run(model)) == [9.5]


def test_the_repair_seizes_an_operator_and_adds_its_fixed_time():
    """As above, but the repair needs an Ops unit, busy with another job 0-8: the repair is
    8-13 (1 fixed + 4 drawn), the retest 13-15.5. Ops is seized twice by 15.9: the job, the
    repair."""
    busy = [create("job_in", e_type="J", max_arrivals=1),
            process("job", resource="Ops", value=8.0), dispose("job_out")]
    model = _line(1, 2.5, [_failure(3, 4, interrupt="hold", repair_by="Ops", repair_fixed=1)],
                  resources=(("M", 1), ("Ops", 1)), extra_blocks=busy, start=1.0,
                  time_limit=15.9)
    assert problem_codes(model) == set()
    results = _run(model)
    assert _exits(results) == [15.5]
    frame = results["resource_summary"]
    assert dict(zip(frame["Resource"], frame["Total Seizes"]))["Ops"] == 2


def _overlap(g_up, g_down, **g_options):
    """M fails with f (hold) at 30 for 4; a second failure g on M at *g_up* for *g_down*. The
    job arrives at 28.5 and is 2.5 long."""
    second = {**_failure(g_up, g_down, **g_options), "name": "g"}
    return _line(1, 2.5, [_failure(30, 4, interrupt="hold"), second], start=28.5,
                 time_limit=50)


def test_a_held_job_waits_for_every_failure_of_its_unit():
    """Review C1: f takes M down 30-34 and holds the job; g fails M again at 31, until 41. The
    job runs again only once both are repaired: 41-43.5, not 34-36.5 while M is down."""
    assert _exits(_run(_overlap(31, 10, interrupt="hold"))) == [43.5]


def test_a_failure_in_the_instant_of_a_repair_holds_the_job_again():
    """g fails M at 34, the instant f's repair ends, until 38: the job runs 38-40.5."""
    assert _exits(_run(_overlap(34, 4, interrupt="hold"))) == [40.5]


def test_two_failures_in_one_instant_both_hold_the_job():
    """f and g both fail M at 30 (g until 40): the job runs again 40-42.5. The same with g on E,
    held together with M. With g "leave" the job leaves at 30."""
    assert _exits(_run(_overlap(30, 10, interrupt="hold"))) == [42.5]
    model = _line(1, 2.5, [_failure(30, 4, interrupt="hold"),
                           {**_failure(30, 10, resources=("E",), interrupt="hold"), "name": "g"}],
                  resources=(("M", 1), ("E", 1)), start=28.5, time_limit=50,
                  with_resources=["E"])
    assert _exits(_run(model)) == [42.5]
    assert _exits(_run(_overlap(30, 10, interrupt="leave"))) == [30.0]


def test_a_held_job_finishes_before_a_plain_failure_of_its_unit():
    """g has no option (WAIT) and fails M at 31: the held job runs again 34-36.5 once f is
    repaired, and g's downtime starts when it frees M."""
    assert _exits(_run(_overlap(31, 4))) == [36.5]


def test_a_leaving_job_does_not_lend_its_operator_to_the_repair():
    """Review C2: the job holds M and an Ops unit together and leaves at 3 (leave); its Ops
    unit goes with it, so the repair seizes Ops like any other (priority -1, ahead of J): the
    repair is 3-7, and J, wanting Ops at 3.5, runs 7-9."""
    busy = [create("job_in", e_type="J", max_arrivals=1, start_time=3.5),
            process("job", resource="Ops", value=2.0), dispose("job_out")]
    model = _line(1, 2.5, [_failure(3, 4, interrupt="leave", repair_by="Ops")],
                  resources=(("M", 1), ("Ops", 1)), extra_blocks=busy, start=1.0,
                  time_limit=20, with_resources=["Ops"])
    results = _run(model)
    assert _exits(results) == [3.0]
    assert _exits(results, "J") == [9.0]


def test_the_operator_on_site_does_the_repair():
    """The job holds M and an Ops unit together (an attended test): that operator repairs it,
    3-7, though Ops has no other unit; the retest is 7-9.5."""
    model = _line(1, 2.5, [_failure(3, 4, interrupt="hold", repair_by="Ops")],
                  resources=(("M", 1), ("Ops", 1)), start=1.0, time_limit=12,
                  with_resources=["Ops"])
    assert _exits(_run(model)) == [9.5]


def test_a_lot_leaves_its_test_when_its_equipment_fails():
    """The test plant's flow: a lot of 2 holds M1 and the Scope from LOT_DISPATCH and is tested
    in a PROCESS "Delay" of 5. The Scope fails at 3 (leave): the lot leaves the test at 3, is
    released and split."""
    from test_lot_dispatch import BAY, _arrivals, _params, _plant
    model = _plant(_params(), [_arrivals(2)], [("M1", 1), ("M2", 1), ("Scope", 1)], BAY,
                   time_limit=10)
    model["failures"] = [_failure(3, 20, resources=("Scope",), interrupt="leave")]
    results = run_model(model, replications=1, run_length=10, warmup=0)
    assert _exits(results, "A") == [3.0, 3.0]


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize("options", [
    {"accrue": "always"},
    {"interrupt": "yes"},
    {"repair_by": "Ghost"},
    {"repair_by": "Crew"},                    # a set: one resource only
    {"repair_fixed": -1},
    {"repair_priority": "high"},
    {"accrue": "busy", "resources": ["Pair"]},  # busy time is per unit: capacity 1
    {"repair_by": "M"},                       # review I3: M would wait for itself for ever
])
def test_validation_names_a_failure_option_that_cannot_run(options):
    resources = (("M", 1), ("Pair", 2), ("O1", 1))
    model = _line(1, 1.0, [{**_failure(3, 4), **options}], resources=resources)
    model["resource_sets"] = [{"name": "Crew", "members": ["O1"]}]
    assert "E_FAILURE_OPTION" in problem_codes(model)


def test_busy_time_reads_the_capacity_a_schedule_gives():
    """Review I2: no capacity, a schedule of up to 2 units: two units, refused; a schedule of 1
    passes. A capacity that is no number is E_FIELD_TYPE's, and validation does not crash."""
    model = _line(1, 1.0, [_failure(3, 4, accrue="busy")])
    del model["resources"][0]["capacity"]
    model["resources"][0]["capacity_schedule"] = "S"
    model["schedules"] = [{"name": "S", "kind": "capacity", "repeat": True, "points": [[100, 2]]}]
    assert "E_FAILURE_OPTION" in problem_codes(model)
    model["schedules"][0]["points"] = [[100, 1]]
    assert "E_FAILURE_OPTION" not in problem_codes(model)
    model = _line(1, 1.0, [_failure(3, 4, accrue="busy")])
    model["resources"][0]["capacity"] = "two"
    assert "E_FIELD_TYPE" in problem_codes(model)


def test_a_failure_that_interrupts_warns_of_a_unit_a_seize_takes():
    """Review m3: a SEIZE (here through a set) holds M outside a PROCESS service, where a
    failure with interrupt does not reach the job: validation warns, and runs it."""
    from conftest import validate_model_structured
    src = create("in", max_arrivals=1, start_time=1.0)
    take = block("take", "SEIZE", {"resource_name": "Ms"})
    wait = block("wait", "DELAY", {"distribution": "Constant", "dist_params": {"value": 2.5}})
    give = block("give", "RELEASE", {"resource_name": "Ms"})
    out = dispose("out")
    model = layout([src, take, wait, give, out], chain(src, take, wait, give, out),
                   resources=[resource_record("M", 1)], failures=[_failure(3, 4, interrupt="hold")],
                   simulation={"time_limit": 30, "warmup": 0, "replications": 1})
    model["resource_sets"] = [{"name": "Ms", "members": ["M"]}]
    found = [p for p in validate_model_structured(model) if p.code == "W_FAILURE_INTERRUPT"]
    assert len(found) == 1 and "take" in found[0].message and found[0].severity == "warning"
    assert problem_codes(model) == set()
    model["failures"][0]["interrupt"] = "none"
    assert "W_FAILURE_INTERRUPT" not in problem_codes(model, severity=None)


def test_a_lot_that_starts_stops_listening_for_its_machine_failing(monkeypatch):
    """Review m1: with no failure at all, 200 lots on three machines leave no waiter behind:
    a lot that holds its units withdraws the one it put on its machine."""
    from nagasim.core import resource_manager
    from test_lot_dispatch import _arrivals, _params, _plant
    most = {}
    signal = resource_manager.LoggedSimpyResource.down_signal

    def counted(self):
        event = signal(self)
        most[self.name] = max(most.get(self.name, 0), len(self.down_waiters))
        return event
    monkeypatch.setattr(resource_manager.LoggedSimpyResource, "down_signal", counted)
    params = _params(variants=[{"phase": "P", "area": "bay", "lot_size": 2, "time": 1.0}])
    model = _plant(params, [_arrivals(400)], [("M1", 1), ("M2", 1), ("M3", 1)],
                   [{"name": "Bay", "members": ["M1", "M2", "M3"]}], time_limit=1000)
    run_model(model, replications=1, run_length=1000, warmup=0)
    assert most and max(most.values()) == 1


def test_the_docs_no_longer_say_a_failure_never_interrupts():
    """Review I4: the generated reference of both sites says what `interrupt` does."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    # The monorepo has both sites; the engine export carries its own as docs/ (#2366).
    sites = (("site_docs", "packages/engine/public/docs") if (root / "site_docs").is_dir()
             else ("docs",))
    assert (root / sites[-1]).is_dir(), sites
    for site in sites:
        for page in ("reference/model-file/failures.md", "reference/model-file/resources.md",
                     "reference/blocks/process.md"):
            text = (root / site / page).read_text(encoding="utf-8")
            assert "failure never interrupts" not in text, (site, page)
            assert "failure or a shift end never" not in text, (site, page)
            assert "`interrupt`" in text, (site, page)


def test_one_failure_controller_runs_every_failure():
    """Review m6: the options run in `failure_controller` itself; no near copy of it."""
    from nagasim.core import resource_manager
    assert not hasattr(resource_manager, "failure_controller_on_work")


def test_a_warm_start_of_a_busy_time_failure_is_refused():
    model = _line(1, 1.0, [_failure(3, 4, accrue="busy")])
    model["initial_state"] = {"time": 0, "resources": {"M": {"failures": {"f": {"next": 5}}}}}
    assert "E_FAILURE_OPTION" in problem_codes(model)


def test_an_agent_reads_and_checks_the_options(tmp_path):
    """The agent-tool path: the format names the options, validation refuses a bad one."""
    import json

    from nagasim.agent_tools import core as T
    from nagasim.agent_tools.reference import validate_model
    from nagasim.agent_tools.wholemodel import get_model_format
    text = get_model_format(sections=["failures"])["format"]
    assert all(key in text for key in ("accrue", "interrupt", "repair_by", "repair_fixed"))
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(_line(1, 1.0, [_failure(3, 4, interrupt="maybe")])))
    T.use_workspace(T.Workspace(tmp_path))
    handle = T.open_model(path="bad.json")["model"]
    codes = {p["code"] for p in validate_model(model=handle)["problems"]}
    assert "E_FAILURE_OPTION" in codes
