"""Line control and the pick-and-place KPI frames in a model (catalogue port wave 4,
D1790-D1796). The lines are the wave 3 test lines (`test_pickcell_model`): a synthetic linear
timing table, every expected figure worked out by hand in the docstring or read from the
trace where the robot's own timing is already tested there."""
import math

import pytest

from nagasim import api
from nagasim.core.linecontrol import third_fraction
from nagasim.core.schema import validate_model_structured
from nagasim.core.sim_runner import setup_run, step_until
from nagasim.core.trace import TraceRecorder

from test_pickcell_model import (ARC, LIFT, LIFT_LOADED, PTP_LOADED, area, belt, kinds, line,
                                  pickcell, tray)


def _block(model, name):
    return next(b for b in model["blocks"] if b["name"] == name)


def _run(model, limit):
    recorder = TraceRecorder()
    env, built = setup_run(model, seed=0, run_len=limit, warmup=0.0, subscribers=[recorder])
    step_until(env, limit)
    return built, recorder.events


def _speeds(built, name):
    """The belt's speed changes, flat: [t0, v0, t1, v1, ...]."""
    odo = built.blocks[name].belt.odometer
    return [x for pair in zip(odo._t, odo._v) for x in pair]


def flat(*pairs):
    return [x for pair in pairs for x in pair]


ONE = [{"lateral": 0.0, "intervals": [100.0], "end": 1.0}]
FILL = {"rules": [{"rule": "fill", "at": 0.4, "length": 1.6, "below": 1, "speed": 0.5}]}


def _fill_line(cells):
    """One tray (pitch 10 m) on a 0.2 m/s, 2 m collector with a fill sensor [0.4, 2.0) asking
    half speed; one product waits on the stopped infeed."""
    model = line(ONE, cells, infeed_speed=0.0, collector_speed=0.2, pitch=10.0, limit=30.0)
    _block(model, "collector")["params"]["control"] = FILL
    return model


def test_a_carrier_below_the_fill_threshold_slows_the_line_until_full():
    """The tray reaches the sensor at s = 0.4, t = 2: the line drops to 0.1 m/s. The robot picks
    the product at once and waits; the tray's pocket reaches the place area (from 1.0 m) at
    t = 2 + 0.6 / 0.1 = 8, the robot places it and the tray is full: nominal again from the
    release on."""
    place = [area("collector", start=1.0, length=0.8)]
    built, events = _run(_fill_line([pickcell(home=[1.0, 0.0, LIFT], place_areas=place)]), 30.0)
    (release,) = kinds(events, "release")
    assert release.t > 8.0
    assert _speeds(built, "collector") == pytest.approx(flat((0, 0.2), (2, 0.1), (release.t, 0.2)))


def test_with_no_robot_the_carrier_slows_the_line_until_it_leaves():
    """No robot: the empty tray keeps the line at 0.1 m/s from t = 2 until it leaves the sensor
    at the belt's end, 1.6 m later: t = 18; it is counted empty as it falls off."""
    model = _fill_line([])
    built, _events = _run(model, 30.0)
    assert _speeds(built, "collector") == pytest.approx(flat((0, 0.2), (2, 0.1), (18, 0.2)))
    belts = api.run_model(model, replications=1, seed=0, run_length=30.0)["flowbelt_summary"].set_index("Belt")
    assert belts.loc["collector", ["Full Carriers", "Empty Carriers"]].tolist() == [0, 1]


def test_the_drop_point_third_sets_the_line_speed_until_the_carrier_leaves_the_area():
    """A tray of two pockets 0.1 m apart on a 0.1 m/s collector; the place area [1.0, 1.9)
    with speed_adjust 0.1. The robot holds the product it picked off the stopped infeed, which
    starts at x = 1.0, 0.5 m beside the collector. The tray's centre enters the area at t = 10;
    the downstream pocket (s = 1.05 then) is met after a loaded hover of about 0.56 m (1.7 s)
    and a 0.5 s descend, near s = 1.27: the upstream third. The tray is half full, so the line
    runs at 1.1 x 0.1 from the release until the tray's centre leaves the area at s = 1.9."""
    two = tray(slots={"row": {"count": 2, "pitch": 0.1}})
    place = [area("collector", start=1.0, length=0.9, speed_adjust=0.1)]
    model = line(ONE, [pickcell(home=[1.0, 0.0, LIFT], place_areas=place)], infeed_speed=0.0,
                 collector_speed=0.1, pitch=10.0, entities=[two], limit=30.0)
    _block(model, "infeed")["layout_position"] = [1.0, 0.0]
    assert [p.code for p in validate_model_structured(model) if p.severity == "error"] == []
    built, events = _run(model, 30.0)
    (release,) = kinds(events, "release")
    factor = third_fraction(release.x0, 1.0, 0.9, 0.1)
    assert release.x0 == pytest.approx(1.27, abs=0.01) and factor == pytest.approx(1.1)
    t, s = release.t, 0.1 * release.t                     # the tray's centre at the release
    leaves = t + (1.9 - s) / 0.11
    assert _speeds(built, "collector") == pytest.approx(flat((0, 0.1), (t, 0.11), (leaves, 0.1)))


def test_cycle_path_and_manoeuvres_of_one_cycle():
    """The wave 3 one-product line (stopped collector, 20 s): the cycle ends at the release,
    meet + 0.1 + a loaded lift, hover and descend, from the first move at 0. One cycle in
    20 s is 3 a minute, at most 60 / the cycle. The path: hover 0.5 - 0.1 meet, 0.01 m of
    tracking, the loaded hover, four vertical legs of 0.05 m at (pi - 3) each, and no tracking
    over the stopped collector. The line's events end about 10 s in; the window is still the
    whole 20 s run length (#2180, D1798)."""
    model = line(ONE, [pickcell(home=[0.5, 0.0, LIFT])])
    results = api.run_model(model, replications=1, seed=0, run_length=20.0)
    row = results["pickcell_summary"].iloc[0]
    meet = 1.25 / 1.2
    hover2 = math.hypot(0.1 * (meet + 0.1), 0.5)
    cycle = meet + 0.1 + LIFT_LOADED * LIFT + PTP_LOADED * hover2 + LIFT_LOADED * LIFT
    assert (row["Cell"], row["Moves"], row["Cycles"]) == ("robot", 2, 1)
    assert row[["Min Cycle", "Avg Cycle", "Max Cycle"]].tolist() == pytest.approx([cycle] * 3,
                                                                                    abs=1e-5)
    assert row["Manoeuvres Per Min"] == pytest.approx(3.0)
    assert row["Max Manoeuvres Per Min"] == pytest.approx(60.0 / cycle, rel=1e-5)
    path = (0.5 - 0.1 * meet) + 0.01 + hover2 + 4 * ARC * LIFT
    assert row["Avg Cycle Path"] == pytest.approx(path, abs=1e-5)
    assert row["First Move"] == 0.0
    from nagasim.experiments import flatten_kpis
    keys = set(flatten_kpis(results)["KPI"])          # study keys (D1795)
    assert {"cell/robot/Avg Cycle", "flowbelt/infeed/Missed"} <= keys


def test_missed_by_zone_carrier_states_and_travel_times():
    """Two products at t = 0: one on the line, picked into the first tray; one 0.5 m to the left,
    outside the 0.3 m pick area, missed off the 2 m, 0.1 m/s infeed at t = 20 (travel 20 s, in
    zone 4 of a 1.2 m belt cut in 4: [0.3, 0.6]). Trays every 0.5 m on the 0.1 m/s collector
    fall off at 20 (full, its product travelled 20 s) and 25 (empty) before the end at 28."""
    lanes = [dict(ONE[0]), {"lateral": 0.5, "intervals": [100.0], "end": 1.0}]
    model = line(lanes, [pickcell(home=[0.5, 0.0, LIFT])], collector_speed=0.1, pitch=0.5,
                 limit=28.0)
    _block(model, "infeed")["params"]["zones"] = {"width": 1.2, "count": 4}
    results = api.run_model(model, replications=1, seed=0, run_length=28.0)
    belts = results["flowbelt_summary"].set_index("Belt")
    infeed, collector = belts.loc["infeed"], belts.loc["collector"]
    assert (infeed["Missed"], infeed["Avg Missed Travel"]) == (1, pytest.approx(20.0))
    assert infeed["Missed Per Min"] == pytest.approx(60.0 / 28.0)
    assert collector[["Full Carriers", "Partial Carriers", "Empty Carriers"]].tolist() == [1, 0, 1]
    assert collector["Avg Placed Travel"] == pytest.approx(20.0)
    zones = results["flowbelt_zones"]
    assert zones["Missed"].tolist() == [0, 0, 0, 1] and set(zones["Belt"]) == {"infeed"}
    assert zones.iloc[3][["From", "To"]].tolist() == pytest.approx([0.3, 0.6])


def test_a_millimetre_minute_model_reads_its_control_in_the_belts_units():
    """In millimetres and minutes: the infeed (6000 mm/min, 0.1 m/s) has a stop sensor at
    500 mm and the collector linked. The product reaches it after 5 s = 1/12 min, and both
    belts stop then (the collector runs at the line's nominal speed from the start, 6 m/min)."""
    model = line(ONE, [], infeed_speed=6000.0, pitch=500.0, limit=1.0, time_unit="minutes",
                 length_unit="millimeters")
    for name in ("infeed", "collector"):
        _block(model, name)["params"]["length"] = 2000.0
    _block(model, "infeed")["params"]["control"] = {
        "linked": ["collector"], "rules": [{"rule": "stop", "at": 500, "length": 100}]}
    built, _events = _run(model, 1.0)
    for name in ("infeed", "collector"):
        assert _speeds(built, name) == pytest.approx(flat((0, 6.0), (1 / 12, 0.0)))


def _codes(model):
    return [(p.code, p.fields.get("case")) for p in validate_model_structured(model)
            if p.severity == "error"]


def test_a_control_the_belt_cannot_read_is_a_problem_and_the_run_refuses_it():
    model = line(ONE, [])
    infeed = _block(model, "infeed")["params"]
    infeed["control"] = {"rules": [{"rule": "fill", "at": 1, "length": 1, "below": 0.5}]}
    assert ("E_FLOWBELT", "control") in _codes(model)
    with pytest.raises(ValueError, match="control rule 0: give a speed"):
        api.run_model(model, replications=1, seed=0)
    infeed["control"] = {"linked": ["missed"]}
    assert ("E_FLOWBELT", "control") in _codes(model)
    infeed["control"] = {"rules": [{"rule": "stop", "at": 1, "length": 1, "belt": "collector"}]}
    assert ("E_FLOWBELT", "control") in _codes(model)
    infeed["control"] = {}
    infeed["zones"] = {"width": 1}
    assert _codes(model) == [("E_FLOWBELT", "zones")]
    infeed["zones"] = {}
    cell = pickcell(pick_areas=[area("infeed", speed_adjust=0.1)])
    assert ("E_PICKCELL", "setting") in _codes(line(ONE, [cell]))


def test_a_model_without_flow_belts_has_none_of_the_new_frames():
    from conftest import create, dispose, layout
    model = layout([create("c"), dispose("d")], [{"source": "c", "target": "d"}],
                   simulation={"time_limit": 10.0})
    results = api.run_model(model, replications=1, seed=0)
    assert not {"pickcell_summary", "flowbelt_summary", "flowbelt_zones"} & set(results)


def test_a_carrier_that_leaves_the_belt_during_a_place_is_not_placed_into():
    """#2181. The thirds line's place is planned at t = 10 and lands about 2.2 s later; at
    t = 10.5 the collector is sped to 5 m/s, so the tray (centre near s = 1.0) falls off the
    2 m belt a fifth of a second later, before the release. The robot keeps its product: no
    release, and every tray leaves empty."""
    two = tray(slots={"row": {"count": 2, "pitch": 0.1}})
    model = line(ONE, [pickcell(home=[1.0, 0.0, LIFT],
                                place_areas=[area("collector", start=1.0, length=0.9)])],
                 infeed_speed=0.0, collector_speed=0.1, pitch=10.0, entities=[two], limit=15.0)
    _block(model, "infeed")["layout_position"] = [1.0, 0.0]
    recorder = TraceRecorder()
    env, built = setup_run(model, seed=0, run_len=15.0, warmup=0.0, subscribers=[recorder])
    built.blocks["collector"].belt.set_speed(10.5, 5.0)
    step_until(env, 15.0)
    assert kinds(recorder.events, "release") == []
    assert len(built.blocks["robot"].held) == 1
    states = [state for _t, state in built.blocks["collector"].carriers_out]
    assert states and set(states) == {"empty"}       # more trays follow at 5 m/s, all empty


def test_a_line_inside_a_submodel_names_its_own_belts():
    """Flattening renames `linked` and a rule's `belt` that name blocks of the instance's level
    (`line_1/next`), leaves a parent-level name as written, and does not touch the definition."""
    from conftest import layout
    from nagasim.core import submodels
    head = belt("infeed", 0.1)
    head["params"]["control"] = {"linked": ["next", "collector"],
                                 "rules": [{"rule": "stop", "at": 1, "length": 0.1, "belt": "next"}]}
    inner = {"info": {}, "parameters": [], "annotations": [], "links": [],
             "blocks": [head, belt("next", 0.1)]}
    doc = layout([{"name": "line_1", "type": "SUBMODEL", "position": [0, 0],
                   "params": {"definition": "Line", "arguments": {}}},
                  belt("collector", 0.0)], [], submodels={"Line": inner})
    flat = submodels.flatten(doc)
    control = next(b for b in flat["blocks"] if b["name"] == "line_1/infeed")["params"]["control"]
    assert control["linked"] == ["line_1/next", "collector"]
    assert control["rules"][0]["belt"] == "line_1/next"
    assert head["params"]["control"]["linked"] == ["next", "collector"]


def test_a_flow_belt_run_ends_at_its_run_length_not_when_its_queue_drains():
    """#2180: the one-product line's last event is at t = 10 (a picked product's window exit);
    its run length is 20 s, and the system's simulation time and the window are 20 s."""
    model = line(ONE, [pickcell(home=[0.5, 0.0, LIFT])])
    system = api.run_model(model, replications=1, seed=0, run_length=20.0)["system"]
    assert system.set_index("Metric").loc["Simulation Time", "Value"] == 20.0
    env, _built = setup_run(model, seed=0, run_len=20.0, warmup=0.0)
    step_until(env, 20.0)
    assert env.ctx.sim_end_time == 20.0


# -- a speed change during a move (design decision 3, D1810-D1811) ---------------------------

def _changed_run(changes, *, pick=None, on_limit="drop", limit=20.0):
    """The one-product line (0.1 m/s infeed, the tool 0.05 m over s = 0.5) with the infeed's
    speed set to each (t, v) of *changes*."""
    cellblock = pickcell(home=[0.5, 0.0, LIFT], pick_areas=pick or [area("infeed")],
                         moves={"lift": LIFT, "tracking_pick": 0.1, "tracking_place": 0.1,
                                "on_limit": on_limit})
    model = line(ONE, [cellblock], limit=limit)
    recorder = TraceRecorder()
    env, built = setup_run(model, seed=0, run_len=limit, warmup=0.0, subscribers=[recorder])
    for t, v in changes:
        built.blocks["infeed"].belt.set_speed(t, v)
    step_until(env, limit)
    return built, recorder.events


def test_a_speed_drop_mid_approach_meets_the_product_later_where_it_is():
    """Planned head-on meeting at t = 1.25 / 1.2 (wave 3). At t = 0.5 the belt drops to
    0.05 m/s: the tool has hovered 0.25 m at 2 s/m, to x = 0.25, and the product is at 0.05.
    Solved again: 2 (0.25 - 0.05 - 0.05 u) + 5 * 0.05 = u, so u = 0.65 / 1.1; the grip comes
    at 0.5 + u, at x = 0.05 + 0.05 u, where the product is then."""
    built, events = _changed_run([(0.5, 0.05)])
    u = 0.65 / 1.1
    (grip,) = kinds(events, "grip")
    assert grip.t == pytest.approx(0.5 + u, abs=1e-5)
    assert grip.x0 == pytest.approx(0.05 + 0.05 * u, abs=1e-5)
    replan = [e for e in kinds(events, "cycle_phase") if e.state == "replan"]
    assert len(replan) == 1 and (replan[0].t, replan[0].x0) == pytest.approx((0.5, 0.25))


def test_a_stop_mid_approach_holds_and_meets_after_the_restart():
    """Pick area [0.2, 1.2), its search from s = 0: the product (0.1 m/s from s = 0) is a
    candidate at once and enters the area at t = 2, so the tool hovers 0.3 m to x = 0.2
    (0.6 s) and waits there. The belt stops at t = 1 (product at 0.1,
    short of the area): the tool holds. It restarts at t = 3 at 0.1 m/s: the product reaches
    0.2 at t = 4, where the tool descends (0.25 s, ending at the entry): grip at 4, x = 0.2."""
    pick = [area("infeed", start=0.2, search={"start": -0.2, "length": 1.2})]
    _built, events = _changed_run([(1.0, 0.0), (3.0, 0.1)], pick=pick)
    (grip,) = kinds(events, "grip")
    assert grip.t == pytest.approx(4.0, abs=1e-5)
    assert grip.x0 == pytest.approx(0.2, abs=1e-5)


def test_a_speed_rise_with_no_meeting_left_gives_the_product_up():
    """Pick area [0, 0.3): at t = 0.5 the belt jumps to 2 m/s, so the product (s = 0.05) leaves
    the area 0.125 s later, before any meeting: no grip, the product rides off the end
    (missed); with on_limit stop the run ends with an error."""
    built, events = _changed_run([(0.5, 2.0)], pick=[area("infeed", length=0.3)])
    assert kinds(events, "grip") == []
    assert len(built.blocks["infeed"].missed) == 1
    assert built.blocks["robot"].shared.claimed == set()
    with pytest.raises(RuntimeError, match="outside its area"):
        _changed_run([(0.5, 2.0)], pick=[area("infeed", length=0.3)], on_limit="stop")


def test_a_place_after_a_speed_change_lands_in_the_pocket_where_it_is():
    """The thirds line: the place is planned at t = 10 and the collector slows to 0.05 m/s at
    t = 11. The release lands on the downstream pocket where it is then: the tray's centre at
    0.1 * 11 + 0.05 (T - 11), plus 0.05."""
    two = tray(slots={"row": {"count": 2, "pitch": 0.1}})
    model = line(ONE, [pickcell(home=[1.0, 0.0, LIFT],
                                place_areas=[area("collector", start=1.0, length=0.9)])],
                 infeed_speed=0.0, collector_speed=0.1, pitch=10.0, entities=[two], limit=30.0)
    _block(model, "infeed")["layout_position"] = [1.0, 0.0]
    recorder = TraceRecorder()
    env, built = setup_run(model, seed=0, run_len=30.0, warmup=0.0, subscribers=[recorder])
    built.blocks["collector"].belt.set_speed(11.0, 0.05)
    step_until(env, 30.0)
    (release,) = kinds(recorder.events, "release")
    assert release.t > 11.0
    assert release.x0 == pytest.approx(0.1 * 11 + 0.05 * (release.t - 11) + 0.05, abs=1e-5)
