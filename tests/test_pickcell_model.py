"""PICKCELL in a model (catalogue port wave 3, D1777-D1788). Every expected figure is worked out
by hand in its test's docstring from a synthetic, linear timing table; nothing comes from a
real line. Results are read from the trace alone (`cycle_phase`, `grip`, `release`), as the
3D view and the KPI tables will."""
import math

import pytest

from conftest import create, dispose, layout

from nagasim import api
from nagasim.core.schema import validate_model_structured
from nagasim.core.sim_runner import setup_run, step_until
from nagasim.core.trace import TraceRecorder

# Seconds per metre, linear from 1 mm to 2 m (ptp) and from 10 mm to 100 mm (lift).
PTP_EMPTY, PTP_LOADED, LIFT_EMPTY, LIFT_LOADED = 2.0, 3.0, 5.0, 10.0
TABLE = {"name": "synthetic", "at_override": 1.0, "rows": [
    ["ptp", "empty", 1, 0.001 * PTP_EMPTY], ["ptp", "empty", 2000, 2 * PTP_EMPTY],
    ["ptp", "loaded", 1, 0.001 * PTP_LOADED], ["ptp", "loaded", 2000, 2 * PTP_LOADED],
    ["lift", "empty", 10, 0.01 * LIFT_EMPTY], ["lift", "empty", 100, 0.1 * LIFT_EMPTY],
    ["lift", "loaded", 10, 0.01 * LIFT_LOADED], ["lift", "loaded", 100, 0.1 * LIFT_LOADED]]}
LIFT = 0.05
ARC = math.pi - 3.0             # a vertical leg's path per metre, its two corners blended


def belt(name, speed, *, at=(0.0, 0.0), length=2.0, pitch=0.0, pitch_type="TRAY"):
    return {"name": name, "description": name, "type": "FLOWBELT", "position": [1, 0],
            "layout_position": list(at),
            "params": {"length": length, "speed": speed, "pitch": pitch, "pitch_type": pitch_type}}


def area(belt_name, start=0.0, length=1.0, width=0.3, **extra):
    return {"belt": belt_name, "from": start, "length": length, "width": width, **extra}


def pickcell(name="robot", *, pick=None, place=None, **params):
    base = {"tool": {"cups": {"row": {"count": 1, "pitch": 0.05}}},
            "pick_areas": pick or [area("infeed")], "place_areas": place or [area("collector")],
            "timing": {"table": TABLE}, "moves": {"lift": LIFT, "tracking_pick": 0.1,
                                                  "tracking_place": 0.1}}
    base.update(params)
    return {"name": name, "description": name, "type": "PICKCELL", "position": [3, 3],
            "params": base}


def tray(name="TRAY", slots=None, **extra):
    return {"name": name, "shape": "box", "color": "GRAY",
            "carrier": {"shape": "tray", "slots": slots or {"row": {"count": 1, "pitch": 0.1}},
                        **extra}}


def line(lanes, cells, *, infeed_speed=0.1, collector_speed=0.0, collector_at=(0.0, -0.5),
         pitch=0.5, entities=None, limit=20.0, **sim):
    products = create("products", arrival_mode="Lanes", lanes=lanes, e_type="PART")
    blocks = [products, belt("infeed", infeed_speed), dispose("missed"),
              belt("collector", collector_speed, at=collector_at, pitch=pitch), dispose("out"),
              *cells]
    links = [{"source": "products", "target": "infeed"}, {"source": "infeed", "target": "missed"},
             {"source": "collector", "target": "out"}]
    return layout(blocks, links, entities=entities or [tray()],
                  simulation={"time_limit": limit, "warmup": 0, "replications": 1,
                              "time_unit": "seconds", "length_unit": "meters", **sim})


def traced(model, seed=0):
    recorder = TraceRecorder()
    api.run_model(model, replications=1, seed=seed, trace=recorder)
    return recorder.events


def kinds(events, *names):
    return [e for e in events if e.kind in names]


def test_the_model_validates_without_errors():
    model = line([{"lateral": 0.0, "intervals": [10.0], "end": 1.0}], [pickcell(home=[0.5, 0, LIFT])])
    assert [p.code for p in validate_model_structured(model) if p.severity == "error"] == []


def test_one_product_cycle_time_is_the_hand_sum_of_its_legs():
    """One product enters the infeed (0.1 m/s along +x) at s = 0, t = 0; the tool waits over
    s = 0.5 at the lift height. Head-on: the hover is 0.5 - 0.1 t long, so the meeting t
    solves 2 (0.5 - 0.1 t) + 5 * 0.05 = t: t = 1.25 / 1.2. Then 0.1 s tracking (the product
    moves 0.01 m), a loaded lift (0.5 s), a loaded hover to the tray on the stopped collector
    0.5 m north at s = 0 (3 s/m) and a loaded descend (0.5 s): the release that empties the
    tool comes at their sum, the cycle time."""
    model = line([{"lateral": 0.0, "intervals": [100.0], "end": 1.0}],
                 [pickcell(home=[0.5, 0.0, LIFT])])
    events = traced(model)
    (grip,) = kinds(events, "grip")
    (release,) = kinds(events, "release")
    meet = 1.25 / 1.2
    assert grip.t == pytest.approx(meet, abs=1e-5)
    picked_at = 0.1 * (meet + 0.1)
    hover = math.hypot(picked_at, 0.5)
    expected = meet + 0.1 + LIFT_LOADED * LIFT + PTP_LOADED * hover + LIFT_LOADED * LIFT
    assert release.t == pytest.approx(expected, abs=1e-5)
    assert (release.x0, release.y0) == pytest.approx((0.0, -0.5), abs=1e-9)
    phases = [(e.state, round(e.duration, 6)) for e in kinds(events, "cycle_phase")]
    assert [p for p, _d in phases] == ["hover", "descend", "track", "lift",
                                       "hover", "descend", "track", "lift"]


def test_the_same_cycle_in_millimetres_and_minutes():
    """The first test's line in a model of millimetres and minutes: 0.1 m/s is 6000 mm/min and
    the belt 2000 mm long; the cell keeps metres and seconds, so the grip comes at the same
    instant, 1.25 / 1.2 s = (1.25 / 1.2) / 60 min."""
    model = line([{"lateral": 0.0, "intervals": [100.0 / 60], "end": 1.0 / 60}],
                 [pickcell(home=[0.5, 0.0, LIFT])], infeed_speed=6000.0, pitch=500.0,
                 limit=20.0 / 60, time_unit="minutes", length_unit="millimeters")
    for block in model["blocks"]:
        if block["type"] == "FLOWBELT":
            block["params"]["length"] = 2000.0
    (grip,) = kinds(traced(model), "grip")
    assert grip.t == pytest.approx(1.25 / 1.2 / 60, abs=1e-7)


def phase_path(events, home):
    """The path from the trace alone: hover and tracking at their length, each vertical leg h
    as (pi - 3) h (D1780), from *home* through each segment's end pose."""
    total, pose = 0.0, home
    for e in kinds(events, "cycle_phase"):
        end = (e.x0, e.y0, e.x1)
        flat = math.hypot(end[0] - pose[0], end[1] - pose[1])
        total += ARC * abs(end[2] - pose[2]) if e.state in ("descend", "lift") else flat
        pose = end
    return total


def test_two_cup_sequential_pick_then_concurrent_place_path_and_cycle():
    """Stopped belts. Two cups across the tool, 0.2 m apart; two products at s = 0, 0.1 m left
    and right of the infeed's line; a tray of two pockets 0.2 m apart across, 0.5 m north. The
    tool starts at (0.3, 0.05) in the cell frame, 0.05 m up, nearer the left product.

    Pick 1 (the nearer product; lookahead puts cup 1 on it so cup 0 lands on the other): hover
    hypot(0.3, 0.05), descend 0.05, lift 0.02 (multi_pick_lift). Pick 2 with cup 0: hover 0,
    descend 0.02, lift 0.05. Place, both at once: hover 0.5, descend 0.05, lift 0.05. Path:
    hover and tracking at length (0 here), each vertical leg h as (pi - 3) h. Cycle: empty
    hover 2 s/m and descend 5 s/m, loaded lift and descend 10 s/m, loaded hover 3 s/m, 0.1 s
    tracking at each meeting."""
    tool = {"cups": {"offsets": [[0, -0.1], [0, 0.1]]}}
    cellblock = pickcell(tool=tool, home=[0.3, -0.05, LIFT], place_mode="concurrent",
                         moves={"lift": LIFT, "multi_pick_lift": 0.02, "tracking_pick": 0.1,
                                "tracking_place": 0.1},
                         pick_areas=[area("infeed", width=0.6)],
                         place_areas=[area("collector", width=0.6)])
    lanes = [{"lateral": 0.1, "intervals": [100.0], "end": 1.0},
             {"lateral": -0.1, "intervals": [100.0], "end": 1.0}]
    model = line(lanes, [cellblock], infeed_speed=0.0,
                 entities=[tray(slots={"offsets": [[0, -0.1], [0, 0.1]]})])
    events = traced(model)
    grips, releases = kinds(events, "grip"), kinds(events, "release")
    assert [int(g.value) for g in grips] == [1, 0]
    assert [g.y0 for g in grips] == pytest.approx([-0.1, 0.1])         # floor y: left is north
    assert sorted((int(r.value), r.unit) for r in releases) == [(0, 0), (1, 1)]
    h1 = math.hypot(0.3, 0.05)
    expected = h1 + ARC * (0.05 + 0.02) + ARC * (0.02 + 0.05) + 0.5 + ARC * (0.05 + 0.05)
    assert phase_path(events, (0.3, -0.05, LIFT)) == pytest.approx(expected, abs=1e-9)
    cycle = (PTP_EMPTY * h1 + LIFT_EMPTY * 0.05 + 0.1 + LIFT_LOADED * 0.02
             + LIFT_LOADED * 0.02 + 0.1 + LIFT_LOADED * 0.05
             + PTP_LOADED * 0.5 + LIFT_LOADED * 0.05)
    assert [r.t for r in releases] == pytest.approx([cycle, cycle], abs=1e-9)


def test_plan_first_waits_for_a_matching_pocket():
    """The collector runs at 0.2 m/s with a tray at its entry at t = 0; the place area starts
    1 m in, so the first pocket is a candidate at t = 5. A product waits on the stopped infeed
    from t = 0. Pick-first takes it at once; plan-first (one PART) only once the tray is in
    the place area; with pockets of another type it never does."""
    lanes = [{"lateral": 0.0, "intervals": [100.0], "end": 1.0}]
    place = [area("collector", start=1.0, length=0.8)]

    def first_grip(entities, **params):
        model = line(lanes, [pickcell(home=[0.2, 0.0, LIFT], place_areas=place, **params)],
                     infeed_speed=0.0, collector_speed=0.2, pitch=2.0, entities=entities)
        return [g.t for g in kinds(traced(model), "grip")]

    assert first_grip([tray()])[0] < 1.0
    planned = first_grip([tray()], strategy="plan_first", plan={"count": 1, "type": "part"})
    assert planned and planned[0] >= 5.0
    assert first_grip([tray(type="OTHER")], strategy="plan_first",
                      plan={"count": 1, "type": "PART"}) == []


def _stopping(stop_at, on_limit="drop"):
    """A product at s = 0, t = 0 on a 1 m/s infeed; the pick area is its first 0.5 m and the
    tool waits 2 m away (4 s of hover): no meeting inside the area while the belt runs. The
    belt stops at *stop_at*."""
    lanes = [{"lateral": 0.0, "intervals": [0.1], "end": 0.15}]
    cellblock = pickcell(home=[2.0, 0.0, LIFT], pick_areas=[area("infeed", length=0.5)],
                         moves={"lift": LIFT, "on_limit": on_limit})
    model = line(lanes, [cellblock], infeed_speed=1.0)
    recorder = TraceRecorder()
    env, built = setup_run(model, seed=0, run_len=20.0, warmup=0.0, subscribers=[recorder])
    built.blocks["infeed"].belt.set_speed(stop_at, 0.0)
    step_until(env, 20.0)
    return recorder.events


def test_a_target_that_would_leave_its_area_waits_until_its_belt_stops():
    """Neither product (s = 0.3 and 0.2 when the belt stops at 0.3) is gripped while the belt
    runs, though the second one's entry wakes the robot; after the stop both are inside the
    area and the robot takes the nearer first: hover 2 - 0.3 m at 2 s/m, descend 0.25 s."""
    grips = kinds(_stopping(0.3), "grip")
    assert len(grips) == 2 and min(g.t for g in grips) >= 0.3
    assert grips[0].t == pytest.approx(0.3 + PTP_EMPTY * 1.7 + LIFT_EMPTY * LIFT, abs=1e-9)


def test_on_limit_stop_ends_the_run_with_an_error():
    with pytest.raises(RuntimeError, match="outside its area"):
        _stopping(5.0, on_limit="stop")


def test_two_robots_on_one_belt_never_take_the_same_product():
    """Three lanes, a product every 0.4 s on each for 25 s, two cells over the same stretch of a
    0.2 m/s infeed and the same collector: every product is gripped at most once, released
    once, and both robots work."""
    lanes = [{"lateral": lat, "intervals": [0.4], "start": k * 0.1, "end": 25.0}
             for k, lat in enumerate((-0.1, 0.0, 0.1))]
    cells = [pickcell(name, home=[x, 0.0, LIFT], pick_areas=[area("infeed", width=0.4)],
                      place_areas=[area("collector", width=0.4)])
             for name, x in (("left", 0.4), ("right", 0.6))]
    model = line(lanes, cells, infeed_speed=0.2, collector_speed=0.1, pitch=0.2,
                 entities=[tray(slots={"row": {"count": 2, "pitch": 0.08}})], limit=30.0)
    events = traced(model)
    grips = kinds(events, "grip")
    ids = [g.entity_id for g in grips]
    assert len(ids) == len(set(ids)) > 10
    assert {g.block for g in grips} == {"left", "right"}
    released = [r.entity_id for r in kinds(events, "release")]
    assert len(released) == len(set(released)) and set(released) <= set(ids)


@pytest.mark.parametrize("reject", [None, "Low"])
def test_rejected_products_are_never_picked(reject):
    """Scores around 0.5 make about half the products the lane's reject type (REJECT, or a
    custom LOW named in another case); no reject is ever gripped and they all fall off."""
    lane = {"lateral": 0.0, "intervals": [0.5], "end": 10.0, "score": {"mean": 0.5, "sd": 0.3},
            "reject_below": 0.5}
    extra = {}
    if reject:
        lane["reject_type"] = "LOW"
        extra["types"] = {"reject": reject}
    model = line([lane], [pickcell(home=[0.5, 0.0, LIFT], **extra)])
    events = traced(model, seed=4)
    bad = (reject or "REJECT").upper()
    created = [e for e in events if e.kind == "entity_created" and e.e_type == bad]
    assert created
    assert all(g.e_type != bad for g in kinds(events, "grip"))
    assert kinds(events, "grip")


def test_a_concurrent_pick_fills_both_cups_in_one_move():
    """The two products of the path test, picked concurrently: the tool turns nowhere (yaw 0
    fits), both cups grip at one instant after one hover hypot(0.3, 0.05) and one descend."""
    tool = {"cups": {"offsets": [[0, -0.1], [0, 0.1]]}}
    cellblock = pickcell(tool=tool, home=[0.3, -0.05, LIFT], pick_mode="concurrent",
                         pick_areas=[area("infeed", width=0.6)],
                         place_areas=[area("collector", width=0.6)])
    lanes = [{"lateral": 0.1, "intervals": [100.0], "end": 1.0},
             {"lateral": -0.1, "intervals": [100.0], "end": 1.0}]
    model = line(lanes, [cellblock], infeed_speed=0.0,
                 entities=[tray(slots={"offsets": [[0, -0.1], [0, 0.1]]})])
    grips = kinds(traced(model), "grip")
    at = PTP_EMPTY * math.hypot(0.3, 0.05) + LIFT_EMPTY * LIFT
    assert sorted(int(g.value) for g in grips) == [0, 1]
    assert [g.t for g in grips] == pytest.approx([at, at], abs=1e-9)


DELTA = {"name": "picker", "structure": "delta", "tcp_speed": 1.0, "tcp_accel": 10.0,
         "params": {"mount_height": 1.5, "base_radius": 0.2, "effector_radius": 0.05,
                    "upper_arm": 0.35, "forearm": 0.8},
         "axes": [{"range": [-40, 90], "speed": 100.0, "accel": 400.0}] * 3}


@pytest.mark.parametrize("base, picks", [([0.3, 0.0], True), ([3.0, 0.0], False)])
def test_a_reach_check_refuses_a_meeting_the_joints_cannot_reach(base, picks):
    """A synthetic delta hanging 1.5 m up meets products on the belt's deck (0.762 m up, an
    area's height is above it: D1803, D1877) when its base stands over the area (the profile
    clock: 1 m/s, 10 m/s2), and never when it stands 3 m away."""
    cellblock = pickcell(robot="picker", timing={}, reach={"at": base},
                         pick_areas=[area("infeed", height=0.0)],
                         place_areas=[area("collector", height=0.0)])
    model = line([{"lateral": 0.0, "intervals": [100.0], "end": 1.0}], [cellblock])
    model["robots"] = [DELTA]
    assert [p.code for p in validate_model_structured(model) if p.severity == "error"] == []
    assert bool(kinds(traced(model), "grip")) is picks


def test_a_bad_cell_is_a_problem():
    model = line([{"lateral": 0.0, "intervals": [1.0], "end": 1.0}],
                 [pickcell(pick_areas=[area("nowhere")], robot="ghost", moves={"lift": -1})])
    found = [p for p in validate_model_structured(model) if p.code == "E_PICKCELL"]
    assert [p.fields["case"] for p in found] == ["setting"]
    model = line([{"lateral": 0.0, "intervals": [1.0], "end": 1.0}],
                 [pickcell(pick_areas=[area("nowhere")], robot="ghost", timing={})])
    model["links"].append({"source": "robot", "target": "out"})
    cases = {p.fields["case"] for p in validate_model_structured(model) if p.code == "E_PICKCELL"}
    assert cases == {"belt", "robot", "links"}


@pytest.mark.slow
def test_a_small_line_misses_its_expected_count_with_a_fixed_seed():
    """Two cells over a 0.25 m/s infeed of three jittered lanes with missing products and
    rejects, placing into 2 x 2 trays on a moving collector; 60 s with seed 11. The count of
    products that fall off the infeed unpicked is this model's own figure (no source line):
    it holds while the cell's logic does."""
    lanes = [{"lateral": lat, "intervals": [0.9, 1.3], "start": 0.2 * k, "end": 55.0,
              "missing": 0.1, "jitter": {"along": 0.01, "lateral": 0.01, "yaw": 10},
              "score": {"mean": 0.8, "sd": 0.2}, "reject_below": 0.5}
             for k, lat in enumerate((-0.12, 0.0, 0.12))]
    tool = {"cups": {"row": {"count": 2, "pitch": 0.06}}}
    cells = [pickcell(name, tool=tool, home=[x, 0.0, LIFT], pick_areas=[area("infeed", width=0.4)],
                      place_areas=[area("collector", width=0.4)], place_mode="concurrent",
                      moves={"lift": LIFT, "tolerance_place": 0.02})
             for name, x in (("first", 0.4), ("second", 0.8))]
    model = line(lanes, cells, infeed_speed=0.25, collector_speed=0.05, pitch=0.25, limit=60.0,
                 entities=[tray(slots={"grid": {"rows": 2, "cols": 2, "pitch": [0.06, 0.08]}})])
    events = traced(model, seed=11)
    fell = [e for e in events if e.kind == "entity_moved" and e.block == "infeed"
            and e.target == "missed"]
    rejects = [e for e in fell if e.e_type == "REJECT"]
    grips = kinds(events, "grip")
    assert len({g.entity_id for g in grips}) == len(grips)
    assert (len(grips), len(fell), len(rejects)) == (38, 92, 4)


def test_a_cell_inside_a_submodel_finds_its_own_belt():
    """Flattening renames the belt `infeed` of an instance `line_1` to `line_1/infeed`, and a
    cell of that instance names it so (D1777); a belt of the parent level is left as written."""
    from nagasim.core import submodels
    inner = {"info": {}, "parameters": [], "annotations": [], "links": [],
             "blocks": [belt("infeed", 0.1), pickcell(pick_areas=[area("infeed")],
                                                     place_areas=[area("collector")])]}
    doc = layout([{"name": "line_1", "type": "SUBMODEL", "position": [0, 0],
                   "params": {"definition": "Line", "arguments": {}}},
                  belt("collector", 0.0)], [], submodels={"Line": inner})
    flat = submodels.flatten(doc)
    (cellblock,) = [b for b in flat["blocks"] if b["type"] == "PICKCELL"]
    assert cellblock["params"]["pick_areas"][0]["belt"] == "line_1/infeed"
    assert cellblock["params"]["place_areas"][0]["belt"] == "collector"
