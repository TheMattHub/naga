"""FLOWBELT and CREATE's Lanes mode in a model (catalogue port wave 2, D1765-D1774). Expected
times are worked out by hand in each docstring; the data is synthetic."""
import pytest

from conftest import create, dispose, layout

from nagasim import api
from nagasim.core.schema import ModelValidationError, requires_run_length, validate_model_structured


def flowbelt(name="belt", **params):
    return {"name": name, "description": name, "type": "FLOWBELT", "position": [1, 0],
            "params": {"length": 3.0, "speed": 0.5, **params}}


def line(source, belt, **sim):
    return layout([source, belt, dispose()],
                  [{"source": source["name"], "target": belt["name"]},
                   {"source": belt["name"], "target": "dispose_1"}],
                  simulation={"time_limit": 30, "warmup": 0, "replications": 1, **sim})


def exits(results, e_type=None):
    log = results["entity_log"]
    if e_type is not None:
        log = log[log["Type"] == e_type]
    return sorted(log["Exited At"].dropna().tolist())     # those still on the belt have none


def test_lane_products_ride_the_belt_and_fall_off_its_end():
    """Two lanes, no jitter: lane 0 at 0, 0.3, 1.4, 1.7 (intervals 0.3, 1.1, ended at 2), lane 1
    at 0.5, 1.2 (0.7, ended at 1.5). Length 3 at 0.5 takes 6: they fall off 6 later."""
    lanes = [{"lateral": -0.2, "intervals": [0.3, 1.1], "end": 2.0},
             {"lateral": 0.2, "intervals": [0.7], "start": 0.5, "end": 1.5}]
    model = line(create(arrival_mode="Lanes", lanes=lanes), flowbelt())
    assert [p.code for p in validate_model_structured(model) if p.severity == "error"] == []
    results = api.run_model(model, replications=1, seed=3)
    assert exits(results) == pytest.approx([6.0, 6.3, 6.5, 7.2, 7.4, 7.7])


def test_lane_jitter_moves_the_exit_and_is_reproducible_with_a_seed():
    """Along jitter j puts a product j downstream at entry, so it leaves j / 0.5 sooner; one
    seed gives the same exits twice, and each lies within 0.05 / 0.5 = 0.1 of 6 + its arrival."""
    lanes = [{"lateral": 0.0, "intervals": [1.0], "end": 4.0,
              "jitter": {"along": 0.05, "lateral": 0.03, "yaw": 5}}]
    model = line(create(arrival_mode="Lanes", lanes=lanes), flowbelt())
    first = exits(api.run_model(model, replications=1, seed=9))
    assert first == exits(api.run_model(model, replications=1, seed=9))
    assert len(first) == 4
    for k, t in enumerate(first):
        assert abs(t - (6.0 + k)) <= 0.1 + 1e-9
    assert first != pytest.approx([6.0, 7.0, 8.0, 9.0])


def test_low_scores_become_the_reject_type_and_types_take_turns():
    """sd 0 makes every score its mean: 0.3 under reject_below 0.5 rejects every product; with
    no reject the types take turns A, B, A."""
    lanes = [{"lateral": 0.0, "intervals": [1.0], "end": 3.0, "score": {"mean": 0.3, "sd": 0},
              "reject_below": 0.5, "reject_type": "LOW"}]
    log = api.run_model(line(create(arrival_mode="Lanes", lanes=lanes), flowbelt()),
                        replications=1)["entity_log"]
    assert set(log["Type"]) == {"LOW"}
    lanes = [{"lateral": 0.0, "intervals": [1.0], "end": 3.0, "types": ["A", "B"]}]
    log = api.run_model(line(create(arrival_mode="Lanes", lanes=lanes), flowbelt()),
                        replications=1)["entity_log"].sort_values("Exited At")
    assert list(log["Type"]) == ["A", "B", "A"]


def test_a_chain_pitch_spawns_carriers_on_its_own():
    """Pitch 0.5 at 0.5: a carrier every 1 from 0; with a time limit of 10 those spawned at
    0..4 have fallen off (6 later) by 10; the CREATE brings nothing (max_arrivals 1, started
    after the limit)."""
    model = line(create(max_arrivals=1, start_time=50), flowbelt(pitch=0.5, pitch_type="Tray"),
                 time_limit=10)
    assert exits(api.run_model(model, replications=1), "TRAY") == pytest.approx(
        [6.0, 7.0, 8.0, 9.0, 10.0])


def test_a_curved_path_sets_the_length_in_the_belts_unit():
    """A path of 1000 mm straight and 2000 mm straight in millimetres is 3 m: at 0.5 m per
    time unit a product takes 6."""
    belt = flowbelt(length=0.0, length_unit="millimeters",
                    path=[{"straight": 1000}, {"straight": 2000}])
    model = line(create(max_arrivals=1), belt)
    assert exits(api.run_model(model, replications=1)) == pytest.approx([6.0])


def test_a_millimetre_model_keeps_the_belt_its_length():
    """#2171: the engine's base length is the metre. A 3000 mm belt at 500 mm per time unit
    takes 6 (it took 0.006 when the belt read the model's unit as its base), with a straight
    `length` and with a `path`; a product at lateral 100 mm stands 0.1 m off the line."""
    for belt in (flowbelt(length=3000.0, speed=500.0),
                 flowbelt(length=0.0, speed=500.0, path=[{"straight": 1000}, {"straight": 2000}])):
        lanes = [{"lateral": 100.0, "intervals": [10.0], "end": 1.0}]
        model = line(create(arrival_mode="Lanes", lanes=lanes), belt, length_unit="millimeters")
        assert exits(api.run_model(model, replications=1)) == pytest.approx([6.0])
    from nagasim.core.sim_runner import setup_run
    env, built = setup_run(model, seed=0, run_len=3.0, warmup=0.0)
    env.run(until=3.0)
    (item,) = built.blocks["belt"].belt.items
    assert item.lateral == pytest.approx(0.1)
    assert built.blocks["belt"].belt.track.pose(1.5, item.lateral).y == pytest.approx(-0.1)


def test_bad_lanes_and_a_bad_path_are_problems():
    model = line(create(arrival_mode="Lanes", lanes=[{"intervals": []}]),
                 flowbelt(path=[{"straight": 0}]))
    codes = {p.code for p in validate_model_structured(model)}
    assert {"E_ARRIVAL_LANES", "E_FLOWBELT"} <= codes


def test_every_model_with_a_flow_belt_needs_a_run_length():
    """D1775: a belt keeps wake-ups a pick or a speed change has made needless (D1766), so a
    model with a FLOWBELT, even with no pitch and lanes that end, never runs without a length:
    the run's end is the limit, never such a wake-up."""
    lanes = [{"lateral": 0.0, "intervals": [1.0], "end": 2.0}]
    model = line(create(arrival_mode="Lanes", lanes=lanes), flowbelt(), time_limit=None)
    assert requires_run_length(model)
    with pytest.raises(ModelValidationError, match="run length"):
        api.run_model(model, replications=1)
    model["simulation"]["time_limit"] = 9
    log = api.run_model(model, replications=1)["entity_log"]
    assert sorted(log["Exited At"].tolist()) == pytest.approx([6.0, 7.0])


def test_a_create_naming_an_unknown_population_is_still_a_problem():
    """#2170: wave 2 put the FLOWBELT check between the CREATE's arrival check and its
    population check, so the population was checked on belts only; a CREATE's is again."""
    model = line(create(population="ghosts"), flowbelt())
    assert "E_POPULATION_UNKNOWN" in {p.code for p in validate_model_structured(model)}
