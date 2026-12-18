"""A mobile cobot on a tour (D1959): an arm fleet with `loads: k` carries up to k parts on one
trip, and each stop at a tending station is the station's own pick or place cycle.

A line In (0) - Lathe (10) - Out (20), the cobot at 1 m/s (10 s a leg), no flat handling time.
A decoy part keeps the one cobot busy from 0 to 20 s (In to Out), so the parts it then serves
are all waiting when it is freed and ride one tour. Every timing below is hand arithmetic.
"""
import pytest

from nagasim import api
from nagasim.core.playback import Timeline
from nagasim.core.trace import TraceRecorder

from conftest import create, dispose, layout, problem_codes, process
from test_tending import ARM, NET, PICK, PLACE, SIM, cobot, station, transport

PLACE_S = 3.3       # PLACE: a 0.8 m move (1.3 s) and a 2 s place


def _model(parts_at_lathe: bool, loads: int = 2, **fleet):
    decoy = [create("c_decoy", e_type="DECOY", max_arrivals=1), station("S_In", "In"),
             transport("t_decoy", "S_Out")]
    lathe = [station("Lathe", "Lathe", place=PLACE, pick=PICK),
             process("machine", "Chuck", 5.0 if parts_at_lathe else 20.0),
             transport("to_out", "S_Out")]
    parts = create("c_parts", e_type="P", max_arrivals=1, entities_per_arrival=2,
                   start_time=0 if parts_at_lathe else 1)
    blocks = [*decoy, *lathe, parts, station("S_Out", "Out"), dispose()]
    links = [("c_decoy", "S_In"), ("S_In", "t_decoy"), ("t_decoy", "dispose_1"),
             ("Lathe", "machine"), ("machine", "to_out"), ("to_out", "dispose_1"),
             ("S_Out", "dispose_1")]
    if parts_at_lathe:
        links.append(("c_parts", "Lathe"))
    else:
        blocks += [station("S_In_P", "In"), transport("to_lathe", "Lathe")]
        links += [("c_parts", "S_In_P"), ("S_In_P", "to_lathe"), ("to_lathe", "dispose_1")]
    return layout(blocks, [{"source": a, "target": b} for a, b in links], network=NET,
                  fleets=[cobot(loads=loads, **fleet)], motion_profiles=[dict(ARM)],
                  resources=[{"name": "Chuck", "capacity": 2}], simulation=dict(SIM))


def _run(doc):
    recorder = TraceRecorder()
    results = api.run_model(doc, replications=1, trace=recorder)
    return results, recorder.events


def test_an_arm_fleet_may_carry_several_loads_but_not_with_exchange():
    assert not {c for c in problem_codes(_model(True)) if "FLEET" in c}
    assert "E_FLEET_ARM" in problem_codes(_model(True, exchange=True))


def test_a_tour_picks_each_part_out_of_its_machine_with_the_pick_cycle():
    """Freed at Out at 20: Lathe at 30, picks 30-31.5 and 31.5-33 (each frees a chuck unit at
    its end), Out at 43, where both parts are set down."""
    results, events = _run(_model(True))
    picks = [(e.t, e.duration) for e in events if e.kind == "tend" and e.state == "pick"]
    # Flat: pytest 9.2 refuses approx on a list of tuples (#2367).
    assert [x for pair in picks for x in pair] == pytest.approx([30.0, 1.5, 31.5, 1.5])
    freed = [e.t for e in events if e.kind == "entity_released" and e.target == "Chuck"]
    assert freed == pytest.approx([31.5, 33.0])
    rows = results["entity_summary"]
    row = rows[rows["Entity Type"] == "P"].iloc[0]
    assert (row["Min Time"], row["Max Time"]) == pytest.approx((43.0, 43.0))
    assert results["fleet_summary"].iloc[0]["Loads per Trip"] > 1.0


def test_a_tour_places_each_part_with_the_place_cycle_and_the_trace_says_when_it_is_handed_over():
    """Freed at Out at 20: In at 40, Lathe at 50; places 50-53.3 and 53.3-56.6. Each part goes
    into the station when its place starts, and its traced ride ends exactly then."""
    _results, events = _run(_model(False))
    places = [(e.t, e.duration) for e in events if e.kind == "tend" and e.state == "place"]
    assert [x for pair in places for x in pair] == pytest.approx([50.0, PLACE_S, 50.0 + PLACE_S, PLACE_S])
    rides = sorted(e.t + e.duration for e in events
                   if e.kind == "entity_moved" and e.target == "Lathe" and e.e_type == "P")
    assert rides == pytest.approx([50.0, 50.0 + PLACE_S])
    # The machine takes each part as its place starts and runs once it ends (D169).
    starts = sorted(e.t for e in events if e.kind == "entity_seized" and e.target == "Chuck")
    assert starts == pytest.approx([50.0, 50.0 + PLACE_S])


def test_a_fleet_trip_traces_its_vehicle_and_playback_keeps_one_nest_per_part():
    """Each carried part's ride names its fleet and unit; playback puts the parts aboard a
    vehicle in nests 0, 1, ... in the order they boarded, from the end of their load to the end
    of their ride, and says when one is in the arm (its unload under way)."""
    _results, events = _run(_model(True))
    rides = [e for e in events if e.kind == "entity_moved" and e.e_type == "P"
             and e.target == "S_Out"]
    assert len(rides) == 2 and all((e.resource, e.unit) == ("Cobot", 0) for e in rides)
    timeline = Timeline(events)
    assert timeline.state_at(31.0)["aboard"] == {}
    first, second = sorted(rides, key=lambda e: e.t)
    assert timeline.state_at(32.0)["aboard"] == {("Cobot", 0): {first.entity_id: (0, False)}}
    assert timeline.state_at(40.0)["aboard"] == {
        ("Cobot", 0): {first.entity_id: (0, False), second.entity_id: (1, False)}}
    assert timeline.state_at(43.5)["aboard"] == {}
    assert timeline.state_at(31.0)["aboard"] == {}       # and back again (a rewind)
