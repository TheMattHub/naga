"""Vehicle spacing (D1729, D1731-D1735): opt-in room per vehicle on the path network.

Small purpose-built networks, each run to the end: every entity leaves (no deadlock and no
vehicle left blocking for ever) and no two vehicle footprints overlap at any sample of the
replay the 3D view draws. With spacing off nothing changes: the bundled models' results and
traces are the same with `traffic` absent or off.
"""
import hashlib
import json
import math
from pathlib import Path

import pytest

from nagasim import api, state
from nagasim.core.network import build_network, point_on_path
from nagasim.core.playback import Timeline
from nagasim.core.trace import TraceRecorder

from conftest import create, dispose, layout
from test_network import fleet, route, station, transport

LENGTH, GAP = 4.0, 1.0
PITCH = LENGTH + GAP
TRAFFIC = {"spacing": True, "gap_m": GAP}
MODELS = Path(__file__).resolve().parents[1] / "nagasim" / "models"


def _net(nodes, segments):
    """Nodes `(name, x, y[, capacity])` in metres, segments `(from, to, two_way[, single
    track])`."""
    out = []
    for name, x, y, *capacity in nodes:
        out.append({"name": name, "x": x, "y": y})
        if capacity and capacity[0]:
            out[-1]["capacity"] = capacity[0]
    return {"nodes": out,
            "segments": [{"from": a, "to": b, "two_way": two_way,
                          **({"single_track": True} if one_lane and one_lane[0] else {})}
                         for a, b, two_way, *one_lane in segments],
            "traffic": dict(TRAFFIC)}


def _flows(net, fleets, flows, limit=400.0):
    """One CREATE per flow `(name, count, every, pick-up node, drop node, fleet)`: each entity
    is carried by that fleet's TRANSPORT from a station at the pick-up node to one at the drop
    node."""
    blocks, links, sequences = [], [], []
    for k, (name, count, every, at, to, by) in enumerate(flows):
        pick, drop, carry = f"S{name}", f"D{name}", f"carry{name}"
        blocks += [create(f"c{name}", max_arrivals=count, dist_params={"value": every},
                          sequence=name),
                   station(pick, at, position=(2, k)), transport(carry, by, position=(3, k)),
                   station(drop, to, position=(4, k))]
        links += [{"source": f"c{name}", "target": "route_1"},
                  {"source": pick, "target": carry}, {"source": carry, "target": "dispose_1"},
                  {"source": drop, "target": "dispose_1"}]
        sequences.append({"name": name, "steps": [{"station": pick}, {"station": drop}]})
    links.append({"source": "route_1", "target": "dispose_1"})
    return layout([*blocks, route(), dispose()], links, network=net,
                  fleets=[fleet(name, **{"length_m": LENGTH, "speed": 2.0, "speed_empty": 2.0,
                                         "load_time": "1", "unload_time": "1", **spec})
                          for name, spec in fleets],
                  sequences=sequences,
                  simulation={"time_limit": limit, "warmup": 0, "replications": 1})


def _run(model):
    recorder = TraceRecorder()
    results = api.run_model(model, replications=1, trace=recorder)
    return results, recorder.events


def _footprint(m):
    """A vehicle row's plan rectangle (the heading is -yaw), as #2138's test draws it."""
    from nagasim.scene import scene3d

    a = math.radians(-m.yaw)
    c, s = math.cos(a), math.sin(a)
    hl, hw = m.length_m / 2, scene3d.MOVER_WIDTH_SHARE * m.length_m / 2
    return [(m.x + dx * c - dz * s, m.z + dx * s + dz * c)
            for dx, dz in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw))]


def _apart(p, q) -> bool:
    for poly in (p, q):
        for i in range(4):
            (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % 4]
            ax, ay = y2 - y1, x1 - x2
            a, b = [ax * x + ay * y for x, y in p], [ax * x + ay * y for x, y in q]
            if max(a) <= min(b) + 1e-6 or max(b) <= min(a) + 1e-6:
                return True
    return False


def _overlaps(model, events, end, step=0.25):
    """(t, unit, unit) for every sample where two vehicles' drawn footprints overlap."""
    from nagasim.core.document import ModelDocument
    from nagasim.scene import frames3d

    sampler = frames3d.ViewSampler(ModelDocument(json.loads(json.dumps(model))), events)
    hits = []
    for k in range(int(end / step)):
        movers = sampler.frame(k * step)[0].movers
        hits += [(k * step, a.unit, b.unit) for i, a in enumerate(movers) for b in movers[i + 1:]
                 if not _apart(_footprint(a), _footprint(b))]
    return hits


def _positions(model, events, t):
    """{(fleet, unit): (x, y)} on the plan at *t*, from the playback alone."""
    network = build_network(model["network"])
    movers = Timeline(events).state_at(t)["movers"]
    return {key: point_on_path(network, path, progress)
            for key, (path, progress, _state) in movers.items()}


def _exited(results) -> int:
    return len(results["entity_log"]["Exited At"].dropna())


def _end(events) -> float:
    return max(e.t for e in events)


# ----------------------------------------------------------------- a lane: following, queueing
def _lane(drop_capacity=None, unload="1", count=6, vehicles=3):
    """A one-way loop: the top row A-B-C-D (20 m apart, y = 0) out, back along y = -20. The
    vehicles start at A (placed on the nearest free nodes, D1731); parts picked at A, dropped
    at D."""
    net = _net([("A", 0, 0), ("B", 20, 0), ("C", 40, 0), ("D", 60, 0, drop_capacity),
                ("E", 60, -20), ("F", 0, -20)],
               [("A", "B", False), ("B", "C", False), ("C", "D", False), ("D", "E", False),
                ("E", "F", False), ("F", "A", False)])
    model = _flows(net, [("F", {"count": vehicles, "home": "A", "unload_time": unload})],
                   [("AD", count, 0.5, "A", "D", "F")])
    return model


def test_a_follower_keeps_a_vehicle_length_and_the_gap_behind_on_a_shared_lane():
    """On the straight top row every two vehicles stay at least a pitch (length + gap) apart,
    centre to centre, at every sample; all six parts arrive and no footprints overlap."""
    model = _lane()
    results, events = _run(model)
    assert _exited(results) == 6
    end = _end(events)
    closest = math.inf
    for k in range(int(end / 0.1)):
        on_row = [x for x, y in _positions(model, events, k * 0.1).values() if abs(y) < 1e-6]
        closest = min([closest] + [abs(a - b) for i, a in enumerate(on_row) for b in on_row[i + 1:]])
    assert closest >= PITCH - 1e-6
    assert closest < 2 * PITCH          # they did follow closely: the rule bound, not luck
    assert _overlaps(model, events, end) == []


def test_vehicles_queue_on_the_approach_to_a_busy_spot_of_capacity_one():
    """D takes one vehicle at a time and unloading there takes 30: the others wait in line on
    C->D behind it, never on it, and every part still arrives."""
    model = _lane(drop_capacity=1, unload="30", vehicles=5)
    results, events = _run(model)
    assert _exited(results) == 6
    end = _end(events)
    queued = 0
    for k in range(int(end / 0.5)):
        where = _positions(model, events, k * 0.5).values()
        at_d = [p for p in where if math.dist(p, (60, 0)) < 1e-6]
        on_approach = [p for p in where if abs(p[1]) < 1e-6 and 40 <= p[0] < 60 - 1e-6]
        assert len(at_d) <= 1
        if at_d:
            queued = max(queued, len(on_approach))
    assert queued >= 2
    assert _overlaps(model, events, end) == []


# ----------------------------------------------------------------- one lane, both ways
def _meeting(single_track=False):
    """A-B (40 m) is two-way; a one-way loop at each end. F1 starts at WN and carries WN -> EN,
    F2 starts at ES and carries ES -> WS: they meet head-on on A-B, both ways, three times each."""
    net = _net([("A", 0, 0), ("B", 40, 0), ("WN", -20, 15), ("WS", -20, -15),
                ("EN", 60, 15), ("ES", 60, -15)],
               [("A", "B", True, single_track), ("A", "WN", False), ("WN", "WS", False),
                ("WS", "A", False), ("B", "ES", False), ("ES", "EN", False), ("EN", "B", False)])
    return _flows(net, [("F1", {"home": "WN"}), ("F2", {"home": "ES"})],
                  [("E", 3, 1.0, "WN", "EN", "F1"), ("W", 3, 1.0, "ES", "WS", "F2")])


def _most_inside_a_b(model, events) -> int:
    most = 0
    for k in range(int(_end(events) / 0.1)):
        inside = [p for p in _positions(model, events, k * 0.1).values()
                  if abs(p[1]) < 1e-6 and 1e-6 < p[0] < 40 - 1e-6]
        most = max(most, len(inside))
    return most


def test_a_head_on_pair_takes_a_single_track_segment_in_turn():
    """Never two vehicles inside a single-track A-B at once (D1734: one lane, passing at nodes),
    every part arrives, and no footprints overlap."""
    model = _meeting(single_track=True)
    results, events = _run(model)
    assert _exited(results) == 6
    assert _most_inside_a_b(model, events) == 1
    assert _overlaps(model, events, _end(events)) == []


def test_a_head_on_pair_passes_on_a_two_way_segment_of_two_lanes():
    """By default a two-way segment is two lanes (D1734): the pair is on A-B at once, and the view
    draws each on its own side, so their footprints never overlap (#2141)."""
    model = _meeting()
    results, events = _run(model)
    assert _exited(results) == 6
    assert _most_inside_a_b(model, events) == 2
    assert _overlaps(model, events, _end(events), step=0.05) == []


def test_two_one_way_segments_between_the_same_nodes_are_two_lanes():
    """A-B drawn as A->B plus B->A (D1734): the pair passes on it at once."""
    model = _meeting()
    model["network"]["segments"] = [s for s in model["network"]["segments"]
                                    if (s["from"], s["to"]) != ("A", "B")]
    model["network"]["segments"] += [{"from": "A", "to": "B", "two_way": False},
                                     {"from": "B", "to": "A", "two_way": False}]
    results, events = _run(model)
    assert _exited(results) == 6
    assert _most_inside_a_b(model, events) == 2


def _swap(single_track):
    net = _net([("X", 0, 0), ("Y", 30, 0)], [("X", "Y", True, single_track)])
    model = _flows(net, [("F1", {"home": "X"}), ("F2", {"home": "Y"})],
                   [("R", 1, 1.0, "X", "Y", "F1"), ("L", 1, 1.0, "Y", "X", "F2")])
    model["fleets"][0]["load_time"] = model["fleets"][1]["load_time"] = "0"
    return model


def test_two_vehicles_swapping_dead_ends_on_a_single_track_stop_with_a_named_deadlock():
    """X-Y is single track between two dead ends; the vehicle at each end must go to the other
    at once: neither can, and the run stops naming both (D1733) instead of hanging."""
    with pytest.raises(Exception) as caught:
        api.run_model(_swap(True), replications=1)
    text = str(caught.value) + str(caught.value.__cause__ or "")
    assert "deadlock" in text and "F1#0" in text and "F2#0" in text and "D1733" in text


def test_an_idle_vehicle_with_no_way_out_stops_the_run_with_a_named_deadlock():
    """D1744: F1 stands idle at the dead end X with nothing to do; F2 must deliver there over the
    single track S-X and waits at S, the only way out of X. Neither can move: the run stops
    naming the idle vehicle instead of waiting for ever."""
    net = _net([("S", 0, 0), ("X", 30, 0)], [("S", "X", True, True)])
    model = _flows(net, [("F1", {"home": "X"}), ("F2", {"home": "S"})],
                   [("in", 1, 1.0, "S", "X", "F2")])
    with pytest.raises(Exception) as caught:
        api.run_model(model, replications=1)
    text = str(caught.value) + str(caught.value.__cause__ or "")
    assert "deadlock" in text and "F1#0 stands idle at node 'X'" in text and "F2#0" in text


def test_vehicles_with_no_free_node_at_the_start_stand_along_a_lane():
    """D1746: three vehicles start at A on a two-node network: one on A, one on B, the third on
    the nearest free slot of a lane, from which its first drive goes on. Every part arrives and
    no footprints overlap."""
    net = _net([("A", 0, 0), ("B", 40, 0)], [("A", "B", True)])
    model = _flows(net, [("F", {"count": 3, "home": "A"})], [("AB", 4, 2.0, "A", "B", "F")])
    results, events = _run(model)
    assert _exited(results) == 4
    starts = sorted(_positions(model, events, 0.0).values())
    assert starts[0] == (0, 0) and starts[-1] == (40, 0) and 0 < starts[1][0] < 40
    assert _overlaps(model, events, _end(events), step=0.05) == []


def test_two_vehicles_swap_dead_ends_on_two_lanes():
    model = _swap(False)
    results, events = _run(model)
    assert _exited(results) == 2
    assert _overlaps(model, events, _end(events), step=0.05) == []


# ----------------------------------------------------------------- a cycle round a block
def test_four_vehicles_drive_round_a_block_at_once_without_locking_up():
    """A 20 m square, one way round, a corner each for four vehicles; each carries a part from
    its corner to the opposite one, all four at t = 0, twice. Every part arrives."""
    net = _net([("A", 0, 0), ("B", 20, 0), ("C", 20, 20), ("D", 0, 20)],
               [("A", "B", False), ("B", "C", False), ("C", "D", False), ("D", "A", False)])
    model = _flows(net, [("F", {"count": 4, "home": "A"})],
                   [("AC", 2, 3.0, "A", "C", "F"), ("BD", 2, 3.0, "B", "D", "F"),
                    ("CA", 2, 3.0, "C", "A", "F"), ("DB", 2, 3.0, "D", "B", "F")])
    results, events = _run(model)
    assert _exited(results) == 8
    starts = sorted(_positions(model, events, 0.0).values())
    assert starts == [(0, 0), (0, 20), (20, 0), (20, 20)]      # one a corner (D1731)
    assert _overlaps(model, events, _end(events)) == []


def test_an_idle_vehicle_in_the_way_moves_on_when_it_goes_idle_after_the_wait_began():
    """The vehicle that unloads at C goes idle there while the next one already waits for C:
    it steps aside to D (D1732), so the waiting one gets C and every part arrives."""
    net = _net([("A", 0, 0), ("B", 20, 0), ("C", 40, 0), ("D", 60, 0), ("E", 60, -20),
                ("F", 0, -20)],
               [("A", "B", False), ("B", "C", False), ("C", "D", False), ("D", "E", False),
                ("E", "F", False), ("F", "A", False)])
    model = _flows(net, [("F", {"count": 2, "home": "A", "unload_time": "90"})],
                   [("AC", 2, 0.0, "A", "C", "F")])
    results, events = _run(model)
    assert _exited(results) == 2
    idle_moves = [e.path for e in events if e.kind == "mover_moved" and e.state == "empty"
                  and e.path and e.path[0] == "C"]
    assert idle_moves                              # the first one left C empty, to make room
    assert _overlaps(model, events, _end(events)) == []


# ----------------------------------------------------------------- off: as before
def _digest(model):
    recorder = TraceRecorder()
    results = api.run_model(model, replications=1, trace=recorder)
    h = hashlib.sha256()
    for key in sorted(results):
        value = results[key]
        h.update(key.encode())
        h.update((value.to_csv() if hasattr(value, "to_csv") else repr(value)).encode())
    return h.hexdigest(), hashlib.sha256(repr(recorder.events).encode()).hexdigest()


@pytest.mark.parametrize("name", ["warehouse_forklifts", "terminal_electrification"])
def test_spacing_off_gives_the_same_results_and_trace_as_no_traffic_section(name):
    model = json.loads((MODELS / f"{name}.json").read_text(encoding="utf-8"))
    model["simulation"]["time_limit"] = min(model["simulation"]["time_limit"] or 200, 200)
    model["network"].pop("traffic", None)
    plain = _digest(model)
    model["network"]["traffic"] = {"spacing": False, "gap_m": 3.0}
    assert _digest(model) == plain


def test_a_state_of_a_spaced_model_is_refused_by_name():
    """D1735: the room a vehicle holds has no words in a state yet."""
    with pytest.raises(state.StateError) as caught:
        state.take(_lane(), 3.0)
    assert caught.value.code == "E_STATE_UNSUPPORTED"
    assert "vehicle spacing" in caught.value.message


def test_segment_capacities_and_spacing_together_are_refused():
    model = _lane()
    model["network"]["segments"][0]["capacity"] = 1
    with pytest.raises(Exception, match="capacit"):
        api.run_model(model, replications=1)


def test_a_vehicle_bound_for_a_taken_bay_waits_clear_of_its_junction():
    """#2142, D1747, as the port's charger bays: the bay B hangs off T1 on a one-way loop, after
    the turns T3 and T2, each 3 m before the next, on a 6 m spur (a pitch is 5 m). F1 is idle in B; F2 carries a
    part from A into B. Passing T3 would take T2 too (D1743), whose room blocks T1, F1's way
    out: F2 takes T1's room only with the spur and the bay, so it waits short of it."""
    net = _net([("A", 0, 0), ("T3", 0, -9), ("T2", 0, -12), ("T1", 0, -15), ("Q", 0, -27),
                ("R", 20, -27), ("U", 20, 0), ("B", -6, -15)],
               [("A", "T3", False), ("T3", "T2", False), ("T2", "T1", False), ("T1", "Q", False),
                ("Q", "R", False),
                ("R", "U", False), ("U", "A", False), ("T1", "B", True)])
    model = _flows(net, [("F1", {"home": "B"}), ("F2", {"home": "A"})],
                   [("in", 1, 1.0, "A", "B", "F2")])
    results, events = _run(model)
    assert _exited(results) == 1
    assert _overlaps(model, events, _end(events), step=0.05) == []


def test_a_vehicle_on_a_taken_bays_junction_turns_off_it_and_waits_clear():
    """#2256, D1962's test hall: W stands on J, the junction of the bay B, and must deliver into
    B while F1 loads there and then leaves through J. Waiting on J, W shut F1 in and the run
    stopped with a deadlock; W first drives on off J and waits for the bay clear of it."""
    net = _net([("A", 0, 0), ("J", 20, 0), ("C", 40, 0), ("B", 20, 6)],
               [("A", "J", True), ("J", "C", True), ("J", "B", True)])
    model = _flows(net, [("W", {"home": "J"}), ("F1", {"home": "B", "load_time": "20"})],
                   [("in", 1, 1.0, "J", "B", "W"), ("out", 1, 1.0, "B", "A", "F1")])
    results, events = _run(model)
    assert _exited(results) == 2
    assert _overlaps(model, events, _end(events), step=0.05) == []


def test_a_vehicle_turning_off_a_junction_over_single_track_waits_at_the_far_node():
    """#2256 follow-up: J's other neighbours lie over single-track segments. Out to A and back
    is two runs, not one; taken as one, W reserved the way back, the junction and the bay
    before it left J, and shut F1 in as before."""
    net = _net([("A", 0, 0), ("J", 20, 0), ("C", 40, 0), ("B", 20, 6), ("A2", -20, 0),
                ("C2", 60, 0)],
               [("A2", "A", True), ("A", "J", True, True), ("J", "C", True, True),
                ("C", "C2", True), ("J", "B", True)])
    model = _flows(net, [("W", {"home": "J"}), ("F1", {"home": "B", "load_time": "20"})],
                   [("in", 1, 1.0, "J", "B", "W"), ("out", 1, 1.0, "B", "C2", "F1")])
    results, events = _run(model)
    assert _exited(results) == 2
    assert _overlaps(model, events, _end(events), step=0.05) == []


def test_two_vehicles_on_neighbouring_taken_junctions_do_not_turn_onto_each_other():
    """#2256 follow-up: J1 and J2 lie 8 m apart, each with a taken bay and a vehicle bound for
    it. Each turned towards the other's junction (the through neighbour), whose short way out
    carries on into its own room, so neither left; each now takes the dead end beyond."""
    nodes = [("A", 0, 0), ("J1", 20, 0), ("J2", 28, 0), ("C", 48, 0), ("B1", 20, 6),
             ("B2", 28, 6)]
    segs = [("A", "J1", True), ("J1", "J2", True), ("J2", "C", True), ("J1", "B1", True),
            ("J2", "B2", True)]
    model = _flows(_net(nodes, segs),
                   [("W1", {"home": "J1"}), ("W2", {"home": "J2"}),
                    ("F1", {"home": "B1", "load_time": "20"}),
                    ("F2", {"home": "B2", "load_time": "20"})],
                   [("a", 1, 1.0, "J1", "B1", "W1"), ("b", 1, 1.0, "J2", "B2", "W2"),
                    ("c", 1, 1.0, "B1", "C", "F1"), ("d", 1, 1.0, "B2", "A", "F2")])
    results, events = _run(model)
    assert _exited(results) == 4
    assert _overlaps(model, events, _end(events), step=0.05) == []


def test_a_vehicle_with_no_neighbour_clear_of_its_junction_keeps_its_route(monkeypatch):
    """#2256 follow-up: J1 and J2, 8 m apart, are each other's only neighbour besides their
    bays. Turning onto the other junction carries on into its own room, so no turn waits clear
    and each vehicle keeps its route; the run stops with the named deadlock."""
    from nagasim.core import movers
    taken = []
    clear = movers.MoverFleet._clear_junction

    def spy(self, mover, path, segments, speed):
        out = clear(self, mover, path, segments, speed)
        taken.append(list(out[0]))
        return out

    monkeypatch.setattr(movers.MoverFleet, "_clear_junction", spy)
    nodes = [("J1", 20, 0), ("J2", 28, 0), ("B1", 20, 6), ("B2", 28, 6)]
    segs = [("J1", "J2", True), ("J1", "B1", True), ("J2", "B2", True)]
    model = _flows(_net(nodes, segs),
                   [("W1", {"home": "J1"}), ("W2", {"home": "J2"}),
                    ("F1", {"home": "B1", "load_time": "20"}),
                    ("F2", {"home": "B2", "load_time": "20"})],
                   [("a", 1, 1.0, "J1", "B1", "W1"), ("b", 1, 1.0, "J2", "B2", "W2"),
                    ("c", 1, 1.0, "B1", "J2", "F1"), ("d", 1, 1.0, "B2", "J1", "F2")])
    with pytest.raises(Exception, match="deadlock"):
        _run(model)
    assert ["J1", "B1"] in taken and ["J2", "B2"] in taken
    assert not any(len(path) > 2 and path[-1] in ("B1", "B2") for path in taken)


def test_a_bay_whose_only_way_out_is_where_its_vehicle_goes_stops_with_a_named_deadlock():
    """#2256 follow-up, a limit: J's only other neighbour is A, a single-track dead end F1 is
    bound for. No place lets the two pass, so the run stops with the named deadlock (now with
    W waiting in A rather than on J), not with a hang."""
    net = _net([("A", 0, 0), ("J", 20, 0), ("B", 20, 6)],
               [("A", "J", True, True), ("J", "B", True)])
    model = _flows(net, [("W", {"home": "J"}), ("F1", {"home": "B", "load_time": "20"})],
                   [("in", 1, 1.0, "J", "B", "W"), ("out", 1, 1.0, "B", "A", "F1")])
    with pytest.raises(Exception, match="deadlock .* vehicle spacing is locked"):
        _run(model)


def test_a_node_shared_by_capacity_takes_a_second_vehicle_while_the_first_works_there():
    """D1748: C holds two (an apron, a bank of charge points). F1 unloads there for 100 s; F2,
    coming from A, drives up the approach and onto C beside it instead of queueing behind C until
    F1 leaves, so F2's part is out long before F1's."""
    net = _net([("A", 0, 0), ("B", 20, 0), ("C", 40, 0, 2), ("D", 60, 0)],
               [("A", "B", True), ("B", "C", True), ("C", "D", True)])
    model = _flows(net, [("F1", {"home": "B", "unload_time": "100"}), ("F2", {"home": "A"})],
                   [("slow", 1, 1.0, "B", "C", "F1"), ("quick", 1, 1.0, "A", "C", "F2")])
    results, _events = _run(model)
    exits = sorted(results["entity_log"]["Exited At"].dropna())
    assert len(exits) == 2 and exits[0] < 60 < 100 < exits[1]


# ------------------------------------------------------------- stepping aside (#2144)
def _room(nodes, segments, capacity=None):
    """A bare `Spacing` on *nodes* / *segments* (as `_net`), no run: for the yield rules."""
    import simpy
    from nagasim.core.spacing import Spacing

    class Vehicle:                      # what the yield rules read of a mover
        def __init__(self, name, node, state="idle", driving=False):
            self.name, self.node, self.state, self.driving = name, node, state, driving

    net = _net(nodes, segments)
    sp = Spacing(simpy.Environment(), build_network(net), net["traffic"], [(LENGTH, 2.0)],
                 capacity or {})
    return sp, Vehicle


def test_a_vehicle_steps_out_of_a_bay_only_as_far_as_the_junction_a_waiting_vehicle_holds():
    """#2144: Y stands idle in bay T at the end of a spur from J; S comes up the spur for T, and
    W waits on J. Every way out of the bay passes J, so Y stops there (the drive waits for J as
    for any node it passes), not 300 m on at K and back: that detour was half the terminal's
    extra empty driving."""
    sp, vehicle = _room([("A", 0, 0), ("J", 40, 0), ("K", 340, 0), ("T", 40, 40)],
                        [("A", "J", True), ("J", "K", True), ("J", "T", True)])
    y, s, w = vehicle("Y", "T"), vehicle("S", "J", state="loaded", driving=True), \
        vehicle("W", "A", state="empty", driving=True)
    sp._take(y, ("n", "T"))
    sp._take(w, ("n", "J"))
    spur = sp.route(["J", "T"], [next(g for g in sp.network.segments if {g.a, g.b} == {"J", "T"})])
    sp._take(s, spur[8].slot)                               # S is on the spur, bound for T
    sp.waiting[s] = [s, [stop.slot for stop in spur[9:]], False, sp.env.event(), 0.0]
    assert not sp._free(y, ("n", "J"))
    assert sp.yield_target(y, s) == "J"


def test_vehicles_on_a_node_shared_by_capacity_are_not_sent_aside_for_its_approach():
    """#2144, D1748: P holds three; X stands idle on it. The slot next to P is held by Z, so S
    waits for it; only Z keeps S off it: X, sharing P by design, is not asked to step aside
    (it was sent 700 m up the road from the terminal's carrier park)."""
    sp, vehicle = _room([("P", 0, 0), ("B", 40, 0)], [("P", "B", True)], capacity={"P": 3})
    x, z, s = vehicle("X", "P"), vehicle("Z", "B"), vehicle("S", "P")
    sp._take(x, ("n", "P"))
    sp._take(s, ("n", "P"))
    lane = sp.route(["P", "B"], sp.network.segments)
    sp._take(z, lane[1].slot)
    assert sp.blockers(s, [lane[1].slot]) == [z]


# ------------------------------------------------------------------- lane size (D1832)
def _problems(model, code):
    from nagasim.core.document import ModelDocument

    return [p for p in ModelDocument(json.loads(json.dumps(model))).problems() if p.code == code]


def _lane_offsets(events) -> set:
    return {round(e.y0, 6) for e in events if e.kind == "mover_moved" and e.y0}


def test_a_segment_whose_lanes_are_narrower_than_the_vehicles_is_warned_with_the_size_it_needs():
    """D1832 (Matteo, 9 Dec): A-B's lanes are 1 m, the vehicles 1.8 m wide (0.45 of 4 m) plus the
    1 m gap. They still pass there (D1742 kept), drawn 1 m apart, and the warning names the
    segment, the fleet and the 2.8 m the lanes need."""
    model = _meeting()
    model["network"]["segments"][0]["lane_width_m"] = 1.0
    (found,) = _problems(model, "W_NETWORK_LANE_NARROW")
    assert found.path == "/network/segments/0/lane_width_m"
    assert "A<->B" in found.message and "'F1'" in found.message and "2.8 m" in found.hint
    results, events = _run(model)
    assert _exited(results) == 6 and _most_inside_a_b(model, events) == 2
    assert 0.5 in _lane_offsets(events)


def test_the_network_lane_size_is_warned_once_for_every_segment_it_is_too_narrow_for():
    model = _meeting()
    model["network"]["traffic"]["lane_width_m"] = 2.0
    (found,) = _problems(model, "W_NETWORK_LANE_NARROW")
    assert found.path == "/network/traffic/lane_width_m" and "1 two-lane segment (A<->B)" in found.message


def test_lanes_wide_enough_or_left_to_their_default_raise_no_warning_and_change_nothing():
    """Absent, a lane is the widest vehicle plus the gap (2.8 m: drawn 1.4 m off the centre
    line); stated at that size, the run is the same event for event."""
    default = _meeting()
    stated = _meeting()
    stated["network"]["traffic"]["lane_width_m"] = 2.8
    assert _problems(default, "W_NETWORK_LANE_NARROW") == _problems(stated, "W_NETWORK_LANE_NARROW") == []
    (_r1, a), (_r2, b) = _run(default), _run(stated)
    assert _lane_offsets(a) == {1.4} and [repr(e) for e in a] == [repr(e) for e in b]


def test_vehicles_that_start_on_a_lane_are_warned_of_by_name():
    """D1832: D1746 places the third vehicle on a lane, and the run says so, naming it."""
    net = _net([("A", 0, 0), ("B", 40, 0)], [("A", "B", True)])
    model = _flows(net, [("F", {"count": 3, "home": "A"})], [("AB", 4, 2.0, "A", "B", "F")])
    results, _events = _run(model)
    (found,) = [p for p in results.run_problems if p.code == "W_NETWORK_START_ON_LANE"]
    assert "1 of its 3 vehicles start on a lane" in found.message and "(F#2)" in found.message
    results, _events = _run(_meeting())
    assert not [p for p in results.run_problems if p.code == "W_NETWORK_START_ON_LANE"]


# ------------------------------------------------------------ the time spent waiting (D2110)
def _trace_waits(events, warmup=0.0) -> dict:
    """{(from, to): time} read back from the playback alone: a spaced vehicle that waits stands
    still (a stationary `mover_moved`, loaded or empty) and then drives on in the same state,
    along the segment it waited for; only the part after *warmup* counts."""
    moves: dict = {}
    for e in events:
        if e.kind == "mover_moved":
            moves.setdefault((e.resource, e.entity_id), []).append(e)
    out: dict = {}
    for row in moves.values():
        for a, b in zip(row, row[1:]):
            if a.duration == 0 and a.state in ("loaded", "empty") and b.state == a.state:
                waited = b.t - max(a.t, warmup)
                if waited > 0:
                    out[tuple(b.path)] = out.get(tuple(b.path), 0.0) + waited
    return out


def _segment_of(names, path) -> str:
    a, b = path
    return next(n for n in (f"{a}->{b}", f"{a}<->{b}", f"{b}<->{a}") if n in names)


@pytest.mark.parametrize("case, warmup", [("queue", 0.0), ("queue", 100.0), ("head_on", 0.0),
                                          ("two_lanes", 0.0)])
def test_traffic_waits_match_the_playback_and_add_up_to_the_fleets(case, warmup):
    """D2098, D2110: each segment's `Wait Time` is what the playback shows vehicles standing
    before they drive along it, after the warm-up, and the fleets' `Traffic Wait %` of their
    vehicle time add up to the same total. Two lanes never wait."""
    model = {"queue": lambda: _lane(drop_capacity=1, unload="30", vehicles=5),
             "head_on": lambda: _meeting(single_track=True), "two_lanes": _meeting}[case]()
    model["simulation"]["warmup"] = warmup
    results, events = _run(model)
    segments = results["segment_summary"].set_index("Segment")["Wait Time"]
    expected = dict.fromkeys(segments.index, 0.0)
    for path, waited in _trace_waits(events, warmup).items():
        expected[_segment_of(segments.index, path)] += waited
    assert segments.to_dict() == pytest.approx(expected)
    fleets = results["fleet_summary"]
    span = _end(events) - warmup
    by_fleets = sum(fleets["Traffic Wait %"] * fleets["Vehicles"] * span / 100.0)
    assert by_fleets == pytest.approx(sum(expected.values()))
    assert (sum(expected.values()) > 0) == (case != "two_lanes")


def test_a_queue_behind_a_vehicle_unloading_is_not_passing_traffic():
    """D2110: the vehicles queued on C->D wait for the one unloading at D, which stands still,
    and those behind them wait for vehicles that wait too: none of it is passing traffic."""
    results, _events = _run(_lane(drop_capacity=1, unload="30", vehicles=5))
    row = results["fleet_summary"].iloc[0]
    assert row["Traffic Wait %"] > 10.0
    assert row["Passing Wait %"] == 0.0


def test_a_head_on_pair_on_a_single_track_waits_for_passing_traffic():
    """D2110: on the single-track A-B the second vehicle waits while the first drives across:
    all of its wait is for a moving vehicle, the part another route could save."""
    results, _events = _run(_meeting(single_track=True))
    fleets = results["fleet_summary"].set_index("Fleet")
    waited = fleets["Traffic Wait %"]
    assert waited.max() > 0.0
    assert fleets["Passing Wait %"].to_dict() == pytest.approx(waited.to_dict())


def test_a_segment_without_tracking_shows_a_blank_wait_not_zero():
    """D2098: with spacing off and no segment capacity nothing tracks waiting, so `Wait Time`
    and both fleet wait shares are blank rather than a 0 that reads as "no congestion"."""
    model = _lane()
    del model["network"]["traffic"]
    results, _events = _run(model)
    assert results["segment_summary"]["Wait Time"].isna().all()
    assert results["fleet_summary"][["Traffic Wait %", "Passing Wait %"]].isna().all().all()
