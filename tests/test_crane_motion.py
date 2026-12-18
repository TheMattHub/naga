"""Fleet `motion: "crane"` (roadmap item E, D2117): a stacker crane in one storage aisle.

Every crane leg in a trace equals t(from, to) worked out from the storage map; acceleration has
hand-worked cases (triangular, trapezoidal, a time unit other than minutes)."""
import math

import pytest

from nagasim import api
from nagasim.core import schema, storagemap
from nagasim.core.trace import TraceRecorder

from conftest import create, dispose, layout

NET = {"nodes": [{"name": "IO", "x": 0, "y": 0}, {"name": "R", "x": 5, "y": 0}], "segments": []}


def crane(**kw):
    spec = {"name": "Crane", "motion": "crane", "speed": 1.0, "speed_x": 2.0, "speed_y": 0.5,
            "hoist_time": 0.0, "home": "IO", "load_time": "0", "unload_time": "0",
            "park": "stay", "dispatch": "fifo"}
    spec.update(kw)
    return spec


def aisle(**kw):
    row = {"name": "A1", "fleet": "Crane", "io_node": "IO", "node": "R", "bays": 10, "levels": 5,
           "slots_per_bay": 1, "slot_length_m": 2.0, "slot_height_m": 1.0, "rule": "random",
           "stock_level": "Rack"}
    row.update(kw)
    return row


def station(name, node):
    return {"name": name, "description": name, "type": "STATION", "position": [1, 0],
            "params": {"node": node}}


def transport(name, destination):
    return {"name": name, "description": name, "type": "TRANSPORT", "position": [2, 0],
            "params": {"fleet": "Crane", "destination": destination}}


def model(stores=0, retrievals=0, opening=0, every=1.0, fleet=None, row=None, time_unit=None):
    """Stores: pallets at the I/O point carried into the rack. Retrievals: pallets taken out of
    the rack (the opening stock) to the I/O point."""
    blocks = [dispose(), station("In", "IO"), station("Rack", "R"), station("Out", "IO"),
              station("Pick", "R"), transport("store", "Rack"), transport("fetch", "Out")]
    links = [{"source": "In", "target": "store"}, {"source": "store", "target": "dispose_1"},
             {"source": "Rack", "target": "dispose_1"}, {"source": "Pick", "target": "fetch"},
             {"source": "fetch", "target": "dispose_1"}, {"source": "Out", "target": "dispose_1"}]
    if stores:
        blocks.append(create("c_store", e_type="S", max_arrivals=stores,
                             dist_params={"value": every}))
        links.append({"source": "c_store", "target": "In"})
    if retrievals:
        blocks.append(create("c_fetch", e_type="F", max_arrivals=retrievals,
                             dist_params={"value": every}, start_time=every / 2))
        links.append({"source": "c_fetch", "target": "Pick"})
    sim = {"time_limit": 10000, "warmup": 0, "replications": 1}
    if time_unit:
        sim["time_unit"] = time_unit
    return layout(blocks, links, network=NET, fleets=[fleet or crane()],
                  storage=[row or aisle()], simulation=sim,
                  levels=[{"name": "Rack", "capacity": 50, "initial": opening}])


def traced(doc, monkeypatch):
    """Run *doc*; the slots reserved, in order, and the crane's travel legs."""
    reserved = []
    for name in ("reserve_store", "reserve_retrieve"):
        real = getattr(storagemap.StorageState, name)

        def spy(self, *a, _real=real, _kind=name, **kw):
            n = _real(self, *a, **kw)
            reserved.append((_kind, n))
            return n
        monkeypatch.setattr(storagemap.StorageState, name, spy)
    recorder = TraceRecorder()
    results = api.run_model(doc, replications=1, trace=recorder)
    legs = [e for e in recorder.events if e.kind == "mover_moved" and e.resource == "Crane"
            and e.state in ("empty", "loaded")]
    return results, reserved, legs


def chebyshev(row, vx, vy, hoist=0.0):
    def t(p, q):
        return max(abs(q[0] - p[0]) / vx, abs(q[1] - p[1]) / vy) + hoist
    return t


def expected_legs(row, jobs, t, opening_reserves):
    """The legs a single fifo crane drives for *jobs* (reservation order), from the I/O point."""
    here, out = (0.0, 0.0), []
    for kind, n in jobs[opening_reserves:]:
        slot = storagemap.point(row, n)
        if kind == "reserve_store":
            if here != (0.0, 0.0):
                out.append(t(here, (0.0, 0.0)))
            out.append(t((0.0, 0.0), slot))
            here = slot
        else:
            if here != slot:
                out.append(t(here, slot))
            out.append(t(slot, (0.0, 0.0)))
            here = (0.0, 0.0)
    return out


def test_every_crane_leg_equals_its_travel_time(monkeypatch):
    row = aisle(hoist_time=0.0)
    doc = model(stores=12, retrievals=12, opening=20, every=4.0, fleet=crane(hoist_time=0.25))
    results, jobs, legs = traced(doc, monkeypatch)
    t = chebyshev(row, 2.0, 0.5, hoist=0.25)
    want = expected_legs(row, jobs, t, opening_reserves=20)
    assert len(legs) == len(want) >= 24
    assert [e.duration for e in legs] == pytest.approx(want, rel=0, abs=1e-12)
    assert all(e.path in (("IO", "R"), ("R", "IO"), ("R", "R"), ("IO", "IO")) for e in legs)
    summary = results["entity_summary"]
    assert set(summary["Entity Type"]) == {"S", "F"}


def test_store_then_retrieve_runs_from_the_slot_it_stands_at(monkeypatch):
    """After a store the crane stands at its slot (`park: "stay"`): the retrieval's empty leg
    starts from there, slot to slot."""
    row = aisle()
    doc = model(stores=3, retrievals=3, opening=5, every=50.0)
    _results, jobs, legs = traced(doc, monkeypatch)
    t = chebyshev(row, 2.0, 0.5)
    assert [e.duration for e in legs] == pytest.approx(expected_legs(row, jobs, t, 5), abs=1e-12)
    assert any(e.path == ("R", "R") for e in legs)


def test_park_home_is_not_interrupted(monkeypatch):
    """`park: "home"`: a retrieval asked while the crane drives home waits until it is home."""
    row = aisle()
    doc = model(stores=1, retrievals=1, opening=3, every=1.0, fleet=crane(park="home"))
    _results, jobs, legs = traced(doc, monkeypatch)
    t = chebyshev(row, 2.0, 0.5)
    store = storagemap.point(row, jobs[3][1])
    fetch = storagemap.point(row, jobs[4][1])
    home = t(store, (0.0, 0.0))
    assert [e.duration for e in legs[:4]] == pytest.approx(
        [t((0, 0), store), home, t((0, 0), fetch), t(fetch, (0, 0))], abs=1e-12)
    # the fetch leg starts only when the drive home has ended
    assert legs[2].t == pytest.approx(legs[1].t + home, abs=1e-12)


def one_store(monkeypatch, fleet, row, time_unit=None):
    doc = model(stores=1, fleet=fleet, row=row, time_unit=time_unit)
    _results, jobs, legs = traced(doc, monkeypatch)
    (kind, n), = jobs
    assert kind == "reserve_store"
    return storagemap.point(row, n), legs[0].duration


def test_acceleration_trapezoidal_in_minutes(monkeypatch):
    """1 x 5 aisle, one level: every slot is far enough to reach full speed. x: v = 1 m/s,
    a = 0.5 m/s^2, v^2/a = 2 m; z: slot centre 0.5 m at 0.5 m/s, a 0.5: v^2/a = 0.5 m."""
    row = aisle(bays=5, levels=1, slot_length_m=4.0, slot_height_m=1.0)
    fleet = crane(speed_x=60.0, speed_y=30.0, accel_x=0.5, accel_y=0.5)   # metres per minute
    (x, z), minutes = one_store(monkeypatch, fleet, row)
    assert x >= 2.0
    seconds = max(x / 1.0 + 1.0 / 0.5, z / 0.5 + 0.5 / 0.5)
    assert minutes * 60.0 == pytest.approx(seconds, rel=1e-12)


def test_acceleration_triangular_in_seconds(monkeypatch):
    """Model time in seconds; x: v = 4 m/s, a = 0.5 m/s^2, v^2/a = 32 m, so a slot within the
    2 x 1 m aisle never reaches speed: t = 2 sqrt(d / a)."""
    row = aisle(bays=2, levels=1, slot_length_m=1.0, slot_height_m=0.2)
    fleet = crane(speed_x=4.0, speed_y=1.0, accel_x=0.5, accel_y=2.0)
    (x, z), seconds = one_store(monkeypatch, fleet, row, time_unit="seconds")
    assert seconds == pytest.approx(max(2.0 * math.sqrt(x / 0.5), 2.0 * math.sqrt(z / 2.0)),
                                    rel=1e-12)


def test_acceleration_in_hours(monkeypatch):
    """Model time in hours: 3600 m/h is 1 m/s; the trapezoid in seconds, read back in hours."""
    row = aisle(bays=3, levels=1, slot_length_m=10.0, slot_height_m=1.0)
    fleet = crane(speed_x=3600.0, speed_y=1800.0, accel_x=0.5, accel_y=0.5)
    (x, z), hours = one_store(monkeypatch, fleet, row, time_unit="hours")
    assert hours * 3600.0 == pytest.approx(max(x + 2.0, z / 0.5 + 1.0), rel=1e-12)


def codes(fleet, rows=None):
    doc = layout([dispose()], [], network=NET, fleets=[fleet], storage=rows or [aisle()],
                 simulation={"time_limit": 10, "warmup": 0, "replications": 1})
    return {p.code for p in schema.validate_layout_structured(doc)}


@pytest.mark.parametrize("spec, bad", [
    (crane(), False),
    (crane(count=2), True),
    (crane(loads=2), True),
    (crane(arm="x"), True),
    (crane(kind="worker"), True),
    (crane(battery={"capacity_kwh": 10}), True),
    (crane(accel_x=0), True),
    (crane(speed_y=0), True),
], ids=["valid", "count", "loads", "arm", "worker", "battery", "accel", "speed"])
def test_crane_validation(spec, bad):
    assert ("E_FLEET_MOTION" in codes(spec)) == bad


def test_a_crane_with_no_aisle_or_home_elsewhere_stops_the_run():
    doc = model(stores=1)
    doc["storage"] = []
    with pytest.raises(Exception, match="serves no aisle"):
        api.run_model(doc)
    with pytest.raises(Exception, match="home at 'IO'"):
        api.run_model(model(stores=1, fleet=crane(home="R")))


def storage_codes(rows):
    doc = layout([dispose()], [], network=NET, fleets=[crane()], storage=rows,
                 levels=[{"name": "Rack", "capacity": 50, "initial": 0}], simulation={"time_limit": 10, "warmup": 0, "replications": 1})
    return [p for p in schema.validate_layout_structured(doc) if p.code == "E_STORAGE"]


@pytest.mark.parametrize("row, field", [
    (aisle(stock_level=""), None),
    (aisle(io_node="X"), "io_node fleet"),
    (aisle(node="IO"), "node"),
    (aisle(bays=0), "bays"),
    (aisle(slot_height_m=-1), "slot_height_m"),
    (aisle(rule="lifo"), "rule"),
    (aisle(rule="class", class_attr="c"), "classes"),
    (aisle(rule="turnover"), "class_attr"),
    (aisle(stock_level="Ghost"), "stock_level"),
    (aisle(fleet="Ghost"), "fleet storage"),
], ids=["valid", "io", "same", "bays", "height", "rule", "classes", "attr", "level", "fleet"])
def test_storage_validation(row, field):
    found = storage_codes([row])
    assert [p.path.rsplit("/", 1)[-1] for p in found] == (field.split() if field else [])


def test_one_crane_serves_one_aisle():
    found = storage_codes([aisle(), aisle(name="A2", stock_level="")])
    assert len(found) == 1 and "already serves" in found[0].message


def test_a_crane_trip_to_another_node_is_refused():
    doc = model(stores=1)
    doc["network"] = {"nodes": NET["nodes"] + [{"name": "Z", "x": 9, "y": 9}], "segments": []}
    doc["blocks"].append({"name": "Far", "description": "Far", "type": "STATION",
                          "position": [1, 0], "params": {"node": "Z"}})
    next(b for b in doc["blocks"] if b["name"] == "store")["params"]["destination"] = "Far"
    found = [p for p in schema.validate_layout_structured(doc) if p.code == "E_STORAGE"]
    assert len(found) == 1 and "cannot carry to 'Far'" in found[0].message


def test_2345_keep_vehicle_on_a_crane_is_refused_and_a_second_reservation_raises():
    # #2345: a held crane skipped `free`, so its slot stayed incoming and the next trip's
    # reservation replaced it; the crane drove to the old slot and the new one filled.
    doc = model(stores=1)
    next(b for b in doc["blocks"] if b["name"] == "store")["params"]["keep_vehicle"] = True
    found = [p for p in schema.validate_layout_structured(doc) if p.code == "E_TRANSPORT_KEEP_CRANE"]
    assert len(found) == 1 and found[0].fields["fleet"] == "Crane"
    from types import SimpleNamespace
    from nagasim.core.movers import MoverFleet
    fleet = SimpleNamespace(name="Crane", reserved={})
    MoverFleet._reserve(fleet, "pallet", lambda: 3)
    with pytest.raises(RuntimeError, match="already holds slot 3"):
        MoverFleet._reserve(fleet, "pallet", lambda: 4)
    assert fleet.reserved == {"pallet": 3}


def test_2346_the_stock_level_fits_its_rack_and_stocks_one_aisle():
    # #2346: the opening fill clamped silently, and two aisles could fill from one level.
    def stock(initial, rows):
        doc = layout([dispose()], [], network=NET, fleets=[crane(), crane(name="Crane2")],
                     storage=rows, levels=[{"name": "Rack", "capacity": 500, "initial": initial}],
                     simulation={"time_limit": 10, "warmup": 0, "replications": 1})
        return [p.message for p in schema.validate_layout_structured(doc) if p.code == "E_STORAGE"
                and p.path.endswith("stock_level")]
    assert stock(50, [aisle()]) == []
    assert "50 slots" in stock(51, [aisle()])[0] and "50 slots" in stock(2.5, [aisle()])[0]
    assert "already aisle 'A1' stock" in stock(0, [aisle(), aisle(name="A2", fleet="Crane2")])[0]
    import numpy as np
    state = storagemap.StorageState(aisle(), np.random.default_rng(0), lambda p, q: 0.0)
    with pytest.raises(ValueError, match="opening stock of 51"):
        state.fill(51)


# -- the one-axis crane: a shuttle on one level (roadmap item F, D2118) ----------------------
def shuttle(**kw):
    spec = crane(**kw)
    spec.pop("speed_y")
    return spec


def test_a_crane_with_no_speed_y_moves_along_the_aisle_only(monkeypatch):
    """No vertical leg: the slot centre sits 0.5 m above the I/O point, yet the store takes the
    trapezoid along x alone (v = 1 m/s, a = 0.5 m/s^2, v^2/a = 2 m), and the distance is |dx|."""
    row = aisle(bays=5, levels=1, slot_length_m=4.0, slot_height_m=1.0)
    fleet = shuttle(speed_x=60.0, accel_x=0.5, accel_y=0.0001)
    (x, _z), minutes = one_store(monkeypatch, fleet, row)
    assert minutes * 60.0 == pytest.approx(x / 1.0 + 1.0 / 0.5, rel=1e-12)
    results = api.run_model(model(stores=1, fleet=fleet, row=row), replications=1)
    distance = results["fleet_summary"].iloc[0]
    loaded = [v for k, v in distance.items() if "Loaded" in str(k) and "Distance" in str(k)]
    assert loaded and loaded[0] == pytest.approx(x, rel=1e-12)


def test_a_triangular_shuttle_trip_in_seconds(monkeypatch):
    row = aisle(bays=2, levels=1, slot_length_m=1.0, slot_height_m=5.0)
    (x, _z), seconds = one_store(monkeypatch, shuttle(speed_x=4.0, accel_x=0.5), row,
                                 time_unit="seconds")
    assert seconds == pytest.approx(2.0 * math.sqrt(x / 0.5), rel=1e-12)


def test_a_shuttle_serves_one_level_and_a_gantry_still_needs_speed_y():
    assert "E_FLEET_MOTION" not in codes(shuttle(), [aisle(levels=1)])
    assert storage_codes_for(shuttle(), [aisle(levels=1)]) == []
    found = storage_codes_for(shuttle(), [aisle(levels=2)])
    assert [p.path.rsplit("/", 1)[-1] for p in found] == ["levels"]
    gantry = {"name": "G", "motion": "gantry", "speed": 1.0, "speed_x": 1.0, "home": "IO"}
    assert "E_FLEET_MOTION" in codes(gantry, [])
    with pytest.raises(Exception, match="has no speed_y, so it serves one level"):
        doc = model(stores=1, fleet=shuttle(), row=aisle(levels=2))
        api.run_model(doc)


def storage_codes_for(fleet, rows):
    doc = layout([dispose()], [], network=NET, fleets=[fleet], storage=rows,
                 levels=[{"name": "Rack", "capacity": 50, "initial": 0}],
                 simulation={"time_limit": 10, "warmup": 0, "replications": 1})
    return [p for p in schema.validate_layout_structured(doc) if p.code == "E_STORAGE"]
