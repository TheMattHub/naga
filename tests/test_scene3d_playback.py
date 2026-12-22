"""PHASE4 M3D-2: the 3D view's playback frame (`scene3d.build_frame`, D88).

No Qt here either (`test_scene3d.py` covers the static layer): `build_frame`
turns one `Timeline.state_at(t)` dict into draw rows, so every case hands it a
state dict written by hand and checks exact positions.
"""
from __future__ import annotations

import time

import pytest

from nagasim.core.network import build_network, point_on_path
from nagasim.scene import scene3d


def asset(name="machine", x=10.0, z=4.0, yaw=0.0, w=4.0, d=2.0, h=2.0) -> scene3d.AssetRow:
    return scene3d.AssetRow(name=name, definition="d", x=x, z=z, yaw=yaw,
                            w=w, h=h, d=d, color="#123456")


def scene_of(*rows) -> scene3d.Scene3D:
    return scene3d.Scene3D(assets=list(rows))


EMPTY = {"entities": {}, "counts": {}, "in_service": {}, "in_transit": {},
         "resources": {}, "queues": {}, "movers": {}, "levels": {}}


def state(**overrides) -> dict:
    return {**EMPTY, **overrides}


# -- the queue anchor ------------------------------------------------------

def test_queue_anchor_leaves_the_asset_by_its_own_minus_x_edge():
    ax, az, sx, sz = scene3d.queue_anchor(asset(), "left")
    assert (ax, az) == (10.0 - 2.0, 4.0)        # half of w = 4 m, unrotated
    assert (sx, sz) == pytest.approx((-1.0, 0.0))


def test_a_quarter_turn_takes_the_queue_with_it():
    """yaw 90 turns the asset's own -x into world +z (Ry(90) * (-1, 0, 0) =
    (0, 0, 1)), so the queue trails south instead of west."""
    ax, az, sx, sz = scene3d.queue_anchor(asset(yaw=90.0), "left")
    assert (ax, az) == pytest.approx((10.0, 4.0 + 2.0))
    assert (sx, sz) == pytest.approx((0.0, 1.0))


def test_the_direction_field_picks_the_edge():
    for direction, want in (("right", (12.0, 4.0)), ("up", (10.0, 3.0)),
                            ("down", (10.0, 5.0))):
        ax, az, _sx, _sz = scene3d.queue_anchor(asset(), direction)
        assert (ax, az) == pytest.approx(want), direction


# -- queue and service rows ------------------------------------------------

def test_waiting_walks_out_and_in_service_walks_over_the_footprint():
    row = asset()
    layout = {"machine": scene3d.queue_anchor(row, "left")}
    frame = scene3d.build_frame(
        state(entities={1: ("machine", "PART"), 2: ("machine", "PART"),
                        3: ("machine", "PART")},
              queues={"machine": [2, 3]}),
        scene=scene_of(row), queue_layout=layout)
    by_id = {t.id: t for t in frame.tokens}
    assert by_id[2].kind == "queue" and by_id[3].kind == "queue"
    assert by_id[1].kind == "service"
    assert by_id[2].x == pytest.approx(8.0 - scene3d.QUEUE_SPACING_M)
    assert by_id[3].x == pytest.approx(8.0 - 2 * scene3d.QUEUE_SPACING_M)
    assert by_id[1].x == pytest.approx(8.0 + scene3d.QUEUE_SPACING_M)
    assert all(t.z == 4.0 for t in frame.tokens)
    assert by_id[2].e_type == "PART"


def test_a_long_queue_stops_at_ten_drawn():
    row = asset()
    ids = list(range(100))
    frame = scene3d.build_frame(
        state(entities={i: ("machine", "PART") for i in ids}, queues={"machine": ids}),
        scene=scene_of(row), queue_layout={"machine": scene3d.queue_anchor(row)})
    assert len(frame.tokens) == scene3d.QUEUE_MAX_DRAWN == 10
    assert frame.dropped_tokens == 0        # not drawn is not the same as capped


def test_a_block_with_no_layout_entry_draws_nothing():
    frame = scene3d.build_frame(
        state(entities={1: ("ghost", "PART")}, queues={"ghost": [1]}),
        scene=scene_of(asset()), queue_layout={})
    assert frame.tokens == []


def test_a_tour_draws_no_row_for_parts_aboard_but_keeps_the_waiting_pick_up():
    """#2344: a load a vehicle holds is drawn by the vehicle. On a tour (`aboard` traced) the part
    that seized the unit may be its last pick-up, still waiting: it keeps its row, the parts
    aboard have none (`frames3d._loaded`'s rule)."""
    row = asset()
    layout = {"machine": scene3d.queue_anchor(row, "left")}
    unit = ("fleet", 0)
    entities = {1: ("machine", "PART"), 2: ("machine", "PART"), 3: ("machine", "PART")}
    tour = state(entities=entities, movers={unit: ((), 0.0, "loaded")}, carriers={unit: 1},
                 aboard={unit: {2: (0, False), 3: (1, False)}})
    frame = scene3d.build_frame(tour, scene=scene_of(row), queue_layout=layout)
    assert {t.id for t in frame.tokens} == {1}
    plain = {**tour, "aboard": {}, "carriers": {unit: 1}}       # a unit holding one load: no row
    frame = scene3d.build_frame(plain, scene=scene_of(row), queue_layout=layout)
    assert {t.id for t in frame.tokens} == {2, 3}


# -- the cap ---------------------------------------------------------------

def test_tokens_past_the_cap_are_counted_not_drawn():
    rows = [asset(name=f"m{i}", x=float(i)) for i in range(40)]
    layout = {r.name: scene3d.queue_anchor(r) for r in rows}
    entities, queues = {}, {}
    eid = 0
    for r in rows:                          # 40 blocks x 10 drawn = 400 > 250
        queues[r.name] = []
        for _ in range(10):
            eid += 1
            entities[eid] = (r.name, "PART")
            queues[r.name].append(eid)
    frame = scene3d.build_frame(state(entities=entities, queues=queues),
                                scene=scene_of(*rows), queue_layout=layout)
    assert len(frame.tokens) == scene3d.MAX_TOKENS == 250
    assert frame.dropped_tokens == 150


# -- entities in transit ---------------------------------------------------

def test_a_transit_entity_without_a_path_slides_between_the_two_places():
    frame = scene3d.build_frame(
        state(in_transit={7: ("a", "b", 0.25, "PART", [], -1)}),
        scene=scene_of(asset(name="a"), asset(name="b")),
        places={"a": (0.0, 0.0), "b": (8.0, 4.0)})
    token, = frame.tokens
    assert (token.x, token.z) == pytest.approx((2.0, 1.0))
    assert token.kind == "transit"


def test_a_transit_entity_with_a_path_follows_the_network():
    network = build_network({"nodes": [{"name": "n1", "x": 0.0, "y": 0.0},
                                       {"name": "n2", "x": 10.0, "y": 0.0},
                                       {"name": "n3", "x": 10.0, "y": 6.0}],
                             "segments": [{"from": "n1", "to": "n2"},
                                          {"from": "n2", "to": "n3"}]})
    frame = scene3d.build_frame(
        state(in_transit={7: ("a", "b", 0.8, "PART", ["n1", "n2", "n3"], -1)}),
        scene=scene_of(asset(name="a"), asset(name="b")), network=network)
    token, = frame.tokens
    assert (token.x, token.z) == pytest.approx(
        point_on_path(network, ["n1", "n2", "n3"], 0.8))


# -- vehicles --------------------------------------------------------------

def _network():
    return build_network({"nodes": [{"name": "n1", "x": 0.0, "y": 0.0},
                                    {"name": "n2", "x": 0.0, "y": 10.0}],
                          "segments": [{"from": "n1", "to": "n2"}]})


def test_a_mover_points_along_its_path():
    """n1 -> n2 runs due SOUTH (+y in the plan, +z in the world). A +X-aligned
    box turns to face it with eulerRotation.y = -90."""
    frame = scene3d.build_frame(
        state(movers={("Forklifts", 0): (["n1", "n2"], 0.5, "busy")}),
        scene=scene_of(), network=_network(), fleet_lengths={"Forklifts": 3.0})
    mover, = frame.movers
    assert (mover.x, mover.z) == pytest.approx((0.0, 5.0))
    assert mover.yaw == pytest.approx(-90.0)
    assert mover.state == "busy" and mover.length_m == 3.0
    assert (mover.fleet, mover.unit) == ("Forklifts", 0)


def test_a_parked_mover_keeps_the_heading_it_arrived_with():
    frame = scene3d.build_frame(
        state(movers={("Forklifts", 0): (["n1", "n2"], 1.0, "idle")}),
        scene=scene_of(), network=_network())
    mover, = frame.movers
    assert mover.yaw == pytest.approx(-90.0)
    assert mover.length_m == scene3d.MOVER_LENGTH_M      # no fleet record given


# -- lamps and fills -------------------------------------------------------

def test_an_asset_state_reaches_its_drawn_block_only():
    frame = scene3d.build_frame(
        state(), scene=scene_of(asset(name="cell_1")),
        asset_states={"cell_1": "down", "not_drawn": "busy"})
    assert frame.states == {"cell_1": "down"}


def test_a_level_becomes_a_fraction_of_its_capacity():
    frame = scene3d.build_frame(
        state(levels={"tank/Buffer": 30.0, "gone/Buffer": 5.0, "tank/None": None}),
        scene=scene_of(asset(name="tank")),
        fills={"tank/Buffer": ("tank", 120.0, 10.0), "gone/Buffer": ("gone", 10.0, 0.0)})
    assert frame.fills == {"tank": pytest.approx(0.25)}


# -- cost ------------------------------------------------------------------

def _thousand_token_frame():
    """1000 queued PARTs over 100 blocks: (state, scene, queue layout). The blocks are 7 m apart,
    so a row of ten cartons (5.4 m) ends before the next block's row (#2073 would cut it)."""
    rows = [asset(name=f"m{i}", x=float(i) * 7) for i in range(100)]
    layout = {r.name: scene3d.queue_anchor(r) for r in rows}
    entities, queues = {}, {}
    eid = 0
    for r in rows:
        queues[r.name] = []
        for _ in range(10):
            eid += 1
            entities[eid] = (r.name, "PART")
            queues[r.name].append(eid)
    return state(entities=entities, queues=queues), scene_of(*rows), layout


def _view_sizes():
    """The view's path (checkpoint 1 review, I2): an `ItemForms` with no rows, so every PART is
    a default carton, and plain forms."""
    from nagasim.scene import itemforms

    return {"item_sizes": itemforms.ItemForms({}, forms={}), "item_forms": {}}


def test_the_thousand_token_view_frame_is_all_cartons():
    """The sized case of the guard below builds 1000 sized rows (untimed): the guard measures
    the path the view runs, not only the disc path."""
    frozen, scene, layout = _thousand_token_frame()
    frame = scene3d.build_frame(frozen, scene=scene, queue_layout=layout, max_tokens=1000,
                                pads=scene3d.pad_rooms(layout, {}), **_view_sizes())
    assert len(frame.tokens) == 1000 and all(r.size is not None for r in frame.tokens)


@pytest.mark.slow
@pytest.mark.perf
@pytest.mark.parametrize("path", ["discs", "cartons"])
def test_a_thousand_token_frame_builds_fast(path):
    """Timed by Matteo's OK on 2026-11-26 on a quiet CPU, after one warm-up frame: 2.3 ms for both
    paths (1000 queued entities over 100 blocks, through pads; before plan J the disc path took
    1.7 ms and the carton path 3.3 ms). The guard is ~3x that, so it catches an accidental rescan
    of the model per token, not normal jitter. "cartons" is the view's path (`ItemForms`, every
    row sized)."""
    frozen, scene, layout = _thousand_token_frame()
    sized = _view_sizes() if path == "cartons" else {}
    pads = scene3d.pad_rooms(layout, {})
    scene3d.build_frame(frozen, scene=scene, queue_layout=layout, max_tokens=1000, pads=pads, **sized)
    start = time.perf_counter()
    for _ in range(20):
        scene3d.build_frame(frozen, scene=scene, queue_layout=layout, max_tokens=1000, pads=pads, **sized)
    avg_ms = (time.perf_counter() - start) / 20 * 1000
    assert avg_ms < 7.0, f"build_frame for 1000 tokens ({path}): {avg_ms:.2f} ms"


# -- agents (PHASE5 AB-3) ---------------------------------------------------

def test_agents_state_becomes_one_agent_row_per_entry():
    frame = scene3d.build_frame(
        state(agents={("Walkers", 0): (3.0, 4.0, "Moving", ""),
                     ("Walkers", 1): (0.0, 0.0, "Start", "")}),
        scene=scene_of())
    rows = {(r.population, r.index): (r.x, r.z, r.state) for r in frame.agents}
    assert rows == {("Walkers", 0): (3.0, 4.0, "Moving"), ("Walkers", 1): (0.0, 0.0, "Start")}


def test_agent_row_state_is_the_color_by_category_when_one_is_given():
    """PHASE6 A2: a non-empty category (the 4th element) wins over the
    state -- the same key the 2D and 3D colour dict is built with."""
    frame = scene3d.build_frame(
        state(agents={("Walkers", 0): (1.0, 2.0, "Moving", "red")}), scene=scene_of())
    assert frame.agents[0].state == "red"


def test_agents_are_not_capped_by_max_tokens_the_entity_dropped_counter():
    # `max_tokens` only ever throttles entity TokenRows (`add()`); an agent
    # population can be much larger than that without losing a single row.
    agents = {("Field", i): (float(i), 0.0, "S", "") for i in range(50)}
    frame = scene3d.build_frame(state(agents=agents), scene=scene_of(), max_tokens=10)
    assert len(frame.agents) == 50
    assert frame.dropped_tokens == 0


# -- service spots (display only): vehicles at a stand work where the mesh says -------------
SPOTS = {"belt_loader": [{"name": "fwd", "x": 8.0, "z": 5.0, "yaw": 90.0},
                         {"name": "aft", "x": -7.0, "z": 5.0, "yaw": 90.0}],
         "gpu": [{"name": "nose", "x": 14.0, "z": 3.0, "yaw": 0.0}]}


def mover(fleet="belts/AP GSE fleet", unit=0, x=100.0, z=50.0, yaw=0.0):
    return scene3d.MoverRow(fleet, unit, x, z, yaw, "idle", 6.0)


def test_a_stopped_loader_at_a_stand_stands_at_its_spot_not_the_centre():
    stand = asset("stand", x=100.0, z=50.0, yaw=0.0, w=45.0, d=40.0)
    (m,) = scene3d.at_service_spots([mover()], {"belts/AP GSE fleet": "belt_loader"},
                                    [(stand, SPOTS)])
    assert (m.x, m.z, m.yaw) == pytest.approx((108.0, 55.0, 90.0))


def test_the_spot_turns_with_the_stand():
    stand = asset("stand", x=100.0, z=50.0, yaw=90.0, w=45.0, d=40.0)
    (m,) = scene3d.at_service_spots([mover()], {"belts/AP GSE fleet": "belt_loader"},
                                    [(stand, SPOTS)])
    x, z = scene3d._rotate_y(8.0, 5.0, 90.0)
    assert (m.x, m.z, abs(m.yaw)) == pytest.approx((100.0 + x, 50.0 + z, 180.0))


def test_a_unit_eases_in_between_its_path_end_and_its_spot():
    stand = asset("stand", x=100.0, z=50.0, w=45.0, d=40.0)
    kinds = {"belts/AP GSE fleet": "belt_loader"}
    ease = scene3d.SERVICE_EASE_M
    zs = [scene3d.at_service_spots([mover(z=50.0 + ease * f)], kinds, [(stand, SPOTS)])[0].z
          for f in (1.0, 0.75, 0.5, 0.25, 0.0)]
    assert zs[0] == pytest.approx(50.0 + ease)           # at the edge of the ease: untouched
    assert zs[-1] == pytest.approx(55.0)                 # at the centre node: on the spot
    assert zs[0] > zs[1] > zs[2]                         # approaching the spot's z (55) from beyond


def test_units_of_one_type_take_the_spots_in_order_then_a_second_row():
    stand = asset("stand", x=100.0, z=50.0, w=45.0, d=40.0)
    rows = scene3d.at_service_spots([mover(unit=u) for u in (2, 0, 1)],
                                    {"belts/AP GSE fleet": "belt_loader"}, [(stand, SPOTS)])
    by_unit = {r.unit: r for r in rows}
    assert by_unit[0].x == pytest.approx(108.0) and by_unit[1].x == pytest.approx(93.0)
    assert by_unit[2].x == pytest.approx(108.0) and by_unit[2].z == pytest.approx(58.0)


def test_unknown_kinds_far_units_and_stands_without_spots_keep_their_place():
    stand = asset("stand", x=100.0, z=50.0, w=45.0, d=40.0)
    plain = [mover("other/AP GSE fleet"), mover(x=100.0 + scene3d.SERVICE_EASE_M + 1.0)]
    kinds = {"belts/AP GSE fleet": "belt_loader", "other/AP GSE fleet": "broom"}
    assert scene3d.at_service_spots(plain, kinds, [(stand, SPOTS)]) == plain
    assert scene3d.at_service_spots(plain[:1], kinds, []) == plain[:1]


def test_a_part_rides_on_its_belts_top_and_a_plain_tile_holds_its_tokens():
    """D1349: a part on a drawn belt stands on its top (`BELT_HEIGHT_M`); on a conveyor drawn
    as a tile it stays on the floor; a plain block (a tile, no asset row) holds its queue."""
    scene = scene3d.Scene3D.build(
        blocks={"belt": {"definition": "", "layout_rotation": 0.0, "length": 4.0},
                "chute": {"definition": "", "layout_rotation": 0.0}, "desk": {"definition": ""}},
        places={"belt": (0.0, 0.0), "chute": (8.0, 0.0), "desk": (0.0, 8.0)},
        graphics={}, links=[], network=None, tiles=True,
        block_types={"belt": "CONVEYOR", "chute": "CONVEYOR", "desk": "PROCESS"})
    layout = {name: scene3d.queue_anchor(spot) for name, spot in scene.footprints.items()}
    frame = scene3d.build_frame(
        state(entities={1: ("belt", "P"), 2: ("chute", "P"), 3: ("desk", "P")}, queues={"desk": [3]}),
        scene=scene, queue_layout=layout, belt_points={1: (0.5, 0.0), 2: (8.0, 0.0)})
    heights = {t.id: t.y for t in frame.tokens}
    assert heights == {1: scene3d.BELT_HEIGHT_M, 2: 0.0, 3: 0.0}
    desk = next(t for t in frame.tokens if t.id == 3)
    assert desk.kind == "queue" and abs(desk.z - 8.0) < 2.0


def test_an_unchanged_agent_keeps_its_row_and_a_reborn_one_does_not():
    state = {"agents": {("Trees", 0): (1.0, 2.0, "S", ""), ("Trees", 1): (3.0, 4.0, "S", "")}}
    memo = {}

    def rows(**kw):
        return scene3d.build_frame(state, scene=scene3d.Scene3D(), agent_memo=memo, **kw).agents

    first, second = rows(), rows()
    assert second[0] is first[0] and second[1] is first[1]
    assert first == scene3d.build_frame(state, scene=scene3d.Scene3D()).agents
    state["agents"]["Trees", 1] = (3.0, 4.0, "Burning", "")
    third = rows(agent_lives={("Trees", 0): 1})
    assert (third[0].life, third[1].state) == (1, "Burning")


def test_an_agent_past_the_end_of_its_move_stands_exactly_at_the_end():
    from nagasim.core.playback import Timeline
    from nagasim.core.trace import TraceEvent

    line = Timeline([TraceEvent(t=1.0, kind="agent_moved", entity_id=0, e_type="", block="", target="T",
                                x0=0.0, y0=0.0, x1=0.3, y1=4.0, duration=2.0)])
    places = [line.state_at(t)["agents"]["T", 0][:2] for t in (2.0, 3.0, 9.0)]
    assert places == [(0.15, 2.0), (0.3, 4.0), (0.3, 4.0)]
