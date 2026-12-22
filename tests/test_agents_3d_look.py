"""D2147 slice 3, engine side: an agent's yaw in `Timeline.state_at` and its look in `build_frame`.

Nothing here imports the product: the yaw comes from the trace, the altitude, mesh and scale from
the agent type's `look_3d` (`scene3d.agent_looks`, `agent_pose`).
"""
from __future__ import annotations

import math

import pytest

from nagasim import api
from nagasim.core.playback import Timeline
from nagasim.core.trace import TraceRecorder
from nagasim.scene import scene3d


def _walker(target, speed=2.0, delay=0.0):
    """One agent at (0, 0) sent to *target* at *speed*, *delay* after the start."""
    model = {"simulation": {"time_limit": 100, "replications": 1, "warmup": 0},
            "blocks": [], "links": [],
            "agent_types": [{"name": "Walker", "speed": speed,
                             "space": {"kind": "continuous", "bounds": [-100, -100, 100, 100]},
                             "states": [{"name": "Moving", "entry": [{"move_to": list(target)}]},
                                        {"name": "Arrived"}],
                             "initial_state": "Moving",
                             "transitions": [{"from": "Moving", "to": "Arrived",
                                              "message": "arrived"}]}],
            "populations": [{"name": "Walkers", "type": "Walker", "count": 1,
                             "placement": {"kind": "table", "points": [[0, 0]]}}]}
    if delay:
        kind = model["agent_types"][0]
        kind["states"].insert(0, {"name": "Waiting"})
        kind["initial_state"] = "Waiting"
        kind["transitions"].append({"from": "Waiting", "to": "Moving", "timeout": delay})
    return model


def _timeline(model) -> Timeline:
    recorder = TraceRecorder()
    api.run_model(model, replications=1, seed=1, trace=recorder)
    return Timeline(list(recorder.events), view="")


@pytest.mark.parametrize("target, yaw", [((40, 0), 0.0), ((0, 40), -90.0), ((-40, 0), 180.0)])
def test_the_yaw_comes_from_the_move_and_is_kept_after_it_ends(target, yaw):
    timeline = _timeline(_walker(target))
    during, after = timeline.state_at(5.0), timeline.state_at(60.0)    # arrives at t = 20
    assert during["agents"][("Walkers", 0)][2] == "Moving"
    assert after["agents"][("Walkers", 0)][2] == "Arrived"
    assert during["agent_yaw"] == after["agent_yaw"]
    assert math.isclose(abs(after["agent_yaw"][("Walkers", 0)]), abs(yaw), abs_tol=1e-9)
    # The vehicles' convention: Ry(yaw) turns a +X-facing mesh along the move in (x, plan y = z).
    rad = math.radians(after["agent_yaw"][("Walkers", 0)])
    assert math.isclose(math.cos(rad), target[0] / 40, abs_tol=1e-9)
    assert math.isclose(-math.sin(rad), target[1] / 40, abs_tol=1e-9)


def test_seeking_back_before_the_move_drops_the_yaw():
    timeline = _timeline(_walker((0, 40), delay=10.0))
    assert timeline.state_at(5.0)["agent_yaw"] == {}       # placed, not moved yet
    assert timeline.state_at(60.0)["agent_yaw"] == {("Walkers", 0): -90.0}
    assert timeline.state_at(5.0)["agent_yaw"] == {}       # a rewind replays from the start
    assert _timeline(_walker((0, 0))).state_at(60.0)["agent_yaw"] == {}    # a zero-length move


LAYOUT = {
    "agent_types": [
        {"name": "Drone", "states": [{"name": "Parked"}, {"name": "Flying"},
                                     {"name": "Cruise", "parent": "Flying",
                                      "entry": [{"move_to": [1, 1]}]}],
         "look_3d": {"asset": "agents/drone_quad", "altitude": 30, "scale": 2,
                     "states": {"Parked": {"altitude": 0},
                                "Flying": {"asset": "agents/drone_big"}}}},
        {"name": "Tree", "states": [{"name": "Healthy"}, {"name": "Burnt"}],
         "look_3d": {"asset": "agents/tree_broadleaf",
                     "states": {"Burnt": {"asset": "agents/tree_burnt"}}}},
        {"name": "Walker", "states": [{"name": "Idle"}]},
    ],
    "populations": [{"name": "Drones", "type": "Drone"}, {"name": "Scouts", "type": "Drone"},
                    {"name": "Trees", "type": "Tree"}, {"name": "Walkers", "type": "Walker"}],
}


def test_each_population_repeats_its_types_look():
    looks = scene3d.agent_looks(LAYOUT)
    assert set(looks) == {"Drones", "Scouts", "Trees"}
    assert looks["Drones"] == looks["Scouts"]
    assert scene3d.agent_look_refs(looks) == {"agents/drone_quad", "agents/drone_big",
                                              "agents/tree_broadleaf", "agents/tree_burnt"}


def test_build_frame_takes_the_states_altitude_mesh_and_the_types_scale():
    looks = scene3d.agent_looks(LAYOUT)
    state = {"agents": {("Drones", 0): (1.0, 2.0, "Parked", ""),
                        ("Drones", 1): (3.0, 4.0, "Patrol", ""),
                        ("Drones", 2): (5.0, 6.0, "Cruise", "wet"),
                        ("Trees", 0): (7.0, 8.0, "Burnt", ""),
                        ("Walkers", 0): (9.0, 9.5, "Idle", "")},
             "agent_yaw": {("Drones", 1): -90.0}}
    frame = scene3d.build_frame(state, scene=scene3d.Scene3D(), agent_looks=looks)
    rows = {(a.population, a.index): a for a in frame.agents}
    parked, patrol, cruise = rows["Drones", 0], rows["Drones", 1], rows["Drones", 2]
    assert (parked.y, parked.asset, parked.scale, parked.yaw) == (0.0, "agents/drone_quad", 2.0, 0.0)
    assert (patrol.y, patrol.asset, patrol.yaw) == (30.0, "agents/drone_quad", -90.0)
    # A composite state's override reaches its sub-state; the colour key stays the category.
    assert (cruise.y, cruise.asset, cruise.state) == (30.0, "agents/drone_big", "wet")
    assert rows["Trees", 0].asset == "agents/tree_burnt" and rows["Trees", 0].y == 0.0
    walker = rows["Walkers", 0]
    assert (walker.asset, walker.y, walker.yaw, walker.scale) == ("", 0.0, 0.0, 1.0)
    # Without looks every row is the plain marker, as before.
    plain = scene3d.build_frame(state, scene=scene3d.Scene3D())
    assert all(a.asset == "" and a.y == 0.0 for a in plain.agents)


FOREST = {
    "agent_types": [
        {"name": "Tree", "space": {"kind": "continuous", "bounds": [-10, -20, 90, 80]},
         "states": [{"name": "Healthy"}, {"name": "Burning"}],
         "look_3d": {"asset": "agents/tree_conifer",
                     "states": {"Burning": {"tint": True, "effect": "fire"}}}},
        {"name": "Drone", "space": {"kind": "grid", "size": [30, 40], "cell": 5},
         "states": [{"name": "Patrol", "entry": [{"move_to": [1, 2]}]}],
         "look_3d": {"asset": "agents/drone_quad", "altitude": 30}},
        {"name": "Unused", "space": {"kind": "continuous", "bounds": [0, 0, 9999, 9999]}}],
    "populations": [{"name": "Trees", "type": "Tree"}, {"name": "Drones", "type": "Drone"}]}


def test_the_tint_and_the_effect_reach_the_row_d2148():
    looks = scene3d.agent_looks(FOREST)
    assert "agents/flame" in scene3d.agent_look_refs(looks)
    state = {"agents": {("Trees", 0): (1.0, 2.0, "Healthy", ""), ("Trees", 1): (3.0, 4.0, "Burning", ""),
                        ("Drones", 0): (5.0, 6.0, "Patrol", "")}}
    rows = {(a.population, a.index): a for a in
            scene3d.build_frame(state, scene=scene3d.Scene3D(), agent_looks=looks).agents}
    assert (rows["Trees", 0].tint, rows["Trees", 0].effect) == (False, "")
    assert (rows["Trees", 1].tint, rows["Trees", 1].effect) == (True, "fire")
    assert (rows["Drones", 0].tint, rows["Drones", 0].effect) == (False, "")
    # A state may also turn the type's tint off.
    look = {"asset": "agents/drone_quad", "tint": True, "states": {"Idle": {"tint": False}}}
    assert scene3d.agent_pose(look, "Busy").tint and not scene3d.agent_pose(look, "Idle").tint


def test_still_agents_vary_by_index_and_moving_ones_do_not_d2148():
    looks = scene3d.agent_looks(FOREST)
    state = {"agents": {(pop, i): (0.0, 0.0, name, "") for i in range(300)
                        for pop, name in (("Trees", "Healthy"), ("Drones", "Patrol"))}}

    def rows(pop):
        frame = scene3d.build_frame(state, scene=scene3d.Scene3D(), agent_looks=looks)
        return [(a.yaw, a.scale) for a in frame.agents if a.population == pop]

    trees = rows("Trees")
    assert trees == rows("Trees")
    assert set(rows("Drones")) == {(0.0, 1.0)}
    yaws, sizes = zip(*trees)
    assert len(set(yaws)) > 290 and max(yaws) - min(yaws) > 340
    assert 0.88 <= min(sizes) < 0.90 and 1.10 < max(sizes) <= 1.12


def test_the_scene_covers_the_agents_spaces_d2148():
    areas = scene3d.agent_areas(FOREST)
    assert areas == ((-10.0, -20.0, 90.0, 80.0), (0.0, 0.0, 150.0, 200.0))
    building = {"extent": [0, 0, 10, 10], "palette": {"grass": "#5F7F3C"},
                "walls": {"ground_3d": "grass"}}
    inputs = scene3d.SceneInputs(building=building, agent_areas=areas, agent_top=30.0)
    scene = scene3d.Scene3D.from_inputs(inputs)
    x0, z0, x1, z1 = scene.bounds
    assert x0 < -10 and z0 < -20 and x1 > 150 and z1 > 200          # a margin all round
    g = scene.ground
    assert (g.x - g.w / 2, g.z - g.d / 2, g.x + g.w / 2, g.z + g.d / 2) == scene.bounds
    assert scene.ground_color == "#5F7F3C"
    # The fit sees them, and not when their layer is hidden.
    assert scene3d.shown_bounds(scene) == (-12.0, -22.0, 152.0, 202.0)
    assert scene3d.shown_bounds(scene, ("items",)) == scene3d.EMPTY_BOUNDS
    # Without agents nothing changes: the default floor, and `ground_3d` stays the film's.
    plain = scene3d.Scene3D.from_inputs(scene3d.SceneInputs(building=building))
    assert (plain.bounds, plain.ground_color, plain.agent_top) == (scene3d.EMPTY_BOUNDS, "", 0.0)
    assert scene3d.agent_areas({}) == ()


def test_the_camera_fit_leaves_room_for_high_flyers_d2148():
    bounds = (0.0, 0.0, 100.0, 100.0)
    flat, low, high = scene3d.Camera(), scene3d.Camera(), scene3d.Camera()
    flat.fit(bounds)
    low.fit(bounds, top=0.0)
    high.fit(bounds, top=150.0)
    assert low == flat and high.distance > flat.distance
    # The top of the far edge is inside the upper half angle at the fitted distance.
    ex, ey, ez = high.position()
    pitch = math.radians(high.pitch)
    dy, dz = 150.0 - ey, 0.0 - ez
    ahead = dy * math.sin(pitch) - dz * math.cos(pitch)
    up = dy * math.cos(pitch) + dz * math.sin(pitch)
    assert ahead > 0 and abs(up) <= ahead * math.tan(math.radians(scene3d.DEFAULT_FOV_DEG / 2)) * 1.001
