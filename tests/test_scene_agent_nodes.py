"""A run's agents in the animated `.glb` (D2147 slice 6, `nagasim.scene.agent_nodes`): a node per
recorded agent whose place and turn are `Timeline.state_at`'s, its looks swapped by STEP scales,
births, deaths, the floor, the thinning sentence, and the engine with no provider."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from nagasim.core.document import ModelDocument
from nagasim.core.playback import Timeline
from nagasim.core.trace import TraceEvent
from nagasim.scene import agent_nodes, animated, scene3d, scene_export
from nagasim.scene import provider as seam
from nagasim.scene.glb import split_glb

ROOT = Path(__file__).resolve().parents[1]
MESHES = ROOT / "product" / "assetlibs" / "meshes" / "agents"
FOREST = ROOT / "tests" / "data" / "agents_forest_3d.json"

LAYOUT = {
    "simulation": {"time_limit": 20, "warmup": 0, "time_unit": "seconds"},
    "building": {"extent": [0, 0, 10, 10], "walls": {"ground_3d": "#5F7F3C"}},
    "agent_types": [
        {"name": "Tree", "space": {"kind": "continuous", "bounds": [0, 0, 60, 40]},
         "states": [{"name": "Healthy", "color": "#00aa00"}, {"name": "Burning", "color": "#ff0000"},
                    {"name": "Wet", "color": "#0000ff"}],
         "look_3d": {"asset": "agents/tree_conifer",
                     "states": {"Burning": {"effect": "fire"}, "Wet": {"tint": True}}}},
        {"name": "Drone", "states": [{"name": "Parked"}, {"name": "Flying", "entry": [{"move_to": [1, 1]}]}],
         "look_3d": {"asset": "agents/drone_quad", "altitude": 30, "scale": 2, "states": {"Parked": {"altitude": 0}}}},
        {"name": "Walker", "states": [{"name": "Idle", "color": "#123456"}]}],
    "populations": [{"name": "Trees", "type": "Tree", "count": 4}, {"name": "Drones", "type": "Drone", "count": 1},
                    {"name": "Walkers", "type": "Walker", "count": 2}]}


def _moved(t, pop, i, x0, y0, x1=None, y1=None, duration=0.0):
    return TraceEvent(t, "agent_moved", i, "", "", pop, duration=duration, x0=x0, y0=y0,
                      x1=x0 if x1 is None else x1, y1=y0 if y1 is None else y1)


def _state(t, pop, i, name):
    return TraceEvent(t, "agent_state", i, "", "", pop, state=name)


EVENTS = [
    *(e for i in range(4) for e in (_moved(0, "Trees", i, 5.0 * i, 3.0), _state(0, "Trees", i, "Healthy"))),
    _moved(0, "Drones", 0, 10, 10), _state(0, "Drones", 0, "Parked"),
    _moved(0, "Walkers", 0, 1, 1), _state(0, "Walkers", 0, "Idle"),
    _state(2, "Drones", 0, "Flying"), _moved(2, "Drones", 0, 10, 10, 10, 30, duration=5),
    _moved(3, "Walkers", 1, 7, 8), _state(3, "Walkers", 1, "Idle"),             # a birth
    _state(4, "Trees", 1, "Burning"), _state(5, "Trees", 2, "Wet"),
    _moved(8, "Drones", 0, 10, 30, 40, 30, duration=6),
    TraceEvent(9, "agent_removed", 0, "", "", "Walkers"),                        # a death
    _state(12, "Trees", 1, "Healthy"),
    _state(16, "Drones", 0, "Flying"),
]


class _AgentMeshesOnly(seam.NullProvider):
    """The shipped agent meshes and nothing else, with no product import."""

    def asset_3d_mesh(self, ref, theme=""):
        path = MESHES / f"{ref.partition('/')[2]}.glb"
        return path if path.is_file() else None


@pytest.fixture(params=["engine", "meshes"])
def who(request, scene_provider_slot):
    if request.param == "meshes" and not MESHES.is_dir():
        pytest.skip("the agent meshes are the product's")
    scene_provider_slot.set_provider(seam.NullProvider() if request.param == "engine" else _AgentMeshesOnly())
    return request.param


class _File:
    """A written file read back: its nodes, and any node's drawn state at a time."""

    def __init__(self, glb: bytes):
        self.doc, self.bin = split_glb(glb)
        self.nodes = self.doc["nodes"]
        self.agents = {(n["extras"]["population"], n["extras"]["index"]): i for i, n in enumerate(self.nodes)
                       if n.get("extras", {}).get("kind") == "agent"}
        self.channels = {}
        for anim in self.doc.get("animations", []):
            for ch in anim["channels"]:
                s = anim["samplers"][ch["sampler"]]
                self.channels[ch["target"]["node"], ch["target"]["path"]] = (
                    self._read(s["input"]), self._read(s["output"]), s["interpolation"])

    def _read(self, index):
        acc = self.doc["accessors"][index]
        width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[acc["type"]]
        dtype = np.float32 if acc["componentType"] == 5126 else np.int16
        start = self.doc["bufferViews"][acc["bufferView"]]["byteOffset"]
        data = np.frombuffer(self.bin, dtype, acc["count"] * width, start).astype(float)
        return (data / 32767.0 if dtype is np.int16 else data).reshape(-1, width)

    def at(self, node, path, t):
        if (node, path) not in self.channels:
            return np.array(self.nodes[node].get(path, {"translation": [0, 0, 0], "rotation": [0, 0, 0, 1],
                                                        "scale": [1, 1, 1]}[path]), float)
        times, values, how = self.channels[node, path]
        times = times.ravel()
        if how == "STEP":
            return values[max(np.searchsorted(times, t + 1e-6, side="right") - 1, 0)]
        return np.array([np.interp(t, times, values[:, k]) for k in range(values.shape[1])])

    def yaw(self, node, t):
        q = self.at(node, "rotation", t)
        return math.degrees(2.0 * math.atan2(q[1], q[3]))

    def drawn(self, key, t):
        """The mesh indices the agent shows at *t* (its fire apart)."""
        root = self.agents[key]
        if not self.at(root, "scale", t).any():
            return []
        bodies = [root] if "mesh" in self.nodes[root] else self.nodes[root]["children"]
        return [self.nodes[n]["mesh"] for n in bodies if self.at(n, "scale", t).any()]

    def color(self, mesh):
        prim = self.doc["meshes"][mesh]["primitives"][0]
        return self.doc["materials"][prim["material"]]["pbrMetallicRoughness"]["baseColorFactor"][:3]


def _write(tmp_path, events=EVENTS, layout=LAYOUT, **kw) -> tuple[_File, list[str]]:
    notes: list[str] = []
    path = animated.write_animated(ModelDocument(layout), events, tmp_path / "a.glb", notes=notes, **kw)
    return _File(path.read_bytes()), notes


def _run(model) -> list:
    from nagasim import api
    from nagasim.core.trace import TraceRecorder
    trace = TraceRecorder()
    api.run_model(model, replications=1, seed=1, trace=trace)
    return list(trace.events)


def test_each_recorded_agent_is_a_node_where_the_playback_has_it(tmp_path, who):
    file, notes = _write(tmp_path)
    assert notes == []
    timeline, looks = Timeline(EVENTS, view=""), scene3d.agent_looks(LAYOUT)
    assert set(file.agents) == {(str(e.target), e.entity_id) for e in EVENTS if e.kind == "agent_moved"}
    for t in (1.0, 4.5, 10.0, 15.5):
        state = timeline.state_at(t)
        rows = {(r.population, r.index): r for r in
                scene3d.build_frame(state, scene=scene3d.Scene3D(), agent_looks=looks).agents}
        for key, node in file.agents.items():
            assert bool(file.drawn(key, t)) == (key in rows), (key, t)
            if key not in rows:
                continue
            row = rows[key]
            assert np.allclose(file.at(node, "translation", t), (row.x, row.y, row.z), atol=0.03), (key, t)
            assert abs((file.yaw(node, t) - row.yaw + 180.0) % 360.0 - 180.0) < 1.1, (key, t)
    drone = file.agents["Drones", 0]
    assert file.at(drone, "translation", 1.0)[1] == 0.0 and file.at(drone, "translation", 4.5)[1] == 30.0
    assert np.allclose(file.at(drone, "scale", 1.0), 2.0)


def test_a_state_change_swaps_the_look_at_its_time(tmp_path, who):
    file, _notes = _write(tmp_path)
    tree = ("Trees", 1)
    healthy, burning = file.drawn(tree, 3.9), file.drawn(tree, 4.0)
    assert len(healthy) == len(burning) == 1 and healthy != burning
    assert file.drawn(tree, 11.9) == burning and file.drawn(tree, 12.0) == healthy
    assert all(how == "STEP" for (_node, path), (_t, _v, how) in file.channels.items()
               if path == "scale" and file.nodes[_node].get("name") != "fire")
    fires = [n for n in file.nodes if n.get("name") == "fire"]
    assert len(fires) == (0 if who == "engine" else 1)      # the engine alone shows the state's colour
    # Agents of one look share its mesh; a tinted look has a material of its own.
    assert file.drawn(("Trees", 0), 1.0) == file.drawn(("Trees", 3), 1.0) == healthy
    wet = file.drawn(("Trees", 2), 6.0)
    assert wet not in (healthy, burning) and file.color(wet[0]) == pytest.approx([0.0, 0.0, 1.0])


def test_a_birth_and_a_death(tmp_path, who):
    file, _notes = _write(tmp_path)
    old, born = ("Walkers", 0), ("Walkers", 1)
    assert file.drawn(old, 8.9) and not file.drawn(old, 9.0) and not file.drawn(old, 16.0)
    assert not file.drawn(born, 2.9) and file.drawn(born, 3.0) and file.drawn(born, 16.0)
    assert file.color(file.drawn(born, 5.0)[0]) == pytest.approx(scene_export.linear_rgba("#123456")[:3])


def test_a_still_agent_costs_one_node_and_no_channel(tmp_path, who):
    events = [e for e in EVENTS if e.target == "Trees" and e.t == 0]
    file, notes = _write(tmp_path, [*events, _state(10, "Trees", 0, "Healthy")])
    assert notes == [] and len(file.agents) == 4 and "animations" not in file.doc
    assert all("children" not in file.nodes[n] for n in file.agents.values())
    assert file.doc["scenes"][0]["extras"]["nagasim"]["clock"]["end"] == 10.0


def test_the_floor_covers_the_agents_spaces_in_the_ground_colour(tmp_path, who):
    file, _notes = _write(tmp_path)
    still = _File(scene_export.write_scene(ModelDocument(LAYOUT), tmp_path / "s.glb").read_bytes())
    for one in (file, still):
        floor, = [n for n in one.nodes if n.get("name") == "floor"]
        prim, = one.doc["meshes"][floor["mesh"]]["primitives"]
        box = one.doc["accessors"][prim["attributes"]["POSITION"]]
        assert box["min"][0] <= 0 and box["min"][2] <= 0 and box["max"][0] >= 60 and box["max"][2] >= 40
        assert one.color(floor["mesh"]) == pytest.approx(scene_export.linear_rgba("#5F7F3C")[:3])
    assert not still.agents


def test_a_model_with_no_agents_adds_nothing(tmp_path, who, monkeypatch):
    """The floor and the meshes stay the scene's own (the bytes were compared on two models)."""
    document = ModelDocument({k: v for k, v in LAYOUT.items() if k not in ("agent_types", "populations")})
    path = scene_export.write_scene(document, tmp_path / "a.glb")
    plain = path.read_bytes()
    monkeypatch.setattr(scene_export, "agents_floor", lambda *a: None)
    assert scene_export.write_scene(document, tmp_path / "b.glb").read_bytes() == plain
    assert agent_nodes.agent_tracks([TraceEvent(0, "entity_created", 1, "A", "B", None)], [0.0, 1.0], {}) == ([], [])


def test_a_thinned_population_is_named_by_the_runs_own_count(tmp_path, who):
    """The run records a population's live count once some of its agents are left out (#2381)."""
    assert _write(tmp_path)[1] == []
    alive = [TraceEvent(t, "agent_count", -1, "", "", "Trees", value=n) for t, n in ((0, 900.0), (6, 1000.0))]
    said, = _write(tmp_path, sorted([*EVENTS, *alive], key=lambda e: e.t))[1]
    assert "4 of the up to 1,000 agents of Trees" in said and "simulation.agents.trace_agents" in said


def test_a_population_that_grows_past_the_cap_is_named(tmp_path, who):
    """Its size follows a variable, so no count in the model says it (#2381)."""
    kind = {"name": "Bug", "space": {"kind": "continuous", "bounds": [0, 0, 9, 9]},
            "states": [{"name": "Idle", "entry": [{"move_to": "[UNIF(0,9),UNIF(0,9)]"}]}], "initial_state": "Idle",
            "speed": 4, "transitions": [{"from": "Idle", "to": "Idle", "message": "arrived"}]}
    model = {"simulation": {"time_limit": 5, "agents": {"trace_agents": 3}}, "blocks": [], "links": [],
             "variables": [{"name": "n", "initial": 8}], "agent_types": [kind],
             "populations": [{"name": "Bugs", "type": "Bug", "count_variable": "n"}]}
    said, = _write(tmp_path, _run(model), model)[1]
    assert "of the up to 8 agents of Bugs" in said


def test_agents_of_a_submodel_keep_their_look_and_floor(tmp_path, who):
    """The trace names them by their instance, "base/Drones" (#2389)."""
    kind = {"name": "Drone", "space": {"kind": "continuous", "bounds": [0, 0, 70, 50]}, "initial_state": "Up",
            "states": [{"name": "Up", "color": "#123456", "entry": [{"move_to": "[UNIF(0,40),UNIF(0,40)]"}]}],
            "speed": 4, "transitions": [{"from": "Up", "to": "Up", "message": "arrived"}],
            "look_3d": {"asset": "agents/drone_quad", "altitude": 10}}
    model = {"simulation": {"time_limit": 60}, "links": [], "agent_types": [kind],
             "blocks": [{"name": "base", "type": "SUBMODEL", "position": [0, 0],
                         "params": {"definition": "Base", "arguments": {}}}],
             "submodels": {"Base": {"parameters": [], "blocks": [], "links": [],
                                    "scoped": {"populations": {"Drones": {"count": 2}}}}},
             "populations": [{"name": "Drones", "type": "Drone", "count": 2}]}
    file, _notes = _write(tmp_path, _run(model), model)
    assert set(file.agents) == {("base/Drones", 0), ("base/Drones", 1)}
    assert file.at(file.agents["base/Drones", 0], "translation", 2)[1] == pytest.approx(10)
    floor, = [n for n in file.nodes if n.get("name") == "floor"]
    prim, = file.doc["meshes"][floor["mesh"]]["primitives"]
    assert file.doc["accessors"][prim["attributes"]["POSITION"]]["max"][0] >= 70


def test_an_agent_born_in_a_freed_slot_never_slides_from_the_dead_ones_place(tmp_path, who):
    """The engine gives a dead agent's index to the next birth, here between two samples (#2394)."""
    events = [_moved(0, "Walkers", 0, 0, 0), _state(0, "Walkers", 0, "Idle"),
              TraceEvent(2.01, "agent_removed", 0, "", "", "Walkers"),
              _moved(2.02, "Walkers", 0, 40, 30), _state(2.02, "Walkers", 0, "Idle"),
              _state(6, "Walkers", 0, "Idle")]
    file, _notes = _write(tmp_path, events)
    one = file.agents["Walkers", 0]
    for t in np.arange(1.5, 3.0, 0.01):
        x = file.at(one, "translation", t)[0]
        assert not file.drawn(("Walkers", 0), t) or x == pytest.approx(0, abs=0.1) or x == pytest.approx(40, abs=0.1), t
    assert file.drawn(("Walkers", 0), 1.5) and file.drawn(("Walkers", 0), 3.0)


def test_the_size_cap_still_cuts_a_file_of_agents(tmp_path, who, monkeypatch):
    walk = [_moved(0, "Walkers", 0, 0, 0), _state(0, "Walkers", 0, "Idle")]
    walk += [_moved(k / 10, "Walkers", 0, k % 2, k % 3, (k + 1) % 2, (k + 1) % 3, duration=0.1) for k in range(200)]
    whole, _notes = _write(tmp_path, walk)
    size = (tmp_path / "a.glb").stat().st_size
    monkeypatch.setattr(animated, "MAX_EXPORT_BYTES", size * 6 // 10)
    cut, notes = _write(tmp_path, walk)
    assert (tmp_path / "a.glb").stat().st_size <= size * 6 // 10 and len(cut.agents) == 1
    assert len(notes) == 1 and "samples a model second" in notes[0]


def test_fires_share_their_flickers(tmp_path, scene_provider_slot):
    if not MESHES.is_dir():
        pytest.skip("the agent meshes are the product's")
    scene_provider_slot.set_provider(_AgentMeshesOnly())
    n = 40
    events = [e for i in range(n) for e in (_moved(0, "Trees", i, i, 3.0), _state(0, "Trees", i, "Burning"))]
    file, _notes = _write(tmp_path, [*events, _state(15, "Trees", 0, "Burning")])
    fires = [i for i, node in enumerate(file.nodes) if node.get("name") == "fire"]
    anim, = file.doc["animations"]
    assert len(fires) == len(anim["channels"]) == n and len({file.nodes[i]["mesh"] for i in fires}) == 1
    assert len(anim["samplers"]) == agent_nodes.FLICKERS


def test_the_finishes_and_the_fire_are_the_editors():
    agentfx = pytest.importorskip("product.scene.agentfx")
    for name in ("TINT_FLOOR", "TINT_GAMMA", "TINT_CHROMA", "TONGUES", "REACH_MIN", "HEAT"):
        assert getattr(agent_nodes, name) == getattr(agentfx, name), name
    assert np.array_equal(agent_nodes.SCORCH, agentfx.SCORCH) and np.array_equal(agent_nodes.CHAR, agentfx.CHAR)


@pytest.mark.slow       # a recording and two files
def test_the_forest_through_the_products_provider(tmp_path, scene_provider_slot):
    pytest.importorskip("product.scene.provider")
    from nagasim import experiments

    scene_provider_slot.set_provider(None)
    trace, _results = experiments.record_run(str(FOREST), seed=0)
    document = ModelDocument.load(str(FOREST))
    path = animated.write_animated(document, trace.events, tmp_path / "f.glb", window=(0, 10))
    file = _File(path.read_bytes())
    count = sum(p["count"] for p in json.loads(FOREST.read_text(encoding="utf-8"))["populations"])
    assert len(file.agents) == count == 102
    assert len(file.doc["meshes"]) < 20 and path.stat().st_size < 5_000_000
    assert any(n.get("name") == "fire" for n in file.nodes)
