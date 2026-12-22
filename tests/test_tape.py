"""The tape of a run (PHASE7 7.7, D197): `core/tape.py` against `Timeline.state_at`.

The reference is `Timeline` itself, asked out of order (its rewind path): there is no
second reducer here, in Python or anywhere else (ARCHITECTURE section 6, rule 13).
"""
import json
import random
import re
from pathlib import Path

import pytest

from nagasim import api
from nagasim.core import cranes as cranes_module, tape, trace as trace_module
from nagasim.core.network import GRID_CELL_M, build_network, near_neighbours, point_on_path
from nagasim.core.playback import Timeline
from nagasim.core.schema import load_layout
from nagasim.core.trace import TraceRecorder

MODELS = Path(__file__).resolve().parents[1] / "nagasim" / "models"
# Submodels, fleets on a network, levels with assets, motion and chargers, system
# dynamics, agents in a space.
SIX = ("two_cell_line.json", "warehouse_forklifts.json", "warehouse_library.json",
       "automation_floor.json", "sd_sir.json", "abm_nagel_schreckenberg.json")
_RECORDED: dict = {}


def recorded(model: str, max_events=None):
    """(layout, TraceRecorder) of one replication of a bundled model: run once, or
    again with a recorder that stops at *max_events*."""
    if model in _RECORDED and max_events is None:
        return _RECORDED[model]
    recorder = TraceRecorder(max_events)
    api.run_model(str(MODELS / model), replications=1, seed=0, warmup=0, run_length=200,
                  trace=recorder)
    record = (load_layout(str(MODELS / model)), recorder)
    if max_events is None:
        _RECORDED[model] = record
    return record


def assert_tape_equals_timeline(layout: dict, events, run: dict, picks: int = 40) -> None:
    """Every frame picked (shuffled, so the reference rewinds) says what a fresh
    `Timeline` says at that instant. Also used on the tape read back from a player
    file (`tests/test_player.py`)."""
    scene, times, frames = run["scene"], run["t"], run["frames"]
    names = [block["name"] for block in scene["blocks"]]
    blocks = {block["name"]: block for block in scene["blocks"]}
    floor = scene["view"] == "layout"
    network = build_network(layout.get("network"))
    reference = Timeline(events)
    # #2339: on the floor a crane lift is drawn as the editor draws it (`TapeWriter._lifted`): the
    # load sits in its source row until the grab, on the hook, then in its target row. The Timeline
    # holds it in transit with no path, so the lifted entities are judged by that rule, not the line.
    cranes = [c for c in layout.get("cranes") or [] if c.get("serves")] if floor else []
    lifts = [lift for found in cranes_module.lifts(events, cranes).values() for lift in found] if cranes else []
    crane_index = {crane["name"]: i for i, crane in enumerate(cranes)}     # `cr` lists the hooks in this order
    indices = random.Random(0).sample(range(len(times)), min(picks, len(times)))
    assert indices != sorted(indices) or len(indices) < 3
    for k in indices:
        t, frame = times[k], frames[k]
        state = reference.state_at(t)
        where = f"sample {k} (t = {t})"
        lifted = {lift.entity_id: lift for lift in lifts if min(lift.t0, lift.s0) <= t < max(lift.t1, lift.s1)}
        touched = {name for lift in lifted.values() for name in (lift.src, lift.dst)}
        seen = {entity: [] for entity in lifted}     # where each lifted load is drawn
        shown = {}                                   # block: the ids its waiting row draws
        assert frame["n"] == [state["counts"].get(name, 0) for name in names], where
        assert frame["s"] == [state["in_service"].get(name, 0) for name in names], where
        assert frame["k"] == [reference.created_until(t), reference.disposed_until(t)], where
        if not floor:       # every block is drawn: no entity may be lost
            assert sum(frame["n"]) == sum(state["counts"].values()), where
        assert {scene["resources"][index]: {"state": lamp, "busy": busy, "capacity": capacity}
                for index, lamp, busy, capacity in frame.get("r", [])} == state["resources"], where
        for index, name in enumerate(names):
            waiting = state["queues"].get(name, [])
            assert frame["n"][index] - frame["s"][index] == len(waiting), (where, name)
            row = frame.get("q", {}).get(str(index), [[], []])
            types = [scene["types"][i]["name"] for i in row[0]]
            if name in touched:     # the other loads keep their order; a lifted one only in its lift's rows
                drawn = shown[name] = frame.get("qi", {}).get(str(index), [[], []])[0]
                for entity in drawn:
                    if entity in lifted:
                        seen[entity].append(name)
                        assert name in (lifted[entity].src, lifted[entity].dst), (where, name, entity)
                others = [e for e in drawn if e not in lifted]
                assert others == [e for e in waiting if e not in lifted][:len(others)], (where, name)
                assert len(drawn) >= min(len(waiting), tape.ROW) - len(lifted), (where, name)
            else:
                assert types == [state["entities"][e][1].upper() for e in waiting[:tape.ROW]], where
            assert len(row[1]) == min(frame["s"][index], tape.ROW), (where, name)
        levels = {scene["levels"][int(index)]["name"]: value
                  for index, value in frame.get("lv", {}).items()}
        expected = {name: value for name, value in state["levels"].items() if value is not None}
        assert levels == pytest.approx(expected, abs=1e-5), where
        tokens = len(frame.get("tok", [])) + frame.get("tokx", 0)
        if not floor:
            assert tokens == len(state["in_transit"]), where
        for entity, kind, x, y in frame.get("tok", []):
            if entity in lifted:        # on a hook, the hook of the crane carrying it
                seen[entity].append("hook")
                hook = frame["cr"][crane_index[lifted[entity].crane]]
                assert scene["types"][kind]["name"] == lifted[entity].e_type.upper(), where
                assert [x, y] == hook[2:4] and hook[4] == 1, (where, entity)
                continue
            source, target, progress, e_type, path, _branch = state["in_transit"][entity]
            assert scene["types"][kind]["name"] == e_type.upper(), where
            path = [node for node in path if network.has(node)]
            if floor and path:
                want = point_on_path(network, path, progress)
            else:       # on the line between the two block centres, at its progress
                (x0, y0), (x1, y1) = ((blocks[source]["x"], blocks[source]["y"]),
                                      (blocks[target]["x"], blocks[target]["y"]))
                share = min(max(progress, 0.0), 1.0)
                want = (x0 + (x1 - x0) * share, y0 + (y1 - y0) * share)
            assert [x, y] == pytest.approx(want, abs=2e-3), (where, entity)
        for entity, lift in lifted.items():     # the phase decides where the load is drawn, once
            u = (t - lift.s0) / max(lift.s1 - lift.s0, 1e-12)
            if u < cranes_module.GRAB:          # in its source row (none: it rode a carrier in)
                place = lift.src if lift.src_slot is not None else None
            elif u >= cranes_module.LAND:
                place = lift.dst
            else:
                place = "hook"
            # Absent only where a cap hides it: a full row (ROW), or tokens over the frame's cap (tokx).
            hidden = (place is None or (place == "hook" and frame.get("tokx", 0) > 0)
                      or (place in shown and len(shown[place]) >= tape.ROW))
            assert seen[entity] == ([place] if place is not None else []) or (hidden and not seen[entity]), \
                (where, entity, u, seen[entity])
        if k > 0 and "mvx" not in frame:        # the moves of the step, as the scene names them
            want = [[e_type.upper(), source, target, when]
                    for entity, e_type, source, target, when, _branch
                    in reference.moves_between(times[k - 1], t)
                    if entity not in state["in_transit"] and source in blocks and target in blocks]
            got = [[scene["types"][i]["name"], names[a], names[b], when]
                   for i, a, b, when in frame.get("mv", [])]
            assert got == want, where
        if floor:
            placed = 0
            for (fleet, unit), (path, progress, moving) in state["movers"].items():
                path = [node for node in path if network.has(node)]
                if not path:
                    continue
                placed += 1
                x, y = point_on_path(network, path, progress)
                entry = next(e for e in frame["veh"]
                             if (scene["fleets"][e[0]], e[1]) == (fleet, unit))
                assert entry[2:4] == pytest.approx([x, y], abs=1e-3), where
                assert entry[5] == moving, where
            assert len(frame.get("veh", [])) == placed, where
            agents = {(scene["pops"][pop], index): (x, y)
                      for pop, index, x, y, _colour in frame.get("ag", [])}
            assert len(agents) + frame.get("agx", 0) == len(state["agents"]), where
            for key, (x, y) in agents.items():
                assert (x, y) == pytest.approx(state["agents"][key][:2], abs=1e-3), where


@pytest.mark.parametrize("model", SIX)
@pytest.mark.parametrize("view", tape.VIEWS)
def test_state_at_t_equals_timeline(model, view):
    layout, recorder = recorded(model)
    run = tape.TapeWriter(layout, view).run(recorder, 400)
    assert len(run["t"]) == len(run["frames"]) == 401
    assert run["t"][0] == 0.0 and run["t"][-1] == Timeline(recorder.events).duration
    assert run["t"] == sorted(run["t"])
    assert_tape_equals_timeline(layout, recorder.events, run)
    json.dumps(run)                                 # plain data, nothing else


def test_the_six_models_put_every_frame_key_on_a_tape():
    """The check above would pass on a writer that left a key out everywhere."""
    seen = set()
    for model in SIX:
        layout, recorder = recorded(model)
        for view in tape.VIEWS:
            for frame in tape.TapeWriter(layout, view).run(recorder, 200)["frames"]:
                seen |= set(frame)
    assert seen >= {"n", "s", "st", "u", "q", "r", "lv", "k", "tok", "veh", "ag", "mv"}


def test_the_scene_holds_the_layouts_geometry_and_nothing_else():
    layout, recorder = recorded("warehouse_forklifts.json")
    flat = tape.TapeWriter(layout, "schematic").run(recorder, 20)["scene"]
    floor = tape.TapeWriter(layout, "layout").run(recorder, 20)["scene"]
    by_name = {block["name"]: block for block in layout["blocks"]}
    for block in flat["blocks"]:
        assert [block["x"], block["y"]] == by_name[block["name"]]["position"]
        assert (block["w"], block["h"]) == (120.0, 60.0)
    assert all((block["w"], block["h"]) == (6.0, 3.0) for block in floor["blocks"])
    assert flat["segments"] == [] and len(floor["segments"]) == len(layout["network"]["segments"])
    assert len(flat["links"]) == len(layout["links"])
    assert set(flat) == {"view", "box", "blocks", "links", "segments", "types", "resources",
                         "levels", "fleets", "pops", "colors"}
    assert all(set(block) <= {"name", "label", "x", "y", "w", "h", "q"} for block in flat["blocks"])
    x0, y0, x1, y1 = floor["box"]
    assert all(x0 <= x <= x1 and y0 <= y <= y1 for x, y, *_ in
               [(b["x"], b["y"]) for b in floor["blocks"]])


def test_an_auto_named_asset_is_labelled_with_its_description():
    blocks = [{"name": "submodel_3", "description": "Paint shop", "type": "SUBMODEL",
               "position": [0, 0], "params": {}},
              {"name": "saw", "description": "the saw", "type": "PROCESS", "position": [200, 0],
               "params": {"resource_name": "Saw"}}]
    scene = tape.TapeWriter({"blocks": blocks, "links": [{"source": "submodel_3", "target": "saw"},
                                                         {"source": "saw", "target": "gone"}]},
                            "schematic").run([], 10)["scene"]
    assert [block["label"] for block in scene["blocks"]] == ["Paint shop", "saw"]
    assert [block.get("q") for block in scene["blocks"]] == [None, 1]
    assert scene["links"] == [[0, 1]]           # a link to a block that is not drawn is not drawn


def test_past_a_cap_a_frame_holds_a_count(monkeypatch):
    """Review focus: a burst may not make the file grow without bound, and what is
    left out is counted, never silently dropped."""
    layout, recorder = recorded("warehouse_forklifts.json")
    full = tape.TapeWriter(layout, "schematic").run(recorder, 100)
    busiest = max(full["frames"], key=lambda frame: len(frame.get("tok", [])))
    assert len(busiest["tok"]) > 1 and "tokx" not in busiest
    moves = max(len(frame.get("mv", [])) for frame in full["frames"])
    assert moves > 1
    monkeypatch.setattr(tape, "MAX_TOKENS", 1)
    monkeypatch.setattr(tape, "MAX_MOVES", 1)
    monkeypatch.setattr(tape, "ROW", 1)
    capped = tape.TapeWriter(layout, "schematic").run(recorder, 100)
    for before, after in zip(full["frames"], capped["frames"]):
        assert len(after.get("tok", [])) <= 1
        assert len(after.get("tok", [])) + after.get("tokx", 0) == len(before.get("tok", []))
        if len(before.get("mv", [])) > 1:
            assert "mv" not in after and after["mvx"] == len(before["mv"])
        assert all(len(row[0]) <= 1 and len(row[1]) <= 1 for row in after.get("q", {}).values())
    assert capped["frames"][-1]["n"] == full["frames"][-1]["n"]     # the counts are whole
    agents_layout, agents = recorded("abm_nagel_schreckenberg.json")
    crowded = tape.TapeWriter(agents_layout, "layout").run(agents, 20)["frames"][-1]
    assert len(crowded["ag"]) == 1 and crowded["agx"] == 5


def test_a_truncated_trace_gives_a_tape_ending_at_its_last_event():
    layout, recorder = recorded("two_cell_line.json", max_events=300)
    assert recorder.truncated and len(recorder.events) == 300
    run = tape.TapeWriter(layout, "schematic").run(recorder, 50)
    assert run["truncated"] is True and run["events"] == 300
    assert run["t"][-1] == max(event.t for event in recorder.events) < 200


def test_an_empty_trace_is_one_frame_and_a_bare_event_list_is_a_trace():
    layout, recorder = recorded("two_cell_line.json")
    empty = tape.TapeWriter(layout, "schematic").run([], 50)
    assert empty["t"] == [0.0] and len(empty["frames"]) == 1 and empty["truncated"] is False
    assert sum(empty["frames"][0]["n"]) == 0
    assert tape.TapeWriter(layout, "schematic").run(list(recorder.events), 30) \
        == tape.TapeWriter(layout, "schematic").run(recorder, 30)


def test_a_live_timeline_gives_the_recorded_frame():
    """The monitor page (later) feeds `frame` from a live timeline, which keeps no
    event log and only moves forward: same frames, sample by sample."""
    layout, recorder = recorded("two_cell_line.json")
    events = sorted(recorder.events, key=lambda event: event.t)
    times = tape.TapeWriter(layout, "schematic").run(recorder, 60)["t"]
    recorded_writer, live_writer = (tape.TapeWriter(layout, "schematic") for _ in range(2))
    whole, live = Timeline(events), Timeline([], live=True)
    cursor, previous = 0, None
    for t in times:
        chunk = []
        while cursor < len(events) and events[cursor].t <= t:
            chunk.append(events[cursor])
            cursor += 1
        live.append(chunk)
        assert live_writer.frame(live, t, previous) == recorded_writer.frame(whole, t, previous), t
        previous = t


def test_views_and_the_default_view():
    assert tape.default_view({}) == "schematic"
    assert tape.default_view({"network": {"nodes": [{"name": "a", "x": 0, "y": 0}]}}) == "layout"
    assert tape.default_view({"agent_types": [{"name": "A"}]}) == "schematic"
    assert tape.default_view({"agent_types": [{"name": "A", "space": {"kind": "grid"}}]}) == "layout"
    building = {"extent": [0, 0, 10, 10]}
    assert tape.default_view({"building": building, "blocks": [{"name": "a"}]}) == "schematic"
    assert tape.default_view({"building": building, "blocks": [{"name": "a", "layout_position": [1, 1]}]}) == "layout"
    with pytest.raises(ValueError, match="unknown view 'top'"):
        tape.TapeWriter({}, "top")


def test_a_block_with_no_plan_place_goes_a_cell_from_its_nearest_placed_neighbour():
    """#2092 (D1559): one cell past the upstream neighbour, else before the downstream one, bumped
    off other blocks; a chain from both ends; an unlinked block past the plan's right edge."""
    c = GRID_CELL_M
    names = ["src", "a", "b", "c", "d", "sink", "lone"]
    at = {"src": [0, 0], "d": [c, 0], "sink": [100, 0]}
    layout = {"building": {"extent": [0, 0, 120, 40]},
              "blocks": [{"name": n, **({"layout_position": at[n]} if n in at else {})} for n in names],
              "links": [{"source": "src", "target": "a"}, ["a", "b"], ["b", "c"], ["c", "sink"]]}
    placed = near_neighbours(layout)
    assert placed == {"a": (c, c),                   # (c, 0) is d's: bumped a cell
                      "b": (2 * c, c),               # one cell past a
                      "c": (100 - c, 0.0),           # one hop from sink, two from a
                      "lone": (100 + c, 0.0)}
    assert near_neighbours(layout) == placed         # deterministic
    assert near_neighbours({**layout, "network": {"nodes": [{"name": "n", "x": 0, "y": 0}]}}) == {}
    odd = {**layout, "links": [{"source": ["src"], "target": "a"}, [{"x": 1}, "b"]] + layout["links"]}
    assert near_neighbours(odd) == placed            # malformed link ends are skipped


def test_a_fan_out_of_2000_unplaced_blocks_gets_2000_places():
    """Review fix: 2,000 blocks off one source each get a place of their own, the first one cell
    past the source (the bump reads nearby cells only; no wall-clock budget in the fast set)."""
    blocks = [{"name": "src", "layout_position": [0, 0]}] + [{"name": f"b{i}"} for i in range(2000)]
    layout = {"building": {"extent": [0, 0, 10, 10]}, "blocks": blocks,
              "links": [["src", f"b{i}"] for i in range(2000)]}
    placed = near_neighbours(layout)
    assert len(set(placed.values())) == 2000 and placed["b0"] == (GRID_CELL_M, 0.0)


def _lines_run(fn, *args):
    """How many lines of nagasim/core/network.py run in fn(*args): a work count, not a time."""
    import sys
    from nagasim.core import network
    count = [0]

    def tracer(frame, event, _arg):
        if frame.f_code.co_filename != network.__file__:
            return None

        def local(_frame, kind, _a):
            count[0] += kind == "line"
            return local
        return local(frame, event, None)
    before = sys.gettrace()
    sys.settrace(tracer)
    try:
        result = fn(*args)
    finally:
        sys.settrace(before)
    return result, count[0]


def test_a_chain_of_unplaced_blocks_is_placed_in_linear_work():
    """M5: a chain of n unplaced blocks off one placed end is placed one cell further per hop, and
    the work grows with n, not n squared (each pass reads only what the last one placed)."""
    def chain(n):
        blocks = [{"name": "p", "layout_position": [0, 0]}] + [{"name": f"c{i}"} for i in range(n)]
        links = [["p", "c0"]] + [[f"c{i}", f"c{i + 1}"] for i in range(n - 1)]
        return {"building": {"extent": [0, 0, 10, 10]}, "blocks": blocks, "links": links}
    placed, small = _lines_run(near_neighbours, chain(200))
    assert [placed[f"c{i}"] for i in (0, 199)] == [(GRID_CELL_M, 0.0), (200 * GRID_CELL_M, 0.0)]
    _, large = _lines_run(near_neighbours, chain(800))
    assert large < 5 * small          # four times the blocks; quadratic work would be 16 times


def test_a_bad_layout_position_counts_as_no_place(tmp_path):
    """Review fix: "x", NaN or inf is no plan place; the player still builds."""
    from nagasim import player
    from nagasim.experiments import BASELINE
    layout = json.loads((Path(tape.__file__).parents[1] / "models" / "decide_routing.json").read_text("utf-8"))
    layout["building"] = {"extent": [0, 0, 150, 60]}
    bad = iter(["x", [float("nan"), 1], [1, float("inf")]])
    for block in layout["blocks"]:
        block["layout_position"] = [10, 30] if block["name"] == "create_1" else next(bad, [130, 30])
    assert tape.default_view(layout) == "layout"
    path = tmp_path / "m.json"
    path.write_text(json.dumps(layout), encoding="utf-8")
    recorder = TraceRecorder(None)
    api.run_model(str(path), replications=1, seed=0, warmup=0, run_length=20, trace=recorder)
    page = player.build_player(load_layout(str(path)), {BASELINE: recorder}, samples=60)
    assert "decide_1" in page


def test_plan_places_final_review_m5():
    """M5: a block set one cell beside another clears the layout view's 6 x 3 box; a place
    [x, y, z] counts by its first two numbers (as it did before #2092); a place past 1e9 m is
    no place, so the bump always ends."""
    from nagasim.core.network import plan_place
    width, height = tape._BOX["layout"]
    assert GRID_CELL_M >= width + 1 and GRID_CELL_M >= height + 1
    assert plan_place([1, 2, 3]) == (1.0, 2.0) and plan_place([1]) is None
    assert plan_place([1e300, 0]) is None and plan_place([1e9, 0]) == (1e9, 0.0)
    layout = {"building": {"extent": [0, 0, 10, 10]},
              "blocks": [{"name": "far", "layout_position": [1e300, 0]}, {"name": "a", "layout_position": [0, 0]},
                         {"name": "b"}], "links": [["far", "b"], ["a", "b"]]}
    # "far" is unplaced and set before its downstream b; the call returns (it hung before)
    assert near_neighbours(layout) == {"b": (GRID_CELL_M, 0.0), "far": (0.0, GRID_CELL_M)}


def test_a_three_number_place_is_drawn_in_a_network_models_layout_view():
    """M5b: a [x, y, z] layout_position (valid, kept by load_layout) drew the block at the base."""
    layout = json.loads((Path(tape.__file__).parents[1] / "models" / "decide_routing.json").read_text("utf-8"))
    layout["network"] = {"nodes": [{"name": "n0", "x": 0, "y": 0}, {"name": "n1", "x": 50, "y": 0}],
                         "segments": [{"from": "n0", "to": "n1"}]}
    for i, block in enumerate(layout["blocks"]):
        block["layout_position"] = [10.0 * i, 5.0, 1.0]
    writer = tape.TapeWriter(layout, "layout")
    assert set(writer._blocks) == {b["name"] for b in layout["blocks"]}


def test_the_writer_never_names_a_trace_event():
    """Rule 13: the tape is read from `Timeline`, so no event kind appears in the
    module (a second reducer would have to name them)."""
    source = Path(tape.__file__).read_text(encoding="utf-8")
    named = [kind for kind in sorted(trace_module._RECORDED_EVENTS)
             if re.search(rf"\b{kind}\b", source)]
    assert named == []
    assert ".kind" not in source


def test_a_frame_shares_its_agent_budget_and_names_a_thinned_population():
    """D2143: past the frame's budget a small population is drawn whole and the large ones share
    the rest, the same agents from frame to frame; a thinned population gets [pop, drawn, total],
    its total the run's own live count (#2381), or what was recorded where that is everyone."""
    agents = {("Scouts", i): (0, 0, "Patrol", None) for i in range(10)}
    agents.update({("Trees", i): (0, 0, "Healthy", None) for i in range(1600)})
    agents.update({("Water", i): (0, 0, "Ready", None) for i in range(10)})
    kept = tape._shared(agents, 250)
    counts = {pop: sum(1 for (p, _), _row in kept if p == pop) for pop in ("Scouts", "Trees", "Water")}
    assert counts == {"Scouts": 10, "Trees": 230, "Water": 10}
    assert tape._shared(dict(reversed(list(agents.items()))), 250) == kept       # stable
    trees = sorted(i for (p, i), _row in kept if p == "Trees")
    assert len({i // 40 for i in trees}) == 40          # every row of a 40-wide grid, not the first ones
    writer = tape.TapeWriter({"blocks": [], "links": [], "populations": [
        {"name": "Trees", "type": "Tree", "count": 1600}], "simulation": {"agents": {"trace_agents": 200}}},
        "layout")
    recorded = {("Trees", i): row for (pop, i), row in agents.items() if pop == "Trees" and i < 200}
    writer._pops.index("Trees")
    drawn = sorted(recorded.items())[:150]
    assert writer._thinned(recorded, drawn, {"Trees": 1600}) == [[0, 150, 1600]]
    assert writer._thinned(recorded, drawn, {}) == [[0, 150, 200]]
    assert writer._thinned(dict(drawn), drawn, {}) == []
