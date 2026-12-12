"""#2212: between two sequential picks a delta of pick_and_place_line turned its row tool 180
degrees in a 49 ms hover while holding products, about three times its yaw axis's 1,200 deg/s.
Now (D1898) every hover lasts at least its turn over the cell's `timing.yaw_speed` (else the
robot's yaw axis speed, else 1,200 deg/s), and a sequential pick or place takes, of the poses that
put the same cups over the same places (the tool's rotational symmetry, from its cup layout), the
one nearest the current yaw.

Read from the trace alone: each `cycle_phase` carries the tool's yaw at its end."""
import json
from pathlib import Path

import pytest

from conftest import create, dispose, layout

from nagasim import api
from nagasim.core import pickplace as align
from nagasim.core.trace import TraceRecorder

BUNDLED = Path(__file__).resolve().parents[1] / "nagasim" / "models" / "pick_and_place_line.json"
DELTAS = ("delta_1", "delta_2", "delta_3", "delta_4")


def _turn(a, b):
    return abs((b - a + 180.0) % 360.0 - 180.0)


def _events(model, run_length=None, seed=0):
    recorder = TraceRecorder()
    kwargs = {} if run_length is None else {"run_length": run_length}
    api.run_model(model, replications=1, seed=seed, trace=recorder, **kwargs)
    return recorder.events


def _line():
    model = json.loads(BUNDLED.read_text(encoding="utf-8"))
    for block in model["blocks"]:
        if block["type"] == "PICKCELL":       # the limit comes from the robot's yaw axis
            assert "yaw_speed" not in block["params"]["timing"]
    return model


def _rates(events, cell):
    """(degrees a second, phase) of every phase of *cell* that turns the tool."""
    out, yaw = [], None
    for e in events:
        if e.block != cell or e.kind != "cycle_phase":
            continue
        if yaw is not None and _turn(yaw, e.y1) > 1e-6:
            out.append((_turn(yaw, e.y1) / e.duration if e.duration > 0 else float("inf"), e))
        yaw = e.y1
    return out


def test_mirror_reads_a_row_tools_half_turn_and_an_off_centre_cup_has_none():
    row = [(-0.1, 0.0, 0.0), (0.0, 0.0, 0.0), (0.1, 0.0, 0.0)]
    assert align.mirror(row, (0.0, 0.0), 180.0) == (2, 1, 0)
    assert align.mirror(row, (0.0, 0.0), 0.0) == (0, 1, 2)
    assert align.mirror(row, (0.0, 0.0), 90.0) is None
    grid = [(x, y, 0.0) for y in (-0.05, 0.05) for x in (-0.05, 0.05)]
    assert align.mirror(grid, (0.0, 0.0), 180.0) == (3, 2, 1, 0)
    # a quarter turn covers the same places but turns each held product a quarter
    assert align.mirror(grid, (0.0, 0.0), 90.0) is None
    assert align.mirror([(0.0, 0.0, 0.0)], (0.05, 0.0), 180.0) is None


def test_no_turn_in_a_run_is_faster_than_the_yaw_axis():
    """The robot record's yaw axis a4 turns at most 1,200 deg/s; the model sets no
    `timing.yaw_speed`, so that is the limit (before: 3,670 deg/s at 16.05 s)."""
    events = _events(_line(), run_length=60.0)
    rates = [r for cell in DELTAS for r in _rates(events, cell)]
    assert len(rates) > 50
    fastest = max(rates, key=lambda r: r[0])
    assert fastest[0] <= 1200.0 * (1 + 1e-6), (fastest[0], fastest[1].block, fastest[1].t)


def test_a_symmetric_tool_never_turns_half_round_to_a_pose_it_could_take_unturned():
    """A three-cup row is the same tool turned 180 degrees with cups 0 and 2 swapped. A pick
    whose held cups are the same set swapped (none, cup 1, or cups 0 and 2) can always be made
    at the current yaw with the mirrored cup, so it never turns half round. With cups 0 and 1
    (or 1 and 2) held the free cup's end of the row is the other one turned, a different pose:
    that turn stays, timed by the test above."""
    events = _events(_line(), run_length=60.0)
    mirror = {0: 2, 1: 1, 2: 0}
    bad, checked = [], 0
    for cell in DELTAS:
        held, yaw, start = set(), None, None
        for e in events:
            if e.block != cell:
                continue
            if e.kind == "cycle_phase":
                if e.state == "hover":
                    start = yaw
                yaw = e.y1
            elif e.kind == "grip":
                cup = int(e.value)
                if start is not None and {mirror[h] for h in held} == held:
                    checked += 1
                    if _turn(start, e.y1) > 90.0:
                        bad.append((cell, round(e.t, 3), sorted(held), cup))
                held.add(cup)
            elif e.kind == "release":
                held.discard(int(e.value))
    assert checked > 100
    assert bad == []


# -- an asymmetric tool: one cup 5 cm off the tool's centre ----------------------------------

FAST = {"name": "fast", "at_override": 1.0, "rows": [
    ["ptp", "empty", 1, 0.00001], ["ptp", "empty", 2000, 0.02],
    ["ptp", "loaded", 1, 0.00001], ["ptp", "loaded", 2000, 0.02],
    ["lift", "empty", 10, 0.01], ["lift", "empty", 100, 0.1],
    ["lift", "loaded", 10, 0.01], ["lift", "loaded", 100, 0.1]]}


def _belt(name, speed, at):
    return {"name": name, "description": name, "type": "FLOWBELT", "position": [1, 0],
            "layout_position": list(at), "params": {"length": 2.0, "speed": speed, "pitch": 0.5,
                                                    "pitch_type": "TRAY"}}


def _offset_cup_line(tcp, yaw_speed=None):
    timing = {"table": FAST} if yaw_speed is None else {"table": FAST, "yaw_speed": yaw_speed}
    cell = {"name": "robot", "description": "robot", "type": "PICKCELL", "position": [3, 3],
            "params": {"tool": {"cups": {"row": {"count": 1, "pitch": 0.05}}, "tcp": list(tcp)},
                       "pick_areas": [{"belt": "infeed", "from": 0.0, "length": 1.0, "width": 0.4}],
                       "place_areas": [{"belt": "collector", "from": 0.0, "length": 1.0,
                                        "width": 0.4}],
                       "timing": timing, "home": [0.5, 0.0, 0.05],
                       "moves": {"lift": 0.05, "tracking_pick": 0.1, "tracking_place": 0.1,
                                 "pick_angles": [0], "place_angles": [180]}}}
    blocks = [create("products", arrival_mode="Lanes",
                     lanes=[{"lateral": 0.0, "intervals": [3.0], "end": 10.0}], e_type="PART"),
              _belt("infeed", 0.1, (0.0, 0.0)), dispose("missed"),
              _belt("collector", 0.0, (0.0, -0.5)), dispose("out"), cell]
    links = [{"source": "products", "target": "infeed"}, {"source": "infeed", "target": "missed"},
             {"source": "collector", "target": "out"}]
    tray = {"name": "TRAY", "shape": "box", "color": "GRAY",
            "carrier": {"shape": "tray", "slots": {"row": {"count": 4, "pitch": 0.1}}}}
    return layout(blocks, links, entities=[tray],
                  simulation={"time_limit": 12.0, "warmup": 0, "replications": 1,
                              "time_unit": "seconds", "length_unit": "meters"})


@pytest.mark.parametrize("yaw_speed, limit", [(None, 1200.0), (300.0, 300.0)])
def test_an_asymmetric_tool_still_turns_and_its_turn_sets_the_hover(yaw_speed, limit):
    """Picked at yaw 0 and placed at yaw 180 (its only angles), a cup off the tool's centre is
    not the same tool turned, so every move turns half round. The table's moves take
    milliseconds, so each hover lasts the turn: 180 / 1,200 s with no robot and no
    `yaw_speed`, 180 / 300 s with `yaw_speed: 300`."""
    events = _events(_offset_cup_line((0.05, 0.0), yaw_speed))
    moves = [e for e in events if e.kind in ("grip", "release")]
    assert len(moves) >= 4
    turns = _rates(events, "robot")
    assert len(turns) == len(moves) - 1         # every move but the first turns
    for rate, phase in turns:
        assert phase.state == "hover"
        assert rate == pytest.approx(limit, rel=1e-6)
