"""Picked products ride their delta's cups and the cups track the belt (D1870-D1873, Matteo 9 Dec).

The bundled pick_and_place_line, through the one frame recipe the editor's 3D view and the hosted page
share (`frames3d.ViewSampler`). The cup a product is checked against is taken from what is drawn,
not from the code that places the product: the posed arm's effector over the cup's place in the
tool. Display only: the engine's results do not move (`regress_digest`). The robot BATCH's
follow went with its multi-pick tool (D1933)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "nagasim" / "models"


def _sampler(model: str, run_length: float):
    from nagasim import api
    from nagasim.core.document import ModelDocument
    from nagasim.core.trace import TraceRecorder
    from nagasim.scene import frames3d

    layout = json.loads((MODELS / f"{model}.json").read_text(encoding="utf-8"))
    recorder = TraceRecorder()
    api.run_model(layout, replications=1, seed=0, run_length=run_length, trace=recorder)
    return recorder.events, frames3d.ViewSampler(ModelDocument(layout), recorder.events)


def _world(row, p):
    """Asset (glTF) point *p* of robot *row* in the world."""
    from nagasim.scene.scene3d import _rotate_y

    x, z = _rotate_y(float(p[0]), float(p[2]), row.yaw)
    return np.array([row.x + x, float(p[1]), row.z + z])


def _drawn(sampler, t):
    """{id: [(x, z, top) of each row]} of every product drawn at *t*, token or load box."""
    frame, boxes = sampler.frame(t)
    out: dict = {}
    for row in frame.tokens:
        if row.e_type == "PRODUCT":
            out.setdefault(row.id, []).append((row.x, row.z, row.y + (row.size or (0, 0, 0))[2]))
    for box in boxes:
        out.setdefault(box.id, []).append((box.x, box.z, box.y + box.h / 2.0))
    return out


def test_a_model_without_flow_belts_has_no_flow_scene():
    """A model with no flow belt or pick cell has no `FlowScene`: its frames are as before."""
    from nagasim.core.document import ModelDocument
    from nagasim.scene.flow3d import FlowScene

    for model in ("palletizing_line", "conveyor_line"):
        layout = json.loads((MODELS / f"{model}.json").read_text(encoding="utf-8"))
        assert FlowScene.of(ModelDocument(layout), []) is None, model


# -- a PICKCELL's delta (pick_and_place_line) --------------------------------------------------------

@pytest.fixture(scope="module")
def cell_run():
    events, sampler = _sampler("pick_and_place_line", 20.0)
    grips = [e for e in events if e.kind == "grip" and e.block == "delta_1"]
    releases = {e.entity_id: e for e in events if e.kind == "release" and e.block == "delta_1"}
    pairs = [(g, releases[g.entity_id]) for g in grips if g.entity_id in releases][:4]
    assert len(pairs) >= 3
    return events, sampler, pairs


def _arm_cup(sampler, cell: str, cup: int, t: float):
    """World (x, z, lip height) of *cup* of PICKCELL *cell* as drawn at *t*: the posed arm's
    effector part carried from its rest point, less the robot's TCP drop, the cup's place in the
    tool turned by the drawn tool's yaw."""
    from nagasim.core.robotics.delta import delta_fk

    row = next(r for r in sampler.poser.scene.robots if r.name == cell)
    entry = sampler.poser.rigged[cell]
    home = delta_fk(entry["robot"].params, np.asarray(entry["robot"].home, float)[:3])
    matrix = sampler.poses(t)[cell][0]["effector"]
    flange = _world(row, matrix[:3, :3] @ np.array([home[0], home[2], -home[1]]) + matrix[:3, 3])
    (tool,) = [r for r in sampler.frame(t)[0].tokens if r.kind == "tool" and r.block == cell]
    flow_cell = sampler.flow.cells[cell]
    dx = flow_cell.tool.cups[cup][0] - flow_cell.tool.tcp[0]
    dy = flow_cell.tool.cups[cup][1] - flow_cell.tool.tcp[1]
    c, s = math.cos(math.radians(tool.yaw)), math.sin(math.radians(tool.yaw))
    held = flow_cell.tool.cup.height - flow_cell.tool.cup.held_height
    held *= 1.0 - sampler.flow.extended(cell, t).get(cup, 0.0)     # D1896: let out to place
    return np.array([flange[0] + dx * c - dy * s, flange[2] - (dx * s + dy * c),
                     flange[1] - 0.1 + held])


def test_a_cells_held_product_hangs_at_its_cup_through_the_carry(cell_run):
    _events, sampler, pairs = cell_run
    for grip, release in pairs:
        for t in np.linspace(grip.t, release.t, 25, endpoint=False)[1:]:
            (where,) = _drawn(sampler, t)[grip.entity_id]
            cup = _arm_cup(sampler, "delta_1", int(grip.value), t)
            assert where == pytest.approx(tuple(cup), abs=1e-6), (grip.entity_id, t)


def test_a_cells_cup_meets_product_and_pocket_at_their_belts_speed(cell_run):
    """The cup eases onto the moving product over its descend (D1870): at the grip and at the
    release its horizontal speed is the product's belt's and the tray's."""
    events, sampler, pairs = cell_run
    h = 1e-3
    for grip, release in pairs:
        for contact, target in ((grip, grip.entity_id), (release, int(release.ahead))):
            for side in (-1, 1):            # the descend's end and the track's start
                t = contact.t + side * h
                cup = [_arm_cup(sampler, "delta_1", int(contact.value), t + d) for d in (0.0, h / 2)]
                cup_v = (cup[1][:2] - cup[0][:2]) / (h / 2)
                rows = [next(r for r in sampler.frame(contact.t - d)[0].tokens if r.id == target)
                        for d in (h, h / 2)]
                belt_v = np.array([rows[1].x - rows[0].x, rows[1].z - rows[0].z]) / (h / 2)
                assert np.linalg.norm(belt_v) > 0.05
                assert cup_v == pytest.approx(belt_v, abs=0.01), (contact.kind, target, side)


def test_a_cells_product_is_drawn_once_in_every_frame(cell_run):
    _events, sampler, pairs = cell_run
    for grip, release in pairs:
        for t in np.linspace(grip.t - 0.3, release.t + 0.3, 80):
            assert len(_drawn(sampler, t).get(grip.entity_id, ())) == 1, (grip.entity_id, t)


# -- the carry: a gate over what stands on the belts (D1874, Matteo 9 Dec) ---------------------

def _foot(sampler, t, eid):
    """(x, z, bottom, height) of product *eid* as drawn at *t*, token or load box."""
    frame, boxes = sampler.frame(t)
    for row in frame.tokens:
        if row.id == eid and row.e_type == "PRODUCT":
            return np.array([row.x, row.z, row.y, (row.size or (0, 0, 0))[2]])
    box = next(b for b in boxes if b.id == eid)
    return np.array([box.x, box.z, box.y - box.h / 2.0, box.h])


def _velocity(sampler, t, eid, h=2e-3):
    return (_foot(sampler, t + h, eid)[:2] - _foot(sampler, t, eid)[:2]) / h


def _check_carry(sampler, held, t0, t1, ground, clear, contacts=()):
    """Through [t0, t1) each product of *held* ({id: (grip, release)}) lower than *clear* moves
    with one of the *ground* speeds (riding its belt, over its slot or pocket): it never slides
    through what stands there; and each product is carried above *clear* at some point. Times in
    *contacts* (the engine's own grip and place segments, (start, end)) are not checked."""
    above = dict.fromkeys(held, False)
    for t in np.linspace(t0, t1, 240, endpoint=False):
        if any(a <= t <= b for a, b in contacts):
            continue
        for eid, (tg, tr) in held.items():
            if not tg <= t < tr - 2e-3:
                continue
            x, z, bottom, _h = _foot(sampler, t, eid)
            if bottom >= clear - 1e-4:
                above[eid] = True
                continue
            v = _velocity(sampler, t, eid)
            assert min(np.linalg.norm(v - g) for g in ground) < 0.02, (eid, t, bottom, clear, v)
    assert all(above.values()), above


def test_a_cells_carry_clears_belt_and_tray(cell_run):
    """The same for a cell, outside its engine's descend, grip, track and lift (the cups are
    level, so a product held while the next is taken is as low as that one)."""
    _events, sampler, pairs = cell_run
    cell = sampler.flow.cells["delta_1"]
    contacts = [(t, t + d) for (t, d, *_p), kind in zip(cell.phases, cell.kinds)
                if kind != "hover"]
    for grip, release in pairs:
        eid = grip.entity_id
        foot, lying = _foot(sampler, grip.t - 1e-3, eid), _foot(sampler, release.t + 1e-3, eid)
        belt = _velocity(sampler, grip.t - 5e-3, eid)
        tray = _velocity(sampler, release.t + 1e-3, eid)
        clear = max(foot[2], lying[2]) + foot[3]
        _check_carry(sampler, {eid: (grip.t, release.t)}, grip.t, release.t, (belt, tray), clear,
                     contacts)
