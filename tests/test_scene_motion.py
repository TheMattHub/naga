"""The engine's frame producer (`nagasim.scene.motion`, engine 3D export phase 2, Task 3): rows and
part rows with stable ids from a recorded run, under the null provider, no product module."""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import provider_slot

from nagasim.scene import provider as seam
from nagasim.scene.motion import SHOWN, Motion, Sample, record_motion, sample

MODEL = Path(__file__).resolve().parent.parent / "nagasim" / "models" / "test_line.json"
RATE = 5
LENGTH = 60.0               # model seconds (test_line's unit)


@pytest.fixture(scope="module")
def recorded():
    from nagasim import experiments
    from nagasim.core.document import ModelDocument

    with provider_slot():       # module scope: `scene_provider_slot` is per test
        seam.set_provider(seam.NullProvider())
        trace, _results = experiments.record_run(str(MODEL), seed=0)
        document = ModelDocument.load(str(MODEL))
        start = float(document.simulation.get("warmup") or 0.0)
        motion, sampler = record_motion(document, trace.events, start=start, length=LENGTH,
                                        rate=RATE, spu=1.0)
        yield motion, sampler, start


@pytest.mark.slow       # the module's recording takes about 3.5 s
def test_motion_frames_have_the_read_run_shape(recorded):
    motion, _sampler, _start = recorded
    frames = motion.frames()
    assert len(frames) == len(motion.times) and any(f["rows"] for f in frames)
    for frame in frames:
        for row in frame["rows"].values():
            assert len(row) == 6 and isinstance(row[0], int) and 0 <= row[0] < len(motion.templates)
        for part in frame["parts"].values():
            assert len(part) == 8
            assert abs(math.sqrt(sum(v * v for v in part[3:7])) - 1.0) < 1e-6


@pytest.mark.slow       # the module's recording takes about 3.5 s
def test_motion_ids_are_stable_across_samples(recorded):
    motion, sampler, start = recorded
    samples = sample(sampler, start, LENGTH, 1.0, False, None, step=1.0 / RATE)
    again = Motion(samples, (), sampler.poser, seam.DEFAULT_PALETTE.status, sampler.hidden)
    assert again.rows == motion.rows            # a second sweep of the sampler gives the same rows
    ids: dict[int, int] = {}
    for one, rows in zip(samples, again.rows):
        # Token rows come first in a sample's rows, in token order.
        for token, rid in zip(one.tokens, rows):
            assert ids.setdefault(token[0], rid) == rid
    assert len(set(ids.values())) == len(ids)
    for k in range(1, len(again.rows)):
        before, rows = again.rows[k - 1], again.rows[k]
        moved = sum(1 for rid, row in rows.items()
                    if rid in before and (before[rid][1] != row[1] or before[rid][3] != row[3])
                    and rid >> 30 != 1 and rid not in again.fixtures)
        assert again.moved[k] == moved
    assert sum(again.moved) > 0


@pytest.mark.slow       # the module's recording takes about 3.5 s
def test_rate_sets_the_sample_times(recorded):
    motion, _sampler, start = recorded
    step = 1.0 / (RATE * 1.0)
    assert len(motion.times) == math.floor(LENGTH / step + 1e-9) + 1
    assert motion.times[0] == start
    assert all(abs(b - a - step) < 1e-9 for a, b in zip(motion.times, motion.times[1:]))


def test_unrigid_owner_has_no_part_rows():
    """Review Focus 4 of phases 0-1: a pose that is no rigid move at one sample leaves its owner
    with no part row at any sample, and no rig. A rigid owner's rows reach `frames()` as a
    translation and a unit quaternion."""
    sheared = np.eye(4)
    sheared[0, 1] = 0.5
    turned = np.array([[0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 2.0], [-1.0, 0.0, 0.0, 3.0],
                       [0.0, 0.0, 0.0, 1.0]])     # 90 degrees about y, then moved by (1, 2, 3)

    def one(matrix, t):
        return Sample(tokens=[], movers=[], poses={"cell": ({"arm": matrix}, set())}, states={},
                      fills={}, pads={}, signs={}, agents=False, load={}, t=t)

    poser = SimpleNamespace(parts={"cell": ["base", "arm"], "other": ["arm", "lid"]})
    rigid_only = Sample(tokens=[], movers=[], poses={"other": ({"lid": turned}, set())}, states={}, fills={},
                        pads={}, signs={}, agents=False, load={}, t=0.0)
    samples = [one(np.eye(4), 0.0), one(sheared, 1.0), one(np.eye(4), 2.0)]
    samples[0].poses.update(rigid_only.poses)
    motion = Motion(samples, ("cell", "other"), poser, {"off": "#000000"})
    cell = 3 << 30 | 0
    assert all(key[0] != cell for parts in motion.parts for key in parts)
    assert (3 << 30 | 1, 0) in motion.parts[0]
    assert motion.unrigid == 1 and motion.rigs == [[1, 2]]
    # test_line draws no part row under the null provider: the part shape is checked here.
    parts = motion.frames()[0]["parts"]
    assert parts[(3 << 30 | 1, 0)] == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, SHOWN)
    lid = parts[(3 << 30 | 1, 1)]
    half = math.sqrt(0.5)
    assert lid[:3] == (1.0, 2.0, 3.0) and lid[7] == SHOWN
    assert np.allclose(lid[3:7], (0.0, half, 0.0, half), atol=1e-12, rtol=0.0)
