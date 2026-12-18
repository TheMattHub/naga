"""Overlapping failures, a seeded sweep (the integrator's suggestion after #2269, #2270, D1989).

Forty cases from one fixed seed: a resource of capacity 1-3 served by jobs, 2-4 failures on it
with random up and down times, each case all "none" (the WAIT rule) or all "leave". At sampled
instants the resource's count of failures in progress (`arbiter.failing`) equals the failures
whose clock reads "down", it is down exactly while one is, never more units are down than it
has, and once none is in progress no unit is still down."""
import random

import pytest

from nagasim.core.session import SimSession

from conftest import create, dispose, layout, process, resource_record, chain

RUN = 120.0
STEP = 0.7          # not a multiple of the drawn times' grid, so instants fall between events


def _case(seed):
    rng = random.Random(seed)
    capacity = rng.randint(1, 3)
    mode = rng.choice(("none", "leave"))
    failures = []
    for k in range(rng.randint(2, 4)):
        up, down = round(rng.uniform(3, 25), 1), round(rng.uniform(1, 15), 1)
        entry = {"name": f"f{k}", "resources": ["M"],
                 "uptime": {"distribution": "Exponential", "dist_params": {"rate": 1 / up}},
                 "downtime": {"distribution": "Exponential", "dist_params": {"rate": 1 / down}}}
        if mode == "leave":
            entry["interrupt"] = "leave"
        failures.append(entry)
    src = create("in", distribution="Exponential", dist_params={"rate": 0.5})
    work = process("work", resource="M", value=round(rng.uniform(1, 4), 1))
    out = dispose("out")
    model = layout([src, work, out], chain(src, work, out),
                   resources=[resource_record("M", capacity)], failures=failures,
                   simulation={"time_limit": RUN, "warmup": 0, "replications": 1})
    return model, capacity, [f["name"] for f in failures]


@pytest.mark.parametrize("seed", range(40))
def test_down_units_follow_the_failures_in_progress(seed):
    model, capacity, names = _case(seed)
    session = SimSession(model, seed=seed)
    res = session.ctx.resource_manager.resources["M"]
    t = STEP
    while t < RUN:
        session.advance(to=t)
        down = sum(1 for n in names if res.failure_clock.get(n, ("up",))[0] == "down")
        failing = res.arbiter.failing
        assert failing == down, (t, failing, down)
        assert res.down.level == (1.0 if failing else 0.0), t
        assert 0 <= res.down_units.level <= capacity, t
        if not failing:
            assert res.down_units.level == 0, t       # nothing still down after the last repair
            assert not any(b.triggered for b in res._down_blockers), t
        t += STEP
    session.finish()
