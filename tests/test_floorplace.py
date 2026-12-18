import itertools
import logging
import random
import time
from dataclasses import replace

from nagasim.scene import floorplace
from nagasim.scene.floorplace import Footprint


def overlap(a, b):
    """Real overlap of two oriented rectangles (no gap), from `floorplace.corners` and each
    edge's own normal; touching does not count."""
    pa, pb = floorplace.corners(a), floorplace.corners(b)
    for poly in (pa, pb):
        for i in range(4):
            (x1, z1), (x2, z2) = poly[i], poly[(i + 1) % 4]
            ax = (z1 - z2, x2 - x1)
            qa = [p[0] * ax[0] + p[1] * ax[1] for p in pa]
            qb = [p[0] * ax[0] + p[1] * ax[1] for p in pb]
            if max(qa) <= min(qb) + 1e-9 or max(qb) <= min(qa) + 1e-9:
                return False
    return True


def test_corners_turn_as_the_3d_view_turns_a_row():
    """One yaw convention (scene3d's `Ry(yaw)`): a footprint's corners are its local corners
    turned by `scene3d._rotate_y`, so what floorplace keeps apart is what the view draws."""
    from nagasim.scene.scene3d import _rotate_y
    rng = random.Random(3)
    for _ in range(50):
        f = Footprint("f", rng.uniform(-9, 9), rng.uniform(-9, 9), rng.uniform(0.5, 6),
                      rng.uniform(0.5, 3), rng.uniform(-180, 180))
        want = [(f.x + ox, f.z + oz) for ox, oz in
                (_rotate_y(u * f.w / 2, v * f.d / 2, f.yaw)
                 for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)))]
        got = floorplace.corners(f)
        assert all(abs(a - b) < 1e-9 for p, q in zip(got, want) for a, b in zip(p, q))
    # yaw +90 turns the own x axis to -z (north), as scene3d's Ry does
    end = max(floorplace.corners(Footprint("n", 0, 0, 4, 0.0, 90.0)), key=lambda p: -p[1])
    assert abs(end[0]) < 1e-9 and abs(end[1] + 2.0) < 1e-9


def test_overlaps_agrees_with_corners():
    rng = random.Random(5)
    for _ in range(300):
        a, b = (Footprint(n, rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(0.5, 4),
                          rng.uniform(0.3, 2), rng.uniform(-180, 180)) for n in "ab")
        assert floorplace.overlaps(a, b) == overlap(a, b)


def test_nothing_overlaps_after_placement():
    fixed = [Footprint("belt", 0, 0, 4, 1)]
    wanted = [Footprint(f"t{i}", 0, 0, 1.6, 0.8) for i in range(30)]
    got = floorplace.place(fixed, wanted)
    rects = [fixed[0]] + [replace(w, x=got[w.name][0], z=got[w.name][1]) for w in wanted]
    assert not any(overlap(a, b) for a, b in itertools.combinations(rects, 2))


def test_a_free_start_is_kept_and_the_result_is_deterministic():
    wanted = [Footprint("a", 10, 10, 1.6, 0.8), Footprint("b", 0, 0, 1.6, 0.8)]
    assert floorplace.place([], wanted) == floorplace.place([], wanted) == {"a": (10, 10), "b": (0, 0)}


def test_500_tiles_on_one_spot_place_fast():
    wanted = [Footprint(f"t{i}", 0, 0, 1.6, 0.8) for i in range(500)]
    started = time.perf_counter(); floorplace.place([], wanted)
    assert time.perf_counter() - started < 0.05 * 10      # budget 10x the local time (CI headroom)


def _gap_overlap(cand, other, gap):
    """True when cand, grown by gap on every side (the placement rule), overlaps other."""
    return overlap(replace(cand, w=cand.w + 2 * gap, d=cand.d + 2 * gap), other)


def test_gap_is_kept_and_rotated_fixed_is_respected():
    fixed = [Footprint("r", 0, 0, 4, 1, yaw=30)]
    wanted = [Footprint(f"t{i}", 0, 0, 1.0, 1.0, yaw=45) for i in range(10)]
    got = floorplace.place(fixed, wanted, gap_m=0.3)
    rects = fixed + [replace(w, x=got[w.name][0], z=got[w.name][1]) for w in wanted]
    # Placement order is wanted order, so each later footprint must clear every earlier one.
    assert not any(_gap_overlap(b, a, 0.3) for a, b in itertools.combinations(rects, 2))


def test_gap_is_seen_across_cells_for_rotated_pairs():
    # Reviewer's counterexample: centres 2.099 m apart, which a 3x3 query of too small cells missed.
    fixed = [Footprint("f", 0, 0, 1.6, 0.8, yaw=178)]
    cand = Footprint("c", 2.099, 0, 1.6, 0.8, yaw=150)
    got = floorplace.place(fixed, [cand], gap_m=0.3)
    placed = replace(cand, x=got["c"][0], z=got["c"][1])
    assert not _gap_overlap(placed, fixed[0], 0.3)
    rng = random.Random(1)
    for k in range(300):
        c = Footprint(f"c{k}", rng.uniform(1.5, 3.0), rng.uniform(-1, 1), 1.6, 0.8, yaw=rng.uniform(0, 180))
        g = floorplace.place(fixed, [c], gap_m=0.3)
        assert not _gap_overlap(replace(c, x=g[c.name][0], z=g[c.name][1]), fixed[0], 0.3)


def test_no_spot_keeps_start_and_logs_once(caplog):
    # A start in a hole too small for it, inside no fixed footprint, so nothing pushes it out.
    fixed = [Footprint("w", -49.5, 1, 100, 300), Footprint("e", 51.5, 1, 100, 300),
             Footprint("n", 1, -49.5, 300, 100), Footprint("s", 1, 51.5, 300, 100)]
    with caplog.at_level(logging.WARNING, logger="nagasim.scene.floorplace"):
        got = floorplace.place(fixed, [Footprint("t", 1, 1, 1, 1)], max_rings=3)
    assert got == {"t": (1, 1)}
    assert len([r for r in caplog.records if "no free spot" in r.getMessage()]) == 1


def test_500_clustered_distinct_starts_with_long_belt_place_fast():
    belts = [Footprint("b1", 0, 0, 6, 1), Footprint("b2", 3, 3, 4, 1, yaw=30),
             Footprint("b3", -2, 4, 5, 1, yaw=90), Footprint("long", 0, -10, 40, 1)]
    rng = random.Random(7)
    wanted = [Footprint(f"t{i}", rng.uniform(0, 5), rng.uniform(0, 5), 1.6, 0.8) for i in range(500)]
    started = time.perf_counter(); got = floorplace.place(belts, wanted)
    assert time.perf_counter() - started < 0.1 * 10      # 10x the local time
    rects = belts + [replace(w, x=got[w.name][0], z=got[w.name][1]) for w in wanted]
    assert not any(overlap(a, b) for a, b in itertools.combinations(rects, 2))


def test_tiles_starting_inside_a_huge_fixed_footprint_are_pushed_out_fast():
    """Final review I4: 30 tiles starting inside a 400 m item took 9.3 s of ring search (and a
    10 km one filled millions of grid cells); a start inside a fixed footprint is pushed past
    its nearer side first."""
    for size in (400.0, 10_000.0):
        fixed = [Footprint("yard", 0, 0, size, size, yaw=15.0)]
        wanted = [Footprint(f"t{i}", (i % 6) * 3.0 - 7, (i // 6) * 2.0 - 4, 1.6, 0.8,
                            yaw=float(i % 3) * 30) for i in range(30)]
        started = time.perf_counter()
        got = floorplace.place(fixed, wanted)
        assert time.perf_counter() - started < 0.2 * 10, size      # 10x the local time
        rects = fixed + [replace(w, x=got[w.name][0], z=got[w.name][1]) for w in wanted]
        assert not any(overlap(a, b) for a, b in itertools.combinations(rects, 2)), size


def test_a_free_start_or_one_outside_every_fixed_footprint_is_not_pushed():
    fixed = [Footprint("a", 0, 0, 4, 4)]
    # just outside the item, within the gap: the ring search, not a push, moves it
    got = floorplace.place(fixed, [Footprint("t", 2.6, 0, 1, 1)])
    assert got["t"] != (2.6, 0)
    assert floorplace.place(fixed, [Footprint("u", 9, 9, 1, 1)]) == {"u": (9, 9)}
