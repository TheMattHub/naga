"""The storage map (roadmap item E, D2116): slot places, the storage rules, the edge cases, and the
exact single and dual command means against Bozer and White (1984)."""
import numpy as np
import pytest

from nagasim.core import storagemap as sm
from nagasim.scene.rackfill import rack_slots


def aisle(**kw):
    row = {"name": "A1", "bays": 4, "levels": 3, "slots_per_bay": 2, "slot_length_m": 1.5,
           "slot_height_m": 1.2, "rule": "random"}
    row.update(kw)
    return row


def cheb(vx=1.0, vy=1.0):
    return lambda p, q: max(abs(q[0] - p[0]) / vx, abs(q[1] - p[1]) / vy)


def state(rule="random", seed=1, **kw):
    a = aisle(rule=rule, **kw)
    return sm.StorageState(a, np.random.default_rng(seed), cheb())


def test_slot_order_and_places_equal_the_drawn_rack():
    a = aisle()
    length = 4 * 2 * 1.5
    rack = {"bays": 4, "slots_per_bay": 2, "levels_m": [(k + 0.5) * 1.2 for k in range(3)]}
    drawn = rack_slots(rack, (length, 1.0))
    ours = sm.slots(a)
    assert len(ours) == len(drawn) == sm.slot_count(a) == 24
    for (x, z, level), s in zip(ours, drawn):
        # The drawn rack is centred on its block; the map measures from the input/output end.
        assert x - length / 2 == pytest.approx(s.x, abs=1e-12)
        assert z == pytest.approx(s.y, abs=1e-12) and level == s.level


def test_points():
    a = aisle()
    assert sm.point(a, 0) == (0.75, 0.6)
    assert sm.point(a, 7) == (7 * 1.5 + 0.75, 0.6)
    assert sm.point(a, 8) == pytest.approx((0.75, 1.8))
    with pytest.raises(IndexError):
        sm.point(a, 24)


def test_travel_order_and_class_bands():
    a = aisle(bays=5, slots_per_bay=1, levels=2, slot_length_m=1.0, slot_height_m=1.0,
              classes="0.2,0.3,0.5")
    order = sm.travel_order(a, cheb())
    # times: level 0 slots 0.5,1.5,..; level 1 slots max(x, 1.5); ties by index
    assert order == [0, 1, 5, 6, 2, 7, 3, 8, 4, 9]
    assert sm.class_bands(a, order) == [[0, 1], [5, 6, 2], [7, 3, 8, 4, 9]]


def test_random_rule_uses_its_own_stream_only():
    one, two = state(seed=3), state(seed=3)
    picks = [one.reserve_store() for _ in range(10)]
    assert picks == [two.reserve_store() for _ in range(10)]
    assert len(set(picks)) == 10 and one.count("incoming") == 10


def test_deterministic_mode_picks_the_median_of_each_draw():
    """D2123 (option C): `MEDIAN` stands in for the stream, as a uniform of 0.5 would pick."""
    def tiny(rule, **kw):
        row = aisle(rule=rule, bays=5, slots_per_bay=1, levels=2, slot_length_m=1.0,
                    slot_height_m=1.0, classes="0.2,0.3,0.5", class_attr="cls", **kw)
        return sm.StorageState(row, sm.MEDIAN, cheb())
    st = tiny("random")
    assert st.reserve_store() == 5                  # free 0..9: the middle one, n // 2
    assert st.reserve_store() == 4                  # free 0..4, 6..9: index 4
    st.commit(5), st.commit(4)
    assert st.reserve_retrieve() == 5               # full [4, 5]: index 1
    assert tiny("class").reserve_store(1) == 6      # band 1 is [5, 6, 2]: its middle
    # opening stock: shares 0.2,0.3,0.5 -> cumulative 0.5 falls in class 2 (band [7, 3, 8, 4, 9])
    st = tiny("class")
    st.fill(1)
    assert st._of("full") == [8]
    assert sm.MEDIAN.choice(2, p=[0.5, 0.5]) == 1 == 2 // 2    # equal shares agree with n // 2
    # turnover rank 0.5: target 4.5 in travel order, the tie to the faster slot (rank 4 = slot 2)
    st = tiny("turnover")
    st.fill(1)
    assert st._of("full") == [2]
    # numpy's own pick for a uniform of 0.5, so the stand-in is the stream's median
    assert int(np.searchsorted(np.cumsum([0.2, 0.3, 0.5]), 0.5, side="right")) == 2


def test_class_rule_fills_its_band_then_slower_then_faster():
    st = state("class", bays=5, slots_per_bay=1, levels=2, slot_length_m=1.0, slot_height_m=1.0,
               classes="0.2,0.3,0.5", class_attr="cls")
    band1 = {5, 6, 2}
    got = {st.reserve_store(1) for _ in range(3)}
    assert got == band1
    # band 1 full: the nearest free slot slower than it (band 2's first in travel order)
    assert st.reserve_store(1) == 7
    for n in (3, 8, 4, 9):
        st.state[n] = "full"
    # band 1 and every slower slot taken: the nearest faster one
    assert st.reserve_store(1) == 1
    with pytest.raises(ValueError):
        st.reserve_store(3)
    with pytest.raises(ValueError):
        st.reserve_store(None)


def test_turnover_rule_takes_the_free_slot_nearest_the_quantile():
    st = state("turnover", bays=5, slots_per_bay=1, levels=2, slot_length_m=1.0,
               slot_height_m=1.0, class_attr="rank")
    assert st.reserve_store(0.0) == 0
    assert st.reserve_store(1.0) == 9
    assert st.reserve_store(0.5) == 2         # quantile 4.5 of 0..9: positions 4 and 5 tie, faster wins
    assert st.reserve_store(0.0) == 1         # slot 0 taken: the next nearest
    with pytest.raises(ValueError):
        st.reserve_store(1.5)


def test_retrieval_rules_and_reservations():
    st = state("turnover", class_attr="rank")
    a, b = st.reserve_store(0.9), st.reserve_store(0.1)
    # a slot reserved for a store is offered to no retrieval until it commits
    with pytest.raises(RuntimeError):
        st.reserve_retrieve()
    st.commit(a)
    st.commit(b)
    assert st.reserve_retrieve() == b         # nearest the input/output point
    assert st.count("outgoing") == 1 and st.count("full") == 1
    st.commit(b)
    assert st.state[b] == "free"
    with pytest.raises(RuntimeError):
        st.commit(b)
    rnd = state("random")
    for _ in range(5):
        rnd.commit(rnd.reserve_store())
    full = set(rnd._of("full"))
    assert rnd.reserve_retrieve() in full


def test_full_rack_and_opening_fill():
    st = state()
    with pytest.raises(ValueError, match="24 slots"):
        st.fill(30)                           # #2346: refused, never clamped
    st.fill(24)
    assert st.count("full") == 24
    with pytest.raises(RuntimeError):
        st.reserve_store()
    cls = state("class", classes="1,1", class_attr="c")
    cls.fill(5)
    assert cls.count("full") == 5
    with pytest.raises(ValueError):
        state(rule="abc")
    with pytest.raises(ValueError):
        state("class", classes="0.5,0").reserve_store(0)


def exact_means(cols, levels, vx, vy):
    a = aisle(bays=cols, slots_per_bay=1, levels=levels, slot_length_m=1.0, slot_height_m=1.0)
    t = cheb(vx, vy)
    pts = [sm.point(a, n) for n in range(sm.slot_count(a))]
    n = len(pts)
    single = 2.0 / n * sum(t((0.0, 0.0), p) for p in pts)
    between = sum(t(p, q) for i, p in enumerate(pts) for j, q in enumerate(pts) if i != j)
    return single, single + between / (n * (n - 1)), cols / vx, levels / vy


@pytest.mark.parametrize("cols, levels, vx, vy", [(10, 5, 1.0, 1.0), (10, 5, 2.0, 1.0),
                                                  (20, 8, 1.0, 0.5), (12, 6, 3.0, 2.0)])
def test_exact_means_against_bozer_white(cols, levels, vx, vy):
    single, dual, tx, ty = exact_means(cols, levels, vx, vy)
    T, b = max(tx, ty), min(tx, ty) / max(tx, ty)
    assert single == pytest.approx(T * (1 + b * b / 3), rel=0.01)
    assert dual == pytest.approx(T * (40 + 15 * b * b - b ** 3) / 30, rel=0.01)
