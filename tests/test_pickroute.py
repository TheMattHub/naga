"""Pick routes and slotting (roadmap item G, D2125-D2127; design
docs/superpowers/specs/2026-12-17-pick-routes-design.md)."""
import itertools
import math

import numpy as np
import pytest

from nagasim.core import pickroute
from nagasim.core.pickroute import RULES, Block, place, position_shares, route_length

TOY = Block(3, 10, 10.0, 4.0)
ORDER_1 = [(0, 6), (1, 5), (1, 9), (2, 6)]        # (aisle, position): y = 6.5, 5.5, 9.5, 6.5
ORDER_2 = [(0, 2), (1, 8), (2, 1), (2, 6)]        # y = 2.5, 8.5, 1.5, 6.5


# -- the oracle: every visiting order over the ladder's shortest paths; shares no code with the module

def _walk(block, p, q):
    (x1, y1), (x2, y2) = p, q
    if x1 == x2:
        return abs(y1 - y2)
    return abs(x1 - x2) + min(y1 + y2, 2 * block.length - y1 - y2)


def _brute(block, picks):
    points = sorted({((a * block.pitch), (k + 0.5) * block.length / block.slots) for a, k in picks})
    best = 0.0 if not points else math.inf
    for visit in itertools.permutations(points):
        here, total = (0.0, 0.0), 0.0
        for p in visit:
            total, here = total + _walk(block, here, p), p
        best = min(best, total + _walk(block, here, (0.0, 0.0)))
    return best


# -- the toy case, worked by hand in the design ------------------------------------------------------

@pytest.mark.parametrize("order, expected", [
    (ORDER_1, {"return": 61.0, "traversal": 49.0, "largest_gap": 45.0, "optimal": 43.0}),
    (ORDER_2, {"return": 51.0, "traversal": 49.0, "largest_gap": 39.0, "optimal": 39.0}),
])
def test_the_toy_orders_walk_the_hand_worked_metres(order, expected):
    assert {rule: route_length(TOY, order, rule) for rule in RULES} == expected


def test_the_toy_slotting_line_is_18_m_random_and_8_75_m_by_class():
    def mean(shares):
        return sum(q * 2 * sum(place(TOY, *p)) for p, q in shares.items())

    assert mean(position_shares(TOY)) == 18.0
    assert mean(position_shares(TOY, 0.2, 0.8)) == pytest.approx(8.75, rel=1e-12, abs=0)
    fast = [p for p, q in position_shares(TOY, 0.2, 0.8).items() if q > 0.1]
    assert sorted(fast) == [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 0)]


# -- the exact route against brute force --------------------------------------------------------------

@pytest.mark.parametrize("picks", [
    [],                                            # empty order
    [(0, 0)],                                      # one pick by the depot
    [(2, 9)],                                      # one pick far away
    [(1, 0), (1, 4), (1, 9)],                      # all in one aisle
    [(0, 3), (3, 6)],                              # empty aisles between picks
    [(0, 9), (1, 0), (2, 9), (3, 0)],              # an even count of picked aisles
    [(1, 0), (1, 9), (3, 0), (3, 9), (4, 5)],      # picks at both ends of aisles, odd count
])
def test_the_named_cases_equal_brute_force(picks):
    block = Block(5, 10, 10.0, 3.0)
    assert route_length(block, picks, "optimal") == pytest.approx(_brute(block, picks), abs=1e-9)


def test_the_exact_route_equals_brute_force_on_seeded_orders():
    rng = np.random.default_rng(2125)
    for _ in range(300):
        block = Block(int(rng.integers(1, 6)), int(rng.integers(1, 8)),
                      float(rng.choice([6.0, 10.0, 25.0])), float(rng.choice([1.5, 4.0, 9.0])))
        picks = [(int(rng.integers(block.aisles)), int(rng.integers(block.slots)))
                 for _ in range(int(rng.integers(1, 7)))]
        exact = route_length(block, picks, "optimal")
        assert exact == pytest.approx(_brute(block, picks), abs=1e-9), (block.__dict__, picks)


def test_no_rule_beats_the_exact_route():
    rng = np.random.default_rng(2126)
    for _ in range(150):
        block = Block(int(rng.integers(1, 9)), 20, 15.0, 3.5)
        picks = pickroute.draw_picks(rng, block, int(rng.integers(1, 41)))
        exact = route_length(block, picks, "optimal")
        for rule in RULES:
            assert route_length(block, picks, rule) >= exact - 1e-9, (rule, picks)


@pytest.mark.parametrize("aisle, k", [(0, 0), (0, 9), (1, 4), (2, 7)])
def test_one_line_every_rule_walks_twice_the_depot_distance(aisle, k):
    x, y = place(TOY, aisle, k)
    assert {route_length(TOY, [(aisle, k)], rule) for rule in RULES} == {2 * (x + y)}


def test_two_lines_at_one_position_are_one_stop():
    assert route_length(TOY, [(1, 3), (1, 3)], "optimal") == route_length(TOY, [(1, 3)], "optimal")


def test_a_bad_rule_or_position_is_refused():
    with pytest.raises(ValueError, match="unknown rule"):
        route_length(TOY, [(0, 0)], "shortest")
    with pytest.raises(ValueError, match="no position"):
        route_length(TOY, [(3, 0)], "return")
    with pytest.raises(ValueError, match="aisles"):
        Block(0, 10, 10.0, 4.0)
    with pytest.raises(ValueError, match="length_m"):
        Block(3, 10, 0, 4.0)


# -- orders and the expression function (slice 2, D2127) -------------------------------------------

def test_draws_follow_the_class_shares():
    rng = np.random.default_rng(7)
    fast = {p for p, q in position_shares(TOY, 0.2, 0.8).items() if q > 0.1}
    picks = pickroute.draw_picks(rng, TOY, 20000, 0.2, 0.8)
    share = sum(p in fast for p in picks) / len(picks)
    assert abs(share - 0.8) < 4 * math.sqrt(0.8 * 0.2 / len(picks))


def test_equal_shares_are_random_storage_and_draws_do_not_depend_on_the_shares():
    assert position_shares(TOY, 0.3, 0.3) == position_shares(TOY)
    a, b = np.random.default_rng(3), np.random.default_rng(3)
    pickroute.draw_picks(a, TOY, 5)
    pickroute.draw_picks(b, TOY, 5, 0.2, 0.8)
    assert a.random() == b.random()                # two draws a line either way


def _evaluate(text, rng=None, deterministic=False):
    from types import SimpleNamespace

    from nagasim.core.expressions import ExpressionScope, compile_expression

    ctx = SimpleNamespace(deterministic=deterministic)
    return compile_expression(text).evaluate(ExpressionScope(rng=rng, ctx=ctx))


def test_every_rule_walks_the_same_orders_from_one_seed():
    picks = pickroute.draw_picks(np.random.default_rng(11), TOY, 6, 0.2, 0.8)
    for rule in RULES:
        value = _evaluate(f'PICKROUTE(6, "{rule}", 3, 10, 10, 4, 0.2, 0.8)', np.random.default_rng(11))
        assert value == route_length(TOY, picks, rule)


def test_pickroute_refuses_bad_arguments_and_walks_nothing_for_no_lines():
    from nagasim.core.expressions import ExpressionError

    rng = np.random.default_rng(0)
    assert _evaluate('PICKROUTE(0, "optimal", 3, 10, 10, 4)', rng) == 0.0
    for text, said in [('PICKROUTE(-1, "optimal", 3, 10, 10, 4)', "lines"),
                       ('PICKROUTE(2, "s_shape", 3, 10, 10, 4)', "unknown rule"),
                       ('PICKROUTE(2, "return", 0, 10, 10, 4)', "aisles"),
                       ('PICKROUTE(2, "return", 3, 10, 10, 4, 1.5, 0.8)', "fast_slots"),
                       ('PICKROUTE(2, "return", 3, 10, 10, 4, 0.2, 0)', "fast_lines")]:
        with pytest.raises(ExpressionError, match=said):
            _evaluate(text, rng)


def test_deterministic_mode_returns_the_cached_seeded_mean():
    text = 'PICKROUTE(4, "largest_gap", 3, 10, 10, 4, 0.2, 0.8)'
    pickroute._cached_mean.cache_clear()
    first = _evaluate(text, deterministic=True)
    assert _evaluate(text, deterministic=True) == first
    assert pickroute._cached_mean.cache_info().hits >= 1
    assert first == pickroute._mean_distance(4, "largest_gap", 3, 10, 10, 4, 0.2, 0.8)
    one_line = _evaluate('PICKROUTE(1, "optimal", 3, 10, 10, 4)', deterministic=True)
    assert abs(one_line - 18.0) < 1.0              # the exact mean of a one-line order


def test_pickroute_caps_its_inputs_and_names_the_limit():
    from nagasim.core.expressions import (MAX_PICK_AISLES, MAX_PICK_LINES, MAX_PICK_POSITIONS,
                                          ExpressionError)

    rng = np.random.default_rng(0)
    for text, limit in [(f'PICKROUTE({MAX_PICK_LINES + 1}, "return", 3, 10, 10, 4)', MAX_PICK_LINES),
                        (f'PICKROUTE(2, "return", {MAX_PICK_AISLES + 1}, 1, 10, 4)', MAX_PICK_AISLES),
                        (f'PICKROUTE(2, "return", 1000, {MAX_PICK_POSITIONS // 1000 + 1}, 10, 4)',
                         MAX_PICK_POSITIONS)]:
        for deterministic in (False, True):
            with pytest.raises(ExpressionError, match=f"limit of {limit}"):
                _evaluate(text, rng, deterministic)
    assert _evaluate(f'PICKROUTE(2, "optimal", {MAX_PICK_AISLES}, 1, 10, 4)', rng) > 0
