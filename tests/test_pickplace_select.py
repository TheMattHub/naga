"""Candidate filters, ranking policies and area urgency (`nagasim/core/pickplace.py`,
D1760-D1762). Every expected order below is worked out by hand from the fixture, not read back
from the code: the comments give the figures."""
import math

import pytest

from nagasim.core import handling
from nagasim.core.pickplace import (
    PICK_PRESETS, PLACE_PRESETS, REJECT, WILDCARD, Item, Pocket, carrier_pockets,
    compatible, exit_key, open_pockets, pickable, policy, rank, serve_order, urgency)

# Flow +x, the area's exit at x = 1000 mm, so to_exit = 1000 - x. The tool is at (600, 0).
# id: (x mm, y mm, type); 5 mm exit rows (to_exit / 5, rounded half up) in the comment.
PRODUCTS = {
    "p0": (900, 20, "A"),        # exit 100 -> row 20, tool distance 300.7
    "p1": (902, 250, "A"),       # exit  98 -> row 20 (19.6), tool distance 392.1
    "p2": (800, -150, "B"),      # exit 200 -> row 40
    "p3": (700, 180, WILDCARD),  # exit 300 -> row 60, tool distance 205.9
    "p4": (698, -220, "A"),      # exit 302 -> row 60 (60.4), tool distance 240.8
    "p5": (600, 120, "A"),       # exit 400
    "p6": (500, 0, REJECT),      # exit 500
    "p7": (450, 200, "B"),       # exit 550
    "p8": (400, -150, "A"),      # exit 600 (same y as p2)
    "p9": (300, 160, "A"),       # exit 700
    "p10": (200, -260, "B"),     # exit 800
    "p11": (100, 60, "A"),       # exit 900
}
TOOL = (0.6, 0.0)


def _items(ids=None):
    ids = list(PRODUCTS) if ids is None else ids
    # Reversed, so a tie the policy should break never passes by the stable sort alone.
    return [Item(i, PRODUCTS[i][0] / 1000, PRODUCTS[i][1] / 1000, (1000 - PRODUCTS[i][0]) / 1000,
                 type=PRODUCTS[i][2]) for i in reversed(ids)]


def _order(spec, side="pick", ids=None):
    return [c.id for c in rank(_items(ids), policy(spec, side), tool=TOOL)]


ALL = [f"p{k}" for k in range(12)]
BAND = {"band": [0.1, 0.25]}       # y strictly between 100 and 250 mm: p3, p5, p7, p9 (not p1)

PICK_CASES = [
    # exit rows, then nearest the tool: p0 before p1 (300.7 < 392.1) though p1 is 2 mm nearer
    # the exit; p3 before p4 the same way.
    ("exit", "exit", ALL),
    # y descending, exact; the p2/p8 tie at -150 goes to the nearer exit (p2).
    ("y_high_first", "y_high_first",
     ["p1", "p7", "p3", "p9", "p5", "p11", "p0", "p6", "p2", "p8", "p4", "p10"]),
    ("y_low_first", "y_low_first",
     ["p10", "p4", "p2", "p8", "p6", "p0", "p11", "p5", "p9", "p3", "p7", "p1"]),
    # x in 5 mm rows: 698 and 700 share row 140, 900 and 902 row 180; ties nearest the tool.
    ("x_low_first", "x_low_first",
     ["p11", "p10", "p9", "p8", "p7", "p6", "p5", "p3", "p4", "p2", "p0", "p1"]),
    ("x_high_first", "x_high_first", ALL),
    # band only, x descending then exit.
    ("band", {"preset": "band", "filter": BAND}, ["p3", "p5", "p7", "p9"]),
    ("band_else_exit", {"preset": "band_else_exit", "filter": BAND}, ["p3", "p5", "p7", "p9"]),
    # The user template (upstream first) is a plain policy, no code.
    ("upstream (template)",
     {"key": {"by": "exit", "ascending": False, "row": 0.005}, "then": "nearest_tool"},
     ["p11", "p10", "p9", "p8", "p7", "p6", "p5", "p3", "p4", "p2", "p0", "p1"]),
]

PLACE_CASES = [
    ("exit", "exit", ALL),
    ("y_high_first", "y_high_first",
     ["p1", "p7", "p3", "p9", "p5", "p11", "p0", "p6", "p2", "p8", "p4", "p10"]),
    ("y_low_first", "y_low_first",
     ["p10", "p4", "p2", "p8", "p6", "p0", "p11", "p5", "p9", "p3", "p7", "p1"]),
    # The place variants break x ties by the exit: p1 (98) before p0 (100), p3 (300) before p4.
    ("x_low_first", "x_low_first",
     ["p11", "p10", "p9", "p8", "p7", "p6", "p5", "p3", "p4", "p2", "p1", "p0"]),
    ("x_high_first", "x_high_first",
     ["p1", "p0", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11"]),
]


@pytest.mark.parametrize("name,spec,expected", PICK_CASES, ids=[c[0] for c in PICK_CASES])
def test_pick_presets_reproduce_their_order(name, spec, expected):
    assert _order(spec, "pick") == expected


@pytest.mark.parametrize("name,spec,expected", PLACE_CASES, ids=[c[0] for c in PLACE_CASES])
def test_place_presets_reproduce_their_order(name, spec, expected):
    assert _order(spec, "place") == expected


def test_band_falls_back_to_the_exit_order_only_when_empty():
    outside = ["p0", "p1", "p2", "p4", "p6", "p8", "p10", "p11"]     # p1 sits on the band's edge
    assert _order({"preset": "band", "filter": BAND}, ids=outside) == []
    assert _order({"preset": "band_else_exit", "filter": BAND}, ids=outside) == [
        "p0", "p1", "p2", "p4", "p6", "p8", "p10", "p11"]


# Free pockets of four carriers; to_exit = 1000 - x mm. Fill: a 0 of 4, b 2 of 4 (0.5),
# c 5 of 12 (0.417), d 6 of 8 (0.75).
CARRIERS = {"a": (0, 4, [(850, 50), (750, -50)]), "b": (2, 4, [(550, 50), (450, -50)]),
            "c": (5, 12, [(300, 50), (250, -50)]), "d": (6, 8, [(100, 50), (50, -50)])}


def _pockets():
    out = []
    for name, (fill, cap, spots) in CARRIERS.items():
        for k, (x, y) in enumerate(spots):
            out.append(Pocket(name, k, x / 1000, y / 1000, (1000 - x) / 1000, capacity=1,
                              carrier_fill=fill, carrier_capacity=cap))
    return list(reversed(out))


CARRIER_CASES = [
    # fill ratio ascending (a, c, b, d), then x ascending: a1 (750) before a0 (850).
    ("emptiest_carrier", "emptiest_carrier", ["a1", "a0", "c1", "c0", "b1", "b0", "d1", "d0"]),
    ("only_empty", "only_empty", ["a0", "a1"]),
    # count at most 5 (a, b, c), count ascending (b's 2 before c's 5, though c's ratio is lower),
    # then exit.
    ("fill_limit", {"preset": "fill_limit", "filter": {"max_fill": 5}},
     ["a0", "a1", "b0", "b1", "c0", "c1"]),
]


@pytest.mark.parametrize("name,spec,expected", CARRIER_CASES, ids=[c[0] for c in CARRIER_CASES])
def test_carrier_presets_reproduce_their_order(name, spec, expected):
    got = rank(_pockets(), policy(spec, "place"), tool=TOOL)
    assert [f"{p.carrier}{p.index}" for p in got] == expected


def test_presets_cover_the_source_policies():
    # 8 pick and 9 place policies: 7 + 8 presets, plus the user template as a plain policy.
    assert len(PICK_PRESETS) == 7 and len(PLACE_PRESETS) == 8


@pytest.mark.parametrize("spec,side,message", [
    ("nope", "pick", "unknown preset"),
    ("fill_limit", "pick", "unknown preset"),         # a place preset only
    ("band", "pick", "band"),
    ("fill_limit", "place", "max_fill"),
    ({"key": "sideways"}, "pick", "unknown key"),
    ({"key": "exit", "colour": 1}, "pick", "unknown"),
    ({"preset": "band", "filter": {"band": [0.3, 0.1]}}, "pick", "band"),
    ("exit", "carry", "side"),
])
def test_policy_rejects_what_it_cannot_read(spec, side, message):
    with pytest.raises(ValueError, match=message):
        policy(spec, side)


@pytest.mark.parametrize("item,pocket,ok", [
    ("A", "A", True), ("A", "B", False), ("A", WILDCARD, True), (WILDCARD, "B", True),
    ("A", None, True), (None, "A", True), (REJECT, "A", False), (REJECT, WILDCARD, False),
    (REJECT, None, False), ("A", REJECT, False),
])
def test_type_matching_with_wildcard_and_reject(item, pocket, ok):
    assert compatible(item, pocket) is ok


def test_pickable_drops_rejects_and_other_types():
    assert {i.id for i in pickable(_items())} == set(ALL) - {"p6"}
    assert {i.id for i in pickable(_items(), "B")} == {"p2", "p3", "p7", "p10"}


def _layered(counts):
    # Bottom layer (priority 0) of two, a sheet (1), a top layer (2) of two typed A and B.
    slots = handling.read_carrier({
        "slots": {"offsets": [[-0.05, 0], [0.05, 0], [0, 0], [-0.05, 0], [0.05, 0]]},
        "per_slot": [{"index": 2, "priority": 1}, {"index": 3, "priority": 2, "type": "A"},
                     {"index": 4, "priority": 2, "type": "B"}]}).slots
    return carrier_pockets("k", slots, 0.5, 0.0, 0.0, 0.5, counts=counts)


def test_only_the_lowest_free_priority_is_open_and_the_next_layer_opens():
    assert [p.index for p in open_pockets(_layered([1, 0, 0, 0, 0]))] == [1]
    assert [p.index for p in open_pockets(_layered([1, 1, 0, 0, 0]))] == [2]
    assert [p.index for p in open_pockets(_layered([1, 1, 1, 0, 0]))] == [3, 4]
    assert [p.index for p in open_pockets(_layered([1, 1, 1, 0, 0]), "B")] == [4]
    assert open_pockets(_layered([1, 1, 1, 1, 1])) == ()


def test_open_pockets_is_per_carrier_and_honours_capacity():
    stacked = carrier_pockets("s", handling.read_carrier({"slots": {"offsets": [[0, 0]]},
                                                          "capacity": 2}).slots,
                              0.2, 0.0, 0.0, 0.8, counts=[1])
    full = carrier_pockets("f", ((0.0, 0.0, 0.0),), 0.4, 0.0, 0.0, 0.6, counts=[1])
    other = _layered([1, 1, 0, 0, 0])
    assert [(p.carrier, p.index) for p in open_pockets(stacked + full + other)] == [
        ("s", 0), ("k", 2)]


def test_carrier_pockets_read_a_handling_carrier():
    look = handling.carrier_look({"carrier": {"shape": "tray", "slots": {
        "grid": {"rows": 2, "cols": 3, "pitch": [0.1, 0.08]}}}})
    pk = carrier_pockets("t", look["slots"], 0.5, 0.2, 90.0, 0.5, counts=[1, 0, 0, 0, 0, 0])
    # Turned 90 degrees: the grid's x (along) becomes world y; flow is +x, so the exit
    # distance moves with the pocket's world x only.
    first = pk[0]                     # local (-0.1, -0.04) -> world offset (0.04, -0.1)
    assert (first.x, first.y) == pytest.approx((0.54, 0.1))
    assert first.to_exit == pytest.approx(0.46)
    assert first.angle == pytest.approx(90.0)
    assert {p.carrier_fill for p in pk} == {1} and {p.carrier_capacity for p in pk} == {6}
    assert not pk[0].free and pk[1].free


def test_a_slot_angle_is_turned_once_and_types_compare_without_case():
    """D1776: a handling slot's angle is already its own (per_slot replaces the layout's), so
    the pocket's angle is that angle turned by the carrier's yaw, not the two added twice; the
    engine's upper-case types (REJECT, A) match the select names (reject, a)."""
    slots = handling.read_carrier({"slots": {"offsets": [[0, 0, 30]]},
                                   "per_slot": [{"index": 0, "angle": 10, "type": "a"}]}).slots
    (pocket,) = carrier_pockets("c", slots, 0.0, 0.0, 90.0, 1.0)
    assert pocket.angle == pytest.approx(100.0)
    assert compatible("A", pocket.type) and not compatible("B", pocket.type)
    assert not compatible("REJECT", "A") and not compatible("a", "Reject")
    assert compatible("ANY", "B") and compatible("b", "B")
    assert pickable([Item("r", 0, 0, 1, "REJECT"), Item("g", 0, 0, 1, "GOOD")]) == (
        Item("g", 0, 0, 1, "GOOD"),)


def test_urgency_and_serve_order():
    moving = [Item("a", 0.9, 0, 0.1)]               # 0.1 m at 0.5 m/s: 0.2 s
    stopped = [Item("b", 0.95, 0, 0.05)]            # stopped belt: the distance, 0.05
    assert exit_key(0.1, 0.5) == pytest.approx(0.2)
    assert exit_key(0.1, -0.5) == pytest.approx(0.2)
    assert exit_key(0.05, 0.0) == pytest.approx(0.05)
    u = [urgency(moving, 0.5), urgency(stopped, 0.0), urgency([], 0.5), urgency(moving, 0.5)]
    assert u[2] == math.inf
    assert serve_order(u) == [1, 0, 3, 2]           # ties keep list order, empty areas last
