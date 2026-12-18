"""Pose rules of jointed 3D meshes (D175-D177): numbers only, no Qt, no GPU."""
import math

import numpy as np
import pytest

from nagasim.scene import rigpose
from nagasim.scene.rigpose import part_matrices, part_matrices_many

RIG = {
    "joints": {
        "arm": {"parent": None, "pivot": [0, 0, 0], "axis": [0, 1, 0], "type": "turn"},
        "tool": {"parent": "arm", "pivot": [1, 0, 0], "axis": [0, 1, 0], "type": "slide"},
        "load": {"parent": "tool", "type": "fixed"},
    },
    "poses": {"home": {}, "at_pick": {"arm": 90}, "pick_down": {"arm": 90, "tool": -0.4},
              "at_place": {"arm": -90}, "loaded": {"tool": 1.5}},
    "phases": {"pick": "at_pick", "place": "at_place"},
    "dip": {"pick": "pick_down"},
    "carry": "load",
}
KINDS = ["move", "pick", "move", "move", "place", "process"]
HOME = {"arm": 0.0, "tool": 0.0, "load": 0.0}


def test_no_phase_and_a_phase_that_does_not_fit_the_block_are_home():
    assert rigpose.pose_values(RIG, KINDS, None) == HOME
    assert rigpose.pose_values(RIG, KINDS, ("pick", 9, 0.5)) == HOME        # edited model
    assert rigpose.pose_values(RIG, KINDS, ("place", 1, 0.5)) == HOME       # kind moved
    assert rigpose.pose_values(RIG, KINDS, ("process", 5, 0.5)) == HOME     # no pose named


def test_a_timed_segment_holds_its_pose_and_dips_at_its_middle():
    at = lambda p: rigpose.pose_values(RIG, KINDS, ("pick", 1, p))          # noqa: E731
    assert at(0.0) == at(1.0) == {"arm": 90.0, "tool": 0.0, "load": 0.0}
    assert at(0.5)["tool"] == pytest.approx(-0.4)
    assert rigpose.pose_values(RIG, KINDS, ("place", 4, 0.5))["arm"] == -90.0   # no dip named


def test_a_move_goes_from_the_pose_before_it_to_the_pose_after_it():
    arm = lambda i, p: rigpose.pose_values(RIG, KINDS, ("move", i, p))["arm"]   # noqa: E731
    assert (arm(0, 0.0), arm(0, 0.5), arm(0, 1.0)) == pytest.approx((0.0, 45.0, 90.0))
    # Two moves in a row share one sweep from pick (90) to place (-90).
    assert (arm(2, 0.0), arm(2, 1.0), arm(3, 0.0), arm(3, 1.0)) == pytest.approx(
        (90.0, 0.0, 0.0, -90.0))
    assert 45.0 < arm(0, 0.75) < 90.0 and arm(0, 0.25) < 22.5              # eased ends
    assert rigpose.pose_values(RIG, ["pick", "move"], ("move", 1, 1.0)) == HOME   # back home


def test_the_load_is_held_from_mid_pick_to_mid_place():
    held = [rigpose.carrying(KINDS, phase) for phase in (
        None, ("move", 0, 0.9), ("pick", 1, 0.4), ("pick", 1, 0.6), ("move", 2, 0.5),
        ("move", 3, 0.5), ("place", 4, 0.4), ("place", 4, 0.6), ("process", 5, 0.5),
        ("pick", 7, 0.9))]
    assert held == [False, False, False, True, True, True, True, False, False, False]


def test_a_child_part_turns_about_its_parents_pivot_then_moves_on_its_own_joint():
    matrices = part_matrices(RIG, {"arm": 90.0, "tool": 0.5})
    tip = np.array([1.0, 0.0, 0.0, 1.0])            # the tool's pivot in the rest pose
    # +90 degrees about +Y takes +X to -Z; the slide adds 0.5 up before the turn.
    assert matrices["arm"] @ tip == pytest.approx([0.0, 0.0, -1.0, 1.0])
    assert matrices["tool"] @ tip == pytest.approx([0.0, 0.5, -1.0, 1.0])
    assert matrices["load"] == pytest.approx(matrices["tool"])             # fixed to its parent
    assert part_matrices(RIG, {})["tool"] == pytest.approx(np.eye(4))


def test_many_poses_at_once_are_the_same_as_one_at_a_time():
    """Phase 15 FC: a floor's arms are posed in one pass per joint (`part_matrices_many`)."""
    poses = [{}, {"arm": 90.0, "tool": 0.5}, {"arm": -37.0, "tool": -0.2}]
    stacked = part_matrices_many(RIG, poses)
    for i, values in enumerate(poses):
        for part, matrix in part_matrices(RIG, values).items():
            assert stacked[part][i] == pytest.approx(matrix)


def test_a_turn_limit_keeps_a_table_on_the_floor():
    """A 0.8 x 1 m table 1 to 1.8 m out on a 4 x 2 m floor turns until a corner reaches z = 1."""
    rig = {"joints": {"table": {"parent": None, "type": "turn", "pivot": [0, 0, 0],
                                "axis": [0, 1, 0]}},
           "poses": {"home": {}}, "aim": {"place": {"joint": "table", "default": 0, "with": ["table"]}}}
    corners = np.array([[x, 0.0, z] for x in (1.0, 1.8) for z in (-0.5, 0.5)])
    limits = rigpose.turn_limits(rig, {"table": corners}, (4.0, 2.0))
    # The far corner (1.8, 0.5), 1.87 m out at 15.5 degrees, reaches z = 1 at 32.4: 16.9 degrees.
    assert limits["place"] == (16.0, 16.0)
    assert rigpose.aimed(rig, {"place": 90.0}, limits)["poses"]["home"]["table"] == limits["place"][1]


def test_a_vehicle_lifts_while_loaded_and_over_its_handling_time():
    lift = lambda *a, **k: rigpose.vehicle_pose(RIG, *a, **k)               # noqa: E731
    assert lift("empty") == (HOME, False)
    assert lift("loaded") == ({"arm": 0.0, "tool": 1.5, "load": 0.0}, True)
    values, carry = lift("handling", handling=(False, 0.5))                # loading
    assert values["tool"] == pytest.approx(0.75) and carry
    assert lift("handling", handling=(True, 1.0)) == (HOME, True)          # set down
    assert lift("idle") == (HOME, False)


def test_an_arm_on_board_follows_the_tend():
    values, carry = rigpose.vehicle_pose(RIG, "handling", handling=(False, 0.5),
                                         tend=("S", "pick", 0.5))
    assert values == {"arm": 90.0, "tool": pytest.approx(-0.4), "load": 0.0} and carry
    assert rigpose.vehicle_pose(RIG, "handling", tend=("S", "place", 0.75))[1] is False


FIGURE = {
    "joints": {
        "walk": {"parent": None, "pivot": [0, 0, 0], "axis": [1, 0, 0], "type": "slide"},
        "body": {"parent": "walk", "pivot": [0, 0, 0], "axis": [0, 1, 0], "type": "turn"},
        "leg": {"parent": "body", "pivot": [0, 0.8, 0], "axis": [0, 0, 1], "type": "turn"},
        "arm": {"parent": "body", "pivot": [0, 1.3, 0], "axis": [0, 0, 1], "type": "turn"},
    },
    "poses": {"home": {}, "at_pick": {"walk": 2.8, "body": 180}},
    "phases": {"pick": "at_pick", "place": "home"},
    "early": ["body"],
    "gait": {"by": "walk", "stride": 1.4, "joints": {"leg": 30}},
    "carry_pose": {"arm": -60},
}
WALK = ["move", "pick", "move", "place"]


def test_a_figure_turns_first_then_walks_swinging_its_legs_and_stands_still_at_both_ends():
    at = lambda p: rigpose.pose_values(FIGURE, WALK, ("move", 0, p))        # noqa: E731
    assert at(0.0) == {"walk": 0.0, "body": 0.0, "leg": 0.0, "arm": 0.0}
    assert at(1.0) == pytest.approx({"walk": 2.8, "body": 180.0, "leg": 0.0, "arm": 0.0})
    early = at(rigpose.EARLY)
    assert early["body"] == pytest.approx(180.0) and early["walk"] < 0.3   # turned, hardly moved
    swings = [at(p)["leg"] for p in (0.2, 0.35, 0.5, 0.65, 0.8)]
    assert max(swings) > 15 and min(swings) < -15                          # both ways
    # The swing follows the distance walked: a quarter stride out is the peak of a step.
    quarter = next(p / 1000 for p in range(1000) if at(p / 1000)["walk"] >= 0.35)
    assert at(quarter)["leg"] == pytest.approx(30 * math.sin(math.pi * quarter), rel=0.05)


def test_the_carry_pose_holds_while_a_part_is_carried():
    arm = lambda phase: rigpose.pose_values(FIGURE, WALK, phase)["arm"]     # noqa: E731
    assert [arm(("move", 0, 0.5)), arm(("pick", 1, 0.4)), arm(("pick", 1, 0.6)),
            arm(("move", 2, 0.5)), arm(("place", 3, 0.4)), arm(("place", 3, 0.6))] == [
        0.0, 0.0, -60.0, -60.0, -60.0, 0.0]


def test_an_aimed_rig_reaches_where_the_model_says_and_its_table_turns_with_it():
    rig = {**RIG, "joints": {**RIG["joints"], "infeed": {"parent": None, "pivot": [0, 0, 0],
                                                          "axis": [0, 1, 0], "type": "turn"}},
           "aim": {"pick": {"joint": "arm", "default": 90, "with": ["infeed"]},
                   "place": {"joint": "arm", "default": -90}}}
    turned = rigpose.aimed(rig, {"pick": 120.0})
    assert turned["poses"]["at_pick"]["arm"] == 120 and turned["poses"]["pick_down"]["arm"] == 120
    assert {pose["infeed"] for pose in turned["poses"].values()} == {30.0}  # the table, always
    assert turned["poses"]["at_place"] == {"arm": -90, "infeed": 30.0}      # place: its default
    assert rig["poses"]["at_pick"]["arm"] == 90                             # the rig is not edited
    # The short way round: 90 -> -180 is a quarter turn back, not three quarters forward.
    assert rigpose.aimed(rig, {"pick": -180.0})["poses"]["at_pick"]["arm"] == 180
    assert rigpose.aimed(RIG, {"pick": 10.0})["poses"] == RIG["poses"]      # no `aim`: as it was


def test_a_tray_arm_picks_into_its_nest_and_places_out_of_it():
    """D1959: a pick ends in the nest's pose holding the part (drawn in the nest next); a place
    starts from home empty-handed, reaches the nest, holds the part from a third on and, away
    from a tending station, until the unload ends."""
    rig = {"joints": {"j": {"parent": None, "type": "turn", "pivot": [0, 0, 0], "axis": [0, 1, 0]}},
           "poses": {"home": {"j": 0}, "at_pick": {"j": 90}, "at_place": {"j": -90},
                     "tray_1": {"j": 10}, "tray_2": {"j": 20}},
           "phases": {"pick": "at_pick", "place": "at_place"}, "tray": {"poses": ["tray_1", "tray_2"]}}
    assert rigpose.tray_pose(rig, "pick", 0.0, 1) == ({"j": 0.0}, False)
    assert rigpose.tray_pose(rig, "pick", 0.6, 1)[1] is True
    assert rigpose.tray_pose(rig, "pick", 1.0, 1) == ({"j": 20.0}, True)
    assert rigpose.tray_pose(rig, "place", 0.0, 0) == ({"j": 0.0}, False)
    assert rigpose.tray_pose(rig, "place", rigpose.TRAY_REACH, 0) == ({"j": 10.0}, True)
    assert rigpose.tray_pose(rig, "place", 0.99, 0)[1] is True
    assert rigpose.tray_pose(rig, "place", 0.99, 0, tended=True)[1] is False
