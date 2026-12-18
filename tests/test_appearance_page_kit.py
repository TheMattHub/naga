"""The Appearance page's placement rules are the kit's (plan I final review, I2).

The engine's Appearance page states in words where the reference drawing puts legs, drives,
rollers and guides; the kit (`nagasim/scene/conveyorkit.py`) is that drawing. These tests build the
placements from the page's sentences alone and compare them with `assemble_piece`, and they
check that every number the page types is the kit's constant, so the page and the kit cannot
drift apart. The page's first leg rule was wrong in some cases (1.5 m spacing on a 1.88 m piece
drew a third leg the kit does not draw); the probe below keeps that case.
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest

from nagasim.core import conveyor_look as cl
from nagasim.core.conveyor_path import Pose, parse_path
from nagasim.scene import conveyorkit as ck

_ROOT = Path(__file__).resolve().parents[1]
# The monorepo keeps the engine's site under packages/engine/public/docs; the engine export carries it as docs/ (#2366).
PAGE = next(p for p in (_ROOT / "packages" / "engine" / "public" / "docs" / "appearance.md",
                        _ROOT / "docs" / "appearance.md") if p.is_file())
ORIGIN = Pose(0.0, 0.0, 0.0)
TIE = 1e-6      # the kit compares the end-leg gap in floats (final review M13): skip exact ties


def _words() -> str:
    return " ".join(PAGE.read_text(encoding="utf-8").split())


def _piece(kind: str, length: float, look: dict | None = None) -> list:
    resolved = cl.look_of({"type": kind, "look": look or {}})
    return ck.assemble_piece(kind, ORIGIN, parse_path([{"straight": length}]), [], resolved)


def _xs(placements, part: str) -> list[float]:
    return sorted(round(p.x, 6) for p in placements if p.part == part)


def page_legs(length: float, spacing: float) -> list[float] | None:
    """The page: legs at 0.05 m from the start, then every spacing, none nearer than 0.05 m to
    the end; one more 0.05 m before the end when that is more than 0.3 m past the last leg.
    None for a tie the kit settles by float rounding."""
    legs, k = [], 0
    while ck.LEG_INSET_M + k * spacing <= length - ck.LEG_INSET_M + 1e-9:
        legs.append(ck.LEG_INSET_M + k * spacing)
        k += 1
    end = length - ck.LEG_INSET_M
    if legs and abs(end - legs[-1] - ck.LEG_MIN_GAP_M) < TIE:
        return None
    if legs and end - legs[-1] > ck.LEG_MIN_GAP_M:
        legs.append(end)
    return [round(s, 6) for s in legs]


def old_page_legs(length: float, spacing: float) -> list[float]:
    """The rule the page stated before the fix: an end leg when the gap to the END is over 0.3 m."""
    legs = [ck.LEG_INSET_M + k * spacing for k in range(int((length - 2 * ck.LEG_INSET_M) / spacing + 1e-9) + 1)]
    if length - legs[-1] > ck.LEG_MIN_GAP_M:
        legs.append(length - ck.LEG_INSET_M)
    return [round(s, 6) for s in legs]


def test_the_review_probe_case():
    """1.5 m spacing on a 1.88 m piece: legs at 0.05 and 1.55 m, no third leg at 1.83 m."""
    assert _xs(_piece("roller", 1.88), "roller/leg") == [0.05, 1.55] == page_legs(1.88, 1.5)
    assert old_page_legs(1.88, 1.5) == [0.05, 1.55, 1.83]


def test_the_page_leg_rule_is_the_kits_over_a_grid():
    lengths = [round(0.2 + i * 0.01, 2) for i in range(948)]        # 0.2 m to 9.67 m
    checked = differs = 0
    for spacing in (0.5, 1.0, 1.5, 2.3):
        for length in lengths:
            wanted = page_legs(length, spacing)
            if wanted is None:
                continue
            got = _xs(_piece("roller", length, {"leg_spacing": spacing}), "roller/leg")
            assert got == wanted, (spacing, length)
            checked += 1
            differs += old_page_legs(length, spacing) != wanted
    assert checked > 3700 and differs > 0     # the old sentence was wrong in some of them


def test_the_drive_is_where_the_page_says():
    for kind, at in (("belt", lambda n: n - 0.15), ("chain", lambda n: n - 0.15),
                     ("roller", lambda n: n / 2)):
        width, height = cl.default(kind, "width"), cl.default(kind, "height")
        drive = ck.PARTS[f"{kind}/drive"]
        for side, offset in (("under", 0.0), ("left", -1.0), ("right", 1.0)):
            got = [p for p in _piece(kind, 3.0, {"drive_side": side}) if p.part == f"{kind}/drive"]
            assert len(got) == 1, (kind, side)
            # its top 0.05 m under the conveying surface, at the same place and height for all sides
            assert got[0].x == pytest.approx(at(3.0)), (kind, side)
            assert got[0].up + drive.height == pytest.approx(height - 0.05), (kind, side)
            beside = width / 2 + ck.DRIVE_SIDE_GAP_M + drive.width / 2
            assert got[0].y == pytest.approx(offset * beside), (kind, side)
        assert not [p for p in _piece(kind, 3.0, {"drive_side": "none"}) if p.part.endswith("drive")]
    # never below the floor: a belt lower than its drive stands it on the floor
    low = [p for p in _piece("belt", 3.0, {"height": 0.25}) if p.part == "belt/drive"]
    assert low[0].up == 0.0
    # a pallet's drive is beside the frame at mid-length: on the floor when low, hung when raised
    for height, up in ((0.095, 0.0), (cl.RAISED_PALLET_M, 0.0),
                       (0.6, 0.6 - 0.05 - ck.PARTS["pallet/drive"].height)):
        got = [p for p in _piece("pallet", 3.0, {"height": height}) if p.part == "pallet/drive"]
        assert got[0].x == pytest.approx(1.5) and got[0].y > 0 and got[0].up == pytest.approx(up)


def test_rollers_and_guides_are_where_the_page_says():
    pitch = cl.default("roller", "roller_pitch")
    centres = _xs(_piece("roller", 2.0), "roller/roller")
    assert centres[0] == pytest.approx(pitch / 2)
    assert all(b - a == pytest.approx(pitch) for a, b in zip(centres, centres[1:]))
    assert 2.0 - centres[-1] >= pitch / 2 - 1e-9 and 2.0 - centres[-1] < 1.5 * pitch
    width, height = cl.default("roller", "width"), cl.default("roller", "height")
    placed = _piece("roller", 3.0, {"guide_left": 0.15,
                                    "openings": [{"side": "left", "start": 1.0, "end": 1.6}]})
    rails = [p for p in placed if p.part == "guide/round"]
    posts = [p for p in placed if p.part == "guide/post"]
    inboard = width / 2 - cl.RAIL_DEPTH_M / 2
    assert all(p.y == pytest.approx(-inboard) for p in rails + posts)        # left is -y here
    assert all(p.up + ck.PARTS["guide/round"].height == pytest.approx(height + 0.15) for p in rails)
    xs = sorted(p.x for p in posts)
    for a, b in cl.guide_runs(3.0, [{"side": "left", "start": 1.0, "end": 1.6}], "left"):
        run = [x for x in xs if a <= x <= b]
        assert run[0] == pytest.approx(a + ck.POST_INSET_M) and run[-1] == pytest.approx(b - ck.POST_INSET_M)
        assert all(y - x <= ck.POST_EVERY_M + 1e-9 for x, y in zip(run, run[1:]))
    assert ck.PARTS["roller/rail_1.0"].height == cl.FRAME_HEIGHT_M
    assert ck.PARTS["pallet/rail_1.0"].height == cl.default("pallet", "height")


def _m(value: float) -> str:
    return f"{value:g} m"


def test_every_number_the_page_states_is_the_kits():
    """Each phrase is built from the kit's constant, so changing one fails here until the page
    says the new value. The literals 0.15 (drive from the end) and 0.05 (drive top under the
    surface) are not named in the kit; the drive test above pins them through its output."""
    words = _words()
    phrases = [
        f"Legs stand at {_m(ck.LEG_INSET_M)} from the start",
        f"none nearer than {_m(ck.LEG_INSET_M)} to the end",
        f"one more stands {_m(ck.LEG_INSET_M)} before the end when that is more than "
        f"{_m(ck.LEG_MIN_GAP_M)} past the last leg",
        f"{_m(ck.DRIVE_SIDE_GAP_M)} outboard of the rail",
        f"`RAIL_DEPTH_M` ({_m(cl.RAIL_DEPTH_M)}) deep",
        f"`FRAME_HEIGHT_M` ({_m(cl.FRAME_HEIGHT_M)}) high",
        f"the pallet type's own {_m(ck.PARTS['pallet/rail_1.0'].height)}",
        f"half the rail's depth ({_m(ck.RAIL_D / 2)})",
        f"stand {_m(ck.POST_INSET_M)} in from each end of a run",
        f"at most {_m(ck.POST_EVERY_M)} apart",
        f"{_m(cl.RAISED_PALLET_M)} (`RAISED_PALLET_M`)",
        f"and {_m(cl.LEG_SPACING_M)} above it",
        "0.15 m from the end on a belt or chain piece",
        "Its top is 0.05 m under the conveying surface",
        "first roller centre is half a `roller_pitch` from the start",
    ]
    missing = [p for p in phrases if p not in words]
    assert not missing, missing
    assert math.isclose(ck._FLAT_H, 0.05)       # the drive's 0.05 m under the surface
