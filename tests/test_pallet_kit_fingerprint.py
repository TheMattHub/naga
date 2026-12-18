"""Plan I oracle: pallet kit placements and kit colours, taken on the unmoved code.

BASE = 6bd8a501bb6dfc0d1dc4ed12e07af0fb4efaf401 (worktree `appearance-i`, before plan I).
`tests/data/pallet_kit_fingerprint.json` holds, under `"placements"`, every placement of a pallet
piece for nine looks on three paths (all at most 0.2 m high, no colour choice, so byte-same through
plan I), and under `"colours"` the sorted colour sets of a 2 m piece of each type per non-default
colour choice. The 30 cases that set `frame_color` were re-baselined at plan I Task 3: a coloured
frame is paint (metallic 0.15, D1484 as amended), so they record its factors. A kit change that
moves a value is a decision: rewrite the file with
`python tests/test_pallet_kit_fingerprint.py` and say why in the commit.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ORACLE = Path(__file__).parent / "data" / "pallet_kit_fingerprint.json"

LOOKS = [None, {"drive_side": "left"}, {"drive_side": "none"}, {"leg_spacing": 1.0},
         {"height": 0.15}, {"height": 0.2}, {"height": 0.15, "leg_spacing": 1.0},
         {"width": 1.2}, {"guide_left": 0.1}]
PATHS = {"straight4": [{"straight": 4.0}],
         "straight_arc": [{"straight": 1.0},
                          {"arc": {"radius": 2.0, "angle": 90, "turn": "left"}}]}


def _row(p) -> list:
    return [p.part, round(p.x, 9), round(p.y, 9), round(p.up, 9), round(p.heading, 9),
            [round(s, 9) for s in p.scale],
            [[m, [round(c, 9) for c in rgb]] for m, rgb in p.colors]]


def _placements() -> dict:
    from nagasim.core.conveyor_path import Pose, parse_path
    from nagasim.scene.conveyorkit import assemble_piece

    out = {}
    for pname, raw in PATHS.items():
        segs = parse_path(raw)
        for diverts in ([], [{"at": 2.0}] if pname == "straight4" else None):
            if diverts is None:
                continue
            for i, look in enumerate(LOOKS):
                key = f"{pname}|{'div' if diverts else 'nodiv'}|{i}|{json.dumps(look, sort_keys=True)}"
                out[key] = [_row(p) for p in assemble_piece("pallet", Pose(0, 0, 0), segs,
                                                            diverts, look)]
    return out


def _colours() -> dict:
    from nagasim.core import conveyor_look as cl
    from nagasim.core.conveyor_path import Pose, parse_path
    from nagasim.scene.conveyorkit import KIT_TYPES, assemble_piece

    segs = parse_path([{"straight": 2.0}])
    out = {}
    for kind in KIT_TYPES:
        cases = [("frame_color", {"frame_color": v}) for v in cl.FRAME_COLORS[1:]]
        if kind == "belt":
            cases += [("belt_kind", {"belt_kind": v}) for v in cl.BELT_KINDS[1:]]
        if kind in cl.ROLLER_TYPES:
            cases += [("roller_finish", {"roller_finish": v}) for v in cl.ROLLER_FINISHES[1:]]
        for v in cl.GUIDE_STYLES[1:]:
            look = {"guide_style": v, "guide_left": 0.1}
            if v == "panel":
                look["frame_color"] = "blue"
            cases.append(("guide_style", look))
        for field, look in cases:
            pls = assemble_piece(kind, Pose(0, 0, 0), segs, [], look)
            names = sorted({json.dumps([m, [round(c, 9) for c in rgb],
                                        *dict((n, f) for n, *f in p.factors).get(m, ())])
                            for p in pls for m, rgb in p.colors})
            out[f"{kind}|{json.dumps(look, sort_keys=True)}"] = names
    return out


def fingerprint() -> dict:
    return {"placements": _placements(), "colours": _colours()}


def test_pallet_placements_are_the_fingerprint():
    want = json.loads(ORACLE.read_text(encoding="utf-8"))["placements"]
    assert _placements() == want


def _srgb(c: float) -> float:
    """The inverse of `conveyorkit.linear_rgb` for one channel."""
    return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def test_colours_are_the_fingerprint():
    # Plan I moved the colours into the engine as #RRGGBB (D1483): each channel may move by half
    # a step of 1/255 in sRGB; the materials named and the count of colours stay exact.
    want = json.loads(ORACLE.read_text(encoding="utf-8"))["colours"]
    got = _colours()
    assert got.keys() == want.keys()
    for key, names in want.items():
        new, old = [json.loads(s) for s in got[key]], [json.loads(s) for s in names]
        assert [e[0] for e in new] == [e[0] for e in old], key
        for (_m, a, *fa), (_m2, b, *fb) in zip(new, old):
            assert all(abs(_srgb(x) - _srgb(y)) <= 0.5 / 255 + 1e-9 for x, y in zip(a, b)), key
            assert fa == fb, key        # a painted slot's metallic and roughness, exactly


if __name__ == "__main__":       # rewrite the oracle on purpose (see the module docstring)
    ORACLE.write_text(json.dumps(fingerprint(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    sys.exit(0)
