"""Cranes and stock piles in the 3D view and on the 3D page (`nagasim/scene/yard3d.py`, D2073-D2076):
the frame the page samples (`frames3d.ViewSampler`) draws the hook where the 2D rule puts it
(`cranes.hook_at`) and each pile's slabs by the 2D count (`stockpiles.stays`), and a model with
neither section gets no crane or pile geometry."""
from pathlib import Path

import pytest

import nagasim
from nagasim import api
from nagasim.core import cranes, schema, stockpiles
from nagasim.core.document import ModelDocument
from nagasim.core.trace import TraceRecorder
from nagasim.scene import frames3d
from nagasim.scene import yard3d

MODELS = Path(nagasim.__file__).parent / "models"


def _sampler(name: str, run_length: float | None = None):
    layout = schema.load_layout(MODELS / f"{name}.json")
    trace = TraceRecorder()
    api.run_model(layout, replications=1, seed=1, trace=trace, run_length=run_length)
    document = ModelDocument(layout)
    document.path = MODELS / f"{name}.json"
    return frames3d.ViewSampler(document, list(trace.events)), layout, trace.events


@pytest.fixture(scope="module")
def coil():
    return _sampler("coil_yard_cranes", 900.0)


def _yard_boxes(boxes):
    return [b for b in boxes if b.id <= yard3d.YARD_ID_BASE and b.id > yard3d.YARD_ID_BASE - (1 << 20)]


def test_the_3d_hook_is_where_the_2d_rule_puts_it(coil):
    sampler, layout, events = coil
    crane = layout["cranes"][0]
    lifts = cranes.lifts(events, layout["cranes"])[crane["name"]]
    section = layout["stockpiles"]
    areas = {a["block"]: a for a in section["areas"]}
    keys = {b: stockpiles.pile_keys(events, section, a) for b, a in areas.items()}

    def point(block, entity):        # the tape's points: a pile's centre, else the block's 3D place
        if block in areas:
            area = areas[block]
            x0, y0, x1, y1 = area["piles"][stockpiles.pile_of(area, keys[block].get(entity))]["rect"]
            return (x0 + x1) / 2, (y0 + y1) / 2
        return sampler.context.places[block]

    checked = carried = 0
    for lift in lifts[5:40:7]:
        for u in (0.1, 0.25, 0.5, 0.8, 0.97, 1.4):
            t = lift.s0 + u * (lift.s1 - lift.s0)
            x, y, _h, carrying, _lift, _phase = cranes.hook_at(
                lifts, t, cranes.home_of(crane),
                lambda lf: (point(lf.src, lf.entity_id), point(lf.dst, lf.entity_id)),
                park=cranes.park_options(crane))
            frame, boxes = sampler.frame(t)
            hook = [b for b in _yard_boxes(boxes) if b.color == yard3d.INK and b.form == yard3d.CUBE]
            assert len(hook) == 1
            assert (hook[0].x, hook[0].z) == pytest.approx((x, y), abs=1e-9), (t, u)
            checked += 1
            if carrying is not None:      # the load hangs under the hook, out of every row
                rows = [r for r in frame.tokens if r.id == carrying.entity_id]
                assert len(rows) == 1 and (rows[0].x, rows[0].z) == pytest.approx((x, y), abs=1e-9)
                assert rows[0].y < hook[0].y
                carried += 1
    assert checked == 30 and carried >= 5


def test_each_pile_draws_its_2d_count_as_slabs(coil):
    sampler, layout, events = coil
    section = layout["stockpiles"]
    lifts = cranes.lifts(events, layout["cranes"])
    most = section["max_layers"]
    seen = set()
    for t in (250.0, 400.0, 555.5, 700.0, 880.0):
        _frame, boxes = sampler.frame(t)
        slabs = [b for b in _yard_boxes(boxes) if b.h == yard3d.SLAB_M]
        for area in section["areas"]:
            keys = stockpiles.pile_keys(events, section, area)
            stays = stockpiles.stays(events, area, keys, lifts)
            for j, pile in enumerate(area["piles"]):
                # the HTML player's pileCounts: a stay holds from its landing until it leaves
                n = sum(1 for s in stays if s[1] == j and s[2] <= t and (s[3] is None or t < s[3]))
                x0, y0, x1, y1 = pile["rect"]
                mine = [b for b in slabs if (b.x, b.z) == ((x0 + x1) / 2, (y0 + y1) / 2)]
                assert len(mine) == min(n, most), (t, area["block"], j)
                seen.add(n > 0)
    assert True in seen          # some pile holds coils at a sampled time


def test_a_pile_block_draws_no_row_and_the_page_counts_its_piles(coil):
    sampler, layout, _events = coil
    piles = {a["block"] for a in layout["stockpiles"]["areas"]}
    frame, _boxes = sampler.frame(700.0)
    assert not [r for r in frame.tokens if r.block in piles]
    assert not [p for p in frame.pads if p.block in piles]
    # crane parts and footprints are fixtures, out of the page's item counts; slabs are not
    fixtures = [b for b in _yard_boxes(_boxes) if yard3d.is_fixture(b.id)]
    assert fixtures and all(b.h != yard3d.SLAB_M for b in fixtures)
    assert all(not yard3d.is_fixture(b.id) for b in _yard_boxes(_boxes) if b.h == yard3d.SLAB_M)


def test_a_model_without_the_sections_gets_no_crane_or_pile():
    sampler, _layout, _events = _sampler("single_server", 200.0)
    assert sampler.yard is None
    _frame, boxes = sampler.frame(30.0)
    assert not _yard_boxes(boxes)


# -- a small synthetic yard: wrong code that the coil model's x-axis, floor-only hook would pass ----

def _ev(t, kind, eid, block, target=None, duration=0.0):
    from nagasim.core.trace import TraceEvent
    return TraceEvent(t=t, kind=kind, entity_id=eid, e_type="P", block=block, target=target, duration=duration)


def _small_yard(crane: dict, events, section=None, places=None):
    from nagasim import build as nb

    m = nb.Model()
    m.create("A") >> m.dispose("D")
    layout = dict(m.to_dict(), cranes=[crane])
    if section is not None:
        layout["stockpiles"] = section
    return yard3d.Yard(ModelDocument(layout), events, places or {"src": (5.0, 10.0), "dst": (15.0, 50.0)})


def _at(lift, u):
    return lift.s0 + u * (lift.s1 - lift.s0)


def _parts(yard, crane, t):
    carried = yard.shown_state({}, t)[1]
    return yard.rows(t, carried)


def test_the_hook_height_follows_each_lifts_levels():
    crane = {"name": "C", "runway": [0.0, 0.0, 40.0, 60.0], "serves": ["src", "dst"], "axis": "x"}
    section = {"source": "src", "keys": ["k", "k"], "max_layers": 4,
               "areas": [{"block": "dst", "piles": [{"key": "k", "rect": [14.0, 48.0, 16.0, 52.0]}]}]}
    events = [_ev(0, "entity_created", 1, "src"), _ev(0, "entity_created", 2, "src"),
              _ev(5, "entity_moved", 1, "src", "dst", 10.0), _ev(30, "entity_moved", 2, "src", "dst", 10.0)]
    yard = _small_yard(crane, events, section)
    first, second = yard.lifts["C"]
    top = cranes.HOIST * yard3d.rail_height(crane)
    drop = yard.drop("P")
    heights = {}
    for name, lift, u in (("grab1", first, cranes.GRAB), ("land1", first, cranes.LAND),
                          ("grab2", second, cranes.GRAB), ("land2", second, cranes.LAND),
                          ("travel2", second, 0.5)):
        heights[name] = yard.hook(crane, _at(lift, u)).y
    # on the floor at the source; on the pile's top slab at the landing: none under the first
    # load, one under the second (the 2D `_pile_top`), and the hook block hangs `drop` above it
    assert heights["grab1"] == pytest.approx(drop, abs=1e-6)
    assert heights["land1"] == pytest.approx(drop, abs=1e-6)
    assert heights["grab2"] == pytest.approx(drop, abs=1e-6)
    assert heights["land2"] == pytest.approx(yard3d.SLAB_M + drop, abs=1e-6)
    assert heights["travel2"] == pytest.approx(top, abs=1e-6)
    assert top > heights["land2"] > heights["land1"]


def test_a_y_axis_crane_puts_its_bridge_along_y_and_its_trolley_across():
    crane = {"name": "C", "runway": [0.0, 0.0, 20.0, 60.0], "serves": ["src", "dst"], "axis": "y"}
    events = [_ev(0, "entity_created", 1, "src"), _ev(5, "entity_moved", 1, "src", "dst", 10.0)]
    yard = _small_yard(crane, events)
    lift = yard.lifts["C"][0]
    t = _at(lift, 0.6)                     # mid travel
    hook = yard.hook(crane, t)
    assert 5.0 < hook.x < 15.0
    assert 10.0 < hook.z < 50.0
    _tokens, boxes = _parts(yard, crane, t)
    by = {}
    for b in boxes:
        by.setdefault(b.color, []).append(b)
    trucks = [b for b in by[yard3d.CRANE_COLOUR] if b.h == yard3d.TRUCK_M[2]]
    assert sorted(b.x for b in trucks) == [0.0, 20.0]                  # a truck on each runway side
    assert all(b.z == pytest.approx(hook.z) and (b.w, b.d) == (yard3d.TRUCK_M[1], yard3d.TRUCK_M[0])
               for b in trucks)                                          # along y: 5.2 m deep
    girders = [b for b in by[yard3d.CRANE_COLOUR] if b.h == yard3d.GIRDER_H_M]
    assert sorted(b.z - hook.z for b in girders) == pytest.approx([-yard3d.GIRDER_GAP_M, yard3d.GIRDER_GAP_M])
    assert all(b.x == 10.0 and b.w == 20.4 for b in girders)            # span across x
    (trolley,) = by[yard3d.TROLLEY]
    assert (trolley.x, trolley.z) == pytest.approx((hook.x, hook.z))
    (block,) = [b for b in by[yard3d.INK] if b.form == yard3d.CUBE]
    assert (block.x, block.z) == pytest.approx((hook.x, hook.z))


def test_overlapping_lifts_show_one_hook_on_the_first_while_the_second_waits():
    crane = {"name": "C", "runway": [0.0, 0.0, 40.0, 60.0], "serves": ["src", "dst"]}
    events = [_ev(0, "entity_created", 1, "src"), _ev(0, "entity_created", 2, "src"),
              _ev(10, "entity_moved", 1, "src", "dst", 2.0), _ev(11, "entity_moved", 2, "src", "dst", 2.0)]
    yard = _small_yard(crane, events)
    one, two = yard.lifts["C"]
    assert (one.s0, one.s1, two.s0, two.s1) == pytest.approx((10.0, 11.5, 11.5, 13.0))   # shifted
    t = 11.2                               # the first lift is in "travel"; the second has not begun
    tokens, boxes = _parts(yard, crane, t)
    hook = yard.hook(crane, t)
    moving = {tok.id: tok for tok in tokens}
    assert moving[1].kind == "transit" and (moving[1].x, moving[1].z) == pytest.approx((hook.x, hook.z))
    assert moving[2].kind == "queue" and (moving[2].x, moving[2].z) == pytest.approx((5.0, 10.0))
    # each hands over on its own window: after the first lands, the hook works the second
    after = yard.hook(crane, _at(two, 0.5))
    assert after.y == pytest.approx(cranes.HOIST * yard3d.rail_height(crane))
    assert [tok.id for tok in _parts(yard, crane, _at(two, 0.5))[0]] == [2]


def test_a_cranes_only_model_draws_a_crane_and_no_pile():
    crane = {"name": "C", "runway": [0.0, 0.0, 40.0, 60.0], "serves": ["src", "dst"]}
    events = [_ev(0, "entity_created", 1, "src"), _ev(5, "entity_moved", 1, "src", "dst", 10.0)]
    yard = _small_yard(crane, events)
    assert yard.areas == [] and yard.counts(8.0) == {}
    lift = yard.lifts["C"][0]
    _tokens, boxes = _parts(yard, crane, _at(lift, 0.5))
    assert boxes and all(b.id <= yard3d.YARD_ID_BASE for b in boxes)
    assert not [b for b in boxes if b.h == yard3d.SLAB_M]                # no slab, no footprint
    assert yard.hook(crane, _at(lift, cranes.GRAB)).y == pytest.approx(yard.drop("P"), abs=1e-6)
    assert yard3d.Yard.of(ModelDocument({"cranes": [crane]}), events, {}) is not None
