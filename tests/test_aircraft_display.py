"""D1715: how an aircraft is drawn - its height along a path, its park slot on a stand, its
push back tail first, and its waiting lane."""
import dataclasses

import pytest

from nagasim.core.network import build_network, height_on_path
from nagasim.scene import scene3d

NET = {"nodes": [{"name": "faf", "x": 0, "y": 0, "height": 300},
                 {"name": "thr", "x": 300, "y": 0, "height": 15},
                 {"name": "td", "x": 400, "y": 0}],
       "segments": [{"a": "faf", "b": "thr"}, {"a": "thr", "b": "td"}]}


def test_height_runs_straight_between_nodes_by_length():
    net = build_network(NET)
    assert net.heights == {"faf": 300.0, "thr": 15.0}
    assert height_on_path(net, ["faf", "thr", "td"], 0.0) == pytest.approx(300.0)
    assert height_on_path(net, ["faf", "thr", "td"], 0.375) == pytest.approx(157.5)
    assert height_on_path(net, ["faf", "thr", "td"], 0.75) == pytest.approx(15.0)
    assert height_on_path(net, ["faf", "thr", "td"], 1.0) == pytest.approx(0.0)


def test_a_network_without_heights_keeps_the_floor():
    net = build_network({"nodes": [{"name": "a", "x": 0, "y": 0}, {"name": "b", "x": 9, "y": 0}],
                         "segments": [{"a": "a", "b": "b"}]})
    assert net.heights == {} and height_on_path(net, ["a", "b"], 0.5) == 0.0


def test_a_long_prop_waits_in_a_lane_a_short_one_stacks():
    assert scene3d._pad_form("prop", (38.0, 36.0, 12.0)) == "vehicle"
    assert scene3d._pad_form("prop", (1.2, 0.8, 1.0)) != "vehicle"
    assert scene3d._pad_form("box", (38.0, 1.0, 1.0)) != "vehicle"


def _stand_frame(state, **kw):
    scene = scene3d.Scene3D()
    scene.footprints["stand"] = None
    return scene3d.build_frame(state, scene=scene, places={"stand": (0.0, 0.0), "out": (0.0, 40.0)},
                               item_sizes={"NARROWBODY": (38.0, 36.0, 12.0)}, item_forms={"NARROWBODY": "prop"},
                               queue_layout={"stand": (0.0, 0.0, 1.0, 0.0)},
                               parks={"stand": (5.0, -9.0, 90.0)}, **kw).tokens


def test_the_first_aircraft_at_a_stand_is_drawn_on_its_park_slot():
    rows = _stand_frame({"entities": {1: ("stand", "NARROWBODY"), 2: ("stand", "NARROWBODY")},
                         "queues": {"stand": [1, 2]}})
    parked = [r for r in rows if r.id == 1]
    assert len(parked) == 1 and (parked[0].kind, parked[0].x, parked[0].z, parked[0].yaw) \
        == ("service", 5.0, -9.0, 90.0)
    assert all((r.x, r.z) != (5.0, -9.0) for r in rows if r.id == 2)


def test_a_hop_leaving_the_park_slot_backwards_keeps_the_parked_heading():
    """Nose at yaw 90 means a push toward the tail heads the other way: the row keeps 90."""
    net = build_network({"nodes": [{"name": "p", "x": 5, "y": -9}, {"name": "q", "x": 5, "y": 30}],
                         "segments": [{"a": "p", "b": "q"}]})
    away = scene3d._heading_yaw(5.0, -9.0, 5.0, 30.0)
    parks = {"stand": (5.0, -9.0, (away + 180.0) % 360.0)}
    scene = scene3d.Scene3D()
    state = {"entities": {1: ("stand", "NARROWBODY")},
             "in_transit": {1: ("stand", "out", 0.5, "NARROWBODY", ("p", "q"), 0)}}
    kw = dict(scene=scene, network=net, places={"stand": (5.0, -9.0), "out": (5.0, 30.0)},
              item_sizes={"NARROWBODY": (38.0, 36.0, 12.0)}, item_forms={"NARROWBODY": "prop"})
    (pushed,) = scene3d.build_frame(state, parks=parks, **kw).tokens
    assert pushed.yaw == pytest.approx(parks["stand"][2])
    (taxied,) = scene3d.build_frame(state, **kw).tokens
    assert taxied.yaw == pytest.approx(away)


# D1721: the tug an aircraft holds is drawn at its nose gear through the push back.
def _tug_scene():
    stand = scene3d.AssetRow(name="Stand 1", definition="Contact stand", x=0.0, z=0.0, yaw=90.0,
                             w=70.0, h=12.0, d=50.0, color="#888888")
    spots = {"pushback": [{"name": "nose gear", "x": -3.9, "z": 0.0, "yaw": 180.0}]}
    ox, oz = scene3d._rotate_y(-9.0, 0.0, 90.0)
    return [(stand, spots)], {"Stand 1": (ox, oz, 90.0)}


def _tug(x=0.0, z=0.0, state="busy"):
    return scene3d.MoverRow(fleet="Tugs/AP GSE fleet", unit=0, x=x, z=z, yaw=0.0, state=state, length_m=5.0)


def _plane(x, z, kind="transit"):
    return scene3d.TokenRow(id=1, e_type="NARROWBODY", x=x, z=z, kind=kind, yaw=90.0,
                            size=(38.0, 36.0, 12.0), block="Stand 1")


def test_a_held_tug_rides_at_the_nose_of_its_aircraft_pushed_back():
    stands, parks = _tug_scene()
    kinds = {"Tugs/AP GSE fleet": "pushback"}
    px, pz, _ = parks["Stand 1"]
    sx, sz = scene3d._rotate_y(-3.9, 0.0, 90.0)
    plane = _plane(px + 10.0, pz)            # ten metres into the push
    (tug,) = scene3d.hitch_tugs([_tug()], kinds, stands, [plane], parks, HELD)
    assert (tug.x, tug.z) == pytest.approx((plane.x + sx - px, plane.z + sz - pz))
    assert tug.yaw == pytest.approx(270.0)


HELD = {("Tugs/AP GSE fleet", 0): 1}        # the timeline's carriers: aircraft 1 holds tug 0


@pytest.mark.parametrize("why", ["idle", "parked", "far", "other kind", "out of the stand", "not held",
                                 "nose first"])
def test_a_tug_stays_put_unless_it_tows(why):
    stands, parks = _tug_scene()
    kinds = {"Tugs/AP GSE fleet": "pushback" if why != "other kind" else "gpu"}
    tug = _tug(x=60.0) if why == "far" else _tug(state="idle" if why == "idle" else "busy")
    px, pz, _ = parks["Stand 1"]
    plane = _plane(px, pz - 120.0) if why == "out of the stand" else _plane(px + 10.0, pz, "service"
                                                                            if why == "parked" else "transit")
    if why == "nose first":
        plane = dataclasses.replace(plane, yaw=270.0)
    held = {} if why == "not held" else HELD
    assert scene3d.hitch_tugs([tug], kinds, stands, [plane], parks, held) == [tug]


# D1723: a node in the air is no part of the site's extent.
def test_airborne_nodes_leave_the_site_extent_alone():
    def bounds(net):
        scene = scene3d.Scene3D.build(blocks={}, places={}, graphics={}, links=[], network=net)
        return scene.content_bounds
    ground = {"nodes": [{"name": "a", "x": 0, "y": 0}, {"name": "b", "x": 100, "y": 0}],
              "segments": [{"from": "a", "to": "b"}]}
    air = {"nodes": ground["nodes"] + [{"name": "faf", "x": -4000, "y": 0, "height": 250}],
           "segments": ground["segments"] + [{"from": "faf", "to": "a"}]}
    assert bounds(air) == bounds(ground)
