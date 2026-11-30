"""A state carries parts on a typed CONVEYOR (D1576, lifting D1355's limit): a part's cells are
`cells_of` its type on that belt, so the state needs no new words, and the length the last part
took past each point and the end (`occ`) rides with the belt's history.

The exit check is `test_state.py`'s: a run started from a state taken at t is the uninterrupted
run with a warm-up of t, and the state taken again at the clock is the same document.
"""
import pytest
from test_conveyor_cells import HOLD, _mixed_doc, build, typed_belt
from test_conveyor_cells_rules import merge_doc
from test_conveyor_types import sized
from test_state import _carried

from nagasim import api, state


def _timed(doc, time_limit=60.0):
    doc["simulation"].update({"time_limit": time_limit, "warmup": 0, "replications": 1})
    return doc


@pytest.mark.parametrize("at", [1.0, 2.5, 7.6, 20.35, 21.0])
def test_mixed_items_on_a_held_typed_belt_are_carried_exactly(at):
    """SMALL (35 cells), LARGE (65), SMALL on a 3.0 m belt held until 20 (test_conveyor_cells
    case 2): riding, packed behind the held end, and leaving after the release."""
    _carried(_timed(_mixed_doc()), at)


def test_the_stages_of_a_typed_belt_are_met():
    met = set()
    for at in (1.0, 2.5, 7.6, 20.35, 21.0, 2.1):
        for entry in _carried(_timed(_mixed_doc()), at)["entities"]:
            met |= {entry["belt"]["stage"]} if "belt" in entry else set()
    assert met >= {"ride", "packed", "stop"}


@pytest.mark.parametrize("at", [3.0, 10.0, 20.5])
def test_an_item_waiting_for_its_cells_is_carried_exactly(at):
    """Eight 0.41 m CASEs on the 300-cell belt held until 20: seven fit, the eighth waits for
    cells until the head leaves (test_conveyor_cells case 1)."""
    doc = build(typed_belt(), [sized("CASE", 0.41)], [("CASE", 0, 8, 0.1)], hold=HOLD)
    taken = _carried(_timed(doc), at)
    if at == 10.0:
        assert any(e.get("belt", {}).get("stage") == "cell" for e in taken["entities"])


def test_a_typed_belt_with_a_merge_stays_refused_by_name():
    """Its sections count each part's cells (`_CellSection`), which no state carries yet."""
    with pytest.raises(state.StateError, match="a typed conveyor with stops, diverts or merges"):
        state.take(_timed(merge_doc("PALLET")), 9.0)


def test_a_typed_belt_is_no_refusal_for_a_plant_start():
    doc = build(typed_belt(), [sized("CASE", 0.41)], [("CASE", 0, 8, 0.1)])
    assert state.refused_kind(_timed(doc)) is None


def test_an_initial_state_puts_a_part_back_on_a_typed_belt():
    """A CASE that boarded at 1.0 rides 3.0 m at 0.5 to 7.0; started at 2.0 it leaves at 7.0."""
    doc = _timed(build(typed_belt(), [sized("CASE", 0.41)], [("CASE", 100, 1, 1.0)]))
    doc["initial_state"] = {"clock": 2.0, "entities": [
        {"block": "belt", "count": 1, "e_type": "CASE",
         "belt": {"stage": "ride", "until": 7.0, "entered": 1.0}}]}
    log = api.run_model(doc)["entity_log"]
    assert list(log["Exited At"]) == [7.0]


def test_a_twin_forecasts_a_typed_belt_from_the_oip_plant_log():
    """The OIP belt line of D682 with its belt typed (a roller bed laid as a 3.635 m path): the
    twin starts its forecasts from the plant as for the untyped belt (E_TWIN_STATE before)."""
    from test_oip_test_plant import play, read_fixture
    model, mapping, log = read_fixture()
    belt = next(b for b in model["blocks"] if b["name"] == "Belt")
    belt["params"] = {"type": "roller", "speed": 1.0, "spacing": 0.6,
                      "path": [{"straight": 3.635}]}
    first, compared = play(log, model, mapping, start=60.0, horizon=30.0)
    assert first["forecast"]["status"] == "ok", first["forecast"]
    assert compared


@pytest.mark.parametrize("which", ["mixed", "cells"])
def test_a_plant_shows_parts_on_a_typed_belt_where_the_run_has_them(which):
    """D460 on a typed belt: at every take-time the stages, `next_entry`, `left` and `occ` a
    plant's log gives are the run's, and the state starts. "cells": eight CASEs, the eighth
    waiting for its cells."""
    from test_plant_signals import _belts, _plant_at
    model = _timed(_mixed_doc()) if which == "mixed" else _timed(build(
        typed_belt(), [sized("CASE", 0.41)], [("CASE", 0, 8, 0.1)], hold=HOLD))
    stages = set()
    for i in range(48):
        at = 0.3 + i * 0.55
        try:
            taken = state.take(model, at)
        except state.StateError:
            continue                    # an event due at that instant
        doc, problems, _mapper, _events = _plant_at(model, at)
        assert [p.code for p in problems if p.severity == "error"] == [], at
        assert _belts(doc) == _belts(taken), at
        said, ran = (d["state"].get("blocks", {}).get("belt") or {} for d in (doc, taken))
        assert said.keys() == ran.keys(), at        # the log's stamps: equal to an ulp
        assert all(said[k] == pytest.approx(ran[k], abs=1e-9) for k in said), at
        assert state.start(model, doc)[1] == [], at
        stages |= {stage for _b, stage, *_rest in _belts(doc)}
    assert stages >= {"ride", "stop", "packed"}, stages


@pytest.mark.parametrize("at", [2.5, 7.6, 20.35])
def test_a_typed_belt_laid_by_a_path_is_carried_exactly(at):
    """The mixed line on a roller bed laid as a 3.0 m path (as the editor lays one)."""
    doc = _mixed_doc()
    conveyor = next(b for b in doc["blocks"] if b["name"] == "belt")
    conveyor["params"].pop("length", None)
    conveyor["params"].update({"type": "roller", "path": [{"straight": 3.0}]})
    _carried(_timed(doc), at)


def test_parts_a_state_puts_back_beyond_a_typed_belt_s_cells_are_refused():
    """Eight 0.41 m CASEs said to ride a 300-cell belt need 328 cells: refused at the start."""
    doc = _timed(build(typed_belt(), [sized("CASE", 0.41)], [("CASE", 100, 1, 1.0)]))
    doc["initial_state"] = {"clock": 2.0, "entities": [
        {"block": "belt", "count": 1, "e_type": "CASE",
         "belt": {"stage": "ride", "until": 7.0 + 0.1 * k, "entered": 1.0 + 0.1 * k}}
        for k in range(8)]}
    with pytest.raises(Exception, match="E_INITIAL_QUEUE_CAPACITY"):
        api.run_model(doc)
