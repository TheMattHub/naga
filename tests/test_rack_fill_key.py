"""Rack-fill Task 1 (spec tests, written from the brief before the code, D1652): the `fill`
block key. Engine only (no product import).

Assumptions where the brief leaves a detail open:
- Bundled `warehouse_library.json`: `zone_a` is a SUBMODEL instance of "Storage zone" whose
  graphics declare `fill_source: "Log Zone stock"`; `rack_A` is an instance of a pass-through
  "Pallet rack" definition with no fill level; `left_site` is a DISPOSE with none.
- `shape.fill_problems(layout)` reads the plain layout dict (the model JSON) and returns Problems whose
  `code == "E_FILL"`, `severity == "error"` and `fields["case"]` is the case name; one problem
  per bad block, so a test that breaks one block expects exactly that case.
- An entity type that exists in the model is "Fast mover" (an Entities row); `item` matches by name.
- `fill` may be any of "stock", "empty", a number in [0, 1], or an object (see D1652); a bool
  is not a number. A list is `bad_shape`; a number out of range or text that is neither
  "stock" nor "empty" is `bad_amount`.
- `set_fill(name, None)` removes the key; `BlockData.fill` reads None when absent.
- `update_block(fill=None)` keeps the fill and `fill=""` removes it, like `layer` (coordinator's
  checkpoint ruling, reversing the brief's "`fill=None` removes it"); `fill` takes a scalar or an
  object like the key, and a fill E_FILL refuses is not stored.
- "Saving unchanged keeps its bytes": a load-and-save writes no "fill" anywhere, and a
  set_fill then set_fill(None) then save gives the same bytes as the plain save.
"""
import copy
import json
from pathlib import Path

import pytest

from nagasim.core.document import ModelDocument
from nagasim.core.schema import shape

MODELS = Path(__file__).resolve().parents[1] / "nagasim" / "models"
BUNDLED = MODELS / "warehouse_library.json"
LIBRARY = BUNDLED       # the copy below, once the module's fixture has run


@pytest.fixture(autouse=True, scope="module")
def _plain_library(tmp_path_factory):
    """warehouse_library as it was before its racks followed their zones (D1655): these tests
    start from a model with no `fill` anywhere."""
    global LIBRARY
    data = json.loads(BUNDLED.read_text(encoding="utf-8"))
    for block in data["blocks"]:
        block.pop("fill", None)
    LIBRARY = tmp_path_factory.mktemp("plain") / "warehouse_library.json"
    LIBRARY.write_text(json.dumps(data, indent=2), encoding="utf-8")
    yield
    LIBRARY = BUNDLED


def _layout():
    return json.loads(LIBRARY.read_text(encoding="utf-8"))


def _block(layout, name):
    return next(b for b in layout["blocks"] if b["name"] == name)


def _filled(layout):
    # A block is named "fill" in this model, so look at the key, not the text.
    return [b["name"] for b in layout["blocks"] if "fill" in b]


def _with(name, fill):
    layout = _layout()
    _block(layout, name)["fill"] = fill
    return layout


def _cases(layout):
    problems = shape.fill_problems(layout)
    assert all(p.code == "E_FILL" and p.severity == "error" for p in problems)
    return [p.fields["case"] for p in problems]


def test_the_bundled_model_has_no_fill_problem():
    assert shape.fill_problems(_layout()) == []


@pytest.mark.parametrize("fill", [0.7, 0, 1, "empty", "stock", {"amount": 0.3}])
def test_good_fills_are_accepted(fill):
    # "stock" on rack_A needs a from; a bare "stock" there is no_stock (below), so use zone_a.
    block = "zone_a" if fill == "stock" else "rack_A"
    assert _cases(_with(block, fill)) == []


@pytest.mark.parametrize("fill", [1.2, -0.1, "half"])
def test_a_bad_amount_is_refused(fill):
    assert _cases(_with("rack_A", fill)) == ["bad_amount"]


def test_a_bad_amount_inside_an_object_is_refused():
    assert _cases(_with("rack_A", {"amount": 1.5})) == ["bad_amount"]


def test_a_list_is_a_bad_shape():
    assert _cases(_with("rack_A", [0.5])) == ["bad_shape"]


def test_stock_following_a_block_with_a_fill_level_is_ok():
    assert _cases(_with("rack_A", {"amount": "stock", "from": "zone_a"})) == []


def test_from_its_own_name_is_from_self():
    assert _cases(_with("rack_A", {"amount": "stock", "from": "rack_A"})) == ["from_self"]


def test_from_a_missing_block_is_unknown_from():
    assert _cases(_with("rack_A", {"from": "nope"})) == ["unknown_from"]


def test_stock_on_a_block_without_a_fill_level_is_no_stock():
    assert _cases(_with("left_site", "stock")) == ["no_stock"]


def test_from_a_block_without_a_fill_level_is_no_stock():
    assert _cases(_with("rack_A", {"amount": "stock", "from": "rack_B"})) == ["no_stock"]


def test_an_unknown_item_is_refused_and_a_known_one_is_not():
    assert _cases(_with("rack_A", {"amount": 0.5, "item": "NOPE"})) == ["unknown_item"]
    assert _cases(_with("rack_A", {"amount": 0.5, "item": "Fast mover"})) == []


def test_a_problem_names_its_block_and_has_a_hint():
    (problem,) = shape.fill_problems(_with("rack_A", 1.2))
    assert problem.block == "rack_A" and problem.hint


def test_the_document_holds_the_key_and_set_fill_none_removes_it():
    doc = ModelDocument.load(str(LIBRARY))
    assert doc.blocks["rack_A"].fill is None
    doc.set_fill("rack_A", {"amount": 0.5, "from": "zone_a"})
    assert doc.blocks["rack_A"].fill == {"amount": 0.5, "from": "zone_a"}
    doc.set_fill("rack_A", None)
    assert doc.blocks["rack_A"].fill is None


def test_load_and_save_unchanged_writes_no_fill_and_keeps_the_bytes(tmp_path):
    doc = ModelDocument.load(str(LIBRARY))
    plain = tmp_path / "plain.json"
    doc.save(str(plain), written_by=False)
    assert not _filled(json.loads(plain.read_text(encoding="utf-8")))
    doc.set_fill("rack_A", 0.5)
    doc.set_fill("rack_A", None)
    again = tmp_path / "again.json"
    doc.save(str(again), written_by=False)
    assert again.read_bytes() == plain.read_bytes()
    assert not _filled(_layout())


def test_set_fill_then_save_writes_the_key_on_that_block_only(tmp_path):
    doc = ModelDocument.load(str(LIBRARY))
    doc.set_fill("rack_A", 0.5)
    out = tmp_path / "saved.json"
    doc.save(str(out), written_by=False)
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert _block(saved, "rack_A")["fill"] == 0.5
    assert _filled(saved) == ["rack_A"]
    assert ModelDocument.load(str(out)).blocks["rack_A"].fill == 0.5


def test_set_fill_is_one_undo_step():
    doc = ModelDocument.load(str(LIBRARY))
    doc.set_fill("rack_A", 0.5)
    doc.undo()
    assert doc.blocks["rack_A"].fill is None


def test_update_block_sets_and_removes_fill(tmp_path):
    from nagasim import agent_tools as T

    layout = _layout()
    path = tmp_path / "lib.json"
    path.write_text(json.dumps(copy.deepcopy(layout)), encoding="utf-8")
    T.use_workspace(T.Workspace(str(tmp_path)))
    assert T.call("open_model", path=str(path), name="m")["ok"]

    def stored():
        blocks = T.call("get_model_json", model="m")["layout"]["blocks"]
        return next(b for b in blocks if b["name"] == "rack_A")

    assert "fill" not in stored()
    assert T.call("update_block", model="m", name="rack_A", fill=0.5)["ok"]
    assert stored()["fill"] == 0.5
    # Coordinator's checkpoint ruling (I2): None keeps, as for every sibling argument; "" clears.
    assert T.call("update_block", model="m", name="rack_A", fill=None)["ok"]
    assert stored()["fill"] == 0.5
    assert T.call("update_block", model="m", name="rack_A", fill="")["ok"]
    assert "fill" not in stored()


@pytest.mark.parametrize("bad", ["full", 1.5, [0.5], {"amount": "half"}, {"from": "rack_A"}])
def test_update_block_refuses_a_fill_e_fill_rejects_and_stores_nothing(tmp_path, bad):
    """Checkpoint C1: the tool refuses what E_FILL would report; the block keeps its fill."""
    from nagasim import agent_tools as T

    path = tmp_path / "lib.json"
    path.write_text(json.dumps(_layout()), encoding="utf-8")
    T.use_workspace(T.Workspace(str(tmp_path)))
    assert T.call("open_model", path=str(path), name="m")["ok"]
    assert T.call("update_block", model="m", name="rack_A", fill=0.5)["ok"]
    out = T.call("update_block", model="m", name="rack_A", fill=bad)
    assert out["error"]["code"] == "E_FILL", out
    blocks = T.call("get_model_json", model="m")["layout"]["blocks"]
    assert next(b for b in blocks if b["name"] == "rack_A")["fill"] == 0.5


# Review fixes (D1652, fix round 1): added by the implementer, beyond the spec tests above.
@pytest.mark.parametrize("entities", [5, "x", {"a": 1}, [5, {"name": ["x"]}]])
def test_a_malformed_entities_section_never_crashes_fill_problems(entities):
    layout = _layout()
    layout["entities"] = entities
    assert shape.fill_problems(layout) == []
    _block(layout, "rack_A")["fill"] = {"amount": 0.5, "item": "Fast mover"}
    assert _cases(layout) == ["unknown_item"]


def test_malformed_definitions_and_non_dict_layouts_do_not_crash():
    layout = _with("rack_A", 0.5)
    _block(layout, "rack_A")["params"]["definition"] = ["x"]
    layout["submodels"] = {"a": 5, "b": {"blocks": 3}}
    assert shape.fill_problems(layout) == []
    assert shape.fill_problems([]) == []


@pytest.mark.parametrize("fill,case", [
    ({"amount": 0.5, "bogus": 1}, "bad_shape"), ({"item": 3}, "bad_shape"),
    (float("nan"), "bad_amount"), (True, "bad_amount"), ({"amount": False}, "bad_amount")])
def test_more_bad_fills(fill, case):
    assert _cases(_with("rack_A", fill)) == [case]


def test_a_fill_inside_a_submodel_definition_is_checked():
    layout = _layout()
    block = {"name": "r", "type": "SUBMODEL", "fill": 1.5, "params": {"definition": "Pallet rack"}}
    layout["submodels"]["Pallet rack"]["blocks"].append(block)
    (problem,) = shape.fill_problems(layout)
    assert problem.path.startswith("/submodels/Pallet rack/blocks/") and problem.fields["case"] == "bad_amount"


def test_setting_true_over_one_stores_true():
    doc = ModelDocument.load(str(LIBRARY))
    doc.set_fill("rack_A", 1)
    doc.set_fill("rack_A", True)
    assert doc.blocks["rack_A"].fill is True


def test_a_rename_follows_fill_from_and_a_removal_drops_it():
    from nagasim.core.document import ModelDocument

    doc = ModelDocument.load(str(BUNDLED))
    assert doc.blocks["rack_A"].fill == {"from": "zone_a"}
    doc.rename_block("zone_a", "zone_z")
    assert doc.blocks["rack_A"].fill == {"from": "zone_z"}
    doc.undo()
    assert doc.blocks["rack_A"].fill == {"from": "zone_a"}
    doc.set_fill("rack_A", {"amount": 0.5, "from": "zone_a"})
    doc.remove_blocks(["zone_a"])
    assert doc.blocks["rack_A"].fill == {"amount": 0.5}
    doc.undo()                                   # one undo step brings the block and the key back
    assert "zone_a" in doc.blocks and doc.blocks["rack_A"].fill == {"amount": 0.5, "from": "zone_a"}
    doc.set_fill("rack_A", {"from": "zone_a"})
    doc.remove_blocks(["zone_a"])
    assert doc.blocks["rack_A"].fill is None
