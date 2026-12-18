"""Schema 33 (D1933): the robot BATCH's multi-pick `picks`, `tool` and `work_height` are gone.

A value that did nothing (the defaults an editor wrote: picks 0 or 1, an empty tool, work_height
0) is dropped on load, so such a file runs and saves as before; any other value changed the run,
so the file is refused with a sentence that names the block, the keys and PICKCELL, never run
differently. The step runs on every load, as the v32 link move does."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

import nagasim
from nagasim import api
from nagasim.core.schema import CURRENT_VERSION, ModelValidationError, migrate

MODEL = Path(nagasim.__file__).parent / "models" / "palletizing_line.json"
INERT = {"picks": 0, "tool": {}, "work_height": 0.0}


def _layout() -> dict:
    return json.loads(MODEL.read_text(encoding="utf-8"))


def _with(layout: dict, **params) -> dict:
    out = copy.deepcopy(layout)
    block = next(b for b in out["blocks"] if b["name"] == "palletizer")
    block.setdefault("params", {}).update(params)
    return out


def _same_frames(a, b) -> bool:
    keys = [key for key, frame in a.items() if hasattr(frame, "equals")]
    return keys == [key for key, frame in b.items() if hasattr(frame, "equals")] and all(
        a[key].equals(b[key]) for key in keys)        # NaN == NaN here, unlike in dicts


def test_inert_keys_are_dropped_and_the_run_is_the_same():
    assert CURRENT_VERSION >= 33
    layout = _layout()
    old = {**_with(layout, **INERT), "schema_version": 32}
    params = next(b for b in migrate(old)["blocks"] if b["name"] == "palletizer")["params"]
    assert not set(INERT) & set(params)
    run = dict(replications=1, seed=0, run_length=120.0)
    assert _same_frames(api.run_model(old, **run), api.run_model(layout, **run))


@pytest.mark.parametrize("key, value", [("picks", 3), ("work_height", 0.762),
                                        ("tool", {"cups": {"row": {"count": 3, "pitch": 0.1}}})])
@pytest.mark.parametrize("version", [32, 33])
def test_a_key_that_changed_the_run_is_refused_in_any_version(key, value, version):
    layout = {**_with(_layout(), **{key: value}), "schema_version": version}
    with pytest.raises(ModelValidationError) as caught:
        migrate(layout)
    message = str(caught.value)
    assert "BATCH 'palletizer'" in message and key in message and "PICKCELL" in message


def test_a_submodel_batch_and_a_scenario_override_are_read_too():
    layout = _layout()
    inner = {"blocks": [{"name": "load", "type": "BATCH", "params": {"picks": 2}}], "links": []}
    with pytest.raises(ModelValidationError, match="in submodel 'Cell'"):
        migrate({**layout, "submodels": {**(layout.get("submodels") or {}), "Cell": inner}})
    scenario = {"name": "Three cups", "overrides": [
        {"path": "blocks.palletizer.params.tool", "value": {"cups": {"row": {"count": 3}}}}]}
    with pytest.raises(ModelValidationError, match="Scenario 'Three cups' sets tool"):
        migrate({**layout, "scenarios": [scenario]})
    scenario["overrides"][0]["value"] = {}
    assert migrate({**layout, "scenarios": [scenario]})["scenarios"][0]["overrides"] == []


def test_a_scenario_reaches_a_submodel_batch_and_a_dotted_name():
    """Override paths split as `overrides` splits them: a submodel definition's block and a
    block name with a dot are read too."""
    layout = _layout()
    inner = {"blocks": [{"name": "load", "type": "BATCH", "params": {}}], "links": []}
    scenario = {"name": "Two", "overrides": [
        {"path": "submodels.Cell.blocks.load.params.picks", "value": 2}]}
    with pytest.raises(ModelValidationError, match="Scenario 'Two' sets picks of BATCH 'load'"):
        migrate({**layout, "submodels": {"Cell": inner}, "scenarios": [scenario]})
    dotted = _with(layout)
    next(b for b in dotted["blocks"] if b["name"] == "palletizer")["name"] = "line.1"
    scenario = {"name": "Dot", "overrides": [{"path": "blocks.line.1.params.work_height",
                                               "value": 0.5}]}
    with pytest.raises(ModelValidationError, match="BATCH 'line.1'"):
        migrate({**dotted, "links": [], "scenarios": [scenario]})


def test_the_refusal_is_a_sentence_on_every_surface(tmp_path, capsys):
    """`naga validate` (a coded problem at the key), the agent's whole-model write (an
    error result, never a traceback) and the editor's open (`ModelDocument.load`) all say it."""
    from nagasim import agent_tools, modelcheck, modelschema
    from nagasim.core.plainlines import plain
    from nagasim.core.document import ModelDocument

    layout = _with(_layout(), picks=3)
    path = tmp_path / "old.json"
    path.write_text(json.dumps({**layout, "schema_version": 32}), encoding="utf-8")
    (found,) = modelcheck._validation_problems(str(path))
    assert found.code == "E_PARAM_UNKNOWN" and "PICKCELL" in found.message
    assert found.path.endswith("/params/picks") and found.fields["case"] == "removed"
    assert "PICKCELL" in plain(found)
    assert modelschema.main_validate([str(path), "--json"]) != 0
    (said,) = json.loads(capsys.readouterr().out)
    assert said["code"] == "E_PARAM_UNKNOWN" and said["path"].endswith("/params/picks")
    with pytest.raises(ModelValidationError, match="PICKCELL"):
        ModelDocument.load(path)
    agent_tools.call("new_model", name="m")
    error = agent_tools.call("write_model", model="m", layout=layout)["error"]
    assert error["code"] == "E_INVALID_MODEL" and "PICKCELL" in error["message"]
