"""D2147 slice 1: an agent type's display-only `look_3d` (schema, builder, validation)."""
import copy
import json

import pytest

from nagasim import build
from nagasim.core.schema import validate_model_structured as _validate

LOOK = {"asset": "agents/drone_quad", "altitude": 30, "scale": 2,
        "tint": True,
        "states": {"Parked": {"altitude": 0, "tint": False, "effect": "fire"},
                   "Burnt": {"asset": "agents/tree_burnt"}}}


def _model(look=LOOK):
    kind = {"name": "Drone", "initial_state": "Parked",
            "states": [{"name": "Parked"}, {"name": "Burnt"}]}
    if look is not None:
        kind["look_3d"] = look
    return {"simulation": {"time_limit": 10},
            "agent_types": [kind],
            "populations": [{"name": "Drones", "type": "Drone", "count": 3}],
            "blocks": [], "links": []}


def _cases(model):
    return [(p.code, (p.fields or {}).get("case")) for p in _validate(model)
            if p.severity == "error"]


def test_a_good_look_is_valid_and_survives_a_round_trip():
    model = _model()
    assert _cases(model) == []
    assert json.loads(json.dumps(model))["agent_types"][0]["look_3d"] == LOOK


def test_the_builder_writes_look_3d():
    from nagasim.core.agents.authoring import AgentType
    kind = AgentType("Drone", states=["Parked", "Burnt"], look_3d=LOOK)
    assert kind.to_dict()["look_3d"] == LOOK
    assert "look_3d" not in AgentType("Drone", states=["Parked"]).to_dict()
    assert AgentType.from_dict(kind.to_dict()) == kind
    m = build.Model()                       # the generated builder takes it as a keyword
    m.add_agent_type(name="Drone", states=[{"name": "Parked"}], look_3d=LOOK)
    assert m.to_dict()["agent_types"][0]["look_3d"] == LOOK


@pytest.mark.parametrize("look, case", [
    ({"asset": "Agents/Drone"}, "asset"),
    ({"asset": "../x"}, "asset"),
    ({"asset": 5}, "asset"),
    ({"altitude": -1}, "altitude"),
    ({"altitude": "high"}, "altitude"),
    ({"scale": 0}, "scale"),
    ({"scale": -2}, "scale"),
    ({"colour": "red"}, "key"),
    ({"states": ["Parked"]}, "states"),
    ({"states": {"Flying": {"altitude": 3}}}, "state"),
    ({"states": {"Parked": 3}}, "state_shape"),
    ({"states": {"Parked": {"altitude": -3}}}, "altitude"),
    ({"states": {"Parked": {"asset": "nope"}}}, "asset"),
    ({"states": {"Parked": {"scale": 2}}}, "key"),
    ({"tint": "no"}, "tint"),
    ({"tint": 0}, "tint"),
    ({"effect": "fire"}, "key"),
    ({"states": {"Parked": {"tint": 1}}}, "tint"),
    ({"states": {"Parked": {"effect": "smoke"}}}, "effect"),
    ({"states": {"Parked": {"effect": ["fire"]}}}, "effect"),
    ({"states": {"Parked": {"effect": None}}}, "effect"),
    ("agents/drone_quad", "shape"),
])
def test_each_bad_look_is_one_agent_look_problem(look, case):
    found = [(c, k) for c, k in _cases(_model(look)) if c == "E_AGENT_LOOK"]
    assert found == [("E_AGENT_LOOK", case)]


def test_a_composite_states_name_is_accepted():
    model = _model({"states": {"Flying": {"altitude": 30}}})
    kind = model["agent_types"][0]
    kind["states"] = [{"name": "Parked"}, {"name": "Flying"}, {"name": "Cruise", "parent": "Flying"}]
    assert [c for c in _cases(model) if c[0] == "E_AGENT_LOOK"] == []
    kind["look_3d"]["states"] = {"Cruise": {"altitude": 40}}
    assert [c for c in _cases(model) if c[0] == "E_AGENT_LOOK"] == []


def test_a_look_changes_no_result():
    from nagasim.api import run_model

    def frame(look):
        return run_model(_model(look), replications=1, warmup=0, seed=3)["agent_summary"]

    assert frame(LOOK).equals(frame(None))


def test_the_schema_and_catalogue_carry_the_field():
    from nagasim.modelschema import build_json_schema
    schema = build_json_schema()
    props = schema["$defs"]["agent_type"]["properties"]
    assert props["look_3d"]["$ref"] == "#/$defs/agent_look_3d"
    look = copy.deepcopy(schema["$defs"]["agent_look_3d"])
    assert set(look["properties"]) == {"asset", "altitude", "scale", "tint", "states"}
    from nagasim.core.agents.validation import LOOK_EFFECTS
    from nagasim.scene.scene3d import EFFECT_MESHES
    assert look["properties"]["tint"]["default"] is False
    state = look["properties"]["states"]["additionalProperties"]["properties"]
    assert set(state) == {"asset", "altitude", "tint", "effect"}
    assert tuple(state["effect"]["enum"]) == LOOK_EFFECTS == tuple(EFFECT_MESHES)
