"""D2141: a population whose size follows a model variable (count_variable)."""
import copy

import pytest

from nagasim.core.session import SimSession
from nagasim.core.schema import validate_model_structured as _validate

from conftest import chain, create, dispose


def _model(count_variable="fleet", initial=5, assign=None, **pop):
    blocks = [create("Src", dist_params={"value": 10.0}, max_arrivals=3), dispose("End")]
    if assign is not None:
        blocks.insert(1, {"name": "Set", "description": "Set", "type": "ASSIGN",
                          "position": [1, 0],
                          "params": {"assignments": [{"target": "fleet", "expr": assign}]}})
    entry = {"name": "Cars", "type": "Car", "count_variable": count_variable, **pop}
    return {"simulation": {"time_limit": 100},
            "variables": [{"name": "fleet", "initial": initial}],
            "agent_types": [{"name": "Car", "initial_state": "Idle",
                             "states": [{"name": "Idle"}]}],
            "populations": [entry], "blocks": blocks, "links": chain(*blocks)}


def _session(model, seed=0):
    return SimSession(copy.deepcopy(model), seed=seed)


def _pop(session):
    return session.ctx.agent_system.populations[0]


def _codes(model):
    return [(p.code, (p.fields or {}).get("case")) for p in _validate(model)
            if p.severity == "error"]


def test_starts_at_the_variables_initial_value():
    s = _session(_model(initial=7))
    s.advance(to=1)
    assert _pop(s).live == 7 and _pop(s).max_count == 1000


def test_grows_and_shrinks_newest_first():
    s = _session(_model(initial=4))
    s.advance(to=1)
    pop = _pop(s)
    s.set_variable("fleet", 7)
    s.advance(to=2)
    assert pop.live == 7
    born = sorted(i for i in range(pop.n) if i >= 4)
    s.set_variable("fleet", 5)
    s.advance(to=3)
    alive = [i for i in range(pop.n) if pop.state[i] >= 0]
    assert pop.live == 5 and alive == [0, 1, 2, 3, born[0]]
    s.set_variable("fleet", 2)
    s.advance(to=4)
    assert [i for i in range(pop.n) if pop.state[i] >= 0] == [0, 1]
    s.set_variable("fleet", 3)           # a recycled slot is the newest agent again
    s.advance(to=5)
    assert pop.live == 3


def test_assign_block_resizes():
    s = _session(_model(initial=2, assign="fleet + 3"))
    s.advance(to=100)
    assert _pop(s).live == 11


def test_bad_value_stops_the_run_naming_both():
    s = _session(_model())
    s.advance(to=1)
    s.set_variable("fleet", 2.5)
    with pytest.raises(Exception, match=r'Cars.*fleet'):
        s.advance(to=2)


def test_a_value_above_the_limit_is_held_there_with_one_warning(caplog):
    s = _session(_model(initial=2, max_count=4))
    s.advance(to=1)
    for t, size in ((2, 9), (3, 12)):
        s.set_variable("fleet", size)
        s.advance(to=t)
        assert _pop(s).live == 4
    s.set_variable("fleet", 3)
    s.advance(to=4)
    assert _pop(s).live == 3
    lines = [r.getMessage() for r in caplog.records if "W_POPULATION_CAPPED" in r.getMessage()]
    assert len(lines) == 1 and "Cars" in lines[0] and "fleet" in lines[0]


def test_same_seed_twice_is_identical():
    def run():
        s = _session(_model(initial=3, assign="fleet + 1"), seed=4)
        s.advance(to=100)
        pop = _pop(s)
        return pop.live, pop.births, pop.state[:pop.n].tolist()
    assert run() == run()


def test_validation_codes():
    assert _codes(_model()) == []
    assert ("E_POPULATION_COUNT", "count_both") in _codes(_model(count=3))
    assert ("E_POPULATION_COUNT", "count_variable_unknown") in _codes(_model("nope"))
    for bad in (-1, 2.5, "x"):
        assert ("E_POPULATION_COUNT", "count_variable_initial") in _codes(_model(initial=bad))
    assert ("E_POPULATION_COUNT", "max_count") in _codes(_model(initial=5, max_count=3))
    assert _codes(_model(initial=5, max_count=5)) == []
