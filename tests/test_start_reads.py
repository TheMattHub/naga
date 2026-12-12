"""D1678 (#2119, #2120): a warm start is refused when an entry's own block is certain to read an
attribute the entry does not carry, and only then.

The table of what is checked is the comment above `_READS` in
`nagasim/core/initial_state_validation.py`. Each checked case is proven three ways: the entry
lacking the attribute is refused by name; given it, the start runs to the end; and with the
check switched off the same start raises ExpressionError naming the attribute, so a refusal
is never a guess. Each case the table leaves unchecked has a test that the start is accepted.
"""
import pytest
from conftest import block, chain, create, dispose, layout, process

from nagasim import api, state
from nagasim.core import initial_state_validation, plainlines
from nagasim.core.expressions import ExpressionError

SERVER = [{"name": "Server", "capacity": 1}]
RANKED = [{"name": "Server", "capacity": 1, "discipline": "LowestValueFirst", "ranking_expr": "entity.x"}]
BUSY = {"Server": {"busy": 1}}
# one job in service with its end given, one waiting behind it
QUEUED = {"count": 2, "in_service": 1, "remaining": [1.0]}


def _model(middle, resources=SERVER, unserved=False):
    blocks = [create(max_arrivals=1, start_time=100), *middle, dispose()]
    links = chain(*blocks)
    if unserved:            # balk_if and renege_after need the second output
        blocks.append(dispose("unserved"))
        links.append({"source": middle[0]["name"], "target": "unserved"})
    model = layout(blocks, links, resources=resources)
    model["simulation"]["time_limit"] = 50
    return model


def _seize(**params):
    return [block("s", "SEIZE", {"resource_name": "Server", "distribution": "Constant",
                                 "dist_params": {"value": 1.0}, "quantity": 1, "priority": 0, **params}),
            block("r", "RELEASE", {"resource_name": "Server"})]


def _delay(name, value):
    return block(name, "DELAY", {"distribution": "Constant", "dist_params": {"value": value}})


X = {"value": "entity.x"}
# id -> (blocks between CREATE and DISPOSE, the entry at the first of them, resources, busy, what)
CHECKED = {
    "delay time, waiting": ([_delay("d", "entity.x")], {"count": 1}, SERVER, None, "its time"),
    "delay time, drawn": ([_delay("d", "entity.x")], {"count": 1, "in_service": 1}, SERVER, None,
                          "its time"),
    "signal time, waiting": ([block("g", "SIGNAL", {"signal_name": "go", "distribution": "Constant",
                                                    "dist_params": X})], {"count": 1}, SERVER, None,
                             "its time"),
    "process time, waiting": ([process("p", dist_params=X)], QUEUED, SERVER, BUSY, "its time"),
    "process time, drawn": ([process("p", dist_params=X)], {"count": 1, "in_service": 1}, SERVER,
                            BUSY, "its time"),
    "seize time, waiting": (_seize(dist_params=X), QUEUED, SERVER, BUSY, "its time"),
    "seize time, drawn": (_seize(dist_params=X), {"count": 1, "in_service": 1}, SERVER, BUSY,
                          "its time"),
    "process setup key, waiting": ([process("p", setup="1", setup_key="entity.x")], QUEUED, SERVER,
                                   BUSY, "its setup key"),
    "process balk_if, waiting": ([process("p", balk_if="entity.x > 5")], {"count": 1}, SERVER, None,
                                 "its balk condition"),
    "seize balk_if, waiting": (_seize(balk_if="entity.x > 5"), {"count": 1}, SERVER, None,
                               "its balk condition"),
    "process renege_after, waiting": ([process("p", renege_after="entity.x")], QUEUED, SERVER, BUSY,
                                      "its patience"),
    "seize renege_after, waiting": (_seize(renege_after="entity.x"), QUEUED, SERVER, BUSY,
                                    "its patience"),
    "process rank, given": ([process("p")], {"count": 1, "in_service": 1, "remaining": [1.0]},
                            RANKED, BUSY, "its queue rank"),
    "process rank, waiting": ([process("p")], QUEUED, RANKED, BUSY, "its queue rank"),
    "seize rank, drawn": (_seize(), {"count": 1, "in_service": 1}, RANKED, BUSY, "its queue rank"),
    "seize rank, waiting": (_seize(), QUEUED, RANKED, BUSY, "its queue rank"),
    "delay time, arriving": ([_delay("d", "entity.x")], {"count": 1, "arrives": 12.0}, SERVER, None,
                             "its time"),
    "balk_if, arriving with since": ([process("p", balk_if="entity.x > 5")],
                                     {"count": 1, "arrives": 12.0, "since": 5.0}, SERVER, None,
                                     "its balk condition"),
    "renege_after, arriving with deadline": ([process("p", renege_after="entity.x")],
                                             {"count": 1, "arrives": 12.0, "deadline": 30.0}, SERVER,
                                             None, "its patience"),
    "hold condition, waiting": ([block("h", "HOLD", {"mode": "Condition",
                                                     "conditions": ["entity.x > 0"]})],
                                {"count": 1}, SERVER, None, "its release condition"),
}


def _start(case, attributes, *, with_check=True, monkeypatch=None):
    middle, entry, resources, busy, _what = case
    model = _model(middle, resources, unserved=any(
        (b["params"].get("balk_if") or b["params"].get("renege_after")) for b in middle))
    seen = {"clock": 10.0, "entities": [{"block": middle[0]["name"], **entry,
                                         "attributes": attributes}]}
    if busy:
        seen["resources"] = busy
    if not with_check:
        monkeypatch.setattr(initial_state_validation, "_check_reads", lambda *a, **k: None)
    return state.start(model, state.document(model, seen))


@pytest.mark.parametrize("name", CHECKED)
def test_an_entry_lacking_what_its_block_reads_is_refused_by_name(name):
    started, refused = _start(CHECKED[name], {})
    assert started is None
    assert [(p.code, p.fields["case"], p.block, p.fields["e_type"], p.fields["attribute"])
            for p in refused] == [("E_INITIAL_BLOCK", "reads", CHECKED[name][0][0]["name"], "DEFAULT", "x")]
    what = CHECKED[name][4]
    assert f"{what} reads entity.x" in refused[0].message and "attributes.x" in refused[0].hint
    assert ("remaining time" in refused[0].hint) == (what == "its time")
    assert plainlines.plain(refused[0]).endswith(f"has no x for {what}")


@pytest.mark.parametrize("name", CHECKED)
def test_the_same_entry_with_the_attribute_starts_and_runs(name):
    started, refused = _start(CHECKED[name], {"x": 1})
    assert started is not None, [p.message for p in refused]
    api.run_model(started, replications=1)


@pytest.mark.parametrize("name", CHECKED)
def test_every_refusal_is_a_run_that_would_fail(name, monkeypatch):
    """The soundness differential: with the check off the start is accepted and the run raises
    on the very attribute the refusal names."""
    started, refused = _start(CHECKED[name], {}, with_check=False, monkeypatch=monkeypatch)
    assert started is not None, [p.message for p in refused]
    with pytest.raises(ExpressionError, match="no attribute 'x'"):
        api.run_model(started, replications=1)


def _motion():
    return {"name": "m", "description": "m", "type": "MOTION", "position": [1, 0],
            "params": {"action": "Seize Delay Release", "resource_name": "Server", "hrc": "none",
                       "profile": "UR10e",
                       "segments": [{"kind": "process", "time": "entity.x"}]}}


UR10E = {"name": "UR10e", "kind": "robot", "speed": 1.0, "accel": 2.0, "payload_max": 12.5,
         "payload_derate": 0.6, "collaborative_speed": 0.25}

# id -> (blocks, the entry at the first of them, resources, busy, whether the run completes):
# the table's "not checked" rows, each accepted; where the run then fails, it does so as it
# would have without D1678 (the limit, written down)
UNCHECKED = {
    "delay time, given": ([_delay("d", "entity.x")], {"count": 1, "in_service": 1, "remaining": [1.0]},
                          SERVER, None, True),
    "process time, given": ([process("p", dist_params=X)],
                            {"count": 1, "in_service": 1, "remaining": [1.0]}, SERVER, BUSY, True),
    "process time, may balk first (#2120)": ([process("p", balk_if="1 > 0", dist_params=X)],
                                             {"count": 1}, SERVER, None, True),
    "process time, may renege first (#2120)": ([process("p", renege_after="0.5", dist_params=X)],
                                               {"count": 2, "in_service": 1, "remaining": [5.0]},
                                               SERVER, BUSY, True),
    "process setup key, in service": ([process("p", setup="1", setup_key="entity.x")],
                                      {"count": 1, "in_service": 1}, SERVER, BUSY, True),
    "process setup, a changeover": ([process("p", setup="entity.x", setup_cost="entity.x")], QUEUED,
                                    SERVER, BUSY, True),
    "balk_if, a wait under way": ([process("p", balk_if="entity.x > 5")], {"count": 1, "since": 5.0},
                                  SERVER, None, True),
    "renege_after, a deadline": ([process("p", renege_after="entity.x")], {**QUEUED, "deadline": 30.0},
                                 SERVER, BUSY, True),
    "rank, a resource set": ([process("p", resource="Cell")], {"count": 1}, RANKED, None, False),
    "hold, a later condition": ([block("h", "HOLD", {"mode": "Condition",
                                                     "conditions": ["entity.y > 0", "entity.x > 0"]})],
                                {"count": 1, "attributes": {"y": 0}}, SERVER, None, True),
    "motion, its cycle": ([_motion()], {"count": 1}, SERVER, None, False),
    "batch, max_wait": ([block("b", "BATCH", {"batch_size": 3, "batched_entity_type": "BATCH",
                                              "max_wait": "entity.x"})], {"count": 1}, SERVER, None,
                        False),
    "match, match_on": ([block("mt", "MATCH", {"number_to_match": 2, "match_on": "x"})], {"count": 1},
                        SERVER, None, False),
    "an arrival at a DECIDE": ([block("dc", "DECIDE", {"mode": "Condition", "probs": [],
                                                       "conditions": ["entity.x > 0"]})],
                               {"count": 1, "arrives": 12.0}, SERVER, None, False),
    "a block further on": ([_delay("d", 1.0), process("p", dist_params=X)], {"count": 1}, SERVER,
                           None, False),
}


@pytest.mark.parametrize("name", UNCHECKED)
def test_what_the_table_leaves_to_the_run_is_accepted(name):
    middle, entry, resources, busy, completes = UNCHECKED[name]
    model = _model(middle, resources, unserved=any(
        (b["params"].get("balk_if") or b["params"].get("renege_after")) for b in middle))
    if name == "rank, a resource set":
        model["resource_sets"] = [{"name": "Cell", "members": ["Server"], "rule": "Cyclical"}]
    if name == "motion, its cycle":
        model["motion_profiles"] = [dict(UR10E)]
    seen = {"clock": 10.0, "entities": [{"block": middle[0]["name"], "attributes": {}, **entry}]}
    if busy:
        seen["resources"] = busy
    started, refused = state.start(model, state.document(model, seen))
    assert started is not None, [p.message for p in refused]
    if completes:
        api.run_model(started, replications=1)
    else:
        with pytest.raises((ExpressionError, RuntimeError), match="attribute 'x'"):
            api.run_model(started, replications=1)
