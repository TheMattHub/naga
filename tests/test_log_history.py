"""#2105, D1626: `simulation.log_history` caps each resource/set/store snapshot log, and
`simulation.log_resources` names the ones that keep one; a run that cut a log says so once as
W_LOG_TRUNCATED, in the result and the agent answer."""
import copy
import json

import pytest

from nagasim import agent_tools as T
from nagasim import api
from nagasim.core.schema import ModelValidationError
from nagasim.core.schema.layout import validate_layout_structured

# Exact for an unlisted resource: everything a collector gives (the queue mode and percentile
# columns come from the log, so they read as with record_logs off).
COLLECTOR_COLUMNS = ["Total Seizes", "Usage % (snapshot)", "Idle %", "Queue Length Avg",
                     "Queue Length Max", "Time in Queue Avg", "Time in Queue Max", "Wait P95",
                     "Total Cost"]


def _line(**sim):
    """Two machines in series, constant times: about 200 log rows each over 1,000 minutes."""
    return {"schema_version": 32,
            "blocks": [{"name": "arrive", "type": "CREATE", "params": {
                            "distribution": "Constant", "dist_params": {"value": 15}}},
                       {"name": "cut", "type": "PROCESS", "params": {
                            "distribution": "Constant", "dist_params": {"value": 10},
                            "resource_name": "Saw"}},
                       {"name": "drill", "type": "PROCESS", "params": {
                            "distribution": "Constant", "dist_params": {"value": 12},
                            "resource_name": "Drill"}},
                       {"name": "leave", "type": "DISPOSE"}],
            "links": [{"source": "arrive", "target": "cut"}, {"source": "cut", "target": "drill"},
                      {"source": "drill", "target": "leave"}],
            "resources": [{"name": "Saw", "capacity": 1}, {"name": "Drill", "capacity": 1}],
            "simulation": {"time_limit": 1000, "warmup": 100, "replications": 1, **sim}}


def _rows(results, name):
    log = results["resource_log"]
    return int((log["Resource"] == name).sum())


def _flag(results):
    return results["system"].set_index("Metric")["Value"]["Resource/Store Log Truncated"]


def _cut(results):
    return [p for p in results.run_problems if p.code == "W_LOG_TRUNCATED"]


def test_log_history_caps_each_log_and_warns_once_naming_every_cut_one():
    results = api.run_model(_line(log_history=40, warmup=0))
    assert _rows(results, "Saw") == _rows(results, "Drill") == 40
    assert _flag(results) == 1
    (warning,) = _cut(results)
    assert warning.block == "" and "of Drill, Saw dropped" in warning.message and "past 40," in warning.message
    assert "log_history" in warning.hint


def test_null_keeps_the_default_and_a_whole_log_says_nothing():
    whole = api.run_model(_line())
    assert api.run_model(_line(log_history=None, log_resources=None))["resource_log"].equals(
        whole["resource_log"])
    assert _flag(whole) == 0 and not _cut(whole)
    assert list(whole["system"]["Metric"]) == list(api.run_model(_line(log_history=None))["system"]["Metric"])


def test_the_api_arguments_beat_the_model_and_a_bad_count_is_refused():
    results = api.run_model(_line(log_history=5), log_history=30, log_resources=["Saw"])
    assert _rows(results, "Saw") == 30 and _rows(results, "Drill") == 0
    assert _cut(results)[0].fields["names"] == ["Saw"]
    with pytest.raises(ValueError, match="log_history"):
        api.run_model(_line(), log_history=0)


def test_an_unlisted_resource_keeps_no_log_and_the_same_kpis():
    whole = api.run_model(_line())
    only = api.run_model(_line(log_resources=["Drill"], log_history=10))
    assert _rows(only, "Saw") == 0 and _rows(only, "Drill") == 10
    assert _cut(only)[0].fields["names"] == ["Drill"]          # the unlisted Saw is never "cut"
    by = lambda r: r["resource_summary"].set_index("Resource")[COLLECTOR_COLUMNS]
    assert by(only).equals(by(whole))
    assert set(only["resource_summary"]["Resource"]) == {"Saw", "Drill"}


def test_an_unknown_name_is_an_error_and_a_store_or_its_block_is_known():
    with pytest.raises(ModelValidationError, match="E_LOG_RESOURCES|log_resources"):
        api.run_model(_line(log_resources=["Sav"]))
    codes = lambda doc: [p.code for p in validate_layout_structured(doc)
                         if p.code == "E_LOG_RESOURCES"]
    assert codes(_line(log_resources="Saw")) == ["E_LOG_RESOURCES"]
    doc = _line(log_resources=["Saw", "box", "box_batch", "pair", "pair_match_store_1"])
    doc["blocks"] += [{"name": "box", "type": "BATCH"}, {"name": "pair", "type": "MATCH"}]
    assert codes(doc) == []
    doc["simulation"]["log_resources"] = ["Saw_match_store_0"]
    assert codes(doc) == ["E_LOG_RESOURCES"]
    for unknown in (["pair_match_store_7"], []):      # MATCH has 2 stores; [] keeps no log at all
        doc["simulation"]["log_resources"] = unknown
        assert codes(doc) == ["E_LOG_RESOURCES"], unknown


def test_the_warning_reaches_the_agent_run_model_answer(tmp_path):
    T.use_workspace(T.Workspace(tmp_path))
    path = tmp_path / "line.json"
    path.write_text(json.dumps(_line(log_history=20)), encoding="utf-8")
    T.call("open_model", path=str(path), name="m")
    answer = T.call("run_model", model="m")
    assert [p["code"] for p in answer["problems"]] == ["W_LOG_TRUNCATED"]


def test_replications_keep_one_warning():
    doc = copy.deepcopy(_line(log_history=20))
    doc["simulation"]["replications"] = 3
    assert len(_cut(api.run_model(doc))) == 1


def test_the_union_names_every_log_cut_in_any_replication():
    """Two replications cutting different logs: the run's one warning names both sets."""
    from nagasim.core.outputs import log_truncated_problem
    first = [log_truncated_problem(["Saw"], 20)]
    second = [log_truncated_problem(["Drill", *(f"m{n:02}" for n in range(12))], 20)]
    (merged,) = api._union_problems([first, second, first])
    assert merged.fields["names"] == ["Drill", "Saw", *(f"m{n:02}" for n in range(12))]
    assert "of Drill, Saw, m00, m01, m02, m03, m04, m05, m06, m07 and 4 more dropped" in merged.message


def test_a_bad_log_history_in_the_file_is_refused():
    for bad in (0, -1, 2.5, "x", True):
        with pytest.raises(ModelValidationError, match="log_history"):
            api.run_model(_line(log_history=bad))


def test_a_store_is_kept_by_its_blocks_name_and_a_set_by_its_own():
    doc = _line()
    doc["blocks"].insert(2, {"name": "box", "type": "BATCH", "params": {"batch_size": 2}})
    doc["links"] = [{"source": "arrive", "target": "cut"}, {"source": "cut", "target": "box"},
                    {"source": "box", "target": "drill"}, {"source": "drill", "target": "leave"}]
    kept = api.run_model(doc, log_resources=["box"], keep_empty=True)
    assert len(kept["store_log"]) > 0 and len(kept["resource_log"]) == 0
    dropped = api.run_model(doc, log_resources=["Saw"], keep_empty=True)
    assert len(dropped["store_log"]) == 0 and "box_batch" in set(dropped["store_summary"]["Store"])
    shop = api.run_model("job_shop_jackson", replications=1, warmup=0, run_length=500,
                          log_resources=["Drilling"])
    assert set(shop["resource_log"]["Resource"]) == {"Drilling"}


def test_the_cli_flags_reach_the_run(tmp_path, capsys):
    path = tmp_path / "line.json"
    path.write_text(json.dumps(_line()), encoding="utf-8")
    assert api.main([str(path), "--log-history", "5", "--log-resources", "Saw"]) == 0
    assert "W_LOG_TRUNCATED" in capsys.readouterr().out
    for empty in ("", ","):
        assert api.main([str(path), "--log-resources", empty]) == 2
    assert "name at least one" in capsys.readouterr().out


def _steady_line(time_limit=3000, warmup=600):
    """One resource, a constant 10-minute process, an arrival every 15 minutes (#2105). A copy of
    the regression file's helper: tests/regressions is not exported, and this file is."""
    return {"schema_version": 32,
            "blocks": [{"name": "arrive", "type": "CREATE", "params": {
                            "distribution": "Constant", "dist_params": {"value": 15}}},
                       {"name": "work", "type": "PROCESS", "params": {
                            "distribution": "Constant", "dist_params": {"value": 10},
                            "resource_name": "Machine"}},
                       {"name": "leave", "type": "DISPOSE"}],
            "links": [{"source": "arrive", "target": "work"}, {"source": "work", "target": "leave"}],
            "resources": [{"name": "Machine", "capacity": 1}],
            "simulation": {"time_limit": time_limit, "warmup": warmup, "replications": 1}}


def test_a_log_cut_only_inside_the_warm_up_is_not_warned(monkeypatch):
    """The frames drop the warm-up's rows anyway: a log that lost only those misses nothing."""
    from nagasim.settings import config

    monkeypatch.setattr(config, "LOG_HISTORY", 50)
    late = api.run_model(_steady_line(time_limit=3000, warmup=2800))
    assert _flag(late) == 1 and not _cut(late)              # the 0/1 row is as it was
    assert _cut(api.run_model(_steady_line()))              # the cut case still warns
