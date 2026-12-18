"""Tail goals (share of waits above x) and study_validate(kind="queue_formula", a single queue or a
Jackson network) on the study tools."""
import json
import shutil
from pathlib import Path

import pytest

from nagasim import agent_tools as T

EXAMPLES = Path(__file__).resolve().parents[1] / "nagasim" / "models"
TAIL = {"id": "g1", "text": "at most 5% wait over 15", "kpi": "Server/Time in Queue", "share_above": 15, "high": 0.05}
NAME = "Server/Share waiting over 15"


@pytest.fixture
def ws(tmp_path):
    shutil.copy(EXAMPLES / "single_server.json", tmp_path / "single_server.json")
    return T.use_workspace(T.Workspace(tmp_path))


def layout(ws):
    return json.loads((ws.root / "single_server.json").read_text(encoding="utf-8"))


def start(ws, goals):
    # quick: replications cap at 50 not 200; the checks here are plumbing, and study_validate ignores the count
    r = T.call("study_start", question="Is one server enough?", size="quick", changes={"goals": goals, "plan_approved": True})
    assert "error" not in r, r
    return r["study"]


@pytest.mark.slow
def test_tail_goal_is_a_goal_kpi(ws):
    sid = start(ws, [TAIL])
    r = T.call("study_step", study=sid, layout=layout(ws), note="first model")
    assert "error" not in r, r
    share = r["kpis"][NAME]
    assert 0 < share < 1
    assert NAME in r["precision"] and r["precision"][NAME]["half_width"] > 0
    assert any(c["name"] == "goal g1" and c["verdict"] in ("passed", "failed") for c in r["checks"])
    st = T.call("study_status", study=sid)
    assert st["goals"][0]["status"] in ("met", "not_met")
    assert NAME in json.loads((ws.root / sid / "versions" / "v001" / "step.json").read_text())["kpis"]


def test_tail_goal_not_verified_when_the_shares_cannot_be_rebuilt(ws, monkeypatch):
    monkeypatch.setattr("nagasim.agent_tools.study.wait_shares", lambda *a, **k: None)
    sid = start(ws, [TAIL])
    r = T.call("study_step", study=sid, layout=layout(ws), note="first model")
    assert NAME not in r["kpis"] and "Server" in r["tail_note"] and "g1" in r["tail_note"]
    assert T.call("study_status", study=sid)["goals"][0]["status"] == "not_verified"


@pytest.mark.slow
def test_tail_goal_in_scenarios(ws):
    m = layout(ws)
    m["scenarios"] = [{"name": "two", "overrides": [{"path": "resources.Server.capacity", "value": 2}]}]
    sid = start(ws, [TAIL])
    r = T.call("study_step", study=sid, layout=m, note="with a second server")
    sc = r["scenarios"]["two"]
    assert sc["kpis"][NAME]["mean"] < r["kpis"][NAME] and sc["goals"]["g1"] == "met"


@pytest.mark.slow
def test_validate_the_queue_formula(ws):
    sid = start(ws, [{"id": "g1", "text": "wait", "kpi": "Avg Throughput Time", "high": 50}])
    T.call("study_step", study=sid, layout=layout(ws), note="first model")
    assert "study_validate" in T.call("study_status", study=sid)["validate"]
    r = T.call("study_validate", study=sid)
    assert "error" not in r, r
    assert r["kind"] == "queue_formula" and r["passed"] is True and abs(r["rel_error"]) <= 0.05
    assert r["formula"] == pytest.approx(3.2)       # rho^2 / (mu (1 - rho)) = 0.64 / (1.25 * 0.2)
    entry = json.loads((ws.root / sid / "study.json").read_text())["validation"][-1]
    assert entry["level"] == "known_answer" and entry["passed"] is True and "formula" in entry["text"]
    assert "validate" not in T.call("study_status", study=sid)


@pytest.mark.slow
def test_validate_not_applicable_to_two_resources(ws):
    m = layout(ws)
    m["resources"].append({"name": "Other", "capacity": 1, "discipline": "FIFO"})
    sid = start(ws, [{"id": "g1", "text": "wait", "kpi": "Avg Throughput Time", "high": 50}])
    T.call("study_step", study=sid, layout=m, note="two resources")
    err = T.call("study_validate", study=sid)["error"]
    assert err["code"] == "E_STUDY_NOT_APPLICABLE" and "one resource" in err["message"]
    assert "validate" not in T.call("study_status", study=sid)


@pytest.mark.slow
def test_validate_an_open_jackson_network(ws):
    """D2002: two streams, two stations and feedback; each station's wait and the network's time in
    system are judged in one joint interval, and the record says how many agreed."""
    from analytic_models.networks import jackson
    from test_studyformulas import feedback_network
    sid = start(ws, [{"id": "g1", "text": "wait", "kpi": "Avg Throughput Time", "high": 50}])
    T.call("study_step", study=sid, layout=feedback_network(), note="two stations with feedback")
    assert "study_validate" in T.call("study_status", study=sid)["validate"]
    r = T.call("study_validate", study=sid)
    assert "error" not in r, r
    net = jackson([1.0, 0.5], [[0.0, 0.5], [0.2, 0.0]], [3.0, 1.5], [1, 2])
    assert r["formula"] == pytest.approx(net.W, rel=1e-5) and r["passed"] is True
    assert [m["metric"] for m in r["metrics"]] == ["A/Time in Queue Avg", "B/Time in Queue Avg", "Avg Throughput Time"]
    assert all(m["agrees"] for m in r["metrics"]) and r["half_width"] <= 0.05 * r["formula"]
    entry = json.loads((ws.root / sid / "study.json").read_text())["validation"][-1]
    assert entry["source"] == "engine" and "(Jackson)" in entry["text"] and "3 of 3 inside" in entry["text"]


@pytest.mark.slow
def test_validate_passes_a_station_that_never_queues(ws):
    """D2002: 20 servers for 0.8 erlangs: the formula's wait is about 1e-20 and the run never
    queues; the floor (5% of 5% of the mean service time) is the allowance, so the correct model passes."""
    m = layout(ws)
    m["resources"][0]["capacity"] = 20
    m["simulation"].update(time_limit=20, warmup=2)
    sid = start(ws, [{"id": "g1", "text": "wait", "kpi": "Avg Throughput Time", "high": 50}])
    T.call("study_step", study=sid, layout=m, note="over-staffed")
    r = T.call("study_validate", study=sid)
    assert "error" not in r, r
    assert r["formula"] < 1e-6 and r["model"] == 0 and r["passed"] is True


@pytest.mark.slow
def test_validate_fails_a_model_20_percent_off(ws, monkeypatch):
    """D2002: the rule must fail something. A formula wait 20% above the true 3.2 (a model that far
    off) is outside the half-width plus 5%, so the record is a failure."""
    from nagasim.agent_tools import study
    real = study.queue_formula

    def off(layout):
        f = real(layout)
        return f and {**f, "wq": 1.2 * f["wq"]}
    monkeypatch.setattr(study, "queue_formula", off)
    sid = start(ws, [{"id": "g1", "text": "wait", "kpi": "Avg Throughput Time", "high": 50}])
    T.call("study_step", study=sid, layout=layout(ws), note="first model")
    r = T.call("study_validate", study=sid)
    assert "error" not in r, r
    assert r["formula"] == pytest.approx(3.84) and r["passed"] is False
    assert r["metrics"][0]["agrees"] is False
    entry = json.loads((ws.root / sid / "study.json").read_text())["validation"][-1]
    assert entry["passed"] is False and entry["source"] == "engine"


@pytest.mark.slow
def test_validate_fails_a_run_too_short_to_judge(ws):
    """D2002: the precision floor. 100 times a 2-minute run is too short for an M/M/1 at rho 0.8:
    the half-width is above 5% of the wait, so nothing is passed and the text asks to run longer."""
    m = layout(ws)
    m["simulation"].update(time_limit=2, warmup=0)
    sid = start(ws, [{"id": "g1", "text": "wait", "kpi": "Avg Throughput Time", "high": 50}])
    T.call("study_step", study=sid, layout=m, note="short run")
    r = T.call("study_validate", study=sid)
    assert "error" not in r, r
    assert r["half_width"] > 0.05 * r["formula"] and r["passed"] is False
    entry = json.loads((ws.root / sid / "study.json").read_text())["validation"][-1]
    assert entry["passed"] is False and "run longer" in entry["text"]


def test_validate_needs_a_version(ws):
    sid = start(ws, [])
    assert T.call("study_validate", study=sid)["error"]["code"] == "E_STUDY_NO_VERSION"
