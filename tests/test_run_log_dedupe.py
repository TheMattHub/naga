"""#2093: run_model's log does not repeat a problem the caller already had; the engine's own
log (the Python API, `naga run`) keeps its single line."""
import json
import logging

from conftest import create, delay, dispose, layout

from nagasim import agent_tools as T
from nagasim import api


def _model():
    return layout([create("c"), delay("x"), dispose("d")], [{"source": "c", "target": "d"}])


def test_an_unrelated_log_line_stays_in_run_model_answer(tmp_path, monkeypatch):
    path = tmp_path / "u.json"
    path.write_text(json.dumps(_model()), encoding="utf-8")
    T.use_workspace(T.Workspace(tmp_path))
    T.call("open_model", path=str(path))
    original = api.run_model

    def noisy(*args, **kwargs):
        logging.getLogger("nagasim.zz").warning("zz_2093 something else")
        return original(*args, **kwargs)

    monkeypatch.setattr(api, "run_model", noisy)
    log = T.call("run_model", model="u", run_length=20)["log"]
    assert [e["message"] for e in log] == ["zz_2093 something else"]


def test_the_python_api_logs_the_unreachable_block_once(caplog):
    with caplog.at_level("WARNING"):
        api.run_model(_model(), replications=1, seed=0, run_length=20)
    assert len([r for r in caplog.records if "x is unreachable" in r.getMessage()]) == 1


def test_naga_run_logs_the_unreachable_block_once(tmp_path, caplog):
    from nagasim import cli
    path = tmp_path / "u.json"
    path.write_text(json.dumps(_model()), encoding="utf-8")
    with caplog.at_level("WARNING"):
        cli.main(["run", str(path), "--replications", "1", "--run-length", "20"])
    assert len([r for r in caplog.records if "x is unreachable" in r.getMessage()]) == 1


# -- checkpoint fixes I2 and M2 ------------------------------------------------------------------

def _wide(n=60):
    blocks = [create("c"), dispose("d")] + [delay(f"x{i}") for i in range(n)]
    return layout(blocks, [{"source": "c", "target": "d"}])


def test_a_problem_past_the_answer_cap_still_reaches_the_run_log(tmp_path):
    """I2: write_model returns 50 of 60 unreachable-block warnings; the 10 it never named come
    back in run_model's log, and none of the 50 it named does."""
    T.use_workspace(T.Workspace(tmp_path))
    written = T.call("write_model", name="w", layout=_wide())
    given = {p["message"] for p in written["problems"]}
    assert written["warnings"] >= 60 and len(given) == 50
    log = " ".join(e["message"] for e in T.call("run_model", model="w", run_length=20).get("log", []))
    unreachable = [f"x{i} is unreachable" for i in range(60)]
    named = [u for u in unreachable if any(u in m for m in given)]
    assert len(named) < 60
    assert all(u in log for u in unreachable if u not in named)
    assert not any(u in log for u in named)


def test_a_model_no_answer_listed_keeps_its_log(tmp_path):
    """I2: a document the caller got no problems for (the in-app assistant's editor model, a study
    slot) keeps the unreachable-block line in run_model's log."""
    from nagasim.core.document import ModelDocument
    ws = T.use_workspace(T.Workspace(tmp_path))
    ws.models["u"] = ModelDocument(_model())
    log = T.call("run_model", model="u", run_length=20).get("log", [])
    assert any("x is unreachable" in e["message"] for e in log)


def test_a_code_with_a_digit_and_a_cut_message_are_still_matched(monkeypatch):
    """M2: a code like W_SD_RK4_BUS before the text, and a message over the 300 characters the
    log keeps, both count as the problem the caller had."""
    from nagasim import logcapture
    from nagasim.agent_tools import core, runs
    from nagasim.core.document import ModelDocument
    from nagasim.core.problems import problem
    doc = ModelDocument(_model())
    short = problem("W_SD_RK4_BUS", "flow f reads a bus", "/flows/0")
    long = problem("W_UNREACHABLE", "block y " + "z" * 400, "/blocks/0")
    monkeypatch.setattr(runs, "_problems", lambda _doc: [short, long])
    core._tell(doc, [short.as_dict(), long.as_dict()])
    with logcapture.capture() as cap:
        logging.getLogger("nagasim.zz").warning("W_SD_RK4_BUS: flow f reads a bus")
        logging.getLogger("nagasim.zz").warning("warning: " + long.message)
        logging.getLogger("nagasim.zz").warning("zz other")
        runs._drop_repeated_problems(doc)
        assert [e["message"] for e in cap.entries()] == ["zz other"]


def test_a_fixed_problem_is_forgotten_so_its_return_is_logged_again(tmp_path):
    """Final review M1: the told set keeps only messages the model still has, so a problem that
    is fixed and later comes back reaches the run log again."""
    from nagasim.agent_tools.core import told_messages
    T.use_workspace(T.Workspace(tmp_path))
    T.call("write_model", name="w", layout=_model())
    doc = T.workspace().models["w"]
    told_messages(doc).add("an old message the model no longer has")
    T.call("run_model", model="w", run_length=20)
    assert "an old message the model no longer has" not in told_messages(doc)
    assert any("x is unreachable" in m for m in told_messages(doc))
