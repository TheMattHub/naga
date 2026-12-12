"""Readable players Phase 1: the player's command-line options (D1888 `--max-events`, D1889
`naga scenarios --controllers`)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from nagasim import api, experiments
from nagasim.core import trace
from nagasim.core.trace import cap_for

MODELS = Path(api.__file__).parent / "models"
SERVER = str(MODELS / "single_server.json")
RUN = ["--replications", "1", "--run-length", "20", "--warmup", "0"]


class _Capturing(trace.TraceRecorder):
    caps: list = []

    def __init__(self, max_events=None):
        super().__init__(max_events)
        _Capturing.caps.append(self.max_events)


@pytest.fixture
def caps(monkeypatch):
    _Capturing.caps = []
    monkeypatch.setattr(api, "TraceRecorder", _Capturing)
    monkeypatch.setattr(trace, "TraceRecorder", _Capturing)
    return _Capturing.caps


def test_run_player_max_events_raises_the_cap(tmp_path, caps, capsys):
    out = tmp_path / "p.html"
    assert api.main([SERVER, *RUN, "--player", str(out), "--max-events", "300000"]) == 0
    assert caps == [cap_for(api.load_layout(SERVER), 300_000)] and out.exists()
    line = capsys.readouterr().out.splitlines()[-1]
    assert "events recorded" in line and "the whole run" in line and line.endswith(" MB")
    # Without the flag the recorder is today's.
    caps.clear()
    assert api.main([SERVER, *RUN, "--player", str(out)]) == 0
    assert caps == [trace.DEFAULT_MAX_EVENTS]


def test_a_recording_that_hits_the_cap_says_where_it_stopped(tmp_path, monkeypatch, capsys):
    """Review Focus 4: the console says the cap was reached and when; the page keeps its "cut"."""
    monkeypatch.setattr(trace, "MAX_EVENTS_RANGE", (10, 4_000_000))
    out = tmp_path / "p.html"
    assert api.main([SERVER, *RUN, "--player", str(out), "--max-events", "10"]) == 0
    line = capsys.readouterr().out.splitlines()[-1]
    assert "10 events recorded" in line and "the cap of 10 was reached at t = " in line
    assert '"truncated":true' in out.read_text(encoding="utf-8").replace(" ", "")


@pytest.mark.parametrize("value", ["100", "5000000", "many"])
def test_max_events_outside_the_range_is_refused(tmp_path, value, capsys):
    for main in (api.main, experiments.main):
        with pytest.raises(SystemExit) as exit_:
            main([SERVER, "--player", str(tmp_path / "p.html"), "--max-events", value])
        assert exit_.value.code == 2
        assert "250,000 to 4,000,000" in capsys.readouterr().err


def test_max_events_needs_a_player(capsys):
    assert api.main([SERVER, *RUN, "--max-events", "300000"]) == 2
    assert "--max-events" in capsys.readouterr().out


def test_scenarios_player_max_events(tmp_path, caps, monkeypatch, capsys):
    seen = []
    real = experiments.record_scenarios
    monkeypatch.setattr(experiments, "record_scenarios",
                        lambda *a, **k: seen.append(k.get("max_events")) or real(*a, **k))
    out = tmp_path / "p.html"
    assert experiments.main([SERVER, *RUN, "--player", str(out), "--max-events", "300000"]) == 0
    assert seen == [300_000] and caps == [cap_for(api.load_layout(SERVER), 300_000)] * len(caps) and caps
    assert capsys.readouterr().out.splitlines()[-1].endswith(" MB")
    caps.clear()
    assert experiments.main([SERVER, *RUN, "--player", str(out)]) == 0
    assert caps and set(caps) == {trace.DEFAULT_MAX_EVENTS}


# -- naga scenarios --controllers (D1889) ----------------------------------------------------------
POLICY = '''from nagasim.core.control import Controller

CALLS = []


class ToProcess(Controller):
    def decide(self, request):
        CALLS.append(request.block)
        return 1


CONTROLLERS = {"route": ToProcess()}
'''


def _policy_model() -> dict:
    """CREATE -> Policy-mode DECIDE `route` -> straight out (the fallback) or a 4-unit PROCESS
    (the controller's choice), with a second scenario."""
    def block(name, kind, x, **params):
        return {"name": name, "type": kind, "position": [x * 150, 0], "params": params}
    return {
        "blocks": [block("create_1", "CREATE", 0, distribution="Exponential", dist_params={"rate": 0.1}),
                   block("decide_1", "DECIDE", 1, mode="Policy", probs=[], conditions=[], policy="route",
                         observation=[], fallback="first", queue_exprs=[]),
                   block("out_a", "DISPOSE", 2),
                   block("process_1", "PROCESS", 3, distribution="Constant", dist_params={"value": 4.0},
                         resource_name="Server"),
                   block("out_b", "DISPOSE", 4)],
        "links": [{"source": "create_1", "target": "decide_1"}, {"source": "decide_1", "target": "out_a"},
                  {"source": "decide_1", "target": "process_1"}, {"source": "process_1", "target": "out_b"}],
        "resources": [{"name": "Server", "capacity": 1, "discipline": "FIFO"}],
        "scenarios": [{"name": "Slow", "overrides": [
            {"path": "blocks.process_1.params.dist_params.value", "value": 6.0}]}],
        "simulation": {"time_limit": 60, "replications": 1, "seed": 0}}


@pytest.fixture
def policy_module(tmp_path, monkeypatch):
    (tmp_path / "tiny_policy.py").write_text(POLICY, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    import tiny_policy
    yield tiny_policy
    import sys
    sys.modules.pop("tiny_policy", None)


def test_scenarios_take_controllers(tmp_path, policy_module, monkeypatch):
    """The controller drives both the study's runs and the recordings the page replays."""
    model = tmp_path / "m.json"
    model.write_text(json.dumps(_policy_model()), encoding="utf-8")
    recorded = []
    real = experiments.record_scenarios

    def record(*args, **kwargs):
        policy_module.CALLS.clear()
        out = real(*args, **kwargs)
        recorded.append(len(policy_module.CALLS))
        return out
    monkeypatch.setattr(experiments, "record_scenarios", record)
    real_study = experiments.run_scenarios
    studied = []

    def study(*args, **kwargs):
        policy_module.CALLS.clear()
        out = real_study(*args, **kwargs)
        studied.append(len(policy_module.CALLS))
        return out
    monkeypatch.setattr(experiments, "run_scenarios", study)
    out = tmp_path / "p.html"
    assert experiments.main([str(model), "--player", str(out), "--controllers", "tiny_policy"]) == 0
    assert studied[0] > 0 and recorded[0] > 0 and out.exists()
    page = out.read_text(encoding="utf-8")
    assert '"Slow"' in page and "out_b" in page


def test_scenarios_bad_controllers_message(tmp_path, capsys):
    """Review Focus 5: the message `naga run --controllers` gives, before any run."""
    model = tmp_path / "m.json"
    model.write_text(json.dumps(_policy_model()), encoding="utf-8")
    assert api.main([str(model), "--controllers", "no_such_module_here"]) == 2
    expected = capsys.readouterr().out.strip()
    assert expected.startswith("--controllers: module 'no_such_module_here' does not import")
    assert experiments.main([str(model), "--player", str(tmp_path / "p.html"),
                             "--controllers", "no_such_module_here"]) == 2
    assert capsys.readouterr().out.strip() == expected
    assert not (tmp_path / "p.html").exists()
