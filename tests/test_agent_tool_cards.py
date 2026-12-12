"""D1885: the chart card tools: `set_view(charts=...)`, `list_chart_cards`, `view_chart`."""
import json
from pathlib import Path

import pytest

import nagasim
from nagasim import agent_tools as T

SIR = Path(nagasim.__file__).parent / "models" / "sd_sir.json"
SUSCEPTIBLE = {"source": "sd", "series": ["level/SD Susceptible"]}


@pytest.fixture
def ws(tmp_path):
    # The template carries its own cards (D1884); these tests start from a model with none saved.
    layout = json.loads(SIR.read_text(encoding="utf-8"))
    layout.get("view", {}).pop("charts", None)
    (tmp_path / SIR.name).write_text(json.dumps(layout), encoding="utf-8")
    workspace = T.use_workspace(T.Workspace(tmp_path))
    assert "error" not in T.call("open_model", path=str(tmp_path / SIR.name), name="m")
    return workspace


def _run():
    assert "error" not in T.call("run_model", model="m", replications=1)


def test_list_chart_cards_on_an_sd_template(ws):
    out = T.call("list_chart_cards", model="m")
    assert out["auto"] is True and out["stale"] == []
    assert [c["series"] for c in out["cards"]] == [
        ["level/SD Susceptible"], ["level/SD Infected"], ["level/SD Recovered"]]
    assert "run_model" in out["note"]       # no time series yet
    _run()
    out = T.call("list_chart_cards", model="m")
    assert any(c["source"] == "timeseries" for c in out["pinnable"])
    assert out["note"] == ""


def test_set_view_pins_and_undo_removes(ws):
    out = T.call("set_view", model="m", charts=[SUSCEPTIBLE])
    assert "error" not in out and len(out["view"]["charts"]) == 1
    listed = T.call("list_chart_cards", model="m")
    assert listed["auto"] is False and [c["series"] for c in listed["cards"]] == [SUSCEPTIBLE["series"]]
    T.call("undo", model="m")
    assert T.call("list_chart_cards", model="m")["auto"] is True
    T.call("set_view", model="m", charts=[SUSCEPTIBLE])
    T.call("set_view", model="m", charts=[])
    cleared = T.call("list_chart_cards", model="m")
    assert cleared["auto"] is False and cleared["cards"] == []


@pytest.mark.parametrize("card", [
    {"source": "nonsense", "series": []},
    {"source": "sd", "series": ["level/Nope"]},
    {"source": "agents", "series": ["Nobody"]},
    {"source": "dashboard", "series": ["No widget"]},
])
def test_set_view_refuses_a_bad_card(ws, card):
    before, steps = ws.document("m").view, len(ws.document("m")._undo_stack)
    err = T.call("set_view", model="m", charts=[card])["error"]
    assert err["code"] == "E_VIEW" and "list_chart_cards" in err["hint"]
    assert ws.document("m").view == before
    assert len(ws.document("m")._undo_stack) == steps      # refused before any undo step


def test_view_chart_text_at_t(ws):
    _run()
    T.call("set_view", model="m", charts=[{"source": "sd", "series": [
        "level/SD Susceptible", "level/SD Infected"]}])
    out = T.call("view_chart", model="m", card=0, t=10)
    assert out["format"] == "text" and out["t"] == 10
    assert "SD Susceptible: " in out["text"] and "SD Infected: " in out["text"]
    svg = T.call("view_chart", model="m", card=SUSCEPTIBLE, format="svg", t=10)
    assert svg["svg"].startswith("<svg")
    late = T.call("view_chart", model="m", card=0, t=1e12)
    assert late["t"] == late["end"] < 1e12


def test_view_chart_needs_results(ws):
    err = T.call("view_chart", model="m", card=SUSCEPTIBLE)["error"]
    assert err["code"] == "E_NO_RESULTS" and "run_model first" in err["hint"]


def test_view_chart_material_flow_needs_a_trace(ws):
    _run()
    out = T.call("view_chart", model="m", card={"source": "material_flow", "series": []})
    assert "recorded trace" in out["text"]


def test_stale_card_is_reported(ws):
    T.call("set_view", model="m", charts=[SUSCEPTIBLE])
    assert T.call("list_chart_cards", model="m")["stale"] == []
    ws.document("m").set_chart_cards([SUSCEPTIBLE, {"source": "sd", "series": ["level/Gone"]}])
    assert T.call("list_chart_cards", model="m")["stale"] == [1]
