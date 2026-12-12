"""chartcards: what can be pinned, the defaults, a card's data and its drawing at a time (D1881)."""
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from nagasim import svgcharts
from nagasim.chartcards import (FlowTally, agent_series, card_data, card_svg, card_text,
                                card_title, default_cards, first_run, flow_rows, flow_subtitle,
                                pinnable, split_at, stale)
from nagasim.core.schema.shape import checked_chart_cards

BEFORE = Path(__file__).parent / "data" / "svgcharts_before_replay.json"


def _samples() -> dict:
    """The old-argument calls the byte-identity file was made from (before the replay arguments)."""
    s = svgcharts
    return {
        "line": s.line_chart("T", [0, 1, 2, 3], {"a": [1, 3, 2, 5], "b": [2, 2, 4, 1]}, "Time", "Y"),
        "line_band": s.line_chart("T", [0, 1, 2, 3], {"a": [1, 3, 2, 5]}, "Time", "Y",
                                  band=([0, 2, 1, 4], [2, 4, 3, 6]), markers=[1.5]),
        "gantt": s.gantt([{"Resource": "M1", "Order": "o1", "Start": 0, "End": 4},
                          {"Resource": "M2", "Order": "o2", "Start": 2, "End": 9}]),
        "gantt_order": s.gantt([{"Resource": "M1", "Order": "o1", "Start": 0, "End": 4}],
                               by="order", title="X"),
        "sankey": s.sankey([("A", "B", 5), ("B", "C", 3), ("A", "C", 2)]),
    }


def _results() -> dict:
    ts = pd.DataFrame({
        "Run": [1] * 5 + [2] * 5,
        "Time": [0, 2.5, 5, 7.5, 10] * 2,
        "Series": ["level/X"] * 10,
        "Value": [0, 25, 50, 75, 100, 10, 35, 60, 85, 110],
        "Warmup": [False] * 10})
    mean = pd.DataFrame({"Series": ["level/X"] * 5, "Time": [0, 2.5, 5, 7.5, 10],
                         "Mean": [5, 30, 55, 80, 105], "LB": [0, 25, 50, 75, 100],
                         "UB": [10, 35, 60, 85, 110], "N": [2] * 5})
    return {"timeseries": ts, "timeseries_mean": mean}


def _card(source="timeseries", series=("level/X",)):
    return {"source": source, "series": list(series)}


def test_split_at_interpolates():
    assert split_at([0, 10], [0, 100], 2.5) == ([0, 2.5], [0, 25.0], [2.5, 10], [25.0, 100])


def test_card_data_follows_the_first_run():
    data = card_data(_card(), _results())
    xs, ys = data["lines"]["level/X"]
    assert ys[0] == 0 and ys[-1] == 100      # run 1; the mean (5, 105) and run 2 (10, 110) differ
    assert data["kind"] == "lines" and data["truncated_at"] is None
    assert set(data["faint"]) == {"level/X (band)", "level/X (mean)"}
    xs_m, lo, hi = data["faint"]["level/X (mean)"]
    assert lo == hi == [5, 30, 55, 80, 105]


def test_sd_card_has_no_faint_mean():
    assert card_data(_card("sd"), _results())["faint"] == {}


def test_flow_rows_up_to_t():
    ev = [SimpleNamespace(kind="entity_moved", t=t, block="A", target="B") for t in (1, 2, 5)]
    ev.append(SimpleNamespace(kind="entity_arrived", t=1, block="A", target=None))
    assert flow_rows(ev, 2) == [("A", "B", 2)]
    assert flow_rows(ev, 0.5) == []



def test_flow_rows_skip_a_move_inside_one_block():
    """A move from a block to itself, or with no target, is no flow between blocks (the
    rule `Timeline` keeps a move by); the raw trace names blocks by path."""
    ev = [SimpleNamespace(kind="entity_moved", t=1, block="cell/a", target="cell/a"),
          SimpleNamespace(kind="entity_moved", t=1, block="cell/a", target=""),
          SimpleNamespace(kind="entity_moved", t=1, block="A", target="cell/a")]
    assert flow_rows(ev, 2) == [("A", "cell/a", 1)]


def test_flow_tally_matches_flow_rows_after_any_seek():
    ev = [SimpleNamespace(kind="entity_moved", t=t, block="A", target="BC"[t % 2])
          for t in range(0, 100, 3)]
    tally = FlowTally(ev)
    for t in (50, 10, 80, 80, 0, 200):
        assert tally.at(t) == flow_rows(ev, t), t


def test_flow_subtitle():
    assert flow_subtitle(None) == "replayed run, from time 0"
    assert flow_subtitle(1200) == "replayed run, from time 0 (trace cut at 1,200)"

def test_material_flow_card_data_and_subtitle():
    ev = [SimpleNamespace(kind="entity_moved", t=t, block="A", target="B") for t in (1, 2, 5)]
    data = card_data(_card("material_flow", ()), {}, ev, t_end=1200)
    assert data["kind"] == "sankey" and data["rows"] == [("A", "B", 3)]
    svg = card_svg(_card("material_flow", ()), {}, 2, ev, t_end=1200)
    assert "replayed run, from time 0 (trace cut at 1,200)" in svg
    assert "A -&gt; B: 2" in svg


def test_agents_card_reads_states():
    ts = pd.DataFrame({"Run": [1, 1, 1, 1], "Time": [0, 1, 0, 1],
                       "Series": ["agents/P/S", "agents/P/S", "agents/P/I", "agents/Q/I"],
                       "Value": [9, 8, 1, 2], "Warmup": [False] * 4})
    lines = card_data(_card("agents", ["P"]), {"timeseries": ts})["lines"]
    assert set(lines) == {"S", "I"} and lines["S"] == ([0.0, 1.0], [9.0, 8.0])



def test_agents_card_reads_a_population_inside_a_submodel_instance():
    """agents_sir_agents records `agents/sir_agents_1/SIR People/I`; the layout names the
    population `SIR People`, as the default card does."""
    ts = pd.DataFrame({"Run": [1, 1], "Time": [0, 0],
                       "Series": ["agents/sir_1/P/S", "agents/sir_1/P/I"],
                       "Value": [9, 1], "Warmup": [False] * 2})
    assert set(card_data(_card("agents", ["P"]), {"timeseries": ts})["lines"]) == {"S", "I"}

def test_dashboard_card_reads_the_widget():
    dash = pd.DataFrame({"Run": [3, 3, 4], "Time": [0, 1, 0], "Widget": ["w", "w", "w"],
                         "Series": ["a", "a", "a"], "Value": [1, 2, 9], "Warmup": [False] * 3})
    data = card_data(_card("dashboard", ["w"]), {"dashboard": dash})
    assert data["kind"] == "widget" and data["lines"] == {"a": ([0.0, 1.0], [1.0, 2.0])}


def _layout(**kw):
    return dict(kw)


def _sd(n):
    return {"levels": [{"name": f"L{i}"} for i in range(n)]}


def test_defaults():
    four = default_cards(_sd(4), None)
    assert [c["series"] for c in four] == [["level/L0"], ["level/L1"], ["level/L2"]]
    assert [c["offset"] for c in four] == [[16, 16], [16, 204], [16, 392]]
    assert checked_chart_cards(four)       # a default card is a valid pinned card

    ag = {"populations": [{"name": "P"}]}
    assert [(c["source"], c["series"]) for c in default_cards(ag, None)] == [("agents", ["P"])]

    both = {**_sd(4), **ag}
    assert [(c["source"], c["series"]) for c in default_cards(both, None)] == [
        ("sd", ["level/L0"]), ("sd", ["level/L1"]), ("agents", ["P"])]

    process = {**_sd(2), "blocks": [{"name": "src", "type": "ARRIVAL"}]}
    assert default_cards(process, None) == []
    assert default_cards({"auxiliaries": [{"name": "a"}]}, None) == []


def test_pinnable_lists_each_source():
    layout = {**_sd(1), "auxiliaries": [{"name": "k"}], "populations": [{"name": "P"}],
              "dashboard": {"widgets": [{"name": "w", "kind": "line"}]},
              "blocks": [{"name": "src", "type": "ARRIVAL"}]}
    results = {**_results(), "schedule_log": pd.DataFrame(
        {"Run": [1], "Resource": ["M"], "Order": ["o"], "Start": [0.0], "End": [1.0]})}
    cards = pinnable(layout, results)
    assert [(c["source"], c["series"]) for c in cards] == [
        ("sd", ["level/L0"]), ("sd", ["aux/k"]), ("agents", ["P"]), ("dashboard", ["w"]),
        ("schedule", []), ("material_flow", [])]   # level/X is listed once, as its sd card
    assert all(c["title"] and c["corner"] == "top_right" for c in cards)
    assert [c["source"] for c in pinnable(layout, None)] == [
        "sd", "sd", "agents", "dashboard", "material_flow"]
    assert checked_chart_cards(cards)       # the title is accepted and dropped


def test_stale_cards():
    layout = _sd(2)
    cards = [_card("sd", ["level/L0"]), _card("sd", ["level/Old"]), _card("timeseries", ["nope"])]
    assert stale(layout, None, cards) == [1]
    assert stale(layout, _results(), cards) == [1, 2]
    assert stale(layout, None, [_card("agents", ["P"]), _card("dashboard", ["w"])]) == [0, 1]


def test_svg_without_upto_is_unchanged():
    before = json.loads(BEFORE.read_text(encoding="utf-8"))
    assert _samples() == before


def test_svg_upto_draws_gray_after_t():
    palette = svgcharts.ChartPalette(muted="#123456", text="#654321")
    svg = card_svg(_card(), _results(), t=5, palette=palette)
    assert 'stroke="#123456"' in svg                # the part after t
    line = re.search(r'<line x1="([\d.]+)" y1="[\d.]+" x2="\1" y2="[\d.]+" stroke="#654321" '
                     r'stroke-opacity="0.6"', svg)
    assert line, "time line"
    # x of 5 is the middle of the 0..10 axis: (68 + 440) / 2
    assert abs(float(line.group(1)) - 254.0) < 0.1
    whole = card_svg(_card(), _results(), t=None, palette=palette)
    assert "stroke-opacity=\"0.6\"" not in whole.replace('stroke-opacity="0.8"', "")


def test_gantt_upto_splits_a_running_bar():
    rows = [{"Resource": "M", "Order": "o", "Start": 0.0, "End": 10.0}]
    svg = svgcharts.gantt(rows, upto=5, palette=svgcharts.ChartPalette(muted="#abcdef"))
    assert svg.count("<rect") == 2 and 'fill="#abcdef"' in svg


def test_card_text_reads_values_at_t():
    text = card_text(_card(), _results(), t=2.5)
    assert text.startswith("level/X: 25 at 2.5 (0 .. 100 over the run; ")
    assert "rising" in text
    assert "falling" in card_text(_card("sd", ["level/X"]), {"timeseries": _results()["timeseries"]
                                                             .assign(Value=lambda d: -d["Value"])},
                                  t=5)


def test_card_text_gantt_and_sankey():
    log = pd.DataFrame({"Run": [1, 1], "Resource": ["M", "M"], "Order": ["a", "b"],
                        "Start": [0.0, 5.0], "End": [4.0, 9.0]})
    text = card_text(_card("schedule", ()), {"schedule_log": log}, t=6)
    assert text == "M: order b (5 .. 9)"
    ev = [SimpleNamespace(kind="entity_moved", t=1, block="A", target="B")]
    assert "A -> B: 1" in card_text(_card("material_flow", ()), {}, t=3, events=ev)


if __name__ == "__main__":     # regenerate the byte-identity file: run it BEFORE touching svgcharts
    BEFORE.write_text(json.dumps(_samples(), indent=1), encoding="utf-8")


def test_card_title_one_rule_for_every_source():
    """Review M3: one title rule; a multi-series card is titled by its names joined."""
    assert card_title({"source": "timeseries", "series": ["a", "b"]}) == "a, b"
    assert card_title({"source": "sd", "series": ["level/Stock"]}) == "Stock"
    assert card_title({"source": "sd", "series": ["aux/Rate"]}) == "Rate (auxiliary)"
    assert card_title({"source": "agents", "series": ["people"]}) == "people over time"
    assert card_title({"source": "schedule", "series": []}) == "Schedule"
    assert card_title({"source": "sd", "series": ["level/Stock"], "title": "Mine"}) == "Mine"


def test_first_run_and_agent_series():
    frame = pd.DataFrame({"Run": [3, 2, 2], "Value": [1, 2, 3]})
    assert list(first_run(frame)["Value"]) == [2, 3]
    assert agent_series("agents/people/sick") == ("people", "sick")
    assert agent_series("agents/sir_1/people/sick") == ("people", "sick")
    assert agent_series("level/Stock") is None
