"""W_LAYOUT_OVERLAP (D1903): things on the process canvas keep 20 units apart, checked only where
a layout is made or published (D1905); auto-layout clears what it is responsible for (D1902)."""
from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

import pytest

from nagasim.core import layout_checks, layout_tools
from nagasim.core.document import ModelDocument
from nagasim.core.layout_checks import overlap_problems

MODELS = sorted((Path(__file__).resolve().parent.parent / "nagasim" / "models").glob("*.json"))
CODE = "W_LAYOUT_OVERLAP"


def _layout(blocks=(), annotations=(), **more) -> dict:
    return {"blocks": [{"name": n, "type": t, "params": {}, **({"position": list(p)} if p else {})}
                       for n, t, p in blocks],
            "links": [], "annotations": list(annotations), **more}


def _frame(fid, x, y, w, h, title=""):
    return {"id": fid, "kind": "frame", "rect": [x, y, w, h], "title": title}


def _note(nid, x, y, text="note", size=11):
    return {"id": nid, "kind": "text", "text": text, "position": [x, y], "font_size": size}


def _codes(layout):
    return [p for p in overlap_problems(layout) if p.code == CODE]


# Two PROCESS blocks named a and b are 120 x 60: centres 139 apart leave 19, 140 leave 20.
def test_two_blocks_19_apart_warn_and_20_apart_do_not():
    close = _codes(_layout([("a", "PROCESS", (100, 100)), ("b", "PROCESS", (239, 100))]))
    assert len(close) == 1 and close[0].block in ("a", "b")
    assert "block a" in close[0].message and "block b" in close[0].message
    assert close[0].severity == "warning" and close[0].fields["gap"] == 19
    assert not _codes(_layout([("a", "PROCESS", (100, 100)), ("b", "PROCESS", (240, 100))]))


@pytest.mark.parametrize("x", [0, 79, 279])   # straddling, 19 inside, 19 outside
def test_block_crossing_or_hugging_a_frame_edge_warns(x):
    found = _codes(_layout([("a", "PROCESS", (x, 200))], [_frame("frame_1", 0, 0, 200, 400)]))
    assert len(found) == 1 and found[0].block == "a" and "frame frame_1" in found[0].message


def test_block_20_inside_a_frame_is_fine():
    assert not _codes(_layout([("a", "PROCESS", (80, 200))], [_frame("frame_1", 0, 0, 400, 400)]))


def test_block_under_a_frame_title_warns():
    layout = _layout([("a", "PROCESS", (80, 50))], [_frame("frame_1", 0, 0, 400, 400, "Machining")])
    found = _codes(layout)
    assert len(found) == 1 and "the title of frame 'Machining'" in found[0].message
    layout["blocks"][0]["position"] = [80, 70]
    assert not _codes(layout)


def test_note_in_a_frames_corner_is_fine():
    # sd_sir's shape: an untitled frame headed by a note 15 in and 3 down from its corner
    assert not _codes(_layout([], [_frame("frame_1", -120, -80, 450, 260),
                                   _note("text_3", -105, -77, "Model")]))


def test_note_10_outside_a_frame_warns():
    found = _codes(_layout([], [_frame("frame_1", 0, 0, 200, 200), _note("text_1", 210, 50)]))
    assert len(found) == 1 and found[0].block is None and found[0].path == "/annotations/1"


def test_nested_frames_warn():
    found = _codes(_layout([], [_frame("frame_1", 0, 0, 400, 400), _frame("frame_2", 100, 100, 100, 100)]))
    assert [p.fields["case"] for p in found] == ["nested"]
    assert found[0].hint == "frames do not nest: move the inner frame out"


def test_a_title_wider_than_its_frame_warns_against_the_next_frame():
    long = _frame("frame_1", 100, 100, 40, 100, "A title far wider than its frame")
    found = _codes(_layout([], [long, _frame("frame_2", 170, 100, 100, 100)]))
    assert [(p.fields["a"], p.fields["b"]) for p in found] == [
        ("the title of frame 'A title far wider than its frame'", "frame frame_2")]
    assert not _codes(_layout([], [long]))


def test_blocks_without_position_are_skipped():
    assert not _codes(_layout([("a", "PROCESS", None), ("b", "PROCESS", None), ("c", "PROCESS", None)]))


def test_blocks_stacked_at_the_origin_are_unplaced_and_skipped():
    assert not _codes(_layout([("a", "PROCESS", (0, 0)), ("b", "PROCESS", (0.0, 0.0)),
                               ("c", "PROCESS", (300, 0))]))
    assert _codes(_layout([("a", "PROCESS", (0, 20)), ("b", "PROCESS", (0, 20))]))


def test_one_block_at_the_origin_is_placed():
    """Auto-layout starts at the origin: discover's first block sits there."""
    assert _codes(_layout([("a", "PROCESS", (0, 0)), ("b", "PROCESS", (100, 0))]))


def test_annotations_only_in_3d_are_skipped():
    note = _note("text_1", 100, 100)
    note.pop("position")
    note["place_3d"] = {"position": [100, 100]}
    assert not _codes(_layout([("a", "PROCESS", (100, 100))], [note]))


def test_a_submodel_definitions_canvas_is_not_checked():
    inner = {"blocks": [{"name": "x", "type": "PROCESS", "params": {}, "position": [100, 100]},
                        {"name": "y", "type": "PROCESS", "params": {}, "position": [100, 100]}],
             "links": [], "annotations": []}
    layout = _layout([("a", "PROCESS", (100, 100))], submodels={"Cell": inner})
    assert not _codes(layout)


def test_more_than_20_pairs_lists_20_and_a_count():
    layout = _layout([(f"b{i}", "PROCESS", (100, 100)) for i in range(8)])     # 28 pairs on one spot
    found = _codes(layout)
    assert len(found) == 21 and found[-1].fields == {"case": "more", "count": 8}


def test_a_2000_block_grid_20_apart_is_clean():
    blocks = [(f"b{i}", "PROCESS", (140 * (i % 50), 80 * (i // 50))) for i in range(2000)]
    started = time.perf_counter()
    assert not _codes(_layout(blocks))
    assert time.perf_counter() - started < 30      # functional: an all-pairs test takes minutes


def test_strict_checks_leaves_it_a_warning():
    base = json.loads((MODELS[0].parent / "single_server.json").read_text(encoding="utf-8"))
    base["simulation"]["strict_checks"] = True
    base["blocks"][1]["position"] = list(base["blocks"][0]["position"])
    found = _codes(base)
    assert found and {p.severity for p in found} == {"warning"}


def test_check_layout_and_validate_layout_report_it_plain_validate_does_not(tmp_path, capsys):
    """Coordinator ruling: a cosmetic warning on every load or run is noise; the check runs where
    a layout is made or published."""
    from nagasim import agent_tools as T
    from nagasim import cli
    base = json.loads((MODELS[0].parent / "single_server.json").read_text(encoding="utf-8"))
    base["blocks"][1]["position"] = list(base["blocks"][0]["position"])
    path = tmp_path / "stacked.json"
    path.write_text(json.dumps(base), encoding="utf-8")
    cli.main(["validate", str(path)])
    assert CODE not in capsys.readouterr().out
    cli.main(["validate", str(path), "--layout"])
    assert CODE in capsys.readouterr().out
    T.use_workspace(T.Workspace(tmp_path))
    T.call("new_model", name="m")
    for name in ("a", "b"):
        T.call("add_block", model="m", type="DELAY", name=name, position=[100.0, 100.0])
    out = T.call("check_layout", model="m")
    assert not out["ok"] and [p["code"] for p in out["problems"]] == [CODE]
    assert out["lines"] == ["block a is too close to block b"]


# The bundled models that still warn (cleanup is a follow-up; six need a re-layout the owner
# approves). The list only shrinks: a model that is clean must stay clean.
STILL_WARN = {
    "abm_wolf_sheep", "agents_sir_agents", "berth_shore_power", "ed_bedside_scan", "ed_game",
    "ed_pathway", "gse_electrification", "hold_signal_flow", "line_with_buffers",
    "lost_sales_policy", "palletizing_line", "priority_rework", "sd_bass_diffusion", "sd_sir",
    "sd_supply_game", "terminal_electrification", "terminal_quay_to_yard", "turnaround_workload",
    "warehouse_library"}


def test_bundled_models_that_warn_only_shrink():
    dirty = {m.stem for m in MODELS if _codes(json.loads(m.read_text(encoding="utf-8")))}
    assert dirty <= STILL_WARN, sorted(dirty - STILL_WARN)
    # The public export strips the models' artwork, which the layout sizes read, so a model that
    # warns here may be clean there (line_with_buffers): the shrink rule is checked in the full tree.
    if importlib.util.find_spec("product") is not None:
        assert not STILL_WARN - dirty, f"clean now, drop them: {sorted(STILL_WARN - dirty)}"


def _hard_pairs(doc):
    """The pairs auto-layout answers for: both things blocks, frames or titles ("the title of")."""
    hard = ("block", "frame", "the")
    return [p.message for p in overlap_problems(doc.to_layout())
            if p.fields.get("case") != "more"
            and p.fields["a"].split()[0] in hard and p.fields["b"].split()[0] in hard]


def _built_model() -> ModelDocument:
    blocks, links, ann = [], [], []
    for f in range(3):
        ann.append(_frame(f"frame_{f + 1}", 300 * f, 0, 200, 200, f"Area {f + 1}"))
        names = [f"area_{f}_station_with_a_long_name_{i:02d}" for i in range(13)]
        for i, n in enumerate(names):
            blocks.append({"name": n, "type": "PROCESS", "params": {}, "position": [300 * f + 50 + i, 50]})
        links += [{"source": a, "target": b} for a, b in zip(names, names[1:])]
    blocks.append({"name": "router", "type": "DECIDE", "params": {}, "position": [5000, 5000]})
    for i in range(8):
        blocks.append({"name": f"out_{i}", "type": "DISPOSE", "params": {}, "position": [5000, 5000]})
        links.append({"source": "router", "target": f"out_{i}"})
    return ModelDocument({"blocks": blocks, "links": links, "annotations": ann})


@pytest.mark.slow           # arranges every bundled model (several seconds)
@pytest.mark.parametrize("name", ["built"] + [m.stem for m in MODELS])
def test_arrange_then_check_has_no_block_or_frame_pair(name):
    doc = _built_model() if name == "built" else ModelDocument.load(MODELS[0].parent / f"{name}.json")
    layout_tools.apply_arrangement(doc, layout_tools.arrange(doc))
    assert not _hard_pairs(doc)


# -- where models are made, the warnings left are printed (D1905) --------------------------------
def _stack(layout: dict) -> dict:
    """*layout* with its second block put 30 units right of its first (overlapping it; not
    both at the origin, which reads as unplaced)."""
    layout = json.loads(json.dumps(layout))
    x, y = layout["blocks"][0]["position"][:2]
    layout["blocks"][1]["position"] = [x + 30, y]
    return layout


def test_generate_prints_layout_warnings_on_stderr(monkeypatch, capsys):
    from nagasim import tablegen
    base = json.loads((MODELS[0].parent / "single_server.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(tablegen, "generate", lambda source: _stack(base))
    assert tablegen.main(["tables.xlsx"]) == 0
    out, err = capsys.readouterr()
    json.loads(out)                                     # stdout stays the model
    assert CODE in err and layout_checks.GUIDELINE[2] in err


def test_discover_prints_layout_warnings(monkeypatch, capsys, tmp_path):
    from nagasim import discover as d
    real = d.discover
    monkeypatch.setattr(d, "discover", lambda *a, **k: (lambda lr: (_stack(lr[0]), lr[1]))(real(*a, **k)))
    d.main(["job_shop_log", "-o", str(tmp_path / "m.json")])
    err = capsys.readouterr().err
    assert CODE in err and layout_checks.GUIDELINE[0] in err


@pytest.mark.slow           # two runs that each write a player page
def test_player_export_prints_layout_warnings(monkeypatch, tmp_path, capsys):
    from nagasim import api, experiments
    base = json.loads((MODELS[0].parent / "single_server.json").read_text(encoding="utf-8"))
    path = tmp_path / "stacked.json"
    path.write_text(json.dumps(_stack(base)), encoding="utf-8")
    run = ["--replications", "1", "--run-length", "20", "--warmup", "0"]
    assert api.main([str(path), *run, "--player", str(tmp_path / "p.html")]) == 0
    out = capsys.readouterr().out
    assert "closer than 20 units (W_LAYOUT_OVERLAP)" in out and layout_checks.GUIDELINE[2] in out
    assert experiments.main([str(path), *run, "--player", str(tmp_path / "s.html")]) == 0
    out = capsys.readouterr().out
    assert "closer than 20 units (W_LAYOUT_OVERLAP)" in out and layout_checks.GUIDELINE[2] in out


def test_a_clean_model_prints_nothing_more(monkeypatch, capsys):
    from nagasim import tablegen
    base = json.loads((MODELS[0].parent / "single_server.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(tablegen, "generate", lambda source: base)
    assert tablegen.main(["tables.xlsx"]) == 0
    assert capsys.readouterr().err == ""
    assert layout_checks.report_lines(base) == []
