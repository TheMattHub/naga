"""The trust card's three uncertainties (Phase 12 C2, D739): run noise, input data, parameters."""
import json
from pathlib import Path

from nagasim import study, studybase, studypage, studywriteup, uncertainty
from nagasim.agent_tools import core

_OK = [{"name": "c", "verdict": "passed", "why": "", "kind": "law"}]
_INPUT = {"tool": "input_uncertainty", "measure": "level", "resamples_used": 40, "replications": 5,
          "kpis": [{"kpi": "system/Avg WIP", "mean": 2.0, "input_interval": [1.5, 2.6], "input_share": 0.62}]}
_ABC = {"tool": "calibrate", "method": "abc", "samples": 200, "accepted": 12, "abc_tolerance": 0.3}


def _study(tmp_path, asked=None):
    folder = tmp_path / "s"
    st = study.create(folder, "Is one server enough?")
    study.record_step(folder, st, {"blocks": [{"name": "a", "type": "Delay"}], "links": []},
                      {"system": {"Throughput": {"mean": 7.0}}}, _OK, "first", None)
    if asked is not None:
        vid = st["versions"][-1]["id"]
        (folder / "versions" / vid / "asked.json").write_text(json.dumps(asked), encoding="utf-8")
    return folder, st


def test_texts_say_not_measured_and_carry_their_basis():
    assert uncertainty.trust_texts(None) == {"input": "not measured", "params": "not measured"}
    both = uncertainty.trust_texts([_INPUT, _ABC, {"tool": "calibrate", "method": "grid"}])
    assert "40 resamples x 5 replications" in both["input"] and "62%" in both["input"]
    assert both["params"] == "12 of 200 samples accepted, tolerance 0.3"


def test_the_player_card_carries_both_texts_and_never_a_sum():
    from test_player import split
    from test_tape import recorded
    from nagasim import api, player
    from nagasim.experiments import BASELINE

    layout, recorder = recorded("single_server.json")
    results = api.run_model(layout, replications=2, run_length=200, warmup=0)
    _b, data = split(player.build_player(layout, {BASELINE: recorder}, results=results, asked=[_INPUT, _ABC]))
    card = data["trust"][BASELINE]
    assert card["input_text"].startswith("level, 40 resamples") and card["params_text"].startswith("12 of 200")
    _b, data = split(player.build_player(layout, {BASELINE: recorder}, results=results))
    assert data["trust"][BASELINE]["input_text"] == data["trust"][BASELINE]["params_text"] == "not measured"


def test_the_control_room_shows_three_rows_and_an_old_folder_renders(tmp_path):
    folder, st = _study(tmp_path)           # no asked.json at all
    rows = studybase.trust_rows(folder, st, {})
    assert [r[0] for r in rows] == ["Run noise", "Input data", "Parameters", "Where values come from"]
    assert rows[1][1] == rows[2][1] == "not measured"
    assert rows[3][1] == "not marked"            # D2111: never "0 assumed"
    assert 'id="trust"' in studypage.render(folder, st)

    folder2, st2 = _study(tmp_path / "b", [dict(_INPUT, kpis=[dict(_INPUT["kpis"][0], kpi="a<b>&")]), _ABC])
    page = studypage.render(folder2, st2)
    assert "a&lt;b&gt;&amp;" in page and "a<b>" not in page and "12 of 200 samples accepted" in page


def test_the_deck_facts_carry_the_same_rows(tmp_path):
    folder, st = _study(tmp_path, [_INPUT, _ABC])
    f = studywriteup.facts(folder, st)
    assert f["uncertainties"] == studybase.trust_rows(folder, st, {})
    titles = [t for t, _blocks in studywriteup._slide_list(f)]
    assert "Validation and precision" in titles
    assert ["table", ["Uncertainty", "Basis"], f["uncertainties"]] in dict(studywriteup._slide_list(f))[
        "Validation and precision"]


def test_a_fresh_process_reads_the_kept_answers_for_a_study_slot(tmp_path, monkeypatch):
    kept = {"load": None, "asked": None, "recorded": lambda ws, name: [_INPUT]}
    monkeypatch.setitem(core.SLOTS, "zz:", kept)
    assert core.recorded("zz:x") == [_INPUT]
    monkeypatch.setitem(core.SLOTS, "zz:", {"recorded": lambda ws, name: 1 / 0})
    assert core.recorded("zz:x") == []              # a slot that cannot read falls back to memory


# -- D2111: where the values come from, and the checks that could not run ---------------------
def _marked_layout():
    """single_server with its PROCESS marked assumed, its resource from data, and a service time
    the utilisation law cannot read (a SEIZE ... RELEASE pair would do the same)."""
    from pathlib import Path
    import nagasim
    layout = json.loads((Path(nagasim.__file__).parent / "models" / "single_server.json").read_text(encoding="utf-8"))
    process = next(b for b in layout["blocks"] if b["type"] == "PROCESS")
    process["meta"] = {"status": "assumed", "source": "client's internal sheet"}
    process["params"]["dist_params"] = {"rate": "1.25"}          # an expression, not a number
    layout["resources"][0]["meta"] = {"status": "data", "source": "MES export"}
    return layout


def test_marks_count_every_part_that_may_carry_one():
    from nagasim.core import meta
    layout = _marked_layout()
    assert meta.marks(layout) == {"data": 1, "uncertain": 0, "assumed": 1, "unmarked": 2}
    assert meta.marks({"blocks": [], "links": []}) == {"data": 0, "uncertain": 0, "assumed": 0, "unmarked": 0}
    assert studybase.marks_text(meta.marks(layout)) == "1 assumed, 1 from data, 2 not marked"
    assert studybase.marks_text({"data": 0, "uncertain": 0, "assumed": 0, "unmarked": 7}) == "not marked"
    assert [h[2] for h in meta.holders(layout)] == ["block process_1", "resource Server"]


def test_checks_that_could_not_run_are_named_and_never_warnings():
    from nagasim import api, laws
    layout = _marked_layout()
    results = api.run_model(layout, replications=2, run_length=300, warmup=50, seed=0)
    not_run: list = []
    found = laws.checks(layout, results, warmup=50, not_run=not_run)
    assert found == laws.checks(layout, results, warmup=50)          # listing changes no verdict
    names = [c["name"] for c in not_run]
    assert names == ["utilisation: Server", "flow conservation"]
    assert all(c["why"] for c in not_run)
    checks = results.checks()
    assert [c["name"] for c in checks.not_run] == names and checks.partial == ()
    assert checks.as_dict()["not_run"] == {"count": 2, "names": names}
    assert checks.not_run_line() == "2 check(s) not run: utilisation: Server; flow conservation"
    assert laws.summary(found, not_run)["not_run"]["count"] == 2 and "not_run" not in laws.summary(found)


def test_the_digest_cli_player_and_study_page_carry_them(tmp_path, capsys):
    from test_player import split
    from nagasim import api, player
    from nagasim.agent_tools import runs
    from nagasim.core.trace import TraceRecorder
    from nagasim.experiments import BASELINE

    layout = _marked_layout()
    recorder = TraceRecorder()
    results = api.run_model(layout, replications=1, run_length=200, warmup=0, seed=0, trace=recorder)
    assert runs._run_laws(layout, results, 0.0)["not_run"] == {"count": 1, "names": ["utilisation: Server"]}
    _b, data = split(player.build_player(layout, {BASELINE: recorder}, results=results))
    card = data["trust"][BASELINE]
    assert card["marks"] == {"data": 1, "uncertain": 0, "assumed": 1, "unmarked": 2}
    assert card["not_run"]["names"] == ["utilisation: Server"]
    assert "client's internal sheet" not in json.dumps(data["trust"])    # counts only (D1560)
    for lang in ("en", "it"):
        words = json.loads((Path(player.__file__).parent / "templates" / f"pagetext.{lang}.json").read_text(encoding="utf-8"))
        assert all(k in words for k in ("trust.not_run", "trust.not_run.which", "trust.marks",
                                        "trust.marks.assumed", "trust.not_marked"))

    path = tmp_path / "m.json"
    path.write_text(json.dumps(layout), encoding="utf-8")
    assert api.main([str(path), "--replications", "1", "--run-length", "200", "--warmup", "0"]) in (0, None)
    assert "NOTE 1 check(s) not run: utilisation: Server" in capsys.readouterr().out

    folder = tmp_path / "s"
    st = study.create(folder, "Is one server enough?")
    study.record_step(folder, st, layout, {"system": {"Throughput": {"mean": 7.0}},
                                           "laws": runs._run_laws(layout, results, 0.0)}, _OK, "first", None)
    rows = dict(studybase.trust_rows(folder, st, {st["versions"][-1]["id"]: json.loads(
        (folder / "versions" / st["versions"][-1]["id"] / "step.json").read_text(encoding="utf-8"))}))
    assert rows["Where values come from"] == "1 assumed, 1 from data, 2 not marked"
    assert rows["Checks that could not run"] == "1: utilisation: Server"
