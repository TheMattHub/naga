"""The exporter contract (ROADMAP 2.4 C) and its `needs_trace` flag (PHASE7 7.7, D201):
an exporter drawn from the run's recorded trace says so, the command line records one
for it, and every other exporter is called exactly as before."""
from pathlib import Path

import pytest

from nagasim import api
from nagasim.core.trace import TraceRecorder
from nagasim.exporters import EXPORTER_REGISTRY, Exporter

MODEL = str(Path(__file__).resolve().parents[1] / "nagasim" / "models" / "single_server.json")
RUN = ["--replications", "2", "--run-length", "50", "--warmup", "0"]


@pytest.fixture
def seam(monkeypatch):
    """Two exporters registered for one test, and what each was called with. `tape` is
    drawn from the trace. `old` is a plugin written before the flag: its writer takes
    no keyword it does not know. `runs` is every `trace=` given to `api.run_model`."""
    seen = {"runs": []}

    def write_tape(results, path, *, layout=None, title=None, trace=None):
        seen["tape"] = trace
        if trace is None:
            raise ValueError("tape is drawn from a recorded trace")
        Path(path).write_text(str(len(trace.events)), encoding="utf-8")

    def write_old(results, path, *, layout=None, title=None):
        seen["old"] = title
        Path(path).write_text("old", encoding="utf-8")

    run_model = api.run_model

    def spy(*args, **kwargs):
        seen["runs"].append(kwargs.get("trace"))
        return run_model(*args, **kwargs)

    monkeypatch.setitem(EXPORTER_REGISTRY, "tape",
                        Exporter("tape", ".txt", write_tape, needs_trace=True))
    monkeypatch.setitem(EXPORTER_REGISTRY, "old", Exporter("old", ".txt", write_old))
    monkeypatch.setattr(api, "run_model", spy)
    return seen


def test_an_exporter_needs_no_trace_unless_it_says_so():
    assert Exporter("mine", ".txt", print).needs_trace is False     # a plugin's three fields
    assert not any(EXPORTER_REGISTRY[name].needs_trace for name in ("xlsx", "csv", "html", "json"))


def test_the_command_line_records_a_trace_only_for_an_exporter_that_needs_one(seam, tmp_path, capsys):
    old, tape = tmp_path / "old.txt", tmp_path / "tape.txt"
    assert api.main([MODEL, *RUN, "--export", f"old:{old}"]) == 0
    assert seam["runs"] == [None] and "tape" not in seam        # no recorder, no cost
    assert old.read_text(encoding="utf-8") == "old"

    assert api.main([MODEL, *RUN, "--export", f"tape:{tape}", "--export", f"old:{old}"]) == 0
    recorder = seam["runs"][-1]
    assert isinstance(recorder, TraceRecorder) and recorder.events
    assert seam["tape"] is recorder
    assert tape.read_text(encoding="utf-8") == str(len(recorder.events))
    assert seam["old"] == "single_server"       # called as before: a TypeError otherwise
    assert "tape written to" in capsys.readouterr().out


def test_the_recorded_trace_is_the_first_replication_whatever_the_workers(seam, tmp_path):
    """Review focus: with a process pool the recorder cannot come back from a child,
    so the first replication stays in this process; the file is the same either way."""
    one, two = tmp_path / "one.txt", tmp_path / "two.txt"
    assert api.main([MODEL, "--replications", "3", "--run-length", "50", "--warmup", "0",
                     "--export", f"tape:{one}"]) == 0
    assert api.main([MODEL, "--replications", "3", "--run-length", "50", "--warmup", "0", "--workers", "2",
                     "--export", f"tape:{two}"]) == 0
    assert one.read_text(encoding="utf-8") == two.read_text(encoding="utf-8") != "0"


def test_a_writer_that_needs_a_trace_says_so_without_one(seam, tmp_path):
    with pytest.raises(ValueError, match="drawn from a recorded trace"):
        api._run_export(f"tape:{tmp_path / 'none.txt'}", {}, MODEL, layout={})
    assert list(tmp_path.iterdir()) == []


def test_an_unknown_format_is_named_and_refused_before_the_run(seam, tmp_path, capsys):
    """S7-11: a mistyped format costs no run, and the exit code says so (it was found after the run, with exit 0)."""
    assert api.main([MODEL, *RUN, "--export", f"nope:{tmp_path / 'x'}"]) == 2
    assert seam["runs"] == []
    assert "'nope:" in capsys.readouterr().out and list(tmp_path.iterdir()) == []


# --- gltf is the engine's own exporter (phase 2, D2101) -------------------------------------------

LINE = str(Path(__file__).resolve().parents[1] / "nagasim" / "models" / "test_line.json")
GLTF_RUN = ["--replications", "1", "--run-length", "1200", "--warmup", "600"]   # test_line makes its first part by ~600 s


@pytest.fixture
def engine_alone(scene_provider_slot):
    """Every gltf CLI test under the null provider, the slot left as it was."""
    scene_provider_slot.set_provider(scene_provider_slot.NullProvider())


def _extras(path):
    import json
    import struct

    data = Path(path).read_bytes()
    doc = json.loads(data[20:20 + struct.unpack_from("<I", data, 12)[0]])
    return doc, doc["scenes"][0]["extras"]["nagasim"]


def test_gltf_is_an_engine_exporter():
    """In a process with no plugins and no product, `gltf` is in the registry, and importing the
    registry loads no scene module."""
    import subprocess
    import sys

    code = ("import sys\nfrom nagasim.exporters import EXPORTER_REGISTRY\n"
            "assert 'gltf' in EXPORTER_REGISTRY and EXPORTER_REGISTRY['gltf'].uses_trace\n"
            "assert not EXPORTER_REGISTRY['gltf'].needs_trace\n"
            "assert not [m for m in sys.modules if m.startswith('nagasim.scene')], 'scene loaded'\n"
            "assert 'product' not in sys.modules\n"
            "print('ok')")
    env = {**__import__("os").environ, "NAGASIM_NO_PLUGINS": "1"}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                          cwd=str(Path(__file__).resolve().parents[1]), timeout=120)
    assert done.stdout.strip() == "ok", done.stderr


@pytest.mark.slow       # over 3 s (final review M3)
def test_naga_run_export_gltf_writes_an_animated_file(engine_alone, tmp_path, capsys):
    out = tmp_path / "m.glb"
    assert api.main([LINE, *GLTF_RUN, "--export", f"gltf:{out}"]) == 0
    doc, extras = _extras(out)
    assert extras["format"] == "nagasim-scene/1" and len(doc["animations"]) == 1
    assert "gltf written to" in capsys.readouterr().out


def test_cli_window_reaches_the_gltf_writer(engine_alone, tmp_path):
    out = tmp_path / "w.glb"
    assert api.main([LINE, *GLTF_RUN, "--from", "1000", "--to", "1100", "--export", f"gltf:{out}"]) == 0
    clock = _extras(out)[1]["clock"]
    assert clock["start"] == 1000 and clock["end"] <= 1100
    # The window flags still need a player or a gltf export.
    assert api.main([LINE, *GLTF_RUN, "--from", "1000"]) == 2


def test_a_recording_that_ends_before_the_warmup_is_one_sentence(engine_alone, tmp_path, capsys):
    """test_line records nothing before ~600 s, so a 100 s run with a 50 s warm-up ends at 0."""
    out = tmp_path / "late.glb"
    assert api.main([LINE, "--replications", "1", "--run-length", "100", "--warmup", "50",
                     "--export", f"gltf:{out}"]) == 1
    said = capsys.readouterr().out.strip().splitlines()[-1]
    assert said.startswith("--export: The recording ends at") and "warm-up" in said
    assert "Traceback" not in said
    assert not out.exists()


@pytest.mark.slow       # over 3 s (final review M3)
def test_what_the_writer_cut_reaches_the_cli_log(engine_alone, tmp_path, monkeypatch, caplog):
    """The writer's own sentences ("scene alone", "cut to fit") are log lines when no notes list
    is passed, and the CLI shows log lines."""
    import logging

    from nagasim.scene import animated

    monkeypatch.setattr(animated, "MAX_EXPORT_BYTES", 1000)
    with caplog.at_level(logging.WARNING, logger="nagasim.scene.animated"):
        assert api.main([LINE, *GLTF_RUN, "--export", f"gltf:{tmp_path / 's.glb'}"]) == 0
    assert "so the file holds no motion" in caplog.text


def test_a_recording_cut_at_its_cap_is_named(engine_alone, tmp_path, caplog):
    """M2: a refusal names the cap and `--max-events`, and a file that ends where the recording
    stopped says so (a log line, which the CLI shows)."""
    import json
    import logging

    from nagasim.scene import scene_export

    layout = json.loads(Path(MODEL).read_text(encoding="utf-8"))
    recorded = {}
    for warm in (100.0, 0.0):
        recorder = TraceRecorder(40)
        api.run_single_simulation(layout, seed=0, run_len=1000.0, warmup=warm, subscribers=(recorder,))
        assert recorder.truncated and recorder.events[-1].t < 100.0
        recorded[warm] = recorder
    with pytest.raises(ValueError) as refused:
        scene_export.write_export(None, tmp_path / "late.glb", layout=layout, trace=recorded[100.0])
    said = str(refused.value)
    assert "warm-up" in said and "cap of 40 events" in said and "--max-events" in said
    early = {**layout, "simulation": {**layout["simulation"], "warmup": 0}}
    stop = recorded[0.0].events[-1].t
    for window in ((0.0, None), (stop / 3.0, None)):       # a start above 0 too
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="nagasim.scene.animated"):
            scene_export.write_export(None, tmp_path / "early.glb", layout=early, trace=recorded[0.0], window=window)
        ends = [r.getMessage() for r in caplog.records if "where the recording stopped" in r.getMessage()]
        assert len(ends) == 1 and "cap of 40 events" in ends[0] and "--max-events" in ends[0], caplog.text


def test_mcp_export_tool_still_offers_gltf():
    from nagasim.agent_tools import runs

    refused = runs.export(model="m", format="nope", path="x.glb")
    assert "gltf" in refused["error"]["hint"]
