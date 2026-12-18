"""Readable players Phase 1, Task 5 (D1900): a recording window on the same run, `--from T --to T2`.

The run goes to its end as always; the recorder keeps no event after T2; the tape spends all its
samples between T1 and T2, its first frame primed from the events before T1; what the scene derives
from all events is cut to the window, so the page's size follows the window.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from nagasim import api, experiments, player
from nagasim.core import trace
from nagasim.core.playback import Timeline
from nagasim.core.tape import TapeWriter, default_view
from nagasim.core.trace import TraceRecorder
from nagasim.experiments import BASELINE

MODELS = Path(api.__file__).parent / "models"
FLOOR = str(MODELS / "automation_floor.json")       # vehicles, so headings and moves are primed
SERVER = str(MODELS / "single_server.json")
TAPE = re.compile(r'<script type="application/json" id="tape">(.*?)</script>', re.S)


def _data(path) -> dict:
    return json.loads(TAPE.search(Path(path).read_text(encoding="utf-8")).group(1))


def _recorded(model: str, run_length: float, **recorder) -> TraceRecorder:
    rec = TraceRecorder(**recorder)
    api.run_model(model, replications=1, seed=0, warmup=0, run_length=run_length, trace=rec)
    return rec


def test_window_keeps_the_run_results(tmp_path, capsys):
    base = [SERVER, "--replications", "1", "--run-length", "200", "--warmup", "0", "--json"]
    assert api.main(base + ["--player", str(tmp_path / "a.html")]) == 0
    whole = json.loads(capsys.readouterr().out)
    assert api.main(base + ["--player", str(tmp_path / "b.html"), "--from", "50", "--to", "120"]) == 0
    windowed = json.loads(capsys.readouterr().out)
    assert windowed["kpis"] == whole["kpis"]


def test_no_event_after_until():
    rec = _recorded(SERVER, 200, until=80.0)
    assert rec.events and max(e.t for e in rec.events) <= 80.0 and not rec.truncated
    whole = _recorded(SERVER, 200)
    assert rec.events == [e for e in whole.events if e.t <= 80.0]


def test_window_frames_equal_the_full_runs_frames():
    """Each windowed frame is the full run's at the same t (the full run sampled on the same grid),
    the first one too: its moves, positions and vehicle headings come from the events before T1."""
    layout = api.load_layout(FLOOR)
    view = default_view(layout)
    full = _recorded(FLOOR, 3000, max_events=4_000_000)
    whole = TapeWriter(layout, view).run(full, 300, start=0.0, end=3000.0)       # a sample every 10
    # The window opens on a sample where something moves, so its first frame needs the events
    # before it; found from the run, because the moment moves whenever the model's rates change.
    k0 = next(k for k in range(100, 200) if whole["frames"][k].get("mv"))
    t0 = whole["t"][k0]
    window = _recorded(FLOOR, 3000, max_events=4_000_000, until=t0 + 1000.0)
    part = TapeWriter(layout, view).run(window, 100, start=t0, end=t0 + 1000.0)  # the same grid
    assert part["t"] == whole["t"][k0:k0 + 101] and part["window"] == [t0, t0 + 1000.0]
    assert any(f.get("veh") for f in part["frames"]) and part["frames"][0].get("mv")
    for k, frame in enumerate(part["frames"]):
        assert frame == whole["frames"][k0 + k], k
    # The writer's own frame at T1, asked with the step before it, is the same frame.
    writer = TapeWriter(layout, view)
    writer.run(full, 1)
    assert writer.frame(Timeline(full.events), t0, t0 - 10.0) == part["frames"][0]


def test_two_windows_of_equal_length_give_pages_of_similar_size(tmp_path):
    """The page follows the window, not the run before it (D1900): an early and a late window of
    the same length are within 20% of each other in size."""
    sizes = []
    for start in (500.0, 5000.0):
        out = tmp_path / f"w{int(start)}.html"
        assert api.main([FLOOR, "--replications", "1", "--run-length", "6000", "--warmup", "0",
                         "--player", str(out), "--from", str(start), "--to", str(start + 500)]) == 0
        sizes.append(out.stat().st_size)
    assert max(sizes) <= 1.2 * min(sizes), sizes


def test_what_the_scene_derives_is_cut_to_the_window(tmp_path):
    """The grouped loads' stays (built from every recorded event) hold only the ones the window
    overlaps, so a late window carries no more of them than an early one. The floor runs four
    AMRs here: at their true 80 m/min (#2255) its two cannot keep up, its queue grows all run,
    and a late window would hold more stays for that reason alone."""
    layout = api.load_layout(FLOOR)
    fleet = next(b for b in layout["blocks"] if b["name"] == "amr_fleet_1")
    fleet["params"]["arguments"]["vehicles"] = 4
    floor = tmp_path / "automation_floor.json"
    floor.write_text(json.dumps(layout), encoding="utf-8")
    full = _recorded(str(floor), 12000, max_events=4_000_000)
    grp = []
    for start in (500.0, 11000.0):
        events = [e for e in full.events if e.t <= start + 500]      # what `until` keeps
        run = TapeWriter(layout, default_view(layout)).run(events, 200, start=start, end=start + 500)
        stays = run["scene"]["grp"]["st"]
        assert stays and all(s[3] <= start + 500 and s[4] > start for s in stays)
        grp.append(len(json.dumps(run["scene"]["grp"])))
    assert max(grp) <= 1.5 * min(grp), grp


def test_cap_before_from_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(trace, "MAX_EVENTS_RANGE", (10, 4_000_000))
    out = tmp_path / "p.html"
    assert api.main([SERVER, "--replications", "1", "--run-length", "200", "--warmup", "0",
                     "--player", str(out), "--max-events", "10", "--from", "150"]) == 2
    line = capsys.readouterr().out.strip().splitlines()[-1]
    assert line.startswith("--from: the recording reached its cap of 10 events at t = ")
    assert "before the window starts at 150" in line and "--max-events" in line
    assert not out.exists()


def test_cap_inside_window_says_cut(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(trace, "MAX_EVENTS_RANGE", (10, 4_000_000))
    rec = _recorded(SERVER, 200)
    inside = rec.events[30].t       # the 31st event falls inside a window from 0
    out = tmp_path / "p.html"
    assert api.main([SERVER, "--replications", "1", "--run-length", "200", "--warmup", "0",
                     "--player", str(out), "--max-events", "30", "--from", "0", "--to", "200"]) == 0
    run = _data(out)["runs"][BASELINE]
    assert run["truncated"] and run["t"][-1] < 200 and run["t"][-1] <= inside
    assert "the cap of 30 was reached" in capsys.readouterr().out


@pytest.mark.parametrize("args, said", [
    (["--from", "120", "--to", "50"], "--from/--to: the window must start before it ends"),
    (["--from", "50", "--to", "50"], "--from/--to: the window must start before it ends"),
    (["--from", "50", "--to", "500"], "--to: 500 is past the run's end at 200"),
    (["--from", "-5"], "--from: a time of 0 or more"),
    (["--from", "250"], "--from/--to: the window must start before it ends"),
])
def test_window_outside_the_run_is_refused(tmp_path, args, said, capsys):
    out = tmp_path / "p.html"
    for main in (api.main, experiments.main):
        assert main([SERVER, "--replications", "1", "--run-length", "200", "--warmup", "0",
                     "--player", str(out), *args]) == 2
        assert capsys.readouterr().out.strip().startswith(said)
        assert not out.exists()


def test_window_needs_a_player(capsys):
    assert api.main([SERVER, "--from", "10"]) == 2
    assert "--from: it sets the player's recording" in capsys.readouterr().out


def test_page_says_recording_from_to(tmp_path, capsys):
    out = tmp_path / "p.html"
    assert api.main([SERVER, "--replications", "1", "--run-length", "200", "--warmup", "0",
                     "--player", str(out), "--from", "50", "--to", "120"]) == 0
    run = _data(out)["runs"][BASELINE]
    assert run["window"] == [50.0, 120.0] and run["t"][0] == 50.0 and run["t"][-1] == 120.0
    assert "events recorded, the whole window; page" in capsys.readouterr().out
    page = out.read_text(encoding="utf-8")
    assert "Recording from t = {a} to {b}" in page and 'tr("player.window"' in page


def test_window_without_to_ends_at_the_run_end(tmp_path):
    out = tmp_path / "p.html"
    assert api.main([SERVER, "--replications", "1", "--run-length", "200", "--warmup", "0",
                     "--player", str(out), "--from", "50"]) == 0
    assert _data(out)["runs"][BASELINE]["window"] == [50.0, 200.0]


def test_loop_restarts_at_from(tmp_path):
    out = tmp_path / "p.html"
    assert api.main([SERVER, "--replications", "1", "--run-length", "200", "--warmup", "20",
                     "--player", str(out), "--from", "50", "--to", "120", "--loop"]) == 0
    assert _data(out)["loop_from"] == 50.0


def test_the_cap_under_a_window(monkeypatch, tmp_path):
    """No --max-events: 1,000,000 under a window, 250,000 without; a chosen cap stands."""
    from nagasim import _cli
    layout = api.load_layout(SERVER)
    assert _cli.player_recorder(layout, None, (10.0, 20.0)).max_events == trace.WINDOW_MAX_EVENTS == 1_000_000
    assert _cli.player_recorder(layout, None, (10.0, 20.0)).until == 20.0
    assert _cli.player_recorder(layout, None, None).max_events == trace.DEFAULT_MAX_EVENTS
    assert _cli.player_recorder(layout, 300_000, (10.0, None)).max_events == 300_000


def test_scenarios_window_same_moment_every_tab(tmp_path):
    model = MODELS / "warehouse_forklifts.json"
    scenarios = [s["name"] for s in api.load_layout(str(model)).get("scenarios") or []]
    assert scenarios
    out = tmp_path / "p.html"
    assert experiments.main([str(model), "--replications", "1", "--run-length", "200", "--warmup", "0",
                             "--scenario", scenarios[0], "--player", str(out),
                             "--from", "60", "--to", "140"]) == 0
    runs = _data(out)["runs"]
    assert len(runs) == 2
    for run in runs.values():
        assert run["window"] == [60.0, 140.0] and run["t"][0] == 60.0 and run["t"][-1] == 140.0


def test_script_reads_a_tape_that_starts_late():
    """The page's pure half: a block's share of busy time counts from the tape's first sample."""
    from test_player_script import NODE, run_script
    if NODE is None:
        pytest.skip("node is not installed")
    run = {"t": [100.0, 110.0, 120.0], "scene": {"blocks": [{"name": "a"}]},
           "frames": [{"st": ["busy"]}, {"st": ["busy"]}, {"st": [""]}]}
    assert run_script("utilisation(RUN)", RUN=run) == [[0, 1, 1]]


def test_bottleneck_averages_over_the_window():
    """The callout's "waiting on average" is over the window's span, not from 0: computed by hand
    from the full run's tape on the same grid, over [1800, 2000] only."""
    layout = api.load_layout(SERVER)
    view = default_view(layout)
    rec = _recorded(SERVER, 2000, until=2000.0)
    whole = TapeWriter(layout, view).run(_recorded(SERVER, 2000), 2000, start=0.0, end=2000.0)
    part = TapeWriter(layout, view).run(rec, 200, start=1800.0, end=2000.0)
    neck = player._neck(part, layout)
    assert neck is not None
    i, t, frames = neck["block"], whole["t"], whole["frames"]
    area = sum(((frames[k].get("n") or [0] * (i + 1))[i] - (frames[k].get("s") or [0] * (i + 1))[i])
               * (t[k + 1] - t[k]) for k in range(1800, 2000))
    assert t[1800] == 1800.0 and t[2000] == 2000.0
    assert neck["wait"] == pytest.approx(area / 200.0) and neck["wait"] > 1.0


def test_scenarios_window_past_a_scenarios_own_run_is_refused(tmp_path, capsys):
    """A scenario that sets a shorter run than the base's: the window is checked against each run,
    and the refusal names the scenario; no page is written."""
    layout = api.load_layout(str(MODELS / "warehouse_forklifts.json"))
    layout["scenarios"] = [{"name": "Short day", "overrides": [{"path": "simulation.time_limit", "value": 300}]}]
    model = tmp_path / "m.json"
    model.write_text(json.dumps(layout), encoding="utf-8")
    out = tmp_path / "p.html"
    assert experiments.main([str(model), "--replications", "1", "--warmup", "0", "--player", str(out),
                             "--from", "400", "--to", "500"]) == 2
    assert "scenario 'Short day' at 300" in capsys.readouterr().out and not out.exists()
