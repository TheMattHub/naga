"""A recorded event log beside its draft (D2113, roadmap item C): `discover.recorded` maps the
log through the plant mapper, and the replay holds each case in the block of the activity it is
in, from ready (else start) to complete, and in no block between two activities."""
from __future__ import annotations

import json
from collections import defaultdict, deque
from pathlib import Path

import pytest

import nagasim
from nagasim import discover as d, plant
from nagasim.api import run_model
from nagasim.core.playback import Timeline
from nagasim.core.trace import TraceRecorder

MODELS = Path(nagasim.__file__).parent / "models"
LENGTH = 600


@pytest.fixture(scope="module")
def source():
    rec = TraceRecorder(max_events=10**7)
    run_model(str(MODELS / "job_shop_jackson.json"), replications=1, seed=1, trace=rec,
              run_length=LENGTH, warmup=0)
    return rec


def _visits(log):
    """(activity, from, to) of every completed instance of *log*, paired by hand: per (case,
    activity) the oldest open one, from ready when it has one, else start."""
    ready, started, out = defaultdict(deque), defaultdict(deque), []
    for e in log:
        at = e.case, e.activity
        if e.lifecycle == "ready":
            ready[at].append(e.time)
        elif e.lifecycle == "start":
            started[at].append(ready[at].popleft() if ready[at] else e.time)
        elif e.lifecycle == "complete":
            out.append((e.activity, started[at].popleft(), e.time))
    return out


def _counts(visits, t):
    counts = defaultdict(int)
    for activity, begun, ended in visits:
        if begun < t < ended:
            counts[activity] += 1
    return dict(counts)


def _replayed(log):
    layout, report = d.discover(log)
    mapping, observations = d.recorded(log, report)
    assert not plant.check(mapping, layout)
    events, mapper = plant.replay(mapping, layout, observations)
    assert not mapper.problems(), [p.as_dict() for p in mapper.problems()]
    back = {a["block"]: a["original"] for a in report["activities"]}
    return Timeline(events), back, layout, report


def _times():
    # Off any event instant, and early enough that a visit open at the end does not matter.
    return [LENGTH * k / 97 + 0.0137 for k in range(1, 80)]


@pytest.mark.parametrize("ready", [True, False])
def test_the_replay_holds_each_case_where_the_log_says(source, ready):
    log = d.log_from_trace(source, ready=ready)
    visits = _visits(log)
    timeline, back, _layout, _report = _replayed(log)
    for t in _times():
        shown = {back[b]: n for b, n in timeline.state_at(t)["counts"].items() if b in back and n}
        assert shown == _counts(visits, t), t


def test_with_ready_times_it_matches_the_original_run(source):
    log = d.log_from_trace(source, ready=True)
    visits = _visits(log)
    named = {a for a, _b, _e in visits}
    original = Timeline(source.events)
    for t in _times():
        was = {b: n for b, n in original.state_at(t)["counts"].items() if b in named and n}
        assert was == _counts(visits, t), t


def test_between_two_activities_a_case_is_in_no_block_and_no_trip_is_drawn():
    log = [d.Event("a", "cut", 0.0, "start"), d.Event("a", "cut", 2.0, "complete"),
           d.Event("a", "drill", 5.0, "start"), d.Event("a", "drill", 6.0, "complete"),
           d.Event("b", "cut", 1.0, "start"), d.Event("b", "cut", 3.0, "complete"),
           d.Event("b", "drill", 3.0, "start"), d.Event("b", "drill", 4.0, "complete")]
    timeline, back, _layout, report = _replayed(log)
    block = {a["original"]: a["block"] for a in report["activities"]}
    assert timeline.state_at(3.5)["counts"].get(block["cut"], 0) == 0     # a is away
    assert timeline.state_at(3.5)["counts"][block["drill"]] == 1          # b only
    moves = timeline.moves_between(0, 10)
    assert (block["cut"], block["drill"]) in {(m[2], m[3]) for m in moves}  # b: one hop at 3
    # a's leaving lists no move; its return comes from "", which the tape draws as no trip.
    assert {(m[2], m[3]) for m in moves if not (m[2] and m[3])} == {("", block["drill"])}
    assert timeline.state_at(7)["counts"].get(block["drill"], 0) == 0     # both gone


def test_no_text_of_the_log_reaches_the_mapping_or_the_observations():
    odd = "<b>x</b>"
    log = [d.Event(odd, "cut " + odd, 0.0, "start"), d.Event(odd, "cut " + odd, 1.0, "complete"),
           d.Event("2", "cut " + odd, 0.5, "start"), d.Event("2", "cut " + odd, 2.0, "complete")]
    _layout, report = d.discover(log)
    mapping, observations = d.recorded(log, report)
    assert "<" not in json.dumps([mapping, observations])


def test_the_command_writes_the_log_beside_a_run_of_its_draft(tmp_path, capsys, source):
    log = tmp_path / "log.csv"
    rows = ["case,activity,timestamp,lifecycle,resource"] + [
        f"{e.case},{e.activity},{e.time},{e.lifecycle},{e.resource}"
        for e in d.log_from_trace(source)[:400]]
    log.write_text("\n".join(rows) + "\n", encoding="utf-8")
    page = tmp_path / "p.html"
    assert d.main([str(log), "-o", str(tmp_path / "m.json"), "--player", str(page)]) == 0
    assert f"player written to {page}" in capsys.readouterr().err
    text = page.read_text(encoding="ascii")
    assert "Recorded" in text and "Simulated" in text and '"observed":true' in text
