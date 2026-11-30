"""Plan P Task 1: the hosted player site (`player.build_player_site`), the part and size caps, the
hosted token and move caps, the loop, and the promise that the mailed page did not change.

Written from the plan (D1541, D1542, D1549) and the Task 1 brief before the code existed; the
expectations are derived by hand, not read back from the implementation.

The BASE fixtures `tests/data/player_base/<model>.html.sha256` hold the sha256 of the mailed page at
BASE 61418b57 (the worktree before any plan P change), one hex line each. Recipe, run from `tests/` on
the unmodified BASE with QT_QPA_PLATFORM=offscreen and PYTHONPATH set to the worktree:

    PY -c "import pathlib, test_player_site as t; [pathlib.Path('data/player_base/' + m[:-5] + '.html.sha256').write_text(t.mailed_hash(m) + chr(10)) for m in t.BASE_MODELS]"

where `mailed_hash(model)` is the sha256 of `build_player(layout, {BASELINE: recorder}, title=model)`
encoded as ASCII, the recorder being `test_tape.recorded(model)` (seed 0, run length 200, no warm-up).
Hashes, not pages: the pages are megabytes.
"""
import hashlib
import http.server
import json
import re
import subprocess
import threading
from pathlib import Path

import pytest

from nagasim import player
from nagasim.core import tape
from nagasim.core.trace import TraceEvent
from nagasim.experiments import BASELINE
from test_page_audit import BROWSERS, NODE, _node22
from test_tape import recorded

HERE = Path(__file__).resolve().parent
BASE_MODELS = ("single_server.json", "two_cell_line.json", "warehouse_forklifts.json")
TAPE_BLOCK = re.compile(r'<script type="application/json" id="tape">(.*?)</script>', re.S)
SCRIPT_TAG = re.compile(r"<script\b([^>]*)>(.*?)</script>", re.S)
LOOP_KEYS = ("loop", "loop_from")


def mailed_hash(model: str) -> str:
    layout, recorder = recorded(model)
    page = player.build_player(layout, {BASELINE: recorder}, title=model)
    return hashlib.sha256(page.encode("ascii")).hexdigest()


def mailed_data(model: str, **more) -> dict:
    """The data block of the mailed page of *model*, loop keys left out."""
    layout, recorder = recorded(model)
    page = player.build_player(layout, {BASELINE: recorder}, **more)
    data = json.loads(TAPE_BLOCK.search(page).group(1))
    for key in LOOP_KEYS:
        data.pop(key, None)
    return data


_SITES: dict = {}


def site_of(model: str, **more) -> dict:
    """The hosted site of *model* (cached: building 8,000 samples takes a moment)."""
    key = (model, tuple(sorted(more.items())))
    if key not in _SITES:
        layout, recorder = recorded(model)
        _SITES[key] = player.build_player_site(layout, {BASELINE: recorder}, **more)
    return _SITES[key]


def parts_of(site: dict) -> list:
    # Numeric order: past 999 parts "part-1000" sorts before "part-101" as text.
    names = [name for name in site if name != "index.html"]
    return [site[name] for name in sorted(names, key=lambda n: int(n[len("data/part-"):-len(".json")]))]


def joined(site: dict) -> dict:
    return json.loads(b"".join(parts_of(site)))


@pytest.mark.parametrize("model", BASE_MODELS)
def test_mailed_player_is_byte_identical_to_base(model):
    """The mailed file does not change: its sha256 is the one recorded at BASE."""
    stored = (HERE / "data" / "player_base" / (model[:-5] + ".html.sha256")).read_text().strip()
    assert mailed_hash(model) == stored


def test_site_splits_parts_under_the_part_cap():
    site = site_of("single_server.json", part_bytes=1_000)
    assert set(site) == {"index.html"} | {"data/part-%03d.json" % n for n in range(len(site) - 1)}
    parts = parts_of(site)
    assert len(parts) > 1                                   # the tape is far over 1,000 bytes
    assert all(len(part) <= 1_000 for part in parts)
    block = json.loads(TAPE_BLOCK.search(site["index.html"].decode("ascii")).group(1))
    assert block == {"parts": len(parts), "bytes": sum(len(part) for part in parts)}
    data = joined(site)
    assert data.pop("loop") is True                         # hosted pages loop (D1542)
    data.pop("loop_from")
    # The mailed page of the same input at the hosted sample count embeds the same data.
    assert data == mailed_data("single_server.json", samples=player.HOSTED_SAMPLES)


def test_site_over_cap_at_min_samples_is_refused():
    layout, recorder = recorded("single_server.json")
    with pytest.raises(ValueError, match="50000"):
        player.build_player_site(layout, {BASELINE: recorder}, max_bytes=50_000)


def _samples(site: dict) -> int:
    return len(joined(site)["runs"][BASELINE]["t"]) - 1     # a tape has one time more than steps


def test_site_halves_samples_before_refusing():
    layout, recorder = recorded("single_server.json")
    full = site_of("single_server.json")
    assert _samples(full) == player.HOSTED_SAMPLES == 8_000
    total = sum(len(body) for body in full.values())
    # One byte under what 8,000 samples take: the next try is half, 4,000 (as the mailed page halves).
    smaller = player.build_player_site(layout, {BASELINE: recorder}, max_bytes=total - 1)
    assert _samples(smaller) == 4_000
    assert sum(len(body) for body in smaller.values()) <= total - 1


def _crowd():
    """600 entities leave `a` for `b` at t=1 and are all in transit until t=11; the run ends at 20."""
    layout = {"blocks": [{"name": "a", "description": "", "type": "CREATE", "position": [0, 0],
                          "params": {}},
                         {"name": "b", "description": "", "type": "PROCESS", "position": [200, 0],
                          "params": {"resource_name": "m"}}],
              "links": [{"source": "a", "target": "b"}]}
    events = []
    for entity in range(1, 601):
        events += [TraceEvent(1.0, "entity_created", entity, "widget", "a", None),
                   TraceEvent(1.0, "entity_moved", entity, "widget", "a", "b", duration=10.0)]
    events.append(TraceEvent(20.0, "entity_disposed", 1, "widget", "b", None))
    return layout, events


def test_hosted_caps_raise_tokens():
    layout, events = _crowd()
    site = player.build_player_site(layout, {BASELINE: events}, view="schematic")
    hosted = joined(site)["runs"][BASELINE]["frames"]
    assert max(len(frame.get("tok", [])) for frame in hosted) == 600
    assert not any("tokx" in frame for frame in hosted)
    page = player.build_player(layout, {BASELINE: events}, view="schematic")
    mailed = json.loads(TAPE_BLOCK.search(page).group(1))["runs"][BASELINE]["frames"]
    crowded = [frame for frame in mailed if "tokx" in frame]
    assert crowded and all(len(frame["tok"]) == 250 and frame["tokx"] == 350 for frame in crowded)
    # The writer takes its own caps; the defaults stay the mailed ones.
    own = tape.TapeWriter(layout, "schematic", max_tokens=1_000, max_moves=800).run(events, 50)["frames"]
    assert max(len(frame.get("tok", [])) for frame in own) == 600


def test_loop_flag_and_start():
    layout, recorder = recorded("single_server.json")      # no warm-up: the loop restarts at 0
    data = joined(site_of("single_server.json"))
    assert data["loop"] is True and data["loop_from"] == 0
    looped = player.build_player(layout, {BASELINE: recorder}, loop=True)
    assert json.loads(TAPE_BLOCK.search(looped).group(1))["loop"] is True
    plain = json.loads(TAPE_BLOCK.search(player.build_player(layout, {BASELINE: recorder})).group(1))
    assert not plain.get("loop")
    off = player.build_player_site(layout, {BASELINE: recorder}, loop=False)
    assert not joined(off).get("loop")


def _policy(page: str) -> str:
    return re.search(r'<meta http-equiv="Content-Security-Policy" content="([^"]*)"', page).group(1)


@pytest.mark.parametrize("more", [{}, {"bottom": '<p id="ask">Questions</p>', "script_tail": "var tail = 1;"}])
def test_hosted_csp_allows_self_only(more):
    page = site_of("single_server.json", **more)["index.html"].decode("ascii")
    policy = _policy(page)
    assert "connect-src 'self'" in policy
    assert "http" not in policy and "*" not in policy
    script_src = re.search(r"script-src ([^;]*)", policy).group(1)
    code = [body for attrs, body in SCRIPT_TAG.findall(page) if 'type="application/json"' not in attrs]
    assert code
    for body in code:
        assert "'sha256-%s'" % player.csp_hash(body) in script_src
    if more:
        assert "var tail = 1;" in page and '<p id="ask">Questions</p>' in page


def test_mailed_policy_has_no_connect_src():
    layout, recorder = recorded("single_server.json")
    assert "connect-src" not in _policy(player.build_player(layout, {BASELINE: recorder}))


def test_index_names_no_address():
    page = site_of("single_server.json")["index.html"].decode("ascii")
    page = TAPE_BLOCK.sub("", page)
    page = re.sub(r"'sha256-[A-Za-z0-9+/=]+'", "", page)    # a policy hash is base64: it may hold "//"
    assert "://" not in page and "//" not in page


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.mark.slow
@pytest.mark.skipif(not (_node22() and BROWSERS), reason="node 22 and Chrome or Edge are needed")
def test_page_loops_and_loads_parts_in_browser(tmp_path):
    site = site_of("single_server.json", part_bytes=100_000)
    folder = tmp_path / "site"
    for name, body in site.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(body)
    data = joined(site)
    end = data["runs"][BASELINE]["t"][-1]
    # The slowest speed (model seconds per wall second) that plays the run in 4 s or less.
    speed = next(s for s in (1, 10, 60, 300, 600, 1800, 3600, 7200, 21600, 86400, 604800, 2592000, 31536000)
                 if end * data["unit_s"] / s <= 4)
    play_time = end * data["unit_s"] / speed
    handler = lambda *a, **k: _Quiet(*a, directory=str(folder), **k)  # noqa: E731
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = "http://127.0.0.1:%d/" % server.server_address[1]
    # The driver opens a file; a stub that is replaced by the served page keeps the driver as it is.
    stub = tmp_path / "stub.html"
    stub.write_text("<!doctype html><title>x</title>", encoding="ascii")
    ready = ("new Promise(function (done) { var t0 = Date.now(); (function poll() {"
             " var clock = document.getElementById('clock');"
             " if (location.protocol === 'http:' && clock && clock.textContent.indexOf('/') > 0) { done('ready'); }"
             " else if (Date.now() - t0 > 30000) { done('not ready'); } else { setTimeout(poll, 100); } })(); })")
    steps = [{"width": 360},
             {"eval": "location.replace(%s); new Promise(function (r) { setTimeout(r, 1500); })" % json.dumps(base)},
             {"eval": ready},
             {"eval": "(function () { var s = document.getElementById('speed'); s.value = '%d';"
                      " s.dispatchEvent(new Event('change')); var p = document.getElementById('play');"
                      " var before = p.textContent; p.click(); return JSON.stringify([before, p.textContent]); })()"
                      % speed},
             {"eval": "new Promise(function (done) { setTimeout(function () { done(JSON.stringify({"
                      " play: document.getElementById('play').textContent,"
                      " clock: document.getElementById('clock').textContent })); }, %d); })"
                      % int((play_time + 2) * 1000)}]
    try:
        done = subprocess.run([NODE, str(HERE / "viewer_drive.cjs"), BROWSERS[0], str(stub),
                               str(tmp_path / "profile"), json.dumps(steps)], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=300)
    finally:
        server.shutdown()
    assert done.returncode == 0 and done.stdout, done.stderr[-2000:]
    out = json.loads(done.stdout)
    assert not out.get("failed"), (out["failed"], out["console"][-5:])
    assert out["answers"][1] == "ready", out["console"][-5:]
    idle, playing = json.loads(out["answers"][2])
    assert idle != playing
    after = json.loads(out["answers"][3])
    assert after["play"] == playing             # the page is still playing: it did not stop at the end
    now, _, total = after["clock"].partition("/")
    assert float(now) < float(total.split()[0])  # it wrapped, so it is below the end
    assert out["asked"] and all(url.startswith(base) for url in out["asked"]), out["asked"]
    assert any(url.endswith("data/part-000.json") for url in out["asked"])


@pytest.mark.parametrize("bottom", ['<script>var x = 1;</script>', '<style>p { color: red; }</style>',
                                    '<p style="color: red">Ask</p>', '<button onclick="go()">Ask</button>',
                                    '<form ONSUBMIT = "go()"></form>'])
def test_site_refuses_inline_code_in_bottom(bottom):
    """The policy pins no markup: inline script, style or a handler in *bottom* would be blocked
    silently in the browser, so the build refuses it and names it (C1 review, Important 1)."""
    layout, recorder = recorded("single_server.json")
    with pytest.raises(ValueError, match="bottom holds"):
        player.build_player_site(layout, {BASELINE: recorder}, bottom=bottom)


def test_site_rules_tail_is_in_the_pinned_style_sheet():
    rules = "#ask { margin: 4px; }"
    page = site_of("single_server.json", rules_tail=rules)["index.html"].decode("ascii")
    sheet = re.search(r"<style>(.*?)</style>", page, re.S).group(1)
    assert sheet.endswith(rules)
    assert "style-src 'sha256-%s'" % player.csp_hash(sheet) in _policy(page)


def _loop_from(site: dict) -> float:
    return joined(site)["loop_from"]


def test_loop_from_is_the_warmup_the_results_ran_with():
    """single_server.json's file says warm-up 100 (its "simulation"); a run that overrides it
    with 50 loops from 50, a run that keeps it loops from 100 (C1 review, Important 2)."""
    from nagasim import api
    from nagasim.core.trace import TraceRecorder
    layout, _ = recorded("single_server.json")
    for warmup, expected in ((50, 50.0), (None, 100.0)):
        recorder = TraceRecorder()
        results = api.run_model(str(HERE.parent / "nagasim" / "models" / "single_server.json"), replications=1,
                                seed=0, warmup=warmup, run_length=200, trace=recorder)
        site = player.build_player_site(layout, {BASELINE: recorder}, results=results)
        assert _loop_from(site) == expected


def test_loop_from_is_the_shown_scenarios_warmup_in_an_experiment():
    """The baseline keeps the file's warm-up of 100; the scenario "Short" overrides it to 40. The
    loop starts at the warm-up of the scenario shown first (one start for every tab)."""
    from nagasim.experiments import run_scenarios
    layout, recorder = recorded("single_server.json")
    layout = json.loads(json.dumps(layout))
    layout["scenarios"] = [{"name": "Short", "overrides": [{"path": "simulation.warmup", "value": 40}]}]
    result = run_scenarios(layout, ["Short"], replications=2, seed=0, run_length=200, workers=1)
    recordings = {BASELINE: recorder, "Short": recorder}
    assert _loop_from(player.build_player_site(layout, recordings, experiment=result)) == 100.0
    assert _loop_from(player.build_player_site(layout, recordings, experiment=result, start="Short")) == 40.0


# Every bundled model's mailed page at BASE 61418b57, made by the recipe above over all of
# nagasim/models on a `git archive` of BASE (plan P Task 6 proof).
ALL_BASE = json.loads((HERE / "data" / "player_base" / "all_models.json").read_text(encoding="ascii"))


@pytest.mark.slow
@pytest.mark.parametrize("model", sorted(ALL_BASE))
def test_every_bundled_model_gives_a_site_within_caps_and_its_mailed_page_at_base(model):
    assert mailed_hash(model) == ALL_BASE[model]
    layout, recorder = recorded(model)
    site = player.build_player_site(layout, {BASELINE: recorder}, title=model)
    assert all(len(body) <= player.PART_BYTES for body in site.values())
    assert sum(len(body) for body in site.values()) <= player.HOSTED_MAX_BYTES
    assert json.loads(TAPE_BLOCK.search(site["index.html"].decode("ascii")).group(1))["parts"] == len(site) - 1


_PARTS_HARNESS = r"""
const script = require("fs").readFileSync(process.argv[2], "utf8");
const errors = [];
console.error = function () { errors.push(Array.from(arguments).join(" ")); };
require("vm").runInThisContext(script);  // a script: its functions become globals
const els = {
  tape: {textContent: JSON.stringify({parts: 1, bytes: 2})},
  words: {textContent: JSON.stringify({"site.parts_failed": "FAILED"})},
  follow: {textContent: ""},
};
globalThis.document = {getElementById: function (id) { return els[id]; }};
globalThis.fetch = function () {
  return Promise.resolve({ok: process.argv[3] === "ok", text: function () { return Promise.resolve("{}"); }});
};
loadParts(function () { throw new Error("boot bug"); });
setTimeout(function () { process.stdout.write(JSON.stringify({follow: els.follow.textContent, errors: errors})); }, 50);
"""


@pytest.mark.skipif(NODE is None, reason="node is needed")
@pytest.mark.parametrize("parts", ["ok", "missing"])
def test_a_boot_fault_is_logged_and_a_missing_part_is_not(tmp_path, parts):
    """Review M5: a fault inside boot goes to the console (the render check sees it) and shows
    the one sentence; a part that does not come shows the sentence and logs nothing."""
    script, harness = tmp_path / "site.js", tmp_path / "harness.js"
    script.write_text(player.SITE_SCRIPT, encoding="utf-8")
    harness.write_text(_PARTS_HARNESS, encoding="utf-8")
    done = subprocess.run([NODE, str(harness), str(script), parts], capture_output=True, text=True, timeout=60)
    seen = json.loads(done.stdout)
    assert seen["follow"] == "FAILED"
    if parts == "ok":
        assert any("boot bug" in line for line in seen["errors"])
    else:
        assert seen["errors"] == []



def _mark_every_meta_place(layout: dict) -> dict:
    """A copy with a MARK_M3 meta in every place the schema gives one."""
    import copy
    out = copy.deepcopy(layout)
    out["meta"] = {"source": "MARK_M3 top"}
    levels = [out] + list((out.get("submodels") or {}).values())
    for level in levels:
        for block in level.get("blocks") or ():
            block["meta"] = {"source": "MARK_M3 block"}
        for link in level.get("links") or ():
            if isinstance(link, dict) and isinstance(link.get("delay"), dict):
                link["delay"]["meta"] = {"note": "MARK_M3 delay"}
    for section in ("resources", "schedules", "tables", "failures"):
        for record in out.get(section) or ():
            record["meta"] = {"status": "data", "source": f"MARK_M3 {section}"}
            for side in ("uptime", "downtime") if section == "failures" else ():
                record[side]["meta"] = {"note": "MARK_M3 failure distribution"}
    return out


@pytest.mark.parametrize("model", ["single_server.json", "decide_routing.json", "line_with_buffers.json",
                                   "call_centre_day.json", "job_shop_routed.json"])
def test_no_meta_reaches_a_mailed_or_hosted_player_page(model):
    """D1560, ruling M3: a provenance source may name a client's own system, so neither the mailed
    page nor the hosted site carries any `meta` text, wherever the model holds one (top level,
    blocks, submodel blocks, link delays, resources, schedules, tables, failures and their
    distributions across these five models)."""
    layout, recorder = recorded(model)
    marked = _mark_every_meta_place(layout)
    assert json.dumps(marked).count("MARK_M3") > json.dumps(layout).count("MARK_M3")
    page = player.build_player(marked, {BASELINE: recorder}, title="m")
    assert "MARK_M3" not in page
    site = player.build_player_site(marked, {BASELINE: recorder}, title="m")
    assert not [name for name, data in site.items() if b"MARK_M3" in data]
