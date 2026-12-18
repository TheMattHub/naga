"""The shareable HTML player (PHASE7 7.7, D196-D201): `nagasim/player.py`.

A player file leaves its author's machine. These tests pin what may be in it: a constant
page plus one data block that cannot hold markup, no address of any kind, nothing of the
model beyond the tape, and a tape that says what `Timeline` says.
"""
import base64
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from nagasim import api, pagefmt, pagetext, player
from nagasim.core import tape, trace as trace_module
from nagasim.core.trace import TraceEvent
from nagasim.experiments import BASELINE, flatten_kpis
from nagasim.exporters import EXPORTER_REGISTRY
from test_tape import MODELS, SIX, assert_tape_equals_timeline, recorded

SERVER = str(MODELS / "single_server.json")
SAFE = ('<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24">'
        '<rect width="24" height="24"/></svg>')


# The one thing a scenario name adds to the page outside the data block: its tab (escaped text only;
# anything else in its place leaves the page unequal to the constant one, and `split` fails).
TABS = re.compile(r'<button type="button" class="tab" value="[^"<>]*">[^<>]*</button>')


def split(page: str, tokens=None) -> tuple[str, dict]:
    """(the data block as written, the data in it). Also checks the file's whole
    shape: the constant page, the block, the rest of the constant page. A model with canvas
    graphics (sd_sir's notes, D1880) gets the constant page whose script draws them."""
    page = TABS.sub("", page)
    for script in (player.SCRIPT, player._with_graphics(player.SCRIPT)):
        before, after = player.page_shell(script, tokens=tokens).split("__TAPE__")
        if page.startswith(before) and page.endswith(after):
            break
    assert page.startswith(before) and page.endswith(after)
    block = page[len(before):len(page) - len(after)]
    return block, json.loads(block)


def no_address(page: str) -> None:
    """Nothing in the file can make a browser ask for anything."""
    assert page.isascii()
    # no address, absolute or scheme-relative (a policy hash is base64: it may hold "//")
    assert "//" not in re.sub(r"'sha256-[A-Za-z0-9+/=]+'", "", page)
    block, _data = split(page)
    fixed = page.replace(block, "")             # the constant page: all that is not data
    assert not re.search(r"https?:|ftp:|wss?:|@import|url\(", fixed, re.I)
    markup = fixed.replace(player._with_graphics(player.SCRIPT), "").replace(player.SCRIPT, "")
    assert not re.search(r"\b(src|href|srcset|action|poster|background|data)\s*=", markup, re.I)
    assert not re.search(r"<(link|img|iframe|object|embed|a|base|form|video|audio|source)\b",
                         markup, re.I)
    for picture in _data["pics"]:               # the pictures are base64: look inside them too
        svg = base64.b64decode(picture.partition(",")[2]).decode("utf-8")
        svg = re.sub(r'xmlns(:\w+)?="[^"]*"', "", svg)     # a namespace names, never fetches
        assert not re.search(r"https?:|//|@import|url\(", svg, re.I), svg


def test_the_address_check_looks_inside_a_picture():
    layout, recorder = recorded("two_cell_line.json")
    page = player.build_player(layout, {BASELINE: recorder}, samples=250)
    block, data = split(page)
    evil = SAFE.replace("<rect", "<style>@import url(http://evil.example/x.css)</style><rect")
    data["pics"] = ["data:image/svg+xml;base64," + base64.b64encode(evil.encode()).decode()]
    no_address(page)
    with pytest.raises(AssertionError):
        no_address(page.replace(block, player.embed(data)))


# -- state at t equals Timeline, in the file as written ------------------------------
@pytest.mark.parametrize("model", SIX)
def test_the_written_file_says_what_timeline_says(model, tmp_path):
    layout, recorder = recorded(model)
    out = tmp_path / "run.html"
    page = player.build_player(layout, {BASELINE: recorder}, title=model, samples=400, path=out)
    assert out.read_bytes() == page.encode("ascii")
    _block, data = split(out.read_text(encoding="ascii"))
    run = data["runs"][BASELINE]
    assert run["scene"]["view"] == tape.default_view(layout)
    assert_tape_equals_timeline(layout, recorder.events, run)
    no_address(page)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["run.html"]   # one file, there


@pytest.mark.parametrize("name", [path.name for path in sorted(MODELS.glob("*.json"))])
@pytest.mark.slow
def test_every_bundled_model_makes_a_player_with_no_address_in_it(name):
    """One test per model: the 60 runs spread over the workers instead of one 40 s test."""
    layout, recorder = recorded(name)
    for view in tape.VIEWS:
        page = player.build_player(layout, {BASELINE: recorder}, view=view, samples=250)
        no_address(page)
        _block, data = split(page)
        assert_tape_equals_timeline(layout, recorder.events, data["runs"][BASELINE], picks=10)


# -- text from a model is data --------------------------------------------------------
HOSTILE = ['</script><script>alert(1)</script>', '<img src=x onerror=alert(1)>',
           '"double" \'single\' `tick`', 'back\\slash \\u003c \\" end', 'line\u2028sep\u2029arator',
           '<!-- --> ]]> </ScRiPt >', '&lt;b&gt; &amp;', 'https://evil.example/x?a=1&b=2//c',
           'javascript:alert(1)', '{{7*7}} ${7*7} __TAPE__ __SCRIPT__']


def hostile_run():
    """A layout and a hand-built trace whose every name is one of HOSTILE."""
    (script, image, quotes, slash, separators, comment, entity, address, scheme,
     template) = HOSTILE
    blocks = [{"name": image, "description": "d", "type": "CREATE", "position": [0, 0],
               "params": {"node": "n1"}},
              {"name": "submodel_7", "description": script, "type": "PROCESS", "position": [200, 0],
               "params": {"resource_name": separators}}]
    layout = {"blocks": blocks, "links": [{"source": image, "target": "submodel_7"}],
              "entities": [{"name": quotes, "shape": slash, "color": comment}],
              "levels": [{"name": entity, "capacity": 10}, {"name": comment}],
              "scenarios": [{"name": template, "overrides": []}]}
    events = [
        TraceEvent(0.0, "resource_state", -1, "", "", None, resource=separators, state="capacity", value=1),
        TraceEvent(0.0, "level_changed", -1, "", "", None, resource=entity, value=1.0),
        TraceEvent(0.0, "level_changed", -1, "", "", None, resource=comment, value=2.0),
        TraceEvent(1.0, "entity_created", 1, quotes, image, None),
        TraceEvent(1.0, "entity_moved", 1, quotes, image, "submodel_7"),
        TraceEvent(1.0, "entity_seized", 1, quotes, "submodel_7", separators),
        TraceEvent(2.0, "mover_moved", 0, "", "", scheme, resource=scheme, state=address,
                   duration=1.0, path=("n1",)),
        TraceEvent(3.0, "entity_created", 2, slash, image, None),
        TraceEvent(4.0, "level_changed", -1, "", "", None, resource=entity, value=float("inf")),
        TraceEvent(5.0, "entity_moved", 1, quotes, "submodel_7", image, duration=2.0),
        TraceEvent(8.0, "entity_disposed", 1, quotes, image, None)]
    results = {"system": pd.DataFrame({"Run": [0, 0, 1, 1], "Metric": [script, "Run"] * 2,
                                       "Value": [1.0, 0, 3.0, 1]}),
               "user_summary": pd.DataFrame({"Run": [0, 1], "Statistic": [image, image],
                                             "Value": [float("nan"), 2.0]})}
    return layout, events, results


def strings(value) -> set:
    if isinstance(value, dict):
        return set().union(set(value), *(strings(item) for item in value.values()))
    if isinstance(value, list):
        return set().union(*(strings(item) for item in value)) if value else set()
    return {value} if isinstance(value, str) else set()


def test_text_from_a_model_reaches_the_page_as_data_and_only_as_data():
    layout, events, results = hostile_run()
    address, template = HOSTILE[7], HOSTILE[9]
    page = player.build_player(layout, {template: events, HOSTILE[0]: events}, results=results,
                               title=address, view="schematic")
    block, data = split(page)
    # The page is the constant page around one block, and the block cannot hold a tag,
    # an entity, a closing script or an address: every such character is escaped.
    assert not set("<>&\n") & set(block)
    assert not re.search(r"(?<!\\)/", block)       # every slash is written as backslash-slash
    # The theme pick in the head, the words (D1056), the data block and the drawer (D703).
    assert page.lower().count("<script") == 4 and page.lower().count("</script") == 4
    no_address(page)
    # ... and every string comes back exactly as the model had it.
    found = strings(data)
    for text in HOSTILE:
        assert text in found or text.upper() in found, text
    assert data["title"] == address and data["scenarios"] == [template, HOSTILE[0]]
    scene = data["runs"][template]["scene"]
    assert [b["name"] for b in scene["blocks"]] == [HOSTILE[1], "submodel_7"]
    assert scene["blocks"][1]["label"] == HOSTILE[0]
    assert scene["types"][0] == {"name": HOSTILE[2].upper(), "shape": HOSTILE[3].lower(),
                                 "color": "#808080"}       # an unknown colour is never passed on: it draws grey (D1674)
    assert scene["resources"] == [HOSTILE[4]] and scene["fleets"] == [HOSTILE[8]]
    assert [level["name"] for level in scene["levels"]] == [HOSTILE[6], HOSTILE[5]]
    assert {row[0] for row in data["kpis"]} == {"system/" + HOSTILE[0], "user/" + HOSTILE[1]}
    # A number that is not finite is null, not a token JSON does not have.
    assert "NaN" not in block and "Infinity" not in block
    assert data["runs"][template]["frames"][-1]["lv"] == {"0": None, "1": 2.0}


def test_the_script_puts_text_on_the_page_only_as_text():
    """The other half of the proof: no name can become an element, an attribute or
    code, because the script has no way to make one from a string."""
    # The one message out (D968): a plan's frame tells the viewer its height, a number and nothing else.
    one = 'window.parent.postMessage(["height", height], "*");'
    assert player.SCRIPT.count(one) == 1
    # And a constant one (#1938): the frame has drawn, which carries nothing at all.
    drawn = 'window.parent.postMessage(["drawn"], "*");'
    assert player.SCRIPT.count(drawn) == 1
    script = player.SCRIPT.replace(one, "").replace(drawn, "")
    banned = ["innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval",
              "Function", "fetch", "XMLHttpRequest", "WebSocket", "EventSource", "import",
              "setAttribute", "srcdoc", "location", "cookie", "sessionStorage",
              "navigator", "postMessage", "open", "setTimeout", "setInterval", "Worker",
              "importScripts", "RTCPeerConnection", "createElementNS", "indexedDB"]
    assert [word for word in banned if re.search(rf"\b{re.escape(word)}\b", script)] == []
    # Storage holds one thing, the reader's light or dark, under one constant key (D703).
    stored = re.findall(r"localStorage\.(\w+)\(([^)]*)\)", script + player.THEME)
    assert stored and all(args.startswith('"naga-theme"') for _call, args in stored)
    assert {call for call, _args in stored} == {"getItem", "setItem", "removeItem"}
    assert "//" not in script and "\\" not in script       # block comments only, no escapes
    assert len(re.findall(r"\.src\b", script)) == 1       # the one place a picture is loaded
    # One place makes elements, from a tag written in the script itself.
    assert script.count("createElement") == 1 and "document.createElement(tag)" in script
    tags = set(re.findall(r"\badd\(([^,)]*)", script))
    # <wbr>: a line-break opportunity after a "/" of a KPI key (#1761), no content.
    # <details>, <summary>, <ul>, <li>: the trust card's folded warnings (S4-07), constant tags.
    assert tags == {"tag", '"div"', '"span"', '"tr"', '"th"', '"td"', '"button"', '"option"', '"wbr"',
                    '"details"', '"summary"', '"ul"', '"li"'}
    # Rule 13: the drawer reads the tape and never a trace event.
    named = [kind for kind in sorted(trace_module._RECORDED_EVENTS)
             if re.search(rf"\b{kind}\b", script)]
    assert named == []


def test_the_policy_pins_the_one_script_and_refuses_every_request(tmp_path):
    out = tmp_path / "run.html"
    player.build_player(*recorded("two_cell_line.json")[:1], {BASELINE: []}, path=out)
    page = out.read_bytes().decode("ascii")
    assert b"\r" not in out.read_bytes()
    policy = re.search(r'<meta http-equiv="Content-Security-Policy" content="([^"]*)">', page)
    script = re.search(r"<script>(.*)</script>", page, re.S).group(1)
    theme = re.search(r'<script id="theme-pick">(.*?)</script>', page, re.S).group(1)
    style = re.search(r"<style>(.*)</style>", page, re.S).group(1)
    assert theme == player.THEME and page.index(theme) < page.index("<body>")
    assert policy.group(1) == (f"default-src 'none'; img-src data:; style-src 'sha256-{_digest(style)}'; "
                               f"script-src 'sha256-{_digest(theme)}' 'sha256-{_digest(script)}'; "
                               "base-uri 'none'; form-action 'none'")
    assert page.count("<style") == 1 and page.count("<script>") == 1 and " style=" not in page
    assert page.index("Content-Security-Policy") < page.index("<style") < page.index("<script")
    assert page.startswith("<!doctype html>") and '<meta charset="utf-8">' in page[:120]


def _digest(text: str) -> str:
    return base64.b64encode(hashlib.sha256(text.encode("utf-8")).digest()).decode("ascii")


# -- the look (D697) ------------------------------------------------------------------
def test_tokens_colour_the_page_and_stay_pinned():
    layout, recorder = recorded("two_cell_line.json")
    plain = player.build_player(layout, {BASELINE: recorder}, samples=50)
    tokens = {"accent": "#AB12CD", "page": "#101010", "radius": "12", "font": "Georgia, serif"}
    branded = player.build_player(layout, {BASELINE: recorder}, samples=50, tokens=tokens)
    style = re.search(r"<style>(.*)</style>", branded, re.S).group(1)
    assert "--accent: #AB12CD;" in style and "--page: #101010;" in style
    assert "--radius: 12px;" in style and "--font: Georgia, serif;" in style
    assert "--accent: #AB12CD;" not in plain and "--accent: #2f6fe0;" in plain   # the console's
    assert f"style-src 'sha256-{_digest(style)}'" in branded
    # The data block is the same: the look is the style sheet's, not the tape's.
    assert split(plain)[0] == TABS.sub("", branded)[len(player.page_shell(tokens={"accent": "#AB12CD", "page": "#101010",
                                      "radius": "12", "font": "Georgia, serif"}).split("__TAPE__")[0]):]\
        .split("</script>")[0]
    for bad in ({"accent": "red;}</style><script>"}, {"font": "x</style>"}, {"radius": "1e9"},
                {"accent": "#12345"}, {"colour": "#123456"}, {"ink": None},
                {"light": {}, "dark": {"ink": "#12345"}}, {"dark": {"font": "Arial"}}):
        with pytest.raises(ValueError):
            player.build_player(layout, {BASELINE: recorder}, tokens=bad)


def test_the_page_has_a_light_and_a_dark_look_from_the_console_palette():
    """D703: two token sets, the spec's palette exactly; the browser's setting picks one
    and the page's switch overrides it, all in the one pinned style sheet."""
    light, dark = player.DEFAULT_TOKENS["light"], player.DEFAULT_TOKENS["dark"]
    assert [light[k] for k in ("page", "panel", "raised", "line", "ink", "muted", "dim", "accent",
                               "yours", "base", "third", "run", "blocked", "down", "idle")] == [
        "#f4f6fa", "#ffffff", "#eef1f6", "#dde2ea", "#1a1f2b", "#586377", "#6b7588", "#2f6fe0",
        "#2f6fe0", "#c56a12", "#0e8c7e", "#0a8a78", "#c99400", "#d23f4a", "#6b7588"]
    assert [dark[k] for k in ("page", "panel", "raised", "line", "ink", "muted", "dim", "accent",
                              "yours", "base", "third", "run", "blocked", "down", "idle")] == [
        "#151b26", "#1c2331", "#242d3e", "#313c51", "#e6ebf3", "#9aa6b8", "#76839a", "#2f6fe0",
        "#4a8af4", "#d47a24", "#16a08f", "#2fa58f", "#d39a2e", "#ef5f57", "#76839a"]
    assert player.check_tokens(None) == player.DEFAULT_TOKENS
    # One flat set is the light look (the shape before D703), worn over the default dark.
    flat = player.check_tokens({"accent": "#AB12CD"})
    assert flat["light"]["accent"] == "#AB12CD" and flat["dark"] == dark
    both = player.check_tokens({"light": {"ink": "#000000"}, "dark": {"ink": "#FFFFFF"}})
    assert (both["light"]["ink"], both["dark"]["ink"]) == ("#000000", "#FFFFFF")
    css = player.style_sheet(both)
    root, media, switched = css.split("\n")[:3]
    assert root.startswith(":root {") and "--ink: #000000;" in root and "color-scheme: light;" in root
    assert media.startswith("@media (prefers-color-scheme: dark) { :root:not([data-theme=light]) {")
    assert switched.startswith(":root[data-theme=dark] {")
    for rule in (media, switched):
        assert "--ink: #FFFFFF;" in rule and "--page: #151b26;" in rule and "color-scheme: dark;" in rule
        assert "--font" not in rule and "--radius" not in rule     # the light set's alone
    # Every colour on the page is a token: a rule names no colour of its own.
    rules = css.split("\n", 3)[3]
    assert not re.search(r"#[0-9A-Fa-f]{3,6}\b", rules)


def _rows(data, scenario):
    return {row["label"]: row for row in data["results"][scenario]}


def test_the_results_are_the_dashboards_with_intervals_and_a_word_for_each_change():
    """Goal 6: per dashboard result, this scenario and the baseline as 95% intervals, the
    target, and the change as a word ("better"/"worse" when the direction is known)."""
    from nagasim.experiments import run_scenarios
    layout = api.load_layout(SERVER)
    layout["dashboard"] = {"results": [
        {"kpi": "system/Avg Queue Length", "label": "Queue (customers)"},
        {"kpi": "system/Avg WIP", "label": ""},
        {"kpi": "system/Avg Throughput Time", "label": "Time"}]}
    layout["scenarios"] = [{"name": "Two servers", "overrides": [
        {"path": "resources.Server.capacity", "value": 2}]}]
    result = run_scenarios(layout, ["Two servers"], replications=3, seed=1, workers=1)
    # The author's direction and target (D706, validated by the schema from G2 on) are
    # read from the dashboard as they are.
    layout["dashboard"]["results"][0].update(better="lower", target=0.5)
    recordings = {name: recorded("single_server.json")[1] for name in (BASELINE, "Two servers")}
    _block, data = split(player.build_player(layout, recordings, experiment=result, samples=50))
    assert [row["label"] for row in data["results"][BASELINE]] == ["Queue (customers)", "Avg WIP", "Time"]
    table = result.comparison(kpis=["system/Avg Queue Length"]).set_index("Scenario")
    base, two = _rows(data, BASELINE)["Queue (customers)"], _rows(data, "Two servers")["Queue (customers)"]
    assert base["base"] is None and base["verdict"] is None and base["delta_pct"] is None
    assert two["yours"]["mean"] == pytest.approx(table.loc["Two servers", "Mean"])
    assert (two["yours"]["lo"], two["yours"]["hi"]) == pytest.approx(
        (table.loc["Two servers", "LB"], table.loc["Two servers", "UB"]))
    assert two["base"] == base["yours"] and two["target"] == 0.5 and two["better"] == "lower"
    diff = two["yours"]["mean"] - base["yours"]["mean"]
    assert two["delta_pct"] == pytest.approx(100 * diff / base["yours"]["mean"])
    word = ("better" if diff < 0 else "worse") if table.loc["Two servers", "Significant"] else "no clear change"
    assert two["verdict"] == word
    # No known direction: a direction word; a known one (the generated KPIs): better or worse.
    assert _rows(data, "Two servers")["Avg WIP"]["verdict"] in ("higher", "lower", "no clear change")
    assert _rows(data, "Two servers")["Avg WIP"]["better"] is None
    assert _rows(data, "Two servers")["Time"]["better"] == "lower"
    assert _rows(data, "Two servers")["Time"]["verdict"] in ("better", "worse", "no clear change")
    # The trust card: the law checks of each scenario's run, the warm-up, the precision.
    from nagasim import laws
    trust = data["trust"]["Two servers"]
    found = laws.summary(laws.checks(api.load_layout(SERVER) | {"scenarios": []}, result.results[BASELINE]))
    assert data["trust"][BASELINE]["laws_pass"] == found["passed"]
    assert data["trust"][BASELINE]["laws_warn"] == len(found["partial"])
    assert trust["replications"] == 3 and trust["warmup"] == float(layout["simulation"].get("warmup") or 0)
    assert trust["half_width_pct"] == pytest.approx(
        50 * (two["yours"]["hi"] - two["yours"]["lo"]) / two["yours"]["mean"])


def test_a_page_without_results_shows_none_and_a_plain_run_has_no_change_word():
    layout, recorder = recorded("single_server.json")
    assert "dashboard" not in layout
    results = api.run_model(layout, replications=2, run_length=200, warmup=0)
    _block, data = split(player.build_player(layout, {BASELINE: recorder}, results=results))
    # No dashboard: the generated results, with readable labels; one run has no baseline.
    rows = data["results"][BASELINE]
    assert [row["label"] for row in rows] == ["Avg Throughput Time", "Throughput (per time unit)",
                                              "Avg WIP (Little)", "Avg Resource Usage %"]
    assert all(row["base"] is None and row["verdict"] is None and row["target"] is None for row in rows)
    assert all(row["yours"]["lo"] <= row["yours"]["mean"] <= row["yours"]["hi"] for row in rows)
    assert data["trust"][BASELINE]["replications"] == 2 and data["unit"] == "minutes"
    _block, data = split(player.build_player(layout, {BASELINE: recorder}))
    assert data["results"] is None and data["trust"] is None      # nothing to show: no panel


def test_the_bottleneck_is_where_the_tape_waited_most_and_why():
    """D705: the block with the most entity-time waiting, and the share of it while that
    block was down or blocked; none when nothing waited."""
    blocks = [{"name": "in"}, {"name": "a", "q": 1}, {"name": "b"}]
    frames = [{"n": [0, 2, 1], "s": [0, 1, 1], "st": ["", "busy", "busy"]},
              {"n": [0, 5, 3], "s": [0, 1, 0], "st": ["", "down", "blocked"]},
              {"n": [0, 1, 0], "s": [0, 1, 0], "st": ["", "busy", "idle"]},
              {"n": [0, 0, 0], "s": [0, 0, 0]}]
    run = {"t": [0.0, 10.0, 20.0, 40.0], "frames": frames, "scene": {"blocks": blocks}}
    # a: 1 x 10 + 4 x 10 = 50 waited, 40 of it down; b: 0 + 3 x 10 = 30, all blocked.
    assert player._neck(run) == {"block": 1, "wait": 50 / 40, "down": 0.8, "blocked": 0.0}
    for frame in frames:
        frame["s"] = frame["n"]
    assert player._neck(run) is None


def test_a_recorded_line_with_failures_names_its_bottleneck():
    layout, recorder = recorded("machine_with_breakdowns.json")
    _block, data = split(player.build_player(layout, {BASELINE: recorder}, samples=250))
    neck = data["runs"][BASELINE]["neck"]
    assert neck["wait"] > 0 and 0 < neck["down"] <= 1
    scene = data["runs"][BASELINE]["scene"]
    # Its lane is the block's own resource (#840: kept among the lanes shown).
    owner = next(b for b in layout["blocks"] if b["name"] == scene["blocks"][neck["block"]]["name"])
    assert scene["resources"][neck["res"]] == owner["params"]["resource_name"]


# -- only the tape leaves the machine -------------------------------------------------
def test_the_file_holds_the_tape_and_nothing_else_of_the_model_or_the_machine(tmp_path):
    layout, recorder = recorded("warehouse_forklifts.json")
    private = {**layout,
               # Pictures a model may carry: the engine reads none of them (D198).
               "entities": [{**row, "graphic": SAFE} for row in layout["entities"]],
               "fleets": [{**row, "graphic": SAFE} for row in layout["fleets"]],
               "submodels": {"asset": {"info": {"graphics": {"states": {"idle": SAFE}}},
                                       "blocks": [], "links": []}},
               "info": {"author": "Author Sentinel", "notes": str(Path.home() / "notes.txt")},
               "background": {"path": str(Path.home() / "plans" / "floor-sentinel.png")},
               "data_sources": [{"name": "erp", "kind": "json_url",
                                 "location": "https://erp.internal.example/api?token=SECRET-TOKEN"}],
               "data_bindings": [{"source": "erp", "target": "resources.Forklifts.capacity",
                                  "column": "column-sentinel"}],
               "variables": [{"name": "v", "initial": "EXPRESSION_SENTINEL + 1"}]}
    results = api.run_model(layout, replications=2, run_length=60, warmup=0)
    out = tmp_path / "private-out-sentinel.html"
    page = player.build_player(private, {BASELINE: recorder}, results=results,
                               title="shared", samples=250, path=out)
    plain = page.replace("\\/", "/").replace("\\\\", "\\")
    for secret in (str(Path.home()), Path.home().as_posix(), "Author Sentinel", "notes.txt",
                   "floor-sentinel", "erp.internal.example", "SECRET-TOKEN", "column-sentinel",
                   "EXPRESSION_SENTINEL", "private-out-sentinel", "json_url", "holding_cost",
                   "dist_params", "svg", "w3.org"):
        assert secret not in plain, secret
    _block, data = split(page)
    assert set(data) == {"title", "scenarios", "runs", "kpis", "results", "trust", "unit", "unit_s",
                         "pics", "art", "start"}
    assert set(data["runs"][BASELINE]) <= {"scene", "t", "frames", "truncated", "events",
                                           "seed", "of", "neck"}
    assert data["pics"] == []       # the engine reads no picture from a model (D198)
    assert all(row[0].startswith(("system/", "user/")) for row in data["kpis"])


def test_a_picture_is_the_callers_checked_svg_as_a_data_image():
    layout, recorder = recorded("two_cell_line.json")
    name = layout["blocks"][0]["name"]
    unsafe = SAFE.replace("<rect", '<script>alert(1)</script><rect')
    handler = SAFE.replace("<rect", '<rect onload="alert(1)"')
    unsized = SAFE.replace(' width="24" height="24">', ">")
    pictures = {"blocks": {name: {"size": (160, 80), "states": {"idle": SAFE, "busy": unsafe}},
                           "other": {"size": (1, 1), "states": {"idle": handler}}},
                "entities": {"DEFAULT": SAFE, "BAD": unsized},
                "fleets": {"Trucks": "not an svg"},
                "fills": {"Tank": (name, 50)}}
    page = player.build_player(layout, {BASELINE: recorder}, pictures=pictures, samples=250)
    _block, data = split(page)
    assert data["pics"] == ["data:image/svg+xml;base64," + base64.b64encode(SAFE.encode()).decode()]
    assert data["art"] == {"blocks": {name: {"w": 160.0, "h": 80.0, "states": {"idle": 0}}},
                           "types": {"DEFAULT": 0}, "fleets": {}, "fills": {"Tank": [name, 50.0]}}
    no_address(page)                    # the SVG's own namespace address is inside the base64
    assert "w3.org" not in page and "alert" not in page.replace(player.SCRIPT, "")


# -- replications ---------------------------------------------------------------------
def test_this_run_and_all_replications_are_separate_and_labelled():
    layout, recorder = recorded("single_server.json")
    results = api.run_model(SERVER, replications=4, seed=7, run_length=200, warmup=0)
    _block, data = split(player.build_player(layout, {BASELINE: recorder}, results=results))
    run = data["runs"][BASELINE]
    assert (run["seed"], run["of"]) == (7, 4)
    flat = flatten_kpis(results)
    rows = {row[0]: row for row in data["kpis"]}
    # S4-09: bookkeeping rows (truncation flags, costs zero in every replication) are left out,
    # and each row carries the label a reader sees, its key kept for the cell's title.
    shown = {kpi for kpi in flat["KPI"] if kpi.startswith(("system/", "user/"))
             and not pagefmt.is_bookkeeping(kpi, flat[flat["KPI"] == kpi]["Value"])}
    assert set(rows) == shown and "system/Entity Log Truncated" not in rows
    assert rows["system/Avg Queue Length"][6] == "Avg Queue Length"
    kpi = "system/Total Entities Created"
    values = flat[flat["KPI"] == kpi].sort_values("Run")["Value"].tolist()
    assert rows[kpi][1] == BASELINE and rows[kpi][2] == pytest.approx(sum(values) / 4)
    assert rows[kpi][3] <= rows[kpi][2] <= rows[kpi][4]
    assert rows[kpi][5] == values[0]                # the recorded replication: the first seed
    single = api.run_model(SERVER, replications=1, seed=3, run_length=200, warmup=0)
    _block, data = split(player.build_player(layout, {BASELINE: recorder}, results=single))
    assert data["kpis"] is None and (data["runs"][BASELINE]["seed"], data["runs"][BASELINE]["of"]) == (3, 1)
    _block, data = split(player.build_player(layout, {BASELINE: recorder}))
    assert data["kpis"] is None and "seed" not in data["runs"][BASELINE]


# -- limits ---------------------------------------------------------------------------
def test_over_the_size_limit_the_samples_halve_and_then_the_run_is_refused(monkeypatch):
    layout, recorder = recorded("two_cell_line.json")
    sizes = {samples: len(player.build_player(layout, {BASELINE: recorder}, samples=samples))
             for samples in (1000, 500, 250)}
    assert sizes[1000] > sizes[500] > sizes[250]
    monkeypatch.setattr(player, "MAX_BYTES", sizes[500])
    _block, data = split(player.build_player(layout, {BASELINE: recorder}, samples=1000))
    assert len(data["runs"][BASELINE]["t"]) == 501
    monkeypatch.setattr(player, "MAX_BYTES", sizes[250] - 1)
    with pytest.raises(ValueError, match="at 250 samples, over the .* byte limit"):
        player.build_player(layout, {BASELINE: recorder}, samples=1000)


def test_a_truncated_trace_and_an_empty_one_still_make_a_page():
    layout, recorder = recorded("two_cell_line.json", max_events=300)
    _block, data = split(player.build_player(layout, {BASELINE: recorder}, samples=250))
    run = data["runs"][BASELINE]
    assert run["truncated"] is True and run["events"] == 300 and run["t"][-1] < 200
    _block, data = split(player.build_player(layout, {BASELINE: []}))
    assert data["runs"][BASELINE]["t"] == [0.0]
    with pytest.raises(ValueError, match="at least one recorded run"):
        player.build_player(layout, {})


def test_two_builds_are_the_same_bytes():
    layout, recorder = recorded("warehouse_forklifts.json")
    assert player.build_player(layout, {BASELINE: recorder}, title="t", samples=300) \
        == player.build_player(layout, {BASELINE: recorder}, title="t", samples=300)


# -- the exporter and the command line ------------------------------------------------
def test_the_player_is_an_exporter_that_needs_the_trace(tmp_path):
    entry = EXPORTER_REGISTRY["player"]
    assert (entry.name, entry.extension, entry.needs_trace) == ("player", ".html", True)
    assert [name for name, other in EXPORTER_REGISTRY.items() if other.needs_trace and name != "usd"] == ["player"]   # the product adds `usd` (D745)
    with pytest.raises(ValueError, match="--player"):
        entry.write({}, tmp_path / "none.html", layout={})
    assert list(tmp_path.iterdir()) == []


def test_naga_run_player_writes_the_one_file_it_was_asked_for(tmp_path, capsys):
    """The I/O surface (ARCHITECTURE section 6, rule 10): one file, at the caller's
    path, and nothing a model names is opened or fetched to write it."""
    short, long = tmp_path / "a" / "short.html", tmp_path / "b" / "long.html"
    short.parent.mkdir()
    long.parent.mkdir()
    run = [SERVER, "--replications", "2", "--run-length", "100", "--warmup", "0"]
    assert api.main([*run, "--player", str(short)]) == 0
    assert api.main([*run, "--export", f"player:{long}"]) == 0
    assert "player written to" in capsys.readouterr().out
    assert short.read_bytes() == long.read_bytes()
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) \
        == ["a", "a/short.html", "b", "b/long.html"]
    _block, data = split(short.read_text(encoding="ascii"))
    assert data["title"] == "Single server (M/M/1)" and data["runs"][BASELINE]["of"] == 2
    no_address(short.read_text(encoding="ascii"))



# -- scenarios (D200) -----------------------------------------------------------------
def test_scenarios_share_one_file_each_drawn_on_its_own_layout():
    """Review focus: a scenario may move a node or change a fleet's size, so each run
    is drawn on the layout with its own overrides, not on the baseline's."""
    from nagasim import experiments
    from nagasim.core.schema import load_layout

    layout = load_layout(str(MODELS / "warehouse_forklifts.json"))
    result = experiments.run_scenarios(layout, replications=2, seed=5, run_length=150, warmup=0)
    recordings = experiments.record_scenarios(layout, result, run_length=150, warmup=0)
    page = player.build_player(layout, recordings, experiment=result, title="forklifts",
                               view="layout", samples=250)
    no_address(page)
    _block, data = split(page)
    runs = data["runs"]
    assert data["scenarios"] == list(runs) == ["Baseline", "Four forklifts",
                                               "Dock across the yard", "FIFO dispatch"]
    assert all((run["seed"], run["of"]) == (5, 2) for run in runs.values())

    def block(name, wanted):
        return next(b for b in runs[name]["scene"]["blocks"] if b["name"] == wanted)

    def fleet_units(name):
        index = str([b["name"] for b in runs[name]["scene"]["blocks"]].index("forklift_move"))
        return {sum(count for _label, count in frame["u"][index])
                for frame in runs[name]["frames"] if index in frame.get("u", {})}

    assert block("Baseline", "Dock")["x"] == 0.0 and block("Dock across the yard", "Dock")["x"] == -70.0
    assert fleet_units("Baseline") == {3} and fleet_units("Four forklifts") == {4}
    overrides = {scenario["name"]: scenario["overrides"] for scenario in layout["scenarios"]}
    for name, run in runs.items():
        own = experiments.apply_overrides(layout, overrides.get(name, []))
        assert_tape_equals_timeline(own, recordings[name].events, run, picks=15)

    # "All replications" is the comparison table of the study, beside "this run".
    table = result.comparison()
    table = table[table["KPI"].str.startswith(("system/", "user/"))]
    kept = {row[0] for row in data["kpis"]}
    table = table[table["KPI"].isin(kept)]
    assert not any(pagefmt.is_bookkeeping(kpi) for kpi in kept)
    expected = {(row.KPI, row.Scenario): (row.Mean, row.LB, row.UB) for row in table.itertuples()}
    got = {(row[0], row[1]): row[2:5] for row in data["kpis"]}
    assert got.keys() == expected.keys() and len(got) > 40
    for key, values in expected.items():
        assert got[key] == [None if pd.isna(value) else pytest.approx(value) for value in values], key
    flat = flatten_kpis(result.results["Four forklifts"])
    first = flat[flat["Run"] == 5]
    this_run = {row[0]: row[5] for row in data["kpis"] if row[1] == "Four forklifts"}
    assert len(first) > 10
    for kpi, value in zip(first["KPI"], first["Value"]):
        if kpi in this_run:
            assert this_run[kpi] == pytest.approx(value), kpi


# -- what the file says of the model's own words, and the size refusal on the command line ---
def test_a_label_is_the_description_only_for_a_block_with_its_automatic_name():
    """The privacy text says it: the file holds labels, and for a block still carrying its
    automatic `submodel_N` name the label is the description the canvas shows in its place.
    A described block with a name of its own does not give its description away."""
    layout = {"blocks": [
        {"name": "submodel_1", "description": "Confidential line for ACME", "type": "SUBMODEL",
         "position": [0, 0], "params": {}},
        {"name": "saw", "description": "Private note about the saw", "type": "PROCESS",
         "position": [200, 0], "params": {}}], "links": []}
    page = player.build_player(layout, {BASELINE: []}, view="schematic")
    _block, data = split(page)
    assert [b["label"] for b in data["runs"][BASELINE]["scene"]["blocks"]] == [
        "Confidential line for ACME", "saw"]
    assert "Confidential line for ACME" in page and "Private note" not in page


def test_naga_run_player_reports_a_too_large_file_as_a_refusal(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(player, "MAX_BYTES", 1000)
    out = tmp_path / "big.html"
    assert api.main([SERVER, "--replications", "1", "--run-length", "50", "--warmup", "0",
                     "--player", str(out)]) == 1
    printed = capsys.readouterr().out
    assert "--export: " in printed and "byte limit" in printed and not out.exists()


PLAN = '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="60"><rect width="120" height="60"/></svg>'


def test_a_models_building_is_the_floor_plan_unless_a_background_is_given():
    """D1051: the engine draws the building (data, not a file) where a background would be, in
    the layout view: a block placed on the plan (#2092; with none it stays schematic)."""
    placed = [{"name": "a", "type": "DELAY", "layout_position": [5, 4]}]
    layout = {"building": {"extent": [2, 1, 12, 7], "rooms": [{"name": "A", "rect": [3, 2, 8, 6]}]},
              "blocks": placed}
    pics = player.with_building(layout, None)
    floor = pics["background"]
    assert (floor["x"], floor["y"], floor["w"], floor["h"]) == (2.0, 1.0, 10.0, 6.0)
    _images, art = player._art(pics)
    assert art["floor"]["w"] == 10.0
    given = {"background": {"svg": PLAN, "x": 0, "y": 0, "w": 1, "h": 1}}
    assert player.with_building(layout, given) is given
    broken = {"building": {"extent": [0, 0], "rooms": []}, "blocks": placed}
    assert player.with_building(broken, None) is None


def test_engine_commands_read_the_models_floor_plan_from_its_folder_only(tmp_path):
    """D1052: `naga run --player`/`naga viewer` read the background the model names, inside the
    model's folder, sized like the editor (units_per_metre, scale)."""
    (tmp_path / "plan.svg").write_text(PLAN, encoding="utf-8")
    model = tmp_path / "m.json"
    layout = {"background": {"path": "plan.svg", "units_per_metre": 10, "scale": 2}}
    floor = player.background_from_disk(layout, model)
    assert floor["svg"] == PLAN and (floor["w"], floor["h"]) == (24.0, 12.0)
    png = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + (300).to_bytes(4, "big") + (200).to_bytes(4, "big")
    (tmp_path / "plan.png").write_bytes(png + b"\x00" * 20)
    floor = player.background_from_disk({"background": {"path": "plan.png"}}, model)
    assert floor["image"].startswith("data:image/png;base64,") and floor["w"] == 50.0
    (tmp_path.parent / "outside.svg").write_text(PLAN, encoding="utf-8")
    assert player.background_from_disk({"background": {"path": "../outside.svg"}}, model) is None
    assert player.background_from_disk({"background": {"path": "missing.svg"}}, model) is None


def test_naga_run_player_draws_the_models_floor_plan(tmp_path):
    """D1052, in the layout view only (#2207): a schematic page fits canvas units, so a plan in
    metres there would shrink to a corner; it draws no plan."""
    layout = json.loads(Path(SERVER).read_text(encoding="utf-8"))
    layout["background"] = {"path": "plan.svg", "units_per_metre": 10}
    (tmp_path / "plan.svg").write_text(PLAN, encoding="utf-8")
    out = tmp_path / "p.html"
    for network, floor in ((None, None), ({"nodes": [{"name": "n", "x": 0, "y": 0}]}, 12.0)):
        if network:
            layout["network"] = network         # a node: the layout view
        (tmp_path / "m.json").write_text(json.dumps(layout), encoding="utf-8")
        assert api.main([str(tmp_path / "m.json"), "--replications", "1", "--run-length", "20", "--warmup", "0",
                         "--player", str(out)]) == 0
        _block, data = split(out.read_text(encoding="utf-8"))
        assert (data["art"].get("floor") or {}).get("w") == floor and len(data["pics"]) == (floor is not None)


def test_naga_scenarios_player_reports_a_too_large_file_as_a_refusal(tmp_path, monkeypatch, capsys):
    from nagasim import experiments

    monkeypatch.setattr(player, "MAX_BYTES", 1000)
    out = tmp_path / "big.html"
    assert experiments.main([str(MODELS / "warehouse_forklifts.json"), "--replications", "1",
                             "--run-length", "50", "--warmup", "0", "--scenario",
                             "Four forklifts", "--player", str(out)]) == 1
    printed = capsys.readouterr().out
    assert "--player: " in printed and "byte limit" in printed and not out.exists()


def test_1785_no_bottleneck_where_nothing_waits():
    """S4-15: "Bottleneck: Process 75 - 0 waiting on average" named a block where nothing waited
    worth a word; under 0.05 waiting on average (shown as 0.0) there is no bottleneck, and the page
    says so in both languages."""
    blocks = [{"name": "in"}, {"name": "a"}]
    frames = [{"n": [0, 1], "s": [0, 1], "st": ["", "busy"]}, {"n": [0, 2], "s": [0, 1], "st": ["", "busy"]},
              {"n": [0, 0], "s": [0, 0]}]
    run = {"t": [0.0, 99.0, 100.0, 101.0], "frames": frames, "scene": {"blocks": blocks}}
    assert player._neck(run) is None                       # 1 x 1 over 101: 0.0099 waiting on average
    for language in pagetext.LANGUAGES:
        assert pagetext.table(language)["player.no_neck"]
    assert 'tr("player.no_neck")' in player.SCRIPT


def test_cut_notice_beside_the_clock():
    """S4-15: a recording cut at its event limit says so beside the clock, not only in a closed fold."""
    page = player.page_shell()
    assert '<span id="clock"></span><span id="cut"' in page
    assert 'el("cut").hidden = !current.truncated' in player.SCRIPT


def test_trust_card_folds_the_warning_text_and_words_a_poor_precision(monkeypatch):
    """S4-07: "1 warning" with no text, "+-88.8%" with no judgement. The card carries each
    warning as a plain sentence (no law names) and a word for a precision past ROUGH_PCT."""
    from nagasim import laws

    found = [{"name": "initial bias", "verdict": "partial", "why": "MSER-5 ...", "law": "initial bias"},
             {"name": "little (resource): Server", "verdict": "partial", "why": "...", "law": "little (resource)"},
             {"name": "censoring", "verdict": "passed", "why": "", "law": "censoring"}]
    monkeypatch.setattr(laws, "checks", lambda model, frames, **_kw: found)
    rows = {BASELINE: [{"yours": {"mean": 10.0, "lo": 1.0, "hi": 19.0}}]}
    card = player.trust_card({"blocks": []}, object(), None, [BASELINE], {}, rows, {BASELINE: (0, 5)})[BASELINE]
    assert card["laws_warn"] == 2 and card["rough"] is True
    assert card["laws_why"] == [{"law": "initial_bias", "name": ""}, {"law": "little_resource", "name": "Server"}]
    for language in pagetext.LANGUAGES:
        words = pagetext.table(language)
        for law in ("offered_load", "utilisation", "little_resource", "initial_bias", "flow_conservation",
                    "censoring", "little_system"):
            text = words[f"trust.why.{law}"]
            assert "MSER" not in text and "Little" not in text
        assert words["trust.rough"]
    assert 'tr("trust.why." + why.law' in player.CSS + player.SCRIPT + player.style_sheet() or \
        'tr("trust.why." + why.law' in player.page_shell()
    rows[BASELINE][0]["yours"].update(lo=9.5, hi=10.5)
    assert player.trust_card({"blocks": []}, object(), None, [BASELINE], {}, rows, {BASELINE: (0, 5)})[BASELINE]["rough"] is False
