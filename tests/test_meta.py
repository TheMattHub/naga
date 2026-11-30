"""Plan R Task 3 / D1560: `meta` provenance objects, engine side (spec tests, written before the code).

`meta` is an optional object on blocks, resources, schedules, tables, distributions and the
model's top level: `{"status": "data"|"uncertain"|"assumed", "source": str, "note": str}`, extra
string keys kept, at most 2,000 characters. The engine ignores it, load and save keep it
byte-identical, and a bad one is one warning, never an error.

Shared assumptions, stated once:
- "Digest" = the CSV of every result frame at 17 significant digits (tools/regress_digest.py's
  recipe), same seed, so a meta that changed one draw or one frame fails.
- A "distribution" is the uptime/downtime object of a failure (`{"distribution", "dist_params",
  "time_unit"}`); a block's own `distribution` is a bare name string with no object to hold meta,
  and the model format has no top-level pool of named distributions, so inline and pooled are the
  same case here (the brief's "pooled" is read as the shared failure distributions).
- No code name for the warning is given in the brief, so tests assert severity "warning" and that
  the text mentions "meta"; the count is exactly one per bad meta.
- Bundled models are the base so the tests need no hand-built model; they are shortened to keep
  each test under 3 s.
"""
import copy
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from nagasim import api
from nagasim.core import schema
from nagasim.core.document import ModelDocument

MODELS = Path(__file__).resolve().parents[1] / "nagasim" / "models"
META = {"status": "uncertain", "source": "plant log, Nov 2026", "note": "n=12", "owner": "ops"}

# The round-trip and digest tests below were guards before D1560 (the engine kept an unknown key
# through load, save and run); the meta check itself is the last two tests.


def _base(name):
    layout = json.loads((MODELS / f"{name}.json").read_text(encoding="utf-8"))
    sim = {**layout["simulation"], "time_limit": 300, "warmup": 0, "replications": 1}
    layout["simulation"] = sim
    return layout


def _meta(tag):
    return {**META, "note": f"{tag}; n=12"}


def _with_meta(layout):
    """A copy with a meta on every kind of part the layout has."""
    out = copy.deepcopy(layout)
    out["meta"] = _meta("model")
    for section in ("resources", "schedules", "tables", "failures"):
        for i, rec in enumerate(out.get(section, [])):
            rec["meta"] = _meta(f"{section}{i}")
    for i, block in enumerate(out["blocks"]):
        block["meta"] = _meta(f"block{i}")
    for fail in out.get("failures", []):
        for side in ("uptime", "downtime"):
            fail[side]["meta"] = _meta(side)
    for sub in (out.get("submodels") or {}).values():
        for i, block in enumerate(sub["blocks"]):
            block["meta"] = _meta(f"sub{i}")
    return out


def _digest(layout, tmp_path, name="m.json", **run):
    path = tmp_path / name
    path.write_text(json.dumps(layout), encoding="utf-8")
    results = api.run_model(str(path), **{"replications": 1, "seed": 3, **run})
    return {k: hashlib.sha256((v.to_csv(float_format="%.17g") if isinstance(v, pd.DataFrame)
                               else repr(v)).encode()).hexdigest()
            for k, v in sorted(results.items())}


@pytest.mark.parametrize("name,parts", [
    ("line_with_buffers", "blocks, resources, a failure with its uptime/downtime distributions, "
                          "a submodel definition's inner blocks, the top level"),
    ("call_centre_day", "blocks, resources, schedules, the top level"),
    ("job_shop_routed", "blocks, resources, tables, the top level"),
])
def test_meta_everywhere_leaves_the_run_unchanged(name, parts, tmp_path):
    """Same seed, same model: the result frames with `meta` on *parts* hash equal to those without.

    Assumption: the run is deterministic per seed (the digest tool relies on it). Also asserts
    the meta really was added, so the test cannot pass on a no-op helper."""
    plain = _base(name)
    marked = _with_meta(plain)
    assert marked != plain
    assert _digest(marked, tmp_path, "a.json") == _digest(plain, tmp_path, "b.json")


def test_load_then_save_keeps_every_meta_in_key_order(tmp_path):
    """Each meta object, extra key included, comes back from load+save as the same JSON text: the
    parsed objects compared as `json.dumps` text, so key order counts (not the file's spacing)."""
    marked = _with_meta(_base("line_with_buffers"))
    marked["blocks"][0]["meta"]["extra"] = "kept"
    src = tmp_path / "src.json"
    src.write_text(json.dumps(marked), encoding="utf-8")
    doc = ModelDocument.load(src)
    out = tmp_path / "out.json"
    doc.save(out)
    saved = json.loads(out.read_text(encoding="utf-8"))

    def metas(layout):
        found = [("top", layout["meta"])]
        found += [(f"block {b['name']}", b["meta"]) for b in layout["blocks"]]
        found += [(f"resource {r['name']}", r["meta"]) for r in layout["resources"]]
        found += [(f"failure {f['name']}", f["meta"]) for f in layout["failures"]]
        found += [(f"{f['name']} {s}", f[s]["meta"]) for f in layout["failures"] for s in ("uptime", "downtime")]
        return found
    assert [(k, json.dumps(v)) for k, v in metas(saved)] == [(k, json.dumps(v)) for k, v in metas(marked)]
    assert saved["blocks"][0]["meta"]["extra"] == "kept"


def test_schedules_and_tables_keep_meta_on_save(tmp_path):
    """Schedules (call_centre_day) and tables (job_shop_routed) keep their meta through load+save."""
    for name, section in (("call_centre_day", "schedules"), ("job_shop_routed", "tables")):
        marked = _with_meta(_base(name))
        src = tmp_path / f"{name}.json"
        src.write_text(json.dumps(marked), encoding="utf-8")
        out = tmp_path / f"{name}_out.json"
        ModelDocument.load(src).save(out)
        saved = json.loads(out.read_text(encoding="utf-8"))
        assert [r["meta"] for r in saved[section]] == [r["meta"] for r in marked[section]]


def test_submodel_inner_block_and_failure_distribution_meta(tmp_path):
    """Review Focus 3: meta on a block inside a submodel definition and on a distribution inside a
    resource failure is kept on save and ignored by the run.

    Assumption: line_with_buffers has a `Workstation` definition and one failure with
    uptime/downtime objects (asserted below), so both places exist."""
    plain = _base("line_with_buffers")
    assert plain["submodels"]["Workstation"]["blocks"] and plain["failures"][0]["uptime"]
    marked = copy.deepcopy(plain)
    marked["submodels"]["Workstation"]["blocks"][1]["meta"] = _meta("inner")
    marked["failures"][0]["uptime"]["meta"] = _meta("uptime")
    src = tmp_path / "src.json"
    src.write_text(json.dumps(marked), encoding="utf-8")
    out = tmp_path / "out.json"
    ModelDocument.load(src).save(out)
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["submodels"]["Workstation"]["blocks"][1]["meta"] == _meta("inner")
    assert saved["failures"][0]["uptime"]["meta"] == _meta("uptime")
    assert _digest(marked, tmp_path, "a.json") == _digest(plain, tmp_path, "b.json")


def test_upsert_record_reads_and_writes_meta(tmp_path):
    """upsert_record stores a record's meta as given and list_records returns it unchanged.

    Assumption: upsert_record works on record sections only (resources, schedules, tables ...);
    `blocks` is not one (E_UNKNOWN_SECTION), so a block's meta goes through the model JSON, which
    the next test covers. A replace is the record as given, so it carries the new meta."""
    from nagasim import agent_tools as T
    T.use_workspace(T.Workspace(tmp_path))
    assert "error" not in T.call("new_model", name="m")
    got = T.call("upsert_record", model="m", section="resources",
                 record={"name": "Server", "capacity": 2, "meta": META})
    assert "error" not in got, got
    rec = next(r for r in T.call("list_records", model="m", section="resources")["records"]
               if r["name"] == "Server")
    assert rec["meta"] == META
    T.call("upsert_record", model="m", section="resources",
           record={"name": "Server", "capacity": 2, "meta": {"status": "data"}})
    rec = T.call("list_records", model="m", section="resources")["records"][0]
    assert rec["meta"] == {"status": "data"}


def test_block_meta_round_trips_through_the_agent_tools(tmp_path):
    """A block's meta in a model file shows in get_model_json after open_model and survives
    save_model unchanged.

    Assumption: get_model_json returns the layout under "layout"."""
    from nagasim import agent_tools as T
    T.use_workspace(T.Workspace(tmp_path))
    marked = _with_meta(_base("line_with_buffers"))
    (tmp_path / "in.json").write_text(json.dumps(marked), encoding="utf-8")
    assert "error" not in T.call("open_model", path="in.json", name="m")
    shown = T.call("get_model_json", model="m")
    layout = shown["layout"]
    assert layout["blocks"][0]["meta"] == marked["blocks"][0]["meta"]
    assert "error" not in T.call("save_model", model="m", path="out.json")
    saved = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert saved["blocks"][0]["meta"] == marked["blocks"][0]["meta"]


@pytest.mark.parametrize("name", ["line_with_buffers", "call_centre_day", "job_shop_routed"])
def test_valid_meta_gives_no_warning(name):
    """A well-formed meta everywhere is silent: no problem of any severity that the same model
    without meta does not already have.

    Assumption: today each meta draws a W_UNKNOWN_KEY warning, the thing D1560 removes."""
    plain = _base(name)
    before = {(p.code, p.message) for p in schema.validate_model_structured(schema.load_layout(plain))}
    after = {(p.code, p.message) for p in
             schema.validate_model_structured(schema.load_layout(_with_meta(plain)))}
    assert after == before


BAD = {"not an object": "from a plant log",
       "a list": ["data"],
       "a non-string value": {"status": "data", "source": 7},
       "over 2,000 characters": {"status": "data", "note": "x" * 2001}}


@pytest.mark.parametrize("kind", list(BAD))
@pytest.mark.parametrize("where", ["block", "resource", "top"])
def test_bad_meta_is_one_warning_and_the_run_goes(kind, where, tmp_path):
    """One bad meta gives exactly one warning mentioning "meta", no error, and the run still goes.

    Assumption: the over-limit case is a 2,001-character note, over under any reasonable count of
    the object's size. The base model has no other `meta` problem, so the count of problems that
    mention meta is the count this one caused."""
    layout = _base("line_with_buffers")
    target = {"block": layout["blocks"][0], "resource": layout["resources"][0], "top": layout}[where]
    target["meta"] = BAD[kind]
    problems = schema.validate_model_structured(schema.load_layout(layout))
    meta_problems = [p for p in problems if "meta" in p.message.lower()]
    assert len(meta_problems) == 1, [p.as_dict() for p in problems]
    assert meta_problems[0].severity == "warning"
    # today's unknown-key warning also mentions meta; the new check is its own, one sentence
    assert meta_problems[0].code != "W_UNKNOWN_KEY", meta_problems[0].message
    assert not [p for p in problems if p.severity == "error"]
    assert _digest(layout, tmp_path) == _plain_digest(tmp_path)    # the bad meta changes nothing


_PLAIN: dict = {}


def _plain_digest(tmp_path):
    if not _PLAIN:
        _PLAIN.update(_digest(_base("line_with_buffers"), tmp_path, "plain.json"))
    return _PLAIN


def _link_delay(layout):
    return next(l for l in layout["links"] if l.get("delay"))["delay"]


def test_link_delay_meta_is_silent_kept_and_leaves_the_run_unchanged(tmp_path):
    """A link delay is a distribution object too: a valid meta there draws no problem, is kept on
    save and changes no result (decide_routing has one timed link)."""
    plain = _base("decide_routing")
    marked = copy.deepcopy(plain)
    _link_delay(marked)["meta"] = _meta("delay")
    before = {(p.code, p.message) for p in schema.validate_model_structured(schema.load_layout(plain))}
    after = {(p.code, p.message) for p in schema.validate_model_structured(schema.load_layout(marked))}
    assert after == before
    src = tmp_path / "src.json"
    src.write_text(json.dumps(marked), encoding="utf-8")
    ModelDocument.load(src).save(tmp_path / "out.json")
    saved = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert _link_delay(saved)["meta"] == _meta("delay")
    assert _digest(marked, tmp_path, "a.json") == _digest(plain, tmp_path, "b.json")


def _place(name, pick):
    layout = _base(name)
    return layout, pick(layout)


ELSEWHERE = {
    "submodel inner block": lambda: _place("line_with_buffers",
                                           lambda L: L["submodels"]["Workstation"]["blocks"][1]),
    "failure": lambda: _place("line_with_buffers", lambda L: L["failures"][0]),
    "failure uptime": lambda: _place("line_with_buffers", lambda L: L["failures"][0]["uptime"]),
    "schedule": lambda: _place("call_centre_day", lambda L: L["schedules"][0]),
    "table": lambda: _place("job_shop_routed", lambda L: L["tables"][0]),
    "link delay": lambda: _place("decide_routing", _link_delay),
}


@pytest.mark.parametrize("where", list(ELSEWHERE))
def test_bad_meta_elsewhere_is_one_w_meta_warning(where):
    """Every other place a meta may stand: a bad one is exactly one W_META warning, no error."""
    layout, target = ELSEWHERE[where]()
    target["meta"] = {"status": "data", "source": 7}
    problems = schema.validate_model_structured(schema.load_layout(layout))
    meta_problems = [p for p in problems if "meta" in p.message.lower()]
    assert [p.code for p in meta_problems] == ["W_META"], [p.as_dict() for p in problems]
    assert not [p for p in problems if p.severity == "error"]


# -- checkpoint fixes C1 and I1: every hand list of model keys takes `meta` ----------------------

def _all_metas(value, at=""):
    """{path: meta} of every `meta` key anywhere in *value* (a test walk: the models used hold no
    other key of that name)."""
    found = {}
    if isinstance(value, dict):
        for key, inner in value.items():
            if key == "meta":
                found[at or "/"] = inner
            else:
                found.update(_all_metas(inner, f"{at}/{key}"))
    elif isinstance(value, list):
        for i, inner in enumerate(value):
            found.update(_all_metas(inner, f"{at}/{i}"))
    return found


def _marked_everywhere():
    marked = _with_meta(_base("line_with_buffers"))
    marked["blocks"][0]["meta"]["extra"] = "kept"
    return marked


def test_fmt_and_the_short_save_keep_every_meta(tmp_path):
    """C1: `naga fmt` and save(short=True) admit a top-level meta and keep every meta in place."""
    from nagasim import modelfmt
    marked = _marked_everywhere()
    want = _all_metas(marked)
    assert len(want) >= 8
    path = tmp_path / "m.json"
    path.write_text(json.dumps(marked), encoding="utf-8")
    assert modelfmt.main([str(path)]) == 0
    formatted = json.loads(path.read_text(encoding="utf-8"))
    assert _all_metas(formatted) == want
    assert list(formatted)[-1] == "meta"            # after every section, in one order
    ModelDocument.load(path).save(tmp_path / "s.json", short=True)
    assert _all_metas(json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))) == want


def test_the_builder_takes_meta_and_export_python_keeps_it():
    """C1: Model(meta=) and a block method's meta= reach to_dict(); export_python then exec gives a
    model whose metas equal the source's."""
    from nagasim import build as nb
    m = nb.Model(time_limit=10, meta=_meta("model"))
    _ = m.create("c", distribution=nb.Exponential(rate=1.0), meta=_meta("c")) >> m.dispose("d")
    built = m.to_dict()
    assert built["meta"] == _meta("model") and built["blocks"][0]["meta"] == _meta("c")
    marked = schema.load_layout(_marked_everywhere())
    namespace = {}
    exec(nb.export_python(marked), namespace)
    assert _all_metas(namespace["m"].to_dict()) == _all_metas(marked)


def test_every_top_level_key_of_the_schema_is_in_each_hand_list():
    """C1: the schema's top level against the formatter's, the builder's and the document's lists,
    so the next model key cannot be left out of one of them unseen."""
    from nagasim import build as nb
    from nagasim import modelfmt
    from nagasim.core import document, sections
    from nagasim.modelschema import build_json_schema
    top = set(build_json_schema()["properties"])
    section_names = {s.name for s in sections.SECTIONS}
    assert not top - section_names - set(modelfmt.TOP_KEYS)
    by_builder = nb._TOP | {"blocks", "links", "submodels", "$schema", "schema_version"} | {
        s.name for s in sections.DOCUMENT_LISTS}
    assert not top - by_builder
    assert not top - document._HELD_KEYS - {"$schema"}     # `$schema` is the file's, kept as read


def test_top_level_meta_is_held_by_the_document_for_the_agent_tools(tmp_path):
    """I1: open_model, get_model_json, write_model, save_model keep the model's meta; validate_model
    checks it; an undo of write_model brings it back; a file with only a meta is still no model."""
    from nagasim import agent_tools as T
    T.use_workspace(T.Workspace(tmp_path))
    marked = _marked_everywhere()
    (tmp_path / "in.json").write_text(json.dumps(marked), encoding="utf-8")
    assert "error" not in T.call("open_model", path="in.json", name="m")
    layout = T.call("get_model_json", model="m")["layout"]
    assert layout["meta"] == marked["meta"]
    written = T.call("write_model", model="m", layout=layout)
    assert written["ok"], written
    assert "error" not in T.call("save_model", model="m", path="out.json")
    saved = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert _all_metas(saved) == _all_metas(schema.load_layout(marked))
    layout["meta"] = {"status": "data", "source": 7}
    T.call("write_model", model="m", layout=layout)
    codes = [p["code"] for p in T.call("validate_model", model="m")["problems"]]
    assert codes.count("W_META") == 1
    doc = T.workspace().models["m"]
    doc.undo()
    assert doc.to_layout()["meta"] == marked["meta"]
    (tmp_path / "settings.json").write_text(json.dumps({"meta": {"status": "data"}}), encoding="utf-8")
    with pytest.raises(schema.ModelValidationError):
        ModelDocument.load(tmp_path / "settings.json")


def test_a_model_without_meta_saves_as_before(tmp_path):
    """I1: the document's new part is left out of a save when unset (#226's rule)."""
    plain = _base("line_with_buffers")
    (tmp_path / "in.json").write_text(json.dumps(plain), encoding="utf-8")
    ModelDocument.load(tmp_path / "in.json").save(tmp_path / "out.json")
    assert "meta" not in json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))


# -- checkpoint fixes M1, M3, M4 -----------------------------------------------------------------

def test_an_unknown_status_is_one_w_meta_warning():
    """M1 (point b): a status outside data/uncertain/assumed is one W_META, case "status"."""
    layout = _base("line_with_buffers")
    layout["blocks"][0]["meta"] = {"status": "estimated", "source": "plant log"}
    found = [p for p in schema.validate_model_structured(schema.load_layout(layout)) if p.code == "W_META"]
    assert [p.fields["case"] for p in found] == ["status"]


def test_stripped_removes_every_meta_and_nothing_else():
    """M3: what a shared page ships: every meta the schema places is gone, the rest is untouched."""
    from nagasim.core import meta
    for name in ("line_with_buffers", "decide_routing", "call_centre_day", "job_shop_routed"):
        plain = _base(name)
        marked = _with_meta(plain)
        if name == "decide_routing":
            _link_delay(marked)["meta"] = _meta("delay")
        assert _all_metas(marked) and meta.stripped(marked) == plain
        assert _all_metas(marked)       # a copy: the layout given keeps its metas


def test_stripped_also_removes_a_meta_the_schema_does_not_place():
    """Final review M4: a meta on an entity type, a scenario or inside a block's params is not
    shipped either."""
    from nagasim.core import meta
    plain = _base("line_with_buffers")
    marked = copy.deepcopy(plain)
    marked["entities"] = [{"name": "part", "meta": _meta("entity")}]
    marked["scenarios"] = [{"name": "s", "meta": _meta("scenario")}]
    marked["blocks"][1]["params"]["meta"] = _meta("params")
    out = meta.stripped(marked)
    assert '"meta":' not in json.dumps(out, separators=(",", ":"))
    assert out["blocks"] == plain["blocks"] and out["entities"] == [{"name": "part"}]
    named = meta.stripped({"submodels": {"meta": {"blocks": [], "meta": _meta("def")}}})
    assert named == {"submodels": {"meta": {"blocks": []}}}        # a definition named "meta" stays


@pytest.mark.slow
def test_meta_leaves_a_pooled_run_unchanged(tmp_path):
    """M4: "pooled" is how replications run (api.run_model with workers): three replications on
    two workers, with meta everywhere, give the plain model's frames."""
    plain = _base("line_with_buffers")
    run = {"replications": 3, "workers": 2}
    assert (_digest(_with_meta(plain), tmp_path, "a.json", **run)
            == _digest(plain, tmp_path, "b.json", **run))
