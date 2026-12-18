"""What every bundled model must meet, in one place (lean item 9, S2, D2021).

One case per model in `nagasim/models/` for the static checks and one for the run; each check names itself in its
assert message, so a failure says which part of the contract broke. They were eight separate
sweeps over the same files (test_api, test_build, test_dashboard_rules x2, test_modelfmt x2,
test_plant); the 3D placement sweep needs Qt and stays in test_blocks_in_3d_models.py.

  1. fmt: the shortest file is the same model, idempotent, and the file on disk already is it (D474)
  2. hash: the model hash does not depend on the form
  3. build: the Python export, run, writes the same fmt model
  4. dashboard: the generated default validates, is deterministic and within its input cap
  5. charts: the generated charts validate and are deterministic (a model's own charts win)
  6. plant: the scaffold of the plant-data mapping checks clean, anonymous or not
  7. statistics (its own test, so the run's cost stays off the static case): a run under the
     model's own settings yields statistics, not the short-window warning
"""
import copy
import json
from pathlib import Path

import pytest

import nagasim
from nagasim import api, dashboard, modelfmt, plant, state
from nagasim import build as nb
from nagasim.core import schema
from nagasim.modelschema import SCHEMA_ID

MODELS = sorted((Path(nagasim.__file__).parent / "models").glob("*.json"))


def _check_fmt(name, path, raw):
    text = modelfmt.dumps(modelfmt.minimal(raw))
    short = json.loads(text)
    assert schema.migrate(short) == schema.migrate(raw), f"{name}: fmt changed the model"
    assert list(short)[:2] == ["$schema", "schema_version"] and short["$schema"] == SCHEMA_ID, \
        f"{name}: fmt does not lead with $schema and schema_version"
    assert modelfmt.dumps(modelfmt.minimal(short)) == text, f"{name}: fmt is not idempotent"
    assert path.read_text(encoding="utf-8") == text, f"{name}: run `naga fmt` on it (D474)"


def _check_hash(name, raw):
    assert state.model_hash(modelfmt.minimal(raw)) == state.model_hash(raw), \
        f"{name}: the model hash depends on the form"


def _check_build(name, path):
    namespace = {}
    exec(compile(nb.export_python(path), "<export>", "exec"), namespace)
    assert modelfmt.dumps(namespace["m"].to_dict()) == modelfmt.dumps(modelfmt.minimal(path)), \
        f"{name}: the Python export builds another model"


def _check_dashboard(name, doc):
    before = schema.format_problems(schema.validate_model_structured(doc))
    generated = dashboard.default_dashboard(doc)
    assert generated == dashboard.default_dashboard(copy.deepcopy(doc)), f"{name}: the default dashboard is not deterministic"
    assert json.dumps(generated) == json.dumps(dashboard.default_dashboard(doc)), \
        f"{name}: the default dashboard's key order changes"
    stored = {**doc, "dashboard": generated}
    assert schema.format_problems(schema.validate_model_structured(stored)) == before, \
        f"{name}: the default dashboard adds problems"
    assert dashboard.check_inputs(stored) == [], f"{name}: the default dashboard's inputs do not check"
    assert dashboard.merge_generated(generated, generated) == (generated, []), \
        f"{name}: merging the default dashboard into itself changes it"
    assert dashboard.resolve_dashboard(stored) == generated, f"{name}: the stored default does not resolve to itself"
    assert len(generated["inputs"]) <= dashboard.MAX_GENERATED_INPUTS, f"{name}: too many generated inputs"


def _check_charts(name, doc):
    charts = dashboard.generated_widgets(doc)
    if (doc.get("dashboard") or {}).get("widgets"):
        assert charts == [], f"{name}: the model's own charts do not win"
        return
    shown = {**doc, "dashboard": {**(doc.get("dashboard") or {}), "widgets": charts}}
    assert schema.fatal_problems(schema.validate_model_structured(shown)) == [], \
        f"{name}: a generated chart has a fatal problem"
    assert dashboard.generated_widgets(doc) == charts, f"{name}: the generated charts are not deterministic"


def _check_plant(name, doc):
    for anonymous in (False, True):
        assert plant.check(plant.scaffold(doc, anonymous=anonymous), doc) == [], \
            f"{name}: the plant scaffold (anonymous={anonymous}) does not check clean"


def _check_statistics(name, path, raw):
    """DEVLOG 2026-09-20: each example runs its own way (its warm-up, its horizon capped at
    warmup + 200, one replication); the run warning itself is the oracle, and
    test_api's `test_the_short_statistics_window_warning_really_fires` shows it fires."""
    sim = raw.get("simulation", {})
    warmup = float(sim.get("warmup") or 0.0)
    limit = float(sim.get("time_limit") or 0.0)
    horizon = min(limit, warmup + 200.0) if limit else warmup + 200.0
    results = api.run_model(str(path), replications=1, seed=0, warmup=warmup, run_length=horizon)
    metrics = dict(zip(results["system"]["Metric"], results["system"]["Value"]))
    assert "Short Statistics Window %" not in metrics, f"{name}: no post-warm-up statistic under its own settings"
    assert metrics["Simulation Time"] > 0, f"{name}: the run did not advance"
    if raw.get("flows"):                  # a purely continuous model has no entities (PHASE4 D1)
        assert not results["flow_summary"].empty, f"{name}: no flow statistics"
        assert float(results["flow_summary"]["Total"].sum()) > 0, f"{name}: the flows moved nothing"
    elif raw.get("populations"):          # an agent-based model has no entities either (PHASE5 AB-1)
        assert not results["agent_summary"].empty, f"{name}: no agent statistics"
        assert results["agent_summary"]["Max"].max() > 0, f"{name}: the agent population never grew past 0"
    else:
        assert metrics["Total Entities Created"] > 0, f"{name}: no entity was created"
        assert metrics["Total Entities Completed"] > 0, f"{name}: no entity completed"


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.stem)
def test_a_bundled_model_meets_the_contract(path):
    name = path.stem
    raw = json.loads(path.read_text(encoding="utf-8"))
    doc = schema.load_layout(path)
    _check_fmt(name, path, raw)
    _check_hash(name, raw)
    _check_build(name, path)
    _check_dashboard(name, doc)
    _check_charts(name, doc)
    _check_plant(name, doc)


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.stem)
def test_a_bundled_model_runs_under_its_own_settings(path):
    _check_statistics(path.stem, path, json.loads(path.read_text(encoding="utf-8")))

