"""Policy evaluation (D1910-D1916): policies as scenarios on paired seeds, the gap to a benchmark.

The acceptance check: each policy's mean of `user/period_cost` from one `run_scenarios` call equals
what `api.run_model(..., controllers=...)` gives that policy alone with the same seed and replications
(the DynaPlex example's measurement path), to the last digit.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from nagasim import api, examples, experiments
from nagasim.core.control import Controller
from nagasim.core.schema import ModelValidationError
from nagasim.core.stats import ci95
from nagasim.policyfile import load_policy_file

MODEL = "lost_sales_policy"
POINT = "replenish"
KPI = "user/period_cost"
TABLE = Path(__file__).parent / "data" / "lost_sales_optimal_policy.json"
SEED, REPS, LENGTH = 2000, 2, 40.0
BENCH = "base stock 28"


class OrderUpTo(Controller):
    """Stateless base-stock rule: order up to `level`, clipped to the actions there are."""

    def __init__(self, level: int):
        self.level = level

    def decide(self, request) -> int:
        stock, *pipeline = (int(round(x)) for x in request.observation[:4])
        return min(max(self.level - stock - sum(pipeline), 0), request.n_actions - 1)


def _policies() -> dict:
    return {BENCH: {POINT: OrderUpTo(28)}, "optimal table": {POINT: load_policy_file(TABLE)},
            "base stock 24": {POINT: OrderUpTo(24)}}


def _layout() -> dict:
    return json.loads(examples.path(MODEL).read_text(encoding="utf-8"))


def _series(results) -> list[float]:
    return list(experiments._series(experiments.flatten_kpis(results), KPI))


def test_each_policy_matches_run_model():
    policies = _policies()
    study = experiments.run_scenarios(_layout(), replications=REPS, seed=SEED, run_length=LENGTH, warmup=0,
                                      policies=policies, baseline=BENCH)
    assert study.scenarios == [BENCH, "optimal table", "base stock 24"]     # no implicit Baseline
    assert study.baseline == BENCH
    table = study.comparison(kpis=[KPI]).set_index("Scenario")
    for name, controllers in policies.items():
        alone = api.run_model(MODEL, replications=REPS, seed=SEED, run_length=LENGTH, warmup=0,
                              controllers=controllers)
        assert _series(study.results[name]) == _series(alone)
        assert table.loc[name, "Mean"] == ci95(np.asarray(_series(alone)))["mean"]
    assert table.loc[BENCH, "Gap %"] == 0.0
    base_mean = abs(table.loc[BENCH, "Mean"])
    gap = table.loc["base stock 24", "Diff vs baseline"] * 100.0 / base_mean
    assert table.loc["base stock 24", "Gap %"] == pytest.approx(gap)


def test_no_policies_runs_the_same_scenarios_as_before():
    layout = _layout()
    layout["scenarios"] = [{"name": "Long lead", "overrides": []}, {"name": "Other", "overrides": []}]
    base = experiments.schema.load_layout(layout)
    assert list(experiments._scenario_layouts(base, None)) == ["Baseline", "Long lead", "Other"]
    assert list(experiments._scenario_layouts(base, ["Other"])) == ["Baseline", "Other"]
    assert list(experiments._scenario_layouts(base, ["Other"], baseline=False)) == ["Other"]
    # with policies: every stored scenario, then the policies; the implicit Baseline only as the benchmark
    assert list(experiments._scenario_layouts(base, None, extra=["p"])) == ["Baseline", "Long lead", "Other", "p"]
    # a named benchmark runs first, so a study its budget stops still has it
    assert list(experiments._scenario_layouts(base, None, "p", extra=["p"])) == ["p", "Long lead", "Other"]
    assert list(experiments._scenario_layouts(base, ["Other"], "p", extra=["p", "q"])) == ["p", "Other", "q"]
    assert list(experiments._scenario_layouts(base, ["Other"], "Other")) == ["Other"]
    assert list(experiments._scenario_layouts(base, ["Other"], "Long lead")) == ["Long lead", "Other"]


def test_a_policy_on_a_stored_scenario_keeps_its_overrides():
    layout = _layout()
    layout["scenarios"] = [{"name": "Short run", "overrides": [{"path": "simulation.time_limit", "value": 20},
                                                               {"path": "simulation.warmup", "value": 0}]}]
    driven = experiments.run_scenarios(layout, replications=1, seed=SEED, baseline="Short run",
                                       policies={"Short run": {POINT: OrderUpTo(24)}})
    plain = experiments.run_scenarios(layout, ["Short run"], replications=1, seed=SEED, baseline="Short run")
    assert driven.scenarios == plain.scenarios == ["Short run"]
    count = driven.results["Short run"]["user_summary"].set_index("Statistic").loc["period_cost", "Count"]
    assert int(count) <= 21                                  # the scenario's own run length
    assert _series(driven.results["Short run"]) != _series(plain.results["Short run"])    # and the policy


def test_unknown_baseline_is_refused():
    with pytest.raises(ModelValidationError, match="unknown scenario: base stok 28"):
        experiments.run_scenarios(_layout(), replications=1, run_length=5, policies=_policies(),
                                  baseline="base stok 28")


def test_policies_and_controllers_together_are_refused():
    with pytest.raises(ValueError, match="not both"):
        experiments.run_scenarios(_layout(), replications=1, run_length=5, policies=_policies(),
                                  controllers={POINT: OrderUpTo(28)})


def test_policy_with_unknown_decision_point_is_refused():
    with pytest.raises(ValueError, match=r"scenario 'bad': controllers name 'replenishh'.*did you mean 'replenish'"):
        experiments.run_scenarios(_layout(), replications=1, run_length=5,
                                  policies={"bad": {"replenishh": OrderUpTo(28)}})


@pytest.mark.slow
def test_policies_in_a_pool_match_serial(monkeypatch):
    """Each pooled replication gets its own scenario's pickled controllers, never another's."""
    here = Path(__file__).resolve().parent      # so a spawned worker unpickles OrderUpTo
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(here.parent), str(here)]))
    kwargs = dict(replications=2, seed=SEED, run_length=LENGTH, warmup=0, policies=_policies(), baseline=BENCH)
    serial = experiments.run_scenarios(_layout(), workers=1, **kwargs)
    pooled = experiments.run_scenarios(_layout(), workers=2, **kwargs)
    for name in serial.scenarios:
        assert _series(serial.results[name]) == _series(pooled.results[name])


# -- the CLI, the report and the player (D1913) --------------------------------------------------------
_MODULE = '''
from nagasim.core.control import Controller
from nagasim.policyfile import load_policy_file


class OrderUpTo(Controller):
    def __init__(self, level):
        self.level = level

    def decide(self, request):
        stock, *pipeline = (int(round(x)) for x in request.observation[:4])
        return min(max(self.level - stock - sum(pipeline), 0), request.n_actions - 1)


POLICIES = {"base stock 28": {"replenish": OrderUpTo(28)},
            "optimal table": {"replenish": load_policy_file(TABLE)},
            "base stock 24": {"replenish": OrderUpTo(24)}}
BAD = {"typo": {"replenishh": OrderUpTo(28)}}
CONTROLLERS = {"replenish": OrderUpTo(28)}
'''


@pytest.fixture
def policy_module(tmp_path, monkeypatch):
    (tmp_path / "pe_policies.py").write_text(f"TABLE = {str(TABLE)!r}\n" + _MODULE, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    yield "pe_policies"
    sys.modules.pop("pe_policies", None)


def test_cli_policies_baseline_csv_and_report(policy_module, tmp_path, capsys):
    out, report = tmp_path / "c.csv", tmp_path / "r.html"
    assert experiments.main([str(examples.path(MODEL)), "--policies", policy_module, "--baseline", BENCH,
                             "--seed", str(SEED), "--replications", "2", "--run-length", "40", "--warmup", "0",
                             "--kpi", KPI, "--out", str(out), "--report", str(report)]) == 0
    printed = capsys.readouterr().out
    assert "Gap %" in printed and "optimal table" in printed and "Baseline" not in printed.split("Comparison")[0]
    import pandas as pd
    table = pd.read_csv(out)
    assert list(table.columns) == experiments.COMPARISON_COLS
    assert set(table["Scenario"]) == {BENCH, "optimal table", "base stock 24"}
    means = table[table["KPI"] == KPI].set_index("Scenario")["Mean"]
    for name, controllers in _policies().items():        # the acceptance, through the command
        alone = api.run_model(MODEL, replications=2, seed=SEED, run_length=40, warmup=0, controllers=controllers)
        assert means[name] == ci95(np.asarray(_series(alone)))["mean"]
    page = report.read_text(encoding="utf-8")
    assert "Gap to base stock 28" in page and "<th>Gap %</th>" in page


def test_cli_policies_with_controllers_exits_2(policy_module, capsys):
    assert experiments.main([str(examples.path(MODEL)), "--policies", policy_module,
                             "--controllers", policy_module]) == 2
    assert capsys.readouterr().out.strip() == "--policies: give --controllers or --policies, not both"


def test_cli_policies_unknown_decision_point_exits_2(policy_module, capsys):
    assert experiments.main([str(examples.path(MODEL)), "--policies", f"{policy_module}:BAD"]) == 2
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and out[0].startswith("--policies: scenario 'typo': controllers name 'replenishh'")


def test_policies_player_records_every_policy():
    policies = _policies()
    study = experiments.run_scenarios(_layout(), replications=1, seed=SEED, run_length=20, warmup=0,
                                      policies=policies, baseline=BENCH)
    tapes = experiments.record_scenarios(_layout(), study, run_length=20, warmup=0, policies=policies)
    assert list(tapes) == study.scenarios
    orders = {name: [e for e in tape.events if e.block == "order_decision"] for name, tape in tapes.items()}
    assert all(orders.values())
