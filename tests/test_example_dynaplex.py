"""examples/dynaplex/lost_sales_with_dynaplex.py: a DynaPlex policy checked in the bundled lost-sales model.

DynaPlex is a third-party closed binary and not a dependency here, so the end-to-end test runs only where
it is installed. What the script does without it (the agreement rule, the table policy file) is tested
always.
"""
import importlib.util
import itertools
import json
import subprocess
import sys
from pathlib import Path

import pytest

from nagasim.policyfile import load_policy_file

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples" / "dynaplex" / "lost_sales_with_dynaplex.py"
OPTIMAL_TABLE = Path(__file__).parent / "data" / "lost_sales_optimal_policy.json"


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("lost_sales_with_dynaplex", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)     # DynaPlex is imported inside its functions only
    return module


def test_agreement_rule(example):
    steady = [7.20, 7.22, 7.21, 7.23, 7.19, 7.22]
    assert example.agreement(steady, 7.2169)["verdict"] == "agrees"
    assert example.agreement([c + 1.3 for c in steady], 7.2169)["verdict"] == "OUTSIDE THE BAND"
    wide = example.agreement([6.5, 7.9, 7.2], 7.2169)      # inside, but a band this wide proves nothing
    assert wide["inside"] and wide["verdict"] == "band too wide: more runs"
    # a reference that is itself an estimate widens the band by its own error
    assert example.agreement(steady, 7.25, 0.0)["inside"] is False
    assert example.agreement(steady, 7.25, 0.02)["inside"] is True


def test_policy_file_written_by_the_example_is_the_tested_table(example, tmp_path):
    tested = json.loads(OPTIMAL_TABLE.read_text(encoding="utf-8"))
    states = itertools.product(range(33), range(9), range(9), range(9))
    table = {example.state_key(s[0], s[1:]): a for s, a in zip(states, tested["actions"])}
    for unreachable in ("32,8,8,8", "0,0,0,0", "30,8,8,0"):    # the writer must fill these with the rule
        table.pop(unreachable)
    example.write_policy_file(table, level=28, max_order=8, max_stock=32, observations=8,
                              path=tmp_path / "table.json")
    written = json.loads((tmp_path / "table.json").read_text(encoding="utf-8"))
    assert written["edges"] == tested["edges"]
    assert written["actions"][:1] == [8] and written["actions"][-1] == 0      # the rule, clipped to 0..8
    same = sum(a == b for a, b in zip(written["actions"], tested["actions"]))
    assert same >= len(tested["actions"]) - 3
    load_policy_file(tmp_path / "table.json")


def test_example_is_exported_with_the_engine():
    export_engine = pytest.importorskip("tools.export_engine")    # the exported copy has no export tool
    assert "examples/dynaplex/lost_sales_with_dynaplex.py" in export_engine.EXTRA_FILES


@pytest.mark.slow
def test_example_runs_end_to_end(tmp_path):
    pytest.importorskip("dynaplex")
    done = subprocess.run([sys.executable, str(SCRIPT), "--replications", "2", "--periods", "300",
                           "--out", str(tmp_path)], capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "best level 28" in done.stdout
    assert "the same costs, run for run" in done.stdout
    load_policy_file(tmp_path / "optimal_policy_table.json")
