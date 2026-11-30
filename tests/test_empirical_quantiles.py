"""Plan R task 4 (D1562): the `quantiles` form of EmpiricalContinuous.

`{"quantiles": [q0, ..., qn]}` is n+1 rising edges with probability 1/n per bin, so
`quantiles: [0, 1, 2, 4]` equals `values: [0, 1, 2, 4], probs: [1/3, 1/3, 1/3]` and, with
one seed, draws identical numbers. Refusal = the existing E_DIST_PARAM_VALUE problem from
validation (today's `values` form has no such check, so this is the one new check the
brief names: "the existing distribution error"); sampling must never ZeroDivisionError.
"""
from __future__ import annotations

import numpy as np
import pytest
from conftest import chain, create, delay, dispose, layout

from nagasim.core.distributions import StochasticDistribution
from nagasim.core.schema import validate_model_structured



def _draws(params, n=1000, seed=7):
    dist = StochasticDistribution("EmpiricalContinuous", params)
    rng = np.random.default_rng(seed)
    return [dist.sample(rng) for _ in range(n)]


def _problems(params):
    block = delay()
    block["params"] = {"distribution": "EmpiricalContinuous", "dist_params": params}
    doc = layout([create(), block, dispose()], chain(create(), block, dispose()))
    return validate_model_structured(doc)


def test_quantiles_sample_identically_to_edges_with_equal_probs():
    a = _draws({"quantiles": [0, 1, 2, 4]})
    b = _draws({"values": [0, 1, 2, 4], "probs": [1 / 3, 1 / 3, 1 / 3]})
    assert a == b and len(a) == 1000
    assert all(0 <= x <= 4 for x in a)


def test_different_seed_gives_different_draws():
    """Guards the test above against a constant sampler."""
    assert _draws({"quantiles": [0, 1, 2, 4]}, seed=1) != _draws({"quantiles": [0, 1, 2, 4]}, seed=2)


def test_a_model_using_quantiles_validates_with_no_error():
    errors = [p.code for p in _problems({"quantiles": [0, 1, 2, 4]}) if p.code.startswith("E_")]
    assert errors == []


@pytest.mark.parametrize("quantiles", [[0, 2, 1, 4], [4, 3, 2, 0], [5], [], [0, 1, 1, 2], [3, 3]],
                         ids=["falling-middle", "falling", "one-edge", "empty",
                              "repeated-edge", "all-equal"])
def test_bad_edges_are_refused_with_the_distribution_error(quantiles):
    codes = [p.code for p in _problems({"quantiles": quantiles})]
    assert "E_DIST_PARAM_VALUE" in codes


@pytest.mark.parametrize("quantiles", [[0, 1, 1, 2], [3, 3]], ids=["repeated-edge", "all-equal"])
def test_zero_width_bin_never_divides_by_zero(quantiles):
    # the sampler raises nothing (a zero-width bin draws its edge); validation owns the refusal
    draws = _draws({"quantiles": quantiles}, n=50)
    assert all(quantiles[0] <= x <= quantiles[-1] for x in draws)
    assert "E_DIST_PARAM_VALUE" in [p.code for p in _problems({"quantiles": quantiles})]


def _both(problems):
    return [p for p in problems if p.code == "W_EMPIRICAL_CONTINUOUS" and p.fields.get("case") == "both"]


def test_quantiles_beside_typed_values_and_probs_warns_once():
    """Final review I1: quantiles wins, so values/probs a person typed beside it are named."""
    found = _both(_problems({"values": [100, 200], "probs": [1.0], "quantiles": [0, 1, 2, 4]}))
    assert len(found) == 1 and "values and probs are ignored" in found[0].message


def test_quantiles_beside_the_default_values_and_probs_does_not_warn():
    assert _both(_problems({"values": [0.0, 1.0], "probs": [1.0], "quantiles": [0, 1, 2, 4]})) == []
    assert _both(_problems({"quantiles": [0, 1, 2, 4]})) == []


def test_quantiles_beside_values_warns_on_a_failure_and_a_link_delay():
    """The check is shared, so a failure's uptime and a link delay get it too."""
    params = {"values": [100, 200], "probs": [1.0], "quantiles": [0, 1, 2, 4]}
    dist = {"distribution": "EmpiricalContinuous", "dist_params": params}
    block = delay()
    doc = layout([create(), block, dispose()], chain(create(), block, dispose()))
    doc["resources"] = [{"name": "M", "capacity": 1}]
    doc["failures"] = [{"name": "F", "resources": ["M"], "uptime": dist,
                        "downtime": {"distribution": "Constant", "dist_params": {"value": 1}}}]
    doc["links"][0]["delay"] = dist
    paths = sorted(p.path for p in _both(validate_model_structured(doc)))
    assert len(paths) == 2 and any("failures" in x for x in paths) and any("links" in x for x in paths)


def test_the_json_schema_gives_quantiles_no_null_default():
    """Final review I2: an array with `"default": null` is flagged by a schema-aware editor."""
    from nagasim.core.distributions import DISTRIBUTION_REGISTRY
    from nagasim.modelschema import _distribution_variant
    variant = _distribution_variant("EmpiricalContinuous", DISTRIBUTION_REGISTRY["EmpiricalContinuous"])
    props = variant["properties"]["dist_params"]["properties"]
    assert "default" not in props["quantiles"] and props["probs"]["default"] == [1.0]
