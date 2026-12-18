"""nagasim/studyformulas.py: known answers and tail shares."""
import copy
import json
from pathlib import Path

import pytest

from nagasim import api
from nagasim import studyformulas as F

MODELS = Path(__file__).resolve().parents[1] / "nagasim" / "models"


@pytest.fixture
def single():
    return json.loads((MODELS / "single_server.json").read_text(encoding="utf-8"))


def with_service(layout, dist, params, c=1):
    m = copy.deepcopy(layout)
    m["blocks"][1]["params"]["distribution"] = dist
    m["blocks"][1]["params"]["dist_params"] = params
    m["resources"][0]["capacity"] = c
    return m


def test_mm1_rho_08(single):
    f = F.queue_formula(single)      # lambda 1, mu 1.25: rho 0.8, Wq = rho / (mu - lambda) = 3.2
    assert f["kind"] == "M/M/c" and f["wq"] == pytest.approx(3.2) and f["cs2"] == pytest.approx(1.0)


def test_mmc_two_servers(single):
    # lambda 1, mu 0.625, c 2: a = 1.6, rho = 0.8, Erlang C = 0.71111, Wq = C / (c mu - lambda)
    f = F.queue_formula(with_service(single, "Exponential", {"rate": 0.625}, c=2))
    assert f["wq"] == pytest.approx(0.711111111 / 0.25)


def test_mg1_pollaczek_khinchine(single):
    # constant service 0.8: cs2 = 0, Wq = rho * mean * (1 + cs2) / (2 (1 - rho)) = 0.8 * 0.8 / 0.4 = 1.6
    f = F.queue_formula(with_service(single, "Constant", {"value": 0.8}))
    assert f["kind"] == "M/G/1" and f["wq"] == pytest.approx(1.6)
    f = F.queue_formula(with_service(single, "Uniform", {"low": 0.4, "high": 1.2}))   # mean 0.8, var 0.64/12
    assert f["cs2"] == pytest.approx((0.64 / 12) / 0.64)
    assert f["wq"] == pytest.approx(0.8 * 0.8 * (1 + f["cs2"]) / (2 * 0.2))


def test_not_applicable(single):
    assert F.why_not(single) == ""
    two = copy.deepcopy(single)
    two["resources"].append({"name": "Other", "capacity": 1, "discipline": "FIFO"})
    assert F.queue_formula(two) is None and "one resource" in F.why_not(two)
    assert F.queue_formula(with_service(single, "Constant", {"value": 2.0})) is None     # rho >= 1
    assert F.queue_formula(with_service(single, "Constant", {"value": 0.8}, c=2)) is None


def test_share_above():
    assert F.share_above([1, 2, 3, 4], 2) == 0.5 and F.share_above([], 1) == 0.0


def test_wait_shares_on_a_short_run(single):
    res = api.run_model(single, replications=3, seed=1, run_length=300, warmup=0)
    shares = F.wait_shares(res, "Server", 1.0)
    assert shares is not None and len(shares) == 3 and all(0 <= s <= 1 for s in shares)
    assert any(s > 0 for s in shares)


def test_wait_shares_none_without_logs(single):
    res = api.run_model(single, replications=1, run_length=100, warmup=0, record_logs=False)
    assert F.wait_shares(res, "Server", 1.0) is None
    assert F.wait_shares(res, "Nope", 1.0) is None


def test_wait_shares_with_warmup_follow_the_m_m_1_tail(single):
    # P(W > x) = rho * exp(-(mu - lambda) x) = 0.8 * exp(-0.25 * 3) = 0.378 for the shipped model
    res = api.run_model(single, replications=10, seed=0)
    shares = F.wait_shares(res, "Server", 3.0, single)
    assert shares is not None and sum(shares) / len(shares) == pytest.approx(0.378, abs=0.08)
    single["resources"][0]["discipline"] = "LIFO"
    assert F.wait_shares(res, "Server", 3.0, single) is None


def test_meta_does_not_stop_the_formula(single):
    """D1560: a provenance meta on the model, its resource or a block is never read by a run, so
    the known answer still applies (checkpoint fix C1: one more hand list of model keys)."""
    marked = copy.deepcopy(single)
    marked["meta"] = {"status": "data", "source": "plant log"}
    marked["resources"][0]["meta"] = {"status": "assumed"}
    marked["blocks"][1]["meta"] = {"source": "time study"}
    assert F.queue_formula(marked)["wq"] == pytest.approx(F.queue_formula(single)["wq"])


def _exp(rate):
    return {"distribution": "Exponential", "dist_params": {"rate": rate}}


def feedback_network():
    """Two streams, station A (1 server) and B (2 servers), feedback B -> A: analytic-models' own
    Naga check case, with lighter loads."""
    blocks = [{"name": "arrive_a", "type": "CREATE", "params": _exp(1.0)},
              {"name": "arrive_b", "type": "CREATE", "params": _exp(0.5)},
              {"name": "a", "type": "PROCESS", "params": {**_exp(3.0), "resource_name": "A"}},
              {"name": "b", "type": "PROCESS", "params": {**_exp(1.5), "resource_name": "B"}},
              {"name": "after_a", "type": "DECIDE", "params": {"mode": "Chance", "probs": [0.5]}},
              {"name": "after_b", "type": "DECIDE", "params": {"mode": "Chance", "probs": [0.2]}},
              {"name": "leave", "type": "DISPOSE"}]
    links = [("arrive_a", "a"), ("arrive_b", "b"), ("a", "after_a"), ("after_a", "b"), ("after_a", "leave"),
             ("b", "after_b"), ("after_b", "a"), ("after_b", "leave")]
    return {"blocks": blocks, "links": [{"source": s, "target": t} for s, t in links],
            "resources": [{"name": "A", "capacity": 1, "discipline": "FIFO"},
                          {"name": "B", "capacity": 2, "discipline": "FIFO"}],
            "simulation": {"time_limit": 30, "warmup": 0, "replications": 2}}


def block(layout, name):
    return next(b for b in layout["blocks"] if b["name"] == name)


def test_jackson_network_values_are_analytic_models():
    from analytic_models.networks import jackson
    f = F.queue_formula(feedback_network())
    assert f["kind"] == "Jackson" and F.why_not(feedback_network()) == ""
    # the DECIDE's last link is its ELSE: A -> B 0.5, B -> A 0.2
    net = jackson([1.0, 0.5], [[0.0, 0.5], [0.2, 0.0]], [3.0, 1.5], [1, 2])
    assert [s["resource"] for s in f["stations"]] == ["A", "B"]
    assert [s["wq"] for s in f["stations"]] == pytest.approx([q.Wq for q in net.stations])
    assert [s["lam"] for s in f["stations"]] == pytest.approx(list(net.lam))
    assert f["w"] == pytest.approx(net.W) and f["lam"] == pytest.approx(1.5)


def test_jackson_network_with_pair_links_and_a_stream_straight_out():
    m = feedback_network()
    m["links"] = [[lk["source"], lk["target"]] for lk in m["links"]]
    m["blocks"].append({"name": "walk_in", "type": "CREATE", "params": _exp(0.5)})
    m["links"].append(["walk_in", "leave"])
    f = F.queue_formula(m)
    # the extra stream waits nowhere: the station waits are unchanged, W is over 2.0 entities a minute
    assert [s["wq"] for s in f["stations"]] == pytest.approx([s["wq"] for s in F.queue_formula(feedback_network())["stations"]])
    assert f["w"] == pytest.approx(F.queue_formula(feedback_network())["w"] * 1.5 / 2.0)


@pytest.mark.parametrize("change, reason", [
    (lambda m: block(m, "b")["params"].update(distribution="Constant", dist_params={"value": 0.5}),
     "service time at b is not Exponential"),
    (lambda m: block(m, "after_a")["params"].update(mode="Condition"), "after_a does not route by Chance"),
    (lambda m: block(m, "b")["params"].update(resource_name="A"), "seized by 2 PROCESS blocks"),
    (lambda m: [block(m, d)["params"].update(probs=[1.0]) for d in ("after_a", "after_b")], "never reach a DISPOSE"),
    (lambda m: block(m, "after_a")["params"].update(probs=[0.5, 0.2]), "one probability per link"),
    (lambda m: block(m, "arrive_a")["params"].update(dist_params={"rate": 2.8}), "utilisation at A is"),
    (lambda m: m["simulation"].update(deterministic=True), "deterministic"),
    (lambda m: m["blocks"].append({"name": "hold", "type": "HOLD"}), "HOLD block"),
])
def test_jackson_network_refusals_say_why(change, reason):
    m = feedback_network()
    change(m)
    assert F.queue_formula(m) is None and reason in F.why_not(m)


def test_moments_take_the_mean_from_the_distribution_registry():
    from nagasim.core.distributions import distribution_mean
    from nagasim.studyformulas import _moments
    for dist, params in (("Exponential", {"rate": 2.0}), ("Constant", {"value": 3.0}),
                         ("Uniform", {"low": 1.0, "high": 4.0}),
                         ("Triangular", {"low": 1.0, "high": 4.0, "mode": 2.0}),
                         ("Normal", {"mean": 10.0, "stddev": 1.0})):
        assert _moments(dist, params)[0] == distribution_mean(dist, params)
    with pytest.raises(ValueError):      # was a ZeroDivisionError before the registry's mean
        _moments("Exponential", {"rate": 0.0})
