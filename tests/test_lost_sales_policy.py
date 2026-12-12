"""nagasim/models/lost_sales_policy.json: the model must be the Markov decision process it claims to be.

The lost-sales problem has an exact answer per policy (solved outside this repository as an MDP): the
base-stock rule at level 28 costs 7.2169 a period, the optimal policy 6.8359. A policy that costs here
what the solver says is the check that the model, the order of events inside a period and the
observation are right; a wrong lead time fails it.
"""
import json
import math
import statistics
from pathlib import Path

import pytest

from nagasim import api, examples
from nagasim.core.control import Controller
from nagasim.policyfile import load_policy_file

MODEL = "lost_sales_policy"
P, H, LEVEL, MAX_ORDER = 9.0, 1.0, 28, 8
RULE_COST, OPTIMAL_COST = 7.2169, 6.8359
OPTIMAL_TABLE = Path(__file__).parent / "data" / "lost_sales_optimal_policy.json"


class BaseStock(Controller):
    """Order up to `level`; one row per decision:
    (t, stock, pipeline, order, demand, lost, cost, total on order)."""

    def __init__(self, level: int = LEVEL):
        self.level, self.rows = level, []

    def decide(self, request) -> int:
        stock, *pipeline = (int(round(x)) for x in request.observation[:4])
        demand, lost, cost, open_total = request.observation[4:]
        order = min(max(self.level - stock - sum(pipeline), 0), request.n_actions - 1)
        self.rows.append((request.t, stock, pipeline, order, demand, lost, cost, open_total))
        return order


def run(seed=0, periods=None, warmup=None, controller=None, layout=MODEL):
    """(mean period cost, periods counted)."""
    out = api.run_model(layout, seed=seed, run_length=periods, warmup=warmup, log_level="kpi",
                        controllers={"replenish": controller} if controller else None)
    stat = out["user_summary"].set_index("Statistic").loc["period_cost"]
    return float(stat["Value"]), int(stat["Count"])


def check_trace(rows, periods):
    # the run ends on a whole time, where one more review still takes place: its observation carries the
    # last period's demand and cost, so the trace holds every period
    assert len(rows) == periods + 1
    for (t, stock, pipeline, order, *_), (t2, stock2, pipeline2, _o, demand, lost, cost, _n)             in zip(rows, rows[1:]):
        assert t2 == t + 1
        left = max(stock - demand, 0)
        assert lost == max(demand - stock, 0), f"lost sales in period {t}"
        assert cost == pytest.approx(H * left + P * lost), f"cost of period {t}"
        assert stock2 == left + pipeline[0], f"the oldest order must land at the end of period {t}"
        assert pipeline2 == pipeline[1:] + [order], f"register after period {t}"


def test_every_period_obeys_the_mdp_equations():
    rule = BaseStock()
    cost, counted = run(seed=3, periods=300, warmup=0, controller=rule)
    check_trace(rule.rows, 300)
    assert counted == 300
    assert cost * 300 == pytest.approx(sum(r[6] for r in rule.rows[1:]))   # the statistic is their mean


def with_lead_time(params: dict) -> dict:
    layout = json.loads(examples.path(MODEL).read_text(encoding="utf-8"))
    next(b for b in layout["blocks"] if b["name"] == "lead_time")["params"] = params
    return layout


def test_trace_check_catches_a_lead_time_one_period_too_long():
    layout = with_lead_time({"distribution": "Constant", "dist_params": {"value": 5 - 1e-6}})
    rule = BaseStock()
    run(seed=3, periods=300, warmup=0, controller=rule, layout=layout)
    with pytest.raises(AssertionError):
        check_trace(rule.rows, 300)


@pytest.mark.parametrize("level", [22, 34])
def test_open_orders_are_tracked_exactly_when_the_lead_time_varies(level):
    """The pipeline shown is the order book: nothing on order is hidden or counted twice, however late or
    early the supplier is."""
    rule = BaseStock(level)
    run(seed=11, periods=300, warmup=0, controller=rule,
        layout=with_lead_time({"distribution": "Uniform", "dist_params": {"low": 2.0, "high": 6.0}}))
    rows = rule.rows
    for (_t, stock, pipeline, order, *_x, open_total), (_t2, stock2, pipeline2, _o, demand, lost, _c, open2)             in zip(rows, rows[1:]):
        assert min(pipeline) >= 0
        assert sum(pipeline) == open_total, "the entries must add up to what is on order"
        received = open_total + order - open2
        assert received >= 0
        assert stock2 == stock - (demand - lost) + received, "stock, sales and receipts must balance"
    assert max(max(r[2]) for r in rows) > MAX_ORDER   # late orders do pile up in the oldest entry


def test_training_environment_pays_the_period_cost():
    from nagasim.rl import SimEnv
    env = SimEnv(str(examples.path(MODEL)), policy="replenish", reward="-prev_cost", horizon=40.0)
    env.reset(seed=1)
    for order in (5, 0, 8, 3, 5, 5, 5, 5):
        observation, reward, *_ = env.step(order)
        stock_then_placed = [int(x) for x in observation[:4]]
        assert reward == -observation[6]          # last period's cost, booked before this review
        assert stock_then_placed[3] == order      # and the order just placed is the newest in the register
    assert reward < 0


def test_headless_fallback_is_the_base_stock_rule():
    rule = BaseStock()
    assert run(seed=5, periods=300) == run(seed=5, periods=300, controller=rule)
    assert {r[3] for r in rule.rows} >= {0, 3, MAX_ORDER}   # the run did exercise the clipping


SEEDS, PERIODS = range(2000, 2006), 8_000


def mean_and_se(controller=None):
    """Over independent runs: consecutive period costs are correlated, the runs are not."""
    costs = [run(seed=s, periods=PERIODS, warmup=200, controller=controller() if controller else None)[0]
             for s in SEEDS]
    return statistics.fmean(costs), statistics.stdev(costs) / math.sqrt(len(costs))


# Both checks allow 4 standard errors (about 0.2, 3% of the cost) on fixed seeds; a lead time one period
# too long costs 8.57 +- 0.03 with the rule on these seeds, so it is far outside.
@pytest.mark.slow
def test_base_stock_rule_costs_what_the_exact_solution_says():
    mean, se = mean_and_se()
    assert se < 0.07
    assert abs(mean - RULE_COST) <= 4 * se


@pytest.mark.slow
def test_optimal_table_policy_costs_what_the_exact_solution_says():
    mean, se = mean_and_se(lambda: load_policy_file(OPTIMAL_TABLE))
    assert se < 0.07
    assert abs(mean - OPTIMAL_COST) <= 4 * se
    assert mean < RULE_COST - 0.2    # and it is clearly the better policy
