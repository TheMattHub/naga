# Lost-sales inventory: a DynaPlex policy checked in simulation

`nagasim/models/lost_sales_policy.json`, `examples/dynaplex/lost_sales_with_dynaplex.py`

## What it models

One item is reviewed once per period, and the order quantity is the decision. An order arrives after four periods, demand is Poisson with five customers a period, and a customer who finds the shelf empty is lost. A unit left at the end of a period costs 1 and a lost sale costs 9. The model exists to answer one question: what does a given ordering policy cost here?

It is the textbook lost-sales problem, which can be stated and solved as a Markov decision process (MDP). The model follows that statement event for event, so a policy from a solver can be attached and must cost here what the solver says. Once it does, the model can be made more realistic than the MDP, and the same policy judged again.

## Two tools, one problem

An MDP solver and a simulation answer different questions. The solver gives a policy and a bound: what to order in each state, and how good any policy can be. The simulation takes that policy as given and shows what it costs in a system the MDP had to simplify. This page uses [DynaPlex](https://pypi.org/project/dynaplex/) for the first part: it solves a small MDP exactly and trains a policy for a large one with Deep Controlled Learning. DynaPlex is a third-party library with its own licence, and it is not a dependency of Naga: the model runs without it, and only the example script imports it. The example was written and run with `dynaplex==2.0.2`, and its calls differ between versions.

## How it is built

Three flows share one level, `Stock`. One time unit is one period.

| Flow | Blocks | What it does |
|---|---|---|
| Review | `review` -> `order_decision` -> `order_0` .. `order_8` -> `book_order` -> `lead_time` -> `receive` -> `close_order` -> `lead_time_seen` | One entity per period. The DECIDE picks a branch, and branch k orders k units. The entity then is the order: it waits the lead time and adds its quantity to the stock. |
| Customers | `customers` -> `count_demand` -> `in_stock` -> `take_one` or `lose_sale` -> `customer_done` | A Poisson stream. Each customer takes one unit, or is counted as lost when the shelf is empty, then walks out over a quarter of a period. The walk only lets the animation show the stream: it comes after the stock has changed and draws no random number, so no cost depends on it. |
| Period end | `period_end` -> `close_period` -> `period_cost` | One entity per period. It books the period's cost, 1 per unit left plus 9 per lost sale, and resets the counters. |

`order_decision` is a DECIDE with `mode = "Policy"` and `policy = "replenish"`. Its `observation` is what a planner knows at the review. First come the stock and the open orders placed 3, 2 and 1 periods ago. Then come last period's demand, lost sales and cost, and the total on order. A policy reads the first four; the last four are there to trace a run.

The model carries its own explanation. A frame around each flow says what the flow does, and a note under `order_decision` says how a policy is attached. A column of live values shows, while a run plays, the stock, the units on order, the orders in transit, and last period's demand, lost sales and cost.

## How the two models meet

Three things must be the same in the MDP and in the model, or their costs cannot be compared. They are the state, the action, and the order of events inside a period.

### The state: the pipeline is the order book

The three pipeline entries show what is still on order, not what was once ordered. `book_order` enters each order and ages the open ones at every review; `close_order` takes an order out when it lands. An order that is late stays in the oldest entry until it arrives, and one that came early is gone from its entry at once. With the lead time fixed at four periods this is exactly the pipeline of the MDP. The difference shows when the lead time varies. A register of what was placed in each period would lose sight of a late order. It would also count an early one twice, on the shelf and in the pipeline. Any policy reading it would order on a wrong picture.

### The order of events inside a period

The MDP fixes what happens in which order: the order is placed, demand arrives, the cost is booked on what is left, and the order placed four periods ago lands. Three of these fall on the same instant, the end of one period and the start of the next. The model does not leave their order to how same-time events are sorted. The cost is booked at `t - 0.000002`, the order lands at `t - 0.000001` (the lead time is `3.999999`), and the review happens at `t`.

### The action: the index of a link

A Policy-mode DECIDE asks its controller for a number, and takes the outgoing link with that index. Here link k leads to `order_k`, which sets the quantity to k, so the action of the MDP (the quantity) is the answer the DECIDE wants. The order of the links is therefore part of the model.

## The steps, each with its gate

A policy reaches the simulation in steps, and a step starts only when the one before it holds.

| Step | What it proves | Gate |
|---|---|---|
| 1. State the MDP | The model is well formed | DynaPlex's own checks raise nothing |
| 2. Tune the benchmark rule | The simple rule is the best of its kind | Its order-up-to level is searched. DynaPlex's default level, 32, is an upper bound on the inventory and costs 8.2762 a period; the best level, 28, costs 7.2169 |
| 3. Solve exactly | The bound: no policy does better than 6.8359 | Only for a small MDP; a large one has no bound, and the benchmark is all there is |
| 4. Train | A policy better than the rule | The generation is chosen on one set of trajectories and reported on another |
| 5. Simulate at the MDP's fidelity | The simulation, the state mapping and the controller are right | Each policy costs in Naga what DynaPlex says, by the agreement rule below |
| 6. Add realism | Whether the gain survives what the MDP left out | One change at a time, on the same seeds, against a rule re-tuned in the changed model |

Step 5 is the one that is easy to skip. Without it, a difference found in step 6 could be the realism or a mistake in the connection, and nothing tells the two apart.

## The connection in code

The example script holds all of it; these are its parts. First the MDP, checked, then solved:

<!-- no-run: needs DynaPlex, a third-party closed binary that is not installed here -->
```python
import dynaplex as dp
from dynaplex.modelling import DiscreteDist
from dynaplex.models.lost_sales import BaseStockPolicy, LostSalesFeaturizer, LostSalesMDP

mdp = LostSalesMDP(p=9.0, h=1.0, leadtime=4, demand_dist=DiscreteDist.poisson(5.0))
dp.check_mdp(mdp, BaseStockPolicy(mdp), features=LostSalesFeaturizer, seeds=4, periods=32)
dp.rehearse(mdp, BaseStockPolicy(mdp), features=LostSalesFeaturizer, trajectories=4)

solver = dp.ExactSolver(mdp)
levels = {level: solver.evaluate(BaseStockPolicy(mdp, base_stock_level=level)).cost
          for level in range(mdp.max_system_inv - 12, mdp.max_system_inv + 1)}
best = min(levels, key=levels.get)                                  # 28, at 7.2169 a period
optimum = solver.solve(warm_start=BaseStockPolicy(mdp, base_stock_level=best))   # optimum.cost: 6.8359
reachable = {(s.on_hand, *[s.pipeline[i] for i in range(len(s.pipeline))]) for s, _ in solver.states()}
solver.close()
```

The controller turns the observation into a DynaPlex state, asks the policy, and returns the order. It also counts the decisions asked in a state the MDP cannot reach, because a rule or a network answers there without complaint:

<!-- no-run: needs DynaPlex, a third-party closed binary that is not installed here -->
```python
from dynaplex.modelling import FifoQueue, StateCategory
from dynaplex.models.lost_sales import State
from nagasim import api
from nagasim.core.control import Controller

def make_state(on_hand, pipeline):
    queue = FifoQueue()
    queue.reserve(4)
    for quantity in pipeline:              # oldest first: it lands at the end of this period
        queue.push_back(int(quantity))
    return State(on_hand=int(on_hand), pipeline=queue, category=StateCategory.AWAIT_ACTION)

class DynaPlexController(Controller):
    def __init__(self, act, reachable):
        self.act, self.reachable, self.decisions, self.outside = act, reachable, 0, 0

    def decide(self, request):
        on_hand = int(round(request.observation[0]))
        pipeline = [int(round(x)) for x in request.observation[1:4]]
        self.decisions += 1
        self.outside += (on_hand, *pipeline) not in self.reachable
        return int(self.act(on_hand, pipeline))

rule = BaseStockPolicy(mdp, base_stock_level=best)
controller = DynaPlexController(lambda on_hand, pipeline: rule.get_action(make_state(on_hand, pipeline)),
                                reachable)
results = api.run_model("lost_sales_policy", seed=2000, run_length=20_000, warmup=200,
                        controllers={"replenish": controller}, log_level="kpi")
cost = results["user_summary"].set_index("Statistic").loc["period_cost", "Value"]
```

Each kind of policy answers in its own way. A rule and an exact policy have `get_action(state)`. DynaPlex's exact policy fails on a state the MDP cannot reach, so the script serves it as a table that falls back to the rule. A trained agent takes a batch of states:

<!-- no-run: needs DynaPlex, a third-party closed binary that is not installed here -->
```python
dcl = dp.DCL(mdp, rule, n=4000, m=200, h=40, workdir="work/dcl_n4000_m200_h40", verbose=False)
agents = dcl.run(3, features=LostSalesFeaturizer, network=dp.MLP(hidden=[128, 128]))
compared = dp.PolicyComparer(mdp, number_of_trajectories=4096, seed=1).compare(
    {"rule": rule, "generation 1": agents[0], "generation 2": agents[1], "generation 3": agents[2]})

agent = agents[1]
order = int(agent([make_state(5, [3, 4, 5])], mdp=mdp)[0])
```

The agreement rule is written down before the runs. The simulated cost agrees with DynaPlex's when the difference is at most 3 standard errors and those 3 standard errors are at most 1% of DynaPlex's cost. The standard error comes from the means of independent runs, because the costs of consecutive periods are correlated. Three standard errors and not two, because the seeds are fixed. A check at two would fail on one correct model in twenty, and fail on it every time it runs. The 1% limit stops a check that is too loose to fail from counting as agreement.

## The example's output

`python examples/dynaplex/lost_sales_with_dynaplex.py --train` printed this at its default settings, with `dynaplex==2.0.2`:

```text
DynaPlex 2.0.2: 15309 decision states, solved exactly
  base-stock rule, default level 32: 8.2762 a period
  base-stock rule, best level 28:    7.2169   <- the benchmark
  optimal policy:                    6.8359   <- the bound
  trained agent (generation 2):     6.8389 +- 0.0045 (+0.04% from the bound)

Naga, 30 runs of 20000 periods each (lost_sales_policy.json):
  rule     Naga 7.2304 +- 0.0154   DynaPlex 7.2169   difference +0.0135, band 0.0461: agrees   (decisions outside the MDP's states: 0.0%)
  optimal  Naga 6.8490 +- 0.0153   DynaPlex 6.8359   difference +0.0130, band 0.0460: agrees   (decisions outside the MDP's states: 0.0%)
  agent    Naga 6.8526 +- 0.0152   DynaPlex 6.8389   difference +0.0136, band 0.0476: agrees   (decisions outside the MDP's states: 0.0%)

The optimal policy as a table policy file: dynaplex_lost_sales/optimal_policy_table.json
  run by Naga without DynaPlex, on the same seeds: the same costs, run for run
```

Without `--train` the script leaves out the two agent lines and takes a few minutes on a laptop; the training adds a few more. The agent's reference is an estimate, the cost from DynaPlex's own comparison of policies, so its error widens the band. The last two lines are the route that needs no DynaPlex at run time. The optimal policy is written as a table policy file (`nagasim.policyfile`), one order per cell of a grid over the stock and the three pipeline entries. Naga runs it as data.

## Running it without DynaPlex

With no controller attached, the DECIDE uses its fallback, a base-stock rule: order up to 28, as far as the largest order of 8 allows. It is written as `fallback = "shortest"` over one expression per branch, the distance between the branch's quantity and the quantity the rule wants, so the nearest allowed quantity wins. The model therefore runs as it is, and that rule is the benchmark any other policy has to beat.

A policy of your own is a `Controller`. This one is the same base-stock rule in Python:

```python
from nagasim import api
from nagasim.core.control import Controller

class BaseStock(Controller):
    def decide(self, request):
        stock, *placed = request.observation[:4]
        return int(min(max(28 - stock - sum(placed), 0), request.n_actions - 1))

results = api.run_model("lost_sales_policy", controllers={"replenish": BaseStock()})
cost = results["user_summary"].set_index("Statistic").loc["period_cost", "Value"]
```

A policy held as data needs no code: a table policy file gives one action per cell of a grid over the observation, and `nagasim.policyfile.load_policy_file` turns it into a controller. To train a policy against the model itself, `nagasim.rl.SimEnv` steps it one review at a time. The reward is an expression, and `-prev_cost` is the cost of the period that just ended:

```python
from nagasim import examples
from nagasim.rl import SimEnv

env = SimEnv(str(examples.path("lost_sales_policy")), policy="replenish", reward="-prev_cost", horizon=2000.0)
observation, info = env.reset(seed=0)
observation, reward, terminated, truncated, info = env.step(5)   # order 5 units
```

`naga policy-eval` offers only the built-in rewards, which count entities and do not fit this model; `nagasim.rl.evaluate_policy` takes the same `reward` expression.

## Compare policies

The fair comparison runs every policy on the same seeds and measures each against a benchmark, and `run_scenarios` does both in one call. Each policy becomes a scenario, the benchmark becomes the baseline, and the comparison gives each policy's mean cost with its interval and its gap to the benchmark in percent. Here the base-stock rule above is the benchmark and a lower base-stock level the challenger; a table policy file joins the same dict as `load_policy_file(path)`:

```python
from nagasim import examples, experiments

class LowBaseStock(Controller):
    def decide(self, request):
        stock, *placed = request.observation[:4]
        return int(min(max(24 - stock - sum(placed), 0), request.n_actions - 1))

policies = {"base stock 28": {"replenish": BaseStock()}, "base stock 24": {"replenish": LowBaseStock()}}
study = experiments.run_scenarios(str(examples.path("lost_sales_policy")), policies=policies,
                                  baseline="base stock 28", replications=2, run_length=200, seed=2000)
table = study.comparison(kpis=["user/period_cost"])
print(table[["Scenario", "Mean", "Diff vs baseline", "Gap %", "Significant"]])
```

On the command line the same comparison is `naga scenarios lost_sales_policy --policies my_policies --baseline "base stock 28"`, with the policies in a module's `POLICIES` dict. Each policy's mean here is, run for run, the cost `api.run_model(..., controllers=...)` gives that policy alone with the same seed. Whether a gap is close enough to a reference value such as DynaPlex's is the agreement rule of the steps above, and it stays with whoever holds the reference.

## Theory check

Solved exactly as a Markov decision process, the base-stock rule at level 28 costs 7.2169 a period and is the best rule of its kind; the optimal policy costs 6.8359. One run of 2,000 periods comes within a few percent of 7.2169. It is not closer because the costs of consecutive periods are correlated. A long run therefore holds fewer independent observations than its length suggests, and the mean over several independent runs comes closer. `tests/test_lost_sales_policy.py` checks four things. Every simulated period obeys the MDP's equations of stock, orders and cost. The rule costs 7.2169 within the error of the estimate. The optimal policy, attached as a table policy file, costs 6.8359 within the same error. With a variable lead time the order book still adds up. A model whose lead time is one period too long fails the check of the equations, and its rule costs about 8.6.

## Where to take it

* A variable lead time: give `lead_time` a continuous distribution with the same mean (a whole number of periods would land on a review instant). The order book stays right, so the policy sees every open order, but an order may now land earlier or later than the policy assumes. Such a run measures how much of a policy's advantage survives the uncertain lead time.
* Compare policies on the same seeds (above). Every block draws from its own random stream, so two runs with one seed see the same customers and the same lead times whatever is ordered. The difference between two policies is then much steadier than either cost.
* Re-tune the benchmark in the changed model before comparing against it: change 28 in the fallback expressions, or attach `BaseStock` with another level.
