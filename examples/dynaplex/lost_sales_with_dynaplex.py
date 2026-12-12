"""Solve an inventory problem with DynaPlex and check the policy in a Naga simulation.

DynaPlex (PyPI `dynaplex`, a third-party library with its own licence) solves Markov decision
processes: exactly when they are small, with Deep Controlled Learning when they are not. Naga
simulates the same system as a discrete-event model, which can later be made more realistic
than an MDP can be. This script connects the two on the textbook lost-sales problem and the
bundled model `lost_sales_policy`:

1. state the MDP and let DynaPlex check it;
2. solve it exactly: the best base-stock level (the benchmark) and the optimal policy (the bound);
3. with --train, train a policy with Deep Controlled Learning, starting from the benchmark;
4. attach each policy to the Naga model as a controller and compare the cost measured there
   with the cost DynaPlex gives. They must agree: that is the proof that the simulation, the
   state mapping and the controller are right, and the condition for trusting what the
   simulation says once it departs from the MDP;
5. write the optimal policy as a table policy file, which Naga runs with no DynaPlex installed.

    pip install dynaplex==2.0.2 nagasim          # and torch, for --train
    python lost_sales_with_dynaplex.py
    python lost_sales_with_dynaplex.py --train
    python lost_sales_with_dynaplex.py --replications 4 --periods 2000     # a quick look, too short to judge

Written and run with DynaPlex 2.0.2 (its calls differ between versions) and nagasim 0.22.
Exit code 1 when a policy's simulated cost lies outside the band around DynaPlex's.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from nagasim import api, examples
from nagasim.core.control import Controller
from nagasim.policyfile import load_policy_file

# The instance: the numbers of the bundled model.
P, H, LEADTIME, DEMAND_MEAN = 9.0, 1.0, 4, 5.0
POLICY = "replenish"            # the policy name of the model's DECIDE
STATISTIC = "period_cost"       # the model's RECORD of the cost of each period
SIGMAS = 3.0                    # the seeds are fixed, so a 95% rule would fail one honest check in twenty for good
MAX_RELATIVE_BAND = 0.01        # a band wider than 1% of the reference proves nothing


# ------------------------------------------------------------------ the MDP side

def make_mdp():
    from dynaplex.modelling import DiscreteDist
    from dynaplex.models.lost_sales import LostSalesMDP
    return LostSalesMDP(p=P, h=H, leadtime=LEADTIME, demand_dist=DiscreteDist.poisson(DEMAND_MEAN))


def make_state(on_hand: int, pipeline: list[int]):
    """A DynaPlex decision state from plain numbers. `pipeline[0]` is the order that lands at the end of
    this period, `pipeline[-1]` the one placed last period."""
    from dynaplex.modelling import FifoQueue, StateCategory
    from dynaplex.models.lost_sales import State
    queue = FifoQueue()
    queue.reserve(LEADTIME)
    for quantity in pipeline:
        queue.push_back(int(quantity))
    return State(on_hand=int(on_hand), pipeline=queue, category=StateCategory.AWAIT_ACTION)


def state_key(on_hand: int, pipeline) -> str:
    return ",".join(str(int(x)) for x in (on_hand, *pipeline))


def solve(mdp) -> dict:
    """The exact costs of the base-stock levels and of the optimal policy, and that policy as a table
    {state key: order} over the states the MDP can reach."""
    import dynaplex as dp
    from dynaplex.models.lost_sales import BaseStockPolicy, LostSalesFeaturizer

    default_rule = BaseStockPolicy(mdp)     # its default level is a bound on the inventory, not the best level
    dp.check_mdp(mdp, default_rule, features=LostSalesFeaturizer, seeds=4, periods=32)
    dp.rehearse(mdp, default_rule, features=LostSalesFeaturizer, trajectories=4)

    solver = dp.ExactSolver(mdp)
    levels = {level: solver.evaluate(BaseStockPolicy(mdp, base_stock_level=level)).cost
              for level in range(mdp.max_system_inv - 12, mdp.max_system_inv + 1)}
    best = min(levels, key=levels.get)
    optimum = solver.solve(warm_start=BaseStockPolicy(mdp, base_stock_level=best))
    policy = optimum.get_policy()
    table = {state_key(s.on_hand, [s.pipeline[i] for i in range(len(s.pipeline))]): int(policy.get_action(s))
             for s, _ in solver.states()}
    solver.close()
    return {"default_level": mdp.max_system_inv, "default_cost": levels[mdp.max_system_inv],
            "best_level": best, "best_cost": levels[best], "optimal_cost": optimum.cost, "table": table}


def train(mdp, level: int, workdir: Path, agent_dir: Path, generations: int, samples: int, rollouts: int) -> dict:
    """Deep Controlled Learning from the best base-stock rule. The generation is chosen on one set of
    trajectories and its cost reported on another, so that the choice does not flatter it."""
    import dynaplex as dp
    from dynaplex.models.lost_sales import BaseStockPolicy, LostSalesFeaturizer

    rule = BaseStockPolicy(mdp, base_stock_level=level)
    # DynaPlex keeps samples and generations in the workdir and refuses one made with other settings
    work = workdir / f"dcl_n{samples}_m{rollouts}_h40"
    dcl = dp.DCL(mdp, rule, n=samples, m=rollouts, h=40, workdir=str(work), verbose=False)
    agents = dcl.run(generations, features=LostSalesFeaturizer, network=dp.MLP(hidden=[128, 128]))
    named = {f"generation {g + 1}": agent for g, agent in enumerate(agents)}
    select = dp.PolicyComparer(mdp, number_of_trajectories=4096, seed=1).compare({"rule": rule, **named})
    chosen = min(named, key=lambda name: select[name].mean)
    report = dp.PolicyComparer(mdp, number_of_trajectories=4096, seed=2).compare(
        {"rule": rule, chosen: named[chosen]})
    shutil.rmtree(agent_dir, ignore_errors=True)    # save() refuses an existing folder
    named[chosen].save(str(agent_dir))
    return {"chosen": chosen, "cost": float(report[chosen].mean), "error": float(report[chosen].error)}


# ------------------------------------------------------------------ the connection

class DynaPlexController(Controller):
    """A DynaPlex policy answering the Naga model's DECIDE.

    Naga calls `decide` at every review. The first LEADTIME entries of the observation are the stock and
    the open orders, oldest first: the MDP's state. The answer is the order quantity, which is also the
    index of the DECIDE's outgoing link.

    `act(on_hand, pipeline)` gives the order. `reachable` holds the keys of the states the MDP can reach;
    a decision asked in any other state is counted. A rule or a network answers there without complaint,
    so the count is the only sign that a policy was asked outside what it was solved or trained on."""

    def __init__(self, act, reachable=frozenset()):
        self.act, self.reachable = act, reachable
        self.decisions = self.outside = 0

    def decide(self, request) -> int:
        on_hand = int(round(request.observation[0]))
        pipeline = [int(round(x)) for x in request.observation[1:LEADTIME]]
        order = int(self.act(on_hand, pipeline))
        if not 0 <= order < request.n_actions:
            raise ValueError(f"the policy orders {order}, the model offers 0..{request.n_actions - 1}")
        self.decisions += 1
        if state_key(on_hand, pipeline) not in self.reachable:
            self.outside += 1
        return order


def make_act(kind: str, setup: dict):
    """`act(on_hand, pipeline) -> order` for one kind of policy."""
    from dynaplex.models.lost_sales import BaseStockPolicy
    mdp = make_mdp()
    rule = BaseStockPolicy(mdp, base_stock_level=setup["best_level"])
    if kind == "rule":
        return lambda on_hand, pipeline: rule.get_action(make_state(on_hand, pipeline))
    if kind == "optimal":
        # DynaPlex's exact policy fails on a state the MDP cannot reach, and a simulation with more
        # realism will show it such states. Served as a table, it falls back to the rule there.
        table = setup["table"]

        def from_table(on_hand, pipeline):
            order = table.get(state_key(on_hand, pipeline))
            return rule.get_action(make_state(on_hand, pipeline)) if order is None else order
        return from_table
    if kind == "agent":
        import dynaplex as dp
        agent = dp.NNAgent.load(setup["agent_dir"])
        return lambda on_hand, pipeline: agent([make_state(on_hand, pipeline)], mdp=mdp)[0]   # a batch of one
    raise ValueError(kind)


def simulate(job: tuple) -> dict:
    """One Naga run. Module-level, and it builds its own policy, so that a process pool can call it."""
    kind, seed, model, periods, warmup, setup_path = job
    if kind == "table file":        # the route without DynaPlex: the policy is data
        controller = load_policy_file(Path(setup_path).with_name("optimal_policy_table.json"))
    else:
        setup = json.loads(Path(setup_path).read_text(encoding="utf-8"))
        controller = DynaPlexController(make_act(kind, setup), frozenset(setup["table"]))
    results = api.run_model(model, seed=seed, run_length=periods, warmup=warmup,
                            controllers={POLICY: controller}, log_level="kpi")
    cost = results["user_summary"].set_index("Statistic").loc[STATISTIC, "Value"]
    return {"kind": kind, "seed": seed, "cost": float(cost),
            "decisions": getattr(controller, "decisions", 0), "outside": getattr(controller, "outside", 0)}


def agreement(costs: list[float], reference: float, reference_error: float = 0.0) -> dict:
    """Does the simulated cost agree with the reference? The standard error comes from the means of
    independent runs (the costs of consecutive periods are correlated, the runs are not); the band is
    SIGMAS standard errors, and it must be narrow enough to mean something."""
    mean = statistics.fmean(costs)
    error = statistics.stdev(costs) / math.sqrt(len(costs))
    band = SIGMAS * math.hypot(error, reference_error)
    tight = band <= MAX_RELATIVE_BAND * abs(reference)
    inside = abs(mean - reference) <= band
    verdict = "agrees" if tight and inside else ("OUTSIDE THE BAND" if not inside else "band too wide: more runs")
    return {"mean": mean, "error": error, "band": band, "inside": inside, "verdict": verdict}


def write_policy_file(table: dict, level: int, max_order: int, max_stock: int, observations: int, path: Path):
    """The optimal policy as a `nagasim.policyfile` table: one order per cell of a grid over the
    observation. Cells the MDP cannot reach hold the base-stock order; the observations after the state
    get one cell each, so they are not read."""
    import itertools
    edges = [[i + 0.5 for i in range(max_stock)], *[[i + 0.5 for i in range(max_order)]] * (LEADTIME - 1),
             *[[]] * (observations - LEADTIME)]
    actions = []
    for state in itertools.product(range(max_stock + 1), *[range(max_order + 1)] * (LEADTIME - 1)):
        order = table.get(state_key(state[0], state[1:]))
        actions.append(min(max(level - sum(state), 0), max_order) if order is None else order)
    path.write_text(json.dumps({"kind": "table", "edges": edges, "actions": actions}) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ the run

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="lost_sales_policy",
                        help="the Naga model: a path, or the name of the bundled model (default)")
    # 30 runs put the band at about 0.6% of the cost; 12 left it on the edge of the 1% limit
    parser.add_argument("--replications", type=int, default=30, help="independent Naga runs per policy")
    parser.add_argument("--periods", type=int, default=20_000, help="periods per run, after the warm-up")
    parser.add_argument("--warmup", type=int, default=200, help="periods run before costs count")
    parser.add_argument("--seed", type=int, default=2000, help="seed of the first run")
    parser.add_argument("--out", type=Path, default=Path("dynaplex_lost_sales"),
                        help="folder for the policy table, the trained agent and DynaPlex's work files")
    parser.add_argument("--train", action="store_true", help="also train a policy with Deep Controlled Learning")
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--samples", type=int, default=4000, help="DCL samples per generation")
    parser.add_argument("--rollouts", type=int, default=200, help="DCL rollouts per action")
    args = parser.parse_args(argv)
    if args.replications < 2:
        parser.error("at least 2 replications: the standard error comes from the spread between runs")

    import dynaplex as dp
    args.out.mkdir(parents=True, exist_ok=True)
    model = examples.model_path(args.model)
    layout = json.loads(Path(model).read_text(encoding="utf-8"))
    decide = next(b for b in layout["blocks"] if b.get("params", {}).get("policy") == POLICY)
    observations = len(decide["params"]["observation"])

    mdp = make_mdp()
    solved = solve(mdp)
    print(f"DynaPlex {dp.__version__}: {len(solved['table'])} decision states, solved exactly")
    print(f"  base-stock rule, default level {solved['default_level']}: {solved['default_cost']:.4f} a period")
    print(f"  base-stock rule, best level {solved['best_level']}:    {solved['best_cost']:.4f}   <- the benchmark")
    print(f"  optimal policy:                    {solved['optimal_cost']:.4f}   <- the bound")

    setup = {"best_level": solved["best_level"], "table": solved["table"], "agent_dir": str(args.out / "agent")}
    references = {"rule": (solved["best_cost"], 0.0), "optimal": (solved["optimal_cost"], 0.0)}
    if args.train:
        trained = train(mdp, solved["best_level"], args.out / "work", args.out / "agent",
                        args.generations, args.samples, args.rollouts)
        references["agent"] = (trained["cost"], trained["error"])
        print(f"  trained agent ({trained['chosen']}):     {trained['cost']:.4f} +- {trained['error']:.4f} "
              f"({100 * (trained['cost'] / solved['optimal_cost'] - 1):+.2f}% from the bound)")
    setup_path = args.out / "setup.json"
    setup_path.write_text(json.dumps(setup), encoding="utf-8")
    table_path = args.out / "optimal_policy_table.json"
    write_policy_file(solved["table"], solved["best_level"], mdp.max_order_size, mdp.max_system_inv,
                      observations, table_path)

    # one thread per worker: the pool already uses the cores, and torch would start its own in each of them
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    seeds = range(args.seed, args.seed + args.replications)
    jobs = [(kind, seed, model, args.periods, args.warmup, str(setup_path))
            for kind in (*references, "table file") for seed in seeds]
    with ProcessPoolExecutor(max_workers=max(1, min(len(jobs), (os.cpu_count() or 2) - 2))) as pool:
        runs = list(pool.map(simulate, jobs))
    by_kind = {kind: [r for r in runs if r["kind"] == kind] for kind in (*references, "table file")}

    print(f"\nNaga, {args.replications} runs of {args.periods} periods each ({Path(model).name}):")
    ok = True
    for kind, (reference, reference_error) in references.items():
        check = agreement([r["cost"] for r in by_kind[kind]], reference, reference_error)
        outside = sum(r["outside"] for r in by_kind[kind]) / sum(r["decisions"] for r in by_kind[kind])
        ok &= check["inside"]
        print(f"  {kind:8} Naga {check['mean']:.4f} +- {check['error']:.4f}   DynaPlex {reference:.4f}   "
              f"difference {check['mean'] - reference:+.4f}, band {check['band']:.4f}: {check['verdict']}   "
              f"(decisions outside the MDP's states: {100 * outside:.1f}%)")
    same = [r["cost"] for r in by_kind["table file"]] == [r["cost"] for r in by_kind["optimal"]]
    ok &= same
    print(f"\nThe optimal policy as a table policy file: {table_path}")
    print(f"  run by Naga without DynaPlex, on the same seeds: "
          f"{'the same costs, run for run' if same else 'DIFFERENT COSTS'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
