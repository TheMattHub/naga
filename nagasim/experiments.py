"""Scenario manager, precision helper and warm-up helper (ROADMAP 1.6).

Top-level module beside `api.py`, deliberately NOT in `nagasim/core/`: it needs
pandas and it sits above the engine. Dependencies point downward only --
experiments -> api -> core, never the other way.

    from nagasim import experiments
    result = experiments.run_scenarios(layout, replications=20, workers=4)
    table = result.comparison()        # KPI x scenario, with paired-t CIs

A scenario is stored in the model file (schema v9):

    {"name": "One more agent", "description": "...",
     "overrides": [{"path": "resources.Agents.capacity", "value": 6}]}

The implicit scenario "Baseline" (no overrides) always exists.
"""
from __future__ import annotations

import argparse
import copy
import difflib
from contextlib import nullcontext
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from nagasim import api
from nagasim._cli import (add_controllers_argument, add_max_events_argument, add_model_argument,
                          add_window_arguments, cap_before_window, load_controllers, load_policies,
                          player_recorder,
                          recording_line, setup_cli, player_options)
from nagasim.core import layout_checks, schema
from nagasim.core import loglevels
from nagasim.core.control import is_factory
from nagasim.core.export import CONTROLLER_STATE_KEY, PROBLEMS_KEY, concat_runs
from nagasim.core.schema import ModelValidationError
from nagasim.core.stats import ci95, paired_diff_ci, replications_for, welch_diff_ci
from nagasim.results import Results
from nagasim.runchecks import RunChecks

__all__ = ["BASELINE", "apply_overrides", "value_at", "list_override_paths", "override_targets",
           "scenarios_of", "flatten_kpis", "needs_event_logs", "KPI_PREFIXES", "ExperimentResult",
           "run_scenarios", "what_if", "paired_until_clear", "statistic", "bootstrap_ci",
           "size_capacity", "SizingResult", "SIZING_COLS",
           "record_scenarios", "record_run",
           "run_until_precision", "suggest_warmup", "WarmupSuggestion", "COMPARISON_COLS", "main"]

BASELINE = "Baseline"

# The override path grammar lives in core (D1222); these names are its public face here.
from nagasim.core.overrides import (_ID_SECTIONS, _NAMED_SECTIONS, _SECTIONS,  # noqa: E402,F401
                                    apply_overrides, list_override_paths, override_targets,
                                    value_at)


def scenarios_of(layout: dict) -> list[dict]:
    """The model's scenarios with the implicit "Baseline" first (unless the
    model declares one of its own by that name)."""
    stored = [copy.deepcopy(s) for s in layout.get("scenarios", [])]
    if not any(s.get("name") == BASELINE for s in stored):
        stored.insert(0, {"name": BASELINE, "overrides": []})
    return stored


# ---------------------------------------------------------------- KPI flattening
_OBJECT_FRAMES = (("resource_summary", "Resource", "resource"),
                  ("store_summary", "Store", "store"),
                  ("entity_summary", "Entity Type", "entity"),
                  # PHASE4 A3. Both are empty for a model with no orders and no
                  # due dates, so they add no KPI key to an existing model --
                  # and give `order/<id>/Tardiness` and
                  # `duedate/(all)/Service Level` to one that has them, which
                  # is what the paired-t scenario comparison then reads.
                  ("order_summary", "Order", "order"),
                  ("due_date_summary", "Entity Type", "duedate"),
                  # PHASE4 A4, same deal: `queue/<block>/Reneged` and friends
                  # for a model that declares a queue behaviour, nothing for
                  # one that does not.
                  ("queue_summary", "Block", "queue"),
                  # D156: `motion/<block>/<kind>/Mean Time` and friends ("cycle"
                  # for the whole cycle) -- nothing for a model without MOTION.
                  ("motion_summary", "Motion", "motion"),
                  # PHASE4 D1: `level/<name>/Average` and `flow/<name>/Total`
                  # for a model with continuous quantities, nothing for one
                  # without -- so the optimizer and the scenario comparison
                  # address them like any other KPI.
                  ("level_summary", "Level", "level"),
                  ("flow_summary", "Flow", "flow"),
                  # Phase 15 M8 (D850): `dispatch/<name>/Realised Cost` and friends --
                  # nothing for a model without a `dispatch` section.
                  ("dispatch_summary", "Dispatch", "dispatch"),
                  # Bio-1: `conversion/<name>/<substrate>/Produced` and
                  # `component/<level>/<component>/Avg Fraction` -- the id
                  # column already carries both halves of the key.
                  ("conversion_summary", "Conversion", "conversion"),
                  ("component_summary", "Component", "component"),
                  # PHASE4 D5: `cost/<item>/Amount`, so the optimizer can trade
                  # a capex against operating cost without a pseudo-flow.
                  ("cost_summary", "Item", "cost"),
                  # PHASE4 E1: `fleet/<name>/Distance Empty`,
                  # `segment/<a<->b>/Traversals` and `conveyor/<block>/Blocked %`
                  # -- nothing at all for a model with no network.
                  ("fleet_summary", "Fleet", "fleet"),
                  ("segment_summary", "Segment", "segment"),
                  ("conveyor_summary", "Conveyor", "conveyor"),
                  # D795: `stop/<belt>/<index>/Avg Wait`, `.../Parts`, `.../Busy %` --
                  # the frame exists only for a model with belt stops.
                  ("conveyor_stops", ("Conveyor", "Stop"), "stop"),
                  # D855: `divert/<belt>/<index>/Diverted` and friends, the same rule.
                  ("conveyor_diverts", ("Conveyor", "Divert"), "divert"),
                  ("conveyor_merges", ("Conveyor", "Merge"), "merge"),
                  # D1347: `eye/<belt>/<index>/Fired`, the same rule.
                  ("conveyor_eyes", ("Conveyor", "Eye"), "eye"),
                  # A12 (D1373-D1376): `conveyor/<belt>/Dieback Length` (beside the summary's
                  # columns, none shared), `zone/<belt>/<zone>/Dieback %`,
                  # `transfer/<module>/Busy %`, `route/<block>/<point>/Hold %` and
                  # `link/<source> -> <target>/Avg Occupancy`: only for a model with the feature.
                  ("conveyor_flow", "Conveyor", "conveyor"),
                  ("conveyor_zones", ("Conveyor", "Zone"), "zone"),
                  ("transfer_summary", "Transfer", "transfer"),
                  ("route_holds", ("Block", "Point"), "route"),
                  ("link_flow", "Link", "link"),
                  # D1795: `cell/<name>/Avg Cycle`, `flowbelt/<belt>/Missed Per Min`,
                  # `flowzone/<belt>/<zone>/Missed`: only for a model with the feature.
                  ("pickcell_summary", "Cell", "cell"),
                  ("flowbelt_summary", "Belt", "flowbelt"),
                  ("flowbelt_zones", ("Belt", "Zone"), "flowzone"),
                  # D164-D165: `charger/<name>/Grid kWh` and
                  # `battery/<fleet>/Charging %` -- nothing without batteries.
                  ("charging_summary", "Charger", "charger"),
                  ("battery_summary", "Fleet", "battery"),
                  # D169: `tending/<station>/<fleet>/Avg Loaded Wait` -- two id
                  # columns, joined; nothing for a model no cobot tends in.
                  ("tending_summary", ("Station", "Fleet"), "tending"),
                  # PHASE4 T5: `buffer/<block>/Blocked %` and `.../Avg Content`,
                  # so a buffer-allocation study can optimize on them directly.
                  ("buffer_summary", "Block", "buffer"),
                  # PHASE6 W3 M1 (D112): `energy/<resource>/Total kWh` and
                  # `.../Energy Cost` -- nothing for a model with no "power".
                  ("energy_summary", "Resource", "energy"),
                  # PHASE6 W3 M2 (D113): `bottleneck/<resource>/Sole %` and
                  # friends -- nothing unless the model sets
                  # `outputs.bottleneck`. "material_flow_summary" is NOT here:
                  # its natural key is the (From, To) pair, not one id column,
                  # and a per-link entity count is not the kind of thing a
                  # scenario comparison or the optimizer addresses by name.
                  ("bottleneck_summary", "Resource", "bottleneck"),
                  # PHASE5 AB-1: `agent/<population>/<state>/Avg Count` and
                  # friends -- nothing for a model without populations.
                  ("agent_summary", "Agent State", "agent"),
                  # PHASE6 C2: `agent/<population>/<attribute>/<state>/End Mean`
                  # and friends ("All" for the population-wide row) -- nothing
                  # for a model whose agents declare no attributes.
                  ("agent_attributes", "Agent Attribute", "agent"),
                  # E7 (D1126): `slot/<block>/Overflows` and `.../Entered` -- nothing
                  # unless a block's queue_row gives slots.
                  ("slot_summary", "Block", "slot"),
                  # The test plant (D1982-D1985): `wip/<type>/Avg Items` ("(all)" the total),
                  # `station/<resource>/Working %`, `release/<create>/<type>/Target Met Day`;
                  # each only for a model with the feature.
                  ("wip_summary", "Entity Type", "wip"),
                  ("station_summary", "Resource", "station"),
                  ("release_summary", ("Source", "Entity Type"), "release"),
                  # Plates (D1988): `plate/<dispatcher>/<area>/Peak Plates`.
                  ("plate_summary", ("Dispatcher", "Area"), "plate"))
# The first part of every `flatten_kpis` key.
KPI_PREFIXES = ("system", "user", "plugin",
                *dict.fromkeys(prefix for _f, _c, prefix in _OBJECT_FRAMES))


def flatten_kpis(results: dict) -> pd.DataFrame:
    """Flatten the scalar KPI frames of a results dict into one long table.

    Takes the system, resource, store, entity, user and cost frames, everything
    but ``"timeseries"`` (a curve rather than one number), numbers only. The
    keys are stable, so a scenario comparison or a precision target can name a
    KPI without knowing which frame it came from::

        system/<Metric>              system/Avg Throughput Time
        resource/<name>/<column>     resource/Agents/Usage % (snapshot)
        store/<name>/<column>
        entity/<type>/<column>
        user/<statistic>             the RECORD statistic's own Value
        plugin/<name>                a plugin's ctx.record_kpi value
        slot/<block>/<column>        a queue row's slots, e.g. slot/Bay/Overflows
        cost/<item>/Amount           a fixed, per-event or peak cost
        stop/<belt>/<index>/<column> a conveyor stop, e.g. stop/Line/0/Avg Wait
        divert/<belt>/<index>/<column> a conveyor divert, e.g. divert/Line/0/Diverted
        merge/<belt>/<index>/<column>  a conveyor merge, e.g. merge/Line/0/Merged

    Parameters
    ----------
    results : dict
        The result of `nagasim.api.run_model`.

    Returns
    -------
    pandas.DataFrame
        Columns ``Run``, ``KPI`` and ``Value``.

    See Also
    --------
    nagasim.api.run_model : Produces the results.
    nagasim.experiments.run_until_precision : Takes one of these keys as its target.

    Examples
    --------
    >>> from pathlib import Path
    >>> import nagasim
    >>> from nagasim import api, experiments
    >>> path = Path(nagasim.__file__).parent / "models" / "single_server.json"
    >>> results = api.run_model(str(path), replications=1, run_length=200, warmup=20, seed=0)
    >>> flat = experiments.flatten_kpis(results)
    >>> list(flat.columns)
    ['Run', 'KPI', 'Value']
    >>> "system/Total Entities Completed" in set(flat["KPI"])
    True
    """
    rows: list[tuple] = []

    sys_df = results.get("system")
    if sys_df is not None and not sys_df.empty:
        values = pd.to_numeric(sys_df["Value"], errors="coerce")
        for run, metric, value in zip(sys_df["Run"], sys_df["Metric"], values):
            if metric != "Run" and pd.notna(value):
                rows.append((run, f"system/{metric}", float(value)))

    for key, obj_col, prefix in _OBJECT_FRAMES:
        df = results.get(key)
        if df is None or df.empty:
            continue
        objects = (df[obj_col] if isinstance(obj_col, str)
                   else df[list(obj_col)].astype(str).agg("/".join, axis=1))
        for column in df.select_dtypes("number").columns:
            # An id column is part of the key, not a KPI (a stop's numeric index, D795).
            if column == "Run" or column in ((obj_col,) if isinstance(obj_col, str) else obj_col):
                continue
            for run, obj, value in zip(df["Run"], objects, df[column]):
                if pd.notna(value):
                    rows.append((run, f"{prefix}/{obj}/{column}", float(value)))

    user = results.get("user_summary")
    if user is not None and not user.empty:
        for run, name, value in zip(user["Run"], user["Statistic"],
                                    pd.to_numeric(user["Value"], errors="coerce")):
            if pd.notna(value):
                rows.append((run, f"user/{name}", float(value)))

    # E8 (D1119): what a plugin recorded with `ctx.record_kpi`, so a study can name it.
    plugin = results.get("plugin_kpis")
    if plugin is not None and not plugin.empty:
        for run, name, value in zip(plugin["Run"], plugin["Metric"],
                                    pd.to_numeric(plugin["Value"], errors="coerce")):
            if pd.notna(value):
                rows.append((run, f"plugin/{name}", float(value)))

    return pd.DataFrame(rows, columns=["Run", "KPI", "Value"])


def kpi_table(results: dict, flat: pd.DataFrame | None = None) -> list[dict]:
    """One row per KPI of *results*, the 95% interval over the runs written once: ``key``,
    ``values`` (the runs' values), ``mean``, ``sd``, ``ci95`` (the half-width, NaN below two
    finite values) and ``n`` (the finite values). `Results.kpis`, `Results.interval`,
    `api.summary_rows` and `digest.digest` read it; *flat* is a `flatten_kpis` the caller has."""
    flat = flatten_kpis(results) if flat is None else flat
    rows = []
    for key, grp in flat.groupby("KPI", sort=False):
        st = ci95(grp["Value"].to_numpy(dtype=float))
        rows.append({"key": key, "values": grp["Value"], "mean": st["mean"], "sd": st["sd"],
                     "ci95": st["ub"] - st["mean"], "n": int(grp["Value"].map(math.isfinite).sum())})
    return rows


def headline_keys(means: dict) -> list[str]:
    """The KPI keys of the few numbers that say what a run gave, from {key: mean}: the
    system's when entities flowed, the model's own RECORD statistics, its levels' averages
    and its agents' state counts. The docs gallery and the Results panel's tiles share it."""
    picked: list[str] = []
    if means.get("system/Total Entities Completed", 0.0) > 0:
        picked += ["system/Total Entities Completed", "system/Avg Throughput Time"]
        if any(m.startswith("resource/") for m in means):
            picked += ["system/Avg Queue Length", "system/Avg Resource Usage %"]
    picked += [m for m in means if m.startswith("user/")][:3]
    picked += [m for m in means if m.startswith("level/") and m.endswith("/Average")][:3]
    picked += [m for m in means if m.startswith("agent/") and m.endswith("/Avg Count")][:4]
    if means.get("system/Total Cost", 0.0) > 0:
        picked.append("system/Total Cost")
    return [m for m in picked if m in means and means[m] == means[m]]


def needs_event_logs(kpis) -> bool:
    """Whether any of the KPI keys *kpis* is computed from the per-event logs,
    so a study asking for it must not run with `record_logs` off.

    Keys are spelled as `flatten_kpis` writes them, plus the raw log columns a
    calibration target names (`entity_log/Throughput Time`). The column is the
    last `/`-separated part, because an object name may itself contain a `/`.
    Kept for one release (D1395): `loglevels.needed_level` is the rule now.
    """
    return loglevels.needed_level(kpis) == "full"


def statistic(name: str):
    """The statistic over replications *name* stands for: "mean", or "p<q>" for a quantile
    ("p95" is the 95th percentile, "p50" the median). A function of a 1-D array."""
    text = str(name).strip().lower()
    if text == "mean":
        return lambda x: float(np.nanmean(x))
    try:
        q = float(text[1:]) / 100.0 if text.startswith("p") else math.nan
    except ValueError:
        q = math.nan
    if not 0.0 < q < 1.0:
        raise ValueError(f"statistic must be 'mean' or a percentile such as 'p95', not {name!r}")
    return lambda x: float(np.nanquantile(x, q))


_statistic = statistic          # for `size_capacity`, whose parameter has the same name


def bootstrap_ci(stat, *samples, confidence: float = 0.95, n_boot: int = 1000,
                 seed: int = 0) -> dict[str, float]:
    """`{"mean", "lb", "ub"}`: *stat* of *samples* and its percentile bootstrap interval.

    Every sample is resampled with the SAME replication indices, so two arms run on common
    random numbers stay paired: `stat=lambda a, b: p95(a) - p95(b)` gives a paired quantile
    delta. A quantile has no t interval, hence the bootstrap; the fixed *seed* keeps a study's
    verdict reproducible."""
    arrays = [np.asarray(s, dtype=float) for s in samples]
    n = min(len(a) for a in arrays)
    arrays = [a[:n] for a in arrays]
    point = float(stat(*arrays))
    if n < 2:
        return {"mean": point, "lb": math.nan, "ub": math.nan}
    rng = np.random.default_rng(seed)
    draws = np.array([stat(*(a[idx] for a in arrays))
                      for idx in rng.integers(0, n, size=(int(n_boot), n))], dtype=float)
    tail = (1.0 - float(confidence)) / 2.0
    lb, ub = np.nanquantile(draws, [tail, 1.0 - tail])
    return {"mean": point, "lb": float(lb), "ub": float(ub)}


def _series(flat: pd.DataFrame, kpi: str) -> np.ndarray:
    """The KPI's per-replication values ordered by Run, so two scenarios run on
    the same seeds line up element by element for the paired interval."""
    sub = flat[flat["KPI"] == kpi].sort_values("Run")
    return sub["Value"].to_numpy(dtype=float)


# ---------------------------------------------------------------- experiment run
COMPARISON_COLS = ["KPI", "Scenario", "Mean", "LB", "UB",
                   "Diff vs baseline", "Diff LB", "Diff UB", "Gap %", "Significant",
                   "Replications Needed", "CRN Ratio"]
def gap_scale(baseline_mean: float) -> float:
    """What turns a difference into `Gap %` (D1912): 100 / |the baseline's mean|, NaN for a mean of
    0 or not finite. One place, for the comparison and the report's gap chart."""
    mean = abs(float(baseline_mean))
    return 100.0 / mean if math.isfinite(mean) and mean > 0 else math.nan


# A study that needs more replications than this to separate two scenarios is
# reported as "this many or more", not as an exact (and absurd) count.
MAX_REPLICATIONS_NEEDED = 1000


@dataclass
class ExperimentResult:
    """What `run_scenarios` returns: the eight frames per scenario, plus the
    seeds each one used and whether every scenario finished."""

    results: dict[str, dict] = field(default_factory=dict)
    seeds: dict[str, list[int]] = field(default_factory=dict)
    warmups: dict[str, float] = field(default_factory=dict)   # the warm-up each scenario ran with (#1760)
    crn: bool = True
    completed: bool = True
    log_level: str | None = None        # D1395: the lowest level of its scenarios (what every one recorded)
    baseline: str = BASELINE            # D1911: the scenario `comparison()` takes differences against
    # #2253: {scenario: [{decision point: dict}]}, each run's controllers' `collect()`, aligned with
    # `seeds`; only scenarios with a controller that collects. Identical serial and pooled for a
    # factory; a shared object's serial dicts are cumulative across its runs.
    controller_state: dict[str, list[dict]] = field(default_factory=dict)

    @property
    def scenarios(self) -> list[str]:
        return list(self.results)

    _REPR_ROWS = 8      # KPI rows of the short repr: a study has dozens of KPIs and eight frames per scenario

    def _summary(self) -> tuple[str, pd.DataFrame, int]:
        """(header, the first KPI rows of `comparison()`, rows left out) for `repr` and the
        notebook table (#1898): each non-baseline scenario against the baseline, the system KPIs
        first. A hand-built study with no baseline compares against its first scenario."""
        names = self.scenarios
        base = self.baseline if self.baseline in self.results else (names[0] if names else None)
        reps = len(self.seeds.get(base) or [])
        header = (f"ExperimentResult({len(names)} scenario{'s' if len(names) != 1 else ''}: "
                  f"{', '.join(names)}; {reps} replication{'s' if reps != 1 else ''}; "
                  f"{'common random numbers' if self.crn else 'independent runs'}"
                  + ("" if self.completed else "; stopped early") + ")")
        if base is None or len(names) < 2:
            return header, pd.DataFrame(), 0
        table = self.comparison(baseline=base)
        table = table[table["Scenario"] != base]
        system = table["KPI"].str.startswith("system/")
        table = table[system] if system.any() else table
        columns = ["KPI", "Scenario", "Mean", "Diff vs baseline", "Diff LB", "Diff UB", "Significant"]
        return header, table[columns].head(self._REPR_ROWS), max(0, len(table) - self._REPR_ROWS)

    def __repr__(self) -> str:
        """The scenarios and the first KPI differences, not the eight frames of every scenario
        (19 kB for two); `study.results`, `study.comparison()` and `study.kpis()` are unchanged."""
        header, shown, more = self._summary()
        if shown.empty:
            return header
        return (header + "\n" + shown.to_string(index=False, float_format=lambda v: f"{v:.4g}")
                + (f"\n... {more} more rows: study.comparison()" if more else ""))

    def _repr_html_(self) -> str:
        """Jupyter display: the same header and table as `repr`."""
        import html
        header, shown, more = self._summary()
        table = "" if shown.empty else shown.to_html(index=False, float_format=lambda v: f"{v:,.4g}",
                                                     na_rep="-")
        return (f"<p>{html.escape(header)}</p>\n{table}"
                + (f"\n<p>... {more} more rows: study.comparison()</p>" if more else ""))

    def checks(self) -> dict[str, RunChecks]:
        """{scenario: RunChecks}: each scenario's law checks, the same object a single run's
        `Results.checks()` gives (#1880, #1886), computed on first ask. Results put here by hand
        (a plain dict of frames) have no layout to judge: an empty `RunChecks` with a note."""
        return {name: res.checks() if isinstance(res, Results) else RunChecks((), note="no layout")
                for name, res in self.results.items()}

    def kpis(self) -> pd.DataFrame:
        """Every scenario's flattened KPIs in one frame, with a Scenario column."""
        frames = [flatten_kpis(res).assign(Scenario=name) for name, res in self.results.items()]
        return (pd.concat(frames, ignore_index=True) if frames
                else pd.DataFrame(columns=["Run", "KPI", "Value", "Scenario"]))

    def comparison(self, baseline: str | None = None, kpis=None,
                   confidence: float = 0.95) -> pd.DataFrame:
        """One row per (KPI, scenario): the scenario's own mean with a Student-t
        CI, and the difference against *baseline* (default: the result's own `baseline`)
        with its own CI. "Gap %" is the difference as a percentage of |the baseline's mean|
        (NaN when that mean is 0); its interval is Diff LB/UB scaled by the same number (D1912).

        With common random numbers the difference interval is the PAIRED-t one
        on the per-replication differences (the shared noise cancels); without
        them the two samples are independent and it is Welch's. "Significant"
        is simply "the difference interval excludes 0", so the baseline's own
        row -- difference exactly 0 -- is never significant.
        """
        baseline = self.baseline if baseline is None else baseline
        flat = {name: flatten_kpis(res) for name, res in self.results.items()}
        if baseline not in flat:
            raise ValueError(f"unknown baseline scenario: {baseline!r}")
        base_flat = flat[baseline]
        wanted = set(kpis) if kpis is not None else None

        names = sorted({k for frame in flat.values() for k in frame["KPI"].unique()})
        if wanted is not None:
            names = [k for k in names if k in wanted]

        diff_ci = paired_diff_ci if self.crn else welch_diff_ci
        rows = []
        for kpi in names:
            base_values = _series(base_flat, kpi)
            scale = gap_scale(np.mean(base_values)) if len(base_values) else math.nan
            for scenario, frame in flat.items():
                values = _series(frame, kpi)
                own = ci95(values, confidence)
                diff = diff_ci(values, base_values, confidence)
                significant = bool(np.isfinite(diff["lb"]) and np.isfinite(diff["ub"])
                                   and (diff["lb"] > 0 or diff["ub"] < 0))
                needed = ratio = math.nan
                if scenario != baseline and np.isfinite(diff["lb"]) and np.isfinite(diff["ub"]):
                    half = (diff["ub"] - diff["lb"]) / 2
                    if not significant:
                        # target |diff|: a significance count, not a precision one (D2083)
                        needed = (MAX_REPLICATIONS_NEEDED if diff["mean"] == 0 else
                                  min(MAX_REPLICATIONS_NEEDED,
                                      replications_for(half, len(values), abs(diff["mean"]))))
                    if self.crn and half > 0:
                        # Welch (what independent runs would have given) over paired.
                        welch = welch_diff_ci(values, base_values, confidence)
                        ratio = (welch["ub"] - welch["lb"]) / 2 / half
                rows.append({"KPI": kpi, "Scenario": scenario, "Mean": own["mean"],
                             "LB": own["lb"], "UB": own["ub"],
                             "Diff vs baseline": diff["mean"], "Diff LB": diff["lb"],
                             "Diff UB": diff["ub"], "Gap %": diff["mean"] * scale,
                             "Significant": significant,
                             "Replications Needed": needed, "CRN Ratio": ratio})
        return pd.DataFrame(rows, columns=COMPARISON_COLS)


def _scenario_layouts(base: dict, scenario_names, baseline: bool | str = True,
                      extra=()) -> dict[str, dict]:
    """Apply and validate every chosen scenario up front, so a typo in an
    override is an error before the first replication rather than after the
    last one.

    *baseline*: True for "Baseline", a str for another benchmark (D1911), False for none.
    *extra*: further names to run (the policies, D1910); one the model does not store is a
    scenario with no overrides, after the stored ones. The implicit Baseline runs only when it
    is the benchmark or is named."""
    bench = baseline if isinstance(baseline, str) else BASELINE
    stored = scenarios_of(base)
    known = [s.get("name") for s in stored]
    stored += [{"name": n, "overrides": []} for n in extra if n not in known]
    implicit = not any(s.get("name") == BASELINE for s in base.get("scenarios", []))
    wanted = None if scenario_names is None else list(scenario_names)
    if wanted is None and (extra or bench != BASELINE):
        wanted = [s.get("name") for s in stored
                  if not (implicit and s.get("name") == BASELINE and bench != BASELINE)]
    elif wanted is not None:
        wanted += [n for n in extra if n not in wanted]
    # A caller's subset always gets the comparison baseline too (its own doc,
    # and the run_scenarios agent tool's, promise it): dropping it here is
    # what used to make ExperimentResult.comparison()'s default lookup raise
    # "unknown baseline scenario" (DEVLOG #275). `baseline=False` is the one
    # caller that holds a baseline already.
    if wanted is not None and baseline is not False and bench not in wanted:
        wanted = [bench] + wanted
    layouts: dict[str, dict] = {}
    for scenario in stored:
        name = scenario.get("name") or "<unnamed>"
        if wanted is not None and name not in wanted:
            continue
        try:
            candidate = apply_overrides(base, scenario.get("overrides", []))
        except ModelValidationError as exc:
            raise ModelValidationError([f"scenario '{name}': {p}" for p in exc.problems],
                                       structured=exc.structured) from None    # its did-you-mean (#1773)
        fatal = schema.fatal_problems(schema.validate_model_structured(candidate))  # by severity (#247)
        if fatal:
            raise ModelValidationError(
                [f"scenario '{name}': {p}" for p in schema.format_problems(fatal)],
                structured=fatal)       # the codes, for a page that words them (D1088)
        layouts[name] = candidate
    if wanted is not None:
        missing = [n for n in wanted if n not in layouts]
        if missing:
            raise ModelValidationError([f"unknown scenario: {n}" for n in missing])
    if (extra or bench != BASELINE) and bench in layouts:
        # The benchmark runs first, so a study stopped by its budget still has what it compares against.
        layouts = {bench: layouts[bench], **{k: v for k, v in layouts.items() if k != bench}}
    return layouts


def _study_scenarios(base: dict, scenario_names, baseline, controllers,
                     policies) -> tuple[dict[str, dict], dict[str, dict | None]]:
    """({name: layout}, {name: controllers}) of a study, for its run and its recording alike:
    the chosen scenarios with the *policies* keys and the benchmark (`_scenario_layouts`), each
    with its policy's controllers, else *controllers*. Every check is made before any run:
    controllers and policies together, a policy that is not a dict, and a decision point that a
    policy's scenario does not have, or that no scenario has for *controllers* (#2230; a scenario
    may override a DECIDE out of Policy mode, and shared controllers then still serve the rest)."""
    if policies is not None:
        if controllers:
            raise ValueError("give controllers or policies, not both")
        for name, own in policies.items():
            if not isinstance(own, dict) or not all(isinstance(k, str) for k in own):
                raise ValueError(f"policy '{name}' must be a dict {{decision point name: controller}}, "
                                 f"not {type(own).__name__}")
    policies = policies or {}
    layouts = _scenario_layouts(base, scenario_names, baseline, extra=list(policies))
    controllers_of = {name: policies.get(name, controllers) for name in layouts}
    for name in policies:
        api.check_decision_points(layouts[name], policies[name], where=f"scenario '{name}': ")
    if controllers:
        union = set().union(*(api.decision_points(lay) for lay in layouts.values()))
        api.check_decision_points(None, controllers, known=union)
    return layouts, controllers_of


def _window(candidate: dict, replications, run_length, warmup) -> tuple:
    """(replications, run length, warm-up) one scenario runs with: its own
    `simulation.time_limit` and `warmup` unless the caller gave one (#315). One
    place, so the recording of a run (`record_scenarios`) has the window of that run."""
    sim = candidate.get("simulation", {})
    replications, warm, length = api.run_settings(
        candidate, replications,
        (sim.get("warmup") or 0.0) if warmup is None else warmup,
        (sim.get("time_limit") or 0.0) if run_length is None else run_length)
    return replications, length, warm


def run_scenarios(layout, scenario_names=None, *, replications: int | None = None, seed: int = 0,
                  run_length: float | None = None, warmup: float | None = None, crn: bool = True,
                  workers: int | str = 1, on_progress=None, should_stop=None,
                  pool=None, baseline: bool | str = True, logic=None,
                  controllers: dict | None = None, keep_empty: bool = False,
                  log_level: str | None = None, policies: dict | None = None) -> ExperimentResult:
    """Run every named scenario (all of them by default) and return the results.

    Parameters
    ----------
    layout : dict
        The model, with a ``scenarios`` list of ``{"name", "overrides"}``.
    scenario_names : list of str, optional
        A subset to run. The baseline runs too, unless *baseline* is False.
    replications, run_length, warmup : optional
        Fall back to the model's own ``simulation`` section, as in
        `nagasim.api.run_model`; run length and warm-up fall back per scenario,
        so a scenario may override either.
    seed : int, default 0
        Base seed.
    crn : bool, default True
        Common random numbers: replication ``r`` of every scenario uses seed
        ``seed + r``, and each block draws from its own stream, so a block a
        scenario did not touch draws the same numbers in both runs. The
        comparison then uses the paired t interval. With False each scenario
        gets a disjoint seed block and the comparison uses Welch's interval.
    workers : int or "auto", default 1
        ``"auto"`` times the first replication of the first scenario once and
        reuses that worker count for every scenario.
    on_progress : callable, optional
        ``on_progress(done, total)`` counts replications across all scenarios.
    should_stop : callable, optional
        Stops between replications and leaves ``completed`` False on the result.
    pool : ProcessPoolExecutor, optional
        A pool the caller owns and reuses across studies (best built with
        `nagasim.api.new_pool`). Results are unchanged.
    baseline : bool or str, default True
        The scenario the comparison takes differences against: True is "Baseline",
        a str names another one (a stored scenario or a *policies* key; the implicit
        Baseline then runs only when named). False skips the baseline, for a caller
        that keeps the baseline's results from an earlier run; the result then has
        nothing to compare against until the caller adds it.
    logic : str or module, optional
        The caller's LOGIC module, as `nagasim.api.run_model` takes it; every
        scenario's LOGIC blocks take their classes from it first.
    controllers : dict, optional
        ``{decision point: controller}`` for the Policy-mode DECIDE blocks of every
        scenario, as `nagasim.api.run_model` takes it; with *workers* not 1 each
        controller must pickle. A value may be a factory, a class or zero-argument
        function called once per run (D1950); a controller's ``collect()`` dict is kept
        per run in ``controller_state`` (D1951), identical serial and pooled for a factory
        (a shared object's serial dicts are cumulative).
    policies : dict, optional
        ``{scenario: {decision point: controller}}`` (D1910): a policy per scenario. A key
        that is a stored scenario gets these controllers on top of its overrides; any other
        key runs as a scenario with no overrides. Not with *controllers*. A decision point
        the scenario's model does not have is a ValueError before any run (#2230).
    keep_empty : bool, default False
        Also keep each scenario's frames with no rows, as `nagasim.api.run_model` (D1328):
        by default only frames with rows are kept, plus ``"system"`` always.
    log_level : str, optional
        The run log level of every scenario, as `nagasim.api.run_model` takes it (D1395).
        None keeps each scenario's own settings.

    Returns
    -------
    ExperimentResult
        Per-scenario results and ``comparison(kpis=...)`` against the baseline.

    Notes
    -----
    The unit of parallel work is one (scenario, replication), so five scenarios
    of one replication each fill five workers.

    See Also
    --------
    nagasim.api.run_model : One model, no scenarios.
    nagasim.optimize.optimize : Search the space instead of naming the points.

    Examples
    --------
    >>> import json
    >>> from pathlib import Path
    >>> import nagasim
    >>> from nagasim import experiments
    >>> path = Path(nagasim.__file__).parent / "models" / "single_server.json"
    >>> layout = json.loads(path.read_text(encoding="utf-8"))
    >>> layout["scenarios"] = [{"name": "Faster server", "overrides": [
    ...     {"path": "blocks.process_1.params.dist_params.rate", "value": 1.6}]}]
    >>> experiment = experiments.run_scenarios(layout, replications=3, run_length=200, warmup=20, seed=0)
    >>> sorted(experiment.results)
    ['Baseline', 'Faster server']
    """
    base = schema.load_layout(layout)
    if replications is None:
        replications = int(base.get("simulation", {}).get("replications") or 1)
    layouts, controllers_of = _study_scenarios(base, scenario_names, baseline, controllers, policies)
    if log_level is not None:       # D1395: every scenario at the caller's level
        level = loglevels.resolve(log_level)
        layouts = {name: loglevels.apply_level(candidate, level) for name, candidate in layouts.items()}
    # Tasks go straight to the pool, so the "model never ends on its own" guard
    # that `run_model` used to apply per scenario is applied here instead --
    # per scenario, each with its OWN simulation.time_limit and warmup unless
    # the caller gave one (#315).
    windows: dict[str, tuple] = {}
    for name, candidate in layouts.items():
        replications, length, warm = _window(candidate, replications, run_length, warmup)
        windows[name] = (length, warm)
    total = len(layouts) * replications
    result = ExperimentResult(crn=crn, baseline=baseline if isinstance(baseline, str) else BASELINE)
    for name, own in controllers_of.items():
        api._check_controllers(own, workers, pool, warn=False)
    shared: dict = {}       # scenario -> its W_CONTROLLER_SHARED Problem (#2253, D1952)
    if workers != 1 or pool is not None:    # #2253: logged once for the study, every scenario's objects
        api._warn_pooled_objects({point: value for own in controllers_of.values() for point, value
                                 in (own or {}).items() if not is_factory(value)}, workers)
        shared = {name: p for name, own in controllers_of.items()
                  if (p := api.shared_controller_problem(own, workers)) is not None}
    logic_module, logic_name = api._logic_module(logic, workers)    # imported before any run

    if workers == "auto":
        # ponytail: this probe replication is thrown away rather than folded
        # into scenario 0's results (that would mean threading a partially-run
        # scenario through api.run_model's own replication loop). Upgrade path:
        # have api.run_model accept a pre-computed first replication if the
        # extra replication ever matters for a real study's compute budget.
        first_layout = next(iter(layouts.values()), None)
        if first_layout is None or (should_stop is not None and should_stop()):
            result.completed = False
            return result
        t0 = time.perf_counter()
        run_length, warmup = next(iter(windows.values()))
        probe = api.run_single_simulation(first_layout, seed=seed, run_len=run_length,
                                          warmup=warmup, should_stop=should_stop,
                                          controllers=next(iter(controllers_of.values())),
                                          logic_module=logic_module)
        elapsed = time.perf_counter() - t0
        if probe is None:
            result.completed = False
            return result
        workers = api.auto_workers(elapsed, max(total - 1, 0))

    def jobs():
        for index, (name, candidate) in enumerate(layouts.items()):
            offset = seed if crn else seed + index * replications
            for r in range(replications):
                yield (name, candidate, offset + r, *windows[name])

    # ONE process pool for the whole call (PHASE4 A4): a fresh pool per scenario
    # cost seconds of interpreter start-up each on Windows spawn. Serial runs
    # (and the "auto" crossover, resolved above) still start no process at all.
    # A caller running MANY studies passes its own `pool` and pays that spawn
    # once for all of them, exactly as `api.run_model` already allows.
    with (nullcontext(pool) if pool is not None else api.scenario_pool(workers)) as pool:
        collected = api.run_jobs(jobs(), pool=pool,
                                 workers=workers if isinstance(workers, int) else 1,
                                 on_progress=on_progress, should_stop=should_stop, total=total,
                                 controllers_of=controllers_of,
                                 logic=logic_module if pool is None and workers == 1 else logic_name,
                                 name_stops=True)        # I1: a stop names its scenario

    for name in layouts:
        pairs = collected.get(name) or []
        if len(pairs) < replications or not pairs:
            result.completed = False        # stopped, or nothing to report
            break
        frames = api.frames_with_rows(concat_runs([kpi for _, kpi in pairs]), keep_empty)   # D1328
        api.label(frames, layouts[name].get("simulation"))                                   # D1395
        # The lowest level of the scenarios: what every one of them recorded.
        result.log_level = min((lvl for lvl in (result.log_level, frames.log_level) if lvl),
                               key=loglevels.rank, default=None)
        frames.live_at_end = api.live_counts(kpi for _, kpi in pairs)
        # D906: what `checks()` judges the scenario by, as `api.run_model` sets them for a run.
        frames._layout, frames._warmup = layouts[name], float(windows[name][1] or 0)
        # D1389 (final review M2): the scenario's run-time warnings, as a run's
        frames._run_problems = api._union_problems(kpi[PROBLEMS_KEY][1] for _, kpi in pairs
                                                   if PROBLEMS_KEY in kpi)
        if name in shared:
            frames._run_problems = (*frames._run_problems, shared[name])
        result.results[name] = frames
        result.seeds[name] = [s for s, _ in pairs]
        if any(CONTROLLER_STATE_KEY in kpi for _, kpi in pairs):        # #2253
            result.controller_state[name] = [kpi.get(CONTROLLER_STATE_KEY, (None, {}))[1] for _, kpi in pairs]
        result.warmups[name] = float(windows[name][1] or 0)
    return result


WHAT_IF = "What-if"      # the temporary scenario's name; never stored in the model


class UnknownKPIError(ValueError):
    """KPI keys the results do not have; `nearest` holds the closest keys they do have."""

    def __init__(self, unknown: list[str], nearest: list[str]):
        self.unknown, self.nearest = unknown, nearest
        super().__init__("unknown KPI " + ", ".join(repr(k) for k in unknown)
                         + ": the results have no such key")


# The study tools print a KPI without its frame ("Avg Throughput Time", "Share over 20 min",
# "Server/Time in Queue Avg"); these frames are tried in order before any other.
_BARE_FRAMES = ("system", "user", "resource")


def match_kpi(key: str, known) -> str | None:
    """The results key *key* names: itself, or a bare name under one frame; None when it names none."""
    if key in known:
        return key
    for frame in _BARE_FRAMES:
        if f"{frame}/{key}" in known:
            return f"{frame}/{key}"
    tails = [k for k in sorted(known) if k.partition("/")[2] == key]
    return tails[0] if len(tails) == 1 else None


def study_kpi_name(key: str) -> str:
    """The name the study tools measure for results key *key*: `match_kpi`'s frames dropped
    ("system/Avg Queue Length" -> "Avg Queue Length"); any other name comes back as is (#1758)."""
    frame, _, rest = key.partition("/")
    return rest if frame in _BARE_FRAMES and rest else key


def _raise_not_recorded(results, key) -> None:
    """Raise the `NotRecordedError` of the first of *results* (Results) whose named level did not
    record *key* (D1395), so an unknown-KPI answer names the level to re-run at instead of the
    nearest recorded key. A legacy logs-off run names no level and raises nothing here."""
    for res in results:
        error = res.not_recorded(key) if hasattr(res, "not_recorded") else None
        if error is not None:
            raise error


def resolve_kpis(layout, kpis, scenario_names=None, *, seed: int = 0, run_length: float | None = None,
                 warmup: float | None = None, should_stop=None) -> dict[str, str] | None:
    """{asked: results key} for *kpis* (None stays None), learned from one replication of the
    chosen scenarios before the real run, so a typo costs one replication and not the whole
    sweep (#1728). Raises UnknownKPIError, with the nearest keys, for a key no result has; a
    stopped probe resolves nothing and passes the keys through."""
    if kpis is None:
        return None
    probe = run_scenarios(layout, scenario_names, replications=1, seed=seed, run_length=run_length,
                          warmup=warmup, should_stop=should_stop)
    known = set(probe.kpis()["KPI"])
    if not probe.completed or not known:
        return {k: k for k in kpis}
    found = {k: match_kpi(k, known) for k in kpis}
    unknown = [k for k, v in found.items() if v is None]
    if unknown:
        for key in unknown:
            _raise_not_recorded(probe.results.values(), key)
        tails = {}
        for full in sorted(known):
            tails.setdefault(full.partition("/")[2], full)
        near = difflib.get_close_matches(unknown[0], list(known) + list(tails), n=3, cutoff=0.5)
        raise UnknownKPIError(unknown, list(dict.fromkeys(tails.get(k, k) for k in near)))
    return found


def paired_until_clear(layout, overrides: list[dict], kpis: list[str] | None = None, *,
                       start: int = 5, cap: int = 50, seed: int = 0,
                       run_length: float | None = None, warmup: float | None = None,
                       should_stop=None) -> tuple:
    """The runs behind `what_if`: the baseline against *overrides* on common random
    numbers, replications doubled (start, 2 x start, ... up to *cap*) until every KPI
    in *kpis* (default: the system KPIs) is separated or unchanged.

    Returns (n, met, result, table): the `ExperimentResult` of the last batch (None
    when stopped) and its comparison rows for the changed model. `nagasim.explain`
    reads the per-replication frames of the same result.
    """
    base = schema.load_layout(layout)
    base["scenarios"] = [{"name": WHAT_IF, "overrides": list(overrides)}]
    # D1395: a KPI the model's own level does not record is said before any run; without it the
    # doubling would run to the cap and return an empty table.
    named = loglevels.named_level(base.get("simulation"))
    if named and (error := loglevels.unrecorded(kpis or (), named)) is not None:
        raise error
    n = max(2, start)
    # ponytail: each doubling reruns from replication 0 (same seeds, so the
    # first n results repeat) -- about 2x the final cost, instead of threading
    # extra replications through run_scenarios. Upgrade if studies get long.
    while True:
        result = run_scenarios(base, [WHAT_IF], replications=n, seed=seed, run_length=run_length,
                               warmup=warmup, should_stop=should_stop)
        if not result.completed:
            return n, False, None, None
        table = result.comparison(kpis=kpis)
        table = table[table["Scenario"] == WHAT_IF]
        if kpis is None:
            table = table[table["KPI"].str.startswith("system/")]
        # #766: a KPI identical in every paired replication (a counter under CRN) is unchanged,
        # not undecided, so it does not hold the doubling back.
        unchanged = (table["Diff LB"] == 0) & (table["Diff UB"] == 0)
        met = bool(len(table)) and bool((table["Significant"] | unchanged).all())
        if met or n >= cap:
            return n, met, result, table
        n = min(cap, n * 2)


def what_if(layout, overrides: list[dict], kpis: list[str] | None = None, *, start: int = 5,
            cap: int = 50, seed: int = 0, run_length: float | None = None,
            warmup: float | None = None, goals: dict | None = None, should_stop=None) -> dict:
    """Does this change matter? Run the baseline against *overrides* on common
    random numbers, doubling the replications (start, 2 x start, ... up to *cap*)
    until every KPI's paired difference interval excludes zero.

    *kpis* default to the system KPIs. *goals* maps a KPI to "min" or "max"; with
    one the verdict is "better"/"worse", without it "higher"/"lower". Returns
    {"n", "met" (every KPI separated or unchanged), "completed", "kpis": [{"kpi", "baseline",
    "scenario", "diff", "diff_lb", "diff_ub", "verdict"}]}. An override naming
    something the model does not have raises ModelValidationError before any run, and a KPI
    key the results do not have UnknownKPIError after one probe replication (`resolve_kpis`).
    """
    goals = goals or {}
    if kpis is not None:        # resolved before any replication of the sweep (#1728)
        base = schema.load_layout(layout)
        base["scenarios"] = [{"name": WHAT_IF, "overrides": list(overrides)}]
        names = resolve_kpis(base, kpis, [WHAT_IF], seed=seed, run_length=run_length, warmup=warmup,
                             should_stop=should_stop)
        goals = {names.get(k, k): v for k, v in goals.items()}
        kpis = list(dict.fromkeys(names.values()))
    n, met, result, table = paired_until_clear(layout, overrides, kpis, start=start, cap=cap,
                                               seed=seed, run_length=run_length, warmup=warmup,
                                               should_stop=should_stop)
    if result is None:
        return {"n": n, "met": False, "completed": False, "kpis": []}
    rows = []
    for _, r in table.iterrows():
        diff = float(r["Diff vs baseline"])
        goal = goals.get(r["KPI"])
        if r["Diff LB"] == 0 and r["Diff UB"] == 0:
            verdict = "unchanged"
        elif not r["Significant"]:
            verdict = "not distinguishable"
        elif goal in ("min", "max"):
            verdict = "better" if (diff < 0) == (goal == "min") else "worse"
        else:
            verdict = "higher" if diff > 0 else "lower"
        rows.append({"kpi": r["KPI"], "baseline": float(r["Mean"]) - diff, "scenario": float(r["Mean"]),
                     "diff": diff, "diff_lb": float(r["Diff LB"]), "diff_ub": float(r["Diff UB"]),
                     "verdict": verdict})
    return {"n": n, "met": met, "completed": True, "kpis": rows}


SIZING_COLS = ["Level", "Next", "N", "Stat", "Stat next", "Delta", "Delta LB", "Delta UB",
               "Half width", "Half width next", "Guard", "Guard next", "Pays", "Reason"]
_SIZING = "Sizing"          # the temporary scenario's name; never stored in the model
MAX_SIZING_STEPS = 20


@dataclass
class SizingResult:
    """What `size_capacity` returns. `answer` is the smallest level whose next step does not
    pay, None when *stop* came first (or the study was stopped); `steps` one row per step
    tried (SIZING_COLS)."""

    path: str
    kpi: str
    statistic: str
    answer: object
    steps: pd.DataFrame
    completed: bool = True


def size_capacity(layout, path: str, *, kpi: str, goal: str = "min", statistic: str = "p95",
                  tolerance: float = 0.0, guard: str | None = None, guard_goal: str = "min",
                  guard_tolerance: float = 0.0, start=None, step=1, stop=None,
                  replications: int = 20, max_replications: int = 320,
                  precision: float | None = None, seed: int = 0, confidence: float = 0.95,
                  run_length: float | None = None, warmup: float | None = None,
                  workers: int | str = 1, on_progress=None, should_stop=None, logic=None,
                  controllers: dict | None = None) -> SizingResult:
    """How much of a capacity is enough: raise the value at *path* by *step* from *start*
    (default: the model's own) until one more step does not pay.

    *stop* is the highest level tried (default: *start* + MAX_SIZING_STEPS steps). Each step
    compares level L with L + step on common random numbers (replication r of
    both on seed ``seed + r``), the same pairing `what_if` uses. Replications start at
    *replications* and double, up to *max_replications*, until each arm's 95% interval of
    the *kpi* mean has a half-width under *precision* (default: 5% of that arm's mean); an arm
    whose values are all equal is precise as it is.

    The next step does not pay when BOTH hold:

    * the gain in *statistic* (``"mean"`` or a percentile such as ``"p95"``) of *kpi*, in
      the *goal*'s direction, is not above *tolerance* (in the KPI's units), so a step that
      changes nothing does not pay;
    * the *guard* KPI, when given (e.g. a count of overflows, `slot/<block>/Overflows`),
      does not improve in its mean by more than *guard_tolerance* in *guard_goal*'s
      direction -- so a step that removes counted events still pays.

    Each row of ``steps`` carries the paired delta of the statistic (next minus level) with
    a bootstrap interval on the shared seeds (`bootstrap_ci`). Levels already run are reused,
    so each step pays only for the new level. *logic* and *controllers* are the caller's
    policies, as `run_scenarios` takes them.
    """
    base = schema.load_layout(layout)
    stat_of = _statistic(statistic)       # the parameter shadows the function here
    better = -1.0 if goal == "min" else 1.0
    guard_better = -1.0 if guard_goal == "min" else 1.0
    level = value_at(base, path) if start is None else start
    if isinstance(level, bool) or not isinstance(level, (int, float)):
        raise ValueError(f"size_capacity: {path} is {level!r}, not a number")
    if not step > 0:
        raise ValueError("size_capacity: step must be above 0")
    if stop is None:            # a step that always pays must not run forever
        stop = level + MAX_SIZING_STEPS * step
    runs: dict = {}         # level -> long KPI frame (Run, KPI, Value) of the seeds run so far
    ran: list = []          # the last arm's Results, which says what its level did not record

    def ensure(value, n: int) -> bool:
        have = runs.get(value)
        count = 0 if have is None else int(have["Run"].nunique())
        if count >= n:
            return True
        model = dict(base, scenarios=[{"name": _SIZING, "overrides": [{"path": path, "value": value}]}])
        result = run_scenarios(model, [_SIZING], replications=n - count, seed=seed + count,
                               run_length=run_length, warmup=warmup, workers=workers,
                               on_progress=on_progress, should_stop=should_stop, baseline=False,
                               logic=logic, controllers=controllers)
        if not result.completed:
            return False
        flat = flatten_kpis(result.results[_SIZING])
        ran[:] = [result.results[_SIZING]]
        runs[value] = flat if have is None else pd.concat([have, flat], ignore_index=True)
        return True

    def values(value, key: str, n: int) -> np.ndarray:
        found = _series(runs[value], key)[:n]
        if not found.size:
            _raise_not_recorded(ran, key)
            raise ValueError(f"unknown KPI: {key!r}")
        return found

    def tight(arr) -> bool:
        # An arm whose values are all equal (a wait of 0 in every replication) is as precise as it
        # gets; 5% of a mean of 0 is a target no interval can meet (#1730).
        if arr.size and np.all(arr == arr[0]):
            return True
        stat = ci95(arr, confidence)
        h = stat["ub"] - stat["mean"]
        return h < (precision if precision is not None else 0.05 * abs(stat["mean"]))

    def half(arr) -> float:
        stat = ci95(arr, confidence)
        return stat["ub"] - stat["mean"]

    rows, answer, completed = [], None, True
    while level + step <= stop:
        nxt = level + step
        # The level's earlier doubling stands: never judge it again on fewer runs.
        have = runs.get(level)
        n = max(2, int(replications), 0 if have is None else int(have["Run"].nunique()))
        while True:
            if not (ensure(level, n) and ensure(nxt, n)):
                completed = False
                break
            arms = [values(v, kpi, n) for v in (level, nxt)]
            if all(tight(a) for a in arms) or n >= max_replications:
                break
            n = min(int(max_replications), 2 * n)
        if not completed:
            break
        a, b = values(level, kpi, n), values(nxt, kpi, n)
        delta = bootstrap_ci(lambda x, y: stat_of(y) - stat_of(x), a, b, confidence=confidence,
                             seed=seed)
        gain = better * delta["mean"]
        row = {"Level": level, "Next": nxt, "N": n, "Stat": stat_of(a), "Stat next": stat_of(b),
               "Delta": delta["mean"], "Delta LB": delta["lb"], "Delta UB": delta["ub"],
               "Half width": half(a), "Half width next": half(b),
               "Guard": math.nan, "Guard next": math.nan}
        guarded = False
        if guard:
            g_a, g_b = values(level, guard, n), values(nxt, guard, n)
            row["Guard"], row["Guard next"] = float(np.nanmean(g_a)), float(np.nanmean(g_b))
            guarded = guard_better * (row["Guard next"] - row["Guard"]) > guard_tolerance
        # Strictly above (#1730): on common random numbers a step that changes nothing has a
        # delta of exactly 0, which must not pay at the default tolerance of 0.
        pays = gain > tolerance or guarded
        row["Pays"] = bool(pays)
        row["Reason"] = (f"{statistic} gain {gain:.4g} > tolerance {tolerance:g}" if gain > tolerance
                         else f"{statistic} gain {gain:.4g} <= tolerance, but {guard} improves" if guarded
                         else f"{statistic} gain {gain:.4g} <= tolerance"
                              + (f" and {guard} does not improve" if guard else ""))
        rows.append(row)
        if not pays:
            answer = level
            break
        level = nxt
    return SizingResult(path=path, kpi=kpi, statistic=str(statistic), answer=answer,
                        steps=pd.DataFrame(rows, columns=SIZING_COLS), completed=completed)


def record_scenarios(layout, result: ExperimentResult, *, run_length: float | None = None,
                     warmup: float | None = None, logic=None,
                     controllers: dict | None = None, max_events: int | None = None,
                     window: tuple | None = None, policies: dict | None = None) -> dict:
    """`{scenario: TraceRecorder}`: the first replication of every scenario in
    *result*, recorded (PHASE7 7.7, D200).

    `run_scenarios` records nothing: its replications may run in a process pool,
    and a recorder cannot come back from a child. A replication is a function of
    its layout and its seed, so each first one is run AGAIN here, in this process,
    with that seed and a recorder: it is the replication whose numbers *result*
    holds. Pass the *run_length* and *warmup* the study was run with (None: each
    scenario's own settings, as in `run_scenarios`). With common random numbers
    the scenarios share their arrivals, so the recordings compare frame by frame.

    *logic* and *controllers* are the caller's policies the study ran with (D1657), as
    `run_scenarios` takes them: without them the re-run would follow the fallback branch
    and the recording would disagree with the numbers. Serial, so a controller need not pickle.
    *policies* likewise (D1910): each scenario is recorded with its own policy's controllers.

    *max_events* is each recording's cap (`--max-events`, D1888; through `trace.cap_for`);
    None keeps the standard recorder. *window* `(t1, t2 or None)` records each from 0 to *t2*
    (`--from/--to`, D1900, `_cli.player_recorder`): with paired seeds every tab shows the same
    moment.

    *layout* must be the model the study ran on: a scenario it no longer has is a
    ModelValidationError.
    """

    logic_module, _logic_name = api._logic_module(logic, 1)     # imported before any run
    layouts, controllers_of = _study_scenarios(schema.load_layout(layout), list(result.results), False,
                                               controllers, policies)
    recordings = {}
    for name in result.results:
        _replications, length, warm = _window(layouts[name], 1, run_length, warmup)
        # A scenario may set its own run length: the window must fit each run, not only the base's.
        end = None if window is None else (window[0] if window[1] is None else window[1])
        if end is not None and length and end > length:
            raise ValueError(f"--to: {end:g} is past the end of the run of scenario '{name}' at {length:g}")
        recorder = player_recorder(layouts[name], max_events, window)
        api.run_single_simulation(layouts[name], seed=result.seeds[name][0], run_len=length,
                                  warmup=warm, subscribers=(recorder,),
                                  controllers=controllers_of[name], logic_module=logic_module)
        recordings[name] = recorder
    return recordings


def record_run(model, *, seed: int = 0, logic=None, controllers: dict | None = None,
               max_events: int | None = None, capped: bool = False,
               series_floor: int | None = None):
    """`(TraceRecorder, Results)`: replication 0 of one *model* (a path or a layout, as `run_model`
    takes it) recorded; the one rule the product's film, hero, publish and client-package
    recordings share.

    *logic* and *controllers* are the caller's policies, as `run_model` takes them. Plain: the
    standard recorder. *capped*: its cap is `trace.cap_for(model, max_events)` (twice the standard
    with vehicle spacing; a layout, not a path). *series_floor*: the run samples at least that many
    time-series points and keeps no per-event log (`log_level="series"`, D1395), for a reader of
    the trace and the dashboard samples only."""
    from nagasim.core.trace import TraceRecorder, cap_for

    recorder = TraceRecorder(cap_for(model, max_events)) if capped else TraceRecorder()
    run, kwargs = model, {}
    if series_floor is not None:
        sim = model.get("simulation") or {}
        if int(sim.get("timeseries_points", 200) or 0) < series_floor:
            run = {**model, "simulation": {**sim, "timeseries_points": series_floor}}
        kwargs["log_level"] = "series"
    results = api.run_model(run, replications=1, seed=seed, trace=recorder, logic=logic,
                            controllers=controllers, **kwargs)
    return recorder, results


# ---------------------------------------------------------------- precision
def _merge(a: dict, b: dict) -> Results:
    """*a*'s frames with *b*'s replications appended. A Results that keeps the level both ran at
    (D1395), so a lookup on the merged run still says what was not recorded."""
    merged = Results({key: pd.concat([a[key], b[key]], ignore_index=True) for key in a})
    merged.log_level = getattr(a, "log_level", None)
    merged._not_recorded = getattr(a, "_not_recorded", {})
    live = {**(getattr(a, "live_at_end", None) or {}), **(getattr(b, "live_at_end", None) or {})}
    merged.live_at_end = live or None
    return merged


def run_until_precision(layout, kpi: str, *, relative: float | None = 0.05,
                        absolute: float | None = None, confidence: float = 0.95,
                        n0: int = 10, max_replications: int = 200, seed: int = 0,
                        run_length: float | None = None, warmup: float | None = None,
                        workers: int = 1, on_progress=None, should_stop=None):
    """Keep adding replications until the confidence interval on a KPI is tight enough.

    After the first *n0* replications the needed count is the textbook
    ``n >= (t * s / h)**2`` from the current sample. Each step runs at most as
    many replications again as have run so far (never more than doubling), so a
    wildly optimistic first estimate cannot blow the budget in one go.

    Parameters
    ----------
    layout : dict
        The model.
    kpi : str
        A `flatten_kpis` key, e.g. ``"system/Avg Throughput Time"``.
    relative : float, default 0.05
        Target half-width as a fraction of ``|mean|``; used when *absolute* is
        not given.
    absolute : float, optional
        Target half-width in the KPI's own unit; wins over *relative*.
    confidence : float, default 0.95
        Confidence level of the interval.
    n0 : int, default 10
        Replications of the first pass.
    max_replications : int, default 200
        Hard cap.
    seed : int, default 0
        Seed of replication 0.
    run_length, warmup : float, optional
        Fall back to the model's own settings.
    workers : int, default 1
        Process-pool size.
    on_progress, should_stop : callable, optional
        As in `nagasim.api.run_model`.

    Returns
    -------
    tuple
        ``(results, report)``. The report carries ``replications``, the achieved
        ``half_width``, the ``target`` and ``met``.

    See Also
    --------
    nagasim.api.run_model : A fixed number of replications.
    nagasim.experiments.flatten_kpis : Where the KPI keys come from.

    Examples
    --------
    >>> import json
    >>> from pathlib import Path
    >>> import nagasim
    >>> from nagasim import experiments
    >>> path = Path(nagasim.__file__).parent / "models" / "single_server.json"
    >>> layout = json.loads(path.read_text(encoding="utf-8"))
    >>> results, report = experiments.run_until_precision(
    ...     layout, "system/Avg Queue Length", relative=0.5, n0=3, run_length=200, warmup=20, seed=0)
    >>> report["met"] or report["replications"] == 200
    True
    """
    base = schema.load_layout(layout)
    sim = base.get("simulation", {})
    if run_length is None:
        run_length = sim.get("time_limit") or 0.0
    if warmup is None:
        warmup = sim.get("warmup") or 0.0

    max_replications = max(2, int(max_replications))
    n = max(2, min(int(n0), max_replications))
    results = api.run_model(base, replications=n, seed=seed, run_length=run_length,
                            warmup=warmup, workers=workers, on_progress=on_progress,
                            should_stop=should_stop)

    half = target = mean = float("nan")
    while results is not None:
        values = _series(flatten_kpis(results), kpi)
        if values.size == 0:
            _raise_not_recorded([results], kpi)
            raise ValueError(f"unknown KPI: {kpi!r}")
        stat = ci95(values, confidence)
        mean, half = stat["mean"], stat["ub"] - stat["mean"]
        target = float(absolute) if absolute is not None else float(relative or 0.0) * abs(mean)
        if half <= target or n >= max_replications or target <= 0:
            break
        if should_stop is not None and should_stop():
            break
        # (t * s / h)^2, capped at doubling and at the replication budget
        needed = replications_for(half, n, target)
        nxt = min(max(needed, n + 1), 2 * n, max_replications)
        extra = api.run_model(base, replications=nxt - n, seed=seed + n, run_length=run_length,
                              warmup=warmup, workers=workers, on_progress=on_progress,
                              should_stop=should_stop)
        if extra is None:
            break
        results = _merge(results, extra)
        n = nxt

    report = {"kpi": kpi, "replications": n, "mean": mean, "half_width": half,
              "target": target, "confidence": confidence,
              "met": bool(np.isfinite(half) and np.isfinite(target) and half <= target)}
    return results, report


# ---------------------------------------------------------------- warm-up (MSER-5)
@dataclass
class WarmupSuggestion:
    """`suggest_warmup`'s answer: a truncation time in model time units, the
    MSER curve it was picked from, and whether that pick can be trusted."""

    warmup: float
    curve: np.ndarray
    reliable: bool
    index: int = 0          # observation index the truncation time comes from


def _throughput_series(source) -> tuple[np.ndarray, np.ndarray]:
    """(exit times, throughput times) averaged across replications.

    Each replication's completed entities are ordered by exit time, then the
    k-th completion of every replication is averaged with the k-th of the
    others -- the across-replication average MSER-5 is meant to be run on.
    Replications are truncated to the shortest one so every averaged point has
    the same number of contributors.
    """
    if isinstance(source, Results) and (error := source.not_recorded("entity_log")) is not None:
        raise error             # D1395: below full there is no log, which is not "no exits"
    log_df = source.get("entity_log") if isinstance(source, dict) else source   # absent when empty (D1321)
    if log_df is None or len(log_df) == 0:
        return np.array([]), np.array([])
    df = log_df.dropna(subset=["Exited At", "Throughput Time"])
    if "Run" not in df.columns:
        df = df.assign(Run=0)
    runs = [grp.sort_values("Exited At") for _, grp in df.groupby("Run", sort=True)]
    runs = [g for g in runs if len(g)]
    if not runs:
        return np.array([]), np.array([])
    n = min(len(g) for g in runs)
    times = np.mean([g["Exited At"].to_numpy(dtype=float)[:n] for g in runs], axis=0)
    values = np.mean([g["Throughput Time"].to_numpy(dtype=float)[:n] for g in runs], axis=0)
    return times, values


def _mser(values: np.ndarray, batch: int) -> tuple[int, np.ndarray, bool]:
    """MSER-d on a series; returns (batches to drop, curve, reliable)."""
    k = values.size // batch
    if k < 2:
        return 0, np.array([]), False
    means = values[:k * batch].reshape(k, batch).mean(axis=1)
    curve = np.full(k, np.inf)
    for d in range(k - 1):          # at least two batch means must survive
        tail = means[d:]
        curve[d] = float(((tail - tail.mean()) ** 2).sum()) / (tail.size ** 2)
    best = int(np.argmin(curve))
    return best, curve, bool(best < k / 2)


def suggest_warmup(source, *, batch: int = 5) -> WarmupSuggestion:
    """Suggest a warm-up length from a run's entity log with MSER-5.

    MSER-5 (White 1997) groups the output series into batches of *batch*
    observations and picks the truncation point ``d`` that minimises
    ``sum_{i>d} (m_i - mean_{i>d})**2 / (k - d)**2`` over the batch means
    ``m_1..m_k``: the head to drop that leaves the most precise estimate of the
    steady-state mean. The series is the entity throughput time ordered by exit
    time and averaged across replications.

    Parameters
    ----------
    source : dict or DataFrame
        A results dict from `nagasim.api.run_model`, or an entity-log frame with
        the columns ``Run``, ``Exited At`` and ``Throughput Time``.
    batch : int, default 5
        Observations per batch.

    Returns
    -------
    WarmupSuggestion
        ``warmup`` is the exit time of the first observation that survives the
        truncation, in model time units, ready for a run's warm-up setting.
        ``reliable`` is False when the minimum falls in the second half of the
        batch means. With few batches left the denominator dominates, so a series
        still drifting always looks best when truncated near the end; read such a
        suggestion as "the run is too short to tell".

    See Also
    --------
    nagasim.api.run_model : Produces the results this reads.

    Examples
    --------
    >>> from pathlib import Path
    >>> import nagasim
    >>> from nagasim import api, experiments
    >>> path = Path(nagasim.__file__).parent / "models" / "single_server.json"
    >>> results = api.run_model(str(path), replications=2, run_length=300, warmup=0, seed=0)
    >>> suggestion = experiments.suggest_warmup(results)
    >>> suggestion.warmup >= 0 and suggestion.reliable in (True, False)
    True
    """
    times, values = _throughput_series(source)
    best, curve, reliable = _mser(values, batch)
    index = best * batch
    warmup = float(times[index]) if index < times.size and best > 0 else 0.0
    return WarmupSuggestion(warmup=warmup, curve=curve, reliable=reliable, index=index)


# ---------------------------------------------------------------- CLI (ROADMAP 1.7 C)
def _workers_type(value: str):
    return value if value == "auto" else int(value)


def _compact(table: pd.DataFrame) -> str:
    """The short comparison (D1227): Mean, the difference to the baseline with its half-width, and
    whether it is significant. The baseline's own rows show no difference."""
    base = table["Diff vs baseline"].eq(0) & ~table["Significant"]
    out = pd.DataFrame({"KPI": table["KPI"], "Scenario": table["Scenario"],
                        "Mean": table["Mean"].map("{:.4g}".format),
                        "Diff": table["Diff vs baseline"].map("{:+.4g}".format).where(~base, ""),
                        "+/-": ((table["Diff UB"] - table["Diff LB"]) / 2).map(
                            "{:.4g}".format).where(~base, ""),
                        "Gap %": table["Gap %"].map(lambda v: "" if v != v else f"{v:+.3g}").where(~base, ""),
                        "Significant": table["Significant"].map({True: "yes", False: "no"})
                        .where(~base, "")})
    return out.to_string(index=False)


def main(argv=None) -> int:
    """`naga scenarios model.json ...`: run named scenarios headless and
    print/export the comparison table. Dispatched from `nagasim.cli`
    without importing Qt."""
    setup_cli()

    parser = argparse.ArgumentParser(prog="naga scenarios",
                                     description="Run named scenarios headless and compare them.")
    add_model_argument(parser)
    parser.add_argument("--scenario", action="append", dest="scenarios", default=None,
                        help="scenario name to run (default: all); may repeat")
    parser.add_argument("--replications", type=int, default=None,
                        help="default: the model's own 'simulation.replications'")
    parser.add_argument("--run-length", type=float, default=None,
                        help="default: the model's own 'simulation.time_limit'")
    parser.add_argument("--warmup", type=float, default=None,
                        help="default: the model's own 'simulation.warmup'")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=_workers_type, default=1,
                        help="replications to run in parallel processes, or 'auto' (default: 1)")
    parser.add_argument("--no-crn", action="store_true",
                        help="disjoint seeds per scenario (Welch's interval) instead of paired CRN")
    add_controllers_argument(parser)
    parser.add_argument("--policies", default=None, metavar="MODULE[:NAME]",
                        help="a policy per scenario: the dict {scenario: {decision point: controller}} "
                             "NAME (default POLICIES) of this importable module; a key that is no "
                             "stored scenario runs as one with no overrides. Not with --controllers")
    parser.add_argument("--baseline", default=None, metavar="NAME",
                        help="the scenario the differences and Gap %% are taken against "
                             "(default: Baseline, the model as saved)")
    parser.add_argument("--kpi", action="append", dest="kpis", default=None, metavar="KEY",
                        help="show this KPI (a key such as system/Avg Throughput Time or "
                             "cost/Robot/Amount); may repeat. Default: the system KPIs `naga run` prints")
    parser.add_argument("--all", action="store_true",
                        help="show every KPI of every family (the table --out writes)")
    parser.add_argument("--out", help="write the comparison table here (.xlsx or .csv); "
                                      "always every KPI")
    parser.add_argument("--report", help="write an HTML report here")
    parser.add_argument("--player", metavar="PATH",
                        help="write a shareable HTML player here: the first replication of "
                             "every scenario, run again with its seed and recorded, in one "
                             "self-contained file with a scenario switch")
    from nagasim import netguard
    from nagasim.viewer import ASKED_HELP, read_asked     # late: viewer builds on this module
    parser.add_argument("--asked", metavar="FILE", help="with --player: " + ASKED_HELP)
    add_max_events_argument(parser)
    add_window_arguments(parser)
    parser.add_argument("--lang", choices=("en", "it"), default="en",
                        help="with --player: the language of the page (default en)")
    args = parser.parse_args(argv)
    try:        # imported before the runs, so a bad module costs none (as `naga run` does, D1889)
        # Decision points are checked by the study, over its scenarios (an override may make one).
        controllers = load_controllers(args.controllers)
    except ValueError as exc:
        print(f"--controllers: {exc}")
        return 2
    if args.policies and args.controllers:
        print("--policies: give --controllers or --policies, not both")
        return 2
    try:
        policies = load_policies(args.policies)
    except ValueError as exc:
        print(f"--policies: {exc}")
        return 2
    def run_end():
        try:
            base = schema.load_layout(args.model)
            return float(_window(base, None, args.run_length, args.warmup)[1] or 0) or None
        except (ValueError, ModelValidationError):
            return None         # the study itself refuses it, in its own words

    window, problem = player_options(args, bool(args.player), run_end)
    if problem:
        print(problem)
        return 2
    asked = None
    if args.asked:
        try:            # read before the runs, so a refused file costs none
            asked = read_asked(args.asked)
        except netguard.GuardError as exc:
            print(f"--asked: {exc.code}: {exc.message}")
            return 2

    try:
        result = run_scenarios(args.model, args.scenarios, replications=args.replications,
                               seed=args.seed, run_length=args.run_length, warmup=args.warmup,
                               crn=not args.no_crn, workers=args.workers, controllers=controllers,
                               policies=policies, baseline=args.baseline or True)
    except ModelValidationError:
        raise                   # the dispatcher prints a model's problems with their codes
    except ValueError as exc:   # a decision point no scenario has, an unpicklable controller (#2230)
        print(f"{'--policies' if policies else '--controllers'}: {exc}")
        return 2
    comparison = result.comparison() if result.results and result.baseline in result.results else None
    if comparison is not None:
        shown = comparison
        if not args.all:        # D1227: the short table; `--out` below still gets everything
            keys = args.kpis or [k for k in comparison["KPI"].unique() if k.startswith("system/")]
            shown = comparison[comparison["KPI"].isin(keys)]
            if shown.empty:
                print("no such KPI; --all lists every key")
                return 2
        print(shown.to_string(index=False) if args.all else _compact(shown))
    else:
        print("no scenarios completed")

    if args.out:
        out = Path(args.out)
        if comparison is None:
            print("nothing to write")
        elif out.suffix.lower() == ".csv":
            comparison.to_csv(out, index=False)
            print(f"Comparison written to {out}")
        else:
            from nagasim import investment          # it imports this module
            layout = api.load_layout(args.model)
            with pd.ExcelWriter(out) as writer:
                comparison.to_excel(writer, index=False, sheet_name="Comparison")
                # D172: only for a model with the section whose baseline was run.
                if (layout.get("investment") is not None and
                        (investment.investment_settings(layout)["baseline"] or BASELINE)
                        in result.results):
                    investment.investment_case(result, layout).to_excel(
                        writer, index=False, sheet_name="Investment")
            print(f"Comparison written to {out}")

    if args.report:
        from nagasim.report import build_report
        base_layout = api.load_layout(args.model)
        base_results = result.results.get(result.baseline) or next(iter(result.results.values()), None)
        if base_results is None or comparison is None:
            print("no scenarios completed; report not written")
        else:
            build_report(base_layout, base_results, experiment=result,
                         title=Path(args.model).stem, path=args.report, kpis=args.kpis)
            print(f"Report written to {args.report}")

    if args.player:
        if not result.results:
            print("no scenarios completed; player not written")
        else:
            from nagasim.player import build_player, disk_pictures, page_title
            layout = api.load_layout(args.model)
            try:
                recordings = record_scenarios(layout, result, run_length=args.run_length,
                                              warmup=args.warmup, max_events=args.max_events,
                                              controllers=controllers, window=window,
                                              policies=policies)
            except ValueError as exc:       # a window outside a scenario's own run (D1900)
                print(exc)
                return 2
            refused = cap_before_window(recordings, window)
            if refused:         # a page of the window would show nothing of it
                print(refused)
                return 2
            try:
                build_player(layout, recordings, experiment=result,
                             title=page_title(layout, Path(args.model).stem),
                             path=args.player, asked=asked, pictures=disk_pictures(layout, args.model),
                             language=args.lang, window=window)
            except ValueError as exc:       # over the size limit
                print(f"--player: {exc}")
                return 1
            print(f"Player written to {args.player}")
            if Path(args.player).exists():
                from nagasim.core.timeunits import units_of
                print(recording_line(recordings, args.player, units_of(layout.get("simulation")).time))
                # D1905: a published page gets the summary and guideline only; check_layout lists
                # the pairs (a run never checks the canvas, so a shipped model stays quiet).
                for line in layout_checks.report_lines(layout, limit=0):
                    print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
