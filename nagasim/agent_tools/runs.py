"""Run and analysis tools: run_model, scenarios, precision, reality checks,
loop dominance, warm-up, optimize, calibrate, forecast, policy evaluation,
surrogate fitting and export (F2: runs and studies).
"""
from __future__ import annotations

import re
from contextlib import contextmanager

import numpy as np
from typing import Literal

from nagasim import api, experiments, explain, investment, laws, loopdominance, modelcheck, uncertainty
from nagasim import optimize as optimize_mod
from nagasim import logcapture
from nagasim.core import loglevels, plainlines
from nagasim.core.schema import ModelValidationError, format_problems
from nagasim.exporters import EXPORTER_REGISTRY
from nagasim.settings import trusted

from .core import (
    MAX_ROWS, ToolError, _budget, _problems, document_args, report as _progress, edit_result, finite, _digest, open_document,
    _records, _results_of, _rows, runnable_layout, _upsert, not_recorded_error, note_asked, override_hint,
    published, recorded, run_failed, told_messages, tool, workspace,
)

# Closed sets are Literals (D1219): the values are in the schema a client reads, not only in prose.
Goal = Literal["min", "max"]
# D1395: the run log levels and profiles, as `loglevels.NAMES` spells them (a test holds the two equal).
LogLevel = Literal["kpi", "series", "full", "study", "explore", "replay"]
_STUDY_LEVEL = "What each point records, as run_model's; default: the lowest that records the KPIs."


def _check_study_level(log_level, kpis) -> None:
    """E_NOT_RECORDED before any run when an explicit study *log_level* does not record one of
    the KPIs it would judge (D1395): the engine keeps the caller's level, so a too-low one would
    give the search NaN responses instead of the level to ask for."""
    error = None if log_level is None else loglevels.unrecorded(kpis, log_level)
    if error is not None:
        raise not_recorded_error(error, hint="call the tool again with log_level='{needed}', "
                                             "or leave it out")

document_args("run_model", model="Workspace model name.",
               replications="Independent replications; defaults to the model's own setting.",
               run_length="Run length in base time units; defaults to the model's own setting.",
               warmup="Warm-up time before statistics start; defaults to the model's own setting.",
               seed="First replication's seed; replication r uses seed + r.",
               bind_data="Resolve series:/orders data bindings at run time first (default "
                         "false), like the UI/CLI's `--bind`. This does NOT write bulk data "
                         "into the model; it only affects this run.",
               max_seconds="Wall-clock budget; the run stops cleanly and returns what finished.",
               log_level="kpi (summary frames), series (+ timeseries, dashboard), full (+ the three "
                         "logs); study = kpi, explore and replay = full. Default explore, unless the "
                         "model file sets its own. A frame left out gives E_NOT_RECORDED.")


document_args("check_model_opens", model="Workspace name of the model to check.",
               max_seconds="Wall-clock budget for the run; a run it stops answers status \"stopped\", "
                           "neither a pass nor a fail.")


@tool(read_only=True, returns={"model": str, "passed": bool, "status": str, "message": str})
def check_model_opens(model: str, max_seconds: float | None = None) -> dict:
    """The open-and-run gate: does the model open in the editor with NO errors, using the
    plugins this person enabled, and run one replication? Call it before you say a model you
    built or edited is done; a model that fails it is not done.

    "status" is "pass", "fail" or "stopped" (the budget ran out: it opens with no errors but the
    run was not finished); the message says what failed first (an error in the Problems panel,
    with its fix, or the exception of the run). A block type that "comes from a plugin that is not
    loaded" needs the person to trust its folder in Settings > Plugins; `propose_plugin_folder` can
    only suggest one.
    """
    doc = workspace().document(model)
    gate = modelcheck.open_and_run(doc.to_layout(), max_seconds=max_seconds)
    status = "stopped" if gate.status == "inconclusive" else gate.status
    return {"model": model, "passed": gate.passed, "status": status, "message": gate.message}


document_args("propose_plugin_folder", model="Workspace name of the model that needs the plugin.",
               folder="The plugin folder, inside the workspace (relative to its root, or absolute "
                      "under it).")


@tool(returns={"model": str, "folder": str, "state": str, "enabled": bool})
def propose_plugin_folder(model: str, folder: str) -> dict:
    """Propose a plugin folder for the person to trust. It is added to their Settings > Plugins
    list SWITCHED OFF and marked "added by assistant": nothing in it runs until the person ticks
    it there. Only a folder inside this workspace can be proposed; a folder already listed is
    left exactly as it is. Tell the person to open Settings > Plugins and enable it.

    "state" is "proposed" (added, off), or "listed" (already there, with "enabled" saying
    whether the person turned it on).
    """
    workspace().document(model)
    path = workspace().resolve(folder, must_exist=True)
    if not path.is_dir():
        raise ToolError("E_NOT_A_FOLDER", f"not a folder: {folder}", "give the plugin folder itself")
    if path.resolve() == workspace().root.resolve():
        # #1738: the root holds every file the assistant writes; only a folder inside it is proposed
        raise ToolError("E_WORKSPACE_ROOT", "the workspace root itself cannot be a plugin folder",
                        "put the plugin's .py files in a folder inside the workspace and propose that")
    found = trusted.find("plugin_folder", path)
    if found is not None:
        return {"model": model, "folder": str(path), "state": "listed", "enabled": found.enabled}
    try:
        trusted.add("plugin_folder", path, added_by="assistant", enabled=False)
    except trusted.StoreUnreadable as exc:
        raise ToolError("E_TRUST_STORE_UNREADABLE", str(exc),
                        "ask the person to repair or remove the file; it is never written over") from None
    return {"model": model, "folder": str(path), "state": "proposed", "enabled": False}


@tool(logged=True, returns={
    "model": str, "replications": int, "system": dict, "resources": dict, "user_stats": dict,
    "frames": list, "laws": dict, "entities": dict, "levels": dict, "queues": dict,
    "bindings": dict, "agents": dict, "wip": dict, "stations": dict, "release": dict,
    "plates": dict, "problems": list, "log_level": str,
    "zero": (list, "KPI keys (as `kpis=` takes them) that were 0 in every replication; they are left out of the tables"),
    "blocks": (list, "one line per FLOWBELT, PICKCELL and CONVEYOR, the worst first (most missed per minute or blocked %), at most 10; "
                     "means over replications"),
    "blocks_more": (int, "how many more block lines there were; `get_kpi_table` has them"),
    "editor": (str, "where Naga shows what no tool here can: live controls, agents in 3D")})
def run_model(model: str, replications: int | None = None, run_length: float | None = None,
              warmup: float | None = None, seed: int = 0, bind_data: bool = False,
              max_seconds: float | None = None, log_level: LogLevel | None = None) -> dict:
    """Run (simulate) a model over its replications and return a COMPACT KPI digest, never the
    raw frames.

    Every KPI is a mean with the half-width of its 95% confidence interval over replications
    (null with one replication); a half-width near the mean needs more replications
    (`run_to_precision`). Page the full frames with `get_kpi_table`; a lower
    `log_level` is faster.

    `bind_data=true` resolves `series:` and `orders` data bindings at RUN TIME within this
    workspace's permissions; unresolved ones are counted in "bindings". Preview with `resolve_data_bindings`.

    "laws": operational-law checks (utilisation, load, Little, flow, censoring, initial bias),
    warnings only; "not_run" {count, names}: checks that could not run. "entities", "levels", "queues", "agents", "wip", "stations", "release",
    "plates": when the model has them, as {mean, ci_half_width}. "problems": only if the run
    raised some. "log": what the run logged, repeats counted.
    """
    ws = workspace()
    doc = ws.document(model)
    # The level is applied here, not by run_model's argument, so the layout the laws judge below
    # is the one that ran and its own checks are reused (D906). No level asked: explore, unless the
    # model file sets its own level or record_logs, which then stands.
    layout = runnable_layout(doc, model)
    if log_level is None and not loglevels.model_sets_own(layout):
        log_level = "explore"
    if log_level is not None:
        layout = loglevels.apply_level(layout, log_level)
    base_dir = doc.path.parent if doc.path is not None else ws.root
    try:
        results = api.run_model(layout, replications=replications, seed=seed, warmup=warmup,
                                run_length=run_length, bind_data=bind_data, base_dir=base_dir,
                                network=ws.network, confine_to=ws.root,
                                should_stop=_budget(max_seconds), on_progress=_progress)
    except RuntimeError as exc:
        # DEVLOG #411: a model error found only while running (the blocks raise
        # RuntimeError) must reach the agent as an answer, not undo its turn.
        raise run_failed(exc, "it validated but failed while running: fix what the message names and run again") from exc
    if results is None:
        raise ToolError("E_NO_RESULTS", "the run produced no completed replication",
                        "raise max_seconds, or lower replications/run_length")
    ws.results[model] = results
    _drop_repeated_problems(doc)
    digest = _digest(results)
    _trim_digest(digest, results)
    digest.update({"model": model, "frames": sorted(results), "laws": _run_laws(layout, results, warmup),
                   "log_level": results.log_level})
    if bind_data and (bound := _binding_problems(results)):
        digest["bindings"] = bound
    if results.run_problems:         # D1389: only when the run raised some, so no digest grows
        digest["problems"] = [p.as_dict() for p in results.run_problems]
    if editor := editor_route(layout):
        digest["editor"] = editor
    note_asked(model, {"tool": "run_model", "warnings": [{"name": c["name"], "why": c["why"]}
                                                         for c in digest["laws"]["partial"]]})
    return digest


# The model file's dashboard section, named through a constant: the tool-levels test reads a
# string constant equal to a frame name ("dashboard" is one) as a frame the tool reads.
_DASHBOARD_SECTION = "dashboard"


def editor_route(layout: dict) -> str | None:
    """D2139: one line naming where the product shows a model's live controls and its agents
    in 3D, which no engine tool can show, so a session without a screen does not call them
    missing. None when the model has neither."""
    controls = bool((layout.get(_DASHBOARD_SECTION) or {}).get("controls"))
    agents = bool(layout.get("populations"))
    if not (controls or agents):
        return None
    parts = (["Run > Run Live moves the dashboard controls while it runs"] if controls else []) + \
            (["the 3D view draws the agents"] if agents else [])
    here = " Here: view_3d draws a picture of them." if agents and published("view_3d") else ""
    return "In Naga Studio, a desktop editor built on Naga: " + "; ".join(parts) + "." + here


# The digest's nested sections and the `flatten_kpis` prefix each one's names carry (D2000).
_NESTED_KPIS = {"resources": "resource", "entities": "entity", "levels": "level", "queues": "queue",
                "agents": "agent"}


def _is_zero(entry: dict) -> bool:
    return entry.get("mean") == 0 and entry.get("ci_half_width") in (0, None)


def _trim_digest(digest: dict, results) -> None:
    """D2000: a KPI that is zero in every replication is named once under "zero" (by its
    `kpis=` key) instead of carrying a mean and a half-width, and a belt, pick cell or conveyor
    gets one line under "blocks" from its summary frame (what `get_kpi_table` took two calls to
    show). Both keys appear only when there is something to say."""
    zero = []
    for section, prefix in (("system", "system"), ("user_stats", "user")):
        for name in [n for n, e in digest[section].items() if _is_zero(e)]:
            del digest[section][name]
            zero.append(f"{prefix}/{name}")
    for section, prefix in _NESTED_KPIS.items():
        for name, columns in list(digest.get(section, {}).items()):
            for column in [c for c, e in columns.items() if _is_zero(e)]:
                del columns[column]
                zero.append(f"{prefix}/{name}/{column}")
            if not columns:
                del digest[section][name]
    if zero:
        digest["zero"] = zero
    lines = []      # (severity, text): the worst blocks stay when there are many (D2000)
    for frame, label, key, fields, worst in _BLOCK_LINES:
        table = results.get(frame)
        if table is None or table.empty:
            continue
        means = table.drop(columns=["Run"], errors="ignore").groupby(key, sort=False).mean(numeric_only=True)
        for name, row in means.iterrows():
            lines.append(((finite(row.get(worst)) or 0.0) if worst else 0.0,
                          f"{label} {name}: " + ", ".join(
                              f"{text} {finite(row[col]):.4g}" for col, text in fields
                              if col in row and finite(row[col]) is not None)))
    if lines:
        lines.sort(key=lambda item: -item[0])
        digest["blocks"] = [text for _, text in lines[:_MAX_BLOCK_LINES]]
        if len(lines) > _MAX_BLOCK_LINES:
            digest["blocks_more"] = len(lines) - _MAX_BLOCK_LINES


_MAX_BLOCK_LINES = 10


# (frame, the words a line starts with (not the type name: D1935 rule 7), its name column, [(column, words)], the column that ranks the worst first):
# the mean over replications.
_BLOCK_LINES = (
    ("flowbelt_summary", "belt", "Belt", (("Missed Per Min", "missed/min"), ("Missed", "missed"),
                                              ("Rejected", "rejected")), "Missed Per Min"),
    ("pickcell_summary", "pick cell", "Cell", (("Cycles", "picks"), ("Avg Cycle", "cycle"),
                                              ("Manoeuvres Per Min", "moves/min")), None),
    ("conveyor_summary", "conveyor", "Conveyor", (("Exited", "exited"), ("Avg Transit Time", "transit"),
                                                  ("Blocked %", "blocked %")), "Blocked %"))


def _drop_repeated_problems(doc) -> None:
    """#2093: a warning the run logged that an earlier answer on this document already returned
    as a problem (`told`: open_model, validate_model, write_model, an edit's `introduced`) is not
    repeated in `log`; one the caller was never given (past MAX_PROBLEMS, or a model no tool
    answer listed) stays. Matched on the text as `log` carries it, cut at 300 characters. The
    engine's own log (naga run, the Python API) keeps its single line."""
    cap = logcapture.current()
    told = told_messages(doc)
    if cap is None or not told or not cap.entries():
        return
    known = set()
    current = _problems(doc)
    for found in current:
        if found.message in told:
            for text in (found.message, plainlines.plain(found), *format_problems([found])):
                known.update((text, logcapture.cut(text)))
    # a problem since fixed is forgotten, so the set stays the size of the model's problems
    # and a problem that comes back is told again (final review M1)
    told &= {found.message for found in current}

    def repeats(message: str) -> bool:
        text = message.removeprefix("warning: ").removeprefix("error: ")
        return message in known or text in known or re.sub(r"^[EW]_[A-Z0-9_]+: ", "", text) in known
    cap.forget(repeats)


def _binding_problems(results) -> dict | None:
    """{"problems", "first"} for the data bindings a bind_data run could not resolve (#1769): the run
    went on with the file's own values, and the answer says so instead of only the server log."""
    frame = results.get("data_inputs") if hasattr(results, "get") else None
    if frame is None or "Problem" not in frame:
        return None
    bad = frame[frame["Problem"].astype(str) != ""]
    if bad.empty:
        return None
    first = bad.iloc[0]
    return {"problems": int(len(bad)), "first": f"{first['Binding']}: {first['Problem']}"[:300]}


def _run_laws(layout: dict, results, warmup: float | None = None) -> dict:
    """`laws.summary` of a run, judged with the warm-up the run used (D684)."""
    ran = getattr(results, "_layout", None)
    if ran is not None:
        # D906: the run's own checks when they judge the same thing; otherwise
        # (results from another layout, another warm-up) the direct path below.
        asked = warmup if warmup is not None else (layout.get("simulation") or {}).get("warmup") or 0.0
        if asked == results._warmup and ran == layout:
            found = results.checks()
            if not found.note:
                return {k: v for k, v in found.as_dict().items() if k != "note"}
    not_run: list = []
    found = laws.checks(layout, results, warmup=warmup, not_run=not_run)
    return laws.summary(found, not_run)


document_args("get_kpi_table", model="Workspace name of a model that has been run.",
               frame="Which frame: system, resource_summary, entity_summary, user_summary, "
                     "store_summary, entity_log, resource_log, store_log, timeseries, or "
                     "any other name the run's `frames` lists (a conveyor line adds "
                     "conveyor_flow, conveyor_zones, transfer_summary, route_holds, "
                     "link_flow).",
               offset="Rows to skip.",
               limit="Rows to return (at most 200).")


@tool(read_only=True, reads_frames=tuple(loglevels.FRAME_LEVEL), returns={
    "model": str, "frame": str, "total": int, "offset": int, "count": int, "rows": list,
    "has_more": bool, "next_offset": int | None})
def get_kpi_table(model: str, frame: str, offset: int = 0, limit: int = 50) -> dict:
    """Page through one results frame of the last `run_model` for this model.

    Use it when the digest is not enough -- to see per-resource detail, the
    per-entity log, or a time series. Ask for the smallest window you need:
    `entity_log` and `timeseries` have thousands of rows.
    """
    results = _results_of(model)
    data = results.get(frame)
    if data is None and (missing := not_recorded_error(
            results, frame, hint="re-run run_model with log_level='{needed}'")) is not None:
        raise missing               # D1395: left out by the run's level, never an empty table
    if data is None and frame in getattr(results, "_dropped", ()):
        import pandas as pd             # D1321: a frame with no rows is left out of the results
        data = pd.DataFrame()
    if data is None:
        raise ToolError("E_UNKNOWN_FRAME", f"no results frame named '{frame}'",
                        f"use one of: {', '.join(sorted(results))}")
    return {"model": model, "frame": frame, **_rows(data, offset, limit)}


def _explain_key(kpi: str) -> str:
    """A KPI in the study goal's forms ("Avg Throughput Time", "Server/Time in Queue Avg") as the
    results key explain_kpi reads ("system/...", "resource/Server/..."), so one name works in a goal,
    what_if and here (S2-13); any other key is passed on for explain to judge."""
    frame, _, rest = kpi.partition("/")
    if not rest:
        return f"system/{kpi}"
    return kpi if frame in experiments._BARE_FRAMES else f"resource/{kpi}"


@contextmanager
def _kpi_errors():
    """A KPI key the results do not have is E_UNKNOWN_KPI with the nearest keys, before the run (#1728)."""
    try:
        yield
    except experiments.UnknownKPIError as exc:
        raise ToolError("E_UNKNOWN_KPI", str(exc),
                        f"nearest: {', '.join(exc.nearest)}" if exc.nearest
                        else "name a KPI from run_model's digest or get_kpi_table", exc.nearest) from None


document_args("run_scenarios", model="Workspace model name.",
               scenarios="Scenarios to run (default all), with the baseline.",
               kpis="KPI keys, e.g. [\"system/Avg Throughput Time\"]; default the system KPIs.",
               replications="Replications per scenario.",
               run_length="Run length in base time units.",
               warmup="Warm-up time.",
               seed="Base seed.",
               crn="Common random numbers (default true): paired-t.",
               max_seconds="Wall-clock budget for the whole sweep.",
               policies="{scenario: {decision point: built-in name or workspace policy file}}.",
               baseline="Scenario to compare against.")


_COMPARED = ("Mean", "LB", "UB", "Diff vs baseline", "Diff LB", "Diff UB")


def _split_zero_kpis(table):
    """D2000: the comparison without the KPIs that are zero in every scenario (mean, bounds and
    differences all 0 or absent), and their names."""
    if table.empty:
        return table, []
    numbers = table[list(_COMPARED)]
    nonzero = (numbers.fillna(0) != 0).any(axis=1) | table["Mean"].isna()
    zero = [k for k, kept in nonzero.groupby(table["KPI"], sort=False).any().items() if not kept]
    return table[~table["KPI"].isin(zero)], zero


def _replications_of(result) -> int:
    """How many replications the scenarios ran (the baseline's)."""
    frame = result.results[result.baseline].get("system")
    return 0 if frame is None or frame.empty else int(frame["Run"].nunique())


def _policy_controllers(policies: dict, seed: int) -> dict:
    """{scenario: {decision point: Controller}} from the tool's names and workspace policy files
    (D1915): a file only through `workspace().resolve` (netguard), read as data, never as code."""
    from nagasim import rl
    from nagasim.policyfile import PolicyFileError

    builtins = ", ".join(rl._BUILTIN_CONTROLLERS)
    out = {}
    for scenario, points in policies.items():
        if not isinstance(points, dict):
            raise ToolError("E_BAD_ARGUMENT", f"policy '{scenario}' must map decision points to controllers",
                            "give {scenario: {decision point: controller}}")
        out[scenario] = {}
        for point, spec in points.items():
            if not isinstance(spec, str):
                raise ToolError("E_BAD_ARGUMENT", f"policy '{scenario}': controller of '{point}' must be a "
                                "name or a policy file path", f"built-ins: {builtins}, or a workspace path")
            if spec in rl._BUILTIN_CONTROLLERS:
                out[scenario][point] = rl._resolve_controller(spec, seed)
                continue
            if not any(c in spec for c in "/\\.:"):      # a bare word: a misspelt built-in, not a file
                raise ToolError("E_BAD_ARGUMENT", f"policy '{scenario}': unknown built-in controller "
                                f"'{spec}'; built-ins: {builtins}", "or give a workspace policy file")
            path = workspace().resolve(spec, must_exist=True)
            try:
                out[scenario][point] = rl._resolve_controller(path, seed)
            except (PolicyFileError, OSError) as exc:
                raise ToolError("E_BAD_ARGUMENT", f"policy '{scenario}': {spec}: {exc}",
                                "give a table or linear policy file (nagasim.policyfile)") from None
    return out


@tool(logged=True, returns={"model": str, "scenarios": list, "baseline": str, "crn": bool,
                            "comparison": list, "completed": bool, "laws": dict, "problems": dict,
                            "zero": (list, "KPI keys that were 0 in every scenario; they are left out of `comparison`")})
def run_scenarios(model: str, scenarios: list[str] | None = None, kpis: list[str] | None = None,
                  replications: int | None = None, run_length: float | None = None,
                  warmup: float | None = None, seed: int = 0, crn: bool = True,
                  max_seconds: float | None = None, policies: dict | None = None,
                  baseline: str | None = None) -> dict:
    """Run the model's scenarios and compare them against the baseline with confidence
    intervals: which option is better, and whether the difference is significant.

    Per KPI and scenario: its mean with its CI, the DIFFERENCE against the baseline with
    its own CI, and whether that interval excludes zero. Not significant means "not
    distinguishable at this replication count", not "no difference". "gap_pct": the
    difference in % of the baseline's mean.

    "laws": each scenario's law checks {scenario: {"passed", "partial"}}, as run_model's; a
    partial law means no valid result to compare. "problems" and "log" as in run_model.
    """
    doc = workspace().document(model)
    stop = _budget(max_seconds)
    controllers_of = None if policies is None else _policy_controllers(policies, seed)
    with _kpi_errors():
        # The probe learns the KPI keys on stored scenarios only: a policy-only name is no scenario there.
        probe = None if scenarios is None else [n for n in scenarios if n not in (policies or {})]
        names = experiments.resolve_kpis(doc.to_layout(), kpis, probe, seed=seed, run_length=run_length,
                                         warmup=warmup, should_stop=stop)
    try:
        result = experiments.run_scenarios(doc.to_layout(), scenarios, replications=replications,
                                           seed=seed, run_length=run_length, warmup=warmup, crn=crn,
                                           should_stop=stop, on_progress=_progress,
                                           policies=controllers_of, baseline=baseline or True)
    except ModelValidationError:
        raise                       # E_INVALID_MODEL with its hint (an unknown scenario or baseline)
    except ValueError as exc:       # a decision point the model does not have (#2230), checked before any run
        raise ToolError("E_BAD_ARGUMENT", str(exc), "name the decision points of the model's "
                        "Policy-mode DECIDE blocks") from None
    rows = []       # a study its budget stopped before the benchmark finished compares nothing
    zero = []
    if result.baseline in result.results:
        table = result.comparison(kpis=None if names is None else list(names.values()))
        if kpis is None:
            table = table[table["KPI"].str.startswith("system/")]
        table, zero = _split_zero_kpis(table)       # D2000
        rows = _records(table.head(MAX_ROWS), {
            "kpi": "KPI", "scenario": "Scenario", "mean": ("Mean", finite),
            "lb": ("LB", finite), "ub": ("UB", finite),
            "diff": ("Diff vs baseline", finite), "diff_lb": ("Diff LB", finite),
            "diff_ub": ("Diff UB", finite), "gap_pct": ("Gap %", finite),
            "significant": ("Significant", bool),
            "replications_needed": ("Replications Needed", finite), "crn_ratio": ("CRN Ratio", finite),
        })
        if _replications_of(result) == 1:      # a half-width of one run is null: leave the keys out
            rows = [{k: v for k, v in row.items() if v is not None} for row in rows]
    laws_of = {name: {"passed": c.passed, "partial": list(c.partial)} for name, c in result.checks().items()}
    reply = {"model": model, "scenarios": result.scenarios, "baseline": result.baseline, "crn": result.crn,
             "completed": result.completed, "comparison": rows, "laws": laws_of}
    if zero:
        reply["zero"] = zero
    # D1521: each scenario's run-time warnings, as run_model's `problems`; only when some had any.
    found = {name: [p.as_dict() for p in res.run_problems] for name, res in result.results.items()
             if res.run_problems}
    if found:
        reply["problems"] = found
    return reply


document_args("what_if", model="Workspace model name.",
               overrides="Scenario-style overrides, e.g. [{\"path\": \"resources.Server.capacity\", "
                         "\"value\": 2}]; nothing is saved to the model.",
               kpis="KPI keys to judge; omit for the system KPIs.",
               goals="Optional {kpi: \"min\" | \"max\"}: with it the verdict reads better/worse.",
               start="First replication count (doubles until the answer is clear).",
               cap="Most replications to try.",
               run_length="Run length in base time units.", warmup="Warm-up time.",
               seed="Base seed.", max_seconds="Wall-clock budget.")


@tool(returns={
    "model": str, "n": int, "met": bool, "completed": bool, "kpis": list, "input_note": dict})
def what_if(model: str, overrides: list[dict], kpis: list[str] | None = None, goals: dict | None = None,
            start: int = 5, cap: int = 50, run_length: float | None = None,
            warmup: float | None = None, seed: int = 0, max_seconds: float | None = None) -> dict:
    """Ask "what if I change this?" without editing the model: run the baseline
    and the changed model on paired seeds, doubling replications (start, 2x, ...
    up to cap) until every KPI's difference interval excludes zero or the cap.

    Verdict per KPI is "better"/"worse" (when goals names the direction),
    "higher"/"lower" (otherwise) or "not distinguishable" (the cap was reached
    with the interval still across zero: the change is too small to see at this
    effort, not proven absent), or "unchanged" (identical in every paired
    replication, such as a count the change does not touch).

    When input_uncertainty has run on this model, "input_note" quotes it beside the
    verdict, never merged with it: the change's difference measured for these same
    overrides, else the level's spread, labelled "level" (a level's spread is not the
    difference's). No note when nothing was measured.
    """
    try:
        with _kpi_errors():
            out = experiments.what_if(workspace().document(model).to_layout(), overrides, kpis,
                                      start=start, cap=max(2, min(int(cap), 200)), seed=seed,
                                      run_length=run_length, warmup=warmup, goals=goals,
                                      should_stop=_budget(max_seconds))
    except ModelValidationError as exc:
        raise ToolError("E_BAD_OVERRIDE", "; ".join(exc.problems),
                        override_hint(exc))
    note = uncertainty.what_if_note(recorded(model), overrides,
                                    [r["kpi"] for r in out["kpis"]])
    note_asked(model, {"tool": "what_if", "overrides": overrides,
                       "kpis": [{k: r[k] for k in ("kpi", "diff", "diff_lb", "diff_ub", "verdict")}
                                for r in out["kpis"][:MAX_ROWS]]})
    return {"model": model, **out, **({"input_note": note} if note else {})}


document_args("explain_kpi", model="Workspace model name.",
               kpi="The KPI to explain: \"system/Avg Throughput Time\", \"system/Avg WIP\", "
                   "\"system/Avg WIP (Little)\", \"system/Throughput (per time unit)\" or one "
                   "resource's \"resource/<name>/<metric>\".",
               overrides="Optional scenario-style overrides, as in what_if: with them the rows "
                         "compare the baseline and the changed model on paired seeds; nothing "
                         "is saved to the model.",
               replications="Replications of the one batch; with overrides the first count, "
                            "doubled until the KPI's difference is clear.",
               cap="Most replications to try with overrides.",
               run_length="Run length in base time units.", warmup="Warm-up time.",
               seed="Base seed.", max_seconds="Wall-clock budget.",
               sensitivity="Optional study_sensitivity answer (or its sensitivity.json): its "
                           "changes_answer paths join the factors for optimize.")


@tool(returns={
    "model": str, "kpi": str, "mode": str, "n": int, "completed": bool, "unit": str | None,
    "value": dict, "rows": list, "coverage": float | None, "summary": str, "notes": list,
    "suggested_test": dict | None, "factors": list, "factors_from": list})
def explain_kpi(model: str, kpi: str, overrides: list[dict] | None = None, replications: int = 5,
                cap: int = 50, run_length: float | None = None, warmup: float | None = None,
                seed: int = 0, max_seconds: float | None = None,
                sensitivity: dict | None = None) -> dict:
    """What makes up a KPI, in one call: its contributors, ranked, each a measured number with
    its 95% interval, plus one suggested what_if test of the top one (never run).

    Time KPIs (and WIP, by Little's law): per resource, the wait a completed entity spent
    there, and the rest as "processing and moving" ("coverage" says how much the waits add up
    to). Throughput: per resource its bottleneck share (when outputs.bottleneck is collected)
    or its usage, with down and blocked. A resource KPI: that resource's usage, down, blocked
    and wait. With overrides: the same rows for the baseline and the changed model, ranked by
    the paired difference with a verdict (higher, lower, not distinguishable, unchanged).

    A ranking says how the KPI is made up, not why: pass the suggested test's "arguments" to
    what_if to spend that run. "factors" is a hypothesis to search, not a finding (top
    resources' capacities, sensitivity paths, at most 4): pass it to optimize unchanged.
    """
    layout = workspace().document(model).to_layout()
    kpi = _explain_key(kpi)
    try:
        out = explain.explain_kpi(layout, kpi, overrides,
                                  replications=max(2, min(int(replications), 200)), cap=max(2, min(int(cap), 200)),
                                  seed=seed, run_length=run_length, warmup=warmup,
                                  should_stop=_budget(max_seconds))
    except ModelValidationError as exc:
        raise ToolError("E_BAD_OVERRIDE", "; ".join(exc.problems),
                        override_hint(exc))
    except api.WarmupPastEndError as exc:
        raise ToolError(exc.code, str(exc), "shorten the warm-up or lengthen the run") from None
    except ValueError as exc:
        raise ToolError("E_UNKNOWN_KPI", str(exc),
                        "name a KPI from run_model's digest or get_kpi_table") from None
    # Bounds from the model optimize will search, the saved one, not the overridden one.
    found = explain.factors_from(layout, out,
                                 sensitivity if isinstance(sensitivity, dict) else None)
    note_asked(model, {"tool": "explain_kpi", "kpi": kpi, "overrides": overrides or [],
                       "suggested_test": out.get("suggested_test"), "factors": found["factors"]})
    return {"model": model, **out, "notes": out["notes"] + found["notes"],
            "factors": found["factors"], "factors_from": found["from"]}


document_args("investment_case", model="Workspace name of the model to run; it needs an "
                                        "`investment` section.",
               replications="Independent replications (capped at 200, like run_to_precision); "
                            "defaults to the model's own setting.",
               seed="First replication's seed; replication r uses seed + r.")


@tool(returns={"model": str, "settings": dict, "table": list})
def investment_case(model: str, replications: int | None = None, seed: int = 0) -> dict:
    """Run the model's scenarios and price each against the baseline (is an option worth the
    money?): extra capex, saving per year, payback, NPV and ROI over the `investment`
    section's horizon, with confidence intervals from several replications.

    A model without an `investment` section answers E_NO_INVESTMENT.
    """
    layout = workspace().document(model).to_layout()
    if layout.get("investment") is None:
        raise ToolError("E_NO_INVESTMENT", f"model '{model}' has no investment section",
                        "add an `investment` section (and flag upfront fixed_costs with "
                        "capex: true), then call this again")
    if replications is not None:
        replications = max(1, min(int(replications), 200))
    result = experiments.run_scenarios(layout, replications=replications, seed=seed)
    try:
        table = investment.investment_case(result, layout)
    except ValueError as exc:
        raise ToolError("E_INVESTMENT", str(exc),
                        "check the investment section's baseline and throughput keys") from exc
    rows = _records(table.head(MAX_ROWS), {
        c: c if c == "Scenario" else (c, bool if c == "Pays Back" else finite)
        for c in investment.COLUMNS})
    return {"model": model, "settings": investment.investment_settings(layout), "table": rows}


document_args("run_to_precision", model="Workspace model name.",
               kpi="The KPI key to target, e.g. \"system/Avg Throughput Time\".",
               relative="Target half-width as a fraction of the mean (default 0.05 = 5%).",
               absolute="Target half-width in the KPI's own units; overrides `relative`.",
               max_replications="Hard cap on replications.",
               run_length="Run length in base time units.",
               warmup="Warm-up time.",
               seed="Base seed.",
               max_seconds="Wall-clock budget.")


@tool(returns={
    "model": str, "kpi": str, "replications": int, "mean": float, "half_width": float,
    "target": float, "met": bool, "confidence": float})
def run_to_precision(model: str, kpi: str, relative: float = 0.05,
                     absolute: float | None = None, max_replications: int = 200,
                     run_length: float | None = None, warmup: float | None = None,
                     seed: int = 0, max_seconds: float | None = None) -> dict:
    """Keep adding replications until one KPI's confidence interval is narrow
    enough (how sure the answer is), then report how many it took.

    Use it instead of guessing a replication count: "how many runs do I need to
    call this number to within 5%". If `met` comes back false, the cap or the
    time budget was hit first and the reported half-width is what you actually
    have.
    """
    ws = workspace()
    doc = ws.document(model)
    results, report = experiments.run_until_precision(
        doc.to_layout(), kpi, relative=relative, absolute=absolute,
        max_replications=max_replications, run_length=run_length, warmup=warmup, seed=seed,
        should_stop=_budget(max_seconds), on_progress=_progress)
    if results is not None:
        ws.results[model] = results
    return {"model": model, **{k: (finite(v) if isinstance(v, float) else v)
                               for k, v in report.items()}}


document_args("run_reality_checks", model="Workspace model name.",
               run_length="Run length in base time units; defaults to the model's own setting.",
               warmup="Warm-up time before statistics start; defaults to the model's own setting.",
               seed="Seed shared by every check's deterministic run (CRN across checks).",
               max_seconds="Wall-clock budget for the whole set of checks.")


@tool(returns={"model": str, "checks": list})
def run_reality_checks(model: str, run_length: float | None = None, warmup: float | None = None,
                       seed: int = 0, max_seconds: float | None = None) -> dict:
    """Run the model's Vensim-style reality checks: an input imposed on the
    model (e.g. "workforce = 0") paired with a constraint expected to hold
    given it (e.g. "then production = 0"). Each check is one deterministic
    replication; a check with no violation passes.

    "violation_time" and "snapshot" (the LEVEL/AUX/FLOW values at that instant) are null for a
    check that passed; "note" is "" or a word on the outcome, such as an "eventually" check
    that held from the start of its window.
    """
    doc = workspace().document(model)
    layout = runnable_layout(doc, model)
    try:
        table = modelcheck.run_reality_checks(layout, seed=seed, run_length=run_length,
                                                 warmup=warmup, should_stop=_budget(max_seconds))
    except api.WarmupPastEndError as exc:
        raise ToolError(exc.code, str(exc), "shorten the warm-up or lengthen the run") from None
    except ValueError as exc:
        raise ToolError("E_REALITY_CHECK", str(exc),
                        "fix the reality_checks section, or the model it overrides into") from None
    checks = [{"check": r["Check"], "passed": bool(r["Passed"]),
              "violation_time": finite(r["Violation time"]),
              "snapshot": ({k: finite(v) for k, v in r["Snapshot"].items()}
                          if r["Snapshot"] is not None else None),
               "note": r["Note"]}
             for r in table.to_dict(orient="records")]
    return {"model": model, "checks": checks}


document_args("run_loop_dominance", model="Workspace name of an SD model (needs simulation.sd).",
               run_length="Run length in base time units; defaults to the model's own setting.",
               seed="Seed of the one replication the analysis runs.",
               top="How many loops to return, strongest mean relative score first.")
# Dominant intervals a loop may list; an oscillation would otherwise list hundreds.
_MAX_INTERVALS = 20


@tool(returns={
    "model": str, "step": float, "truncated": bool, "loop_count": int, "loops": list,
    "warnings": list})
def run_loop_dominance(model: str, run_length: float | None = None, seed: int = 0,
                       top: int = 10) -> dict:
    """Which feedback loop drives an SD model's behaviour, and when (Loops That
    Matter, as in Stella). Runs the model once on its SD grid and scores every
    loop at every step: a loop's relative score is its share of the change in
    its stocks, signed (+ reinforcing, - balancing); the dominant loops at a
    step are the fewest that explain at least half of it.

    The *top* loops by |total|; a loop's "kind" is R/B from the run, U if its sign flips, D if
    never active. Refused with E_LOOP_GRID without simulation.sd.
    """
    doc = workspace().document(model)
    layout = runnable_layout(doc, model)
    try:
        result = loopdominance.analyse(layout, seed=seed, run_length=run_length)
    except loopdominance.LoopDominanceError as exc:
        raise ToolError(exc.problem.code, exc.problem.message, exc.problem.hint) from None
    loops, steps = result["loops"], result["loop_dominance"]
    ranked = loops.reindex(loops["Total"].abs().sort_values(ascending=False, kind="stable").index)
    out = []
    for row in ranked.head(max(1, min(int(top), MAX_ROWS))).to_dict(orient="records"):
        own = steps[steps["Loop"] == row["Loop"]]
        flags, times = own["Dominant"].to_numpy(), own["Time"].to_numpy()
        starts = np.flatnonzero(flags & ~np.r_[False, flags[:-1]])
        ends = np.flatnonzero(flags & ~np.r_[flags[1:], False])
        out.append({"loop": row["Loop"], "kind": row["Kind"], "partition": int(row["Partition"]),
                    "length": int(row["Length"]), "nodes": list(row["Nodes"]),
                    "total": finite(row["Total"]),
                    "dominant": [[float(times[a]), float(times[b])]
                                 for a, b in zip(starts, ends)][:_MAX_INTERVALS]})
    return {"model": model, "step": result["step"], "truncated": result["truncated"],
            "loop_count": len(loops), "loops": out,
            "warnings": [p.as_dict() for p in result["problems"]]}


document_args("suggest_warmup", model="Workspace model name.",
               replications="Replications to run for the estimate.",
               run_length="Run length in base time units.",
               max_seconds="Wall-clock budget.")


@tool(returns={"model": str, "warmup": float, "reliable": bool, "observations": int})
def suggest_warmup(model: str, replications: int = 5, run_length: float | None = None,
                   max_seconds: float | None = None) -> dict:
    """Estimate how much of the run to discard as warm-up, using MSER-5 on the
    throughput-time series.

    A steady-state model starts empty, which biases early observations low; the
    warm-up is the time to reset statistics at. If `reliable` is false the run
    was too short to tell -- lengthen it rather than trusting the number.
    """
    doc = workspace().document(model)
    results = api.run_model(doc.to_layout(), replications=replications, run_length=run_length,
                            warmup=0.0, should_stop=_budget(max_seconds))
    if results is None:
        raise ToolError("E_NO_RESULTS", "the warm-up probe produced no completed replication",
                        "raise max_seconds or run_length")
    suggestion = experiments.suggest_warmup(results)
    return {"model": model, "warmup": finite(suggestion.warmup),
            "reliable": bool(suggestion.reliable), "observations": int(suggestion.index)}


document_args("optimize", model="Workspace model name.",
               factors="[{\"path\": \"resources.Server.capacity\", \"kind\": \"integer\", "
                       "\"low\": 1, \"high\": 5}], kind is continuous/integer/categorical.",
               response="KPI key to optimise, e.g. \"system/Avg Throughput Time\".",
               goal="\"min\" or \"max\".",
               constraints="[[\"<kpi key>\", \"<=\", value], ...] KPI constraints.",
               budget="Total replications the search may spend.",
               replications_per_point="Replications per candidate point.",
               run_length="Run length in base time units.",
               seed="Base seed.",
               method="\"auto\" (pattern search), \"optuna\" (TPE), \"optuna-gp\" "
                      "(Gaussian process, small budgets) or \"optuna-nsga2\" (several "
                      "objectives, returns the Pareto set). The optuna ones need the ml extra.",
               objectives="[[\"<kpi key>\", \"min\"|\"max\"], ...] for \"optuna-nsga2\" (at least two).",
               confirm_top="How many of the best points the final statistical confirmation "
                           "compares (default 3).",
               max_seconds="Wall-clock budget.",
               log_level=_STUDY_LEVEL)


@tool(returns={
    "model": str, "best": dict, "best_mean": float, "converged": bool, "budget_used": int,
    "feasible": bool, "history": list, "confirmed": dict | None, "pareto": list, "sampler": str,
    "laws": dict, "response": str, "goal": str})
def optimize(model: str, factors: list[dict], response: str, goal: Goal = "min",
             constraints: list[list] | None = None, budget: int = 120,
             replications_per_point: int = 5, run_length: float | None = None,
             seed: int = 0, max_seconds: float | None = None, method: Literal["auto", "optuna", "optuna-gp", "optuna-nsga2"] = "auto",
             objectives: list[list] | None = None, confirm_top: int = 3,
             log_level: LogLevel | None = None) -> dict:
    """Search model parameters for the setting that minimises or maximises one KPI within a
    replication budget, then confirm the winner statistically.

    Every factor is an override path plus a range, like a scenario override but varying. The
    budget is a HARD cap on replications, so start small (a few hundred) and raise it if
    `converged` is false. Constraints are judged on confidence intervals, so a point may come
    back "unknown". The best `confirm_top` points go through a ranking-and-selection (KN) step;
    `confirmed` says whether the winner holds. `method="optuna-nsga2"` with `objectives`
    returns the non-dominated set under `pareto` instead of `confirmed`.

    "laws" are the law checks of the best point, from an extra batch of
    `replications_per_point` replications (not in `budget_used`). A warning annotates the
    winner; it never changes `best` or `confirmed`. Say it beside the answer.
    """
    doc = workspace().document(model)
    try:
        specs = [optimize_mod.Factor(**f) for f in factors]
    except TypeError as exc:
        raise ToolError("E_BAD_FACTOR", str(exc),
                        "a factor is {\"path\", \"kind\", \"low\", \"high\"} or "
                        "{\"path\", \"kind\": \"categorical\", \"levels\": [...]}") from None
    _check_study_level(log_level, [response, *(c[0] for c in constraints or ()),
                                   *(o[0] for o in objectives or ())])
    stop = _budget(max_seconds)         # one budget: the search and its law batch
    result = optimize_mod.optimize(doc.to_layout(), specs, response=response, goal=goal,
                                   constraints=[tuple(c) for c in (constraints or ())],
                                   budget=int(budget),
                                   replications_per_point=int(replications_per_point),
                                   run_length=run_length, seed=seed, method=method,
                                   objectives=[tuple(o) for o in (objectives or ())],
                                   select_top=int(confirm_top), should_stop=stop, on_progress=_progress,
                                   log_level=log_level)
    history = _records(result.history.tail(20),
                       {"point": "Point", "mean": ("Mean", finite), "feasibility": "Feasibility"})
    out = {"model": model, "best": result.best, "best_mean": finite(result.best_mean),
           "converged": bool(result.converged), "budget_used": int(result.budget_used),
           "response": result.response, "goal": result.goal, "feasible": bool(result.feasible),
           "history": history, "confirmed": result.confirmed, "sampler": result.sampler}
    if result.pareto is not None:
        names = [k for k, _ in objectives]
        out["pareto"] = [{"point": row["Point"], "objectives": {k: finite(row[k]) for k in names}}
                         for _, row in result.pareto.iterrows()]
    out["laws"] = laws.at_point(doc.to_layout(), result.best_overrides,
                                replications=max(int(replications_per_point), 2), seed=seed,
                                run_length=run_length, should_stop=stop)
    return out


document_args("calibrate", model="Workspace name of the model to calibrate.",
               targets="[{\"kpi\", \"observed\", \"weight\"?, \"tolerance\"?}] -- the measured "
                       "values the model must reproduce.",
               factors="[{\"path\", \"kind\", \"low\", \"high\"}] -- the parameters to tune.",
               budget="Total replications the search may spend.",
               replications_per_point="Replications per candidate point.",
               seed="Base seed.",
               apply="Store the fitted values as a \"Calibrated\" scenario on the model.",
               method="\"optimize\" (default): search for the best point. \"abc\": rejection "
                      "ABC as well, a posterior range per factor.",
               accept="abc only: share of prior samples accepted (default 0.05, at least 20).",
               max_seconds="Wall-clock budget.",
               log_level=_STUDY_LEVEL)


@tool(reads_frames=("timeseries",), returns={
    "model": str, "best": dict, "objective": float, "passed": bool, "budget_used": int,
    "converged": bool, "overrides": list, "targets": list, "laws": dict, "method": str,
    "samples": int, "accepted": int, "abc_tolerance": float, "posterior": list, "notes": list})
def calibrate(model: str, targets: list[dict], factors: list[dict], budget: int = 120,
              replications_per_point: int = 5, seed: int = 0, apply: bool = False,
              method: Literal["optimize", "abc"] = "optimize", accept: float = 0.05,
              max_seconds: float | None = None, log_level: LogLevel | None = None) -> dict:
    """Tune model parameters until the model reproduces measured KPIs.

    Give what the real system did (`targets`) and which parameters may move
    (`factors`, the same shape `optimize` takes). The objective is the weighted
    sum of squared RELATIVE errors, so KPIs on different scales count equally.
    A target with a `tolerance` gets a pass/fail verdict; read the per-target
    confidence interval too -- a pass whose interval is far wider than the
    tolerance has not really been demonstrated.

    `method="abc"` draws budget - replications_per_point prior samples over the
    factors' boxes, one replication each, and keeps the nearest `accept` share
    by the same objective. Say the tolerance and the accepted count with the
    ranges: they describe single runs near the data, not a mean.

    "laws" are the best point's law checks, as `optimize` gives them (an extra batch of
    `replications_per_point`, not in `budget_used`): a warning annotates the fit, it never
    changes it.
    """
    doc, before = open_document(model)
    from nagasim import calibrate as calibrate_mod

    try:
        specs = [optimize_mod.Factor(**f) for f in factors]
    except TypeError as exc:
        raise ToolError("E_BAD_FACTOR", str(exc),
                        "a factor is {\"path\", \"kind\", \"low\", \"high\"}") from None
    _check_study_level(log_level, [t["kpi"] if "kpi" in t else f"timeseries/{t.get('series')}"
                                   for t in targets if isinstance(t, dict)])
    stop = _budget(max_seconds)         # one budget: the search and its law batch
    result = calibrate_mod.calibrate(doc.to_layout(), targets, specs, budget=int(budget),
                                     replications_per_point=int(replications_per_point),
                                     seed=seed, method=method, accept=float(accept),
                                     should_stop=stop, on_progress=_progress, log_level=log_level)
    rows = _records(result.table, {
        "kpi": "KPI", "observed": ("Observed", finite), "simulated": ("Simulated", finite),
        "lb": ("LB", finite), "ub": ("UB", finite), "error": ("Error", finite),
        "tolerance": ("Tolerance", finite),
        "pass": ("Pass", lambda v: None if v is None else bool(v)),
    })
    out = {"model": model, "best": result.best, "objective": finite(result.objective),
           "passed": bool(result.passed), "budget_used": int(result.budget_used),
           "converged": bool(result.converged), "overrides": list(result.overrides),
           "targets": rows,
           "laws": laws.at_point(doc.to_layout(), result.overrides,
                                 replications=int(replications_per_point), seed=seed,
                                 should_stop=stop)}
    if result.method == "abc":
        out.update({"method": "abc", "samples": int(len(result.samples)),
                    "accepted": int(result.accepted), "abc_tolerance": finite(result.tolerance),
                    "posterior": _records(result.posterior, {
                        "factor": "Factor", "median": ("Median", finite),
                        "p5": ("P5", finite), "p95": ("P95", finite)}),
                    "notes": list(result.notes)})
    kept = {"tool": "calibrate", "method": result.method}
    if result.method == "abc":      # the basis of the trust card's parameter row (D739)
        kept.update(samples=out["samples"], accepted=out["accepted"], abc_tolerance=out["abc_tolerance"])
    note_asked(model, kept)
    if not apply:
        return out
    doc.set_scenarios(_upsert(doc.scenarios, result.as_scenario()))
    return edit_result(doc, before, out)


document_args("forecast", model="Workspace name of the model to forecast.",
               horizon="Run length in base time units -- a shift, a day.",
               replications="Replications; a prediction band needs a few hundred to be stable.",
               events="[{\"name\", \"kpi\", \"op\": \">\"|\"<\", \"value\"}] questions to answer "
                      "as probabilities.",
               kpis="KPI keys to report; omit for the curated system ones.",
               bind_data="Resolve the model's data bindings first (default true).",
               seed="Base seed.",
               max_seconds="Wall-clock budget.")


@tool(reads_frames=("timeseries",), returns={
    "model": str, "horizon": float, "replications": int, "kpis": list, "events": list,
    "series": list, "laws": dict})
def forecast(model: str, horizon: float, replications: int = 100, events: list[dict] | None = None,
             kpis: list[str] | None = None, bind_data: bool = True, seed: int = 0,
             max_seconds: float | None = None) -> dict:
    """Forecast a short horizon from the model's CURRENT state, with
    uncertainty bands and event probabilities.

    Starts from the model's data bindings and initial state, runs a terminating
    horizon with no warm-up, and answers "where is this heading". The band is
    the empirical 5-95% range across replications -- where a single future run
    is likely to land -- NOT a confidence interval of the mean, which is the
    narrower `lb`/`ub` pair beside it.

    An event's `kpi` may be any run KPI or a time-series peak,
    `timeseries/<series>/max`, which is how you ask "was the queue EVER above
    8" rather than "was it on average".

    "laws" are the law checks of the forecast's own runs (no extra run); a warning says why a KPI
    cannot be read at face value.
    """
    from nagasim import forecast as forecast_mod

    ws = workspace()
    doc = ws.document(model)
    base_dir = doc.path.parent if doc.path is not None else ws.root
    result = forecast_mod.forecast(doc.to_layout(), horizon=float(horizon),
                                   replications=int(replications), kpis=kpis,
                                   events=events or (), bind_data=bind_data, base_dir=base_dir,
                                   network=ws.network, confine_to=ws.root,
                                   seed=seed, should_stop=_budget(max_seconds), on_progress=_progress)
    ws.results[model] = result.results
    table = result.kpis
    if kpis is None:
        table = table[table["KPI"].str.startswith(("system/", "timeseries/system/"))]
    return {
        "model": model, "horizon": result.horizon, "replications": result.replications,
        "kpis": _records(table.head(MAX_ROWS), {
            "kpi": "KPI", "mean": ("Mean", finite), "lb": ("LB", finite),
            "ub": ("UB", finite), "q05": ("Q05", finite), "q95": ("Q95", finite),
            "min": ("Min", finite), "max": ("Max", finite),
        }),
        "events": _records(result.events, {
            "event": "Event", "kpi": "KPI", "condition": "Condition",
            "probability": ("Probability", finite), "wilson_lb": ("Wilson LB", finite),
            "wilson_ub": ("Wilson UB", finite),
        }),
        "series": result.series_names[:MAX_ROWS],
        "laws": laws.of_run(doc.to_layout(), result.results, what="forecast"),
    }


document_args("export", model="Workspace name of a model that has been run.",
               format="Exporter name: xlsx, csv, html, json, gltf, or a plugin's own.",
               path="Destination under the workspace root (a directory for csv).")


@tool(returns={"ok": bool, "format": str, "path": str})
def export(model: str, format: str, path: str) -> dict:
    """Write the last run's results to a file: an Excel workbook, CSV folder,
    a self-contained HTML report, or JSON.

    Use `html` for the client-facing deliverable (it embeds the charts) and
    `json` when another program will read the numbers. Run the model first.
    """
    exporter = EXPORTER_REGISTRY.get(format)
    # D201: a format drawn from a run's recorded trace is not this tool's to write: it
    # keeps the results of a run, never its trace.
    offered = sorted(name for name, entry in EXPORTER_REGISTRY.items() if not entry.needs_trace)
    if exporter is None or exporter.needs_trace:
        reason = (f"no exporter named '{format}'" if exporter is None else
                  f"'{format}' is drawn from a run's recorded trace, which this tool does not keep")
        raise ToolError("E_UNKNOWN_FORMAT", reason, f"use one of: {', '.join(offered)}")
    ws = workspace()
    doc = ws.document(model)
    results = _results_of(model)
    target = ws.resolve(path)
    # S2-17: a new folder for the file, as a person saving one expects. Only after the path is
    # confined to the root (netguard) and the format and results are checked, so a refused call
    # makes nothing; every folder made is under the root (resolve follows `..` and symlinks).
    target.parent.mkdir(parents=True, exist_ok=True)
    exporter.write(results, str(target), layout=doc.to_layout(), title=model)
    return {"ok": True, "format": format, "path": str(target)}


document_args("fit_surrogate", model="Workspace model name.",
               factors="[{\"path\": \"resources.Server.capacity\", \"kind\": \"integer\", "
                       "\"low\": 1, \"high\": 5}], same shape as the `optimize` tool's factors.",
               response="KPI key to fit a surface for, e.g. \"system/Avg Throughput Time\".",
               design="full[:levels] (default full:2), lhs:<n>, or oat -- same grammar as "
                      "`naga doe --design`.",
               kind="\"linear\", \"quadratic\", \"auto\" (picks by CV RMSE), or -- only if "
                    "scikit-learn is installed -- \"gp\"/\"forest\".",
               replications="Replications per design point.",
               run_length="Run length in base time units.",
               seed="Base seed.",
               max_seconds="Wall-clock budget for the whole design and its confirmation.",
               confirm_top="Confirm the surface's best N suggestions by simulation (KN "
                           "ranking and selection on common random numbers); 0 (default) "
                           "fits only. Refused when the surface shows lack of fit.",
               goal="\"min\" or \"max\": the direction the suggestions and their "
                    "confirmation look for (with confirm_top).",
               log_level=_STUDY_LEVEL)


@tool(returns={
    "model": str, "response": str, "kind": str, "n_points": int, "r2": float, "r2_adj": float,
    "cv_rmse": float | None, "lack_of_fit": bool, "coefficients": list, "confirmed": dict | None,
    "confirm_refused": str | None, "laws": dict | None})
def fit_surrogate(model: str, factors: list[dict], response: str, design: str = "full:2",
                  kind: str = "quadratic", replications: int = 5, run_length: float | None = None,
                  seed: int = 0, max_seconds: float | None = None, confirm_top: int = 0,
                  goal: Goal = "min", log_level: LogLevel | None = None) -> dict:
    """Run a design of experiments and fit a response-surface surrogate over it: a fast
    stand-in for the simulation, for optimisation or what-if exploration without more
    replications.

    Every factor is swept per `design` and simulated `replications` times; the surrogate is
    fit on the point means, weighted by their precision. Check `lack_of_fit` before trusting
    extrapolation: it means the model misses structure the replication noise does not explain,
    so "quadratic" or "auto" (or "gp"/"forest" with scikit-learn) may do better than "linear".

    With `confirm_top` N, the surface's best N distinct points are simulated and compared by KN
    (as `optimize` confirms its winner): the surface proposes, the runs decide. It is refused
    when `lack_of_fit` is true. "confirmed" (or null) and "confirm_refused" (text or null) are
    added, and the winner carries its "laws", as optimize's does.
    """
    from nagasim import surrogate as surrogate_mod
    from nagasim.optimize import build_design

    doc = workspace().document(model)
    try:
        specs = [optimize_mod.Factor(**f) for f in factors]
    except TypeError as exc:
        raise ToolError("E_BAD_FACTOR", str(exc),
                        "a factor is {\"path\", \"kind\", \"low\", \"high\"} or "
                        "{\"path\", \"kind\": \"categorical\", \"levels\": [...]}") from None
    if goal not in ("min", "max"):
        raise ToolError("E_BAD_GOAL", f"goal must be \"min\" or \"max\", not {goal!r}", "use min or max")
    _check_study_level(log_level, [response])
    stop = _budget(max_seconds)         # one budget: the design, the confirmation, its laws
    design_frame = build_design(design, specs, seed)
    layout = doc.to_layout()
    design_result = optimize_mod.run_design(layout, specs, design_frame,
                                            responses=[response], replications=int(replications),
                                            seed=int(seed), run_length=run_length,
                                            should_stop=stop, on_progress=_progress,
                                            log_level=log_level)
    model_fit = surrogate_mod.fit_surrogate(design_result, response, kind=kind)
    coefficients = [{"term": t, "coefficient": finite(c), "std_error": finite(s)}
                    for t, c, s in zip(model_fit.terms, model_fit.coef, model_fit.se)]
    out = {"model": model, "response": response, "kind": model_fit.kind,
           "n_points": len(design_result.design), "r2": finite(model_fit.r2),
           "r2_adj": finite(model_fit.r2_adj), "cv_rmse": finite(model_fit.cv_rmse),
           "lack_of_fit": bool(model_fit.lack_of_fit), "coefficients": coefficients}
    if int(confirm_top) <= 0:
        return out
    out.update(confirmed=None, confirm_refused=None, laws=None)
    try:
        sel = model_fit.confirm(layout, max(2, min(int(confirm_top), 10)), goal=goal,
                                replications=int(replications), seed=int(seed),
                                run_length=run_length, should_stop=stop)
    except ValueError as exc:           # lack of fit: the suggestions are not worth runs
        out["confirm_refused"] = str(exc)
        return out
    if sel is None:
        out["confirm_refused"] = "fewer than two distinct points to compare"
        return out
    out["confirmed"] = {
        "best": sel.best, "overrides": sel.best_overrides, "confidence": sel.confidence,
        "guaranteed": bool(sel.guaranteed), "runs": int(sel.budget_used),
        "candidates": _records(sel.table, {"point": "Candidate", "mean": ("Mean", finite),
                                           "lb": ("LB", finite), "ub": ("UB", finite),
                                           "n": ("N", int)})}
    out["laws"] = laws.at_point(layout, sel.best_overrides, replications=max(int(replications), 2),
                                seed=int(seed), run_length=run_length, should_stop=stop)
    return out
