"""Reading and preparing a model (Wave A): `read_layout`/`load_layout`, the
one read -> migrate -> validate -> flatten -> sd.expand pass (`prepare`), the
whole-model validators and `requires_run_length`."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

from nagasim.core import itemlogic, queuerow, sd, stations, submodels
from nagasim.core.attribute_checks import attribute_problems
from nagasim.core.block_registry import BLOCK_REGISTRY
from nagasim.core.calendar import run_horizon
from nagasim.core.conveyor_checks import static_checks
from nagasim.core.orders import ORDERS_MODE
from nagasim.core.problems import Problem, problem
from nagasim.core.schema.graph import long_name_problem, validate_graph_structured
from nagasim.core.schema.layout import validate_layout_structured
from nagasim.core.schema.migrate import migrate
from nagasim.core.schema.shape import asset_3d_problems, fill_problems, shape_problems, type_problems_unsaid
from nagasim.core.schema.submodels import _library_clashes, validate_submodels_structured


def fatal_problems(problems: list[Problem]) -> list[Problem]:
    """The problems that must stop a load/run: by `Problem.severity`, never by
    sniffing the message text (bug #247 -- `W_RERANK_UNRANKED`/`W_UNIT_MISSING`
    carry no "warning: " text prefix, which made every text-sniffing caller
    treat them as fatal). Every caller that used to filter
    `validate_model()` strings by `not p.startswith("warning:")` calls this on
    `validate_model_structured()` instead."""
    return [p for p in problems if p.severity != "warning"]


def format_problems(problems: list[Problem]) -> list[str]:
    """The string form every existing caller expects: a warning always reads
    "warning: ...", derived from severity (not the other way around, #247) --
    a no-op for the messages that already spell it out, so the text every
    existing caller and test reads is unchanged."""
    return [p.message if p.severity != "warning" or p.message.startswith("warning: ")
            else f"warning: {p.message}" for p in problems]


def _prepare_structured(layout: dict) -> tuple[dict, list[Problem]]:
    """validate_model_structured's actual work, keeping the flattened, expanded
    layout instead of discarding it -- so `prepare()` (Wave A2) does not
    flatten/expand a second time to get what validation already built.

    The queue-row checks (D1089) read the placed instances as saved, before
    flattening removes them, and never touch the layout that runs."""
    # The override grammar imports this package, so it is imported when a model is checked.
    from nagasim.core.overrides import override_problems
    flat, problems = _prepare_flat(layout)
    # Scenario paths on the layout as saved, like the queue rows: a submodel definition's
    # path resolves only before flattening (D1222).
    # D1371: the conveyor floor checks read the top-level pieces as saved, where positions
    # are floor positions (a submodel definition's are not)
    problems += (queuerow.problems(layout) + override_problems(layout) + asset_3d_problems(layout)
                 + fill_problems(layout)
                 + static_checks(layout))
    return flat, problems + type_problems_unsaid(_top_level_problems(layout), problems)


def _top_level_problems(layout: dict) -> list[Problem]:
    """D1193, D1220: a key this build does not know, at any level, is kept by the document,
    so it is a warning with its nearest name, not an error; a file a newer nagasim saved is
    named."""
    from nagasim import __version__
    # Only flattening writes `item_code`; one in the file as read is refused (D1344), so the
    # unknown-key warning ("kept as it is") would say the opposite of what happens.
    refused = itemlogic.top_level_problems(layout)
    found = [p for p in shape_problems(layout)
             if not (refused and p.code == "W_UNKNOWN_KEY" and p.path == "/item_code")] + refused
    info = layout.get("info")
    writer = info.get("written_by") if isinstance(info, dict) else None
    if isinstance(writer, str) and _version(writer) > _version(__version__):
        found.append(problem("W_WRITTEN_BY_NEWER", f"saved by nagasim {writer}, newer than this "
                             f"{__version__}", "/info/written_by", hint="upgrade nagasim to read it as written",
                             fields={"case": "newer", "writer": writer}))
    return found


def _version(text: str) -> tuple:
    """'0.20.1' -> (0, 20, 1); anything after the numbers is ignored."""
    parts = []
    for piece in text.split("."):
        digits = "".join(itertools.takewhile(str.isdigit, piece))
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def _prepare_flat(layout: dict) -> tuple[dict, list[Problem]]:
    if not submodels.has_submodels(layout):
        # SD delays are validated EXPANDED (PHASE5 SD-2): the generated records
        # and hidden stages are what will run; identity for a non-SD layout.
        flat, found = _put_stations(sd.expand(layout))
        return flat, found + validate_layout_structured(flat) + validate_graph_structured(flat)
    problems = validate_submodels_structured(layout) + _library_clashes(layout)
    if any(p.severity != "warning" for p in problems):
        return layout, problems     # flattening a broken section would only add noise
    try:
        flat = submodels.flatten(layout)
    except submodels.SubmodelError as exc:
        # A check with its own permanent code kept its Problem (structural
        # arguments, PHASE4 B6); everything else is the generic E_SUBMODEL.
        return layout, problems + [
            found if isinstance(found, Problem)
            else problem("E_SUBMODEL", str(found), "/submodels",
                         hint="fix the submodel section, then validate again",
                         fields={"case": "a3_flatten"})
            for found in exc.items]
    flat, found = _put_stations(sd.expand(flat))
    problems = problems + found
    # The flattened model has no instance block, only `instance/inner` ones, so an instance's own
    # name is checked here, on the top-level blocks as saved (#1025). The inner blocks keep their
    # check in validate_graph_structured; the two never name the same block.
    return flat, (problems + _long_instance_names(layout)
                  + validate_layout_structured(flat) + validate_graph_structured(flat))


def _put_stations(flat: dict) -> tuple[dict, list[Problem]]:
    """Stations on conveyors (D1861): checked on the layout as flattened, then put on their
    belts; a layout with a fatal station problem is left as it is (expanding it would only add
    noise). Identity for a model with no station."""
    if not stations.has_stations(flat):
        return flat, []
    found = stations.problems(flat)
    if any(p.severity != "warning" for p in found):
        return flat, found
    return stations.expand(flat), found


def _long_instance_names(layout: dict) -> list[Problem]:
    """W_LONG_NAME for each SUBMODEL instance name, top level and inside every definition
    (#1038), once per name: a definition is checked once, however many instances it has."""
    places = [("", layout.get("blocks", []))] + [
        (f"/submodels/{name}", definition.get("blocks", []))
        for name, definition in (layout.get("submodels") or {}).items()
        if isinstance(definition, dict)]
    found, seen = [], set()
    for prefix, blocks in places:
        for i, b in enumerate(blocks):
            name = b.get("name", "")
            if b.get("type", "").upper() != "SUBMODEL" or name in seen:
                continue
            seen.add(name)
            p = long_name_problem(name, name, f"{prefix}/blocks/{i}")
            if p:
                found.append(p)
    return found


def validate_model_structured(layout: dict) -> list[Problem]:
    """Every problem a saved model can have, as coded Problems (ROADMAP 3.1
    item 1). `validate_model` is a thin formatter over this, so the strings
    every existing caller reads are unchanged."""
    flat, problems = _prepare_structured(layout)
    if not fatal_problems(problems):    # what only the run would refuse, on a model that can run
        problems = problems + attribute_problems(flat)
    return problems


def run_length_problems(layout: dict) -> list[Problem]:
    """#2501: a model that never ends on its own, with no run length; for a model without errors.
    A warning, not an error: a run may be given its length (`naga run --run-length`). Said by
    `naga validate` only: the editor asks for the length at Run, and the `validate_model` tool
    answers `requires_run_length`."""
    if (run_horizon(layout) or 0) > 0 or not requires_run_length(layout):
        return []
    return [problem("W_NO_RUN_LENGTH", "the model never ends on its own and has no run length, so "
                    "a run must be given one", "/simulation/time_limit",
                    hint="set simulation.time_limit; arrivals that stop on a schedule still count "
                         "as endless", fields={"case": "none"})]


def read_layout(path_or_dict) -> dict:
    """The raw (unmigrated) layout dict from a model file path, utf-8 (#253),
    or the dict itself. Only for the model file: a data source a model links
    to (csv/sql/json_url) goes through its own netguard-confined reader."""
    if isinstance(path_or_dict, dict):
        return path_or_dict
    return json.loads(Path(path_or_dict).read_text(encoding="utf-8"))


def load_layout(path_or_dict) -> dict:
    """A migrated layout from a model file path or a dict (Wave A2): the "read
    or take a dict, then migrate" idiom every top-level module used to copy.
    Not a run preparation -- a module about to RUN the layout wants `prepare`."""
    return migrate(read_layout(path_or_dict))


def prepare(path_or_dict) -> tuple[dict, list[Problem]]:
    """read -> migrate -> validate -> flatten -> sd.expand in ONE pass (Wave
    A2), shared by `GraphModel.load_from_json`, `SimSession`, `rl.SimEnv` and
    the experiment/optimize design points instead of each repeating the steps
    by hand (`SimSession` ran them twice per game start).

    Returns (flat, problems): *flat* is ready to run (migrated, submodels
    flattened, SD delays expanded -- identity for a plain model); *problems*
    is every Problem found, fatal or not (see `fatal_problems`). On a fatal
    submodel/schema error *flat* is only migrated, not flattened -- it must
    not be run."""
    return _prepare_structured(load_layout(path_or_dict))


def validate_model(layout: dict) -> list[str]:
    """`validate_model_structured` as strings: every problem a saved model can have.

    With submodels (ROADMAP 2.3 part B) the section's own rules are checked
    first, on the UNFLATTENED layout so the messages name definitions and the
    blocks inside them; then the FLATTENED layout goes through exactly the same
    layout and graph validation as any other model, so every existing check
    applies to the expanded instances (their names carry the `cell_1/` prefix).
    """
    return format_problems(validate_model_structured(layout))


def requires_run_length(layout: dict) -> bool:
    """True when the model cannot drain on its own, so a run length of 0/None
    would hang forever (ROADMAP 1.5 follow-up to P1.4's controller processes,
    which already never return on their own). Three endless event sources:
    a CREATE that never stops (`max_arrivals == 0`, whichever arrival mode),
    any resource failure, and a repeating capacity schedule (a one-shot one
    still runs out of points and returns, `Schedule.next_change_after` -> inf).

    Reads the FLATTENED layout, so an endless CREATE inside a submodel counts
    exactly like one at the top level."""
    if submodels.has_submodels(layout):
        try:
            layout = submodels.flatten(layout)
        except submodels.SubmodelError:
            return True     # cannot tell; asking for a run length is the safe answer
    layout = sd.expand(layout)
    for block in layout.get("blocks", []):
        # A CREATE in "Orders" mode always stops: the order book is finite and
        # `max_arrivals` means nothing to it (PHASE4 A3).
        params = block.get("params", {})
        kind = block.get("type", "").upper()
        # Lanes (D1770): every lane with an `end` runs out on its own.
        lanes_end = params.get("arrival_mode") == "Lanes" and all(
            isinstance(lane, dict) and lane.get("end") is not None
            for lane in params.get("lanes") or [{}])
        if (kind == "CREATE" and params.get("arrival_mode") != ORDERS_MODE and not lanes_end
                and params.get("max_arrivals", 0) == 0):
            return True
        # A block that never drains on its own (a FLOWBELT, D1766/D1775; D1935).
        if getattr(BLOCK_REGISTRY.get(kind), "runs_to_limit", False):
            return True
    if layout.get("failures"):
        return True
    # A flow keeps re-evaluating itself at every series knot and every level
    # crossing, so a model with one never drains on its own (PHASE4 D1) --
    # exactly the same contract a declared failure has always had.
    if layout.get("flows") or layout.get("conversions") or layout.get("delays"):
        return True
    # A rate transition can cycle forever (S -> I -> S), and a pure agent model
    # keeps a wake-up at the horizon for its statistics (PHASE5 AB-1).
    if layout.get("populations"):
        return True
    # An item's timer ticks for ever (D1344).
    if any(isinstance(code, dict) and code.get("timer") for code in (layout.get("item_code") or {}).values()):
        return True
    for schedule in layout.get("schedules", []):
        if schedule.get("kind") == "capacity" and schedule.get("repeat"):
            return True
    return False
