"""Shared CLI plumbing for nagasim's headless `main()` entry points
(ARCH-REVIEW-PLAN B4): the utf-8 stdout + logging setup they all repeated.
Each module still declares its own argparse options, so a reader never has to
cross-reference this file to know what a flag does there.
"""
from __future__ import annotations

import argparse
import logging
import sys

from nagasim.examples import model_path

__all__ = ["setup_cli", "add_model_argument", "add_logic_argument", "logic_import_error",
           "add_controllers_argument", "load_controllers", "CONTROLLERS_NAME", "load_policies", "POLICIES_NAME",
           "add_max_events_argument", "recording_line", "add_window_arguments", "window_of", "player_options",
           "player_recorder", "cap_before_window", "cap_line"]


def setup_cli(level=logging.WARNING) -> None:
    """utf-8 stdout + basic logging for a headless `main()`.

    A plain Windows console defaults to cp1252 for anything a dependency
    prints (e.g. a Unicode path); tests force PYTHONIOENCODING=utf-8
    (conftest.py), but a real user -- especially the frozen build -- may not
    have that set. `level=None` skips the logging setup, for a module that
    never configured it.
    """
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if level is not None:
        logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")


def add_model_argument(parser, help="path to the model JSON, or a bundled model's name (naga examples)",
                       **kwargs) -> None:
    """The `model` argument of a command: a path, or the name of a bundled model."""
    parser.add_argument("model", type=model_path, help=help, **kwargs)


def add_logic_argument(parser) -> None:
    """`--logic MODULE` for a study command (D914, D1062). The caller's flag only:
    no model key or agent tool can name it."""
    parser.add_argument("--logic", default=None, metavar="MODULE",
                        help="take LOGIC block classes from this importable module first "
                             "(a dotted name on PYTHONPATH), then from nagasim.core.custom_logic")


def logic_import_error(name) -> str | None:
    """None when *name* is None or imports; else the message to print (exit code 2),
    so a bad `--logic` fails at once and not on the first run."""
    if name is None:
        return None
    from nagasim.core import logic_authoring

    try:
        logic_authoring.resolve_logic(name)
    except ImportError as exc:
        return f"--logic: {exc}"
    return None


# The name `--controllers MODULE` takes when it names no object (D1121): a module-level dict.
CONTROLLERS_NAME = "CONTROLLERS"


def add_controllers_argument(parser) -> None:
    """`--controllers MODULE[:NAME]` (D1120). The caller's flag only, like `--logic`: no model
    key, storyboard key or agent tool can name it."""
    parser.add_argument("--controllers", default=None, metavar="MODULE[:NAME]",
                        help="drive the Policy-mode DECIDE blocks with the dict {decision point: "
                             "controller} NAME (default CONTROLLERS) of this importable module "
                             "(a dotted name on PYTHONPATH)")


def _named_dict(spec: str, default: str, what: str) -> dict:
    """The dict with string keys `MODULE[:NAME]` names (NAME default *default*); ValueError otherwise."""
    import importlib

    module_name, _, name = spec.partition(":")
    name = name or default
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ValueError(f"module '{module_name}' does not import: {exc}") from exc
    found = getattr(module, name, None)
    if found is None:
        raise ValueError(f"module '{module_name}' has no '{name}'")
    if not isinstance(found, dict) or not all(isinstance(k, str) for k in found):
        raise ValueError(f"'{module_name}:{name}' must be a dict {what}, not {type(found).__name__}")
    return found


def _check_points(model, controllers, where: str = "") -> None:
    """#2230: refuse a key no Policy-mode DECIDE of *model* decides. A model that does not read is
    left to the run, which says so in its own words."""
    if model is None:
        return
    from nagasim import api     # late: api imports this module
    from nagasim.core.schema import ModelValidationError

    try:
        api.decision_points(model)
    except (OSError, ValueError, ModelValidationError):
        return
    api.check_decision_points(model, controllers, where=where)


def load_controllers(spec: str | None, model=None) -> dict | None:
    """The `{policy name: controller}` dict *spec* (`MODULE[:NAME]`) names, or None for None.
    A module that does not import, a NAME that is missing or not a dict with string keys, or a key
    that names no Policy-mode DECIDE of *model* (when given, #2230) raises ValueError with the
    message to print after `--controllers: ` (exit code 2)."""
    if spec is None:
        return None
    found = _named_dict(spec, CONTROLLERS_NAME, "{decision point name: controller}")
    _check_points(model, found)
    return found


# The name `--policies MODULE` takes when it names no object: a module-level dict.
POLICIES_NAME = "POLICIES"


def load_policies(spec: str | None) -> dict | None:
    """The `{scenario name: {decision point: controller}}` dict *spec* (`MODULE[:NAME]`, NAME default
    POLICIES) names, or None for None; ValueError with the message to print after `--policies: `
    (exit code 2), as `load_controllers`, also for a value that is not such a dict. Its decision
    points are checked by the study, on each scenario's own model (an override may make one)."""
    if spec is None:
        return None
    found = _named_dict(spec, POLICIES_NAME, "{scenario name: {decision point: controller}}")
    for scenario, controllers in found.items():
        if not isinstance(controllers, dict) or not all(isinstance(k, str) for k in controllers):
            raise ValueError(f"policy '{scenario}' must be a dict {{decision point name: controller}}, "
                             f"not {type(controllers).__name__}")
    return found


def _max_events(value: str) -> int:
    from nagasim.core import trace

    low, high = trace.MAX_EVENTS_RANGE
    try:
        number = int(value)
    except ValueError:
        number = None
    if number is None or not low <= number <= high:
        raise argparse.ArgumentTypeError(f"an integer from {low:,} to {high:,}, not {value!r}")
    return number


def add_max_events_argument(parser, goes_with: str = "--player") -> None:
    """`--max-events N` for a command that writes a player (D1888): the recording's cap, in the
    film's range (`trace.MAX_EVENTS_RANGE`); argparse refuses a number outside it (exit code 2).
    *goes_with* names the flags it needs in the help (`naga run` also takes `--export gltf`)."""
    from nagasim.core import trace

    low, high = trace.MAX_EVENTS_RANGE
    parser.add_argument("--max-events", type=_max_events, default=None, metavar="N",
                        help=f"with {goes_with}: record up to N events ({low:,} to {high:,}, default "
                             f"{low:,}); a longer recording makes a larger {_written(goes_with)}")


def recording_line(recordings: dict, path, unit: str | None = None) -> str:
    """One line on what a written player page holds (D1888): the events recorded, whether a
    recording reached its cap and when (the time of its last kept event), and the page's size.
    *recordings* is `{scenario: TraceRecorder}`; a scenario is named only when there are several."""
    from pathlib import Path

    events = sum(len(r.events) for r in recordings.values())
    after = f" {unit}" if unit else ""
    cut = [(name, r) for name, r in recordings.items() if r.truncated]
    if not cut:
        what = "window" if any(getattr(r, "until", None) is not None for r in recordings.values()) else "run"
        held = f"the whole {what}" if len(recordings) == 1 else f"every {what} whole"
    else:
        held = "; ".join(
            f"the cap of {r.max_events:,} was reached"
            + (f" in {name}" if len(recordings) > 1 else "")
            + (f" at t = {r.events[-1].t:g}{after}" if r.events else "")
            for name, r in cut)
    size = Path(path).stat().st_size / 1_000_000
    return f"player: {events:,} events recorded, {held}; page {size:.1f} MB"


def add_window_arguments(parser, goes_with: str = "--player") -> None:
    """`--from T --to T2` for a command that writes a player (D1900): the page shows only that part
    of the run, every sample inside it; the run and its results are whole. *goes_with* names the
    flags they need in the help (`naga run` also takes `--export gltf`)."""
    parser.add_argument("--from", dest="window_from", type=float, default=None, metavar="T",
                        help=f"with {goes_with}: the {_written(goes_with)} starts at model time T (in the "
                             "model's base time unit); the run and its results are the whole run's")
    parser.add_argument("--to", dest="window_to", type=float, default=None, metavar="T2",
                        help=f"with {goes_with}: the {_written(goes_with)} ends at model time T2 (default: "
                             "the run's end)")


def _written(goes_with: str) -> str:
    # The help's noun: a player alone writes a page, `--export gltf` a file too.
    return "page" if goes_with == "--player" else "page or file"


def window_of(args, run_end: float | None) -> tuple[float, float | None] | None:
    """`(T1, T2 or None)` from `--from/--to`, None without them. The film's rule: inside the run,
    the start before the end. Raises ValueError with the line to print (exit code 2)."""
    start, end = args.window_from, args.window_to
    if start is None and end is None:
        return None
    start = 0.0 if start is None else start
    if start < 0:
        raise ValueError(f"--from: a time of 0 or more, not {start:g}")
    if end is None:
        end = run_end or None
    if end is not None and end <= start:
        raise ValueError(f"--from/--to: the window must start before it ends, not {start:g} to {end:g}")
    if run_end and end is not None and end > run_end:
        raise ValueError(f"--to: {end:g} is past the run's end at {run_end:g}")
    return start, end


def cap_line(recorder, unit: str | None = None, command: bool = True) -> str | None:
    """The sentence for a file written from a recording that reached its cap, else None (final
    review M2): the cap, the time of its last kept event and, for a *command*, the `--max-events`
    that raises it (an agent tool has no such flag)."""
    if not getattr(recorder, "truncated", False):
        return None
    from nagasim.core.trace import MAX_EVENTS_RANGE

    events = getattr(recorder, "events", None)
    at = f" at t = {events[-1].t:g}{f' {unit}' if unit else ''}" if events else ""
    raise_it = f"; raise --max-events (up to {MAX_EVENTS_RANGE[1]:,}) to record more" if command else ""
    return f"The recording reached its cap of {recorder.max_events:,} events{at}{raise_it}."


def player_options(args, has_player: bool, run_end, has_gltf: bool = False) -> tuple[tuple[float, float | None] | None, str | None]:
    """`(window, problem)`: what `--max-events`, `--from`, `--to` and `--asked` need of
    `--player`, checked before any run. *problem* is the line to print (exit code 2), else None;
    *run_end* is called, only when a window was asked for, and gives the run's end or None."""
    for flag, value in (("--max-events", args.max_events), ("--from", args.window_from),
                        ("--to", args.window_to)):
        if value is not None and not (has_player or has_gltf):
            return None, f"{flag}: it sets the player's recording: pass --player PATH (or --export gltf:PATH) too"
    window = None
    if args.window_from is not None or args.window_to is not None:
        try:
            window = window_of(args, run_end())
        except ValueError as exc:
            return None, str(exc)
    if args.asked and not has_player:
        return None, "--asked: it feeds a player's trust card: pass --player PATH too"
    return window, None


def player_recorder(layout, max_events: int | None, window):
    """The recorder of a player's run: today's without a cap or a window; a chosen cap through
    `cap_for` (D1888); a window records from 0 to its end with `WINDOW_MAX_EVENTS` unless a cap
    was chosen (D1900)."""
    from nagasim.core.trace import WINDOW_MAX_EVENTS, TraceRecorder, cap_for

    if window is None and max_events is None:
        return TraceRecorder()      # no cap, no window: the model need not be read here
    if not isinstance(layout, dict):
        from nagasim.core.schema import load_layout
        layout = load_layout(layout)
    if window is None:
        return TraceRecorder() if max_events is None else TraceRecorder(cap_for(layout, max_events))
    return TraceRecorder(cap_for(layout, WINDOW_MAX_EVENTS if max_events is None else max_events),
                         until=window[1])


def cap_before_window(recordings: dict, window) -> str | None:
    """The line to print when a recording reached its cap before the window's start (no page is
    written: it would show nothing of the window), else None."""
    if window is None:
        return None
    from nagasim.core.trace import MAX_EVENTS_RANGE

    for name, recorder in recordings.items():
        if recorder.truncated and (not recorder.events or recorder.events[-1].t < window[0]):
            reached = recorder.events[-1].t if recorder.events else 0.0
            where = f" in {name}" if len(recordings) > 1 else ""
            return (f"--from: the recording{where} reached its cap of {recorder.max_events:,} events at "
                    f"t = {reached:g}, before the window starts at {window[0]:g}; raise --max-events "
                    f"(up to {MAX_EVENTS_RANGE[1]:,})")
    return None
