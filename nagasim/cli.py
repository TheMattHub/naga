"""`naga`: the engine-only command line (R3, O8). `python -m nagasim` and the
`naga` console script both call main() here.

    naga                 -> usage (the engine ships no editor)
    naga --help | help   -> list the subcommands below, no Qt import
    naga COMMAND ...     -> a headless engine mode (see COMMANDS below for the
                             full list and one-line summaries); each also
                             takes its own --help

This module must never import or name anything under `product` (the O8
engine/product boundary): `product/cli.py` extends COMMANDS below with the
product's own commands (library, mes, its MES `twin`, and its own `mcp` and `assist`) and opens the Qt
editor when given no arguments.
"""
from __future__ import annotations

import importlib
import json
import multiprocessing
import os
import sys

from nagasim.core.errors import ModelRunError

# Subcommand -> (module under nagasim, its entry function, a one-line summary).
# ONE table drives dispatch below, `tools/gen_docs.py`'s CLI reference and
# `naga --help` alike (ARCH-REVIEW-PLAN B4; `product.cli.COMMANDS` extends
# this one with the product's own commands).
#
# Order here is the order `naga --help` and the generated cli.md list
# commands in; it is not meaningful otherwise.
COMMANDS = {
    "examples": ("examples", "main", "list the models that ship in the package"),
    "plugins": ("plugins", "main", "list the plugins loaded, failed and scanned (read-only)"),
    "run": ("api", "main", "run a model headless"),
    "facts": ("factscli", "main",
              "run once and list what happened that nothing else reports, as facts"),
    "scenarios": ("experiments", "main", "run named scenarios headless and compare them"),
    "explain": ("explain", "main",
                "rank the measured contributors to a KPI and suggest one test of the top one"),
    "invest": ("investment", "main",
               "payback, NPV and ROI of each scenario against a baseline"),
    "fit": ("inputfit", "main", "fit an input distribution to CSV data"),
    "uncertainty": ("uncertainty", "main",
                    "how much of each KPI's spread comes from the data its inputs were fitted to"),
    "doe": ("optimize", "main", "design of experiments over model parameters"),
    "optimize": ("optimize", "main",
                "search model parameters for the best KPI within a replication budget"),
    "policy-eval": ("rl", "main", "evaluate a controller against a Policy-mode DECIDE"),
    "schema": ("modelschema", "main_schema", "JSON Schema of the model file format"),
    "validate": ("modelschema", "main_validate", "structured validation problems, exit 1 on errors"),
    "fmt": ("modelfmt", "main", "rewrite model files in their shortest canonical form"),
    "export": ("build", "main", "write a model as Python code that builds it (nagasim.build)"),
    "diff": ("modeldiff", "main", "semantic diff of two model files by record identity"),
    "merge": ("modeldiff", "merge_main", "three-way merge of model files by record identity"),
    "check": ("modelcheck", "main", "run a model's assertions and reality checks"),
    "verify": ("verify", "main", "check the engine against textbook queueing theory"),
    "ci-template": ("modelcheck", "main",
                    "print a GitHub Actions workflow running 'naga check'"),
    "generate": ("tablegen", "main", "build a model from Stations/Products/Routings tables"),
    "discover": ("discover", "main",
                 "draft a model from an event log (CSV or XES), with a report of what it assumed"),
    "sdimport": ("sdimport", "main", "translate an XMILE/Vensim file into a model JSON"),
    "viewer": ("viewer", "main",
               "one HTML file in which the engine re-runs a model in a browser"),
    "bind": ("databind", "main", "resolve a model's data bindings and show what each one read"),
    "watch": ("live", "main", "print what a model's live data sources send, as it arrives"),
    "state": ("state", "main",
              "take a model's state from a run, and check one before a start"),
    "plant": ("plant", "main",
              "map what a plant sends into an observed timeline: check, replay a log, watch"),
    "twin": ("twin", "main",
             "an operational twin: monitor, forecast, compare, report"),
    "approve": ("plcwrite", "approve_main",
                "approve a twin's recommendation (asks first)"),
    "trust": ("trustcli", "main", "trust a model's item code on this computer (shows it, asks first)"),
    "plc-write": ("plcwrite", "main",
                  "write approved setpoints to a soft PLC on this machine (dry-run unless --write)"),
    "calibrate": ("calibrate", "main", "fit model parameters to observed KPIs"),
    "forecast": ("forecast", "main", "short-horizon forecast with prediction bands"),
    "plan": ("planning", "main", "deterministic plan, optional CP-SAT proposal and risk"),
    "loops": ("loopdominance", "main", "loop dominance (Loops That Matter) of an SD model"),
    "study": ("studyrerun", "main", "check a study folder: rerun its versions (its reproduce steps with --steps), check its numbers, record your own validation"),
    "room": ("studyroom", "main", "the live control room of a study in your browser"),
    "skill": ("skillcli", "main", "show the study guide, or copy the engine's skills for an assistant"),
    "mcp": ("mcp_server", "main", "Model Context Protocol server over stdio"),
    "assist": ("assistant", "main", "one headless assistant turn"),
}

# Command words that belong to the product, not the engine (O8): named here as
# plain strings (never a `product.*` import or module reference) so an
# engine-only install can still print a one-line hint instead of "unknown
# command" for them.
_PRODUCT_COMMAND_NAMES = ("asset", "building", "film", "hero", "library", "mes", "package",
                          "publish", "render", "seed")   # the product's, but one the engine may not name (D1014); a test keeps them equal (#1718)

# An ordinary input-shape failure (bad path, malformed model file, wrong
# --policy/--method name, a missing optional backend), turned into a one-line
# message instead of a raw traceback below. schema.ModelValidationError is a
# ValueError subclass, so it needs no entry of its own.
_INPUT_ERRORS = (FileNotFoundError, json.JSONDecodeError, ValueError, TypeError, ImportError,
                 ModelRunError)   # a run the model itself cannot go on with (#1721)


def _dispatch(entry, argv: list, prog: str, name: str) -> int:
    """Runs one subcommand's entry point, turning `_INPUT_ERRORS` into
    `prog name: message` on stderr (exit 2) instead of a raw traceback.
    NAGASIM_CLI_DEBUG=1 keeps the traceback for debugging."""
    try:
        return entry(argv)
    except _INPUT_ERRORS as exc:
        if os.environ.get("NAGASIM_CLI_DEBUG"):
            raise
        structured = getattr(exc, "structured", None)
        if structured:      # a ModelValidationError that kept its Problems (D913)
            sys.stderr.write(f"{prog} {name}: the model does not validate\n")
            for p in dict.fromkeys(structured):     # each once; the order kept
                # The line `naga validate` prints (modelschema.main_validate).
                sys.stderr.write(f"{p.severity.upper()} {p.code} {p.path or '/'}: {p.message}\n"
                                 + (f"    hint: {p.hint}\n" if p.hint else ""))
        elif getattr(exc, "code", None) == "E_RUN_BLOCK":     # named by its block (#1766)
            sys.stderr.write(f"{prog} {name}: {exc.code} {exc}\n")
        elif getattr(exc, "code", None) == "E_QUEUE_LIMIT":   # the queue limit (D1532)
            sys.stderr.write(f"{prog} {name}: {exc.code} {exc}\n    hint: {exc.hint}\n")
        else:
            sys.stderr.write(f"{prog} {name}: {exc}{_bundled_hint(exc)}\n")
        return 2
    except ArithmeticError as exc:      # a block's division by zero is the model's (#1766)
        if os.environ.get("NAGASIM_CLI_DEBUG") or getattr(exc, "code", None) != "E_RUN_BLOCK":
            raise
        sys.stderr.write(f"{prog} {name}: {exc.code} {exc}\n")
        return 2


def _bundled_hint(exc) -> str:
    """A missing file whose name is close to a bundled model's: say which (review S1-10). The
    error `api.run_model` raises for one says it itself and carries no filename (#1899)."""
    from nagasim import examples
    if not isinstance(exc, FileNotFoundError) or not exc.filename:
        return ""
    return examples.bundled_hint(str(exc.filename))


def _print_help(prog: str = "naga") -> None:
    print(f"usage: {prog} [--no-plugins] [COMMAND] [ARGS ...]")
    print()
    print("Each command also takes --help. --no-plugins loads no plugin, only the shipped blocks.")
    print("An assistant starts with `naga skill`: its guide begins with study_start.")
    print()
    print("commands:")
    width = max(len(name) for name in COMMANDS)
    for name, (_module, _attr, summary) in COMMANDS.items():
        print(f"  {name:<{width}}  {summary}")


def main(argv=None, prog: str = "naga") -> int:
    # First thing, before anything parses argv: on Windows (and in the frozen
    # build) a ProcessPoolExecutor child re-runs this executable, and without
    # this call it would re-enter main() per worker (ROADMAP 1.6 parallel
    # replications).
    multiprocessing.freeze_support()

    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["--no-plugins"]:
        # A clean run (review S8-15). The person's flag, never a file's: set in the environment so
        # every pool worker this command spawns loads no plugin either.
        from nagasim.plugins import NO_PLUGINS_ENV
        args = args[1:]
        os.environ[NO_PLUGINS_ENV] = "1"

    # Help comes before the plugins load: loading them imports most of the
    # engine. Plugins add blocks, distributions and exporters, never commands
    # (COMMANDS is the whole list), so the help is the same either way.
    if not args or args[0] in ("-h", "--help", "help"):
        _print_help(prog)
        return 0

    if args[0] in ("--version", "-V"):
        from nagasim import __version__
        print(f"nagasim {__version__}")
        return 0

    # Plugin blocks/distributions/exporters (ROADMAP 2.4 B): registered once
    # here, before any subcommand runs, so they show up in --export alike.
    from nagasim.plugins import load_plugins
    load_plugins()

    name = args[0]

    if name in ("doe", "optimize"):
        from nagasim.optimize import main as optimize_main
        return _dispatch(lambda a: optimize_main(a, command=name), args[1:], prog, name)

    if name in ("check", "ci-template"):
        # Both subcommands share nagasim.modelcheck's own argparse subparsers,
        # which need the subcommand word kept, unlike every other command
        # here, which drops it (args[1:]).
        from nagasim.modelcheck import main as modelcheck_main
        return _dispatch(modelcheck_main, args, prog, name)

    if name in COMMANDS:
        module, attr, _summary = COMMANDS[name]
        entry = getattr(importlib.import_module(f"nagasim.{module}"), attr)
        return _dispatch(entry, args[1:], prog, name)

    if name in _PRODUCT_COMMAND_NAMES:
        sys.stderr.write(f"{prog}: '{name}' is part of Naga, a desktop editor "
                         "built on Naga; this engine does not have it.\n")
        return 2

    import difflib
    near = difflib.get_close_matches(name, COMMANDS, n=1)
    sys.stderr.write(f"{prog}: '{name}' is not a command"
                     + (f"; did you mean '{near[0]}'?" if near else "")
                     + f" `{prog} --help` lists them.\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
