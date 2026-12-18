"""Tool registry, workspace and the shared helpers every other `agent_tools`
module builds on (F2: split from the former single-file `agent_tools`).

Every `@tool` in this package pushes its `ToolSpec` into `TOOLS` here, and
every mutating tool goes through `open_document`/`edit_result` here, so this module
is the one every sibling module imports from. Nothing in this package imports
another sibling directly -- only `.core` -- which is what keeps the import
graph a star instead of a tangle.

See `nagasim/agent_tools/__init__.py` for the full design rules and the
public surface.
"""
from __future__ import annotations

import contextvars
import inspect
import json
import os
import re
import threading
import time
import types
import typing
import weakref
from typing import Any, Literal
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


from nagasim import experiments, logcapture, mdlimport, netguard, nextoptions, sdimport
from nagasim.core import schema as schema_mod, suggest
from nagasim.core.errors import ModelRunError
from nagasim.core.loglevels import NotRecordedError
from nagasim.core.agents import PYTHON_CONSENT, PythonRefused
from nagasim.chartcards import stale
from nagasim.core.document import ModelDocument, checked_chart_cards, view_settings
from nagasim.core.itemlogic import ItemCodeUntrusted
from nagasim.settings import itemtrust
from nagasim.settings.userpaths import user_data_dir

# Rows/problems a single answer may carry. An agent pays for every token of a
# tool result, so the caps are deliberately tight; `get_kpi_table` pages.
MAX_ROWS = 200
MAX_PROBLEMS = 50
# A page is capped in BYTES as well as rows: an agent pays for characters, and
# a wide frame (entity_log) blows a row budget long before a narrow one does.
MAX_PAGE_BYTES = 16_000


class ToolError(Exception):
    """A refusal an agent can act on: a code, a message and a concrete hint."""

    def __init__(self, code: str, message: str, hint: str | None = None,
                 did_you_mean: list[str] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.did_you_mean = did_you_mean

    def as_dict(self) -> dict:
        error = {"code": self.code, "message": self.message, "hint": self.hint}
        if self.did_you_mean:
            error["did_you_mean"] = self.did_you_mean
        return {"error": error}


def run_failed(exc: BaseException, hint: str) -> ToolError:
    """A model error found only while running, as a refusal: E_QUEUE_LIMIT with its own hint
    when the queue limit stopped the run (D1532), so the agent knows what to fix; else
    E_RUN_FAILED with *hint*."""
    if getattr(exc, "code", None) == "E_QUEUE_LIMIT":
        return ToolError("E_QUEUE_LIMIT", str(exc), getattr(exc, "hint", None))
    return ToolError("E_RUN_FAILED", str(exc), hint)


# The tools the running session offers (#1773): an MCP profile (`naga mcp --tools`, which also
# sets `discover.exposed`) or the assistant's list. None = every registered tool. A ContextVar,
# like `_PROGRESS`: the list belongs to the call, and calls run on worker threads.
_OFFERED = contextvars.ContextVar("nagasim_agent_offered", default=None)


@contextmanager
def offering(names):
    """Inside the block, `published` answers for the tools *names* (None = every one)."""
    token = _OFFERED.set(None if names is None else frozenset(names))
    try:
        yield
    finally:
        _OFFERED.reset(token)


def published(name: str) -> bool:
    """Whether this session can call tool *name*: a hint names a tool only then (#1773)."""
    offered = _OFFERED.get()
    if offered is None:
        from . import discover      # lazy: discover imports this module
        offered = discover.exposed
    return name in TOOLS and (offered is None or name in offered)


def override_hint(exc) -> str:
    """The fix for a refused override: the check's own hint (its did-you-mean, P01b), else the
    shape of a path. No tool lists the override paths, so none is named (#1773)."""
    said = exc.structured[0].hint if getattr(exc, "structured", None) else ""
    return said or "fix the override path: a record, then its field, as in resources.Server.capacity"


def invalid_model_hint(problems, then: str = "") -> str:
    """The fix for an invalid model: the first problem's own hint, validate_model only when the
    session offers it (the compact profile and the local assistant do not, #1773), then *then*."""
    first = next((p.hint for p in problems if getattr(p, "hint", None)), "")
    every = "call validate_model for every problem" if published("validate_model") else ""
    return "; ".join(part for part in (first, every, then) if part) or "fix the problems the message names"


def close_matches(word, choices) -> list[str]:
    return suggest.close(word, choices, cutoff=0.5)


def unknown_tool_error(name, choices=None) -> ToolError:
    """E_UNKNOWN_TOOL with suggestions among `choices` (default: every registered tool; the MCP server
    passes only the tools it exposes, so a hidden tool is never suggested). Close spellings come first
    (difflib: a typo); the free-text search fills up to three, for a guess like `run_study` that is
    far from every name."""
    from .discover import catalogue_index   # lazy: discover imports this module
    from nagasim import toolsearch
    choices = TOOLS if choices is None else choices
    close = suggest.close(name, choices, cutoff=0.75)
    close += [h["name"] for h in toolsearch.search(catalogue_index(), str(name), 3, set(choices))
              if h["name"] not in close][:3 - len(close)]
    return ToolError("E_UNKNOWN_TOOL", f"no tool named '{name}'",
                     f"did you mean: {', '.join(close)}?" if close
                     else f"use one of: {', '.join(sorted(choices))}", close)


# ---------------------------------------------------------------- workspace
class Workspace:
    """Named in-memory models plus the last results of each, under one root.

    The root is the only directory `open_model`/`save_model`/`export`/
    `fit_distribution` and a model's data bindings may touch; a path that
    resolves outside it -- through `..`, an absolute path, a UNC share or a
    symlink -- is refused (`E_PATH_OUTSIDE_ROOT`), which is what keeps an agent
    from reading or writing the rest of the filesystem.

    `network` is the outbound permission the HUMAN gave at server start (the
    server's --allow-network flag). It is deliberately a property of the
    workspace and not an argument of any tool: a model under prompt injection
    must not be able to ask for network access and get it.

    `twin` is an optional session object that a product's tools read; the
    engine never looks inside it. Like `network`, it is chosen once by the
    human at start-up, never by a tool argument, and is None when nothing was
    configured. `twin_dir` is the result directory of a twin the human started
    (`naga twin run --out DIR`), on the same rule: the two twin tools read the
    result in it and it need not be under the root.
    """

    def __init__(self, root: str | Path | None = None, network=None, twin=None, twin_dir=None):
        self.root = Path(root or Path.cwd()).resolve()
        self.network = network or netguard.NetworkPolicy()
        self.twin = twin
        self.twin_dir = None if twin_dir is None else Path(twin_dir)
        self.models: dict[str, ModelDocument] = {}
        self.results: dict[str, dict] = {}
        self.debug: dict[str, dict] = {}    # model name -> its debug run (`debug.py`, D194)
        # model name -> what this session ran on it (D727): the facts `nextoptions.for_model` reads.
        self.asked: dict[str, list[dict]] = {}
        # model name -> how import_event_log read its log ({path, columns, sheet}, D1233), so
        # check_draft re-reads that file the same way.
        self.log_reads: dict[str, dict] = {}

    def resolve(self, path: str | Path, *, must_exist: bool = False) -> Path:
        try:
            full = netguard.confine_path(path, self.root)
        except netguard.PathRefused as exc:
            raise ToolError("E_PATH_OUTSIDE_ROOT", exc.message, exc.hint) from None
        # D1344: the per-user folder holds both trust stores, so a root that contains it must
        # still not let a file tool rewrite them. Read per call: the folder follows NAGASIM_USER_DIR.
        if _inside(full, user_data_dir().resolve()):
            raise ToolError("E_PATH_OUTSIDE_ROOT", f"{path} is in this user's own settings folder",
                            "give a path to a model or data file in the workspace, outside that folder")
        if must_exist and not full.exists():
            raise ToolError("E_FILE_NOT_FOUND", f"no such file: {path}",
                            "call list_models, or give a path relative to the workspace root")
        return full

    def document(self, name: str) -> ModelDocument:
        doc = self.models.get(name)
        slot = None if doc is not None else next((h for p, h in SLOTS.items() if name.startswith(p)), None)
        if slot is not None:      # a slot a sibling resolves itself (a study's last version)
            doc = self.models[name] = slot["load"](self, name)
        if doc is None:
            raise ToolError("E_UNKNOWN_MODEL", f"no model named '{name}' in the workspace",
                            f"open or create it first; loaded: "
                            f"{', '.join(sorted(self.models)) or '(none)'}")
        return doc


def _inside(path: Path, folder: Path) -> bool:
    """Whether *path* is *folder* or under it, compared as the OS compares paths (case-blind on
    Windows)."""
    def names(p: Path) -> list[str]:
        parts = p.parts
        if os.name == "nt":
            # #1996: Windows drops a name's trailing dots and spaces when it opens or makes it,
            # so "the product." is "the product"; resolve() keeps them while the folder is absent.
            parts = [part.rstrip(". ") or part for part in parts]
        return [os.path.normcase(part) for part in parts]

    p, f = names(path), names(folder)
    return p[:len(f)] == f


def _untrusted_error(exc: ItemCodeUntrusted) -> ToolError:
    """E_ITEM_CODE_UNTRUSTED for *exc*. A worker pool may hand back the exception without its
    list, so the names then come from its message. The hint names no command (S2-17): the
    agent's person may have the editor and no terminal."""
    if exc.untrusted:
        named = ", ".join(f"{u.get('definition', '?')} ({itemtrust.short(str(u.get('fingerprint', '')))})"
                          for u in exc.untrusted)
    else:
        found = re.search(r"not trusted on this computer: (.*?); a person", str(exc))
        named = found.group(1) if found else str(exc)
    return ToolError("E_ITEM_CODE_UNTRUSTED",
                     f"this model's item code is not trusted on this computer: {named}",
                     "ask the person to trust it in the item's code panel, or with the trust command in "
                     "a terminal; you cannot trust code yourself. Editing and validating still work.")


_WORKSPACE = Workspace()

# Model names a sibling module resolves itself, so this module imports no sibling: prefix ->
# {"load": (workspace, name) -> ModelDocument or ToolError, "asked": (workspace, name, entry) -> None}.
# agent_tools.study registers "study:" (a study's last version; what was asked of it is kept there).
SLOTS: dict[str, dict] = {}
ASKED_CAP = 50


def note_asked(model: str, entry: dict) -> None:
    """Remember that a tool ran on *model* (D727: the facts the what-next rules read). Never fails
    the tool that calls it: a slot that cannot keep the note logs a warning."""
    ws = _WORKSPACE
    rows = ws.asked.setdefault(model, [])
    rows.append(entry)
    del rows[:-ASKED_CAP]
    slot = next((h for p, h in SLOTS.items() if model.startswith(p)), None)
    if slot is not None:
        try:
            slot["asked"](ws, model, entry)
        except Exception:
            import logging
            logging.getLogger(__name__).warning("what was asked of %s was not kept", model, exc_info=True)


def recorded(model: str) -> list[dict]:
    """What was asked of *model*: this process's notes, and for a slot (a study's last version)
    also what an earlier process kept on disk, so a fresh process quotes the same answers."""
    ws = _WORKSPACE
    mine = list(ws.asked.get(model, ()))
    slot = next((h for p, h in SLOTS.items() if model.startswith(p)), None)
    if slot is None or "recorded" not in slot:
        return mine
    try:
        kept = slot["recorded"](ws, model)
    except Exception:
        return mine
    return kept + [e for e in mine if e not in kept]


def use_workspace(ws: Workspace) -> Workspace:
    """Install *ws* as the process-wide workspace (the server does this at
    start-up with its --root; tests do it per test)."""
    global _WORKSPACE
    _WORKSPACE = ws
    return ws


def workspace() -> Workspace:
    return _WORKSPACE


# State of the scoped drop below: windows open right now (any thread) and the value the first
# one removed. The consent comes back only when the last window closes, so overlapping windows
# never restore it under each other's feet.
_consent_lock = threading.Lock()
_consent_windows = 0
_consent_saved: str | None = None


def drop_python_consent() -> None:
    """Agent surfaces never run a model's Python (D186): forget the caller's consent for this
    process and for every worker it spawns from now on. Also cancels the restore of any scoped
    drop that is open, so a permanent drop is never undone."""
    global _consent_saved
    with _consent_lock:
        os.environ.pop(PYTHON_CONSENT, None)
        _consent_saved = None


@contextmanager
def python_consent_dropped():
    """The same for the length of one call, for a surface that shares its process with a
    person (the editor's assistant). Re-entrant and thread-safe: the consent returns when the
    last open window exits, never before.
    ponytail: a manual run started on another thread inside a window is refused once and works
    on retry; a per-run flag would have to travel to every run entry point's workers. A worker
    pool created BEFORE a window, or a fork server started before it (the Linux default start
    method from Python 3.14), keeps the older environment; today every tool runs with one
    worker, and `naga mcp` drops before any process exists."""
    global _consent_windows, _consent_saved
    with _consent_lock:
        # Popped on EVERY entry: a variable written while an earlier window is open must not
        # survive into this one. A popped value is the one to put back at the last exit.
        popped = os.environ.pop(PYTHON_CONSENT, None)
        if popped is not None:
            _consent_saved = popped
        _consent_windows += 1
    try:
        yield
    finally:
        with _consent_lock:
            _consent_windows -= 1
            if _consent_windows == 0 and _consent_saved is not None:
                os.environ[PYTHON_CONSENT] = _consent_saved
                _consent_saved = None


# ---------------------------------------------------------------- tool registry
@dataclass(frozen=True)
class ToolSpec:
    name: str
    fn: typing.Callable       # the safe wrapper: returns a dict, never raises
    description: str          # the docstring, written for an LLM
    input_schema: dict        # JSON Schema derived from the signature
    read_only: bool
    origin: str = ""          # the module that defined the tool; never part of tool_schemas()
    output_schema: dict | None = None   # JSON Schema of a successful answer, from `@tool(returns=...)`
    # D1395: the level-gated results frames (`loglevels.FRAME_LEVEL`) the tool reads, held to its
    # source by tests/test_agent_tool_levels.py; `raw` is the undecorated function that test reads.
    # Neither is part of tool_schemas().
    reads_frames: tuple = ()
    raw: typing.Callable | None = None


TOOLS: dict[str, ToolSpec] = {}


def _as_record(section: str, renames: dict | None = None):
    """An alias adapter (D1993): the old tool's arguments, but `model`, as one record of *section*."""
    def adapt(arguments: dict) -> dict:
        model = arguments.pop("model", None)
        record = {(renames or {}).get(k, k): v for k, v in arguments.items()}
        return {"model": model, "section": section, "record": record}
    return adapt


def _as_key(section: str, *fields: str):
    """An alias adapter (D1993): the old removal's arguments as remove_record's one `key`."""
    def adapt(arguments: dict) -> dict:
        return {"model": arguments.get("model"), "section": section,
                "key": "->".join(str(arguments.get(f)) for f in fields)}
    return adapt


# Names merged into another tool, still answered and never listed: the S2-15 overlap audit (P09b,
# docs/history/tool-overlap-2026-11-12.md) and the lean review's folds (D1993). Name -> (the tool, the
# arguments the old name fixed, or a function turning the old arguments into the new tool's). A product
# adds its own on import.
ALIASES: dict[str, tuple[str, dict | typing.Callable[[dict], dict]]] = {
    "import_xmile": ("import_sd_model", {}), "import_mdl": ("import_sd_model", {}),
    "list_sequences": ("list_records", {"section": "sequences"}),
    "list_orders": ("list_records", {"section": "orders"}),
    "list_continuous": ("list_records", {"section": "continuous"}),
    "upsert_node": ("upsert_record", _as_record("network.nodes")),
    "remove_node": ("remove_record", _as_key("network.nodes", "name")),
    "upsert_segment": ("upsert_record", _as_record("network.segments", {"source": "from", "target": "to"})),
    "remove_segment": ("remove_record", _as_key("network.segments", "source", "target")),
    "get_distance": ("get_network", {}),
    "list_block_types": ("get_model_format", {}),
    "describe_block_type": ("get_model_format", lambda a: {"blocks": [a.get("type_name")]}),
    "get_record_schema": ("get_model_format", lambda a: {"sections": [a.get("section")]}),
    "describe_distribution": ("get_model_format", lambda a: {"distributions": [a.get("name")]})}


def resolve_alias(name: str, arguments):
    """(tool name, arguments) with a merged-away *name* turned into the tool that replaced it."""
    if name not in ALIASES or name in TOOLS:
        return name, arguments
    target, fixed = ALIASES[name]
    if callable(fixed):
        return target, fixed(dict(arguments or {}))
    return target, {**(arguments or {}), **fixed}


_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean",
               list: "array", dict: "object"}


def _type_schema(annotation) -> dict:
    """One parameter annotation as a JSON Schema fragment. Only the shapes the
    tools below actually use; anything unknown accepts any value."""
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        if len(args) != 1:
            return {}
        inner = _type_schema(args[0])
        kind = inner.get("type")
        if "enum" in inner:     # null stays a valid value of an optional closed set
            inner = {**inner, "enum": [*inner["enum"], None]}
        return {**inner, "type": [kind, "null"]} if isinstance(kind, str) else inner
    if origin is typing.Literal:    # a closed set (D1219): the values are in the schema, not in prose
        values = list(typing.get_args(annotation))
        return {**_type_schema(type(values[0])), "enum": values}
    if origin in (list, tuple):
        item = typing.get_args(annotation)
        items = _type_schema(item[0]) if len(item) == 1 else {}
        return {"type": "array", **({"items": items} if items else {})}
    if origin is dict:
        return {"type": "object"}
    return {"type": _JSON_TYPES[annotation]} if annotation in _JSON_TYPES else {}


def _input_schema(fn) -> dict:
    hints = typing.get_type_hints(fn)
    properties, required = {}, []
    for pname, param in inspect.signature(fn).parameters.items():
        prop = _type_schema(hints.get(pname))
        doc_line = _ARG_DOCS.get((fn.__name__, pname))
        if doc_line:
            prop["description"] = doc_line
        if param.default is inspect.Parameter.empty:
            required.append(pname)
        elif param.default is not None and not isinstance(param.default, (list, dict)):
            prop["default"] = param.default
        properties[pname] = prop
    return {"type": "object", "properties": properties, "required": required,
            "additionalProperties": False}


# The keys every mutating tool answers (`edit_result`); a tool adds its own: returns={**EDIT, ...}.
EDIT = {"ok": bool, "introduced": list, "fixed": list, "errors": int, "warnings": int}


def _output_schema(returns: dict) -> dict:
    """D1244: a tool's typed answer, from its `returns` declaration {key: annotation, or
    (annotation, one-line note)}. No key is required and the object stays open: many keys are
    present only in some answers, and a refusal ({"error": ...}) is sent with isError, which a
    client does not check against this schema."""
    properties = {}
    for key, kind in returns.items():
        kind, note = kind if isinstance(kind, tuple) else (kind, "")
        properties[key] = {**_type_schema(kind), **({"description": note} if note else {})}
    return {"type": "object", "properties": properties}


# Per-argument one-liners, kept beside the tools rather than parsed out of the
# docstrings: an agent reads them in the input schema, a human in the docstring.
_ARG_DOCS: dict[tuple[str, str], str] = {}


def document_args(tool_name, /, **docs) -> None:
    for arg, text in docs.items():
        _ARG_DOCS[(tool_name, arg)] = text


_JSON_KINDS = {"object": dict, "array": list}


def _parse_json_arguments(schema: dict, kwargs: dict) -> None:
    """Small local models send an object/array argument as a JSON string (#408). Parse it
    when the schema declares object/array, so the call works and a bad string is blamed
    on the argument, not on its content. json.loads only; nothing else is coerced."""
    for key, value in kwargs.items():
        kinds = (schema["properties"].get(key) or {}).get("type", [])
        kind = next((k for k in ([kinds] if isinstance(kinds, str) else kinds) if k in _JSON_KINDS), None)
        if kind is None or not isinstance(value, str):
            continue
        try:
            parsed = json.loads(value)
        except ValueError:
            parsed = None
        if not isinstance(parsed, _JSON_KINDS[kind]):
            raise ToolError("E_BAD_ARGUMENT",
                            f"`{key}` must be an {kind}, not a string",
                            f"send `{key}` as a JSON {kind}, not as text")
        kwargs[key] = parsed


def _require_arguments(schema: dict, kwargs: dict) -> None:
    """A required argument left out is named, and said to be inside an object argument
    when it was put there (#409: `type` sent inside `params`); Python's own TypeError
    text is nothing a model can act on."""
    known = schema["properties"]
    for key in kwargs:
        if key not in known and not schema.get("additionalProperties"):
            close = close_matches(key, known)
            raise ToolError("E_BAD_ARGUMENT", f"unknown argument `{key}`",
                            f"did you mean: {', '.join(close)}?" if close
                            else f"this tool takes: {', '.join(known) or 'no arguments'}", close)
    for key in schema["required"]:
        if key in kwargs:
            continue
        inside = next((name for name, value in kwargs.items()
                       if isinstance(value, dict) and key in value), None)
        raise ToolError("E_BAD_ARGUMENT", f"`{key}` is required",
                        f"it was sent inside `{inside}`: put `{key}` beside `{inside}`, not in it"
                        if inside else "see this tool's input schema")


_ITEM_KINDS = {**_JSON_KINDS, "string": str}


def _kind_of(value) -> str:
    return ("null" if value is None else "a boolean" if isinstance(value, bool)
            else "a number" if isinstance(value, (int, float)) else "a string" if isinstance(value, str)
            else "an object" if isinstance(value, dict) else "an array" if isinstance(value, list)
            else type(value).__name__)


def check_shapes(schema: dict, kwargs: dict) -> None:
    """D1219: an array or object argument of the wrong kind, a list item of the wrong kind, or a
    value outside a closed set is refused as E_BAD_ARGUMENT naming the argument, before the tool
    body runs (#1768: a dictionary for `overrides` raised AttributeError out of the tool). Scalars
    are left to the tools, which coerce them (`int(...)`); None is every optional argument's own."""
    for key, value in kwargs.items():
        prop = schema["properties"].get(key) or {}
        if value is None:
            continue
        kinds = prop.get("type", [])
        kind = next((k for k in ([kinds] if isinstance(kinds, str) else kinds) if k in _JSON_KINDS), None)
        hint = f"`{key}`: {prop['description']}" if prop.get("description") else "see this tool's input schema"
        if kind and not isinstance(value, _JSON_KINDS[kind]):
            raise ToolError("E_BAD_ARGUMENT", f"`{key}` must be an {kind}, not {_kind_of(value)}", hint)
        item = (prop.get("items") or {}).get("type")
        if kind == "array" and item in _ITEM_KINDS:
            bad = next((i for i, v in enumerate(value) if not isinstance(v, _ITEM_KINDS[item])), None)
            if bad is not None:
                raise ToolError("E_BAD_ARGUMENT", f"`{key}` item {bad} must be {'an' if item[0] in 'ao' else 'a'} "
                                f"{item}, not {_kind_of(value[bad])}", hint)
        if "enum" in prop and value not in prop["enum"]:
            allowed = [v for v in prop["enum"] if v is not None]
            raise ToolError("E_BAD_ARGUMENT", f"`{key}` must be one of {', '.join(map(str, allowed))}",
                            hint, close_matches(value, map(str, allowed)))


def argument_error(tool_name: str, kwargs: dict) -> ToolError | None:
    """The refusal the tool's wrapper would give *kwargs* before its body runs, or None. The MCP
    server asks first, since the SDK validates before the wrapper and would answer in its own words."""
    schema = TOOLS[tool_name].input_schema
    args = dict(kwargs or {})
    try:
        _parse_json_arguments(schema, args)
        _require_arguments(schema, args)
        check_shapes(schema, args)
    except ToolError as exc:
        return exc
    return None


def tool(read_only: bool = False, returns: dict | None = None, reads_frames: tuple = (),
         logged: bool = False):
    """Register a function as a tool: wrap it so it never raises, derive its
    input schema from the signature, keep the docstring as the description and
    *returns* ({key: type}, the keys a successful answer may carry) as its output schema.
    *reads_frames* names the level-gated results frames it reads (D1395). A *logged* tool's
    answer, a refusal included, carries what the call logged as `log` (D1520)."""

    def decorate(fn):
        schema = _input_schema(fn)

        def safe(**kwargs):
            # *fn* passed, not closed over by `answer` alone: the tool's own function stays in
            # this wrapper's closure, where tests find its source.
            if not logged:
                return answer(fn, **kwargs)
            with logcapture.capture() as cap:
                reply = answer(fn, **kwargs)
            cap.attach(reply)
            return reply

        def answer(fn, /, **kwargs):
            try:
                _parse_json_arguments(schema, kwargs)
                _require_arguments(schema, kwargs)
                check_shapes(schema, kwargs)
                return fn(**kwargs)
            except ToolError as exc:
                return exc.as_dict()
            except ItemCodeUntrusted as exc:    # D1344: a PythonRefused, but the person can say yes
                return _untrusted_error(exc).as_dict()
            except PythonRefused:
                return ToolError(
                    "E_AGENT_PYTHON_REFUSED",
                    "this model carries Python behaviour, which agent tools never run",
                    "ask the person to run it themselves, outside this assistant; you can still "
                    "edit and validate the model").as_dict()
            except schema_mod.ModelValidationError as exc:
                # validate_model checks the model, not its scenarios: send a scenario's problem to
                # its overrides, where validate_model would answer ok (S2-17).
                scenario = all(p.startswith("scenario '") for p in exc.problems)
                return ToolError("E_INVALID_MODEL", "; ".join(exc.problems),
                                 "fix the scenario's overrides: " + override_hint(exc)
                                 if scenario else invalid_model_hint(exc.structured)).as_dict()
            except ModelRunError as exc:        # D1532: a run stopped by the queue limit
                if getattr(exc, "code", None) != "E_QUEUE_LIMIT":
                    raise
                return run_failed(exc, None).as_dict()
            except NotRecordedError as exc:     # D1395: before KeyError, whose subclass it is
                return not_recorded_error(exc).as_dict()
            except (ValueError, KeyError, TypeError, OSError) as exc:
                return ToolError(f"E_{type(exc).__name__.upper()}", str(exc),
                                 "check the arguments against this tool's input schema").as_dict()

        safe.__name__ = fn.__name__
        safe.__doc__ = fn.__doc__
        safe.__signature__ = inspect.signature(fn, eval_str=True)
        # Resolved, not the strings `from __future__ import annotations` leaves: the MCP SDK reads
        # them off the server's wrapper, whose module cannot see a tool module's Literal aliases.
        safe.__annotations__ = typing.get_type_hints(fn)
        TOOLS[fn.__name__] = ToolSpec(name=fn.__name__, fn=safe,
                                      description=inspect.getdoc(fn) or "",
                                      input_schema=schema, read_only=read_only,
                                      origin=fn.__module__,
                                      output_schema=None if returns is None else _output_schema(returns),
                                      reads_frames=tuple(reads_frames), raw=fn)
        return safe

    return decorate


def call(tool_name, /, **kwargs) -> dict:
    """Invoke a tool by name; unknown names answer with a structured error.
    Positional-only first argument, so a tool taking its own `name` argument
    (new_model, ...) is not shadowed."""
    tool_name, kwargs = resolve_alias(tool_name, kwargs)
    spec = TOOLS.get(tool_name)
    if spec is None:
        return unknown_tool_error(tool_name).as_dict()
    return spec.fn(**kwargs)


def tool_schemas() -> list[dict]:
    """Every tool as {name, description, input_schema, output_schema, read_only} -- what a
    non-MCP caller needs to build its own tool definitions."""
    return [{"name": s.name, "description": s.description, "input_schema": s.input_schema,
             "output_schema": s.output_schema, "read_only": s.read_only} for s in TOOLS.values()]


# ---------------------------------------------------------------- helpers
def logic_problems(layout: dict) -> list[schema_mod.Problem]:
    """E_LOGIC_CLASS_UNKNOWN for each LOGIC block whose logic_class the logic module does not define
    (#1769: it passed validation and failed the run). An agent's run has no caller module
    (`run_model(logic=...)` is a Python caller's, D914), so the class must be in
    nagasim.core.custom_logic, the trusted module the run itself loads. The name is looked up as a
    plain identifier among that module's classes with `execute`; it is never imported, so a value
    such as "os.system" or "__class__" names nothing."""
    blocks = [(i, b) for i, b in enumerate(layout.get("blocks") or [])
              if isinstance(b, dict) and b.get("type") == "LOGIC"]
    if not blocks:
        return []
    from nagasim.core import logic_authoring
    module = logic_authoring.load_custom_logic_module()
    classes = sorted(n for n, c in vars(module).items()
                     if inspect.isclass(c) and hasattr(c, "execute") and not n.startswith("_"))
    out = []
    for i, block in blocks:
        name = (block.get("params") or {}).get("logic_class", "SampleLogic")
        if name not in classes:
            out.append(schema_mod.problem(
                "E_LOGIC_CLASS_UNKNOWN", f"LOGIC block '{block.get('name')}': no logic class {str(name)[:100]!r} "
                f"in {logic_authoring.DEFAULT_MODULE}", f"/blocks/{i}/params/logic_class",
                block=block.get("name"), hint=f"use one of: {', '.join(classes) or '(none defined)'}"))
    return out


def _problems(doc: ModelDocument) -> list[schema_mod.Problem]:
    return doc.problems() + logic_problems(doc.to_layout())


# D1451: set by `apply_edits` while its edits run. Each edit then skips the two whole-model
# validations of `open_document`/`edit_result` (what made a large build quadratic); the batch validates
# once before and once after. A ContextVar, like `_OFFERED`: it belongs to the call's thread.
_DEFERRED = contextvars.ContextVar("nagasim_agent_deferred", default=False)


def open_document(model: str) -> tuple[ModelDocument, list]:
    """The document a mutating tool edits and its problems before the edit --
    the first line of every such tool (`edit_result` reports what changed)."""
    doc = _WORKSPACE.document(model)
    if _DEFERRED.get():
        return doc, []
    return doc, _problems(doc)


def _problem_dicts(problems, limit: int = MAX_PROBLEMS) -> list[dict]:
    return [p.as_dict() for p in problems[:limit]]


# #2093: per document, the problem messages an answer carried to the caller, so run_model leaves
# out of `log` only what the caller already had. Weak keys: a closed model's set goes with it.
_TOLD: "weakref.WeakKeyDictionary[ModelDocument, set[str]]" = weakref.WeakKeyDictionary()


def _tell(doc: ModelDocument, carried: list[dict]) -> list[dict]:
    """*carried* (problem dicts an answer returns), recorded as told for *doc*."""
    _TOLD.setdefault(doc, set()).update(p["message"] for p in carried)
    return carried


def told_messages(doc: ModelDocument) -> set[str]:
    return _TOLD.get(doc, set())


def _first_sentence(text: str, limit: int = 0) -> str:
    """The first sentence (an "e.g." does not end one), cut at *limit* characters."""
    text = " ".join(str(text or "").split())
    found = re.search(r"(?<!e\.g)(?<!i\.e)\. ", text)
    text = text if found is None else text[:found.start() + 1]
    return text if not limit or len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "..."


def _brief_problems(problems) -> list[dict]:
    """Problems as an edit answer carries them: code, path, message and hint. The severity
    is the code's prefix and the block is in the path, so neither is repeated; an agent
    reads every byte of every answer again on each later turn."""
    return [{"code": p.code, "path": p.path, "message": p.message,
             **({"hint": p.hint} if p.hint else {})} for p in problems]


def edit_result(doc: ModelDocument, before: list, extra: dict | None = None) -> dict:
    """The answer every mutating tool gives: what the edit broke, what it
    fixed, and where the model stands now."""
    if _DEFERRED.get():
        return {"ok": True, **(extra or {})}
    after = _problems(doc)
    before_keys = {p.message for p in before}
    after_keys = {p.message for p in after}
    out = {
        "ok": True,
        "introduced": _tell(doc, _brief_problems([p for p in after if p.message not in before_keys]
                                                 [:MAX_PROBLEMS])),
        "fixed": [p.message for p in before if p.message not in after_keys][:MAX_PROBLEMS],
        "errors": sum(1 for p in after if p.severity == "error"),
        "warnings": sum(1 for p in after if p.severity == "warning"),
    }
    out.update(extra or {})
    return out


def runnable_layout(doc: ModelDocument, model: str, then: str = "fix the errors before running") -> dict:
    """The document's layout, or E_INVALID_MODEL when it has validation errors: the
    first check of `run_model`, `run_reality_checks`, `run_loop_dominance` and
    `debug_run`. *then* ends the hint."""
    layout = doc.to_layout()
    errors = [p for p in schema_mod.validate_model_structured(layout) + logic_problems(layout)
              if p.severity == "error"]
    if errors:
        raise ToolError("E_INVALID_MODEL",
                        f"model '{model}' has {len(errors)} validation error(s); "
                        f"first: {errors[0].message}", invalid_model_hint(errors, then))
    return layout


def _budget(max_seconds: float | None):
    """A `should_stop` callable for a time budget, or None for no budget."""
    if not max_seconds or max_seconds <= 0:
        return None
    deadline = time.monotonic() + float(max_seconds)
    return lambda: time.monotonic() > deadline


# Progress for a long tool (D917). The server sets a sink for the thread that runs one call; the
# tools hand their engine's `on_progress(done, total)` to `report`, which does nothing when no
# sink is set (a Python caller, the CLI, the tests). A ContextVar, not a global: the sink belongs
# to one call, and calls run on worker threads.
_PROGRESS = contextvars.ContextVar("nagasim_agent_progress", default=None)


@contextmanager
def reporting(fn):
    """Send `report(done, total, message)` to *fn* inside the block; None switches it off.
    The var must be set in the thread that runs the tool: a worker thread does not inherit it."""
    token = _PROGRESS.set(fn)
    try:
        yield
    finally:
        _PROGRESS.reset(token)


def report(done: float, total: float | None = None, message: str = "") -> None:
    """Tell the caller how far a long tool is. A no-op without a sink, and a failing sink
    (a client that went away) is logged, never raised: progress must not fail the tool."""
    fn = _PROGRESS.get()
    if fn is None:
        return
    try:
        fn(done, total, message)
    except Exception:       # noqa: BLE001 - any sink failure; the run goes on
        import logging
        logging.getLogger(__name__).debug("progress sink failed", exc_info=True)


from nagasim.digest import digest as _digest, finite as finite  # noqa: E402  (moved to the engine)


def _rows(frame, offset: int, limit: int) -> dict:
    """One results frame as paged, JSON-safe rows, under both caps."""
    total = int(len(frame))
    limit = max(1, min(int(limit), MAX_ROWS))
    offset = max(0, int(offset))
    window = frame.iloc[offset:offset + limit]
    records = json.loads(window.to_json(orient="records", date_format="iso"))
    while len(records) > 1 and len(json.dumps(records)) > MAX_PAGE_BYTES:
        records = records[: len(records) // 2]
    end = offset + len(records)
    return {"total": total, "offset": offset, "count": len(records), "rows": records,
            "has_more": end < total, "next_offset": end if end < total else None}


def _records(frame, cols: dict) -> list[dict]:
    """A results frame as a list of renamed dicts: `cols` maps the output key
    to either a column name (copied as-is) or a `(column, transform)` pair
    (e.g. `("Mean", finite)`). Slice/order *frame* before calling this --
    it does not page or cap rows itself, since callers already do (`.head()`,
    `.tail()`) in whatever shape the tool needs."""
    out = []
    for row in frame.to_dict(orient="records"):
        rec = {}
        for key, spec in cols.items():
            column, transform = spec if isinstance(spec, tuple) else (spec, None)
            rec[key] = row[column] if transform is None else transform(row[column])
        out.append(rec)
    return out


# The hint of an E_NOT_RECORDED whose tool is not known (the wrapper's backstop).
RUN_AT = ("run at log_level='{needed}': the tool's log_level argument where it has one, "
          "else the model's simulation.log_level")


def not_recorded_error(source, name: str | None = None, hint: str = RUN_AT) -> ToolError | None:
    """THE E_NOT_RECORDED (D1395), or None when the data was recorded: *source* is a
    NotRecordedError, or a Results asked for *name* (a frame or KPI key). The message is the
    engine's one line; *hint* is formatted with the level `needed`. Never an empty table or a
    silent zero."""
    error = source if isinstance(source, NotRecordedError) else (
        source.not_recorded(name) if hasattr(source, "not_recorded") else None)
    if error is None:
        return None
    return ToolError("E_NOT_RECORDED", str(error), hint.format(needed=error.needed or "full"))


def _results_of(name: str):
    results = _WORKSPACE.results.get(name)
    if results is None:
        raise ToolError("E_NO_RESULTS", f"model '{name}' has not been run in this session",
                        "call run_model first")
    return results


def _upsert(entries: list, entry: dict) -> list:
    """Replace the entry with the same "name", or append it."""
    out = [dict(e) for e in entries if e.get("name") != entry["name"]]
    out.append(entry)
    return out


def _duration(spec: dict | None, what: str) -> dict:
    if not isinstance(spec, dict) or not spec.get("distribution"):
        raise ToolError("E_BAD_DURATION", f"{what} must be a duration object",
                        "e.g. {\"distribution\": \"Exponential\", \"dist_params\": {\"rate\": 0.5}} "
                        "-- call list_distributions for the catalogue")
    return spec


# ============================================================ workspace tools
document_args("new_model", name="Workspace name for the new model (your handle for it later).")


@tool(returns={**EDIT, "model": str})
def new_model(name: str) -> dict:
    """Create an empty model in the workspace under *name*.

    This is the starting point for building a model from a description: create
    it, add blocks, connect them, then validate. Nothing is written to disk
    until you call `save_model`. An empty model validates and runs, and
    answers nothing: the first problems appear with the first block.
    """
    if name in _WORKSPACE.models:
        raise ToolError("E_MODEL_EXISTS", f"a model named '{name}' is already open",
                        "pick another name, or edit the existing one")
    doc = ModelDocument()
    _WORKSPACE.models[name] = doc
    return edit_result(doc, [], {"model": name})


def _bundled_into_root(path: str) -> Path:
    """The file `open_model` loads. A plain bundled-model name with nothing at that path in the
    root is copied to `<root>/<name>.json` first (a file already there is never overwritten).
    The name is matched against `examples.names()` (a closed list), and the copy's destination
    goes through `Workspace.resolve`, so neither end can be steered outside the package folder
    or the root; there is no argument for either."""
    from nagasim import examples

    text = str(path)
    stem = text[:-5] if text.lower().endswith(".json") else text
    if "/" not in text and "\\" not in text and stem in examples.names() \
            and not _WORKSPACE.resolve(path).exists():
        full = _WORKSPACE.resolve(f"{stem}.json")
        if not full.exists():
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_bytes((examples.DIR / f"{stem}.json").read_bytes())
        return full
    return _WORKSPACE.resolve(path, must_exist=True)


document_args("open_model",
               path="Model .json path in the root, or a bundled model's name.",
               name="Workspace name to load it under; defaults to the file stem.")


@tool(logged=True, returns={
    "ok": bool, "model": str, "path": str, "blocks": float, "errors": int, "warnings": int,
    "problems": list})
def open_model(path: str, name: str | None = None) -> dict:
    """Load a model file from the workspace root into the workspace.

    Use it to inspect, modify or run an existing model; a bundled name (single_server) is
    copied into the root first. Older schema versions migrate on load, so what you get back
    is always the current format.
    """
    full = _bundled_into_root(path)
    doc = ModelDocument.load(full)
    handle = name or full.stem
    _WORKSPACE.models[handle] = doc
    problems = _problems(doc)
    return {"ok": True, "model": handle, "path": str(full), "blocks": len(doc.blocks),
            "errors": sum(1 for p in problems if p.severity == "error"),
            "warnings": sum(1 for p in problems if p.severity == "warning"),
            "problems": _tell(doc, _problem_dicts(problems))}


document_args("import_sd_model",
               path="Stella/iThink XMILE (.xmile/.stmx) or Vensim (.mdl) file, relative to the "
                    "workspace root.",
               name="Workspace name to load it under; defaults to the file stem.")


@tool(logged=True, returns={
    "ok": bool, "model": str, "path": str, "import_problems": list, "errors": int, "warnings": int,
    "problems": list})
def import_sd_model(path: str, name: str | None = None) -> dict:
    """Translate a system-dynamics file into a new model: Stella/iThink XMILE (.xmile, .stmx) or
    Vensim (.mdl), by the file's extension.

    Reads stocks, flows, auxiliaries, lookups (as lookup tables) and dimensions or subscript
    ranges (as subscripts) with a small stdlib reader (no `pysd`), into the workspace under
    *name*, exactly like `open_model` does for a model JSON file. The file must be under the
    workspace root -- a path that escapes it is refused, and there is no argument that widens that.

    A construct this cannot translate (a module or macro, external data, a conveyor/queue
    stock, a dimension mapping or subscript equivalence, an unknown function or name) is
    reported in `import_problems` (code `E_SDIMPORT_UNSUPPORTED`) and left out of the model
    rather than guessed at; an approximation (a bare DELAY, a non-euler/rk4 method, ...) is
    `W_SDIMPORT_APPROX`. "errors", "warnings" and "problems" are the usual model-validation
    answer, over what DID translate.
    """
    full = _WORKSPACE.resolve(path, must_exist=True)
    # S2-15 (P09b): one tool for the two SD formats, which had the same arguments and answer.
    vensim = full.suffix.lower() == ".mdl"
    try:
        layout, import_problems = (mdlimport.load_mdl if vensim else sdimport.load_xmile)(full)
    except (mdlimport.MDLError, sdimport.XMILEError) as exc:
        raise ToolError(exc.code, str(exc),
                        "a .mdl file that is not decodable text, an XMILE file with a DOCTYPE/ENTITY, "
                        "or a file over 20 MB is refused outright; fix the file and try again") from None
    handle = name or full.stem
    if handle in _WORKSPACE.models:
        raise ToolError("E_MODEL_EXISTS", f"a model named '{handle}' is already open",
                        "pick another name, or edit the existing one")
    doc = ModelDocument(layout)
    _WORKSPACE.models[handle] = doc
    problems = _problems(doc)
    return {"ok": True, "model": handle, "path": str(full),
            "import_problems": _problem_dicts(import_problems),
            "errors": sum(1 for p in problems if p.severity == "error"),
            "warnings": sum(1 for p in problems if p.severity == "warning"),
            "problems": _tell(doc, _problem_dicts(problems))}


document_args("import_event_log",
               path="Event log (CSV, .xlsx or .xes), relative to the workspace root.",
               name="Name for the draft; default the file stem.",
               columns="Headers by role, e.g. {\"case\": \"Patient\", \"start\": \"Start time\"}; "
                       "roles: case, activity, timestamp, lifecycle, resource, start, complete; "
                       "the rest by usual names.",
               sheet="An .xlsx log's sheet; default the first.",
               routing="\"auto\" (a test on the log picks), \"markov\" (chances to the next "
                       "activity) or \"variants\" (one routing per observed sequence).",
               time_unit="The draft's time unit: seconds, minutes, hours or days. A numeric "
                         "timestamp is taken as already in it.",
               idle_waits="true: an activity that waits long at mostly idle resources gets a "
                          "DELAY fitted to its waits (a modelled wait, not a queue).")


@tool(logged=True, returns={
    "ok": bool, "model": str, "columns": dict, "routing": dict, "activities": list,
    "resources": list, "activities_total": int, "resources_total": int, "assumptions": list,
    "dropped": dict, "check": dict, "next_steps": dict, "path_checks": dict, "observed": dict,
    "errors": int, "warnings": int, "problems": list, "idle_waits": list})
def import_event_log(path: str, name: str | None = None, routing: Literal["auto", "markov", "variants"] = "auto",
                   time_unit: Literal["seconds", "minutes", "hours", "days"] = "minutes", idle_waits: bool = False,
                   columns: dict[str, str] | None = None, sheet: str | None = None) -> dict:
    """Draft a model from an event log (a CSV or .xlsx of timestamps per case): what happened to
    each case, activity by activity.

    The log needs a case id, an activity and a timestamp (or start and end) per row, or XES
    traces; lifecycle and resource columns improve the draft. An .xlsx gives cell values, never
    formulas. The draft has one CREATE fitted to the case arrivals, one block per activity with
    its fitted time, routing from the observed transitions and resources from the resource
    column. It opens in the workspace under *name* like `open_model`; nothing is written to disk.

    It is a first draft: read `assumptions` (what the log could not tell) and `dropped` before
    trusting its numbers. The file must be under the workspace root; a log over a size ceiling
    or with a DOCTYPE is refused, and no argument changes either. With *idle_waits*, "idle_waits"
    lists the activities that got a modelled wait. Both lists are cut to fit one reply; the
    totals count all.
    """
    from nagasim import discover

    full = _WORKSPACE.resolve(path, must_exist=True)
    handle = name or full.stem
    if handle in _WORKSPACE.models:
        raise ToolError("E_MODEL_EXISTS", f"a model named '{handle}' is already open",
                        "pick another name, or edit the existing one")
    try:
        layout, report = discover.discover(full, routing=routing, time_unit=time_unit,
                                           idle_waits=bool(idle_waits), columns=columns or None,
                                           sheet=sheet)
    except discover.LogError as exc:
        raise ToolError("E_DISCOVER_LOG", discover.for_tools(str(exc)),
                        "name the log's headers in columns={role: header} (roles: "
                        f"{', '.join(discover.COLUMN_NAMES)}), or fix the log, and call again") from None
    doc = ModelDocument(layout)
    _WORKSPACE.models[handle] = doc
    _WORKSPACE.log_reads[handle] = {"path": full, "columns": columns or None, "sheet": sheet}
    problems = _problems(doc)
    activities = []
    for a in report["activities"]:
        fit = a.get("service") or a.get("sojourn")
        activities.append({"block": a["block"], "original": a["original"][:200],
                           "count": a["count"], "lifecycle": a["lifecycle"],
                           "distribution": fit["distribution"], "mean": finite(fit["mean"]),
                           "mean_wait": finite(a["mean_wait"]), "resource": a["resource"]})
    reply = {"ok": True, "model": handle, "columns": report["check"]["columns"],
             "routing": {"mode": report["routing"]["mode"],
                         "reason": report["routing"]["reason"]},
             "activities": activities,
             "resources": [{**r, "original": r["original"][:200]}
                           for r in report["resources"][:MAX_ROWS]],
             "activities_total": len(activities), "resources_total": len(report["resources"]),
             "assumptions": report["assumptions"], "dropped": report["dropped"],
             "check": {"verdict": report["check"]["verdict"],
                       "findings": [{k: f[k] for k in ("level", "what", "means")}
                                    for f in report["check"]["findings"]]},
             "next_steps": {k: [discover.for_tools(t) for t in v] for k, v in report["next_steps"].items()},
             "path_checks": report["path_checks"],
             **({"idle_waits": [{k: w[k] for k in ("block", "delay")}
                                for w in report["idle_waits"][:MAX_ROWS]]}
                if idle_waits else {}),
             "observed": {k: report["observed"][k] for k in ("cases", "throughput",
                                                              "cycle_time")},
             "errors": sum(1 for p in problems if p.severity == "error"),
             "warnings": sum(1 for p in problems if p.severity == "warning"),
             "problems": _tell(doc, _problem_dicts(problems))}
    # Under the page's byte cap as `_rows` is (#568): the lists halve until the reply fits.
    while len(json.dumps(reply)) > MAX_PAGE_BYTES and \
            (len(reply["activities"]) > 1 or len(reply["resources"]) > 1):
        for key in ("activities", "resources"):
            reply[key] = reply[key][:max(1, len(reply[key]) // 2)]
    return reply


document_args("save_model",
               model="Workspace name of the model to save.",
               path="Destination path under the workspace root; defaults to where it was opened.",
               short="Write the short `naga fmt` form.")


@tool(returns={"ok": bool, "path": str, "errors": int, "warnings": int})
def save_model(model: str, path: str | None = None, short: bool = False) -> dict:
    """Write a model in the workspace to disk as JSON.

    Call it once the model validates. A model created with `new_model` has no
    path of its own, so the first save needs one. short=True writes the `naga fmt` form,
    for a file a person will read or diff, or one to ship; it loads as the same model.
    """
    doc = _WORKSPACE.document(model)
    target = _WORKSPACE.resolve(path) if path else doc.path
    if target is None:
        raise ToolError("E_NO_PATH", f"model '{model}' has never been saved",
                        "pass a path, e.g. save_model(model=..., path='mymodel.json')")
    doc.save(_WORKSPACE.resolve(target), short=bool(short))
    problems = _problems(doc)
    return {"ok": True, "path": str(doc.path),
            "errors": sum(1 for p in problems if p.severity == "error"),
            "warnings": sum(1 for p in problems if p.severity == "warning")}


_INFO_MAX = 2000

document_args("set_model_info",
               model="Workspace model name.",
               title="Title.", category="Gallery category.", description="What the model is.",
               author="Author.", notes="Free notes.")


@tool(returns=EDIT)
def set_model_info(model: str, title: str | None = None, category: str | None = None,
                   description: str | None = None, author: str | None = None,
                   notes: str | None = None) -> dict:
    """Write the model's info text, one undo step.

    Leave an argument out to keep it; "" removes it. Each value is at most 2,000 characters.
    """
    given = {"title": title, "category": category, "description": description,
             "author": author, "notes": notes}
    given = {k: v for k, v in given.items() if v is not None}
    for key, value in given.items():
        if not isinstance(value, str) or len(value) > _INFO_MAX:
            raise ToolError("E_INFO", f"'{key}' must be text of at most {_INFO_MAX} characters",
                            "pass a shorter string, or \"\" to remove the key"
                            if isinstance(value, str) else "pass text, or \"\" to remove the key")
    doc, before = open_document(model)
    doc.set_info(**given)
    return edit_result(doc, before)


document_args("set_view", model="Workspace model name.",
               queue_display="compact (per-form layer limits) or tall (no limit).",
               draw_guard='on, limit, limit_2d: pause 3D over limit, sample 2D '
                          'over limit_2d; off/looser waits for the user to Allow in the app.',
               layers='{kind or block layer: bool}, merged; missing shows.',
               charts='Chart cards replacing the list; [] clears. See list_chart_cards.')

CHARTS_HINT = ('call list_chart_cards for cards that can be pinned, '
               'e.g. charts=[{"source": "sd", "series": ["level/Stock"]}]')


def _checked_cards(layout: dict, cards: list) -> list:
    """*cards* checked by the schema and against the model's own levels, auxiliaries,
    populations and widgets (a card for one it lacks would draw nothing): E_VIEW otherwise."""
    try:
        checked = checked_chart_cards(cards)
        gone = stale(layout, None, checked)
    except (ValueError, TypeError) as exc:
        raise ToolError("E_VIEW", str(exc), CHARTS_HINT) from None
    if gone:
        raise ToolError("E_VIEW", f"chart card {gone[0]}: the model has no {checked[gone[0]]['series']}",
                        CHARTS_HINT)
    return checked


@tool(returns={**EDIT, "view": dict})
def set_view(model: str, queue_display: str | None = None, draw_guard: dict | None = None,
             layers: dict | None = None, charts: list[dict] | None = None) -> dict:
    """Set the model's 2D/3D display and chart cards; an omitted argument keeps its value."""
    # D1504 (queue display), D1506 (draw guard), D1508 (this tool), D1516 (layers), D1885 (charts).
    doc, before = open_document(model)
    # The cards are checked first so a refused card leaves the other settings unapplied too.
    cards = None if charts is None else _checked_cards(doc.to_layout(), charts)
    try:
        doc.set_view_settings(queue_display, draw_guard, layers)
    except ValueError as exc:
        raise ToolError("E_VIEW", str(exc), 'e.g. queue_display="tall", draw_guard={"limit": 50000}')
    if cards is not None:
        doc.set_chart_cards(cards)
    view = view_settings(doc.view)
    if "charts" in (doc.view or {}):        # absent until set: the editor shows its defaults
        view["charts"] = list(doc.view["charts"])
    return edit_result(doc, before, {"view": view})


@tool(read_only=True, returns={"open": list, "files": list, "root": str})
def list_models() -> dict:
    """List the models currently open in the workspace, and the model files
    available under the workspace root.

    Use it to find out what you can `open_model` and which handles `get_model_summary`
    and `run_model` accept.
    """
    files = sorted(str(p.relative_to(_WORKSPACE.root))
                   for p in _WORKSPACE.root.rglob("*.json"))[:MAX_ROWS]
    return {
        "root": str(_WORKSPACE.root),
        "open": [{"name": name, "path": str(doc.path) if doc.path else None,
                  "blocks": len(doc.blocks), "dirty": doc.dirty,
                  "has_results": name in _WORKSPACE.results}
                 for name, doc in sorted(_WORKSPACE.models.items())],
        "files": files,
    }


# The parameters that say what a block does: the one list get_model_summary and the study's
# "Parameters:" lines keep (they had two that had drifted apart, #2206).
KEY_PARAMS = ("resource_name", "distribution", "dist_params", "mode", "probs", "conditions",
              "assignments", "stat_name", "kind", "expr", "definition", "signal_name", "schedule",
              "schedule_name", "arrival_mode", "lanes", "max_arrivals", "batch_size", "capacity",
              "length", "speed", "pitch", "robot", "pick_areas", "place_areas")


@tool(read_only=True, returns={
    "model": str, "blocks": list, "links": list, "resources": list, "resource_sets": list,
    "variables": list, "tables": list, "timeseries_inputs": list, "levels": list, "flows": list,
    "auxiliaries": list, "delays": list, "schedules": list, "failures": list, "scenarios": list,
    "simulation": dict, "errors": int, "warnings": int, "next_options": list, "submodels": list})
def get_model_summary(model: str) -> dict:
    """A compact picture of a model: its blocks with their key parameters, its
    links in branch order, its resources, and how many problems it has.

    This is the tool to call before editing an existing model, and after a
    batch of edits to check the shape is what you intended. It is deliberately
    much smaller than `get_model_json`; reach for that only when you need every
    field.

    Each link is "source -> target"; the ORDER of a block's outgoing links is its branch order
    (branch 0 first). "next_options" is what could be done next, at most 3, ranked, each
    {"kind", "title", "why", "tool", "arguments", "cost"} (plus "needs": arguments still to
    fill in), from the last run's law warnings and what this session has run: offer them, never
    run one unasked.
    """
    doc = _WORKSPACE.document(model)
    layout = doc.to_layout()
    blocks = []
    for block in layout["blocks"]:
        params = block.get("params", {})
        keep = {k: v for k, v in params.items() if k in KEY_PARAMS}
        blocks.append({"name": block["name"], "type": block["type"], "params": keep})
    problems = _problems(doc)
    return {
        "model": model,
        "blocks": blocks,
        "links": [f"{l['source']} -> {l['target']}" for l in layout["links"]],
        "resources": layout["resources"],
        "resource_sets": layout["resource_sets"],
        "variables": layout["variables"],
        "tables": [t.get("name") for t in layout["tables"]],
        # PHASE4 D1/D2: names only, like tables -- `list_records(section="continuous")` has the detail.
        "timeseries_inputs": [s.get("name") for s in layout["timeseries_inputs"]],
        "levels": [l.get("name") for l in layout["levels"]],
        "flows": [f.get("name") for f in layout["flows"]],
        "auxiliaries": [a.get("name") for a in layout["auxiliaries"]],     # PHASE5 SD-2
        "delays": [d.get("name") for d in layout["delays"]],
        "schedules": [s.get("name") for s in layout["schedules"]],
        "failures": [f.get("name") for f in layout["failures"]],
        "scenarios": [s.get("name") for s in layout["scenarios"]],
        "submodels": sorted(layout["submodels"]),
        "simulation": layout["simulation"],
        "errors": sum(1 for p in problems if p.severity == "error"),
        "warnings": sum(1 for p in problems if p.severity == "warning"),
        "next_options": nextoptions.for_model(layout, _WORKSPACE.asked.get(model), model),
    }


@tool(read_only=True, returns={"model": str, "layout": dict})
def get_model_json(model: str) -> dict:
    """The complete model layout as the JSON that would be saved to disk.

    Use it only when `get_model_summary` is not enough -- a full layout is
    large. It is also what you would hand to another tool that speaks the model
    file format (see the `naga://reference/schema` resource).
    """
    return {"model": model, "layout": _WORKSPACE.document(model).to_layout()}


# ============================================================ history
document_args("undo", model="Workspace model name.")


@tool(returns={**EDIT, "can_undo": bool, "can_redo": bool, "label": str})
def undo(model: str) -> dict:
    """Undo the last edit to a model: take back what was just added, changed or removed.

    Every tool that changes a model pushes exactly one undo entry, so one
    `undo` reverses one tool call. Use it to back out an edit whose returned
    problems show it was wrong.
    """
    doc, before = open_document(model)
    _not_in_turn(doc)
    if not doc.can_undo:
        raise ToolError("E_NOTHING_TO_UNDO", f"model '{model}' has no edit to undo",
                        "there is nothing before the current state")
    label = doc.undo()
    return edit_result(doc, before,
                        {"can_undo": doc.can_undo, "can_redo": doc.can_redo, "label": label})


def _not_in_turn(doc) -> None:
    """#1795: undo and redo move nothing while a transaction is open (#753), as for the whole of
    an assistant turn: say so, rather than that there is no history."""
    if doc.in_transaction:
        raise ToolError("E_UNDO_IN_TURN", "undo and redo wait for this turn to end",
                        "the whole turn is one step the person keeps or reverts after it; to take "
                        "back an edit now, make the opposite edit")


document_args("redo", model="Workspace model name.")


@tool(returns={**EDIT, "can_undo": bool, "can_redo": bool, "label": str})
def redo(model: str) -> dict:
    """Redo the edit that `undo` reversed.

    Only available while nothing new has been edited since the undo: any fresh
    mutation clears the redo stack, exactly like the editor.
    """
    doc, before = open_document(model)
    _not_in_turn(doc)
    if not doc.can_redo:
        raise ToolError("E_NOTHING_TO_REDO", f"model '{model}' has nothing to redo",
                        "a new edit clears the redo stack")
    label = doc.redo()
    return edit_result(doc, before,
                        {"can_undo": doc.can_undo, "can_redo": doc.can_redo, "label": label})
