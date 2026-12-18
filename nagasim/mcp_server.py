"""Model Context Protocol server over stdio (ROADMAP 3.2 item 2).

A thin adapter: every tool, every word of guidance and every rule lives in
`nagasim/agent_tools/`; this file only publishes them over MCP. `mcp` is an
OPTIONAL extra:

    pip install nagasim[mcp]
    naga mcp --root /path/to/models

The SDK import is lazy and its absence is a clear install message, never a
traceback.

A product built on the engine adds its own tools by importing the module that
registers them into `agent_tools.TOOLS` before it builds the server, and may
pass its own server name, instructions and twin session to `build_server` /
`serve`; this file knows nothing of such a product.

Published surface:

* TOOLS      -- every entry of `agent_tools.TOOLS`, under its own name.
* RESOURCES  -- naga://reference/{blocks,distributions,expressions,schema},
                naga://guide/study and naga://examples/{name} for each bundled example model.
* PROMPTS    -- run_simulation_study, study_interview; build_model_from_description and
                analyse_results where the tools they name are published (D1990).

Both the mcp 1.x `FastMCP` class and the mcp 2.x `MCPServer` it was renamed to
are supported; they share the decorator/registration API this file uses.
"""
from __future__ import annotations

import argparse
import functools
import json
import re
import threading
import time
from pathlib import Path

from nagasim import __version__, agent_tools, examples, netguard, study, studyapp
from nagasim.agent_tools import discover, profiles as tool_profiles
from nagasim.core.block_registry import BLOCK_REGISTRY
from nagasim.core.distributions import DISTRIBUTION_REGISTRY

__all__ = ["build_server", "add_arguments", "serve", "main", "MCPUnavailable", "INSTALL_HINT",
           "INSTRUCTIONS", "instructions_for", "COMPACT_TOOLS", "PROFILES"]

INSTALL_HINT = (
    "The Model Context Protocol SDK is not installed. It is an optional extra:\n"
    "    pip install \"nagasim[mcp]\"      (or: pip install \"mcp>=1.19\")\n"
    "Everything the server exposes is also callable directly from "
    "nagasim.agent_tools without it."
)
# The server instructions, one sentence per entry with the tools it names (D1217): a profile is
# told only what it publishes, so `--tools compact` is not sent to study_start or add_block.
_INSTRUCTION_SENTENCES = (
    ({"study_start", "study_status"},
     "For a decision question or a simulation study, call study_start (or study_status on an "
     "existing study folder) and follow its next_step; the whole study guide is the "
     "naga://guide/study resource (the run_simulation_study prompt)."),
    (set(), "Build, validate, run and analyse discrete-event simulation models."),
    ({"get_model_format", "write_model", "run_model", "save_model"},
     "To build one: get_model_format once, write_model with the whole model file, fix what its "
     "answer lists with one more write_model, run_model, save_model.",
     # One first step (#1890): where study_start is published it is the only story told.
     {"study_start"}),
    ({"check_model_opens"}, "check_model_opens must pass before a model is done."),
    ({"run_model", "get_kpi_table"},
     "run_model returns a compact KPI digest with confidence intervals; get_kpi_table pages the "
     "raw frames."),
    ({"add_block", "connect", "upsert_record"},
     "The block-by-block tools (add_block, connect, upsert_record, ...) edit an open model."),
)


def instructions_for(tools=None) -> str:
    """The server instructions for the published *tools* (None: every tool): the sentences whose
    tools are all published (D1217), and the build story only where study_start is not (#1890)."""
    published = None if tools is None else set(tools)
    return " ".join(text for needs, text, *unless in _INSTRUCTION_SENTENCES
                    if published is None and not unless
                    or published is not None and needs <= published and not (unless and unless[0] & published))


INSTRUCTIONS = instructions_for()
# `naga mcp --tools compact` (D397): what building and running a model needs, and the file
# tools around it. Every tool's description is part of each turn an agent pays for, so a
# client that only builds models is better served by eight tools than by every one.
COMPACT_TOOLS = tool_profiles.COMPACT
# `--tools NAME` (D1048): the situation profiles of `agent_tools.profiles`. A product adds its
# own tools to a profile and passes the merged mapping to add_arguments/serve.
PROFILES = tool_profiles.PROFILES
# What `naga mcp` publishes without `--tools` (D1990): the shipped Claude plugin's profile, a third of
# `all`'s bytes on every turn; `--tools all` publishes every tool.
DEFAULT_PROFILE = "study"


class MCPUnavailable(ImportError):
    """The MCP SDK is not installed. An ImportError subclass (PHASE4 T9) so
    the ordinary optional-extra idiom -- `except ImportError` around the
    import, as `rl.py` and `surrogate.py` raise -- catches it; it exists as a
    named type only so a caller can print INSTALL_HINT instead of the bare
    module name."""


# Process-wide, like the workspace it guards (`agent_tools.use_workspace`).
_TOOL_LOCK = threading.Lock()


def _server_class():
    """The SDK's server class: `MCPServer` (mcp 2.x) or `FastMCP` (mcp 1.x)."""
    try:
        from mcp.server.mcpserver import MCPServer
        return MCPServer
    except ImportError:
        pass
    try:
        from mcp.server.fastmcp import FastMCP
        return FastMCP
    except ImportError as exc:      # no mcp at all, or a version with neither name
        raise MCPUnavailable(INSTALL_HINT) from exc


def _context_class():
    """The SDK's request `Context` class, which the SDK injects into a tool that asks for one."""
    try:
        from mcp.server.mcpserver import Context
    except ImportError:
        from mcp.server.fastmcp import Context
    return Context


_PROGRESS_EVERY = 0.2       # seconds between notifications: a 1000-replication run is not 1000 messages


def _progress_sink(ctx):
    """A `reporting` sink that sends MCP progress notifications for one call (D917).

    Runs on the SDK's worker thread (it runs a sync tool there), so the notification, an
    async call on the server loop, is handed over with `anyio.from_thread.run`. The protocol
    wants progress to grow, so a smaller value (a tool's second phase restarting its count) is
    dropped, and sends are spaced by `_PROGRESS_EVERY` except the final one. A failure is
    swallowed by `agent_tools.core.report`; progress never fails a call."""
    import anyio.from_thread
    state = {"done": -1.0, "at": 0.0}

    def send(done, total=None, message=""):
        now = time.monotonic()
        finished = total is not None and done >= total
        if done <= state["done"] or (not finished and now - state["at"] < _PROGRESS_EVERY):
            return
        state["done"], state["at"] = done, now
        anyio.from_thread.run(ctx.report_progress, done, total, message or None)
    return send


def _hidden_tool_error(name, exposed, profiles, profile):
    """E_UNKNOWN_TOOL for *name*; for a registered tool this profile does not publish, the message
    says so and names the profiles that have it, which the person picks when starting the server
    (D1217). Suggestions stay among the published tools."""
    error = agent_tools.core.unknown_tool_error(name, exposed)
    if name in agent_tools.TOOLS:
        having = [p for p, tools in (profiles or {}).items() if name in tools] + ["all"]
        error.message = (f"'{name}' is not in this server's {profile or 'chosen'} tool profile; the "
                         f"profiles that have it: {', '.join(having)}. The person picks the profile "
                         f"when starting the server")
    return error


def _suggesting(server_class, profiles=None, profile=None):
    """The SDK class with `call_tool` (public, documented) answering an unknown tool name
    as the engine does, with "did you mean", instead of the SDK's bare "Unknown tool", and
    `list_tools` publishing no output schema (D1991)."""
    class SuggestingServer(server_class):
        async def list_tools(self):
            listed = await super().list_tools()
            if not listed:
                return listed
            fields = type(listed[0]).model_fields
            out_field, in_field = (("output_schema", "input_schema") if "output_schema" in fields
                                   else ("outputSchema", "inputSchema"))
            # D1991: no output schema in tools/list (27 KB a turn, mostly untyped key lists); the
            # registry keeps it (`ToolSpec.output_schema`) for the answer checks and find_tool's index.
            # The SDK's input schema goes without its titles (pydantic's "Model"/"add_blockArguments"
            # restate the names: 10 KB that carry nothing).
            return [t.model_copy(update={out_field: None, in_field: _untitled(getattr(t, in_field))})
                    if t.name in agent_tools.TOOLS else t for t in listed]

        async def call_tool(self, name, arguments, *args, **kwargs):
            name, arguments = agent_tools.core.resolve_alias(name, arguments)
            exposed = {t.name for t in await self.list_tools()}
            if name not in exposed:
                # Built here, never through agent_tools.call: a registered tool this server does
                # not expose (--tools compact) must not run, and only exposed names are suggested.
                answer = _hidden_tool_error(name, exposed, profiles, profile).as_dict()
            elif (refused := agent_tools.core.argument_error(name, arguments)) is not None:
                # The SDK validates before our wrapper and would blame a missing field or a shape
                # in its own words; the engine's refusal names the argument (a typo, a dictionary
                # where a list goes, a value outside a closed set), and nothing runs.
                answer = refused.as_dict()
            else:
                return await super().call_tool(name, arguments, *args, **kwargs)
            return _result(name, answer)
    return SuggestingServer


def _untitled(schema):
    """A JSON Schema without its "title" keywords; a property named "title" stays."""
    if isinstance(schema, list):
        return [_untitled(x) for x in schema]
    if not isinstance(schema, dict):
        return schema
    return {k: ({name: _untitled(sub) for name, sub in v.items()} if k in ("properties", "$defs") else _untitled(v))
            for k, v in schema.items() if not (k == "title" and isinstance(v, str))}


def _summary(name: str, answer: dict) -> str:
    """The one line of text sent beside the structured answer (D1244): a refusal's code and
    message, else the answer's short scalar fields. The answer itself is the structured content,
    sent once; a client that reads only text gets this line."""
    if isinstance(answer.get("error"), dict):
        error = answer["error"]
        line = f"{name} refused: {error.get('code')}: {error.get('message')}"
    else:
        short = [f"{k}={v}" for k, v in answer.items()
                 if isinstance(v, (bool, int, float)) or (isinstance(v, str) and len(v) <= 60)][:4]
        line = f"{name}: {', '.join(short) or 'done'}; full answer in structuredContent"
    return " ".join(line.split())[:300]


def _result(name: str, answer):
    """One tool answer as the MCP result (D1244): the answer once, as structured content, with
    a one-line text summary; a refusal ({"error": ...}) is flagged isError. An "image" key ({"mime_type", "data" base64})
    becomes image content beside the summary, so the assistant sees the picture, and is left out
    of the structured part. A finished CallToolResult, which the SDK passes through as it is."""
    from mcp.types import CallToolResult, ImageContent, TextContent
    image = answer.get("image") if isinstance(answer, dict) else None
    if isinstance(image, dict):
        answer = {k: v for k, v in answer.items() if k != "image"}
    content = [ImageContent(type="image", data=image["data"], mimeType=image["mime_type"])] if isinstance(image, dict) else []
    content.append(TextContent(type="text", text=_summary(name, answer)))
    return CallToolResult(content=content, structuredContent=answer,
                          isError=isinstance(answer.get("error"), dict))


# MCP Apps: the study control room renders inline in clients that support it. The tools stay
# registered once, by the loop in build_server; the ui _meta goes on that registration
# (Apps.tool would register a second copy) and Apps contributes the template resource and the
# capability advertised in initialize. Every study tool carries the page, so the room shows at
# every stage (and the page's buttons may call any of them); study_page_html is the page's own call.
_STUDY_UI = {name: {"resourceUri": studyapp.URI,
                    "visibility": ["app"] if name == "study_page_html" else ["model", "app"]}
             for name in agent_tools.TOOLS if name.startswith("study_")}


def _study_apps(tools):
    """The Apps extension holding the study template, or None (mcp 1.x has no
    `mcp.server.apps`; a `--tools compact` list without study_show has nothing to show)."""
    if tools is not None and "study_show" not in tools:
        return None
    try:
        from mcp.server.apps import Apps
    except ImportError:
        return None
    apps = Apps()
    apps.add_html_resource(studyapp.URI, studyapp.HTML, title="Study control room",
                           prefers_border=False)
    return apps


def _names_tool(text: str, names) -> bool:
    """Whether *text* names one of *names*: a snake_case name anywhere, a one-word name (undo,
    export) only as `name` or name( -- as a plain word it is English."""
    return any(re.search(rf"\b{n}\b" if "_" in n else rf"`{n}`|\b{n}\(", text) for n in names)


def _published_only(text: str, hidden) -> str:
    """*text* without the sentences that name a tool in *hidden* (D1217): a profile's descriptions
    point only to tools it publishes. A paragraph naming none is kept byte for byte."""
    kept = []
    for para in text.split("\n\n"):
        if _names_tool(para, hidden):
            para = " ".join(x for x in re.split(r"(?<=[.!?])\s+", " ".join(para.split()))
                            if not _names_tool(x, hidden))
        if para:
            kept.append(para)
    return "\n\n".join(kept)


def _described(spec: agent_tools.ToolSpec, hidden=()) -> str:
    """The docstring plus the per-argument one-liners. The SDK derives the
    input schema from the signature and so cannot see `agent_tools._ARG_DOCS`;
    folding them into the description is what keeps that guidance in front of
    the model. *hidden*: registered tools this server does not publish, which no
    sentence may name."""
    described = [(name, _published_only(prop["description"], hidden) if hidden else prop["description"])
                 for name, prop in spec.input_schema["properties"].items()
                 if prop.get("description")]
    described = [(name, text) for name, text in described if text]
    text = _published_only(spec.description, hidden) if hidden else spec.description
    if not described:
        return text
    lines = "\n".join(f"- {name}: {line}" for name, line in described)
    return f"{text}\n\nArguments:\n{lines}"


def _annotations(spec: agent_tools.ToolSpec):
    """MCP tool annotations for one tool, or None when the SDK has no such type."""
    try:
        from mcp.types import ToolAnnotations
    except ImportError:
        return None
    return ToolAnnotations(
        # No title: it only restated the tool name, 3 KB of every tools/list (#2206).
        # A hint at its protocol default (false for these two) is left out: bytes every session pays.
        readOnlyHint=spec.read_only or None,
        destructiveHint=False,          # every edit is one undo step away
        idempotentHint=spec.read_only or None,
        # The workspace root only -- and the network solely when the human
        # starting the server allowed it.
        openWorldHint=agent_tools.workspace().network.allow_network
        or bool(agent_tools.workspace().network.connections),
    )


# ---------------------------------------------------------------- reference text
def _blocks_reference() -> str:
    lines = ["# Block types", "",
             "`type` values accepted by add_block. Only types marked multi-output may have "
             "more than one outgoing link.", ""]
    for name in sorted(BLOCK_REGISTRY):
        spec = BLOCK_REGISTRY[name]
        doc = " ".join((spec.cls.__doc__ or "").split())
        params = ", ".join(f"{p.name}: {p.type.__name__}" + ("*" if p.required else "")
                           for p in spec.params) or "(none)"
        lines.append(f"## {name}{' (multi-output)' if spec.multi_output else ''}\n{doc}\n"
                     f"Params: {params}   (* = required)\n")
    return "\n".join(lines)


def _distributions_reference() -> str:
    lines = ["# Distributions", "",
             "Names accepted by a block's `distribution`, a link delay and a failure's "
             "uptime/downtime. Every numeric parameter also accepts an expression string.", ""]
    for name in sorted(DISTRIBUTION_REGISTRY):
        spec = DISTRIBUTION_REGISTRY[name]
        params = ", ".join(f"{p.name}={p.default!r}" for p in spec.params) or "(none)"
        lines.append(f"## {name} ({spec.category})\n{' '.join(spec.use_case.split())}\n"
                     f"Params: {params}\n")
    return "\n".join(lines)


def _expressions_reference() -> str:
    help_text = agent_tools.TOOLS["get_expression_help"].fn()
    lines = ["# Expression language", "",
             "A restricted-Python allow-list, never eval. Used by ASSIGN, DECIDE/HOLD "
             "conditions, RECORD, resource ranking and expression-valued distribution "
             "parameters.", "",
             "## Names", ""]
    lines += [f"- {n}" for n in help_text["names"]]
    lines += ["", "## Operators", "", help_text["operators"], "", "## Functions", ""]
    lines += [f"- `{f['name']}` ({f['arity']} args)" for f in help_text["functions"]]
    lines += ["", "## Examples", ""] + [f"- `{e}`" for e in help_text["examples"]]
    return "\n".join(lines)


# ---------------------------------------------------------------- prompts
_BUILD_PROMPT = """\
You are building a discrete-event simulation model from a description.

Work in this order:

1. Read the description for: what ARRIVES (and how often), what HAPPENS to it
   (in what order, taking how long), what it COMPETES for (staff, machines,
   space), and what LEAVES.
2. Call get_model_format once: the file's shape, every block type with its
   parameters, the distributions' parameter names, the expression functions.
3. write_model with the WHOLE model file: one CREATE, the processing blocks
   (PROCESS is seize-delay-release in one block -- prefer it), DISPOSE at the
   end; a resource for everything that is competed for, named in each
   processing block's resource_name; the links in flow order (a DECIDE's links
   are its branches in order: branch 0 matches probs[0]/conditions[0]); and
   simulation.time_limit unless the model drains on its own. Set a warm-up for
   a steady-state question.
4. The answer lists every problem with its JSON path and a hint: fix them all
   in ONE more write_model. Warnings (W_ codes) are advisory but usually worth
   reading.
5. run_model, then check_model_opens: the model is done only when it passes.
6. save_model.

Rules of thumb: interarrival times are Exponential unless the description says
otherwise; service times are rarely Normal (it can go negative -- use Lognormal,
Gamma or BoundedNormal); a "rate" parameter is per base time unit, so state the
unit in set_simulation_settings and keep every duration consistent with it.

The description to model:

{description}
"""

_ANALYSE_PROMPT = """\
You are reading simulation results for a model in the workspace.

1. run_model (or get_kpi_table if it has already run). Read the digest, not the
   raw frames.
2. Every mean comes with `ci_half_width`: the half-width of its 95% confidence
   interval over replications. Quote both. A half-width that is a large
   fraction of the mean means the answer is not yet precise -- run more
   replications, or call run_to_precision with a target.
3. With one replication there is no interval at all (null). Never present a
   single-replication number as an answer.
4. Look for the bottleneck: the resource with high utilization AND a long
   queue. Utilization alone is not a bottleneck, and a queue alone may just be
   a burst.
5. Check the model was in steady state: if no warm-up was set and the question
   is a steady-state one, call suggest_warmup and re-run.
6. To compare options, do NOT eyeball two runs -- create scenarios with
   upsert_scenario and call run_scenarios. It reports the DIFFERENCE with its
   own interval and a significance verdict under common random numbers. "Not
   significant" means "not distinguishable at this replication count", not "no
   difference".
7. To find a best setting rather than compare a handful, use optimize with a
   replication budget.

The question to answer: {question}
"""

# The tools each prompt names (D1990): a prompt is registered only where they are all published, so a
# profile is never told to call a tool it hides (tests/test_mcp_profiles.py derives these from the texts).
_BUILD_PROMPT_TOOLS = frozenset({"get_model_format", "write_model", "run_model", "check_model_opens",
                                 "save_model", "set_simulation_settings"})
_ANALYSE_PROMPT_TOOLS = frozenset({"run_model", "get_kpi_table", "run_to_precision", "suggest_warmup",
                                   "upsert_scenario", "run_scenarios", "optimize"})


# ---------------------------------------------------------------- server
def build_server(root: str | Path | None = None, network=None, twin=None, *,
                 twin_dir=None, name: str = "naga", instructions=instructions_for,
                 tools=None, room: bool = False, profiles=None):
    """Build the MCP server with every tool, resource and prompt registered.

    *network* is the `netguard.NetworkPolicy` the human passed at start-up; with
    none, no tool reaches the network, and no tool argument can change that.
    *twin* is the twin session they configured, on the same rule: with none,
    every twin tool refuses; *twin_dir* is the result directory of a twin they
    started, which two tools read. *name* and *instructions* are what the server
    tells a client about itself; *instructions* may also be a function of the published tools
    (default `instructions_for`, D1217). *tools* limits the published tools to those names
    (COMPACT_TOOLS for `--tools compact`); None publishes every one. *profiles* is the mapping
    the person chose *tools* from (default PROFILES), named when a hidden tool is refused. *room* starts the live control
    room (`nagasim.studyroom`) in a thread of this process, sharing the tool lock, so every study
    answer carries its address; like the network, it is the caller's flag, never a tool argument.

    A caller that serves the result itself, not through `serve`, must call
    `agent_tools.drop_python_consent()` first, as `serve` does (D186).

    Raises MCPUnavailable when the SDK is not installed.
    """
    server_class = _server_class()
    Context = _context_class()
    agent_tools.use_workspace(agent_tools.Workspace(root, network=network, twin=twin,
                                                    twin_dir=twin_dir))
    if room:
        from nagasim import studyroom
        if studyroom.ACTIVE is None:
            provider, key = studyroom.provider_from_env()
            studyroom.Room(agent_tools.workspace().root, _TOOL_LOCK, provider=provider, key=key).start()
    discover.exposed = None if tools is None else frozenset(tools)    # find_tool must not name a hidden tool
    apps = _study_apps(tools)
    extra = {"extensions": [apps]} if apps else {}
    profiles = PROFILES if profiles is None else profiles
    profile = next((p for p, t in profiles.items() if tools is not None and t == frozenset(tools)), None)
    text = instructions(None if tools is None else frozenset(tools)) if callable(instructions) else instructions
    server = _suggesting(server_class, profiles, profile)(name, version=__version__, instructions=text,
                                                      # The CLI logs warnings and above (#1894); the SDK's default INFO
                                                      # wrote 80 stderr lines for one 10-replication step.
                                                      log_level="WARNING", **extra)
    hidden = () if tools is None else set(agent_tools.TOOLS) - set(tools)

    # The SDK runs a sync tool on a worker thread and serves requests concurrently, while
    # the workspace is one mutable object (a debug run is a live engine session): calls are
    # serialised here, at the one place every MCP call passes.
    def serialised(fn):
        @functools.wraps(fn)        # the SDK reads the signature, hints and docstring off it
        def locked(*args, ctx=None, **kwargs):
            # `ctx` is the SDK's request context, injected by annotation (below); it is not a tool argument.
            with _TOOL_LOCK, agent_tools.core.reporting(_progress_sink(ctx) if ctx else None):
                return _result(fn.__name__, fn(*args, **kwargs))
        # The SDK finds the context parameter by its annotation; a new dict, so fn's own are untouched.
        locked.__annotations__ = {**fn.__annotations__, "ctx": Context}
        return locked

    for spec in agent_tools.TOOLS.values():
        if tools is not None and spec.name not in tools:
            continue
        meta = {"ui": _STUDY_UI[spec.name]} if apps and spec.name in _STUDY_UI else None
        # structured_output=False: the SDK derives no schema of its own (mcp 1.x would publish a
        # generic one and send each answer twice); list_tools publishes none (D1991).
        server.add_tool(serialised(spec.fn), name=spec.name, description=_described(spec, hidden),
                        annotations=_annotations(spec), structured_output=False,
                        **({"meta": meta} if meta else {}))

    @server.resource("naga://reference/blocks", mime_type="text/markdown",
                     description="Every block type with its parameters.")
    def blocks_resource() -> str:
        return _blocks_reference()

    @server.resource("naga://reference/distributions", mime_type="text/markdown",
                     description="Every distribution with its parameters and when to use it.")
    def distributions_resource() -> str:
        return _distributions_reference()

    @server.resource("naga://reference/expressions", mime_type="text/markdown",
                     description="The safe expression language: names, operators, functions.")
    def expressions_resource() -> str:
        return _expressions_reference()

    @server.resource("naga://reference/schema", mime_type="application/json",
                     description="JSON Schema (draft 2020-12) of the model file format.")
    def schema_resource() -> str:
        from nagasim.modelschema import build_json_schema
        return json.dumps(build_json_schema(), indent=2)

    @server.resource("naga://examples/{name}", mime_type="application/json",
                     description="A bundled example model, by file stem "
                                 "(e.g. single_server, job_shop_jackson).")
    def example_resource(name: str) -> str:
        return examples.path(Path(name).stem).read_text(encoding="utf-8")

    @server.resource("naga://guide/study", mime_type="text/markdown",
                     description="The simulation study guide: protocol, record shapes, KPI names, "
                                 "scenarios, the tools (the run_simulation_study prompt's text).")
    def study_guide_resource() -> str:
        return re.sub(r"\A---\n.*?\n---\n", "", study.skill_text(), count=1, flags=re.S)

    if tools is None or _BUILD_PROMPT_TOOLS <= set(tools):
        @server.prompt(name="build_model_from_description",
                       description="Turn a plain-English process description into a validated model.")
        def build_model_from_description(description: str) -> str:
            return _BUILD_PROMPT.format(description=description)

    if tools is None or _ANALYSE_PROMPT_TOOLS <= set(tools):
        @server.prompt(name="analyse_results",
                       description="Read a model's KPIs correctly: confidence intervals, "
                                   "bottlenecks, warm-up and scenario comparison.")
        def analyse_results(question: str = "What do these results say?") -> str:
            return _ANALYSE_PROMPT.format(question=question)

    @server.prompt(name="run_simulation_study",
                   description="Run a simulation study for a decision: the interview, the "
                               "model, the checks and the honest report.")
    def run_simulation_study(question: str = "") -> str:
        body = re.sub(r"\A---\n.*?\n---\n", "", study.skill_text(), count=1, flags=re.S)
        return body + (f"\nThe person's question: {question}\n" if question else "")

    @server.prompt(name="study_interview",
                   description="How to interview the person before a study: what to ask and "
                               "what to find out yourself.")
    def study_interview() -> str:
        return study.skill_text("references/interview.md")

    return server


def add_arguments(parser, profiles=None) -> None:
    parser.add_argument("--root", default=".",
                        help="workspace root: the only directory models may be read from or "
                             "written to (default: the current directory)")
    netguard.add_arguments(parser)
    parser.add_argument("--tools", choices=("all", *(profiles or PROFILES)), default=DEFAULT_PROFILE,
                        help="study (default): a decision study and the tools to build, run and "
                             "compare its model; all: every tool; compact: only what building, "
                             "running and saving a model needs (get_model_format, write_model, "
                             "run_model, ...); build, run, twin: the tools of that situation. A "
                             "smaller list costs a client fewer tool descriptions on every turn")
    parser.add_argument("--room", action="store_true",
                        help="also serve the live control room of the studies on 127.0.0.1 (a random "
                             "port and token); every study answer then carries its address")
    parser.add_argument("--tool-picker", dest="tool_picker", choices=("gte", "haiku"), default=None,
                        help="re-rank find_tool's answers (off by default). gte: a small local model, "
                             "needs nagasim[picker], and the first use downloads the weights from "
                             "Hugging Face. haiku: hosted Claude Haiku, needs nagasim[assistant] and "
                             "ANTHROPIC_API_KEY; each find_tool query and the tool catalogue go to "
                             "Anthropic. find_tool then says to try its first three in order")
    parser.add_argument("--tool-picker-backup", dest="tool_picker_backup", default=None, metavar="PATH",
                        help="with --tool-picker haiku: a local sentence-transformers CrossEncoder folder "
                             "(or Hugging Face id) that ranks every tool when Haiku cannot "
                             "answer (no network, timeout, API error, or no key at startup)")
    parser.add_argument("--twin", dest="twin_dir", default=None, metavar="DIR",
                        help="the result directory of a twin you started (naga twin run "
                             "--out DIR): three read-only tools then answer from it. No tool "
                             "can start a twin or choose this directory")


def serve(args, *, twin=None, name: str = "naga", instructions=instructions_for,
          profiles=None) -> int:
    agent_tools.drop_python_consent()       # D186: before anything can run, in this process and its workers
    from nagasim import toolpicker
    from nagasim.agent_tools import discover
    backup = getattr(args, "tool_picker_backup", None)
    if backup and getattr(args, "tool_picker", None) != "haiku":
        print("--tool-picker-backup needs --tool-picker haiku.")
        return 1
    try:
        if getattr(args, "tool_picker", None):      # D671: the caller's choice, loaded once, after the handshake (#746)
            discover.use_picker_soon(args.tool_picker, backup)
        else:
            discover.use_picker(None)
    except toolpicker.PickerUnavailable as exc:
        print(str(exc))
        return 1
    try:
        server = build_server(args.root, network=netguard.policy_from_args(args), twin=twin,
                              twin_dir=getattr(args, "twin_dir", None),
                              name=name, instructions=instructions,
                              tools=(profiles or PROFILES).get(getattr(args, "tools", DEFAULT_PROFILE)),
                              room=getattr(args, "room", False), profiles=profiles or PROFILES)
    except MCPUnavailable as exc:
        print(str(exc))     # stdout is the transport only once the server runs
        return 1
    server.run()
    return 0


def main(argv=None) -> int:
    """`naga mcp [--root DIR] [--allow-network ...]`: every permission is decided here, by the
    person starting the server, and none of them is reachable from a tool argument."""
    parser = argparse.ArgumentParser(
        prog="naga mcp",
        description="Run the MCP server over stdio. File access is confined to --root, and "
                    "network access is off unless you allow it here.")
    add_arguments(parser)
    return serve(parser.parse_args(argv))
