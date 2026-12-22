"""find_tool: search the tool catalogue by intent (nagasim.toolsearch)."""
from __future__ import annotations

import logging
import threading

from nagasim import toolsearch

from . import core
from .core import TOOLS, tool

# The names an MCP server with a tools subset publishes (set by mcp_server.build_server); None = every tool.
exposed: frozenset[str] | None = None
_INDEX: tuple[int, toolsearch.Index] | None = None
# The optional re-ranking model (nagasim.toolpicker), one per process, set only by whoever starts the
# server (`naga mcp --tool-picker`, D671, D672); None = find_tool's own order, its answer unchanged.
picker = None


def tool_index(tools) -> toolsearch.Index:
    """The search index over these registered tools (`core.ToolSpec`s)."""
    return toolsearch.index([{"name": t.name, "description": t.description, "input_schema": t.input_schema,
                              "output_schema": t.output_schema} for t in tools])


def catalogue_index() -> toolsearch.Index:
    """The index over every registered tool, rebuilt when the registry's size changes (a product adds tools)."""
    global _INDEX
    if _INDEX is None or _INDEX[0] != len(TOOLS):
        _INDEX = (len(TOOLS), tool_index(TOOLS.values()))
    return _INDEX[1]


@tool(read_only=True, returns={"tools": list})
def find_tool(query: str, limit: int = 5) -> dict:
    """Find the tools that fit what you want to do, by a few words or a tool name you guessed
    ("validate against a formula", "make slides", "run_study"). Answers {"tools": [{name, score,
    summary, args}]}, best first, `args` being the required arguments. Use it when no tool in your list is obviously right."""
    # #1798: the session's own list (the dock's offer) first, else what the MCP server publishes.
    choices = core._OFFERED.get() or exposed
    tools = toolsearch.search(catalogue_index(), query, limit=max(1, min(int(limit), 20)), choices=choices, rerank=picker)
    answer = {"tools": tools}
    if editor := _editor_route(query):
        answer["editor"] = editor
    if picker is None:
        return answer
    from nagasim.toolpicker import GUIDANCE
    return {**answer, "guidance": GUIDANCE}


# D2139: what only the product does, by the words a query about it uses (stemmed as the search
# stems them), so a session without a screen hears where it is instead of nothing.
_EDITOR_ROUTES = (
    (("play", "game", "slider"),
     "Live controls during a run: Run > Run Live in Naga Studio, a desktop editor built on Naga."),
    (("3d", "camera", "follow"),
     "Agents and the model in 3D: the 3D view of Naga Studio, a desktop editor built on Naga; "
     "its Follow button, also on a 3D page, "
     "rides behind a vehicle, an agent or an item."),
)


def _editor_route(query: str) -> list[str]:
    words = set(toolsearch.tokens(query))
    return [text for keys, text in _EDITOR_ROUTES if words & {toolsearch.tokens(k)[0] for k in keys}]


def use_picker(name: str | None, backup: str | None = None) -> None:
    """Load the picker `name` ("gte" or "haiku") for this process, or turn it off with None. Raises
    toolpicker.PickerUnavailable at once, so a missing package stops the server at startup.
    `backup` is the offline CrossEncoder of D673; with name None it runs alone."""
    global picker
    if name is None and not backup:
        picker = None
        return
    from nagasim import toolpicker
    docs = {t.name: toolpicker.document({"name": t.name, "description": t.description, "input_schema": t.input_schema})
            for t in TOOLS.values()}
    picker = toolpicker.load(name, lambda n: docs.get(n, n), backup)


def use_picker_soon(name: str, backup: str | None = None) -> threading.Thread:
    """`use_picker` for a server that must answer its client at once (#746): the quick checks run
    now and raise PickerUnavailable; the model loads in a daemon thread, and until it is ready
    find_tool answers in its own order. A load that fails there is logged and leaves it off."""
    from nagasim import toolpicker
    if backup:
        toolpicker.check_backup()
    try:
        toolpicker.check(name)
    except toolpicker.PickerUnavailable as exc:
        if not backup:
            raise
        logging.getLogger(__name__).warning("%s; running with the offline backup alone", exc)
        name = None

    def load():
        try:
            use_picker(name, backup)
        except Exception as exc:    # the server keeps serving; find_tool's own order is a valid answer
            logging.getLogger(__name__).warning("tool picker %s not loaded: %s", name, type(exc).__name__)

    thread = threading.Thread(target=load, name="tool-picker", daemon=True)
    thread.start()
    return thread
