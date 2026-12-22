"""W_ATTRIBUTE_UNKNOWN (#2502, D2261): a block's expression that reads `entity.<name>` when nothing
in the model gives an entity that attribute, so the run would stop at the first entity to reach it.

The check would rather miss a fault than report one that is not there. It counts as given every
attribute an ASSIGN, a CREATE, a sequence, an order, an initial state or a block's own parameter
names, wherever it stands in the model, and it looks only at reads every evaluation makes. A model
with code or data of its own that may set attributes (item code, LOGIC, a plugin's block, orders
or bindings read from outside) is not checked."""
from __future__ import annotations

import re

from nagasim.core.block_registry import BLOCK_REGISTRY
from nagasim.core.expressions import ExpressionError, compile_expression
from nagasim.core.problems import Problem, problem
from nagasim.core.sim_classes import Entity
from nagasim.core.suggest import did_you_mean

__all__ = ["attribute_problems"]

_NAME = re.compile(r"[A-Za-z_]\w*\Z")
_TARGET = re.compile(r"entity\.([A-Za-z_]\w*)\Z")
_READ = re.compile(r"\bentity\.[A-Za-z_]")
# What every entity has, and what the engine itself puts on one that passed the block that does so.
_OWN = frozenset(n for n in (*dir(Entity), *vars(Entity(0))) if not n.startswith("_"))
_ENGINE = frozenset({
    "initial", "agent", "finished", "left_reason",                      # any block
    "sequence", "step", "station", "order_id", "due_date", "priority", "plan",   # orders, routing
    "charged_kwh", "charge_full", "charge_time",                        # CHARGE
    "lot_type", "area", "variant", "lot_size", "lot_time"})             # LOT_DISPATCH
# Sections whose every key and name may become an attribute.
_GIVING = ("orders", "sequences", "initial_state")


def attribute_problems(flat: dict) -> list[Problem]:
    """One warning per block and attribute, on a flattened layout with no error."""
    blocks = [b for b in flat.get("blocks") or [] if isinstance(b, dict)]
    if _set_elsewhere(flat, blocks):
        return []
    reads = [(i, b, path, text) for i, b in enumerate(blocks)
             for path, text in _strings(b.get("params"), f"/blocks/{i}/params") if _READ.search(text)]
    if not reads:
        return []
    known = _OWN | _ENGINE | _given(flat, blocks)
    found, said = [], set()
    for i, block, path, text in reads:
        if path.endswith("/target"):
            continue
        try:
            missing = compile_expression(text).entity_reads - known
        except ExpressionError:         # not an expression, or the block's own problem
            continue
        for name in sorted(missing):
            if (i, name) in said:
                continue
            said.add((i, name))
            near = did_you_mean(name, known)
            found.append(problem(
                "W_ATTRIBUTE_UNKNOWN", f"{block.get('name')}: {text}: nothing in the model gives an "
                f"entity the attribute '{name}', so the run stops when one gets here", path,
                block=block.get("name"),
                hint=(near + " Or set" if near else "set") + f" entity.{name} in an ASSIGN before this block",
                fields={"case": "read", "name": name}))
    return found


def _set_elsewhere(flat: dict, blocks: list) -> bool:
    if flat.get("item_code") or flat.get("data_bindings"):
        return True
    for block in blocks:
        kind = str(block.get("type", "")).upper()
        cls = BLOCK_REGISTRY.get(kind)
        if kind == "LOGIC" or cls is None or not cls.__module__.startswith("nagasim."):
            return True
    return False


def _given(flat: dict, blocks: list) -> set:
    names: set = set()
    for section in _GIVING:
        _all_names(flat.get(section), names)
    for block in blocks:
        params = block.get("params") or {}
        if str(block.get("type", "")).upper() == "CREATE":
            _all_names(params, names)
        for _path, text in _strings(params, ""):
            target = _TARGET.match(text) if _path.endswith("/target") else None
            if target:
                names.add(target.group(1))
            elif _NAME.match(text):     # a parameter that names an attribute (`phase_attribute`)
                names.add(text)
    for entry in flat.get("agent_types") or []:       # an agent's `enter` gives attributes
        _all_names(entry, names)
    return names


def _all_names(value, names: set) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            names.add(str(key))
            _all_names(item, names)
    elif isinstance(value, list):
        for item in value:
            _all_names(item, names)
    elif isinstance(value, str) and _NAME.match(value):
        names.add(value)


def _strings(value, path: str):
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(item, f"{path}/{key}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from _strings(item, f"{path}/{i}")
