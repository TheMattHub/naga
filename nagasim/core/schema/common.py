"""Helpers shared by the validators of the schema package: link pairs, the
expression check every section reuses, and the distribution/time-unit checks
of a duration spec."""
from __future__ import annotations

import ast
import math
import re

from nagasim.core import agents, sd
from nagasim.core.distribution_spec import value_problems
from nagasim.core.distributions import (DISTRIBUTION_REGISTRY, distribution_mean,
                                        distribution_needs_finite_mean,
                                        get_available_distributions)
from nagasim.core.expressions import (SD_MACROS, SD_VALUE_MACROS, ExpressionError,
                                      compile_expression, literal_problems)
from nagasim.core.problems import problem
from nagasim.core.suggest import did_you_mean


def _known_distributions() -> set[str]:
    """get_available_distributions() with no block_type returns the union of
    every catalogue list -- every registered distribution name, built-in or
    plugin (ROADMAP 2.4 A/B). Computed fresh on each call, not cached at
    import time, so a distribution a plugin registers after this module
    loads is recognized as soon as nagasim.plugins.load_plugins() runs."""
    return set(get_available_distributions())


def _link_pairs(layout: dict) -> list[tuple[str, str]]:
    """Every link as (source, target): accepts both the v7 `[src, tgt]` pair
    and the v8 `{"source", "target", ...}` object, so a caller need not migrate
    a hand-built layout first (many tests exercise validate_* directly)."""
    pairs = []
    for link in layout.get("links", []):
        if isinstance(link, dict):
            pairs.append((link.get("source"), link.get("target")))
        else:
            pairs.append((link[0], link[1]))
    return pairs


def _dist_hint() -> str:
    return f"use one of: {', '.join(sorted(_known_distributions()))}"


def _rising_edges(value) -> bool:
    return (isinstance(value, (list, tuple)) and len(value) >= 2
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                    for v in value)
            and all(a < b for a, b in zip(value, value[1:])))


def _check_dist_param_keys(problems: list, dist, dist_params, label: str, path: str,
                           block: str | None = None) -> None:
    """#422: a sampler reads only the parameters its distribution declares, so any other
    key is silently ignored (Exponential {"mean": 4} ran at the default rate 1). Shared by
    the block loop, `_validate_failures` and `_validate_link_delays`; an unknown or
    misshapen distribution is reported elsewhere."""
    spec = DISTRIBUTION_REGISTRY.get(dist) if isinstance(dist, str) else None
    if spec is None or not isinstance(dist_params, dict):
        return
    declared = [p.name for p in spec.params]
    for key in dist_params:
        if key not in declared:
            said = did_you_mean(key, declared)
            hint = (f"{said} " if said else "") + f"{dist} takes: {', '.join(declared) or '(no parameters)'}"
            if key == "mean" and "rate" in declared:
                hint += "; a rate is 1 / the mean"
            problems.append(problem("E_DIST_PARAM_UNKNOWN",
                                    f"{label}: {dist} takes no parameter '{key}'",
                                    f"{path}/{key}", block=block, hint=hint,
                                    fields={"case": "unknown", "label": label, "dist": dist, "key": key}))
    # #1723: a choice outside its list, or a jitter that is negative or not a number, stopped
    # the run (or, for NaN, put every arrival at t = 0); refused here, before any run.
    for param in spec.params:
        value = dist_params.get(param.name)
        if value is None or isinstance(value, str) and param.kind != "choice":
            continue        # absent, or an expression resolved at run time
        if param.kind == "choice" and value not in (param.choices or ()):
            bad = f"'{value}' is not one of {', '.join(param.choices or ())}"
        elif param.name == "quantiles" and not _rising_edges(value):
            bad = f"quantiles must be 2 or more numbers that rise; got {value!r}"
        elif param.name == "jitter" and not (isinstance(value, (int, float)) and math.isfinite(value)
                                             and value >= 0):
            bad = f"jitter must be a number, 0 or more; got {value!r}"
        else:
            continue
        problems.append(problem("E_DIST_PARAM_VALUE", f"{label}: {dist} {param.name}: {bad}",
                                f"{path}/{param.name}", block=block, hint=param.hint,
                                fields={"case": "setting", "label": label, "dist": dist, "param": param.name}))
    # D1562: `quantiles` wins over `values`/`probs`; typed beside the default pair it is the
    # form chosen, beside other values the run silently drops what a person last typed.
    if dist_params.get("quantiles") is not None:
        defaults = {p.name: p.default for p in spec.params}
        if any(key in dist_params and dist_params[key] != defaults.get(key) for key in ("values", "probs")):
            problems.append(problem("W_EMPIRICAL_CONTINUOUS",
                                    f"{label}: {dist} quantiles is used; values and probs are ignored",
                                    path, block=block, hint="remove values and probs, or remove quantiles",
                                    fields={"case": "both", "label": label}))
    # #1766 (D1221): the registry's bounds, the same the Properties field reads; a negative
    # or zero rate, or a field left empty, died at run time with a bare library message.
    hints = {p.name: p.hint for p in spec.params}
    said = {p.path for p in problems}
    for name, bad in value_problems(spec, dist_params):
        if f"{path}/{name}" in said:
            continue        # the choice/jitter check above has named it
        problems.append(problem("E_DIST_PARAM_VALUE", f"{label}: {dist} {name} {bad}",
                                f"{path}/{name}", block=block, hint=hints.get(name),
                                fields={"case": "bound", "label": label, "dist": dist, "param": name}))


def _check_deterministic_mean(problems: list, deterministic: bool, dist, dist_params: dict,
                              label: str, path: str, block: str | None = None) -> None:
    """PHASE6 W4 P1, D119: in deterministic mode, every duration-bearing
    distribution must have a finite mean for its own params -- checked once
    here, reused by the CREATE/DELAY/SEIZE/... block loop, `_validate_failures`
    and `_validate_link_delays`. Skipped for a distribution this build does
    not know at all (E_UNKNOWN_DISTRIBUTION already covers that) or one that
    is not checked for a mean in the first place (CustomExpression,
    FixedSchedule -- `distribution_needs_finite_mean`). Also skipped when any
    param is a STRING expression (DEVLOG #196, e.g. an order's own service
    time riding along as `entity.svc`, ARCHITECTURE 5.16/5.31): this check has
    no entity/ctx scope to resolve it against, so it cannot know the mean
    ahead of time -- `StochasticDistribution.sample(..., deterministic=True)`
    resolves it per entity at run time and raises there if that instance
    truly has no finite mean."""
    if not deterministic or dist not in _known_distributions() or not distribution_needs_finite_mean(dist):
        return
    # No `mean` at all (a plugin's, #207) fails whatever the params are.
    has_mean = DISTRIBUTION_REGISTRY[dist].mean is not None
    if has_mean and any(isinstance(v, str) for v in (dist_params or {}).values()):
        return
    if not has_mean or distribution_mean(dist, dist_params or {}) is None:
        problems.append(problem(
            "E_DETERMINISTIC_NO_MEAN",
            f"{label}: {dist} has no finite mean for {dist_params!r} in deterministic mode",
            path, block=block,
            hint="use a distribution/params with a finite mean, or turn off simulation.deterministic",
            fields={"case": "mean", "label": label, "dist": dist}))


# D1378: `B1.running` written bare, the attribute access a conveyor's exposed state looks like
_EXPOSED_READ = re.compile(r"(?<![\w.\"'])(?!entity\.|self\.|sender\.)[A-Za-z_]\w*\."
                           r"(?:running|forward|state|eye\d+\.(?:count|blocked))\b")


def _check_expression(problems: list, block_name: str, text, variables: set[str],
                      path: str = "", tables: dict | None = None,
                      refs: dict | None = None, allow_self: bool = False,
                      constants: dict | None = None) -> None:
    try:
        expression = compile_expression(text, variables)
    except ExpressionError as exc:
        exposed = _EXPOSED_READ.search(str(text))
        # D1378: a belt's or transfer's exposed state has a dot, which a bare name cannot spell
        hint = (f"read an exposed conveyor state with VAR(\"{exposed.group(0)}\")" if exposed
                else "see the expression reference; names allowed are entity.<attr>, "
                     "now/TNOW, declared variables and the built-in functions")
        problems.append(problem("E_EXPRESSION", f"{block_name}: {text}: {exc}", path,
                                block=block_name, hint=hint,
                                fields={"case": "a7_syntax", "text": text}))
        return
    for message in literal_problems(text):     # D912: a DISC/TRIA that fails on every draw
        problems.append(problem("E_EXPRESSION", f"{block_name}: {text}: {message}", path,
                                block=block_name,
                                hint="DISC(v1, p1, v2, p2, ...) with probabilities that sum to 1; "
                                     "TRIA(low, mode, high) with low <= mode <= high",
                                fields={"case": "a7_draw", "text": text}))
    if not allow_self and "self" in expression.names:      # PHASE5 AB-1
        problems.append(problem("E_EXPRESSION", f"{block_name}: {text}: self.<attribute> is only "
                                f"available in an agent type's expressions", path,
                                block=block_name,
                                hint="read agents from here with COUNT/SUM/MEAN(\"population\", ...)",
                                fields={"case": "a7_self", "text": text}))
    # Inline delay shorthand and PHASE6 S2 value macros left after `sd.expand`
    # sit where no hidden record can be generated: a block, a price, a
    # TRANSFER amount.
    for name in sorted(expression.calls & (set(SD_MACROS) | set(SD_VALUE_MACROS))):
        problems.append(problem(
            "E_SD_FUNCTION_CONTEXT", f"{block_name}: {text}: {name}() cannot be used here", path,
            block=block_name,
            hint="write it in a level's initial value, a flow rate, an auxiliary or a delay "
                 "field, and read the result here with AUX() or LEVEL()/DELAY()",
            fields={"case": "context", "name": name}))
    # SUM/MEAN left after `sd.expand` (PHASE5 SD-3): not in an SD section, no
    # `[*]` to unroll over, or the agent form.
    if expression.calls & set(sd.AGGREGATES):
        for name, count in sd.leftover_aggregates(text):
            if count >= 2:
                continue        # the agent form (PHASE5 AB-1/AB-4), checked just below
            else:
                problems.append(problem(
                    "E_SUBSCRIPT_AGGREGATE", f"{block_name}: {text}: {name}(x) needs a \"[*]\" "
                    f"over a subscripted record in x, inside a level, flow, auxiliary or delay",
                    path, block=block_name,
                    hint=f"{name}(\"Population\", \"attribute\") over agents" if allow_self else
                    f"{name}(LEVEL(\"Pop[*]\")) in an auxiliary, read here with AUX()",
                    fields={"case": "star", "name": name}))
        for name in agents.bad_aggregates(text):
            problems.append(problem(
                "E_AGGREGATE_AGENTS", f"{block_name}: {text}: {name}(population, attribute[, state]) "
                f"takes literal names", path, block=block_name,
                hint=f"{name}(\"People\", \"age\"); the system-dynamics form is "
                     f"{name}(LEVEL(\"x[*]\"))",
                fields={"case": "literal", "name": name}))
    if tables is None:
        return
    # TABLE("name", ...) with a literal name (PHASE4 A1): a computed name can
    # only be checked at run time, and is left to the evaluator.
    for name, keys in expression.tables:
        if name not in tables:
            problems.append(problem(
                "E_TABLE_UNKNOWN", f"{block_name}: {text}: unknown table '{name}'", path,
                block=block_name,
                hint=f"declare it under \"tables\"; declared: "
                     f"{', '.join(sorted(tables)) or '(none)'}",
                fields={"case": "unknown", "name": name}))
        elif tables[name] != keys:
            problems.append(problem(
                "E_TABLE_KEYS",
                f"{block_name}: {text}: table '{name}' takes {tables[name]} key(s), got {keys}",
                path, block=block_name,
                hint=f"TABLE(\"{name}\", {', '.join(f'k{i + 1}' for i in range(tables[name]))})",
                fields={"case": "keys", "name": name, "need": tables[name], "got": keys}))
    # TS("name") / LEVEL("name") / FLOW("name") with a literal name (PHASE4
    # D1/D2), checked against the declared sections the same way.
    # #692: POWER(source) / TS(profile) with a bare name argument that is one of the
    # record's own string `locals` (an asset parameter) is checked like the literal.
    # Direct arguments only: folding the whole expression would flag the dead branch
    # of an IF. #693: an empty one is "not set", fine where a condition on that name
    # guards the read (a default), else a warning: the run would fail on it.
    via_local, unset = {}, []
    strings = {k: v for k, v in (constants or {}).items() if isinstance(v, str)}
    if strings and refs:
        _local_refs(ast.parse(str(text), mode="eval"), refs, strings, frozenset(),
                    via_local, unset)
    for func, name in unset:
        label = refs[func][3]
        problems.append(problem(
            "W_REF_UNSET", f"{block_name}: {text}: {func}({name}) reads '{name}', which is empty",
            path, block=block_name,
            hint=f"set {name} to the {label} " + ("whose power this draws" if func == "POWER"
                                                   else "it reads"),
            fields={"case": "empty", "func": func, "name": name}))
    for func, (declared, code, section, label) in (refs or {}).items():
        for name in (*expression.refs.get(func, ()), *via_local.get(func, ())):
            if name not in declared:
                problems.append(problem(
                    code, f"{block_name}: {text}: unknown {label} '{name}'", path,
                    block=block_name,
                    hint=f"declare it under \"{section}\"; declared: "
                         f"{', '.join(sorted(declared)) or '(none)'}",
                    fields={"case": "ref", "name": name}))
    pops = (refs or {}).get("COUNT", (None,))[0]
    if isinstance(pops, dict):
        for code, message, hint in agents.literal_problems(text, pops):
            problems.append(problem(code, f"{block_name}: {text}: {message}", path,
                                    block=block_name, hint=hint))


def _local_refs(node, refs, strings, guarded, via_local, unset) -> None:
    """Walk *node* for `func(name)` calls (#692, #693) with *name* a string local: a set
    one goes to *via_local*, an empty one to *unset* unless *guarded* holds it, the names
    an enclosing IF / `x if c else y` / `and` / `or` condition reads. The guard is by
    name: a condition on a different parameter does not silence the read."""
    def names(test):
        return guarded | {n.id for n in ast.walk(test) if isinstance(n, ast.Name)}

    if isinstance(node, ast.IfExp):
        _local_refs(node.test, refs, strings, guarded, via_local, unset)
        for branch in (node.body, node.orelse):
            _local_refs(branch, refs, strings, names(node.test), via_local, unset)
        return
    if isinstance(node, ast.BoolOp):
        seen = guarded
        for value in node.values:
            _local_refs(value, refs, strings, seen, via_local, unset)
            seen = seen | names(value)
        return
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id == "IF" and len(node.args) == 3:
            _local_refs(node.args[0], refs, strings, guarded, via_local, unset)
            for branch in node.args[1:]:
                _local_refs(branch, refs, strings, names(node.args[0]), via_local, unset)
            return
        arg = node.args[0] if node.args else None
        if node.func.id in refs and isinstance(arg, ast.Name) and arg.id in strings:
            if strings[arg.id]:
                via_local.setdefault(node.func.id, []).append(strings[arg.id])
            elif arg.id not in guarded:
                unset.append((node.func.id, arg.id))
    for child in ast.iter_child_nodes(node):
        _local_refs(child, refs, strings, guarded, via_local, unset)
