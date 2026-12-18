"""Reference tools (block types, distributions, the expression language) and model
validation (the engine half of the former docs tools).
"""
from __future__ import annotations

from nagasim.core import schema as schema_mod
from nagasim.core.block_registry import BLOCK_REGISTRY
from nagasim.core.distributions import DISTRIBUTION_REGISTRY, get_available_distributions
from nagasim.core.expressions import FUNCTION_NOTES, FUNCTIONS, RESERVED_NAMES

from .core import (MAX_PROBLEMS, ToolError, document_args, _first_sentence, _problem_dicts,
                   _tell, logic_problems, tool, workspace)

# ============================================================ reference tools
document_args("list_distributions",
               block_type="Optional block type (e.g. \"CREATE\", \"DELAY\") to list only the "
                          "distributions offered for it; omit for the whole catalogue.")


@tool(read_only=True, returns={"distributions": list})
def list_distributions(block_type: str | None = None) -> dict:
    """List the distribution names available for a duration or a random draw.

    Pass `block_type` (CREATE, DELAY, PROCESS, ...) to get only the ones that
    block is usually given; omit it for everything, including plugin entries.
    The names are what goes in a block's `distribution` param, a link delay, or
    a failure's uptime/downtime.

    `summary` is one plain sentence on when to use it. get_model_format(distributions=[...]) gives
    each parameter's meaning.
    """
    names = get_available_distributions(block_type) if block_type else sorted(DISTRIBUTION_REGISTRY)
    out = []
    for name in names:
        spec = DISTRIBUTION_REGISTRY.get(name)
        if spec is None:
            continue
        out.append({"name": name, "summary": _first_sentence(spec.use_case),
                    "category": spec.category, "arrival": spec.arrival,
                    "delay": spec.delay, "params": [p.name for p in spec.params]})
    return {"distributions": out}


@tool(read_only=True, returns={
    "names": list, "operators": str, "functions": list, "reserved": list, "examples": list})
def get_expression_help() -> dict:
    """Explain the expression language used by ASSIGN, DECIDE/HOLD conditions,
    RECORD, ranking expressions and expression-valued distribution parameters.

    Read this before writing any expression: it is a restricted-Python subset
    (an AST allow-list, never eval), so anything not listed here is refused at
    validation time rather than at run time.
    """
    functions = []
    for fname in sorted(FUNCTIONS):
        _, _, low, high = FUNCTIONS[fname]
        functions.append({"name": fname,
                          "arity": str(low) if high == low else f"{low}..{'n' if high is None else high}",
                          **({"note": _first_sentence(FUNCTION_NOTES[fname].split(";")[0], 90)}
                             if fname in FUNCTION_NOTES else {})})
    return {
        "names": ["entity.<attribute>", "now", "TNOW", "true", "false",
                  "any declared model variable", "a submodel parameter inside a definition",
                  "a param that is NOT an expression (a record name, an integer, a choice) takes "
                  "a submodel parameter as {\"$arg\": \"<parameter>\"} instead"],
        "operators": "+ - * / // % **, unary + - not, and/or, comparisons, in/not in against a "
                     "tuple or list literal, a if c else b, tuple and list literals",
        "functions": functions,
        "reserved": sorted(RESERVED_NAMES),
        "examples": ["entity.priority * 2", "NQ('Server') > 5", "EXPO(1.5)",
                     "DISC(0.3, 1, 0.7, 2)", "now - entity.start_time"],
    }


@tool(read_only=True, logged=True, returns={
    "model": str, "ok": bool, "errors": int, "warnings": int, "requires_run_length": bool,
    "problems": list, "truncated": float})
def validate_model(model: str) -> dict:
    """Validate a model file (is it valid?) and return every problem with a stable code, a
    JSON-pointer path, and a hint saying how to fix it.

    Call this after each batch of edits and ALWAYS before running. Errors stop a
    run; warnings (code prefix W_) do not, but usually point at a modelling
    mistake. `requires_run_length` tells you whether the model can drain on its
    own -- if it is true and the run length is 0, a run will be refused. "log": what
    validating logged.
    """
    doc = workspace().document(model)
    layout = doc.to_layout()
    problems = schema_mod.validate_model_structured(layout) + logic_problems(layout)
    errors = [p for p in problems if p.severity == "error"]
    return {"model": model, "ok": not errors, "errors": len(errors),
            "warnings": len(problems) - len(errors),
            "requires_run_length": schema_mod.requires_run_length(layout),
            "truncated": max(0, len(problems) - MAX_PROBLEMS),
            "problems": _tell(doc, _problem_dicts(problems))}
