"""Provenance `meta` objects (D1560): where a model part's values come from.

An optional `meta` on a block (a submodel definition's too), a resource, a schedule, a table, a
failure, a distribution object (a failure's uptime/downtime, a link delay) and the model's top
level: `{"status": "data"|"uncertain"|"assumed", "source": str, "note": str}`, extra string
keys kept. A run never reads it, the document keeps it as written, and a bad one is one
W_META warning, never an error, so a file a tool wrote with a faulty `meta` still runs. The trust
card counts the statuses (`marks`, D2111) and shows only the counts, never a source or a note.
`meta` is data only: no key names a path or a URL that anything reads.
"""
from __future__ import annotations

import copy
import json

__all__ = ["STATUSES", "EDITED_KEY", "EDITED_VALUE", "MAX_CHARS", "HOVER_CHARS", "SECTIONS", "fault", "hover_lines", "holders",
           "parts", "marks", "stripped"]

STATUSES = ("data", "uncertain", "assumed")
# The mark the editor sets on a part a person changed by hand (product/ui/handedit.py).
EDITED_KEY, EDITED_VALUE = "edited", "by hand"
MAX_CHARS = 2000
HOVER_CHARS = 120       # a plain-text tooltip does not wrap: a longer line is cut with "..."

# The record sections whose records may carry a `meta`, with the word that names one.
SECTIONS = (("resources", "resource"), ("schedules", "schedule"), ("tables", "table"),
            ("failures", "failure"))


def fault(meta) -> tuple[str, dict] | None:
    """`(case, fields)` of the first thing wrong with *meta*, or None when it is valid.

    Cases: "object" (not a JSON object), "value" (a value that is not text; `key` names it),
    "status" (a status outside STATUSES), "size" (the compact JSON text over MAX_CHARS)."""
    if not isinstance(meta, dict):
        return "object", {}
    for key, value in meta.items():
        if not isinstance(value, str):
            return "value", {"key": str(key)[:40]}
    if "status" in meta and meta["status"] not in STATUSES:
        return "status", {}
    # Characters, not bytes or escapes: the compact JSON text of the whole object (keys too),
    # the one count a person can check with any JSON tool.
    size = len(json.dumps(meta, separators=(",", ":"), ensure_ascii=False))
    if size > MAX_CHARS:
        return "size", {"size": size}
    return None


def _cut(line: str) -> str:
    return line if len(line) <= HOVER_CHARS else line[:HOVER_CHARS - 3] + "..."


def hover_lines(meta) -> list[str]:
    """The editor's hover lines for *meta*: "Source: <source>; <status>", then the note when it
    has one, each cut at HOVER_CHARS; [] for none, one that is not an object or is over
    MAX_CHARS, or one with none of the three. Any other fault (W_META says it) hides only what it
    touches: a value that is not text is left out, an unknown status is shown as written."""
    found = fault(meta) if meta is not None else ("object", {})
    if found is not None and found[0] in ("object", "size"):
        return []
    source, status, note = (meta.get(k) for k in ("source", "status", "note"))
    source, status, note = (v.strip() if isinstance(v, str) else "" for v in (source, status, note))
    lines = []
    if source or status:
        head = f"Source: {source or 'not given'}" + (f"; {status}" if status else "")
        lines.append(head + (f", edited {EDITED_VALUE}" if meta.get(EDITED_KEY) == EDITED_VALUE else ""))
    if note:
        lines.append(note)
    return [_cut(" ".join(line.split())) for line in lines]


def holders(layout: dict):
    """`(holder, at, where, block)` for every dict of *layout* that holds a `meta` key, in the
    places the schema gives one: the top level, blocks and link delays (submodel definitions'
    too), the records of SECTIONS and a failure's uptime and downtime. *at* is the holder's JSON
    pointer, *where* names it for a person, *block* is a top-level block's name. The layout as
    saved: a flattened instance is not walked again."""
    if "meta" in layout:
        yield layout, "", "the model", None
    for found in parts(layout):
        if "meta" in found[0]:
            yield found


def parts(layout: dict):
    """`(part, at, where, block)` for every part of *layout* that may carry a `meta`, marked or
    not: blocks and link delays (submodel definitions' too), the records of SECTIONS and a
    failure's uptime and downtime; `holders` keeps those that carry one, plus the top level."""
    scopes = [("", "", layout.get("blocks"), layout.get("links"))] + [
        (f"/submodels/{name}", f"submodel {name} ", d.get("blocks"), d.get("links"))
        for name, d in (layout.get("submodels") or {}).items() if isinstance(d, dict)]
    for at, prefix, blocks, links in scopes:
        for i, block in enumerate(blocks if isinstance(blocks, list) else ()):
            if isinstance(block, dict):
                name = block.get("name")
                yield block, f"{at}/blocks/{i}", f"{prefix}block {name}", None if at else name
        for i, link in enumerate(links if isinstance(links, list) else ()):
            delay = link.get("delay") if isinstance(link, dict) else None
            if isinstance(delay, dict):
                yield (delay, f"{at}/links/{i}/delay",
                       f"{prefix}link {link.get('source')} -> {link.get('target')} delay", None)
    for section, word in SECTIONS:
        records = layout.get(section)
        for i, rec in enumerate(records if isinstance(records, list) else ()):
            if not isinstance(rec, dict):
                continue
            yield rec, f"/{section}/{i}", f"{word} {rec.get('name')}", None
            for side in ("uptime", "downtime") if section == "failures" else ():
                dist = rec.get(side)
                if isinstance(dist, dict):
                    yield dist, f"/{section}/{i}/{side}", f"failure {rec.get('name')} {side}", None


def marks(layout: dict) -> dict[str, int]:
    """{"data", "uncertain", "assumed", "unmarked"}: how many of the model's `parts` carry each
    status, and how many carry none (no `meta`, or one without a valid status), D2111. Fleets,
    levels and other sections cannot carry a mark, so they are not counted."""
    out = dict.fromkeys((*STATUSES, "unmarked"), 0)
    for part, *_rest in parts(layout):
        meta = part.get("meta")
        status = meta.get("status") if isinstance(meta, dict) else None
        out[status if status in STATUSES else "unmarked"] += 1
    return out


def stripped(layout: dict) -> dict:
    """A copy of *layout* with every `meta` key removed, at any depth: what a page handed to
    other people ships (D1560, ruling M3: a source may name a client's internal system). Wider
    than `holders` (final review M4): a `meta` the schema does not declare, on an entity type,
    a scenario or inside a block's params, is shipped by no page either. The `submodels` map is
    keyed by names, so a definition named "meta" stays."""
    def walk(value, named=False):
        if isinstance(value, dict):
            return {key: walk(item, key == "submodels") for key, item in value.items()
                    if named or key != "meta"}
        if isinstance(value, list):
            return [walk(item) for item in value]
        return copy.deepcopy(value)
    return walk(layout)
