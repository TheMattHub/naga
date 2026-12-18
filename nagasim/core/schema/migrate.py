"""Schema versioning and migration (ARCHITECTURE section 7.5, DEVLOG #33, #78).

Every layout saved by the editor carries "schema_version": CURRENT_VERSION.
Older files (no version key) are migrated on load, per block, since a real-world
model file can mix generations (a block copy-pasted from an older file). A
version newer than CURRENT_VERSION is refused -- this build cannot know what it
means. The version-by-version history is the table in ARCHITECTURE section 7.5
(also rendered into site_docs/reference/schema.md by tools/gen_docs.py).
"""
from __future__ import annotations

import copy

from nagasim.core import sections
from nagasim.settings.config import LEGACY_BLOCK_W, LEGACY_BLOCK_H


CURRENT_VERSION = 34   # 30: unknown top-level keys kept, info.written_by (D1193)
# 31: conveyor path, types, item size, ports, TRANSFER (conveyor system A)
# 32: a link's one time field: transfer_time becomes the delay (conveyor A2, D1391)
# 33: a BATCH's multi-pick `picks`, `tool` and `work_height` removed (D1933)
# 34: the storage section and fleet motion crane, no migration step (D2116, D2117)


# Keys a model file may carry but must never be OBEYED (ARCHITECTURE 7.4: a
# model file is untrusted content, and permission is the caller's to give).
CONSENT_KEYS = ("allow_network",)


class ModelValidationError(ValueError):
    """Raised when a layout fails validation; carries every problem found, as
    strings (`problems`) and, where the raiser had them, as `Problem`s
    (`structured`, D913) for a caller that prints codes, paths and hints."""

    def __init__(self, problems, structured=()):
        # A bare string is accepted so the exception survives a pickle round
        # trip: pickle rebuilds it from args == (joined message,), and treating
        # that string as an iterable of problems would explode it per character
        # (ROADMAP 1.6 runs replications in a process pool).
        if isinstance(problems, str):
            problems = [problems]
        self.problems = list(problems)
        self.structured = list(structured)
        # Both lists ride through pickle in the instance __dict__, which
        # BaseException.__reduce__ carries alongside args.
        super().__init__("; ".join(self.problems) or "invalid model")


def _migrate_block_params(block: dict) -> dict:
    """Return a copy of *block* with its params converted from gen-1/gen-2 shape
    to gen-3. Detection is per-block, not per-file (ARCHITECTURE section 7.5)."""
    params = dict(block.get("params", {}))

    # gen-1 CREATE: time_between_arrivals / max_entities / attributes.e_type
    if "time_between_arrivals" in params:
        value = params.pop("time_between_arrivals")
        params["distribution"] = "Constant"
        params["dist_params"] = {"value": value}
    if "max_entities" in params:
        params["max_arrivals"] = params.pop("max_entities")
    if "attributes" in params:
        attrs = params.pop("attributes") or {}
        if "e_type" in attrs:
            params["e_type"] = attrs["e_type"]

    # gen-1 scalar delay / deletion_delay -> Constant dist_params
    for scalar_key in ("delay", "deletion_delay"):
        if scalar_key in params and not isinstance(params[scalar_key], dict):
            value = params.pop(scalar_key)
            params["distribution"] = params.get("distribution", "Constant")
            params["dist_params"] = {"value": value}

    # gen-2 distribution_params -> dist_params; drop the vestigial empty dict
    if "distribution_params" in params:
        legacy = params.pop("distribution_params")
        if legacy and "dist_params" not in params:
            params["dist_params"] = legacy

    # stray SEIZE/RELEASE 'capacity' key never belonged in block params -- but
    # BUFFER's capacity IS its one parameter (PHASE4 T5), so it stays.
    if block.get("type", "").upper() != "BUFFER":
        params.pop("capacity", None)

    # v4 -> v5: ASSIGN's free-form {attr: value} dict becomes an ordered list of
    # {target, expr}. repr() turns the stored value back into a literal the
    # expression grammar accepts (strings get their quotes back).
    if block.get("type", "").upper() == "ASSIGN" and "assignments" not in params:
        params = {"assignments": [{"target": f"entity.{key}", "expr": repr(value)}
                                  for key, value in params.items()]}

    new_block = dict(block)
    new_block["params"] = params
    return new_block


def _migrate_link(link) -> dict:
    """v7 `[src, tgt]` -> v8 `{"source": src, "target": tgt}` (ROADMAP 1.5);
    an object already in v8 shape passes through unchanged."""
    if isinstance(link, dict):
        return dict(link)
    src, tgt = link
    return {"source": src, "target": tgt}


def _migrate_link_time(link) -> None:
    """v31 -> v32 (D1391), in place: a link's `transfer_time` (+ `transfer_time_unit`) becomes
    its `delay`, a Constant in that unit; 0 means no time, so the key just goes. A link that
    also has a delay, or a time that is not a number >= 0 (A2-R7: v31 refused a negative one),
    keeps it, for validation to refuse (E_LINK_AREA, case "migrate")."""
    if not isinstance(link, dict) or "transfer_time" not in link or link.get("delay"):
        return
    value = link["transfer_time"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value >= 0:
        return
    del link["transfer_time"]
    unit = link.pop("transfer_time_unit", None)
    if value:
        link["delay"] = {"distribution": "Constant", "dist_params": {"value": value},
                         **({"time_unit": unit} if unit is not None else {})}


# v32 -> v33 (D1933): the robot BATCH's multi-pick params are gone.
_BATCH_REMOVED = ("picks", "tool", "work_height")
_REMOVED_HINT = "a PICKCELL over FLOWBELTs picks parts off a moving belt"


def _batch_removed_params(blocks, where: str, at: str, refused: list) -> None:
    """v32 -> v33 (D1933), in place: a BATCH's `picks`, `tool` and `work_height` go. A value
    that did nothing (picks 0 or 1, an empty tool, work_height 0, the defaults an editor
    wrote) is dropped; any other may have changed the run (more parts a cycle, raised slots),
    so the file is refused rather than run differently: *refused* gets one problem per block,
    at *at* (E_PARAM_UNKNOWN, its own case `removed`)."""
    from nagasim.core.problems import problem
    for i, block in enumerate(blocks if isinstance(blocks, list) else ()):
        if not isinstance(block, dict) or str(block.get("type", "")).upper() != "BATCH":
            continue
        params = block.get("params")
        if not isinstance(params, dict):
            continue
        used = [key for key in _BATCH_REMOVED if key in params and not _inert(key, params[key])]
        if used:
            name = str(block.get("name", "?"))
            refused.append(problem(
                "E_PARAM_UNKNOWN",
                f"BATCH '{name}'{where} sets {', '.join(used)}: the robot BATCH's multi-pick "
                "tool was removed in schema 33 (D1933). Model a robot that picks parts off a "
                "moving belt as a PICKCELL over FLOWBELTs, or delete these keys to load the "
                "file with one part a cycle at floor height (raise the pattern's deck_height "
                "to keep a work_height).",
                f"{at}/blocks/{i}/params/{used[0]}", block=name, hint=_REMOVED_HINT,
                fields={"case": "removed", "key": used[0]}))
            continue
        for key in _BATCH_REMOVED:
            params.pop(key, None)


def _scenario_removed_params(layout: dict, refused: list) -> None:
    """v32 -> v33 (D1933), in place: a scenario override of a BATCH's removed key (a path
    `blocks.<name>.params.<key>` or `submodels.<Definition>.blocks.<name>.params.<key>`, split
    as overrides split it) is dropped when its value did nothing and refused otherwise."""
    from nagasim.core.overrides import block_at
    from nagasim.core.problems import problem
    scenarios = layout.get("scenarios")
    for j, scenario in enumerate(scenarios if isinstance(scenarios, list) else ()):
        if not isinstance(scenario, dict) or not isinstance(scenario.get("overrides"), list):
            continue
        kept = []
        for k, override in enumerate(scenario["overrides"]):
            found = block_at(layout, override.get("path")) if isinstance(override, dict) else None
            block, fields = found or ({}, [])
            if (str(block.get("type", "")).upper() == "BATCH" and len(fields) == 2
                    and fields[0] == "params" and fields[1] in _BATCH_REMOVED):
                if not _inert(fields[1], override.get("value")):
                    name = str(block.get("name", "?"))
                    refused.append(problem(
                        "E_PARAM_UNKNOWN",
                        f"Scenario '{scenario.get('name', '?')}' sets {fields[1]} of BATCH "
                        f"'{name}': the robot BATCH's multi-pick tool was removed in schema "
                        "33 (D1933). Delete the override, or model the robot as a PICKCELL.",
                        f"/scenarios/{j}/overrides/{k}/value", block=name, hint=_REMOVED_HINT,
                        fields={"case": "removed", "key": fields[1]}))
                    kept.append(override)
                continue
            kept.append(override)
        scenario["overrides"] = kept


def refusal_problems(exc: "ModelValidationError") -> list:
    """The problems `naga validate` reports for a file `migrate` refused: the step's own
    coded problems when it said where (D1933's removed BATCH keys), else one E_SCHEMA_VERSION
    per message."""
    if exc.structured:
        return list(exc.structured)
    from nagasim.core.problems import problem
    return [problem("E_SCHEMA_VERSION", message, "/schema_version",
                    hint="save the file from this build, or upgrade Naga")
            for message in exc.problems]


def _inert(key: str, value) -> bool:
    if key == "picks":
        return value in (0, 1, None, "") and not isinstance(value, bool)
    if key == "tool":
        return value in (None, {}, "")
    return value in (0, 0.0, None, "") and not isinstance(value, bool)


def _migrate_resource(resource: dict) -> dict:
    """v5 -> v6: drop `type`, gain `discipline`. Priority is now always honoured
    (every resource is a PriorityResource), so a PriorityResource and a plain
    Resource both become a FIFO queue with the same behaviour as before."""
    migrated = {k: v for k, v in resource.items() if k != "type"}
    migrated.setdefault("discipline", "FIFO")
    return migrated


_QT_GRID = 20
# Qt blocks are 120x60 scene units; legacy (pre-Qt) layouts were laid out for
# 80x40 pixel blocks, so a plain top-left -> centre shift leaves Qt blocks
# overlapping. Scaling by 1.5 (120/80 == 60/40) spreads them back out.
_QT_SCALE = 1.5


def _shift_positions_to_centre(layout: dict) -> None:
    """Mutate *layout* in place: convert a stored top-left corner (v3 and
    earlier) into a Qt centre position, scaled up for the larger block size
    and snapped to the 20-unit grid."""
    dx, dy = LEGACY_BLOCK_W / 2, LEGACY_BLOCK_H / 2
    for block in layout.get("blocks", []):
        pos = block.get("position")
        if pos is not None:
            cx = round((pos[0] + dx) * _QT_SCALE / _QT_GRID) * _QT_GRID
            cy = round((pos[1] + dy) * _QT_SCALE / _QT_GRID) * _QT_GRID
            block["position"] = [float(cx), float(cy)]


def _migrate_hold_mode(layout: dict) -> None:
    """Mutate *layout* in place: HOLD's legacy UI mode string, pre-dating the
    "Condition" rename (DEVLOG #6). Applied unconditionally, like the section
    defaults below -- a HOLD block copy-pasted from an old file can carry this
    string inside an otherwise CURRENT-version layout, and the rename is
    idempotent (nothing to do once a block already says "Condition")."""
    for block in layout.get("blocks", []):
        if block.get("type", "").upper() != "HOLD":
            continue
        params = block.get("params")
        if isinstance(params, dict) and params.get("mode") == "Scan for Conditions":
            params["mode"] = "Condition"


def _fill_block_defaults(blocks) -> None:
    """Mutate *blocks* in place: every parameter a block leaves out gets its published
    `ParamSpec` default, and a missing `description` the block's name (#496, D471). This is
    the one place "absent" gets its meaning, so a short file and a long one are the same
    model to every reader (the run, validation, `naga diff`, the model hash), and `naga fmt`
    may leave out exactly what lands here. A required parameter is never filled: its absence
    is the file's error to report."""
    from nagasim.core.block_registry import BLOCK_REGISTRY      # blocks import the schema

    for block in blocks if isinstance(blocks, list) else ():
        if not isinstance(block, dict):
            continue                    # validation's to report
        spec = BLOCK_REGISTRY.get(str(block.get("type", "")).upper())
        params = block.setdefault("params", {})
        if spec is None or not isinstance(params, dict):
            continue
        if isinstance(block.get("name"), str):
            block.setdefault("description", block["name"])
        for param in spec.params:
            if not param.required and param.name not in params:
                params[param.name] = copy.deepcopy(param.default)


def _strip_consent(layout: dict) -> dict:
    """Drop every consent key from the data sources, in place.

    A model file that says "this source may reach the network" is a file asking
    for a permission only its reader can give; opening one must not grant it.
    Stripping here means no code path downstream can accidentally honour it,
    and the key is never written back out.
    """
    for source in layout.get("data_sources") or []:
        if isinstance(source, dict):
            for key in CONSENT_KEYS:
                source.pop(key, None)
    return layout


def migrate(layout: dict) -> dict:
    """Return a NEW gen-4 layout dict; never mutates *layout*.

    Raises ModelValidationError if schema_version is newer than CURRENT_VERSION.
    """
    version = layout.get("schema_version")
    if version is not None and version > CURRENT_VERSION:
        raise ModelValidationError([
            f"schema_version {version} is newer than the version this build supports "
            f"({CURRENT_VERSION})."
        ])
    migrated = copy.deepcopy(layout)
    if version != CURRENT_VERSION:
        migrated["blocks"] = [_migrate_block_params(b) for b in migrated.get("blocks", [])]
        migrated["resources"] = [_migrate_resource(r) for r in migrated.get("resources", [])]
        migrated["links"] = [_migrate_link(l) for l in migrated.get("links", [])]   # v7 -> v8
    _migrate_hold_mode(migrated)
    # v31 -> v32 for every file, as the HOLD rename: a link pasted from an older file can carry
    # the old field inside a current one, and the move is idempotent.
    for link in migrated.get("links") or [] if isinstance(migrated.get("links"), list) else ():
        _migrate_link_time(link)
    for definition in ((migrated.get("submodels") or {}).values()
                       if isinstance(migrated.get("submodels"), dict) else ()):
        if isinstance(definition, dict) and isinstance(definition.get("links"), list):
            for link in definition["links"]:
                _migrate_link_time(link)
    # v32 -> v33 for every file too (a BATCH pasted from an older file), before the defaults.
    refused: list = []
    _batch_removed_params(migrated.get("blocks"), "", "", refused)
    for sub, definition in ((migrated.get("submodels") or {}).items()
                            if isinstance(migrated.get("submodels"), dict) else ()):
        if isinstance(definition, dict):
            _batch_removed_params(definition.get("blocks"), f" in submodel '{sub}'",
                                  f"/submodels/{sub}", refused)
    _scenario_removed_params(migrated, refused)
    if refused:
        raise ModelValidationError([p.message for p in refused], refused)
    # The section defaults below run for a CURRENT-version file too (DEVLOG
    # #215): they are idempotent, and a file the editor saved without a newer
    # default (`simulation.energy_price`) must read the same as its older
    # commit, or `naga diff`/`merge` report a change nobody made.
    for section in sections.SECTIONS:
        if section.default is not sections.MISSING:
            migrated.setdefault(section.name, copy.deepcopy(section.default))
    # A malformed `simulation` (not an object) is validation's to report.
    simulation = migrated["simulation"] if isinstance(migrated["simulation"], dict) else {}
    simulation.setdefault("time_unit", "minutes")               # v7 -> v8
    simulation.setdefault("length_unit", "meters")              # v27 -> v28 (units spec, D160)
    simulation.setdefault("currency", "EUR")                    # v9 -> v10 (ROADMAP 2.2)
    simulation.setdefault("energy_price", 0)                    # v23 -> v24 (PHASE6 W3 M1)
    if version is None or version < 4:
        _shift_positions_to_centre(migrated)  # v(<4) stored top-left; v4 stores centre
    # An editor's pointer to the JSON Schema, not part of the model (D470).
    migrated.pop("$schema", None)
    _fill_block_defaults(migrated.get("blocks"))
    for definition in (migrated.get("submodels") or {}).values() \
            if isinstance(migrated.get("submodels"), dict) else ():
        if isinstance(definition, dict):
            _fill_block_defaults(definition.get("blocks"))
    from nagasim.core.quantities import fill_units              # kept off the module import
    fill_units(migrated)                                        # v27 -> v28 (D159), idempotent
    migrated["schema_version"] = CURRENT_VERSION
    return _strip_consent(migrated)
