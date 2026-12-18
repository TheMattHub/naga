"""The scene gathering (D1298): what the 3D view, the `view_3d` agent tool, the hosted 3D page and the
glTF export draw of a model, as rows (`scene_inputs`, `editor_rows`), with each robot's generated
solids (`robot_solids`). Moved out of `scene_export` (M3 D7), which now only writes glTF.
"""
from __future__ import annotations

import dataclasses
import logging
import math

from nagasim.core import network
from nagasim.core.document import ModelDocument
from nagasim.scene import fills
from nagasim.scene.provider import provider

log = logging.getLogger(__name__)

# The blocks that draw the robot their `robot` parameter names (spec: MOTION and a palletizer
# BATCH; a PICKCELL's robot carries its tool over the flow belts, D1815; any other block with a
# `robot` is a plain tile).
ROBOT_BLOCK_TYPES = ("MOTION", "BATCH", "PICKCELL")


def block_graphic(document: ModelDocument, name: str) -> dict | None:
    """The asset graphics of a SUBMODEL instance's definition, or None for any other block: the
    editor's `ModelScene.block_graphic` and the 3D rows read this one rule."""
    block = document.blocks.get(name)
    if block is None or block.type != "SUBMODEL":
        return None
    info = document.definition_info(block.params.get("definition", ""))
    graphics = info.get("graphics") or None
    if graphics and not graphics.get("icon") and info.get("library"):
        # #1035: placed before its library shipped icons; the installed asset may have
        # one. The model's own copy stays as it is, and the icon is checked on render.

        icon = provider().asset_look(info["library"]).get("icon")
        if icon:
            graphics["icon"] = icon     # `definition_info` is already a copy
    return graphics


def block_fleets(document: ModelDocument) -> tuple[dict[str, frozenset[str]], frozenset[str]]:
    """`({block: the fleets whose vehicles glow and pick with it}, the movers)` (D1349). A
    SUBMODEL instance whose definition scopes a fleet owns `<instance>/<fleet>`; a TRANSPORT
    owns the fleet it names. The movers ("anything that travels gets no tile", so its block is
    a full tile) are the owning instances with no mesh of their own, or whose own mesh is one
    of that fleet's vehicle meshes (an AMR fleet's depot); an instance whose own mesh is not a
    vehicle (a yard block under its cranes) keeps it, and a TRANSPORT is drawn as any block."""

    manifest = provider().mesh_manifest()
    vehicles, meshes = manifest.get("vehicles") or {}, manifest.get("meshes") or {}
    out: dict[str, frozenset[str]] = {}
    movers = set()
    for name, block in document.blocks.items():
        if block.type == "TRANSPORT":
            fleet = str(block.params.get("fleet") or "").strip()
            if fleet:
                out[name] = frozenset({fleet})
            continue
        if block.type != "SUBMODEL":
            continue
        definition = str(block.params.get("definition", ""))
        scoped = ((document.submodels.get(definition) or {}).get("scoped") or {}).get("fleets")
        if not isinstance(scoped, dict) or not scoped:
            continue
        source = provider().provenance_of(document, definition)
        own = f"{source.get('library')}/{source.get('asset')}"
        travels = own not in meshes or any(
            own in (vehicles.get(f"{source.get('library')}/{fleet}") or {}).values()
            for fleet in scoped)
        out[name] = frozenset(f"{name}/{fleet}" for fleet in scoped)
        if travels:
            movers.add(name)
    return out, frozenset(movers)


def _mesh_size(ref: str, meshes: dict, manifest: dict) -> tuple[float, float, float] | None:
    """(w, d, h) metres of the installed mesh an `asset_3d` *ref* names, from the mesh
    manifest's `size_m` and `height_m`, or None when it is not installed or has no size."""
    entry = manifest.get(ref) if ref and meshes.get(ref) else None
    if isinstance(entry, dict) and "size_m" not in entry:
        # #2099: a third-party or user mesh's manifest holds no size (FabKit's), so its library
        # asset's real size stands in; without it the machine stood on a compact tag's footprint.

        _lib, asset = provider().find_asset(*ref.split("/", 1))
        entry = asset.get("graphics") if isinstance(asset, dict) else None
    try:
        (w, d), h = (float(v) for v in entry["size_m"][:2]), float(entry["height_m"])
    except (TypeError, KeyError, ValueError):
        return None
    return (w, d, h) if w > 0 and d > 0 and h > 0 else None


def _finite(point) -> tuple[float, float] | None:
    """*point* as a plan (x, y) pair, or None when it is missing or not finite: a NaN place
    would otherwise reach the bump's arithmetic."""
    try:
        x, y = float(point[0]), float(point[1])
    except (TypeError, IndexError, ValueError):
        return None
    return (x, y) if math.isfinite(x) and math.isfinite(y) else None


def _robots(document: ModelDocument, places: dict, meshes: dict, asset_3d: dict,
            units) -> tuple[dict, dict, list]:
    """`(robots, records, notes)` for `scene_inputs`: {block: (w, d, dx, dz, dyaw, h, cx, cz)} of each
    robot block whose record the engine builds, its record, and a status note for each robot
    that is not drawn or stands at home. The footprint and height are the generated solids'
    (`robotassets.record_extent`, in memory: nothing is written here; `robot_solids` writes the
    solids' GLB once the rows exist), or a linked `asset_3d` mesh's manifest size."""
    from nagasim.core.motion import robot_records
    from nagasim.core.timeunits import conversion_factor
    from nagasim.core import pallets
    from nagasim.scene import robotassets

    records = robot_records({"robots": getattr(document, "robots", None) or []})
    manifest = provider().mesh_manifest().get("meshes") or {}
    try:
        to_m = conversion_factor("length", str((getattr(document, "simulation", None) or {}).get(
            "length_unit") or "meters"), "meters") if units is not None else 1.0
    except (KeyError, TypeError, ValueError):
        to_m = 1.0
    robots, chosen, notes = {}, {}, []
    for name, block in document.blocks.items():
        robot = str(block.params.get("robot") or "").strip() if block.type in ROBOT_BLOCK_TYPES else ""
        if not robot:
            continue
        record = records.get(robot)
        if record is None:
            notes.append(f"{name}: robot '{robot}' is not in the model, so only its tile shows.")
            continue
        try:
            base = robotassets.record_base_m(record)
            w, d, h, cx, cz = robotassets.record_extent(record, base)
        except (ValueError, TypeError, KeyError) as exc:
            # One short sentence on screen; the engine's reason goes to the log (and Problems).
            log.info("3D view: robot %r of %s cannot be built: %s", robot, name, exc)
            notes.append(f"{name}: robot '{robot}' cannot be built, so only its tile shows.")
            continue
        linked = _mesh_size(asset_3d.get(name), meshes, manifest)
        if linked is not None:
            w, d, h = linked
            cx = cz = 0.0           # a library mesh is centred on its origin
        dx, dy, turn = pallets.robot_at_offset(block.params) if block.type == "BATCH" \
            else (0.0, 0.0, 0.0)
        robots[name] = (w, d, dx * to_m, dy * to_m, turn, h, cx, cz)
        chosen[name] = record
        if places.get(name) is None:
            notes.append(f"{name}: no floor place, so its robot stands at home beside the layout.")
    return robots, chosen, notes


def scene_inputs(document: ModelDocument, *, selected=(), image_size=None, links=None):
    """Everything `scene3d.Scene3D` is built from, gathered from *document* alone (D1298): the
    3D view, the GLB export and the `view_3d` agent tool all call this, so what an agent sees and
    what a file holds is what the editor draws. *image_size* is the background image's pixel
    size (the editor reads the image; None draws no floor plan); *links* defaults to the
    document's. `robots` come from the robot records (`_robots`), `movers` from the fleets
    (`block_fleets`), `asset_sizes` from the mesh manifest. A non-finite floor place or canvas
    point counts as none."""
    from nagasim.core.blocks.conveyor import SPEC as CONVEYOR
    from nagasim.core.quantities import field_factor, param
    from nagasim.core.timeunits import units_of
    from nagasim.scene import scene3d

    active = provider().palette()
    nodes = {n.get("name"): n for n in document.network_nodes()}
    node_names = {str(n) for n in nodes if n}
    simulation = getattr(document, "simulation", None) or {}
    try:
        units = units_of(simulation)
    except (KeyError, TypeError, ValueError):
        units = None                # an unknown model unit: validation reports it; belts are tiles
    blocks, places, graphics, meshes = {}, {}, {}, {}
    types, canvas, colours, asset_3d = {}, {}, {}, {}
    for name, block in document.blocks.items():
        definition = str(block.params.get("definition", "")) if block.type == "SUBMODEL" else ""
        if definition and definition not in meshes:
            # `libraries.mesh_path` is the only place the model file's library and asset ids
            # steer a read (plain `[a-z0-9_]+` names inside the meshes root, D87).
            path = provider().mesh_path(document, definition)
            if path is not None:
                # The two easter-egg themes draw some assets in their own guise (a station's
                # worker): the same parts, so the same rig poses it.
                source = provider().provenance_of(document, definition)
                path = provider().mesh_file(f"{source.get('library')}/{source.get('asset')}",
                                      active.key) or path
            meshes[definition] = str(path) if path is not None else ""
        # `meshes` holds definition names and "library/asset" refs side by side: they cannot
        # collide, as a definition name never contains "/".
        ref = str(getattr(block, "asset_3d", "") or "")
        if ref:
            asset_3d[name] = ref
            if ref not in meshes:
                # `mesh_path`'s plain-name rule: no path from the model file is ever read.
                path = provider().asset_3d_mesh(ref, active.key)
                meshes[ref] = str(path) if path is not None else ""
        row = {"definition": definition,
               "description": str(getattr(block, "description", "") or ""),
               "layout_rotation": float(getattr(block, "layout_rotation", 0.0) or 0.0),
               # A STATION on its node, a belt at the middle of its run: vehicles and parts
               # pass over the place (`scene3d.NODE_TAG_SIZE_M`).
               "on_network": str(block.params.get("node") or "") in node_names or all(
                   str(block.params.get(k) or "") in node_names for k in ("from_node", "to_node"))}
        if block.type == "CONVEYOR":
            length = block.params.get("length")
            if length is not None and not isinstance(length, bool) and units is not None:
                # A number or numeric text in its own `length_unit` (#1160); `field_factor`
                # takes it to the engine's base, metres.
                try:
                    row["length"] = float(length) * field_factor(
                        param(CONVEYOR, "length"), block.params, units, CONVEYOR.params)
                except (KeyError, TypeError, ValueError):
                    pass    # an expression or an unknown unit: the belt draws as a tile
            row["from_node"] = str(block.params.get("from_node") or "")
            row["to_node"] = str(block.params.get("to_node") or "")
        blocks[name] = row
        place = network.block_place(block.params, block.layout_position, nodes)
        places[name] = None if place is None else _finite(place)
        graphics[name] = block_graphic(document, name)
        types[name] = block.type
        point = _finite(block.position)
        if point is not None:
            canvas[name] = point
        colours[name] = fills.base_fill(block.type)
    background = getattr(document, "background", None)
    if callable(background):
        background = background()
    scale = (background or {}).get("units_per_metre")
    robots, records, notes = _robots(document, places, meshes, asset_3d, units)
    links = list(document.links if links is None else links)
    floor_pieces = _floor_pieces(document, places, links, units, notes)
    manifest = provider().mesh_manifest().get("meshes") or {}
    sizes = {ref: size for ref in set(asset_3d.values())
             if (size := _mesh_size(ref, meshes, manifest)) is not None}
    return scene3d.SceneInputs(
        blocks=blocks, places=places, graphics=graphics,
        links=links, network=document.network,
        meshes=meshes, selected=frozenset(selected),
        background=background if image_size else None, image_size=image_size,
        building=getattr(document, "building", None), block_types=types, canvas_points=canvas,
        units_per_metre=float(scale) if scale else scene3d.CANVAS_UNITS_PER_METRE,
        asset_3d=asset_3d, asset_sizes=sizes, family_colors=colours, theme_key=active.key, link_color=active.link,
        robots=robots, robot_records=records, notes=notes,
        movers=block_fleets(document)[1], floor_pieces=floor_pieces,
        annotations=list(getattr(document, "annotations", None) or []),
        racks=_racks(document, asset_3d, sizes, graphics),
        link_ends=_timed_link_ends(document, links))


def _timed(delay) -> bool:
    """Whether a link's `delay` gives it a travel time: any but none or a constant 0."""
    if not delay:
        return False
    if isinstance(delay, dict) and str(delay.get("distribution") or "") == "Constant":
        value = (delay.get("dist_params") or {}).get("value")
        try:
            return float(value) > 0.0
        except (TypeError, ValueError):
            return True         # an expression: it may take time
    return True


def _timed_link_ends(document: ModelDocument, links: list) -> dict:
    """`SceneInputs.link_ends` (D1708): {(source, target): (exit, entry)} of the drawn links with
    a travel time, each end a belt's end point (`beltpose.belt_end`, where `build_frame`'s
    parts leave and join it) or None for the block's place."""
    pairs = {(str(s), str(t)) for s, t, *_rest in links}
    timed = [(r.source, r.target) for r in document.link_records()
             if (r.source, r.target) in pairs and _timed(r.delay)]
    if not timed:
        return {}
    from nagasim.core.network import build_network
    from nagasim.scene import beltpose

    net = build_network(getattr(document, "network", None))
    out = {}
    for source, target in timed:
        try:
            out[(source, target)] = (beltpose.belt_end(document, net, source, True),
                                     beltpose.belt_end(document, net, target, False))
        except (KeyError, TypeError, ValueError):
            out[(source, target)] = (None, None)    # a belt the run would refuse
    return out


def _racks(document, asset_3d: dict, sizes: dict, graphics: dict) -> dict:
    """`SceneInputs.racks` (D1655): every block that declares rack slots or has a `fill`.

    Each entry holds the checked rack (`placing.rack_of`) or why it is refused (`rack_fault`),
    the slots' footprint measured on the drawn asset (its `asset_3d` mesh's size, else its
    graphics' `size_m`), the `fill` as stored, the block whose level it follows (`fill.from`,
    else itself) with that level's initial fraction when the product can read the level
    (`level_fill`), whether that block declares a level at all (`unread`: declared, not
    readable), and its `fill.item`'s form, size and colour."""
    import copy


    out = {}
    forms = None
    # One discovery for the whole build (each call to find_asset would read every library).
    installed = provider().discover() if any(b.asset_3d or b.type == "SUBMODEL"
                                       for b in document.blocks.values()) else []
    for name, block in document.blocks.items():
        declared = provider().declared_rack(document, name, installed)
        fill = getattr(block, "fill", None)
        if declared is None and fill is None:
            continue
        if forms is None:
            from nagasim.scene import itemforms

            forms = itemforms.item_forms(document)
        fault = provider().rack_fault(declared) if declared is not None else None
        rack = copy.deepcopy(declared) if declared is not None and fault is None else None
        ref = asset_3d.get(name)
        size = sizes[ref][:2] if ref in sizes else (graphics.get(name) or {}).get("size_m")
        if rack is not None and not size:
            rack = None             # no footprint to spread the slots on
            if fill is None:
                continue            # nothing asked of it: no warning either
        # Checkpoint I5: one resolution, here: the `from` block, else the block itself.
        owner = fill.get("from") if isinstance(fill, dict) else None
        owner = owner if isinstance(owner, str) and owner in document.blocks else name
        info = provider().level_fill(document, owner)
        owner_block = document.blocks[owner]
        definition = str(owner_block.params.get("definition", "")) if owner_block.type == "SUBMODEL" else ""
        declares = bool(definition and (provider().graphics_of(document, definition) or {}).get("fill_source"))
        item = fill.get("item") if isinstance(fill, dict) else None
        found = forms.get(str(item).upper()) if isinstance(item, str) else None
        if found is not None:
            item = (item, tuple(float(v) for v in found), forms.forms.get(str(item).upper(), "carton"),
                    entity_colour(document, item, forms))
        else:
            item = None             # an unknown or unsized type: the rack's default load
        out[name] = {"rack": rack, "fault": fault,
                     "size": tuple(float(v) for v in size) if size else None,
                     "fill": copy.deepcopy(fill), "source": owner if info is not None else None,
                     "rest": info["fraction"] if info is not None else None,
                     "unread": declares and info is None, "item": item}
    return out


def entity_colour(document, e_type: str, forms) -> str:
    """The 3D view's colour of *e_type* (`runmaps.entity_style`)."""
    from nagasim.scene import runmaps
    return str(runmaps.entity_style(runmaps.entity_styles(document.entities), e_type, forms)[1])


FLOW_WIDTH_M = 0.3          # the narrowest drawn FLOWBELT (D1803)


def flow_width(document, name: str) -> float:
    """The drawn width of FLOWBELT *name* in metres (D1803): the widest of `FLOW_WIDTH_M`, the
    areas of the PICKCELLs on it (twice the lateral offset plus the width) and the width of
    its chain pitch's type (its carrier outline's when it has one); the belt has no width of
    its own."""
    from nagasim.core import handling
    from nagasim.core.pickplace import read_area

    width = FLOW_WIDTH_M
    for block in document.blocks.values():
        if block.type != "PICKCELL":
            continue
        for key in ("pick_areas", "place_areas"):
            for k, spec in enumerate((block.params or {}).get(key) or []):
                try:
                    area = read_area(spec, f"area {k}")
                except (ValueError, TypeError, KeyError):
                    continue
                if area.belt == name:
                    width = max(width, 2.0 * abs(area.lateral) + area.width)
    pitch_type = str((document.blocks[name].params or {}).get("pitch_type") or "").upper()
    for row in getattr(document, "entities", None) or ():
        if isinstance(row, dict) and str(row.get("name") or "").upper() == pitch_type:
            size = row.get("size") or {}
            try:
                width = max(width, float(size.get("width") or 0.0))
                outline = handling.read_carrier(row["carrier"]).outline if row.get("carrier") else None
            except (TypeError, ValueError):
                outline = None
            if outline is not None:
                width = max(width, outline[1][1] if outline[0] == "rect" else 2.0 * outline[1])
    return width


def _floor_pieces(document, places: dict, links: list, units, notes: list) -> dict:
    """`SceneInputs.floor_pieces` (plan C): every CONVEYOR with a `path`, laid out by
    `belt_geometry` (an unplaced one from (0, 0), the view bumps it as a whole; a path it
    refuses, or a model unit it does not know, leaves the piece out with a note, so it draws as
    a tile), with its `look` (`conveyor_look.look_of`, openings in metres), and every placed
    CONVEYOR_TRANSFER, its line type the type of the CONVEYOR linked into its "in" and its
    "top" that piece's look height (None with no typed feeder).

    A typed, placed CONVEYOR with a `length` and no path or nodes is drawn by its type's kit
    too (D1595), though it is no floor piece (#2035): its place is its centre, as the engine's
    robot picks read it (`moves.places_of`), so its run starts half its length back, and its
    entry is marked `centred`. Its `intercept` diverts are where a robot picks, so they draw no
    divert module."""
    import math

    from nagasim.core import conveyor_look
    from nagasim.core.blocks.conveyor import belt_geometry, length_factor
    from nagasim.core.blocks.transfer_piece import SPEC as TRANSFER
    from nagasim.core.quantities import field_factor, param
    from nagasim.scene.conveyorkit import KIT_TYPES

    blocks = document.blocks

    def kind_of(name: str) -> str:
        block = blocks.get(name)
        if block is None or block.type != "CONVEYOR":
            return ""
        kind = str(block.params.get("type") or "").strip().lower()
        return kind if kind in KIT_TYPES else ""

    out = {}
    for name, block in blocks.items():
        place = places.get(name)
        rotation = float(getattr(block, "layout_rotation", 0.0) or 0.0)
        centred = (block.type == "CONVEYOR" and not block.params.get("path")
                   and place is not None and bool(kind_of(name))
                   and not (block.params.get("from_node") and block.params.get("to_node")))
        if block.type == "CONVEYOR" and (block.params.get("path") or centred):
            try:
                if units is None:
                    raise ValueError("unknown model unit")
                start, segments, diverts = belt_geometry(
                    {"params": block.params, "layout_position": place,
                     "layout_rotation": rotation}, units)
            except (ValueError, TypeError, KeyError, AttributeError):
                if centred:
                    continue        # an expression length or an unknown unit: today's belt box
                notes.append(f"{name}: its path cannot be laid out, so it shows as a tile.")
                continue
            if centred:
                if not segments:
                    continue
                half, h = segments[0].length / 2.0, math.radians(start.heading)
                start = start._replace(x=start.x - half * math.cos(h), y=start.y - half * math.sin(h))
                diverts = [d for d in diverts if not (isinstance(d, dict) and d.get("intercept") is True)]
            kind = kind_of(name)
            # The type as the kit reads it (trimmed, lower case), so the look is that type's.
            look = conveyor_look.look_of({**block.params, "type": kind},
                                         length_factor(block.params, units)) if kind else {}
            if look.get("guide_left") or look.get("guide_right"):
                # Checkpoint 2 I2: a divert or side merge opens its side's guide, for drawing only.
                look["openings"] = look["openings"] + conveyor_look.exit_openings(document, name)
            out[name] = {"kind": kind, "start": start, "segments": segments,
                         "diverts": diverts, "look": look, **({"centred": True} if centred else {})}
        elif block.type == "FLOWBELT" and block.layout_position is not None and units is not None:
            # D1803: a flow belt is drawn as the kit's belt along its own track, as wide as what
            # rides it and the areas its cells work in, its top the kit belt's (`flow3d.DECK_M`).
            from nagasim.core.blocks.flowbelt import track_of
            from nagasim.core.network import normalise_rotation

            try:
                track = track_of(block.params, block.layout_position,
                                 normalise_rotation(block.layout_rotation), units)
            except (ValueError, TypeError, KeyError):
                continue            # the run refuses it too
            look = conveyor_look.look_of({"type": "belt",
                                          "look": {"width": flow_width(document, name)}})
            out[name] = {"kind": "belt", "start": track.start, "segments": track.segments,
                         "diverts": [], "look": look}
        elif block.type == "CONVEYOR_TRANSFER" and place is not None:
            feeder = next((s for s, t in links if t == name and kind_of(s)), None)
            line = kind_of(feeder) if feeder else ""
            top = conveyor_look.look_of({**blocks[feeder].params, "type": line})["height"] \
                if feeder else None
            default = param(TRANSFER, "lift_height").default
            try:
                lift = float(block.params.get("lift_height", default)) * field_factor(
                    param(TRANSFER, "lift_height"), block.params, units, TRANSFER.params)
            except (ValueError, TypeError, KeyError, AttributeError):
                lift = float(default)       # an expression or an unknown unit: the default mast
            out[name] = {"transfer": str(block.params.get("mechanism") or "popup"),
                         "position": tuple(place), "rotation": rotation, "line_type": line,
                         "lift_height": lift, "top": top}
    return out


def robot_solids(scene, records: dict, *, record_glb=None) -> dict[str, bytes]:
    """Give each robot row of *scene* with no linked mesh its record's generated solids, so
    the editor view, the `view_3d` agent tool and the GLB export draw the same robot. The
    GLB's origin is the robot's base, so the row's (x, z, yaw) places it and its solids stand
    over its footprint. A robot whose solids cannot be built stays a floor pad.

    With no *record_glb* nothing is written: the row names a `robotassets.MEMORY_PREFIX` key
    and the returned {key: GLB bytes} holds the solids (`SceneRenderer.add_glb`). The editor
    passes the product's cache writer (`product.robotbuild.record_glb`, from `ui/view3d.py`),
    and the row names the file it returns."""
    from nagasim.scene import robotassets

    blobs: dict[str, bytes] = {}
    for i, row in enumerate(scene.robots):
        record = records.get(row.name)
        if row.mesh or record is None:
            continue
        try:
            base = robotassets.record_base_m(record)
            if record_glb is None:
                mesh, blobs_data = robotassets.record_glb_bytes(record, base)
                blobs[mesh] = blobs_data
            else:
                mesh = str(record_glb(record, base))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            log.warning("3D view: the robot of %s is not drawn (%s)", row.name, exc)
            continue
        # Picked by the solids it draws, not its pick box (walk 2026-11-21, F7 ruling).
        scene.robots[i] = dataclasses.replace(
            row, mesh=mesh, solids=robotassets.record_pick_solids(record, base))
    return blobs


def editor_rows(document: ModelDocument, links=(), *, inputs=None) -> tuple:
    """`(scene, {mesh key: GLB bytes})`: the editor's rows of *document* (from *inputs* when
    the caller has gathered them, else `scene_inputs` with *links*) with every robot's solids
    built in memory (`robot_solids`), written nowhere."""
    from nagasim.scene import scene3d

    inputs = inputs if inputs is not None else scene_inputs(document, links=links)
    scene = scene3d.Scene3D.from_inputs(inputs)
    return scene, robot_solids(scene, inputs.robot_records)


def scene_rows(document: ModelDocument, links=(), *, tiles: bool = False):
    """The scene's rows. `tiles=False` is the old build (`tracks` reads it); the GLB export
    uses `editor_rows`, which also returns the robots' in-memory solids."""
    from nagasim.scene import scene3d

    if tiles:
        return editor_rows(document, links)[0]
    # The old rows exactly (no theme guise, no asset_3d): what `tracks` has always read.

    nodes = {n.get("name"): n for n in document.network_nodes()}
    blocks, places, graphics, meshes = {}, {}, {}, {}
    for name, block in document.blocks.items():
        definition = str(block.params.get("definition", "")) if block.type == "SUBMODEL" else ""
        if definition and definition not in meshes:
            path = provider().mesh_path(document, definition)
            meshes[definition] = str(path) if path is not None else ""
        blocks[name] = {"definition": definition,
                        "description": str(getattr(block, "description", "") or ""),
                        "layout_rotation": float(getattr(block, "layout_rotation", 0.0) or 0.0)}
        places[name] = network.block_place(block.params, block.layout_position, nodes)
        graphics[name] = (provider().graphics_of(document, definition) or None) if definition else None
    return scene3d.Scene3D.build(blocks=blocks, places=places, graphics=graphics, links=list(links),
                                 network=document.network, meshes=meshes)
