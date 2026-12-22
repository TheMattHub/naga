"""glTF scene export (PHASE7 7.9, D422): the 3D view's scene as one `.glb`.

`gltf` is a built-in entry of the engine's exporter seam (`nagasim.exporters`, D2101), so the
editor, both CLIs and the MCP server offer it; its writer is `write_export` below. The rows come from
`nagasim.scene.gather` (`scene_inputs`, `editor_rows`), the gathering the 3D view, the
`view_3d` agent tool and the hosted page share (D1298), so the file holds what the editor draws: each block's tile (its outline extruded,
in its colour), belt, robot (its generated solids, `robot_solids`) or library mesh, plus a
floor quad.

    from nagasim.scene import scene_export
    scene_export.write_scene(document, "plant.glb")

Given a recorded trace, the exporter's writer writes the run's animated file instead
(`nagasim.scene.animated`); `write_scene` itself never draws a run.
"""
from __future__ import annotations

import dataclasses
import logging
import math
from pathlib import Path

import numpy as np

from nagasim.core.document import ModelDocument
from nagasim.scene.glb import parse_glb, read_glb, write_glb
from nagasim.scene.gather import editor_rows, scene_inputs
from nagasim.scene.provider import provider

__all__ = ["write_scene", "scene_nodes", "credit_note", "linear_rgb", "linear_rgba", "floor_box", "quad_face",
           "kit_part_mesh", "agents_floor", "FLOOR_MATERIAL"]

log = logging.getLogger(__name__)

FLOOR_MATERIAL = {"color": (0.55, 0.56, 0.58, 1.0), "roughness": 0.9, "metalness": 0.0, "double_sided": False}


def linear_rgb(rgb) -> tuple[float, ...]:
    """sRGB channels (0..1) to the linear ones glTF's colours want."""
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb)


def linear_rgba(hex_color: str) -> tuple[float, float, float, float]:
    """`#RRGGBB` (sRGB) to the linear RGBA glTF's baseColorFactor wants."""
    value = hex_color.lstrip("#")
    return linear_rgb(int(value[i:i + 2], 16) / 255.0 for i in (0, 2, 4)) + (1.0,)


def quad_face(corners, normal) -> tuple[list, list]:
    """Four corners of a face, wound so the face looks along *normal*."""
    a, b, c, _ = (np.asarray(p, float) for p in corners)
    if np.dot(np.cross(b - a, c - a), normal) < 0:
        corners = corners[::-1]
    return list(corners), [normal] * 4


def floor_box(w: float, h: float, d: float, color: str) -> tuple:
    """A box standing on the floor, centred on its place, like the view's fallback."""
    x, z = w / 2.0, d / 2.0
    faces = [
        ([(x, 0, -z), (x, h, -z), (x, h, z), (x, 0, z)], (1, 0, 0)),
        ([(-x, 0, -z), (-x, 0, z), (-x, h, z), (-x, h, -z)], (-1, 0, 0)),
        ([(-x, h, -z), (-x, h, z), (x, h, z), (x, h, -z)], (0, 1, 0)),
        ([(-x, 0, -z), (x, 0, -z), (x, 0, z), (-x, 0, z)], (0, -1, 0)),
        ([(-x, 0, z), (x, 0, z), (x, h, z), (-x, h, z)], (0, 0, 1)),
        ([(-x, 0, -z), (-x, h, -z), (x, h, -z), (x, 0, -z)], (0, 0, -1)),
    ]
    positions, normals, indices = [], [], []
    for corners, normal in faces:
        quad, norms = quad_face(corners, normal)
        base = len(positions)
        positions += quad
        normals += norms
        indices += [base, base + 1, base + 2, base, base + 2, base + 3]
    return (np.array(positions, np.float32), np.array(normals, np.float32),
            np.array(indices, np.uint32).reshape(-1, 3),
            {"color": linear_rgba(color), "roughness": 0.7, "metalness": 0.0, "double_sided": False})


def _material(hex_color: str, roughness: float = 0.8) -> dict:
    return {"color": linear_rgba(hex_color), "roughness": roughness, "metalness": 0.0,
            "double_sided": False}


def _darker(hex_color: str, amount: float) -> str:
    value = hex_color.lstrip("#")
    return "#" + "".join(f"{int(int(value[i:i + 2], 16) * (1.0 - amount)):02X}" for i in (0, 2, 4))


def _tile(row, corners: str) -> list[tuple]:
    """A tile's top and sides (`tilemesh.tile_geometry`), top in the tile's colour, sides
    darker, as the 3D view draws them (the face image is the view's, not the file's)."""
    from nagasim.scene import blockshape, scene3d, tilemesh

    (tp, tn, _tt, ti), (sp, sn, _st, si) = tilemesh.tile_parts(
        blockshape.outline(row.shape, *blockshape.CANVAS_CELL, corners=corners), row.w, row.d, row.h)
    sides = _material(_darker(row.color, scene3d.TILE_SIDE_DARKER))
    return [(tp, tn, ti, _material(row.color)), (sp, sn, si, sides)]


def _shift(prim, dy: float) -> tuple:
    positions, normals, indices, material = prim
    return positions + np.array([0.0, dy, 0.0], np.float32), normals, indices, material


def kit_part_mesh(part: str, colors=(), factors=()) -> list[tuple] | None:
    """The primitives of kit *part* as one mesh (each GLB node's matrix baked into its
    positions, so a part the kit ever builds from several nodes still becomes one shared mesh),
    the base colour of each material *colors* names replaced (D1478) and the metallic and
    roughness of each one *factors* names (paint, D1484), or None when its file is missing or
    unreadable."""
    path = provider().kit_mesh_path(part)
    if path is None:
        return None
    try:
        nodes = read_glb(path)
    except (OSError, ValueError):
        return None
    prims = []
    named, painted = dict(colors), {m: f for m, *f in factors}
    for _name, matrix, node_prims in nodes:
        matrix = np.asarray(matrix, float)
        for positions, normals, indices, material in node_prims:
            rgb = named.get(material.get("name"))
            if rgb is not None:
                material = {**material, "color": (*rgb, material["color"][3])}
            if material.get("name") in painted:
                metalness, roughness = painted[material["name"]]
                material = {**material, "metalness": metalness, "roughness": roughness}
            if not np.allclose(matrix, np.eye(4)):
                positions = (positions @ matrix[:3, :3].T + matrix[:3, 3]).astype(np.float32)
                if normals is not None:
                    normals = (normals @ matrix[:3, :3].T).astype(np.float32)
            prims.append((positions, normals, indices, material))
    return prims or None


def _kit_nodes(scene, add_mesh, gl_nodes: list, place) -> None:
    """The conveyor kit (plan C): each distinct part and colouring is one mesh written once,
    each `KitRow` a node turned by its yaw about +Y exactly as the view's `_yaw` does (the
    row's yaw is final, never re-derived), with a "scale" only when its look scales it
    (D1478). A piece with a part that cannot be read is written whole as its chord boxes,
    never half kit, half boxes, as the view does. No glow shells."""
    from nagasim.scene import scene3d

    meshes: dict[tuple, int | None] = {}
    for part, colors, factors in sorted({(row.part, row.colors, row.factors)
                                         for row in scene.kit}):
        prims = kit_part_mesh(part, colors, factors)
        meshes[part, colors, factors] = None if prims is None else add_mesh(prims)
    broken = {row.piece for row in scene.kit
              if meshes[row.part, row.colors, row.factors] is None}
    for piece in sorted(broken):
        for box in scene.kit_boxes.get(piece, ()):
            place(box.name, box.x, box.z, box.yaw, [floor_box(box.length, box.height, box.width,
                                                         scene3d.BELT_FRAME_COLOR)])
    for row in scene.kit:
        if row.piece in broken:
            continue
        half = math.radians(row.yaw) / 2.0
        node = {"name": f"kit:{row.piece}:{row.part}",
                "mesh": meshes[row.part, row.colors, row.factors],
                "translation": [row.x, row.y, row.z],
                "rotation": [0.0, math.sin(half), 0.0, math.cos(half)]}
        if row.scale != (1.0, 1.0, 1.0):
            node["scale"] = list(row.scale)
        gl_nodes.append(node)


def scene_nodes(scene, blobs: dict) -> tuple[list[dict], list[list[tuple]], list[str]]:
    """`(glTF nodes, meshes, credits)` of *scene*'s rows (`editor_rows`, its robots' solids in
    *blobs*): a root node per placed asset and robot (its mesh's nodes as children, or one box
    or floor pad), per tile and belt, the conveyor kit and a `floor` node, named by their rows;
    *credits* are the sorted CC BY lines of the third-party meshes drawn (D1573)."""
    from nagasim.scene import scene3d  # Qt-free and pygfx-free

    gl_nodes: list[dict] = []
    gl_meshes: list[list[tuple]] = []
    by_file: dict[str, list[tuple[str, np.ndarray, int]] | None] = {}

    def add_mesh(prims) -> int:
        gl_meshes.append(prims)
        return len(gl_meshes) - 1

    def meshed(name: str, x: float, z: float, yaw: float, mesh: str, stand_in: dict) -> None:
        """A root at (x, z) turned by yaw, with the mesh's nodes as children, or the stand-in
        node (a box, a robot's pad) when there is no mesh or it is refused, like the view."""
        half = math.radians(yaw) / 2.0
        root = {"name": name, "translation": [x, 0.0, z],
                "rotation": [0.0, math.sin(half), 0.0, math.cos(half)]}
        parts = None
        if mesh:
            if mesh not in by_file:
                try:
                    nodes = parse_glb(blobs[mesh]) if mesh in blobs else read_glb(mesh)
                    by_file[mesh] = [(part, matrix, add_mesh(prims)) for part, matrix, prims in nodes]
                except (OSError, ValueError, KeyError, IndexError, TypeError):
                    by_file[mesh] = None
            parts = by_file[mesh]
        children = []
        for part, matrix, index in parts or []:
            gl_nodes.append({"name": part, "mesh": index,
                             "matrix": np.asarray(matrix, float).T.reshape(-1).tolist()})
            children.append(len(gl_nodes) - 1)
        if not parts:
            gl_nodes.append(stand_in)
            children.append(len(gl_nodes) - 1)
        root["children"] = children
        gl_nodes.append(root)

    for row in scene.assets:
        meshed(row.name, row.x, row.z, row.yaw, row.mesh,
               {"name": "box", "mesh": add_mesh([floor_box(row.w, row.h, row.d, row.color)])})
    for row in scene.robots:
        # The robot's GLB has its base at the origin: the root stands at the row's base. The
        # pad stand-in lies under the footprint's centre, (cx, cz) in the robot's own frame.
        meshed(row.name, row.x, row.z, row.yaw, row.mesh,
               {"name": "pad", "translation": [row.cx, 0.0, row.cz],
                "mesh": add_mesh([floor_box(row.w, 0.05, row.d, scene3d.ROBOT_PAD_COLOR)])})

    def place(name: str, x: float, z: float, yaw: float, prims: list) -> None:
        # The mesh node is named for its kind ("tile", "belt"), not "body": a GLB reader
        # treats "body" as an asset's part.
        half = math.radians(yaw) / 2.0
        gl_nodes.append({"name": name.rsplit("#", 1)[-1], "mesh": add_mesh(prims)})
        gl_nodes.append({"name": name, "translation": [x, 0.0, z],
                         "rotation": [0.0, math.sin(half), 0.0, math.cos(half)],
                         "children": [len(gl_nodes) - 1]})

    corners = "round"   # fixed: an export must not depend on the editor theme (#2282)
    for row in scene.tiles:
        place(row.name, row.x, row.z, row.yaw, [_shift(p, row.y0) for p in _tile(row, corners)])
    for row in scene.belts:
        place(row.name, row.x, row.z, row.yaw, [floor_box(row.length, row.height, row.width,
                                                      scene3d.BELT_FRAME_COLOR)])

    _kit_nodes(scene, add_mesh, gl_nodes, place)

    g = scene.ground
    x0, x1, z0, z1 = g.x - g.w / 2.0, g.x + g.w / 2.0, g.z - g.d / 2.0, g.z + g.d / 2.0
    quad, norms = quad_face([(x0, 0, z0), (x0, 0, z1), (x1, 0, z1), (x1, 0, z0)], (0, 1, 0))
    floor = (np.array(quad, np.float32), np.array(norms, np.float32),
             np.array([[0, 1, 2], [0, 2, 3]], np.uint32),
             {**FLOOR_MATERIAL, "color": linear_rgba(scene.ground_color)} if scene.ground_color else FLOOR_MATERIAL)
    gl_nodes.append({"name": "floor", "mesh": add_mesh([floor])})
    credits = sorted({c for mesh, parts in by_file.items() if parts and mesh not in blobs
                      for c in [provider().thirdparty_credit(mesh)] if c})
    return gl_nodes, gl_meshes, credits


def credit_note(credits) -> str:
    """The `asset.copyright` text of a file holding the CC BY meshes *credits* names (D1573),
    "" for none: the file names whose models it carries."""
    return ("Contains meshes adapted from: " + "; ".join(credits)
            + " Licence: https://creativecommons.org/licenses/by/4.0/") if credits else ""


def agents_floor(document, inputs, scene) -> None:
    """Give *scene* (built from *inputs*) the floor the 3D view draws under a model's agents
    (D2148): grown over their spaces, in the building's `ground_3d` colour. A model with no such
    space keeps its floor."""
    from nagasim.scene import scene3d

    areas = scene3d.agent_areas(scene3d.agent_layout(document))
    if areas:
        grown = scene3d.Scene3D.from_inputs(dataclasses.replace(inputs, agent_areas=areas))
        scene.ground, scene.ground_color = grown.ground, grown.ground_color


def write_scene(document: ModelDocument, path) -> Path:
    """The scene of *document* as one GLB at *path*, the 3D view's rows (D1298): a root
    node per placed asset and robot (its mesh's nodes as children, or one box or floor pad),
    per tile and belt, and a `floor` node (`scene_nodes`). The agents are a run's, so they are
    not in it; the floor covers their spaces."""
    inputs = scene_inputs(document, links=())      # as `editor_rows` alone gathers them
    scene, blobs = editor_rows(document, inputs=inputs)      # robots' solids in memory: no cache file
    agents_floor(document, inputs, scene)
    gl_nodes, gl_meshes, credits = scene_nodes(scene, blobs)
    # A CC BY mesh travels with its credit (D1573): the file names whose models it carries.
    return write_glb(path, gl_nodes, gl_meshes, copyright=credit_note(credits))


def write_export(results, path, *, layout=None, trace=None, window=None, title=None, model_path=None, **_):
    """The exporter's writer: with a recorded trace (a `TraceRecorder` or its events), the
    animated file of the run (`animated.write_animated`), which is the scene alone when nothing
    moves; with none, `write_scene`, byte for byte. *model_path* resolves the model's own files
    (meshes, floor plan) from its folder, as `build_page` does; the run's warm-up is the one
    *results* were measured after (`player._warmup`, #1760)."""
    document = ModelDocument(layout or {})
    if model_path is not None:
        document.path = Path(model_path)
    events = getattr(trace, "events", trace)
    if not events:
        return write_scene(document, path)
    from nagasim._cli import cap_line
    from nagasim.core.timeunits import units_of
    from nagasim.player import _warmup, page_title      # local: player is a top-level module
    from nagasim.scene.animated import write_animated     # it imports this module

    # `naga run` is this writer's only caller with a trace: a cut recording names `--max-events`.
    capped = cap_line(trace, units_of((layout or {}).get("simulation")).time)
    return write_animated(document, list(events), path, window=window,
                          title=page_title(layout or {}, title or "Model"),
                          warmup=_warmup(layout or {}, results, None, None),
                          capped=capped)

