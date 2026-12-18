"""The run's template meshes (engine 3D export phase 2, Task 4): one `t<k>` node per key of a
run's templates (`Motion.templates`), built with numpy primitives so the engine writes them with
no renderer, and the node and mesh lists (`Builder`) they go into.

The hosted 3D page (`product.page3d.scene`) builds its `templates` root with `template_nodes`;
an engine-only glTF export does the same. A disc is `cylinder`, a vertex layout equal element for
element to pygfx's `cylinder_geometry`, and a colour string is read by `srgb_triple`, equal to
pygfx's `Color(...).rgb`, so the page's bytes are those it wrote with pygfx. The product's look
(the pale pad mix, a prop's shipped mesh, the theme's lamp colours, a mesh's credit) comes through
the scene seam (`nagasim.scene.provider`).
"""
from __future__ import annotations

import numpy as np

from nagasim.scene.glb import read_glb, to_linear
from nagasim.scene.provider import provider
from nagasim.scene.scene_export import floor_box, linear_rgb

__all__ = ["Builder", "LUT", "Plain", "baked", "cylinder", "flat_matrix", "srgb_triple",
           "template_nodes", "vertex_prims"]

# A texture's 8-bit sRGB channel to its linear value, the rule `linear_rgb` applies.
LUT = np.array([linear_rgb((i / 255.0,))[0] for i in range(256)], np.float64)

# Run colours arrive resolved to hex (`runmaps.entity_color`); these CSS names, the bundled models'
# as written, serve the tests and the brief's contract, at pygfx's values. Any other name is refused.
_NAMES = {"blue": "#0000ff", "gray": "#808080", "orange": "#ffa500", "red": "#ff0000"}


def srgb_triple(color: str) -> tuple[float, float, float]:
    """The sRGB (r, g, b) in 0..1 of a "#rgb", "#rgba", "#rrggbb" or "#rrggbbaa" colour or a CSS
    name `_NAMES` holds, rounded through float32 as pygfx's `Color` stores it."""
    text = str(color).lower()
    text = _NAMES.get(text, text)
    digits = text[1:]
    try:
        if not text.startswith("#") or len(digits) not in (3, 4, 6, 8):
            raise ValueError
        if len(digits) in (3, 4):
            values = [int(c, 16) / 15 for c in digits[:3]]
        else:
            values = [int(digits[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    except ValueError:
        raise ValueError(f"The colour {str(color)[:40]!r} is not a hex colour or a known name.") from None
    return tuple(float(v) for v in np.array(values, np.float32))


def baked(positions, normals, matrix) -> tuple[np.ndarray, np.ndarray | None]:
    m = np.asarray(matrix, float)
    p = (np.asarray(positions, float) @ m[:3, :3].T + m[:3, 3]).astype(np.float32)
    n = None if normals is None else (np.asarray(normals, float) @ m[:3, :3].T).astype(np.float32)
    return p, n


def flat_matrix() -> np.ndarray:
    """The renderer's `_FLAT` (local XY plane onto the floor) as a 4x4: -90 degrees about X."""
    m = np.eye(4)
    m[1, 1], m[1, 2], m[2, 1], m[2, 2] = 0.0, 1.0, -1.0, 0.0
    return m


def cylinder(radius: float, height: float, sides: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(positions (n, 3) float32, normals (n, 3) float32, indices (m, 3) uint32) of a closed
    cylinder about local Z centred on the origin: pygfx's `cylinder_geometry(radius, radius,
    height, radial_segments=sides)`, step for step in float32 so the arrays are equal. The side
    ring repeats its first vertex (pygfx's texture seam), then the bottom cap, then the top."""
    n = sides + 1
    theta = np.linspace(0.0, 0.0 + np.pi * 2, num=n, dtype=np.float32)
    ring = np.column_stack([np.cos(theta), np.sin(theta)])
    radii = np.linspace(radius, radius, num=2, dtype=np.float32)
    heights = np.linspace(-height / 2, height / 2, num=2, dtype=np.float32)
    side = np.empty((2, n, 3), dtype=np.float32)
    side[..., :2] = ring[None, ...] * radii[:, None, None]
    side[..., 2] = heights[:, None]
    ring_normals = np.empty((n, 3), dtype=np.float32)
    ring_normals[..., :2] = ring
    ring_normals[..., 2] = (radius - radius) / height
    ring_normals /= np.linalg.norm(ring_normals, axis=-1)[:, None]
    side_normals = np.empty_like(side)
    side_normals[:] = ring_normals[None, ...]
    grid = np.arange(2 * n, dtype=np.uint32).reshape((2, n))
    quads = np.empty((1, sides, 2, 3), dtype=np.uint32)
    quads[:, :, 0, 0] = grid[np.arange(1)[:, None], np.arange(sides)[None, :]]
    quads[:, :, 0, 1] = quads[:, :, 0, 0] + 1
    quads[:, :, 0, 2] = quads[:, :, 0, 0] + n
    quads[:, :, 1, 0] = quads[:, :, 0, 0] + n + 1
    quads[:, :, 1, 1] = quads[:, :, 1, 0] - 1
    quads[:, :, 1, 2] = quads[:, :, 1, 0] - n
    groups = [(side.reshape((-1, 3)), side_normals.reshape((-1, 3)), quads.flatten())]
    for z, up in ((-height / 2, False), (height / 2, True)):
        cap = np.empty((1 + n, 3), dtype=np.float32)
        cap[0, :2] = [0.0, 0.0]
        cap[1:, :2] = ring * radius
        cap[..., 2] = z
        normals = np.zeros_like(cap, dtype=np.float32)
        normals[..., 2] = int(up) * 2.0 - 1.0
        rim = np.arange(n) + 1
        fan = np.empty((sides, 3), dtype=np.uint32)
        fan[:, 0] = rim[np.arange(sides)]
        fan[:, 1 + int(up)] = n
        fan[:, 2 - int(up)] = fan[:, 0] + 1
        groups.append((cap, normals, fan.flatten()))
    positions = np.concatenate([g[0] for g in groups])
    normals = np.concatenate([g[1] for g in groups])
    indices = np.concatenate([g[2] for g in groups])
    start = offset = 0
    for g in groups:
        indices[start:] += offset
        start += len(g[2])
        offset = len(g[0])
    return positions, normals, indices.reshape((-1, 3))


class Plain:
    """Textures to mean colours, once per texture (DF: the file has no image)."""

    def __init__(self):
        # Keyed by id, each entry holding its source: a template's mesh is dropped once it is
        # built, and a freed id would otherwise hand a later material the earlier one's colour.
        self.textures: dict[int, object] = {}
        self._done: dict[int, tuple[dict, dict]] = {}

    def material(self, mat: dict) -> dict:
        if id(mat) in self._done:
            return self._done[id(mat)][1]
        color = tuple(float(c) for c in mat["color"])
        pixels = mat.get("texture")
        if pixels is not None:
            self.textures[id(pixels)] = pixels
            mean = LUT[np.asarray(pixels)[..., :3]].reshape(-1, 3).mean(axis=0)
            color = (color[0] * mean[0], color[1] * mean[1], color[2] * mean[2], color[3])
        out = {"color": color, "roughness": float(mat["roughness"]),
               "metalness": float(mat["metalness"]), "double_sided": bool(mat["double_sided"]),
               "emissive": tuple(float(v) for v in (mat.get("emissive") or (0.0, 0.0, 0.0))),
               "vertex_color": mat.get("vertex_color")}
        if mat.get("blend"):
            out["blend"] = True
        self._done[id(mat)] = (mat, out)
        return out

    def prims(self, prims) -> list[tuple]:
        return [(p, n, i, self.material(m)) for p, n, i, m in prims]


class Builder:
    """The node and mesh lists of the file. A node is named by `special` (lamps, gauges, parts,
    templates, the roots); every other node gets `n<k>` when the file is written."""

    def __init__(self):
        self.nodes: list[dict] = []
        self.meshes: list[list[tuple]] = []

    def mesh(self, prims) -> int:
        self.meshes.append(prims)
        return len(self.meshes) - 1

    def node(self, **fields) -> int:
        self.nodes.append(dict(fields))
        return len(self.nodes) - 1

    def named(self) -> list[dict]:
        k = 0
        out = []
        for node in self.nodes:
            node = dict(node)
            if not node.get("name"):
                node["name"] = f"n{k}"
                k += 1
            out.append(node)
        return out


def vertex_prims(mesh, pale: bool, fade) -> list[tuple]:
    """An `item3d.ItemMesh` as one primitive with linear vertex colours, a pale one mixed first."""
    colors = np.asarray(mesh.colors, np.float32).copy()
    if pale:
        colors[:, :3] = fade(colors[:, :3])
    colors[:, :3] = to_linear(colors[:, :3])
    material = {"color": (1.0, 1.0, 1.0, 1.0), "roughness": 0.7, "metalness": 0.0,
                "double_sided": False, "vertex_color": colors}
    return [(mesh.positions, mesh.normals, mesh.indices, material)]


def template_nodes(out: Builder, sampler, templates: list[tuple], plain: Plain,
                   credits: set) -> list[int]:
    """A `t<k>` node per run template key in *templates*, built by the renderer's own rules into
    *out*; a fleet's own mesh is a `t<k>` with one `t<k>:<j>` child per node of `read_glb`'s order.
    A shipped mesh's credit is added to *credits*. *sampler* is a `frames3d.ViewSampler`."""
    from nagasim.scene import item3d, people3d, scene3d

    seam = provider()
    share, target = seam.pad_fade()
    status = seam.palette().status

    def fade(rgb):
        return item3d.faded(rgb, share, target)

    def faded_material(mat: dict) -> dict:
        linear = mat["color"]
        srgb = fade(np.array([people3d.encode_srgb(float(c)) for c in linear[:3]]))
        return {**mat, "color": (*linear_rgb(tuple(float(c) for c in srgb)), linear[3])}

    nodes = []
    for k, key in enumerate(templates):
        name = f"t{k}"
        kind = key[0]
        if kind == "disc":
            _kind, e_type, pale = key
            rgb = np.array(srgb_triple(sampler.color(e_type)))
            if pale:
                rgb = fade(rgb)
            positions, normals, indices = cylinder(scene3d.TOKEN_RADIUS_M, 0.04, 20)
            disc = (*baked(positions, normals, flat_matrix()), indices)
            material = {"color": (*linear_rgb(tuple(float(c) for c in rgb)), 1.0),
                        "roughness": 0.5, "metalness": 0.0, "double_sided": False}
            nodes.append(out.node(name=name, mesh=out.mesh([(*disc, material)])))
        elif kind == "item":
            _kind, e_type, size, form, seated, pale = key
            prims = None
            if form == "prop":
                path = seam.prop_mesh_path(sampler.sizes.meshes, e_type)
                prims = _prop(path, pale, plain, faded_material) if path else None
                if prims and (credit := seam.thirdparty_credit(path)):
                    credits.add(credit)
            if prims is None:
                rgb = srgb_triple(sampler.color(e_type))
                wear = (getattr(sampler.sizes, "looks", None) or {}).get(str(e_type).upper())
                prims = vertex_prims(item3d.item_mesh(form, size, rgb, seated, wear), pale, fade)
            nodes.append(out.node(name=name, mesh=out.mesh(prims)))
        elif kind == "box":
            _kind, color, w, h, d, pale, *form = key     # a solid member names its form (D1850)
            mesh = item3d.box_mesh(w, h, d, srgb_triple(color), *form)
            nodes.append(out.node(name=name, mesh=out.mesh(vertex_prims(mesh, pale, fade))))
        elif kind == "vehicle":
            _kind, state, length = key
            color = status.get(state, status["off"])
            box = floor_box(length, scene3d.MOVER_HEIGHT_M, length * scene3d.MOVER_WIDTH_SHARE, color)
            nodes.append(out.node(name=name, mesh=out.mesh([(*box[:3],
                                                             {**box[3], "roughness": 0.6})])))
        elif kind == "person":         # D1714: a staff unit in its role's colours and pose
            mesh = out.mesh(vertex_prims(people3d.look_mesh(key), False, fade))
            nodes.append(out.node(name=name, mesh=mesh))
        elif kind == "mesh":
            _kind, path, scale = key
            parts = []
            for j, (_part, matrix, prims) in enumerate(read_glb(path)):
                parts.append(out.node(name=f"{name}:{j}", mesh=out.mesh(plain.prims(prims)),
                                      matrix=np.asarray(matrix, float).T.reshape(-1).tolist()))
            if credit := seam.thirdparty_credit(path):
                credits.add(credit)
            nodes.append(out.node(name=name, children=parts, scale=[float(scale)] * 3))
        else:
            raise ValueError(f"A template of kind {str(kind)[:20]!r} cannot be written.")
    return nodes


def _prop(path: str, pale: bool, plain: Plain, faded_material) -> list[tuple] | None:
    """A prop's shipped mesh as one node's primitives, each node's matrix baked in, without its
    `lamp` node (an item has no state for it to show); None when it does not load."""
    try:
        nodes = read_glb(path)
    except (OSError, ValueError):
        return None
    prims = []
    for name, matrix, node_prims in nodes:
        if name == "lamp":
            continue
        for positions, normals, indices, mat in node_prims:
            p, n = baked(positions, normals, matrix)
            mat = plain.material(mat)
            prims.append((p, n, indices, faded_material(mat) if pale else mat))
    return prims or None
