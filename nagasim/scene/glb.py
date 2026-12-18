"""GLB read and write, numpy only (PHASE7 7.9, D421, D423).

The reader serves the 3D view (shipped and user meshes) and the scene export's exit
check; the writer serves the scene export. A GLB from a user's library is untrusted:
`read_glb` check the container before it slices anything, follows no URI, honours no
extension, and reads only indexed triangle meshes with PBR materials: factors, an
embedded base-colour, normal and metallic-roughness textures (PNG or JPEG, size checked
before it is decoded), UVs and vertex colours. Other maps, skins and animations are
ignored. Why not pygfx's loader: it needs gltflib and four more packages, and it can fetch
URIs a file names (the netguard rule for a new I/O surface).
"""
from __future__ import annotations

import functools
import json
import struct
from pathlib import Path

import numpy as np

__all__ = ["split_glb", "pack_glb", "read_glb", "write_glb", "dump_glb", "parse_glb", "node_names",
           "build_glb", "make_material", "to_linear", "vertex_normals", "MAX_GLB_BYTES",
           "MAX_TRIANGLES", "MAX_TEXTURE_SIDE", "MAX_TEXTURES", "MAX_TEXTURE_BYTES"]

MAX_GLB_BYTES = 32 * 1024 * 1024
MAX_TRIANGLES = 200_000
MAX_TEXTURE_SIDE = 2048
MAX_TEXTURES = 64
MAX_TEXTURE_BYTES = 128 * 1024 * 1024     # all decoded textures of one file together
MAX_NODES = 10_000          # mesh nodes and primitives are counted per use (I1)
MAX_PRIMITIVES = 20_000

_JSON, _BIN = 0x4E4F534A, 0x004E4942
_COMPONENTS = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def split_glb(data: bytes) -> tuple[dict, bytes]:
    """The JSON document and the BIN bytes of a GLB container. Checks the container only
    (magic, version, declared length, chunk bounds); no size cap, no extension policy."""
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError("not a GLB file")
    version, length = struct.unpack_from("<II", data, 4)
    if version != 2 or length != len(data):
        raise ValueError("GLB header does not match the file (version 2, declared length)")
    json_len, json_type = struct.unpack_from("<II", data, 12)
    if json_type != _JSON or 20 + json_len > len(data):
        raise ValueError("GLB without a JSON chunk in bounds")
    try:
        doc = json.loads(data[20:20 + json_len])
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"GLB JSON chunk is not JSON ({exc})") from None
    if not isinstance(doc, dict):
        raise ValueError("GLB JSON chunk is not an object")
    offset = 20 + json_len
    binary = b""
    if offset + 8 <= len(data):
        bin_len, bin_type = struct.unpack_from("<II", data, offset)
        if bin_type != _BIN or offset + 8 + bin_len > len(data):
            raise ValueError("GLB binary chunk out of bounds")
        binary = data[offset + 8:offset + 8 + bin_len]
    return doc, binary


def pack_glb(doc: dict, binary: bytes) -> bytes:
    """A GLB container from a JSON document and BIN bytes: the JSON chunk padded with spaces,
    the BIN chunk with zeros, both to 4 bytes (glTF 2.0); no BIN chunk when `binary` is empty."""
    text = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode("ascii")
    text += b" " * (-len(text) % 4)
    binary = bytes(binary) + b"\0" * (-len(binary) % 4)
    total = 12 + 8 + len(text) + (8 + len(binary) if binary else 0)
    out = [struct.pack("<4sII", b"glTF", 2, total), struct.pack("<II", len(text), _JSON), text]
    if binary:
        out += [struct.pack("<II", len(binary), _BIN), binary]
    return b"".join(out)


def _chunks(data: bytes) -> tuple[dict, bytes]:
    if len(data) > MAX_GLB_BYTES:
        raise ValueError(f"GLB larger than {MAX_GLB_BYTES // (1024 * 1024)} MB")
    doc, binary = split_glb(data)
    if any("uri" in b for b in doc.get("buffers", []) + doc.get("images", [])):
        raise ValueError("GLB names an external buffer or image")
    if doc.get("extensionsRequired"):
        raise ValueError("GLB requires extensions: " + ", ".join(map(str, doc["extensionsRequired"])))
    return doc, binary


def node_names(data: bytes) -> set[str]:
    """The names of the mesh nodes of a GLB, from its JSON chunk alone (no accessor is
    read, no image decoded): the cheap check that a rig names parts the file has."""
    try:
        doc, _binary = _chunks(data)
        return {str(n.get("name", "")) for n in doc.get("nodes", []) if "mesh" in n}
    except (KeyError, IndexError, TypeError, AttributeError, RecursionError) as exc:
        raise ValueError(f"GLB is malformed ({type(exc).__name__})") from None


def _finite(positions: np.ndarray) -> np.ndarray:
    if not np.isfinite(positions).all():
        raise ValueError("GLB positions are not finite numbers")
    return positions


def _triangles(indices: np.ndarray, vertices: int) -> np.ndarray:
    if indices.size % 3 or indices.size == 0 or int(indices.max()) >= vertices:
        raise ValueError("GLB indices do not make triangles of its vertices")
    return indices.astype(np.uint32).reshape(-1, 3)


def _rgba(array: np.ndarray, key: str, n: int) -> np.ndarray:
    """Vertex colours always RGBA; UVs pass through."""
    if key == "vertex_color" and array.shape[1] == 3:
        return np.hstack([array, np.ones((n, 1), np.float32)])
    return array


def _decode_image(raw: bytes, mime: str) -> np.ndarray | None:
    """An embedded PNG or JPEG as RGBA uint8 (h, w, 4), or None when the scene provider decodes
    none (the mesh then draws in its base colour). The type and magic are checked here, for any
    provider; the decode (Qt today) is the provider's, imported here so that a factor-only GLB
    never loads it."""
    magic = {"image/png": b"\x89PNG\r\n\x1a\n", "image/jpeg": b"\xff\xd8\xff"}
    if mime not in magic:
        raise ValueError(f"GLB texture type {mime!r} is not PNG or JPEG")
    if not raw.startswith(magic[mime]):
        raise ValueError(f"GLB texture bytes do not match their declared type {mime}")
    from nagasim.scene.provider import provider
    return provider().decode_image(raw, mime)


def read_glb(path) -> list[tuple]:
    """`[(node name, 4x4 local matrix, [(positions, normals, indices, material), ...])]`
    for every node with a mesh; `material` is `{"color": linear RGBA, "roughness",
    "metalness", "double_sided", "emissive" (linear rgb), "name" (the material's, or None),
    "texture", "normal_map" and "mr_map" (metallic-roughness: green and blue; RGBA uint8 or
    None), "normal_scale", "uv" (float32 n x 2 or None), "vertex_color" (float32 n x 4 or
    None)}`. Raises ValueError, and only that (besides OSError for the read), on anything
    outside that contract."""
    return parse_glb(Path(path).read_bytes())


def plan_box(path) -> tuple[float, float, float, float] | None:
    """`(xmin, zmin, xmax, zmax)` in metres of the mesh file *path* seen from above, in its own
    frame (every node's positions through its matrix, as `render3d` draws them), or None when
    it cannot be read. Read once per file and change (checkpoint fix: the count label clears a
    block's drawn mesh, not only its footprint)."""
    bounds = _file_bounds(path)
    if bounds is None:
        return None
    low, high = bounds
    return low[0], low[2], high[0], high[2]


def mesh_top(path) -> float | None:
    """The height in metres of the top of the mesh file *path* (its bounding box, every node
    through its matrix, glTF y up), or None when it cannot be read. Read once per file and change."""
    bounds = _file_bounds(path)
    return None if bounds is None else bounds[1][1]


def mesh_peak(path) -> tuple[float, float, float] | None:
    """`(x, y, z)` in metres of the highest point of the mesh file *path* in its own frame (of the
    vertices within 1 cm of its top, the one nearest their middle), or None when it cannot be
    read. Read once per file and change."""
    try:
        stat = Path(path).stat()
    except (OSError, TypeError, ValueError):
        return None
    return _peak(str(path), stat.st_mtime_ns, stat.st_size)


@functools.lru_cache(maxsize=512)
def _peak(path: str, _mtime_ns: int, _size: int) -> tuple[float, float, float] | None:
    try:
        nodes = read_glb(path)
    except (OSError, ValueError):
        return None
    points = [np.asarray(positions, dtype=float) @ np.asarray(m, float)[:3, :3].T + np.asarray(m, float)[:3, 3]
              for _name, m, prims in nodes for positions, *_rest in prims if len(positions)]
    if not points:
        return None
    every = np.vstack(points)
    top = every[every[:, 1] >= every[:, 1].max() - 0.01]
    # The top vertex nearest the top's middle: a ring-shaped top's middle is air.
    mid = top[:, [0, 2]].mean(axis=0)
    x, _y, z = top[np.argmin(np.hypot(top[:, 0] - mid[0], top[:, 2] - mid[1]))]
    return float(x), float(every[:, 1].max()), float(z)


def _file_bounds(path) -> tuple[tuple, tuple] | None:
    try:
        stat = Path(path).stat()
    except (OSError, TypeError, ValueError):
        return None
    return _bounds(str(path), stat.st_mtime_ns, stat.st_size)


@functools.lru_cache(maxsize=512)
def _bounds(path: str, _mtime_ns: int, _size: int) -> tuple[tuple, tuple] | None:
    """((xmin, ymin, zmin), (xmax, ymax, zmax)) of the mesh file, or None."""
    try:
        nodes = read_glb(path)
    except (OSError, ValueError):
        return None
    lows, highs = [], []
    for _name, matrix, prims in nodes:
        m = np.asarray(matrix, dtype=float)
        for positions, *_rest in prims:
            if len(positions):
                points = np.asarray(positions, dtype=float) @ m[:3, :3].T + m[:3, 3]
                lows.append(points.min(axis=0))
                highs.append(points.max(axis=0))
    if not lows:
        return None
    low, high = np.min(lows, axis=0), np.max(highs, axis=0)
    return tuple(float(v) for v in low), tuple(float(v) for v in high)


def parse_glb(data: bytes, max_triangles: int | None = None) -> list[tuple]:
    """`read_glb` on bytes already in memory (install checks the bytes it then copies).
    `max_triangles` is the shipped limit unless the importer, which simplifies what it reads, raises it.
    The default is read at call time, so `MAX_TRIANGLES` stays the one setting."""
    try:
        return _parse(data, MAX_TRIANGLES if max_triangles is None else max_triangles)
    except (KeyError, IndexError, TypeError, AttributeError, RecursionError, OverflowError) as exc:
        # A hostile JSON chunk reaches every one of these; callers get one error type.
        raise ValueError(f"GLB is malformed ({type(exc).__name__})") from None


def _parse(data: bytes, max_triangles: int) -> list[tuple]:
    doc, binary = _chunks(data)
    budget = {"vertices": 0, "triangles": 0, "primitives": 0, "texture_bytes": 0}
    reads = {"vertices": 0, "triangles": 0, "primitives": 0}      # per primitive read, in `mesh`

    def accessor(index, kinds, components):
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        if acc["type"] not in kinds or acc["componentType"] not in components:
            raise ValueError("GLB accessor has a type this reader does not use for that attribute")
        width = _WIDTH[acc["type"]]
        dtype = np.dtype(_COMPONENTS[acc["componentType"]])
        if view.get("byteStride", dtype.itemsize * width) != dtype.itemsize * width:
            raise ValueError("interleaved GLB buffers are not supported")
        count = int(acc["count"])
        start = int(view.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        end = start + count * width * dtype.itemsize
        view_end = int(view.get("byteOffset", 0)) + int(view["byteLength"])
        if count < 1 or start < 0 or end > view_end or view_end > len(binary):
            raise ValueError("GLB accessor is empty or reads outside its buffer")
        array = np.frombuffer(binary, dtype, count * width, start)      # a view: no copy yet
        return array.reshape(-1, width) if width > 1 else array

    images: dict = {}

    def texture(index):
        """Decoded base-colour texture `index` (a glTF texture), once per file."""
        image_index = doc["textures"][index]["source"]
        if image_index not in images:
            if len(images) >= MAX_TEXTURES:
                raise ValueError(f"GLB has more than {MAX_TEXTURES} textures")
            image = doc["images"][image_index]
            view = doc["bufferViews"][image["bufferView"]]
            start, length = int(view.get("byteOffset", 0)), int(view["byteLength"])
            if start < 0 or length < 1 or start + length > len(binary):
                raise ValueError("GLB image reads outside its buffer")
            pixels = _decode_image(binary[start:start + length], str(image.get("mimeType", "")))
            budget["texture_bytes"] += 0 if pixels is None else pixels.nbytes
            if budget["texture_bytes"] > MAX_TEXTURE_BYTES:
                raise ValueError("GLB textures are too large together (texture byte budget)")
            images[image_index] = pixels
        return images[image_index]

    converted: dict = {}        # (accessor, tag) -> array: a shared accessor is copied once

    def once(key, make):
        if key not in converted:
            converted[key] = make()
        return converted[key]

    def scaled(index, kinds):
        """A float32 attribute: floats as they are, 8/16-bit integers only when the
        accessor says `normalized` (glTF), mapped to 0..1."""
        array = accessor(index, kinds, (5121, 5123, 5126))
        if array.dtype == np.float32:
            return array.astype(np.float32)
        if not doc["accessors"][index].get("normalized"):
            raise ValueError("GLB integer UV or colour accessor is not normalized")
        return array.astype(np.float32) / float(np.iinfo(array.dtype).max)

    def declared(index):
        return int(doc["accessors"][index]["count"])

    def material(index):
        entry = doc["materials"][index] if index is not None else {}
        pbr = entry.get("pbrMetallicRoughness", {})
        color = tuple(float(c) for c in pbr.get("baseColorFactor", (1.0, 1.0, 1.0, 1.0)))
        if len(color) != 4:
            raise ValueError("GLB baseColorFactor needs 4 numbers")
        emissive = tuple(float(c) for c in entry.get("emissiveFactor", (0.0, 0.0, 0.0)))
        if len(emissive) != 3:
            raise ValueError("GLB emissiveFactor needs 3 numbers")
        tex = pbr.get("baseColorTexture")
        normal, rough = entry.get("normalTexture"), pbr.get("metallicRoughnessTexture")
        return {"color": color,
                "roughness": float(pbr.get("roughnessFactor", 1.0)),
                "metalness": float(pbr.get("metallicFactor", 1.0)),
                "double_sided": bool(entry.get("doubleSided", False)),
                "emissive": emissive,
                "texture": None if tex is None else texture(tex["index"]),
                "normal_map": None if normal is None else texture(normal["index"]),
                "normal_scale": float(normal.get("scale", 1.0)) if normal else 1.0,
                "mr_map": None if rough is None else texture(rough["index"]),
                "uv": None, "vertex_color": None, "name": entry.get("name"),
                "unset": index is None}      # the primitive names no material (all defaults)

    def mesh(index):
        """One mesh's primitives, read and checked once however many nodes use it."""
        prims = []
        for prim in doc["meshes"][index]["primitives"]:
            attrs = prim["attributes"]
            if prim.get("mode", 4) != 4 or "POSITION" not in attrs:
                raise ValueError("only indexed triangle meshes are supported")
            # Budgets first, from the declared counts and per primitive USE (a hundred
            # primitives sharing one big accessor count a hundred times), before any
            # array is read or copied.
            accessor(attrs["POSITION"], ("VEC3",), (5126,))       # a view: checks bounds, copies nothing
            n = declared(attrs["POSITION"])
            for attr in ("NORMAL", "TEXCOORD_0", "COLOR_0"):
                if attr in attrs and declared(attrs[attr]) != n:
                    raise ValueError(f"GLB {attr} and POSITION differ in count")
            reads["vertices"] += n
            reads["triangles"] += (declared(prim["indices"]) if "indices" in prim else n) // 3
            reads["primitives"] += 1
            if reads["triangles"] > max_triangles or reads["vertices"] > 3 * max_triangles:
                raise ValueError(f"GLB has more than {max_triangles} triangles")
            if reads["primitives"] > MAX_PRIMITIVES:
                raise ValueError(f"GLB has more than {MAX_PRIMITIVES} primitives")

            def vertex_array(attr):
                return once((attrs[attr], "f32"), lambda: accessor(attrs[attr], ("VEC3",), (5126,))
                            .astype(np.float32))
            positions = once((attrs["POSITION"], "pos"), lambda: _finite(vertex_array("POSITION")))
            normals = vertex_array("NORMAL") if "NORMAL" in attrs else None
            if "indices" in prim:
                # the key carries n: validity depends on the vertex count of THIS primitive
                indices = once((prim["indices"], "idx", n), lambda: _triangles(
                    accessor(prim["indices"], ("SCALAR",), (5121, 5123, 5125)), n))
            else:
                indices = once(("arange", n), lambda: _triangles(np.arange(n, dtype=np.uint32), n))
            mat = material(prim.get("material"))
            for key, attr, kinds in (("uv", "TEXCOORD_0", ("VEC2",)),
                                     ("vertex_color", "COLOR_0", ("VEC3", "VEC4"))):
                if attr in attrs:
                    mat[key] = once((attrs[attr], key, n), lambda: _rgba(scaled(attrs[attr], kinds), key, n))
            if mat["uv"] is None:                           # nothing to map them with
                mat["texture"] = mat["normal_map"] = mat["mr_map"] = None
            prims.append((positions, normals, indices, mat))
        return prims

    cache: dict = {}
    nodes = []
    for node in doc.get("nodes", []):
        if "mesh" not in node:
            continue
        if len(nodes) >= MAX_NODES:
            raise ValueError(f"GLB has more than {MAX_NODES} mesh nodes")
        if node["mesh"] not in cache:
            cache[node["mesh"]] = mesh(node["mesh"])
        prims = cache[node["mesh"]]
        budget["primitives"] += len(prims)
        budget["vertices"] += sum(len(p[0]) for p in prims)
        budget["triangles"] += sum(len(p[2]) for p in prims)
        if budget["triangles"] > max_triangles or budget["vertices"] > 3 * max_triangles:
            raise ValueError(f"GLB has more than {max_triangles} triangles")
        if budget["primitives"] > MAX_PRIMITIVES:
            raise ValueError(f"GLB has more than {MAX_PRIMITIVES} primitives")
        if "matrix" in node:
            matrix = np.array(node["matrix"], float).reshape(4, 4).T     # glTF is column-major
        else:
            matrix = _compose(node.get("translation", (0, 0, 0)),
                              node.get("rotation", (0, 0, 0, 1)), node.get("scale", (1, 1, 1)))
        nodes.append((str(node.get("name", "")), matrix, prims))
    return nodes


def _compose(translation, rotation, scaling) -> np.ndarray:
    """The 4x4 matrix of a glTF node's translation, quaternion (x, y, z, w) and scale: pylinalg's
    `mat_compose` (0.6.8) step for step, so every number is the same, with numpy only (the
    engine wheel does not ship pylinalg)."""
    out = np.empty((4, 4))
    x, y, z, w = rotation
    x2 = x + x
    y2 = y + y
    z2 = z + z
    xx = x * x2
    xy = x * y2
    xz = x * z2
    yy = y * y2
    yz = y * z2
    zz = z * z2
    wx = w * x2
    wy = w * y2
    wz = w * z2

    scaling = np.asarray(scaling)
    if scaling.size == 1:
        scaling = np.broadcast_to(scaling, (3,))
    sx, sy, sz = scaling

    out[0, 0] = (1 - (yy + zz)) * sx
    out[1, 0] = (xy + wz) * sx
    out[2, 0] = (xz - wy) * sx
    out[3, 0:3] = 0

    out[0, 1] = (xy - wz) * sy
    out[1, 1] = (1 - (xx + zz)) * sy
    out[2, 1] = (yz + wx) * sy

    out[0, 2] = (xz + wy) * sz
    out[1, 2] = (yz - wx) * sz
    out[2, 2] = (1 - (xx + yy)) * sz

    out[0:3, 3] = translation
    out[3, 3] = 1
    return out


def write_glb(path, nodes: list[dict], meshes: list[list[tuple]], copyright: str = "") -> Path:
    """Write `dump_glb`'s bytes to *path*."""
    Path(path).write_bytes(dump_glb(nodes, meshes, copyright))
    return Path(path)


def dump_glb(nodes: list[dict], meshes: list[list[tuple]], copyright: str = "",
             extras: dict | None = None) -> bytes:
    """A GLB as bytes. `meshes[i]` is a list of `(positions, normals, indices, material)` as
    `read_glb` returns them; `nodes` are glTF node dicts (`name`, `translation`,
    `rotation`, `children`, `mesh` as an index into *meshes*); the roots are every node
    no other node lists as a child. *copyright* goes to `asset.copyright` (a credit, D1573),
    *extras* to `scenes[0].extras`. A material with `"blend": True` is see-through
    (`alphaMode` BLEND, its colour's alpha the opacity). The JSON chunk is ASCII.

    A primitive whose positions are int16 (normals int8) is written as `KHR_mesh_quantization`
    normalized attributes, each padded to a 4-byte stride as glTF asks, with indices at their
    smallest width; the dequantising transform is the caller's to put on the node (the page
    scene, `page3d.scene`). Float positions are written as before."""
    blob = bytearray()
    views, accessors, materials, gl_meshes, mat_index = [], [], [], [], {}
    textures, images, texture_ids = [], [], {}
    used_quantisation = False

    def add(array: np.ndarray, kind: str, component: int, target: int, normalized: bool = False) -> int:
        while len(blob) % 4:
            blob.append(0)
        stored, stride = array, {}
        if kind == "VEC3" and target == 34962 and array.dtype.itemsize < 4:
            # A vertex element starts on 4 bytes (glTF 2.0, 3.6.2.4): an int16 or int8 VEC3 gets
            # a pad column, and the view says its stride.
            stored = np.zeros((len(array), 4), array.dtype)
            stored[:, :3] = array
            stride = {"byteStride": 4 * array.dtype.itemsize}
        raw = np.ascontiguousarray(stored).tobytes()
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(raw), **stride, "target": target})
        blob.extend(raw)
        acc = {"bufferView": len(views) - 1, "componentType": component,
               "count": len(array), "type": kind}
        if kind == "VEC3" and target == 34962:
            # Bounds in the stored units (integers for a quantised one): three.js scales them.
            acc["min"] = array.min(axis=0).tolist()
            acc["max"] = array.max(axis=0).tolist()
        if normalized:
            acc["normalized"] = True
        accessors.append(acc)
        return len(accessors) - 1

    def add_texture(pixels: np.ndarray) -> int | None:
        from nagasim.scene.provider import provider
        png = provider().encode_png(pixels)
        if png is None:
            return None         # the provider writes no texture: the material keeps its factor
        while len(blob) % 4:
            blob.append(0)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(png)})
        blob.extend(png)
        images.append({"bufferView": len(views) - 1, "mimeType": "image/png"})
        textures.append({"source": len(images) - 1})
        return len(textures) - 1

    for prims in meshes:
        out = []
        for positions, normals, indices, mat in prims:
            pixels = mat.get("texture") if mat.get("uv") is not None else None
            emissive = tuple(mat.get("emissive") or (0.0, 0.0, 0.0))
            blend = bool(mat.get("blend"))
            key = (tuple(mat["color"]), mat["roughness"], mat["metalness"], mat["double_sided"],
                   emissive, None if pixels is None else id(pixels), blend)
            if key not in mat_index:
                mat_index[key] = len(materials)
                pbr = {"baseColorFactor": list(mat["color"]), "roughnessFactor": mat["roughness"],
                       "metallicFactor": mat["metalness"]}
                if pixels is not None:
                    if id(pixels) not in texture_ids:
                        texture_ids[id(pixels)] = add_texture(pixels)
                    if texture_ids[id(pixels)] is not None:
                        pbr["baseColorTexture"] = {"index": texture_ids[id(pixels)]}
                entry = {"pbrMetallicRoughness": pbr, "doubleSided": mat["double_sided"]}
                if any(emissive):
                    entry["emissiveFactor"] = list(emissive)
                if blend:
                    entry["alphaMode"] = "BLEND"
                materials.append(entry)
            quantised = np.asarray(positions).dtype == np.int16
            if quantised:
                attrs = {"POSITION": add(np.asarray(positions), "VEC3", 5122, 34962, True)}
                if normals is not None:
                    attrs["NORMAL"] = add(np.asarray(normals, np.int8), "VEC3", 5120, 34962, True)
            else:
                attrs = {"POSITION": add(np.asarray(positions, np.float32), "VEC3", 5126, 34962)}
                if normals is not None:
                    attrs["NORMAL"] = add(np.asarray(normals, np.float32), "VEC3", 5126, 34962)
            if mat.get("uv") is not None:
                attrs["TEXCOORD_0"] = add(np.asarray(mat["uv"], np.float32), "VEC2", 5126, 34962)
            if mat.get("vertex_color") is not None:
                rgba = np.clip(np.asarray(mat["vertex_color"], np.float32), 0, 1)
                attrs["COLOR_0"] = add(np.rint(rgba * 255).astype(np.uint8), "VEC4", 5121, 34962, True)
            flat = np.asarray(indices, np.uint32).reshape(-1)
            top = int(flat.max()) if flat.size else 0
            if quantised and top < 256:
                index = add(flat.astype(np.uint8), "SCALAR", 5121, 34963)
            elif top < 65536:
                index = add(flat.astype(np.uint16), "SCALAR", 5123, 34963)
            else:
                index = add(flat, "SCALAR", 5125, 34963)
            out.append({"attributes": attrs, "material": mat_index[key], "indices": index})
            used_quantisation = used_quantisation or quantised
        gl_meshes.append({"primitives": out})
    while len(blob) % 4:
        blob.append(0)
    children = {c for node in nodes for c in node.get("children", [])}
    quantisation = ({"extensionsUsed": ["KHR_mesh_quantization"],
                     "extensionsRequired": ["KHR_mesh_quantization"]} if used_quantisation else {})
    doc = {"asset": {"version": "2.0", "generator": "Naga", **({"copyright": copyright} if copyright else {})},
           **quantisation,
           "scene": 0, "scenes": [{"nodes": [i for i in range(len(nodes)) if i not in children],
                                   **({"extras": extras} if extras else {})}],
           "nodes": nodes, "meshes": gl_meshes, "materials": materials,
           **({"textures": textures, "images": images} if images else {}),
           "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
    text = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode("utf-8")
    text += b" " * (-len(text) % 4)
    length = 12 + 8 + len(text) + 8 + len(blob)
    return (struct.pack("<4sII", b"glTF", 2, length) + struct.pack("<II", len(text), _JSON) + text
            + struct.pack("<II", len(blob), _BIN) + bytes(blob))


# A part is `(name, [prim, ...])`; a prim is `(positions (n,3) f64, normals (n,3)|None,
# triangles (m,3) int, material dict)` in metres: what `meshimport` reads and the robot solids
# (`robotassets.solid_parts`) are built of.
def make_material(rgba, roughness=0.6, metalness=0.0):
    return {"color": tuple(float(c) for c in rgba), "roughness": roughness,
            "metalness": metalness, "double_sided": False}


def to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def vertex_normals(pos, tris):
    face = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    out = np.zeros_like(pos)
    for corner in range(3):
        for axis in range(3):
            out[:, axis] += np.bincount(tris[:, corner], weights=face[:, axis], minlength=len(pos))
    length = np.linalg.norm(out, axis=1, keepdims=True)
    return np.divide(out, length, out=np.zeros_like(out), where=length > 0)


def build_glb(parts: list) -> bytes:
    """The flat GLB of normalised parts, re-checked by `glb.parse_glb` before it is returned."""
    nodes, meshes = [], []
    for name, prims in parts:
        out = []
        for pos, nrm, tris, mat in prims:
            if nrm is None:
                nrm = vertex_normals(pos, tris)
            out.append((pos.astype(np.float32), nrm.astype(np.float32), tris.astype(np.uint32), mat))
        nodes.append({"name": name, "mesh": len(meshes)})
        meshes.append(out)
    data = dump_glb(nodes, meshes)      # in memory: a page build writes no file (final review M3)
    try:
        parse_glb(data)
    except ValueError as exc:
        raise ValueError(f"the converted mesh is not acceptable ({exc}); try a lower --max-triangles") from None
    return data
