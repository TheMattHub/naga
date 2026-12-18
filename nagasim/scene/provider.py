"""The engine's one seam to an installed product's look (D2093): library meshes and assets, the
theme's colours, the floor plan raster, the wall colour and the texture codec.

The engine draws a library block as its tile and an item as its generated form when no product is
installed (`NullProvider`). An installed `product` declares `ProductProvider` under the entry
point group `nagasim.scene`, name `provider`, so engine code that draws the scene gets the real
meshes with no import of the product by hand (the engine's own glTF export, D2101). One slot, not a registry: one product
fills it, and `set_provider` overrides it. With NAGASIM_NO_PLUGINS=1 (`naga --no-plugins`) no
entry point is loaded; an explicit `set_provider` still is.

Every method takes and returns plain data (dicts, strings, paths, numpy arrays); `discover()`'s
items are opaque handles the engine only passes back (`find_asset`, `declared_rack`).
"""
from __future__ import annotations

import importlib.metadata
import io
import logging
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

import numpy as np

__all__ = ["AssetProvider", "Palette", "DEFAULT_PALETTE", "NullProvider", "model_plan",
           "provider", "set_provider"]

log = logging.getLogger(__name__)

@dataclass(frozen=True)
class Palette:
    """The theme colours the moved 3D code reads (closure.txt's seam reads): `key` names the theme,
    which picks a mesh's themed guise; `link` colours the links ("#RRGGBB"); `status` maps an asset
    state to its lamp colour."""

    key: str
    link: str
    status: dict


# The editor's default theme (Studio Light), literal here because the engine cannot import the
# product's theme module; `tests/test_scene_provider.py` checks it has not drifted.
DEFAULT_PALETTE = Palette(
    key="studio_light", link="#4A5568",
    status=MappingProxyType({"idle": "#B8C0CC", "busy": "#2ECC71", "down": "#FF4D4F",
                             "off": "#6B7280", "blocked": "#FFB020"}))

# Studio Light's pale pad mix (`render3d.pad_fade`): the share and the colour it mixes toward.
PAD_FADE_LIGHT = 0.6
PAD_FADE_LIGHT_TO = "#8F949A"

# The floor plans the engine sizes by itself, read by their suffix's format only (#2036: a file's
# name, not its content, picks the reader, as Qt's reader is pinned in the product).
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_SUFFIXES = (".jpg", ".jpeg")
# Every frame header, baseline to arithmetic lossless; 0xC4, 0xC8 and 0xCC are not frames.
_JPEG_SOF = (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF)
_JPEG_SEGMENTS = 256                    # markers scanned before the frame: a bound, not a format rule


class AssetProvider(Protocol):
    """What the 3D scene asks the product. Signatures are `product.libraries`' own
    (one method per call the moved 3D code makes); `document` is a `nagasim` ModelDocument."""

    def discover(self) -> list: ...
    def mesh_path(self, document, definition: str) -> Path | None: ...
    def mesh_file(self, key: str, theme: str = "") -> Path | None: ...
    def mesh_manifest(self) -> dict: ...
    def provenance_of(self, document, definition: str) -> dict: ...
    def asset_3d_mesh(self, ref: str, theme: str = "") -> Path | None: ...
    def find_asset(self, library_id: str, asset_id: str, libraries=None) -> tuple: ...
    def asset_look(self, provenance: dict) -> dict: ...
    def level_fill(self, document, block: str) -> dict | None: ...
    def graphics_of(self, document, definition: str) -> dict: ...
    def thirdparty_credit(self, path) -> str | None: ...
    def declared_rack(self, document, block: str, libraries=None) -> Any: ...
    def rack_fault(self, rack) -> str | None: ...
    def shipped_mesh_entry(self, key: str) -> dict: ...
    def kit_mesh_path(self, part: str) -> Path | None: ...
    def palette(self) -> Palette: ...
    def floor_size(self, document) -> tuple[int, int] | None: ...
    def wall_colour(self, building: dict, finish=None) -> str: ...
    def decode_image(self, raw: bytes, mime: str) -> np.ndarray | None: ...
    def encode_png(self, pixels: np.ndarray) -> bytes | None: ...
    def pad_fade(self) -> tuple[float, tuple[float, float, float]]: ...
    def prop_mesh_path(self, meshes, e_type: str) -> str | None: ...


class NullProvider:
    """No library and no mesh: a library block draws as its tile, an item as its generated form,
    a textured mesh in its base colour. Never raises on model data (Review Focus 5)."""

    def discover(self) -> list:
        return []

    def mesh_path(self, document, definition: str) -> Path | None:
        return None

    def mesh_file(self, key: str, theme: str = "") -> Path | None:
        return None

    def mesh_manifest(self) -> dict:
        return {}

    def provenance_of(self, document, definition: str) -> dict:
        return {}       # a hand-built definition's answer: callers read `.get("library")` off it

    def asset_3d_mesh(self, ref: str, theme: str = "") -> Path | None:
        return None

    def find_asset(self, library_id: str, asset_id: str, libraries=None) -> tuple:
        return None, None

    def asset_look(self, provenance: dict) -> dict:
        return {}

    def level_fill(self, document, block: str) -> dict | None:
        return None

    def graphics_of(self, document, definition: str) -> dict:
        return {}

    def thirdparty_credit(self, path) -> str | None:
        return None

    def declared_rack(self, document, block: str, libraries=None) -> Any:
        return None

    def rack_fault(self, rack) -> str | None:
        return None

    def shipped_mesh_entry(self, key: str) -> dict:
        return {}

    def kit_mesh_path(self, part: str) -> Path | None:
        return None       # a kit piece draws as its boxes

    def palette(self) -> Palette:
        return DEFAULT_PALETTE

    def floor_size(self, document) -> tuple[int, int] | None:
        """(width, height) in pixels of a PNG (IHDR) or JPEG (any SOF frame) floor plan, from its
        header; None for no plan, a UNC share, an SVG or any other format, or a header that does
        not read as its suffix says, or a file `netguard.read_caller_file` refuses (a link, device,
        stream or FIFO, or over `player.MAX_FLOOR_BYTES`, the HTML player's own cap). The model
        names the path, so it is confined to the model's folder (`model_plan`): a document with no
        path sizes nothing. Never raises (Review Focus 5)."""
        path = model_plan(document)
        if path is None:
            return None
        from nagasim import netguard
        from nagasim.player import MAX_FLOOR_BYTES

        suffix = path.suffix.lower()
        if suffix not in (".png", *JPEG_SUFFIXES):
            return None
        try:
            data = netguard.read_caller_file(path, max_bytes=MAX_FLOOR_BYTES, what="the floor plan")
            f = io.BytesIO(data)
            size = _png_size(f) if suffix == ".png" else _jpeg_size(f)
        except (netguard.GuardError, OSError, ValueError, struct.error) as exc:
            log.info("floor plan %s not sized for the 3D scene: %s", path, exc)
            return None
        return size if size and size[0] > 0 and size[1] > 0 else None

    def wall_colour(self, building: dict, finish=None) -> str:
        """The building's own face colour (its palette token resolved); a library *finish* is the
        product's to name, so it is ignored here."""
        from nagasim import buildingplan

        return buildingplan.colour(building, buildingplan.walls_style(building)["face_color"])

    def decode_image(self, raw: bytes, mime: str) -> np.ndarray | None:
        return None

    def encode_png(self, pixels: np.ndarray) -> bytes | None:
        return None

    def pad_fade(self) -> tuple[float, tuple[float, float, float]]:
        """(share, sRGB target 0..1) a pale pad item is mixed by: Studio Light's (D1499), literal
        here as `DEFAULT_PALETTE` is; `tests/test_scene_provider.py` checks it has not drifted."""
        from nagasim.scene.templates import srgb_triple

        return PAD_FADE_LIGHT, srgb_triple(PAD_FADE_LIGHT_TO)

    def prop_mesh_path(self, meshes, e_type: str) -> str | None:
        return None       # no shipped meshes: a prop draws as its generated form


def model_plan(document) -> Path | None:
    """*document*'s floor plan confined to its model's folder (`netguard.confine_plan`), or None; a
    document with no path (an unsaved model, a study's layout) names no plan the engine reads."""
    from nagasim import netguard

    background = getattr(document, "background", None)
    if callable(background):
        background = background()
    path = document.background_abs_path() if background else None
    # `background_abs_path` is already joined to the model's folder (or the working folder, for
    # a model loaded by a relative path), so it is made absolute as it stands.
    return netguard.confine_plan(os.path.abspath(path), getattr(document, "path", None)) if path else None


def _png_size(f) -> tuple[int, int] | None:
    head = f.read(24)
    if len(head) < 24 or not head.startswith(PNG_MAGIC) or head[12:16] != b"IHDR":
        return None
    return struct.unpack(">II", head[16:24])


def _jpeg_size(f) -> tuple[int, int] | None:
    if f.read(2) != b"\xff\xd8":
        return None
    for _ in range(_JPEG_SEGMENTS):
        byte = f.read(1)
        while byte == b"\xff":             # fill bytes before a marker
            marker = f.read(1)
            if marker != b"\xff":
                break
        else:
            return None                     # not at a marker: not a JPEG we read
        code = marker[0] if marker else -1
        if code < 0 or code == 0xD9:
            return None
        if 0xD0 <= code <= 0xD7 or code == 0x01:
            continue                        # standalone markers carry no length
        length = struct.unpack(">H", f.read(2))[0]
        if code in _JPEG_SOF:
            _precision, height, width = struct.unpack(">BHH", f.read(5))
            return width, height
        f.seek(length - 2, 1)
    return None


_explicit: AssetProvider | None = None
_found: AssetProvider | None = None     # the entry point's provider (or the null one), looked up once


def set_provider(p: AssetProvider | None) -> None:
    """Make *p* the provider; None clears the choice, so `provider()` falls back to the
    installed product's entry point, else `NullProvider`."""
    global _explicit
    _explicit = p


def provider() -> AssetProvider:
    """The explicit provider, else the `nagasim.scene` entry point named `provider` (loaded on
    the first call, unless NAGASIM_NO_PLUGINS=1), else `NullProvider`."""
    global _found
    if _explicit is not None:
        return _explicit
    if _found is None:
        _found = _from_entry_point() or NullProvider()
    return _found


def _from_entry_point() -> AssetProvider | None:
    # Lazy: `nagasim.plugins` loads the block registry, which importing the seam must not pay for.
    from nagasim.plugins import NO_PLUGINS_ENV

    if os.environ.get(NO_PLUGINS_ENV) == "1":
        return None
    try:
        eps = [ep for ep in importlib.metadata.entry_points().select(group="nagasim.scene")
               if ep.name == "provider"]
    except Exception as exc:  # pragma: no cover - defensive, as plugins._load_entry_points
        log.warning("could not read the scene provider entry point: %s", exc)
        return None
    if not eps:
        return None
    ep = eps[0]
    if len(eps) > 1:
        # One slot: the first is used; naming every one lets the person see which install won.
        log.warning("%d scene providers are installed (%s); using %s", len(eps),
                    ", ".join(e.value for e in eps), ep.value)
    try:
        loaded = ep.load()()
        log.info("scene provider %s loaded", ep.value)
        return loaded
    except Exception as exc:
        # A broken product install must not stop an engine export: it draws tiles instead.
        log.warning("scene provider %s failed to load: %s", ep.value, exc)
        return None
