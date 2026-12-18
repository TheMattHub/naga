"""The block family colour table, Qt-free (M4, D2069): the untinted fill of each block type.

`ui/style.py` tints these into the active theme (QColor); the 3D scene gathering and the glTF export
read the plain hex strings here, so `product.scene` needs no `product.ui` for a block's colour.
"""
from __future__ import annotations

from nagasim.core.block_registry import BLOCK_REGISTRY

# Block fills by FAMILY (PHASE5 look pass): blocks with the same purpose share a
# hue, different families sit clearly apart (tests/test_ui_look.py checks the
# distance in every theme). The hues are the icon set's (LIBRARY_COLORS, the
# lamps), lifted toward white so black text reads on Studio Light; each theme
# still tints them with its `fill_mix`. They replaced the 1990s Arena palette
# (#FFFF00, #9CFC9F, #805E73...), which clashed with the saturated asset icons.
FAMILY_FILLS = {
    "source": "#7DD08A",      # flow enters: green
    "sink": "#F28B82",        # flow leaves: coral (#111: never two green pills)
    "work": "#7EABF7",        # takes time on a resource: blue
    "resource": "#B3CDFA",    # seize / release: the work blue, one step lighter
    "control": "#F7D154",     # decides or waits: yellow
    "group": "#C49AEE",       # batches, splits, copies, matches: violet
    "stats": "#FFA45C",       # records: orange
    "move": "#6CCDD4",        # stations, transfers, conveyors, buffers: teal
    "data": "#F59DC4",        # writes attributes and variables: pink
    "container": "#D5CFC3",   # a submodel: neutral sand, its glyph says the rest
}
# Family and shape are declared once, on each type's own BlockSpec
# (BlockSpec.family/.shape, ARCH-REVIEW B3, D35): adding a block no longer
# means also editing a table here. A spec that leaves `family` blank (a
# plugin that only sets `ui.color` below, or forgets it) falls back to
# "container", the same neutral default `block_color` always used for an
# unknown type; an unrecognised family string falls back the same way rather
# than raising a KeyError.
BLOCK_FAMILY = {t: spec.family or "container" for t, spec in BLOCK_REGISTRY.items()}
_DEFAULT_FILL = FAMILY_FILLS["container"]
_FILLS = {t: FAMILY_FILLS.get(f, _DEFAULT_FILL) for t, f in BLOCK_FAMILY.items()}


def plugin_ui(type_name: str):
    """A plugin block's BlockUi metadata (ROADMAP 2.4 D), or None -- every
    built-in BlockSpec has `ui=None`, so this only ever fires for a plugin."""
    spec = BLOCK_REGISTRY.get(type_name.upper())
    return getattr(spec, "ui", None) if spec is not None else None


def family_fill(type_name: str) -> str:
    """The family colour of a built-in type (the neutral default for an unknown one)."""
    return _FILLS.get(type_name.upper(), _DEFAULT_FILL)


def base_fill(type_name: str) -> str:
    """The untinted family (or plugin) colour of *type_name*."""
    ui = plugin_ui(type_name)
    return str(ui.color) if ui is not None else family_fill(type_name)
