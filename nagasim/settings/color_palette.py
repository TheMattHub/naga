""" Define a color palette to be combined with shapes to represent entities and blocks 
    Use coolors.co to find colour codes, then add to the dictionary at page bottom """
from __future__ import annotations

import re


# Primary colours
RED = "#FF0000"
GREEN = "#008000"
BLUE = "#0000FF"

# Secondary colours
YELLOW = "#FFFF00"
CYAN = "#00FFFF"
MAGENTA = "#FF00FF"

# Greys
WHITE = "#FFFFFF"
LIGHT_GRAY = "#D3D3D3"
GRAY = "#808080"
DARK_GRAY = "#404040"
BLACK = "#000000"

# A few extra colours
ORANGE = "#FFA500"
PINK = "#FFC0CB"
PURPLE = "#800080"
CHINESE_VIOLET = "#805E73"
BROWN = "#A52A2A"
LIME = "#00FF00"
NAVY = "#000080"
OLIVE = "#808000"

# Blues
CAROLINA_BLUE = "#87BCDE"
COLOMBIA_BLUE = "#AFD4E9"

# Greens
CELADON = "#BEEECC"
LIGHT_GREEN = "#9CFC9F"

# Warm tones (exit from the flow)
SALMON = "#F7B09B"

COLORS = {
    "RED": RED, "GREEN": GREEN, "BLUE": BLUE,
    "YELLOW": YELLOW, "CYAN": CYAN, "MAGENTA": MAGENTA,
    "WHITE": WHITE, "LIGHT_GRAY": LIGHT_GRAY, "GRAY": GRAY, "DARK_GRAY": DARK_GRAY, "BLACK": BLACK,
    "ORANGE": ORANGE, "PINK": PINK, "PURPLE": PURPLE, "CHINESE_VIOLET": CHINESE_VIOLET,
    "BROWN": BROWN, "LIME": LIME, "NAVY": NAVY, "OLIVE": OLIVE,
    "CAROLINA_BLUE": CAROLINA_BLUE, "COLOMBIA_BLUE": COLOMBIA_BLUE,
    "CELADON": CELADON, "LIGHT_GREEN": LIGHT_GREEN, "SALMON": SALMON
}

# Spellings of a palette grey that people also write (#2107): the same colour, not a new name.
ALIASES = {"GREY": "GRAY", "LIGHT_GREY": "LIGHT_GRAY", "DARK_GREY": "DARK_GRAY"}

# What a colour that is no palette name draws as: a visible mid grey, never black (D1674).
UNKNOWN = GRAY

_HEX = re.compile(r"#(?:[0-9A-Fa-f]{3}|[0-9A-Fa-f]{6})")


def lookup(name) -> str | None:
    """The palette's `#RRGGBB` of *name* (any case, the grey spellings in `ALIASES` too), else None."""
    key = str(name).strip().upper()
    return COLORS.get(ALIASES.get(key, key))


def is_colour(value) -> bool:
    """True for a palette name (`lookup`) or a `#rgb` / `#rrggbb`."""
    text = str(value).strip()
    return lookup(text) is not None or _HEX.fullmatch(text) is not None


def resolve(value) -> str:
    """The one resolver every view of an entity colour uses (2D, 3D, the player, the page): an
    empty value is the default BLACK, a palette name its hex, a `#rgb` or `#rrggbb` its lower-case
    `#rrggbb`, and anything else `UNKNOWN`, which validation reports as W_ENTITY_COLOR."""
    if value is None or str(value).strip() == "":
        return BLACK
    text = str(value).strip()
    named = lookup(text)
    if named is not None:
        return named
    if _HEX.fullmatch(text):
        text = text.lower()
        return text if len(text) == 7 else "#" + "".join(c * 2 for c in text[1:])
    return UNKNOWN
