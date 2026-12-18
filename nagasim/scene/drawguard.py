"""The draw guard the user confirmed per open document this session (D1519, D1527).

Kept here, never in the model, so a file cannot carry the permission. The 2D canvas, the 3D view
and the 3D sampler (`frames3d`) all read it; moved out of `ui/animation.py` (M3 C2) so the sampler
imports no Qt.
"""
from __future__ import annotations

import weakref

from nagasim.core.document import DefinitionView, applied_draw_guard

_GUARD_ALLOWED: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _root_document(document):
    # An open submodel is a DefinitionView of the model; the confirmation is the model's.
    return document.document if isinstance(document, DefinitionView) else document


def allow_draw_guard(document, guard: dict) -> None:
    """The user confirmed *guard* for *document* (D1519): a model guard up to it applies."""
    _GUARD_ALLOWED[_root_document(document)] = dict(guard)


def draw_guard_of(document) -> tuple[dict, bool]:
    """`applied_draw_guard` of *document*'s view under what its user confirmed."""
    root = _root_document(document)
    return applied_draw_guard(getattr(root, "view", None),
                              _GUARD_ALLOWED.get(root) if root is not None else None)
