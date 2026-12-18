"""Every entity type's form and drawn size in 3D (D1458, D1462, D1487).

The rules live in the engine (`nagasim.core.entity_forms`); this module keeps what only the editor
needs: the per-document cache, the `ItemForms` dict the 3D code reads, the prop-to-mesh mapping and
the default carton for a prop whose shipped mesh is missing. The result is built once per document
and kept until the document announces any change, so per-token work stays one dict lookup. Pure:
no Qt.
"""
from __future__ import annotations

import weakref

from nagasim.core.entity_forms import (
    CONTAINER_M, CONTAINER_WORDS, DEFAULT_CARTON_M, EPAL_M, FORMS, INFO_WORDS, ISO_FLOW_WORDS,
    MIN_CARTON_M, PERSON_M, PERSON_WORDS, PROP_M, PROP_WORDS, VEHICLE_M, VEHICLE_WORDS, ItemForm,
    default_carton_size, form_of, forms_of, full_sizes,
)

__all__ = [
    "FORMS", "DEFAULT_CARTON_M", "MIN_CARTON_M", "EPAL_M", "PERSON_M", "VEHICLE_M", "CONTAINER_M",
    "PROP_M", "PERSON_WORDS", "VEHICLE_WORDS", "CONTAINER_WORDS", "ISO_FLOW_WORDS", "INFO_WORDS",
    "PROP_WORDS", "PROP_MESHES", "ItemForm", "full_sizes", "form_of", "default_carton_size",
    "forms_of", "ItemForms", "item_forms",
]

# Engine prop name -> shipped mesh id (`assetlibs/meshes/manifest.json`).
PROP_MESHES = {"stretcher": "healthcare/ed_stretcher", "wheelchair": "healthcare/wheelchair",
               "turboprop": "airport/aircraft_turboprop", "narrowbody": "airport/aircraft_narrowbody",
               "widebody": "airport/aircraft_widebody"}


_FALLBACK = object()       # `ItemForms.get` with no default: the default carton


class ItemForms(dict):
    """`{TYPE: drawn size or None}` for each listed type (Entities rows and BATCH carriers,
    upper-cased), with `forms` ({TYPE: form}), `meshes` ({TYPE: mesh file} for a `prop`),
    `declared` (the types whose row has a full size) and `fallback` (the default carton) for a
    type with no row. It goes wherever a sizes dict goes
    (`belt_backs`, `build_frame`, `deck_loads`, `View3D._stack_boxes`): only `get` and `form` know
    the fallback, so callers must look up through them."""

    def __init__(self, sizes=(), *, forms=None, meshes=None, declared=(), fallback=DEFAULT_CARTON_M,
                 looks=None):
        super().__init__(sizes)
        # D1714: {TYPE: (top, legs) rgb} of a person type a library dresses (`people3d.entity_looks`)
        self.looks: dict = dict(looks or {})
        self.declared: frozenset[str] = frozenset(str(k).upper() for k in declared)
        self.forms: dict[str, str] = dict(forms or {})
        self.meshes: dict[str, str] = dict(meshes or {})
        self.fallback: tuple[float, float, float] = tuple(fallback)

    def get(self, key, default=_FALLBACK):
        """The drawn size of *key* (upper-cased): its row's size (None for a disc), else
        *default* when one is passed, else the default carton (checkpoint 1 review, M3)."""
        key = str(key).upper()
        if key in self:
            return super().get(key)
        return self.fallback if default is _FALLBACK else default

    def form(self, key) -> str:
        return self.forms.get(str(key).upper(), "carton")

    def __bool__(self) -> bool:      # a map of discs only is still a sizes map
        return True


def _build(document) -> ItemForms:
    simulation = getattr(document, "simulation", None) or {}
    declared = full_sizes(getattr(document, "entities", None), simulation.get("length_unit"))
    fallback = default_carton_size(document)
    sizes, forms, meshes = {}, {}, {}
    for key, item in forms_of(document).items():
        form, size = item.form, item.size
        if item.prop is not None:
            mesh_file = _prop_mesh_file(item.prop)
            if mesh_file is None:       # no shipped mesh: draw the default carton
                form, size = "carton", fallback
            else:
                meshes[key] = mesh_file
        forms[key], sizes[key] = form, size
    from nagasim.scene.people3d import entity_looks

    looks = {k: v for k, v in entity_looks(document).items() if forms.get(k) == "person"}
    return ItemForms(sizes, forms=forms, meshes=meshes, declared=declared, fallback=fallback,
                     looks=looks)


def _prop_mesh_file(prop: str) -> str | None:
    """The shipped mesh file of *prop*, or None when its manifest entry lacks a file or a usable
    `size_m` and `height_m` (the engine's size is kept; `PROP_M` is pinned to the manifest)."""
    from nagasim.scene.provider import provider

    entry = provider().shipped_mesh_entry(PROP_MESHES.get(prop, ""))
    try:
        length, width = (float(v) for v in entry["size_m"])
        float(entry["height_m"])
        return str(entry["file"]) if entry["file"] else None
    except (KeyError, TypeError, ValueError):
        return None


# {document: {provider: ItemForms}}: kept until the document announces any change, as
# `beltpose.belt_exits` is, and per provider, since the forms read its meshes. Keyed by the
# provider object, not its id: a freed provider's id is reused by the next object (as
# `templates.Plain` warns). Weak, so a closed model's entry goes with it.
_FORMS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def item_forms(document) -> ItemForms:
    """The document's `ItemForms` for the current provider, built once and kept until the document
    announces any change."""
    from nagasim.scene.provider import provider

    key = provider()
    try:
        kept = _FORMS.get(document)
    except TypeError:               # a stand-in that cannot be weakly referenced: no cache
        return _build(document)
    if kept is not None and key in kept:
        return kept[key]
    forms = _build(document)
    if kept is None:
        kept = {}
        try:
            _FORMS[document] = kept
        except TypeError:           # a stand-in that cannot be weakly referenced: no cache
            return forms
        subscribe = getattr(document, "subscribe", None)
        if subscribe is not None:
            subscribe(lambda _kind, **_info: kept.clear())
    kept[key] = forms
    return forms
