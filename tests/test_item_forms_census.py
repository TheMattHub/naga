"""Plan I oracle: the item forms of every whole bundled document, taken on the unmoved code.

BASE = 6bd8a501bb6dfc0d1dc4ed12e07af0fb4efaf401 (worktree `appearance-i`, before plan I).
`tests/data/item_forms_census.json` holds `{document: {TYPE: [form, size, mesh file], fallback}}`
for `nagasim/models/*.json`, `docs/history/bridge-line-2026-11-25/*.json` and, per asset library,
a document made from its `entities` rows. Documents are loaded whole, since the BATCH carriers,
the carton shrink and the sizes only show at document level (`tests/test_itemforms.py` builds one
row per document). A form change that moves a value is a decision: rewrite the file with
`python tests/test_item_forms_census.py` and say why in the commit.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ORACLE = Path(__file__).parent / "data" / "item_forms_census.json"


def _r(v):
    return None if v is None else [round(float(x), 9) for x in v]


def _record(doc) -> dict:
    from nagasim.scene.itemforms import item_forms

    forms = item_forms(doc)
    out = {key: [forms.forms.get(key), _r(dict.get(forms, key)), forms.meshes.get(key)]
           for key in sorted(forms.forms)}
    out["fallback"] = _r(forms.fallback)
    return out


def fingerprint() -> dict:
    from nagasim.core.document import ModelDocument

    out = {}
    files = sorted((ROOT / "nagasim/models").glob("*.json"))
    files += sorted((ROOT / "docs/history/bridge-line-2026-11-25").glob("*.json"))
    for path in files:
        out[path.name] = _record(ModelDocument.load(path))
    with tempfile.TemporaryDirectory() as tmp:
        for lib in sorted((ROOT / "product/assetlibs").glob("*.nagalib.json")):
            rows = json.loads(lib.read_text(encoding="utf-8")).get("entities") or []
            made = Path(tmp) / lib.name
            made.write_text(json.dumps({"blocks": [], "links": [], "entities": rows}),
                            encoding="utf-8")
            out[lib.name] = _record(ModelDocument.load(made))
    return out


def test_item_forms_are_the_census():
    pytest.importorskip("product", reason="the census reads the product's asset libraries")
    assert fingerprint() == json.loads(ORACLE.read_text(encoding="utf-8"))


if __name__ == "__main__":       # rewrite the oracle on purpose (see the module docstring)
    ORACLE.write_text(json.dumps(fingerprint(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    sys.exit(0)
