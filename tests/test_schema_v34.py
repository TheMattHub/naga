"""Schema 34 (D2116, D2117): the `storage` section and fleet motion `"crane"`.

The bump has no migration step: a v33 file has neither, so it loads and runs as written. It
exists so an older build refuses a file with an aisle rather than run it without its rack."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import nagasim
from nagasim.core.schema import CURRENT_VERSION, migrate

from test_crane_motion import model

MODEL = Path(nagasim.__file__).parent / "models" / "single_server.json"


def test_a_v33_file_migrates_unchanged_but_its_version():
    raw = json.loads(MODEL.read_text(encoding="utf-8"))
    old = copy.deepcopy(raw)
    old["schema_version"] = 33
    out = migrate(old)
    assert CURRENT_VERSION == 34 and out["schema_version"] == 34
    assert out == migrate(raw)


def test_an_aisle_file_keeps_its_storage_and_crane_through_migrate():
    doc = model(stores=1)
    out = migrate(copy.deepcopy(doc))
    assert out["storage"] == doc["storage"]
    assert out["fleets"][0]["motion"] == "crane"
