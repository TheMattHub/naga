"""D1631: the blocks a hosted 3D page names (tour stops) read as words, not as half-ids."""
import json
import re
from pathlib import Path

import pytest

from nagasim.core.tape import block_label

MODELS = Path(__file__).resolve().parent.parent / "nagasim" / "models"
# The blocks that are tour stops on the built page of each bundled model that names any
# (page3d proof, 2026-12-01). The page words an id like the player (`tape.block_label`), so a
# terse id ("pick_a" -> "Pick a") is renamed (D966): the id is a key of results and links, the
# word is what a client reads. Add a model's stop blocks here when a new bundled one has some.
STOP_BLOCKS = {
    "warehouse_library": {"inbound_dock": "Inbound dock", "pick_zone_A": "Pick zone A",
                          "outbound_belt": "Outbound belt"},
    "automation_floor": {"tended_machine_1": "Tended machine 1", "cobot_cell_1": "Cobot cell 1",
                         "robot_arm_cell_1": "Robot arm cell 1"},
    "conveyor_line": {"Main line": "Main line", "Accumulation": "Accumulation", "Packing": "Packing"},
}
HALF_ID = re.compile(r"(?:^|\s)[a-z]$")      # "Pick a", "To a": a capital ("Zone A") is a name


@pytest.mark.parametrize("model", sorted(STOP_BLOCKS))
def test_a_stop_block_reads_as_words_on_the_page(model):
    blocks = {b["name"]: b for b in json.loads((MODELS / f"{model}.json").read_text(encoding="utf-8"))["blocks"]}
    for name, words in STOP_BLOCKS[model].items():
        assert name in blocks, (model, name)
        label = block_label(name, blocks[name].get("description") or "")
        assert label == words and not HALF_ID.search(label), (model, name, label)
