"""#2106: warehouse_library's shipping dock shows its door face to the belt, not a blank wall."""
from pathlib import Path

from nagasim.core.document import ModelDocument

MODEL = Path(__file__).resolve().parents[1] / "nagasim" / "models" / "warehouse_library.json"


def test_the_shipping_dock_is_the_library_mesh_with_its_doors_toward_the_belt(qapp):
    from nagasim.scene.gather import editor_rows, scene_inputs

    document = ModelDocument.load(str(MODEL))
    scene, _solids = editor_rows(document, inputs=scene_inputs(document))
    dock = next(a for a in scene.assets if a.name == "shipping_dock")
    assert dock.mesh.replace("\\", "/").endswith("meshes/logistics/shipping_dock.glb")
    # the library's dock has its door face on the -y edge (tools/asset_meshes.py `dock`, north=False);
    # since D1633 the belt feeding it runs in from the west (-x), so the block is turned 270
    # degrees clockwise, which brings that edge round to face it
    belt, shipping = scene.places["outbound_belt"], scene.places["shipping_dock"]
    assert belt[0] < shipping[0] and abs(belt[1] - shipping[1]) < 1.0
    assert document.blocks["shipping_dock"].layout_rotation == 270.0
