"""The animated GIF of a study run (nagasim/studyanim.py, tool study_animation)."""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

from nagasim import agent_tools as T
import nagasim.agent_tools.study_anim  # noqa: F401  (registers study_animation)

# D1244: every successful tool answer here is checked against its tool's output schema.
pytestmark = pytest.mark.usefixtures("answers_match_schemas")

EXAMPLES = Path(__file__).resolve().parents[1] / "nagasim" / "models"
GOAL = {"id": "g1", "text": "wait under 5", "kpi": "Avg Throughput Time", "high": 5}


@pytest.fixture
def study(tmp_path):
    shutil.copy(EXAMPLES / "single_server.json", tmp_path / "single_server.json")
    ws = T.use_workspace(T.Workspace(tmp_path))
    model = json.loads((tmp_path / "single_server.json").read_text(encoding="utf-8"))
    sid = T.call("study_start", question="Is one server enough?")["study"]
    T.call("study_update", study=sid, changes={"plan_approved": True, "goals": [GOAL]})
    assert "error" not in T.call("study_step", study=sid, layout=model, note="first")
    return ws, sid


@pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None,
                    reason="the animation needs the optional nagasim[plot] extra")
@pytest.mark.slow
def test_gif_has_magic_frames_and_size_cap(study):
    ws, sid = study
    r = T.call("study_animation", study=sid)
    assert "error" not in r, r
    path = ws.root / r["path"]
    data = path.read_bytes()
    assert data[:6] in (b"GIF87a", b"GIF89a")
    assert len(data) <= 1_000_000
    from PIL import Image
    with Image.open(path) as im:
        assert im.n_frames == 40 and im.width <= 900
    assert r["frames"] == 40 and r["path"].endswith("versions/v001/animation.gif")


@pytest.mark.slow
def test_unknown_scenario_is_a_coded_error(study):
    _, sid = study
    assert T.call("study_animation", study=sid, scenario="nope")["error"]["code"] == "E_STUDY_BAD_VALUE"


@pytest.mark.slow
def test_without_matplotlib_the_error_is_coded_and_names_the_glb_it_wrote(study, monkeypatch, null_provider):
    ws, sid = study
    monkeypatch.setitem(sys.modules, "matplotlib.figure", None)      # absent, whatever is installed
    r = T.call("study_animation", study=sid)
    assert r["error"]["code"] == "E_STUDY_NEEDS_EXTRA" and "nagasim[plot]" in r["error"]["hint"]
    # The .glb needs no extra: it is written first, and the refusal names it.
    assert f"{sid}/versions/v001/animation.glb" in r["error"]["message"]
    assert (ws.root / sid / "versions/v001/animation.glb").read_bytes()[:4] == b"glTF"
    assert not (ws.root / sid / "versions/v001/animation.gif").exists()


@pytest.fixture
def null_provider(scene_provider_slot):
    scene_provider_slot.set_provider(scene_provider_slot.NullProvider())


@pytest.mark.slow
def test_study_animation_writes_a_glb_beside_the_gif(study, null_provider):
    from nagasim.scene.glb import split_glb
    ws, sid = study
    r = T.call("study_animation", study=sid)
    if importlib.util.find_spec("matplotlib") is None:     # the refusal still names the file
        assert r["error"]["code"] == "E_STUDY_NEEDS_EXTRA"
        assert f"{sid}/versions/v001/animation.glb" in r["error"]["message"]
        glb = ws.root / sid / "versions/v001/animation.glb"
    else:
        assert "error" not in r, r
        assert r["glb"] == r["path"].replace("animation.gif", "animation.glb")
        glb = ws.root / r["glb"]
    doc = split_glb(glb.read_bytes())[0]
    clock = doc["scenes"][0]["extras"]["nagasim"]["clock"]
    step = json.loads((glb.parent / "step.json").read_text(encoding="utf-8"))
    layout = json.loads((glb.parent / "model.json").read_text(encoding="utf-8"))
    from nagasim import experiments
    _n, length, warm = experiments._window(layout, 1, None, None)
    assert step.get("seed") is not None and clock["warmup"] == warm
    # The writer's default window (I3): from the warm-up's end, the period the numbers describe,
    # for the page's real-time default; never the warm-up itself.
    from nagasim.scene.slice import LOOP_MINUTES
    assert warm > 0 and clock["start"] == warm
    assert clock["end"] <= min(warm + LOOP_MINUTES * 60.0 / clock["seconds_per_unit"], length) + 1e-9
    from nagasim import studyanim
    # The seed is pinned by the bytes: the same recording at the step's seed, written again,
    # gives the same file.
    first = glb.read_bytes()
    layout2, recorder, warm2 = studyanim._record(layout, None, step["seed"])
    assert studyanim.glb(glb.parent, layout2, recorder, warm2, []) == glb and glb.read_bytes() == first


@pytest.mark.slow
def test_a_writer_refusal_is_a_note_and_the_gif_still_comes(study, null_provider, monkeypatch):
    pytest.importorskip("matplotlib")
    from nagasim.scene import animated

    def refuse(*_a, **_k):
        raise ValueError("No time of the run.")
    monkeypatch.setattr(animated, "write_animated", refuse)
    ws, sid = study
    r = T.call("study_animation", study=sid)
    assert "error" not in r, r
    assert "glb" not in r and "No time of the run." in r["message"]
    assert (ws.root / r["path"]).read_bytes()[:3] == b"GIF"
    assert not (ws.root / r["path"]).with_suffix(".glb").exists()
