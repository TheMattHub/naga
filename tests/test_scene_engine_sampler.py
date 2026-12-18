"""The engine's view sampler alone (`frames3d.ViewSampler`): a recorded run of a bundled model
gives frames under the null provider with no product module imported (3D export phase 2)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_ALONE = r"""
import sys
from nagasim import experiments
from nagasim.core.document import ModelDocument
from nagasim.scene.frames3d import ViewSampler
from nagasim.scene.provider import NullProvider, set_provider

set_provider(NullProvider())            # None would fall back to an installed product
path = sys.argv[1]
trace, _results = experiments.record_run(path, seed=0)
document = ModelDocument.load(path)
sampler = ViewSampler(document, trace.events)
warmup = float(document.simulation.get("warmup") or 0.0)
frame, _boxes = sampler.frame(warmup)
assert len(frame.tokens) >= 1, "no token at warm-up end"
assert "product" not in sys.modules, "the product was imported"
print("ok")
"""


def test_engine_sampler_alone():
    out = subprocess.run([sys.executable, "-c", _ALONE, str(ROOT / "nagasim" / "models" / "test_line.json")],
                         capture_output=True, text=True, cwd=ROOT, timeout=300)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr[-1500:]
