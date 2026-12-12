"""Generate golden determinism snapshots (ROADMAP 2.5).

For 4 small curated models x 2 seeds: a hash of the rounded system KPI frame
plus the entity count, written to tests/golden/<model>_<seed>.json. Generated
once, BEFORE any performance optimisation; `tests/test_golden.py` re-derives
the same hash after every change and fails on any drift.

    PY tools/make_golden.py

Only ever re-run this deliberately (a real, intended KPI change -- e.g. the
scipy -> numpy sampler swap ROADMAP 2.5 explicitly allows) and say so in the
commit/report; regenerating it to silence a failing test defeats the test.
"""
from __future__ import annotations

try:       # first: the shipped registries only, never the user's trusted plugins (tools/_isolate.py)
    from tools import _isolate  # noqa: F401
except ImportError:     # run as a script: tools/ itself is on sys.path
    import _isolate  # noqa: F401
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nagasim.api import run_model  # noqa: E402

MODELS = ["single_server.json", "decide_routing.json", "hold_signal_flow.json", "priority_rework.json"]
SEEDS = [0, 1]
GOLDEN_DIR = REPO_ROOT / "tests" / "golden"
MODELS_DIR = REPO_ROOT / "nagasim" / "models"


def payload_of(results: dict) -> dict:
    """(system KPI frame rounded to 6 decimals, entity count) of one replication's
    results, however it was run -- `tests/test_debugger.py` hashes a stepped one."""
    sys_df = results["system"]
    rounded = {str(row["Metric"]): (round(row["Value"], 6) if isinstance(row["Value"], (int, float))
                                    else row["Value"])
               for _, row in sys_df.iterrows()}
    # D1321: a run with no entities has no entity_log frame; 0 then, as before.
    return {"system": rounded, "entity_count": len(results.get("entity_log", ()))}


def golden_payload(model: str, seed: int) -> dict:
    """`payload_of` one (model, seed) -- single replication, everything else from
    the model's own "simulation" section."""
    return payload_of(run_model(str(MODELS_DIR / model), replications=1, seed=seed))


def golden_hash(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def main() -> int:
    GOLDEN_DIR.mkdir(exist_ok=True)
    for model in MODELS:
        for seed in SEEDS:
            payload = golden_payload(model, seed)
            record = {"model": model, "seed": seed, "hash": golden_hash(payload), "payload": payload}
            out = GOLDEN_DIR / f"{Path(model).stem}_seed{seed}.json"
            out.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8", newline="\n")
            print(f"{out.relative_to(REPO_ROOT)}: {record['hash'][:12]}...")
    return 0


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.parse_args()
    raise SystemExit(main())
