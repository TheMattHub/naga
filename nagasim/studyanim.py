"""An animated GIF of one replication of a study version, drawn on the flowchart geometry.

The run is recorded with the engine's own trace (a `TraceRecorder`, as `experiments.record_scenarios`
does) and read back through `playback.Timeline`, the same reader the HTML player uses. Needs
matplotlib (nagasim[plot]); Pillow comes with it.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

from nagasim import api, experiments, flowchart
from nagasim.core.playback import Timeline
from nagasim.core.trace import TraceRecorder
from nagasim.fileio import staged
from nagasim.study import StudyError, version_id

__all__ = ["record", "gif", "glb", "FRAMES", "MAX_BYTES", "MAX_WIDTH"]

MAX_BYTES, MAX_WIDTH, FRAMES = 1_000_000, 900, 40
_PLOT = "pip install 'nagasim[plot]'"


def _imports():
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.patches import Rectangle
        from PIL import Image
    except ImportError:
        raise StudyError("E_STUDY_NEEDS_EXTRA", "the animation needs matplotlib", _PLOT) from None
    return FigureCanvasAgg, Figure, Rectangle, Image


def _check_scenario(layout: dict, scenario: str | None) -> None:
    if scenario:
        names = [s.get("name") for s in layout.get("scenarios") or [] if isinstance(s, dict)]
        if scenario not in names:
            raise StudyError("E_STUDY_BAD_VALUE", f"no scenario {scenario!r}", f"Use one of {names}.")


def _record(layout: dict, scenario: str | None, seed: int) -> tuple[dict, TraceRecorder, float]:
    if scenario:
        layout = experiments._scenario_layouts(layout, [scenario], baseline=False)[scenario]
    _n, length, warm = experiments._window(layout, 1, None, None)
    recorder = TraceRecorder()
    api.run_single_simulation(layout, seed=seed, run_len=length, warmup=warm, subscribers=(recorder,))
    return layout, recorder, warm


def _sample(timeline: Timeline, layout: dict, times: list[float]) -> list[dict]:
    """Per time: {block: (waiting, in service, utilisation 0..1)}."""
    resource = {b["name"]: (b.get("params") or {}).get("resource_name") for b in layout.get("blocks", [])}
    out = []
    for t in times:
        state = timeline.state_at(t)
        resources = state.get("resources") or {}
        rows = {}
        for name, res in resource.items():
            n, serving = state["counts"].get(name, 0), state["in_service"].get(name, 0)
            info = resources.get(res) or {}
            util = (info.get("busy", 0) / info["capacity"]) if info.get("capacity") else min(serving, 1)
            rows[name] = (max(n - serving, 0), serving, min(util, 1.0))
        out.append(rows)
    return out


def _render(geom: dict, rows: dict, clock: str, width: int, parts) -> "Image":
    canvas, Figure, Rectangle, Image = parts
    w, h = max(geom["width"], 1), max(geom["height"], 1)
    height = max(int(width * h / w) + 24, 80)
    fig = Figure(figsize=(width / 100, height / 100), dpi=100)
    canvas(fig)
    ax = fig.add_axes((0, 0, 1, 1 - 24 / height))
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")
    fig.text(0.01, 1 - 12 / height, clock, fontsize=8, va="center")
    by = {n["name"]: n for n in geom["nodes"]}
    for e in geom["edges"]:
        s, t = by[e["source"]], by[e["target"]]
        ax.annotate("", (t["x"], t["y"] + t["h"] / 2), (s["x"] + s["w"], s["y"] + s["h"] / 2),
                    arrowprops={"arrowstyle": "-|>", "color": "#555", "lw": 0.8})
    size = 6 if len(geom["nodes"]) > 40 else 8
    for n in geom["nodes"]:
        waiting, serving, util = rows.get(n["name"], (0, 0, 0.0))
        shade = 0.9 - 0.5 * util        # idle: light blue, fully busy: darker
        ax.add_patch(Rectangle((n["x"], n["y"]), n["w"], n["h"], fc=(shade * 0.8, shade * 0.9, 1.0),
                               ec="#4a6a8f"))
        ax.text(n["x"] + n["w"] / 2, n["y"] + n["h"] / 2, n["name"], ha="center", va="center", fontsize=size)
        if waiting or serving:
            ax.text(n["x"] + n["w"] - 3, n["y"] + 3, f"{waiting} wait / {serving} busy", ha="right",
                    va="top", fontsize=size - 1, color="#a30000")
    fig.canvas.draw()
    return Image.frombuffer("RGBA", fig.canvas.get_width_height(), bytes(fig.canvas.buffer_rgba()),
                            "raw", "RGBA", 0, 1).convert("P", palette=Image.ADAPTIVE)


def glb(base: Path, layout: dict, recorder: TraceRecorder, warm: float, notes: list[str]) -> Path | None:
    """Write `animation.glb` beside the GIF from the same recording and seed, over the writer's
    default window (final review I3): from the warm-up's end that replication used, the period the
    study's numbers describe, for the page's real-time default, as `naga run --export gltf`. The
    GIF still spans the whole run. The path is the workspace's (the study version's folder), never
    a caller's. A refusal of the writer is a note, not an error."""
    from nagasim._cli import cap_line
    from nagasim.core.document import ModelDocument
    from nagasim.core.timeunits import units_of
    from nagasim.player import page_title
    from nagasim.scene.animated import write_animated

    target = base / "animation.glb"
    try:
        with staged(target) as temporary:
            document = ModelDocument(layout)
            document.path = base / "model.json"
            write_animated(document, recorder.events, temporary, window=None,
                           title=page_title(layout, "Model"), warmup=warm, notes=notes,
                           capped=cap_line(recorder, units_of(layout.get("simulation")).time, command=False))
    except ValueError as exc:
        notes.append(f"The .glb was not written: {exc}")
        return None
    return target


def record(folder, study: dict, version: str | None = None, scenario: str | None = None):
    """Record the version's first replication (its stored seed), so the same folder gives the same
    animation. Answers (the version's folder, its layout, the recorder, the warm-up)."""
    base = Path(folder) / "versions" / version_id(study, version)
    layout = json.loads((base / "model.json").read_text(encoding="utf-8"))
    _check_scenario(layout, scenario)
    seed = (json.loads((base / "step.json").read_text(encoding="utf-8"))).get("seed") or 0
    return (base, *_record(layout, scenario, seed))


def gif(base: Path, layout: dict, recorder: TraceRecorder, frames: int = FRAMES) -> Path:
    """Write `animation.gif` (<= MAX_BYTES, <= MAX_WIDTH px wide) of the recording and answer its
    path. Needs matplotlib, else a `StudyError` coded E_STUDY_NEEDS_EXTRA."""
    parts = _imports()
    frames = max(int(frames), 2)
    timeline = Timeline(recorder.events)
    times = [timeline.duration * k / (frames - 1) for k in range(frames)]
    rows = _sample(timeline, layout, times)
    geom = flowchart.geometry(layout)
    width = MAX_WIDTH
    while True:
        images = [_render(geom, r, f"t = {t:,.1f}", width, parts) for r, t in zip(rows, times)]
        buf = io.BytesIO()
        images[0].save(buf, "GIF", save_all=True, append_images=images[1:], duration=100, loop=0)
        if buf.tell() <= MAX_BYTES or width < 300:
            break
        width = int(width * 0.75)       # a long model on a big canvas: shrink until it fits
    target = base / "animation.gif"
    with staged(target) as temporary:
        temporary.write_bytes(buf.getvalue())
    return target
