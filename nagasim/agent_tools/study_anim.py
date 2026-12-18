"""study_animation: an animated GIF of a study version running, on request."""
from __future__ import annotations

import time

from nagasim import studyanim
from nagasim.study import StudyError

from .core import document_args, tool
from .study import _ID, _linked, _log, _open, _save, _sid, _study_errors

document_args("study_animation", study=_ID, version="Version id, e.g. v002; omit for the last.",
               scenario="Name of a scenario of the model to animate instead of the baseline.")


@tool(returns={"path": str, "frames": int, "glb": str, "message": str, "page_url": str, "room_url": str})
@_linked
def study_animation(study: str, version: str | None = None, scenario: str | None = None) -> dict:
    """Make an animated GIF and a 3D `animation.glb` of one replication of a version (the step's
    stored seed), from the warm-up's end. On request only; the GIF needs nagasim[plot].
    """
    started = time.monotonic()
    folder, s = _open(study, write=True)
    notes: list[str] = []
    with _study_errors():
        base, layout, recorder, warm = studyanim.record(folder, s, version, scenario)
        # The .glb first: it needs no extra, so it stays whatever the GIF step raises.
        glb = studyanim.glb(base, layout, recorder, warm, notes)
        try:
            path = studyanim.gif(base, layout, recorder)
        except StudyError as exc:
            if exc.code != "E_STUDY_NEEDS_EXTRA":
                raise
            where = f"{_sid(folder)}/{glb.relative_to(folder).as_posix()}" if glb else ""
            tail = f" The animated 3D file was written to {where}." if glb else " No animated 3D file was written."
            said = " ".join(notes)
            raise StudyError(exc.code, f"{exc}{tail}" + (f" {said}" if said else ""), exc.hint) from None
    _log(s, "study_animation", started)
    _save(folder, s)
    out = {"path": f"{_sid(folder)}/{path.relative_to(folder).as_posix()}", "frames": studyanim.FRAMES}
    if glb is not None:
        out["glb"] = f"{_sid(folder)}/{glb.relative_to(folder).as_posix()}"
    if notes:
        out["message"] = " ".join(notes)
    return out
