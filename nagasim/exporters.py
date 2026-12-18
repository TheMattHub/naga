"""Exporter registry (ROADMAP 2.4 C): one `Exporter` entry per output format,
replacing the three separately-wired export paths (`core/export.export_workbook`,
`ui/results.py`'s CSV loop, `report.build_report`) with a single lookup a
plugin can add to (`nagasim.plugins`, `nagasim.exporters` entry-point group).

Top-level module beside `api.py`/`report.py`/`inputfit.py`: it needs pandas
(already a core dependency) but no PySide6, so it stays importable from a
headless CLI run (ARCHITECTURE 4.1's pandas-confinement rule already allows
pandas here).

    from nagasim.exporters import EXPORTER_REGISTRY
    EXPORTER_REGISTRY["xlsx"].write(results, "out.xlsx")

`Exporter.write(results, path, *, layout=None, title=None)`: every built-in
writer ignores the `layout`/`title` kwargs it does not need (via **_), except
`html` (needs `layout` for the report's model summary, `title` for its
heading) -- kept as *optional* keyword-only extras rather than a second
required parameter, so a plugin exporter that only ever needs
`(results, path)` (e.g. the example `markdown` exporter) can ignore them too.
`extension` is the file dialog / CLI hint; an empty string marks a directory
output (today, only `csv`: one file per result frame).

`needs_trace` (PHASE7 7.7, D201) marks a format drawn from the run's recorded
trace rather than from its results (the HTML player). Only such a writer is also
given `trace=`, and it raises ValueError without one; every other writer is called
exactly as before, so a plugin written against the three fields keeps working.
`naga run` records the trace when an `--export` asks for such a format; the
Results window and the `export` agent tool, which hold no trace, do not offer it.

`uses_trace` (phase 2, D2101) marks a format that is given the trace when one is recorded and
writes without it (`gltf`: the animated file with a trace, the still scene without). `naga run`
records for it as for `needs_trace` and gives its writer `trace=` and `model_path=` (the model
file's path) always and `window=` (`--from/--to`) when one is asked, so such a writer must take
all three (or `**_`). The toolbar and the agent tool keep offering it, since they filter on
`needs_trace` only, and call it with none of the three.
"""
from __future__ import annotations

import json as _json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

from nagasim.core.export import export_csv_folder, export_workbook, with_datetimes

__all__ = ["Exporter", "EXPORTER_REGISTRY"]


@dataclass(frozen=True)
class Exporter:
    name: str          # "xlsx", "csv", "html", "json", a plugin's own name ("markdown")
    extension: str     # ".xlsx"; "" means *path* is a directory (one file per frame)
    write: Callable    # (results, path, *, layout=None, title=None) -> object (usually a Path)
    needs_trace: bool = False   # D201: the writer also takes `trace=` and refuses without one
    uses_trace: bool = False    # D2101: takes `trace=`, `model_path=`, `window=`; writes with no trace too


def _write_xlsx(results, path, *, layout=None, **_):
    return export_workbook(results, path, layout=layout)


def _write_csv(results, path, *, layout=None, **_):
    # PHASE4 T10: a calendar model's CSVs carry the wall-clock column too.
    return export_csv_folder(with_datetimes(results, layout), path)


def _write_html(results, path, *, layout=None, title=None, **_):
    from nagasim.report import build_report  # local: report.py is a top-level module too, avoid a hard import cycle risk
    build_report(layout or {}, results, title=title, path=path)
    return Path(path)


def _write_json(results, path, *, layout=None, **_):
    """All nine frames as records, one JSON object keyed by frame name, plus "not_recorded"
    ({frame: level needed}) when the run's level left frames out (D1395)."""
    payload = {name: df.to_dict(orient="records")
               for name, df in with_datetimes(results, layout).items()
               if isinstance(df, pd.DataFrame)}
    missing = {name: need for name, need in (getattr(results, "_not_recorded", None) or {}).items()
               if "." not in name}         # frames only; a left-out column is not a frame
    if missing:
        payload["not_recorded"] = missing
    Path(path).write_text(_json.dumps(payload, indent=2, default=str))
    return Path(path)


def _write_player(results, path, *, layout=None, title=None, trace=None, asked=None,
                  pictures=None, language=None, loop=False, window=None, **_):
    """The shareable HTML player of the recorded replication (PHASE7 7.7, D201); *asked*
    feeds its trust card (`naga run --asked`), *pictures* are `build_player`'s (the CLI
    passes the floor plan it read, D1052), *language* the page's (`--lang`, D1056); *loop*
    makes it play again from the warm-up's end (`--loop`, D1542); *window* draws only that part
    of the run (`--from/--to`, D1900)."""
    if trace is None:
        raise ValueError("the player is drawn from the run's recorded trace: use "
                         "`naga run MODEL --player PATH`, or pass trace= (a TraceRecorder)")
    from nagasim.experiments import BASELINE    # local, like the report above
    from nagasim.player import build_player, page_title
    build_player(layout or {}, {BASELINE: trace}, results=results, title=page_title(layout, title or "Model"),
                 path=path,
                 asked=asked, pictures=pictures, language=language, loop=bool(loop), window=window)
    return Path(path)


def _write_gltf(results, path, **kwargs):
    """The glTF scene export (D422), the animated file of a recorded run (phase 2, D2101). The
    scene modules load here, not with this module: importing the registry draws nothing."""
    from nagasim.scene.scene_export import write_export

    return write_export(results, path, **kwargs)


EXPORTER_REGISTRY: dict[str, Exporter] = {
    "xlsx": Exporter("xlsx", ".xlsx", _write_xlsx),
    "csv": Exporter("csv", "", _write_csv),
    "html": Exporter("html", ".html", _write_html),
    "json": Exporter("json", ".json", _write_json),
    "player": Exporter("player", ".html", _write_player, needs_trace=True),
    "gltf": Exporter("gltf", ".glb", _write_gltf, uses_trace=True),
}
