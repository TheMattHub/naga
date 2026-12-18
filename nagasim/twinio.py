"""What the twin writes and the modules around it read back: the formats, the bounds
(`LIMITS`, D274), the checked reader and the record rules. A leaf below `twin`, so
recommend, refit, score and monitor need no deferred import of it (D2042)."""
from __future__ import annotations

import json
import re
import sys

from nagasim import netguard

__all__ = ["FORMAT", "KIND", "LIMITS", "RESULT_FILE", "HISTORY_FILE", "COMPARED", "num",
           "read_doc", "make_record", "sound", "reading"]

FORMAT = 1
KIND = "naga-twin"
RESULT_FILE = "twin.json"
HISTORY_FILE = "twin_history.json"

# Ceilings (D274). The caller's flags move a value under its ceiling; a model, a mapping,
# a log or a tool moves none.
LIMITS = {
    "replications": 1000,           # of one forecast
    "every": 1.0,                   # seconds: the shortest cadence
    "forecasts": 50,                # records kept in the history
    "times": 6,                     # stated times of one forecast
    "series": 50,                   # compared series of one forecast
    "kpis": 200,                    # end-of-horizon rows of one forecast
    "comparison": 100,              # rows of one result
    "problems": 100,                # of one result
    "names": 2000,                  # entries of one table of the view
    "pulls": 50,                    # of one source in one step, 1000 events each
    "result_bytes": 2 * 2 ** 20,    # one result file
    "history_bytes": 8 * 2 ** 20,   # the history file: 50 records of 300 points and 200 KPIs
}
# What 7.11 observes without inference (D269), and what a plant counter counts (D290): the
# series a forecast is compared on.
COMPARED = re.compile(r"^(system/WIP|resource/.+/in_service|level/.+|block/.+/out)$")


def num(value):
    """A finite number, or None: a result is valid JSON whatever a forecast holds."""
    ok = isinstance(value, (int, float)) and abs(value) <= sys.float_info.max  # an int may be
    return float(value) if ok else None                     # too large for a float (#373)


def read_doc(path, kind: str, ceiling: int):
    """The document in *path* when it is one of ours and under its bound, else None."""
    # The one checked reader (D790): a plain file judged on the opened handle, so a FIFO,
    # device or link is not read, and bounded by the bytes read (#522).
    try:
        doc = json.loads(netguard.read_caller_file(path, max_bytes=ceiling))
    except (netguard.FileRefused, ValueError, RecursionError):
        return None
    return doc if isinstance(doc, dict) and doc.get("format") == FORMAT \
        and doc.get("kind") == kind else None


def make_record(pending: dict, result) -> tuple:
    """(the stored record of a finished forecast, whether something was cut). The frames
    are read through `to_dict` only, so this module needs no pandas."""
    rows = result.kpis.to_dict(orient="records")
    # What a person reads first, first: the cut then falls on the long tail.
    rows.sort(key=lambda r: not str(r["KPI"]).startswith(("system/", "user/")))
    kpis = [{"kpi": str(r["KPI"]), "mean": num(r["Mean"]), "lb": num(r["LB"]),
             "ub": num(r["UB"]), "q05": num(r["Q05"]), "q95": num(r["Q95"]),
             "n": int(r["N"])} for r in rows[:LIMITS["kpis"]]]
    series: dict[str, list] = {}
    for row in result.bands.to_dict(orient="records"):
        if COMPARED.match(str(row["Series"])):
            series.setdefault(str(row["Series"]), []).append(row)
    start, points = pending["from"], []
    for name in sorted(series)[:LIMITS["series"]]:
        taken = set()
        for index in range(1, LIMITS["times"] + 1):
            wanted = start + pending["horizon"] * index / LIMITS["times"]
            row = min(series[name], key=lambda r: abs(r["Time"] - wanted))
            if row["Time"] > start and row["Time"] not in taken:
                taken.add(row["Time"])
                points.append({"series": name, "at": float(row["Time"]), "mean": num(row["Mean"]),
                               "q05": num(row["Q05"]), "q95": num(row["Q95"]),
                               "observed": None, "observed_at": None})
    cut = len(rows) > LIMITS["kpis"] or len(series) > LIMITS["series"]
    return {**pending, "kpis": kpis, "points": points}, cut


def sound(record) -> bool:
    """Whether a record read back from the history file is one `twin._compare` can walk: the
    file is this module's own, and still only known to be format 1."""
    def number_or_none(value) -> bool:
        return value is None or num(value) is not None
    return (isinstance(record, dict) and num(record.get("horizon")) is not None
            and isinstance(record.get("state"), str) and isinstance(record.get("points"), list)
            and all(isinstance(p, dict) and num(p.get("at")) is not None
                    and isinstance(p.get("series"), str)
                    # Every key the walkers index: a point with one missing is not walked.
                    and all(k in p and number_or_none(p[k])
                            for k in ("observed", "observed_at", "q05", "q95", "mean"))
                    for p in record["points"]))


def reading(record: dict, series: str, seen: dict):
    """What *seen* gives a stated point of *series* of *record*: the value; None when the
    series is not observed now; False for a running total that cannot be compared (D290:
    it lost count since the forecast started, was first seen after it, or is another
    mapper's count: a twin started again with no last reading to go on from counts from 0
    again, D378). A total is read as its
    increase since the forecast's start, and only under the marker that start was taken
    under, whole: when the count began and how often it was lost."""
    value = num((seen.get("observed") or {}).get(series))
    cumulative = seen.get("cumulative") or {}
    if value is None or series not in cumulative:
        return value
    base = record.get("base") if isinstance(record.get("base"), dict) else {}
    start = base.get(series)
    if not (isinstance(start, list) and len(start) == 2 and num(start[0]) is not None
            and start[1] == cumulative[series]):
        return False
    return value - start[0]
