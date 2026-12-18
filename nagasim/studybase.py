"""What a study page and a study write-up both read: the folder's files, the numbers and
judgments said in plain words, and the HTML pieces (a table, a badge, a page shell, a flowchart).

A layer below `studywriteup` and `studypage` (D2043): the write-up builds on it, the page builds
on both, so neither imports the other lazily."""
from __future__ import annotations

import json
import math
from pathlib import Path

from nagasim import flowchart, laws, pagefmt, study as study_mod
from nagasim.core.utils import is_finite_number
from nagasim.report import csp, esc

# #1883: at phone width a table is a stack of rows, each cell headed by its column's name (the
# `data-label` `_table` writes), so no word is split and nothing is wider than its box. The header
# row is kept (clipped to no height) for a screen reader instead of being display:none.
STACK_CSS = (
    "@media (max-width:700px){table,tbody,tr,th,td{display:block;width:auto!important}"
    "tr.h{height:0;overflow:hidden;padding:0;border:0}"
    "tr+tr{border-bottom:1px solid var(--line);padding:4px 0}"
    "td,th{border-bottom:0!important;padding:2px 6px!important}"
    "td[data-label]:before{content:attr(data-label);display:block;font-size:12px;color:var(--muted)}}")


def _badge(verdict: str) -> str:
    return f'<span class="badge {esc(verdict)}">{esc(str(verdict).replace("_", " "))}</span>'


def _ascii(text: str) -> str:
    """Non-ASCII text becomes a character reference: the page stays ASCII and renders the same."""
    return text.encode("ascii", "xmlcharrefreplace").decode("ascii")


def _page(title: str, css: str, body: str) -> str:
    """One HTML document, no script allowed by the CSP; `body` holds ready-made (escaped) markup."""
    return _ascii("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
                  f'<meta http-equiv="Content-Security-Policy" content="{csp(css)}">'
                  '<meta name="viewport" content="width=device-width,initial-scale=1">'
                  f"<title>{esc(title[:80])}</title><style>{css}</style></head><body>{body}</body></html>\n")


def _table(head: list[str], rows: list[list[str]]) -> str:
    """Rows hold ready-made (already escaped) cells."""
    th = "".join(f"<th>{esc(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f'<td data-label="{esc(h)}">{c}</td>' for h, c in zip(head, r)) + "</tr>"
                   for r in rows)
    return f'<table><tr class="h">{th}</tr>{body}</table>'


def _sig(x: float, digits: int) -> str:
    """`digits` significant digits, plain notation (never 2.3e-05), trailing zeros dropped."""
    if x == 0 or not math.isfinite(x):
        return "0" if x == 0 else str(x)
    dec = max(0, digits - 1 - math.floor(math.log10(abs(x))))
    out = f"{round(x, dec):.{dec}f}"
    return out.rstrip("0").rstrip(".") if "." in out else out


def _is_share(kpi) -> bool:
    return "share" in str(kpi or "").lower()


def _pct(x: float) -> str:
    return _sig(x * 100, 3 if abs(x) >= 0.1 else 2)


def _n(v, kpi=None) -> str:
    """A value for people: a share KPI in [0, 1] as a percentage, else 4 significant digits."""
    if v is None:
        return ""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return str(v)
    if _is_share(kpi) and 0 <= v <= 1:
        return _pct(v) + "%"
    return _sig(v, 4)


def _hw(v, kpi=None) -> str:
    """A half-width or target; for a share KPI it is in percentage points."""
    if isinstance(v, (int, float)) and not isinstance(v, bool) and _is_share(kpi):
        return _pct(v) + " points"
    return _n(v)


def _num(v, kpi=None) -> str:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return "" if v is None else esc(v)
    return _n(v, kpi)


def _value_text(mean, half_width=None, kpi=None, lang: str | None = None) -> str:
    """A mean with its 95% interval in the one wording of every page (D1236); "" without a mean."""
    if not is_finite_number(mean):
        return ""
    lo, hi = (mean - half_width, mean + half_width) if is_finite_number(half_width) else (None, None)
    share = _is_share(kpi) and 0 <= mean <= 1
    if share and lo is not None:
        # A share cannot leave [0, 1]; the t-interval around a mean near 0 can (0.02% +- 0.03 points).
        lo, hi = max(lo, 0.0), min(hi, 1.0)
    return pagefmt.interval_text(mean, lo, hi, share=share, lang=lang)


def diff_text(diff, kpi=None) -> str:
    """D1264: an option's paired difference from the Baseline (`diff_vs_baseline`), "a difference
    of +22.2 points (95% interval +18.0 to +26.4)", or "no clear difference: ..." when the
    interval holds zero; "" for a record without one (the caller keeps D1237's wording)."""
    if not isinstance(diff, dict) or not all(is_finite_number(diff.get(k)) for k in ("mean", "lo", "hi")):
        return ""
    scale, unit = (100.0, "points") if _is_share(kpi) else (1.0, "")
    text = pagefmt.interval_text(diff["mean"] * scale, diff["lo"] * scale, diff["hi"] * scale, unit, signed=True)
    return f"no clear difference: {text}" if diff["lo"] <= 0 <= diff["hi"] else f"a difference of {text}"


# D1265: the paired test's level, and the share of the Baseline's replications at or under which
# the option's steadiness is worth a line.
STEADIER_P = 0.05


STEADIER_SHARE = 0.5


def steadier_text(goal: str, option: str, kpi, spread) -> str:
    """D1265: one modest line when an option made a goal KPI markedly steadier, else "". Both must
    hold: the Pitman-Morgan test (valid for common-random-number pairs) finds the option's
    variance lower at 5%, and the option reaches the same half-width with at most half the
    Baseline's replications, n ~ sd^2 under the precision rule with the target held fixed.
    When the coefficient of variation did not fall, the spread fell with the mean, and it says so."""
    if not isinstance(spread, dict) or not all(is_finite_number(spread.get(k)) for k in ("p", "sd", "base_sd")):
        return ""
    sd, base = spread["sd"], spread["base_sd"]
    if not (spread["p"] < STEADIER_P and 0 <= sd < base):
        return ""
    share = (sd / base) ** 2
    if share > STEADIER_SHARE:
        return ""
    mean, base_mean = spread.get("mean"), spread.get("base_mean")
    scaled = is_finite_number(mean) and is_finite_number(base_mean) and mean != 0 and base_mean != 0
    with_mean = scaled and sd / abs(mean) >= base / abs(base_mean)
    return (f"Run-to-run variation of {goal} was lower with {option}"
            + (", in proportion to its lower mean" if with_mean else "")
            + f" (standard deviation {_hw(sd, kpi)} against {_hw(base, kpi)} in the {pagefmt.REFERENCE}): "
            f"it would reach the same precision with about {max(1, round(100 * share))}% of the replications. "
            "A statistical observation, not a measured cause.")


def _goal_words(spec: dict, kpi=None) -> str:
    """A goal's range as a person says it: "at most 10%", "at least 5", "2 to 3" (never "-inf")."""
    lo, hi = (spec.get(k) if is_finite_number(spec.get(k)) else None for k in ("low", "high"))
    if lo is None and hi is None:
        return ""
    if lo is None:
        return f"at most {_n(hi, kpi)}"
    return f"at least {_n(lo, kpi)}" if hi is None else f"{_n(lo, kpi)} to {_n(hi, kpi)}"


def _range(spec: dict) -> str:
    lo, hi = spec.get("low"), spec.get("high")
    return "" if lo is None and hi is None else f"{_num(lo) or '-inf'} to {_num(hi) or 'inf'}"


def _read(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# One rule for every page (D1234, D1253): the engine's, under the names the pages import.
REPORTED = study_mod.REPORTED


validation_result = study_mod.validation_result


def revalidate_note(study: dict, folder: Path | None, study_id: str | None) -> str:
    """D1253: the call that re-checks a reported validation, when the engine can check it now
    (`study.can_revalidate`); "" otherwise. Plain text; the room adds its button beside it."""
    if not study_mod.can_revalidate(study, folder):
        return ""
    if study_id:
        return f'Re-validate: study_validate(study="{study_id}")'
    # The id is workspace-relative and unknown here: name the tool and the room, not a guess.
    return f"Re-validate: study_validate on this study, or in the live room (naga room {Path(folder).name})"


def _check_why(c: dict, study: dict, folder: Path | None, study_id: str | None) -> str:
    """A checklist row's reason as HTML, with the re-validate call on the validation row."""
    note = revalidate_note(study, folder, study_id) if c["item"] == "validation" else ""
    return esc(c["why"]) + (f' <span class="muted" data-revalidate>{esc(note)}</span>' if note else "")


def _reported(study: dict) -> str:
    """", or "; N reported, not checked" when some validation is the assistant's word alone."""
    n = sum(validation_result(v) == REPORTED for v in study["validation"])
    return f"; {n} {REPORTED}" if n else ""


def _validation_level(study: dict) -> str:
    passed = {v.get("level") for v in study["validation"] if study_mod.checked(v)}
    # The strongest level wins: study_mod.LEVELS is ordered weakest first.
    return next((lv for lv in reversed(study_mod.LEVELS) if lv in passed), "none recorded").replace("_", " ")


def _when(at) -> str:
    """'2026-10-19T00:09:27+00:00' -> '2026-10-19 00:09 UTC'."""
    return f"{at[:10]} {at[11:16]} UTC" if isinstance(at, str) and len(at) >= 16 else ""


def _first(*vals):
    return next((v for v in vals if v), None)


def _prec(v: dict, step: dict) -> dict:
    p = _first(v.get("precision"), step.get("precision"))
    return p if isinstance(p, dict) else {}


def _reps(v: dict, step: dict):
    return _first(v.get("replications"), step.get("replications"))


def _noise_parts(prec: dict) -> list[str]:
    """Run noise per KPI in the pages' one wording (D1236): the KPI's plain name, a share's
    half-width and target in percentage points. Plain text; the caller escapes for HTML."""
    return [f"{pagefmt.kpi_label(k)} {_hw(p.get('half_width'), k)} (target {_hw(p.get('target'), k)})"
            for k, p in prec.items() if isinstance(p, dict)]


def _flow(folder: Path, study: dict, v: dict, step: dict) -> str:
    model = _read(folder / "versions" / v["id"] / "model.json")
    if model is None:
        return '<p class="muted">The model file of this version is missing.</p>'
    geom = flowchart.geometry(model, set(step.get("changed") or []),
                              pending=[c for c in study["target"] if not c.get("blocks")])
    return f'<div class="flow">{flowchart.to_svg(geom, v["id"])}</div>'


def invalid_text(partial) -> str:
    """What a page writes in place of a run's numbers when a law warned (#1880): "not valid: " and
    why, in the trust card's plain sentences; "" when none did (censoring and initial bias alone
    leave the numbers, with `caveat_text`, D1316)."""
    invalid, _ = laws.split(partial)
    return ("not valid: " + " ".join(pagefmt.law_reasons(invalid))) if invalid else ""


def caveat_text(partial) -> str:
    """What a page writes beside a run's numbers when only censoring or initial bias warned (D1316),
    "may be biased low: ..."; "" otherwise (a run that is not valid shows no numbers)."""
    invalid, low = laws.split(partial)
    return "" if invalid else laws.caveat(low)


def _option_partial(r: dict) -> list:
    """The warnings of one stored scenario ({"kpis", "goals", "laws"?}): the study step stores
    "laws" only for an option whose law checks warned."""
    return (r.get("laws") or {}).get("partial") or []


def _base_partial(step: dict) -> list:
    """The warnings of a step's own run: its law checks that did not pass."""
    return [c for c in step.get("checks") or [] if c.get("kind") == "law" and c.get("verdict") != "passed"]


def option_invalid(r: dict) -> str:
    """`invalid_text` of one stored scenario."""
    return invalid_text(_option_partial(r))


def option_caveat(r: dict) -> str:
    """`caveat_text` of one stored scenario."""
    return caveat_text(_option_partial(r))


def base_invalid(step: dict) -> str:
    """`invalid_text` of a step's own run."""
    return invalid_text(_base_partial(step))


def base_caveat(step: dict) -> str:
    """`caveat_text` of a step's own run."""
    return caveat_text(_base_partial(step))


def trust_rows(folder: Path, study: dict, steps: dict) -> list[list[str]]:
    """The three uncertainties of the last version, [[label, plain text]], each with its own basis
    and "not measured" when absent; never summed (D739). The input-data and parameter rows quote
    the version's asked.json, so a study from before them reads "not measured". Then where the
    model's values come from (its `meta` marks, counts only) and the law checks that could not
    run, when the step recorded them (D2111)."""
    from nagasim import uncertainty
    from nagasim.core import meta
    if not study["versions"]:
        return []
    v = study["versions"][-1]
    step = steps.get(v["id"]) or {}
    n, prec = _reps(v, step), _prec(v, step)
    parts = _noise_parts(prec)
    noise = ", ".join(([f"{n} replications"] if n else []) + (["95% half-width: " + "; ".join(parts)] if parts else []))
    try:        # a list, unlike `_read`'s objects; unreadable reads as nothing asked
        asked = json.loads((folder / "versions" / v["id"] / "asked.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        asked = []
    texts = uncertainty.trust_texts(asked if isinstance(asked, list) else [])
    rows = [["Run noise", noise or uncertainty.NOT_MEASURED], ["Input data", texts["input"]],
            ["Parameters", texts["params"]]]
    model = _read(folder / "versions" / v["id"] / "model.json")
    if model is not None:
        rows.append(["Where values come from", marks_text(meta.marks(model))])
    not_run = step.get("laws_not_run") or {}
    if not_run.get("count"):
        names = not_run.get("names") or []
        more = not_run["count"] - len(names)
        rows.append(["Checks that could not run", f"{not_run['count']}: " + "; ".join(names)
                     + (f"; and {more} more" if more > 0 else "")])
    return rows


def marks_text(counts: dict) -> str:
    """The trust card's words for `meta.marks` counts (D2111): "4 assumed, 2 uncertain, 3 from
    data, 9 not marked", or "not marked" when no part carries a status, never "0 assumed"."""
    if not any(counts.get(k) for k in ("assumed", "uncertain", "data")):
        return "not marked"
    words = (("assumed", "assumed"), ("uncertain", "uncertain"), ("data", "from data"),
             ("unmarked", "not marked"))
    return ", ".join(f"{counts[k]} {w}" for k, w in words if counts.get(k))
