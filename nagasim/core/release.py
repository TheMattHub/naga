"""Release rules for CREATE's arrival mode "Release": which entity type goes in next.

A plan row per type: `e_type`, `target` (how many in all), `per_day` (Levelled: the daily
quantity), `lot` (Levelled: released together, default 1), `wip_cap` (CONWIP: most in process at
once). The material is always on hand: the rule alone decides when an item starts.

- "Levelled" (push): each working day a type's entitlement becomes working days x per_day, capped
  at its target (cumulative, so a fractional daily quantity works). Lots are released while a
  type's backlog against its entitlement covers a whole lot, the largest backlog first (lowest
  row on a tie), never ahead of the entitlement; the last lot of a target may be short, or the
  target would never be fully started.
- "CONWIP": a type is admitted while its work in process is under its own cap (one global cap lets
  the mix drift and hides one type's stall). An item counts until it is disposed, so a rework or
  recycle loop keeps its place.

Pure: `Ledger` keeps the counts; `blocks/create.py` runs it and `blocks/dispose.py` reports exits.
"""
from __future__ import annotations

import math

__all__ = ["RELEASE_RULES", "PLAN_KEYS", "plan_faults", "Ledger"]

RELEASE_RULES = ("Levelled", "CONWIP")
PLAN_KEYS = frozenset({"e_type", "target", "per_day", "lot", "wip_cap"})
_EPS = 1e-9


def _number(row, key):
    value = row.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        return None
    return value


def plan_faults(rule, plan) -> list[str]:
    """What is wrong with *rule* and *plan*, as short reasons; empty when it can run."""
    if rule not in RELEASE_RULES:
        return [f"release_rule '{rule}' is not one of {', '.join(RELEASE_RULES)}"]
    if not isinstance(plan, list) or not plan:
        return ["release_plan needs one row per entity type"]
    faults, seen = [], set()
    for i, row in enumerate(plan):
        if not isinstance(row, dict):
            faults.append(f"release_plan row {i} is not an object")
            continue
        unknown = sorted(set(row) - PLAN_KEYS)
        if unknown:
            faults.append(f"release_plan row {i}: unknown key {unknown[0]}")
        e_type = row.get("e_type")
        if not isinstance(e_type, str) or not e_type:
            faults.append(f"release_plan row {i} has no e_type")
        elif e_type in seen:
            faults.append(f"release_plan names {e_type} twice")
        seen.add(e_type)
        target = _number(row, "target")
        if target is None or target < 1 or int(target) != target:
            faults.append(f"release_plan row {i}: target must be a whole number, 1 or more")
        lot = row.get("lot", 1)
        if not isinstance(lot, int) or isinstance(lot, bool) or lot < 1:
            faults.append(f"release_plan row {i}: lot must be a whole number, 1 or more")
        if rule == "Levelled":
            per_day = _number(row, "per_day")
            if per_day is None or per_day <= 0:
                faults.append(f"release_plan row {i}: Levelled needs per_day above 0")
        else:
            cap = row.get("wip_cap")
            if not isinstance(cap, int) or isinstance(cap, bool) or cap < 1:
                faults.append(f"release_plan row {i}: CONWIP needs wip_cap, a whole number, "
                              f"1 or more")
    return faults


class Ledger:
    """The counts of one releasing CREATE: released and in process per plan row."""

    def __init__(self, rule: str, plan: list, day: float, workdays: int, start: float = 0.0):
        self.rule = rule
        self.rows = [{"e_type": str(r["e_type"]), "target": int(r["target"]),
                      "per_day": float(r.get("per_day") or 0.0), "lot": int(r.get("lot", 1)),
                      "wip_cap": int(r.get("wip_cap") or 0)} for r in plan]
        self.index = {row["e_type"]: i for i, row in enumerate(self.rows)}
        self.day = float(day)
        self.start = float(start)       # day 0 begins at the CREATE's start_time
        self.workdays = min(max(int(workdays), 1), 7)
        self.released = [0] * len(self.rows)
        self.wip = [0] * len(self.rows)
        # Output against the target, from the start (D1985): a warm-up does not reset a plan.
        self.finished = [0] * len(self.rows)
        self.met_at: list = [None] * len(self.rows)
        self.last_change = [0.0] * len(self.rows)     # last admission or exit, for the stall check
        self.warned: set = set()
        self.listeners: list = []      # called at each exit (a lot dispatcher's partial rule)

    # -- the entitlement ----------------------------------------------------------------------
    def working_days(self, t: float) -> int:
        """Working days begun by *t*, today included: day k (from 0) works when k mod 7 is
        under `workdays`."""
        k = math.floor((t - self.start) / self.day + _EPS)
        if k < 0:
            return 0
        return (k // 7) * self.workdays + min(k % 7 + 1, self.workdays)

    def entitlement(self, i: int, t: float) -> float:
        row = self.rows[i]
        return min(float(row["target"]), self.working_days(t) * row["per_day"])

    def next_day(self, t: float) -> float:
        return self.start + (math.floor((t - self.start) / self.day + _EPS) + 1) * self.day

    # -- what goes in next --------------------------------------------------------------------
    def next_lot(self, t: float):
        """Levelled: (row, size) of the next lot due at *t*, or None."""
        best = None
        for i, row in enumerate(self.rows):
            size = min(row["lot"], row["target"] - self.released[i])
            if size <= 0:
                continue
            backlog = self.entitlement(i, t) - self.released[i]
            if backlog + _EPS >= size and (best is None or backlog > best[2] + _EPS):
                best = (i, size, backlog)
        return None if best is None else best[:2]

    def next_admission(self):
        """CONWIP: the first row under its cap with items left to start, or None."""
        for i, row in enumerate(self.rows):
            if self.wip[i] < row["wip_cap"] and self.released[i] < row["target"]:
                return i
        return None

    def started(self, i: int, n: int, t: float) -> None:
        self.released[i] += n
        self.wip[i] += n
        self.last_change[i] = t

    def exited(self, i: int, t: float) -> None:
        self.wip[i] -= 1
        self.last_change[i] = t
        self.finished[i] += 1
        if self.met_at[i] is None and self.finished[i] >= self.rows[i]["target"]:
            self.met_at[i] = t

    def done(self) -> bool:
        return all(self.released[i] >= row["target"] for i, row in enumerate(self.rows))

    def fully_started(self, e_type: str) -> bool:
        """Whether every item of *e_type*'s target has been released (True for a type the plan
        does not name: nothing more of it will come from here)."""
        i = self.index.get(e_type)
        return i is None or self.released[i] >= self.rows[i]["target"]

    def stalled(self, t: float, after: float) -> list[str]:
        """CONWIP: types at their cap with no admission or exit for *after*, each named once."""
        out = []
        for i, row in enumerate(self.rows):
            if (row["e_type"] not in self.warned and self.wip[i] >= row["wip_cap"] > 0
                    and self.released[i] < row["target"] and t - self.last_change[i] + _EPS >= after):
                self.warned.add(row["e_type"])
                out.append(row["e_type"])
        return out
