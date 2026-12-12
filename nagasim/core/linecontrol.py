"""Line control: flow belts run at the speed their sensors and areas ask for
(D1790-D1794).

A line is one or more FLOWBELTs that always share a speed: the belt carrying a `control` group
and the belts it names in `linked`. Every sensor or area of the line posts a request, a
fraction of the line's nominal speed (its first belt's starting speed), active or not, or a
stop. The line runs at 0 while any stop is active, else at the lowest active fraction, else at
nominal (`arbitrate`), and a change is applied to every belt of the line at once.

Rules (a sensor is a stretch [at, at + length) of one belt of the line, holding the items whose
centre is inside it):

- `fill`: a carrier below the fill fraction `below` in the sensor asks for `speed` (or a stop)
  until every carrier there is filled to it or has left;
- `crowd`: more than `above` good products in the sensor ask for `speed` (or a stop);
- `stop`: a good product in the sensor stops the line (a crowd of more than 0, stopping);
- `missed`: counted from the first good product falling off the line's belts, more than
  `above` of them within `interval` ask for `speed` (or a stop) for the next interval, and so on
  until an interval with no more than `above`.

A PICKCELL place area with `speed_adjust` a posts the fourth kind: the drop point of its last
place in the area's upstream, middle or downstream third asks for (1 + a), 1 or (1 - a) of
nominal while that carrier is in the area and not full (`third_fraction`).

`Request`, `arbitrate`, `fill_ratio`, `carrier_state`, `third_fraction` and `read_control` are
pure; `Line` and the rules wire them to belts and events.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["Request", "arbitrate", "fill_ratio", "carrier_state", "third_fraction",
           "RuleSpec", "Control", "read_control", "Line", "line_for", "wire_control",
           "RULE_KINDS"]

RULE_KINDS = ("fill", "crowd", "stop", "missed")
_CONTROL_KEYS = frozenset({"linked", "rules", "reject"})
_RULE_KEYS = {
    "fill": frozenset({"rule", "belt", "at", "length", "below", "speed", "stop"}),
    "crowd": frozenset({"rule", "belt", "at", "length", "above", "speed", "stop"}),
    "stop": frozenset({"rule", "belt", "at", "length"}),
    "missed": frozenset({"rule", "interval", "above", "speed", "stop"}),
}


# -- pure ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Request:
    """What one sensor or area asks of its line: *value* a fraction of nominal (above 0), or a
    stop; ignored while not *active*."""
    value: float = 1.0
    active: bool = False
    stop: bool = False


IDLE = Request()


def arbitrate(requests) -> float:
    """The line's speed as a fraction of nominal: 0 while any active request is a stop, else
    the lowest active value, else 1."""
    active = [r for r in requests if r.active]
    if any(r.stop for r in active):
        return 0.0
    return min((r.value for r in active), default=1.0)


def fill_ratio(counts, capacities) -> float:
    """Products in a carrier over the products it holds when full; a carrier that holds none
    reads as full."""
    total = sum(capacities)
    return 1.0 if total <= 0 else sum(counts) / total


def carrier_state(counts, capacities) -> str:
    """"full" when every pocket is at its capacity, "partial" when some product is in, else
    "empty"."""
    if capacities and all(n >= c for n, c in zip(counts, capacities)):
        return "full"
    return "partial" if any(n > 0 for n in counts) else "empty"


def third_fraction(along: float, start: float, length: float, adjust: float) -> float:
    """The area-third request for a drop *along* the belt in an area [start, start + length):
    1 + adjust in the upstream third, 1 in the middle one, 1 - adjust downstream (a drop past
    either edge counts in the nearer third)."""
    k = min(2, max(0, math.floor(3.0 * (along - start) / length)))
    return (1.0 + adjust, 1.0, 1.0 - adjust)[k]


@dataclass(frozen=True)
class RuleSpec:
    """One rule of a `control` group as read: lengths in the belt's unit, the interval in the
    model's time unit."""
    kind: str
    belt: str | None = None
    at: float = 0.0
    length: float = 0.0
    below: float = 1.0
    above: int = 0
    interval: float = 0.0
    speed: float = 1.0
    stop: bool = False


@dataclass(frozen=True)
class Control:
    linked: tuple = ()
    rules: tuple = ()
    reject: str = "REJECT"


def _number(value, what, *, low=0.0, above=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{what} must be a number")
    if low is not None and (value <= low if above else value < low):
        raise ValueError(f"{what} must be {'above' if above else 'at least'} {low:g}")
    return float(value)


def read_control(spec) -> Control | None:
    """A FLOWBELT's `control` group (None when empty). Raises ValueError naming the fault; the
    schema reads it the same way."""
    if not spec:
        return None
    if not isinstance(spec, dict) or set(spec) - _CONTROL_KEYS:
        raise ValueError("control must be {linked, rules, reject}")
    linked = spec.get("linked") or []
    if not isinstance(linked, list) or not all(isinstance(b, str) and b.strip() for b in linked):
        raise ValueError("control linked must be a list of FLOWBELT names")
    rules = spec.get("rules") or []
    if not isinstance(rules, list):
        raise ValueError("control rules must be a list")
    out = []
    for k, rule in enumerate(rules):
        where = f"control rule {k}"
        kind = rule.get("rule") if isinstance(rule, dict) else None
        if kind not in _RULE_KEYS:
            raise ValueError(f"{where}: rule is one of {', '.join(RULE_KINDS)}")
        for key in sorted(set(rule) - _RULE_KEYS[kind]):
            raise ValueError(f"{where}: a {kind} rule has no key {key!r}")
        belt = rule.get("belt")
        if belt is not None and not (isinstance(belt, str) and belt.strip()):
            raise ValueError(f"{where}: belt must name this belt or a linked one")
        fields = {"kind": kind, "belt": belt.strip() if belt else None}
        if kind != "missed":
            fields["at"] = _number(rule.get("at"), f"{where}: at")
            fields["length"] = _number(rule.get("length"), f"{where}: length", above=True)
        if kind == "fill":
            fields["below"] = _number(rule.get("below"), f"{where}: below", above=True)
            if fields["below"] > 1:
                raise ValueError(f"{where}: below is a fill fraction, at most 1")
        if kind in ("crowd", "missed"):
            above = rule.get("above")
            if isinstance(above, bool) or not isinstance(above, int) or above < 0:
                raise ValueError(f"{where}: above must be a whole number of 0 or more")
            fields["above"] = above
        if kind == "missed":
            fields["interval"] = _number(rule.get("interval"), f"{where}: interval", above=True)
        if kind == "stop":
            fields["stop"] = True
        else:
            stop = rule.get("stop", False)
            if not isinstance(stop, bool):
                raise ValueError(f"{where}: stop is true or false")
            if stop == ("speed" in rule):
                raise ValueError(f"{where}: give a speed (a fraction of nominal) or stop: true")
            fields["stop"] = stop
            if not stop:
                fields["speed"] = _number(rule.get("speed"), f"{where}: speed", above=True)
        out.append(RuleSpec(**fields))
    reject = spec.get("reject", "REJECT")
    if not isinstance(reject, str) or not reject:
        raise ValueError("control reject must be an entity type name")
    return Control(tuple(b.strip() for b in linked), tuple(out), reject)


# -- engine ----------------------------------------------------------------------------------

class Line:
    """Belts sharing one speed: requests in, `arbitrate`, `Belt.set_speed` on every belt."""

    def __init__(self, env, belts, nominal: float):
        self.env = env
        self.belts = list(belts)
        self.nominal = float(nominal)
        self.requests: dict = {}
        self.speed = self.nominal
        for belt in self.belts:
            belt.line = self
            belt.set_speed(env.now, self.nominal)

    def post(self, key, request: Request) -> None:
        if self.requests.get(key, IDLE) == request:
            return
        self.requests[key] = request
        speed = self.nominal * arbitrate(self.requests.values())
        if speed == self.speed:
            return
        self.speed = speed
        for belt in self.belts:
            belt.set_speed(self.env.now, speed)


def line_for(env, belt) -> Line:
    """The line *belt* belongs to; a belt with no `control` group is a line of its own, at
    its speed when this is first asked."""
    if belt.line is None:
        Line(env, [belt], belt.speed)
    return belt.line


class _Rule:
    def __init__(self, line, key, spec: RuleSpec, good, ratio):
        self.line, self.key, self.spec = line, key, spec
        self.good, self.ratio = good, ratio      # entity -> bool; entity -> fill (None: no carrier)
        self.request = Request(spec.speed, True, spec.stop)

    def post(self, active: bool):
        self.line.post(self.key, self.request if active else IDLE)


class _SensorRule(_Rule):
    """fill, crowd and stop: re-read what the sensor holds whenever it changes."""

    def attach(self, belt, factor):
        s = self.spec
        self.window = belt.add_window(s.at * factor, (s.at + s.length) * factor,
                                      on_enter=self.update, on_exit=self.update,
                                      on_remove=self.update)

    def update(self, *_args):
        entities = [item.entity for item in self.window.items]
        if self.spec.kind == "fill":
            fills = [self.ratio(e) for e in entities]
            active = any(f is not None and f < self.spec.below - 1e-12 for f in fills)
        else:
            active = sum(1 for e in entities if self.good(e)) > self.spec.above
        self.post(active)


class _MissedRule(_Rule):
    """Good products falling off the line's belts, counted over intervals that start with
    the first one."""

    def attach(self, belts, interval):
        self.count, self.open, self.interval = 0, False, interval
        for belt in belts:
            belt.end_listeners.append(self.fell_off)

    def fell_off(self, item, _t):
        if not self.good(item.entity):
            return
        self.count += 1
        if not self.open:
            self._start()

    def _start(self):
        self.open = True
        self.line.env.timeout(self.interval).callbacks.append(self._close)

    def _close(self, _event):
        active = self.count > self.spec.above
        self.count = 0
        self.post(active)
        if active:
            self._start()
        else:
            self.open = False


def wire_control(env, control: Control, own, belts: dict, factor: float, good, ratio,
                 fill_listeners) -> Line:
    """Build the line of the FLOWBELT block *own* (its `control` read as *control*): *belts*
    maps the block names of the line to their `flowbelt.Belt`, own first; *factor* is metres
    per belt unit; *good* and *ratio* read an entity; *fill_listeners* gets the fill rules'
    update, called after every place."""
    line = Line(env, belts.values(), next(iter(belts.values())).speed)
    for k, spec in enumerate(control.rules):
        key = (own, "rule", k)
        if spec.kind == "missed":
            rule = _MissedRule(line, key, spec, good, ratio)
            rule.attach(belts.values(), spec.interval)
            continue
        name = spec.belt or own
        if name not in belts:
            raise ValueError(f"control rule {k}: belt '{name}' is not this belt or a linked one")
        rule = _SensorRule(line, key, spec, good, ratio)
        rule.attach(belts[name], factor)
        if spec.kind == "fill":
            fill_listeners.append(rule.update)
    return line
