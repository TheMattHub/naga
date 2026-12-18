"""FLOWBELT: a non-accumulating belt carrying items with a pose (D1765).

The block is thin: `nagasim.core.flowbelt.Belt` keeps the odometer, the items and their
crossings; this wires it to the model. An entity entering is put on the belt at its entry with
the `along`, `lateral` and `yaw` it carries (a CREATE in Lanes mode stamps them; absent, 0); it
leaves by link 0 when it reaches the end, unpicked. A `pitch` spawns a `pitch_type` entity at
the entry every pitch of belt travel, so a slower belt keeps the spacing. A later block (the
robot cell, line control) reads and changes the belt through `belt`: `set_speed(t, v)`,
`add_window`, `remove`.

A `control` group makes the belt the head of a line (`nagasim.core.linecontrol`): its linked
belts share its speed, set by its rules' requests (D1790). Every item falling off the end is
recorded for the KPI frames (D1795): a good product as missed (its lateral offset and travel
time), a reject, or a carrier (its fill state and the travel times of the products in it).
"""
import logging

from nagasim.core.base_process import BaseProcess
from nagasim.core.block_spec import BlockSpec, ParamSpec, renamed
from nagasim.core.conveyor_path import Pose
from nagasim.core import linecontrol
from nagasim.core.flowbelt import Belt, Track
from nagasim.core.network import normalise_rotation
from nagasim.core.quantities import field_factor, param, to_base
from nagasim.core.sim_classes import spawn_entity
from nagasim.core.timeunits import conversion_factor
from nagasim.core.utils import is_number

log = logging.getLogger(__name__)

__all__ = ["FlowBelt", "SPEC", "track_of"]


class FlowBelt(BaseProcess):
    """Wide belt where products keep their place: each part rides at its own lateral offset and angle, parts never queue, and a part nobody takes falls off the end.

    Use it for an infeed or collector belt of a pick-and-place line, where robots need to know
    where each product is; use CONVEYOR for a belt where parts accumulate."""

    def __init__(self, env, block, next_process=None):
        super().__init__(env, block, next_process)
        self.layout_position = None
        self.layout_rotation = 0.0
        self.length, self.speed, self.pitch = 1.0, 1.0, 0.0
        self.path: list = []
        self.pitch_type = "CARRIER"
        self.control_spec, self.control = {}, None
        self.zones_spec, self.zones = {}, None     # (width in metres, count)
        self._to_m = 1.0
        self._unit_to_m = 1.0
        self.carriers: dict = {}
        self.belt = Belt(env, self.length, self.speed, on_end=self._fell_off)
        # What fell off the end, for the KPI frames (D1795): (t, lateral m, travel) per missed
        # product, t per reject, (t, state) per carrier, (t, travel) per product in a carrier.
        self.missed, self.rejected, self.carriers_out, self.placed = [], [], [], []

    # -- run ---------------------------------------------------------------------------------

    def self_process(self, entity):        # entering takes no time: see self_run
        yield from ()

    def self_run(self, entity):
        # A lane stamps lengths in the model's unit; the belt runs in the engine's metres (#2171).
        k = self._to_m
        self._traced(self.belt.enter(entity, along=(getattr(entity, "along", 0.0) or 0.0) * k,
                                     lateral=(getattr(entity, "lateral", 0.0) or 0.0) * k,
                                     yaw=getattr(entity, "yaw", 0.0) or 0.0))

    def _traced(self, item):
        """D1800: the item's pose at its entry, for playback (the odometer does the rest)."""
        if self.ctx.bus._subscribers:
            self.emit("belt_pose", entity=item.entity, value=self.belt.speed,
                      x0=self.belt.s(item), y0=item.lateral, y1=item.yaw)

    def _speed_changed(self, _t, v):
        self.emit("belt_pose", entity=None, value=float(v))

    def _fell_off(self, item):
        entity, now = item.entity, self.env.now
        kind = str(getattr(entity, "e_type", "") or "").upper()
        desc = self.carriers.get(kind)
        if desc is not None:
            counts = self._fill(entity, desc)
            self.carriers_out.append((now, linecontrol.carrier_state(
                counts, [slot.capacity for slot in desc.slots])))
            self.placed.extend((now, now - m.creation_time)
                               for m in getattr(entity, "batch_elems", None) or ())
        elif kind == self.reject:
            self.rejected.append(now)
        else:
            self.missed.append((now, item.lateral, now - entity.creation_time))
        self.forward(entity, 0)

    @property
    def reject(self) -> str:
        return (self.control.reject if self.control else "REJECT").upper()

    def _fill(self, entity, desc):
        counts = self.ctx.carrier_fill.get(entity.id)
        return list(counts) if counts else [0] * len(desc.slots)

    def _ratio(self, entity):
        """The fill of *entity* when it is a carrier, else None."""
        desc = self.carriers.get(str(getattr(entity, "e_type", "") or "").upper())
        if desc is None:
            return None
        return linecontrol.fill_ratio(self._fill(entity, desc), [s.capacity for s in desc.slots])

    def _good(self, entity) -> bool:
        kind = str(getattr(entity, "e_type", "") or "").upper()
        return kind != self.reject and kind not in self.carriers

    # -- wiring (graph_model, once every block is built, before the cells: wire_stage 1) ---------------------

    def wire(self, blocks: dict, layout: dict) -> None:
        """Register for the KPI frames and, with a `control` group, build the line (D1790)."""
        from nagasim.core.handling import carriers_of
        self.ctx.flow_belts[self.name] = self
        self.carriers = carriers_of(layout)
        if self.control is None:
            return
        where = f"FLOWBELT '{self.name}'"
        belts = {self.name: self.belt}
        for name in self.control.linked:
            proc = blocks.get(name)
            if proc is None or getattr(proc.block, "block_type", "") != "FLOWBELT" or proc is self:
                raise ValueError(f"{where}: linked belt '{name}' is not another FLOWBELT "
                                 f"(E_FLOWBELT)")
            if proc.belt.line is not None or name in belts:
                raise ValueError(f"{where}: belt '{name}' is in two lines (E_FLOWBELT)")
            belts[name] = proc.belt
        if self.belt.line is not None:
            raise ValueError(f"{where}: the belt is in two lines (E_FLOWBELT)")
        try:
            linecontrol.wire_control(self.env, self.control, self.name, belts, self._unit_to_m,
                                     self._good, self._ratio, self.ctx.fill_listeners)
        except ValueError as exc:
            raise ValueError(f"{where}: {exc} (E_FLOWBELT)") from None

    def _spawn(self):
        entity = spawn_entity(self.ctx, attrs={"e_type": self.pitch_type})
        if self.ctx.bus._subscribers:
            self.emit("entity_created", entity=entity)
        self._traced(self.belt.enter(entity))

    # -- params ------------------------------------------------------------------------------

    def get_params_dict(self):
        return {"length": self.length, "path": self.path, "speed": self.speed,
                "pitch": self.pitch, "pitch_type": self.pitch_type,
                "control": self.control_spec, "zones": self.zones_spec}

    def set_params_from_dict(self, param_dict):
        units, fields = self.ctx.units, SPEC.params
        self.path = [dict(p) if isinstance(p, dict) else p for p in param_dict.get("path") or []]
        self._to_m = conversion_factor("length", units.length, "meters")
        self.speed = float(to_base(param(SPEC, "speed"), param_dict, units, fields))
        self.pitch = float(to_base(param(SPEC, "pitch"), param_dict, units, fields))
        self.pitch_type = str(param_dict.get("pitch_type", "CARRIER") or "CARRIER")
        try:
            track = track_of(param_dict, self.layout_position, self.layout_rotation, units)
            self.length = track.length
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"FLOWBELT '{self.name}': path: {exc} (E_FLOWBELT)") from None
        if not self.length > 0 or self.speed < 0 or self.pitch < 0:
            raise ValueError(f"FLOWBELT '{self.name}': the length must be above 0, the speed "
                             f"and the pitch 0 or more (E_FLOWBELT)")
        # `control` and `zones` lengths are in the unit of `length`, as `pitch` (#2171).
        unit_to_base = field_factor(param(SPEC, "length"), param_dict, units, fields)
        self._unit_to_m = unit_to_base
        self.control_spec = dict(param_dict.get("control") or {})
        self.zones_spec = dict(param_dict.get("zones") or {})
        try:
            self.control = linecontrol.read_control(self.control_spec)
            width, count = read_zones(self.zones_spec)
        except ValueError as exc:
            raise ValueError(f"FLOWBELT '{self.name}': {exc} (E_FLOWBELT)") from None
        self.zones = (width * unit_to_base, count) if count else None
        self.belt = Belt(self.env, self.length, self.speed, track, on_end=self._fell_off)
        self.belt.speed_listeners.append(self._speed_changed)
        if self.pitch > 0:
            self.belt.set_pitch(self.pitch, self._spawn)


def read_zones(spec) -> tuple[float, int]:
    """`zones: {width, count}`: (width, count), or (0, 0) when empty. Raises ValueError."""
    if not spec:
        return 0.0, 0
    if not isinstance(spec, dict) or set(spec) != {"width", "count"}:
        raise ValueError("zones must be {width, count}")
    width, count = spec["width"], spec["count"]
    if not is_number(width) or not width > 0:
        raise ValueError("zones width must be above 0")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("zones count must be a whole number of 1 or more")
    return float(width), count


def track_of(params: dict, position, rotation, units) -> Track:
    """The belt's `Track` in metres from its *params*, floor *position* and *rotation*: the run's
    and the 3D view's one rule (D1801). A `path` sets the length; else one straight run."""
    # The engine's base length is the metre (`to_base`), so the belt runs in metres and its
    # path pieces convert from their unit as `length` does (#2171: it took the model's unit
    # for the base, so a millimetre model had a belt a thousand times too short).
    start = _start(position, rotation)
    path = [dict(p) if isinstance(p, dict) else p for p in params.get("path") or []]
    if path:
        k = field_factor(param(SPEC, "length"), params, units, SPEC.params)
        return Track([_scaled_piece(p, k) for p in path], start, 1.0)
    length = float(to_base(param(SPEC, "length"), params, units, SPEC.params))
    return Track([{"straight": length}] if length > 0 else None, start, 1.0)


def _scaled_piece(piece, k):
    """A path piece from the belt's unit to the model's (parse_path checks it after)."""
    if not isinstance(piece, dict) or len(piece) != 1:
        return piece
    if "straight" in piece and is_number(piece["straight"]):
        return {"straight": piece["straight"] * k}
    arc = piece.get("arc")
    if isinstance(arc, dict) and is_number(arc.get("radius")):
        return {"arc": {**arc, "radius": arc["radius"] * k}}
    return piece


def _start(position, rotation):
    x, y = position or (0.0, 0.0)
    return Pose(float(x), float(y), normalise_rotation(rotation))


# -- what the model check and submodel flattening ask of the block (D1935) --------------

def check_params(problems: list, name: str, params: dict, at: str, layout: dict) -> None:
    """A FLOWBELT's path pieces, and a length above 0 when it has no path (D1765), its
    `control` and `zones` as the block reads them, and its linked belts FLOWBELT blocks
    (D1790): what the run refuses when it is built."""
    from nagasim.core.conveyor_path import parse_path
    from nagasim.core.problems import problem

    def fault(case, text, where):
        problems.append(problem("E_FLOWBELT", f"{name}: {text}", f"{at}/{where}", block=name,
                                hint=_FLOWBELT_HINTS[case], fields={"case": case, "fault": text}))
    try:
        control = linecontrol.read_control(params.get("control") or {})
    except ValueError as exc:
        fault("control", str(exc), "control")
        control = None
    if control is not None:
        blocks = {b.get("name"): str(b.get("type", "")).upper() for b in layout.get("blocks", [])}
        line = {name, *control.linked}
        for k, belt in enumerate(control.linked):
            if belt == name or blocks.get(belt) != "FLOWBELT":
                fault("control", f"linked belt '{belt}' is not another FLOWBELT block",
                      f"control/linked/{k}")
        for k, rule in enumerate(control.rules):
            if rule.belt is not None and rule.belt not in line:
                fault("control", f"control rule {k}: belt '{rule.belt}' is not this belt or a "
                      f"linked one", f"control/rules/{k}/belt")
    try:
        read_zones(params.get("zones") or {})
    except ValueError as exc:
        fault("zones", str(exc), "zones")
    path = params.get("path") or []
    try:
        pieces = parse_path(path)
    except ValueError as exc:
        problems.append(problem("E_FLOWBELT", f"{name}: {exc}", f"{at}/path", block=name,
                                hint="use {\"straight\": length} or {\"arc\": {\"radius\", "
                                     "\"angle\", \"turn\"}} pieces",
                                fields={"case": "path", "fault": str(exc)}))
        return
    length = params.get("length", 1.0)
    if not pieces and not (is_number(length) and length > 0):
        problems.append(problem("E_FLOWBELT", f"{name}: length must be above 0",
                                f"{at}/length", block=name, hint="give a length above 0 or a path",
                                fields={"case": "length", "fault": "length"}))


_FLOWBELT_HINTS = {
    "control": "see the FLOWBELT reference for `control`: linked belts and fill, crowd, stop "
               "and missed rules",
    "zones": "give zones as {\"width\", \"count\"}, or leave it empty",
}


def pitched(params: dict) -> bool:
    """A FLOWBELT with a chain pitch makes its own carriers (D1767): it starts a flow as a
    CREATE does."""
    pitch = (params or {}).get("pitch")
    return isinstance(pitch, (int, float)) and not isinstance(pitch, bool) and pitch > 0


def rename_refs(params: dict, names: dict, keep=None) -> dict:
    """*params* with the `control` belts (linked, and each rule's) renamed through *names*
    (D1790, #2213); the same dict when nothing changes."""
    control = params.get("control")
    if not isinstance(control, dict):
        return params
    out = dict(control)
    if isinstance(control.get("linked"), list):
        out["linked"] = [renamed(b, names) or b for b in control["linked"]]
    if isinstance(control.get("rules"), list):
        out["rules"] = [{**r, "belt": renamed(r.get("belt"), names)}
                        if isinstance(r, dict) and renamed(r.get("belt"), names) else r
                        for r in control["rules"]]
    return params if out == control else {**params, "control": out}


# A flow belt's lanes across, not a conveyor's zones along (D1765): both keys or none.
ZONES_SCHEMA = {
    "type": "object",
    "properties": {
        "width": {"type": "number", "exclusiveMinimum": 0,
                  "description": "The belt's width, in the unit of `length`."},
        "count": {"type": "integer", "minimum": 1,
                  "description": "Lanes across, lane 1 on the right looking downstream."}},
    "dependentRequired": {"width": ["count"], "count": ["width"]},
    "additionalProperties": False}

SPEC = BlockSpec(
    type_name="FLOWBELT", cls=FlowBelt,
    params=(
        ParamSpec("length", float, 1.0,
                  description="Belt length. A `path` sets it instead.", quantity="length", min=0,
                  min_exclusive=True),
        ParamSpec("length_unit", str, "base", quantity="none", kinds=("choice",),
                  description="Unit of `length`, the `path` and the `pitch`: \"base\" (the "
                              "model's) or one of its quantity's units."),
        ParamSpec("path", list, [],
                  description="Pieces laid end to end from the block's floor pose, as a "
                              "CONVEYOR's: {\"straight\": length} or {\"arc\": {\"radius\", "
                              "\"angle\", \"turn\": \"left\" or \"right\"}}, in the unit of "
                              "`length`. Empty: one straight run of `length`.",
                  quantity="none", kinds=("table",)),
        ParamSpec("speed", float, 1.0,
                  description="Belt speed at the start of the run; a later block may change it.",
                  quantity="speed", min=0),
        ParamSpec("speed_unit", str, "base", quantity="none", kinds=("choice",),
                  description="Unit of `speed`: \"base\" (the model's) or one of its quantity's units."),
        ParamSpec("pitch", float, 0.0,
                  description="Chain pitch: a `pitch_type` entity enters at the belt's entry "
                              "every pitch of belt travel, the first at the start, so a slower "
                              "belt keeps the spacing. 0 = none.",
                  quantity="length", min=0, unit_key="length_unit"),
        ParamSpec("pitch_type", str, "CARRIER",
                  description="Entity type of what the chain pitch brings (a carrier).",
                  quantity="none"),
        ParamSpec("control", dict, {},
                  description="Line control: {\"linked\": [FLOWBELT names sharing this belt's "
                              "speed], \"rules\": [{\"rule\": \"fill\", \"at\", \"length\", "
                              "\"below\"} | {\"rule\": \"crowd\", \"at\", \"length\", "
                              "\"above\"} | {\"rule\": \"stop\", \"at\", \"length\"} | "
                              "{\"rule\": \"missed\", \"interval\", \"above\"}, each but stop "
                              "with \"speed\" (a fraction of this belt's speed) or \"stop\": "
                              "true, and \"belt\"? (a linked one)], \"reject\"?}. The line runs "
                              "stopped while a stop is asked, else at the lowest speed asked. "
                              "Lengths in the unit of `length`, the interval in the model's. "
                              "Empty: none.", quantity="none"),
        ParamSpec("zones", dict, {},
                  description="{\"width\", \"count\"}: the belt's width (unit of `length`) "
                              "cut into lanes across, for missed products by zone, zone 1 on "
                              "the right looking downstream. Empty: no zone table.",
                  quantity="none", schema=ZONES_SCHEMA),
    ),
    factory=lambda env, block: FlowBelt(env, block),
    family="move",
    floor_posed=True,
    # A flow belt keeps wake-ups a speed change or a pick has made needless (D1766), and a
    # chain pitch brings a carrier for ever: a run length keeps either from moving the end (D1775).
    runs_to_limit=True,
    starts_flow=pitched,
    check=check_params,
    rename_refs=rename_refs,
    wire_stage=1,
)
