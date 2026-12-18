"""Known answers a study can check a model against, and tail shares of waits.

Pure functions: no model slot, no I/O. `queue_formula` recognises a single arrival stream feeding
one resource, or an open Jackson network of such stations, and gives the textbook mean waits;
the formulas themselves are analytic-models' (D2001), only the recognition of a Naga layout is
here. `wait_shares` reads the per-replication share of entities that waited longer than x."""
from __future__ import annotations

import math

import numpy as np
from analytic_models.networks import jackson, traffic
from analytic_models.queues import mg1, mmc

from nagasim.core.distributions import distribution_mean

_ALLOWED_TOP = {"$schema", "schema_version", "blocks", "links", "resources", "entities", "info",
                "simulation", "outputs", "scenarios", "meta"}
_CREATE_OK = {"distribution", "dist_params", "e_type", "arrival_mode", "entities_per_arrival",
              "max_arrivals", "start_time"}
_PROCESS_OK = {"distribution", "dist_params", "resource_name", "e_type", "action", "quantity", "priority"}
_RES_OK = {"name", "capacity", "discipline", "meta"}     # meta: D1560, never read by a run


def _num(params: dict, *keys: str) -> list[float]:
    vals = [params.get(k) for k in keys]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in vals):
        raise ValueError(f"the parameters {', '.join(keys)} are not plain numbers")
    return [float(v) for v in vals]


def _moments(dist: str, p: dict) -> tuple[float, float]:
    """(mean, variance) of a service time; ValueError when the family or its numbers do not fit.
    The mean is the registry's; the variance is the one thing the registry does not hold."""
    if dist == "Exponential":
        (rate,) = _num(p, "rate")
        var = 1 / rate ** 2 if rate else math.inf
    elif dist == "Constant":
        _num(p, "value")
        var = 0.0
    elif dist == "Uniform":
        lo, hi = _num(p, "low", "high")
        var = (hi - lo) ** 2 / 12
    elif dist == "Triangular":
        lo, hi, mode = _num(p, "low", "high", "mode")
        var = (lo * lo + hi * hi + mode * mode - lo * hi - lo * mode - hi * mode) / 18
    elif dist == "Normal":
        mean, sd = _num(p, "mean", "stddev")
        # The engine truncates at 0; the plain moments only hold when that cut is negligible.
        if mean < 4 * sd:
            raise ValueError("a Normal service time with mean < 4 stddev is truncated at 0")
        var = sd * sd
    else:
        raise ValueError(f"service distribution {dist} has no closed form here")
    mean = distribution_mean(dist, p)
    if mean is None or not mean > 0 or var < 0 or not math.isfinite(mean + var):
        raise ValueError("the service time has no positive mean")
    return mean, var


_DECIDE_OK = {"mode", "probs", "conditions", "policy", "observation", "fallback", "queue_exprs", "rule"}
_PLAIN_ACTION = "Seize Delay Release"


def _pairs(layout: dict) -> list[tuple]:
    """Every link as (source, target), in file order (a DECIDE's branches follow it)."""
    return [(lk.get("source"), lk.get("target")) if isinstance(lk, dict) else (lk[0], lk[1])
            for lk in layout.get("links") or []]


def _common(layout: dict) -> None:
    """What both shapes refuse."""
    extra = set(layout) - _ALLOWED_TOP
    if extra:
        raise ValueError(f"the model has {sorted(extra)[0]}, which the formula does not cover")
    if (layout.get("simulation") or {}).get("deterministic"):
        raise ValueError("the run is deterministic (simulation.deterministic), so nothing in it is random")
    for lk in layout.get("links") or []:
        if isinstance(lk, dict) and lk.get("delay"):
            raise ValueError(f"the link {lk.get('source')} -> {lk.get('target')} has a delay, "
                             "which the formula does not cover")


def _stream(create: dict) -> float:
    """The Poisson rate of a CREATE block."""
    name, cp = create["name"], create.get("params") or {}
    if set(cp) - _CREATE_OK:
        raise ValueError(f"the CREATE block {name} sets {sorted(set(cp) - _CREATE_OK)[0]}, "
                         "which the formula does not cover")
    if cp.get("arrival_mode", "Interarrival") != "Interarrival" or cp.get("entities_per_arrival", 1) != 1 \
            or cp.get("max_arrivals", 0) != 0 or cp.get("start_time", 0) != 0:
        raise ValueError(f"the arrivals at {name} are not a plain unlimited one-at-a-time stream")
    if cp.get("distribution") != "Exponential":
        raise ValueError(f"the interarrival times at {name} are not Exponential")
    (lam,) = _num(cp.get("dist_params") or {}, "rate")
    if not lam > 0 or not math.isfinite(lam):
        raise ValueError(f"the arrival rate at {name} is not a positive number")
    return lam


def _station(process: dict, resources: dict) -> tuple[str, float, float, int]:
    """(resource, mean, variance, servers) of a PROCESS seizing one unit of one plain FIFO resource."""
    name, pp = process["name"], process.get("params") or {}
    if set(pp) - _PROCESS_OK:
        raise ValueError(f"the PROCESS block {name} sets {sorted(set(pp) - _PROCESS_OK)[0]}, "
                         "which the formula does not cover")
    if pp.get("action", _PLAIN_ACTION) != _PLAIN_ACTION:
        raise ValueError(f"the PROCESS block {name} does not seize, delay and release")
    if pp.get("quantity", 1) != 1 or pp.get("priority", 0) != 0:
        raise ValueError(f"the PROCESS block {name} seizes more than one unit or uses priorities")
    res = resources.get(pp.get("resource_name"))
    if res is None:
        raise ValueError(f"the PROCESS block {name} seizes no resource of the model")
    if set(res) - _RES_OK or res.get("discipline", "FIFO") != "FIFO":
        raise ValueError(f"the resource {res['name']} has a schedule, failures or a non-FIFO discipline")
    c = res.get("capacity")
    if isinstance(c, bool) or not isinstance(c, int) or c < 1:
        raise ValueError(f"the capacity of {res['name']} is not a whole number")
    mean, var = _moments(pp.get("distribution"), pp.get("dist_params") or {})
    return res["name"], mean, var, c


def _single(layout: dict) -> dict:
    """One CREATE -> PROCESS -> DISPOSE line: M/M/c or M/G/1."""
    blocks = layout["blocks"]
    create, process, dispose = (next(b for b in blocks if b["type"] == t) for t in ("CREATE", "PROCESS", "DISPOSE"))
    pairs = _pairs(layout)
    if len(pairs) != 2 or set(pairs) != {(create["name"], process["name"]), (process["name"], dispose["name"])}:
        raise ValueError("the blocks are not a single line CREATE -> PROCESS -> DISPOSE")
    lam = _stream(create)
    resources = layout.get("resources") or []
    if len(resources) != 1 or (process.get("params") or {}).get("resource_name") != resources[0].get("name"):
        raise ValueError("needs exactly one resource, the one the PROCESS block seizes")
    res, mean, var, c = _station(process, {resources[0]["name"]: resources[0]})
    mu, cs2, rho = 1 / mean, var / mean ** 2, lam * mean / c
    if rho >= 1:
        raise ValueError(f"utilisation {rho:.2f} is not below 1: no steady state")
    if process["params"]["distribution"] == "Exponential":
        wq, kind = mmc(lam, mu, c).Wq, "M/M/c"
    elif c == 1:
        wq, kind = mg1(lam, mean, cs2).Wq, "M/G/1"
    else:
        raise ValueError("more than one server with a non-exponential service time has no closed form")
    return {"kind": kind, "lam": lam, "mu": mu, "c": c, "cs2": cs2, "wq": wq, "resource": res}


def _network(layout: dict) -> dict:
    """An open Jackson network: CREATE streams, PROCESS stations on their own FIFO resource with
    exponential service, DECIDE blocks in Chance mode routing, DISPOSE."""
    blocks = layout.get("blocks") or []
    by_name = {b["name"]: b for b in blocks}
    kinds = {b.get("type") for b in blocks}
    other = kinds - {"CREATE", "PROCESS", "DECIDE", "DISPOSE"}
    if other:
        raise ValueError(f"the model has a {sorted(other)[0]} block; the formulas cover CREATE, PROCESS, "
                         "DECIDE and DISPOSE only")
    if not {"CREATE", "PROCESS", "DISPOSE"} <= kinds:
        raise ValueError("needs at least one CREATE, one PROCESS and one DISPOSE")
    out: dict[str, list] = {}
    for s, t in _pairs(layout):
        if s not in by_name or t not in by_name:
            raise ValueError(f"the link {s} -> {t} names a block the model does not have")
        out.setdefault(s, []).append(t)
    resources = {r.get("name"): r for r in layout.get("resources") or []}
    processes = [b for b in blocks if b["type"] == "PROCESS"]
    stations = [_station(p, resources) for p in processes]
    seized = [s[0] for s in stations]
    for res in resources:
        if seized.count(res) != 1:
            raise ValueError(f"the resource {res} is seized by {seized.count(res)} PROCESS blocks; "
                             "each station needs its own")
    for b in blocks:
        if b["type"] in ("CREATE", "PROCESS") and len(out.get(b["name"], [])) != 1:
            raise ValueError(f"the {b['type']} block {b['name']} needs exactly one outgoing link")
        dp = b.get("params") or {}
        if b["type"] == "DISPOSE" and (dp.get("distribution", "Constant") != "Constant"
                                       or (dp.get("dist_params") or {}).get("value", 0) != 0):
            raise ValueError(f"the DISPOSE block {b['name']} holds entities for a time")

    def branches(name: str, seen: tuple = ()) -> dict:
        """Where an entity sent to `name` next waits: {PROCESS name or None (DISPOSE): probability}."""
        b = by_name[name]
        if b["type"] == "PROCESS":
            return {name: 1.0}
        if b["type"] == "DISPOSE":
            return {None: 1.0}
        if b["type"] == "CREATE":
            raise ValueError(f"a link leads into the CREATE block {name}")
        if name in seen:
            raise ValueError(f"the DECIDE block {name} routes back to itself with no station between")
        dp = b.get("params") or {}
        if set(dp) - _DECIDE_OK or dp.get("mode", "Chance") != "Chance":
            raise ValueError(f"the DECIDE block {name} does not route by Chance")
        targets, probs = out.get(name, []), dp.get("probs") or []
        if any(isinstance(p, bool) or not isinstance(p, (int, float)) or p < 0 for p in probs):
            raise ValueError(f"the probabilities of the DECIDE block {name} are not plain numbers")
        probs = [float(p) for p in probs]
        if len(targets) == len(probs) + 1 and sum(probs) <= 1 + 1e-9:
            probs.append(max(0.0, 1 - sum(probs)))          # the last link is the ELSE
        elif len(targets) != len(probs) or abs(sum(probs) - 1) > 1e-9:
            raise ValueError(f"the DECIDE block {name} needs one probability per link summing to 1, "
                             "or one fewer with the last link as the ELSE")
        found: dict = {}
        for t, p in zip(targets, probs):
            for k, q in (branches(t, seen + (name,)).items() if p > 0 else ()):
                found[k] = found.get(k, 0.0) + p * q
        return found

    index = {p["name"]: i for i, p in enumerate(processes)}
    arrivals, routing = np.zeros(len(processes)), np.zeros((len(processes), len(processes)))
    total = 0.0
    for b in blocks:
        if b["type"] == "CREATE":
            lam = _stream(b)
            total += lam
            for k, p in branches(out[b["name"]][0]).items():
                if k is not None:
                    arrivals[index[k]] += lam * p
        elif b["type"] == "PROCESS":
            for k, p in branches(out[b["name"]][0]).items():
                if k is not None:
                    routing[index[b["name"]], index[k]] += p
    try:
        lam = traffic(arrivals, routing)
    except ValueError:
        raise ValueError("some entities never reach a DISPOSE block") from None
    for i, (p, (res, mean, _var, c)) in enumerate(zip(processes, stations)):
        if p["params"]["distribution"] != "Exponential":
            raise ValueError(f"the service time at {p['name']} is not Exponential; in a network "
                             "the formula needs exponential service")
        if not lam[i] > 0:
            raise ValueError(f"no entity reaches the PROCESS block {p['name']}")
        if lam[i] * mean / c >= 1:
            raise ValueError(f"utilisation at {res} is {lam[i] * mean / c:.2f}, not below 1: no steady state")
    net = jackson(arrivals, routing, [1 / s[1] for s in stations], [s[3] for s in stations])
    return {"kind": "Jackson", "lam": total, "w": float(net.L / total),   # Little over every entity created
            "stations": [{"block": p["name"], "resource": s[0], "lam": float(li), "mu": 1 / s[1], "c": s[3],
                          "wq": float(q.Wq)} for p, s, li, q in zip(processes, stations, lam, net.stations)]}


def _analyse(layout: dict) -> dict:
    """The formula answer, or ValueError(why not)."""
    _common(layout)
    kinds = sorted(b.get("type", "") for b in layout.get("blocks") or [])
    return _single(layout) if kinds == ["CREATE", "DISPOSE", "PROCESS"] else _network(layout)


def queue_formula(layout: dict) -> dict | None:
    """The known answer, or None. A single queue gives {"kind": "M/M/c"|"M/G/1", "lam", "mu", "c",
    "cs2", "wq", "resource"} (wq = mean wait in queue); an open network {"kind": "Jackson", "lam"
    (external arrivals), "w" (mean time in system), "stations": [{"block", "resource", "lam", "mu",
    "c", "wq"}]}."""
    try:
        return _analyse(layout)
    except (ValueError, KeyError, TypeError, AttributeError, IndexError):
        return None


def why_not(layout: dict) -> str:
    """The reason `queue_formula` gives None ("" when it applies)."""
    try:
        _analyse(layout)
    except ValueError as exc:
        return str(exc)
    except (KeyError, TypeError, AttributeError, IndexError):
        return "the model is not laid out as arrival streams feeding FIFO resources"
    return ""


def share_above(waits: list[float], x: float) -> float:
    """Share of `waits` strictly above x (0 for no waits)."""
    return float(np.mean(np.asarray(waits, dtype=float) > x)) if len(waits) else 0.0


TOTAL_WAIT = "Total Wait"       # D1232: the entity log's column, and the KPI a tail goal names


def total_wait_shares(results, x: float) -> list[float] | None:
    """Per replication, the share of completed entities whose wait summed over every queue they
    joined (the entity log's "Total Wait", D1232) exceeded x. None when the run kept no such
    column (it was not asked for), or the entity log is empty or truncated."""
    try:
        log, system = results["entity_log"], results["system"]
    except (KeyError, TypeError):
        return None
    if log is None or TOTAL_WAIT not in log or "Run" not in log:
        return None
    flag = system[system["Metric"] == "Entity Log Truncated"]["Value"]
    if len(flag) and flag.max() > 0:
        return None
    done = log[log["Throughput Time"].notna()]
    if done.empty:
        return None
    return [share_above(rows[TOTAL_WAIT].tolist(), x) for _, rows in done.groupby("Run", sort=True)]


def wait_shares(results, resource: str, x: float, layout: dict | None = None) -> list[float] | None:
    """Per replication, the share of entities whose wait at `resource` exceeded x.

    The engine keeps no per-entity wait frame. The resource log does keep "request" and "seize"
    events, which pair in order under FIFO, so the waits are rebuilt from it. The share is over
    the entities that requested the resource after the warm-up and were served before the run
    ended (the log holds nothing else). FIFO is assumed: pass `layout` and a resource with
    another discipline gives None. Also None when the log is absent or truncated, or a
    cancel/attach breaks the pairing."""
    if layout is not None:
        res = next((r for r in layout.get("resources") or [] if r.get("name") == resource), None)
        if res is None or res.get("discipline", "FIFO") != "FIFO":
            return None
    try:
        log = results["resource_log"]
        system = results["system"]
    except (KeyError, TypeError):
        return None
    if log is None or len(log) == 0 or "Run" not in log:
        return None
    # ponytail: one flag covers resource and store logs; only ever too cautious.
    flag = system[system["Metric"] == "Resource/Store Log Truncated"]["Value"]
    if len(flag) and flag.max() > 0:
        return None
    mine = log[log["Resource"] == resource]
    if mine.empty:
        return None
    shares = []
    for _, rows in mine.groupby("Run", sort=True):
        if rows["event_type"].isin(["cancel", "attach"]).any():
            return None
        req = rows.loc[rows["event_type"] == "request", "time"].to_numpy(dtype=float)
        seize = rows.loc[rows["event_type"] == "seize", "time"].to_numpy(dtype=float)
        # The leading seizes belong to requests made before the warm-up ended (not in the log);
        # requests still queued at the end (the last queue_length of them) have no seize yet.
        k = len(seize) - (len(req) - int(rows["queue_length"].iloc[-1]))
        if k < 0 or k >= len(seize):
            return None
        shares.append(share_above((seize[k:] - req[:len(seize) - k]).tolist(), x))
    return shares
