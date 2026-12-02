"""Choosing what to do: the optimiser, and the fixed-order ladder kept as a baseline to beat.

The decision, stated as an optimisation problem
-----------------------------------------------
Three knobs:

* ``flex_admit`` -- share of flex requests let through (1.0, 0.9, ..., 0). Only flex
  consented to be shed (ADR-0001), so premium and standard are never touched.
* ``replicas`` *per GPU type* -- serving replicas of the consenting pool; each one removed parks
  a GPU. Types differ (a parked A100 gives back more watts than a parked T4), so the search
  decides *which* GPUs to park, not just how many.
* ``clock`` *per GPU type* -- lock the GPUs of a type at a fraction of their maximum clock. This
  changes the hardware, so it needs the hardware owner's permission (``allowRoot``), and only
  levels whose measured token slow-down is within ``maxSlowdown`` are tried.

Pick the end state that

    minimises   flex requests shed per second  +  0.05 x replicas removed
                                               +  0.05 x sum over replicas of (1 - clock)
    subject to  predicted cluster watts            <= target           (the power budget)
                load per replica / its capacity    <= utilisation limit (premium SLO proxy),
                    where a slowed GPU's capacity is divided by its measured slow-down
                replicas >= minReplicas;  no knob moves back up during an event

Why these terms
* Shedding flex *loses work*, so it is the thing to minimise. Parking a GPU loses nothing as long
  as the remaining replicas keep up -- which is what the utilisation constraint guards (Phase 1:
  premium p99 TTFT held at ~50 % utilisation and got marginal near 60 %). The small replica term
  only breaks ties toward fewer disruptions.
* A clock lock inside the slow-down limit also loses no work, so it too only carries a small
  tie-breaking weight. Both weights are choices, not measurements.
* The search is exhaustive: 11 admit levels x replica counts per type x clock levels per type,
  a few thousand candidates for two GPU types. No solver needed; every candidate is checked,
  so the answer is the true optimum *of the model*.

Order of execution falls out instead of being written down: shedding flex lowers utilisation and
removing replicas raises it, so doing the admission change first keeps every intermediate state
inside the utilisation limit whenever the end state is. The operator applies the whole plan in one
tick (admission and replicas together; the admission change takes effect within seconds, the
replicas drain over ~10 s), then measures, corrects the model and plans again (receding horizon):
feedforward for the big jump, feedback for the trim. The plan is never trusted blindly.

If no state meets the target, the plan is the deepest cut that keeps premium safe, and the gap
is reported as a shortfall: budgets bind on flex, they are advisory on premium and standard.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product

from pbo.hardware import EMULATED_SUFFIX
from pbo.operator.model import Fleet, PowerModel

# Flex admit levels the search tries: 1.0, 0.9, ..., 0.0. Finer steps shed less flex than needed
# (0.25 steps overshot in the 11 Nov interval run); 11 levels x a few replica counts is still tiny.
ADMIT_LEVELS = tuple(round(1.0 - i / 10, 1) for i in range(11))
REPLICA_COST = 0.05  # in "flex req/s shed" units: a tie-breaker, not a real price
CLOCK_COST = 0.05  # same units, per replica fully throttled; also a tie-breaker


@dataclass(frozen=True)
class Knobs:
    replicas: int  # total across GPU types
    flex_admit: float
    by_type: tuple[tuple[str, int], ...] = ()  # replicas per GPU type; () = a single type
    clock: tuple[tuple[str, float], ...] = ()  # clock ratio per GPU type; () = no lock anywhere

    def counts(self, fleet: Fleet) -> dict[str, int]:
        """Replicas per type. Without ``by_type`` everything is on the fleet's first type."""
        if self.by_type:
            return {t.name: dict(self.by_type).get(t.name, 0) for t in fleet.types}
        return {t.name: (self.replicas if i == 0 else 0) for i, t in enumerate(fleet.types)}

    def clocks(self, fleet: Fleet) -> dict[str, float]:
        return {t.name: dict(self.clock).get(t.name, 1.0) for t in fleet.types}


@dataclass(frozen=True)
class Load:
    """Offered load at the admission proxy, req/s (what arrives, before any shedding)."""

    protected_rps: float  # premium + standard: always admitted
    flex_rps: float

    def admitted(self, flex_admit: float) -> float:
        return self.protected_rps + flex_admit * self.flex_rps


@dataclass(frozen=True)
class Constraints:
    target_w: float
    min_replicas: int
    util_limit: float  # e.g. 0.6
    capacity_rps: float  # one replica's sustainable throughput, req/s
    nodes: int  # GPU nodes the pool can occupy (parked ones still draw parked_w)
    allow_replica_change: bool = True  # False in cap mode when a removal spike would cross the cap
    max_slowdown: float | None = None  # None: clock locks not allowed. Else the token slow-down limit


@dataclass(frozen=True)
class Plan:
    end: Knobs
    predicted_w: float
    utilisation: float
    flex_shed_rps: float
    feasible: bool  # meets the power target
    next_move: str  # "admission", "clock", "replica", or "none"
    reason: str


def utilisation(knobs: Knobs, load: Load, capacity_rps: float) -> float:
    return load.admitted(knobs.flex_admit) / (max(knobs.replicas, 1) * capacity_rps)


def _fleet(model: PowerModel | Fleet, nodes: int) -> Fleet:
    return model if isinstance(model, Fleet) else Fleet.single(model, nodes)


def _util(
    fleet: Fleet, counts: Mapping[str, int], clocks: Mapping[str, float], admitted: float, capacity_rps: float
) -> float:
    """Utilisation of the busiest replica. Every replica gets the same share of requests; a
    clock-locked GPU works through its share more slowly, so it is the one that fills up first."""
    total = max(fleet.serving(counts), 1)
    busy = [t for t in fleet.types if counts[t.name] > 0 or t.pinned > 0]
    slow = max((t.clock.tpot_mult(clocks[t.name]) for t in busy), default=1.0)
    return admitted / total * slow / capacity_rps


def _first_move(cur: Knobs, end: Knobs, cur_clk: Mapping[str, float], end_clk: Mapping[str, float]) -> str:
    if end.flex_admit < cur.flex_admit:
        return "admission"
    if any(end_clk[k] < cur_clk[k] for k in end_clk):
        return "clock"
    if end.replicas < cur.replicas:
        return "replica"
    return "none"


def short_name(gpu_type: str) -> str:
    """Model names as DCGM reports them are long; messages only need enough to tell types apart."""
    return gpu_type.removesuffix(EMULATED_SUFFIX).removeprefix("NVIDIA ").removeprefix("Tesla ").split("-")[0]


def _describe(fleet: Fleet, k: Knobs) -> str:
    """ "4 replicas (T4 2, A100 2), flex admit 0.90, clock A100 0.5" -- short for one plain type."""
    text = f"{k.replicas} replicas"
    if k.by_type and len(fleet.types) > 1:
        text += " (" + ", ".join(f"{short_name(name)} {n}" for name, n in k.by_type) + ")"
    text += f", flex admit {k.flex_admit:.2f}"
    locked = [f"{short_name(name)} {r:g}" for name, r in k.clock if r < 1.0]
    return text + (", clock " + ", ".join(locked) if locked else "")


def optimise(cur: Knobs, load: Load, model: PowerModel | Fleet, c: Constraints) -> Plan:
    """Exhaustive search over end states reachable from ``cur`` without moving any knob up.

    ``model`` is a :class:`Fleet` (several GPU types) or a single ``PowerModel`` (identical GPUs).
    """
    fleet = _fleet(model, c.nodes)
    names = [t.name for t in fleet.types]
    cur_n, cur_clk = cur.counts(fleet), cur.clocks(fleet)
    plain = not cur.by_type and not cur.clock and len(names) == 1 and c.max_slowdown is None
    util_now = _util(fleet, cur_n, cur_clk, load.admitted(cur.flex_admit), c.capacity_rps)
    # Never require premium to be *safer* than it is now; only forbid making it worse past the limit.
    util_cap = max(c.util_limit, util_now)
    floor = max(c.min_replicas, 0)

    # Candidate values per type. Replicas: from the current count down (or frozen). Clock: the
    # measured levels at or below the current one (or frozen when locks are not allowed).
    n_options = [range(cur_n[k], -1, -1) if c.allow_replica_change else (cur_n[k],) for k in names]
    clk_options = []
    for t in fleet.types:
        levels = {cur_clk[t.name]}
        if c.max_slowdown is not None:
            levels |= {r for r in t.clock.levels(c.max_slowdown) if r <= cur_clk[t.name] + 1e-9}
        clk_options.append(sorted(levels, reverse=True))

    best: tuple[tuple[float, float], Plan] | None = None
    fallback: Plan | None = None
    for ns in product(*n_options):
        counts = dict(zip(names, ns, strict=True))
        total = sum(ns)
        if total < floor and total != cur.replicas:
            continue
        for rs in product(*clk_options):
            clocks = dict(zip(names, rs, strict=True))
            for f in (lvl for lvl in ADMIT_LEVELS if lvl <= cur.flex_admit + 1e-9):
                admitted = load.admitted(f)
                u = _util(fleet, counts, clocks, admitted, c.capacity_rps)
                if u > util_cap + 1e-9:
                    continue  # would push premium past the limit
                w = fleet.cluster_w(counts, clocks, admitted)
                shed = (1.0 - f) * load.flex_rps
                cost = (
                    shed
                    + REPLICA_COST * (cur.replicas - total)
                    + CLOCK_COST * sum((counts[t.name] + t.pinned) * (1.0 - clocks[t.name]) for t in fleet.types)
                )
                end = Knobs(total, f) if plain else Knobs(total, f, tuple(counts.items()), tuple(clocks.items()))
                plan = Plan(end, w, u, shed, w <= c.target_w, _first_move(cur, end, cur_clk, clocks), "")
                if plan.feasible:
                    # cheapest; on a tie, the one closer to the target (less overshoot)
                    if best is None or (cost, -w) < best[0]:
                        best = ((cost, -w), plan)
                elif fallback is None or w < fallback.predicted_w:
                    fallback = plan  # deepest cut that keeps premium safe
    if best is not None:
        p = best[1]
        why = (
            f"cheapest plan meeting {c.target_w:.0f} W: {_describe(fleet, p.end)} "
            f"-> {p.predicted_w:.0f} W predicted, util {p.utilisation:.2f}"
        )
        return Plan(p.end, p.predicted_w, p.utilisation, p.flex_shed_rps, True, p.next_move, why)
    assert fallback is not None  # the current state itself is always a candidate
    why = (
        f"no plan meets {c.target_w:.0f} W within the utilisation limit; deepest safe cut: "
        f"{_describe(fleet, fallback.end)} -> {fallback.predicted_w:.0f} W"
    )
    return Plan(fallback.end, fallback.predicted_w, fallback.utilisation, fallback.flex_shed_rps, False,
                fallback.next_move, why)  # fmt: skip


def ladder(cur: Knobs, load: Load, model: PowerModel | Fleet, c: Constraints) -> Plan:
    """Baseline policy with a fixed order: shed all flex first, then remove replicas one by one.

    It ignores the power model for *choosing* (only reports a prediction) and ignores the
    utilisation limit and the GPU types -- which is exactly what a hand-written rule list does.
    With several types it takes the next replica from whichever type has the most left.
    """
    fleet = _fleet(model, c.nodes)
    counts, clocks = cur.counts(fleet), cur.clocks(fleet)
    flex, move = cur.flex_admit, "none"
    if cur.flex_admit > 0:
        flex, move = 0.0, "admission"
    elif c.allow_replica_change and cur.replicas > c.min_replicas:
        victim = max(counts, key=lambda k: counts[k])
        counts[victim] -= 1
        move = "replica"
    total = sum(counts.values())
    end = Knobs(total, flex, tuple(counts.items()), cur.clock) if cur.by_type else Knobs(total, flex)
    w = fleet.cluster_w(counts, clocks, load.admitted(flex))
    u = _util(fleet, counts, clocks, load.admitted(flex), c.capacity_rps)
    return Plan(end, w, u, (1 - flex) * load.flex_rps, w <= c.target_w, move, f"ladder step: {move}")
