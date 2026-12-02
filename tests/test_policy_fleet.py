"""The event state machine with two GPU types and the clock lever, against a simulated cluster.

The "plant" below plays the cluster: it turns the operator's actions (admission level, replicas
per node, clock per node) into the watts the emulator would publish, using the emulator's own
power formulas. The operator never sees those formulas; it plans from a calibration table, as on
the real cluster, so its predictions are a little off and the feedback has work to do.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from pbo.curves import load_curves
from pbo.emulator.power import gpu_watts, params_for
from pbo.hardware import load_hardware
from pbo.operator.levers import default_book
from pbo.operator.model import Fleet
from pbo.operator.planner import Load
from pbo.operator.policy import (
    DONE,
    HOLDING,
    Observation,
    Pool,
    Replica,
    Restore,
    ScaleDown,
    SetAdmission,
    SetClock,
    Spec,
    State,
    clock_actions,
    make_fleet,
    step,
)

ROOT = Path(__file__).resolve().parents[1] / "curves"
BOOK_C, HW = load_curves(ROOT / "lever-curves-v0.3.json"), load_hardware(ROOT / "gpu-hardware.json")
T4, A100 = "Tesla T4 (emulated)", "NVIDIA A100-PCIE-40GB (emulated)"
PARAMS = {T4: params_for("t4", BOOK_C, HW), A100: params_for("a100", BOOK_C, HW)}
NODE_TYPES = {"w1": T4, "w2": T4, "w3": A100, "w4": A100, "w5": A100}
BOOK = default_book()  # admission settles in 10 + 30 s, clock in 10 + 30 s, replicas in 60 + 30 s
LOAD = Load(5.33, 2.67)  # 8 req/s, equal thirds


def occupancy(x: float, slow: float) -> tuple[float, float]:
    """(duty, batch fill) of a mock replica receiving ``x`` req/s, tokens slowed by ``slow``."""
    s = 3.3 * slow
    for _ in range(50):  # service time depends on batch fill, which depends on service time
        s = (0.144 + 160 * 0.02 * (1 + 0.5 * min(x * s / 16, 1))) * slow
    return 1 - math.exp(-x * s), min(x * s / 16, 1)


def node_watts(gpu: str, x: float | None, clock: float = 1.0) -> float:
    if x is None:
        return gpu_watts(PARAMS[gpu], None, 0, 0, 1)
    duty, fill = occupancy(x, HW.clock_for(gpu).tpot_mult(clock))
    return gpu_watts(PARAMS[gpu], "mono", duty, fill, clock)


def calibration() -> dict[str, object]:
    """What scripts/calibrate.py would record on this cluster (0 to 10 req/s over 5 replicas)."""
    rates = (0, 2, 4, 6, 8, 10)
    return {"types": {g: {"points": [[r / 5, round(node_watts(g, r / 5), 1)] for r in rates]} for g in PARAMS}}


FLEET = make_fleet(calibration(), NODE_TYPES, BOOK, HW, 3.3)


class Plant:
    """The simulated cluster: which nodes run a replica, at what clock, and the admission level."""

    def __init__(self) -> None:
        self.pods = {f"p-{n}": n for n in NODE_TYPES}  # pod -> node
        self.clock = dict.fromkeys(NODE_TYPES, 1.0)
        self.flex_admit = 1.0

    def watts(self) -> float:
        x = LOAD.admitted(self.flex_admit) / max(len(self.pods), 1)
        busy = set(self.pods.values())
        return sum(node_watts(g, x if n in busy else None, self.clock[n]) for n, g in NODE_TYPES.items())

    def observe(self, t: float) -> Observation:
        pods = tuple(Replica(p, n, 0.4) for p, n in self.pods.items())
        w = self.watts()
        pool = Pool("pbo/mock-llm", len(pods), len(pods), pods)
        return Observation(t, w, w, len(NODE_TYPES), LOAD, (pool,), noise_w=5.0, node_types=NODE_TYPES)

    def apply(self, actions: list[object]) -> None:
        for a in actions:
            if isinstance(a, SetAdmission):
                self.flex_admit = a.flex_admit
            elif isinstance(a, SetClock):
                for n in a.nodes or tuple(NODE_TYPES):
                    self.clock[n] = a.clock_ratio
            elif isinstance(a, ScaleDown):
                for p in a.victims:
                    del self.pods[p]
                assert len(self.pods) == a.to_replicas
            elif isinstance(a, Restore):
                self.pods = {f"p-{n}": n for n in NODE_TYPES}


def run_event(spec: Spec) -> tuple[State, Plant, dict[str, object]]:
    plant, st, seen = Plant(), State(), {}
    base = plant.watts()
    for t in range(0, int(spec.ramp_s + spec.hold_s) + 400, 5):
        st, actions = step(spec, BOOK, FLEET, st, plant.observe(float(t)))
        plant.apply(list(actions))
        if st.phase == HOLDING:
            seen = {"watts": plant.watts(), "pods": dict(plant.pods), "clock": dict(plant.clock),
                    "flex": plant.flex_admit, "locks": clock_actions(st, NODE_TYPES), "state": st}  # fmt: skip
        if st.phase == DONE:
            break
    seen["base"] = base
    return st, plant, seen


def spec(watts: float, **kw: object) -> Spec:
    return Spec(reduction_watts=watts, margin_w=30, ramp_s=300, hold_s=300, **kw)  # type: ignore[arg-type]


def test_make_fleet_takes_each_number_from_the_right_source() -> None:
    by_name = {t.name: t for t in FLEET.types}
    assert by_name[T4].nodes == 2 and by_name[A100].nodes == 3
    assert by_name[T4].model.parked_w == 17.6  # our measurement
    assert by_name[A100].model.parked_w == pytest.approx(42.5)  # the contract
    assert by_name[T4].model.node_w(0) == pytest.approx(32.7)  # calibration's zero-load step
    assert "Tesla T4" in by_name[T4].clock.source and "A100" in by_name[A100].clock.source  # each its own table
    assert "per GPU type" in FLEET.source
    # No calibration: the contract prior, per type. No node list: one anonymous type.
    assert make_fleet(None, NODE_TYPES, BOOK, HW, 3.3).source == "contract prior"
    assert [t.name for t in make_fleet(None, {}, BOOK, HW, 3.3).types] == ["all"]


def test_without_root_the_event_parks_an_a100_and_keeps_most_flex() -> None:
    st, plant, seen = run_event(spec(100))
    assert st.phase == DONE and st.ramp_met
    assert seen["base"] - seen["watts"] >= 100  # type: ignore[operator]
    gone = set(NODE_TYPES) - set(seen["pods"].values())  # type: ignore[attr-defined]
    assert gone and all(NODE_TYPES[n] == A100 for n in gone)  # parked A100s, never a T4
    assert all(c == 1.0 for c in seen["clock"].values())  # type: ignore[attr-defined]
    assert seen["flex"] > 0  # type: ignore[operator]
    # released: everything back
    assert len(plant.pods) == 5 and plant.flex_admit == 1.0


def test_with_root_the_event_uses_clock_locks_and_sheds_no_flex() -> None:
    st, plant, seen = run_event(spec(100, allow_root=True))
    assert st.phase == DONE and st.ramp_met
    assert seen["base"] - seen["watts"] >= 100  # type: ignore[operator]
    assert seen["flex"] == 1.0 and len(seen["pods"]) == 5  # type: ignore[arg-type]
    held: State = seen["state"]  # type: ignore[assignment]
    assert 0.38 <= held.clock_ratio < 1.0 and held.clock_by_type[A100] < 1.0
    # The locks are re-applied every tick, per GPU type, on that type's nodes only.
    locks: list[SetClock] = seen["locks"]  # type: ignore[assignment]
    assert locks and all(set(a.nodes) <= {n for n, g in NODE_TYPES.items() if g in (T4, A100)} for a in locks)
    assert any(a.nodes == ("w3", "w4", "w5") for a in locks)
    # released: clocks back to full on every node
    assert all(c == 1.0 for c in plant.clock.values()) and st.clock_ratio == 1.0 and not st.clock_by_type


def test_deep_cut_with_root_combines_levers_and_meets_a_cap() -> None:
    st, _, seen = run_event(spec(200, allow_root=True, mode="cap"))
    held: State = seen["state"]  # type: ignore[assignment]
    assert st.phase == DONE
    assert seen["base"] - seen["watts"] >= 200  # type: ignore[operator]
    assert len(seen["pods"]) < 5  # type: ignore[arg-type]
    assert held.above_target_s == 0.0
    assert sum(held.replicas_by_type.values()) == held.replicas == len(seen["pods"])  # type: ignore[arg-type]


def test_state_round_trips_through_status_with_types() -> None:
    _, _, seen = run_event(spec(150, allow_root=True))
    held: State = seen["state"]  # type: ignore[assignment]
    assert State.from_k8s(held.to_k8s()).clock_by_type == dict(held.clock_by_type)
    assert State.from_k8s(held.to_k8s()).replicas_by_type == dict(held.replicas_by_type)


def test_event_waits_until_every_replica_is_placed() -> None:
    plant = Plant()
    o = plant.observe(0.0)
    short = Pool("pbo/mock-llm", 5, 4, o.pools[0].pods[:4])  # one pod not scheduled yet
    st, acts = step(spec(100), BOOK, FLEET, State(), Observation(0, o.cluster_w, o.instant_w, 5, LOAD, (short,),
                                                                  node_types=NODE_TYPES))  # fmt: skip
    assert st.phase == "Pending" and acts == [] and "placed" in st.message


def test_single_curve_model_still_works_as_one_type() -> None:
    # Older callers pass a PowerModel; the policy wraps it into a one-type fleet.
    one = FLEET.types[0].model
    assert Fleet.single(one, 5).cluster_w({"all": 5}, {}, 8.0) == pytest.approx(one.cluster_w(5, 8.0, 5))


def test_ladder_baseline_is_blind_to_gpu_type() -> None:
    # Equal batch fill everywhere, so the ladder's "emptiest batch" rule takes pods in name order:
    # here the two T4s, which give back the least. The optimiser would have parked an A100.
    _, _, seen = run_event(spec(100, policy="ladder"))
    held: State = seen["state"]  # type: ignore[assignment]
    assert seen["flex"] == 0.0 and held.replicas_by_type[T4] < 2
    assert sum(held.replicas_by_type.values()) == held.replicas


def test_event_with_a_pinned_real_gpu_locks_its_clock_but_never_removes_it() -> None:
    # GKE session 3 layout: the pool owns 4 emulated A100 replicas; the vLLM server on the real T4
    # (node "t4") is pinned. 6 req/s over 5 servers.
    real = "Tesla T4"
    nodes = {"t4": real, "c1": A100, "c2": A100, "c3": A100, "c4": A100}
    cal = {"types": {real: {"points": [[0, 32.7], [0.5, 63], [1.0, 67.2], [2.0, 67.9]]},
                     A100: calibration()["types"][A100]}}  # fmt: skip
    fleet = make_fleet(cal, nodes, BOOK, HW, 3.3, pinned_nodes=("t4",))
    assert {t.name: (t.nodes, t.pinned) for t in fleet.types} == {A100: (4, 0), real: (1, 1)}
    load = Load(4.0, 2.0)
    pods = tuple(Replica(f"p-{n}", n, 0.4) for n in nodes if n != "t4")
    pool = Pool("pbo/mock-llm", 4, 4, pods)
    base = fleet.cluster_w({A100: 4, real: 0}, {}, 6.0)

    def o(t: float, w: float) -> Observation:
        return Observation(t, w, w, 5, load, (pool,), noise_w=5.0, node_types=nodes)

    sp = spec(250, allow_root=True)  # deep enough that parking alone is not the cheapest answer
    st, acts = step(sp, BOOK, fleet, State(), o(0, base))
    assert st.replicas_by_type[real] == 0 and set(st.replicas_by_type) == {A100, real}
    assert sum(st.replicas_by_type.values()) == st.replicas >= 1
    gone = [n for a in acts if isinstance(a, ScaleDown) for n in a.victim_nodes]
    assert "t4" not in gone  # the pinned server is never a victim
    locks = {a.nodes: a.clock_ratio for a in acts if isinstance(a, SetClock)}
    assert locks and all(r < 1.0 for r in locks.values())  # clock locks, one per GPU type's nodes
    assert set(locks) <= {("t4",), ("c1", "c2", "c3", "c4")}
    # Once settled under the aim, the event holds, and the locks are re-applied per node group.
    st, _ = step(sp, BOOK, fleet, st, o(120, base - 320))
    assert st.phase == HOLDING
    assert {a.nodes for a in clock_actions(st, nodes)} == set(locks)
