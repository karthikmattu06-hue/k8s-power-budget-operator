"""Power model, optimiser, ladder baseline and contract adapter."""

from __future__ import annotations

from pathlib import Path

import pytest

from pbo.curves import load_curves
from pbo.hardware import load_hardware
from pbo.operator.levers import default_book, from_contract
from pbo.operator.model import Fleet, GpuType, PowerModel
from pbo.operator.planner import Constraints, Knobs, Load, ladder, optimise, utilisation

CONTRACT = Path(__file__).resolve().parents[1] / "curves" / "lever-curves-v0.3.json"

# A concave node curve like the one the emulator produces: most power is drawn as soon as a
# replica is busy at all; more load adds a little.
POINTS = [(0.4, 150), (0.8, 165), (1.2, 172), (1.6, 178), (2.0, 185), (2.6, 195)]
MODEL = PowerModel.from_points(POINTS, parked_w=42.5, max_w=210)
LOAD = Load(protected_rps=5.33, flex_rps=2.67)  # 8 rps, equal thirds
NODES = 5


def cons(target: float, allow: bool = True, min_replicas: int = 1) -> Constraints:
    return Constraints(target, min_replicas, 0.6, 3.3, NODES, allow)


# -- model ----------------------------------------------------------------------------


def test_model_interpolates_extrapolates_and_parks() -> None:
    assert MODEL.node_w(0) == 42.5  # idle replica ~ parked (point added automatically)
    assert MODEL.node_w(1.0) == pytest.approx(168.5)
    assert MODEL.node_w(5.0) == 210  # extrapolation clamped at max
    assert MODEL.cluster_w(4, 8.0, NODES) == pytest.approx(4 * 185 + 42.5)
    assert MODEL.with_bias(-10).cluster_w(4, 8.0, NODES) == pytest.approx(4 * 185 + 42.5 - 10)


def test_contract_prior_is_a_straight_line() -> None:
    m = PowerModel.contract_prior(42.5, 210, 3.3)
    assert m.node_w(1.65) == pytest.approx((42.5 + 210) / 2)
    assert m.source == "contract prior"


# -- optimiser ------------------------------------------------------------------------


def test_optimiser_finds_the_cheap_mix() -> None:
    """Baseline 5 replicas = 890 W. Aim 765 W. Cheapest: 4 replicas + 60 % of flex."""
    plan = optimise(Knobs(5, 1.0), LOAD, MODEL, cons(765))
    assert plan.feasible and plan.end == Knobs(4, 0.6)
    assert plan.next_move == "admission"  # admission first: spike-free and lowers utilisation
    assert plan.predicted_w <= 765 and plan.utilisation <= 0.6


def test_optimiser_never_breaks_premium_to_save_flex() -> None:
    """3 replicas with all flex would meet power but sit at 81 % utilisation: not allowed."""
    plan = optimise(Knobs(5, 1.0), LOAD, MODEL, cons(700))
    assert plan.feasible
    assert utilisation(plan.end, LOAD, 3.3) <= 0.6
    assert plan.end.replicas == 3 and plan.end.flex_admit == 0.2  # 0.1 steps keep a fifth of flex


def test_infeasible_target_gives_deepest_safe_cut() -> None:
    plan = optimise(Knobs(5, 1.0), LOAD, MODEL, cons(300))
    assert not plan.feasible and "no plan" in plan.reason
    assert utilisation(plan.end, LOAD, 3.3) <= 0.6


def test_cap_mode_without_replica_moves_uses_admission_only() -> None:
    plan = optimise(Knobs(5, 1.0), LOAD, MODEL, cons(860, allow=False))
    assert plan.end.replicas == 5 and plan.end.flex_admit < 1.0


def test_knobs_never_move_up_during_an_event() -> None:
    plan = optimise(Knobs(4, 0.25), LOAD, MODEL, cons(500))
    assert plan.end.replicas <= 4 and plan.end.flex_admit <= 0.25


# -- ladder baseline --------------------------------------------------------------------


def test_ladder_sheds_all_flex_then_replicas() -> None:
    p1 = ladder(Knobs(5, 1.0), LOAD, MODEL, cons(765))
    assert p1.next_move == "admission" and p1.end.flex_admit == 0.0
    p2 = ladder(Knobs(5, 0.0), LOAD, MODEL, cons(765))
    assert p2.next_move == "replica" and p2.end.replicas == 4


# -- contract adapter -------------------------------------------------------------------


def test_contract_feeds_speeds_power_and_slos() -> None:
    b = from_contract(load_curves(CONTRACT))
    assert b.speed_s == {"admission": 8.0, "replica": 90.0, "clock": 10.0}  # clock: contract n/a -> default
    assert b.root_levers == {"clock"}
    assert b.parked_w == pytest.approx(42.5) and b.busy_w == pytest.approx(210)
    assert b.slo["premium_ttft_p99_s"] == 2.0 and b.slo["flex_ttlt_s"] == 600.0
    assert b.allowed == {"admission", "replica"}
    assert "borrowed from prefill" in b.sources["speed_admission"]  # labelled, not hidden
    assert "combined" in b.combined_levers_note


def test_default_book_is_labelled() -> None:
    assert default_book().sources == {"all": "default"}


# -- several GPU types, and the clock lever -------------------------------------------------

T4_CLOCK = load_hardware(CONTRACT.parent / "gpu-hardware.json").types["Tesla T4"].clock
# Two node types as calibration would record them on the emulated cluster (2 x T4, 3 x A100).
T4 = GpuType("T4", 2, PowerModel.from_points([(0, 32.7), (0.4, 60.6), (0.8, 66.1), (1.6, 67.6)], 17.6, 67.6), T4_CLOCK)
A100 = GpuType(
    "A100", 3, PowerModel.from_points([(0, 42.5), (0.4, 122), (0.8, 149), (1.6, 170), (2.0, 178)], 42.5, 210), T4_CLOCK
)
FLEET = Fleet((A100, T4))
START = Knobs(5, 1.0, (("A100", 3), ("T4", 2)))


def fcons(target: float, slowdown: float | None = None, allow: bool = True) -> Constraints:
    return Constraints(target, 1, 0.6, 3.3, 5, allow, slowdown)


def test_fleet_with_one_type_matches_the_single_curve() -> None:
    one = Fleet.single(MODEL.with_bias(-7), NODES)
    assert one.cluster_w({"all": 4}, {}, 8.0) == pytest.approx(MODEL.with_bias(-7).cluster_w(4, 8.0, NODES))
    assert one.nodes == NODES


def test_clock_lock_scales_only_the_power_above_idle() -> None:
    assert A100.node_w(1.6, 0.5) == pytest.approx(42.5 + 0.77 * (170 - 42.5))
    assert T4.node_w(0.0, 0.38) == pytest.approx(32.7)  # idle floor does not move
    base = FLEET.cluster_w({"A100": 3, "T4": 2}, {}, 8.0)
    assert base == pytest.approx(3 * 170 + 2 * 67.6)
    assert FLEET.cluster_w({"A100": 2, "T4": 2}, {}, 8.0) == pytest.approx(2 * 178 + 2 * 67.6 + 42.5)


def test_optimiser_parks_the_gpu_type_that_gives_back_more() -> None:
    base = FLEET.cluster_w(START.counts(FLEET), START.clocks(FLEET), 8.0)
    plan = optimise(START, LOAD, FLEET, fcons(base - 80))
    assert plan.feasible and dict(plan.end.by_type) == {"A100": 2, "T4": 2}  # an A100, not a T4
    assert plan.end.flex_admit >= 0.8 and plan.utilisation <= 0.6 + 1e-9
    assert dict(plan.end.clock) == {"A100": 1.0, "T4": 1.0}  # no permission, no clock lock


def test_optimiser_prefers_a_clock_lock_to_shedding_when_allowed() -> None:
    base = FLEET.cluster_w(START.counts(FLEET), START.clocks(FLEET), 8.0)
    plan = optimise(START, LOAD, FLEET, fcons(base - 80, slowdown=1.2))
    assert plan.feasible and plan.end.replicas == 5 and plan.end.flex_admit == 1.0
    assert dict(plan.end.clock)["A100"] < 1.0 and plan.next_move == "clock"
    # No slow-down accepted: only the levels measured as free (0.5 and above) are tried.
    strict = optimise(START, LOAD, FLEET, fcons(base - 80, slowdown=1.0))
    assert min(dict(strict.end.clock).values()) >= 0.5


def test_deep_cut_combines_clock_parking_and_admission() -> None:
    base = FLEET.cluster_w(START.counts(FLEET), START.clocks(FLEET), 8.0)
    plan = optimise(START, LOAD, FLEET, fcons(base - 250, slowdown=1.2))
    assert plan.feasible and plan.end.replicas < 5 and plan.end.flex_admit < 1.0
    assert dict(plan.end.by_type)["T4"] == 2  # keeps the GPUs that serve the same load for fewer watts
    slow = max(T4_CLOCK.tpot_mult(r) for r in dict(plan.end.clock).values())
    assert LOAD.admitted(plan.end.flex_admit) / plan.end.replicas * slow / 3.3 <= 0.6 + 1e-9


def test_fleet_knobs_never_move_back_up() -> None:
    cur = Knobs(4, 0.5, (("A100", 2), ("T4", 2)), (("A100", 0.5), ("T4", 1.0)))
    plan = optimise(cur, LOAD, FLEET, fcons(900, slowdown=1.2))  # target far above: nothing to do
    assert plan.end == Knobs(4, 0.5, (("A100", 2), ("T4", 2)), (("A100", 0.5), ("T4", 1.0)))
    frozen = optimise(START, LOAD, FLEET, fcons(300, allow=False))
    assert frozen.end.replicas == 5 and not frozen.feasible


def test_ladder_takes_from_the_largest_type() -> None:
    step = ladder(Knobs(5, 0.0, (("A100", 3), ("T4", 2))), LOAD, FLEET, fcons(300))
    assert step.next_move == "replica" and dict(step.end.by_type) == {"A100": 2, "T4": 2}


def test_pinned_replica_shares_load_and_can_be_slowed_but_not_removed() -> None:
    # GKE layout: 4 emulated A100 replicas the operator owns, plus the vLLM server on the real T4,
    # which it may clock-lock but not scale.
    from dataclasses import replace

    a100 = replace(A100, nodes=4)
    t4 = replace(T4, nodes=1, pinned=1)
    fleet = Fleet((a100, t4))
    start = Knobs(4, 1.0, (("A100", 4), ("T4", 0)))
    assert fleet.serving(start.counts(fleet)) == 5
    # 8 req/s over 5 servers = 1.6 each: four A100s at 170 W and the T4 at 67.6 W.
    base = fleet.cluster_w(start.counts(fleet), start.clocks(fleet), 8.0)
    assert base == pytest.approx(4 * 170 + 67.6)
    plan = optimise(start, LOAD, fleet, fcons(base - 60, slowdown=1.2))
    assert plan.feasible and dict(plan.end.by_type) == {"A100": 4, "T4": 0}  # nothing parked
    assert dict(plan.end.clock)["A100"] < 1.0
    deep = optimise(start, LOAD, fleet, fcons(base - 300, slowdown=1.2))
    assert dict(deep.end.by_type)["T4"] == 0 and deep.end.replicas >= 1  # the pinned server is never in the count
    # Utilisation counts the pinned server as capacity: 3 A100s + T4 = 4 servers.
    assert deep.utilisation <= 0.6 + 1e-9
