"""Power model of one emulated GPU (pure functions, no I/O).

The emulated nodes have no GPU, so the emulator *computes* a wattage from what
the serving pod reports (how busy it is, at what clock) and publishes it under
the same metric name a real NVIDIA DCGM exporter uses. The operator cannot tell
the difference, which is the point: its control loop is tested end to end.

Model, per GPU:

    P = parked                                                             (no serving pod)
    P = idle + (busy_role - idle) * load(duty) * (w + (1 - w) * fill) * clock_mult(clock_ratio)

Two GPU types are emulated, so a cluster can mix them (``--gpu-models`` on the emulator):

* **a100** -- numbers from the lever-curve contract (parked 0.17, busy 0.84 of 250 W). ``idle``
  equals ``parked`` (the contract has one idle number), ``load(duty) = duty`` and ``w = 0.6``
  (assumed). The clock table is measured (companion study); the rest is the contract's.
* **t4** -- our own measurement (``curves/gpu-hardware.json``, GKE, 1 Dec 2026): parked 17.6 W,
  idle with the model loaded 32.7 W, busy 67.6 W; ``load`` is the measured curve against GPU
  utilisation; ``w = 1`` (power did not move between 3 and 14 requests in the batch).

* ``parked`` -- power with no server on the GPU, as a fraction of nominal.
* ``idle`` -- power with a server loaded but no requests. On the T4 this is almost twice the
  parked power: the loaded model keeps the memory and the clocks awake.
* ``busy_role`` -- power when fully busy, which depends on what the GPU is doing:
  prefill 0.92, decode 0.79, mixed ("mono") 0.84 (contract ``states``).
* ``duty`` -- 0..1, share of time the GPU ran any request (reported by the serving pod).
* ``fill`` -- 0..1, how full the batch was over that time.
* ``w`` -- the share of the dynamic power that does *not* depend on batch size. Decode is
  memory-bound: each step streams all model weights from GPU memory whatever the batch,
  like a bus that burns most of its fuel driving the route however many passengers ride.
  So a GPU running a small batch already draws much of its busy power. Default 0.6,
  **assumed**; to be calibrated from measured power at 2-3 loads per lever entry.
  With ``w = 0`` the model is linear in fill, and moving load between replicas changes
  total power by nothing -- the flaw this term fixes (consolidation must save power,
  as the contract's replica-removal depth says it does).
* ``clock_mult`` -- what a clock lock does to the power above idle: the table measured on the
  T4 (:class:`pbo.hardware.ClockCurve`). The first version used the textbook cube law
  (frequency x voltage^2) instead; the T4 lost 23 % at half clock where the cube law says 88 %,
  and the first experiment batch's "uniform slow-down wins" result came from that error. The
  a100 type has its own table, measured on an A100-SXM4 in a companion study (60 % left at
  0.78 x max clock); batch 2 had borrowed the T4's table for it, which understated the lever.

A node with no serving pod (or one that stopped reporting) draws parked power.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from pbo.curves import CurveBook
from pbo.hardware import GPU_MODELS as MODEL_NAMES
from pbo.hardware import NO_CLOCK, ClockCurve, GpuFacts, Hardware, interp

# Fallback numbers = the contract's values at 0.3 rev 2, used when no CurveBook is given (tests).
_DEFAULT_BUSY = {"prefill": 0.92, "decode": 0.79, "mono": 0.84}


@dataclass(frozen=True)
class PowerParams:
    nominal_w: float = 250.0  # emulated A100-PCIe board power
    parked_frac: float = 0.17
    busy_frac_by_role: Mapping[str, float] = field(default_factory=lambda: dict(_DEFAULT_BUSY))
    max_sm_clock_mhz: float = 1410.0  # A100 boost clock; only used for the SM-clock metric
    batch_independent_frac: float = 0.6  # ``w`` above; assumed until calibrated
    idle_frac: float | None = None  # server loaded, no requests; None = same as parked
    load_curve: tuple[tuple[float, float], ...] | None = None  # (duty, share of dynamic); None = linear
    clock: ClockCurve = NO_CLOCK  # effect of a clock lock; NO_CLOCK = none
    model_name: str = "NVIDIA A100-PCIE-40GB"

    def __post_init__(self) -> None:
        if not 0.0 <= self.batch_independent_frac <= 1.0:
            raise ValueError("batch_independent_frac must be in [0, 1]")

    @property
    def parked_w(self) -> float:
        return self.nominal_w * self.parked_frac

    @property
    def idle_w(self) -> float:
        return self.nominal_w * (self.parked_frac if self.idle_frac is None else self.idle_frac)

    @classmethod
    def from_facts(cls, f: GpuFacts) -> PowerParams:
        """An emulated node that behaves like a card we measured (the T4)."""
        busy = f.busy_w / f.nominal_w
        return cls(
            nominal_w=f.nominal_w,
            parked_frac=f.parked_w / f.nominal_w,
            # Only mixed traffic was measured; the split roles reuse its busy power.
            busy_frac_by_role={"prefill": busy, "decode": busy, "mono": busy},
            max_sm_clock_mhz=f.max_sm_clock_mhz,
            batch_independent_frac=f.batch_independent_frac,
            idle_frac=f.idle_loaded_w / f.nominal_w,
            load_curve=f.load_curve,
            clock=f.clock,
            model_name=f.name,
        )

    @classmethod
    def from_curvebook(
        cls,
        book: CurveBook,
        nominal_w: float = 250.0,
        batch_independent_frac: float = 0.6,
        clock: ClockCurve = NO_CLOCK,
    ) -> PowerParams:
        """Read parked and busy fractions from the lever-curve contract's ``states``."""

        def frac(state: str, pool: str, fallback: float) -> float:
            n = book.state_frac(state, pool)
            return float(n.value) if n.known and n.value is not None else fallback

        return cls(
            nominal_w=nominal_w,
            batch_independent_frac=batch_independent_frac,
            clock=clock,
            parked_frac=frac("parked", "any", 0.17),
            busy_frac_by_role={
                "prefill": frac("busy", "prefill", _DEFAULT_BUSY["prefill"]),
                "decode": frac("busy", "decode", _DEFAULT_BUSY["decode"]),
                # The contract calls the mixed state "busy_monolithic".
                "mono": frac("busy_monolithic", "any", _DEFAULT_BUSY["mono"]),
            },
        )


def gpu_watts(p: PowerParams, role: str | None, duty: float, fill: float, clock_ratio: float) -> float:
    """Board power in watts. ``role=None`` means no serving pod: parked."""
    if role is None:
        return p.parked_w
    if role not in p.busy_frac_by_role:
        raise ValueError(f"unknown role {role!r}; expected one of {sorted(p.busy_frac_by_role)}")

    def clamp(x: float) -> float:
        return min(max(x, 0.0), 1.0)

    w = p.batch_independent_frac
    by_duty = interp(p.load_curve, clamp(duty)) if p.load_curve else clamp(duty)
    load = by_duty * (w + (1.0 - w) * clamp(fill))
    idle = p.idle_w / p.nominal_w
    dynamic = (p.busy_frac_by_role[role] - idle) * load * p.clock.power_mult(clamp(clock_ratio))
    return p.nominal_w * (idle + dynamic)


GPU_MODELS = tuple(MODEL_NAMES)


def params_for(gpu_model: str, book: CurveBook, hw: Hardware, batch_independent_frac: float = 0.6) -> PowerParams:
    """Power model of an emulated node of type ``gpu_model`` ("a100" or "t4")."""
    if gpu_model == "t4":
        facts = hw.get("Tesla T4")
        if facts is None:
            raise ValueError("gpu-hardware.json has no 'Tesla T4' entry")
        return PowerParams.from_facts(facts)
    if gpu_model == "a100":
        return PowerParams.from_curvebook(
            book, batch_independent_frac=batch_independent_frac, clock=hw.clock_for(MODEL_NAMES["a100"])
        )
    raise ValueError(f"unknown GPU model {gpu_model!r}; expected one of {GPU_MODELS}")
