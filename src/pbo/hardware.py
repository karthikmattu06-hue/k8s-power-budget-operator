"""Measured facts about GPU types (``curves/gpu-hardware.json``). Stdlib only.

Two programs read this file, for different reasons:

* the **emulator**, so an emulated node can behave like a card we measured (its power against
  utilisation, and what a clock lock does to it);
* the **operator**, for the two things it cannot learn from a running cluster without disturbing
  it: what a GPU draws with no server on it (parked), and what a clock lock would do.

What a clock lock does is a table, not a formula. The first version of the emulator assumed the
textbook cube law (power ~ clock^3). The T4 measured on 1 Dec 2026 does nothing of the kind:
locking at half the maximum clock removed 23 % of the power above idle, where the cube law says
88 %. So the table below is the measurement, and :class:`ClockCurve` only interpolates it.

The A100 has no full entry (its power levels come from the lever-curve contract), but it has its
own clock table under ``clock_curves``, measured on an A100-SXM4 in a companion study. It responds
far more than the T4: 60 % of the power above idle left at 0.78 x max clock, for 12 % slower
tokens. A GPU model with no table at all borrows the fallback (the T4's), labelled as assumed.

Which GPU each *emulated* node pretends to be is a per-node map (``parse_gpu_models``), shared by
the power emulator and the mock server so that watts and latency follow the same table.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

DEFAULT_PATH = os.environ.get("PBO_HARDWARE", "curves/gpu-hardware.json")
EMULATED_SUFFIX = " (emulated)"  # the emulator adds this to modelName; stripped before a lookup


def interp(points: Sequence[tuple[float, float]], x: float) -> float:
    """Straight lines between ``points`` (sorted by x); flat beyond either end."""
    if x <= points[0][0]:
        return points[0][1]
    for (x0, y0), (x1, y1) in pairwise(points):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 > x0 else y1
    return points[-1][1]


@dataclass(frozen=True)
class ClockCurve:
    """What locking the GPU clock at ``ratio`` x maximum does, relative to no lock.

    ``rows`` are ``(ratio, power_mult, tpot_mult, ttft_mult)``, sorted by ratio:
    * ``power_mult`` -- multiplier on the watts *above idle* (the idle floor does not move);
    * ``tpot_mult``  -- multiplier on the time per output token (decode);
    * ``ttft_mult``  -- multiplier on the time to first token (prompt processing).
    """

    rows: tuple[tuple[float, float, float, float], ...] = ((1.0, 1.0, 1.0, 1.0),)
    source: str = "none (clock lever has no effect)"

    def _col(self, i: int, ratio: float) -> float:
        return interp([(r[0], r[i]) for r in self.rows], ratio)

    def power_mult(self, ratio: float) -> float:
        return self._col(1, ratio)

    def tpot_mult(self, ratio: float) -> float:
        return self._col(2, ratio)

    def ttft_mult(self, ratio: float) -> float:
        return self._col(3, ratio)

    def levels(self, max_slowdown: float) -> tuple[float, ...]:
        """Clock ratios worth trying, highest first: the measured rows whose token slow-down is
        within ``max_slowdown``, plus 1.0 (no lock). Rows that save nothing over a higher one are
        dropped (on the T4, anything above 0.5 x max)."""
        out = [1.0]
        for ratio, power, tpot, _ in sorted(self.rows, reverse=True):
            if ratio < 1.0 and tpot <= max_slowdown + 1e-9 and power < self.power_mult(out[-1]) - 1e-9:
                out.append(ratio)
        return tuple(out)


NO_CLOCK = ClockCurve()


@dataclass(frozen=True)
class GpuFacts:
    """One GPU type's entry. Watts are for one board."""

    name: str
    nominal_w: float
    max_sm_clock_mhz: float
    parked_w: float  # no server process on the GPU
    idle_loaded_w: float  # model in memory, no requests
    busy_w: float  # serving at or above about a third of capacity
    batch_independent_frac: float  # share of the busy power that does not depend on batch size
    load_curve: tuple[tuple[float, float], ...]  # (utilisation, share of busy - idle_loaded)
    clock: ClockCurve
    source: str


@dataclass(frozen=True)
class Hardware:
    types: Mapping[str, GpuFacts]
    fallback_clock: ClockCurve = NO_CLOCK
    clock_only: Mapping[str, ClockCurve] = field(default_factory=dict)  # models with only a clock table

    def get(self, model_name: str) -> GpuFacts | None:
        """Look a GPU up by the name it reports (DCGM's ``modelName``), emulated or real."""
        return self.types.get(model_name.removesuffix(EMULATED_SUFFIX))

    def clock_for(self, model_name: str) -> ClockCurve:
        """The model's own clock table (full entry, or clock-only entry); else the borrowed fallback."""
        facts = self.get(model_name)
        if facts is not None:
            return facts.clock
        return self.clock_only.get(model_name.removesuffix(EMULATED_SUFFIX), self.fallback_clock)


def _clock(entry: Mapping[str, Any], source: str) -> ClockCurve:
    rows = sorted(tuple(float(v) for v in row) for row in entry["points"])
    for row in rows:
        if len(row) != 4 or not 0 < row[0] <= 1:
            raise ValueError(f"clock_curve rows are [ratio in (0,1], power, tpot, ttft]; got {row}")
    return ClockCurve(tuple((r[0], r[1], r[2], r[3]) for r in rows), source)


def parse_hardware(raw: Mapping[str, Any]) -> Hardware:
    types: dict[str, GpuFacts] = {}
    for name, t in raw.get("types", {}).items():
        types[name] = GpuFacts(
            name=name,
            nominal_w=float(t["nominal_w"]),
            max_sm_clock_mhz=float(t["max_sm_clock_mhz"]),
            parked_w=float(t["parked_w"]),
            idle_loaded_w=float(t["idle_loaded_w"]),
            busy_w=float(t["busy_w"]),
            batch_independent_frac=float(t.get("batch_independent_frac", 1.0)),
            load_curve=tuple(sorted((float(u), float(f)) for u, f in t["load_curve"]["points"])),
            clock=_clock(t["clock_curve"], f"measured: {name}"),
            source=str(t.get("source", "")),
        )
    fb = raw.get("clock_curve_fallback", {}).get("type")
    fallback = NO_CLOCK
    if fb in types:
        fallback = ClockCurve(types[fb].clock.rows, f"borrowed from {fb} (assumed)")
    clock_only = {
        name: _clock(entry, f"measured: {name} family (companion study)")
        for name, entry in raw.get("clock_curves", {}).items()
    }
    return Hardware(types, fallback, clock_only)


# Emulated GPU models: short name on the command line -> the model name DCGM would report.
GPU_MODELS = {"a100": "NVIDIA A100-PCIE-40GB", "t4": "Tesla T4"}


def parse_gpu_models(text: str) -> dict[str, str]:
    """``"node-a=t4,node-b=a100"`` -> {"node-a": "t4", "node-b": "a100"}."""
    out: dict[str, str] = {}
    for part in filter(None, (x.strip() for x in text.split(","))):
        node, _, model = part.partition("=")
        if model not in GPU_MODELS:
            raise ValueError(f"bad --gpu-models entry {part!r}; expected node=<{'|'.join(GPU_MODELS)}>")
        out[node.strip()] = model
    return out


def load_hardware(path: str | Path = DEFAULT_PATH) -> Hardware:
    return parse_hardware(json.loads(Path(path).read_text()))
