# ADR-0009: Emulator recalibrated from the T4, two GPU types, and the clock as a planned lever

Date: 2026-12-01 · Status: accepted

## Context

* The first experiment batch (12 Nov, `results/batch1`) had the "slow every GPU down equally"
  baseline beating the optimiser: -329 W with no flex shed. Two properties of the emulated cluster
  produced that: the emulator assumed the textbook law *power ~ clock^3*, and all five nodes were
  identical, so there was nothing to allocate between.
* On 1 Dec the real Tesla T4 on GKE was measured (ADR-0008; `results/gke-20261201-*`):

  | clock lock (x max) | power above idle | time per token |
  |---|---|---|
  | none / 0.88 / 0.75 / 0.63 | 100 % / 100 % / 96 % / 96 % | unchanged |
  | 0.50 | 77 % | unchanged |
  | 0.38 | 69 % | +18 % |
  | 0.25 | 44 % | 2.1x |

  The cube law predicts 13 % at 0.50 and 2 % at 0.25. It is wrong by a factor of 6 or more.
* The same session gave three power levels the contract does not separate: no server on the GPU
  17.6 W, server loaded but idle 32.7 W, busy 67.6 W (reached at about a third of capacity, and
  flat from 3 to 14 requests in the batch).

## Decision

**Measured hardware file.** `curves/gpu-hardware.json` holds what this project measured, per GPU
model: the three power levels, power against GPU utilisation, and the clock table above (power,
time per token, time to first token). It is separate from the lever-curve contract, which has
another producer. `pbo.hardware` loads it; nothing else parses it.

**Emulator.** The cube law is removed. A clock lock multiplies the power above idle by the
measured table. Each emulated node is one of two types, chosen per node name
(`--gpu-models "pbo-worker=t4,pbo-worker2=t4"`), reported in DCGM's `modelName` label:

* `t4` behaves like the measured card (parked, idle-loaded, busy, utilisation curve, clock table);
* `a100` keeps the contract's numbers (parked 17 %, busy 84 % of 250 W) and the assumed
  batch term, and **borrows** the T4's clock table as fractions.

The mock server's latency under a clock lock follows the same table (the earlier "prefill time
doubles at half clock" and "decode knee at 0.6" were assumptions the T4 contradicted).

**Operator.** Nodes are grouped by the `modelName` they report. Per type it keeps a power curve
(calibration now records one curve per model, starting at zero load), parked watts (hardware file
if the type is in it, else the contract) and a clock table. The search is over flex admit level x
replicas per type x clock level per type; it decides *which* GPUs to park and which to slow.
Clock locks are a root lever: tried only with `allowRoot: true`, and only at levels whose
measured token slow-down is within `maxSlowdown` (default 1.2). A slowed replica's capacity is
divided by its slow-down in the utilisation constraint.

**Baselines stay blind.** `ladder` removes the emptiest replica whatever GPU it is on; `uniform`
steps every clock down together. That is the comparison: the same levers without the allocation.

## Consequences

* Batch 1 is kept as recorded and described as what it was: identical nodes and an assumed
  clock law. Batch 2 (`make experiments BATCH=batch2`) runs on 2 x T4-like + 3 x A100-like nodes.
* Circularity to state in the report: on emulated nodes the clock response *is* the T4 table by
  construction, and the operator predicts with the same table. Only the load curve is learned
  independently (calibration). The table is independent evidence only for the real T4.
* The two emulated types serve requests at the same speed; they differ in power only.
* The clock table is one load level, 60 s per row, about +-8 W of noise per row. Good enough to
  reject the cube law; not a precise curve.

## Amendment, 2 Dec 2026: the A100 gets its own clock table

Batch 2 ran with the A100-like nodes borrowing the T4's clock table. A companion measurement study
(11 Nov 2026, 8 x NVIDIA A100-SXM4-40GB, clock locks on the decode GPU of a split vLLM pair) shows
the A100 responds far more strongly:

| clock lock (x max 1410 MHz) | power above idle | median time per token |
|---|---|---|
| 0.78 (1100 MHz) | 60 % | +12 % |
| 0.57 (810 MHz) | 49 % | +36 % |

(The T4 at the same ratios: 96 % and about 85 %, with no slow-down.) The T4 under load already
runs at about 0.7 of its maximum clock because its 70 W limit binds, so a lock above that does
nothing; the A100 at half its power limit runs at full clock, so a lock bites at once.

* `curves/gpu-hardware.json` gains `clock_curves`, a clock-only table for GPU models whose power
  levels come from elsewhere. The emulated A100 nodes, the mock server on those nodes and the
  operator all use it. The mock server now takes the same node-to-GPU map as the emulator.
* Batch 2's clock runs therefore **understate** what a clock lock does on A100-like nodes, which
  made uniform slow-down look worse than it is. Batch 3 reruns the eight clock-using events;
  the two policies that never touch the clock (optimiser without permission, ladder) are unaffected.
* Still an approximation: a 400 W SXM4 board stands in for the 250 W PCIE, the load was decode-only,
  and nothing is measured between 0.78 and full clock or below 0.57.
