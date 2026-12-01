# ADR-0008: Real GPU node on GKE, with one agent for telemetry and clock control

Date: 2026-11-30 · Status: accepted

## Context

Kind results rest on an emulator whose two key assumptions are unmeasured on our hardware: that
GPU power flattens with load, and that dynamic power falls with the cube of clock speed. The
project has quota for one NVIDIA T4. The first experiment batch showed uniform clock slow-down
beating the optimiser, a result that depends entirely on the second assumption.

## Decision

* **Infrastructure as code.** Terraform creates a zonal GKE Standard cluster, a Spot CPU pool, a
  Spot T4 pool (driver installed by GKE) and an Artifact Registry repo; `make gke-down` destroys
  it after every session. Zone and Spot are variables (Spot T4 capacity varies by zone).
* **Real server.** vLLM serving Qwen2.5-1.5B-Instruct under the model name the load generator
  already uses, 16 batch slots like the mock.
* **One privileged agent instead of NVIDIA's DCGM exporter.** `pbo-gpu-agent` reads `nvidia-smi`
  each second and publishes the same DCGM metric names and labels as the emulator, and exposes
  clock lock/reset (`nvidia-smi -lgc/-rgc`) with a lease that resets the clock if not renewed.
  Clock control needs a privileged pod anyway; DCGM would add a second one for the same power
  sensor. Deviation from the proposal ("DCGM exporter"): metric names are kept, the exporter is ours.
* **Same Prometheus as kind** for the control loop; a PodMonitoring feeds Google's Managed
  Prometheus in parallel so its data freshness can be measured before deciding to depend on it.
* **Measurements** (`scripts/gke_measure.py`): idle and power-vs-load ladder; park/unpark
  (scale to 0 and back) with a 1-s power trace; clock locks under fixed load.

## Consequences

* One T4 is one data point: results describe this GPU and this small model, not GPUs in general.
* The emulator's curve shape and clock law will be replaced by the measured ones for the final
  experiment batch; where the T4 refuses a setting (e.g. clock range), that is reported.
* A privileged DaemonSet has root-level control of its node; it is confined to the GPU pool and
  exposes only read, lock and reset.
