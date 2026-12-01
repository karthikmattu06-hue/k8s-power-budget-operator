# k8s-power-budget-operator

A Kubernetes operator that takes one power target for a cluster of LLM inference
services and decides **which nodes, pools and services shed, in what order**, so the
cluster reaches the target within a grid deployment window without breaking premium
latency SLOs.

Course project, Modern Cloud Computing, Fall 2026 (RIT). Proposal: `docs/proposal.pdf`.

## How it works

```
grid event ──► PowerBudget (CRD) ──► operator ──► per-node budgets ──► node levers
   (Pub/Sub)     target, window,      merit order:     binding on flex,     admission (reject/defer),
                 premium p99          cheapest SLO     advisory on          drain, replicas,
                                      cost per watt    standard/premium     cap/clock (root only)
      ▲                                                                            │
      └──── back off ◄── Grafana SLO alert ◄── Prometheus ◄── DCGM + vLLM metrics ◄┘
```

* **Tiers:** `premium`, `standard`, `flex` (request header `X-Service-Tier`). Default mix equal
  thirds. See [ADR-0001](docs/adr/0001-service-tiers.md).
* **Lever curves:** the operator reads a datasheet of levers (depth, speed, duration, cost,
  release) from `curves/`. See [ADR-0003](docs/adr/0003-lever-curve-contract.md).
* **Testbed:** one real T4 GPU node on GKE plus emulated CPU nodes whose scaling, admission and
  drain are real Kubernetes actions; only watts are modelled. Development starts on a local
  `kind` cluster. See [ADR-0002](docs/adr/0002-local-first-development.md).

## Layout

| Path | What |
|---|---|
| `src/pbo/curves.py` | Loads and validates the lever-curve contract and the published overlay |
| `src/pbo/mockserve/` | Mock serving replica: vLLM-compatible API and metrics, queueing + clock-aware latency model |
| `src/pbo/emulator/` | Per-node power emulator (DaemonSet) publishing DCGM-named watts |
| `src/pbo/loadgen/` | Open-loop Poisson load generator with per-tier latency metrics |
| `src/pbo/operator/` | kopf operator: `policy.py` (event state machine), `planner.py` (optimiser + ladder baseline), `model.py` (power predictor), `levers.py` (contract adapter), `adapters.py` (Prometheus, Kubernetes, proxy), `main.py` (handlers) |
| `src/pbo/admission/` | Admission proxy: premium/standard pass, flex admitted/rejected/deferred; 30 s lease |
| `deploy/examples/powerbudget.yaml` | An example grid event |
| `docker/`, `deploy/` | Container image; kind cluster config; Kubernetes manifests; Prometheus values |
| `scripts/smoke_phase1.py` | Phase 1 acceptance test (watts and p99 move with load; idle node parks; consolidation saves power) |
| `scripts/calibrate.py` | Measures the power curve the operator plans with (ConfigMap `pbo-power-model`) |
| `scripts/smoke_phase2.py` | Phase 2 acceptance test (cap mode: reach, never exceed, protect premium, release in order) |
| `scripts/eventlib.py`, `experiments.py`, `event_report.py` | Run and score one event; run the experiment batch; plot events |
| `curves/` | `lever-curves-v0.3.json` (contract, schema 0.3 rev 2, unchanged copy) and `published-overlay.json` (ours) |
| `studies/stage0/` | Stage 0 allocation study: uniform vs greedy vs LP vs MIP on a 12-node model |
| `src/pbo/gpuagent/` | Agent for a real GPU node: nvidia-smi telemetry under DCGM names, clock lock with lease |
| `deploy/gke/` | Terraform for the GKE cluster with a T4, and the manifests for it (see `docs/gke.md`) |
| `scripts/gke_measure.py` | T4 measurements: power vs load, park/unpark, clock locks |
| `docs/adr/` | Architecture decision records |
| `docs/setup.md` | Mac and GCP setup, step by step |

## Develop

```bash
make install   # venv + editable install with dev tools
make check     # ruff format --check, ruff check, mypy, pytest
make stage0    # rerun the Stage 0 study and figures

# local cluster (needs Docker, kind, kubectl, helm)
make phase1    # kind cluster + image + Prometheus + workloads (~5 min first time)
make smoke     # acceptance test (~10 min)
make calibrate # measure the power curve (~7 min, once per cluster)
make smoke2    # Phase 2 acceptance test (~20 min)
make experiments BATCH=batch1   # Phase 3 experiment batch (~3 h)
make report RUN=results/batch1/optimizer-cap-100
make prom-ui   # Prometheus at http://localhost:9090
make kind-down
```

## Status

Phase 3 (baselines: ladder and uniform; experiment batch and event figures). See ADR-0004 to ADR-0007 in [docs/adr](docs/adr). Roadmap in [docs/setup.md](docs/setup.md#roadmap).
