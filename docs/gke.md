# Phase 4: the real T4 on GKE

Everything runs from the Mac's terminal, in the repo folder. The cluster costs money while it
exists (roughly a few tens of cents per hour on Spot), so **run `make gke-down` when you stop**.

## Once (10 min)

```bash
brew install hashicorp/tap/terraform                 # if not installed
gcloud components install gke-gcloud-auth-plugin     # lets kubectl log in to GKE
gcloud auth login
gcloud auth application-default login                # credentials Terraform uses
gcloud config set project cmpe-789-hw4
docker buildx version                                # ships with Docker Desktop
```

## Session 1: measurements (~1.5-2 h, mostly waiting)

```bash
make install && make check
make gke-up                 # ~10 min: cluster, 2 CPU nodes, 1 T4 node; kubectl now points at GKE
make gke-image              # ~5 min: builds for amd64 (the Mac is arm64) and pushes
make gke-deploy             # Prometheus + GPU agent + vLLM + load generator
kubectl -n pbo get pods -w  # wait for vllm 1/1 Running: 10-20 min on first start (Ctrl-C to stop watching)

make gke-session1 2>&1 | tee gke-session1.log   # ~20 min: idle, power vs load, park/unpark
make gke-gmp 2>&1 | tee gke-gmp.log             # 2 min: data freshness, ours vs Managed Prometheus
make gke-clock 2>&1 | tee gke-clock.log         # ~10 min: clock locks under load (can also wait for session 2)

make gke-down               # ALWAYS. Then check the console: Kubernetes Engine > Clusters is empty
kubectl config use-context kind-pbo             # back to the local cluster
```

Results land in `results/gke-<time>/`: `ladder.csv`, `park.json`, `park_trace.csv`, `clock.json`,
`context.json`.

## What is deployed

| Piece | What it is |
|---|---|
| `deploy/gke/terraform` | Zonal GKE cluster `pbo`; node pool `pbo-cpu` (e2-standard-2, Spot); node pool `pbo-t4` (n1-standard-4 + one T4, Spot, driver installed by GKE); Artifact Registry repo `pbo` |
| `vllm` Deployment | vLLM serving Qwen2.5-1.5B-Instruct on the T4, answering as model `mock-llm`, 16 batch slots |
| `gpu-agent` DaemonSet | Privileged pod on the GPU node: reads `nvidia-smi` every second, publishes DCGM-named metrics, and locks/resets the GPU clock on request (with a lease) |
| `loadgen` | The same load generator, aimed at vLLM; starts at 0 req/s |
| Prometheus | The same Helm chart and values as on kind |

## If something goes wrong

| Symptom | Likely cause and fix |
|---|---|
| `gke-up` fails with *does not have enough resources* / *ZONE_RESOURCE_POOL_EXHAUSTED* | No Spot T4 in that zone now. `make gke-up GKE_ZONE=us-central1-b` (or `-c`, `-f`), or `GKE_SPOT=false` for on-demand. Use the same variables for `gke-down`. |
| `gke-up` fails on quota (CPUS, SSD, IN_USE_ADDRESSES) | Paste the message; usually `GKE_CPU_NODES=1` gets under it. |
| `gpu-agent` in CrashLoopBackOff or no watts | `kubectl -n pbo logs ds/gpu-agent`. The driver install takes a few minutes after the node appears; the agent retries. |
| `vllm` Pending | `kubectl -n pbo describe pod -l app=vllm`: usually waiting for the GPU driver (`nvidia.com/gpu` not yet advertised). Wait 5 min. |
| `vllm` restarts or OOM | `kubectl -n pbo logs deploy/vllm --tail=50` and paste it. |
| Spot node reclaimed mid-measurement | Pods vanish; GKE recreates the node. Re-run the step. |
| `terraform destroy` fails | Run it again; if it still fails, delete the cluster in the console and paste the error. |

For anything else: save the output (`... 2>&1 | tee file.log`) in the repo folder and say "done".
