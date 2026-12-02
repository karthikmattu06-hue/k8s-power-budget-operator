# Run `make help` for targets. Everything uses the local virtualenv in .venv/.
PY ?= python3
VENV := .venv
BIN := $(VENV)/bin

.PHONY: help install fmt lint type test check stage0 clean \
        kind-up image prom deploy phase1 smoke calibrate smoke2 experiments report prom-ui kind-down \
        gke-up gke-creds gke-image gke-deploy gke-session1 gke-clock gke-gmp gke-deploy3 gke-calibrate3 gke-event3 gke-down

# Phase 1: local kind cluster
CLUSTER ?= pbo
IMAGE ?= pbo:dev
# Phase 4: GKE with a real T4 (see docs/gke.md)
GKE_PROJECT ?= cmpe-789-hw4
GKE_REGION ?= us-central1
GKE_ZONE ?= us-central1-a
GKE_CPU_NODES ?= 2
GKE_SPOT ?= true
GKE_REPO := $(GKE_REGION)-docker.pkg.dev/$(GKE_PROJECT)/pbo/pbo
TF := terraform -chdir=deploy/gke/terraform
TF_VARS := -var project=$(GKE_PROJECT) -var region=$(GKE_REGION) -var zone=$(GKE_ZONE) \
           -var cpu_nodes=$(GKE_CPU_NODES) -var spot=$(GKE_SPOT)
# kube-prometheus-stack chart version, pinned for reproducibility
KPS_VERSION ?= 92.11.0

help:
	@grep -E '^[a-z0-9-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

$(BIN)/python:
	$(PY) -m venv $(VENV)

install: $(BIN)/python ## create .venv and install pbo with dev tools
	$(BIN)/pip install -q -e ".[dev]"

fmt: ## auto-format
	$(BIN)/ruff format src tests
	$(BIN)/ruff check --fix src tests

lint: ## style and lint checks (no changes)
	$(BIN)/ruff format --check src tests
	$(BIN)/ruff check src tests

type: ## strict type check
	$(BIN)/mypy

test: ## unit tests
	$(BIN)/pytest

check: lint type test ## everything CI runs

stage0: ## rerun the Stage 0 allocation study (writes into studies/stage0/)
	$(BIN)/pip install -q -e ".[study]"
	cd studies/stage0 && ../../$(BIN)/python stage0_allocation.py \
	  && ../../$(BIN)/python plot_paper.py stage0_results.csv stage0_paper.pdf

kind-up: ## create the local kind cluster (1 control plane + 5 workers), if not already there
	kind get clusters | grep -qx $(CLUSTER) || kind create cluster --name $(CLUSTER) --config deploy/kind/cluster.yaml

image: ## build the container image and copy it into the kind nodes
	docker build -f docker/Dockerfile -t $(IMAGE) .
	kind load docker-image $(IMAGE) --name $(CLUSTER)

prom: ## install Prometheus (kube-prometheus-stack) into the cluster
	helm repo add prometheus-community https://prometheus-community.github.io/helm-charts --force-update
	helm upgrade --install kps prometheus-community/kube-prometheus-stack --version $(KPS_VERSION) \
	  -n monitoring --create-namespace -f deploy/prometheus/values-kind.yaml --wait --timeout 10m

deploy: ## apply CRD, operator, proxy and workloads, and restart them onto the freshly loaded image
	kubectl apply -k deploy/base
	kubectl -n pbo rollout restart deploy/mock-llm deploy/admission deploy/loadgen deploy/pbo-operator ds/gpu-emulator
	kubectl -n pbo rollout status deploy/mock-llm --timeout=180s
	kubectl -n pbo rollout status ds/gpu-emulator --timeout=180s
	kubectl -n pbo rollout status deploy/admission --timeout=120s
	kubectl -n pbo rollout status deploy/pbo-operator --timeout=120s

phase1: kind-up image prom deploy ## all of the above, in order

smoke: ## Phase 1 acceptance test against the running cluster (~10 min)
	python3 scripts/smoke_phase1.py

calibrate: ## measure the power curve the operator plans with (~7 min, once per cluster)
	python3 scripts/calibrate.py

smoke2: ## Phase 2 acceptance test: cap-mode event planned by the optimiser (~20 min)
	python3 scripts/smoke_phase2.py

experiments: ## run the experiment batch (11 events, ~3 h; resumable with the same BATCH)
	python3 scripts/experiments.py $(if $(BATCH),--batch $(BATCH),)

report: ## plot saved events: make report RUN="results/<dir> [results/<dir> ...]"
	$(BIN)/pip install -q -e ".[study]"
	$(BIN)/python scripts/event_report.py $(RUN)

prom-ui: ## Prometheus UI at http://localhost:9090 (Ctrl-C to stop)
	kubectl -n monitoring port-forward svc/kps-prometheus 9090

kind-down: ## delete the kind cluster
	kind delete cluster --name $(CLUSTER)

gke-up: ## create the GKE cluster (CPU pool + one T4 node) with Terraform, ~10 min; COSTS MONEY until gke-down
	$(TF) init -input=false
	$(TF) apply -auto-approve $(TF_VARS)
	$(MAKE) gke-creds

gke-creds: ## point kubectl at the GKE cluster (switch back with: kubectl config use-context kind-pbo)
	gcloud container clusters get-credentials pbo --zone $(GKE_ZONE) --project $(GKE_PROJECT)

gke-image: ## build the image for the cloud's CPU type (amd64) and push it to Artifact Registry
	gcloud auth configure-docker $(GKE_REGION)-docker.pkg.dev --quiet
	date +%Y%m%d-%H%M%S > .gke-tag
	docker buildx build --platform linux/amd64 -f docker/Dockerfile -t $(GKE_REPO):$$(cat .gke-tag) --push .

gke-deploy: ## install Prometheus and deploy vLLM, the GPU agent and the load generator
	helm repo add prometheus-community https://prometheus-community.github.io/helm-charts --force-update
	helm upgrade --install kps prometheus-community/kube-prometheus-stack --version $(KPS_VERSION) \
	  -n monitoring --create-namespace -f deploy/prometheus/values-kind.yaml --wait --timeout 10m
	kubectl kustomize deploy/gke/session1 | sed "s#image: pbo:dev#image: $(GKE_REPO):$$(cat .gke-tag)#" | kubectl apply -f -
	-kubectl apply -f deploy/gke/gmp-podmonitoring.yaml
	kubectl -n pbo rollout status ds/gpu-agent --timeout=300s
	kubectl -n pbo rollout status deploy/loadgen --timeout=300s
	@echo "vLLM's first start takes 10-20 min (image pull + model download). Watch: kubectl -n pbo get pods -w"

gke-session1: ## T4 measurements: idle, power vs load, park/unpark (~20 min)
	python3 scripts/gke_measure.py session1

gke-clock: ## T4 measurement: lock the GPU clock at several levels under load (~10 min)
	python3 scripts/gke_measure.py clock

gke-gmp: ## compare data freshness: our Prometheus vs Google's Managed Prometheus (2 min)
	python3 scripts/gmp_freshness.py --project $(GKE_PROJECT)

# Session 3: the whole system on GKE. Create the cluster with GKE_CPU_NODES=3 (one emulated server each).
RUN ?= optclock-cap-150
RPS ?= 6
gke-deploy3: ## session 3: emulated servers + vLLM on the T4 behind one Service, proxy, operator
	helm repo add prometheus-community https://prometheus-community.github.io/helm-charts --force-update
	helm upgrade --install kps prometheus-community/kube-prometheus-stack --version $(KPS_VERSION) \
	  -n monitoring --create-namespace -f deploy/prometheus/values-kind.yaml --wait --timeout 10m
	kubectl kustomize deploy/gke/session3 | sed "s#image: pbo:dev#image: $(GKE_REPO):$$(cat .gke-tag)#" | kubectl apply -f -
	kubectl -n pbo rollout status ds/gpu-agent --timeout=300s
	kubectl -n pbo rollout status ds/gpu-emulator --timeout=300s
	kubectl -n pbo rollout status deploy/mock-llm --timeout=300s
	kubectl -n pbo rollout status deploy/admission --timeout=300s
	kubectl -n pbo rollout status deploy/pbo-operator --timeout=300s
	@echo "vLLM's first start takes 10-20 min (image pull + model download). Watch: kubectl -n pbo get pods -w"

gke-calibrate3: ## session 3: power curve per GPU model, real T4 included (~8 min)
	python3 scripts/calibrate.py --rates 0,1.5,3,4.5,6,7.5

gke-event3: ## session 3: one power-budget event; RUN=<id from experiments.py --list> RPS=<load>
	python3 scripts/experiments.py --batch gke3 --only $(RUN) --rps $(RPS)

gke-down: ## DESTROY the GKE cluster (run after every session)
	$(TF) destroy -auto-approve $(TF_VARS)

clean:
	rm -rf $(VENV) .pytest_cache .mypy_cache .ruff_cache **/__pycache__
