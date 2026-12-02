#!/usr/bin/env python3
"""Save per-node detail of finished events for the replay dashboard: ``results/<batch>/<run>/demo.json``.

``eventlib`` already saves cluster totals (timeseries.csv). A replay that shows each server needs
more: watts, clock and utilisation *per node*, and requests per tier and outcome. Those live only
in Prometheus, which disappears with the cluster, so run this before ``make gke-down``:

    python3 scripts/export_demo.py results/gke3            # every run in the batch
    python3 scripts/export_demo.py results/gke3/optclock-cap-150

Everything written is a recorded measurement; nothing is invented or smoothed.
"""

from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from _kit import PROM, cluster_ports, retry

STEP_S = 5
# name -> (PromQL, labels that identify one line of the result)
QUERIES: dict[str, tuple[str, tuple[str, ...]]] = {
    "node_watts": ("sum by (node, modelName) (DCGM_FI_DEV_POWER_USAGE)", ("node", "modelName")),
    "node_clock_mhz": ("max by (node) (DCGM_FI_DEV_SM_CLOCK)", ("node",)),
    "node_gpu_util": ("max by (node) (DCGM_FI_DEV_GPU_UTIL)", ("node",)),
    "node_clock_ratio": ("max by (node) (pbo_clock_ratio)", ("node",)),  # mock servers only
    "node_batch_fill": ("max by (node) (pbo_batch_fill)", ("node",)),  # present = a mock server runs there
    "agent_lock_mhz": ("max by (node) (pbo_gpu_clock_lock_mhz)", ("node",)),  # real GPU: 0 = no lock
    "requests_per_s": ("sum by (tier, outcome) (rate(pbo_loadgen_requests_total[30s]))", ("tier", "outcome")),
    "ttft_p99_s": ("histogram_quantile(0.99, sum by (le, tier) (rate(pbo_loadgen_ttft_seconds_bucket[1m])))", ("tier",)),
    "e2e_p50_s": ("histogram_quantile(0.5, sum by (le, tier) (rate(pbo_loadgen_e2e_seconds_bucket[1m])))", ("tier",)),
    "cluster_watts": ("sum(DCGM_FI_DEV_POWER_USAGE)", ()),
    "cluster_watts_20s": ("avg_over_time(sum(DCGM_FI_DEV_POWER_USAGE)[20s:5s])", ()),
    "flex_admit": ("max(pbo_admission_flex_admit)", ()),
}


def range_query(promql: str, start: float, end: float) -> list[dict[str, Any]]:
    params = {"query": promql, "start": f"{start:.0f}", "end": f"{end:.0f}", "step": str(STEP_S)}
    url = f"{PROM}/api/v1/query_range?" + urllib.parse.urlencode(params)

    def go() -> list[dict[str, Any]]:
        with urllib.request.urlopen(url, timeout=30) as r:
            got: list[dict[str, Any]] = json.load(r)["data"]["result"]
        return got

    out: list[dict[str, Any]] = retry(go, "Prometheus range query")
    return out


def export(run: Path) -> Path | None:
    res_file = run / "result.json"
    if not res_file.exists():
        return None
    res = json.loads(res_file.read_text())
    start, end = float(res["t0"]) - 120, float(res["hold_until"]) + 180  # 2 min before, 3 min after
    data: dict[str, Any] = {}
    for name, (promql, labels) in QUERIES.items():
        lines = []
        for s in range_query(promql, start, end):
            key = {k: s["metric"].get(k, "") for k in labels}
            vals = [[float(t), None if v in ("NaN", "+Inf", "-Inf") else round(float(v), 3)] for t, v in s["values"]]
            lines.append({"labels": key, "values": vals})
        data[name] = lines
    spec = json.loads((run / "spec.json").read_text()) if (run / "spec.json").exists() else {}
    status = json.loads((run / "status.json").read_text()) if (run / "status.json").exists() else {}
    out = run / "demo.json"
    out.write_text(json.dumps({"run": run.name, "start": start, "end": end, "step_s": STEP_S, "result": res,
                               "spec": spec, "status": status, "series": data}))  # fmt: skip
    return out


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    with cluster_ports():
        for arg in sys.argv[1:]:
            root = Path(arg)
            runs = [root] if (root / "result.json").exists() else sorted(p for p in root.iterdir() if p.is_dir())
            for run in runs:
                out = export(run)
                print(f"{run}: " + (f"wrote {out} ({out.stat().st_size // 1024} kB)" if out else "no result.json, skipped"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
