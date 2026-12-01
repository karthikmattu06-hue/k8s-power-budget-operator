#!/usr/bin/env python3
"""Measurements on the real T4 (GKE). Results go to ``results/gke-<name>/``. Stdlib only.

Sub-commands (run from the repo root, kubectl pointed at the GKE cluster, `make gke-deploy` done):

  ladder   Idle power, then power and latency at each request rate (default 0.25 ... 3 req/s).
           Answers: does GPU power flatten with load, as the emulator assumes? It stops early
           once the server saturates (requests queue).
  park     Remove the model server (scale to 0) and bring it back: watts before/after, how long
           the drop and the recovery take. This is the "idle a whole GPU" action on real hardware.
  clock    Lock the GPU clock at several levels under a fixed load: watts and latency at each.
           Answers: what does slowing a real GPU save, and what does it cost?
  session1 ladder + park.

Each step waits `--hold` seconds and measures the last `hold - 15` (so the reading is steady).
Power numbers come from the GPU agent (nvidia-smi) through Prometheus at 5-s resolution; the
park trace reads the agent directly at 1-s resolution.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from _kit import cluster_ports, deployment, kubectl, port_forward, retry, scalar, set_rate

AGENT = "http://localhost:9500"
Q = "histogram_quantile({q}, sum by (le) (rate({m}_bucket[{w}s])))"
TTFT = "pbo_loadgen_ttft_seconds"
E2E = "pbo_loadgen_e2e_seconds"


def agent(path: str = "/state", body: dict[str, Any] | None = None, once: bool = False) -> dict[str, Any]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(AGENT + path, data=data, method="POST" if body is not None else "GET",
                                 headers={"Content-Type": "application/json"})  # fmt: skip
    def go() -> dict[str, Any]:
        with urllib.request.urlopen(req, timeout=20) as r:
            got: dict[str, Any] = json.load(r)
        return got

    # A refused clock value comes back as HTTP 502 (an HTTPError, also an OSError): do not retry that.
    out: dict[str, Any] = go() if (body is not None or once) else retry(go, "GPU agent")
    return out


def tpot(q: float, w: int) -> float:
    """Server-side time per output token. The metric was renamed in newer vLLM versions; try both."""
    for m in ("vllm:time_per_output_token_seconds", "vllm:inter_token_latency_seconds"):
        v = scalar(Q.format(q=q, m=m, w=w))
        if v == v:  # not NaN
            return v
    return float("nan")


def snapshot(w: int) -> dict[str, float]:
    """Steady-state numbers over the last ``w`` seconds."""
    return {
        "watts": scalar(f"avg(avg_over_time(DCGM_FI_DEV_POWER_USAGE[{w}s]))"),
        "watts_std": scalar(f"avg(stddev_over_time(DCGM_FI_DEV_POWER_USAGE[{w}s]))"),
        "watts_max": scalar(f"max(max_over_time(DCGM_FI_DEV_POWER_USAGE[{w}s]))"),
        "gpu_util": scalar(f"avg(avg_over_time(DCGM_FI_DEV_GPU_UTIL[{w}s]))"),
        "sm_clock_mhz": scalar(f"avg(avg_over_time(DCGM_FI_DEV_SM_CLOCK[{w}s]))"),
        "rps_ok": scalar(f'sum(rate(pbo_loadgen_requests_total{{outcome="ok"}}[{w}s]))'),
        "rps_failed": scalar(f'sum(rate(pbo_loadgen_requests_total{{outcome!="ok"}}[{w}s])) or vector(0)'),
        "tokens_per_s": scalar(f"sum(rate(vllm:generation_tokens_total[{w}s]))"),
        "running": scalar(f"avg(avg_over_time(vllm:num_requests_running[{w}s]))"),
        "waiting": scalar(f"avg(avg_over_time(vllm:num_requests_waiting[{w}s]))"),
        "ttft_p50_s": scalar(Q.format(q=0.5, m=TTFT, w=w)),
        "ttft_p99_s": scalar(Q.format(q=0.99, m=TTFT, w=w)),
        "e2e_p50_s": scalar(Q.format(q=0.5, m=E2E, w=w)),
        "tpot_p50_s": tpot(0.5, w),
        "tpot_p99_s": tpot(0.99, w),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def show(label: str, s: dict[str, float]) -> None:
    print(f"  {label:<14} {s['watts']:6.1f} W (sd {s['watts_std']:4.1f}, max {s['watts_max']:5.1f})  "
          f"util {s['gpu_util']:5.1f}%  {s['rps_ok']:5.2f} rps ok  {s['tokens_per_s']:6.0f} tok/s  "
          f"run {s['running']:4.1f} wait {s['waiting']:4.1f}  TTFT p50 {s['ttft_p50_s']:.2f} p99 {s['ttft_p99_s']:.2f} s  "
          f"TPOT p50 {s['tpot_p50_s'] * 1000:5.1f} ms  clock {s['sm_clock_mhz']:.0f} MHz")  # fmt: skip


def ladder(out: Path, rates: list[float], hold: int) -> None:
    w = hold - 15
    rows: list[dict[str, Any]] = []
    print(f"ladder: idle, then {rates} req/s, {hold} s each")
    for rate in [0.0, *rates]:
        set_rate(rate)
        time.sleep(hold)
        s = snapshot(w)
        show("idle (loaded)" if rate == 0 else f"{rate:g} req/s", s)
        rows.append({"target_rps": rate, **{k: round(v, 4) for k, v in s.items()}})
        write_csv(out / "ladder.csv", rows)
        # (At low rates a 60 s window holds few requests, so only judge throughput from 1 req/s up.)
        if rate > 0 and (s["waiting"] > 4 or (rate >= 1 and s["rps_ok"] < 0.7 * rate)):
            print("  saturated (requests are queueing or not keeping up): stopping the ladder here")
            break
    set_rate(0)
    time.sleep(20)  # let in-flight requests finish before the next step
    print(f"  saved {out / 'ladder.csv'}")


def trace(seconds: float, rows: list[dict[str, Any]], t0: float, phase: str) -> None:
    """Read the agent once a second for ``seconds`` and append (t, watts, util, phase)."""
    end = time.time() + seconds
    while time.time() < end:
        try:
            v = agent(once=True)["values"]  # 1-s trace: skip a missed second rather than wait
            rows.append({"t": round(time.time() - t0, 1), "phase": phase, "watts": v.get("power.draw"),
                         "util": v.get("utilization.gpu"), "mem_mib": v.get("memory.used")})  # fmt: skip
        except Exception as e:  # port-forward hiccup: skip this second
            rows.append(
                {"t": round(time.time() - t0, 1), "phase": phase, "watts": None, "util": None, "mem_mib": str(e)[:30]}
            )
        time.sleep(1.0)


def mean_watts(rows: list[dict[str, Any]], phase: str, last: int = 20) -> float:
    vals = [r["watts"] for r in rows if r["phase"] == phase and isinstance(r["watts"], (int, float))][-last:]
    return sum(vals) / len(vals) if vals else float("nan")


def park(out: Path, rate: float) -> None:
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    print(f"park: {rate:g} req/s for 60 s, remove the server, 90 s, bring it back")
    set_rate(rate)
    trace(60, rows, t0, "serving")
    set_rate(0)  # stop sending before the server goes (the gateway does this in the full system)
    t_park = time.time() - t0
    kubectl("-n", "pbo", "scale", "deploy/vllm", "--replicas=0")
    trace(90, rows, t0, "parked")
    t_unpark = time.time() - t0
    kubectl("-n", "pbo", "scale", "deploy/vllm", "--replicas=1")
    ready_at = None
    end = time.time() + 900
    while time.time() < end:
        trace(5, rows, t0, "starting")
        if deployment("vllm") == (1, 1):
            ready_at = time.time() - t0
            break
    trace(30, rows, t0, "idle-loaded")
    write_csv(out / "park_trace.csv", rows)
    serving, parked, idle = mean_watts(rows, "serving"), mean_watts(rows, "parked"), mean_watts(rows, "idle-loaded")
    # time for watts to fall to within 2 W of the parked level
    drop = next((r["t"] - t_park for r in rows if r["phase"] == "parked"
                 and isinstance(r["watts"], (int, float)) and r["watts"] <= parked + 2), None)  # fmt: skip
    res = {"rate_rps": rate, "serving_w": round(serving, 1), "parked_w": round(parked, 1),
           "idle_loaded_w": round(idle, 1), "saved_vs_serving_w": round(serving - parked, 1),
           "saved_vs_idle_loaded_w": round(idle - parked, 1), "drop_s": drop,
           "restart_to_ready_s": round(ready_at - t_unpark, 1) if ready_at else None}  # fmt: skip
    (out / "park.json").write_text(json.dumps(res, indent=2))
    print("  " + json.dumps(res))
    print(f"  saved {out / 'park.json'} and park_trace.csv")


def clock(out: Path, levels: list[int], rate: float, hold: int) -> None:
    w = hold - 15
    st = agent()
    print(f"clock: {rate:g} req/s; agent fields {st['fields']}; now {st['values'].get('clocks.sm')} MHz, "
          f"max {st['values'].get('clocks.max.sm')} MHz, power limit {st['values'].get('power.limit')} W")  # fmt: skip
    rows: list[dict[str, Any]] = []
    set_rate(rate)
    try:
        time.sleep(hold)
        s = snapshot(w)
        show("no lock", s)
        rows.append({"lock_mhz": "none", "accepted": True, **{k: round(v, 4) for k, v in s.items()}})
        for mhz in levels:
            try:
                r = agent("/clock", {"mhz": mhz, "lease_s": hold + 60})
                ok, msg = bool(r.get("ok")), str(r.get("output", ""))[:80]
            except Exception as e:  # HTTP 502 = nvidia-smi refused the value
                ok, msg = False, str(e)[:80]
            if not ok:
                print(f"  {mhz} MHz: refused ({msg})")
                rows.append({"lock_mhz": mhz, "accepted": False})
                continue
            time.sleep(hold)
            s = snapshot(w)
            show(f"lock {mhz} MHz", s)
            rows.append({"lock_mhz": mhz, "accepted": True, **{k: round(v, 4) for k, v in s.items()}})
            with (out / "clock.json").open("w") as f:
                json.dump(rows, f, indent=2)
    finally:
        try:
            agent("/clock", {"reset": True})
            print("  clock reset")
        except Exception as e:
            print(f"  WARNING: clock reset failed ({e}); the agent resets it itself when the lease ends")
        set_rate(0)
    (out / "clock.json").write_text(json.dumps(rows, indent=2))
    print(f"  saved {out / 'clock.json'}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["ladder", "park", "clock", "session1"])
    ap.add_argument("--name", default=time.strftime("%Y%m%d-%H%M"))
    ap.add_argument("--rates", default="0.25,0.5,1,1.5,2,2.5,3")
    ap.add_argument("--rate", type=float, default=1.0, help="load for park and clock")
    ap.add_argument("--levels", default="1400,1200,1000,800,600,400", help="clock locks to try, MHz")
    ap.add_argument("--hold", type=int, default=75)
    args = ap.parse_args()
    out = Path("results") / f"gke-{args.name}"
    out.mkdir(parents=True, exist_ok=True)
    with cluster_ports(), port_forward("pbo", "svc/gpu-agent", 9500):
        st = agent()
        ctx = {"agent": st, "vllm_image": kubectl("-n", "pbo", "get", "deploy/vllm", "-o",
                                                  "jsonpath={.spec.template.spec.containers[0].image}"),
               "node": kubectl("get", "nodes", "-l", "pbo.dev/gpu=real", "-o",
                               "jsonpath={.items[0].metadata.labels}")}  # fmt: skip
        (out / "context.json").write_text(json.dumps(ctx, indent=2))
        print(f"GPU: {st['values'].get('name')}, now {st['values'].get('power.draw')} W; results in {out}/")
        if deployment("vllm") != (1, 1):
            print("vLLM is not Ready yet (first start pulls ~10 GB and downloads the model). "
                  "Check: kubectl -n pbo get pods ; kubectl -n pbo logs deploy/vllm --tail=20")  # fmt: skip
            return 1
        if args.what in ("ladder", "session1"):
            ladder(out, [float(x) for x in args.rates.split(",")], args.hold)
        if args.what in ("park", "session1"):
            park(out, args.rate)
        if args.what == "clock":
            clock(out, [int(x) for x in args.levels.split(",")], args.rate, args.hold)
    return 0


if __name__ == "__main__":
    sys.exit(main())
