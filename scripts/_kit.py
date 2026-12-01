"""Shared helpers for the cluster scripts (stdlib only, so they run with any python3)."""

from __future__ import annotations

import json
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

PROM = "http://localhost:9090"
LOADGEN = "http://localhost:9101"


@contextmanager
def port_forward(ns: str, target: str, port: int) -> Iterator[None]:
    """Keep `kubectl port-forward` running in the background for the duration of the block.

    A port-forward is one long-lived connection through the cluster's API server; on a shaky
    network it dies or stalls without telling anyone. A watchdog thread restarts it when the
    process exits, and `retry()` below restarts stalled ones by killing them.
    """
    stop = threading.Event()
    cmd = ["kubectl", "-n", ns, "port-forward", target, f"{port}:{port}"]

    def keep_alive() -> None:
        while not stop.is_set():
            p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            _FORWARDS[port] = p
            while p.poll() is None and not stop.is_set():
                time.sleep(0.5)
            if p.poll() is None:
                p.terminate()
            time.sleep(1)

    t = threading.Thread(target=keep_alive, daemon=True)
    t.start()
    time.sleep(3)
    try:
        yield
    finally:
        stop.set()
        t.join(timeout=5)


_FORWARDS: dict[int, "subprocess.Popen[bytes]"] = {}


def retry(fn: Any, what: str, tries: int = 6) -> Any:
    """Call ``fn``; on a network error, restart the port-forwards and try again (waits 2, 4, ... s)."""
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except (OSError, TimeoutError, ValueError, subprocess.CalledProcessError) as e:  # URLError is an OSError
            if attempt == tries:
                raise
            print(f"  ({what} failed: {str(e)[:60]}; retry {attempt}/{tries - 1})", flush=True)
            for p in list(_FORWARDS.values()):  # a stalled forward: kill it, the watchdog restarts it
                if p.poll() is None:
                    p.terminate()
            time.sleep(2 * attempt + 3)


@contextmanager
def cluster_ports() -> Iterator[None]:
    with port_forward("monitoring", "svc/kps-prometheus", 9090), port_forward("pbo", "deploy/loadgen", 9101):
        yield


def results(promql: str) -> list[dict[str, Any]]:
    """Raw instant-query result: [{"metric": {...labels}, "value": [t, "v"]}, ...]."""
    url = f"{PROM}/api/v1/query?" + urllib.parse.urlencode({"query": promql})

    def go() -> list[dict[str, Any]]:
        with urllib.request.urlopen(url, timeout=10) as r:
            data: list[dict[str, Any]] = json.load(r)["data"]["result"]
        return data

    out: list[dict[str, Any]] = retry(go, "Prometheus query")
    return out


def query(promql: str, key: str = "node") -> dict[str, float]:
    """Instant query -> {label value: number}; series without the label are keyed 'all'."""
    return {s["metric"].get(key, "all"): float(s["value"][1]) for s in results(promql)}


def scalar(promql: str) -> float:
    return query(promql).get("all", float("nan"))


def series(promql: str, start: float, end: float, step: float = 5.0) -> list[tuple[float, float]]:
    """Range query for a single series -> [(t, value)]."""
    params = {"query": promql, "start": f"{start:.0f}", "end": f"{end:.0f}", "step": f"{step:g}"}
    url = f"{PROM}/api/v1/query_range?" + urllib.parse.urlencode(params)
    def go() -> list[Any]:
        with urllib.request.urlopen(url, timeout=20) as r:
            got: list[Any] = json.load(r)["data"]["result"]
        return got

    res = retry(go, "Prometheus range query")
    return [(float(t), float(v)) for t, v in res[0]["values"]] if res else []


def set_rate(rps: float) -> None:
    req = urllib.request.Request(f"{LOADGEN}/rate", data=json.dumps({"rps": rps}).encode(), method="POST")
    retry(lambda: urllib.request.urlopen(req, timeout=5).read(), "set rate")


def kubectl(*args: str, stdin: str | None = None, check: bool = True) -> str:
    def go() -> str:
        return subprocess.run(["kubectl", *args], check=check, capture_output=True, text=True, input=stdin).stdout

    out: str = retry(go, "kubectl " + " ".join(args[:3])) if check else go()
    return out


def deployment(name: str, ns: str = "pbo") -> tuple[int, int]:
    """(desired, ready) replicas."""
    d: dict[str, Any] = json.loads(kubectl("-n", ns, "get", "deploy", name, "-o", "json"))
    return int(d["spec"].get("replicas", 0)), int(d["status"].get("readyReplicas", 0) or 0)


def verdict(ok: bool) -> str:
    return "PASS" if ok else "FAIL"
