#!/usr/bin/env python3
"""How fresh is a power reading in Google's Managed Prometheus compared with our own Prometheus?

The controller acts every 5 s, so it matters how old the newest queryable sample is. For two
minutes this asks both systems for the timestamp of the latest GPU power sample and reports
its age. Both scrape the same GPU agent every 5 s.

Needs: `gcloud` logged in, kubectl pointed at the GKE cluster, `make gke-deploy` done.
Usage: python3 scripts/gmp_freshness.py --project cmpe-789-hw4
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
import urllib.parse
import urllib.request

from _kit import PROM, port_forward

QUERY = "timestamp(DCGM_FI_DEV_POWER_USAGE)"


def age(url: str, token: str | None) -> float | None:
    req = urllib.request.Request(url + "?" + urllib.parse.urlencode({"query": QUERY}))
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            res = json.load(r)["data"]["result"]
        return time.time() - float(res[0]["value"][1]) if res else None
    except Exception as e:
        print(f"  query failed: {str(e)[:100]}")
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--seconds", type=int, default=120)
    args = ap.parse_args()
    token = subprocess.run(
        ["gcloud", "auth", "print-access-token"], check=True, capture_output=True, text=True
    ).stdout.strip()
    gmp = f"https://monitoring.googleapis.com/v1/projects/{args.project}/location/global/prometheus/api/v1/query"
    ours, theirs = [], []
    with port_forward("monitoring", "svc/kps-prometheus", 9090):
        end = time.time() + args.seconds
        while time.time() < end:
            a, b = age(f"{PROM}/api/v1/query", None), age(gmp, token)
            if a is not None:
                ours.append(a)
            if b is not None:
                theirs.append(b)
            print(
                f"  own Prometheus {a if a is None else round(a, 1)} s   Managed Prometheus {b if b is None else round(b, 1)} s"
            )
            time.sleep(3)
    for name, xs in (("own Prometheus", ours), ("Managed Prometheus", theirs)):
        if xs:
            print(
                f"{name}: age of newest sample mean {statistics.mean(xs):.1f} s, max {max(xs):.1f} s ({len(xs)} queries)"
            )
        else:
            print(
                f"{name}: no data (for Managed Prometheus allow a few minutes after deploy, and check the PodMonitoring)"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
