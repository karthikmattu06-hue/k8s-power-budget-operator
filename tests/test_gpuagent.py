"""GPU agent against a fake nvidia-smi (a small script that keeps its 'clock lock' in a file)."""

from __future__ import annotations

import asyncio
import stat
from collections.abc import Awaitable, Callable
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer

from pbo.gpuagent import server as agent

FAKE = """#!/usr/bin/env python3
import sys, pathlib
state = pathlib.Path(__file__).with_suffix(".lock")
args = sys.argv[1:]
VALUES = {"index": "0", "uuid": "GPU-fake", "name": "Tesla T4", "power.draw": "61.50",
          "utilization.gpu": "87", "clocks.sm": state.read_text() if state.exists() else "1590",
          "clocks.max.sm": "1590", "temperature.gpu": "55", "memory.used": "9000",
          "power.limit": "70.00", "power.min_limit": "[N/A]"}
if "-lgc" in args:
    state.write_text(args[args.index("-lgc") + 1].split(",")[1]); print("GPU clocks set"); sys.exit(0)
if "-rgc" in args:
    state.unlink(missing_ok=True); print("All done."); sys.exit(0)
q = [a for a in args if a.startswith("--query-gpu=")][0].split("=", 1)[1].split(",")
if any(f not in VALUES for f in q):
    print("Field is not a valid field to query."); sys.exit(2)
print(", ".join(VALUES[f] for f in q))
"""


def fake_smi(tmp_path: Path) -> str:
    p = tmp_path / "nvidia-smi"
    p.write_text(FAKE)
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


def run(fn: Callable[[], Awaitable[None]]) -> None:
    asyncio.run(fn())  # type: ignore[arg-type]


def test_publishes_dcgm_metrics_and_skips_unsupported_fields(tmp_path: Path) -> None:
    async def body() -> None:
        c = TestClient(TestServer(agent.make_app(fake_smi(tmp_path), "gke-node-1", interval_s=0.1)))
        await c.start_server()
        await asyncio.sleep(0.4)
        st = await (await c.get("/state")).json()
        assert "power.max_limit" not in st["fields"]  # the fake refuses it: probed out, not fatal
        assert st["values"]["power.draw"] == 61.5 and st["values"]["power.min_limit"] is None
        m = await (await c.get("/metrics")).text()
        assert 'DCGM_FI_DEV_POWER_USAGE{Hostname="gke-node-1"' in m and "} 61.5" in m
        assert "pbo_emulated_gpu" in m and "DCGM_FI_DEV_SM_CLOCK" in m
        assert st["energy_j"] > 0
        await c.close()

    run(body)


def test_clock_lock_reset_and_lease(tmp_path: Path) -> None:
    async def body() -> None:
        c = TestClient(TestServer(agent.make_app(fake_smi(tmp_path), "n", interval_s=0.1)))
        await c.start_server()
        assert (await c.post("/clock", json={"mhz": 50})).status == 400
        r = await (await c.post("/clock", json={"mhz": 900, "lease_s": 1})).json()
        assert r["ok"] and r["lock_mhz"] == 900
        await asyncio.sleep(0.3)
        assert (await (await c.get("/state")).json())["values"]["clocks.sm"] == 900
        await asyncio.sleep(1.0)  # lease runs out: the agent resets the clock by itself
        st = await (await c.get("/state")).json()
        assert st["lock_mhz"] is None and st["values"]["clocks.sm"] == 1590 and "lease expired" in st["last_cmd"]
        await c.post("/clock", json={"mhz": 700})
        assert (await (await c.post("/clock", json={"reset": True})).json())["lock_mhz"] is None
        # The operator sends a fraction of the GPU's own maximum clock (1590 MHz on the fake T4).
        r = await (await c.post("/clock", json={"ratio": 0.5, "lease_s": 1})).json()
        assert r["ok"] and r["lock_mhz"] == 795
        r = await (await c.post("/clock", json={"ratio": 0.5, "lease_s": 30})).json()  # same lock again
        assert r["ok"] and r["output"] == "lease renewed" and r["lease_s"] > 20
        assert (await c.post("/clock", json={"ratio": 1.5})).status == 400
        await c.close()

    run(body)
