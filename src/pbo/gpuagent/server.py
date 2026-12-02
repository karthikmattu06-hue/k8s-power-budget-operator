"""GPU agent: runs on a *real* GPU node and does what the emulator does on emulated ones, plus clock control.

One pod per GPU node (a DaemonSet). It needs the node's NVIDIA tools, so it runs privileged with
the host's driver directory mounted (on GKE: ``/home/kubernetes/bin/nvidia``), and talks to the
GPU only through ``nvidia-smi``, the command-line tool that ships with the driver:

* **Telemetry.** Every second it runs ``nvidia-smi --query-gpu=...`` and publishes the readings
  under the metric names NVIDIA's DCGM exporter uses (``DCGM_FI_DEV_POWER_USAGE`` in watts,
  ``DCGM_FI_DEV_GPU_UTIL`` in %, ``DCGM_FI_DEV_SM_CLOCK`` in MHz, energy in mJ), with the same
  labels as the emulator. The operator and every query work unchanged; ``pbo_emulated_gpu`` is 0
  here and 1 on emulated nodes. ``power.draw`` is the same board sensor DCGM reads.
* **Clock control** (a *root* lever: it changes hardware, not workload).
  ``POST /clock {"mhz": 900}`` locks the GPU core clock at about 900 MHz
  (``nvidia-smi --lock-gpu-clocks``); ``{"reset": true}`` returns it to normal. Every lock carries a
  lease (default 600 s): if nobody renews it, the agent resets the clock by itself, and it also
  resets on shutdown. A crashed controller must not leave a GPU slowed down.

Why not NVIDIA's own DCGM exporter? It would give the same power reading but not clock control,
so a privileged agent is needed anyway; one small component does both and stays testable (the
unit tests run it against a fake ``nvidia-smi``).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import os
import socket
import time
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass, field
from typing import Any

from aiohttp import web
from prometheus_client import CollectorRegistry, generate_latest
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily
from prometheus_client.exposition import CONTENT_TYPE_LATEST
from prometheus_client.registry import Collector

log = logging.getLogger("pbo.gpuagent")

CORE_FIELDS = ("index", "uuid", "name", "power.draw", "utilization.gpu")
# Not every driver/GPU supports every field; each is probed once at start-up and dropped if refused.
OPTIONAL_FIELDS = ("clocks.sm", "clocks.max.sm", "temperature.gpu", "memory.used",
                   "power.limit", "power.min_limit", "power.max_limit")  # fmt: skip


def _num(text: str) -> float | None:
    """nvidia-smi prints '[N/A]' or '[Not Supported]' where it has no value."""
    try:
        return float(text)
    except ValueError:
        return None


@dataclass
class Gpu:
    """Latest reading of one GPU plus what the agent has done to it."""

    values: dict[str, Any] = field(default_factory=dict)
    energy_j: float = 0.0
    read_at: float = 0.0  # time.monotonic() of the latest successful read
    lock_mhz: float | None = None
    lock_until: float = 0.0
    last_cmd: str = ""


class Agent(Collector):
    def __init__(self, smi: str, node: str, gpu_index: int = 0) -> None:
        self.smi = smi
        self.node = node
        self.gpu_index = gpu_index
        self.fields: list[str] = list(CORE_FIELDS)
        self.gpu = Gpu()

    async def _run(self, *args: str, timeout_s: float = 10.0) -> tuple[int, str]:
        proc = await asyncio.create_subprocess_exec(
            self.smi, *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT
        )
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        except asyncio.TimeoutError:
            proc.kill()
            return 124, "timeout"
        return proc.returncode or 0, out.decode(errors="replace").strip()

    async def _query(self, fields: Iterable[str]) -> list[str] | None:
        q = ",".join(fields)
        rc, out = await self._run("-i", str(self.gpu_index), f"--query-gpu={q}", "--format=csv,noheader,nounits")
        if rc != 0 or not out:
            return None
        return [c.strip() for c in out.splitlines()[0].split(",")]

    async def probe(self) -> None:
        """Find out which optional fields this driver answers."""
        for f in OPTIONAL_FIELDS:
            if await self._query([f]) is not None:
                self.fields.append(f)
        log.info("nvidia-smi fields in use: %s", self.fields)

    async def read(self) -> bool:
        cells = await self._query(self.fields)
        if cells is None or len(cells) != len(self.fields):
            return False
        now = time.monotonic()
        g = self.gpu
        vals: dict[str, Any] = dict(zip(self.fields, cells, strict=True))
        for k in self.fields:
            if k not in ("uuid", "name"):
                vals[k] = _num(str(vals[k]))
        watts = vals.get("power.draw")
        if g.read_at and isinstance(watts, float):
            g.energy_j += watts * min(now - g.read_at, 5.0)  # energy = power x time
        g.values, g.read_at = vals, now
        return True

    async def lock_clock(self, mhz: float, lease_s: float) -> tuple[bool, str]:
        # The operator repeats its lock every few seconds to keep the lease alive. If the GPU is
        # already locked at this clock, only the lease needs extending; no need to run nvidia-smi.
        if self.gpu.lock_mhz == float(int(mhz)):
            self.gpu.lock_until = time.monotonic() + lease_s
            return True, "lease renewed"
        rc, out = await self._run("-i", str(self.gpu_index), "-lgc", f"{int(mhz)},{int(mhz)}")
        self.gpu.last_cmd = f"-lgc {int(mhz)},{int(mhz)} -> rc {rc}: {out}"
        log.info(self.gpu.last_cmd)
        if rc == 0:
            self.gpu.lock_mhz, self.gpu.lock_until = float(int(mhz)), time.monotonic() + lease_s
        return rc == 0, out

    async def reset_clock(self, why: str = "requested") -> tuple[bool, str]:
        rc, out = await self._run("-i", str(self.gpu_index), "-rgc")
        self.gpu.last_cmd = f"-rgc ({why}) -> rc {rc}: {out}"
        log.info(self.gpu.last_cmd)
        self.gpu.lock_mhz = None
        return rc == 0, out

    def state(self) -> dict[str, Any]:
        g = self.gpu
        now = time.monotonic()
        return {
            "node": self.node,
            "fields": self.fields,
            "values": g.values,
            "age_s": round(now - g.read_at, 2) if g.read_at else None,
            "energy_j": round(g.energy_j, 1),
            "lock_mhz": g.lock_mhz,
            "lease_s": round(max(g.lock_until - now, 0.0), 1) if g.lock_mhz else 0.0,
            "last_cmd": g.last_cmd,
        }

    def collect(self) -> Iterable[GaugeMetricFamily | CounterMetricFamily]:
        g = self.gpu
        v = g.values
        if not v or time.monotonic() - g.read_at > 10:  # no fresh reading: publish nothing
            return
        names = ["gpu", "UUID", "device", "modelName", "Hostname", "pod", "namespace"]
        idx = int(v.get("index") or 0)
        values = [str(idx), str(v.get("uuid", "")), f"nvidia{idx}", str(v.get("name", "")), self.node, "", ""]

        def gauge(name: str, doc: str, val: float | None) -> Iterable[GaugeMetricFamily]:
            if val is not None:
                m = GaugeMetricFamily(name, doc, labels=names)
                m.add_metric(values, val)
                yield m

        yield from gauge("DCGM_FI_DEV_POWER_USAGE", "Power draw (in W).", v.get("power.draw"))
        yield from gauge("DCGM_FI_DEV_GPU_UTIL", "GPU utilization (in %).", v.get("utilization.gpu"))
        yield from gauge("DCGM_FI_DEV_SM_CLOCK", "SM clock frequency (in MHz).", v.get("clocks.sm"))
        yield from gauge("DCGM_FI_DEV_GPU_TEMP", "GPU temperature (in C).", v.get("temperature.gpu"))
        yield from gauge("DCGM_FI_DEV_FB_USED", "Framebuffer memory used (in MiB).", v.get("memory.used"))
        e = CounterMetricFamily("DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION", "Total energy (in mJ).", labels=names)
        e.add_metric(values, g.energy_j * 1000.0)
        yield e
        yield from gauge("pbo_emulated_gpu", "1 if this GPU is emulated.", 0.0)
        yield from gauge("pbo_gpu_clock_lock_mhz", "Clock lock set by the agent (0 = none).", g.lock_mhz or 0.0)


AGENT_KEY: web.AppKey[Agent] = web.AppKey("agent", Agent)
REG_KEY: web.AppKey[CollectorRegistry] = web.AppKey("reg", CollectorRegistry)
INTERVAL_KEY: web.AppKey[float] = web.AppKey("interval", float)


async def get_metrics(request: web.Request) -> web.Response:
    return web.Response(body=generate_latest(request.app[REG_KEY]), headers={"Content-Type": CONTENT_TYPE_LATEST})


async def get_state(request: web.Request) -> web.Response:
    return web.json_response(request.app[AGENT_KEY].state())


async def post_clock(request: web.Request) -> web.Response:
    agent = request.app[AGENT_KEY]
    try:
        body = await request.json()
        if body.get("reset"):
            ok, out = await agent.reset_clock()
        else:
            lease = float(body.get("lease_s", 600))
            if "ratio" in body:  # a fraction of this GPU's maximum clock (what the operator sends)
                top = float(agent.gpu.values.get("clocks.max.sm") or 0)
                if top <= 0 or not 0 < float(body["ratio"]) <= 1:
                    raise ValueError("ratio must be in (0, 1] and the GPU must report clocks.max.sm")
                mhz = float(round(float(body["ratio"]) * top))
            else:
                mhz = float(body["mhz"])
            if not 100 <= mhz <= 5000 or not 1 <= lease <= 3600:
                raise ValueError("mhz must be 100-5000 and lease_s 1-3600")
            ok, out = await agent.lock_clock(mhz, lease)
    except (ValueError, KeyError, TypeError) as e:
        raise web.HTTPBadRequest(
            text=f'expected {{"mhz": N | "ratio": R, "lease_s": S}} or {{"reset": true}}: {e}'
        ) from e
    return web.json_response({"ok": ok, "output": out, **agent.state()}, status=200 if ok else 502)


async def healthz(_: web.Request) -> web.Response:
    return web.Response(text="ok")


async def _loop(app: web.Application) -> AsyncIterator[None]:
    agent, interval = app[AGENT_KEY], app[INTERVAL_KEY]
    await agent.probe()

    async def run() -> None:
        while True:
            if not await agent.read():
                log.warning("nvidia-smi read failed")
            g = agent.gpu
            if g.lock_mhz is not None and time.monotonic() >= g.lock_until:
                await agent.reset_clock("lease expired")  # dead-man's switch
            await asyncio.sleep(interval)

    task = asyncio.create_task(run())
    yield
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    if agent.gpu.lock_mhz is not None:
        await agent.reset_clock("shutdown")


def make_app(smi: str, node: str, interval_s: float = 1.0) -> web.Application:
    agent = Agent(smi, node)
    reg = CollectorRegistry()
    reg.register(agent)
    app = web.Application()
    app[AGENT_KEY], app[REG_KEY], app[INTERVAL_KEY] = agent, reg, interval_s
    app.router.add_get("/metrics", get_metrics)
    app.router.add_get("/state", get_state)
    app.router.add_post("/clock", post_clock)
    app.router.add_get("/healthz", healthz)
    app.cleanup_ctx.append(_loop)
    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="Telemetry and clock control for a real NVIDIA GPU node")
    ap.add_argument("--port", type=int, default=9500)
    ap.add_argument("--nvidia-smi", default=os.environ.get("PBO_NVIDIA_SMI", "nvidia-smi"))
    ap.add_argument("--interval-s", type=float, default=1.0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    node = os.environ.get("NODE_NAME", socket.gethostname())
    web.run_app(make_app(args.nvidia_smi, node, args.interval_s), port=args.port, access_log=None)


if __name__ == "__main__":
    main()
