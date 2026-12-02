"""The kopf module imports and registers its handlers (no cluster needed)."""
# Uses kopf registry internals (_changing/_spawning); if a kopf upgrade breaks this test, update it.

import kopf


def test_handlers_register() -> None:
    from pbo.operator import main

    registry = kopf.get_default_registry()
    ids = {h.id for h in registry._changing.get_all_handlers()} | {h.id for h in registry._spawning.get_all_handlers()}
    assert any("created" in i for i in ids)
    assert any("tick" in i for i in ids)
    assert any("deleted" in i for i in ids)
    assert main.TICK_S == 5.0


def test_tick_runs_an_event_step_with_gpu_types(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """One tick of the kopf timer against fakes: checks that main.py hands the policy a fleet built
    from the node list, the per-type calibration and the hardware file, and carries out its actions."""
    from pathlib import Path

    from pbo.operator import main, policy
    from pbo.operator.planner import Load

    root = Path(__file__).resolve().parents[1] / "curves"
    monkeypatch.setattr(main, "CURVES", str(root / "lever-curves-v0.3.json"))
    monkeypatch.setattr(main, "HARDWARE", str(root / "gpu-hardware.json"))
    monkeypatch.setattr(main, "_book", None)
    monkeypatch.setattr(main, "_hw", None)
    t4, a100 = "Tesla T4 (emulated)", "NVIDIA A100-PCIE-40GB (emulated)"
    nodes = {"w1": t4, "w2": t4, "w3": a100, "w4": a100, "w5": a100}

    class FakeProm:
        def cluster_watts(self) -> float:
            return 640.0

        instant_watts = cluster_watts

        def nodes(self) -> int:
            return 5

        def noise_watts(self) -> float:
            return 5.0

        def offered_load(self) -> Load:
            return Load(5.33, 2.67)

        def fill_by_node(self) -> dict[str, float]:
            return dict.fromkeys(nodes, 0.4)

        def node_types(self) -> dict[str, str]:
            return nodes

    class FakeKube:
        def pools(self, scope: str, fill: dict[str, float]) -> tuple[policy.Pool, ...]:
            pods = tuple(policy.Replica(f"p-{n}", n, 0.4) for n in nodes)
            return (policy.Pool("pbo/mock-llm", 5, 5, pods),)

        def power_model(self, ns: str, name: str) -> dict[str, object]:
            return {
                "types": {
                    t4: {"points": [[0, 32.7], [0.8, 66], [1.6, 67.6], [2.0, 67.6]]},
                    a100: {"points": [[0, 42.5], [0.8, 149], [1.6, 170], [2.0, 178]]},
                }
            }

    done: list[object] = []
    monkeypatch.setattr(main, "_prom", FakeProm())
    monkeypatch.setattr(main, "kube", lambda: FakeKube())
    monkeypatch.setattr(main, "carry_out", lambda a, k, adm: done.append(a))
    monkeypatch.setattr(main._adm, "set", lambda a: done.append(a) or True)
    monkeypatch.setattr(main.kopf, "info", lambda *a, **k: None)

    class Patch:
        status: dict[str, object] = {}  # noqa: RUF012

    spec = {"reduction": {"watts": 100}, "mode": "cap", "allowRoot": True}
    main.tick(spec=spec, status={}, patch=Patch(), body={})  # type: ignore[arg-type]
    st = Patch.status
    assert st["phase"] == "Ramping" and st["replicasByType"] == {t4: 2, a100: 3}
    locks = [a for a in done if isinstance(a, policy.SetClock)]
    assert locks and any(a.nodes == ("w3", "w4", "w5") for a in locks)
    assert "per GPU type" in st["plan"]["model"]  # type: ignore[index]
