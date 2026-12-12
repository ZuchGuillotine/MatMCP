import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import TypeAdapter

from materials_mcp.models import MD, Modification, Relax
from materials_mcp.simulation.defects import modify
from materials_mcp.simulation.uma import routes
from materials_mcp.store import Store
from materials_mcp.structures import Crystal
from materials_mcp.worker import run_one


def edit(parent, operation, **params):
    return modify(
        parent, TypeAdapter(Modification).validate_python({"operation": operation, **params})
    )


def test_lineage_and_exports(store, sid, crystal):
    supercell = edit(crystal, "supercell", repeat=[2, 2, 2])
    assert supercell.summary()["sites"] == 32
    assert np.linalg.det(supercell.cell) == pytest.approx(8 * 4.05**3)
    sub = edit(supercell, "substitute", index=3, expected_element="Al", element="Si")
    assert sub.symbols[3] == "Si" and supercell.symbols[3] == "Al"
    vac = edit(sub, "vacancy", index=3, expected_element="Si")
    assert vac.summary()["composition"] == {"Al": 31}
    displaced = edit(
        crystal, "frenkel", index=0, expected_element="Al", interstitial_fractional=[0.5] * 3
    )
    assert displaced.positions[0] == pytest.approx([2.025] * 3)
    assert crystal.positions[0] == (0, 0, 0)
    assert "Al Si\n31 1\nDirect" in sub.poscar()
    assert "Si4 Si" in sub.cif()
    assert Store(store.path.parent).load(sid)[0] == crystal
    meta = {"parent": sid, "description": "test"}
    assert store.save(displaced, meta) == store.save(displaced, meta)
    assert store.save(crystal, meta)["structure_id"] != sid


@pytest.mark.parametrize(
    "operation,params",
    [
        ("substitute", dict(index=0, expected_element="N", element="Si")),
        ("vacancy", dict(index=-1, expected_element="Al")),
        ("supercell", dict(repeat=[12, 12, 12])),
        ("frenkel", dict(index=0, expected_element="Al", interstitial_fractional=[0, 0.5, 0.5])),
        ("adsorb", dict(element="O", xy_fractional=[0, 0])),
    ],
)
def test_bad_edit(crystal, operation, params):
    with pytest.raises(ValueError):
        edit(crystal, operation, **params)


def test_periodic_overlap(crystal):
    data = crystal.model_dump()
    data["positions"][1] = [4.04, 0, 0]
    with pytest.raises(ValueError, match="Overlapping"):
        Crystal(**data)
    data["positions"][1] = [np.nan, 0, 0]
    with pytest.raises(ValueError):
        Crystal(**data)


def test_queue_exclusion_and_cancel(store, sid):
    jid = store.submit(sid, Relax())["job_id"]
    with ThreadPoolExecutor(4) as pool:
        claims = list(pool.map(lambda _: store.claim(), range(8)))
    assert sum(bool(k) for k in claims) == 1
    assert store.heartbeat(jid, 2)
    assert store.status(jid)["step"] == 2
    assert store.cancel(jid)["state"] == "cancelled"
    assert not store.heartbeat(jid, 3)
    store.finish(jid, result={"should": "be ignored"})
    assert store.status(jid)["result"] is None


def test_stale_worker(store, sid):
    jid = store.submit(sid, Relax())["job_id"]
    store.claim()
    with store.connect() as db:
        db.execute("UPDATE jobs SET updated=0")
    assert store.status(jid)["state"] == "failed"
    assert not store.claim()


def test_worker_failure_does_not_leak(store, sid, monkeypatch):
    def fail(_):
        raise RuntimeError("hf_fake_secret")

    monkeypatch.setattr(Crystal, "atoms", fail)
    jid = store.submit(sid, Relax())["job_id"]
    assert run_one(store)
    status = store.status(jid)
    assert status["state"] == "failed" and "hf_fake" not in json.dumps(status)


def test_device_selection():
    device = SimpleNamespace(is_available=lambda: True)
    torch = SimpleNamespace(cuda=device, backends=SimpleNamespace(mps=device))
    assert routes(torch, "auto") == ["cuda", "mps", "cpu"]
    assert routes(torch, "cpu") == ["cpu"]
    device.is_available = lambda: False
    assert routes(torch, "auto") == ["cpu"]
    with pytest.raises(RuntimeError):
        routes(torch, "cuda")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pressure_gpa": 1},
        {"ensemble": "npt"},
        {"task": "oc20"},
        {"equilibration_steps": 50},
        {"timestep_fs": -1},
        {"sample_every": 0},
    ],
)
def test_invalid_md(kwargs):
    with pytest.raises(ValueError):
        MD(temp_k=500, steps=50, **kwargs)


def test_domain_guard(store, sid):
    with pytest.raises(ValueError):
        store.submit(sid, Relax(task="oc20", relax_cell=False))
    with pytest.raises(ValueError):
        Relax(task="oc20")
    with pytest.raises(ValueError):
        Relax(checkpoint="uma-s-1")
