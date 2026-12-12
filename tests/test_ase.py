"""Numerical integration tests use ASE EMT. These never access UMA or the network."""

import json

import numpy as np
import pytest

from materials_mcp.models import MD, Adsorb, Relax, Slab
from materials_mcp.server import import_structure
from materials_mcp.simulation.defects import modify
from materials_mcp.worker import run_one

pytest.importorskip("ase")


def attach_emt(atoms, spec):
    from ase.calculators.emt import EMT

    atoms.calc = EMT()
    return {"calculator": "test EMT"}


@pytest.mark.parametrize("optimizer", ["FIRE", "LBFGS"])
def test_ase_relax(store, sid, optimizer):
    jid = store.submit(sid, Relax(max_steps=12, optimizer=optimizer))["job_id"]
    assert run_one(store, attach_emt)
    job = store.status(jid)
    assert job["state"] == "completed", job
    result = job["result"]
    assert result["metrics"]["delta_potential_ev_per_atom"] <= 1e-6
    assert "max_abs_stress_gpa" in result["metrics"]
    assert store.load(result["output"]["structure_id"])[1]["provenance"]["parent"] == sid


@pytest.mark.parametrize("ensemble", ["nvt", "npt"])
def test_md_ase(store, sid, ensemble):
    spec = MD(
        steps=8,
        temp_k=300,
        seed=25,
        ensemble=ensemble,
        pressure_gpa=0 if ensemble == "npt" else None,
        sample_every=2,
        equilibration_steps=2,
    )

    def simulate():
        jid = store.submit(sid, spec)["job_id"]
        run_one(store, attach_emt)
        job = store.status(jid)
        assert job["state"] == "completed", job
        assert job["result"]["metrics"]["production_samples"] == 3
        return json.loads(store.trace(jid))

    a, b = simulate(), simulate()
    assert len(a) == 5
    assert a[-1]["temperature_k"] == pytest.approx(b[-1]["temperature_k"])
    assert a[-1]["time_fs"] == 8
    if ensemble == "nvt":
        assert a[0]["volume_ang3"] == pytest.approx(a[-1]["volume_ang3"])


def test_slab_and_adsorbate(store, crystal):
    slab = modify(crystal, Slab(operation="slab", miller=[1, 1, 1], layers=3))
    assert slab.slab and len(slab.symbols) == 12
    child = modify(slab, Adsorb(operation="adsorb", element="O", xy_fractional=[0.25, 0.25]))
    assert child.atoms().get_tags()[-1] == 2
    sid = store.save(child, {"source": "test"})["structure_id"]
    with pytest.raises(ValueError):
        store.submit(sid, Relax())
    assert store.submit(sid, Relax(task="oc22", relax_cell=False))["state"] == "queued"


@pytest.mark.parametrize("fmt", ["cif", "vasp"])
def test_round_trip(store, crystal, tmp_path, fmt):
    path = tmp_path / "cell"
    path.write_text(crystal.cif() if fmt == "cif" else crystal.poscar())
    saved = import_structure(store, path, fmt)
    out, _ = store.load(saved["structure_id"])
    assert out.symbols == crystal.symbols and np.allclose(out.positions, crystal.positions)
