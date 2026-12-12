"""Synthetic job records with known energy accounting and expansion slopes."""

import math

import pytest

from materials_mcp.models import MD, Relax, Vacancy
from materials_mcp.research import expansion, neutral_defect
from materials_mcp.simulation.defects import modify


def finish(store, sid, spec, **metrics):
    jid = store.submit(sid, spec)["job_id"]
    assert store.claim()[0] == jid
    store.finish(
        jid,
        result={
            "environment": {"calculator": "synthetic"},
            "metrics": metrics,
            "output": {"structure_id": sid},
        },
    )
    return jid


def test_defect_balance(store, sid, crystal):
    vacancy = Vacancy(operation="vacancy", index=0, expected_element="Al")
    child = store.save(modify(crystal, vacancy), {"parent": sid, "edit": vacancy.model_dump()})[
        "structure_id"
    ]
    spec = Relax(relax_cell=False)

    def relax(s, e, ok=True):
        return finish(
            store, s, spec, final_potential_ev=e, optimizer_converged=ok, force_converged=ok
        )

    perfect = relax(sid, -16)
    defect = relax(child, -11.4)
    result = neutral_defect(store, perfect, defect, {"Al": -4.0}, "synthetic bulk")
    assert result["neutral_formation_ev"] == pytest.approx(0.6)
    assert result["delta_atoms"] == {"Al": -1}
    with pytest.raises(ValueError, match="reference"):
        neutral_defect(store, perfect, defect, {}, None)
    with pytest.raises(ValueError, match="direct"):
        neutral_defect(store, defect, perfect, {"Al": -4}, "synthetic")
    with pytest.raises(ValueError, match="converge"):
        neutral_defect(store, perfect, relax(child, -10, False), {"Al": -4}, "synthetic")


def test_thermal_sweep(store, sid):
    def run(t, seed, p=0):
        spec = MD(
            steps=5000,
            ensemble="npt",
            temp_k=t,
            seed=seed,
            pressure_gpa=p,
            equilibration_steps=1000,
        )
        return finish(
            store,
            sid,
            spec,
            mean_volume_ang3=60 * math.exp(3e-5 * t) * (1 + 0.001 * (-1) ** seed),
            mean_temperature_k=t,
            production_samples=400,
        )

    jobs = [run(t, i) for i, t in enumerate([400, 400, 700, 700, 1100, 1100])]
    fit = expansion(store, jobs)
    assert fit["volumetric_per_k"] == pytest.approx(3e-5)
    assert fit["replicate_se_per_k"] > 0
    assert fit["max_abs_log_volume_residual"] < 1e-12
    with pytest.raises(ValueError, match="independent"):
        expansion(store, jobs[:-1])
    with pytest.raises(ValueError, match="distinct"):
        expansion(store, [*jobs, jobs[0]])
    with pytest.raises(ValueError, match="Vary"):
        expansion(store, [*jobs, run(400, 8, p=1)])


def test_sweep_preview_and_atomic_queue(store, sid):
    import asyncio

    from materials_mcp.server import create_server

    mcp = create_server(store)
    plan = {
        "temperatures_k": [300, 500, 700],
        "pressure_gpa": 0,
        "steps": 1000,
        "equilibration_steps": 500,
    }

    def call(submit):
        result = asyncio.run(
            mcp.call_tool(
                "thermal_expansion_sweep", {"structure_id": sid, "plan": plan, "submit": submit}
            )
        )
        assert not result.is_error
        return result.structured_content

    preview = call(False)
    assert preview["max_atom_steps"] == 24000 and preview["job_ids"] == []
    assert store.claim() is None
    submitted = call(True)
    jobs = [store.status(jid) for jid in submitted["job_ids"]]
    assert len({job["spec"]["seed"] for job in jobs}) == 6
    assert all(job["state"] == "queued" for job in jobs)
    with pytest.raises(ValueError, match="No jobs added"):
        store.submit_many(sid, [Relax()] * 95)
    with store.connect() as db:
        assert db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 6
