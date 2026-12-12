"""Langevin BAOAB, including hydrostatic cell fluctuations for NPT."""

import numpy as np

from ..models import MD


def run(atoms, spec: MD, progress):
    from ase import units
    from ase.md.langevinbaoab import LangevinBAOAB
    from ase.md.velocitydistribution import thermalize_momenta

    rng = np.random.default_rng(spec.seed)
    thermalize_momenta(atoms, spec.temp_k, rng=rng)
    dt = spec.timestep_fs * units.fs
    opts = {}
    if spec.ensemble == "npt":
        opts = {
            "hydrostatic": True,
            "externalstress": -spec.pressure_gpa * units.GPa,
            "P_tau": 1000 * dt,
        }
    dyn = LangevinBAOAB(
        atoms, timestep=dt, temperature_K=spec.temp_k, T_tau=50 * dt, rng=rng, logfile=None, **opts
    )
    trace = []
    start_cell = np.array(atoms.cell)
    start_frac = atoms.get_scaled_positions(wrap=False)

    def sample():
        step = dyn.nsteps
        progress(step)
        if step % spec.sample_every and step != spec.steps:
            return
        # ASE coordinates are continuous (never wrap during integration). Subtract
        # homogeneous cell scaling and global translation, not atomic diffusion.
        delta = (atoms.get_scaled_positions(wrap=False) - start_frac) @ start_cell
        delta -= np.mean(delta, axis=0)
        row = {
            "step": step,
            "time_fs": step * spec.timestep_fs,
            "temperature_k": float(atoms.get_temperature()),
            "potential_ev_per_atom": float(atoms.get_potential_energy() / len(atoms)),
            "volume_ang3": float(atoms.get_volume()),
            "rms_displacement_ang": float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))),
        }
        if not np.isfinite(list(row.values())).all() or row["volume_ang3"] <= 0:
            raise FloatingPointError("Non-finite MD observable or collapsed cell")
        trace.append(row)

    dyn.attach(sample, interval=1)
    dyn.run(spec.steps)
    production = [row for row in trace if row["step"] > spec.equilibration_steps]
    result = {
        "integrator": "LangevinBAOAB",
        "duration_ps": spec.timestep_fs * spec.steps / 1000,
        "production_samples": len(production),
        "mean_temperature_k": float(np.mean([row["temperature_k"] for row in production])),
        "mean_volume_ang3": float(np.mean([row["volume_ang3"] for row in production])),
        "peak_sampled_temperature_k": max(row["temperature_k"] for row in production),
        "final_rms_displacement_ang": production[-1]["rms_displacement_ang"],
        "interpretation": "Short trajectory diagnostics only. Establish equilibration, replication and size convergence separately.",
    }
    return result, trace
