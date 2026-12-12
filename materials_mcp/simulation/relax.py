"""Fixed-composition potential energy deltas and independent force diagnostics."""

import numpy as np

from ..models import Relax


def run(atoms, spec: Relax, progress):
    from ase import units
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE, LBFGS

    e0 = float(atoms.get_potential_energy())
    v0 = atoms.get_volume()
    target = FrechetCellFilter(atoms) if spec.relax_cell else atoms
    optimizer = (FIRE if spec.optimizer == "FIRE" else LBFGS)(target, logfile=None)
    optimizer.attach(lambda: progress(optimizer.nsteps), interval=1)
    converged = optimizer.run(fmax=spec.fmax, steps=spec.max_steps)
    e1 = float(atoms.get_potential_energy())
    max_force = float(np.max(np.linalg.norm(atoms.get_forces(), axis=1)))
    result = {
        "steps": optimizer.nsteps,
        "optimizer_converged": bool(converged),
        "max_force_ev_per_ang": max_force,
        "force_converged": max_force <= spec.fmax,
        "initial_potential_ev": e0,
        "final_potential_ev": e1,
        "delta_potential_ev_per_atom": (e1 - e0) / len(atoms),
        "volume_change_pct": float(100 * (atoms.get_volume() / v0 - 1)),
        "interpretation": "Fixed-composition relaxation only. Formation energies require consistent references.",
    }
    if spec.relax_cell:
        result["max_abs_stress_gpa"] = float(np.abs(atoms.get_stress()).max() / units.GPa)
    return result, None
