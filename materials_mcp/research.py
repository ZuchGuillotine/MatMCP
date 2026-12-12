"""Post-processing only for matched, provenance-bearing simulation jobs."""

from collections import Counter, defaultdict
from math import isfinite

import numpy as np

from .store import Store


def completed(store: Store, jid: str, kind: str):
    job = store.status(jid)
    if job["state"] != "completed" or job["spec"]["kind"] != kind:
        raise ValueError(f"Expected a completed {kind} job")
    return job


def neutral_defect(
    store: Store,
    pristine_id: str,
    defect_id: str,
    chemical_potentials: dict[str, float],
    reference: str | None,
):
    """Neutral, fixed-cell energy balance using ΔN positive for added atoms."""
    control = completed(store, pristine_id, "relax")
    defect = completed(store, defect_id, "relax")
    spec = control["spec"]
    if (
        spec != defect["spec"]
        or spec["task"] != "omat"
        or spec["relax_cell"]
        or control["result"]["environment"] != defect["result"]["environment"]
    ):
        raise ValueError("Use identical bulk fixed-cell settings and execution environments")
    for job in (control, defect):
        metrics = job["result"]["metrics"]
        if not (metrics["force_converged"] and metrics["optimizer_converged"]):
            raise ValueError("Both relaxations must converge")
    perfect, _ = store.load(control["structure_id"])
    changed, meta = store.load(defect["structure_id"])
    source = meta["provenance"]
    if (
        source.get("parent")
        not in (control["structure_id"], control["result"]["output"]["structure_id"])
        or source.get("edit", {}).get("operation") not in ("frenkel", "vacancy", "substitute")
        or perfect.cell != changed.cell
    ):
        raise ValueError("Defect must be one direct site edit of the matching pristine cell")
    delta = Counter(changed.symbols)
    delta.subtract(perfect.symbols)
    dn = {e: n for e, n in delta.items() if n}
    if (
        dn.keys() != chemical_potentials.keys()
        or not all(isfinite(v) for v in chemical_potentials.values())
        or (dn and not (reference or "").strip())
    ):
        raise ValueError(
            f"Supply a reference and compatible chemical potentials in eV/atom for {sorted(dn)}"
        )
    raw = (
        defect["result"]["metrics"]["final_potential_ev"]
        - control["result"]["metrics"]["final_potential_ev"]
    )
    reservoir = sum(n * chemical_potentials[e] for e, n in dn.items())
    return {
        "pristine_job_id": pristine_id,
        "defect_job_id": defect_id,
        "delta_atoms": dn,
        "delta_cell_energy_ev": raw,
        "chemical_potentials_ev_per_atom": chemical_potentials,
        "reference": reference,
        "neutral_formation_ev": raw - reservoir,
        "limitations": "User-supplied reservoirs are unverified. Check defect survival, reservoir consistency and finite size. No charged defects or barriers.",
    }


def expansion(store: Store, job_ids: list[str]):
    """Equal-temperature-weight fit of ln(mean volume) against setpoint in K."""
    groups = defaultdict(list)
    seeds = set()
    common = None
    for jid in job_ids:
        job = completed(store, jid, "md")
        settings = job["spec"].copy()
        t = settings.pop("temp_k")
        seed = settings.pop("seed")
        if seed in seeds:
            raise ValueError("Use distinct random seeds across all trajectories")
        seeds.add(seed)
        signature = (job["structure_id"], settings, job["result"]["environment"])
        if common is not None and common != signature:
            raise ValueError(
                "Vary only temperature and seed, keeping structure, conditions and model fixed"
            )
        common = signature
        metrics = job["result"]["metrics"]
        if (
            settings["ensemble"] != "npt"
            or not settings["equilibration_steps"]
            or metrics["production_samples"] < 2
        ):
            raise ValueError(
                "Use NPT with explicit equilibration and at least two production samples"
            )
        groups[t].append(metrics)
    if len(groups) < 3 or any(len(g) < 2 for g in groups.values()):
        raise ValueError("Use at least three temperatures and two independent runs per temperature")
    points = []
    for t, runs in sorted(groups.items()):
        volumes = [m["mean_volume_ang3"] for m in runs]
        mean_t = float(np.mean([m["mean_temperature_k"] for m in runs]))
        points.append(
            {
                "setpoint_k": t,
                "mean_temperature_k": mean_t,
                "replicates": len(runs),
                "mean_volume_ang3": float(np.mean(volumes)),
                "between_run_sd_ang3": float(np.std(volumes, ddof=1)),
            }
        )
    x = np.array([p["setpoint_k"] for p in points])
    y = np.log([p["mean_volume_ang3"] for p in points])
    weights = (x - x.mean()) / np.sum((x - x.mean()) ** 2)
    beta = float(weights @ y)
    mean_variance = [
        (p["between_run_sd_ang3"] / p["mean_volume_ang3"]) ** 2 / p["replicates"] for p in points
    ]
    return {
        "job_ids": job_ids,
        "points": points,
        "volumetric_per_k": beta,
        "replicate_se_per_k": float(np.sqrt((weights**2) @ mean_variance)),
        "max_abs_log_volume_residual": float(np.max(np.abs(y - y.mean() - beta * (x - x.mean())))),
        "limitations": "Slope of log mean volume vs setpoint. SE reflects replicate scatter only. Verify equilibration, thermostat tracking, phase continuity and fit residuals before interpreting.",
    }
