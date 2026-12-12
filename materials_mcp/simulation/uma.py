"""FAIRChem is imported by a worker only. Never substitute a different potential."""

import os
from importlib.metadata import version

from ..models import Job


def routes(torch, requested: str) -> list[str]:
    if requested not in ("auto", "cpu", "cuda", "mps"):
        raise ValueError("MATMCP_DEVICE must be auto, cuda, mps or cpu")
    available = []
    if torch.cuda.is_available():
        available.append("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        available.append("mps")
    available.append("cpu")
    if requested == "auto":
        return available
    if requested not in available:
        raise RuntimeError(f"Requested device {requested} unavailable")
    return [requested]


def preflight() -> dict:
    """Verify the installed API and device policy without requesting a checkpoint."""
    from inspect import signature

    import torch
    from ase.md.langevinbaoab import LangevinBAOAB
    from fairchem.core import FAIRChemCalculator, pretrained_mlip

    devices = routes(torch, os.environ.get("MATMCP_DEVICE", "auto"))
    signature(pretrained_mlip.get_predict_unit).bind(
        "uma-s-1p2p1", device=devices[0], inference_settings="batch"
    )
    signature(FAIRChemCalculator).bind(None, task_name="omat")
    signature(LangevinBAOAB).bind(None, timestep=1, temperature_K=300, rng=42)
    return {
        "device_candidates": devices,
        "packages": {name: version(name) for name in ["ase", "torch", "fairchem-core", "numpy"]},
        "weights_loaded": False,
    }


def attach(atoms, spec: Job) -> dict:
    import torch
    from fairchem.core import FAIRChemCalculator, pretrained_mlip

    requested = os.environ.get("MATMCP_DEVICE", "auto")
    for device in routes(torch, requested):
        mode = "nitro" if device == "cuda" and spec.checkpoint == "uma-s-1p2p1" else "batch"
        try:
            predictor = pretrained_mlip.get_predict_unit(
                spec.checkpoint, device=device, inference_settings=mode
            )
            atoms.calc = FAIRChemCalculator(predictor, task_name=spec.task)
            # A device supported by torch may lack kernels used by this model.
            atoms.get_forces()
            if getattr(spec, "relax_cell", False) or getattr(spec, "ensemble", None) == "npt":
                atoms.get_stress()
        except (RuntimeError, ValueError, NotImplementedError, AssertionError) as exc:
            if (
                device != "mps"
                or requested != "auto"
                or not any(s in str(exc).lower() for s in ("mps", "metal", "device", "cuda or cpu"))
            ):
                raise
            atoms.calc = None
            continue
        return {
            "calculator": "UMA",
            "device": device,
            "requested_device": requested,
            "inference_requested": mode,
            "nitro_enabled": getattr(getattr(predictor, "inference_settings", None), "nitro", None),
            "checkpoint": spec.checkpoint,
            "task": spec.task,
            "torch": version("torch"),
            "fairchem_core": version("fairchem-core"),
        }
    raise RuntimeError("No supported device")
