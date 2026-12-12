"""Exercise the device policy without claiming that a model was loaded."""

import sys
from types import SimpleNamespace

import pytest

from materials_mcp.models import Relax
from materials_mcp.simulation import uma


@pytest.fixture
def fake_runtime(monkeypatch):
    calls = []
    available = SimpleNamespace(is_available=lambda: True)
    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False), backends=SimpleNamespace(mps=available)
    )

    def predict(name, device, inference_settings):
        calls.append((name, device, inference_settings))
        if device == "mps":
            raise RuntimeError("MPS does not support this operator")
        return object()

    api = SimpleNamespace(
        pretrained_mlip=SimpleNamespace(get_predict_unit=predict),
        FAIRChemCalculator=lambda predictor, task_name: task_name,
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "fairchem", SimpleNamespace(core=api))
    monkeypatch.setitem(sys.modules, "fairchem.core", api)
    monkeypatch.setattr(uma, "version", lambda package: "test")
    atoms = SimpleNamespace(get_forces=lambda: None, get_stress=lambda: None)
    return atoms, calls, torch


def test_auto_mps_fallback_and_explicit_failure(monkeypatch, fake_runtime):
    atoms, calls, _ = fake_runtime
    monkeypatch.setenv("MATMCP_DEVICE", "auto")
    assert uma.attach(atoms, Relax())["device"] == "cpu"
    assert calls == [("uma-s-1p2p1", "mps", "batch"), ("uma-s-1p2p1", "cpu", "batch")]
    assert atoms.calc == "omat"
    monkeypatch.setenv("MATMCP_DEVICE", "mps")
    with pytest.raises(RuntimeError, match="MPS"):
        uma.attach(atoms, Relax())


def test_nitro_for_small_cuda_only(monkeypatch, fake_runtime):
    atoms, calls, torch = fake_runtime
    torch.cuda.is_available = lambda: True
    monkeypatch.setenv("MATMCP_DEVICE", "auto")
    uma.attach(atoms, Relax())
    uma.attach(atoms, Relax(checkpoint="uma-m-1p1"))
    assert calls == [("uma-s-1p2p1", "cuda", "nitro"), ("uma-m-1p1", "cuda", "batch")]
