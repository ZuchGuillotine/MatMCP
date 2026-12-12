"""Single-job worker. Run independently of the HTTP or stdio server."""

import argparse
import logging
import threading
import time
from importlib.metadata import version

import numpy as np

from . import __version__
from .models import Relax
from .simulation import md, relax, uma
from .store import Store
from .structures import Crystal


class Cancelled(Exception):
    pass


class Progress:
    """Heartbeat through slow model initialization. Check cancellation between steps."""

    def __init__(self, store, jid):
        self.store, self.jid = store, jid
        self.step = 0
        self.last = 0.0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.pulse, daemon=True)

    def pulse(self):
        while not self.stop.wait(30):
            if not self.store.heartbeat(self.jid, self.step):
                self.stop.set()

    def __call__(self, step, force=False):
        self.step = step
        if self.stop.is_set():
            raise Cancelled
        if force or time.monotonic() - self.last >= 1:
            if not self.store.heartbeat(self.jid, step):
                raise Cancelled
            self.last = time.monotonic()


def run_one(store: Store, attach=uma.attach) -> bool:
    claim = store.claim()
    if not claim:
        return False
    jid, sid, spec = claim
    progress = Progress(store, jid)
    progress.thread.start()
    try:
        crystal, _ = store.load(sid)
        atoms = crystal.atoms()
        environment = {
            **attach(atoms, spec),
            "ase": version("ase"),
            "numpy": np.__version__,
            "materials_mcp": __version__,
        }
        progress(0, force=True)
        runner = relax if isinstance(spec, Relax) else md
        metrics, trace = runner.run(atoms, spec, progress)
        progress(progress.step, force=True)
        output = Crystal.from_atoms(atoms, slab=crystal.slab, adsorbates=crystal.adsorbates)
        saved = store.save(
            output,
            {"parent": sid, "job_id": jid, "spec": spec.model_dump(), "environment": environment},
        )
        result = {"output": saved, "metrics": metrics, "environment": environment}
        if trace:
            result["trace_uri"] = f"materials://jobs/{jid}/trace"
        store.finish(jid, result=result, trace=trace)
    except Cancelled:
        pass
    except Exception as exc:
        # Third-party exceptions can contain signed download URLs or credentials.
        hint = "Check worker dependencies, device, model access and input geometry."
        if isinstance(exc, ImportError):
            hint = "Install the uma extra in the worker environment."
        if isinstance(exc, FloatingPointError):
            hint = "Non-finite simulation. Check starting geometry, temperature and timestep."
        error = f"{type(exc).__name__}. {hint}"
        logging.error("Job %s failed. %s", jid, error)
        store.finish(jid, error=error)
    finally:
        progress.stop.set()
        progress.thread.join()
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="Claim at most one job, then exit")
    args = parser.parse_args()
    store = Store()
    while True:
        worked = run_one(store)
        if args.once:
            return
        if not worked:
            time.sleep(2)


if __name__ == "__main__":
    main()
