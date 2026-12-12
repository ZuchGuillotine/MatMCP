"""Stateless MCP tools and resources backed by a persistent research store."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from . import __version__
from .api import build_filter
from .gnome import PROFILES, REFERENCE, search
from .models import MD, Element, Job, JobID, Modification, Relax, Search, StructureID, ThermalSweep
from .research import expansion, neutral_defect
from .simulation.defects import modify
from .store import Store
from .structures import Crystal


def create_server(store: Store | None = None) -> MCPServer:
    store = store or Store()
    mcp = MCPServer(
        "Materials MCP",
        version=__version__,
        instructions=(
            "Research screening only. Start with screening_profiles or preview_gnome_query. "
            "Use structure IDs and zero-based site indices. Poll submitted jobs. Distinguish "
            "provider predictions, calculated changes and experimental evidence."
        ),
    )

    @mcp.tool()
    def screening_profiles() -> dict[str, Any]:
        """Editable search recipes, controls and validation steps for three initial applications."""
        return PROFILES

    @mcp.tool()
    def preview_gnome_query(query: Search) -> dict[str, Any]:
        """Lint and display a GNoME filter without network requests. Band gaps in eV."""
        return {"filter": build_filter(query), "reference": REFERENCE, "query": query.model_dump()}

    @mcp.tool()
    async def search_gnome_candidates(query: Search) -> dict[str, Any]:
        """Search and cache ordered crystals. Exact composition checks on MP are optional.
        elements requires all symbols. any_of requires a match from each group. Use offset to page.
        """
        return await search(store, query)

    @mcp.tool()
    def inspect_structure(
        structure_id: StructureID,
        offset: Annotated[int, Field(ge=0)] = 0,
        limit: Annotated[int, Field(ge=0, le=32)] = 0,
    ) -> dict[str, Any]:
        """Summarize provenance. Set limit above zero for a page of indexed fractional sites."""
        crystal, meta = store.load(structure_id)
        result = {
            **meta,
            **crystal.summary(),
            "resources": {
                fmt: f"materials://structures/{structure_id}/{fmt}"
                for fmt in ("json", "cif", "poscar")
            },
        }
        if limit:
            frac = crystal.fractional()
            result["site_page"] = [
                {"index": i, "element": crystal.symbols[i], "fractional": frac[i].tolist()}
                for i in range(offset, min(len(frac), offset + limit))
            ]
        return result

    @mcp.tool()
    def modify_structure(structure_id: StructureID, edit: Modification) -> dict[str, Any]:
        """Create a child using supercell, vacancy, substitute, frenkel, slab or adsorb.
        Use the current parent's zero-based indices. Slab indices refer to the supplied cell.
        """
        parent, _ = store.load(structure_id)
        return store.save(modify(parent, edit), {"parent": structure_id, "edit": edit.model_dump()})

    @mcp.tool()
    def submit_uma_job(structure_id: StructureID, spec: Job) -> dict[str, Any]:
        """Queue kind=relax or kind=md. Use omat for bulk. Fixed-cell slab relaxation uses oc20/oc22/oc25.
        NPT requires an explicit pressure_gpa. Use get_job_status on the returned job_id.
        """
        return store.submit(structure_id, spec)

    @mcp.tool()
    def uma_relax_structure(
        structure_id: StructureID,
        task: Literal["omat", "oc20", "oc22", "oc25"] = "omat",
        fmax: float = 0.02,
        relax_cell: bool = True,
        max_steps: int = 200,
    ) -> dict[str, Any]:
        """Queue FIRE relaxation. fmax is in eV/Å. Set relax_cell=false for a slab."""
        return store.submit(
            structure_id, Relax(task=task, fmax=fmax, relax_cell=relax_cell, max_steps=max_steps)
        )

    @mcp.tool()
    def uma_run_md(
        structure_id: StructureID,
        temp_k: float,
        steps: int,
        timestep_fs: float = 1.0,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Queue a bulk NVT screen. For NPT or equilibration settings use submit_uma_job."""
        return store.submit(
            structure_id, MD(temp_k=temp_k, steps=steps, timestep_fs=timestep_fs, seed=seed)
        )

    @mcp.tool()
    def get_job_status(job_id: JobID) -> dict[str, Any]:
        """Return state, settings and compact results. Completed does not imply convergence."""
        return store.status(job_id)

    @mcp.tool()
    def cancel_job(job_id: JobID) -> dict[str, Any]:
        """Cancel a queued job or request cooperative stop between simulation steps."""
        return store.cancel(job_id)

    @mcp.tool()
    def compare_neutral_defect(
        pristine_job_id: JobID,
        defect_job_id: JobID,
        chemical_potentials_ev_per_atom: dict[Element, float] | None = None,
        reference: str | None = None,
    ) -> dict[str, Any]:
        """Compare matched fixed-cell relaxed bulk jobs. Give reservoir values and reference
        for each changed element. A Frenkel pair needs no reservoir.
        """
        return neutral_defect(
            store, pristine_job_id, defect_job_id, chemical_potentials_ev_per_atom or {}, reference
        )

    @mcp.tool()
    def thermal_expansion_sweep(
        structure_id: StructureID, plan: ThermalSweep, submit: bool = False
    ) -> dict[str, Any]:
        """Preview replicated hydrostatic NPT runs and atom-step cost. Set submit=true
        to queue the entire plan. Feed job_ids to estimate_thermal_expansion after completion.
        """
        specs = plan.jobs()
        jobs = store.submit_many(structure_id, specs, preview=not submit)
        return {
            "plan": plan.model_dump(),
            "structure_id": structure_id,
            "state": "queued" if submit else "preview",
            "runs": len(jobs),
            "max_atom_steps": sum(j["max_atom_steps"] for j in jobs),
            "job_ids": [j["job_id"] for j in jobs] if submit else [],
        }

    @mcp.tool()
    def estimate_thermal_expansion(
        job_ids: Annotated[list[JobID], Field(min_length=6, max_length=100)],
    ) -> dict[str, Any]:
        """Fit volumetric expansion from matched NPT jobs. Use 3+ temperatures, 2+ repeats
        per temperature, equilibration and a different seed for every run.
        """
        return expansion(store, job_ids)

    @mcp.resource("materials://structures/{structure_id}/json", mime_type="application/json")
    def geometry(structure_id: str) -> str:
        """Ordered Cartesian geometry and lattice vectors in Å with source or parent."""
        crystal, meta = store.load(structure_id)
        return json.dumps({**meta, **crystal.model_dump()})

    @mcp.resource("materials://structures/{structure_id}/cif", mime_type="chemical/x-cif")
    def cif(structure_id: str) -> str:
        """P1 crystal information file with explicit sites."""
        return store.load(structure_id)[0].cif()

    @mcp.resource("materials://structures/{structure_id}/poscar", mime_type="text/plain")
    def poscar(structure_id: str) -> str:
        """VASP POSCAR with direct coordinates grouped by species."""
        return store.load(structure_id)[0].poscar()

    @mcp.resource("materials://jobs/{job_id}/trace", mime_type="application/json")
    def md_trace(job_id: str) -> str:
        """Sampled thermal, volume, energy and displacement observables."""
        return store.trace(job_id)

    return mcp


def import_structure(store: Store, path: Path, fmt: str):
    raw = path.read_bytes()
    if fmt == "json":
        crystal = Crystal.model_validate_json(raw)
        if crystal.slab:
            raise ValueError("Import bulk cells and use the slab operation to define surfaces")
    else:
        from ase.io import read

        atoms = read(path, format=fmt, index=":", do_not_split_by_at_sign=True)
        if len(atoms) != 1:
            raise ValueError("Supply one structure per file")
        crystal = Crystal.from_atoms(atoms[0])
    return store.save(
        crystal, {"provider": "local", "format": fmt, "sha256": hashlib.sha256(raw).hexdigest()}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transport", choices=["stdio", "streamable-http"], default="streamable-http"
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--import-file", type=Path, help="Import one trusted ordered bulk cell and exit"
    )
    parser.add_argument("--format", choices=["json", "cif", "vasp"], default="json")
    args = parser.parse_args()
    store = Store()
    if args.import_file:
        print(json.dumps(import_structure(store, args.import_file, args.format)))
        return
    mcp = create_server(store)
    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.run(
            transport="streamable-http",
            host="127.0.0.1",
            port=args.port,
            stateless_http=True,
            json_response=True,
        )


if __name__ == "__main__":
    main()
