# Materials MCP

Find an ordered crystal, keep a pristine control, change one structural variable and compare matched simulations. The first research profiles target refractory ceramics, wide-gap semiconductors and oxide coatings. The search, geometry and simulation tools accept other inorganic systems.

The server implements Streamable HTTP and stdio with the official [MCP Python SDK v2](https://github.com/modelcontextprotocol/python-sdk). The high-level class is now called `MCPServer`. A separate worker runs [FAIRChem UMA](https://huggingface.co/facebook/UMA) with [ASE](https://docs.ase-lib.org/). Each job returns a short handle. Geometry and time series stay in the local data store until a client reads a resource.

[Research protocols and assumptions](docs/research.md) · [Operations and cloud handoff](docs/operations.md) · [Test workflow](.github/workflows/tests.yml)

## First run

Use Python 3.12 from the repository root. The example uses a four-site aluminum conventional cell and a temporary database. It builds a 32-site control and a 31-site vacancy cell, then previews six NPT runs with no network or GPU access.

```sh
uv sync --extra ase
.venv/bin/python examples/offline_demo.py
.venv/bin/materials-mcp --import-file examples/al-fcc.json
.venv/bin/materials-mcp
```

The default endpoint is `http://127.0.0.1:8000/mcp`. To use stdio, launch `.venv/bin/materials-mcp --transport stdio` from the client. Reading a local file requires the CLI. For a single trusted bulk structure, supply `--format cif` or `--format vasp` with `--import-file`. For JSON use the [example schema](examples/al-fcc.json), with lattice vectors as rows and Cartesian sites in Å. Keep the returned `structure_id`.

A minimal `uv sync` also supports retrieval, local JSON, CIF/POSCAR export, site edits, queueing and analysis. The `ase` extra enables CIF/POSCAR import and slab construction. The `uma` extra includes ASE. Choose the same absolute `MATMCP_DATA` directory in both processes if their working directories differ.

## Run a worker

Use a separate environment to keep the service lightweight. First obtain [UMA model access](https://huggingface.co/facebook/UMA) and review the license. Keep the Hugging Face token in the worker's environment or credential store. The API never accepts credentials as tool inputs.

```sh
UV_PROJECT_ENVIRONMENT=.worker-venv uv sync --extra uma --no-dev
.worker-venv/bin/materials-worker --check
.worker-venv/bin/materials-worker --smoke
.worker-venv/bin/materials-worker
```

`--check` verifies imports and API signatures without downloading weights. `--smoke` loads the gated small checkpoint and evaluates energy, forces and stress for an Al cell without touching queued work. The regular worker processes one job at a time. `--once` claims at most one job. With no worker, submitted jobs stay queued. See [device selection, failure handling and CPU installation](docs/operations.md).

## A first experiment

1. Call `screening_profiles` and choose or edit a query. Use `preview_gnome_query` to check its syntax offline. The following arguments work with `search_gnome_candidates`. The two groups require at least one refractory metal and one light element.

   ```json
   {
     "query": {
       "any_of": [["Hf", "Zr", "Ta"], ["C", "B", "N"]],
       "max_decomposition_ev_per_atom": 0.02,
       "max_sites": 64,
       "limit": 5,
       "cross_check_mp": true
     }
   }
   ```

2. Call `inspect_structure` with the returned `structure_id` and `limit: 8` for a page of sites. Pass that ID to `uma_relax_structure` for a bulk FIRE relaxation. Poll `get_job_status` with `job_id`. Check convergence and residual stress before using `result.output.structure_id`.

3. Use `modify_structure` with the relaxed ID and an edit such as `{"operation":"supercell","repeat":[2,2,2]}`. Inspect the new indices. Keep this ID as the control before adding a vacancy or dopant. Site indices are zero-based and local to one structure.

4. For a thermal experiment, pass the control ID to `thermal_expansion_sweep`. This example previews six jobs. Set `submit` to true only when the size and duration are appropriate. Use `estimate_thermal_expansion` on the completed `job_ids`.

   ```json
   {
     "structure_id": "<control ID>",
     "plan": {
       "temperatures_k": [1500, 1750, 2000],
       "pressure_gpa": 0,
       "replicas": 2,
       "steps": 10000,
       "equilibration_steps": 3000,
       "timestep_fs": 1.0,
       "sample_every": 10
     },
     "submit": false
   }
   ```

At 1 fs per step, this example spans 10 ps per trajectory, including 3 ps for equilibration. These are illustrative settings. Check thermostat tracking, size and time convergence before fitting an engineering property.

## Tools and resources

| Tool | Purpose |
| --- | --- |
| `screening_profiles`, `preview_gnome_query` | Review controls and validate an editable query |
| `search_gnome_candidates` | Retrieve one bounded page, check the filter locally and cache accepted structures |
| `inspect_structure`, `modify_structure` | Inspect lineage and sites, then create an immutable child |
| `uma_relax_structure`, `uma_run_md` | Queue a FIRE relaxation or a Langevin NVT trajectory |
| `submit_uma_job` | Set optimizer, checkpoint, task, ensemble, pressure, seed and sampling explicitly |
| `get_job_status`, `cancel_job` | Read progress and results or stop work cooperatively |
| `thermal_expansion_sweep`, `estimate_thermal_expansion` | Preview or submit matched NPT runs and fit a volumetric slope |
| `compare_neutral_defect` | Compare converged fixed-cell parent and defect jobs with explicit reservoirs |

Read `materials://structures/{structure_id}/json`, `/cif` or `/poscar` using the exact URIs returned by `inspect_structure`. JSON preserves site order. CIF lists explicit P1 sites. POSCAR regroups sites by species. MD results include `materials://jobs/{job_id}/trace` with sampled observables. A snapshot stores geometry, not velocities or an integrator restart.

## Verification

```sh
.venv/bin/ruff check .
.venv/bin/python -m pytest -q
.venv/bin/python explore_gnome_api.py wide_gap
.venv/bin/python explore_gnome_api.py wide_gap --fetch
.venv/bin/python tests/probe_providers.py
```

The last two commands contact public providers. The main tests use synthetic provider responses and temporary stores. ASE numerical tests use the EMT reference calculator on aluminum. They skip when ASE is absent. CI also resolves the optional dependencies, checks CPU worker imports and reports a separate, nonblocking live API check. Gated inference requires the worker smoke test.

## Interpretation

GNoME's PBE band gaps and decomposition energies are provider predictions. MP matches are composition leads. UMA relaxation energy changes compare the same composition. A short trajectory cannot establish flight readiness, radiation lifetime, erosion yield, phonon stability or a melting point. The [research guide](docs/research.md) explains the evidence each calculation can support.
