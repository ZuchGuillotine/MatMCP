# Running Materials MCP

## Local service boundary

The API and worker share a SQLite database on one machine. The server validates tool inputs and serves resource URIs. Only the worker needs model access. The service binds to loopback by default and has no multi-user authentication. Treat the database as private to a single trusted workspace.

| Component | Responsibility |
| --- | --- |
| `materials_mcp/api.py` and `gnome.py` | Build validated filters, request bounded OPTIMADE pages, decode ordered species, verify requested properties and store accepted geometries |
| `models.py` and `structures.py` | Validate chemical symbols, geometry, units, settings and supported operations. Export explicit CIF, POSCAR and ordered JSON |
| `store.py` | Persist snapshots, provenance, queue state, results and sampled traces |
| `server.py` | Provide stateless Streamable HTTP, stdio, resources and a trusted local import CLI |
| `simulation/` and `worker.py` | Modify sites, select a compatible calculator, run one queued simulation per process and persist a child structure |
| `research.py` | Verify matched controls and aggregate completed jobs into comparison metrics |

The service implements the official SDK v2 transport using `stateless_http=True` and JSON responses. The application database holds durable state independently of HTTP sessions. To use the compatibility entry point, run `python mcp_server.py` in the project environment. The old hand-written initialize response and FastAPI documentation routes have been replaced by MCP discovery.

## Environment and checks

| Setting | Default | Use |
| --- | --- | --- |
| `MATMCP_DATA` | `.materials-mcp` under the working directory | Absolute directory shared by the API and workers on one host |
| `MATMCP_DEVICE` | `auto` | Worker selection from `cuda`, `mps` or `cpu`. Pin the device for comparable runs |
| `HF_TOKEN` | Hugging Face login or cache | Supply to the worker privately if required |
| `HF_HOME` | Hugging Face default | Use persistent storage with adequate space for weights |

For a CPU-only Linux worker in a separate environment, the following installation avoids pulling a full CUDA runtime.

```sh
uv venv .worker-venv --python 3.12
uv pip install --python .worker-venv/bin/python --torch-backend cpu '.[uma]'
MATMCP_DEVICE=cpu .worker-venv/bin/materials-worker --check
```

Use `uv lock` to resolve the project on a connected machine. Capture that lock and the installed environment used for each published campaign. The project currently specifies dependency ranges. The CI resolution check alone does not pin a future installation. CI checks PyTorch CPU imports and FAIRChem signatures without requesting a checkpoint. Numerical integration tests use ASE EMT. To test the selected UMA model after access is granted, run `materials-worker --smoke` in the worker environment. Check finite forces, stress and potential energy before queueing long jobs.

Automatic selection prefers an available CUDA device, tries MPS on supporting Macs and otherwise selects CPU. PyTorch reporting MPS availability does not guarantee FAIRChem support. An MPS-specific failure during model or first force/stress evaluation can fall back to CPU in automatic mode. To diagnose a Mac installation, set `MATMCP_DEVICE=cpu`. Explicit device choices fail if unavailable. An active trajectory never switches devices. The small CUDA model requests Nitro. Other routes request batch mode. FAIRChem may select another inference path on unsupported hardware. Results record the requested mode and the predictor's Nitro flag when exposed. See [FAIRChem inference modes](https://facebookresearch.github.io/fairchem/ase-calculator/).

## Jobs and failure handling

- Each submission records a validated spec and input ID. Limits are 1,024 sites per snapshot, 2,000 optimizer steps or 100,000 MD steps and 100 waiting jobs. A thermal sweep uses one transaction for the whole batch. Preview returns the maximum atom-step count. The estimate excludes startup and neighbor-list costs.
- A worker claims the oldest queued job with an immediate SQLite transaction. Status transitions from queued to running, then completed, failed or cancelled. A failed job keeps its ID and settings. Resubmission creates a new job. A completed relaxation can have an unconverged optimizer.
- The worker updates progress at most about once per second and sends a heartbeat every 30 seconds during slow model loads. A poll or claim marks a job failed after 15 minutes without a heartbeat. Automatic retries are disabled to avoid duplicate compute. An operator should monitor hung workers independently.
- Cancellation marks the database state immediately. The worker checks between steps. Active kernels or downloads may take time to return. Late writes cannot overwrite cancellation. The worker excludes third-party exception text from stored errors to avoid leaking credentials.
- Back up the local store with SQLite's backup API, or stop both processes and copy the database directory together. The directory includes private geometries and results. Local data and credentials are excluded from Git. SQLite WAL needs local filesystem locking.
- Each new MD job initializes velocities anew. Only the resulting snapshot and sampled scalar time series persist. The worker constructs a calculator per job so composition changes cannot reuse a specialized predictor incorrectly. Measure this startup cost before adding a warm model cache.

## First cloud experiment

Keep the API, worker and a persistent block volume on one private GPU host for the first benchmark. Record a model revision and image digest. Run the gated smoke test, then compare a known reference cell on CPU and GPU using fixed coordinates before measuring relaxation or dynamics. Measure cold load time, steady-state steps per second, peak memory, actual inference mode and total cost per trajectory at multiple cell sizes. Set spend limits from those measurements.

Before sharing this service, put it behind authenticated TLS, restrict trusted hosts and origins, scope reads and cancellation to an owner, enforce per-user compute and storage budgets and define retention. Handle IDs are identifiers, not authorization. Review the model and dataset licenses for the intended distribution and publication model.

For multiple hosts, move the queue and metadata to a transactional database with row claims and worker leases. Put geometry and trajectory blobs in private object storage with content hashes. Do not place the SQLite database on a shared network mount. Preserve the tool contracts and version the persisted specifications. Add resumable checkpoints, immutable run manifests and per-tenant credentials before scheduling unattended campaigns.

## Evidence required before scale-up

1. Verify small-cell energy, force and stress predictions using the exact gated model and target hardware.
2. Reproduce a control material trend against reference data and test sensitivity to cell size, timestep, initial structure and seed.
3. Compare predicted candidates with an independent method. Escalate electronic gaps, charged defect physics and reaction barriers to appropriate electronic structure calculations.
4. Introduce batch ranking only after defining the engineering objective, acceptable uncertainty and validation gates. Keep missing data explicit.
