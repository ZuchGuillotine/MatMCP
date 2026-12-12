# Project status

The original initialization prototype has been replaced by a research service. The [README](README.md) contains runnable commands and tool arguments. The [research guide](docs/research.md) explains each observable. The [operations guide](docs/operations.md) covers deployment boundaries.

## Implemented

- Typed GNoME queries, optional Materials Project formula comparisons and persistent structure handles
- Local import, CIF and POSCAR export, supercells, neutral point defects, slab construction and adsorption setup
- Stateless MCP over HTTP or stdio, a local SQLite job queue, cancellation and worker heartbeats
- FAIRChem adapter, fixed or variable cell relaxation, seeded Langevin NVT and isotropic NPT, compact traces
- Matched neutral defect comparisons and replicated thermal expansion estimates

## Validation boundary

CI runs the transport and storage tests, ASE numerical tests with EMT, CPU worker import checks and a separate live provider probe. A gated UMA inference run, hardware benchmarks and independent scientific controls are still needed before relying on results. No hosted service, multi-tenant access or mission qualification is included.
