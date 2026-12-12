# Research design for materials screening

## Start with a comparison

For a first benchmark, use a known refractory ceramic and a short list of candidates in the same chemical family. Start with a measured reference structure under the appropriate conditions. A GNoME-only search can omit established phases. Import the control from a trusted file, document its source and compare like conditions before allocating time to large cells.

Write down the proposed use, the reference, the failure mode, the environment and the observable that would change a design decision. Keep that record with the query and returned job IDs. The current store tracks structures, edits, job settings and outputs. Mission assumptions and experimental records remain in the researcher's notebook.

| Input to define | How it changes the experiment |
| --- | --- |
| Temperature range, pressure, duration, cycling and atmosphere | Choose the starting phase, timestep and ensemble. A vacuum boundary alone does not model reactive gases or evaporation. |
| Target property and uncertainty tolerance | Define the engineering margin versus a control and the validation measurement before ranking. |
| Bulk, orientation, termination, grain structure and processing | Distinguish an ideal periodic crystal from a coating, porous ceramic or manufactured part. Record the conventional basis used for Miller indices. |
| Composition, allowable elements and process constraints | Set explicit chemical filters. Screen procurement, synthesis, mass budget and compatibility separately. |
| Defect type, concentration, site and charge | Size the supercell and specify reservoirs. Current edits model neutral periodic systems. |
| Budget in atoms, steps, seeds and candidate count | Use small convergence studies first. Atom-steps are a workload comparison. Actual runtime depends on neighbors, model, device and startup. |

## Retrieval and provenance

The [ODBX provider entry](https://www.optimade.org/providers-dashboard/providers/odbx.html) describes the GNoME data. `elements` requires every listed element. `exact_elements` also restricts the element count. `any_of` is an AND of groups, with OR inside each group. For example, the refractory profile admits an oxide containing both Hf and C. Inspect its full composition before treating it as a carbide. The tools do not assume synthesis feasibility.

| Input or result | Interpretation |
| --- | --- |
| `bandgap_range` | Inclusive PBE interval in eV. Recompute relevant gaps at a suitable level of theory. |
| `max_decomposition_ev_per_atom` | Upper bound on the signed provider value against known phases excluding GNoME. Negative values are possible. A combined convex hull needs a consistent set of competing phases. |
| `formation_ev_per_atom` | ODBX formation energy relative to elemental PBE references. Missing data stays null. |
| `space_group` | GNoME's International Tables number, 1 through 230. Applies to the retrieved parent only. |
| `cross_check_mp` | One optional [Materials Project](https://www.optimade.org/providers-dashboard/providers/mp.html) query for reduced formulas, capped at 50 results. A match may be another polymorph. An empty or truncated result cannot establish novelty. |

A search reads one page of up to 25 entries. Follow `next_offset` when available. The tool validates ordered 3D structures and rechecks predicates before saving. Partial occupancies, unresolved species, incomplete cells and overlapping sites are refused. The 0.5 Å overlap check catches obvious input errors. It does not establish physical plausibility. Review nearest-neighbor chemistry before relaxation. The local structure ID hashes the exact ordered geometry and provenance. Rotation, atom reordering and a different source can all produce different IDs. Phase deduplication would require explicit lattice and site matching.

Retain the query, provider IDs, snapshot IDs, settings, trace and external references for each comparison. The worker reports software versions and the named checkpoint. Before a reproducibility campaign, pin the exact checkpoint revision, software environment and hardware in a separate run manifest. A seed controls the trajectory random stream. GPU kernels can still introduce numerical variation.

## Refractory bulk workflow

1. Relax the periodic parent with `omat`, cell relaxation and FIRE or LBFGS. Inspect the final atomic force maximum, stress, volume and coordination. An optimizer can reach its step limit while the job completes. The relaxation delta is `(E_final − E_initial) / N`. Keep OMat and database reference energies separate, following [FAIRChem's materials guidance](https://pypi.org/project/fairchem-core/).
2. Build more than one supercell size. Start with a short NVT run. Reduce the timestep and check that key observables agree. Increase the cell until periodic replicas do not dominate the behavior of interest. A fixed-volume trajectory cannot measure free thermal expansion.
3. Use a hydrostatic NPT series. `pressure_gpa` is positive in compression. The [ASE Langevin BAOAB integrator](https://docs.ase-lib.org/_modules/ase/md/langevinbaoab.html) receives the negative external stress in ASE units. The thermostat time is 50 timesteps and the barostat time is 1,000 timesteps. ASE estimates barostat mass. Cell shape stays fixed. Initialize independent velocities for each run.
4. Review trace data for equilibration, temperature tracking, sustained volume drift and changes in displacement. Coordinates are continuous during integration. RMS displacement removes mean translation and maps the evolving fractional coordinates to the initial cell to remove uniform dilation. It is a diagnostic, not a diffusion coefficient. The trace stores scalar samples plus the final geometry. There is no complete trajectory archive.
5. Fit only comparable single-phase runs. The tool requires at least three setpoints, two independent runs per setpoint, unique seeds, positive equilibration and otherwise identical settings, structure and environment. Within each run it averages sampled volumes strictly after equilibration. It averages those run means at each setpoint, then fits a straight line to the natural log of mean volume versus target temperature with equal weight per setpoint. The slope estimates volumetric expansion in K⁻¹ over that window. The reported standard error propagates between-run scatter through the log and slope. Model bias, slow drift, phase changes and limited system size are outside that uncertainty.
6. Compare with a reference expansion curve and independent DFT or measurements. High-temperature coatings and radiators also require emissivity, conductivity, oxidation, creep, fracture and thermal cycling data.

## Wide-gap and point-defect workflow

Use the `wide_gap` profile as a starting set. A wide electronic gap alone cannot establish radiation tolerance. Start with an equilibrated bulk lattice and a defined supercell. For a vacancy, one removal among 32 equivalent sites represents 3.125% of those sites. Report the affected sublattice and the periodic image spacing.

Pass the ID and one of these `edit` objects to `modify_structure`. Examples assume the indicated site exists. Inspect indices after every change.

```json
[
  {"operation":"vacancy","index":0,"expected_element":"Al"},
  {"operation":"substitute","index":0,"expected_element":"Al","element":"Si"},
  {"operation":"frenkel","index":0,"expected_element":"Al","interstitial_fractional":[0.25,0.25,0.25]}
]
```

Use identical fixed-cell bulk relaxations for the pristine and edited cells. The edited cell must be a direct child of the pristine input or its relaxed output. Both jobs must converge. Use `compare_neutral_defect` with their job IDs and compatible `chemical_potentials_ev_per_atom` plus a `reference` for any added or removed species.

The calculation uses ΔNᵢ = Nᵢ(defect) − Nᵢ(pristine) and Eᶠ = E(defect) − E(pristine) − Σᵢ ΔNᵢ μᵢ. A vacancy adds the removed species' chemical potential. A Frenkel pair conserves stoichiometry. Check for recombination after relaxation. The service checks which reservoir terms are required. The researcher must establish that their provenance and thermodynamic conditions are consistent. Charged defects, transition levels, chemical-potential bounds, migration paths and radiation cascades require further models or calculations.

## Oxide coating workflow

Use a verified conventional cell. A primitive cell can represent a different plane for the same index tuple. Inspect the termination, polarity, thickness and periodic vacuum. The slab operation uses [ASE surface construction](https://docs.ase-lib.org/ase/build/surface.html) and keeps 3D periodicity with a vacuum gap. Vacuum is added on each side. The adsorption operation sets the in-plane fractional position and height above the top substrate atom.

```json
[
  {"operation":"slab","miller":[1,1,1],"layers":6,"vacuum_ang":15},
  {"operation":"supercell","repeat":[2,2,1]},
  {"operation":"adsorb","element":"O","xy_fractional":[0.25,0.25],"height_ang":2}
]
```

Relax clean and decorated slabs using the same compatible task, for example `oc22` for oxide catalysis with the small checkpoint and `relax_cell: false`. All substrate sites can move. Choose adsorption sites and terminations deliberately. A placed O atom does not specify an incident flux, excited state or impact energy. Establish spin and oxygen reference conventions independently before estimating adsorption energetics. For an orbital coating, compare with coupon tests at representative oxygen fluence and incidence angles. Surface binding alone cannot predict erosion yield or lifetime.
