# Reproducing numerical results

For Figs. 1–4 and the three robustness plots use [the Python plotter](../README.md#reproduce-the-manuscript-figures)
with [`data/numerics/`](data/numerics/). [Table 1](../README.md#result-tables)
uses per-replicate metrics. See [testing](../docs/testing.md#manuscript-checks)
for quick checks and [production](../README.md#rerun-the-manuscript-campaigns)
for new simulations, including the separate Fig. 4 projection.

## Earlier package examples

The Julia workflow below covers sparse nine-qubit structure learning
and nine-/sixteen-qubit coefficient convergence.
The historical control bundle has 29 compact, checksum-protected files and
three reference SVGs. A separate estimator replay supplies seven improved and
comparison SVGs. These empirical
experiments do not certify the theorem's assumptions or asymptotic rate.

## Improved-estimator figures

The separate `data/improved_learning/` bundle records new learning on the
same saved measurements, at every original checkpoint of the three main
grid campaigns. No new trajectories are simulated. The root plotter defaults
to these package figures:

```sh
julia --startup-file=no plotter.jl
```

It writes new `improved_*.svg` files, a separate `improved_manifest.toml`, and
three TSVs for the package figures. The three retained historical SVGs are
unchanged; their manifest lists only the selected campaigns. Both modes use
the same SVG chart renderer.
`--improved` remains an explicit alias for this default. An alternative output
directory and `--data=PATH` can select another verified compact curve bundle.

The coefficient panels retain the original supplied graph, operator family,
coefficient inversion, and analytic model-family projection. Their main curves
use identity-controlled ordinary means; separate estimator-comparison panels
also show historical MoM and identity-controlled MoM. These are estimator
comparisons with the same prior information, not full unknown-family physical
reconstruction. The structure panel compares controlled MoM and controlled
means using threshold-before-inversion with `nu=0.02` and the original
support cutoff `0.115`, before physical projection. The allowance remains
exploratory rather than a certified uniform error bound.

All curves show means and one SEM across independent acquisitions: six for
each nine-qubit campaign and eight for sixteen qubits. Nested checkpoints
remain correlated. The replay verifies historical baselines at every budget
and independently checks the new final-budget values against the earlier
saved-shot comparison. Compact bundle checks reproduce the aggregate
statistics and plots; they do not independently verify omitted raw shots.

The completed replay contains 330 estimator evaluations from 20 independent
acquisitions. The [verification record](../docs/verification/improved-estimator-curves-2026-11-06.toml)
records coverage, checks, final-budget results, and output checksums. Run
`julia --startup-file=no test/improved_figures.jl` to check the new bundle,
figure regeneration, and plotter failure cases.

The package uses the coloured SVG style of the root plotter, including the same
fonts, axes, grid, error bars, and captions as the reference support figure.
Its two main panels are `improved_gapped_n9_support.svg` and
`improved_combined_coefficients.svg`. The combined coefficient panel uses blue
for nine qubits and orange for sixteen qubits, with raw estimates dashed and
family-projected estimates solid. The target and prior-assisted midpoint
remain separate green and grey reference lines.

To export the two package SVGs to vector PDFs, run

```sh
python scripts/export_paper_figures.py
```

This optional export uses Python's standard library and an installed Chrome
or Edge browser. It preserves the SVG renderer's appearance; it does not
recompute learning or draw a second version of the curves. The three plotting
TSVs remain available for independent inspection.

Computed data and plots for the older ring examples have been removed.
Their optional seeded recipes remain in
[`legacy_ring_dephasing.toml`](../config/legacy_ring_dephasing.toml) and
[`legacy_ring_damping.toml`](../config/legacy_ring_damping.toml), with commands
for the corresponding example scripts. Other grid and pilot configurations
also remain available; they are not part of the package dataset.

## Reproduce the figures without running simulations

From the repository root, with Julia installed:

```sh
julia --startup-file=no scripts/verify_publication_artifacts.jl
julia --startup-file=no plotter.jl
julia --startup-file=no plotter.jl --reference
```

Only Julia standard libraries (SHA, TOML, Printf) are loaded. No QuantumOptics,
SDP solver, Python, raw HDF5 data, or package installation is needed. The
default plotter reads the improved frozen TSV/TOML files and writes seven
deterministic vector SVGs. `--reference` writes the three retained historical
control SVGs and `figures/manifest.toml`. The verifier checks both bundles and
both figure sets. An optional destination keeps the checked-in figures untouched:

```sh
julia --startup-file=no plotter.jl reproduced/paper_figures
julia --startup-file=no plotter.jl --reference reproduced/reference_figures
```

The verifier checks the assembly-plan checksum, exact file inventory, byte
counts, SHA-256, table column schemas and row counts. For production exports,
it also checks acquisition/analysis provenance links, original table/config
checksums, exact replicate/checkpoint coverage, channel-use counts, support
precision/recall counts, and coefficient aggregate means and SEMs. Finally it
regenerates each SVG in memory and requires exact agreement with the saved
figure bytes. It does not certify raw acquisition or theorem assumptions.

## Figure-to-data mapping

All paths in the data column are under `reproducibility/data/`; output paths
are under `figures/`.

| SVG | Frozen table | Selection and plotted quantity |
| --- | --- | --- |
| `reference_grid_n16_coefficients.svg` | `grid_n16/aggregate.tsv` | Maximum recovery error, raw and model-family projected; eight replicates. Includes the 0.05 target and no-data interval-midpoint baseline. |
| `reference_cloud_n9_coefficients.svg` | `cloud_n9/aggregate.tsv` | The same metric for the deeper n=9 known-family experiment, six replicates. |
| `reference_gapped_n9_support.svg` | `gapped_n9/summary.tsv` | Mean canonical-chi precision/recall and one SEM over six independent replicates for each recovery algorithm. `pooled_posthoc` rows are explicitly excluded. |

The horizontal axis is channel uses **per independent replicate**, including
zero-time acquisition: seven positive-time allocations plus one zero-time
shot. It is not the number of shots summed over all replicates. Nested
prefix checkpoints share data and are correlated. SEM bars describe variation
across independent replicates, not 95% confidence intervals.

The grid coefficient metric is the larger of the maximum individual physical
parameter error and canonical h/G errors including nuisance coordinates.
Known-family coefficient plots must not be described as unknown-graph
discovery. Valid GKSL projection does not ensure small recovery error. The
gapped structure plot is a separate support-free experiment; oracle gap and
amplification information and empirical degree-one regression do not establish
the theorem's uniform PTM-error premise.

## Assemble the compact export from original data

`assembly_plan.toml` is the explicit source-to-destination map. All copied
tables and original sidecars are byte-identical, including their original
line endings. The exporter refuses to replace a differing frozen destination.

```sh
julia --startup-file=no scripts/assemble_publication_data.jl /path/to/original-acquisition-export
```

The source directory must contain the three declared `runs/...` directories.
It can be an original acquisition
checkout or an external archive export. The public compact checkout need not
contain those source files or raw runs. The source map intentionally retains
historical run paths. Reassembly is an archivist operation, not a prerequisite for
plotting. Never regenerate a changed simulation into these frozen tables.

The compact export retains the final per-replicate n16/n9 coefficient tables,
run manifests, exact input configs, analysis metadata, and the gapped threshold
sweep. It omits raw chunks, accumulator caches, large final coordinate dumps,
and optional post-hoc pooled projections. Original metadata may contain hashes
of those omitted artifacts; this verifier does not claim to verify them.

### Historical estimator inventory

`estimator_reference_manifest.toml` preserves the original inventory metadata
whose checksum was recorded when the improved estimates were computed. It
contains no measurements or numerical result tables. The active data manifest
contains only the three selected campaigns. Verification accepts the old
inventory hash only after checking that every retained file record is exactly
the same as its historical record, in addition to checking the actual files.
Thus removing unrelated ring data does not rewrite the estimator provenance.

The archival replay driver also uses this historical reference anchor. Source
edits still change its strict checkpoint contract: old checkpoints are not
silently relabelled as results of newer code. Use the frozen compact bundle
for exact figure reproduction, or a fresh output directory for a new replay.
Historical verification receipts describe the inventory at their recorded
date; current tests verify 29 reference files, three reference SVGs, and seven
improved/comparison SVGs.

## Acquisition and resource scope

| Experiment | Qubits | Replicates | Total acquired channel uses |
| --- | ---: | ---: | ---: |
| Known-family grid | 16 | 8 | 1,835,016 |
| Known-family cloud grid | 9 | 6 | 44,040,198 |
| Gapped structure grid | 9 | 6 | 11,010,054 |

`assembly_plan.toml` records resource metadata and its uncertainty per
experiment. The n16 historical handoff estimated about 26 hours from a short
19.7-shot/s Apple M1 pilot with six threads, with a conservative allocation of
8 GB RAM and 5 GB free disk. This is not a measured full-run duration or peak
memory. Other complete wall-time/peak-memory measurements are unavailable in
these exports. The cloud directory's `20h` name is not a verified runtime.
The figure-only workflow operates on a compact table bundle and does not have
the resource requirements of raw acquisition.

For Bash users:

```sh
bash scripts/reproduce_publication_data.sh verify
bash scripts/reproduce_publication_data.sh smoke
bash scripts/reproduce_publication_data.sh full config/grid_k2_n16.toml
```

`verify` checks frozen artifacts only. `smoke` runs the normal production
init/simulate/verify/analyze stages with `config/large_k2_smoke.toml` (50 channel
uses). `full` requires an explicit config and can take many hours or longer;
it starts/resumes a current-code run, not a recreation of a historical source
environment. Both acquisition modes require installed scientific dependencies
and the normal clean, committed checkout; no provenance check is bypassed.
Structure discovery additionally needs the structure-analysis driver after
acquisition. Frozen production manifests require their recorded source and
Julia version for strict historical replay.

## Known provenance gaps

- Production provenance refers to historical commits and Julia 1.12.6; copying
  the tables does not make a newer checkout that historical environment. These
  hashes identify private development revisions, not commits available in the
  public first-commit history. Strict continuation of an old acquisition needs
  its separately retained source checkout and raw archive. Figure regeneration
  and new simulations do not need that history.
- Raw data are not included, so a fresh public clone can reproduce figures
  and check exported metadata without independently regenerating every shadow.
