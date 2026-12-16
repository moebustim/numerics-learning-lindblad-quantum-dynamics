# Public GitHub publication checklist

For the current manuscript, first follow the [figure and simulation checks](testing.md#manuscript-checks)
in the exported folder. Confirm it includes `reproducibility/data/numerics/`,
`requirements.txt`, `figure-pdf.sha256` and the three `figures/robustness/` PDFs.
Check Table 1 against [the metrics](../README.md#result-tables).

The older checklist below covers the separate package examples and the
optional procedure for starting a new repository without private history.

## What is included

| Requirement | Implemented | Remaining release action |
| --- | --- | --- |
| Scientific scope | Two themes: sparse nine-qubit structure learning and known-family nine-/sixteen-qubit coefficient convergence; explicit empirical limitations. | Review the numerical section and captions with the authors. |
| Installation | Julia 1.12 compatibility; Julia 1.12.6 Manifest; dependency and installation instructions. | Instantiate on the final release machine. |
| Starting points | Separate editable three-qubit structure and two-qubit convergence workflows. | Run either example while following the walkthrough. |
| Production | Selected campaign catalog, init/simulate/verify/analyze/plot driver, Slurm shards, restart and resource instructions. | Choose actual cluster resources after a throughput pilot. |
| Reproducibility | Compact selected results, exact figure regeneration, configurations/seeds, checksums, and a separate fresh-run route. | Preserve selected raw measurements outside the public source package if distributing them. |
| Tests and CI | Mathematical/numerical tests, two sampled examples, fresh-run/restart tests, artifact verification, export checks, and formatting. | Require hosted CI to pass on the first public commit. |
| Hygiene | Explicit source-export allowlist; no raw runs, caches, credentials or private Git history. | Inspect the export inventory and initial staged files. |
| Metadata | Apache-2.0, software author order Daniel Stilck França then Tim Möbus, separate paper citation. | Verify the URL in `CITATION.cff`. |
| Release | Local verification and a clean source export. | Tag the reviewed public commit after CI passes. |

The retained package example data cover the three selected production
campaigns. Optional model configurations and their generator code remain
available; removed pilot/ring/deep-run data are not needed by the tests or
paper figure workflow. All relevant library routines, including the optional
full-family sitewise physical reconstruction and PTM comparison, remain.

## First public commit

Prepare a clean source folder from the current working files:

```sh
julia --startup-file=no dev/prepare_public_release.jl --dry-run
julia --startup-file=no dev/prepare_public_release.jl --output=reproduced/public_release/source
```

The destination must be new or empty. The exporter checks paths, sizes,
credential patterns and every copied hash. It writes
`reproduced/public_release/source.manifest.toml` beside the source folder.
That receipt is not itself part of the initial source tree.

After later source changes, create another export with a new output name, such
as `reproduced/public_release/source_optimized`. Copy the newest verified export;
an older export is a snapshot and does not update automatically.

**Copy the contents of the exported `source/` folder into the new empty
repository folder**, including its hidden `.github/`, `.gitignore`,
`.gitattributes`, and `.JuliaFormatter.toml`. Do not copy the whole
development directory: that would carry its private `.git/`, raw measurements,
archives and temporary results.

Check the clean export before making a commit:

```sh
julia --startup-file=no scripts/verify_publication_artifacts.jl
julia --project=. -e "using Pkg; Pkg.instantiate(); Pkg.test()"
julia --project=. scripts/run_small_structure_example.jl
julia --project=. scripts/run_small_convergence_example.jl
```

These commands work without Git history. Production initialization requires a
clean first commit so its new manifests have a concrete source identity.
Historical source hashes in the frozen data are provenance, not commits that
must exist in the public repository, and must not be replaced with the new hash.

Verify the `repository-code` URL in `CITATION.cff`, then initialize and
inspect the first commit:

```sh
git init -b main
git add .
git update-index --chmod=+x scripts/cluster/run_paper_slurm.sh
git update-index --chmod=+x scripts/cluster/run_grid_slurm.sh
git update-index --chmod=+x scripts/cluster/run_ring_slurm.sh
git update-index --chmod=+x scripts/reproduce_publication_data.sh
git update-index --chmod=+x scripts/run_n16_with_progress.sh
git update-index --chmod=+x scripts/run_n9_structure_with_progress.sh
git diff --cached --check
git diff --cached --stat
git status --short
git commit -m "Initial public source release (v1.0.0)"
git status --short
```

The final status should be empty. Shell executable flags are set explicitly
because Windows folder copying may not preserve them.

Create the new public GitHub repository without another generated README,
license or gitignore, upload that initial commit, and require the configured
`manuscript-figures`, `numerical-tests`, `public-workflows`, and `julia-style` jobs to pass.
Local checks do not imply that hosted CI has run. After review, ensure
`Project.toml` and `CITATION.cff` both declare 1.0.0, then create the release tag:

```sh
git tag -a v1.0.0 -m "LearningLindbladian 1.0.0"
```

## Relationship to the earlier public project

The reference is `numerics-learning-time-dependent-quantum-dynamics`, whose
local checkout matched public GitHub commit
`1e2b2435d8e0488953d1952e1d3246131387da85` when checked on 6 November 2026.

Both repositories offer compact frozen inputs plus a root plotter, editable
short workflows, separate production drivers, reusable `src/` functions,
pinned environments and citation/license metadata. Here the two small drivers
correspond directly to the paper's two numerical themes. The additional
`config/`, `test/` and `dev/` directories have distinct roles; HDF5 chunks
and TOML provenance support the cluster restart requirements.

Both projects use Python for publication PDFs. The package SVG route
uses only Julia standard libraries. Exact output formats and numerical kernels
need not be identical for the projects to share a clear reading pattern.
See the [style mapping](code-style.md) and [hands-on walkthrough](walkthrough.md).
