# Production acquisition, analysis, and restart

Run commands from the repository root with Julia 1.12.6. For Figs. 1–4,
Table 1 and the robustness plots, follow the [manuscript cluster commands](../README.md#rerun-the-manuscript-campaigns).
The two `run_all.jl` lists support restart by size and replicate. Interrupted
units run again. The separate Fig. 4 driver defaults to three concurrent
solver processes and a 1,800-second limit per solve. Inspect solver statuses
before interpreting errors.

## Earlier package campaigns

The HDF5 acquisition, Slurm wrapper and restart instructions below apply
to the larger counterparts of the [editable examples](walkthrough.md).

`config/paper_campaigns.toml` selects exactly these completed models:

| Class / campaign | Configuration | Replicates | Shots per positive time | Total channel uses |
| --- | --- | ---: | ---: | ---: |
| Structure / `sparse_n9` | `grid_k2_structure_n9_gapped.toml` | 6 | 262,144 | 11,010,054 |
| Convergence / `cloud_n9` | `grid_k2_cloud_n9_20h.toml` | 6 | 1,048,576 | 44,040,198 |
| Convergence / `grid_n16` | `grid_k2_n16.toml` | 8 | 32,768 | 1,835,016 |

All have eight time points, seven disjoint MoM groups, and degree-one time
regression. The total production acquisition is 56,885,268 channel uses.
The filename `20h` is a label, not a verified execution time.

From a **clean committed checkout**, initialize, simulate, verify, analyze,
and plot one class:

```sh
julia --project=. scripts/run_paper_experiments.jl init --class=structure
julia --project=. -t 6 scripts/run_paper_experiments.jl simulate --class=structure
julia --project=. scripts/run_paper_experiments.jl verify --class=structure
julia --project=. -t 1 scripts/run_paper_experiments.jl analyze --class=structure
julia --project=. scripts/run_paper_experiments.jl plot --class=structure
```

Use `--class=convergence`, `--class=all`, or one
`--campaign=sparse_n9|cloud_n9|grid_n16`. Class and campaign selectors are
mutually exclusive. An optional study path follows the mode. Initialization
prints the planned acquisition; the simulation command starts that large job.
Edit a configuration before initialization, using a fresh `run.directory`
when its model, seed or acquisition settings change.

The new driver delegates acquisition to the existing production implementation.
Its analysis streams the saved settings/outcomes through the same historical
MoM, controlled MoM, and controlled-mean estimators as the package SVGs. It retains
full candidates for structure and the supplied-family inverse/projection for
coefficient convergence. It needs no private historical diagnostic files.

At each checkpoint the three estimators share one histogram transform. Model
components and supplied-family query plans are prepared once per campaign;
only the already-required family queries enter coefficient regression.
Structure learning still fits every local candidate. These reuse steps do not
change shot groups, thresholds, analytic constraints or physical projection.

## Outputs and plotting

Raw immutable chunks and frozen acquisition metadata go under the configured
`runs/` directory. New learning results go under
`reproduced/paper_campaigns/structure/`, `convergence/`, `all/`, or the
selected campaign name. Each selection has a separate analysis contract.

The analysis writes `per_replicate.tsv`, `aggregate.tsv`, provenance,
copied acquisition manifests/configurations, checksums and per-prefix
checkpoints. The plot stage writes SVGs and tables in its `figures/`
subdirectory using the root plotter. You can also call that plotter directly:

```sh
julia --startup-file=no plotter.jl --rerun=reproduced/paper_campaigns/structure
```

This separately labelled rerun leaves the compact package bundle unchanged.
The package SVGs use `julia plotter.jl` without reacquisition.
A seeded rerun repeats the scientific workflow with recorded current
provenance; it does not assert bitwise identity with an old distributed run.

The selected wrapper confines acquisitions to repository-local `runs/` or
`reproduced/` and analysis to `reproduced/`. For cluster scratch storage,
put the checkout on the intended filesystem. The lower-level driver remains
available for other configured layouts.

## Cluster sharding

Initialize each selected campaign once, then assign disjoint replicate
ranges or time/chunk shards. For example:

```sh
julia --project=. -t 6 scripts/run_paper_experiments.jl simulate --campaign=cloud_n9 --replicate-start=1 --replicate-stop=1
```

The other shard options are `--time-id=N` and `--chunk-index=N`.
Verification and final analysis must cover every configured time and replicate;
never run concurrent analysis writers for one output directory.

The selected Slurm wrapper `scripts/cluster/run_paper_slurm.sh` maps its
20 tasks to the six structure, six cloud and eight sixteen-qubit acquisitions:

```sh
julia --project=. scripts/run_paper_experiments.jl init --class=all
mkdir -p reproduced/slurm
sbatch scripts/cluster/run_paper_slurm.sh
# After all array tasks finish:
julia --project=. scripts/run_paper_experiments.jl verify --class=all
julia --project=. -t 1 scripts/run_paper_experiments.jl analyze --class=all
julia --project=. scripts/run_paper_experiments.jl plot --class=all
```

Inspect CPU, memory, time limits and Julia availability for the actual cluster
before submission. The wrapper's requested resources are starting settings,
not measured guarantees.

## Restart and integrity

Stable `ShotKey(replicate,time_id,within_time_index)` values determine
settings and random streams independently of thread scheduling. Each HDF5
chunk has a SHA-256 sidecar. Repeating `simulate` validates and skips completed
chunks. Failed shots retain their original keys and diagnostic information.

An atomic per-chunk lock prevents overlapping workers. After interruption,
inspect that lock's `owner.toml` and confirm the process/job is gone before
removing only that stale lock. Do not clear all locks while jobs are running.

Reanalysis verifies the input model/design and raw chunks, then resumes
checksummed per-replicate/prefix results under a contract covering source,
settings, and the complete raw-file SHA-256 inventory.
An interrupted prefix can be resumed from a saved histogram; incomplete
in-memory work may be repeated. Changed estimator sources, settings, or raw files require
a new output directory. The existing data are not silently relabelled.

The package driver also creates an empty `<output>/analysis.lock` directory to
exclude concurrent analyses of the same output. A hard termination can leave
that directory behind. Confirm that the analysis process or cluster job has
ended before removing only that stale directory and rerunning `analyze`.
This is separate from the acquisition chunk locks and their `owner.toml` files.

## Windows and resource planning

The Julia commands work directly in PowerShell; Bash is needed only for shell
and Slurm wrappers. Before parallel acquisition:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
julia --project=. -t 4 scripts/run_paper_experiments.jl simulate --campaign=grid_n16
```

Trajectories use dense `2^n` statevectors with lazy local operators rather
than global density matrices. More Julia threads also require more ODE/state
workspace. Measure throughput and peak memory on a small shard before a full
allocation, and estimate storage from its actual chunk files.

A historical n16 Apple M1 pilot measured about 19.7 shots/s with six threads,
suggesting roughly 26 hours for its 1,835,016 channel uses. The old planning
allocation was 8 GB RAM and 5 GB disk; no complete-run timing or durable peak
memory log was retained. These are not portable performance promises.
The completed saved-shot curve replay peaked near 1.53 GB process RSS with
one Julia thread; its runtime depends strongly on storage and cache reuse.

## Public drivers and grid studies

`scripts/run_lindblad_experiment.jl MODE CONFIG` is the low-level
`init/simulate/verify/analyze` interface. Its historical `analyze` mode is
separate from the three-estimator replay. Use `run_paper_experiments.jl analyze`
for the package figures.

Optional ring presets, pilot size studies, and the deeper n16 configuration
remain in `config/`, but their old data are no longer retained as publication
examples. The historical ring recipes record their exact parameters and
regeneration commands. `run_grid_study.jl` still supports its optional
three-size catalog; it is separate from the two package example classes.

The tiny `large_k2_smoke.toml` configuration checks chunked production
storage from a clean committed checkout. Its data are regenerated by tests.
For interactive numerical validation without Git initialization, use the two
small editable package examples.

## Provenance and historical runs

Initialization freezes the model, RNG/record schemas, settings, source commit
and hash, Julia version, Manifest and dependency versions. Resuming acquisition
requires that recorded environment. Never edit an old manifest or disable its
checks to make a new source tree appear compatible.

New analysis may read immutable old measurements after checking their model,
settings, manifests and chunks, while recording its own implementation
provenance. This does not authorize continuing acquisition with changed code.
The archival parity driver additionally needs historical diagnostics;
see [archive reanalysis](archive-reanalysis.md).

Raw completeness, physical validity and coefficient accuracy are distinct:
`verify` checks acquisition integrity; it does not guarantee low error.
The selected figures are empirical results and do not certify the theorem's
uniform statistical assumptions.
