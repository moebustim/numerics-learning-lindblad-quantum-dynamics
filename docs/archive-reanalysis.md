# Reanalysing saved measurements

`scripts/reanalyze_learning_methods.jl` reads the immutable HDF5 measurement
archives and reruns the learning stages. It never simulates trajectories or
writes into `runs/`. Edit `config/archive_comparison.toml` to declare the
comparison before looking at its results.

Raw measurement archives are excluded from Git. This replay requires local
`runs/` directories produced by the production workflow, including their
manifests, HDF5 chunks, and checksum sidecars. Compact publication tables alone
cannot supply the identity control. The small public example remains the
starting point for a fresh clone without those archives.

Start with one small prefix to measure compilation, runtime, and memory:

```sh
julia --project=. -t 2 scripts/reanalyze_learning_methods.jl --campaign=sparse_n9 --replicates=1 --prefixes=512
```

Run the final budget on every acquisition (the default primary comparison):

```sh
julia --project=. -t 2 scripts/reanalyze_learning_methods.jl --campaign=sparse_n9
julia --project=. -t 2 scripts/reanalyze_learning_methods.jl --campaign=cloud_n9
julia --project=. -t 2 scripts/reanalyze_learning_methods.jl --campaign=grid_n16
```

Use `--dry-run` to validate settings without writing output. `--prefixes` and
`--replicates` restrict the work; `--methods` selects named methods. Run only
one large physical projection at a time on a machine with limited RAM.
`--accumulate-only` verifies the raw measurements and creates histogram
checkpoints without running the physical fits. Omit it on the next invocation
to continue directly from those checkpoints.

## What is compared

| Method | Input assumptions and reconstruction |
| --- | --- |
| `historical_full` | Full local family; raw disjoint MoM, historical inversion and historical local-PSD projection. |
| `paper_mom` | Full local family; identity control, disjoint MoM, threshold local sums before inversion, sitewise physical fit. |
| `comparison_mean` | Same reconstruction as `paper_mom`, using ordinary means. |
| `comparison_refined` | Ordinary means followed by the constrained weighted-PTM refinement. |
| `historical_family` | Original supplied graph and operator family, where used by the archived campaign. This is a separate, easier inference task. |

All methods at one prefix use identical settings and outcomes. Full-family
errors include nuisance coefficients; no true support is supplied to those
learners. The original grid-family replay is checked against the archived
summary wherever the prefix was originally analysed. The sparse structure
campaign additionally reports the historical guarded support diagnostics.

The initial comparison fixes the marginal allowance at `0.02`, inherited from
the earlier one-qubit comparison. This is an illustrative, uncertified value,
not a fitted bound or a guarantee at every sample size. The support diagnostic
uses the archived cutoff `0.115` for the sparse campaign and `0.04` for the
nine-qubit cloud campaign. The latter cutoff is transferred to sixteen qubits
before evaluating its full-family results. These cutoffs are separate from
the new local-sum threshold `2 * 0.02`.
Support at the numerical-zero cutoff is reported separately before physical
fitting; the new workflows have already thresholded local sums at this stage.

## Reproducibility and restart

Each campaign output has a contract recording acquisition hashes, analysis
settings, and implementation checksums. Changing the numerical sources or
settings requires a new output directory. Completed method results are not
recomputed. Per-prefix accumulator snapshots allow interrupted analysis
to resume without rereading the original measurements. An unfinished physical
optimization restarts from the beginning; solver iterates are not checkpointed.
Input HDF5 chunks and
accumulator files have integrity checks; the original measurements remain
the source of truth.

Each method writes a result TOML and a coordinate TSV. The result records
sitewise coefficient error, maximum canonical error, physical-parameter error,
support precision/recall, physicality, solver diagnostics, elapsed time, and
process peak resident memory. `physical_recovery_linf` is the maximum of the
canonical and physical-parameter errors. Learning runtime covers derivative
fitting, inversion, and projection, excluding shared trace construction,
one-time campaign preparation, and archive reading. Reading time is recorded
separately. Runtime includes compilation;
`compilation_seconds` identifies its measured contribution. Peak resident
memory is the process high-water mark, not a method-isolated allocation.

The replay prepares model components and the declared family query plan once
per campaign. It shares the histogram transform across the three estimators at
each checkpoint. Known-family reconstruction fits only that plan's required
PTM queries; unknown-structure and full-family methods retain all local queries.
The estimator definitions, disjoint groups, thresholds and projection rules
are unchanged. Compare setup and reading costs as well as learning timings
when measuring total runtime.

Independent acquisitions are the statistical replicates. Prefixes within one
acquisition are nested and correlated. Method differences must be paired by
campaign, acquisition, and measurement budget. A single-acquisition pilot
does not provide an empirical SEM. Pooling acquisitions is a different
estimator and must use the combined channel-use budget.

Regenerate aggregate and paired tables with
`julia --project=. scripts/summarize_archive_comparison.jl`.
The [summary guide](archive_comparison_summary.md) describes completeness,
per-metric finite sample counts, failures, and the meaning of paired gains.

The full-family physical cone contains every region of the declared locality.
Restricting it to a known graph to reduce cost would change the task and is
not an implementation optimization. Exact histogram accumulation and exact
Pauli-algebra simplifications may accelerate replay without changing the
estimator or its feasible set.

## Relearn every checkpoint for the earlier package curves

`scripts/reanalyze_estimator_curves.jl` reuses the same three raw archives at
their original checkpoint budgets. It computes historical MoM, controlled
MoM, and controlled means for 110 acquisition/checkpoint combinations. The
coefficient campaigns retain their supplied graph, operator family, inverse,
and analytic family projection. The sparse structure campaign uses full
local inversion and evaluates support before physical projection. These
curves therefore preserve the inference tasks of the historical figures;
they are separate from the full-family physical-fit comparison above.

```sh
julia +1.12.6 --project=. --startup-file=no -t 1 --heap-size-hint=900M scripts/reanalyze_estimator_curves.jl
julia +1.12.6 --project=. --startup-file=no -t 1 --heap-size-hint=900M scripts/reanalyze_estimator_curves.jl --publish-only
julia --startup-file=no plotter.jl --improved
```

The first command writes restartable histogram snapshots and results under
`reproduced/estimator_curves_2026-11-05/`. It checks historical parity at every
checkpoint and independently checks final values against the earlier replay.
This archival verification also needs the earlier local
`archive_comparison_2026-11-05/sparse_n9/raw_diagnostics.toml` and the
`family_estimator_ablation.toml` files for `cloud_n9` and `grid_n16`, all under
`reproduced/`. Their hashes are retained in the new provenance; these local
cross-check inputs are not needed to regenerate figures from the compact bundle.
`--publish-only` requires all 330 result rows, then copies only four compact
table/metadata files into `reproducibility/data/improved_learning/`. A differing
existing public bundle is rejected. No network publication or Git operation
is performed.

Use `--campaign=sparse_n9 --replicates=1 --prefixes=512 --output=PATH` for a
separate resource pilot; only original increasing checkpoint lists are
accepted. Snapshot and result hashes are checked on restart. The heap hint
encourages earlier garbage collection and is not a hard memory limit.

The [figure guide](../reproducibility/README.md#improved-estimator-figures)
describes the SVGs, uncertainty conventions, and optional coloured vector PDF export.
