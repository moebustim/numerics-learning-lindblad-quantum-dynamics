# Testing the numerical code

Run commands from the repository root, where `Project.toml` is located. The
[hands-on walkthrough](walkthrough.md) explains how to inspect intermediate
results and edit the two small examples yourself.

## Use the recorded environment

Julia 1.12.6 matches the committed manifest and the selected production
acquisitions. The declared compatibility range is Julia 1.12. With Juliaup
installed, these commands work in Windows PowerShell as well as Bash:

```sh
juliaup add 1.12.6
julia +1.12.6 --version
julia +1.12.6 --project=. --startup-file=no -e "using Pkg; Pkg.instantiate()"
```

If you use a standalone Julia 1.12.6 installation, replace `julia +1.12.6`
with that executable. Do not run `Pkg.update()` to reproduce the committed
environment. The first installation and package compilation can take much
longer than subsequent numerical runs.

## Manuscript checks

After [Python installation](../README.md#reproduce-the-manuscript-figures),
`python test/numerics_figures.py` verifies the data and renders all seven plots
in a temporary directory. For a short simulation run the [three Scale tests](../README.md#test-the-code).
`scale_engine.jl` compares the sampler with dense dynamics and QuantumOptics.
`scale_learner.jl` checks recovery, nested samples and small cubic-graph runs
with restart. `scale_round2.jl` checks chains and grid diagnostics. All three
are included in `test/runtests.jl`.

## Earlier package examples and full Julia suite

| Check | Command | What passing establishes |
| --- | --- | --- |
| Package tables and SVGs | `julia +1.12.6 --startup-file=no scripts/verify_publication_artifacts.jl` | The retained compact tables, provenance links, aggregates, and figure bytes agree. No trajectories are simulated. |
| Two short scientific workflows | `julia +1.12.6 --project=. --startup-file=no -t 2 test/small_paper_examples.jl` | Independent exact-generator checks, followed by tiny sampled structure and coefficient workflows, complete correctly. |
| Full numerical suite | `julia +1.12.6 --project=. --startup-file=no -t 2 -e "using Pkg; Pkg.test()"` | The package's mathematical, acquisition, storage, reconstruction, and workflow regressions pass in the test environment. |

The two small examples also run directly, producing files you can inspect:

```sh
julia +1.12.6 --project=. --startup-file=no scripts/run_small_structure_example.jl --dry-run
julia +1.12.6 --project=. --startup-file=no scripts/run_small_convergence_example.jl --dry-run
julia +1.12.6 --project=. --startup-file=no scripts/run_small_structure_example.jl --serial
julia +1.12.6 --project=. --startup-file=no scripts/run_small_convergence_example.jl --serial
```

Their default output directories are `reproduced/small_structure/` and
`reproduced/small_convergence/`. A test invocation uses temporary directories
and does not replace those manual outputs. The defaults are short execution
checks: 512 shots per positive time, five times, one acquisition, and 2,049
total channel uses per example. A successful run can still have many false
positives or a large coefficient error.

## Run focused tests while reading one part of the code

These files can be executed separately:

```sh
julia +1.12.6 --project=. --startup-file=no test/paper_estimators.jl
julia +1.12.6 --project=. --startup-file=no test/streaming_workflows.jl
julia +1.12.6 --project=. --startup-file=no test/archive_comparison.jl
julia +1.12.6 --project=. --startup-file=no test/learning_workflows.jl
julia +1.12.6 --project=. --startup-file=no test/estimator_curves.jl
julia +1.12.6 --startup-file=no test/publication_artifacts.jl
julia +1.12.6 --startup-file=no test/improved_figures.jl
```

They cover, respectively, controlled shadows and local thresholding;
streamed versus in-memory estimates and shared histogram transforms;
cached supplied-family reconstruction and query selection;
the optional general physical workflows;
curve summaries and historical-parity rejection; retained reference artifacts;
and improved-estimator plotting, including rejected corrupt inputs.

For the production wrapper and clean source export, run:

```sh
julia +1.12.6 --project=. --startup-file=no test/paper_experiments.jl
julia +1.12.6 --startup-file=no test/public_release.jl
```

The first performs genuine tiny acquisitions, saved-shot learning, plotting,
restart and corruption checks; it does not run the large paper campaigns.
The second checks the exported file selection, hashes, and destination guards.
Both are separate CI checks in addition to the full package suite.

Some test files are included by `test/runtests.jl` and rely on its imports.
For example, run the sitewise projection checks in a Julia session with:

```julia
using Test, LinearAlgebra, LearningLindbladian
include("test/sitewise_projection.jl")
```

Restart Julia before including the entire suite again; repeatedly including
files defining test types or modules is not the normal test workflow. A new
command-line invocation starts a fresh Julia process.

## What the assertions check

The small-example tests use an independent dense Lindblad action to construct
exact PTM derivatives. They require correct sparse canonical support, no false
positives or negatives, coefficient errors below numerical tolerance, and
nonnegative family-projected rates. The sampled checks then verify finite
results, exact channel-use counts, nested prefix membership, reproducible shot
records, saved metadata, valid output files, and command-line validation.

The full suite additionally checks Pauli phases, dense-to-local operator
conversion, unitary and decay benchmarks, shadow normalization, endpoint
derivatives, Fierz inversion, local PSD and sitewise projections, trace budgets,
supplied-support reconstruction, seeded chunked acquisition, corrupt-chunk
rejection, and streaming consistency. The optional PTM refinement is checked
against an independent dense oracle and its acceptance criteria.

A scientific error and a failed assertion are different:

- **Scientific error:** an estimated coefficient differs from synthetic truth,
  or selected support contains false positives. This is expected at small shot
  budgets and is reported in the output tables.
- **Failed assertion or exception:** a mathematical identity, physicality
  condition, input contract, provenance check, or file-integrity requirement
  failed. Preserve the error and the configuration when investigating it.

Tests do not require every random error curve to decrease, a heuristic estimator
to beat MoM on every dataset, or the 0.05 target to be reached at a smoke-test
budget. SEM describes variation between independent acquisitions; nested
prefixes of one acquisition are not independent repetitions. Passing tests
does not certify the paper's finite-sample theorem assumptions.

## Formatting and a fresh public checkout

Formatting uses a separate development environment:

```sh
julia +1.12.6 --project=dev --startup-file=no -e "using Pkg; Pkg.instantiate()"
julia +1.12.6 --project=dev --startup-file=no dev/format.jl --check
```

The check is read-only. `--write` applies formatting and rejects changes to
parsed Julia syntax. It does not replace scientific review.

After making the clean public export, run the three checking levels above in
that new folder, then run both documented small examples. They do not need the
private raw archives or old Git history. The figure tests read the retained
compact data. Production acquisition has additional clean-commit provenance
requirements, described in [production](production.md); a small in-memory
example is deliberately usable before the new repository's first commit.

Check the exit status after each command (`$LASTEXITCODE` in PowerShell).
Zero means that command succeeded. CI runs the numerical and public-workflow
checks automatically; see `.github/workflows/ci.yml` for its exact jobs.
Recorded local release evidence is under `docs/verification/`.
