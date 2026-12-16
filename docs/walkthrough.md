# Read, run, and change the examples yourself

For the current manuscript see the [short Scale tests](testing.md#manuscript-checks)
and [Python figures](../README.md#reproduce-the-manuscript-figures).
This walkthrough covers the two earlier package examples.

There are two starting points. Choose **structure learning** to inspect which
canonical interactions are selected without supplying the true graph. Choose
**coefficient convergence** to inspect estimation errors when the graph and
operator family are supplied. Their larger counterparts are the sparse
nine-qubit campaign and the known-family nine-/sixteen-qubit campaigns.

The small defaults check the complete workflow. They do not reproduce the
accuracy of the large campaigns. You can check the package SVGs immediately
from compact frozen tables, independently of these small simulations.

## 1. Open the project and prepare Julia

Open PowerShell in the folder containing `Project.toml` and `Manifest.toml`.
With Juliaup installed, run:

```powershell
juliaup add 1.12.6
julia +1.12.6 --version
julia +1.12.6 --project=. --startup-file=no -e "using Pkg; Pkg.instantiate()"
```

The same Julia commands work in Bash. If Julia 1.12.6 is installed directly,
use its executable instead of `julia +1.12.6`. Instantiation loads the recorded
dependency versions; avoid `Pkg.update()` when reproducing this environment.
Expect extra time for the first package compilation.

## 2. Rebuild the earlier package SVGs without simulating

```powershell
julia +1.12.6 --startup-file=no scripts/verify_publication_artifacts.jl
julia +1.12.6 --startup-file=no plotter.jl reproduced/manual_paper_figures
```

Open the SVGs in `reproduced/manual_paper_figures/` in a browser. The default
plotter builds the selected improved-estimator figures; `--reference` selects
the three corresponding historical baseline figures. These commands use only
Julia's standard libraries and the retained compact data. They do not acquire
measurements or test whether a new simulation reaches the same accuracy.

## 3. Read and run each short example

Start with the `MODEL_SETTINGS` and `ExampleConfig` near the top of:

- [`run_small_structure_example.jl`](../scripts/run_small_structure_example.jl):
  three qubits, onsite fields/damping, and a single present bond. All two-local
  candidates are queried, including absent bonds.
- [`run_small_convergence_example.jl`](../scripts/run_small_convergence_example.jl):
  two qubits, heterogeneous fields, a ZZ coupling, bond dephasing, and onsite
  damping. The graph and operator family are known to the reconstruction.

First print the settings without writing outputs:

```powershell
julia +1.12.6 --project=. --startup-file=no scripts/run_small_structure_example.jl --help
julia +1.12.6 --project=. --startup-file=no scripts/run_small_structure_example.jl --dry-run
julia +1.12.6 --project=. --startup-file=no scripts/run_small_convergence_example.jl --dry-run
```

Then run the examples serially while reading their code:

```powershell
julia +1.12.6 --project=. --startup-file=no scripts/run_small_structure_example.jl --serial
julia +1.12.6 --project=. --startup-file=no scripts/run_small_convergence_example.jl --serial
```

Both use the nested budgets 32, 128, and 512 shots per positive time, four
positive times, and one zero-time shot. Each therefore acquires 2,049 channel
uses once, then learns both controlled MoM and controlled means on the same
prefixes. They do not simulate separate data for each estimator or checkpoint.

For parallel sampling, add `-t 2` before the script filename and omit
`--serial`. The recorded seeds and logical shot identities make thread
scheduling independent of the random streams.

The default directories are:

| Output | Structure example | Convergence example |
| --- | --- | --- |
| Picture | `reproduced/small_structure/structure.svg` | `reproduced/small_convergence/convergence.svg` |
| Per-acquisition measurements of performance | `per_replicate.tsv` | `per_replicate.tsv` |
| Mean and SEM at each budget | `aggregate.tsv` | `aggregate.tsv` |
| Final coordinate estimates | `replicate_1_controlled_*_support.tsv` | `replicate_1_controlled_*_coefficients.tsv` |
| Model, seeds, design, versions, source checksums | `metadata.toml` | `metadata.toml` |

The filenames below the first row are relative to the corresponding example
directory. Open TSV files in a text editor or spreadsheet application. `NA`
for SEM means only one independent acquisition was run. The examples' SVGs
show the replicate means; uncertainties are recorded in the aggregate table
when multiple acquisitions are requested.

Rerunning an example at its default output replaces that example's generated
tables and picture. Use a distinct `--output` when comparing your own changes:

```powershell
julia +1.12.6 --project=. --startup-file=no -t 2 scripts/run_small_structure_example.jl --shots=2048 --replicates=3 --output=reproduced/my_structure_trial
julia +1.12.6 --project=. --startup-file=no -t 2 scripts/run_small_convergence_example.jl --shots=2048 --replicates=3 --output=reproduced/my_convergence_trial
```

These larger trial commands are suggested experiments, not an accuracy
guarantee. Increasing the budget changes the automatically chosen nested
prefixes. Increasing independent replicates supplies information about
variation between acquisitions; it does not make one acquisition less noisy.

## 4. Inspect the stages interactively

Start a fresh Julia REPL from the repository root:

```powershell
julia +1.12.6 --project=. --startup-file=no -t 2
```

The following blocks are Julia code, entered at the `julia>` prompt. Include
each driver once per session. Its execution guard prevents a simulation from
starting merely because you include it.
After editing a driver, start a new Julia session before including it again.

```julia
using LearningLindbladian
include("scripts/run_small_structure_example.jl")
const S = SmallStructureExample

config = S.ExampleConfig(
    shots=128,
    threaded=false,
    output="reproduced/manual_structure",
)
result = S.run_example(config)
result.rows
result.summary
```

Read `run_example` alongside that call. It constructs the physical model,
chooses times, simulates the largest shot dataset, reuses prefixes, reconstructs
each estimate, scores it against truth, and writes outputs.

Inspect the saved measurements:

```julia
result.dataset.design.times
result.dataset.design.shots_per_time
length(result.dataset.records)
first(result.dataset.records)
```

Each record contains preparation axes/signs, measurement axes/outcomes, and
logical shot identity. `result.dataset.model` is the simulated model; the
controlled estimator does not use its unknown coefficients.

Repeat the structure-learning stages explicitly on those same measurements:

```julia
prefix = S.Helpers.prefix_dataset(result.dataset, 128)
traces = estimate_controlled_ptm_time_traces(
    prefix, 2;
    aggregation=:mom,
    groups=7,
    identity_control=true,
    exact_zero=true,
    trace_preservation=true,
    threaded=false,
)
derivatives = estimate_ptm_derivatives(traces; degree=1, exact_intercept=true)
estimate = recover_thresholded_coefficients(
    derivatives;
    marginal_error=S.MARGINAL_ERROR,
)
selected = Dict(
    pair => value for (pair, value) in threshold_structure(estimate, S.SUPPORT_CUTOFF)
    if pair != (PauliWord(), PauliWord())
)
length(selected)
estimate.hamiltonian
estimate.dissipative
```

The two thresholds have different jobs. `MARGINAL_ERROR=0.02` controls local-sum
thresholding before inversion. `SUPPORT_CUTOFF=0.115` selects final canonical
chi entries after inversion. The identity coordinate is excluded from support
scoring. These settings are exploratory choices, not automatically estimated
confidence bounds. Change `aggregation=:mom` to `:mean` to compare the same
measurements without changing acquisition.

Now inspect the other direction in the same session:

```julia
include("scripts/run_small_convergence_example.jl")
const C = SmallConvergenceExample
cconfig = C.ExampleConfig(
    shots=128,
    threaded=false,
    output="reproduced/manual_convergence",
)
cresult = C.run_example(cconfig)
cresult.rows
cresult.plan.support_origin
cresult.result.raw.hamiltonian
cresult.result.projected.hamiltonian
cresult.result.projected.damping
cresult.result.projected.dephasing
```

`family_plan` declares allowed operator coordinates from the graph and family,
without selecting them using the simulated coefficient values. `learn_family`
fits controlled PTM traces, performs supplied-support inversion, and applies
`project_to_model_family`. Projection fits nonnegative damping/dephasing rates;
it does not imply a small error. The plotted maximum error includes each
physical parameter and all canonical nuisance coordinates.

The returned `estimate` or `result` field is the final controlled-mean estimate
for the last acquisition. `rows` contains both estimators and every prefix;
the final tables retain coordinate estimates for each method and acquisition.

## 5. Change one thing at a time

For execution settings, construct another configuration or replace fields:

```julia
larger = S.Helpers.replace_config(
    config;
    shots=512,
    seed=20261108,
    output="reproduced/manual_structure_second_seed",
)
larger_result = S.run_example(larger)
```

For model settings, copy the dictionary before editing it:

```julia
changed_model = deepcopy(S.MODEL_SETTINGS)
changed_model["field"] = 0.25
changed_result = S.run_example(
    S.ExampleConfig(shots=128, threaded=false, output="reproduced/manual_changed_field");
    model_settings=changed_model,
)
```

The driver derives synthetic truth from the edited model, so the scoring stays
consistent. It rejects a model whose computed strength bound exceeds
`ALPHA_BAR`; inspect that bound and the time horizon before changing the
constant. Increasing locality or removing the supplied family can change the
number of queries and computational cost substantially.

## 6. Follow the functions into the library

| Stage | Read first | What to inspect |
| --- | --- | --- |
| Model and reference parameters | `build_model`, `model_components` in `scripts/common_lindblad_experiments.jl` | Independent fields, bonds, rates, and strength bound |
| Local operators | `src/operators.jl` | `PauliWord`, `PauliTerm`, `LocalJump`, `LocalLindbladian` |
| Measurement design and simulation | `src/shadows.jl`, then `src/quantumoptics_backend.jl` | `ProcessShadowDesign`, `simulate_process_shadows`, record identities, trajectory tolerances |
| Nested budget selection | `prefix_dataset` in `scripts/common_small_paper_examples.jl` | Reuse of the original records at each time |
| Controlled traces | `estimate_controlled_ptm_time_traces` in `src/paper_estimators.jl` | Identity control, disjoint MoM groups, ordinary means, analytic zero time |
| Endpoint derivatives | `estimate_ptm_derivatives` in `src/learning.jl` | Empirical degree-one regression and exact intercept |
| Unknown-support recovery | `recover_thresholded_coefficients` in `src/paper_estimators.jl` | Local sums thresholded before the full local inverse |
| Supplied-family recovery | `supplied_support_plan`, `recover_supplied_support_coefficients` in `src/streaming.jl` | Declared prior information and restricted inversion |
| Family physical fit | `project_to_model_family` in `scripts/common_lindblad_experiments.jl` | Independent per-site/per-bond nonnegative rates |
| Scores and outputs | The small drivers, shared helpers, `reproducibility/figures.jl` | Truth used for scoring, aggregate semantics, metadata, SVG rendering |

The selected structure experiment stops before physical projection. The more
general `learn_lindbladian_paper` and `learn_lindbladian_comparison` functions
in `src/workflows.jl` additionally use the sitewise physical fit; they are a
separate comparison and are not the coefficient branch used in these figures.

## 7. Check your changes

```powershell
julia +1.12.6 --project=. --startup-file=no -t 2 test/small_paper_examples.jl
julia +1.12.6 --project=. --startup-file=no -t 2 -e "using Pkg; Pkg.test()"
julia +1.12.6 --startup-file=no scripts/verify_publication_artifacts.jl
```

The focused test first checks the small models against independently constructed
exact dense generators, where exact recovery is expected. It then executes
tiny sampled workflows and checks their outputs and reproducibility. The
sampled tests do not demand a decreasing error curve or perfect support at low
shot counts. See [testing](testing.md) for additional focused tests and the
difference between statistical errors and failed assertions.

Run these commands again from a fresh public export before making its first
release. The small examples and compact figure verification do not depend on
the old private Git history. For full cluster acquisition and the three package
campaign configurations, continue with [production](production.md) and
[reproducibility](../reproducibility/README.md).
