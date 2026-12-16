# Julia API and operator conventions

Run command-line examples from the repository root.

## Minimal example

```julia
using LearningLindbladian

# H = 0.35 X_1 X_3 on a noncontiguous edge.
h13 = PauliLocalOperator([1, 3], [
    PauliTerm(0.35, PauliWord([1, 3], "XX")),
])

# L = sigma^-_1 sigma^-_3
lower13 = PauliLocalOperator([1, 3], [
    PauliTerm( 0.25,   PauliWord([1, 3], "XX")),
    PauliTerm( 0.25im, PauliWord([1, 3], "XY")),
    PauliTerm( 0.25im, PauliWord([1, 3], "YX")),
    PauliTerm(-0.25,   PauliWord([1, 3], "YY")),
])

model = LocalLindbladian(
    3;
    hamiltonian=[h13],
    jumps=[LocalJump(lower13; rate=0.4)],
)

design = ProcessShadowDesign([0.0, 0.05, 0.1], 2_000)
data = simulate_process_shadows(
    model,
    design;
    seed=0x5eed,
    backend=QuantumOpticsBackend(reltol=1e-8, abstol=1e-10),
)

# Estimate 2^-n Tr[X_1 exp(t L)(X_3)] at the second time.
estimate_overlap(
    data,
    2,
    PauliWord([1], "X"),
    PauliWord([3], "X");
    groups=7,
)
```

See [`scripts/examples/general_graph_shadows.jl`](../scripts/examples/general_graph_shadows.jl)
for a runnable example.


## Paper-close and comparison workflows

Given an in-memory `ProcessShadowDataset`, run the new optional methods on the
same measurements:

```julia
settings = (alpha_bar=1.0, marginal_error=0.02, degree=1, groups=7)
paper = learn_lindbladian_paper(data, k; settings...)
comparison = learn_lindbladian_comparison(data, k; settings...)
mean_only = learn_lindbladian_comparison(data, k; settings..., refinement=:none)
```

These numerical settings are illustrative. Supply a valid strength bound and
choose the marginal-error allowance for the actual experiment. The functions
reject times beyond `1/(4*alpha_bar*k)`, require a zero-time design point and
enough positive-time observations, and never consult the dataset's model to
select coefficients. The full locality-`k` query set and physical cone are used.

Both methods execute the same stages:

1. Subtract the identity-channel conditional expectation from each shadow
   value and add the exact identity PTM entry. This uses the recorded settings,
   not the unknown model. Zero-time and trace-preserving entries are analytic.
2. Aggregate shots and fit endpoint derivatives in the existing shifted
   Chebyshev basis.
3. Threshold the local Fierz sums at `2*marginal_error`, then invert and
   symmetrize. This differs from thresholding the recovered coefficients.
4. Fit local PSD blocks using the maximum over sites of the summed complex
   coefficient corrections, counting Hamiltonian corrections twice. Each
   site's incident block traces are bounded by `(4^k-1)*alpha_bar`.

The paper-close function uses standard disjoint-shot MoM and stops after that
physical fit. The comparison defaults to ordinary means and `refinement=:ptm`:
a second physical fit minimizes weighted PTM derivative residuals while keeping
the primary correction within `refinement_tolerance` of the cleaned first fit.
Half this tolerance is reserved for numerical cleanup in the internal constraint.
Its weights are `3^(-weight(P)-weight(Q))`, not an estimated covariance matrix.
The Hamiltonian can vary during refinement. A candidate is retained only if its
cleaned coefficients respect the correction limit and do not worsen the weighted
PTM residual. Failure or rejection retains the first fit. Improvement in the
unknown true coefficients is not guaranteed.

`aggregation=:mom` in the comparison isolates refinement with the original shot
aggregation. `refinement=:none` isolates ordinary means. Ordinary means use one
group; `groups` controls only MoM. Both estimators are compatible with independent
bounded shadow observations. Overlapping shot groups and spatial patch consensus
are deliberately separate research variants: neither has established an error
advantage for the full unknown-structure reconstruction here.

The result contains `.traces`, `.coefficients`, and `.physical`, together with
method settings. Use `.coefficients` for support diagnostics before projection;
projection can add coefficients. `.physical.model` is directly simulatable.
The physical result exposes solver statuses, actual sitewise correction, PSD
cleanup displacement, per-site block traces, trace-budget violation, model
reconstruction residual, and first/final weighted PTM residuals. An unavailable
candidate has `NaN` correction/residual diagnostics; a rejected candidate's
diagnostics remain available for inspection. An unavailable
solver objective bound is `NaN`; a solver success status is not a statistical
confidence certificate.

`marginal_error` is required and must include propagated sampling and derivative
approximation errors to invoke the deterministic thresholding bound. The code
does not estimate or verify it. Zero disables thresholding for diagnostics.
Both workflows retain `regression=:empirical_chebyshev`; they do not implement
the paper's externally cited robust polynomial regression. The identity control
and constrained refinement are explicit numerical extensions. Historical
`learn_coefficients`, `learn_structure`, and `project_to_valid_lindbladian`
keep their previous behavior.

For diagnostics against known simulated truth, use
`sitewise_coefficient_errors(n, h, G, truth_h, truth_G)` and take its maximum.
This counts all ordered dissipative coordinates and estimated false positives,
not only the true support. The driver
[`compare_learning_methods.jl`](../scripts/compare_learning_methods.jl) reports
these errors and their paired differences across independent acquisitions,
with SEM and source checksums. Its predeclared threshold is illustrative and
is never selected from the known coefficient errors.

Use one fixed root seed and distinct `replicate` IDs for independent acquisitions,
as the production workflow does. In the preserved version-2 RNG scheme, nearby
root seeds with identical shot IDs can reuse streams; changing only the root
seed does not ensure disjoint acquisitions. The comparison driver uses distinct
replicate IDs and pairs all methods within each acquisition.

The two functions accept in-memory datasets or a `WorkflowAccumulator` built
from saved raw measurements. For locality one or two, the accumulator stores
exact local setting/outcome histograms. Raw and identity-controlled means or
MoM estimates are derived from the same scan; ordinary means correctly weight
unequal group counts. Historical raw-only accumulators cannot supply identity
control because they lack the original settings. See the
[archive reanalysis guide](archive-reanalysis.md) for the restartable driver,
fixed comparison settings, and inference-task distinctions. Full local SDP
construction and optional PTM refinement still limit practical system size.

```julia
manifest = read_run_manifest(joinpath(run_directory, "manifest.toml"))
accumulator = WorkflowAccumulator(manifest; groups=7)
extend_workflow_prefix!(accumulator, run_directory, manifest, 1, 512)
result = learn_lindbladian_paper(accumulator, manifest.locality;
    alpha_bar=alpha_bar, marginal_error=0.02)
```

Here `alpha_bar` is the declared acquisition strength bound. The illustrative
`0.02` must not be treated as a data-derived confidence bound. Increasing the
prefix extends the same accumulator; use a separate accumulator per replicate.

To compare estimators, request their traces together so the histogram transform
is evaluated once:

```julia
raw_mom, controlled_mom, controlled_mean = workflow_traces(accumulator, (
    (aggregation=:mom, identity_control=false),
    (aggregation=:mom, identity_control=true),
    (aggregation=:mean, identity_control=true),
))
```

The tuple follows request order. Each result owns its arrays; the accumulator
is unchanged and no transformed sums are cached between calls. Repeating the
call after extending a prefix uses the new counts. The single-estimator keyword
API remains available.

## Operator conventions

`PauliWord` uses 1-based qubit labels. A region must be strictly increasing,
but need not be geometrically contiguous. For example,
`PauliWord([1, 4], "XY")` is `X` on qubit 1 and `Y` on qubit 4. Identity
labels in strings are removed from the sparse representation.

`DenseLocalOperator(region, matrix)` interprets the first region entry as the
leftmost Kronecker factor in the conventional computational basis. At backend
compilation it applies

```math
a_P = 2^{-|R|}\operatorname{Tr}(P^\dagger A)
```

and lowers the matrix to at most `4^|R|` lazy Pauli-product terms. It never
embeds that matrix into a global `2^n x 2^n` operator.

`LocalJump(L; rate=gamma)` contributes exactly

```math
\gamma\left(L\rho L^\dagger-
\tfrac12\{L^\dagger L,\rho\}\right).
```

Supply either a bare `L` and `rate=gamma`, or a `sqrt(gamma)`-scaled `L` and
the default rate one—not both.


## Process-shadow convention

For every qubit and every shot, the input axis, input eigenvalue, and output
axis are sampled independently and uniformly from
`{X,Y,Z}`, `{+1,-1}`, and `{X,Y,Z}`. The output outcome follows the Born rule
after one independently sampled MCWF trajectory. One such trajectory followed
by one measurement is one channel use; no inner trajectory average is needed.

For output and input Pauli words `P` and `Q`, `shadow_value` returns

```math
3^{|P|+|Q|}
\prod_{i\in\operatorname{supp}P}
  \mathbf 1[B_i=P_i]M_i
\prod_{j\in\operatorname{supp}Q}
  \mathbf 1[S_j=Q_j]E_j.
```

Its expectation is
`2^-n Tr(P exp(t L)(Q))`. A nonmatching basis contributes zero; estimators do
not condition on matches. Identity factors contribute one. There is no extra
factor `1/2` and no special transpose sign for `Y` in this direct
prepare/evolve/measure convention. The test suite exhaustively checks the
complete one-qubit identity-channel PTM, including `Y,Y`.

Each `ProcessShadowRecord` stores the time id/value, preparation axes/signs,
measurement axes/outcomes, stable shot id, and separate trajectory and
measurement seeds. Statevectors and jump histories are discarded. Records at
different time ids cannot be combined by the estimator, even if two floating
point time values happen to compare equal.

The in-memory dataset also retains a validated model snapshot, ordered jump
unravelling, backend tolerances/options, and Julia/QuantumOptics versions.


## Structure and coefficient learning

For locality `k`, `local_ptm_pairs(n, k)` enumerates exactly the deduplicated
query family

```math
\{(P,Q): |\operatorname{supp}(P)\cup\operatorname{supp}(Q)|\le k\}.
```

The batched accumulator processes one time stratum at a time and assigns the
same deterministic median-of-means blocks to every query. At zero time it uses
the known identity channel, and it fills the trace-preserving generator row
`L[I,Q]=0` analytically.

```julia
alpha_bar = 3.0
k = 2
T = paper_time_horizon(alpha_bar, k)
times = chebyshev_lobatto_times(T, 8)

data = simulate_process_shadows(
    model,
    ProcessShadowDesign(times, 50_000);
    seed=0x5eed,
)

coefficients = learn_coefficients(
    data, k; degree=1, groups=5,
)

# Canonical Hamiltonian and Kossakowski entries.
h_X1 = coefficients.hamiltonian[PauliWord([1], "X")]
g_ZZ = coefficients.dissipative[
    (PauliWord([1, 2], "ZZ"), PauliWord([1, 2], "ZZ")),
]

structure = learn_structure(
    data, k; degree=1, groups=5, threshold=0.15,
)
```

`recover_lindbladian_coefficients` implements the full support-free local Fierz
transform followed by the descending identical-diagonal-extension subtraction
in Algorithm 1 of the manuscript. `guarded_structure_learning` implements its
Algorithm 2 and propagates only accepted higher-support coefficients. A guarded
result has `assumptions_checked=true` only when caller-supplied margin,
amplification, tail, and uniform PTM-error bounds pass the theorem's numerical
inequalities. This is a conditional check, not an independently established
certificate: the routine cannot verify those physical promises from noisy data.

The returned support is the support of the unique canonical `chi`, `h`, and
`G` coefficients. It is not a unique recovery of individual jump operators,
an overlapping local PSD-block decomposition, or a witnessing hypergraph;
those descriptions have gauge/nonidentifiability freedom.

For a declared candidate support `Omega`, `supplied_support_plan` constructs
the induced diagonal-extension DAG and only the deduplicated Fierz queries
needed by those vertices. Each vertex on a region `S` needs exactly `4^|S|`
PTM derivatives. The plan does not force `Omega` to be downward closed, and
its reported `diagonal_extension_degree` and `amplification` are the paper's
`d_Omega` and `D_Omega`. Any `ptm_error_bound` and `tail_bound` passed to
`recover_supplied_support_coefficients` are caller assumptions; the returned
propagated bound is the conditional inside-support quantity
`D_Omega * (epsilon_L + rho_Omega)`, not a data-derived confidence interval or
a global support certificate. The paper's `log(|Omega|)` statistical advantage
also assumes that `Omega` was fixed independently of the refinement data (for
example, from an a-priori hypergraph or a disjoint pilot); the public API
records a support origin/fingerprint but cannot prove dataset independence.
Deterministic plan construction sorts its tables and therefore costs
`O_k(|Omega| log |Omega|)`; after compilation, marginal evaluation and the
descending recovery are `O_k(|Omega|)` as in the manuscript.

The manuscript fully specifies the Fierz and descending-recovery algorithms,
but refers externally to an adversarial robust polynomial-regression routine
and does not fix its implementation constants or exact nodes. The available
`:empirical_chebyshev` derivative estimator is therefore explicitly a
clean-data numerical specialization: MoM process-shadow estimates, exact
endpoint constraint, shifted-Chebyshev QR fitting, and the manuscript's time
interval. It is not labeled as the externally cited KKP implementation.

The five-qubit periodic TFIM plus two-body bond-parity dephasing experiment is
reproduced with

```sh
OPENBLAS_NUM_THREADS=1 julia --threads=4 --project=. \
  scripts/examples/learn_ring_tfim_dephasing.jl 50000
```

It writes a numerical table, SVG, and TOML provenance sidecar under `runs/examples/`.
The left panel displays
the actual full, ansatz-free Algorithm 1 coefficient estimates; their RMSE over
the 15 true `h`/`G` entries decreases from `0.448` to `0.256` to `0.103` over
the three nested shot prefixes. The right panel is separately labeled as a
model-specific exhaustive TFIM pair diagnostic. This is an illustrative
one-seed run, not a claimed rate experiment. The TSV records aggregate
Algorithm 1, unconditional-threshold, guarded-peeling, and pair-diagnostic
metrics separately. At 50,000 shots, full-chi thresholding has precision
`0.105` and recall `1.0`; guarded peeling has precision `0.116` and recall
`1.0`. The latter is intentionally labeled uncertified because its theorem
assumptions have not been established at this shot count.

`CoefficientLearningResult.dissipative` is the raw paper-defined
`G[P,Q]=chi[P,Q]` estimate. `hermiticity_residual` reports its deviation from
Hermiticity; no silent Hermitian or PSD projection is applied.

`project_to_valid_lindbladian(result)` performs the separate physicality step.
It Hermitianizes the learned `G`, then solves the manuscript's local SDP over
overlapping positive-semidefinite blocks on every nonempty region of size at
most `k`. This is stronger than clipping one global matrix: a global clip can
create entries whose union support exceeds `k`. The routine rebuilds the
dependent identity row and column of `chi`, including `chi[I,I] = -tr(G)`, and
returns a directly simulatable `LocalLindbladian` plus solver, locality,
trace-preservation, cleanup, and model-reconstruction diagnostics. JuMP's
complex Hermitian PSD cone is solved with the open-source Clarabel backend.
An optional `active_regions` argument implements a declared known-hypergraph
cone; the default remains the support-free all-region cone used by the paper.

The combined five-qubit TFIM, bond-dephasing, and onsite-amplitude-damping
scaling study is run with

```sh
OPENBLAS_NUM_THREADS=1 julia --threads=6 --project=. \
  scripts/examples/learn_ring_tfim_damping_scaling.jl 16384 8
```

It uses independent seeds, nested shot prefixes, full Algorithm 1 recovery,
the full local-PSD cone, and a degree-one shifted-Chebyshev fit. It writes raw
replicate data, aggregate standard errors, an SVG scaling plot, and a TOML
provenance sidecar under `runs/examples/`. A deterministic Pauli-transfer-matrix
series calculation supplies the noiseless regression-bias floor shown in the
plot.

## Function and source map

| Source file | Main API and responsibility |
| --- | --- |
| `src/LearningLindbladian.jl` | Package entry point, source inclusion, and public exports. |
| `src/operators.jl` | `PauliWord`, `PauliTerm`, `PauliLocalOperator`, `DenseLocalOperator`, `LocalJump`, `LocalLindbladian`, and `jumps_from_kossakowski`: local algebra and model construction. |
| `src/quantumoptics_backend.jl` | `QuantumOpticsBackend`, `compile_model`, `prepare_input_state`, `simulate_trajectory`, `measure_pauli_product`: lazy operator compilation and MCWF measurement. |
| `src/shadows.jl` | `ProcessShadowDesign`, `draw_shot_specs`, `simulate_process_shadow(s)`, `shadow_value`, `estimate_overlap(s)`: deterministic settings, acquisition, and scalar estimators. |
| `src/learning.jl` | `local_ptm_pairs`, `estimate_ptm_time_traces`, `estimate_ptm_derivatives`, `local_chi_marginals`, `recover_lindbladian_coefficients`, `learn_coefficients`, `learn_structure`, `threshold_structure`, `guarded_structure_learning`: derivative and canonical support recovery. |
| `src/streaming.jl` | `supplied_support_plan`, `hypergraph_chi_support`, `chi_candidate_support`, `recover_supplied_support_coefficients`, `learn_supplied_support_coefficients`: candidate-family plans and restricted recovery. |
| `src/projection.jl` | `project_to_valid_lindbladian`, `PSDProjectionResult`: local-PSD projection, dependent identity coordinates, and a simulatable output model. |
| `src/production.jl` | `create_run_manifest`, `read_run_manifest`, `write_run_manifest`, `model_fingerprint`, `model_from_manifest`, `runtime_provenance`, `assert_runtime_provenance`: frozen configurations and software/model identity. |
| `src/production.jl` | `expected_chunk_ranges`, `run_shadow_shard`, `write_shadow_chunk`, `read_shadow_chunk`, `verify_run_chunks`: deterministic chunks, HDF5 integrity, and coverage. |
| `src/streaming.jl` | `PTMQueryPlan`, `ptm_query_plan`, `PTMAccumulator`, `update!`, `snapshot_ptm`, accumulator read/write, `accumulate_run_chunks`, `extend_run_prefix!`, `validate_prefix_coverage`: batched streaming without retaining all records. |

The command-line driver applies stricter production checks than the in-memory
API. See [production](production.md), [configuration settings](configuration.md),
and [tests](testing.md). Model-specific grid projection and truth comparisons
belong to the shared experiment driver; they are distinct from the general
local-PSD package API.

For a reading order and the matching responsibilities in the time-dependent
project, see [code organization and Julia style](code-style.md).
