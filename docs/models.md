# Models, assumptions, and computational limits

Run command-line examples from the repository root.

## Manuscript experiments

[`LearningLindbladian.Scale`](../src/scale/) searches all one- and two-site
supports without a supplied graph. Open grids use X fields and ZZ bonds.
Random cubic graphs use XX, YY and ZZ matchings and random field axes.
Both models have on-site damping. On each bond, the dephasing and Hamiltonian
terms use the same Pauli operator, which allows the random-kick sampler.
Grid replicates use independent shots from one fixed generator per size.
Each cubic-graph replicate draws a new graph and generator.

Identity-controlled estimates use quadratic or cubic time fits with known
zero-time values and empirical thresholds before inversion. These fits and
calibrated time windows do not certify the theorem's uniform bound. A single
detected pair term reveals an edge, whereas exact support requires every
nonzero chi index and no extras, excluding `(I,I)`. The error `E_loc` sums
absolute coefficient errors touching each site, counts Hamiltonian errors
twice and takes the maximum over sites. See the [result tables](../README.md#result-tables).

## Earlier package examples

The rest of this guide covers the general trajectory backend. The three
campaigns in `config/paper_campaigns.toml` compare estimators on saved shots.

The short structure and convergence drivers use three and two qubits,
respectively. They check the same mathematical branches at small budgets;
they are not extra experimental evidence for the paper. See the
[walkthrough](walkthrough.md) and [production guide](production.md).

## Paper versions and implementation scope

The historical entry points preserve the numerical formulation associated with the archived
`main_v5.tex` at private development commit
`cd558c45c128874ee1817b6c1dde4e3ea15cd60a`. That manuscript and Git history are
not included in the public first-commit export. The canonical paper
reference is [arXiv:2606.23652](https://arxiv.org/abs/2606.23652). An earlier
draft used the package structure and coefficient-convergence figures. The
archived draft is not claimed identical to the published v1
or v2. For example, the archived draft's entrywise coefficient sample factor is
`n^(2k-2)`, while [v1](https://arxiv.org/abs/2606.23652v1) states `n^(2k)`.
Neither expression is established by the empirical numerical runs here.

The [v2 revision of 5 October 2026](https://arxiv.org/html/2606.23652v2) develops
sitewise coefficient 1-norm guarantees, thresholding before inversion, and a
matching physical projection. Frozen historical baselines retain their original
algorithms. The package structure plots use prethresholding, while coefficient
plots retain the supplied-family projection. Optional full-family workflows
implement both reconstruction stages together.

| Aspect | Preserved numerical implementation | Later v2 formulation |
| --- | --- | --- |
| Recovery/error reporting | Descending local Fierz recovery; entrywise, maximum-coordinate, and experiment-specific errors. | Sitewise sums of coefficient errors, with Hamiltonian weighting, and corresponding learning guarantees. |
| General physical projection | Local PSD blocks minimizing the largest real/imaginary G-coordinate residual; Hamiltonian coefficients remain fixed. | Physical fit in a weighted sitewise coefficient 1-norm over Hamiltonian and dissipative coefficients. |
| Derivative estimation | Empirical shifted-Chebyshev fit, usually degree one in production configurations. | Robust interpolation enters the theoretical guarantees. |

The optional `learn_lindbladian_paper` combines marginal prethresholding and
the sitewise physical fit with identity-controlled, disjoint-shot MoM. The
comparison function uses ordinary means and optional constrained PTM refinement.
Both retain empirical time regression and a caller-supplied error allowance,
so neither automatically certifies the full v2 theorem. Their small paired
example learns the full local coefficient family; it receives no true support.
See [the workflow API](api.md#paper-close-and-comparison-workflows).

The historical model-family grid projection is a separate constrained fit and is not either general
projection theorem. The source archive contains two algorithm environments but
no numerical figures or graphics inclusions; the public v1/v2 HTML also has no
numerical-results figure section. The SVGs and their plotting tables
document the earlier package examples.

## Model families and recovery tasks

The library represents static local Hamiltonian terms and jump operators on
arbitrary hyperedges, including correlated jumps and noncontiguous supports.
The supplied production models are time-independent TFIM Hamiltonians with
bond-parity dephasing and optional onsite amplitude damping.

| Experiment | Model and inference task |
| --- | --- |
| Paired method comparison | One-qubit `H=0.2X+0.1Z` and amplitude damping; recover all local coefficients without supplying this family. |
| Ring dephasing example | Periodic X fields, ZZ couplings, and ZZ bond jumps; full coefficient recovery with separately labelled model-specific pair diagnostics. |
| Ring damping example / production ring | Adds onsite `(X+iY)/2` jumps; repeated-seed coefficient recovery and local-PSD projection. |
| Heterogeneous grid study | Independent fields, couplings, dephasing, and damping on open 2x2, 3x3, and 4x4 lattices; known-family coefficient learning. |
| Gapped nine-qubit structure configuration | Selected unknown subsets of grid bonds, signed fields/couplings, and a declared signal gap; full canonical support queries. |
| Custom graph example | Noncontiguous Hamiltonian terms and correlated two-body decay through the general model API. |

`full` query mode supplies only locality. `hypergraph` supplies local regions;
`model_family` additionally supplies operator families. `truth_support` supplies
the synthetic nonzero support and is an oracle diagnostic. These priors change
the inference task and must remain visible when comparing errors or workloads.

The [API guide](api.md) describes canonical coefficients, physical projection,
and the exact process-shadow normalization. Individual jump operators and local
PSD-block decompositions are not uniquely recoverable from canonical support.
Guarded support and supplied-support error bounds remain conditional on the
caller's margin, amplification, tail, PTM-error, and independence assumptions;
passing their algebraic checks does not validate those assumptions from data.

## Heterogeneous two-dimensional size study

The square-grid study learns independent coefficients on open `2x2`, `3x3`,
and `4x4` lattices (`n=4,9,16`). It does **not** pool sites, bonds, lattice
orbits, or translations. Site fields and damping rates and horizontal/vertical
bond couplings and dephasing rates are deterministic coordinate-hashed values
in predeclared intervals. Shared coordinates retain the same value when the
grid is enlarged, while every coefficient is frozen exactly in each run
manifest.

The model is

```text
H = sum_i h_i X_i + sum_edges J_e Z_i Z_j
L = -i[H,.] + sum_edges gamma_e D[Z_i Z_j]
              + sum_i kappa_i D[(X_i+iY_i)/2].
```

The production configs are
[`grid_k2_n4.toml`](../config/grid_k2_n4.toml),
[`grid_k2_n9.toml`](../config/grid_k2_n9.toml), and
[`grid_k2_n16.toml`](../config/grid_k2_n16.toml), collected by
[`grid_k2_study.toml`](../config/grid_k2_study.toml). Each uses a common rigorous
`alpha_bar=6`, eight Chebyshev--Lobatto times, eight independent replicates,
and checkpoints at 512, 2,048, 8,192, and 32,768 shots per positive time.
That is 229,377 channel uses per replicate and 5,505,048 across all three
sizes. The n=16 backend precomputes the local Pauli expansion of the
non-Hermitian effective Hamiltonian, roughly halving trajectory cost without
changing the quantum-jump unraveling.

The predeclared empirical success event is max recovery error at most `0.05`.
This threshold is below both the zero-generator baseline and an interval-midpoint
estimator that uses the coefficient ranges but no shadows. It was frozen after
an n=4 resource calibration in a separate RNG domain; the production root seeds
were then changed to fresh values. The plotted error itself, rather than this
binary event, is the primary size-scaling diagnostic.
The study is explicitly exploratory: a size/checkpoint with zero successful
replicates is a valid and scientifically informative outcome, not a failed
analysis pipeline.

The primary `model_family` query mode assumes the operator family named above
and the square-grid edges a priori, but none of its numerical coefficients.
It recovers all 16, 42, and 80 heterogeneous physical parameters separately
with 145, 400, and 777 planned PTM queries. This is a supplied-model-family
coefficient-learning experiment, not unknown-graph structure discovery and
not oracle selection based on the coefficient values. `hypergraph` remains
available for arbitrary two-local generators on the known edges; `full`
removes the graph prior as well.

For this predeclared family the primary physicality step is a constrained
least-squares projection, distinct from the general local-PSD SDP above. Each
bond rate is clipped independently to a nonnegative value. Each onsite damping
rate is fitted independently from its four complex `XX`, `YY`, `XY`, and `YX`
Kossakowski coordinates and clipped at zero. The output is therefore a valid
GKSL generator in exactly the declared operator family, without averaging
coefficients across different sites or bonds. Raw supplied-support recovery is
retained alongside the constrained result so off-family noise remains visible.
Here `physicality_gate` means GKSL validity and exact emitted-model
reconstruction; `projected_strength_bound` and `strength_class_gate` separately
report whether the learned generator also lies below the configured
`alpha_bar`.

The reported recovery error is the larger of (i) the maximum error over every
individual `h_i,J_e,gamma_e,kappa_i`, using all four complex amplitude-damping
coordinates independently, and (ii) the canonical `h/G` maximum error,
including nuisance coefficients created by noisy recovery or projection. Thus
a physical but badly contaminated projected generator cannot pass. No
translation average enters this metric.

For pilot and production commands, including Slurm submission, see
[production acquisition](production.md#public-drivers-and-grid-studies).

The optional `run_grid_study.jl` two-panel figure shows replicate quantiles of maximum recovery
error versus process-shadow channel uses **per replicate** and a pointwise
one-sided exact 95%
Clopper--Pearson lower confidence bound on the probability that the projected
error meets the predeclared target and both the GKSL physicality and configured
`alpha_bar` strength-class checks pass. This is an
empirical Monte Carlo confidence statement. It is not the paper's theorem:
the requested degree-one Chebyshev regression is deliberately simpler than
the theorem's robust high-degree regression, and eight all-successful
replicates can certify only a 0.688 pointwise lower bound at 95% confidence.
The combined nine-/sixteen-qubit package figure instead
shows means and one SEM across independent acquisitions.


## Algorithm and scaling

QuantumOptics.jl evolves an unnormalized pure state under the non-Hermitian
no-jump dynamics and locates quantum jumps by survival-norm threshold crossing.
The default backend tolerances here are tighter than the package defaults and
can be changed through `QuantumOpticsBackend`.

For `n` qubits, `D = 2^n`, `R_H` retained Hamiltonian Pauli strings, and
`R_J` retained Pauli strings across all jumps, the lazy MCWF right-hand side is
approximately `O(D (R_H + 2R_J))`; event handling additionally evaluates jump
channels. State and ODE workspace are `O(D)`, while a master-equation density
matrix would require `O(D^2)`. A single complex state at `n=20` is 16 MiB,
though the adaptive solver needs several state-sized work buffers.

This is the exact dense-state reference backend for arbitrary interaction
graphs, up to ODE/event-location tolerance and Monte Carlo sampling error. It
does not evade exponential state-vector scaling. A tensor-network trajectory
backend remains worthwhile for orderable, low-entanglement model families and
can consume the same pre-drawn `ProcessShadowShot` settings later.


## Current scope

- Static Markovian generators only. Time-dependent controls are not yet part of
  the public model API.
- The convenient `ProcessShadowDataset` API is in memory; production runs use
  the checksummed HDF5 chunk/streaming APIs described above.
- The theorem-certified adversarial KKP regression is not yet implemented;
  the empirical shifted-Chebyshev regression remains the numerical default.
- The full master solver is deliberately not used at production sizes; it is a
  small-system validation oracle only.
- The current public protocol is the uniform local-Pauli ensemble used in the
  manuscript. The ensemble types leave room for biased designs with different
  inverse weights.
