# Configuration catalog

For manuscript settings see [`config/numerics/`](../config/numerics/) and
the [campaign and figure mapping](../README.md#result-tables). The catalog
below applies to the earlier package examples.

Run commands from the repository root. TOML configurations are scientific
inputs: edit them before initialization and choose a fresh `run.directory` for
a new experiment. A frozen run rejects changed acquisition settings.

## Selected package runs

[`paper_campaigns.toml`](../config/paper_campaigns.toml) is the primary catalog.
The `structure` class selects `grid_k2_structure_n9_gapped.toml`; `convergence`
selects `grid_k2_cloud_n9_20h.toml` and `grid_k2_n16.toml`. Use
`scripts/run_paper_experiments.jl` for their acquisition, new estimator analysis,
and plotting. The two short counterparts are `run_small_structure_example.jl`
and `run_small_convergence_example.jl`, with editable settings in their scripts.

These three runs retain package example data. The other presets
below are optional configurations, not additional retained numerical results.
The pilot, deep n16 and old smoke data were removed after checking that their
retained configurations match the frozen originals. Smoke data can be regenerated.

## Full configuration catalog, including optional presets

The counts below are calculated from the committed configurations, not from
the amount of data currently downloaded. One channel use is one
preparation–evolution–measurement experiment. For these designs the total is
`replicates * ((number_of_times - 1) * shots_per_positive_time + shots_at_zero)`.

| Configuration under `config/` | Qubits | Replicates | Shots / positive time | Planned channel uses | Query / projection |
| --- | ---: | ---: | ---: | ---: | --- |
| [`large_k2_smoke.toml`](../config/large_k2_smoke.toml) | 3 | 2 | 12 | 50 | full / local PSD |
| [`large_k2_ring.toml`](../config/large_k2_ring.toml) | 5 | 8 | 500,000 | 28,000,008 | full / local PSD |
| [`grid_k2_pilot_n4.toml`](../config/grid_k2_pilot_n4.toml) | 4 | 4 | 512 | 14,340 | model family / model family |
| [`grid_k2_pilot_n9.toml`](../config/grid_k2_pilot_n9.toml) | 9 | 4 | 512 | 14,340 | model family / model family |
| [`grid_k2_pilot_n16.toml`](../config/grid_k2_pilot_n16.toml) | 16 | 4 | 512 | 14,340 | model family / model family |
| [`grid_k2_n4.toml`](../config/grid_k2_n4.toml) | 4 | 8 | 32,768 | 1,835,016 | model family / model family |
| [`grid_k2_n9.toml`](../config/grid_k2_n9.toml) | 9 | 8 | 32,768 | 1,835,016 | model family / model family |
| [`grid_k2_n16.toml`](../config/grid_k2_n16.toml) | 16 | 8 | 32,768 | 1,835,016 | model family / model family |
| [`grid_k2_n16_deep.toml`](../config/grid_k2_n16_deep.toml) | 16 | 2 | 229,376 | 3,211,266 | model family / model family |
| [`grid_k2_cloud_n9_20h.toml`](../config/grid_k2_cloud_n9_20h.toml) | 9 | 6 | 1,048,576 | 44,040,198 | model family / model family |
| [`grid_k2_structure_n9_gapped.toml`](../config/grid_k2_structure_n9_gapped.toml) | 9 | 6 | 262,144 | 11,010,054 | full / local PSD |

The smoke configuration has three time points; all other listed production
designs have eight. The filename `20h` is a campaign label, not a portable
runtime guarantee. n=16 pilot acquisition is still substantially more expensive
per trajectory than a three-qubit smoke run.

[`grid_k2_pilot_study.toml`](../config/grid_k2_pilot_study.toml) groups the three
pilots; [`grid_k2_study.toml`](../config/grid_k2_study.toml) groups the three
32,768-shot grid configurations. The latter plans 5,505,048 channel uses in
total. `scripts/run_grid_study.jl` currently expects exactly three size configs.
Their aggregate outputs use `reproduced/grid_k2_pilot/` and
`reproduced/grid_k2_scaling/`, respectively; individual acquisitions remain in
`runs/`.

## Settings and their effects

| Section | Important settings |
| --- | --- |
| `[run]` | Output directory, hexadecimal root seed, replicate count, chunk size. Stable shot keys preserve RNG streams across chunking and threads. |
| `[model]` | Qubit count; ring/open-square geometry; boundary or side length; scalar coefficients or coordinate-hashed ranges; optional selected edges and signed fields/couplings. |
| `[design]` | Locality `k`, supplied interaction-strength bound `alpha_bar`, number of Chebyshev–Lobatto times, shots per positive time, and zero-time shots. |
| `[backend]` | ODE relative/absolute tolerances, local Pauli expansion tolerance, and optional precomputed effective Hamiltonian. |
| `[learning]` | `empirical_chebyshev` regression, polynomial degree, MoM groups, query mode, nested shot checkpoints, accuracy metric/target, exact-zero and trace-preservation options. |
| `[projection]` | Whether projection runs; `local_psd` or `model_family`; all-region or hypergraph cone; solver/rank tolerances and refinement. |
| `[structure]` | Optional threshold, guard-band margin, amplification/tail promises, and expected synthetic support. These do not establish their own statistical validity. |
| `[study]` | Exactly three config filenames, combined output directory, confidence level, and target error. |

Run output paths are resolved relative to the parent of the configuration's
directory. The supplied layout therefore puts `run.directory = "runs/..."`
under the repository root. Study config filenames are relative to the study
TOML itself. Keep custom configurations under `config/`, or use absolute paths
when choosing a different layout.

## Which scientific task to choose

- **Quick installation/workflow check:** `scripts/run_small_lindblad_example.jl`.
- **Short unknown-support validation:** `scripts/run_small_structure_example.jl`.
- **Short coefficient-convergence validation:** `scripts/run_small_convergence_example.jl`.
- **Chunking, provenance, and analysis check:** `large_k2_smoke.toml` through all
  four production stages from a clean committed checkout.
- **Unrestricted k=2 coefficient recovery on the small ring:** `large_k2_ring.toml`.
- **Known-family coefficient size scaling:** the grid study, initially using
  pilot settings to measure local resource cost.
- **Unknown canonical-support discovery:** the gapped nine-qubit configuration
  and dedicated structure analysis, preserving its uncertified/conditional
  distinctions.

`truth_support` is an oracle diagnostic. `hypergraph` supplies graph regions,
`model_family` additionally supplies operator families, and `full` supplies only
locality. See [models](models.md) and [API](api.md) before interpreting their
errors or comparing query counts.

The configuration-only historical ring recipes are
[`legacy_ring_dephasing.toml`](../config/legacy_ring_dephasing.toml) and
[`legacy_ring_damping.toml`](../config/legacy_ring_damping.toml). They record
exact model/seed/time settings and commands for the optional legacy scripts;
they are recipes, not inputs to the four-mode production driver.
