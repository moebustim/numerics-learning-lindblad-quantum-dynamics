# LearningLindbladian

Julia numerics for [*Robust Structure Learning of k-local Lindbladians*](https://arxiv.org/abs/2606.23652),
by Tim Möbus, Thiago Bergamaschi, Daniel Stilck França, and Cambyse Rouzé.

The numerical section of the manuscript learns local Lindbladians on up to
1,024 qubits from random product-Pauli preparations and measurements, without
being given the interaction graph. This repository holds the sampler and
learner used there, the campaign settings, the result tables behind the
figures, and the script that draws them. It also keeps the smaller
[package examples](#package-examples) that the repository started from.

Run all commands from the repository root. For a short validation of the
manuscript sampler and learner, start with the [Scale tests](docs/testing.md#manuscript-checks).

## Reproduce the manuscript figures

The figures are drawn from the result tables in `reproducibility/data/numerics/`.
Use Python 3.12.10 in a fresh environment. No Julia or raw measurements are
needed to plot these tables.

```sh
python -m pip install -r requirements.txt
python scripts/numerics_figures.py
```

The script writes each figure as a PDF and a PNG to `figures/numerics/`, which
Git ignores. It also writes `figures/numerics/manifest.json`, which lists the
tables each figure reads and their SHA-256 checksums.

| Output | In the manuscript | Shows |
| --- | --- | --- |
| `fig_coefficients` | Fig. 1 | Coefficient error on open square grids of 16, 64, and 256 qubits. |
| `fig_structure` | Fig. 2 | Recovery of the interaction graph on random cubic graphs of 16 to 1,024 qubits. |
| `fig_rates` | Fig. 3 | Error against sample count with a cubic time fit, and the effect of a shorter time window. |
| `fig_physical` | Fig. 4 | Coefficient error before and after physical projection on grids of 9, 16, and 25 qubits. |
| `fig_tails`, `fig_components`, `fig_transfer` | Not shown | The [additional robustness plots](#additional-robustness-plots). |

Run `python test/numerics_figures.py` to verify the input files and render all
seven plots in a temporary directory. The [reference PDF hashes](figure-pdf.sha256)
record the original rendering with Python 3.12.3, NumPy 1.26.4, Matplotlib
3.6.3 and NetworkX 2.8.8. Use `sha256sum -c figure-pdf.sha256` for that
exact comparison. The newer packages pinned for CI can produce different
PDF bytes with the same plotted data.

## Additional robustness plots

The manuscript refers to further plots on robustness to weak interactions and
to the choice of time window. These three are kept in `figures/robustness/`
and are outputs of the same script.

- [Weak interactions on chains](figures/robustness/fig_tails.pdf) shows how the fraction of detected terms varies with interaction distance and sample count when the couplings decay algebraically.
- [Time-window calibration](figures/robustness/fig_components.pdf) shows how the fitting window affects bias and statistical error, together with the distribution of standardized errors and the running time against system size.
- [Transferring the time window from grids to random cubic graphs](figures/robustness/fig_transfer.pdf) shows estimation error and counts of missed and spurious coefficients.

## Result tables

`reproducibility/data/numerics/` holds 81 tab-separated tables, the sampler
validation record `engine_validation.json`, and `manifest.toml`, which records
the size and SHA-256 digest of each file, plus row counts and columns for the tables.

One sample is one preparation of a random product state, one evolution for a
chosen time, and one round of local Pauli measurements on all qubits. In the
tables, `n` is the number of qubits and `N` is the cumulative number of
samples. Checkpoints within a replicate reuse the earlier samples.

There are ten campaigns. Each has a settings file
`config/numerics/<campaign>.toml`.

| Campaign | Model and sizes | Reported in |
| --- | --- | --- |
| `coef_grid` | Open square grids of 16, 64, and 256 qubits. | Fig. 1 and Fig. 3(b) |
| `struct_rr3` | Random cubic graphs of 16 to 1,024 qubits. | Fig. 2 |
| `rr3_fine` | As `struct_rr3`, with closely spaced checkpoints. | Sample-budget table |
| `rate_deg3` | 16-qubit grid with a cubic time fit, up to 10^10 samples. | Fig. 3(a) |
| `proven_window` | 64-qubit grid with the short window `T = 0.03`. | Fig. 3(b) |
| `tails_a`, `tails_b` | Chains with algebraically decaying couplings. | `fig_tails` |
| `transfer` | 64-qubit random cubic graphs with the grid's time window. | `fig_transfer` |
| `bias_canary` | 64-qubit grid followed to 10^9 samples. | `fig_components` |
| `theory_window` | 64-qubit grid with `T = 0.03` and a larger bias allowance. | Not plotted |

Each campaign has one table per prefix, named `<prefix><campaign>.tsv`.

| Prefix | Content |
| --- | --- |
| `metrics_` | One row per replicate and checkpoint: error norms, support counts, and timings. |
| `summary_` | Means and standard errors over replicates, in columns ending `_mean` and `_sem`. |
| `units_` | Seeds and run-level statistics. |
| `edges_` | Status of each qubit pair: found, missed, or spurious. |
| `physical_` | Learned and true physical parameters. |
| `pulls_` | Errors of the local sums in units of their estimated standard errors. |
| `clusters_` | Cluster sizes in the sampler. |

In column names, `thr` uses a separate threshold for each estimated local sum,
`unif` uses a common threshold, `naive` inverts without thresholding, and
`supp` supplies the true coefficient support. `loc1_phys` is the sitewise
coefficient error that the manuscript calls E_loc. `exact_thr` equals one when
the estimated and true coefficient supports coincide.

The remaining tables do not belong to one of the ten campaigns.

- `physical_scale.tsv` gives the coefficient error before and after physical projection on grids of 9, 16, and 25 qubits (Fig. 4). Its settings are in `config/numerics/physical_scale.toml`.
- `physical_projection.tsv`, `physical_curves.tsv`, `physical_prediction.tsv`, and `physical_scale_prediction.tsv` cover projection and local-observable predictions.
- `by_distance_tails_a.tsv` and `by_distance_tails_b.tsv` give the detected terms at each interaction distance (`fig_tails`).
- `design_bias_variance.tsv` gives the exact bias and variance on the small instances used to choose the time window.
- `generic_metrics.tsv` and `generic_physical.tsv` come from a dense five-qubit study with non-Pauli jumps.
- `zero_estimate.tsv` gives the error of returning zero.

**Table 1** uses the `metrics_` tables for `coef_grid`, `proven_window` and
`rr3_fine` (the finer cubic-graph study). At each size, `N+` is the first
checkpoint where all replicates have `exact_thr = 1` and remain exact at
all later checkpoints. For the last row use `metrics_rate_deg3.tsv` and
the first mean `loc1_phys_thr` at most 0.02. In every row `N-` is the preceding
checkpoint and the final column is mean `loc1_phys_thr` at `N+`.

## Rerun the manuscript campaigns

Follow [installation](#install-and-run-the-two-small-examples) through `Pkg.instantiate()`.
On a cluster set `-t` to the number of Julia threads allocated to the job.
The first two commands below run the four campaigns in
`config/numerics/campaigns.toml` and the six in `campaigns_r2.toml`. The third
collects their outputs into tables for Figs. 1–3, Table 1 and the robustness studies.

```sh
julia --project=. -t auto scripts/numerics/run_all.jl --resume
julia --project=. -t auto scripts/numerics/run_all.jl --resume --campaigns config/numerics/campaigns_r2.toml
julia --project=. scripts/numerics/collect_results.jl --out reproduced/numerics/collect.json --dest reproduced/numerics/tables
```

Raw outputs go to `runs/numerics/`, which Git ignores. With `--resume`,
finished size/replicate units are skipped. Use a fresh `--root` for changed
settings and pass it to the collector too. Keep `--dest` to protect the
committed tables. Check that `reproduced/numerics/collect.json` reports
`"complete": true` for the two lists together.

**Fig. 4 requires a separate study.** After collection, use the new table
directory and its manifest. This skips the optional prediction study.

```sh
julia --project=. -t auto scripts/numerics/physical_scale.jl --out reproduced/numerics/physical_scale.json --tables reproduced/numerics/tables --no-prediction
```

For all seven plots, also regenerate the time-window design table. The
first command writes grid and cubic-graph rows. The second appends the
remaining 156 chain rows.

```sh
julia --project=. -t auto scripts/numerics/design_study.jl --out reproduced/numerics/tables/design_bias_variance.tsv
julia --project=. -t auto scripts/numerics/design_study_r2.jl --out reproduced/numerics/tables/design_bias_variance.tsv
```

Compare rerun tables in `reproduced/numerics/tables/` separately. The Python
plotter always reads the committed folder `reproducibility/data/numerics/`.

The runs are long. On 16 threads, one random cubic graph followed to 10^8
samples took about 7 seconds at 16 qubits, 5 minutes at 256 qubits, and one
hour at 1,024 qubits. Adding `--plan --out FILE` to a `run_all.jl` command
estimates its hours without running anything. The estimates on 16 threads are
5.50 hours for the first list and 12.27 hours for the second, excluding
projection and design studies. Allow extra time when requesting cluster jobs.

Other scripts in `scripts/numerics/` cover the five-qubit study and validation
of the sampler and learner. Their headers say how to run them. The code is
in `src/scale/`.

## Package examples

The earlier package examples have two themes. Both learn time-independent local
open-system dynamics from product-Pauli preparations and measurements.

| Theme | Campaigns | Short editable validation |
| --- | --- | --- |
| **Structure learning** | Sparse nine-qubit model; recover canonical support without a supplied graph. | Three qubits: [run_small_structure_example.jl](scripts/run_small_structure_example.jl). |
| **Coefficient convergence** | Heterogeneous nine- and sixteen-qubit grids; estimate individual coefficients with a supplied graph and operator family. | Two qubits: [run_small_convergence_example.jl](scripts/run_small_convergence_example.jl). |

The filenames `paper_campaigns.toml`, `run_paper_experiments.jl` and
`small_paper_examples.jl` refer to these earlier package examples. Other
model presets remain available as configurations and optional example code.
The empirical derivative fits and fixed structure allowance are not automatic
certificates of the paper's statistical assumptions; see [models and limits](docs/models.md).

## Reproduce the package example figures

With Julia installed, no scientific packages or raw measurements are needed:

```sh
julia --startup-file=no scripts/verify_publication_artifacts.jl
julia --startup-file=no plotter.jl reproduced/paper_figures
```

The verifier checks compact data, provenance, aggregates, and exact figure
regeneration. The plotter produces seven SVGs: the three main campaign plots,
their three estimator comparisons, and a combined coefficient panel, plus
the accompanying tables.
The frozen measurements have already been relearned at all original checkpoints.
The default plots use those improved estimates; `--reference` selects the three
historical baseline figures for the same campaigns. See [reproducibility](reproducibility/README.md).

## Install and run the two small examples

Use **Julia 1.12.6** to match `Manifest.toml`; the package supports Julia 1.12.
If using Juliaup, replace `julia` below with `julia +1.12.6`.

```sh
julia --project=. -e "using Pkg; Pkg.instantiate()"
julia --project=. -t 2 scripts/run_small_structure_example.jl
julia --project=. -t 2 scripts/run_small_convergence_example.jl
```

Each default uses 2,049 channel uses and compares identity-controlled
median-of-means with ordinary means. They run the complete sampled workflow,
write tables, an SVG, and metadata under `reproduced/small_structure/` or
`reproduced/small_convergence/`, and normally take tens of seconds after
compilation. First-time dependency compilation can take several minutes.

Edit `MODEL_SETTINGS` and `ExampleConfig` near the top of either script.
Use `--help`, `--dry-run`, `--serial`, `--shots=2048`, or
`--replicates=3` for simple overrides. These small budgets validate execution;
they do not promise accurate support or coefficient estimates.

The [hands-on walkthrough](docs/walkthrough.md) explains how to inspect each
stage, call functions in Julia, change settings, and interpret the outputs.

## Test the code

```sh
julia --project=. test/runtests.jl
julia --project=. test/small_paper_examples.jl
julia --startup-file=no scripts/verify_publication_artifacts.jl
```

The tests check algebra, analytic dynamics, shadow estimators, inversion,
physical constraints, storage/restart integrity, and the sampled examples.
Exact-generator tests validate recovery independently of shot noise.
See [testing](docs/testing.md) for focused commands and expected outcomes.

The sampler and learner of the manuscript campaigns can be tested on their
own. Each file takes a minute or two:

```sh
julia --project=. -t auto test/scale_engine.jl
julia --project=. -t auto test/scale_learner.jl
julia --project=. -t auto test/scale_round2.jl
```

## Run the package example campaigns on a cluster

[config/paper_campaigns.toml](config/paper_campaigns.toml) selects exactly
these three campaigns. Production acquisition starts from a clean committed
checkout.

For structure learning:

```sh
julia --project=. scripts/run_paper_experiments.jl init --class=structure
julia --project=. -t auto scripts/run_paper_experiments.jl simulate --class=structure
julia --project=. scripts/run_paper_experiments.jl verify --class=structure
julia --project=. scripts/run_paper_experiments.jl analyze --class=structure
julia --project=. scripts/run_paper_experiments.jl plot --class=structure
```

Replace `structure` with `convergence` for the two coefficient campaigns,
or select a single campaign with `--campaign=cloud_n9` or `--campaign=grid_n16`.
Acquisition is expensive and resumable. Analysis rereads the measurements,
uses the same estimators as the retained plots, and produces a separate
checksummed rerun bundle; plotting never changes the frozen results.

The [production guide](docs/production.md) covers Slurm, sharding, restart,
memory, output locations, and reuse of saved measurements. The
[configuration catalog](docs/configuration.md) separates the selected settings
from optional presets. Exact frozen figures are reproduced from the compact
tables; a new simulation is a separately recorded numerical rerun, not a
claim of byte-identical historical acquisition.

## Repository map and reading order

| Path | Role |
| --- | --- |
| `scripts/numerics_figures.py`, `scripts/numerics_data.py` | Manuscript figures drawn from the result tables. |
| `reproducibility/data/numerics/`, `figures/robustness/` | Result tables of the manuscript campaigns and the additional plots. |
| `src/scale/`, `scripts/numerics/`, `config/numerics/` | Sampler, learner, drivers, and settings of the manuscript campaigns. |
| `scripts/run_small_*_example.jl` | Editable starting points for the package examples; begin with the two selected examples above. |
| `src/` | Models, trajectories, shadows, derivative estimation, recovery, physical projection, and streaming. |
| `scripts/run_paper_experiments.jl`, `config/` | Cluster campaigns of the package examples and their scientific settings. |
| `reproducibility/data/<campaign>/`, `figures/*.svg`, `plotter.jl` | Compact results, canonical plots, and figure reproduction for the package examples. |
| `test/` | Mathematical, numerical, workflow, and integrity tests. |
| `docs/` | Walkthrough, API, scientific scope, production, and release instructions. |
| `runs/`, `reproduced/`, `figures/numerics/` | Ignored raw acquisition and generated output. |

This follows the earlier public
`numerics-learning-time-dependent-quantum-dynamics` project: editable small
drivers, separate cluster drivers, reusable functions, compact figure data,
and a root plotter. Julia-specific conventions and a file-to-file mapping are
in [code style](docs/code-style.md).

The optional full-family APIs `learn_lindbladian_paper` and
`learn_lindbladian_comparison` implement sitewise physical reconstruction and
optional PTM refinement. They remain available, but their full many-qubit
comparison is separate from the selected coefficient figures. The
[API guide](docs/api.md) and [archive guide](docs/archive-reanalysis.md) state
their assumptions and historical replay requirements.

## Citation and license

Software authors: **Daniel Stilck França**, Tim Möbus. Paper author order is
recorded separately in [CITATION.cff](CITATION.cff).
Released under the [Apache License 2.0](LICENSE).
