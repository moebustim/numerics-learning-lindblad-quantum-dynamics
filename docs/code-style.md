# Code organization and Julia style

The submission-style reference is the public
[numerics-learning-time-dependent-quantum-dynamics](https://github.com/moebustim/numerics-learning-time-dependent-quantum-dynamics)
repository, distinct from the separate `Numerics-time-dependent-learning`
development checkout. On 6 November 2026, the inspected local checkout and
the public remote HEAD agreed at
`1e2b2435d8e0488953d1952e1d3246131387da85`.

Both submissions provide two reproduction levels: compact frozen data for
quick figure regeneration, and seeded Julia simulations for a complete rerun.
An editable small experiment introduces the numerical stages before the user
moves to a production driver. The Lindblad submission has one small example
for each earlier package workflow. For the manuscript use [`src/scale/`](../src/scale/),
[`scripts/numerics/`](../scripts/numerics/) and the [Python plotter](../README.md#reproduce-the-manuscript-figures).
The comparison below describes the earlier Julia examples.

## Moving between the projects

| Responsibility | Time-dependent submission | Lindblad submission |
| --- | --- | --- |
| Package entry | `src/NumericsTimeDependentLearning.jl` | `src/LearningLindbladian.jl` |
| Model types and Pauli algebra | `src/common/` and Pauli-algebra helpers | `src/operators.jl` |
| Evolution and measurement | `src/shadow_tomography/` | `src/quantumoptics_backend.jl`, `src/shadows.jl` |
| Derivatives and reconstruction | `src/post_processing/` | `src/learning.jl`, `src/paper_estimators.jl`, `src/streaming.jl` |
| Physical constraints | SDP inversion helpers | `src/projection.jl`, `src/sitewise_projection.jl`, and the declared-family projector in the experiment helpers |
| Editable short experiments | `scripts/run_small_tfim_example.jl` | `scripts/run_small_structure_example.jl`, `scripts/run_small_convergence_example.jl` |
| Shared experiment construction | `scripts/common_dense_chain_learning.jl` | `scripts/common_lindblad_experiments.jl` |
| Shared configuration and output helpers | `ExampleConfig`, `parse_config`, `replace_config`, CSV and metadata utilities | `ExampleConfig`, `parse_config`, `replace_config`, `common_small_paper_examples.jl`, `common_workflow_helpers.jl` |
| Production experiments | TFIM cluster, exact-model, and trigonometric drivers | `scripts/run_lindblad_experiment.jl`, configured studies, and `scripts/cluster/` |
| Frozen plot inputs | `reproducibility/data/` | `reproducibility/data/` |
| Plot entry point | `plotter.py` | `plotter.jl` |
| Canonical figures and generated reruns | `figures/` and ignored output directories | `figures/` and ignored `reproduced/` / `runs/` |

These are responsibility mappings. The algorithms and storage schemas remain
specific to their scientific problems. The Lindblad learner estimates time
derivatives before local Fierz inversion; its selected structure panel stops
before physical projection, while its coefficient panels use a supplied model
family and that family's projection.

## Reading the implementation

Start with either small driver and read its sections in order:

1. Editable model settings and `ExampleConfig`.
2. The named learning and scoring functions.
3. `run_example`, which acquires once, reuses nested prefixes, and writes results.
4. `parse_config` and `main`, which provide the command-line interface.

Use [the hands-on walkthrough](walkthrough.md) to inspect each intermediate
object. `common_small_paper_examples.jl` shares configuration checks, shot
prefix selection, controlled PTM estimation, aggregation, and output metadata.
Its model and plotting helpers reuse the production construction and the same
SVG renderer as the package figures. The two public drivers keep their different
reconstruction tasks visible rather than hide them behind a mode flag.

The package remains one Julia module, `LearningLindbladian`. Included files
share its model types and have distinct responsibilities. `production.jl`
owns manifests and immutable shot chunks; `streaming.jl` owns query plans,
accumulators, and supplied-support recovery. These parts support resumable
cluster acquisition and should remain separate from small in-memory examples.

`reproducibility/` reads compact tables and builds figures using standard
libraries. Plotting does not load the trajectory solver or require raw shots.
The retained TOML, TSV, and HDF5 formats are part of existing provenance and
restart checks. Copying the companion project's folder names does not justify
changing those formats to CSV or JLD2.

`config/`, `test/`, and `dev/` have separate purposes: production settings,
regression checks, and formatting/development tooling. They are useful additions
to the companion submission's lean layout. Generated data do not belong in
those directories. Extra campaign outputs are excluded from the public data
selection; retained configurations and drivers describe how to rerun them.

## Conventions for new or edited code

- Use four-space indentation and the existing formatter's 100-column target.
  Preserved long strings or mathematical expressions can exceed that target.
- Use `snake_case` for functions and variables, `CamelCase` for types/modules,
  and uppercase names for fixed script settings.
- Retain short mathematical names such as `P`, `Q`, `h`, and `G` where their
  meanings are documented. Use descriptive names for paths and bookkeeping.
- Put a purpose and invocation comment at the top of each executable driver.
  Keep editable settings, numerical stages, output helpers, and CLI dispatch
  in visibly separate sections.
- Attach docstrings to their functions; place section headings before the
  docstring. Explain normalization, signs, shapes, mutation, and assumptions
  when these matter to the public API.
- Use `joinpath` and `@__DIR__` for repository resources. Keep personal paths
  out of numerical kernels and portable command examples.
- Validate external inputs and file boundaries. Preserve informative errors,
  solver feasibility diagnostics, and provenance checks.
- Use `!` for functions that mutate an input argument. Ordinary file output
  does not by itself require a `!` suffix.
- Preserve random-stream identities, ordering, reductions, seeds, and schemas
  during style work. Changing an estimator or reduction is a scientific change,
  even if the new code looks shorter.

The optional general methods share their mathematical stages:
`paper_estimators.jl` implements identity control and local-sum thresholding;
`sitewise_projection.jl` implements the sitewise physical fit and optional PTM
refinement; `workflows.jl` exposes the two public general workflows. The selected
coefficient figures retain their original supplied-family inverse and projector.
This distinction must remain explicit in names, documentation, and captions.

## Check a style change

```sh
julia +1.12.6 --project=dev --startup-file=no -e "using Pkg; Pkg.instantiate()"
julia +1.12.6 --project=dev --startup-file=no dev/format.jl --check
julia +1.12.6 --project=. --startup-file=no -t 2 test/small_paper_examples.jl
julia +1.12.6 --startup-file=no scripts/verify_publication_artifacts.jl
```

`--write` applies formatting; the formatter rejects changes to parsed syntax.
Run the relevant mathematical tests when an executable statement changes, and
the [full suite](testing.md) before a reviewed public release. Formatting cannot
verify a scientific claim or establish statistical accuracy.
