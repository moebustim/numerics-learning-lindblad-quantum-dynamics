# Release verification

For the current manuscript, use the [Python figure and Julia Scale checks](testing.md#manuscript-checks).
The dated records, test counts and figure reviews below describe the earlier
package examples and their draft at the time of verification.

## Package verification in November 2026

That selection contained three production campaigns in two classes:
sparse nine-qubit structure learning, and known-family coefficient convergence
on nine and sixteen qubits. Current verification results are recorded in
[selected-paper-workflows-2026-11-06.toml](verification/selected-paper-workflows-2026-11-06.toml).

The performance follow-up is recorded in
[performance-reuse-2026-11-06.toml](verification/performance-reuse-2026-11-06.toml).
Independent old/new Julia processes reproduced all 330 estimator evaluations
at 110 saved checkpoints. Trace matrices, derivatives, fit residuals, and raw
and projected coefficient fingerprints matched bit for bit. The unchanged
sitewise error calculation sums dictionary entries in hash order, so its
reported scalar can differ between processes; the largest observed relative
difference was `2.85e-15`. All other scientific metrics matched exactly, and
the existing frozen-result checks passed. No acquisitions or figures changed.

The full package suite passed after the optimization, including 1,614 streaming
and 261 archive-comparison checks. The separate 56-check fresh-campaign workflow
and frozen publication-artifact verification also passed.

Seven alternating, warmed old/new timing pairs at one final checkpoint per
coefficient campaign measured the complete three-estimator scoring step:

| Campaign | Previous median | Optimized median | Median paired speedup | Allocated bytes, previous to optimized |
| --- | --- | --- | --- | --- |
| Nine qubits | 0.716 s | 0.188 s | 3.70x | 144.8 MB to 47.2 MB |
| Sixteen qubits | 1.928 s | 0.539 s | 3.70x | 433.6 MB to 150.0 MB |

This step includes trace construction, fitting, reconstruction, projection and
diagnostics. Acquisition, archive reads, checksums, output and one-time campaign
preparation are excluded. Separate setup medians were 0.075 s and 0.106 s.
The paired speedup is the median of trial ratios, not the ratio of the two
displayed medians. These are local measurements, not cluster throughput
estimates; allocated bytes are not peak resident memory. All paired score
dictionaries were exactly equal within the same Julia process.

Local verification passed on Julia 1.12.6: the full package suite, 58 small-example
checks, 56 fresh-campaign checks, 33 improved-figure checks, and 23 export checks.
The clean source export independently passed the 58 small-example checks and
frozen-figure verification. All 56 maintained Julia files pass formatting.
The manuscript builds with the two coloured vector figures, and its numerical
pages were rendered and visually checked.

## What is checked

- Exact-generator recovery and small sampled structure/convergence workflows.
- The full package's mathematical, simulation, estimator, projection and
  streaming tests.
- Fresh configured acquisition through learning, checksummed aggregation,
  root plotting, restart and corruption rejection.
- Frozen selected data, historical-baseline parity, aggregate statistics,
  and deterministic SVG reproduction.
- A clean source export with no private Git objects, raw measurements or
  temporary output, including output-path and link checks.
- Julia formatting, shell syntax, manuscript table integrity and figure layout.

The earlier example/layout revision reused the existing mathematical stages.
The subsequent performance changes share histogram transforms, prepare campaign
geometry once, and fit only the required queries for supplied-family recovery.
They preserve the estimator arithmetic and the pinned scientific dependencies.
The paper coefficient task keeps its supplied
graph and operator-family assumption; structure support is scored before
physical projection. Neither passing tests nor physical feasibility certifies
the theorem's statistical assumptions.

## Selected data and provenance

The retained historical reference package has 29 inputs and three baseline
figures. The improved data contain 330 estimator evaluations from 20
independent acquisitions, aggregated into 51 cells at the original checkpoints.
The root plotter builds the coloured paper and estimator-comparison figures.

The original saved-shot audit is retained in
[improved-estimator-curves-2026-11-06.toml](verification/improved-estimator-curves-2026-11-06.toml).
Its figure inventory and PDF hashes describe the earlier presentation; use the
current manifests for the current coloured output. Scientific tables remain
the authoritative retained values.

Earlier compact scientific audit evidence remains available:

- [Raw acquisition checks](verification/raw-audit-2026-10-21.json).
- [Saved coefficient analysis](verification/analysis-replay-2026-10-21.json).
- [Sparse structure replay](verification/structure-gapped-2026-10-21.toml).
- [Cloud structure diagnostics](verification/structure-cloud-2026-10-21.toml).
- [Chunked production smoke replay](verification/smoke-replay-2026-10-22.toml).

These dated records describe the original checks, including some datasets
subsequently removed from the selected release. They do not imply that those
datasets or their private development commits are distributed. The preserved
historical inventory links unchanged selected records to the replay provenance;
the active manifest describes the current file inventory.

## Cleanup and public source

Old ring result tables/figures, unused pilot and incomplete deep-run data have
been removed; their scientific configurations remain. Obsolete migration-only
code, superseded public-preparation receipts and old generated checkouts are
removed after review. Selected raw measurements and completed replay
checkpoints remain local and are excluded from the source export.

The exporter copies current maintained working files, including new additions,
without `.git/`, `runs/`, `reproduced/`, archives, browser profiles or package
caches. A receipt outside the exported source records every included file and
hash. The small examples and frozen-figure commands work before Git initialization.
Production acquisition needs the clean first commit to record new provenance.

See [publication instructions](publication-checklist.md#first-public-commit).
Verify the URL in `CITATION.cff` and check hosted CI before tagging a release.

## Run the checks yourself

Follow [testing](testing.md) for the exact commands and the
[walkthrough](walkthrough.md) for individual functions. The quick figure check is:

```sh
julia --startup-file=no scripts/verify_publication_artifacts.jl
```

For full library behavior:

```sh
julia --project=. -e "using Pkg; Pkg.test()"
```

The large paper acquisitions are not rerun as release tests. Their raw-shot
replay and compact verification are distinct from the short validation runs.
