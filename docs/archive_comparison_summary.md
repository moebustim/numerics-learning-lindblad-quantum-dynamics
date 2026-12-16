# Summarizing archived-measurement comparisons

After running [`reanalyze_learning_methods.jl`](../scripts/reanalyze_learning_methods.jl),
build the comparison tables without loading measurements or running solvers:

```sh
julia --project=. scripts/summarize_archive_comparison.jl
```

The default input is the output directory in
[`config/archive_comparison.toml`](../config/archive_comparison.toml). Use
`--input=PATH` to summarize another replay and `--output=PATH` to write the
derived summaries elsewhere. The original acquisition directories and per-method
results are read-only. Only the following derived files are replaced:

- `replicates.tsv`: all scalar results, source paths, and checksums.
- `summary.tsv`: campaign, shot prefix, method, completeness, solver/physicality
  counts, and finite `METRIC_n`, `METRIC_mean`, `METRIC_sem` columns.
- `paired.tsv`: matched-replicate gains against `historical_full`, `paper_mom`,
  and `comparison_mean`; positive gains always indicate improvement. The
  `gain_definition` column distinguishes lower errors from higher support scores.
- `sources.tsv`: checksums of the exact contract, result, and coefficient files.
- `REPORT.txt`: metric definitions, settings, results, and interpretation limits.

The script verifies campaign contracts, acquisition fingerprints, job identities,
channel-use counts, and coefficient-table checksums before writing a summary.
It can run during a replay: an atomic result written after the script reads its
directory appears on the next invocation.

Each mean uses independent acquisition replicates at one fixed prefix. Prefixes
are nested and are never counted as additional replicates. SEM is sample standard
deviation divided by the square root of the number of finite values. A single
replicate has `NA` SEM. Nonfinite/unavailable metric values have `NA` cells and do
not enter that metric's mean; its finite sample count is always reported.

Missing result files mean **not recorded**, not failed. Physicality failures and
non-`OPTIMAL` statuses are counted separately; their finite errors remain in the
means and paired differences. `physical_accuracy_success` requires both the
saved error-target flag and physicality flag. For the historical full projection,
physicality does not require the newer per-site trace constraint, so this count
does not establish membership in the new strength-constrained class.

The primary paired comparisons include only the four full-family methods.
`historical_family` receives the graph and operator family and remains a separate
reference. Full-family errors include nuisance and false-positive coordinates.
Support and edge scores use preprojection canonical chi. `nonzero_*` uses the
configured numerical zero tolerance, not exact floating-point zero.

The marginal-error input and final support cutoff have different purposes. The
default `marginal_error=0.02` is a predeclared exploratory transfer from the earlier
one-qubit comparison, not a certified bound or a truth-tuned choice. Frozen replay
contracts record the settings that actually produced each result.

`total_learning_seconds` includes derivative estimation, coefficient inversion,
physical projection, and compilation within those stages. It excludes archive
I/O and shared trace conversion. Timings therefore describe learning-stage cost,
not total replay wall time. Small prefixes are separate resource pilots; the
planned primary comparison uses the final acquisition from all six sparse n9, six cloud
n9, and eight grid n16 replicates.
