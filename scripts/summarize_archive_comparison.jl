#!/usr/bin/env julia
# Summarize completed archive replays without loading measurements or running solvers.
# Run: julia --project=. scripts/summarize_archive_comparison.jl
# Edit config/archive_comparison.toml for campaigns; --input=PATH selects a replay.

module ArchiveComparisonSummary

using Printf
using SHA
using TOML

include(joinpath(@__DIR__, "common_workflow_helpers.jl"))

const REPOSITORY = normpath(joinpath(@__DIR__, ".."))
const DEFAULT_CONFIG = joinpath(REPOSITORY, "config", "archive_comparison.toml")
const FULL_METHODS = ["historical_full", "paper_mom", "comparison_mean", "comparison_refined"]
const METHODS = [FULL_METHODS; "historical_family"]
const BASELINES = ["historical_full", "paper_mom", "comparison_mean"]
const METRICS = [
    "raw_sitewise_error",
    "physical_sitewise_error",
    "raw_coefficient_linf",
    "physical_coefficient_linf",
    "raw_parameter_linf",
    "physical_parameter_linf",
    "physical_recovery_linf",
    "support_precision",
    "support_recall",
    "support_f1",
    "selected_support",
    "true_positive",
    "false_positive",
    "false_negative",
    "nonzero_precision",
    "nonzero_recall",
    "edge_precision",
    "edge_recall",
    "guarded_precision",
    "guarded_recall",
    "projection_seconds",
    "total_learning_seconds",
    "compilation_seconds",
    "learning_allocated_bytes",
    "process_maxrss_bytes",
    "trace_budget_violation",
    "minimum_block_eigenvalue",
    "sitewise_correction",
    "first_stage_ptm_residual",
    "final_ptm_residual",
    "historical_replay_difference",
]
const PAIRED_METRICS = [
    "raw_sitewise_error",
    "physical_sitewise_error",
    "raw_coefficient_linf",
    "physical_coefficient_linf",
    "physical_recovery_linf",
    "support_precision",
    "support_recall",
    "support_f1",
    "edge_precision",
    "edge_recall",
]
const HIGHER_IS_BETTER =
    Set(["support_precision", "support_recall", "support_f1", "edge_precision", "edge_recall"])
const ID_COLUMNS = [
    "campaign",
    "nqubits",
    "replicate",
    "shots_per_positive_time",
    "channel_uses",
    "method",
    "inference_task",
]

Base.@kwdef struct SummaryConfig
    config::String = DEFAULT_CONFIG
    input::Union{Nothing,String} = nothing
    output::Union{Nothing,String} = nothing
end

# ---------------------------------------------------------------------------
# Read and validate completed records, keeping absence distinct from failure
# ---------------------------------------------------------------------------

file_checksum(path) = bytes2hex(open(SHA.sha256, path))

function configuration_digest(configuration)
    io = IOBuffer()
    TOML.print(io, configuration; sorted = true)
    return bytes2hex(SHA.sha256(take!(io)))
end

function campaign_catalog(study)
    catalog = Dict{String,Any}()
    for (name, settings) in study["campaigns"]
        directory = normpath(joinpath(REPOSITORY, settings["run_directory"]))
        manifest_path = joinpath(directory, "manifest.toml")
        frozen_path = joinpath(directory, "input_config.toml")
        manifest = TOML.parsefile(manifest_path)
        frozen = TOML.parsefile(frozen_path)
        family = frozen["learning"]["query_mode"] == "model_family"
        catalog[name] = (;
            manifest,
            manifest_path,
            frozen_path,
            methods = family ? copy(METHODS) : copy(FULL_METHODS),
            final_prefix = maximum(manifest["shots_per_time"]),
        )
    end
    return catalog
end

function validate_record(row, path, campaign, replicate, prefix, method, catalog, digest)
    expected = Dict(
        "campaign" => campaign,
        "replicate" => replicate,
        "shots_per_positive_time" => prefix,
        "method" => method,
        "nqubits" => catalog.manifest["nqubits"],
        "contract_sha256" => digest,
        "channel_uses" => sum(min(prefix, n) for n in catalog.manifest["shots_per_time"]),
        "inference_task" =>
            method == "historical_family" ? "supplied_graph_and_operator_family" :
            "full_unknown_local_family",
    )
    for (key, value) in expected
        get(row, key, nothing) == value || error("record/path/provenance mismatch ($key): $path")
    end
    replicate in catalog.manifest["replicates"] || error("unknown acquisition replicate: $path")
    1 <= prefix <= catalog.final_prefix || error("prefix exceeds acquisition: $path")
    for key in ("physicality_ok", "refinement_used", "accuracy_target_met")
        !haskey(row, key) || row[key] isa Bool || error("non-boolean $key: $path")
    end
    coefficients = joinpath(dirname(path), "$method.coefficients.tsv")
    isfile(coefficients) || error("missing coefficient table: $coefficients")
    file_checksum(coefficients) == row["coefficients_sha256"] ||
        error("coefficient checksum mismatch: $coefficients")
    return nothing
end

function read_records(input, catalog)
    isdir(input) || error("no replay directory yet: $input")
    rows = Dict{String,Any}[]
    jobs = Set{Tuple{String,Int,Int}}()
    sources = Dict{String,Any}[]
    contracts = Dict{String,Any}()
    for campaign in sort!(collect(keys(catalog)))
        directory = joinpath(input, campaign)
        isdir(directory) || continue
        contract_path = joinpath(directory, "contract.toml")
        isfile(contract_path) || error("missing campaign contract: $contract_path")
        contract = TOML.parsefile(contract_path)
        contract["campaign"] == campaign || error("campaign contract name mismatch")
        acquisition = catalog[campaign]
        contract["manifest_sha256"] == file_checksum(acquisition.manifest_path) ||
            error("acquisition manifest differs from campaign contract: $campaign")
        contract["frozen_config_sha256"] == file_checksum(acquisition.frozen_path) ||
            error("frozen acquisition config differs from campaign contract: $campaign")
        contracts[campaign] = contract
        digest = configuration_digest(contract)
        push!(
            sources,
            Dict("path" => relpath(contract_path, input), "sha256" => file_checksum(contract_path)),
        )
        for name in sort!(readdir(directory))
            matched = match(r"^replicate_(\d+)\.N_(\d+)$", name)
            isnothing(matched) && continue
            job = joinpath(directory, name)
            isdir(job) || continue
            replicate, prefix = parse.(Int, matched.captures)
            replicate in acquisition.manifest["replicates"] || error("unknown job replicate: $job")
            1 <= prefix <= acquisition.final_prefix || error("invalid job prefix: $job")
            push!(jobs, (campaign, replicate, prefix))
            for method in acquisition.methods
                path = joinpath(job, "$method.toml")
                isfile(path) || continue
                row = TOML.parsefile(path)
                validate_record(row, path, campaign, replicate, prefix, method, acquisition, digest)
                row["source_file"] = replace(relpath(path, input), '\\' => '/')
                row["source_sha256"] = file_checksum(path)
                push!(rows, row)
                push!(sources, Dict("path" => row["source_file"], "sha256" => row["source_sha256"]))
                coefficients = joinpath(job, "$method.coefficients.tsv")
                push!(
                    sources,
                    Dict(
                        "path" => replace(relpath(coefficients, input), '\\' => '/'),
                        "sha256" => row["coefficients_sha256"],
                    ),
                )
            end
        end
    end
    sort!(
        rows;
        by = row -> (
            row["campaign"],
            row["shots_per_positive_time"],
            row["replicate"],
            findfirst(==(row["method"]), METHODS),
        ),
    )
    return (; rows, jobs, sources, contracts)
end

# ---------------------------------------------------------------------------
# Replicate statistics and paired gains; no conditioning on solver success
# ---------------------------------------------------------------------------

finite_number(value) = value isa Real && !(value isa Bool) && isfinite(value)

function mean_and_sem(values)
    n = length(values)
    n == 0 && return (n = 0, mean = missing, sem = missing)
    average = sum(values) / n
    sem = n > 1 ? sqrt(sum(abs2(value - average) for value in values) / (n * (n - 1))) : missing
    return (; n, mean = average, sem)
end

function metric_statistics(rows, metric)
    values = Float64[row[metric] for row in rows if finite_number(get(row, metric, missing))]
    return mean_and_sem(values)
end

function status_counts(rows, key)
    counts = Dict{String,Int}()
    for row in rows
        status = get(row, key, "missing")
        counts[status] = get(counts, status, 0) + 1
    end
    return join(["$status:$(counts[status])" for status in sort!(collect(keys(counts)))], ';')
end

function summary_rows(records, catalog, study)
    result = Dict{String,Any}[]
    for campaign in sort!(collect(keys(catalog)))
        acquisition = catalog[campaign]
        prefixes = Int[study["comparison"]["prefixes"]...]
        get(study["comparison"], "include_final", true) && push!(prefixes, acquisition.final_prefix)
        append!(prefixes, [job[3] for job in records.jobs if job[1] == campaign])
        sort!(unique!(prefixes))
        available = length(acquisition.manifest["replicates"])
        for prefix in prefixes, method in acquisition.methods
            selected = filter(
                row ->
                    row["campaign"] == campaign &&
                    row["shots_per_positive_time"] == prefix &&
                    row["method"] == method,
                records.rows,
            )
            observed_jobs = count(job -> job[1] == campaign && job[3] == prefix, records.jobs)
            physical_pass = count(row -> get(row, "physicality_ok", missing) === true, selected)
            physical_fail = count(row -> get(row, "physicality_ok", missing) === false, selected)
            optimal = count(row -> get(row, "projection_status", "") == "OPTIMAL", selected)
            status_missing = count(row -> isempty(get(row, "projection_status", "")), selected)
            row = Dict{String,Any}(
                "campaign" => campaign,
                "nqubits" => acquisition.manifest["nqubits"],
                "shots_per_positive_time" => prefix,
                "channel_uses" =>
                    sum(min(prefix, n) for n in acquisition.manifest["shots_per_time"]),
                "method" => method,
                "inference_task" =>
                    method == "historical_family" ? "supplied_graph_and_operator_family" :
                    "full_unknown_local_family",
                "available_replicates" => available,
                "observed_jobs" => observed_jobs,
                "recorded_results" => length(selected),
                "absent_results" => available - length(selected),
                "jobs_without_result" => observed_jobs - length(selected),
                "physicality_pass" => physical_pass,
                "physicality_fail" => physical_fail,
                "physicality_unknown" => length(selected) - physical_pass - physical_fail,
                "projection_optimal" => optimal,
                "projection_other" => length(selected) - optimal - status_missing,
                "projection_status_missing" => status_missing,
                "projection_status_counts" => status_counts(selected, "projection_status"),
                "refinement_status_counts" => status_counts(selected, "refinement_status"),
                "refinement_used" =>
                    count(row -> get(row, "refinement_used", false) === true, selected),
                "accuracy_target_met" =>
                    count(row -> get(row, "accuracy_target_met", false) === true, selected),
                "physical_accuracy_success" => count(
                    row ->
                        get(row, "accuracy_target_met", false) === true &&
                        get(row, "physicality_ok", false) === true,
                    selected,
                ),
            )
            for metric in METRICS
                statistics = metric_statistics(selected, metric)
                row[metric*"_n"] = statistics.n
                row[metric*"_mean"] = statistics.mean
                row[metric*"_sem"] = statistics.sem
            end
            push!(result, row)
        end
    end
    return result
end

function paired_rows(rows)
    result = Dict{String,Any}[]
    groups = sort!(unique([(row["campaign"], row["shots_per_positive_time"]) for row in rows]))
    for (campaign, prefix) in groups
        selected = filter(
            row -> row["campaign"] == campaign && row["shots_per_positive_time"] == prefix,
            rows,
        )
        for baseline in BASELINES, method in FULL_METHODS
            method == baseline && continue
            before = Dict(row["replicate"] => row for row in selected if row["method"] == baseline)
            after = Dict(row["replicate"] => row for row in selected if row["method"] == method)
            matched = sort!(collect(intersect(keys(before), keys(after))))
            for metric in PAIRED_METRICS
                finite = filter(
                    replicate ->
                        finite_number(get(before[replicate], metric, missing)) &&
                        finite_number(get(after[replicate], metric, missing)),
                    matched,
                )
                sign = metric in HIGHER_IS_BETTER ? -1 : 1
                gains = [
                    sign * (before[replicate][metric] - after[replicate][metric]) for
                    replicate in finite
                ]
                statistics = mean_and_sem(gains)
                push!(
                    result,
                    Dict{String,Any}(
                        "campaign" => campaign,
                        "nqubits" => first(selected)["nqubits"],
                        "shots_per_positive_time" => prefix,
                        "channel_uses" => first(selected)["channel_uses"],
                        "method" => method,
                        "baseline" => baseline,
                        "metric" => metric,
                        "gain_definition" =>
                            sign == 1 ? "baseline_minus_method" : "method_minus_baseline",
                        "matched_records" => length(matched),
                        "finite_pairs" => statistics.n,
                        "replicates" => join(finite, ','),
                        "gain_mean" => statistics.mean,
                        "gain_sem" => statistics.sem,
                        "both_physical" => count(
                            replicate ->
                                get(before[replicate], "physicality_ok", missing) === true &&
                                get(after[replicate], "physicality_ok", missing) === true,
                            finite,
                        ),
                    ),
                )
            end
        end
    end
    return result
end

# ---------------------------------------------------------------------------
# Tables and a readable report
# ---------------------------------------------------------------------------

function cell(value)
    ismissing(value) && return "NA"
    value isa AbstractFloat && !isfinite(value) && return "NA"
    value isa Union{AbstractDict,AbstractArray} && error("table fields must be scalar")
    text = string(value)
    any(character -> character in ('\t', '\n', '\r'), text) && error("unsupported table separator")
    return text
end

function write_rows(path, rows, leading)
    columns = copy(leading)
    extra = sort!(collect(setdiff(Set(key for row in rows for key in keys(row)), Set(columns))))
    append!(columns, extra)
    write_tsv(path, columns, ([cell(get(row, key, missing)) for key in columns] for row in rows))
end

format_number(value) = ismissing(value) ? "NA" : @sprintf("%.6g", value)

function formatted_metric(row, metric)
    average, sem = row[metric*"_mean"], row[metric*"_sem"]
    return "$(format_number(average)) +/- $(format_number(sem)) (n=$(row[metric * "_n"]))"
end

function write_report(path, records, summary, paired, catalog)
    open(path, "w") do io
        println(io, "Archived-measurement learning comparison")
        println(io, "=======================================\n")
        println(
            io,
            "Recorded completed methods: $(length(records.rows)). No simulation is performed by this script.",
        )
        println(
            io,
            "Means use independent acquisition replicates at one fixed campaign and prefix.",
        )
        println(io, "SEM = sample SD / sqrt(n); n < 2 gives NA, never zero. Prefixes are nested.")
        println(io, "Finite errors are retained even when physicality or a solver status fails.")
        println(
            io,
            "Absent result files are pending/not recorded, not established numerical failures.",
        )
        println(io, "A result may finish while this report is being built; rerun to include it.\n")
        println(io, "Methods and common scoring")
        println(io, "--------------------------")
        println(
            io,
            "historical_full: raw MoM, unthresholded inversion, historical physical projection.",
        )
        println(
            io,
            "paper_mom: identity-controlled MoM, local-sum threshold, sitewise physical projection.",
        )
        println(io, "comparison_mean: replace MoM by means; otherwise the paper_mom stages.")
        println(io, "comparison_refined: comparison_mean plus optional PTM-residual refinement.")
        println(
            io,
            "historical_family: supplied graph/operator family; a separate reference, excluded from paired comparisons.",
        )
        println(
            io,
            "The full methods use the same shots and retain all false-positive/nuisance coordinates.",
        )
        println(io, "E_site = max_i [2 sum_{P: i in supp(P)} |Delta h_P| +")
        println(io, "                  sum_{P,Q: i in supp(P) union supp(Q)} |Delta G_PQ|].")
        println(
            io,
            "E_coeff = max(||Delta h||_infinity, ||Delta G||_infinity), including ordered G entries.",
        )
        println(
            io,
            "Physical-parameter error additionally rescales canonical damping entries to physical rates.",
        )
        println(
            io,
            "physical_recovery_linf is max(E_coeff, physical-parameter error); it is not E_site.",
        )
        println(
            io,
            "Support and edge scores use preprojection chi, exclude the identity pair, and use fixed cutoffs.",
        )
        println(
            io,
            "The field named nonzero uses the configured truth_tolerance, not exact floating-point zero.",
        )
        println(io, "Guarded scores, when present, are supplemental historical_full diagnostics.")
        println(
            io,
            "An empty selected support has precision 1 by convention; recall/F1 reveal missed support.",
        )
        println(
            io,
            "The historical projection uses its original constraint/objective, not the newer sitewise criterion.",
        )
        println(
            io,
            "Thus its sitewise trace excess is reported, but is not automatically a physicality failure.",
        )
        println(
            io,
            "Solver status and physical feasibility are distinct; OPTIMAL alone is not a physicality check.",
        )
        println(
            io,
            "Learning timings include derivative estimation, inversion, projection, and their compilation.\n" *
            "They exclude archive I/O and shared trace conversion; wall-clock comparisons are descriptive.\n",
        )
        println(io, "Frozen replay settings")
        println(io, "----------------------")
        for campaign in sort!(collect(keys(records.contracts)))
            contract = records.contracts[campaign]
            settings = contract["analysis_configuration"]
            println(
                io,
                "$campaign: nu=$(settings["marginal_error"]), local-sum cutoff 2nu=$(2settings["marginal_error"]),",
            )
            println(
                io,
                "  support cutoff=$(contract["support_cutoff"]), zero tolerance=$(settings["truth_tolerance"]),",
            )
            println(
                io,
                "  groups=$(settings["groups"]), degree=$(settings["degree"]), contract=$(configuration_digest(contract)).",
            )
            println(
                io,
                "  marginal-error provenance: ",
                get(settings, "marginal_error_source", "not recorded"),
            )
        end
        println(
            io,
            "The configured marginal error is illustrative, not a verified confidence bound.",
        )
        println(
            io,
            "Support cutoffs are separate settings. Their performance is not used to retune nu.\n",
        )
        println(io, "Per-prefix results (mean +/- SEM)")
        println(io, "--------------------------------")
        for row in summary
            campaign = row["campaign"]
            prefix = row["shots_per_positive_time"]
            kind =
                prefix == catalog[campaign].final_prefix ? "final acquisition" :
                "nested prefix/pilot"
            println(
                io,
                "\n$campaign N=$prefix uses=$(row["channel_uses"]) [$kind] $(row["method"])",
            )
            println(
                io,
                "  completed=$(row["recorded_results"])/$(row["available_replicates"]) available acquisitions; ",
                "absent=$(row["absent_results"]), observed jobs without this result=$(row["jobs_without_result"]).",
            )
            row["recorded_results"] == 0 && continue
            println(
                io,
                "  physicality pass/fail/unknown=$(row["physicality_pass"])/$(row["physicality_fail"])/$(row["physicality_unknown"]); ",
                "projection OPTIMAL/other/missing=$(row["projection_optimal"])/$(row["projection_other"])/$(row["projection_status_missing"]).",
            )
            println(
                io,
                "  solver statuses: ",
                row["projection_status_counts"],
                "; refinement: ",
                row["refinement_status_counts"],
            )
            println(
                io,
                "  E_site raw: ",
                formatted_metric(row, "raw_sitewise_error"),
                "; physical: ",
                formatted_metric(row, "physical_sitewise_error"),
            )
            println(io, "  E_coeff physical: ", formatted_metric(row, "physical_coefficient_linf"))
            println(io, "  physical recovery: ", formatted_metric(row, "physical_recovery_linf"))
            println(
                io,
                "  support precision: ",
                formatted_metric(row, "support_precision"),
                "; recall: ",
                formatted_metric(row, "support_recall"),
            )
            println(
                io,
                "  refinement accepted=$(row["refinement_used"]); error-target-only count=$(row["accuracy_target_met"]); ",
                "error target and physicality passed=$(row["physical_accuracy_success"]).",
            )
        end
        println(io, "\nPaired gains in physical E_site")
        println(io, "-----------------------------")
        println(
            io,
            "Positive = lower error for the named method. Only matched finite replicates enter each pair.",
        )
        println(
            io,
            "No significance or sample-complexity conclusion follows from a single replicate.",
        )
        for row in paired
            row["metric"] == "physical_sitewise_error" && row["finite_pairs"] > 0 || continue
            println(
                io,
                "$(row["campaign"]) N=$(row["shots_per_positive_time"]) $(row["method"]) vs $(row["baseline"]): ",
                "$(format_number(row["gain_mean"])) +/- $(format_number(row["gain_sem"])) ",
                "(n=$(row["finite_pairs"]), both physical=$(row["both_physical"])).",
            )
        end
        println(
            io,
            "\nFiles: replicates.tsv preserves scalar results; summary.tsv has finite n/mean/SEM;",
        )
        println(
            io,
            "paired.tsv records gain direction and matched IDs; sources.tsv fingerprints the exact inputs.",
        )
        println(
            io,
            "No pooling across campaigns, prefixes, methods, or graph regions is used to increase n.",
        )
    end
end

function summarize(config::SummaryConfig)
    study = TOML.parsefile(config.config)
    input =
        isnothing(config.input) ? normpath(joinpath(REPOSITORY, study["comparison"]["output"])) :
        abspath(config.input)
    output = isnothing(config.output) ? input : abspath(config.output)
    acquisition_root = lowercase(replace(joinpath(REPOSITORY, "runs"), '\\' => '/'))
    normalized = lowercase(replace(normpath(output), '\\' => '/'))
    (normalized == acquisition_root || startswith(normalized, acquisition_root * "/")) &&
        error("summary output must be outside runs/")
    catalog = campaign_catalog(study)
    records = read_records(input, catalog)
    summary = summary_rows(records, catalog, study)
    paired = paired_rows(records.rows)
    mkpath(output)
    write_rows(joinpath(output, "replicates.tsv"), records.rows, ID_COLUMNS)
    write_rows(
        joinpath(output, "summary.tsv"),
        summary,
        [
            "campaign",
            "nqubits",
            "shots_per_positive_time",
            "channel_uses",
            "method",
            "inference_task",
            "available_replicates",
            "observed_jobs",
            "recorded_results",
            "absent_results",
            "jobs_without_result",
        ],
    )
    write_rows(
        joinpath(output, "paired.tsv"),
        paired,
        [
            "campaign",
            "nqubits",
            "shots_per_positive_time",
            "channel_uses",
            "method",
            "baseline",
            "metric",
            "gain_definition",
            "matched_records",
            "finite_pairs",
            "replicates",
            "gain_mean",
            "gain_sem",
            "both_physical",
        ],
    )
    write_rows(joinpath(output, "sources.tsv"), records.sources, ["path", "sha256"])
    write_report(joinpath(output, "REPORT.txt"), records, summary, paired, catalog)
    println("Summarized $(length(records.rows)) completed method records in $output")
    return (; records, summary, paired)
end

const HELP = """
Summarize completed archive comparisons; does not run simulations or solvers.

Usage: julia --project=. scripts/summarize_archive_comparison.jl [options]

  --config=PATH   campaign configuration (default: config/archive_comparison.toml)
  --input=PATH    replay directory (default: configured comparison output)
  --output=PATH   summary directory (default: input directory)
  -h, --help     show this help

Writes replicates.tsv, summary.tsv, paired.tsv, sources.tsv and REPORT.txt.
Only these derived summaries are replaced. Acquisition files and method TOMLs are read-only.
Missing methods remain unrecorded; one-replicate pilot SEMs are NA.
"""

function parse_config(arguments)
    config = SummaryConfig()
    seen = Set{String}()
    for argument in arguments
        pieces = split(argument, '='; limit = 2)
        length(pieces) == 2 || throw(ArgumentError("expected --key=value: $argument"))
        key, value = pieces
        key in seen && throw(ArgumentError("duplicate option: $key"))
        push!(seen, key)
        if key == "--config"
            config = replace_config(config; config = abspath(value))
        elseif key == "--input"
            config = replace_config(config; input = abspath(value))
        elseif key == "--output"
            config = replace_config(config; output = abspath(value))
        else
            throw(ArgumentError("unknown option: $key"))
        end
    end
    return config
end

function main(arguments = ARGS)
    any(in(("-h", "--help")), arguments) && (println(HELP); return nothing)
    return summarize(parse_config(arguments))
end

end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && ArchiveComparisonSummary.main()
