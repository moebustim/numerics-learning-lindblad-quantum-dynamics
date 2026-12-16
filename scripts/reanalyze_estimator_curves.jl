#!/usr/bin/env julia
# Reuse immutable acquisition archives at every original checkpoint. No simulation or SDP.
# Run: julia +1.12.6 --project=. -t 1 scripts/reanalyze_estimator_curves.jl
# Pilot: append --campaign=sparse_n9 --replicates=1 --prefixes=512 --output=...
# Publish the verified complete compact bundle separately with --publish-only.

module EstimatorCurves

using Dates
using LearningLindbladian
using LinearAlgebra
using SHA
using TOML

include(joinpath(@__DIR__, "reanalyze_learning_methods.jl"))
const Replay = ArchiveLearningComparison
const ROOT = Replay.REPOSITORY
const DEFAULT_OUTPUT = joinpath(ROOT, "reproduced", "estimator_curves_2026-11-05")
const PUBLIC_OUTPUT = joinpath(ROOT, "reproducibility", "data", "improved_learning")
const CAMPAIGNS = ["sparse_n9", "cloud_n9", "grid_n16"]
const REFERENCE_NAMES =
    Dict("sparse_n9" => "gapped_n9", "cloud_n9" => "cloud_n9", "grid_n16" => "grid_n16")
const METHODS = ["historical_raw_mom", "controlled_mom", "controlled_mean"]
const TRACE_REQUESTS = (
    (aggregation = :mom, identity_control = false),
    (aggregation = :mom, identity_control = true),
    (aggregation = :mean, identity_control = true),
)
const METRICS = [
    "raw_recovery_linf",
    "projected_recovery_linf",
    "raw_coefficient_linf",
    "projected_coefficient_linf",
    "raw_parameter_linf",
    "projected_parameter_linf",
    "raw_sitewise_error",
    "projected_sitewise_error",
    "chi_linf",
    "support_precision",
    "support_recall",
    "support_f1",
    "selected_support",
    "true_positive",
    "false_positive",
    "false_negative",
]
const KEYS = [
    "campaign",
    "method",
    "checkpoint_index",
    "shots_per_positive_time",
    "total_shots_per_replicate",
]
const ROW_COLUMNS = [
    KEYS;
    "replicate";
    METRICS;
    "historical_parity_max_abs";
    "final_diagnostic_parity_max_abs";
    "checkpoint_sha256";
    "source_inventory_sha256"
]
const AGGREGATE_COLUMNS =
    [KEYS; "replicates"; [metric * suffix for metric in METRICS for suffix in ("_mean", "_sem")]]
const BUNDLE_FILES = ["per_replicate.tsv", "aggregate.tsv", "provenance.toml"]
const VERIFIED_FILES = Dict{String,Tuple{Float64,Float64,Int64,String}}()

function verified_checksum(path)
    isfile(path) && isfile(path * ".sha256") || error("missing checksummed file: $path")
    expected = strip(read(path * ".sha256", String))
    information = stat(path)
    signature = (information.mtime, information.ctime, information.size, expected)
    if get(VERIFIED_FILES, path, nothing) != signature
        Replay.file_checksum(path) == expected || error("checksum mismatch: $path")
        VERIFIED_FILES[path] = signature
    end
    return expected
end

function read_result(path, contract_hash)
    verified_checksum(path)
    stored = TOML.parsefile(path)
    stored["contract_sha256"] == contract_hash || error("analysis contract changed: $path")
    checkpoint_hash = verified_checksum(joinpath(dirname(path), "accumulator.h5"))
    all(row["checkpoint_sha256"] == checkpoint_hash for row in stored["rows"]) ||
        error("result and snapshot checksums differ: $path")
    return stored
end

function read_table(path)
    lines = readlines(path)
    header = String.(split(first(lines), '\t'))
    return [Dict(zip(header, String.(split(line, '\t')))) for line in lines[2:end]]
end

function write_table(path, columns, rows)
    Replay.atomic_text(path) do io
        println(io, join(columns, '\t'))
        for row in rows
            println(io, join((row[column] for column in columns), '\t'))
        end
    end
end

function mean_sem(values)
    isempty(values) && error("cannot aggregate an empty cell")
    all(isnan, values) && return (NaN, NaN)
    all(isfinite, values) || error("mixed missing/nonfinite aggregate values")
    average = sum(values) / length(values)
    sem =
        length(values) == 1 ? NaN :
        sqrt(sum(abs2(value - average) for value in values) / (length(values) - 1) / length(values))
    return average, sem
end

function aggregate_rows(rows)
    output = Dict{String,Any}[]
    for campaign in CAMPAIGNS, method in METHODS
        selected = filter(row -> row["campaign"] == campaign && row["method"] == method, rows)
        for prefix in sort!(unique(row["shots_per_positive_time"] for row in selected))
            cell = filter(row -> row["shots_per_positive_time"] == prefix, selected)
            row = Dict{String,Any}(key => first(cell)[key] for key in KEYS)
            row["replicates"] = length(cell)
            for metric in METRICS
                average, sem = mean_sem([value[metric] for value in cell])
                row[metric*"_mean"], row[metric*"_sem"] = average, sem
            end
            push!(output, row)
        end
    end
    return output
end

function parity!(row, pairs; field, tolerance = 1e-9)
    differences = [abs(Float64(row[key]) - Float64(value)) for (key, value) in pairs]
    difference = maximum(differences)
    isfinite(difference) && difference <= tolerance || error("$field failed: $difference")
    row[field] = difference
    return difference
end

function load_campaign(name)
    reference = joinpath(ROOT, "reproducibility", "data", REFERENCE_NAMES[name])
    original = TOML.parsefile(joinpath(reference, "analysis.toml"))
    config = Replay.ReplayConfig(; campaign = name, prefixes = Int[original["checkpoints"]...])
    campaign = Replay.load_campaign(config)
    campaign.replicas == original["replicates"] || error("original replicate list differs")
    campaign.prefixes == original["checkpoints"] || error("original checkpoints differ")
    _, truth_h, truth_G, _ = Replay.build_model(campaign.frozen)
    truth_chi, _, _ = Replay.LL._canonical_chi(truth_h, truth_G)
    diagnostic_name =
        name == "sparse_n9" ? "raw_diagnostics.toml" : "family_estimator_ablation.toml"
    diagnostic_path =
        joinpath(ROOT, "reproduced", "archive_comparison_2026-11-05", name, diagnostic_name)
    diagnostic = TOML.parsefile(diagnostic_path)
    diagnostic["status"] == "complete" || error("independent final diagnostics are incomplete")
    return (;
        campaign...,
        name,
        reference,
        original,
        truth_h,
        truth_G,
        truth_chi,
        components = campaign.components,
        historical = read_table(joinpath(reference, "summary.tsv")),
        diagnostic,
        diagnostic_path,
    )
end

function campaign_metadata(campaign)
    sparse = campaign.name == "sparse_n9"
    manifest_path = joinpath(campaign.directory, "manifest.toml")
    metadata = Dict{String,Any}(
        "run_directory" => replace(relpath(campaign.directory, ROOT), '\\' => '/'),
        "nqubits" => campaign.manifest.nqubits,
        "locality" => campaign.manifest.locality,
        "original_checkpoints" => campaign.prefixes,
        "original_replicates" => campaign.replicas,
        "times" => campaign.manifest.times,
        "shots_per_time" => campaign.manifest.shots_per_time,
        "groups" => 7,
        "degree" => 1,
        "exact_zero" => true,
        "exact_intercept" => true,
        "trace_preservation" => true,
        "new_acquisition" => false,
        "physical_sdp" => false,
        "inference_task" =>
            sparse ? "full_canonical_support_before_projection" :
            "supplied_graph_and_operator_family",
        "recovery" =>
            sparse ? "full_canonical_inverse_with_local_sum_threshold_for_controlled_methods" :
            "recover_supplied_support_coefficients",
        "projection" => sparse ? "none" : "project_to_model_family",
        "support_cutoff" => sparse ? 0.115 : NaN,
        "marginal_error" => sparse ? 0.02 : 0.0,
        "thresholding" => sparse,
        "historical_method_marginal_error" => 0.0,
        "marginal_error_status" => "Fixed before these curves; illustrative, not a certified confidence bound.",
        "accuracy_target_linf" => sparse ? NaN : campaign.original["accuracy_target_linf"],
        "interval_midpoint_recovery_linf" =>
            sparse ? NaN : campaign.original["interval_midpoint_recovery_linf"],
        "manifest_sha256" => Replay.file_checksum(manifest_path),
        "frozen_config_sha256" =>
            Replay.file_checksum(joinpath(campaign.directory, "input_config.toml")),
        "historical_summary_sha256" =>
            Replay.file_checksum(joinpath(campaign.reference, "summary.tsv")),
        "historical_analysis_sha256" =>
            Replay.file_checksum(joinpath(campaign.reference, "analysis.toml")),
        "acquisition_config_hash" => campaign.manifest.config_hash,
        "acquisition_model_hash" => campaign.manifest.model_hash,
        "final_diagnostic_sha256" => Replay.file_checksum(campaign.diagnostic_path),
    )
    return metadata
end

function provenance(campaigns)
    checksums = Replay.implementation_checksums()
    checksums["scripts/reanalyze_estimator_curves.jl"] = Replay.file_checksum(@__FILE__)
    return Dict{String,Any}(
        "schema_version" => 1,
        "new_acquisition" => false,
        "physical_sdp" => false,
        "scope" => "Paired estimator curves from immutable shots. Family panels are matched-prior ablations, not the full paper algorithm. Sparse panels stop before physical projection.",
        "aggregation" => "Seven disjoint groups, shot j assigned to mod1(j,7); mean pools all group sums/counts.",
        "recovery_error_formula" => "max(canonical h Linf, canonical G Linf, per-site/per-edge physical-parameter Linf)",
        "support_semantics" => "Ordered nonidentity chi coordinates with magnitude strictly greater than 0.115; truth tolerance 1e-12.",
        "uncertainty" => "Sample standard deviation divided by sqrt(number of independent acquisition replicates).",
        "julia_version" => string(VERSION),
        "julia_threads" => Threads.nthreads(),
        "blas_threads" => BLAS.get_num_threads(),
        "implementation_sha256" => checksums,
        "configuration_sha256" => Replay.file_checksum(Replay.DEFAULT_CONFIG),
        "reference_bundle_sha256" => Replay.file_checksum(
            joinpath(ROOT, "reproducibility", "estimator_reference_manifest.toml"),
        ),
        "campaigns" => Dict(campaign.name => campaign_metadata(campaign) for campaign in campaigns),
    )
end

function verify_historical!(row, campaign)
    row["method"] == "historical_raw_mom" || return
    reference = only(
        filter(campaign.historical) do value
            parse(Int, value["replicate"]) == row["replicate"] &&
                parse(Int, value["shots_per_positive_time"]) == row["shots_per_positive_time"] &&
                (
                    campaign.name != "sparse_n9" || (
                        value["scope"] == "replicate" &&
                        value["algorithm"] == "algorithm1_threshold"
                    )
                )
        end,
    )
    pairs = if campaign.name == "sparse_n9"
        mapping = [
            "support_precision" => "precision",
            "support_recall" => "recall",
            "support_f1" => "f1",
            "selected_support" => "selected",
            "true_positive" => "true_positive",
            "false_positive" => "false_positive",
            "false_negative" => "false_negative",
            "chi_linf" => "chi_linf",
        ]
        [key => parse(Float64, reference[old]) for (key, old) in mapping]
    else
        [
            key => parse(Float64, reference[key]) for
            key in ("raw_recovery_linf", "projected_recovery_linf")
        ]
    end
    parity!(row, pairs; field = "historical_parity_max_abs")
end

function verify_final!(row, campaign)
    row["shots_per_positive_time"] == last(campaign.prefixes) || return
    method_index = findfirst(==(row["method"]), METHODS)
    sparse = campaign.name == "sparse_n9"
    old_method =
        sparse ? ["historical_full", "paper_mom", "comparison_mean"][method_index] :
        ["raw_mom", "controlled_mom", "controlled_mean"][method_index]
    reference = only(
        filter(
            value -> value["replicate"] == row["replicate"] && value["method"] == old_method,
            campaign.diagnostic["replicates"],
        ),
    )
    mapping = [
        "raw_coefficient_linf" => "raw_coefficient_linf",
        "raw_parameter_linf" => "raw_parameter_linf",
        "raw_sitewise_error" => "raw_sitewise_error",
    ]
    append!(
        mapping,
        sparse ?
        [
            "support_precision" => "support_precision",
            "support_recall" => "support_recall",
            "false_positive" => "support_false_positive",
            "false_negative" => "support_false_negative",
        ] :
        [
            "raw_recovery_linf" => "raw_recovery_linf",
            "projected_recovery_linf" => "physical_recovery_linf",
            "projected_sitewise_error" => "physical_sitewise_error",
        ],
    )
    parity!(
        row,
        [key => reference[old] for (key, old) in mapping];
        field = "final_diagnostic_parity_max_abs",
    )
end

function score(
    accumulator::WorkflowAccumulator,
    campaign,
    replicate,
    prefix,
    method,
    checkpoint_hash,
    inventory_hash;
    verify_references = true,
)
    controlled = method != "historical_raw_mom"
    traces = workflow_traces(
        accumulator;
        aggregation = method == "controlled_mean" ? :mean : :mom,
        identity_control = controlled,
    )
    return score(
        traces,
        campaign,
        replicate,
        prefix,
        method,
        checkpoint_hash,
        inventory_hash;
        verify_references,
    )
end

function score(
    traces::PTMTimeTraces,
    campaign,
    replicate,
    prefix,
    method,
    checkpoint_hash,
    inventory_hash;
    verify_references = true,
)
    controlled = method != "historical_raw_mom"
    sparse = campaign.name == "sparse_n9"
    raw, projected = if sparse
        ptm = estimate_ptm_derivatives(traces; degree = 1, exact_intercept = true)
        coefficients =
            controlled ? recover_thresholded_coefficients(ptm; marginal_error = 0.02) :
            recover_lindbladian_coefficients(ptm)
        coefficients, nothing
    else
        coefficients, physical, _ = Replay.learn_method("historical_family", traces, campaign)
        coefficients, physical
    end
    row = Dict{String,Any}(metric => NaN for metric in METRICS)
    merge!(
        row,
        Dict(
            "campaign" => campaign.name,
            "method" => method,
            "replicate" => replicate,
            "checkpoint_index" => findfirst(==(prefix), campaign.prefixes),
            "shots_per_positive_time" => prefix,
            "total_shots_per_replicate" => sum(min.(prefix, campaign.manifest.shots_per_time)),
            "checkpoint_sha256" => checkpoint_hash,
            "source_inventory_sha256" => inventory_hash,
            "historical_parity_max_abs" => NaN,
            "final_diagnostic_parity_max_abs" => NaN,
        ),
    )
    for (name, estimate) in (("raw", raw), ("projected", projected))
        isnothing(estimate) && continue
        h_error, g_error = Replay.coefficient_errors(estimate, campaign.truth_h, campaign.truth_G)
        parameter_error = Replay.physical_parameter_errors(estimate, campaign.components).linf
        row[name*"_coefficient_linf"] = max(h_error, g_error)
        row[name*"_parameter_linf"] = parameter_error
        row[name*"_recovery_linf"] = max(h_error, g_error, parameter_error)
        row[name*"_sitewise_error"] = sitewise_coefficient_error(
            campaign.manifest.nqubits,
            estimate.hamiltonian,
            estimate.dissipative,
            campaign.truth_h,
            campaign.truth_G,
        )
    end
    if sparse
        support = Replay.support_diagnostics(raw.chi, campaign.truth_chi, 0.115, 1e-12)
        for key in (
            "support_precision",
            "support_recall",
            "support_f1",
            "selected_support",
            "true_positive",
            "false_positive",
            "false_negative",
        )
            row[key] = getproperty(support, Symbol(key))
        end
        row["chi_linf"] = maximum(
            abs(get(raw.chi, pair, 0.0 + 0.0im) - get(campaign.truth_chi, pair, 0.0 + 0.0im))
            for pair in union(keys(raw.chi), keys(campaign.truth_chi)) if
            !isempty(pair[1].sites) || !isempty(pair[2].sites)
        )
    end
    if verify_references
        verify_historical!(row, campaign)
        verify_final!(row, campaign)
    end
    return row
end

checkpoint_directory(output, name, replicate, prefix) = joinpath(
    output,
    "checkpoints",
    name,
    "replicate_$(lpad(replicate, 5, '0')).N_$(lpad(prefix, 10, '0'))",
)

function source_inventory(accumulator)
    lines = [
        identity * "\t" * accumulator.completed_chunks[identity] for
        identity in sort!(collect(keys(accumulator.completed_chunks)))
    ]
    return bytes2hex(SHA.sha256(codeunits(join(lines, '\n') * "\n")))
end

function validate_checkpoint(accumulator, campaign, replicate, prefix)
    accumulator.replicate == replicate || error("checkpoint replicate mismatch")
    accumulator.exact_zero && accumulator.trace_preservation ||
        error("checkpoint analytic rules differ")
    vec(sum(accumulator.counts; dims = 1)) == min.(prefix, campaign.manifest.shots_per_time) ||
        error("checkpoint prefix mismatch")
end

function collect_rows(output, campaigns, contract_hash; verify_references = true)
    rows = Dict{String,Any}[]
    for campaign in campaigns, replicate in campaign.replicas, prefix in campaign.prefixes
        path =
            joinpath(checkpoint_directory(output, campaign.name, replicate, prefix), "results.toml")
        isfile(path) || continue
        stored = read_result(path, contract_hash)
        length(stored["rows"]) == length(METHODS) || error("incomplete checkpoint result")
        for row in stored["rows"]
            row["campaign"] == campaign.name &&
            row["replicate"] == replicate &&
            row["shots_per_positive_time"] == prefix || error("misplaced result row")
            if verify_references
                verify_historical!(row, campaign)
                verify_final!(row, campaign)
            end
            push!(rows, row)
        end
        Set(row["method"] for row in stored["rows"]) == Set(METHODS) ||
            error("method coverage differs")
    end
    return rows
end

function write_bundle(output, rows, metadata, campaigns)
    expected = sum(
        length(campaign.prefixes) * length(campaign.replicas) * length(METHODS) for
        campaign in campaigns
    )
    metadata = deepcopy(metadata)
    metadata["status"] = length(rows) == expected ? "complete" : "partial"
    metadata["expected_rows"] = expected
    metadata["completed_rows"] = length(rows)
    write_table(joinpath(output, "per_replicate.tsv"), ROW_COLUMNS, rows)
    write_table(joinpath(output, "aggregate.tsv"), AGGREGATE_COLUMNS, aggregate_rows(rows))
    Replay.atomic_toml(joinpath(output, "provenance.toml"), metadata)
    files = Dict{String,Any}[]
    for name in BUNDLE_FILES
        path = joinpath(output, name)
        record = Dict{String,Any}(
            "path" => name,
            "sha256" => Replay.file_checksum(path),
            "bytes" => filesize(path),
        )
        if endswith(name, ".tsv")
            lines = readlines(path)
            record["columns"], record["rows"] =
                String.(split(first(lines), '\t')), length(lines) - 1
        end
        push!(files, record)
    end
    Replay.atomic_toml(
        joinpath(output, "manifest.toml"),
        Dict(
            "schema_version" => 1,
            "status" => metadata["status"],
            "reference_bundle_sha256" => metadata["reference_bundle_sha256"],
            "files" => files,
        ),
    )
    return metadata["status"] == "complete"
end

function run_campaign(
    campaign,
    replicas,
    prefixes,
    output,
    contract_hash,
    save_bundle;
    verify_references = true,
)
    for replicate in replicas
        accumulator = nothing
        for prefix in prefixes
            directory = checkpoint_directory(output, campaign.name, replicate, prefix)
            result_path = joinpath(directory, "results.toml")
            if isfile(result_path)
                read_result(result_path, contract_hash)
                continue
            end
            mkpath(directory)
            checkpoint = joinpath(directory, "accumulator.h5")
            if isfile(checkpoint)
                accumulator = nothing
                GC.gc()
                accumulator = read_workflow_accumulator(checkpoint, campaign.manifest; groups = 7)
            else
                if isnothing(accumulator)
                    previous = filter(
                        value ->
                            value < prefix && isfile(
                                joinpath(
                                    checkpoint_directory(output, campaign.name, replicate, value),
                                    "accumulator.h5",
                                ),
                            ),
                        campaign.prefixes,
                    )
                    accumulator =
                        isempty(previous) ?
                        WorkflowAccumulator(
                            campaign.manifest;
                            groups = 7,
                            exact_zero = true,
                            trace_preservation = true,
                        ) :
                        read_workflow_accumulator(
                            joinpath(
                                checkpoint_directory(
                                    output,
                                    campaign.name,
                                    replicate,
                                    last(previous),
                                ),
                                "accumulator.h5",
                            ),
                            campaign.manifest;
                            groups = 7,
                        )
                end
                Sys.free_memory() >= 600 * 1024^2 ||
                    error("free memory below 600 MiB; safe to resume")
                extend_workflow_prefix!(
                    accumulator,
                    campaign.directory,
                    campaign.manifest,
                    replicate,
                    prefix,
                )
                write_workflow_accumulator(checkpoint, accumulator)
            end
            validate_checkpoint(accumulator, campaign, replicate, prefix)
            checksum = Replay.file_checksum(checkpoint)
            inventory_hash = source_inventory(accumulator)
            traces = workflow_traces(accumulator, TRACE_REQUESTS)
            rows = [
                score(
                    method_traces,
                    campaign,
                    replicate,
                    prefix,
                    method,
                    checksum,
                    inventory_hash;
                    verify_references,
                ) for (method, method_traces) in zip(METHODS, traces)
            ]
            Replay.atomic_toml(
                result_path,
                Dict(
                    "contract_sha256" => contract_hash,
                    "rows" => rows,
                    "source_chunk_count" => length(accumulator.completed_chunks),
                    "completed_utc" => string(Dates.now(Dates.UTC)),
                    "process_maxrss_bytes" => Sys.maxrss(),
                ),
            )
            Replay.LL._write_checksum(result_path, Replay.file_checksum(result_path))
            save_bundle()
            println(
                "$(campaign.name) replicate=$replicate N=$prefix complete; maxrss=$(Sys.maxrss())",
            )
            flush(stdout)
            GC.gc()
        end
        accumulator = nothing
        GC.gc()
    end
end

function parse_options(arguments)
    options =
        Dict("campaign" => "all", "replicates" => "", "prefixes" => "", "output" => DEFAULT_OUTPUT)
    flags = Set{String}()
    for argument in arguments
        if argument in ("--dry-run", "--publish-only")
            push!(flags, argument)
        else
            parts = split(argument, '='; limit = 2)
            length(parts) == 2 && startswith(parts[1], "--") || error("use --option=value")
            key = parts[1][3:end]
            haskey(options, key) || error("unknown option $key")
            options[key] = parts[2]
        end
    end
    selected = options["campaign"] == "all" ? CAMPAIGNS : [options["campaign"]]
    all(in(CAMPAIGNS), selected) || error("unknown campaign")
    output = abspath(options["output"])
    normalized = lowercase(replace(output, '\\' => '/'))
    for forbidden in (joinpath(ROOT, "runs"), joinpath(ROOT, "reproducibility", "data"))
        root = lowercase(replace(forbidden, '\\' => '/'))
        (normalized == root || startswith(normalized, root * "/")) &&
            error("working output must be outside raw and public data")
    end
    return (; options, flags, selected, output)
end

function main(arguments = ARGS)
    BLAS.set_num_threads(1)
    settings = parse_options(arguments)
    campaigns = load_campaign.(CAMPAIGNS)
    metadata = provenance(campaigns)
    contract_io = IOBuffer()
    TOML.print(contract_io, metadata; sorted = true)
    contract_hash = bytes2hex(SHA.sha256(take!(contract_io)))
    save_bundle() = write_bundle(
        settings.output,
        collect_rows(settings.output, campaigns, contract_hash),
        metadata,
        campaigns,
    )
    if "--dry-run" in settings.flags
        TOML.print(stdout, metadata; sorted = true)
        return
    end
    mkpath(settings.output)
    if "--publish-only" in settings.flags
        save_bundle() ||
            error("all original checkpoints and replicates must pass before publication")
        # Refuse to replace an existing frozen result, including a partially copied bundle.
        for name in [BUNDLE_FILES; "manifest.toml"]
            source, destination = joinpath(settings.output, name), joinpath(PUBLIC_OUTPUT, name)
            isfile(destination) &&
                Replay.file_checksum(source) != Replay.file_checksum(destination) &&
                error("existing public file differs: $destination")
        end
        mkpath(PUBLIC_OUTPUT)
        for name in [BUNDLE_FILES; "manifest.toml"]
            source, destination = joinpath(settings.output, name), joinpath(PUBLIC_OUTPUT, name)
            isfile(destination) || cp(source, destination)
            Replay.file_checksum(source) == Replay.file_checksum(destination) ||
                error("publication checksum mismatch")
        end
        println("Published verified compact curves to $PUBLIC_OUTPUT")
        return
    end
    for campaign in campaigns
        campaign.name in settings.selected || continue
        replicas =
            isempty(settings.options["replicates"]) ? campaign.replicas :
            parse.(Int, split(settings.options["replicates"], ','))
        prefixes =
            isempty(settings.options["prefixes"]) ? campaign.prefixes :
            parse.(Int, split(settings.options["prefixes"], ','))
        allunique(replicas) && all(in(campaign.replicas), replicas) || error("invalid replicates")
        allunique(prefixes) && issorted(prefixes) && all(in(campaign.prefixes), prefixes) ||
            error("prefixes must be increasing original checkpoints")
        run_campaign(campaign, replicas, prefixes, settings.output, contract_hash, save_bundle)
    end
    complete = save_bundle()
    println(
        complete ?
        "All original curves complete and verified; use --publish-only to copy compact outputs." :
        "Selected pilot complete; full bundle remains partial.",
    )
end

end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && EstimatorCurves.main()
