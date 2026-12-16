#!/usr/bin/env julia
# Replay immutable shadow archives through paired learning methods, without simulation.
# Run: julia --project=. -t 2 scripts/reanalyze_learning_methods.jl --campaign=sparse_n9
# Edit config/archive_comparison.toml; use --prefixes=512 --replicates=1 for a pilot.

module ArchiveLearningComparison

using Dates
using HDF5
using LearningLindbladian
using LinearAlgebra
using Printf
using SHA
using TOML

include(joinpath(@__DIR__, "common_lindblad_experiments.jl"))
include(joinpath(@__DIR__, "common_workflow_helpers.jl"))

const REPOSITORY = normpath(joinpath(@__DIR__, ".."))
const DEFAULT_CONFIG = joinpath(REPOSITORY, "config", "archive_comparison.toml")
const FULL_METHODS = ["historical_full", "paper_mom", "comparison_mean", "comparison_refined"]

# ---------------------------------------------------------------------------
# Frozen configuration and restart metadata
# ---------------------------------------------------------------------------

Base.@kwdef struct ReplayConfig
    config::String = DEFAULT_CONFIG
    campaign::String = "sparse_n9"
    replicates::Vector{Int} = Int[]
    prefixes::Vector{Int} = Int[]
    methods::Vector{String} = String[]
    output::Union{Nothing,String} = nothing
    accumulate_only::Bool = false
    dry_run::Bool = false
end

file_checksum(path) = bytes2hex(open(SHA.sha256, path))

function implementation_checksums()
    names = [
        joinpath("src", name) for
        name in readdir(joinpath(REPOSITORY, "src")) if endswith(name, ".jl")
    ]
    append!(
        names,
        [
            "Project.toml",
            "Manifest.toml",
            joinpath("scripts", basename(@__FILE__)),
            joinpath("scripts", "common_lindblad_experiments.jl"),
            joinpath("scripts", "common_workflow_helpers.jl"),
        ],
    )
    return Dict(
        replace(name, '\\' => '/') => file_checksum(joinpath(REPOSITORY, name)) for name in names
    )
end

function atomic_toml(path, values)
    mkpath(dirname(path))
    atomic_text(path) do io
        TOML.print(io, values; sorted = true)
    end
    return nothing
end

function load_campaign(config::ReplayConfig)
    study = TOML.parsefile(config.config)
    settings = study["comparison"]
    campaigns = study["campaigns"]
    haskey(campaigns, config.campaign) || error("unknown campaign $(config.campaign)")
    campaign = campaigns[config.campaign]
    directory = normpath(joinpath(REPOSITORY, campaign["run_directory"]))
    manifest = read_run_manifest(joinpath(directory, "manifest.toml"))
    frozen = TOML.parsefile(joinpath(directory, "input_config.toml"))
    settings["degree"] == frozen["learning"]["degree"] &&
    settings["groups"] == frozen["learning"]["groups"] &&
    frozen["learning"]["exact_zero"] &&
    frozen["learning"]["trace_preservation"] ||
        error("paired historical replay requires the archived degree, groups, and analytic rules")
    # Acquisition provenance is intentionally retained, not required to match the
    # newer analysis sources. The model and all acquisition settings must match.
    model, _, _, _ = build_model(frozen)
    backend = build_backend(frozen)
    design, locality, _ = build_design(frozen)
    model_fingerprint(model; expansion_tolerance = backend.expansion_tolerance) ==
    manifest.model_hash || error("frozen model differs from the acquisition manifest")
    design.times == manifest.times &&
    design.shots_per_time == manifest.shots_per_time &&
    locality == manifest.locality &&
    model.nqubits == manifest.nqubits ||
        error("frozen experimental design differs from the acquisition manifest")
    root_seed(frozen["run"]["root_seed"]) == manifest.root_seed &&
    Int(frozen["run"]["chunk_size"]) == manifest.chunk_size &&
    collect(1:Int(frozen["run"]["replicates"])) == manifest.replicates &&
    LL._backend_options(backend) == manifest.backend_options ||
        error("frozen acquisition settings differ from the manifest")
    manifest.locality in (1, 2) ||
        error("archive comparison currently supports locality one or two")
    horizon = paper_time_horizon(Float64(frozen["design"]["alpha_bar"]), manifest.locality)
    maximum(manifest.times) <= horizon * (1 + 8eps(Float64)) ||
        error("archive exceeds the paper time horizon")
    replicas = isempty(config.replicates) ? copy(manifest.replicates) : config.replicates
    allunique(replicas) && all(in(manifest.replicates), replicas) ||
        error("invalid replicate selection")
    final = maximum(manifest.shots_per_time)
    prefixes = isempty(config.prefixes) ? Int[settings["prefixes"]...] : copy(config.prefixes)
    isempty(config.prefixes) && get(settings, "include_final", true) && push!(prefixes, final)
    sort!(unique!(prefixes))
    !isempty(prefixes) && all(p -> settings["groups"] <= p <= final, prefixes) ||
        error("invalid prefixes")
    has_family = frozen["learning"]["query_mode"] == "model_family"
    available = has_family ? [FULL_METHODS; "historical_family"] : copy(FULL_METHODS)
    methods = isempty(config.methods) ? available : config.methods
    allunique(methods) && all(in(available), methods) || error("invalid method selection")
    output =
        isnothing(config.output) ? joinpath(REPOSITORY, settings["output"]) : abspath(config.output)
    # Never write inside an acquisition directory, even through an output override.
    run_root = lowercase(replace(normpath(joinpath(REPOSITORY, "runs")), '\\' => '/'))
    output_normalized = lowercase(replace(normpath(output), '\\' => '/'))
    (output_normalized == run_root || startswith(output_normalized, run_root * "/")) &&
        error("analysis output must be outside runs/")
    return prepare_campaign((;
        settings,
        campaign,
        directory,
        manifest,
        frozen,
        model,
        replicas,
        prefixes,
        methods,
        output,
        has_family,
    ))
end

function contract(config, campaign, checksums)
    return Dict{String,Any}(
        "campaign" => config.campaign,
        "acquisition_config_hash" => campaign.manifest.config_hash,
        "manifest_sha256" => file_checksum(joinpath(campaign.directory, "manifest.toml")),
        "frozen_config_sha256" => file_checksum(joinpath(campaign.directory, "input_config.toml")),
        "analysis_configuration" => campaign.settings,
        "support_cutoff" => campaign.campaign["support_cutoff"],
        "support_cutoff_source" => campaign.campaign["support_cutoff_source"],
        "implementation_sha256" => checksums,
        "julia_version" => string(VERSION),
    )
end

# ---------------------------------------------------------------------------
# Common scoring: all unknown-family methods retain nuisance coordinates
# ---------------------------------------------------------------------------

function support_diagnostics(estimated, truth, cutoff, tolerance)
    nonidentity(pair) = !isempty(pair[1].sites) || !isempty(pair[2].sites)
    selected = Set(pair for (pair, value) in estimated if nonidentity(pair) && abs(value) > cutoff)
    actual = Set(pair for (pair, value) in truth if nonidentity(pair) && abs(value) > tolerance)
    true_positive = length(intersect(selected, actual))
    false_positive = length(setdiff(selected, actual))
    false_negative = length(setdiff(actual, selected))
    precision = isempty(selected) ? 1.0 : true_positive / length(selected)
    recall = isempty(actual) ? 1.0 : true_positive / length(actual)
    f1 = iszero(precision + recall) ? 0.0 : 2precision * recall / (precision + recall)
    edges(support) = Set(
        Tuple(LL._union_sites(pair...)) for
        pair in support if length(LL._union_sites(pair...)) == 2
    )
    selected_edges, true_edges = edges(selected), edges(actual)
    edge_tp = length(intersect(selected_edges, true_edges))
    return (;
        selected_support = length(selected),
        true_positive,
        false_positive,
        false_negative,
        support_precision = precision,
        support_recall = recall,
        support_f1 = f1,
        edge_precision = isempty(selected_edges) ? 1.0 : edge_tp / length(selected_edges),
        edge_recall = isempty(true_edges) ? 1.0 : edge_tp / length(true_edges),
    )
end

function physical_diagnostics(physical, raw, components, alpha_bar, locality, tolerance)
    if physical isa ModelFamilyProjectionResult
        diagnostics = _model_family_diagnostics(raw, physical, components)
        return (;
            projection_status = diagnostics.termination_status,
            refinement_status = "not_requested",
            refinement_used = false,
            minimum_block_eigenvalue = diagnostics.minimum_eigenvalue,
            trace_budget_violation = NaN,
            physicality_ok = diagnostics.ready,
            first_stage_ptm_residual = NaN,
            final_ptm_residual = NaN,
            sitewise_correction = sitewise_coefficient_error(
                components.nqubits,
                physical.hamiltonian,
                physical.dissipative,
                raw.hamiltonian,
                raw.dissipative,
            ),
        )
    end
    site_traces = [
        sum(
            real(tr(block)) for (region, block) in physical.local_blocks if site in region;
            init = 0.0,
        ) for site = 1:components.nqubits
    ]
    violation = maximum(max.(0.0, site_traces .- (4.0^locality - 1) * alpha_bar))
    minimum_eigenvalue =
        minimum((eigmin(Hermitian(block)) for block in values(physical.local_blocks)); init = 0.0)
    model_residual = physical.model_dissipative_reconstruction_residual
    trace_residual = physical.trace_preservation_residual
    valid =
        minimum_eigenvalue >= -tolerance &&
        model_residual <= tolerance &&
        trace_residual <= tolerance
    is_sitewise = physical isa LocalProjectionResult
    return (;
        projection_status = physical.projection_termination_status,
        refinement_status = physical.refinement_termination_status,
        refinement_used = physical.refinement_used,
        minimum_block_eigenvalue = minimum_eigenvalue,
        trace_budget_violation = violation,
        physicality_ok = valid && (!is_sitewise || violation <= tolerance),
        first_stage_ptm_residual = is_sitewise ? physical.first_stage_ptm_residual : NaN,
        final_ptm_residual = is_sitewise ? physical.weighted_ptm_residual : NaN,
        sitewise_correction = sitewise_coefficient_error(
            components.nqubits,
            physical.hamiltonian,
            physical.dissipative,
            raw.hamiltonian,
            raw.dissipative,
        ),
    )
end

function score_method(
    method,
    raw,
    physical,
    campaign,
    config,
    replicate,
    prefix,
    timing,
    contract_hash,
)
    # Truth is introduced only after reconstruction and projection have finished.
    _, truth_h, truth_G, _ = build_model(campaign.frozen)
    components = campaign_components(campaign)
    truth_chi, _, _ = LL._canonical_chi(truth_h, truth_G)
    settings = campaign.settings
    tolerance = Float64(settings["truth_tolerance"])
    cutoff = Float64(campaign.campaign["support_cutoff"])
    support = support_diagnostics(raw.chi, truth_chi, cutoff, tolerance)
    nonzero = support_diagnostics(raw.chi, truth_chi, tolerance, tolerance)
    raw_h, raw_G = coefficient_errors(raw, truth_h, truth_G)
    physical_h, physical_G = coefficient_errors(physical, truth_h, truth_G)
    raw_parameter = physical_parameter_errors(raw, components).linf
    physical_parameter = physical_parameter_errors(physical, components).linf
    diagnostics = physical_diagnostics(
        physical,
        raw,
        components,
        Float64(campaign.frozen["design"]["alpha_bar"]),
        campaign.manifest.locality,
        Float64(settings["physicality_tolerance"]),
    )
    guarded = if method == "historical_full"
        support_diagnostics(
            guarded_structure_learning(raw.ptm, cutoff).accepted,
            truth_chi,
            0.0,
            tolerance,
        )
    else
        nothing
    end
    row = Dict{String,Any}(
        "campaign" => config.campaign,
        "nqubits" => campaign.manifest.nqubits,
        "replicate" => replicate,
        "shots_per_positive_time" => prefix,
        "channel_uses" => sum(min(prefix, n) for n in campaign.manifest.shots_per_time),
        "method" => method,
        "inference_task" =>
            method == "historical_family" ? "supplied_graph_and_operator_family" :
            "full_unknown_local_family",
        "marginal_error" => method in FULL_METHODS[2:end] ? settings["marginal_error"] : 0.0,
        "support_cutoff" => cutoff,
        "raw_sitewise_error" => sitewise_coefficient_error(
            campaign.manifest.nqubits,
            raw.hamiltonian,
            raw.dissipative,
            truth_h,
            truth_G,
        ),
        "physical_sitewise_error" => sitewise_coefficient_error(
            campaign.manifest.nqubits,
            physical.hamiltonian,
            physical.dissipative,
            truth_h,
            truth_G,
        ),
        "raw_coefficient_linf" => max(raw_h, raw_G),
        "physical_coefficient_linf" => max(physical_h, physical_G),
        "raw_parameter_linf" => raw_parameter,
        "physical_parameter_linf" => physical_parameter,
        "physical_recovery_linf" => max(physical_h, physical_G, physical_parameter),
        "accuracy_target" => campaign.frozen["learning"]["accuracy_target_linf"],
        "accuracy_target_met" =>
            max(physical_h, physical_G, physical_parameter) <=
            campaign.frozen["learning"]["accuracy_target_linf"],
        "nonzero_precision" => nonzero.support_precision,
        "nonzero_recall" => nonzero.support_recall,
        "guarded_precision" => isnothing(guarded) ? NaN : guarded.support_precision,
        "guarded_recall" => isnothing(guarded) ? NaN : guarded.support_recall,
        "projection_seconds" => timing.projection_seconds,
        "total_learning_seconds" => timing.total_learning_seconds,
        "compilation_seconds" => timing.compilation_seconds,
        "learning_allocated_bytes" => timing.allocated_bytes,
        "process_maxrss_bytes" => Sys.maxrss(),
        "contract_sha256" => contract_hash,
        "completed_utc" => string(Dates.now(Dates.UTC)),
    )
    for named in (support, diagnostics), (key, value) in pairs(named)
        row[string(key)] = value
    end
    return row, truth_h, truth_G
end

# ---------------------------------------------------------------------------
# Learning stages. The full-family methods receive no graph or coefficient truth.
# ---------------------------------------------------------------------------

function campaign_components(campaign)
    components =
        hasproperty(campaign, :components) ? campaign.components : model_components(campaign.frozen)
    components.nqubits == campaign.manifest.nqubits ||
        throw(ArgumentError("campaign components and manifest qubit counts differ"))
    return components
end

function _has_model_family(campaign)
    declared = get(campaign.frozen["learning"], "query_mode", "full") == "model_family"
    if hasproperty(campaign, :has_family)
        campaign.has_family == declared ||
            throw(ArgumentError("campaign family flag differs from its frozen query mode"))
    end
    return declared
end

function _build_family_plan(campaign, components)
    support = model_family_chi_support(
        campaign.manifest.nqubits,
        campaign.manifest.locality,
        components.hamiltonian_edges,
        components.dephasing_edges,
    )
    return supplied_support_plan(
        campaign.manifest.nqubits,
        campaign.manifest.locality,
        support;
        support_origin = :a_priori_model_family,
        selection_fingerprint = campaign.manifest.config_hash,
    )
end

"""Prepare campaign-only geometry once; treat the returned components and plan as read-only."""
function prepare_campaign(campaign)
    components = campaign_components(campaign)
    has_family = _has_model_family(campaign)
    plan = if hasproperty(campaign, :family_reconstruction_plan)
        if has_family
            family_plan(campaign)
        else
            isnothing(campaign.family_reconstruction_plan) ||
                throw(ArgumentError("unknown-family campaign cannot carry a restricted plan"))
            nothing
        end
    else
        has_family ? _build_family_plan(campaign, components) : nothing
    end
    return (; campaign..., components, family_reconstruction_plan = plan)
end

"""Reuse a prepared family plan, with a fallback for standalone unprepared campaign contexts."""
function family_plan(campaign)
    _has_model_family(campaign) ||
        throw(ArgumentError("family reconstruction requires the declared model-family query mode"))
    plan =
        hasproperty(campaign, :family_reconstruction_plan) ? campaign.family_reconstruction_plan :
        _build_family_plan(campaign, campaign_components(campaign))
    plan isa SuppliedSupportPlan || throw(ArgumentError("campaign family plan is missing"))
    plan.nqubits == campaign.manifest.nqubits &&
    plan.locality == campaign.manifest.locality &&
    plan.selection_fingerprint == campaign.manifest.config_hash &&
    plan.support_origin == :a_priori_model_family ||
        throw(ArgumentError("family plan differs from the campaign's declared acquisition"))
    return plan
end

"""Select the already-supplied family queries before fitting their independent time traces."""
function family_traces(traces::PTMTimeTraces, plan::SuppliedSupportPlan)
    traces.nqubits == plan.nqubits && traces.locality == plan.locality ||
        throw(ArgumentError("trace dimensions differ from the supplied family plan"))
    positions = [get(traces.pair_index, pair, 0) for pair in plan.query_plan.pairs]
    all(>(0), positions) || throw(ArgumentError("traces are missing required family queries"))
    return PTMTimeTraces(
        traces.nqubits,
        traces.locality,
        traces.times,
        plan.query_plan.pairs,
        traces.values[positions, :];
        groups = traces.groups,
        exact_zero = traces.exact_zero,
        trace_preservation = traces.trace_preservation,
    )
end

function learn_method(method, traces, campaign)
    settings = campaign.settings
    start = time_ns()
    learning = @timed begin
        plan = method == "historical_family" ? family_plan(campaign) : nothing
        selected_traces = isnothing(plan) ? traces : family_traces(traces, plan)
        ptm = estimate_ptm_derivatives(
            selected_traces;
            degree = Int(settings["degree"]),
            exact_intercept = true,
        )
        raw = if method == "historical_family"
            recover_supplied_support_coefficients(ptm, plan).coefficients
        elseif method == "historical_full"
            recover_lindbladian_coefficients(ptm)
        else
            recover_thresholded_coefficients(ptm; marginal_error = Float64(settings["marginal_error"]))
        end
        projection = @timed if method == "historical_family"
            project_to_model_family(raw, campaign_components(campaign))
        elseif method == "historical_full"
            project_to_valid_lindbladian(
                raw;
                alpha_bar = Float64(campaign.frozen["design"]["alpha_bar"]),
                solver_tolerance = Float64(campaign.frozen["projection"]["solver_tolerance"]),
                rank_tolerance = 0.0,
                refine = false,
                maximum_iterations = Int(settings["maximum_iterations"]),
            )
        else
            project_to_local_lindbladian(
                raw;
                alpha_bar = Float64(campaign.frozen["design"]["alpha_bar"]),
                refinement = method == "comparison_refined" ? :ptm : :none,
                refinement_tolerance = Float64(settings["refinement_tolerance"]),
                solver_tolerance = Float64(settings["solver_tolerance"]),
                maximum_iterations = Int(settings["maximum_iterations"]),
            )
        end
        (; raw, physical = projection.value, projection_seconds = projection.time)
    end
    result = learning.value
    timing = (;
        projection_seconds = result.projection_seconds,
        total_learning_seconds = (time_ns() - start) / 1e9,
        allocated_bytes = learning.bytes,
        compilation_seconds = learning.compile_time + learning.recompile_time,
    )
    return result.raw, result.physical, timing
end

function verify_historical_family(row, campaign, replicate, prefix)
    path = joinpath(campaign.directory, "analysis", "summary.tsv")
    isfile(path) || return nothing
    lines = readlines(path)
    header = split(first(lines), '\t')
    for line in lines[2:end]
        values = split(line, '\t')
        old = Dict(zip(header, values))
        parse(Int, old["replicate"]) == replicate || continue
        parse(Int, old["shots_per_positive_time"]) == prefix || continue
        difference =
            abs(row["physical_recovery_linf"] - parse(Float64, old["projected_recovery_linf"]))
        difference <= 1e-9 || error("historical family replay differs by $difference")
        row["historical_replay_difference"] = difference
        return nothing
    end
    return nothing
end

function verify_historical_traces(traces, campaign, replicate, prefix)
    stem = "replicate_$(lpad(replicate, 5, '0')).N_$(lpad(prefix, 10, '0'))"
    path =
        campaign.has_family ? joinpath(campaign.directory, "analysis", "$stem.accumulator.h5") :
        joinpath(
            campaign.directory,
            "structure_analysis",
            "accumulators",
            "$stem.full.accumulator.h5",
        )
    isfile(path) || return nothing
    plan =
        campaign.has_family ? family_plan(campaign).query_plan :
        ptm_query_plan(campaign.manifest.nqubits, campaign.manifest.locality)
    saved = read_ptm_accumulator(path, plan; expected_config_hash = campaign.manifest.config_hash)
    validate_prefix_coverage(saved, campaign.manifest; replicate, target = prefix)
    reference = snapshot_ptm(saved).traces
    reference.times == traces.times || error("historical trace times differ")
    difference = maximum(
        abs(reference.values[index, time] - traces.values[traces.pair_index[pair], time]) for
        (index, pair) in enumerate(reference.pairs) for time in eachindex(reference.times)
    )
    difference <= 1e-12 || error("raw streaming replay differs from the archive by $difference")
    return Dict(
        "maximum_trace_difference" => difference,
        "queries" => length(reference.pairs),
        "reference_accumulator_sha256" => file_checksum(path),
    )
end

function verified_method_complete(path, contract_hash)
    isfile(path) || return false
    row = TOML.parsefile(path)
    get(row, "contract_sha256", "") == contract_hash ||
        error("completed method has a different analysis contract: $path")
    coordinates = replace(path, r"\.toml$" => ".coefficients.tsv")
    isfile(coordinates) || return false
    get(row, "coefficients_sha256", "") == file_checksum(coordinates) ||
        error("completed coefficient output failed its checksum: $coordinates")
    return true
end

function validate_replay_prefix(accumulator, manifest, replicate, prefix)
    accumulator.replicate == replicate || error("prefix snapshot belongs to a different replicate")
    vec(sum(accumulator.counts; dims = 1)) == min.(prefix, manifest.shots_per_time) ||
        error("prefix snapshot contains a different measurement budget")
    return nothing
end

function run_reanalysis(config::ReplayConfig)
    campaign = load_campaign(config)
    println(
        "Campaign $(config.campaign): n=$(campaign.manifest.nqubits), replicates=$(campaign.replicas), prefixes=$(campaign.prefixes)",
    )
    println("Methods: $(join(campaign.methods, ", ")); output=$(campaign.output)")
    config.dry_run && return nothing
    BLAS.set_num_threads(Int(campaign.settings["blas_threads"]))
    checksums = implementation_checksums()
    metadata = contract(config, campaign, checksums)
    contract_hash = configuration_digest(metadata)
    directory = joinpath(campaign.output, config.campaign)
    metadata_path = joinpath(directory, "contract.toml")
    if isfile(metadata_path)
        configuration_digest(TOML.parsefile(metadata_path)) == contract_hash ||
            error("analysis settings or sources changed; use a new output directory")
    else
        atomic_toml(metadata_path, metadata)
    end
    for replicate in campaign.replicas
        checkpoint = joinpath(directory, "replicate_$(lpad(replicate, 5, '0')).accumulator.h5")
        accumulator = nothing
        for prefix in campaign.prefixes
            job = joinpath(
                directory,
                "replicate_$(lpad(replicate, 5, '0')).N_$(lpad(prefix, 10, '0'))",
            )
            paths = [joinpath(job, "$method.toml") for method in campaign.methods]
            completed = [verified_method_complete(path, contract_hash) for path in paths]
            all(completed) && continue
            if isnothing(accumulator)
                accumulator =
                    isfile(checkpoint) ?
                    read_workflow_accumulator(
                        checkpoint,
                        campaign.manifest;
                        groups = Int(campaign.settings["groups"]),
                    ) :
                    WorkflowAccumulator(
                        campaign.manifest;
                        groups = Int(campaign.settings["groups"]),
                    )
            end
            # Prefix snapshots allow a completed larger checkpoint to coexist with
            # an interrupted earlier projection without rescanning raw records.
            prefix_checkpoint = joinpath(job, "accumulator.h5")
            if isfile(prefix_checkpoint)
                current = read_workflow_accumulator(
                    prefix_checkpoint,
                    campaign.manifest;
                    groups = Int(campaign.settings["groups"]),
                )
                accumulation_seconds = 0.0
            else
                println("$(Dates.now()) read replicate=$replicate prefix=$prefix")
                flush(stdout)
                accumulation_seconds = @elapsed extend_workflow_prefix!(
                    accumulator,
                    campaign.directory,
                    campaign.manifest,
                    replicate,
                    prefix,
                )
                mkpath(job)
                write_workflow_accumulator(prefix_checkpoint, accumulator)
                write_workflow_accumulator(checkpoint, accumulator)
                current = accumulator
                atomic_toml(
                    joinpath(job, "streaming.toml"),
                    Dict(
                        "incremental_read_seconds" => accumulation_seconds,
                        "process_maxrss_bytes" => Sys.maxrss(),
                        "target_prefix" => prefix,
                        "replicate" => replicate,
                        "contract_sha256" => contract_hash,
                    ),
                )
            end
            validate_replay_prefix(current, campaign.manifest, replicate, prefix)
            raw_traces, mom_traces, mean_traces = if config.accumulate_only
                workflow_traces(current; aggregation = :mom, identity_control = false), nothing, nothing
            else
                workflow_traces(
                    current,
                    (
                        (aggregation = :mom, identity_control = false),
                        (aggregation = :mom, identity_control = true),
                        (aggregation = :mean, identity_control = true),
                    ),
                )
            end
            validation = verify_historical_traces(raw_traces, campaign, replicate, prefix)
            isnothing(validation) ||
                atomic_toml(joinpath(job, "historical_trace_validation.toml"), validation)
            config.accumulate_only && continue
            for (index, method) in enumerate(campaign.methods)
                completed[index] && continue
                println("$(Dates.now()) learn replicate=$replicate prefix=$prefix method=$method")
                flush(stdout)
                traces =
                    startswith(method, "historical") ? raw_traces :
                    method == "paper_mom" ? mom_traces : mean_traces
                raw, physical, timing = learn_method(method, traces, campaign)
                row, truth_h, truth_G = score_method(
                    method,
                    raw,
                    physical,
                    campaign,
                    config,
                    replicate,
                    prefix,
                    timing,
                    contract_hash,
                )
                method == "historical_family" &&
                    verify_historical_family(row, campaign, replicate, prefix)
                coordinate_path = joinpath(job, "$method.coefficients.tsv")
                write_coordinate_table(coordinate_path, raw, physical, truth_h, truth_G)
                row["coefficients_sha256"] = file_checksum(coordinate_path)
                atomic_toml(paths[index], row)
                @printf(
                    "completed %-20s E_site=%.6g E_abs=%.6g projection=%.2fs physical=%s\n",
                    method,
                    row["physical_sitewise_error"],
                    row["physical_recovery_linf"],
                    row["projection_seconds"],
                    row["physicality_ok"]
                )
                flush(stdout)
                GC.gc()
            end
        end
    end
    return directory
end

# ---------------------------------------------------------------------------
# Command-line entry point
# ---------------------------------------------------------------------------

const HELP = """
Replay saved measurements; never generate trajectories or alter acquisition files.

Usage: julia --project=. -t 2 scripts/reanalyze_learning_methods.jl [options]

  --config=PATH       comparison settings (default: config/archive_comparison.toml)
  --campaign=NAME     sparse_n9 (default), cloud_n9, or grid_n16
  --replicates=LIST   comma-separated replicate IDs; default all complete acquisitions
  --prefixes=LIST     shot prefixes per positive time; default configured plus final
  --methods=LIST      historical_full,paper_mom,comparison_mean,comparison_refined
                     and historical_family where originally supplied
  --output=PATH      separate analysis directory; archives remain read-only
  --accumulate-only build and verify streaming checkpoints without physical fits
  --dry-run          validate and display the requested replay
  -h, --help         show this help

Restart repeats no finished method and uses checksum-verified accumulator snapshots.
The supplied marginal error is fixed and illustrative, not a confidence certificate.
"""

function parse_config(arguments)
    config = ReplayConfig()
    seen = Set{String}()
    for argument in arguments
        if argument == "--dry-run"
            config = replace_config(config; dry_run = true)
            continue
        elseif argument == "--accumulate-only"
            config = replace_config(config; accumulate_only = true)
            continue
        end
        pieces = split(argument, '='; limit = 2)
        length(pieces) == 2 || throw(ArgumentError("expected --key=value: $argument"))
        key, value = pieces
        key in seen && throw(ArgumentError("duplicate option: $key"))
        push!(seen, key)
        if key == "--config"
            config = replace_config(config; config = abspath(value))
        elseif key == "--campaign"
            config = replace_config(config; campaign = String(value))
        elseif key == "--output"
            config = replace_config(config; output = abspath(value))
        elseif key == "--replicates"
            config = replace_config(config; replicates = parse.(Int, split(value, ',')))
        elseif key == "--prefixes"
            config = replace_config(config; prefixes = parse.(Int, split(value, ',')))
        elseif key == "--methods"
            config = replace_config(config; methods = String.(split(value, ',')))
        else
            throw(ArgumentError("unknown option: $key"))
        end
    end
    return config
end

function main(arguments = ARGS)
    any(in(("-h", "--help")), arguments) && (println(HELP); return nothing)
    return run_reanalysis(parse_config(arguments))
end

end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && ArchiveLearningComparison.main()
