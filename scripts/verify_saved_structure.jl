#!/usr/bin/env julia
# Replay saved full-query structure accumulators and compare historical outputs.
# Run from the repository root:
#   julia --project=. scripts/verify_saved_structure.jl RUN_DIRECTORY reproduced/NEW_DIRECTORY
# Select a completed structure run and a new directory under reproduced/, outside its archive.
# Checksummed sufficient statistics are reused; raw shadows are not regenerated.
# Outputs include regenerated structure tables and a compatibility report.


using LearningLindbladian
using SHA
using TOML

# Script entry-point guards prevent either included file from running its CLI.
# Separate modules also isolate their experiment constants and main methods.
module SavedStructureMethods
include(joinpath(@__DIR__, "analyze_structure.jl"))
end

module SavedStructureComparison
include(joinpath(@__DIR__, "verify_saved_analysis.jl"))
end

# ---------------------------------------------------------------------------
# Archive integrity and output-path checks
# ---------------------------------------------------------------------------
function structure_file_digest(path::AbstractString)
    return bytes2hex(open(SHA.sha256, path))
end

function require_structure_digest(path::AbstractString, expected::AbstractString)
    occursin(r"^[0-9a-f]{64}$", expected) || error("invalid stored checksum for $path")
    actual = structure_file_digest(path)
    actual == expected || error("checksum mismatch: $path")
    return actual
end

"""Resolve existing ancestors, including symlinks, before creating an output."""
function future_structure_path(path::AbstractString)
    ancestor = abspath(path)
    suffix = String[]
    while !ispath(ancestor)
        push!(suffix, basename(ancestor))
        parent = dirname(ancestor)
        parent == ancestor && error("cannot resolve output ancestor: $path")
        ancestor = parent
    end
    return normpath(joinpath(realpath(ancestor), reverse(suffix)...))
end

function new_structure_output(path::AbstractString)
    output = future_structure_path(path)
    root = realpath(joinpath(@__DIR__, ".."))
    reproduced = future_structure_path(joinpath(root, "reproduced"))
    relative = relpath(output, reproduced)
    (relative == "." || isabspath(relative) || first(splitpath(relative)) == "..") &&
        error("choose a new output directory under reproduced/")
    ispath(output) && error("output directory already exists: $output")
    return output
end

# ---------------------------------------------------------------------------
# Validate the frozen structure-analysis inputs
# ---------------------------------------------------------------------------
function saved_structure_inputs(source::AbstractString)
    manifest_path = joinpath(source, "manifest.toml")
    config_path = joinpath(source, "input_config.toml")
    analysis_directory = joinpath(source, "structure_analysis")
    metadata_path = joinpath(analysis_directory, "analysis.toml")
    summary_path = joinpath(analysis_directory, "structure_summary.tsv")
    metadata = TOML.parsefile(metadata_path)
    checksums = Dict{String,String}()
    for (path, key) in (
        (manifest_path, "acquisition_manifest_sha256"),
        (config_path, "frozen_config_sha256"),
        (summary_path, "summary_sha256"),
    )
        checksums[relpath(path, source)] = require_structure_digest(path, String(metadata[key]))
    end
    checksums[relpath(metadata_path, source)] = structure_file_digest(metadata_path)
    manifest = read_run_manifest(manifest_path)
    configuration = TOML.parsefile(config_path)
    SavedStructureMethods.validate_configuration(configuration)
    manifest.nqubits == 9 && manifest.locality == 2 ||
        error("saved structure verification supports only the n=9, k=2 studies")
    metadata["analysis_kind"] == "posthoc_support_free_structure_learning" ||
        error("unsupported archived structure analysis")
    metadata["acquisition_config_hash"] == manifest.config_hash ||
        error("structure metadata and manifest configurations differ")
    metadata["acquisition_run_id"] == string(manifest.run_id) ||
        error("structure metadata refers to a different acquisition run")
    metadata["nqubits"] == manifest.nqubits && metadata["locality"] == manifest.locality ||
        error("structure metadata and manifest model dimensions differ")
    metadata["replicates"] == manifest.replicates || error("archived replicate sets differ")

    model, truth_h, truth_G, edges = SavedStructureMethods.build_model(configuration)
    design, locality, _ = SavedStructureMethods.build_design(configuration)
    design.times == manifest.times &&
    design.shots_per_time == manifest.shots_per_time &&
    locality == manifest.locality || error("frozen configuration and manifest designs differ")
    run_values = configuration["run"]
    collect(1:Int(run_values["replicates"])) == manifest.replicates &&
    Int(run_values["chunk_size"]) == manifest.chunk_size &&
    SavedStructureMethods.root_seed(run_values["root_seed"]) == manifest.root_seed ||
        error("frozen run settings and manifest differ")
    model_fingerprint(
        model;
        expansion_tolerance = Float64(configuration["backend"]["expansion_tolerance"]),
    ) == manifest.model_hash || error("frozen model and manifest differ")

    learning = configuration["learning"]
    checkpoints = sort!(unique!(Int[learning["shot_checkpoints"]...]))
    metadata["checkpoints"] == checkpoints || error("archived checkpoints differ")
    Int(metadata["degree"]) == Int(learning["degree"]) &&
    Int(metadata["groups"]) == Int(learning["groups"]) ||
        error("archived derivative or median-of-means settings differ")
    metadata["regression"] == learning["regression"] == "empirical_chebyshev" ||
        error("unsupported archived regression")
    truth_chi_all, _, truth_tp_residual = SavedStructureMethods.LL._canonical_chi(truth_h, truth_G)
    truth_tp_residual <= 2e-12 || error("truth model is not trace preserving")
    identity_pair = (PauliWord(), PauliWord())
    truth_chi = Dict(
        pair => value for (pair, value) in truth_chi_all if
        pair != identity_pair && abs(value) > SavedStructureMethods.TRUTH_TOLERANCE
    )
    plan = ptm_query_plan(manifest.nqubits, manifest.locality)
    metadata["query_plan_digest"] == plan.digest &&
    Int(metadata["query_count"]) == length(plan.pairs) || error("archived full query plan differs")
    candidates = PauliPair[pair for pair in plan.pairs if pair != identity_pair]
    length(truth_chi) == Int(metadata["true_chi_support_count"]) ||
        error("archived truth support differs")
    true_edges = Set((min(edge...), max(edge...)) for edge in edges)
    truth_L = SavedStructureMethods.exact_ptm_from_sparse_chi(plan.pairs, truth_chi_all)
    return (;
        manifest,
        configuration,
        metadata,
        checksums,
        checkpoints,
        plan,
        candidates,
        truth_chi,
        true_edges,
        truth_L,
        summary_path,
    )
end

# ---------------------------------------------------------------------------
# Load verified sufficient statistics
# ---------------------------------------------------------------------------
function load_saved_structure_accumulator(source, inputs, replicate, checkpoint, checksums)
    filename = "replicate_$(lpad(replicate, 5, '0')).N_$(lpad(checkpoint, 10, '0')).full.accumulator.h5"
    path = joinpath(source, "structure_analysis", "accumulators", filename)
    # This reader verifies the sidecar, stored format, query plan, and config.
    accumulator =
        read_ptm_accumulator(path, inputs.plan; expected_config_hash = inputs.manifest.config_hash)
    learning = inputs.configuration["learning"]
    accumulator.times == inputs.manifest.times &&
    accumulator.groups == Int(learning["groups"]) &&
    accumulator.exact_zero == Bool(learning["exact_zero"]) &&
    accumulator.trace_preservation == Bool(learning["trace_preservation"]) ||
        error("saved accumulator settings differ from frozen settings: $filename")
    validate_prefix_coverage(
        accumulator,
        inputs.manifest;
        replicate = replicate,
        target = checkpoint,
    )
    checksums[relpath(path, source)] = strip(read(string(path, ".sha256"), String))
    return accumulator
end

# ---------------------------------------------------------------------------
# Replay per-replicate and pooled structure diagnostics
# ---------------------------------------------------------------------------
"""
Re-evaluate archived full-query sufficient statistics without reading raw shots.

This explicit compatibility check is separate from production resume. It does
not call production acquisition/analysis main routines or alter their source,
manifest, environment, or checksum requirements. Original archives are read only.
"""
function verify_saved_structure(source::AbstractString, output::AbstractString)
    source = realpath(source)
    output = new_structure_output(output)
    source_relative = relpath(output, source)
    (
        source_relative == "." ||
        (!isabspath(source_relative) && first(splitpath(source_relative)) != "..")
    ) && error("verification output must be outside the archived run")
    inputs = saved_structure_inputs(source)
    metadata = inputs.metadata
    degree = Int(metadata["degree"])
    threshold = Float64(metadata["threshold"])
    margin = Float64(metadata["margin"])
    amplification = Int(metadata["amplification_bound"])
    amplification > 0 || error("archived amplification must be positive")
    rows = NamedTuple[]
    checksums = copy(inputs.checksums)
    evaluate(accumulator) = SavedStructureMethods._evaluate(
        accumulator,
        inputs.truth_L,
        inputs.truth_chi,
        inputs.candidates,
        inputs.true_edges,
        degree,
        threshold,
        margin,
        amplification,
    )
    channel_uses(checkpoint) = sum(min(checkpoint, n) for n in inputs.manifest.shots_per_time)
    for replicate in inputs.manifest.replicates, checkpoint in inputs.checkpoints
        accumulator =
            load_saved_structure_accumulator(source, inputs, replicate, checkpoint, checksums)
        evaluation = evaluate(accumulator)
        for algorithm in ("algorithm1_threshold", "algorithm2_guarded")
            push!(
                rows,
                SavedStructureMethods._row(
                    "replicate",
                    replicate,
                    checkpoint,
                    checkpoint,
                    channel_uses(checkpoint),
                    algorithm,
                    evaluation,
                ),
            )
        end
        println("Verified saved structure evaluation: replicate=$replicate N=$checkpoint")
        flush(stdout)
    end
    for checkpoint in inputs.checkpoints
        pooled = load_saved_structure_accumulator(
            source,
            inputs,
            first(inputs.manifest.replicates),
            checkpoint,
            checksums,
        )
        for replicate in Iterators.drop(inputs.manifest.replicates, 1)
            accumulator =
                load_saved_structure_accumulator(source, inputs, replicate, checkpoint, checksums)
            merge!(pooled, accumulator)
        end
        evaluation = evaluate(pooled)
        count_replicates = length(inputs.manifest.replicates)
        for algorithm in ("algorithm1_threshold", "algorithm2_guarded")
            push!(
                rows,
                SavedStructureMethods._row(
                    "pooled_posthoc",
                    0,
                    checkpoint,
                    checkpoint * count_replicates,
                    channel_uses(checkpoint) * count_replicates,
                    algorithm,
                    evaluation,
                ),
            )
        end
        println("Verified saved pooled structure evaluation: N=$checkpoint")
        flush(stdout)
    end
    # Recheck the inputs after evaluation, before reporting archive preservation.
    for (relative, expected) in checksums
        require_structure_digest(joinpath(source, relative), expected)
    end
    mkpath(output)
    regenerated = joinpath(output, "structure_summary.tsv")
    regenerated_sha = SavedStructureMethods._write_tsv(regenerated, rows)
    comparison = SavedStructureComparison.compare_saved_table(
        inputs.summary_path,
        regenerated;
        atol = 1e-8,
        rtol = 1e-8,
    )
    report = Dict{String,Any}(
        "status" => "passed",
        "check" => "current-code replay of checksummed full-query structure accumulators",
        "source_run" => basename(source),
        "raw_shots_recomputed" => false,
        "raw_chunks_reread" => false,
        "source_files_unchanged" => true,
        "absolute_tolerance" => 1e-8,
        "relative_tolerance" => 1e-8,
        "acquisition_git_commit" => inputs.manifest.git_commit,
        "acquisition_julia_version" => inputs.manifest.julia_version,
        "acquisition_config_hash" => inputs.manifest.config_hash,
        "query_plan_digest" => inputs.plan.digest,
        "accumulators_verified" =>
            length(inputs.manifest.replicates) * length(inputs.checkpoints),
        "guarded_certificate_status" => metadata["guarded_certificate_status"],
        "pooled_status" => metadata["pooled_status"],
        "summary_sha256" => regenerated_sha,
        "comparison" => comparison,
        "input_sha256" => checksums,
        "verification_runtime" =>
            runtime_provenance(; repository = normpath(joinpath(@__DIR__, ".."))),
    )
    open(joinpath(output, "verification.toml"), "w") do io
        TOML.print(io, report; sorted = true)
    end
    println("Saved structure agrees in all historical columns: $(basename(source))")
    return report
end

# ---------------------------------------------------------------------------
# Command-line entry point
# ---------------------------------------------------------------------------
function saved_structure_main(arguments = ARGS)
    if arguments in (["--help"], ["-h"])
        println(
            "usage: julia --project=. scripts/verify_saved_structure.jl RUN_DIRECTORY reproduced/NEW_DIRECTORY",
        )
        return nothing
    end
    length(arguments) == 2 || error("expected RUN_DIRECTORY and NEW_OUTPUT_DIRECTORY")
    verify_saved_structure(arguments...)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && saved_structure_main()
