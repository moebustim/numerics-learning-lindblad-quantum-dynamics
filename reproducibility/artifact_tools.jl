# Frozen-data assembly, validation, and figure reproduction using standard libraries.
# Used by the public scripts and root plotter; no trajectory simulation is loaded here.
module PublicationArtifacts

using SHA
using TOML
using Printf

# Repository paths and declared source-to-export mapping.
const ROOT = normpath(joinpath(@__DIR__, ".."))
const DATA = joinpath(@__DIR__, "data")
const PLAN = joinpath(@__DIR__, "assembly_plan.toml")
const ESTIMATOR_REFERENCE_MANIFEST = joinpath(@__DIR__, "estimator_reference_manifest.toml")
sha256_file(path) = bytes2hex(open(SHA.sha256, path))
experiment_plan() = TOML.parsefile(PLAN)["experiments"]

"""Accept a historical inventory only when all retained reference records are unchanged."""
function verify_reference_manifest(data, checksum; historical = ESTIMATOR_REFERENCE_MANIFEST)
    current = joinpath(data, "manifest.toml")
    checksum == sha256_file(current) && return true
    checksum == sha256_file(historical) || error("improved/reference bundle mismatch")
    previous = Dict(record["path"] => record for record in TOML.parsefile(historical)["files"])
    retained = TOML.parsefile(current)["files"]
    all(get(previous, record["path"], nothing) == record for record in retained) ||
        error("retained reference records differ from the estimator's historical inventory")
    return true
end

"""Read a rectangular TSV without interpreting strings or silently dropping empty fields."""
function read_table(path)
    lines = readlines(path)
    length(lines) >= 2 || error("empty table: $path")
    columns = String.(split(first(lines), '\t'; keepempty = true))
    length(unique(columns)) == length(columns) || error("duplicate columns: $path")
    rows = Dict{String,String}[]
    for (index, line) in enumerate(lines[2:end])
        isempty(line) && error("blank data row $(index+1): $path")
        values = String.(split(line, '\t'; keepempty = true))
        length(values) == length(columns) || error("ragged row $(index+1): $path")
        push!(rows, Dict(zip(columns, values)))
    end
    return columns, rows
end

"""Return the sorted destination/source pairs, including declared coefficient replicates."""
function source_mapping(experiment)
    mapping = Dict{String,String}(experiment["files"])
    for replicate = 1:get(experiment, "coefficient_replicates", 0)
        name = "replicate_$(lpad(replicate, 5, '0')).coefficients.tsv"
        mapping[name] = "analysis/$name"
    end
    return sort!(collect(mapping); by = first)
end

# Assembly copies frozen bytes; validation below checks their scientific bookkeeping.
"""Copy only declared compact exports. Never modify their original files or run directories."""
function assemble(source_root = ROOT; output = DATA)
    records = Dict{String,Any}[]
    for experiment in experiment_plan(), (destination, source) in source_mapping(experiment)
        origin = joinpath(source_root, experiment["source_root"], source)
        isfile(origin) || error("required historical source is missing: $origin")
        relative = experiment["id"] * "/" * destination
        target = joinpath(output, relative)
        abspath(origin) != abspath(target) || error("source and export must differ")
        mkpath(dirname(target))
        # Reject a conflicting destination rather than replacing frozen data.
        if isfile(target)
            sha256_file(target) == sha256_file(origin) ||
                error("existing frozen export differs: $target")
        else
            cp(origin, target)
        end
        record = Dict{String,Any}(
            "path" => relative,
            "experiment" => experiment["id"],
            "source" => replace(joinpath(experiment["source_root"], source), '\\' => '/'),
            "sha256" => sha256_file(target),
            "bytes" => filesize(target),
        )
        if endswith(target, ".tsv")
            columns, rows = read_table(target)
            record["columns"] = columns
            record["rows"] = length(rows)
        else
            TOML.parsefile(target)
        end
        push!(records, record)
    end
    manifest = Dict(
        "schema_version" => 1,
        "assembly_plan_sha256" => sha256_file(PLAN),
        "scope" => "Historical reference tables, not raw-data or manuscript-figure certification",
        "files" => records,
    )
    open(joinpath(output, "manifest.toml"), "w") do io
        TOML.print(io, manifest; sorted = true)
    end
    verify_bundle(output)
    return length(records)
end

# Numeric table values and the aggregate statistics used by both checks and plots.
number(row, key) = begin
    value = parse(Float64, row[key])
    isfinite(value) || error("nonfinite plotted value in $key")
    value
end
mean_value(values) = sum(values) / length(values)
sem_value(values) =
    length(values) == 1 ? 0.0 :
    sqrt(sum((x - mean_value(values))^2 for x in values) / (length(values) - 1) / length(values))
close_value(actual, expected) = isapprox(actual, expected; atol = 1e-11, rtol = 1e-10)

"""Check exported production provenance, replicate coverage, and reported aggregates."""
function verify_production(directory, experiment)
    metadata = TOML.parsefile(joinpath(directory, "analysis.toml"))
    acquisition = TOML.parsefile(joinpath(directory, "manifest.toml"))
    config = TOML.parsefile(joinpath(directory, "input_config.toml"))
    structure = experiment["kind"] == "structure_production"
    provenance_links =
        structure ?
        [
            ("acquisition_run_id", "run_id"),
            ("acquisition_config_hash", "config_hash"),
            ("acquisition_git_commit", "git_commit"),
            ("acquisition_source_sha256", "repository_source_sha256"),
            ("acquisition_dependency_manifest_sha256", "repository_manifest_sha256"),
        ] : [("run_id", "run_id"), ("config_hash", "config_hash")]
    for (analysis_key, acquisition_key) in provenance_links
        metadata[analysis_key] == acquisition[acquisition_key] ||
            error("provenance mismatch: $analysis_key")
    end
    for key in
        ("git_commit", "julia_version", "repository_source_sha256", "repository_manifest_sha256")
        metadata["analysis_runtime"][key] == acquisition[key] ||
            error("analysis/acquisition mismatch: $key")
    end
    config_hash_key = structure ? "frozen_config_sha256" : "frozen_input_file_sha256"
    sha256_file(joinpath(directory, "input_config.toml")) == metadata[config_hash_key] ||
        error("frozen config checksum mismatch")
    sha256_file(joinpath(directory, "summary.tsv")) == metadata["summary_sha256"] ||
        error("original summary checksum mismatch")
    sum(acquisition["shots_per_time"]) * length(acquisition["replicates"]) ==
    experiment["acquisition_channel_uses"] || error("channel-use count mismatch")
    acquisition["replicates"] == collect(1:experiment["replicates"]) || error("replicate mismatch")
    metadata["degree"] == 1 && metadata["regression"] == "empirical_chebyshev" ||
        error("unexpected regression semantics")
    checkpoints = Int.(metadata["checkpoints"])
    _, summary = read_table(joinpath(directory, "summary.tsv"))
    if structure
        sha256_file(joinpath(directory, "manifest.toml")) ==
        metadata["acquisition_manifest_sha256"] ||
            error("original acquisition manifest checksum mismatch")
        sha256_file(joinpath(directory, "threshold_sweep.tsv")) ==
        metadata["threshold_sweep_sha256"] || error("original threshold-sweep checksum mismatch")
        expected = Set(
            (scope, rep, shot, algorithm) for (scope, reps) in
            [("replicate", acquisition["replicates"]), ("pooled_posthoc", [0])] for rep in reps
            for shot in checkpoints for
            algorithm in ["algorithm1_threshold", "algorithm2_guarded"]
        )
        observed = [
            (
                r["scope"],
                parse(Int, r["replicate"]),
                parse(Int, r["shots_per_positive_time"]),
                r["algorithm"],
            ) for r in summary
        ]
        Set(observed) == expected && length(observed) == length(expected) ||
            error("structure coordinate coverage mismatch")
        for row in summary
            for field in ("precision", "recall", "f1")
                0 <= number(row, field) <= 1 || error("invalid support metric")
            end
            tp, fp, fn =
                (number(row, key) for key in ("true_positive", "false_positive", "false_negative"))
            close_value(number(row, "precision"), tp + fp == 0 ? 1.0 : tp/(tp+fp)) ||
                error("precision/count mismatch")
            close_value(number(row, "recall"), tp/(tp+fn)) || error("recall/count mismatch")
        end
    else
        metadata["query_mode"] == "model_family" || error("expected supplied-family coefficients")
        metadata["projection_method"] == "model_family" || error("unexpected projection semantics")
        sha256_file(joinpath(directory, "aggregate.tsv")) == metadata["aggregate_sha256"] ||
            error("original aggregate checksum mismatch")
        _, aggregate = read_table(joinpath(directory, "aggregate.tsv"))
        expected = Set((rep, shot) for rep in acquisition["replicates"] for shot in checkpoints)
        observed = [
            (parse(Int, r["replicate"]), parse(Int, r["shots_per_positive_time"])) for r in summary
        ]
        Set(observed) == expected && length(observed) == length(expected) ||
            error("coefficient coordinate coverage mismatch")
        sort(parse.(Int, getindex.(aggregate, "shots_per_positive_time"))) == sort(checkpoints) ||
            error("aggregate checkpoints mismatch")
        for row in aggregate
            selected =
                filter(r -> r["shots_per_positive_time"] == row["shots_per_positive_time"], summary)
            for prefix in ("raw", "projected")
                values = [number(r, prefix * "_selected_linf") for r in selected]
                close_value(number(row, prefix * "_linf_mean"), mean_value(values)) ||
                    error("aggregate mean mismatch")
                close_value(number(row, prefix * "_linf_sem"), sem_value(values)) ||
                    error("aggregate SEM mismatch")
            end
            shots = parse(Int, row["shots_per_positive_time"])
            sum(min(shots, n) for n in acquisition["shots_per_time"]) ==
            parse(Int, row["total_shots_per_replicate"]) || error("channel-use axis mismatch")
            for (output, input) in [
                ("physicality_gate_fraction", "physicality_gate"),
                ("oracle_accuracy_target_fraction", "oracle_accuracy_target_met"),
            ]
                all(r -> r[input] in ("true", "false"), selected) || error("invalid Boolean metric")
                close_value(
                    number(row, output),
                    count(r -> r[input]=="true", selected)/length(selected),
                ) || error("success fraction mismatch")
            end
        end
    end
    return true
end

"""Validate the complete frozen inventory, checksums, schemas, and production exports."""
function verify_bundle(data = DATA)
    manifest = TOML.parsefile(joinpath(data, "manifest.toml"))
    manifest["schema_version"] == 1 || error("unsupported bundle schema")
    manifest["assembly_plan_sha256"] == sha256_file(PLAN) ||
        error("assembly plan checksum mismatch")
    expected_paths =
        Set(e["id"] * "/" * dst for e in experiment_plan() for (dst, _) in source_mapping(e))
    records = manifest["files"]
    Set(r["path"] for r in records) == expected_paths &&
    length(records) == length(expected_paths) ||
        error("bundle inventory differs from assembly plan")
    for record in records
        path = joinpath(data, record["path"])
        isfile(path) || error("missing frozen artifact: $path")
        filesize(path) == record["bytes"] || error("artifact byte-count mismatch: $path")
        sha256_file(path) == record["sha256"] || error("artifact checksum mismatch: $path")
        if endswith(path, ".tsv")
            columns, rows = read_table(path)
            columns == record["columns"] && length(rows) == record["rows"] ||
                error("artifact schema mismatch: $path")
        else
            TOML.parsefile(path)
        end
    end
    for experiment in experiment_plan()
        directory = joinpath(data, experiment["id"])
        occursin("production", experiment["kind"]) && verify_production(directory, experiment)
    end
    return length(records)
end

# The renderer shares the validated table readers and statistics in this module.
include("figures.jl")

end
