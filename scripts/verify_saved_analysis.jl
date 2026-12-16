#!/usr/bin/env julia
# Replay saved coefficient sufficient statistics with the current implementation.
# Run from the repository root:
#   julia --project=. scripts/verify_saved_analysis.jl RUN_DIRECTORY NEW_OUTPUT_DIRECTORY
# Select an archived run and a new output directory outside that run.
# The script verifies/copies accumulators, reruns analysis, and compares tables.
# It writes verification.toml and derived outputs without changing the archive.
# This compatibility check does not resume acquisition or recompute raw shadows.


include(joinpath(@__DIR__, "common_lindblad_experiments.jl"))

# ---------------------------------------------------------------------------
# Historical table comparison
# ---------------------------------------------------------------------------
function comparison_rows(path)
    lines = filter(!isempty, readlines(path))
    length(lines) >= 2 || error("table has no data: $path")
    header = split(first(lines), '\t')
    rows = [split(line, '\t'; keepempty = true) for line in lines[2:end]]
    all(row -> length(row) == length(header), rows) || error("ragged table: $path")
    return header, rows
end

"""Compare every historical column; allow explicitly reported floating-point tolerance."""
function compare_saved_table(
    reference,
    regenerated;
    atol = 1e-8,
    rtol = 1e-8,
    diagnostic_only_columns = String[],
)
    expected_header, expected_rows = comparison_rows(reference)
    observed_header, observed_rows = comparison_rows(regenerated)
    length(expected_rows) == length(observed_rows) || error("row-count mismatch: $reference")
    positions = [findfirst(==(name), observed_header) for name in expected_header]
    any(isnothing, positions) && error("missing historical columns: $reference")
    maximum_difference = 0.0
    diagnostic_differences = 0
    differences_by_column = Dict{String,Float64}()
    compared = 0
    for (row_index, (expected, observed)) in enumerate(zip(expected_rows, observed_rows))
        for (column, position) in enumerate(positions)
            left, right = expected[column], observed[position]
            left_value, right_value = tryparse(Float64, left), tryparse(Float64, right)
            if !isnothing(left_value) && !isnothing(right_value)
                equal =
                    isequal(left_value, right_value) ||
                    isapprox(left_value, right_value; atol = atol, rtol = rtol)
                isfinite(left_value) &&
                    isfinite(right_value) &&
                    (maximum_difference = max(maximum_difference, abs(left_value - right_value)))
                if isfinite(left_value) && isfinite(right_value)
                    name = expected_header[column]
                    differences_by_column[name] =
                        max(get(differences_by_column, name, 0.0), abs(left_value - right_value))
                end
            else
                equal = left == right
            end
            if !equal && expected_header[column] in diagnostic_only_columns
                isfinite(left_value) && isfinite(right_value) ||
                    error("nonfinite projected coordinate in $reference")
                diagnostic_differences += 1
            elseif !equal
                error(
                    "saved-analysis mismatch in $(basename(reference)), " *
                    "row $row_index, column $(expected_header[column]): $left != $right",
                )
            end
            compared += 1
        end
    end
    return Dict(
        "rows" => length(expected_rows),
        "cells" => compared,
        "maximum_absolute_difference" => maximum_difference,
        "differences_by_column" => differences_by_column,
        "diagnostic_only_columns" => diagnostic_only_columns,
        "diagnostic_difference_count" => diagnostic_differences,
    )
end

# ---------------------------------------------------------------------------
# Checksum-protected accumulator copying
# ---------------------------------------------------------------------------
function verified_copy(source, destination)
    sidecar = string(source, ".sha256")
    isfile(sidecar) || error("missing checksum: $sidecar")
    expected = first(split(strip(read(sidecar, String))))
    bytes2hex(open(SHA.sha256, source)) == expected || error("checksum mismatch: $source")
    cp(source, destination; force = false)
    cp(sidecar, string(destination, ".sha256"); force = false)
end

"""
Re-evaluate saved sufficient statistics with the current code, in a new directory.

This is an explicit compatibility check, not a resume operation. It neither
changes an acquisition manifest nor bypasses the production provenance checks.
It verifies accumulator checksums and coverage, but does not reread raw shots.
"""
function verify_saved_analysis(source::AbstractString, output::AbstractString)
    source = abspath(source)
    output = abspath(output)
    ispath(output) && error("choose a new output directory: $output")
    source_prefix = string(source, Sys.iswindows() ? '\\' : '/')
    startswith(lowercase(output), lowercase(source_prefix)) &&
        error("verification output must be outside the archived run")
    manifest = read_run_manifest(joinpath(source, "manifest.toml"))
    configuration = TOML.parsefile(joinpath(source, "input_config.toml"))
    validate_configuration(configuration)
    model, _, _, _ = build_model(configuration)
    input_analysis = joinpath(source, "analysis")
    isfile(joinpath(input_analysis, "summary.tsv")) || error("run has no completed analysis")
    checkpoints = learning_checkpoints(configuration, manifest)
    output_analysis = joinpath(output, "analysis")
    mkpath(output_analysis)
    cp(joinpath(source, "manifest.toml"), joinpath(output, "acquisition_manifest.toml"))
    cp(joinpath(source, "input_config.toml"), joinpath(output, "input_config.toml"))
    for replicate in manifest.replicates, checkpoint in checkpoints
        filename = "replicate_$(lpad(replicate, 5, '0')).N_$(lpad(checkpoint, 10, '0')).accumulator.h5"
        verified_copy(joinpath(input_analysis, filename), joinpath(output_analysis, filename))
    end
    analyze(configuration, manifest, model, output, manifest.replicates)
    names = ["summary.tsv", "aggregate.tsv"]
    append!(
        names,
        [
            "replicate_$(lpad(replicate, 5, '0')).coefficients.tsv" for
            replicate in manifest.replicates
        ],
    )
    local_psd = get(configuration["projection"], "method", "local_psd") == "local_psd"
    comparisons = Dict(
        name => compare_saved_table(
            joinpath(input_analysis, name),
            joinpath(output_analysis, name);
            # With refinement disabled the SDP optimizer need not be unique.
            # Require identical raw recovery, objectives, errors, and physicality;
            # report every projected-coordinate difference instead of claiming
            # cross-platform equality of a particular feasible optimizer.
            diagnostic_only_columns = local_psd && endswith(name, ".coefficients.tsv") ?
                                      ["projected_re", "projected_im"] : String[],
        ) for name in names
    )
    varied = any(value["diagnostic_difference_count"] > 0 for value in values(comparisons))
    report = Dict(
        "status" => varied ? "passed_with_reported_projection_variation" : "passed",
        "check" => "current-code replay of checksummed saved accumulators",
        "raw_shots_recomputed" => false,
        "projection_comparison" =>
            local_psd ?
            "strict objectives, metrics and physicality; individual SDP coordinates diagnostic" :
            "strict model-family coordinate and metric comparison",
        "absolute_tolerance" => 1e-8,
        "relative_tolerance" => 1e-8,
        "acquisition_git_commit" => manifest.git_commit,
        "acquisition_julia_version" => manifest.julia_version,
        "acquisition_config_hash" => manifest.config_hash,
        "verification_runtime" => runtime_provenance(),
        "comparisons" => comparisons,
    )
    open(joinpath(output, "verification.toml"), "w") do io
        TOML.print(io, report; sorted = true)
    end
    println("Saved raw recovery and analysis metrics agree: $source")
    varied &&
        println("Individual local-PSD optimizer differences are recorded in verification.toml.")
    return report
end

# ---------------------------------------------------------------------------
# Command-line entry point
# ---------------------------------------------------------------------------
function saved_analysis_main(arguments = ARGS)
    if arguments in (["--help"], ["-h"])
        println(
            "usage: julia --project=. scripts/verify_saved_analysis.jl RUN_DIRECTORY NEW_OUTPUT_DIRECTORY",
        )
        return nothing
    end
    length(arguments) == 2 || error("expected RUN_DIRECTORY and NEW_OUTPUT_DIRECTORY")
    verify_saved_analysis(arguments...)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && saved_analysis_main()
