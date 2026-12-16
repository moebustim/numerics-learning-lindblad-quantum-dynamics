#!/usr/bin/env julia
# Validate completed grid-study analyses and build the combined scaling summary.
# Run from the repository root:
#   julia --project=. scripts/aggregate_grid_study.jl config/grid_k2_study.toml
# Edit the study TOML to choose the input configs and output_directory.
# This step reads completed analyses; acquisition and learning run separately.
# The figure reports replicate quantiles and empirical success probabilities.


isdefined(@__MODULE__, :validate_configuration) ||
    include(joinpath(@__DIR__, "run_lindblad_experiment.jl"))

# ---------------------------------------------------------------------------
# Table and summary statistics helpers
# ---------------------------------------------------------------------------
function _read_tsv(path::AbstractString)
    lines = readlines(path)
    length(lines) >= 2 || error("TSV has no data rows: $path")
    header = Symbol.(split(first(lines), '\t'))
    return [
        Dict(header[index] => value for (index, value) in enumerate(split(line, '\t'))) for
        line in lines[2:end] if !isempty(line)
    ]
end

function _quantile(values::AbstractVector{<:Real}, probability::Real)
    sorted = sort!(Float64[values...])
    isempty(sorted) && error("cannot compute a quantile of an empty sample")
    p = Float64(probability)
    0 <= p <= 1 || error("quantile probability must lie in [0,1]")
    position = 1 + p * (length(sorted) - 1)
    lower = floor(Int, position)
    upper = ceil(Int, position)
    lower == upper && return sorted[lower]
    fraction = position - lower
    return (1 - fraction) * sorted[lower] + fraction * sorted[upper]
end

function _binomial_upper_tail(successes::Int, trials::Int, probability::Float64)
    successes == 0 && return 1.0
    total = 0.0
    for count = successes:trials
        total += binomial(trials, count) * probability^count * (1 - probability)^(trials - count)
    end
    return total
end

"""One-sided exact Clopper--Pearson lower confidence bound."""
function clopper_pearson_lower(successes::Integer, trials::Integer, confidence::Real)
    k = Int(successes)
    n = Int(trials)
    0 <= k <= n && n > 0 || error("invalid binomial counts")
    level = Float64(confidence)
    0 < level < 1 || error("confidence must lie strictly between zero and one")
    k == 0 && return 0.0
    alpha = 1 - level
    lower, upper = 0.0, 1.0
    for _ = 1:100
        midpoint = (lower + upper) / 2
        if _binomial_upper_tail(k, n, midpoint) < alpha
            lower = midpoint
        else
            upper = midpoint
        end
    end
    return (lower + upper) / 2
end

# ---------------------------------------------------------------------------
# Validate inputs and assemble per-size results
# ---------------------------------------------------------------------------
function _study_rows(study_path::AbstractString)
    study = TOML.parsefile(study_path)["study"]
    confidence = Float64(study["confidence_level"])
    target_error = Float64(study["target_error"])
    0 < confidence < 1 || error("study confidence_level must lie in (0,1)")
    isfinite(target_error) && target_error > 0 ||
        error("study target_error must be finite and positive")
    config_paths =
        [normpath(joinpath(dirname(study_path), String(path))) for path in study["configs"]]
    rows = NamedTuple[]
    provenance = Dict{String,Any}[]
    common_runtime = nothing
    common_design = nothing
    for config_path in config_paths
        configuration = TOML.parsefile(config_path)
        validate_configuration(configuration)
        String(configuration["learning"]["query_mode"]) == "model_family" ||
            error("grid study requires the a-priori model_family query mode")
        String(configuration["learning"]["accuracy_metric"]) ==
        "physical_parameters_and_canonical_nuisance" ||
            error("grid study requires physical_parameters_and_canonical_nuisance accuracy")
        Float64(configuration["learning"]["accuracy_target_linf"]) == target_error ||
            error("study target_error must equal every frozen run accuracy_target_linf")
        String(get(configuration["projection"], "method", "local_psd")) == "model_family" ||
            error("grid study requires model-family constrained projection")
        components = model_components(configuration)
        components.geometry == "square_open" || error("grid study accepts only square_open models")
        length(unique(components.fields)) > 1 ||
            error("grid study fields are accidentally translation invariant")
        length(unique(components.damping)) > 1 ||
            error("grid study damping rates are accidentally translation invariant")
        length(unique(components.couplings)) > 1 ||
            error("grid study couplings are accidentally translation invariant")
        length(unique(components.dephasing)) > 1 ||
            error("grid study dephasing rates are accidentally translation invariant")
        run_directory = config_directory(config_path, configuration["run"]["directory"])
        manifest = read_run_manifest(joinpath(run_directory, "manifest.toml"))
        assert_runtime_provenance(manifest; repository = normpath(joinpath(@__DIR__, "..")))
        analysis_path = joinpath(run_directory, "analysis", "analysis.toml")
        summary_path = joinpath(run_directory, "analysis", "summary.tsv")
        isfile(analysis_path) && isfile(summary_path) ||
            error("run has not been analyzed: $run_directory")
        analysis = TOML.parsefile(analysis_path)
        analysis_metadata_sha256 = bytes2hex(open(SHA.sha256, analysis_path))
        analysis["run_id"] == string(manifest.run_id) ||
            error("analysis/run-manifest run-id mismatch")
        analysis["config_hash"] == manifest.config_hash ||
            error("analysis/manifest configuration mismatch")
        analysis["accuracy_target_linf"] == target_error ||
            error("analysis target differs from the predeclared study target")
        analysis["accuracy_metric"] == "physical_parameters_and_canonical_nuisance" ||
            error("analysis used the wrong grid-study accuracy metric")
        analysis["projection_method"] == "model_family" ||
            error("analysis did not use model-family constrained projection")
        analysis_runtime = analysis["analysis_runtime"]
        Dict{String,String}(
            string(key) => string(value) for (key, value) in analysis_runtime["package_versions"]
        ) == manifest.package_versions || error("analysis package versions differ from acquisition")
        for (key, expected) in (
            "git_commit" => manifest.git_commit,
            "repository_source_sha256" => manifest.source_sha256,
            "repository_manifest_sha256" => manifest.manifest_sha256,
            "julia_version" => manifest.julia_version,
        )
            string(analysis_runtime[key]) == expected ||
                error("analysis provenance differs from acquisition: $key")
        end
        configuration_digest(configuration) == analysis["canonical_config_sha256"] ||
            error("current grid config differs from the analyzed configuration")
        frozen_path = joinpath(run_directory, "input_config.toml")
        isfile(frozen_path) || error("run is missing its frozen input config")
        configuration_digest(TOML.parsefile(frozen_path)) == configuration_digest(configuration) ||
            error("current grid config differs from the frozen input config")
        bytes2hex(open(SHA.sha256, frozen_path)) == analysis["frozen_input_file_sha256"] ||
            error("frozen grid config checksum differs from analysis metadata")
        frozen_model, _, _, _ = build_model(configuration)
        backend = build_backend(configuration)
        model_fingerprint(frozen_model; expansion_tolerance = backend.expansion_tolerance) ==
        manifest.model_hash || error("grid model does not match the frozen run manifest")
        summary_hash = bytes2hex(open(SHA.sha256, summary_path))
        summary_hash == analysis["summary_sha256"] ||
            error("summary checksum mismatch: $summary_path")
        raw_rows = _read_tsv(summary_path)
        expected_replicates = Int(configuration["run"]["replicates"])
        expected_checkpoints = sort!(unique!(Int[configuration["learning"]["shot_checkpoints"]...]))
        expected_coordinates = Set(
            (replicate, checkpoint) for replicate = 1:expected_replicates for
            checkpoint in expected_checkpoints
        )
        observed_coordinates = Tuple{Int,Int}[]
        for row in raw_rows
            replicate = parse(Int, row[:replicate])
            checkpoint = parse(Int, row[:shots_per_positive_time])
            push!(observed_coordinates, (replicate, checkpoint))
        end
        length(observed_coordinates) == length(expected_coordinates) &&
        length(unique(observed_coordinates)) == length(observed_coordinates) &&
        Set(observed_coordinates) == expected_coordinates ||
            error("summary does not contain the exact replicate/checkpoint Cartesian grid")

        runtime_identity = (
            manifest.git_commit,
            manifest.source_sha256,
            manifest.manifest_sha256,
            manifest.julia_version,
            sort!(collect(manifest.package_versions)),
        )
        if isnothing(common_runtime)
            common_runtime = runtime_identity
        else
            runtime_identity == common_runtime ||
                error("grid runs were acquired with different source/dependency provenance")
        end
        design_identity = (
            manifest.locality,
            manifest.times,
            String(configuration["learning"]["regression"]),
            Int(configuration["learning"]["degree"]),
            Int(configuration["learning"]["groups"]),
            Bool(configuration["learning"]["exact_zero"]),
            Bool(configuration["learning"]["trace_preservation"]),
            String(configuration["learning"]["query_mode"]),
            String(configuration["learning"]["accuracy_metric"]),
            String(get(configuration["projection"], "method", "local_psd")),
            manifest.backend_name,
            sort!(collect(manifest.backend_options)),
        )
        if isnothing(common_design)
            common_design = design_identity
        else
            design_identity == common_design ||
                error("grid runs do not share a common learning/backend design")
        end
        for checkpoint in expected_checkpoints
            selected = sort!(
                [
                    row for
                    row in raw_rows if parse(Int, row[:shots_per_positive_time]) == checkpoint
                ];
                by = row -> parse(Int, row[:replicate]),
            )
            length(selected) == expected_replicates || error(
                "summary has the wrong replicate count for n=$(components.nqubits), N=$checkpoint",
            )
            raw_errors = parse.(Float64, getindex.(selected, :raw_recovery_linf))
            projected_errors = parse.(Float64, getindex.(selected, :projected_recovery_linf))
            all(value -> isfinite(value) && value >= 0, vcat(raw_errors, projected_errors)) ||
                error("summary contains nonfinite or negative recovery errors")
            physical_tokens = getindex.(selected, :physicality_gate)
            all(token -> token in ("true", "false"), physical_tokens) ||
                error("summary contains an invalid physicality flag")
            physical = physical_tokens .== "true"
            strength_tokens = getindex.(selected, :strength_class_gate)
            all(token -> token in ("true", "false"), strength_tokens) ||
                error("summary contains an invalid strength-class flag")
            strength = strength_tokens .== "true"
            successes = count(
                index ->
                    physical[index] && strength[index] && projected_errors[index] <= target_error,
                eachindex(selected),
            )
            push!(
                rows,
                (;
                    nqubits = components.nqubits,
                    side_length = Int(configuration["model"]["side_length"]),
                    edge_count = length(components.edges),
                    shots_per_positive_time = checkpoint,
                    channel_uses_per_replicate = parse(
                        Int,
                        only(unique(getindex.(selected, :total_shots))),
                    ),
                    channel_uses_all_replicates = expected_replicates * parse(
                        Int,
                        only(unique(getindex.(selected, :total_shots))),
                    ),
                    replicates = length(selected),
                    raw_q10 = _quantile(raw_errors, 0.10),
                    raw_median = _quantile(raw_errors, 0.50),
                    raw_q90 = _quantile(raw_errors, 0.90),
                    projected_q10 = _quantile(projected_errors, 0.10),
                    projected_median = _quantile(projected_errors, 0.50),
                    projected_q90 = _quantile(projected_errors, 0.90),
                    zero_generator_recovery_linf = parse(
                        Float64,
                        only(unique(getindex.(selected, :zero_generator_recovery_linf))),
                    ),
                    interval_midpoint_recovery_linf = parse(
                        Float64,
                        only(unique(getindex.(selected, :interval_midpoint_recovery_linf))),
                    ),
                    successful_replicates = successes,
                    empirical_success_fraction = successes / length(selected),
                    success_probability_lower = clopper_pearson_lower(
                        successes,
                        length(selected),
                        confidence,
                    ),
                ),
            )
        end
        push!(
            provenance,
            Dict(
                "nqubits" => components.nqubits,
                "config_path" => relpath(config_path, dirname(study_path)),
                "run_id" => string(manifest.run_id),
                "config_hash" => manifest.config_hash,
                "model_hash" => manifest.model_hash,
                "summary_sha256" => summary_hash,
                "analysis_metadata_sha256" => analysis_metadata_sha256,
                "canonical_config_sha256" => analysis["canonical_config_sha256"],
                "frozen_input_file_sha256" => analysis["frozen_input_file_sha256"],
                "safe_strength_bound" => components.safe_strength_bound,
                "alpha_bar" => Float64(configuration["design"]["alpha_bar"]),
                "time_horizon" => maximum(manifest.times),
                "edge_count" => length(components.edges),
                "physical_parameter_count" => 2 * components.nqubits + 2 * length(components.edges),
                "candidate_support_size" => analysis["candidate_support_size"],
                "planned_query_count" => analysis["planned_query_count"],
                "stochastic_query_count" => analysis["stochastic_query_count"],
                "analytic_query_count" => analysis["analytic_query_count"],
                "planned_support_pattern_count" => analysis["planned_support_pattern_count"],
                "evaluated_support_pattern_count" => analysis["evaluated_support_pattern_count"],
                "diagonal_extension_degree" => analysis["diagonal_extension_degree"],
                "support_amplification" => analysis["support_amplification"],
                "support_origin" => analysis["support_origin"],
                "zero_generator_recovery_linf" => analysis["zero_generator_recovery_linf"],
                "interval_midpoint_recovery_linf" => analysis["interval_midpoint_recovery_linf"],
                "git_commit" => manifest.git_commit,
                "repository_source_sha256" => manifest.source_sha256,
                "repository_manifest_sha256" => manifest.manifest_sha256,
                "julia_version" => manifest.julia_version,
                "package_versions" => manifest.package_versions,
            ),
        )
    end
    length(provenance) == 3 && sort!(unique(row.nqubits for row in rows)) == [4, 9, 16] ||
        error("grid study must contain exactly n=4,9,16")
    sort!(rows; by = row -> (row.nqubits, row.channel_uses_per_replicate))
    return study, rows, provenance
end

# ---------------------------------------------------------------------------
# Render the combined study figure
# ---------------------------------------------------------------------------
function _grid_scaling_svg(
    path::AbstractString,
    label::AbstractString,
    rows,
    confidence::Float64,
    target_error::Float64,
)
    width, height = 1240.0, 570.0
    top, bottom = 70.0, 78.0
    panel_width, panel_height = 510.0, height - top - bottom
    first_left, second_left = 88.0, 700.0
    sizes = sort!(unique(row.nqubits for row in rows))
    colors = Dict(4 => "#2563eb", 9 => "#ea580c", 16 => "#059669")
    x_values = log10.(Float64[row.channel_uses_per_replicate for row in rows])
    x_min, x_max = extrema(x_values)
    x_padding = 0.04 * max(x_max - x_min, 1.0)
    x_min -= x_padding
    x_max += x_padding
    error_values = Float64[]
    for row in rows
        append!(error_values, [row.raw_q10, row.raw_q90, row.projected_q10, row.projected_q90])
    end
    positive_errors = filter(>(0), error_values)
    plot_floor =
        isempty(positive_errors) ? eps(Float64) : max(eps(Float64), minimum(positive_errors) * 1e-6)
    y_min, y_max = extrema(log10.(max.(error_values, plot_floor)))
    y_padding = 0.08 * max(y_max - y_min, 1.0)
    y_min -= y_padding
    y_max += y_padding
    map_x(left, value) = left + (log10(value) - x_min) / (x_max - x_min) * panel_width
    map_error(value) =
        top + (y_max - log10(max(value, plot_floor))) / (y_max - y_min) * panel_height
    map_probability(value) = top + (1 - value) * panel_height
    polyline(left, selected, field, mapper) = join(
        (
            "$(map_x(left, row.channel_uses_per_replicate)),$(mapper(getproperty(row, field)))"
            for row in selected
        ),
        " ",
    )

    atomic_text(path) do io
        println(
            io,
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1240\" height=\"570\" viewBox=\"0 0 1240 570\">",
        )
        println(io, "<rect width=\"1240\" height=\"570\" fill=\"white\"/>")
        println(
            io,
            "<text x=\"620\" y=\"30\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"21\">$(replace(label, "&" => "&amp;"))</text>",
        )
        println(
            io,
            "<text x=\"620\" y=\"51\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"12\" fill=\"#4b5563\">heterogeneous coefficients; no spatial averaging</text>",
        )
        for (left, title) in (
            (first_left, "A  Per-coordinate recovery error"),
            (second_left, "B  Empirical recovery guarantee"),
        )
            println(
                io,
                "<rect x=\"$left\" y=\"$top\" width=\"$panel_width\" height=\"$panel_height\" fill=\"none\" stroke=\"#9ca3af\"/>",
            )
            println(
                io,
                "<text x=\"$left\" y=\"$(top - 14)\" font-family=\"sans-serif\" font-size=\"15\" font-weight=\"600\">$title</text>",
            )
        end
        for fraction in range(0.0, 1.0; length = 5)
            x_log = x_min + fraction * (x_max - x_min)
            for left in (first_left, second_left)
                x = left + fraction * panel_width
                println(
                    io,
                    "<line x1=\"$x\" y1=\"$top\" x2=\"$x\" y2=\"$(top + panel_height)\" stroke=\"#f3f4f6\"/>",
                )
                println(
                    io,
                    "<text x=\"$x\" y=\"$(top + panel_height + 21)\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"11\">$(round(10.0^x_log; sigdigits=2))</text>",
                )
            end
            error_log = y_min + fraction * (y_max - y_min)
            y_error = top + (1 - fraction) * panel_height
            println(
                io,
                "<line x1=\"$first_left\" y1=\"$y_error\" x2=\"$(first_left + panel_width)\" y2=\"$y_error\" stroke=\"#f3f4f6\"/>",
            )
            println(
                io,
                "<text x=\"$(first_left - 10)\" y=\"$(y_error + 4)\" text-anchor=\"end\" font-family=\"sans-serif\" font-size=\"11\">$(round(10.0^error_log; sigdigits=2))</text>",
            )
            probability = fraction
            y_probability = map_probability(probability)
            println(
                io,
                "<line x1=\"$second_left\" y1=\"$y_probability\" x2=\"$(second_left + panel_width)\" y2=\"$y_probability\" stroke=\"#f3f4f6\"/>",
            )
            println(
                io,
                "<text x=\"$(second_left - 10)\" y=\"$(y_probability + 4)\" text-anchor=\"end\" font-family=\"sans-serif\" font-size=\"11\">$(round(probability; digits=2))</text>",
            )
        end
        target_y = map_error(target_error)
        if top <= target_y <= top + panel_height
            println(
                io,
                "<line x1=\"$first_left\" y1=\"$target_y\" x2=\"$(first_left + panel_width)\" y2=\"$target_y\" stroke=\"#6b7280\" stroke-dasharray=\"5 4\"/>",
            )
            println(
                io,
                "<text x=\"$(first_left + panel_width - 5)\" y=\"$(target_y - 5)\" text-anchor=\"end\" font-family=\"sans-serif\" font-size=\"11\" fill=\"#4b5563\">target ε=$(target_error)</text>",
            )
        end
        for n in sizes
            selected = sort!(
                [row for row in rows if row.nqubits == n];
                by = row -> row.channel_uses_per_replicate,
            )
            color = get(colors, n, "#7c3aed")
            upper = [
                (map_x(first_left, row.channel_uses_per_replicate), map_error(row.projected_q90)) for row in selected
            ]
            lower = reverse([
                (map_x(first_left, row.channel_uses_per_replicate), map_error(row.projected_q10)) for row in selected
            ])
            polygon = join(("$(point[1]),$(point[2])" for point in vcat(upper, lower)), " ")
            println(io, "<polygon points=\"$polygon\" fill=\"$color\" fill-opacity=\"0.12\"/>")
            println(
                io,
                "<polyline points=\"$(polyline(first_left, selected, :raw_median, map_error))\" fill=\"none\" stroke=\"$color\" stroke-width=\"1.7\" stroke-dasharray=\"6 4\"/>",
            )
            println(
                io,
                "<polyline points=\"$(polyline(first_left, selected, :projected_median, map_error))\" fill=\"none\" stroke=\"$color\" stroke-width=\"2.7\"/>",
            )
            println(
                io,
                "<polyline points=\"$(polyline(second_left, selected, :success_probability_lower, map_probability))\" fill=\"none\" stroke=\"$color\" stroke-width=\"2.7\"/>",
            )
            for row in selected
                println(
                    io,
                    "<circle cx=\"$(map_x(first_left, row.channel_uses_per_replicate))\" cy=\"$(map_error(row.projected_median))\" r=\"3.5\" fill=\"$color\"/>",
                )
                println(
                    io,
                    "<circle cx=\"$(map_x(second_left, row.channel_uses_per_replicate))\" cy=\"$(map_probability(row.success_probability_lower))\" r=\"3.5\" fill=\"$color\"/>",
                )
            end
        end
        for left in (first_left, second_left)
            println(
                io,
                "<text x=\"$(left + panel_width / 2)\" y=\"$(height - 25)\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"14\">process-shadow channel uses per replicate</text>",
            )
        end
        println(
            io,
            "<text x=\"20\" y=\"$(top + panel_height / 2)\" transform=\"rotate(-90 20 $(top + panel_height / 2))\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"13\">max recovery error (parameters and nuisance h/G)</text>",
        )
        println(
            io,
            "<text x=\"630\" y=\"$(top + panel_height / 2)\" transform=\"rotate(-90 630 $(top + panel_height / 2))\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"13\">$(round(100confidence; digits=1))% lower bound on success probability</text>",
        )
        legend_x, legend_y = first_left + 12, top + 19
        for (offset, n) in enumerate(sizes)
            color = get(colors, n, "#7c3aed")
            y = legend_y + 19 * (offset - 1)
            println(
                io,
                "<line x1=\"$legend_x\" y1=\"$y\" x2=\"$(legend_x + 28)\" y2=\"$y\" stroke=\"$color\" stroke-width=\"3\"/>",
            )
            println(
                io,
                "<text x=\"$(legend_x + 35)\" y=\"$(y + 4)\" font-family=\"sans-serif\" font-size=\"11\">n=$n</text>",
            )
        end
        println(
            io,
            "<text x=\"$(first_left + panel_width - 8)\" y=\"$(top + 18)\" text-anchor=\"end\" font-family=\"sans-serif\" font-size=\"11\" fill=\"#4b5563\">solid: model-family constrained LS; dashed: raw; band: projected 10–90%</text>",
        )
        println(
            io,
            "<text x=\"$(second_left + panel_width - 8)\" y=\"$(top + 18)\" text-anchor=\"end\" font-family=\"sans-serif\" font-size=\"11\" fill=\"#4b5563\">success: error ≤ $(target_error), GKSL and alpha-bar checks pass</text>",
        )
        println(
            io,
            "<text x=\"$(second_left + panel_width - 8)\" y=\"$(top + 36)\" text-anchor=\"end\" font-family=\"sans-serif\" font-size=\"11\" fill=\"#4b5563\">pointwise exact binomial bound; empirical, not theorem-certified</text>",
        )
        println(io, "</svg>")
    end
    atomic_text(string(path, ".sha256")) do io
        println(io, bytes2hex(open(SHA.sha256, path)))
    end
end

# ---------------------------------------------------------------------------
# Write aggregate artifacts and provenance
# ---------------------------------------------------------------------------
function aggregate_grid_study(study_path::AbstractString)
    parsed_study = TOML.parsefile(study_path)
    canonical_study_sha256 = configuration_digest(parsed_study)
    study_file_sha256 = bytes2hex(open(SHA.sha256, study_path))
    study, rows, provenance = _study_rows(study_path)
    output_directory = normpath(joinpath(dirname(study_path), String(study["output_directory"])))
    mkpath(output_directory)
    table_path = joinpath(output_directory, "grid-scaling.tsv")
    _write_named_rows(table_path, rows)
    atomic_text(string(table_path, ".sha256")) do io
        println(io, bytes2hex(open(SHA.sha256, table_path)))
    end
    figure_path = joinpath(output_directory, "grid-scaling.svg")
    _grid_scaling_svg(
        figure_path,
        String(study["label"]),
        rows,
        Float64(study["confidence_level"]),
        Float64(study["target_error"]),
    )
    metadata_path = joinpath(output_directory, "grid-scaling.toml")
    atomic_text(metadata_path) do io
        TOML.print(
            io,
            Dict(
                "label" => String(study["label"]),
                "confidence_level" => Float64(study["confidence_level"]),
                "target_error" => Float64(study["target_error"]),
                "canonical_study_config_sha256" => canonical_study_sha256,
                "study_config_file_sha256" => study_file_sha256,
                "coefficient_model" => "heterogeneous per-site/per-edge; no averaging",
                "projection" => "model-family constrained least-squares with nonnegative rates",
                "study_semantics" => "exploratory size scaling; zero successful replicates is a valid outcome",
                "accuracy_metric" => "physical_parameters_and_canonical_nuisance",
                "accuracy_metric_formula" => "max(per-site/per-edge physical-parameter Linf, canonical h Linf, canonical G Linf)",
                "success_event" => "projected recovery Linf <= target_error AND physicality_gate AND strength_class_gate",
                "guarantee_semantics" => "pointwise one-sided exact Clopper-Pearson lower confidence bound",
                "theorem_certified" => false,
                "regression" => "empirical degree-one shifted Chebyshev",
                "table_sha256" => bytes2hex(open(SHA.sha256, table_path)),
                "figure_sha256" => bytes2hex(open(SHA.sha256, figure_path)),
                "runs" => provenance,
                "aggregation_runtime" =>
                    runtime_provenance(repository = normpath(joinpath(@__DIR__, ".."))),
            );
            sorted = true,
        )
    end
    println("Wrote heterogeneous-grid study to $output_directory")
    return rows
end

# ---------------------------------------------------------------------------
# Command-line entry point
# ---------------------------------------------------------------------------
function grid_study_main(arguments = ARGS)
    if arguments in (["--help"], ["-h"])
        println("usage: julia --project=. scripts/aggregate_grid_study.jl STUDY_CONFIG")
        return nothing
    end
    length(arguments) == 1 ||
        error("usage: julia --project=. scripts/aggregate_grid_study.jl STUDY_CONFIG")
    aggregate_grid_study(abspath(only(arguments)))
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && grid_study_main()
