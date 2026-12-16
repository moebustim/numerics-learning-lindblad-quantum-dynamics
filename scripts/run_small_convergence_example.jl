#!/usr/bin/env julia
# Small counterpart of the known-family nine- and sixteen-qubit paper campaigns.
# Run: julia --project=. -t auto scripts/run_small_convergence_example.jl
# Edit MODEL_SETTINGS below; --help lists execution overrides.

module SmallConvergenceExample

using LearningLindbladian
include(joinpath(@__DIR__, "common_small_paper_examples.jl"))
const Helpers = SmallPaperExampleHelpers
const Models = Helpers.Models

# =============================================================================
# USER-EDITABLE MODEL AND DEFAULT SETTINGS
# =============================================================================
# H = h_1 X_1 + h_2 X_2 + J Z_1 Z_2, with bond dephasing and onsite damping.
# The graph and these operator families are supplied; their coefficients are not.
const MODEL_SETTINGS = Dict{String,Any}(
    "nqubits" => 2,
    "geometry" => "ring",
    "boundary" => "open",
    "coefficient_seed" => "small-convergence-v1",
    "field_range" => [0.192, 0.288],
    "coupling_range" => [0.2635, 0.3565],
    "bond_dephasing_range" => [0.144, 0.216],
    "onsite_amplitude_damping_range" => [0.32, 0.48],
)
const ALPHA_BAR = 3.0
"""Editable execution settings; increase replicates for an uncertainty estimate."""
Base.@kwdef struct ExampleConfig
    shots::Int = 512
    seed::Int = 20261107
    replicates::Int = 1
    output::String = joinpath(@__DIR__, "..", "reproduced", "small_convergence")
    threaded::Bool = true
    dry_run::Bool = false
end
const DEFAULT_CONFIG = ExampleConfig()

build_model(settings = MODEL_SETTINGS) = Models.build_model(Dict("model" => settings))

# =============================================================================
# KNOWN-FAMILY RECONSTRUCTION AND THE SAME MAXIMUM ERROR AS THE PAPER PANELS
# =============================================================================
function family_plan(components)
    support = Models.model_family_chi_support(
        components.nqubits,
        Helpers.LOCALITY,
        components.hamiltonian_edges,
        components.dephasing_edges,
    )
    return supplied_support_plan(
        components.nqubits,
        Helpers.LOCALITY,
        support;
        support_origin = :a_priori_model_family,
        selection_fingerprint = "small-convergence-family-v1",
    )
end

function recover_family(derivatives, plan, components)
    selected = Dict(pair => derivatives.values[pair] for pair in plan.query_plan.pairs)
    residuals =
        Dict(pair => get(derivatives.max_fit_residual, pair, 0.0) for pair in plan.query_plan.pairs)
    restricted = PTMDerivativeEstimate(
        derivatives.nqubits,
        derivatives.locality,
        derivatives.degree,
        derivatives.time_horizon,
        selected,
        residuals,
        derivatives.regression,
        derivatives.exact_intercept,
    )
    raw = recover_supplied_support_coefficients(restricted, plan).coefficients
    projected = Models.project_to_model_family(raw, components)
    return (; raw, projected)
end

function learn_family(dataset, plan, components; aggregation = :mean, threaded = true)
    derivatives = Helpers.controlled_derivatives(dataset, aggregation; threaded)
    return recover_family(derivatives, plan, components)
end

function recovery_error(estimate, truth_h, truth_G, components)
    h_error, g_error = Models.coefficient_errors(estimate, truth_h, truth_G)
    return max(h_error, g_error, Models.physical_parameter_errors(estimate, components).linf)
end

function write_figure(path, summary)
    curves = []
    for (method, color) in (("controlled_mom", "#1764a0"), ("controlled_mean", "#c24a1b"))
        selected = filter(row -> row.method == method, summary)
        x = [row.channel_uses for row in selected]
        label = method == "controlled_mom" ? "Controlled MoM" : "Controlled mean"
        push!(
            curves,
            Helpers.Plots.curve(
                "$label raw",
                x,
                [row.raw_error_mean for row in selected];
                color,
                dashed = true,
            ),
        )
        push!(
            curves,
            Helpers.Plots.curve(
                "$label projected",
                x,
                [row.projected_error_mean for row in selected];
                color,
            ),
        )
    end
    write(
        path,
        Helpers.Plots.chart(
            "Small coefficient-convergence validation",
            "Two qubits; supplied graph and operator family",
            "Maximum recovery error (log scale)",
            curves;
            notes = [
                "Low-shot workflow check; a decreasing curve or a convergence exponent is not guaranteed.",
                "Replicate means; SEM is recorded in aggregate.tsv when available. Nested prefixes are correlated.",
            ],
        ),
    )
end

# =============================================================================
# COMPLETE WORKFLOW: ACQUIRE ONCE, LEARN EACH PREFIX, SAVE TABLES AND FIGURE
# =============================================================================
function run_example(config::ExampleConfig = DEFAULT_CONFIG; model_settings = MODEL_SETTINGS)
    Helpers.validate_config(config)
    components = Models.model_components(Dict("model" => model_settings))
    components.safe_strength_bound <= ALPHA_BAR ||
        throw(ArgumentError("increase ALPHA_BAR for this model"))
    design = Helpers.sampling_design(config, ALPHA_BAR)
    checkpoints = Helpers.shot_checkpoints(config.shots)
    println(
        "Convergence example: $(components.nqubits) qubits, $(config.replicates) acquisition(s), prefixes=$checkpoints",
    )
    println(
        "Channel uses per acquisition: $(sum(design.shots_per_time)); output: $(abspath(config.output))",
    )
    config.dry_run && return nothing
    model, truth_h, truth_G, _ = build_model(model_settings)
    plan = family_plan(components)
    mkpath(config.output)
    rows = NamedTuple[]
    last_dataset = nothing
    last_result = nothing
    for replicate = 1:config.replicates
        backend = QuantumOpticsBackend(; Helpers.BACKEND_SETTINGS...)
        dataset = simulate_process_shadows(
            model,
            design;
            backend,
            seed = config.seed,
            replicate,
            threaded = config.threaded,
        )
        for shots in checkpoints, aggregation in (:mom, :mean)
            prefix = Helpers.prefix_dataset(dataset, shots)
            result = learn_family(prefix, plan, components; aggregation, threaded = config.threaded)
            method = "controlled_$(aggregation)"
            raw_error = recovery_error(result.raw, truth_h, truth_G, components)
            projected_error = recovery_error(result.projected, truth_h, truth_G, components)
            push!(
                rows,
                (;
                    method,
                    replicate,
                    shots,
                    channel_uses = length(prefix.records),
                    raw_error,
                    projected_error,
                ),
            )
            if shots == config.shots
                Models.write_coordinate_table(
                    joinpath(config.output, "replicate_$(replicate)_$(method)_coefficients.tsv"),
                    result.raw,
                    result.projected,
                    truth_h,
                    truth_G,
                )
            end
            last_result = result
        end
        last_dataset = dataset
    end
    summary = Helpers.aggregate_rows(rows, (:raw_error, :projected_error))
    Helpers.write_rows(joinpath(config.output, "per_replicate.tsv"), rows)
    Helpers.write_rows(joinpath(config.output, "aggregate.tsv"), summary)
    write_figure(joinpath(config.output, "convergence.svg"), summary)
    Helpers.write_metadata(
        config,
        model_settings,
        design,
        "supplied_graph_and_operator_family",
        basename(@__FILE__);
        extra = Dict{String,Any}(
            "alpha_bar" => ALPHA_BAR,
            "physical_projection" => "model_family",
            "metric" => "max(canonical h Linf, canonical G Linf, individual physical-parameter Linf)",
            "accuracy_target" => 0.05,
        ),
    )
    println(
        "Saved convergence.svg, per_replicate.tsv, aggregate.tsv, final coefficient tables, and metadata.toml.",
    )
    return (; model, dataset = last_dataset, result = last_result, plan, rows, summary)
end

parse_config(arguments) = Helpers.parse_config(arguments, DEFAULT_CONFIG)

function main(arguments = ARGS)
    if any(argument -> argument in ("-h", "--help"), arguments)
        return Helpers.print_help(
            basename(@__FILE__),
            "Short known-family coefficient-convergence example",
            DEFAULT_CONFIG,
        )
    end
    return run_example(parse_config(arguments))
end

end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && SmallConvergenceExample.main()
