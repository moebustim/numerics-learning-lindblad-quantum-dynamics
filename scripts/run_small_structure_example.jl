#!/usr/bin/env julia
# Small counterpart of the sparse nine-qubit paper campaign.
# Run: julia --project=. -t auto scripts/run_small_structure_example.jl
# Edit MODEL_SETTINGS below; --help lists execution overrides.

module SmallStructureExample

using LearningLindbladian
include(joinpath(@__DIR__, "common_small_paper_examples.jl"))
const Helpers = SmallPaperExampleHelpers
const Models = Helpers.Models

# =============================================================================
# USER-EDITABLE MODEL AND DEFAULT SETTINGS
# =============================================================================
# Only the 1--2 bond is present; site 3 has onsite dynamics. The learner sees
# all two-local Pauli candidates, including the absent 1--3 and 2--3 bonds.
const MODEL_SETTINGS = Dict{String,Any}(
    "nqubits" => 3,
    "geometry" => "ring",
    "boundary" => "open",
    "hamiltonian_edges" => [[1, 2]],
    "dephasing_edges" => [[1, 2]],
    "field" => 0.24,
    "coupling" => 0.24,
    "bond_dephasing" => 0.24,
    "onsite_amplitude_damping" => 0.96,
    "field_signs" => [1, -1, 1],
)
const ALPHA_BAR = 3.5
const MARGINAL_ERROR = 0.02
const SUPPORT_CUTOFF = 0.115
"""Editable execution settings; one acquisition is a quick workflow check."""
Base.@kwdef struct ExampleConfig
    shots::Int = 512
    seed::Int = 20261106
    replicates::Int = 1
    output::String = joinpath(@__DIR__, "..", "reproduced", "small_structure")
    threaded::Bool = true
    dry_run::Bool = false
end
const DEFAULT_CONFIG = ExampleConfig()

build_model(settings = MODEL_SETTINGS) = Models.build_model(Dict("model" => settings))

# =============================================================================
# LEARNING AND SCORING: NO TRUE SUPPORT IS PASSED TO THE LEARNER
# =============================================================================
function learn_support(dataset; aggregation = :mom, threaded = true)
    derivatives = Helpers.controlled_derivatives(dataset, aggregation; threaded)
    return recover_thresholded_coefficients(derivatives; marginal_error = MARGINAL_ERROR)
end

function support_scores(estimate, truth_chi)
    nonidentity(pair) = !isempty(pair[1].sites) || !isempty(pair[2].sites)
    selected = Set(
        pair for pair in keys(threshold_structure(estimate, SUPPORT_CUTOFF)) if nonidentity(pair)
    )
    actual = Set(pair for (pair, value) in truth_chi if nonidentity(pair) && abs(value) > 1e-12)
    true_positive = length(intersect(selected, actual))
    false_positive = length(setdiff(selected, actual))
    false_negative = length(setdiff(actual, selected))
    precision = isempty(selected) ? 1.0 : true_positive / length(selected)
    recall = isempty(actual) ? 1.0 : true_positive / length(actual)
    return (; precision, recall, true_positive, false_positive, false_negative)
end

function write_support(path, estimate, truth_chi)
    pairs = sort!(
        collect(union(keys(estimate.chi), keys(truth_chi)));
        by = pair -> (Models.word_label(pair[1]), Models.word_label(pair[2])),
    )
    rows = [
        (;
            left = Models.word_label(pair[1]),
            right = Models.word_label(pair[2]),
            truth_real = real(get(truth_chi, pair, 0.0im)),
            truth_imag = imag(get(truth_chi, pair, 0.0im)),
            estimated_real = real(get(estimate.chi, pair, 0.0im)),
            estimated_imag = imag(get(estimate.chi, pair, 0.0im)),
            selected = abs(get(estimate.chi, pair, 0.0im)) > SUPPORT_CUTOFF,
        ) for pair in pairs if !isempty(pair[1].sites) || !isempty(pair[2].sites)
    ]
    return Helpers.write_rows(path, rows)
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
                "$label precision",
                x,
                [row.precision_mean for row in selected];
                color,
            ),
        )
        push!(
            curves,
            Helpers.Plots.curve(
                "$label recall",
                x,
                [row.recall_mean for row in selected];
                color,
                dashed = true,
            ),
        )
    end
    write(
        path,
        Helpers.Plots.chart(
            "Small structure-learning validation",
            "Three qubits; no supplied interaction graph",
            "Canonical-support precision / recall",
            curves;
            logy = false,
            ylimits = (0.0, 1.05),
            notes = [
                "Low-shot workflow check; support is evaluated before physical projection. Accuracy is not guaranteed.",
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
        "Structure example: $(components.nqubits) qubits, $(config.replicates) acquisition(s), prefixes=$checkpoints",
    )
    println(
        "Channel uses per acquisition: $(sum(design.shots_per_time)); output: $(abspath(config.output))",
    )
    config.dry_run && return nothing
    model, truth_h, truth_G, _ = build_model(model_settings)
    truth_chi, _, _ = LearningLindbladian._canonical_chi(truth_h, truth_G)
    mkpath(config.output)
    rows = NamedTuple[]
    last_dataset = nothing
    last_estimate = nothing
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
            estimate = learn_support(prefix; aggregation, threaded = config.threaded)
            scores = support_scores(estimate, truth_chi)
            method = "controlled_$(aggregation)"
            push!(
                rows,
                (; method, replicate, shots, channel_uses = length(prefix.records), scores...),
            )
            if shots == config.shots
                write_support(
                    joinpath(config.output, "replicate_$(replicate)_$(method)_support.tsv"),
                    estimate,
                    truth_chi,
                )
            end
            last_estimate = estimate
        end
        last_dataset = dataset
    end
    summary = Helpers.aggregate_rows(rows, (:precision, :recall))
    Helpers.write_rows(joinpath(config.output, "per_replicate.tsv"), rows)
    Helpers.write_rows(joinpath(config.output, "aggregate.tsv"), summary)
    write_figure(joinpath(config.output, "structure.svg"), summary)
    Helpers.write_metadata(
        config,
        model_settings,
        design,
        "unknown_structure_before_physical_projection",
        basename(@__FILE__);
        extra = Dict{String,Any}(
            "alpha_bar" => ALPHA_BAR,
            "marginal_error" => MARGINAL_ERROR,
            "support_cutoff" => SUPPORT_CUTOFF,
            "threshold_status" => "Illustrative allowance; not a certified bound.",
            "physical_projection" => false,
        ),
    )
    println(
        "Saved structure.svg, per_replicate.tsv, aggregate.tsv, final support tables, and metadata.toml.",
    )
    return (; model, dataset = last_dataset, estimate = last_estimate, rows, summary)
end

parse_config(arguments) = Helpers.parse_config(arguments, DEFAULT_CONFIG)

function main(arguments = ARGS)
    if any(argument -> argument in ("-h", "--help"), arguments)
        return Helpers.print_help(
            basename(@__FILE__),
            "Short unknown-support structure-learning example",
            DEFAULT_CONFIG,
        )
    end
    return run_example(parse_config(arguments))
end

end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && SmallStructureExample.main()
