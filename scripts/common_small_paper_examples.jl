# Shared execution and output helpers for the two small paper examples.
# The numerical steps remain visible in their public run_small_* entry points.

module SmallPaperExampleHelpers

using LearningLindbladian
using Printf
using SHA
using TOML

include(joinpath(@__DIR__, "common_workflow_helpers.jl"))

module Models
include(joinpath(@__DIR__, "common_lindblad_experiments.jl"))
end

module Plots
using Printf
include(joinpath(@__DIR__, "..", "reproducibility", "figures.jl"))
end

const REPOSITORY = normpath(joinpath(@__DIR__, ".."))
const GROUPS = 7
const LOCALITY = 2
const NUMBER_OF_TIMES = 5
const BACKEND_SETTINGS = (
    reltol = 2e-8,
    abstol = 2e-10,
    expansion_tolerance = 1e-12,
    precompute_effective_hamiltonian = true,
)

function validate_config(config)
    config.shots >= GROUPS + 1 || throw(ArgumentError("shots must be at least $(GROUPS + 1)"))
    config.seed >= 0 || throw(ArgumentError("seed must be nonnegative"))
    config.replicates > 0 || throw(ArgumentError("replicates must be positive"))
    isempty(strip(config.output)) && throw(ArgumentError("output must not be empty"))
    normalized = lowercase(replace(abspath(config.output), '\\' => '/'))
    for name in ("runs", "reproducibility", "figures", "src", "config", ".git")
        protected = lowercase(replace(joinpath(REPOSITORY, name), '\\' => '/'))
        (normalized == protected || startswith(normalized, protected * "/")) &&
            throw(ArgumentError("example output must be outside $name"))
    end
    normalized == lowercase(replace(REPOSITORY, '\\' => '/')) &&
        throw(ArgumentError("example output must not be the repository root"))
    return config
end

function parse_config(arguments, defaults)
    config = defaults
    for argument in arguments
        if argument == "--serial"
            config = replace_config(config; threaded = false)
        elseif argument == "--dry-run"
            config = replace_config(config; dry_run = true)
        else
            parts = split(argument, '='; limit = 2)
            length(parts) == 2 || throw(ArgumentError("unknown option $argument; use --help"))
            option, value = parts
            if option == "--shots"
                config = replace_config(config; shots = parse(Int, value))
            elseif option == "--seed"
                config = replace_config(config; seed = parse(Int, value))
            elseif option == "--replicates"
                config = replace_config(config; replicates = parse(Int, value))
            elseif option == "--output"
                config = replace_config(config; output = String(value))
            else
                throw(ArgumentError("unknown option $option; use --help"))
            end
        end
    end
    return validate_config(config)
end

function print_help(script, description, defaults)
    println(description)
    println("Usage: julia --project=. -t auto scripts/$script [options]")
    println("  --shots=N       maximum shots per positive time (default: $(defaults.shots))")
    println("  --seed=N        nonnegative acquisition seed (default: $(defaults.seed))")
    println("  --replicates=N  independent acquisitions (default: $(defaults.replicates))")
    println("  --output=PATH   generated tables, metadata, and SVG (default: $(defaults.output))")
    println("  --serial       disable parallel shadow generation and estimation")
    println("  --dry-run      validate and display settings without simulating or writing")
    println("  --help         display this message")
    println("Low budgets validate execution; they do not guarantee accurate recovery.")
    return nothing
end

shot_checkpoints(shots) = sort!(unique([max(GROUPS, shots ÷ 16), max(GROUPS, shots ÷ 4), shots]))

function sampling_design(config, alpha_bar)
    times = chebyshev_lobatto_times(paper_time_horizon(alpha_bar, LOCALITY), NUMBER_OF_TIMES)
    return ProcessShadowDesign(times, [iszero(time) ? 1 : config.shots for time in times])
end

"""Reuse a nested prefix of each time dataset, preserving its original shot identities."""
function prefix_dataset(dataset::ProcessShadowDataset, shots::Int)
    records = ProcessShadowRecord[]
    counts = Int[]
    for time_id in eachindex(dataset.design.times)
        available = records_at_time(dataset, time_id)
        count = iszero(dataset.design.times[time_id]) ? 1 : shots
        count <= length(available) || throw(ArgumentError("prefix exceeds acquired shots"))
        append!(records, view(available, 1:count))
        push!(counts, count)
    end
    return ProcessShadowDataset(
        dataset.schema_version,
        dataset.rng_version,
        dataset.nqubits,
        dataset.root_seed,
        dataset.replicate,
        dataset.model,
        dataset.backend,
        dataset.protocol,
        ProcessShadowDesign(dataset.design.times, counts),
        records,
        dataset.julia_version,
        dataset.backend_package_versions,
    )
end

function controlled_derivatives(dataset, aggregation; threaded = true)
    traces = estimate_controlled_ptm_time_traces(
        dataset,
        LOCALITY;
        aggregation,
        groups = GROUPS,
        identity_control = true,
        exact_zero = true,
        trace_preservation = true,
        threaded,
    )
    return estimate_ptm_derivatives(traces; degree = 1, exact_intercept = true)
end

function write_rows(path, rows)
    isempty(rows) && throw(ArgumentError("cannot write an empty result table"))
    return write_tsv(path, keys(first(rows)), (values(row) for row in rows))
end

function mean_and_sem(values)
    average = sum(values) / length(values)
    sem =
        length(values) == 1 ? nothing :
        sqrt(
            sum(abs2(value - average) for value in values) /
            (length(values) * (length(values) - 1)),
        )
    return average, sem
end

function aggregate_rows(rows, metrics)
    summary = NamedTuple[]
    for method in unique(row.method for row in rows), shots in unique(row.shots for row in rows)
        selected = filter(row -> row.method == method && row.shots == shots, rows)
        fields = Pair{Symbol,Any}[
            :method=>method,
            :shots=>shots,
            :channel_uses=>first(selected).channel_uses,
            :replicates=>length(selected),
        ]
        for metric in metrics
            average, sem = mean_and_sem([getproperty(row, metric) for row in selected])
            push!(fields, Symbol(metric, :_mean) => average)
            push!(fields, Symbol(metric, :_sem) => (isnothing(sem) ? "NA" : sem))
        end
        push!(summary, (; fields...))
    end
    return summary
end

function write_metadata(config, model_settings, design, task, driver; extra = Dict{String,Any}())
    paths = [
        joinpath("src", name) for
        name in readdir(joinpath(REPOSITORY, "src")) if endswith(name, ".jl")
    ]
    append!(
        paths,
        [
            "Project.toml",
            "Manifest.toml",
            "scripts/$driver",
            "scripts/common_small_paper_examples.jl",
            "scripts/common_workflow_helpers.jl",
            "scripts/common_lindblad_experiments.jl",
        ],
    )
    metadata = Dict{String,Any}(
        "task" => task,
        "purpose" => "Short execution validation; not a published numerical result or accuracy guarantee.",
        "julia_version" => string(VERSION),
        "root_seed" => config.seed,
        "replicates" => config.replicates,
        "shots_per_positive_time" => config.shots,
        "shot_checkpoints" => shot_checkpoints(config.shots),
        "times" => design.times,
        "channel_uses_per_replicate" => sum(design.shots_per_time),
        "model" => model_settings,
        "backend" => Dict(string(key) => value for (key, value) in pairs(BACKEND_SETTINGS)),
        "backend_package_versions" => Dict(
            string(key) => string(value) for (key, value) in
            pairs(backend_package_versions(QuantumOpticsBackend(; BACKEND_SETTINGS...)))
        ),
        "learning" => Dict(
            "locality" => LOCALITY,
            "degree" => 1,
            "groups" => GROUPS,
            "identity_control" => true,
            "exact_zero" => true,
            "exact_intercept" => true,
            "trace_preservation" => true,
            "regression" => "empirical_chebyshev",
        ),
        "uncertainty" => "SEM requires independent acquisitions; NA for a single replicate. Nested prefixes are correlated.",
        "implementation_sha256" => Dict(
            replace(path, '\\' => '/') => bytes2hex(sha256(read(joinpath(REPOSITORY, path)))) for path in paths
        ),
    )
    merge!(metadata, extra)
    open(joinpath(config.output, "metadata.toml"), "w") do io
        TOML.print(io, metadata; sorted = true)
    end
    return metadata
end

end
