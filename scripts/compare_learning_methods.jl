#!/usr/bin/env julia
# Paired unknown-structure comparison on independent one-qubit acquisitions.
# Run: julia --project=. -t 2 scripts/compare_learning_methods.jl
# Edit the model and settings below; all methods receive exactly the same shots.

module LearningMethodComparison

using LearningLindbladian
using LinearAlgebra
using Printf
using SHA
using TOML

include(joinpath(@__DIR__, "common_workflow_helpers.jl"))

# =============================================================================
# USER-EDITABLE MODEL AND DEFAULT SETTINGS
# =============================================================================
# The threshold is predeclared, not truth-tuned.
const DEFAULT_SHOTS = 2048
const ROOT_SEED = 20261104
const DEFAULT_REPLICATES = [1, 2, 3]
const ALPHA_BAR = 1.0
const MARGINAL_ERROR = 0.02
const DEGREE = 1
const GROUPS = 7
const NUMBER_OF_TIMES = 5
const DEFAULT_OUTPUT = joinpath(@__DIR__, "..", "reproduced", "method_comparison")

"""Execution settings for paired acquisitions; the scientific constants stay above."""
Base.@kwdef struct ComparisonConfig
    shots::Int = DEFAULT_SHOTS
    seed::UInt64 = UInt64(ROOT_SEED)
    replicates::Vector{Int} = copy(DEFAULT_REPLICATES)
    output::String = DEFAULT_OUTPUT
    threaded::Bool = true
    dry_run::Bool = false
end

function build_model()
    x = PauliWord([1], "X")
    y = PauliWord([1], "Y")
    z = PauliWord([1], "Z")
    hamiltonian = [PauliLocalOperator(PauliTerm(0.2, x)), PauliLocalOperator(PauliTerm(0.1, z))]
    lowering = PauliLocalOperator([1], [PauliTerm(0.5, x), PauliTerm(0.5im, y)])
    model = LocalLindbladian(1; hamiltonian, jumps = [LocalJump(lowering; rate = 0.2)])
    truth_h = Dict(x => 0.2, z => 0.1)
    truth_G = Dict{PauliPair,ComplexF64}(
        (x, x) => 0.05,
        (y, y) => 0.05,
        (x, y) => -0.05im,
        (y, x) => 0.05im,
    )
    # 2*(|.2|+|.1|) + 2*.2 = 1 bounds the local adjoint norm.
    return (; model, truth_h, truth_G)
end

# =============================================================================
# ERROR SUMMARIES AND OUTPUT HELPERS
# =============================================================================

function maximum_coefficient_error(h, G, truth_h, truth_G)
    h_error = maximum(
        (abs(get(h, p, 0.0) - get(truth_h, p, 0.0)) for p in union(keys(h), keys(truth_h)));
        init = 0.0,
    )
    g_error = maximum(
        (abs(get(G, pq, 0.0im) - get(truth_G, pq, 0.0im)) for pq in union(keys(G), keys(truth_G)));
        init = 0.0,
    )
    return max(h_error, g_error)
end

function metric_row(method, seed, replicate, shots, result, truth_h, truth_G)
    raw = result.coefficients
    physical = result.physical
    raw_error = maximum(
        sitewise_coefficient_errors(
            raw.nqubits,
            raw.hamiltonian,
            raw.dissipative,
            truth_h,
            truth_G,
        ),
    )
    physical_error = maximum(
        sitewise_coefficient_errors(
            raw.nqubits,
            physical.hamiltonian,
            physical.dissipative,
            truth_h,
            truth_G,
        ),
    )
    site_traces = [
        sum(
            real(tr(block)) for (region, block) in physical.local_blocks if site in region;
            init = 0.0,
        ) for site = 1:raw.nqubits
    ]
    minimum_eigenvalue =
        minimum((eigmin(Hermitian(block)) for block in values(physical.local_blocks)); init = 0.0)
    return (;
        method,
        seed,
        replicate,
        shots_per_positive_time = shots,
        raw_sitewise_error = raw_error,
        physical_sitewise_error = physical_error,
        physical_maximum_coefficient_error = maximum_coefficient_error(
            physical.hamiltonian,
            physical.dissipative,
            truth_h,
            truth_G,
        ),
        primary_solver_objective = physical.objective_value,
        sitewise_correction = physical.sitewise_correction,
        minimum_block_eigenvalue = minimum_eigenvalue,
        maximum_site_trace = maximum(site_traces),
        trace_budget_violation = physical.trace_budget_violation,
        projection_status = physical.projection_termination_status,
        refinement_status = physical.refinement_termination_status,
        first_stage_ptm_residual = physical.first_stage_ptm_residual,
        final_ptm_residual = physical.weighted_ptm_residual,
        candidate_sitewise_correction = physical.candidate_correction,
        candidate_ptm_residual = physical.candidate_ptm_residual,
        refinement_used = physical.refinement_used,
    )
end

function write_table(path, rows)
    isempty(rows) && throw(ArgumentError("cannot write an empty comparison"))
    return write_tsv(path, keys(first(rows)), (values(row) for row in rows))
end

function mean_and_sem(values)
    average = sum(values) / length(values)
    sem =
        length(values) > 1 ?
        sqrt(
            sum(abs2(value - average) for value in values) /
            (length(values) * (length(values) - 1)),
        ) : nothing
    return average, sem
end

function summary_rows(rows)
    baseline = Dict(
        row.replicate => row.physical_sitewise_error for row in rows if row.method == "paper_mom"
    )
    result = NamedTuple[]
    for method in unique(row.method for row in rows)
        selected = filter(row -> row.method == method, rows)
        errors = [row.physical_sitewise_error for row in selected]
        improvements = [baseline[row.replicate] - row.physical_sitewise_error for row in selected]
        average, sem = mean_and_sem(errors)
        improvement, improvement_sem = mean_and_sem(improvements)
        push!(
            result,
            (;
                method,
                independent_acquisitions = length(selected),
                mean_sitewise_error = average,
                sitewise_sem = isnothing(sem) ? "NA" : sem,
                paired_improvement = improvement,
                paired_improvement_sem = isnothing(improvement_sem) ? "NA" : improvement_sem,
            ),
        )
    end
    return result
end

function source_checksums()
    root = normpath(joinpath(@__DIR__, ".."))
    paths =
        [joinpath("src", file) for file in readdir(joinpath(root, "src")) if endswith(file, ".jl")]
    append!(paths, ["Project.toml", "Manifest.toml", joinpath("scripts", basename(@__FILE__))])
    push!(paths, joinpath("scripts", "common_workflow_helpers.jl"))
    return Dict(
        replace(path, '\\' => '/') => bytes2hex(sha256(read(joinpath(root, path)))) for
        path in paths
    )
end

# =============================================================================
# COMPLETE NUMERICAL WORKFLOW
# =============================================================================

"""Run three paired methods; truth is used only after learning to score errors."""
function run_comparison(;
    shots::Integer = DEFAULT_SHOTS,
    seed::Integer = ROOT_SEED,
    replicates::AbstractVector{<:Integer} = DEFAULT_REPLICATES,
    output::AbstractString = DEFAULT_OUTPUT,
    threaded::Bool = true,
)
    shots >= GROUPS || throw(ArgumentError("shots must be at least $GROUPS"))
    0 <= seed <= typemax(UInt64) || throw(ArgumentError("seed must fit UInt64"))
    !isempty(replicates) && allunique(replicates) ||
        throw(ArgumentError("replicates must be nonempty and unique"))
    all(replicate -> 1 <= replicate <= 65536, replicates) ||
        throw(ArgumentError("replicates must lie in 1:65536"))
    model, truth_h, truth_G = build_model()
    times = chebyshev_lobatto_times(paper_time_horizon(ALPHA_BAR, 1), NUMBER_OF_TIMES)
    design = ProcessShadowDesign(times, [1; fill(Int(shots), NUMBER_OF_TIMES - 1)])
    backend = QuantumOpticsBackend(reltol = 1e-8, abstol = 1e-10)
    rows = NamedTuple[]
    for replicate in replicates
        # Distinct logical replicate IDs give disjoint streams under one root.
        # Nearby root seeds alone can permute overlapping v2 shot streams.
        dataset = simulate_process_shadows(model, design; seed, replicate, backend, threaded)
        settings = (
            alpha_bar = ALPHA_BAR,
            marginal_error = MARGINAL_ERROR,
            degree = DEGREE,
            groups = GROUPS,
            threaded = threaded,
        )
        paper = learn_lindbladian_paper(dataset, 1; settings...)
        mean_only = learn_lindbladian_comparison(dataset, 1; settings..., refinement = :none)
        refined = learn_lindbladian_comparison(dataset, 1; settings...)
        for (method, result) in
            (("paper_mom", paper), ("comparison_mean", mean_only), ("comparison_refined", refined))
            row = metric_row(
                method,
                dataset.root_seed,
                Int(dataset.replicate),
                shots,
                result,
                truth_h,
                truth_G,
            )
            push!(rows, row)
            @printf(
                "replicate=%d %-19s sitewise error=%.6f\n",
                replicate,
                method,
                row.physical_sitewise_error
            )
        end
    end
    directory = abspath(output)
    mkpath(directory)
    aggregate = summary_rows(rows)
    write_table(joinpath(directory, "replicates.tsv"), rows)
    write_table(joinpath(directory, "summary.tsv"), aggregate)
    metadata = Dict(
        "description" => "Paired unknown-family one-qubit comparison; exploratory accuracy.",
        "julia_version" => string(VERSION),
        "model" =>
            Dict("nqubits" => 1, "h_X" => 0.2, "h_Z" => 0.1, "amplitude_damping_rate" => 0.2),
        "backend" =>
            Dict("name" => "QuantumOpticsBackend", "reltol" => 1e-8, "abstol" => 1e-10),
        "root_seed" => string(seed),
        "replicates" => collect(replicates),
        "rng_version" => Int(PROCESS_SHADOW_RNG_VERSION),
        "times" => times,
        "shots_per_time" => design.shots_per_time,
        "channel_uses_per_acquisition" => sum(design.shots_per_time),
        "alpha_bar" => ALPHA_BAR,
        "locality" => 1,
        "groups" => GROUPS,
        "regression" => "empirical_chebyshev",
        "degree" => DEGREE,
        "identity_control" => true,
        "marginal_error" => MARGINAL_ERROR,
        "marginal_error_source" => "Predeclared illustrative allowance; not a certified bound.",
        "refinement_tolerance" => 1e-6,
        "solver_tolerance" => 1e-7,
        "maximum_iterations" => 500,
        "uncertainty" => "SEM across independent replicate streams; differences are paired by replicate.",
        "source_sha256" => source_checksums(),
    )
    open(joinpath(directory, "metadata.toml"), "w") do io
        TOML.print(io, metadata; sorted = true)
    end
    return (; rows, summary = aggregate, output = directory)
end

# =============================================================================
# COMMAND-LINE CONFIGURATION AND ENTRY POINT
# =============================================================================

const HELP = """
Paired paper-close and comparison Lindbladian workflows

Usage:
  julia --project=. -t 2 scripts/compare_learning_methods.jl [options]

Options:
  --shots=N          shots per positive time (default: 2048)
  --seed=N           one root seed (default: 20261104)
  --replicates=LIST  distinct replicate IDs (default: 1,2,3)
  --output=PATH      directory for paired error tables and metadata
  --serial           disable parallel acquisition and estimation
  --dry-run          validate and print settings without writing files
  -h, --help         show this message
"""

"""Parse execution overrides, keeping replicate order and rejecting duplicate options."""
function parse_config(arguments)
    config = ComparisonConfig()
    seen = Set{String}()
    for argument in arguments
        if argument == "--serial"
            config = replace_config(config; threaded = false)
            continue
        elseif argument == "--dry-run"
            config = replace_config(config; dry_run = true)
            continue
        end
        pieces = split(argument, '='; limit = 2)
        length(pieces) == 2 && pieces[1] in ("--shots", "--seed", "--replicates", "--output") ||
            throw(ArgumentError("unknown option: $argument"))
        pieces[1] in seen && throw(ArgumentError("duplicate option: $(pieces[1])"))
        push!(seen, pieces[1])
        if pieces[1] == "--shots"
            config = replace_config(config; shots = parse(Int, pieces[2]))
        elseif pieces[1] == "--seed"
            config = replace_config(config; seed = parse(UInt64, pieces[2]))
        elseif pieces[1] == "--replicates"
            config = replace_config(config; replicates = parse.(Int, split(pieces[2], ',')))
        else
            config = replace_config(config; output = pieces[2])
        end
    end
    validate_config(config)
    return config
end

function validate_config(config::ComparisonConfig)
    config.shots >= GROUPS || throw(ArgumentError("shots must be at least $GROUPS"))
    !isempty(config.replicates) && allunique(config.replicates) ||
        throw(ArgumentError("replicates must be nonempty and unique"))
    all(replicate -> 1 <= replicate <= 65536, config.replicates) ||
        throw(ArgumentError("replicates must lie in 1:65536"))
    isempty(config.output) && throw(ArgumentError("output path cannot be empty"))
    return nothing
end

function print_config(config::ComparisonConfig, io::IO = stdout)
    println(io, "Paired Lindbladian learning comparison")
    println(io, "  shots per positive time = $(config.shots)")
    println(io, "  root seed              = $(config.seed)")
    println(io, "  replicate IDs          = $(join(config.replicates, ','))")
    println(io, "  parallel acquisition   = $(config.threaded && Threads.nthreads() > 1)")
    println(io, "  output                 = $(abspath(config.output))")
    return nothing
end

"""Run the existing paired workflow from a validated editable configuration."""
function run_comparison(config::ComparisonConfig)
    validate_config(config)
    print_config(config)
    config.dry_run && return nothing
    return run_comparison(;
        shots = config.shots,
        seed = config.seed,
        replicates = config.replicates,
        output = config.output,
        threaded = config.threaded,
    )
end

function main(arguments = ARGS)
    if any(argument -> argument in ("-h", "--help"), arguments)
        println(HELP)
        return nothing
    end
    config = parse_config(arguments)
    result = run_comparison(config)
    isnothing(result) && return nothing
    println("Saved paired results to $(result.output)")
    return result
end

end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && LearningMethodComparison.main()
