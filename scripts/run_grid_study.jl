#!/usr/bin/env julia
# Run the three-size grid study through the same single-experiment driver.
# Run from the repository root:
#   julia --project=. scripts/run_grid_study.jl MODE config/grid_k2_pilot_study.toml
# Modes: init, simulate, verify, analyze, aggregate. Use --help for syntax.
# Edit the study TOML and its three referenced size configs to choose workloads.
# Analysis writes each run's results, then the combined study figures and tables.


include(joinpath(@__DIR__, "aggregate_grid_study.jl"))

# ---------------------------------------------------------------------------
# Resolve the study configuration
# ---------------------------------------------------------------------------
function _study_config_paths(study_path::AbstractString)
    values = TOML.parsefile(study_path)["study"]
    paths = [normpath(joinpath(dirname(study_path), String(path))) for path in values["configs"]]
    length(paths) == 3 || error("the grid study requires exactly three size configs")
    return values, paths
end

# ---------------------------------------------------------------------------
# Run each size and aggregate results
# ---------------------------------------------------------------------------
function run_grid_study(mode::Symbol, study_path::AbstractString)
    mode in (:init, :simulate, :verify, :analyze, :aggregate) ||
        error("mode must be init, simulate, verify, analyze, or aggregate")
    study, paths = _study_config_paths(study_path)
    if mode == :init
        for path in paths
            main(["init", path])
        end
        mkpath(normpath(joinpath(dirname(study_path), "..", "runs", "grid_k2_logs")))
    elseif mode == :simulate
        for path in paths
            main(["simulate", path])
        end
    elseif mode == :verify
        for path in paths
            main(["verify", path])
        end
    elseif mode == :analyze
        for path in paths
            main(["analyze", path])
        end
        aggregate_grid_study(study_path)
    else
        aggregate_grid_study(study_path)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Command-line entry point
# ---------------------------------------------------------------------------
function grid_runner_main(arguments = ARGS)
    if arguments in (["--help"], ["-h"])
        println("usage: julia --project=. scripts/run_grid_study.jl MODE STUDY_CONFIG")
        println("modes: init, simulate, verify, analyze, aggregate")
        return nothing
    end
    length(arguments) == 2 ||
        error("usage: julia --project=. scripts/run_grid_study.jl MODE STUDY_CONFIG")
    run_grid_study(Symbol(arguments[1]), abspath(arguments[2]))
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && grid_runner_main()
