#!/usr/bin/env julia
# Run one configured k=2 Lindbladian experiment on a workstation or cluster shard.
# Run from the repository root:
#   julia --project=. scripts/run_lindblad_experiment.jl MODE CONFIG [options]
# Stages: init -> simulate -> verify -> analyze. Use --help for shard options.
# Edit the TOML config to select the model, shot budget, backend, and learner.
# Outputs go to run.directory in that config; existing manifests freeze settings.
# Shared model, provenance, recovery, and reporting helpers are in the file below.


include(joinpath(@__DIR__, "common_lindblad_experiments.jl"))

# ---------------------------------------------------------------------------
# Command-line options
# ---------------------------------------------------------------------------
function usage(io::IO = stdout)
    println(io, "usage: julia --project=. scripts/run_lindblad_experiment.jl MODE CONFIG [options]")
    println(io, "")
    println(io, "modes: init, simulate, verify, analyze")
    println(io, "options:")
    println(io, "  --replicate-start N   first replicate for this shard")
    println(io, "  --replicate-stop N    last replicate for this shard")
    println(io, "  --time-id N           restrict simulation/verification to one time")
    println(io, "  --chunk-index N       restrict simulation to one chunk per selected time")
end

function parse_cli(arguments)
    length(arguments) >= 2 || begin
        usage(stderr)
        error("MODE and CONFIG are required")
    end
    mode = Symbol(arguments[1])
    mode in (:init, :simulate, :verify, :analyze) || error("unsupported mode $(arguments[1])")
    config_path = abspath(arguments[2])
    options = Dict{String,Int}()
    index = 3
    while index <= length(arguments)
        key = arguments[index]
        key in ("--replicate-start", "--replicate-stop", "--time-id", "--chunk-index") ||
            error("unknown option $key")
        index < length(arguments) || error("$key requires an integer value")
        options[key] = parse(Int, arguments[index+1])
        index += 2
    end
    return mode, config_path, options
end

# ---------------------------------------------------------------------------
# Dispatch one production stage
# ---------------------------------------------------------------------------
function main(arguments = ARGS)
    if arguments == ["--help"] || arguments == ["-h"]
        usage()
        return nothing
    end
    mode, config_path, options = parse_cli(arguments)
    configuration = TOML.parsefile(config_path)
    validate_configuration(configuration)
    run_directory = config_directory(config_path, configuration["run"]["directory"])
    if mode == :init
        initialize(configuration, config_path, run_directory)
        return
    end
    manifest, model, backend = load_frozen(configuration, config_path, run_directory)
    replicates = selected_replicates(manifest, options)
    time_ids = selected_time_ids(manifest, options)
    if mode == :simulate
        chunk_indices = haskey(options, "--chunk-index") ? [options["--chunk-index"]] : nothing
        result = run_shadow_shard(
            model,
            manifest,
            run_directory;
            backend = backend,
            replicates = replicates,
            time_ids = time_ids,
            chunk_indices = chunk_indices,
            threaded = true,
        )
        println("completed=$(length(result.completed)) skipped=$(length(result.skipped))")
    elseif mode == :verify
        result =
            verify_run_chunks(run_directory, manifest; replicates = replicates, time_ids = time_ids)
        println(
            "complete=$(length(result.complete)) missing=$(length(result.missing)) invalid=$(length(result.invalid)) ready=$(result.ready)",
        )
        result.ready || exit(2)
    elseif mode == :analyze
        replicates == manifest.replicates ||
            error("analysis is a single-writer aggregation step and requires every replicate")
        selected_time_ids(manifest, options) == collect(eachindex(manifest.times)) ||
            error("analysis requires every time stratum")
        verification = verify_run_chunks(run_directory, manifest; replicates = replicates)
        verification.ready || error("selected raw shards are incomplete")
        lock_path = joinpath(run_directory, "analysis.lock")
        try
            mkdir(lock_path)
        catch
            error("analysis is already running or a stale lock exists: $lock_path")
        end
        try
            analyze(configuration, manifest, model, run_directory, replicates)
        finally
            isdir(lock_path) && rm(lock_path; recursive = true, force = true)
        end
    end
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
