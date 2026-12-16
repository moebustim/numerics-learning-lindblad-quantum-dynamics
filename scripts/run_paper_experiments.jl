#!/usr/bin/env julia
# Selected paper campaigns: fresh acquisition -> paired learning -> the same plotter.
# Run: julia --project=. scripts/run_paper_experiments.jl --help
# Existing archived results are reproduced separately by `julia plotter.jl --improved`.

module PaperExperiments

using LearningLindbladian
using LinearAlgebra
using SHA
using TOML

include(joinpath(@__DIR__, "reanalyze_estimator_curves.jl"))
const Curves = EstimatorCurves
const Replay = Curves.Replay
const ROOT = Curves.ROOT
const DEFAULT_STUDY = joinpath(ROOT, "config", "paper_campaigns.toml")
const ROW_COLUMNS = filter(
    name -> !(name in ("historical_parity_max_abs", "final_diagnostic_parity_max_abs")),
    Curves.ROW_COLUMNS,
)

"""Resolve existing parents as well as the last component, including links."""
function resolved_path(path)
    path = abspath(path)
    islink(path) && !ispath(path) && error("unresolved symbolic link in output path")
    ispath(path) && return realpath(path)
    parent = dirname(path)
    parent == path && return path
    return joinpath(resolved_path(parent), basename(path))
end

function below(path, parent)
    normalize(value) = lowercase(replace(resolved_path(value), '\\' => '/'))
    return startswith(normalize(path), normalize(parent) * "/")
end

function checked_output(path)
    below(path, joinpath(ROOT, "reproduced")) ||
        error("paper analysis output must be a subdirectory of reproduced/")
    return resolved_path(path)
end

function checked_acquisition(config_path)
    configuration = TOML.parsefile(config_path)
    path = Replay.config_directory(config_path, configuration["run"]["directory"])
    below(path, joinpath(ROOT, "runs")) ||
        below(path, joinpath(ROOT, "reproduced")) ||
        error("acquisition directory must be a subdirectory of runs/ or reproduced/")
    return resolved_path(path)
end

function check_output_tree(path)
    checked_output(path)
    ancestor = resolved_path(path)
    boundary = resolved_path(joinpath(ROOT, "reproduced"))
    while ancestor != boundary
        manifest = joinpath(ancestor, "manifest.toml")
        if isfile(manifest)
            recorded = TOML.parsefile(manifest)
            get(recorded, "schema", "") == "selected_campaign_rerun" &&
            !haskey(recorded, "manifest_version") &&
            !haskey(recorded, "run_id") ||
                error("analysis output overlaps an acquisition or another data bundle")
        end
        isdir(joinpath(ancestor, "chunks")) && error("analysis output overlaps raw chunks")
        ancestor = dirname(ancestor)
    end
    isdir(path) || return nothing
    for (parent, directories, files) in walkdir(path; follow_symlinks = false)
        "chunks" in directories && error("analysis output contains raw chunks")
        for name in [directories; files]
            below(joinpath(parent, name), path) || error("linked path escapes analysis output")
        end
        for name in files
            lowercase(name) == "manifest.toml" || continue
            relative = replace(relpath(joinpath(parent, name), path), '\\' => '/')
            relative == "manifest.toml" && continue
            relative in ["inputs/$campaign/manifest.toml" for campaign in Curves.CAMPAIGNS] || error("analysis output contains another data bundle")
        end
    end
    return nothing
end

"""Read the selected configurations without initializing or simulating anything."""
function load_study(path = DEFAULT_STUDY; class = "all", campaign = nothing, output = nothing)
    class in ("all", "structure", "convergence") || error("unknown example class")
    !isnothing(campaign) && class != "all" && error("choose --class or --campaign, not both")
    path = abspath(path)
    study = TOML.parsefile(path)
    declarations = study["campaigns"]
    all(name in Curves.CAMPAIGNS for name in keys(declarations)) || error("unknown campaign")
    !isnothing(campaign) && !haskey(declarations, campaign) && error("unknown selected campaign")
    selected = filter(Curves.CAMPAIGNS) do name
        haskey(declarations, name) && (
            isnothing(campaign) ? class == "all" || declarations[name]["class"] == class :
            name == campaign
        )
    end
    isempty(selected) && error("no campaign selected")
    for name in selected
        expected = name == "sparse_n9" ? "structure" : "convergence"
        declarations[name]["class"] == expected || error("campaign class mismatch: $name")
    end
    configs = Dict(
        name => normpath(joinpath(dirname(path), declarations[name]["config"])) for
        name in selected
    )
    all(isfile, values(configs)) || error("campaign config is missing")
    foreach(checked_acquisition, values(configs))
    label = isnothing(campaign) ? class : campaign
    destination =
        isnothing(output) ? joinpath(dirname(path), study["paper"]["output_directory"], label) :
        output
    destination = checked_output(destination)
    for config in values(configs)
        raw = checked_acquisition(config)
        (destination == raw || below(destination, raw) || below(raw, destination)) &&
            error("analysis output must be disjoint from acquisition directories")
    end
    return (; path, selected, configs, output = destination)
end

"""Load verified scientific settings; historical private diagnostics are not required."""
function load_campaign(name, config_path)
    configuration = TOML.parsefile(config_path)
    Replay.validate_configuration(configuration)
    directory = checked_acquisition(config_path)
    frozen = TOML.parsefile(joinpath(directory, "input_config.toml"))
    Replay.configuration_digest(frozen) == Replay.configuration_digest(configuration) ||
        error("configuration differs from frozen acquisition")
    manifest = read_run_manifest(joinpath(directory, "manifest.toml"))
    model, truth_h, truth_G, _ = Replay.build_model(frozen)
    backend = Replay.build_backend(frozen)
    design, locality, _ = Replay.build_design(frozen)
    model_fingerprint(model; expansion_tolerance = backend.expansion_tolerance) ==
    manifest.model_hash || error("model differs from acquisition manifest")
    design.times == manifest.times &&
    design.shots_per_time == manifest.shots_per_time &&
    locality == manifest.locality &&
    model.nqubits == manifest.nqubits || error("design differs from acquisition manifest")
    Replay.root_seed(frozen["run"]["root_seed"]) == manifest.root_seed &&
    Int(frozen["run"]["chunk_size"]) == manifest.chunk_size &&
    collect(1:Int(frozen["run"]["replicates"])) == manifest.replicates &&
    Replay.LL._backend_options(backend) == manifest.backend_options ||
        error("acquisition settings differ from manifest")
    learning = frozen["learning"]
    learning["degree"] == 1 &&
    learning["groups"] == 7 &&
    learning["exact_zero"] &&
    learning["trace_preservation"] || error(
        "selected estimator workflow requires degree one, seven groups and analytic constraints",
    )
    expected_query = name == "sparse_n9" ? "full" : "model_family"
    learning["query_mode"] == expected_query || error("campaign inference prior mismatch")
    if name == "sparse_n9" && haskey(frozen, "structure")
        frozen["structure"]["threshold"] == 0.115 ||
            error("selected structure replay uses the fixed paper support cutoff 0.115")
    end
    length(manifest.replicates) >= 2 ||
        error("paper curves require at least two independent acquisitions")
    maximum(manifest.times) <=
    paper_time_horizon(Float64(frozen["design"]["alpha_bar"]), locality) * (1 + 8eps(Float64)) ||
        error("acquisition exceeds paper time horizon")
    prefixes = Int[learning["shot_checkpoints"]...]
    issorted(prefixes) && allunique(prefixes) || error("checkpoints must be increasing and unique")
    truth_chi, _, _ = Replay.LL._canonical_chi(truth_h, truth_G)
    campaign = (;
        name,
        directory,
        manifest,
        frozen,
        model,
        truth_h,
        truth_G,
        truth_chi,
        replicas = manifest.replicates,
        prefixes,
        settings = Dict("degree" => 1),
    )
    return Replay.prepare_campaign(campaign)
end

function copy_input(source, destination)
    if isfile(destination)
        Replay.file_checksum(source) == Replay.file_checksum(destination) ||
            error("copied acquisition input changed: $destination")
    else
        mkpath(dirname(destination))
        cp(source, destination)
    end
    return nothing
end

function provenance(settings, campaigns, raw_inventories)
    checksums = Replay.implementation_checksums()
    for name in ("run_paper_experiments.jl", "reanalyze_estimator_curves.jl")
        checksums["scripts/"*name] = Replay.file_checksum(joinpath(@__DIR__, name))
    end
    metadata = Dict{String,Any}()
    for campaign in campaigns
        name = campaign.name
        inputs = Dict{String,Any}()
        for filename in ("manifest.toml", "input_config.toml")
            source = joinpath(campaign.directory, filename)
            destination = joinpath(settings.output, "inputs", name, filename)
            below(destination, settings.output) || error("copied input escapes analysis output")
            copy_input(source, destination)
            inputs[filename] = Replay.file_checksum(source)
        end
        midpoint = Replay.interval_midpoint_recovery_error(campaign.frozen)
        metadata[name] = Dict(
            "nqubits" => campaign.manifest.nqubits,
            "locality" => campaign.manifest.locality,
            "checkpoints" => campaign.prefixes,
            "replicates" => campaign.replicas,
            "times" => campaign.manifest.times,
            "shots_per_time" => campaign.manifest.shots_per_time,
            "inference_task" =>
                campaign.name == "sparse_n9" ? "full_canonical_support_before_projection" :
                "supplied_graph_and_operator_family",
            "projection" => campaign.name == "sparse_n9" ? "none" : "project_to_model_family",
            "support_cutoff" => campaign.name == "sparse_n9" ? 0.115 : NaN,
            "marginal_error" => campaign.name == "sparse_n9" ? 0.02 : 0.0,
            "accuracy_target_linf" => campaign.frozen["learning"]["accuracy_target_linf"],
            "interval_midpoint_recovery_linf" => isnothing(midpoint) ? NaN : midpoint,
            "acquisition_inputs_sha256" => inputs,
            "raw_chunks" => raw_inventories[name],
            "raw_inventory_sha256" => raw_inventory_checksum(raw_inventories[name]),
            "raw_inventory_scope" => "Complete verified raw-file inventory at analysis start; files are not copied into this compact bundle.",
            "acquisition_directory" => replace(relpath(campaign.directory, ROOT), '\\' => '/'),
        )
    end
    return Dict{String,Any}(
        "schema" => "selected_campaign_rerun",
        "schema_version" => 1,
        "historical_reference_validation" => false,
        "scope" => "New analysis of configured acquisitions; results need not equal the frozen paper curves.",
        "groups" => 7,
        "degree" => 1,
        "exact_zero" => true,
        "exact_intercept" => true,
        "trace_preservation" => true,
        "physical_sdp" => false,
        "methods" => Curves.METHODS,
        "uncertainty" => "One SEM across independent acquisitions; nested prefixes are correlated.",
        "julia_version" => string(VERSION),
        "julia_threads" => Threads.nthreads(),
        "blas_threads" => BLAS.get_num_threads(),
        "implementation_sha256" => checksums,
        "study_sha256" => Replay.file_checksum(settings.path),
        "campaigns" => metadata,
    )
end

function raw_inventory_checksum(records)
    lines = [record["path"] * "\t" * record["sha256"] for record in records]
    return bytes2hex(SHA.sha256(codeunits(join(lines, '\n') * "\n")))
end

function raw_inventory(campaign, verified_paths)
    records = Dict{String,String}[]
    for path in verified_paths
        relative = replace(relpath(path, campaign.directory), '\\' => '/')
        below(path, campaign.directory) || error("raw chunk escapes its acquisition directory")
        push!(records, Dict("path" => relative, "sha256" => Curves.verified_checksum(path)))
    end
    sort!(records; by = record -> record["path"])
    allunique(record["path"] for record in records) || error("duplicate raw chunk path")
    return records
end

function write_bundle(output, rows, metadata, campaigns)
    expected =
        sum(length(c.prefixes) * length(c.replicas) * length(Curves.METHODS) for c in campaigns)
    metadata = deepcopy(metadata)
    metadata["expected_rows"], metadata["completed_rows"] = expected, length(rows)
    metadata["status"] = length(rows) == expected ? "complete" : "partial"
    Curves.write_table(joinpath(output, "per_replicate.tsv"), ROW_COLUMNS, rows)
    Curves.write_table(
        joinpath(output, "aggregate.tsv"),
        Curves.AGGREGATE_COLUMNS,
        Curves.aggregate_rows(rows),
    )
    Replay.atomic_toml(joinpath(output, "provenance.toml"), metadata)
    names = ["per_replicate.tsv", "aggregate.tsv", "provenance.toml"]
    append!(
        names,
        [
            "inputs/$(c.name)/$name" for c in campaigns for
            name in ("manifest.toml", "input_config.toml")
        ],
    )
    files = [
        Dict(
            "path" => name,
            "sha256" => Replay.file_checksum(joinpath(output, name)),
            "bytes" => filesize(joinpath(output, name)),
        ) for name in names
    ]
    Replay.atomic_toml(
        joinpath(output, "manifest.toml"),
        Dict(
            "schema" => "selected_campaign_rerun",
            "schema_version" => 1,
            "status" => metadata["status"],
            "files" => files,
        ),
    )
    return metadata["status"] == "complete"
end

"""Learn all configured checkpoints with checksummed restart snapshots."""
function analyze(settings)
    BLAS.set_num_threads(1)
    check_output_tree(settings.output)
    campaigns = [load_campaign(name, settings.configs[name]) for name in settings.selected]
    raw_inventories = Dict{String,Any}()
    for campaign in campaigns
        (
            resolved_path(settings.output) == resolved_path(campaign.directory) ||
            below(settings.output, campaign.directory) ||
            below(campaign.directory, settings.output)
        ) && error("analysis output must be disjoint from acquisition directories")
        verification = verify_run_chunks(campaign.directory, campaign.manifest)
        verification.ready || error("raw acquisition is incomplete or corrupt: $(campaign.name)")
        raw_inventories[campaign.name] = raw_inventory(campaign, verification.complete)
    end
    mkpath(settings.output)
    lock = joinpath(settings.output, "analysis.lock")
    ispath(lock) && error("analysis is already running or a stale lock exists: $lock")
    mkdir(lock)
    try
        metadata = provenance(settings, campaigns, raw_inventories)
        contract = Replay.configuration_digest(metadata)
        contract_path = joinpath(settings.output, "contract.sha256")
        if isfile(contract_path)
            strip(read(contract_path, String)) == contract ||
                error("analysis contract changed; choose a new output directory")
        else
            Replay.atomic_text(contract_path) do io
                println(io, contract)
            end
        end
        save_bundle() = write_bundle(
            settings.output,
            Curves.collect_rows(settings.output, campaigns, contract; verify_references = false),
            metadata,
            campaigns,
        )
        for campaign in campaigns
            Curves.run_campaign(
                campaign,
                campaign.replicas,
                campaign.prefixes,
                settings.output,
                contract,
                save_bundle;
                verify_references = false,
            )
        end
        save_bundle() || error("analysis remains incomplete")
        println("Completed selected-campaign learning: $(settings.output)")
    finally
        rm(lock)
    end
    return settings.output
end

function main(arguments = ARGS)
    if isempty(arguments) || arguments in (["--help"], ["-h"])
        println(
            "usage: julia --project=. scripts/run_paper_experiments.jl MODE [STUDY] [--class=all|structure|convergence] [--campaign=NAME] [--output=PATH]",
        )
        println("modes: init, simulate, verify, analyze, plot")
        println(
            "simulation/verification shards: --replicate-start=N --replicate-stop=N --time-id=N --chunk-index=N",
        )
        return nothing
    end
    mode = first(arguments)
    mode in ("init", "simulate", "verify", "analyze", "plot") || error("unknown mode")
    rest = arguments[2:end]
    study = !isempty(rest) && !startswith(first(rest), "--") ? popfirst!(rest) : DEFAULT_STUDY
    values = Dict{String,String}()
    for argument in rest
        parts = split(argument, '='; limit = 2)
        length(parts) == 2 && startswith(parts[1], "--") || error("options use --name=value")
        haskey(values, parts[1]) && error("duplicate option")
        values[parts[1]] = parts[2]
    end
    shard_keys = ("--replicate-start", "--replicate-stop", "--time-id", "--chunk-index")
    all(key in ("--class", "--campaign", "--output", shard_keys...) for key in keys(values)) ||
        error("unknown option")
    settings = load_study(
        study;
        class = get(values, "--class", "all"),
        campaign = get(values, "--campaign", nothing),
        output = get(values, "--output", nothing),
    )
    if mode in ("init", "simulate", "verify")
        mode == "init" &&
            any(haskey(values, key) for key in shard_keys) &&
            error("init does not select shards")
        shards = String[]
        for key in shard_keys
            haskey(values, key) && append!(shards, [key, string(parse(Int, values[key]))])
        end
        driver = joinpath(@__DIR__, "run_lindblad_experiment.jl")
        for name in settings.selected
            run(
                `$(Base.julia_cmd()) --startup-file=no --project=$ROOT $driver $mode $(settings.configs[name]) $shards`,
            )
        end
    else
        any(haskey(values, key) for key in shard_keys) &&
            error("analysis/plotting requires complete acquisitions")
        if mode == "analyze"
            analyze(settings)
        else
            run(
                `$(Base.julia_cmd()) --startup-file=no $(joinpath(ROOT, "plotter.jl")) $("--rerun=" * settings.output)`,
            )
        end
    end
    return nothing
end

end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && PaperExperiments.main()
