# Fresh selected-campaign results; included inside PublicationArtifacts after improved_figures.jl.
# Uses the same chart and estimator-series helpers as the frozen paper figures.

function rerun_resolved_path(path)
    path = abspath(path)
    islink(path) && !ispath(path) && error("unresolved symbolic link in rerun path")
    ispath(path) && return realpath(path)
    parent = dirname(path)
    parent == path && return path
    return joinpath(rerun_resolved_path(parent), basename(path))
end

function rerun_below(path, parent)
    normalize(value) = lowercase(replace(rerun_resolved_path(value), '\\' => '/'))
    return startswith(normalize(path), normalize(parent) * "/")
end

function rerun_child_path(parent, relative)
    parts = split(replace(relative, '\\' => '/'), '/')
    !isabspath(relative) && !isempty(relative) && !(".." in parts) ||
        error("unsafe rerun input path")
    path = joinpath(parent, relative)
    rerun_below(path, parent) || error("linked rerun path escapes its directory")
    return path
end

function check_rerun_figure_output(output)
    output = rerun_resolved_path(output)
    boundary = rerun_resolved_path(joinpath(ROOT, "reproduced"))
    rerun_below(output, boundary) || error("rerun figures must be written inside reproduced/")
    ancestor = output
    while ancestor != boundary
        manifest = joinpath(ancestor, "manifest.toml")
        if isfile(manifest)
            recorded = TOML.parsefile(manifest)
            get(recorded, "schema", "") == "selected_campaign_rerun" &&
            !haskey(recorded, "manifest_version") &&
            !haskey(recorded, "run_id") ||
                error("figure output overlaps an acquisition or another data bundle")
        end
        isdir(joinpath(ancestor, "chunks")) && error("figure output overlaps raw chunks")
        ancestor = dirname(ancestor)
    end
    if isdir(output)
        for (parent, directories, files) in walkdir(output; follow_symlinks = false)
            "chunks" in directories && error("figure output contains raw chunks")
            for name in [directories; files]
                rerun_below(joinpath(parent, name), output) ||
                    error("linked figure output escapes its directory")
            end
            any(lowercase(name) == "manifest.toml" for name in files) &&
                error("figure output contains another data bundle")
        end
    end
    return output
end

"""Check a new acquisition analysis without claiming historical numerical parity."""
function verify_rerun_bundle(data)
    manifest = TOML.parsefile(joinpath(data, "manifest.toml"))
    manifest["schema"] == "selected_campaign_rerun" && manifest["schema_version"] == 1 ||
        error("not a selected-campaign rerun bundle")
    manifest["status"] == "complete" || error("rerun analysis is incomplete")
    records = manifest["files"]
    paths = String[entry["path"] for entry in records]
    allunique(paths) || error("duplicate rerun file")
    for entry in records
        name = entry["path"]
        path = rerun_child_path(data, name)
        filesize(path) == entry["bytes"] && sha256_file(path) == entry["sha256"] ||
            error("rerun input checksum mismatch: $name")
    end
    provenance = TOML.parsefile(joinpath(data, "provenance.toml"))
    provenance["schema"] == "selected_campaign_rerun" &&
    provenance["schema_version"] == 1 &&
    provenance["status"] == "complete" || error("inconsistent rerun provenance")
    provenance["historical_reference_validation"] === false ||
        error("new reruns must not claim historical parity")
    provenance["groups"] == 7 &&
    provenance["degree"] == 1 &&
    provenance["physical_sdp"] === false || error("unsupported rerun estimator settings")
    all(
        provenance[key] === true for key in ("exact_zero", "exact_intercept", "trace_preservation")
    ) || error("rerun analytic constraints differ")
    length(provenance["methods"]) == length(IMPROVED_METHODS) &&
    Set(provenance["methods"]) == Set(IMPROVED_METHODS) || error("rerun method inventory differs")
    campaigns = provenance["campaigns"]
    !isempty(campaigns) && all(name in IMPROVED_CAMPAIGNS for name in keys(campaigns)) ||
        error("unknown rerun campaign")
    expected_paths = Set(["per_replicate.tsv", "aggregate.tsv", "provenance.toml"])
    references = Dict{String,Any}()
    for name in IMPROVED_CAMPAIGNS
        if !haskey(campaigns, name)
            references[name] = (; metadata = Dict("checkpoints" => Int[], "replicates" => Int[]))
            continue
        end
        metadata = campaigns[name]
        acquisition_path = "inputs/$name/manifest.toml"
        configuration_path = "inputs/$name/input_config.toml"
        union!(expected_paths, [acquisition_path, configuration_path])
        acquisition = TOML.parsefile(joinpath(data, acquisition_path))
        configuration = TOML.parsefile(joinpath(data, configuration_path))
        for filename in ("manifest.toml", "input_config.toml")
            sha256_file(joinpath(data, "inputs", name, filename)) ==
            metadata["acquisition_inputs_sha256"][filename] ||
                error("rerun acquisition provenance mismatch")
        end
        for key in ("times", "shots_per_time", "replicates", "nqubits", "locality")
            metadata[key] == acquisition[key] || error("rerun acquisition coordinates differ: $key")
        end
        inventory = metadata["raw_chunks"]
        expected_chunks = String[]
        chunk_size = acquisition["chunk_size"]
        chunk_size isa Integer && !(chunk_size isa Bool) && chunk_size > 0 ||
            error("invalid acquisition chunk size")
        all(
            value -> value isa Integer && !(value isa Bool) && value > 0,
            [acquisition["shots_per_time"]; acquisition["replicates"]],
        ) || error("invalid raw inventory coordinates")
        length(acquisition["times"]) == length(acquisition["shots_per_time"]) ||
            error("invalid raw time inventory")
        chunk_count =
            length(acquisition["replicates"]) *
            sum(cld(BigInt(count), BigInt(chunk_size)) for count in acquisition["shots_per_time"])
        length(inventory) == chunk_count || error("raw inventory chunk count differs")
        for replicate in acquisition["replicates"], time_id in eachindex(acquisition["times"])
            count = acquisition["shots_per_time"][time_id]
            for start = 1:chunk_size:count
                stop = min(start + chunk_size - 1, count)
                push!(
                    expected_chunks,
                    "chunks/replicate_$(lpad(replicate, 5, '0'))/time_$(lpad(time_id, 5, '0'))/shots_$(lpad(start, 10, '0'))_$(lpad(stop, 10, '0')).h5",
                )
            end
        end
        raw_paths = [record["path"] for record in inventory]
        raw_paths == sort!(expected_chunks) || error("rerun raw-file inventory coverage differs")
        all(occursin(r"^[0-9a-f]{64}$", record["sha256"]) for record in inventory) ||
            error("invalid raw-file checksum")
        lines = [record["path"] * "\t" * record["sha256"] for record in inventory]
        checksum = bytes2hex(SHA.sha256(codeunits(join(lines, '\n') * "\n")))
        checksum == metadata["raw_inventory_sha256"] ||
            error("rerun raw inventory checksum differs")
        prefixes, replicas = metadata["checkpoints"], metadata["replicates"]
        times, counts = metadata["times"], metadata["shots_per_time"]
        length(times) == length(counts) >= 2 &&
        all(isfinite, times) &&
        issorted(times) &&
        allunique(times) &&
        first(times) == 0 &&
        all(value -> value isa Integer && value > 0, counts) &&
        first(counts) == 1 || error("invalid rerun time allocation")
        length(times) == configuration["design"]["number_of_times"] &&
        all(==(configuration["design"]["shots_per_positive_time"]), counts[2:end]) ||
            error("rerun shot allocation differs from frozen design")
        alpha = configuration["design"]["alpha_bar"]
        isfinite(alpha) &&
        alpha > 0 &&
        metadata["locality"] == 2 &&
        last(times) <= (1 / (8alpha)) * (1 + 8eps(Float64)) || error("invalid rerun time horizon")
        all(value -> value isa Integer && !(value isa Bool), [prefixes; replicas]) ||
            error("checkpoint and replicate identifiers must be integers")
        !isempty(prefixes) &&
        issorted(prefixes) &&
        allunique(prefixes) &&
        all(shot -> 7 <= shot <= maximum(metadata["shots_per_time"]), prefixes) ||
            error("invalid rerun checkpoints")
        length(replicas) >= 2 && allunique(replicas) && all(>(0), replicas) ||
            error("rerun SEM requires independent replicate identifiers")
        replicas == collect(1:configuration["run"]["replicates"]) &&
        last(prefixes) == maximum(counts) ||
            error("rerun acquisition coverage differs from the frozen configuration")
        learning = configuration["learning"]
        metadata["nqubits"] == configuration["model"]["nqubits"] ||
            error("rerun frozen model size differs")
        close_value(metadata["accuracy_target_linf"], learning["accuracy_target_linf"]) ||
            error("rerun accuracy target differs from the frozen configuration")
        prefixes == learning["shot_checkpoints"] &&
        learning["degree"] == 1 &&
        learning["groups"] == 7 &&
        learning["exact_zero"] &&
        learning["trace_preservation"] || error("rerun frozen learner differs")
        structure = name == "sparse_n9"
        learning["query_mode"] == (structure ? "full" : "model_family") ||
            error("rerun prior mismatch")
        metadata["inference_task"] == (
            structure ? "full_canonical_support_before_projection" :
            "supplied_graph_and_operator_family"
        ) || error("rerun inference label mismatch")
        metadata["projection"] == (structure ? "none" : "project_to_model_family") ||
            error("rerun projection label mismatch")
        metadata["marginal_error"] == (structure ? 0.02 : 0.0) || error("rerun threshold differs")
        if structure
            metadata["support_cutoff"] == 0.115 || error("rerun support cutoff differs")
        else
            isfinite(metadata["accuracy_target_linf"]) &&
            metadata["accuracy_target_linf"] > 0 &&
            isfinite(metadata["interval_midpoint_recovery_linf"]) &&
            metadata["interval_midpoint_recovery_linf"] > 0 ||
                error("rerun coefficient baselines must be finite and positive")
        end
        references[name] = (; metadata, acquisition)
    end
    Set(paths) == expected_paths || error("rerun compact file inventory differs")
    columns, rows = read_table(joinpath(data, "per_replicate.tsv"))
    any(occursin("parity", column) for column in columns) &&
        error("rerun rows must not claim reference parity")
    aggregate_columns, aggregate = read_table(joinpath(data, "aggregate.tsv"))
    verify_improved_replicates(rows, references)
    verify_improved_aggregates(aggregate, rows, references)
    metrics = [column[1:(end-5)] for column in aggregate_columns if endswith(column, "_mean")]
    for row in aggregate
        selected = filter(sample -> improved_coordinate(sample) == improved_coordinate(row), rows)
        for metric in metrics
            values = [parse(Float64, sample[metric]) for sample in selected]
            in_scope =
                row["campaign"] == "sparse_n9" ? !startswith(metric, "projected_") :
                startswith(metric, "raw_") || startswith(metric, "projected_")
            if in_scope
                all(value -> isfinite(value) && value >= 0, values) ||
                    error("invalid rerun metric: $metric")
                close_value(number(row, metric * "_mean"), mean_value(values)) &&
                close_value(number(row, metric * "_sem"), sem_value(values)) ||
                    error("rerun aggregate differs: $metric")
            else
                all(isnan, values) &&
                all(isnan(parse(Float64, row[metric*suffix])) for suffix in ("_mean", "_sem")) ||
                    error("out-of-scope rerun metric must be NaN: $metric")
            end
        end
    end
    for row in rows, key in ("checkpoint_sha256", "source_inventory_sha256")
        occursin(r"^[0-9a-f]{64}$", row[key]) || error("invalid rerun checkpoint fingerprint")
    end
    length(rows) == provenance["expected_rows"] == provenance["completed_rows"] ||
        error("rerun row counts differ")
    return (; rows, aggregate, provenance)
end

function render_rerun_artifacts(data)
    verified = verify_rerun_bundle(data)
    artifacts = Dict{String,String}()
    plot_metadata = Dict{String,Any}()
    for name in IMPROVED_CAMPAIGNS
        haskey(verified.provenance["campaigns"], name) || continue
        metadata = deepcopy(verified.provenance["campaigns"][name])
        metadata["original_replicates"] = metadata["replicates"]
        metadata["title"] = "Configured acquisition n=$(metadata["nqubits"]) ($name)"
        metadata["size_label"] = name
        metadata["data_note"] = "Configured acquisitions; paired estimators share shots; nested prefixes are correlated."
        plot_metadata[name] = metadata
        if name == "sparse_n9"
            improved_support_artifacts!(artifacts, verified.aggregate, metadata)
        else
            improved_coefficient_artifacts!(artifacts, verified.aggregate, name, metadata)
        end
    end
    improved_combined_coefficient_artifact!(
        artifacts,
        verified.aggregate,
        plot_metadata;
        title = "Configured coefficient convergence",
    )
    return Dict(
        replace(name, r"^improved_" => "rerun_") => content for (name, content) in artifacts
    )
end

"""Render the current-run curves; frozen figures and their manifests are untouched."""
function write_rerun_figures(output; data)
    output = check_rerun_figure_output(output)
    verified = verify_rerun_bundle(data)
    for metadata in values(verified.provenance["campaigns"])
        raw = rerun_resolved_path(joinpath(ROOT, metadata["acquisition_directory"]))
        (output == raw || rerun_below(output, raw) || rerun_below(raw, output)) &&
            error("rerun figures must be disjoint from acquisition directories")
    end
    rendered = render_rerun_artifacts(data)
    foreach(
        name -> rerun_child_path(output, name),
        [collect(keys(rendered)); "rerun_manifest.toml"],
    )
    mkpath(output)
    records = Dict{String,Any}[]
    for name in sort!(collect(keys(rendered)))
        path = rerun_child_path(output, name)
        write(path, rendered[name])
        push!(
            records,
            Dict("path" => name, "sha256" => sha256_file(path), "bytes" => filesize(path)),
        )
    end
    open(rerun_child_path(output, "rerun_manifest.toml"), "w") do io
        TOML.print(
            io,
            Dict(
                "schema" => "selected_campaign_rerun_figures",
                "schema_version" => 1,
                "data_manifest_sha256" => sha256_file(joinpath(data, "manifest.toml")),
                "files" => records,
            );
            sorted = true,
        )
    end
    return count(endswith(".svg"), keys(rendered))
end

function verify_rerun_figures(output; data)
    rendered = render_rerun_artifacts(data)
    manifest = TOML.parsefile(joinpath(output, "rerun_manifest.toml"))
    manifest["schema"] == "selected_campaign_rerun_figures" && manifest["schema_version"] == 1 ||
        error("unknown rerun figure manifest")
    manifest["data_manifest_sha256"] == sha256_file(joinpath(data, "manifest.toml")) ||
        error("rerun figures use a different data bundle")
    entries = manifest["files"]
    length(entries) == length(rendered) &&
    Set(entry["path"] for entry in entries) == Set(keys(rendered)) ||
        error("rerun figure inventory differs")
    for entry in entries
        path = joinpath(output, entry["path"])
        filesize(path) == entry["bytes"] &&
        sha256_file(path) == entry["sha256"] &&
        read(path, String) == rendered[entry["path"]] || error("rerun figure differs")
    end
    return count(endswith(".svg"), keys(rendered))
end
