# Included inside PublicationArtifacts only for the opt-in improved-data workflow.
# Reuses the reference renderer and statistics without changing reference outputs.

const IMPROVED_CAMPAIGNS = ("cloud_n9", "grid_n16", "sparse_n9")
const IMPROVED_METHODS = ("historical_raw_mom", "controlled_mom", "controlled_mean")
const IMPROVED_METRICS = (
    "raw_recovery_linf",
    "projected_recovery_linf",
    "support_precision",
    "support_recall",
    "support_f1",
)

function improved_reference(campaign, reference_data)
    id = campaign == "sparse_n9" ? "gapped_n9" : campaign
    directory = joinpath(reference_data, id)
    metadata = TOML.parsefile(joinpath(directory, "analysis.toml"))
    acquisition = TOML.parsefile(joinpath(directory, "manifest.toml"))
    rows = last(read_table(joinpath(directory, "summary.tsv")))
    return (; directory, metadata, acquisition, rows)
end

function improved_metric_in_scope(campaign, metric)
    return campaign == "sparse_n9" ? metric != "projected_recovery_linf" :
           metric in ("raw_recovery_linf", "projected_recovery_linf")
end

function improved_coordinate(row; replicate = false)
    coordinate = (row["campaign"], row["method"], parse(Int, row["shots_per_positive_time"]))
    return replicate ? (coordinate..., parse(Int, row["replicate"])) : coordinate
end

function verify_improved_metadata(provenance, references)
    provenance["schema_version"] == 1 || error("unsupported improved provenance schema")
    provenance["status"] == "complete" || error("improved analysis is incomplete")
    provenance["new_acquisition"] === false && provenance["physical_sdp"] === false ||
        error("improved figures require estimator-only reanalysis")
    campaigns = provenance["campaigns"]
    Set(keys(campaigns)) == Set(IMPROVED_CAMPAIGNS) || error("improved campaign inventory mismatch")
    for campaign in IMPROVED_CAMPAIGNS
        metadata = campaigns[campaign]
        original = references[campaign].metadata
        structure = campaign == "sparse_n9"
        metadata["new_acquisition"] === false && metadata["physical_sdp"] === false ||
            error("improved campaign is not estimator-only reanalysis")
        metadata["groups"] == 7 && metadata["degree"] == 1 && metadata["locality"] == 2 ||
            error("improved estimator configuration differs from the declared workflow")
        all(
            metadata[key] === true for
            key in ("exact_zero", "exact_intercept", "trace_preservation")
        ) || error("improved analytic constraints differ from the declared workflow")
        metadata["inference_task"] == (
            structure ? "full_canonical_support_before_projection" :
            "supplied_graph_and_operator_family"
        ) || error("improved inference scope differs from the plot labels")
        metadata["projection"] == (structure ? "none" : "project_to_model_family") ||
            error("improved projection differs from the plot labels")
        metadata["thresholding"] === structure || error("improved thresholding scope mismatch")
        metadata["historical_method_marginal_error"] == 0.0 ||
            error("historical baseline must retain the original inversion")
        metadata["times"] == references[campaign].acquisition["times"] &&
        metadata["shots_per_time"] == references[campaign].acquisition["shots_per_time"] ||
            error("improved acquisition coordinates differ from the original campaign")
        for (key, filename) in (
            ("manifest_sha256", "manifest.toml"),
            ("frozen_config_sha256", "input_config.toml"),
            ("historical_summary_sha256", "summary.tsv"),
            ("historical_analysis_sha256", "analysis.toml"),
        )
            metadata[key] == sha256_file(joinpath(references[campaign].directory, filename)) ||
                error("improved historical provenance mismatch: $campaign/$filename")
        end
        metadata["original_checkpoints"] == original["checkpoints"] ||
            error("improved checkpoints differ from the original campaign: $campaign")
        metadata["original_replicates"] == original["replicates"] ||
            error("improved replicate coverage differs from the original campaign: $campaign")
        metadata["nqubits"] == (campaign == "grid_n16" ? 16 : 9) ||
            error("improved system size mismatch: $campaign")
        if structure
            metadata["support_cutoff"] == original["threshold"] ||
                error("improved support cutoff differs from the historical cutoff")
            marginal_error = metadata["marginal_error"]
            isfinite(marginal_error) && marginal_error >= 0 || error("invalid marginal threshold")
        else
            metadata["marginal_error"] == 0.0 ||
                error("supplied-family inversion must remain unchanged")
            for key in ("accuracy_target_linf", "interval_midpoint_recovery_linf")
                close_value(metadata[key], original[key]) ||
                    error("improved baseline mismatch: $key")
            end
        end
    end
    return true
end

function verify_improved_replicates(rows, references)
    expected = Set(
        (campaign, method, Int(shot), Int(replicate)) for campaign in IMPROVED_CAMPAIGNS for
        method in IMPROVED_METHODS for shot in references[campaign].metadata["checkpoints"] for
        replicate in references[campaign].metadata["replicates"]
    )
    observed = [improved_coordinate(row; replicate = true) for row in rows]
    Set(observed) == expected && length(observed) == length(expected) ||
        error("improved replicate/checkpoint/method coverage mismatch")
    for row in rows
        campaign = row["campaign"]
        reference = references[campaign]
        shots = parse(Int, row["shots_per_positive_time"])
        index = findfirst(==(shots), reference.metadata["checkpoints"])
        parse(Int, row["checkpoint_index"]) == index || error("improved checkpoint index mismatch")
        channel_uses = sum(min(shots, count) for count in reference.acquisition["shots_per_time"])
        parse(Int, row["total_shots_per_replicate"]) == channel_uses ||
            error("improved channel-use axis mismatch")
        for metric in IMPROVED_METRICS
            if improved_metric_in_scope(campaign, metric)
                value = number(row, metric)
                value >= 0 || error("negative improved error or support metric")
                startswith(metric, "support_") && value > 1 && error("invalid support metric")
            else
                isnan(parse(Float64, row[metric])) || error("out-of-scope metric must be NaN")
            end
        end
        if campaign == "sparse_n9"
            tp, fp, fn = (
                parse(Int, row[key]) for
                key in ("true_positive", "false_positive", "false_negative")
            )
            min(tp, fp, fn) >= 0 || error("negative support count")
            tp + fn > 0 || error("empty historical truth support")
            close_value(number(row, "support_precision"), tp + fp == 0 ? 1.0 : tp / (tp + fp)) ||
                error("improved precision/count mismatch")
            close_value(number(row, "support_recall"), tp / (tp + fn)) ||
                error("improved recall/count mismatch")
            close_value(number(row, "support_f1"), 2tp / (2tp + fp + fn)) ||
                error("improved F1/count mismatch")
            haskey(row, "selected_support") &&
                parse(Int, row["selected_support"]) != tp + fp &&
                error("improved selected-support count mismatch")
        end
    end
    return true
end

function verify_improved_aggregates(aggregate, rows, references)
    expected = Set(
        (campaign, method, Int(shot)) for campaign in IMPROVED_CAMPAIGNS for
        method in IMPROVED_METHODS for shot in references[campaign].metadata["checkpoints"]
    )
    observed = improved_coordinate.(aggregate)
    Set(observed) == expected && length(observed) == length(expected) ||
        error("improved aggregate coverage mismatch")
    for row in aggregate
        coordinate = improved_coordinate(row)
        selected = filter(sample -> improved_coordinate(sample) == coordinate, rows)
        parse(Int, row["replicates"]) == length(selected) ||
            error("improved replicate count mismatch")
        for key in ("checkpoint_index", "total_shots_per_replicate")
            all(sample -> sample[key] == row[key], selected) ||
                error("improved aggregate axis mismatch")
        end
        for metric in IMPROVED_METRICS
            if improved_metric_in_scope(row["campaign"], metric)
                values = [number(sample, metric) for sample in selected]
                close_value(number(row, metric * "_mean"), mean_value(values)) ||
                    error("improved aggregate mean mismatch: $metric")
                close_value(number(row, metric * "_sem"), sem_value(values)) ||
                    error("improved aggregate SEM mismatch: $metric")
            else
                all(isnan(parse(Float64, row[metric*suffix])) for suffix in ("_mean", "_sem")) ||
                    error("out-of-scope aggregate metric must be NaN")
            end
        end
    end
    return true
end

function verify_improved_historical_rows(rows, references)
    for row in rows
        row["method"] == "historical_raw_mom" || continue
        campaign = row["campaign"]
        structure = campaign == "sparse_n9"
        selected = filter(references[campaign].rows) do original
            same_coordinate =
                original["replicate"] == row["replicate"] &&
                original["shots_per_positive_time"] == row["shots_per_positive_time"]
            return same_coordinate && (
                !structure || (
                    original["scope"] == "replicate" &&
                    original["algorithm"] == "algorithm1_threshold"
                )
            )
        end
        length(selected) == 1 || error("historical comparison row is missing or ambiguous")
        original = only(selected)
        fields =
            structure ?
            (
                ("support_precision", "precision"),
                ("support_recall", "recall"),
                ("support_f1", "f1"),
            ) :
            (
                ("raw_recovery_linf", "raw_recovery_linf"),
                ("projected_recovery_linf", "projected_recovery_linf"),
            )
        for (current, historical) in fields
            isapprox(number(row, current), number(original, historical); atol = 1e-9, rtol = 0) ||
                error(
                    "improved historical baseline does not reproduce the frozen summary: $campaign",
                )
        end
        if structure
            all(
                row[key] == original[key] for
                key in ("true_positive", "false_positive", "false_negative")
            ) || error("historical support counts differ")
        end
    end
    return true
end

"""Verify improved tables, complete original coverage, SEMs, and the historical control."""
function verify_improved_bundle(data = joinpath(DATA, "improved_learning"); reference_data = DATA)
    verify_bundle(reference_data)
    manifest_path = joinpath(data, "manifest.toml")
    isfile(manifest_path) || error("improved compact bundle is missing: $manifest_path")
    manifest = TOML.parsefile(manifest_path)
    manifest["schema_version"] == 1 || error("unsupported improved bundle schema")
    manifest["status"] == "complete" || error("improved bundle is incomplete")
    verify_reference_manifest(reference_data, manifest["reference_bundle_sha256"])
    records = manifest["files"]
    expected = Set(["per_replicate.tsv", "aggregate.tsv", "provenance.toml"])
    Set(record["path"] for record in records) == expected && length(records) == length(expected) ||
        error("improved bundle inventory mismatch")
    for record in records
        path = joinpath(data, record["path"])
        isfile(path) || error("missing improved artifact: $path")
        filesize(path) == record["bytes"] || error("improved artifact byte-count mismatch")
        sha256_file(path) == record["sha256"] || error("improved artifact checksum mismatch")
        if endswith(path, ".tsv")
            columns, rows = read_table(path)
            columns == record["columns"] && length(rows) == record["rows"] ||
                error("improved artifact schema mismatch")
        end
    end
    provenance = TOML.parsefile(joinpath(data, "provenance.toml"))
    provenance["reference_bundle_sha256"] == manifest["reference_bundle_sha256"] ||
        error("improved provenance/reference bundle mismatch")
    references = Dict(
        campaign => improved_reference(campaign, reference_data) for campaign in IMPROVED_CAMPAIGNS
    )
    columns, rows = read_table(joinpath(data, "per_replicate.tsv"))
    required = [
        "campaign",
        "method",
        "replicate",
        "checkpoint_index",
        "shots_per_positive_time",
        "total_shots_per_replicate",
        IMPROVED_METRICS...,
        "true_positive",
        "false_positive",
        "false_negative",
    ]
    issubset(Set(required), Set(columns)) ||
        error("improved replicate table lacks required columns")
    columns, aggregate = read_table(joinpath(data, "aggregate.tsv"))
    required = [
        "campaign",
        "method",
        "checkpoint_index",
        "shots_per_positive_time",
        "total_shots_per_replicate",
        "replicates",
        [metric * suffix for metric in IMPROVED_METRICS for suffix in ("_mean", "_sem")]...,
    ]
    issubset(Set(required), Set(columns)) ||
        error("improved aggregate table lacks required columns")
    verify_improved_metadata(provenance, references)
    expected_rows = sum(
        length(reference.metadata["checkpoints"]) *
        length(reference.metadata["replicates"]) *
        length(IMPROVED_METHODS) for reference in values(references)
    )
    provenance["expected_rows"] == provenance["completed_rows"] == length(rows) == expected_rows ||
        error("improved completion metadata disagrees with original coverage")
    verify_improved_replicates(rows, references)
    verify_improved_aggregates(aggregate, rows, references)
    verify_improved_historical_rows(rows, references)
    return (; provenance, aggregate)
end

function improved_rows(aggregate, campaign, method)
    rows = filter(row -> row["campaign"] == campaign && row["method"] == method, aggregate)
    return sort!(rows; by = row -> parse(Int, row["shots_per_positive_time"]))
end

function improved_table(columns, vectors)
    all(length(vector) == length(first(vectors)) for vector in vectors) ||
        error("wide-table dimensions differ")
    io = IOBuffer()
    println(io, join(columns, '\t'))
    for index in eachindex(first(vectors))
        println(io, join((vector[index] for vector in vectors), '\t'))
    end
    return String(take!(io))
end

function improved_coefficient_artifacts!(output, aggregate, campaign, metadata)
    rows = improved_rows(aggregate, campaign, "controlled_mean")
    uses = [parse(Int, row["total_shots_per_replicate"]) for row in rows]
    raw = [number(row, "raw_recovery_linf_mean") for row in rows]
    raw_sem = [number(row, "raw_recovery_linf_sem") for row in rows]
    projected = [number(row, "projected_recovery_linf_mean") for row in rows]
    projected_sem = [number(row, "projected_recovery_linf_sem") for row in rows]
    target = metadata["accuracy_target_linf"]
    midpoint = metadata["interval_midpoint_recovery_linf"]
    title = get(metadata, "title", campaign == "cloud_n9" ? "Cloud grid n=9" : "Grid n=16")
    replicates = length(metadata["original_replicates"])
    target_curve = curve(
        "Predeclared target $(tick(target))",
        [first(uses), last(uses)],
        fill(target, 2);
        color = "#35734c",
        dashed = true,
    )
    midpoint_curve = curve(
        "Prior-assisted midpoint baseline",
        [first(uses), last(uses)],
        fill(midpoint, 2);
        color = "#697481",
        dashed = true,
    )
    output["improved_$(campaign)_coefficients.svg"] = chart(
        "$title: improved coefficient recovery",
        "Known operator family; identity control; $replicates independent seeds",
        "Maximum recovery error (log scale)",
        [
            curve("Controlled-mean raw recovery", uses, raw; errors = raw_sem),
            curve(
                "Controlled-mean family projection",
                uses,
                projected;
                errors = projected_sem,
                color = "#bc4b22",
            ),
            target_curve,
            midpoint_curve,
        ];
        notes = [
            "Mean +/- one SEM; individual physical-parameter and canonical nuisance errors are included.",
            get(
                metadata,
                "data_note",
                "Supplied-family coefficient recovery on the original shots; this does not demonstrate graph discovery.",
            ),
            "The interval midpoint additionally uses coefficient ranges that are not supplied to the fitted estimator.",
        ],
    )
    size_label = get(metadata, "size_label", campaign == "cloud_n9" ? "n9" : "n16")
    output["improved_coefficient_$size_label.tsv"] = improved_table(
        ("uses", "raw", "raw_sem", "projected", "projected_sem"),
        (uses, raw, raw_sem, projected, projected_sem),
    )
    curves = []
    for (method, label, color) in [
        ("historical_raw_mom", "Historical MoM family projection", "#1764a0"),
        ("controlled_mom", "Controlled MoM family projection", "#bc4b22"),
        ("controlled_mean", "Controlled mean family projection", "#7b4fa3"),
    ]
        selected = improved_rows(aggregate, campaign, method)
        push!(
            curves,
            curve(
                label,
                uses,
                [number(row, "projected_recovery_linf_mean") for row in selected];
                errors = [number(row, "projected_recovery_linf_sem") for row in selected],
                color,
            ),
        )
    end
    push!(curves, target_curve)
    output["improved_$(campaign)_estimator_comparison.svg"] = chart(
        "$title: estimator comparison",
        "Same supplied operator family, projection, shots, and $replicates independent seeds",
        "Maximum recovery error (log scale)",
        curves;
        notes = [
            "Mean +/- one SEM; original MoM, identity-controlled MoM, and identity-controlled ordinary means.",
            "These are empirical supplied-family comparisons; no theorem-certified accuracy is claimed.",
        ],
    )
    return nothing
end

"""Compare both supplied-family campaigns using the existing coloured chart renderer."""
function improved_combined_coefficient_artifact!(
    output,
    aggregate,
    campaigns;
    title = "Coefficient convergence: n=9 and n=16",
)
    names = ("cloud_n9", "grid_n16")
    all(haskey(campaigns, name) for name in names) || return nothing
    curves = []
    all_uses = Int[]
    labels = Dict{String,String}()
    for (campaign, color) in zip(names, ("#1764a0", "#bc4b22"))
        metadata = campaigns[campaign]
        label = "n=$(metadata["nqubits"])"
        labels[campaign] = label
        rows = improved_rows(aggregate, campaign, "controlled_mean")
        uses = [parse(Int, row["total_shots_per_replicate"]) for row in rows]
        append!(all_uses, uses)
        for (prefix, description) in (("raw", "raw recovery"), ("projected", "family projection"))
            push!(
                curves,
                curve(
                    "$label $description",
                    uses,
                    [number(row, prefix * "_recovery_linf_mean") for row in rows];
                    errors = [number(row, prefix * "_recovery_linf_sem") for row in rows],
                    color,
                    dashed = prefix == "raw",
                ),
            )
        end
    end
    endpoints = [minimum(all_uses), maximum(all_uses)]
    for (key, label, color) in (
        ("accuracy_target_linf", "Predeclared target", "#35734c"),
        ("interval_midpoint_recovery_linf", "Prior-assisted midpoint baseline", "#697481"),
    )
        values = [campaigns[name][key] for name in names]
        if close_value(values[1], values[2])
            push!(curves, curve(label, endpoints, fill(first(values), 2); color, dashed = true))
        else
            for (name, value) in zip(names, values)
                push!(
                    curves,
                    curve(
                        "$label ($(labels[name]))",
                        endpoints,
                        fill(value, 2);
                        color,
                        dashed = true,
                    ),
                )
            end
        end
    end
    counts = [length(campaigns[name]["original_replicates"]) for name in names]
    output["improved_combined_coefficients.svg"] = chart(
        title,
        "Known operator family; identity-controlled means; $(counts[1]) and $(counts[2]) independent seeds",
        "Maximum recovery error (log scale)",
        curves;
        notes = [
            "Mean +/- one SEM; raw estimates are dashed and family-projected estimates are solid.",
            "Supplied graph and operator family; individual parameter and canonical nuisance errors are included.",
            "The midpoint additionally uses coefficient ranges; these curves do not certify the theorem's rate.",
        ],
    )
    return nothing
end

function improved_support_artifacts!(output, aggregate, metadata)
    rows = improved_rows(aggregate, "sparse_n9", "controlled_mom")
    uses = [parse(Int, row["total_shots_per_replicate"]) for row in rows]
    vectors = Dict{String,Vector{Float64}}()
    for (method, suffix) in (("controlled_mom", "mom"), ("controlled_mean", "mean"))
        selected = improved_rows(aggregate, "sparse_n9", method)
        for (metric, prefix) in (("precision", "p"), ("recall", "r"))
            vectors["$(prefix)_$suffix"] =
                [number(row, "support_$(metric)_mean") for row in selected]
            vectors["$(prefix)_$(suffix)_sem"] =
                [number(row, "support_$(metric)_sem") for row in selected]
        end
    end
    curves = []
    for (suffix, label, color) in
        (("mom", "Controlled MoM", "#1764a0"), ("mean", "Controlled mean", "#bc4b22"))
        for (metric, prefix) in (("precision", "p"), ("recall", "r"))
            push!(
                curves,
                curve(
                    "$label $metric",
                    uses,
                    vectors["$(prefix)_$suffix"];
                    errors = vectors["$(prefix)_$(suffix)_sem"],
                    color,
                    dashed = metric == "recall",
                ),
            )
        end
    end
    replicates = length(metadata["original_replicates"])
    subtitle = "Full canonical-chi candidates; threshold $(metadata["support_cutoff"]); $replicates independent seeds"
    notes = [
        get(
            metadata,
            "data_note",
            "Mean +/- one SEM over independent replicates; all original checkpoints use the same archived shots.",
        ),
        "Identity control and local-sum allowance nu=$(metadata["marginal_error"]); empirical degree-one regression.",
    ]
    output["improved_gapped_n9_support.svg"] = chart(
        get(metadata, "title", "Gapped grid n=9") * ": improved support discovery",
        subtitle,
        "Mean precision / recall",
        curves;
        logy = false,
        ylimits = (0.0, 1.05),
        notes,
    )
    columns = (
        "uses",
        "p_mom",
        "p_mom_sem",
        "r_mom",
        "r_mom_sem",
        "p_mean",
        "p_mean_sem",
        "r_mean",
        "r_mean_sem",
    )
    output["improved_structure.tsv"] =
        improved_table(columns, (uses, (vectors[key] for key in columns[2:end])...))
    comparison = []
    for (method, label, color) in (
        ("historical_raw_mom", "Historical threshold", "#1764a0"),
        ("controlled_mom", "Controlled MoM", "#bc4b22"),
    )
        selected = improved_rows(aggregate, "sparse_n9", method)
        for metric in ("precision", "recall")
            push!(
                comparison,
                curve(
                    "$label $metric",
                    uses,
                    [number(row, "support_$(metric)_mean") for row in selected];
                    errors = [number(row, "support_$(metric)_sem") for row in selected],
                    color,
                    dashed = metric == "recall",
                ),
            )
        end
    end
    output["improved_gapped_n9_estimator_comparison.svg"] = chart(
        get(metadata, "title", "Gapped grid n=9") * ": historical comparison",
        subtitle,
        "Mean precision / recall",
        comparison;
        logy = false,
        ylimits = (0.0, 1.05),
        notes = [
            "Mean +/- one SEM; historical full inversion versus identity-controlled MoM with local thresholding.",
            "Support is evaluated before physical projection; the theorem's uniform PTM-error premise is not certified.",
        ],
    )
    return nothing
end

"""Render seven SVGs and three paper tables from the same verified aggregate values."""
function render_improved_artifacts(
    data = joinpath(DATA, "improved_learning");
    reference_data = DATA,
)
    verified = verify_improved_bundle(data; reference_data)
    output = Dict{String,String}()
    for campaign in ("cloud_n9", "grid_n16")
        improved_coefficient_artifacts!(
            output,
            verified.aggregate,
            campaign,
            verified.provenance["campaigns"][campaign],
        )
    end
    improved_combined_coefficient_artifact!(
        output,
        verified.aggregate,
        verified.provenance["campaigns"],
    )
    improved_support_artifacts!(
        output,
        verified.aggregate,
        verified.provenance["campaigns"]["sparse_n9"],
    )
    return output
end

"""Write improved figures and paper tables, leaving the historical manifest unchanged."""
function write_improved_figures(
    output = joinpath(ROOT, "figures");
    data = joinpath(DATA, "improved_learning"),
    reference_data = DATA,
)
    rendered = render_improved_artifacts(data; reference_data)
    mkpath(output)
    records = Dict{String,Any}[]
    for name in sort!(collect(keys(rendered)))
        path = joinpath(output, name)
        write(path, rendered[name])
        record = Dict{String,Any}(
            "path" => name,
            "sha256" => sha256_file(path),
            "bytes" => filesize(path),
        )
        if endswith(name, ".tsv")
            columns, rows = read_table(path)
            record["columns"], record["rows"] = columns, length(rows)
        end
        push!(records, record)
    end
    open(joinpath(output, "improved_manifest.toml"), "w") do io
        TOML.print(
            io,
            Dict(
                "schema_version" => 1,
                "data_manifest_sha256" => sha256_file(joinpath(data, "manifest.toml")),
                "reference_bundle_sha256" => sha256_file(joinpath(reference_data, "manifest.toml")),
                "files" => records,
            );
            sorted = true,
        )
    end
    return count(name -> endswith(name, ".svg"), keys(rendered))
end

"""Check saved improved artifacts against their hashes and deterministic regeneration."""
function verify_improved_figures(
    output = joinpath(ROOT, "figures");
    data = joinpath(DATA, "improved_learning"),
    reference_data = DATA,
)
    rendered = render_improved_artifacts(data; reference_data)
    manifest = TOML.parsefile(joinpath(output, "improved_manifest.toml"))
    manifest["schema_version"] == 1 || error("unsupported improved figure schema")
    manifest["data_manifest_sha256"] == sha256_file(joinpath(data, "manifest.toml")) ||
        error("improved figure/data mismatch")
    manifest["reference_bundle_sha256"] == sha256_file(joinpath(reference_data, "manifest.toml")) ||
        error("improved figure/reference mismatch")
    records = manifest["files"]
    Set(record["path"] for record in records) == Set(keys(rendered)) &&
    length(records) == length(rendered) || error("improved figure inventory mismatch")
    for record in records
        path = joinpath(output, record["path"])
        filesize(path) == record["bytes"] && sha256_file(path) == record["sha256"] ||
            error("improved figure checksum mismatch")
        read(path, String) == rendered[record["path"]] ||
            error("improved artifact is not reproducible")
        if endswith(path, ".tsv")
            columns, rows = read_table(path)
            columns == record["columns"] && length(rows) == record["rows"] ||
                error("improved paper-table schema mismatch")
        end
    end
    return count(name -> endswith(name, ".svg"), keys(rendered))
end
