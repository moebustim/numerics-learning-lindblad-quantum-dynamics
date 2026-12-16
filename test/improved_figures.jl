# Standalone, standard-library checks for opt-in improved-estimator plotting.
# Run: julia --startup-file=no test/improved_figures.jl

using Test
using TOML
include(joinpath(@__DIR__, "..", "reproducibility", "artifact_tools.jl"))
const PA = PublicationArtifacts
Base.include(PA, joinpath(@__DIR__, "..", "reproducibility", "improved_figures.jl"))

function write_improved_test_table(path, columns, rows)
    open(path, "w") do io
        println(io, join(columns, '\t'))
        for row in rows
            println(io, join((row[column] for column in columns), '\t'))
        end
    end
end

function seal_improved_test_bundle(directory)
    records = Dict{String,Any}[]
    for name in ("per_replicate.tsv", "aggregate.tsv", "provenance.toml")
        path = joinpath(directory, name)
        record = Dict{String,Any}(
            "path" => name,
            "sha256" => PA.sha256_file(path),
            "bytes" => filesize(path),
        )
        if endswith(name, ".tsv")
            columns, rows = PA.read_table(path)
            record["columns"], record["rows"] = columns, length(rows)
        end
        push!(records, record)
    end
    open(joinpath(directory, "manifest.toml"), "w") do io
        TOML.print(
            io,
            Dict(
                "schema_version" => 1,
                "status" => "complete",
                "reference_bundle_sha256" => PA.sha256_file(joinpath(PA.DATA, "manifest.toml")),
                "files" => records,
            );
            sorted = true,
        )
    end
end

function improved_test_bundle(directory)
    mkpath(directory)
    rows = Dict{String,Any}[]
    aggregate = Dict{String,Any}[]
    campaigns = Dict{String,Any}()
    for campaign in PA.IMPROVED_CAMPAIGNS
        reference = PA.improved_reference(campaign, PA.DATA)
        metadata = reference.metadata
        structure = campaign == "sparse_n9"
        campaigns[campaign] = Dict{String,Any}(
            "original_checkpoints" => metadata["checkpoints"],
            "original_replicates" => metadata["replicates"],
            "nqubits" => campaign == "grid_n16" ? 16 : 9,
            "locality" => 2,
            "groups" => 7,
            "degree" => 1,
            "exact_zero" => true,
            "exact_intercept" => true,
            "trace_preservation" => true,
            "new_acquisition" => false,
            "physical_sdp" => false,
            "inference_task" =>
                structure ? "full_canonical_support_before_projection" :
                "supplied_graph_and_operator_family",
            "projection" => structure ? "none" : "project_to_model_family",
            "thresholding" => structure,
            "historical_method_marginal_error" => 0.0,
            "marginal_error" => structure ? 0.02 : 0.0,
            "times" => reference.acquisition["times"],
            "shots_per_time" => reference.acquisition["shots_per_time"],
        )
        for (key, filename) in (
            ("manifest_sha256", "manifest.toml"),
            ("frozen_config_sha256", "input_config.toml"),
            ("historical_summary_sha256", "summary.tsv"),
            ("historical_analysis_sha256", "analysis.toml"),
        )
            campaigns[campaign][key] = PA.sha256_file(joinpath(reference.directory, filename))
        end
        if structure
            merge!(
                campaigns[campaign],
                Dict("support_cutoff" => metadata["threshold"], "marginal_error" => 0.02),
            )
        else
            for key in ("accuracy_target_linf", "interval_midpoint_recovery_linf")
                campaigns[campaign][key] = metadata[key]
            end
        end
        originals =
            structure ?
            filter(
                row -> row["scope"] == "replicate" && row["algorithm"] == "algorithm1_threshold",
                reference.rows,
            ) : reference.rows
        for original in originals, method in PA.IMPROVED_METHODS
            shots = parse(Int, original["shots_per_positive_time"])
            row = Dict{String,Any}(
                "campaign" => campaign,
                "method" => method,
                "replicate" => parse(Int, original["replicate"]),
                "checkpoint_index" => findfirst(==(shots), metadata["checkpoints"]),
                "shots_per_positive_time" => shots,
                "total_shots_per_replicate" =>
                    sum(min(shots, count) for count in reference.acquisition["shots_per_time"]),
                "raw_recovery_linf" =>
                    structure ? 1.0 : PA.number(original, "raw_recovery_linf"),
                "projected_recovery_linf" =>
                    structure ? NaN : PA.number(original, "projected_recovery_linf"),
                "support_precision" => structure ? PA.number(original, "precision") : NaN,
                "support_recall" => structure ? PA.number(original, "recall") : NaN,
                "support_f1" => structure ? PA.number(original, "f1") : NaN,
            )
            for key in ("true_positive", "false_positive", "false_negative")
                row[key] = structure ? parse(Int, original[key]) : 0
            end
            row["selected_support"] = row["true_positive"] + row["false_positive"]
            push!(rows, row)
        end
    end
    for campaign in PA.IMPROVED_CAMPAIGNS,
        method in PA.IMPROVED_METHODS,
        shots in campaigns[campaign]["original_checkpoints"]

        selected = filter(
            row ->
                row["campaign"] == campaign &&
                row["method"] == method &&
                row["shots_per_positive_time"] == shots,
            rows,
        )
        row = Dict{String,Any}(
            key => first(selected)[key] for key in (
                "campaign",
                "method",
                "checkpoint_index",
                "shots_per_positive_time",
                "total_shots_per_replicate",
            )
        )
        row["replicates"] = length(selected)
        for metric in PA.IMPROVED_METRICS
            values = [sample[metric] for sample in selected]
            row[metric*"_mean"] = PA.mean_value(values)
            row[metric*"_sem"] = PA.sem_value(values)
        end
        push!(aggregate, row)
    end
    write_improved_test_table(
        joinpath(directory, "per_replicate.tsv"),
        sort!(collect(keys(first(rows)))),
        rows,
    )
    write_improved_test_table(
        joinpath(directory, "aggregate.tsv"),
        sort!(collect(keys(first(aggregate)))),
        aggregate,
    )
    open(joinpath(directory, "provenance.toml"), "w") do io
        TOML.print(
            io,
            Dict(
                "schema_version" => 1,
                "campaigns" => campaigns,
                "test_fixture" => true,
                "status" => "complete",
                "expected_rows" => length(rows),
                "completed_rows" => length(rows),
                "new_acquisition" => false,
                "physical_sdp" => false,
                "reference_bundle_sha256" => PA.sha256_file(joinpath(PA.DATA, "manifest.toml")),
            );
            sorted = true,
        )
    end
    seal_improved_test_bundle(directory)
    return directory
end

@testset "Improved figure reproduction" begin
    reference_figures = PA.render_figures()
    @test PA.verify_figures() == 3
    reference_manifest = read(joinpath(PA.ROOT, "figures", "manifest.toml"))
    mktempdir() do temporary
        data = improved_test_bundle(joinpath(temporary, "data"))
        verified = PA.verify_improved_bundle(data)
        @test length(verified.aggregate) == 51
        output = joinpath(temporary, "figures")
        script = joinpath(PA.ROOT, "plotter.jl")
        run(`$(Base.julia_cmd()) --startup-file=no $script --reference $output`)
        @test PA.verify_figures(output) == 3
        old_manifest = read(joinpath(output, "manifest.toml"))
        @test PA.write_improved_figures(output; data) == 7
        @test PA.verify_improved_figures(output; data) == 7
        @test PA.verify_figures(output) == 3
        @test read(joinpath(output, "manifest.toml")) == old_manifest
        for (name, contents) in reference_figures
            @test read(joinpath(output, name), String) == contents
        end
        wide_columns, wide = PA.read_table(joinpath(output, "improved_coefficient_n9.tsv"))
        @test wide_columns == ["uses", "raw", "raw_sem", "projected", "projected_sem"]
        selected = PA.improved_rows(verified.aggregate, "cloud_n9", "controlled_mean")
        @test [PA.number(row, "projected") for row in wide] == [PA.number(row, "projected_recovery_linf_mean") for row in selected]
        structure_columns, structure = PA.read_table(joinpath(output, "improved_structure.tsv"))
        @test structure_columns == [
            "uses",
            "p_mom",
            "p_mom_sem",
            "r_mom",
            "r_mom_sem",
            "p_mean",
            "p_mean_sem",
            "r_mean",
            "r_mean_sem",
        ]
        @test length(structure) == 6
        @test occursin(
            "Known operator family",
            read(joinpath(output, "improved_cloud_n9_coefficients.svg"), String),
        )
        @test occursin(
            "Full canonical-chi candidates",
            read(joinpath(output, "improved_gapped_n9_support.svg"), String),
        )
        combined = read(joinpath(output, "improved_combined_coefficients.svg"), String)
        @test count("<polyline", combined) == 6
        @test occursin("height=\"613\"", combined)
        @test occursin("n=9 raw recovery", combined) && occursin("n=16 family projection", combined)
        cli_output = joinpath(temporary, "cli")
        run(`$(Base.julia_cmd()) --startup-file=no $script $cli_output --data=$data`)
        @test PA.verify_improved_figures(cli_output; data) == 7
        run(`$(Base.julia_cmd()) --startup-file=no $script --improved $cli_output --data=$data`)
        @test PA.verify_improved_figures(cli_output; data) == 7
        open(joinpath(output, "improved_structure.tsv"), "a") do io
            write(io, "corruption\n")
        end
        @test_throws ErrorException PA.verify_improved_figures(output; data)
        columns, rows = PA.read_table(joinpath(data, "per_replicate.tsv"))
        pop!(rows)
        write_improved_test_table(joinpath(data, "per_replicate.tsv"), columns, rows)
        seal_improved_test_bundle(data)
        @test_throws ErrorException PA.verify_improved_bundle(data)
    end
    mktempdir() do temporary
        data = improved_test_bundle(temporary)
        columns, rows = PA.read_table(joinpath(data, "aggregate.tsv"))
        first(rows)["raw_recovery_linf_mean"] = "999.0"
        write_improved_test_table(joinpath(data, "aggregate.tsv"), columns, rows)
        seal_improved_test_bundle(data)
        @test_throws ErrorException PA.verify_improved_bundle(data)
    end
    mktempdir() do temporary
        data = improved_test_bundle(temporary)
        path = joinpath(data, "provenance.toml")
        original = TOML.parsefile(path)
        for (key, value) in (
            ("groups", 3),
            ("manifest_sha256", repeat("0", 64)),
            ("inference_task", "full_canonical_support_before_projection"),
            ("exact_intercept", false),
        )
            mutated = deepcopy(original)
            mutated["campaigns"]["cloud_n9"][key] = value
            open(path, "w") do io
                TOML.print(io, mutated; sorted = true)
            end
            seal_improved_test_bundle(data)
            @test_throws ErrorException PA.verify_improved_bundle(data)
        end
        mutated = deepcopy(original)
        mutated["status"] = "partial"
        open(path, "w") do io
            TOML.print(io, mutated; sorted = true)
        end
        seal_improved_test_bundle(data)
        @test_throws ErrorException PA.verify_improved_bundle(data)
    end
    @test PA.render_figures() == reference_figures
    @test read(joinpath(PA.ROOT, "figures", "manifest.toml")) == reference_manifest
end

@testset "Frozen improved results and figures" begin
    @test length(PA.verify_improved_bundle().aggregate) == 51
    @test PA.verify_improved_figures() == 7
end
