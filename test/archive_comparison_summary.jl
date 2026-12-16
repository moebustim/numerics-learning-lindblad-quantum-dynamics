# Summary mathematics and provenance checks using synthetic, archive-free fixtures.
# Run independently: julia --project=. test/archive_comparison_summary.jl
using Test
using TOML

include(joinpath(@__DIR__, "..", "scripts", "summarize_archive_comparison.jl"))

@testset "Archive comparison summary" begin
    summary = ArchiveComparisonSummary

    function write_fixture_toml(path, values)
        mkpath(dirname(path))
        open(path, "w") do io
            TOML.print(io, values; sorted = true)
        end
    end

    mktempdir() do directory
        fixture = joinpath(directory, "replay")
        output = joinpath(directory, "summary")
        acquisition_directory = joinpath(directory, "acquisition")
        manifest = Dict(
            "nqubits" => 9,
            "replicates" => collect(1:6),
            "shots_per_time" => [1; fill(1024, 7)],
        )
        write_fixture_toml(joinpath(acquisition_directory, "manifest.toml"), manifest)
        write_fixture_toml(
            joinpath(acquisition_directory, "input_config.toml"),
            Dict("learning" => Dict("query_mode" => "model_family")),
        )
        study = Dict(
            "comparison" => Dict(
                "prefixes" => [512],
                "include_final" => true,
                "marginal_error" => 0.02,
                "marginal_error_source" => "synthetic test",
                "truth_tolerance" => 1e-12,
                "groups" => 7,
                "degree" => 1,
            ),
            "campaigns" =>
                Dict("synthetic_n9" => Dict("run_directory" => acquisition_directory)),
        )
        config_path = joinpath(directory, "comparison.toml")
        write_fixture_toml(config_path, study)
        catalog = summary.campaign_catalog(study)
        acquisition = catalog["synthetic_n9"]
        contract = Dict(
            "campaign" => "synthetic_n9",
            "manifest_sha256" => summary.file_checksum(acquisition.manifest_path),
            "frozen_config_sha256" => summary.file_checksum(acquisition.frozen_path),
            "analysis_configuration" => study["comparison"],
            "support_cutoff" => 0.04,
        )
        write_fixture_toml(joinpath(fixture, "synthetic_n9", "contract.toml"), contract)

        function add_result(method, replicate, error; physical = true, coefficient = error)
            job = joinpath(
                fixture,
                "synthetic_n9",
                "replicate_$(lpad(replicate, 5, '0')).N_0000000512",
            )
            mkpath(job)
            coefficients = joinpath(job, "$method.coefficients.tsv")
            write(coefficients, "synthetic_fixture\nnot_scientific_results\n")
            row = Dict{String,Any}(
                "campaign" => "synthetic_n9",
                "nqubits" => 9,
                "replicate" => replicate,
                "shots_per_positive_time" => 512,
                "channel_uses" => 3585,
                "method" => method,
                "inference_task" =>
                    method == "historical_family" ? "supplied_graph_and_operator_family" :
                    "full_unknown_local_family",
                "contract_sha256" => summary.configuration_digest(contract),
                "coefficients_sha256" => summary.file_checksum(coefficients),
                "physical_sitewise_error" => error,
                "physical_coefficient_linf" => coefficient,
                "support_recall" =>
                    method == "historical_full" ? 0.2replicate : 0.2replicate + 0.1,
                "physicality_ok" => physical,
                "refinement_used" => false,
                "accuracy_target_met" => true,
                "projection_status" => physical ? "OPTIMAL" : "ITERATION_LIMIT",
                "refinement_status" => "not_requested",
            )
            write_fixture_toml(joinpath(job, "$method.toml"), row)
        end

        add_result("historical_full", 1, 10.0)
        add_result("historical_full", 2, 20.0)
        add_result("paper_mom", 1, 8.0)
        add_result("paper_mom", 2, 14.0; physical = false, coefficient = NaN)
        add_result("comparison_mean", 1, 6.0)
        add_result("historical_family", 1, 0.1)

        result = summary.summarize(
            summary.SummaryConfig(config = config_path, input = fixture, output = output),
        )

        @testset "Replicate means, failures, and missing results" begin
            @test length(result.records.rows) == 6
            mom = only(
                filter(
                    row ->
                        row["shots_per_positive_time"] == 512 && row["method"] == "paper_mom",
                    result.summary,
                ),
            )
            @test mom["physical_sitewise_error_mean"] == 11.0
            @test mom["physical_sitewise_error_sem"] == 3.0
            @test mom["physical_coefficient_linf_n"] == 1
            @test ismissing(mom["physical_coefficient_linf_sem"])
            @test mom["physicality_pass"] == 1
            @test mom["physicality_fail"] == 1
            @test mom["projection_optimal"] == 1
            @test mom["projection_other"] == 1
            @test mom["accuracy_target_met"] == 2
            @test mom["physical_accuracy_success"] == 1
            @test mom["absent_results"] == 4
            @test mom["jobs_without_result"] == 0
            pending = only(
                filter(
                    row ->
                        row["shots_per_positive_time"] == 1024 && row["method"] == "paper_mom",
                    result.summary,
                ),
            )
            @test pending["recorded_results"] == pending["physicality_fail"] == 0
            @test pending["absent_results"] == 6
            @test pending["physical_sitewise_error_n"] == 0
            @test ismissing(pending["physical_sitewise_error_mean"])
            @test summary.cell(NaN) == "NA"
            @test summary.cell(missing) == "NA"
            @test ismissing(summary.mean_and_sem(Float64[]).mean)
            @test occursin("ITERATION_LIMIT:1", read(joinpath(output, "REPORT.txt"), String))
        end

        @testset "Paired gains use matched acquisitions" begin
            paired = only(
                filter(
                    row ->
                        row["method"] == "paper_mom" &&
                        row["baseline"] == "historical_full" &&
                        row["metric"] == "physical_sitewise_error",
                    result.paired,
                ),
            )
            @test paired["gain_mean"] == 4.0
            @test paired["gain_sem"] == 2.0
            @test paired["finite_pairs"] == 2
            @test paired["both_physical"] == 1
            @test paired["replicates"] == "1,2"
            support = only(
                filter(
                    row ->
                        row["method"] == "paper_mom" &&
                        row["baseline"] == "historical_full" &&
                        row["metric"] == "support_recall",
                    result.paired,
                ),
            )
            @test support["gain_mean"] ≈ 0.1
            @test support["gain_definition"] == "method_minus_baseline"
            pilot = only(
                filter(
                    row ->
                        row["method"] == "comparison_mean" &&
                        row["baseline"] == "paper_mom" &&
                        row["metric"] == "physical_sitewise_error",
                    result.paired,
                ),
            )
            @test pilot["gain_mean"] == 2.0
            @test ismissing(pilot["gain_sem"])
            @test all(
                row ->
                    row["method"] != "historical_family" && row["baseline"] != "historical_family",
                result.paired,
            )
        end

        @testset "Reject corrupted provenance and mismatched job identities" begin
            coefficients = joinpath(
                fixture,
                "synthetic_n9",
                "replicate_00001.N_0000000512",
                "paper_mom.coefficients.tsv",
            )
            original = read(coefficients)
            write(coefficients, "corrupted fixture")
            @test_throws ErrorException summary.read_records(fixture, catalog)
            write(coefficients, original)
            records = summary.read_records(fixture, catalog)
            bad = copy(first(records.rows))
            bad["channel_uses"] = 999
            @test_throws ErrorException summary.validate_record(
                bad,
                "fixture",
                "synthetic_n9",
                1,
                512,
                "historical_full",
                acquisition,
                summary.configuration_digest(contract),
            )
            @test_throws ErrorException summary.validate_record(
                first(records.rows),
                "fixture",
                "synthetic_n9",
                1,
                512,
                "historical_full",
                acquisition,
                "wrong contract",
            )
            manifest_path = acquisition.manifest_path
            original_manifest = read(manifest_path)
            write(manifest_path, "corrupted acquisition manifest")
            @test_throws ErrorException summary.read_records(fixture, catalog)
            write(manifest_path, original_manifest)
        end
    end
end
