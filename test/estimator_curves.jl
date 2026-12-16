# Isolated checks for compact replay aggregation and fail-closed parity checks.
# Run: julia +1.12.6 --project=. test/estimator_curves.jl
using Test
include(joinpath(@__DIR__, "..", "scripts", "reanalyze_estimator_curves.jl"))
const Curves = EstimatorCurves

@testset "Estimator curve summaries and parity" begin
    @test Curves.mean_sem([1.0, 3.0]) == (2.0, 1.0)
    @test isnan(Curves.mean_sem([2.0])[2])
    @test all(isnan, Curves.mean_sem([NaN, NaN]))
    @test_throws ErrorException Curves.mean_sem([NaN, 1.0])
    @test_throws ErrorException Curves.mean_sem(Float64[])
    row = Dict{String,Any}("metric" => 2.0)
    @test Curves.parity!(row, ["metric" => 2.0]; field = "parity") == 0.0
    @test_throws ErrorException Curves.parity!(row, ["metric" => 2.01]; field = "parity")
    @test_throws ErrorException Curves.parse_options([
        "--output=" * joinpath(Curves.ROOT, "runs", "test"),
    ])
    @test_throws ErrorException Curves.parse_options(["--output=" * Curves.PUBLIC_OUTPUT])
    @test_throws ErrorException Curves.parse_options(["--campaign=unknown"])
    rows = Dict{String,Any}[]
    for replicate = 1:2
        value = Dict{String,Any}(metric => NaN for metric in Curves.METRICS)
        merge!(
            value,
            Dict(
                "campaign" => "sparse_n9",
                "method" => "controlled_mom",
                "checkpoint_index" => 1,
                "shots_per_positive_time" => 512,
                "total_shots_per_replicate" => 3585,
                "replicate" => replicate,
                "raw_recovery_linf" => Float64(2replicate - 1),
            ),
        )
        push!(rows, value)
    end
    summary = only(Curves.aggregate_rows(rows))
    @test summary["replicates"] == 2
    @test summary["raw_recovery_linf_mean"] == 2.0
    @test summary["raw_recovery_linf_sem"] == 1.0
    @test isnan(summary["projected_recovery_linf_mean"])
    mktempdir() do directory
        checkpoint = joinpath(directory, "accumulator.h5")
        write(checkpoint, "synthetic snapshot")
        checkpoint_hash = Curves.Replay.file_checksum(checkpoint)
        Curves.Replay.LL._write_checksum(checkpoint, checkpoint_hash)
        path = joinpath(directory, "results.toml")
        Curves.Replay.atomic_toml(
            path,
            Dict(
                "contract_sha256" => "contract",
                "rows" => [Dict("checkpoint_sha256" => checkpoint_hash)],
            ),
        )
        Curves.Replay.LL._write_checksum(path, Curves.Replay.file_checksum(path))
        @test Curves.read_result(path, "contract")["contract_sha256"] == "contract"
        @test_throws ErrorException Curves.read_result(path, "different contract")
        write(path, "tampered result")
        @test_throws ErrorException Curves.read_result(path, "contract")
        write(checkpoint, "tampered snapshot")
        @test_throws ErrorException Curves.verified_checksum(checkpoint)
    end
end
