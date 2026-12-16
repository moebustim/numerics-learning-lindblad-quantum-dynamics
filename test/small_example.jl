# Exercise the public small-example workflow with a tiny deterministic shot budget.
# Included by runtests.jl; it can also run with julia --project=. test/small_example.jl.
# All generated outputs stay in temporary directories; the example defaults are untouched.

using Test
using LearningLindbladian
using TOML

include(joinpath(@__DIR__, "..", "scripts", "run_small_lindblad_example.jl"))

# ---------------------------------------------------------------------------
# End-to-end example, reproducible records, and output checks
# ---------------------------------------------------------------------------
@testset "Small example completes the scientific workflow" begin
    mktempdir() do directory
        result =
            SmallLindbladExample.run_example(; shots = 16, output = directory, threaded = false)
        @test result.model.nqubits == 2
        @test length(result.dataset.records) == 65
        @test all(isfinite(row.raw) && isfinite(row.projected) for row in result.rows)
        @test result.projected.minimum_projected_block_eigenvalue >= -1e-10
        @test result.projected.trace_preservation_residual < 1e-8
        @test result.projected.model_dissipative_reconstruction_residual < 1e-8
        @test compile_model(result.projected.model).nqubits == 2

        replay = simulate_process_shadows(
            result.model,
            result.dataset.design;
            backend = result.dataset.backend,
            seed = SmallLindbladExample.ROOT_SEED,
            threaded = false,
        )
        @test replay.records == result.dataset.records
        @test all(
            isfile(joinpath(directory, filename)) for
            filename in ("coefficients.tsv", "metadata.toml", "coefficients.svg")
        )
        metadata = TOML.parsefile(joinpath(directory, "metadata.toml"))
        @test metadata["sampling"]["total_channel_uses"] == 65
        @test metadata["learning"]["method"] == "empirical_chebyshev"
        svg = read(joinpath(directory, "coefficients.svg"), String)
        @test occursin("low-shot exploratory", svg)
        @test !occursin("NaN", svg)
        @test !occursin("Inf", svg)
        @test length(readlines(joinpath(directory, "coefficients.tsv"))) == length(result.rows) + 1
    end
    @test_throws ArgumentError SmallLindbladExample.main(["--shots=0"])
    @test_throws ArgumentError SmallLindbladExample.main(["--output="])
    @test_throws ArgumentError SmallLindbladExample.main(["--unknown"])
    @test_throws ArgumentError SmallLindbladExample.main(["--seed=-1", "--dry-run"])
    mktempdir() do directory
        output = joinpath(directory, "dry_run")
        config = SmallLindbladExample.parse_config([
            "--shots=24",
            "--seed=711",
            "--serial",
            "--dry-run",
            "--output=$output",
        ])
        @test config isa SmallLindbladExample.ExampleConfig
        @test config.shots == 24 && config.seed == 711 && !config.threaded
        @test isnothing(SmallLindbladExample.run_example(config))
        @test !ispath(output)
        @test_throws ArgumentError SmallLindbladExample.replace_config(config; shost = 8)
    end
end
