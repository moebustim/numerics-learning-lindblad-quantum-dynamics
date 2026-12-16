# Verify compact frozen artifacts, deterministic plotting, and corruption rejection.
# Run separately from the package suite:
#   julia --startup-file=no test/publication_artifacts.jl
# This test uses the frozen reference bundle and temporary copies, without acquisition.

using Test
include(joinpath(@__DIR__, "..", "reproducibility", "artifact_tools.jl"))
const PA = PublicationArtifacts

# ---------------------------------------------------------------------------
# Frozen bundle validation, exact figure reproduction, and negative cases
# ---------------------------------------------------------------------------
@testset "Frozen reference artifacts and figures" begin
    @test PA.verify_bundle() == 29
    @test PA.verify_figures() == 3
    mktempdir() do temporary
        @test PA.write_figures(temporary) == 3
        @test PA.verify_figures(temporary) == 3
        target = joinpath(temporary, "reference_grid_n16_coefficients.svg")
        open(target, "a") do io
            write(io, "<!-- corruption -->")
        end
        @test_throws ErrorException PA.verify_figures(temporary)
    end
    mktempdir() do temporary
        copied = joinpath(temporary, "data")
        cp(PA.DATA, copied)
        @test PA.verify_bundle(copied) == 29
        path = joinpath(copied, "grid_n16", "aggregate.tsv")
        contents = read(path, String)
        write(path, replace(contents, "6.797900522792912"=>"6.897900522792912"))
        @test_throws ErrorException PA.verify_bundle(copied)
    end
    mktempdir() do temporary
        path=joinpath(temporary, "ragged.tsv")
        write(path, "a\tb\n1\n")
        @test_throws ErrorException PA.read_table(path)
    end
end

@testset "Historical estimator inventory after selection" begin
    historical_hash = PA.sha256_file(PA.ESTIMATOR_REFERENCE_MANIFEST)
    @test PA.verify_reference_manifest(PA.DATA, historical_hash)
    @test_throws ErrorException PA.verify_reference_manifest(PA.DATA, repeat("0", 64))
    mktempdir() do temporary
        copied = joinpath(temporary, "data")
        cp(PA.DATA, copied)
        path = joinpath(copied, "manifest.toml")
        manifest = PA.TOML.parsefile(path)
        first(manifest["files"])["sha256"] = repeat("0", 64)
        open(path, "w") do io
            PA.TOML.print(io, manifest; sorted = true)
        end
        @test_throws ErrorException PA.verify_reference_manifest(copied, historical_hash)
    end
end
