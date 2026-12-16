# Check archived-analysis comparison semantics and source archive fingerprints.
# Included by runtests.jl; run directly with julia --project=. test/release_workflows.jl.
# Fixtures distinguish strict raw recovery from reported nonunique optimizer variation.

using Test
using LearningLindbladian

module SavedAnalysisVerification
include(joinpath(@__DIR__, "..", "scripts", "verify_saved_analysis.jl"))
end

# ---------------------------------------------------------------------------
# Strict scientific comparisons and diagnostic optimizer coordinates
# ---------------------------------------------------------------------------
@testset "Saved-analysis comparison distinguishes raw and optimizer changes" begin
    mktempdir() do directory
        reference = joinpath(directory, "reference.tsv")
        observed = joinpath(directory, "observed.tsv")
        write(reference, "raw_re\tprojected_re\n1.0\t2.0\n")
        write(observed, "raw_re\tprojected_re\n1.0\t2.0001\n")
        compare = SavedAnalysisVerification.compare_saved_table
        @test_throws ErrorException compare(reference, observed)
        diagnostic = compare(reference, observed; diagnostic_only_columns = ["projected_re"])
        @test diagnostic["diagnostic_difference_count"] == 1
        @test diagnostic["differences_by_column"]["raw_re"] == 0.0
        write(observed, "raw_re\tprojected_re\n1.1\t2.0001\n")
        @test_throws ErrorException compare(
            reference,
            observed;
            diagnostic_only_columns = ["projected_re"],
        )
        write(observed, "raw_re\tprojected_re\n1.0\tNaN\n")
        @test_throws ErrorException compare(
            reference,
            observed;
            diagnostic_only_columns = ["projected_re"],
        )
    end
end

# ---------------------------------------------------------------------------
# Stable source identity excludes generated outputs
# ---------------------------------------------------------------------------
@testset "Source archives retain a content identity" begin
    mktempdir() do directory
        mkpath(joinpath(directory, "src"))
        source = joinpath(directory, "src", "Example.jl")
        write(source, "identity(1)\n")
        first_hash = LearningLindbladian._archive_source_sha256(directory)
        @test length(first_hash) == 64
        @test first_hash == LearningLindbladian._archive_source_sha256(directory)
        write(source, "identity(2)\n")
        @test first_hash != LearningLindbladian._archive_source_sha256(directory)
        # Generated run data cannot accidentally enter an archive fingerprint.
        second_hash = LearningLindbladian._archive_source_sha256(directory)
        mkpath(joinpath(directory, "runs"))
        write(joinpath(directory, "runs", "generated.txt"), "ignored output")
        @test second_hash == LearningLindbladian._archive_source_sha256(directory)
    end
end
