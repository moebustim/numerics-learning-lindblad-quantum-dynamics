# Standalone, standard-library checks for history-free source export.
# Run: julia --startup-file=no test/public_release.jl

using Test
include(joinpath(@__DIR__, "..", "dev", "prepare_public_release.jl"))
const Release = PublicRelease

function release_fixture(root)
    mkpath(root)
    for directory in Release.SOURCE_DIRECTORIES
        mkpath(joinpath(root, directory))
    end
    for name in Release.ROOT_FILES
        write(joinpath(root, name), "fixture\n")
    end
    write(joinpath(root, "src", "untracked_example.jl"), "answer() = 42\n")
    mkpath(joinpath(root, "reproducibility", "data", "cloud_n9"))
    write(joinpath(root, "reproducibility", "data", "cloud_n9", "summary.tsv"), "x\n1\n")
    for directory in (".git", "runs", "reproduced", "results")
        mkpath(joinpath(root, directory))
        write(joinpath(root, directory, "private.txt"), "not for publication\n")
    end
    mkpath(joinpath(root, "figures", "numerics"))
    write(joinpath(root, "figures", "numerics", "manifest.json"), "{}")
    write(joinpath(root, "figures", "draft.pdf"), "private draft")
    write(joinpath(root, "cloud-runs.zip"), "not for publication\n")
    write(joinpath(root, "docs", ".env"), "not for publication\n")
    write(joinpath(root, "docs", "credentials.toml"), "not for publication\n")
    mkpath(joinpath(root, "reproducibility", "data", "ring_dephasing"))
    write(joinpath(root, "reproducibility", "data", "ring_dephasing", "data.tsv"), "x\n1\n")
    return root
end

@testset "History-free public source export" begin
    # In a checkout, catch new tracked files missing from the release allowlist.
    if isdir(joinpath(Release.ROOT, ".git"))
        paths = Set(record["path"] for record in Release.source_inventory().records)
        tracked = readlines(`git -C $(Release.ROOT) ls-files`)
        @test isempty(setdiff(tracked, paths))
    end
    mktempdir() do temporary
        root = release_fixture(joinpath(temporary, "repository"))
        destination = joinpath(root, "reproduced", "release", "source")
        planned = Release.prepare_release(destination; root, dry_run = true)
        paths = Set(record["path"] for record in planned.records)
        @test "src/untracked_example.jl" in paths
        @test "reproducibility/data/cloud_n9/summary.tsv" in paths
        @test length(paths) == length(Release.ROOT_FILES) + 2
        @test !ispath(destination)
        @test !ispath(planned.receipt)
        @test "figures/numerics/" in planned.excluded
        @test "figures/draft.pdf" in planned.excluded
        @test "docs/.env" in planned.excluded
        @test "docs/credentials.toml" in planned.excluded
        @test "reproducibility/data/ring_dephasing/" in planned.excluded
        copied = Release.prepare_release(destination; root)
        @test isfile(copied.receipt)
        @test !Release.within(copied.receipt, destination)
        @test all(
            Release.checksum(joinpath(destination, record["path"])) == record["sha256"] for
            record in copied.records
        )
        @test !ispath(joinpath(destination, ".git"))
        @test !ispath(joinpath(destination, "runs"))
        @test !ispath(joinpath(destination, "cloud-runs.zip"))
        @test_throws ErrorException Release.prepare_release(destination; root)
        @test_throws ErrorException Release.prepare_release(joinpath(root, "src", "release"); root)
        @test_throws ErrorException Release.prepare_release(joinpath(temporary, "outside"); root)
        @test_throws ErrorException Release.prepare_release(joinpath(root, "reproduced"); root)
    end
    mktempdir() do temporary
        root = release_fixture(joinpath(temporary, "repository"))
        destination = joinpath(root, "reproduced", "source")
        write(destination * ".manifest.toml", "existing receipt")
        @test_throws ErrorException Release.prepare_release(destination; root)
    end
    mktempdir() do temporary
        root = release_fixture(joinpath(temporary, "repository"))
        write(joinpath(root, "docs", "accidental.txt"), join(["-----BEGIN ", "PRIVATE KEY-----"]))
        @test_throws ErrorException Release.source_inventory(root)
    end
    mktempdir() do temporary
        root = release_fixture(joinpath(temporary, "repository"))
        path = joinpath(root, "docs", "oversized.tsv")
        open(path, "w") do io
            seek(io, Release.MAXIMUM_FILE_BYTES)
            write(io, 'x')
        end
        @test_throws ErrorException Release.source_inventory(root)
    end
    mktempdir() do temporary
        root = release_fixture(joinpath(temporary, "repository"))
        outside = joinpath(temporary, "outside")
        mkpath(outside)
        link = joinpath(root, "docs", "redirected")
        linked = try
            symlink(outside, link; dir_target = true)
            true
        catch exception
            Sys.iswindows() || rethrow(exception)
            false
        end
        if linked
            @test_throws ErrorException Release.source_inventory(root)
            destination_link = joinpath(root, "reproduced", "redirected")
            symlink(outside, destination_link; dir_target = true)
            @test_throws ErrorException Release.validate_destination(
                joinpath(destination_link, "source"),
                root,
            )
        else
            @test_skip "Windows did not permit the symbolic-link fixture"
        end
    end
end
