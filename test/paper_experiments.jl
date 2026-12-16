# Fresh acquisition -> the selected learning workflows -> independently checked plots.
# Run: julia +1.12.6 --project=. test/paper_experiments.jl
using Test
using LearningLindbladian
using TOML

include(joinpath(@__DIR__, "..", "scripts", "run_paper_experiments.jl"))
const PaperRuns = PaperExperiments
module RerunArtifacts
include(joinpath(@__DIR__, "..", "reproducibility", "artifact_tools.jl"))
Base.include(
    PublicationArtifacts,
    joinpath(@__DIR__, "..", "reproducibility", "improved_figures.jl"),
)
Base.include(PublicationArtifacts, joinpath(@__DIR__, "..", "reproducibility", "rerun_figures.jl"))
end
const RerunPlots = RerunArtifacts.PublicationArtifacts

function reseal_paper_test_bundle(directory)
    path = joinpath(directory, "manifest.toml")
    manifest = TOML.parsefile(path)
    for entry in manifest["files"]
        input = joinpath(directory, entry["path"])
        entry["sha256"] = PaperRuns.Replay.file_checksum(input)
        entry["bytes"] = filesize(input)
    end
    PaperRuns.Replay.atomic_toml(path, manifest)
end

function paper_test_acquisition(directory, name)
    config = TOML.parsefile(joinpath(PaperRuns.ROOT, "config", "grid_k2_cloud_n9_20h.toml"))
    config["model"] = Dict{String,Any}(
        "nqubits" => 2,
        "geometry" => "ring",
        "boundary" => "open",
        "coefficient_seed" => "selected-campaign-test",
        "field_range" => [0.192, 0.288],
        "coupling_range" => [0.2635, 0.3565],
        "bond_dephasing_range" => [0.144, 0.216],
        "onsite_amplitude_damping_range" => [0.32, 0.48],
    )
    config["run"]["directory"] = joinpath(directory, "raw", name)
    config["run"]["replicates"] = 2
    config["run"]["chunk_size"] = 14
    config["design"]["number_of_times"] = 3
    config["design"]["shots_per_positive_time"] = 28
    config["learning"]["shot_checkpoints"] = [14, 28]
    config["learning"]["query_mode"] = name == "sparse_n9" ? "full" : "model_family"
    config["projection"]["method"] = name == "sparse_n9" ? "local_psd" : "model_family"
    path = joinpath(directory, "$name.toml")
    PaperRuns.Replay.atomic_toml(path, config)
    model, _, _, _ = PaperRuns.Replay.build_model(config)
    backend = PaperRuns.Replay.build_backend(config)
    design, locality, _ = PaperRuns.Replay.build_design(config)
    # Fixture provenance lives in a static source archive, independent of edits to the checkout.
    source = joinpath(directory, "fixture_source")
    mkpath(source)
    manifest = create_run_manifest(
        model,
        design;
        locality,
        root_seed = PaperRuns.Replay.root_seed(config["run"]["root_seed"]),
        replicates = 1:2,
        chunk_size = 14,
        backend,
        repository = source,
    )
    raw = config["run"]["directory"]
    mkpath(raw)
    cp(path, joinpath(raw, "input_config.toml"))
    run_shadow_shard(model, manifest, raw; backend, threaded = false, repository = source)
    return path, raw
end

@testset "Selected paper campaign configuration" begin
    @test PaperRuns.load_study().selected == ["sparse_n9", "cloud_n9", "grid_n16"]
    @test PaperRuns.load_study(; class = "structure").selected == ["sparse_n9"]
    @test PaperRuns.load_study(; class = "convergence").selected == ["cloud_n9", "grid_n16"]
    @test PaperRuns.load_study(; campaign = "grid_n16").selected == ["grid_n16"]
    @test_throws ErrorException PaperRuns.load_study(; class = "other")
    @test_throws ErrorException PaperRuns.load_study(; class = "structure", campaign = "cloud_n9")
    @test_throws ErrorException PaperRuns.checked_output(joinpath(PaperRuns.ROOT, "runs", "unsafe"))
    @test_throws ErrorException PaperRuns.checked_output(
        joinpath(PaperRuns.ROOT, "reproducibility", "data"),
    )
end

@testset "Fresh paired campaign replay and plots" begin
    parent = joinpath(PaperRuns.ROOT, "reproduced")
    mkpath(parent)
    mktempdir(parent; prefix = "paper_workflow_test_") do directory
        declarations = Dict{String,Any}()
        raw_paths = String[]
        for name in ("sparse_n9", "cloud_n9")
            path, raw = paper_test_acquisition(directory, name)
            push!(raw_paths, raw)
            declarations[name] =
                Dict("class" => name == "sparse_n9" ? "structure" : "convergence", "config" => path)
        end
        study = joinpath(directory, "study.toml")
        PaperRuns.Replay.atomic_toml(
            study,
            Dict(
                "paper" => Dict("output_directory" => joinpath(directory, "analysis")),
                "campaigns" => declarations,
            ),
        )
        settings = PaperRuns.load_study(study)
        @test PaperRuns.analyze(settings) == settings.output
        verified = RerunPlots.verify_rerun_bundle(settings.output)
        @test length(verified.rows) == 24
        @test length(verified.aggregate) == 12
        @test verified.provenance["historical_reference_validation"] === false
        @test length(verified.provenance["campaigns"]["sparse_n9"]["raw_chunks"]) == 10
        @test all(!haskey(row, "historical_parity_max_abs") for row in verified.rows)
        @test all(parse(Int, row["total_shots_per_replicate"]) in (29, 57) for row in verified.rows)
        output = joinpath(settings.output, "figures")
        @test RerunPlots.write_rerun_figures(output; data = settings.output) == 4
        @test RerunPlots.verify_rerun_figures(output; data = settings.output) == 4
        @test isnothing(PaperRuns.main(["plot", study]))
        @test RerunPlots.verify_rerun_figures(output; data = settings.output) == 4
        @test_throws ErrorException RerunPlots.write_rerun_figures(
            joinpath(PaperRuns.ROOT, "figures");
            data = settings.output,
        )
        @test_throws ErrorException RerunPlots.write_rerun_figures(
            first(raw_paths);
            data = settings.output,
        )
        @test occursin(
            "Configured acquisition n=2",
            read(joinpath(output, "rerun_cloud_n9_coefficients.svg"), String),
        )
        bundle_hash = PaperRuns.Replay.file_checksum(joinpath(settings.output, "manifest.toml"))
        @test PaperRuns.analyze(settings) == settings.output
        @test PaperRuns.Replay.file_checksum(joinpath(settings.output, "manifest.toml")) ==
              bundle_hash
        table = joinpath(settings.output, "aggregate.tsv")
        original = read(table)
        open(table, "a") do io
            write(io, "corruption\n")
        end
        @test_throws ErrorException RerunPlots.verify_rerun_bundle(settings.output)
        write(table, original)
        per_replicate = joinpath(settings.output, "per_replicate.tsv")
        original_rows = read(per_replicate)
        lines = readlines(per_replicate)
        open(per_replicate, "a") do io
            println(io, last(lines))
        end
        reseal_paper_test_bundle(settings.output)
        @test_throws ErrorException RerunPlots.verify_rerun_bundle(settings.output)
        write(per_replicate, original_rows)
        columns = split(first(lines), '\t')
        for metric in ("raw_recovery_linf", "raw_sitewise_error")
            modified = copy(lines)
            fields = String.(split(modified[2], '\t'))
            fields[findfirst(==(metric), columns)] = "Inf"
            modified[2] = join(fields, '\t')
            write(per_replicate, join(modified, '\n') * "\n")
            reseal_paper_test_bundle(settings.output)
            @test_throws ErrorException RerunPlots.verify_rerun_bundle(settings.output)
            write(per_replicate, original_rows)
        end
        provenance_path = joinpath(settings.output, "provenance.toml")
        original_provenance = read(provenance_path)
        metadata = TOML.parsefile(provenance_path)
        for (key, value) in (
            ("historical_reference_validation", true),
            ("expected_rows", 999),
            ("groups", 5),
            ("status", "partial"),
        )
            changed = deepcopy(metadata)
            changed[key] = value
            PaperRuns.Replay.atomic_toml(provenance_path, changed)
            reseal_paper_test_bundle(settings.output)
            @test_throws ErrorException RerunPlots.verify_rerun_bundle(settings.output)
        end
        write(provenance_path, original_provenance)
        reseal_paper_test_bundle(settings.output)
        contract_path = joinpath(settings.output, "contract.sha256")
        contract = read(contract_path)
        write(contract_path, "changed contract\n")
        @test_throws ErrorException PaperRuns.analyze(settings)
        @test !ispath(joinpath(settings.output, "analysis.lock"))
        write(contract_path, contract)
        manifest = read_run_manifest(joinpath(first(raw_paths), "manifest.toml"))
        indices = first(expected_chunk_ranges(manifest, 2))
        chunk = chunk_path(first(raw_paths), manifest, 1, 2, indices)
        original_chunk = read(chunk)
        original_sidecar = read(chunk * ".sha256")
        write(chunk, "corrupted acquisition")
        @test_throws ErrorException PaperRuns.analyze(settings)
        write(chunk, original_chunk)
        @test RerunPlots.verify_rerun_bundle(settings.output).provenance["status"] == "complete"
        original_bundle_hash =
            PaperRuns.Replay.file_checksum(joinpath(settings.output, "manifest.toml"))
        replacement = read_shadow_chunk(chunk; manifest)
        replacement.records[1].outcomes[1] *= Int8(-1)
        write_shadow_chunk(chunk, manifest, replacement.records; errors = replacement.errors)
        @test verify_run_chunks(first(raw_paths), manifest).ready
        @test PaperRuns.Replay.file_checksum(chunk) !=
              bytes2hex(PaperRuns.SHA.sha256(original_chunk))
        rejection = try
            PaperRuns.analyze(settings)
            nothing
        catch exception
            exception
        end
        @test rejection isa ErrorException
        @test occursin("analysis contract changed", sprint(showerror, rejection))
        @test PaperRuns.Replay.file_checksum(joinpath(settings.output, "manifest.toml")) ==
              original_bundle_hash
        write(chunk, original_chunk)
        write(chunk * ".sha256", original_sidecar)
        foreign_parent = joinpath(directory, "unselected_container")
        foreign = joinpath(foreign_parent, "acquisition")
        mkpath(joinpath(foreign, "chunks"))
        foreign_manifest = joinpath(foreign, "manifest.toml")
        cp(joinpath(first(raw_paths), "manifest.toml"), foreign_manifest)
        preserved = read(foreign_manifest)
        for destination in (foreign, joinpath(foreign, "analysis"), foreign_parent)
            redirected = PaperRuns.load_study(study; output = destination)
            @test_throws ErrorException PaperRuns.analyze(redirected)
            @test_throws ErrorException RerunPlots.write_rerun_figures(
                destination;
                data = settings.output,
            )
            @test read(foreign_manifest) == preserved
            @test !isfile(joinpath(destination, "contract.sha256"))
        end
        link = joinpath(settings.output, "escape")
        # Directory junctions are supported by Julia on Windows without a developer-mode symlink.
        symlink(first(raw_paths), link; dir_target = true)
        @test_throws ErrorException PaperRuns.check_output_tree(settings.output)
        @test_throws ErrorException RerunPlots.rerun_child_path(
            settings.output,
            "escape/manifest.toml",
        )
        @test_throws ErrorException PaperRuns.checked_output(
            joinpath(link, "..", "..", "..", "..", "..", "figures"),
        )
        rm(link)
    end
end
