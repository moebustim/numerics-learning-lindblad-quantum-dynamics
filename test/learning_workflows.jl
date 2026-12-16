# Public workflow contracts and the documented paired comparison driver.
using Test
using TOML
using LearningLindbladian

@testset "Paper and comparison learning workflows" begin
    include(joinpath(@__DIR__, "..", "scripts", "compare_learning_methods.jl"))
    example = LearningMethodComparison
    model, truth_h, truth_G = example.build_model()
    design = ProcessShadowDesign([0.0, 0.1, 0.25], [1, 64, 64])
    dataset = simulate_process_shadows(model, design; seed = 320, threaded = false)
    original_records = deepcopy(dataset.records)
    options = (alpha_bar = 1.0, marginal_error = 0.02, groups = 7, threaded = false)
    paper = learn_lindbladian_paper(dataset, 1; options...)
    comparison = learn_lindbladian_comparison(dataset, 1; options...)
    ablation = learn_lindbladian_comparison(dataset, 1; options..., refinement = :none)
    @test paper.method == :paper
    @test paper.aggregation == :mom
    @test paper.traces.groups == 7
    @test comparison.method == :comparison
    @test comparison.aggregation == :mean
    @test comparison.traces.groups == 1
    @test paper.identity_control && comparison.identity_control
    @test paper.coefficients.ptm.regression == :empirical_chebyshev
    @test paper.marginal_error == comparison.marginal_error == 0.02
    @test comparison.traces.values == ablation.traces.values
    @test comparison.coefficients.chi == ablation.coefficients.chi
    @test !paper.physical.refinement_used
    @test !ablation.physical.refinement_used
    @test comparison.physical.sitewise_correction <=
          comparison.physical.refinement_objective_limit + 1e-12
    @test comparison.physical.weighted_ptm_residual <=
          comparison.physical.first_stage_ptm_residual + 1e-12
    @test dataset.records == original_records
    @test_throws ArgumentError learn_lindbladian_paper(
        dataset,
        1;
        alpha_bar = 2.0,
        marginal_error = 0.02,
    )
    @test_throws ArgumentError learn_lindbladian_paper(
        dataset,
        1;
        alpha_bar = 1.0,
        marginal_error = NaN,
    )
    @test_throws ArgumentError learn_lindbladian_comparison(
        dataset,
        1;
        options...,
        aggregation = :overlapping,
    )
    @test_throws ArgumentError learn_lindbladian_comparison(
        dataset,
        1;
        options...,
        refinement = :unknown,
    )
    mktempdir() do directory
        run = example.run_comparison(;
            shots = 32,
            seed = 711,
            replicates = [1, 2],
            output = directory,
            threaded = false,
        )
        @test length(run.rows) == 6
        @test all(isfinite(row.physical_sitewise_error) for row in run.rows)
        @test all(isfinite(row.sitewise_sem) for row in run.summary)
        @test all(row.seed == 711 for row in run.rows)
        @test [row.replicate for row in run.rows if row.method == "paper_mom"] == [1, 2]
        @test isfile(joinpath(directory, "replicates.tsv"))
        @test isfile(joinpath(directory, "summary.tsv"))
        metadata = TOML.parsefile(joinpath(directory, "metadata.toml"))
        @test metadata["channel_uses_per_acquisition"] == 129
        @test metadata["identity_control"]
        @test metadata["root_seed"] == "711"
        @test metadata["replicates"] == [1, 2]
        @test haskey(metadata["source_sha256"], "src/workflows.jl")
        @test haskey(metadata["source_sha256"], "scripts/common_workflow_helpers.jl")
    end
    specifications = [draw_shot_specs(design, 1; seed = 711, replicate) for replicate in (1, 2)]
    @test all(
        Int(shot_key(shot.shot_id).replicate) == replicate for
        (replicate, shots) in enumerate(specifications) for shot in shots
    )
    for field in (:trajectory_seed, :measurement_seed)
        streams = [Set(getproperty(shot, field) for shot in shots) for shots in specifications]
        @test isempty(intersect(streams...))
    end
    @test isnothing(last(example.mean_and_sem([0.1])))
    mktempdir() do directory
        output = joinpath(directory, "dry_run")
        config = example.parse_config([
            "--shots=32",
            "--seed=711",
            "--replicates=2,1",
            "--serial",
            "--dry-run",
            "--output=$output",
        ])
        @test config isa example.ComparisonConfig
        @test config.replicates == [2, 1]
        @test !config.threaded && config.seed == 711
        @test isnothing(example.run_comparison(config))
        @test !ispath(output)
    end
    @test_throws ArgumentError example.parse_config(["--shots=8", "--shots=9"])
    @test_throws ArgumentError example.parse_config(["--replicates=1,1"])
    @test_throws ArgumentError example.parse_config(["--output="])
end
