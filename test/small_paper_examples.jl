# Two documented entry points, independently checked against exact dense generators.
# Run: julia --project=. --startup-file=no test/small_paper_examples.jl
# Tiny stochastic budgets check execution, reproducible shot identities, and output;
# they deliberately do not assert a random error curve must decrease.

using Test
using LearningLindbladian
using LinearAlgebra
using TOML

include(joinpath(@__DIR__, "..", "scripts", "run_small_structure_example.jl"))
include(joinpath(@__DIR__, "..", "scripts", "run_small_convergence_example.jl"))

function small_example_pauli_matrix(word, nqubits)
    matrices = (ComplexF64[0 1; 1 0], ComplexF64[0 -im; im 0], ComplexF64[1 0; 0 -1])
    local_matrices = [Matrix{ComplexF64}(I, 2, 2) for _ = 1:nqubits]
    for (site, axis) in zip(word.sites, word.axes)
        local_matrices[site] = matrices[Int(axis)]
    end
    return reduce(kron, local_matrices)
end

"""Independent dense Lindblad action, used only by this small-system test oracle."""
function small_example_exact_derivatives(nqubits, truth_h, truth_G)
    pairs = local_ptm_pairs(nqubits, 2)
    words = union(
        Set(first.(pairs)),
        Set(last.(pairs)),
        Set(keys(truth_h)),
        Set(first.(keys(truth_G))),
        Set(last.(keys(truth_G))),
    )
    matrices = Dict(word => small_example_pauli_matrix(word, nqubits) for word in words)
    hamiltonian = sum(coefficient * matrices[word] for (word, coefficient) in truth_h)
    actions = Dict{PauliWord,Matrix{ComplexF64}}()
    for input in Set(last.(pairs))
        state = matrices[input]
        action = -im * (hamiltonian * state - state * hamiltonian)
        for ((left, right), coefficient) in truth_G
            a, b = matrices[left], matrices[right]
            action += coefficient * (a * state * b - (b * a * state + state * b * a) / 2)
        end
        actions[input] = action
    end
    values =
        Dict(pair => real(tr(matrices[pair[1]] * actions[pair[2]])) / 2^nqubits for pair in pairs)
    return PTMDerivativeEstimate(nqubits, 2, values)
end

@testset "Small paper examples: exact independent mathematical checks" begin
    model, truth_h, truth_G, _ = SmallStructureExample.build_model()
    derivatives = small_example_exact_derivatives(model.nqubits, truth_h, truth_G)
    estimate = recover_thresholded_coefficients(
        derivatives;
        marginal_error = SmallStructureExample.MARGINAL_ERROR,
    )
    truth_chi, _, _ = LearningLindbladian._canonical_chi(truth_h, truth_G)
    scores = SmallStructureExample.support_scores(estimate, truth_chi)
    @test scores.precision == 1.0
    @test scores.recall == 1.0
    @test scores.false_positive == scores.false_negative == 0
    @test length(estimate.chi) > length(truth_chi)

    model, truth_h, truth_G, _ = SmallConvergenceExample.build_model()
    components = SmallConvergenceExample.Models.model_components(
        Dict("model" => SmallConvergenceExample.MODEL_SETTINGS),
    )
    plan = SmallConvergenceExample.family_plan(components)
    derivatives = small_example_exact_derivatives(model.nqubits, truth_h, truth_G)
    result = SmallConvergenceExample.recover_family(derivatives, plan, components)
    @test SmallConvergenceExample.recovery_error(result.raw, truth_h, truth_G, components) < 1e-12
    @test SmallConvergenceExample.recovery_error(result.projected, truth_h, truth_G, components) <
          1e-12
    @test all(>=(0), result.projected.damping)
    @test all(>=(0), result.projected.dephasing)
end

@testset "Small paper examples: complete sampled workflows" begin
    for (example, figure, nqubits) in (
        (SmallStructureExample, "structure.svg", 3),
        (SmallConvergenceExample, "convergence.svg", 2),
    )
        mktempdir() do directory
            config = example.Helpers.replace_config(
                example.DEFAULT_CONFIG;
                shots = 16,
                output = directory,
                threaded = false,
            )
            result = example.run_example(config)
            @test result.model.nqubits == nqubits
            @test length(result.dataset.records) == 65
            @test length(result.rows) == 4
            @test Set(row.method for row in result.rows) ==
                  Set(["controlled_mom", "controlled_mean"])
            for prefix in example.Helpers.shot_checkpoints(config.shots)
                subset = example.Helpers.prefix_dataset(result.dataset, prefix)
                @test length(subset.records) == 1 + 4prefix
                @test all(record in result.dataset.records for record in subset.records)
            end
            replay = simulate_process_shadows(
                result.model,
                result.dataset.design;
                backend = result.dataset.backend,
                seed = config.seed,
                threaded = false,
            )
            @test replay.records == result.dataset.records
            @test all(
                isfile(joinpath(directory, path)) for
                path in ["per_replicate.tsv", "aggregate.tsv", "metadata.toml", figure]
            )
            metadata = TOML.parsefile(joinpath(directory, "metadata.toml"))
            @test metadata["channel_uses_per_replicate"] == 65
            @test metadata["learning"]["identity_control"]
            @test metadata["root_seed"] == config.seed
            @test all(
                row -> all(value -> !(value isa AbstractFloat) || isfinite(value), values(row)),
                result.rows,
            )
            svg = read(joinpath(directory, figure), String)
            @test !occursin("NaN", svg) && !occursin("Inf", svg)
            @test occursin("Low-shot workflow check", svg)
            if example == SmallConvergenceExample
                @test all(>=(0), result.result.projected.damping)
                @test all(>=(0), result.result.projected.dephasing)
                @test compile_model(result.result.projected.model).nqubits == 2
            else
                @test all(row -> 0 <= row.precision <= 1 && 0 <= row.recall <= 1, result.rows)
            end
        end
        mktempdir() do directory
            output = joinpath(directory, "not_created")
            @test isnothing(
                example.main(["--dry-run", "--shots=16", "--serial", "--output=$output"]),
            )
            @test !ispath(output)
        end
        @test_throws ArgumentError example.parse_config(["--shots=7"])
        @test_throws ArgumentError example.parse_config(["--seed=-1"])
        @test_throws ArgumentError example.parse_config(["--replicates=0"])
        @test_throws ArgumentError example.parse_config(["--output="])
        @test_throws ArgumentError example.parse_config([
            "--output=$(joinpath(@__DIR__, "..", "runs", "protected"))",
        ])
    end
end
