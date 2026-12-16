# Package test suite: release regressions, experiment design, and numerical kernels.
# Run from the repository root:
#   julia --project=. -e 'using Pkg; Pkg.test()'
# The named groups below separate model, acquisition, and recovery responsibilities.
# Shared exact-reference helpers remain here to preserve the existing test order.
# Frozen publication-artifact checks are a separate test/publication_artifacts.jl run.

using Test
using LinearAlgebra
using QuantumOptics
using LearningLindbladian
using TOML

# ---------------------------------------------------------------------------
# Release and public-workflow regression tests
# ---------------------------------------------------------------------------
include("core_release.jl")
include("small_example.jl")
include("small_paper_examples.jl")
include("release_workflows.jl")
include("paper_estimators.jl")
include("sitewise_projection.jl")
include("learning_workflows.jl")
include("streaming_workflows.jl")
include("archive_comparison.jl")
include("archive_comparison_summary.jl")
include("estimator_curves.jl")
include("scale_engine.jl")
include("scale_learner.jl")
include("scale_round2.jl")

# ---------------------------------------------------------------------------
# Shared matrices and injected-failure backend fixtures
# ---------------------------------------------------------------------------
const LL = LearningLindbladian
const I2 = ComplexF64[1 0; 0 1]
const X2 = ComplexF64[0 1; 1 0]
const Y2 = ComplexF64[0 -im; im 0]
const Z2 = ComplexF64[1 0; 0 -1]

struct UnsupportedTestEnsemble <: AbstractLocalPauliEnsemble end

struct AlwaysFailBackend <: AbstractLindbladianBackend end
struct AlwaysFailCompiled <: AbstractCompiledLindbladian
    nqubits::Int
end

LL.compile_model(model::LocalLindbladian, ::AlwaysFailBackend) = AlwaysFailCompiled(model.nqubits)
LL.prepare_input_state(::AlwaysFailCompiled, axes, signs) = nothing
LL.simulate_trajectory(::AlwaysFailCompiled, state, time, seed, ::AlwaysFailBackend) =
    error("injected trajectory failure")
LL.measure_pauli_product(compiled::AlwaysFailCompiled, state, axes, seed) =
    fill(Int8(1), compiled.nqubits)

function matrix_from_terms(region, terms)
    result = zeros(ComplexF64, 2^length(region), 2^length(region))
    for term in terms
        factors = Matrix{ComplexF64}[]
        for site in region
            position = findfirst(==(site), term.word.sites)
            if isnothing(position)
                push!(factors, I2)
            else
                axis = term.word.axes[position]
                push!(factors, axis == X_AXIS ? X2 : axis == Y_AXIS ? Y2 : Z2)
            end
        end
        pauli = ones(ComplexF64, 1, 1)
        for factor in factors
            pauli = kron(pauli, factor)
        end
        result .+= term.coefficient .* pauli
    end
    return result
end

# ---------------------------------------------------------------------------
# Experiment presentation and configuration tests
# ---------------------------------------------------------------------------
@testset "Production scaling SVG edge cases" begin
    include(joinpath(@__DIR__, "..", "scripts", "run_lindblad_experiment.jl"))
    rows = [(;
        shots_per_positive_time = 10,
        raw_linf_mean = 0.0,
        raw_linf_sem = 0.0,
        projected_linf_mean = 0.0,
        projected_linf_sem = 0.0,
    )]
    mktempdir() do directory
        path = joinpath(directory, "zero.svg")
        write_scaling_svg(path, rows)
        contents = read(path, String)
        @test !occursin("Inf", contents)
        @test !occursin("NaN", contents)
        @test occursin("zero errors shown at plot floor", contents)
    end
end

# ---------------------------------------------------------------------------
# Heterogeneous grid model and study invariants
# ---------------------------------------------------------------------------
@testset "Heterogeneous square-grid experiment design" begin
    grid_configs = [
        joinpath(@__DIR__, "..", "config", "grid_k2_n4.toml"),
        joinpath(@__DIR__, "..", "config", "grid_k2_n9.toml"),
        joinpath(@__DIR__, "..", "config", "grid_k2_n16.toml"),
    ]
    expected_queries = Dict(4 => 145, 9 => 400, 16 => 777)
    expected_amplification = Dict(4 => big(7), 9 => big(21), 16 => big(21))
    components_by_n = Dict{Int,Any}()
    for path in grid_configs
        configuration = TOML.parsefile(path)
        @test validate_configuration(configuration)
        components = model_components(configuration)
        components_by_n[components.nqubits] = components
        side = Int(configuration["model"]["side_length"])
        @test components.nqubits == side^2
        @test length(components.edges) == 2side * (side - 1)
        @test length(unique(components.fields)) == components.nqubits
        @test length(unique(components.damping)) == components.nqubits
        @test length(unique(components.couplings)) == length(components.edges)
        @test length(unique(components.dephasing)) == length(components.edges)
        @test components.safe_strength_bound < Float64(configuration["design"]["alpha_bar"])
        @test Float64(configuration["learning"]["accuracy_target_linf"]) <
              interval_midpoint_recovery_error(configuration) <
              zero_generator_recovery_error(configuration)

        model, truth_h, truth_G, edges = build_model(configuration)
        @test model.nqubits == components.nqubits
        @test max_locality(model) == 2
        support = model_family_chi_support(model.nqubits, 2, edges)
        plan = supplied_support_plan(
            model.nqubits,
            2,
            support;
            support_origin = :a_priori_model_family,
        )
        @test length(plan.query_plan.pairs) == expected_queries[model.nqubits]
        @test plan.amplification == expected_amplification[model.nqubits]
        exact = (; hamiltonian = truth_h, dissipative = truth_G)
        @test physical_parameter_errors(exact, components).linf < 1e-15

        changed_h = copy(truth_h)
        changed_h[PauliWord([1], "X")] += 0.123
        changed = (; hamiltonian = changed_h, dissipative = truth_G)
        @test physical_parameter_errors(changed, components).field_linf ≈ 0.123
    end

    # Coordinate hashing, rather than row-major site ids, keeps shared local
    # coefficients unchanged as the square is enlarged.
    for n in (9, 16)
        larger = components_by_n[n]
        side = isqrt(n)
        @test larger.fields[1] == components_by_n[4].fields[1]
        @test larger.fields[side+2] == components_by_n[4].fields[4]
        @test larger.damping[1] == components_by_n[4].damping[1]
        first_horizontal = findfirst(==([1, 2]), larger.edges)
        @test larger.couplings[first_horizontal] == components_by_n[4].couplings[1]
        @test larger.dephasing[first_horizontal] == components_by_n[4].dephasing[1]
    end

    include(joinpath(@__DIR__, "..", "scripts", "aggregate_grid_study.jl"))
    @test clopper_pearson_lower(0, 8, 0.95) == 0.0
    @test clopper_pearson_lower(8, 8, 0.95) ≈ 0.05^(1 / 8) atol=1e-12
    @test clopper_pearson_lower(7, 8, 0.95) < clopper_pearson_lower(8, 8, 0.95)
    synthetic_rows = [
        (
            nqubits = n,
            channel_uses_per_replicate = uses,
            raw_q10 = 0.4 / sqrt(uses),
            raw_median = 0.5 / sqrt(uses),
            raw_q90 = 0.6 / sqrt(uses),
            projected_q10 = 0.3 / sqrt(uses),
            projected_median = 0.4 / sqrt(uses),
            projected_q90 = 0.5 / sqrt(uses),
            success_probability_lower = 0.25 + 0.01 * index,
        ) for n in (4, 9, 16) for (index, uses) in enumerate((57, 225))
    ]
    mktempdir() do directory
        path = joinpath(directory, "grid.svg")
        _grid_scaling_svg(path, "test & grid", synthetic_rows, 0.95, 0.1)
        contents = read(path, String)
        @test !occursin("Inf", contents)
        @test !occursin("NaN", contents)
        @test occursin("no spatial averaging", contents)
        @test occursin("test &amp; grid", contents)
        @test occursin("channel uses per replicate", contents)
        @test occursin("model-family constrained LS", contents)
    end

    configuration = TOML.parsefile(first(grid_configs))
    components = model_components(configuration)
    _, truth_h, truth_G, _ = build_model(configuration)
    exact = (; hamiltonian = truth_h, dissipative = truth_G)
    exact_projection = project_to_model_family(exact, components)
    @test coefficient_errors(exact_projection, truth_h, truth_G) == (0.0, 0.0)
    @test physical_parameter_errors(exact_projection, components).linf == 0.0
    exact_diagnostics = _model_family_diagnostics(exact, exact_projection, components)
    @test exact_diagnostics.ready
    @test exact_diagnostics.model_reconstruction_residual < 1e-15
    @test max_locality(exact_projection.model) == 2

    noisy_h = copy(truth_h)
    noisy_G = copy(truth_G)
    x1, y1 = PauliWord([1], "X"), PauliWord([1], "Y")
    x2, y2 = PauliWord([2], "X"), PauliWord([2], "Y")
    noisy_G[(x1, x1)] = 0.20 + 0.4im
    noisy_G[(y1, y1)] = 0.10 - 0.2im
    noisy_G[(x1, y1)] = 0.3 - 0.15im
    noisy_G[(y1, x1)] = -0.7 + 0.05im
    first_edge_word = PauliWord(first(components.edges), "ZZ")
    noisy_G[(first_edge_word, first_edge_word)] = -0.25 + 0.8im
    noisy = (; hamiltonian = noisy_h, dissipative = noisy_G)
    noisy_projection = project_to_model_family(noisy, components)
    @test noisy_projection.damping[1] ≈ 0.50
    @test noisy_projection.dephasing[1] == 0.0
    @test noisy_projection.damping[2] == components.damping[2]
    @test noisy_projection.dissipative[(x2, y2)] == truth_G[(x2, y2)]
    @test _model_family_diagnostics(noisy, noisy_projection, components).ready

    negative_G = copy(truth_G)
    for pair in ((x1, x1), (y1, y1), (x1, y1), (y1, x1))
        negative_G[pair] = pair == (x1, y1) ? 1.0im : pair == (y1, x1) ? -1.0im : -1.0 + 0.0im
    end
    negative_projection =
        project_to_model_family((; hamiltonian = truth_h, dissipative = negative_G), components)
    @test negative_projection.damping[1] == 0.0

    nonfinite_h = copy(truth_h)
    nonfinite_h[x1] = Inf
    @test_throws ErrorException project_to_model_family(
        (; hamiltonian = nonfinite_h, dissipative = truth_G),
        components,
    )

    vacuous = deepcopy(configuration)
    vacuous["learning"]["accuracy_target_linf"] = interval_midpoint_recovery_error(configuration)
    @test_throws ErrorException validate_configuration(vacuous)
end

# ---------------------------------------------------------------------------
# Sparse structure-experiment promises
# ---------------------------------------------------------------------------
@testset "Gapped n=9 structure-learning design" begin
    config_path = joinpath(@__DIR__, "..", "config", "grid_k2_structure_n9_gapped.toml")
    configuration = TOML.parsefile(config_path)
    @test validate_configuration(configuration)

    components = model_components(configuration)
    @test components.nqubits == 9
    @test length(components.geometry_edges) == 12
    @test length(components.hamiltonian_edges) == 8
    @test length(components.dephasing_edges) == 4
    @test length(components.support_edges) == 8
    @test components.edges == components.support_edges
    @test Set(Tuple.(components.dephasing_edges)) ⊆ Set(Tuple.(components.hamiltonian_edges))

    expected_field_signs = Float64[1, -1, 1, -1, 1, -1, 1, -1, 1]
    expected_coupling_signs = Float64[1, -1, 1, -1, 1, -1, 1, -1]
    @test components.field_signs == expected_field_signs
    @test components.coupling_signs == expected_coupling_signs
    @test sign.(components.fields) == expected_field_signs
    @test sign.(components.couplings) == expected_coupling_signs
    @test all(value -> 0.23 <= abs(value) <= 0.25, components.fields)
    @test all(value -> 0.23 <= abs(value) <= 0.25, components.couplings)
    @test all(value -> 0.23 <= value <= 0.25, components.dephasing)
    @test all(value -> 0.92 <= value <= 1.0, components.damping)
    @test length(unique(abs.(components.fields))) == 9
    @test length(unique(abs.(components.couplings))) == 8
    @test length(unique(components.dephasing)) == 4
    @test length(unique(components.damping)) == 9

    conservative_strength_bound = 2 * 0.25 + sqrt(2.0) * 1.0 + 2 * (2 * 0.25) + 2 * 0.25
    @test conservative_strength_bound < 3.414214
    @test components.safe_strength_bound <= conservative_strength_bound
    @test components.safe_strength_bound < 3.5
    design, locality, recorded_strength_bound = build_design(configuration)
    @test locality == 2
    @test recorded_strength_bound == components.safe_strength_bound
    @test maximum(design.times) ≈ 1 / 28 atol=1e-15

    model, truth_h, truth_G, support_edges = build_model(configuration)
    @test support_edges == components.support_edges
    @test model.nqubits == 9
    @test max_locality(model) == 2
    @test length(model.jumps) == 13
    @test length(truth_h) == 17
    @test length(truth_G) == 40

    chi_all, _, trace_residual = LL._canonical_chi(truth_h, truth_G)
    @test trace_residual <= 1e-12
    identity_pair = (PauliWord(), PauliWord())
    truth_chi = Dict(
        pair => value for (pair, value) in chi_all if pair != identity_pair && abs(value) > 1e-12
    )
    @test length(truth_chi) == 92
    @test minimum(abs, values(truth_chi)) > 0.23
    @test maximum(abs, values(truth_chi)) < 0.25

    family_support =
        model_family_chi_support(9, 2, components.hamiltonian_edges, components.dephasing_edges)
    @test length(family_support) == 92
    @test Set(family_support) == Set(keys(truth_chi))
    family_plan =
        supplied_support_plan(9, 2, family_support; support_origin = :a_priori_model_family)
    @test family_plan.amplification == 3
    @test length(family_plan.query_plan.pairs) == 264
    @test length(family_plan.query_plan.support_patterns) == 100

    full_plan = ptm_query_plan(9, 2)
    @test length(full_plan.pairs) == 8236
    @test count(!=(identity_pair), full_plan.pairs) == 8235

    exact = (; hamiltonian = truth_h, dissipative = truth_G)
    @test physical_parameter_errors(exact, components).linf < 1e-15
    exact_projection = project_to_model_family(exact, components)
    @test coefficient_errors(exact_projection, truth_h, truth_G) == (0.0, 0.0)
    @test physical_parameter_errors(exact_projection, components).linf == 0.0
    @test length(exact_projection.couplings) == 8
    @test length(exact_projection.dephasing) == 4
    @test length(exact_projection.model.jumps) == 13

    duplicate_edge = deepcopy(configuration)
    duplicate_edge["model"]["hamiltonian_edges"] = [[1, 2], [1, 2]]
    @test_throws ErrorException validate_configuration(duplicate_edge)

    reversed_duplicate = deepcopy(configuration)
    reversed_duplicate["model"]["hamiltonian_edges"] = [[1, 2], [2, 1]]
    @test_throws ErrorException validate_configuration(reversed_duplicate)

    nongeometry_edge = deepcopy(configuration)
    nongeometry_edge["model"]["hamiltonian_edges"] = [[1, 5]]
    @test_throws ErrorException validate_configuration(nongeometry_edge)

    invalid_field_sign = deepcopy(configuration)
    invalid_field_sign["model"]["field_signs"][1] = 0
    @test_throws ErrorException validate_configuration(invalid_field_sign)

    invalid_coupling_sign = deepcopy(configuration)
    invalid_coupling_sign["model"]["coupling_signs"][1] = 2
    @test_throws ErrorException validate_configuration(invalid_coupling_sign)

    insufficient_alpha = deepcopy(configuration)
    insufficient_alpha["design"]["alpha_bar"] = 3.0
    @test_throws ErrorException validate_configuration(insufficient_alpha)

    bad_gap = deepcopy(configuration)
    bad_gap["structure"]["threshold"] = 0.13
    @test_throws ErrorException validate_configuration(bad_gap)

    bad_support_count = deepcopy(configuration)
    bad_support_count["structure"]["expected_support_count"] = 91
    @test_throws ErrorException validate_configuration(bad_support_count)

    bad_amplification = deepcopy(configuration)
    bad_amplification["structure"]["amplification_bound"] = 2
    @test_throws ErrorException validate_configuration(bad_amplification)

    legacy_fingerprints = Dict(
        "grid_k2_n4.toml" => "94588075cde71c9530e2ba486a9caf66e5864a411d647b85e9848a67217454c6",
        "grid_k2_n9.toml" => "df23cde922a72dfec99c70f658eae81dc25c24450326fae2341b48f5e6453f35",
        "grid_k2_n16.toml" => "c9330d9687c6cf8edd36d9d5915195cd1189175bbd058aee652be4dfb24bd145",
    )
    for (filename, expected_fingerprint) in legacy_fingerprints
        legacy = TOML.parsefile(joinpath(@__DIR__, "..", "config", filename))
        legacy_model, _, _, _ = build_model(legacy)
        @test model_fingerprint(
            legacy_model;
            expansion_tolerance = Float64(legacy["backend"]["expansion_tolerance"]),
        ) == expected_fingerprint
    end
end

# ---------------------------------------------------------------------------
# Physical Lindbladian projection and reconstruction
# ---------------------------------------------------------------------------
@testset "Local PSD Lindbladian projection" begin
    function synthetic_result(
        nqubits,
        locality,
        dissipative;
        hamiltonian = Dict{PauliWord,Float64}(),
    )
        ptm = PTMDerivativeEstimate(nqubits, locality, Dict{PauliPair,Float64}())
        return CoefficientLearningResult(
            nqubits,
            locality,
            ptm,
            Dict{PauliPair,ComplexF64}(),
            Dict{PauliPair,ComplexF64}(),
            Dict{PauliWord,Float64}(hamiltonian),
            Dict{PauliPair,ComplexF64}(dissipative),
            0.0,
        )
    end

    function dissipative_from_model(model)
        reconstructed = Dict{PauliPair,ComplexF64}()
        for jump in model.jumps
            operator = jump.operator
            @test operator isa PauliLocalOperator
            for left_term in operator.terms, right_term in operator.terms
                pair = (left_term.word, right_term.word)
                reconstructed[pair] =
                    get(reconstructed, pair, 0.0 + 0.0im) +
                    jump.rate * left_term.coefficient * conj(right_term.coefficient)
            end
        end
        return reconstructed
    end

    identity_word = PauliWord()
    x1 = PauliWord([1], "X")
    y1 = PauliWord([1], "Y")
    z1 = PauliWord([1], "Z")

    # Exact amplitude damping is a rank-one complex PSD block.  This checks
    # the X/Y conjugation convention and the anticommutator terms rebuilt in
    # the identity row and column after projection.
    amplitude_rate = 0.41
    amplitude_G = Dict{PauliPair,ComplexF64}(
        (x1, x1) => amplitude_rate / 4,
        (x1, y1) => -im * amplitude_rate / 4,
        (y1, x1) => im * amplitude_rate / 4,
        (y1, y1) => amplitude_rate / 4,
    )
    amplitude_projection = project_to_valid_lindbladian(
        synthetic_result(1, 1, amplitude_G);
        active_regions = [[1]],
        solver_tolerance = 1e-9,
        rank_tolerance = 1e-8,
    )
    @test amplitude_projection.objective_value < 2e-8
    @test amplitude_projection.minimum_projected_block_eigenvalue >= -1e-12
    @test amplitude_projection.trace_preservation_residual < 2e-12
    @test amplitude_projection.model_dissipative_reconstruction_residual < 2e-12
    @test amplitude_projection.trace_budget_violation == 0.0
    @test amplitude_projection.dissipative[(x1, x1)] ≈ amplitude_rate / 4 atol=2e-7
    @test amplitude_projection.dissipative[(y1, y1)] ≈ amplitude_rate / 4 atol=2e-7
    @test amplitude_projection.dissipative[(x1, y1)] ≈ -im * amplitude_rate / 4 atol=2e-7
    @test amplitude_projection.dissipative[(y1, x1)] ≈ im * amplitude_rate / 4 atol=2e-7
    @test amplitude_projection.chi[(z1, identity_word)] ≈ amplitude_rate / 4 atol=2e-7
    @test amplitude_projection.chi[(identity_word, z1)] ≈ amplitude_rate / 4 atol=2e-7
    @test amplitude_projection.chi_identity_identity ≈ -amplitude_rate / 2 atol=2e-7
    @test max_locality(amplitude_projection.model) <= 1

    first_stage_only = project_to_valid_lindbladian(
        synthetic_result(1, 1, amplitude_G);
        active_regions = [[1]],
        solver_tolerance = 1e-8,
        rank_tolerance = 1e-8,
        refine = false,
    )
    @test first_stage_only.refinement_termination_status == "NOT_RUN"
    @test first_stage_only.refinement_primal_status == "NO_SOLUTION"
    @test !first_stage_only.refinement_used
    @test first_stage_only.minimum_projected_block_eigenvalue >= -1e-12

    reconstructed_G = dissipative_from_model(amplitude_projection.model)
    @test maximum(
        abs(get(reconstructed_G, pair, 0.0 + 0.0im) - value) for
        (pair, value) in amplitude_projection.dissipative
    ) < 2e-7

    function one_qubit_matrix(word)
        isempty(word.sites) && return I2
        axis = only(word.axes)
        return axis == X_AXIS ? X2 : axis == Y_AXIS ? Y2 : Z2
    end
    function projected_ptm_entry(output, input)
        value = sum(
            coefficient * tr(
                one_qubit_matrix(output) *
                one_qubit_matrix(left) *
                one_qubit_matrix(input) *
                one_qubit_matrix(right),
            ) / 2 for ((left, right), coefficient) in amplitude_projection.chi
        )
        @test abs(imag(value)) < 2e-12
        return real(value)
    end
    @test projected_ptm_entry(z1, identity_word) ≈ amplitude_rate atol=3e-7
    @test projected_ptm_entry(x1, x1) ≈ -amplitude_rate / 2 atol=3e-7
    @test projected_ptm_entry(y1, y1) ≈ -amplitude_rate / 2 atol=3e-7
    @test projected_ptm_entry(z1, z1) ≈ -amplitude_rate atol=3e-7
    @test all(
        abs(projected_ptm_entry(identity_word, input)) < 3e-12 for
        input in local_pauli_basis([1]; include_identity = true)
    )

    # A global eigenvalue clip couples A and C through B and creates a
    # forbidden three-site entry.  The local-block cone cannot do so.
    a = PauliWord([1, 2], "XX")
    b = PauliWord([2], "X")
    c = PauliWord([2, 3], "XX")
    chain_matrix = ComplexF64[0 1 0; 1 0 1; 0 1 0]
    chain_eigen = eigen(Hermitian(chain_matrix))
    global_positive_part =
        chain_eigen.vectors * Diagonal(max.(chain_eigen.values, 0.0)) * chain_eigen.vectors'
    @test abs(global_positive_part[1, 3]) > 0.3
    chain_G = Dict{PauliPair,ComplexF64}((a, b) => 1.0, (b, a) => 1.0, (b, c) => 1.0, (c, b) => 1.0)
    local_projection = project_to_valid_lindbladian(
        synthetic_result(3, 2, chain_G);
        active_regions = [[1, 2], [2, 3]],
        solver_tolerance = 2e-8,
        rank_tolerance = 1e-7,
    )
    @test local_projection.objective_value ≈ 2 - sqrt(2) atol=5e-5
    @test !haskey(local_projection.dissipative, (a, c))
    @test max_locality(local_projection.model) <= 2
    @test all(
        minimum(eigvals(Hermitian(block))) >= -2e-12 for
        block in values(local_projection.local_blocks)
    )
    @test local_projection.trace_preservation_residual < 2e-10

    # Aggregate coordinates, rather than overlapping block allocations, are
    # identifiable.  The sum of all blocks containing X1 must equal one.
    overlap_projection = project_to_valid_lindbladian(
        synthetic_result(2, 2, Dict{PauliPair,ComplexF64}((x1, x1) => 1.0));
        solver_tolerance = 2e-8,
        rank_tolerance = 1e-7,
    )
    @test Set(keys(overlap_projection.local_blocks)) == Set([(1,), (2,), (1, 2)])
    x1_mass = 0.0
    for (region, block) in overlap_projection.local_blocks
        x1 in local_pauli_basis(collect(region)) || continue
        index = findfirst(==(x1), local_pauli_basis(collect(region)))
        x1_mass += real(block[index, index])
    end
    @test overlap_projection.dissipative[(x1, x1)] ≈ 1.0 atol=5e-6
    @test x1_mass ≈ 1.0 atol=5e-6
    @test overlap_projection.chi_identity_identity ≈ -1.0 atol=5e-6
    @test overlap_projection.trace_preservation_residual < 2e-10

    budget_projection = project_to_valid_lindbladian(
        synthetic_result(1, 1, amplitude_G);
        active_regions = [[1]],
        trace_budget = amplitude_rate / 4,
        solver_tolerance = 2e-8,
        rank_tolerance = 1e-7,
    )
    @test budget_projection.total_block_trace <= amplitude_rate / 4 + 2e-12
    @test budget_projection.objective_value > 0.02
    @test budget_projection.minimum_projected_block_eigenvalue >= -1e-12
    @test budget_projection.trace_preservation_residual < 2e-12

    @test_throws ArgumentError project_to_valid_lindbladian(
        synthetic_result(1, 1, amplitude_G);
        solver_tolerance = Inf,
    )
    @test_throws ArgumentError project_to_valid_lindbladian(
        synthetic_result(1, 1, amplitude_G);
        rank_tolerance = -1,
    )
    @test_throws ArgumentError project_to_valid_lindbladian(
        synthetic_result(1, 1, amplitude_G);
        active_regions = Vector{Int}[],
    )
end

# ---------------------------------------------------------------------------
# Local operator input conventions
# ---------------------------------------------------------------------------
@testset "Local operator model" begin
    word = PauliWord([1, 3, 5], "XIY")
    @test word.sites == (1, 5)
    @test word.axes == (X_AXIS, Y_AXIS)
    dictionary = Dict(word => 1)
    @test dictionary[PauliWord([1, 3, 5], "XIY")] == 1
    @test PauliWord("III") == PauliWord()
    @test PauliWord((1, 3), (X_AXIS, Z_AXIS)) == PauliWord([1, 3], "XZ")
    @test PauliLocalOperator(PauliTerm(1.0, PauliWord("X"))).region == [1]
    @test_throws ArgumentError PauliWord([2, 1], "XX")
    @test_throws DimensionMismatch PauliWord([1, 2], "X")

    local_matrix = 0.3kron(I2, I2) + 0.7kron(X2, Z2) - 0.2kron(Y2, I2)
    dense_operator = DenseLocalOperator([1, 4], local_matrix)
    expansion = LL._operator_terms(dense_operator; atol = 1e-13)
    @test matrix_from_terms([1, 4], expansion) ≈ local_matrix atol=1e-12

    nonhermitian = DenseLocalOperator([1], ComplexF64[0 1; 0 0])
    @test_throws ArgumentError LocalLindbladian(1; hamiltonian = [nonhermitian])
    @test_throws MethodError LocalLindbladian(0, AbstractLocalOperator[], LocalJump[])
    @test_throws ArgumentError LocalLindbladian(1; hermiticity_tolerance = Inf)

    almost_hermitian = PauliLocalOperator([1], [PauliTerm(1.0 + 5e-13im, PauliWord("Z"))])
    canonical_model =
        LocalLindbladian(1; hamiltonian = [almost_hermitian], hermiticity_tolerance = 1e-12)
    @test canonical_model.hamiltonian[1].terms[1].coefficient == 1.0 + 0.0im

    hamiltonian = PauliLocalOperator([1, 4], [PauliTerm(0.2, PauliWord([1, 4], "XZ"))])
    jump =
        LocalJump(PauliLocalOperator([2, 4], [PauliTerm(0.5, PauliWord([2, 4], "XX"))]); rate = 0.6)
    model = LocalLindbladian(4; hamiltonian = [hamiltonian], jumps = [jump])
    @test max_locality(model) == 2
    @test model.jumps[1].id == 1
    @test_throws ArgumentError LocalLindbladian(3; hamiltonian = [hamiltonian])

    jump_with_id = LocalJump(jump.operator; id = 2)
    automatically_numbered = LocalJump(jump.operator)
    numbered_model = LocalLindbladian(4; jumps = [jump_with_id, automatically_numbered])
    @test [entry.id for entry in numbered_model.jumps] == UInt32[2, 1]
end

# ---------------------------------------------------------------------------
# Local PSD-block representation
# ---------------------------------------------------------------------------
@testset "Local Kossakowski blocks" begin
    region = [1, 3]
    basis_words = local_pauli_basis(region)
    coefficients = zeros(ComplexF64, length(basis_words))
    coefficients[1] = 0.2 + 0.1im
    coefficients[6] = -0.4im
    coefficients[end] = 0.3
    kossakowski = coefficients * coefficients'
    jumps = jumps_from_kossakowski(region, kossakowski; atol = 1e-13)

    reconstructed = zeros(ComplexF64, size(kossakowski))
    word_to_index = Dict(word => index for (index, word) in enumerate(basis_words))
    for jump in jumps
        vector = zeros(ComplexF64, length(basis_words))
        for term in jump.operator.terms
            vector[word_to_index[term.word]] += term.coefficient
        end
        reconstructed .+= vector * vector'
    end
    @test reconstructed ≈ kossakowski atol=1e-12
    @test_throws ArgumentError jumps_from_kossakowski(region, -Matrix{ComplexF64}(I, 15, 15))
    @test_throws ArgumentError jumps_from_kossakowski(region, kossakowski; atol = Inf)
end

# ---------------------------------------------------------------------------
# Trajectory backend and analytic dynamical references
# ---------------------------------------------------------------------------
@testset "QuantumOptics backend and general graph terms" begin
    backend = QuantumOpticsBackend(reltol = 1e-9, abstol = 1e-11)
    @test_throws ArgumentError QuantumOpticsBackend(reltol = Inf)
    @test_throws ArgumentError QuantumOpticsBackend(abstol = Inf)
    @test_throws ArgumentError QuantumOpticsBackend(expansion_tolerance = Inf)

    identity_model = LocalLindbladian(2)
    compiled_identity = compile_model(identity_model, backend)
    product_state = prepare_input_state(compiled_identity, [Z_AXIS, Z_AXIS], Int8[1, -1])
    @test argmax(abs2.(product_state.data)) == 3
    @test measure_pauli_product(compiled_identity, product_state, [Z_AXIS, Z_AXIS], 17) ==
          Int8[1, -1]
    for eigenvalue in Int8[-1, 1]
        y_state = prepare_input_state(compiled_identity, [Y_AXIS, Z_AXIS], Int8[eigenvalue, 1])
        @test measure_pauli_product(compiled_identity, y_state, [Y_AXIS, Z_AXIS], 23) ==
              Int8[eigenvalue, 1]
    end

    identity_hamiltonian = PauliLocalOperator([1], [PauliTerm(0.25, PauliWord())])
    compiled_global_phase =
        compile_model(LocalLindbladian(2; hamiltonian = [identity_hamiltonian]), backend)
    phase_state = simulate_trajectory(compiled_global_phase, product_state, 0.3, 18, backend)
    @test abs(dot(product_state.data, phase_state.data)) ≈ 1.0 atol=1e-10

    coupling = 0.43
    time = 0.7
    noncontiguous_hamiltonian = DenseLocalOperator([1, 3], coupling .* kron(X2, X2))
    unitary_model = LocalLindbladian(3; hamiltonian = [noncontiguous_hamiltonian])
    compiled_unitary = compile_model(unitary_model, backend)
    zero_state = prepare_input_state(compiled_unitary, fill(Z_AXIS, 3), fill(Int8(1), 3))
    final_state = simulate_trajectory(compiled_unitary, zero_state, time, 19, backend)
    probabilities = abs2.(final_state.data)
    @test probabilities[1] ≈ cos(coupling * time)^2 atol=2e-7
    # In QuantumOptics' storage, subsystem 1 is the fastest tensor index.
    @test probabilities[6] ≈ sin(coupling * time)^2 atol=2e-7
    @test sum(probabilities[[2, 3, 4, 5, 7, 8]]) < 1e-12

    asymmetric_model = LocalLindbladian(3; hamiltonian = [DenseLocalOperator([1, 3], kron(X2, Z2))])
    compiled_asymmetric = compile_model(asymmetric_model, backend)
    zero_one_state = prepare_input_state(compiled_asymmetric, fill(Z_AXIS, 3), Int8[1, 1, -1])
    acted_state = compiled_asymmetric.hamiltonian * zero_one_state
    @test acted_state.data[6] ≈ -1.0 + 0.0im atol=1e-12
    @test sum(abs2, acted_state.data) ≈ 1.0 atol=1e-12

    # A genuinely correlated two-body jump sigma_minus(1) sigma_minus(3).
    correlated_lowering = PauliLocalOperator(
        [1, 3],
        [
            PauliTerm(0.25, PauliWord([1, 3], "XX")),
            PauliTerm(0.25im, PauliWord([1, 3], "XY")),
            PauliTerm(0.25im, PauliWord([1, 3], "YX")),
            PauliTerm(-0.25, PauliWord([1, 3], "YY")),
        ],
    )
    decay_rate = 0.8
    decay_time = 0.65
    decay_model = LocalLindbladian(3; jumps = [LocalJump(correlated_lowering; rate = decay_rate)])
    compiled_decay = compile_model(decay_model, backend)
    excited_pair = prepare_input_state(compiled_decay, fill(Z_AXIS, 3), Int8[-1, 1, -1])
    scaled_state = 2.0 * excited_pair
    @test simulate_trajectory(compiled_decay, scaled_state, decay_time, 81, backend) ≈
          simulate_trajectory(compiled_decay, excited_pair, decay_time, 81, backend)
    @test_throws ArgumentError simulate_trajectory(
        compiled_decay,
        0.0 * excited_pair,
        decay_time,
        82,
        backend,
    )
    survived = 0
    trajectories = 400
    for seed = 1:trajectories
        state = simulate_trajectory(compiled_decay, excited_pair, decay_time, seed, backend)
        survived += abs2(state.data[6]) > 0.5
    end
    @test survived / trajectories ≈ exp(-decay_rate * decay_time) atol=0.09

    # Precompiling H_eff must preserve the same event-driven unraveling for a
    # fixed seed, including a complex jump and a correlated two-body channel.
    x1 = PauliWord([1], "X")
    y1 = PauliWord([1], "Y")
    z12 = PauliWord([1, 2], "ZZ")
    effective_model = LocalLindbladian(
        2;
        hamiltonian = [PauliLocalOperator([1], [PauliTerm(0.2, x1)])],
        jumps = [
            LocalJump(
                PauliLocalOperator([1], [PauliTerm(0.5, x1), PauliTerm(0.5im, y1)]);
                rate = 0.4,
                id = 1,
            ),
            LocalJump(PauliLocalOperator([1, 2], [PauliTerm(1.0, z12)]); rate = 0.15, id = 2),
        ],
    )
    direct_backend = QuantumOpticsBackend(reltol = 1e-10, abstol = 1e-12)
    effective_backend = QuantumOpticsBackend(
        reltol = 1e-10,
        abstol = 1e-12,
        precompute_effective_hamiltonian = true,
    )
    direct_compiled = compile_model(effective_model, direct_backend)
    effective_compiled = compile_model(effective_model, effective_backend)
    direct_initial = prepare_input_state(direct_compiled, [X_AXIS, Y_AXIS], Int8[1, -1])
    effective_initial = prepare_input_state(effective_compiled, [X_AXIS, Y_AXIS], Int8[1, -1])
    for seed = 1:20
        direct = simulate_trajectory(direct_compiled, direct_initial, 0.2, seed, direct_backend)
        effective =
            simulate_trajectory(effective_compiled, effective_initial, 0.2, seed, effective_backend)
        @test abs(dot(direct.data, effective.data))^2 ≈ 1.0 atol=2e-11
    end
    @test_throws ArgumentError simulate_trajectory(
        effective_compiled,
        effective_initial,
        0.2,
        1,
        direct_backend,
    )
end

# ---------------------------------------------------------------------------
# Exact identity-channel reference for shadow estimators
# ---------------------------------------------------------------------------
function exact_identity_shadow_overlap(output_word, input_word)
    axes = (X_AXIS, Y_AXIS, Z_AXIS)
    expectation = 0.0
    shot_id = UInt64(0)
    for input_axis in axes, input_sign in Int8[-1, 1], output_axis in axes, outcome in Int8[-1, 1]
        shot_id += 1
        overlap = input_axis == output_axis ? Float64(input_sign * outcome) : 0.0
        born_probability = (1 + overlap) / 2
        setting_probability = 1 / 18 # input axis/sign and output axis
        record = ProcessShadowRecord(
            shot_id,
            1,
            0.0,
            [input_axis],
            [input_sign],
            [output_axis],
            [outcome],
            UInt64(0),
            UInt64(0),
            LL.SHOT_OK,
        )
        expectation +=
            setting_probability * born_probability * shadow_value(record, output_word, input_word)
    end
    return expectation
end

# ---------------------------------------------------------------------------
# Shadow normalization and overlap estimation
# ---------------------------------------------------------------------------
@testset "Process-shadow normalization and estimators" begin
    @test_throws ArgumentError ProcessShadowProtocol(UnsupportedTestEnsemble(), UniformPauli3())
    words = [PauliWord(), PauliWord("X"), PauliWord("Y"), PauliWord("Z")]
    for (output_index, output_word) in enumerate(words),
        (input_index, input_word) in enumerate(words)

        target = output_index == input_index ? 1.0 : 0.0
        @test exact_identity_shadow_overlap(output_word, input_word) ≈ target atol=1e-14
    end

    identity_model = LocalLindbladian(1)
    identity_data = simulate_process_shadows(
        identity_model,
        [0.0];
        shots_per_time = 2_500,
        seed = 0x1234,
        threaded = false,
    )
    @test identity_data.model.nqubits == 1
    @test identity_data.backend_package_versions.QuantumOptics == Base.pkgversion(QuantumOptics)
    @test estimate_overlap(identity_data, 1, PauliWord(), PauliWord()) == 1.0
    @test estimate_overlap(identity_data, 1, PauliWord("Y"), PauliWord("Y")) ≈ 1.0 atol=0.18
    @test estimate_overlap(identity_data, 1, PauliWord("X"), PauliWord("Z")) ≈ 0.0 atol=0.18
    @test estimate_overlap(identity_data, 1, PauliWord("Y"), PauliWord("Y"); groups = 5) ≈ 1.0 atol=0.25
    bulk_traces = estimate_ptm_time_traces(
        identity_data,
        1;
        groups = 5,
        exact_zero = false,
        trace_preservation = false,
        threaded = false,
    )
    threaded_bulk = estimate_ptm_time_traces(
        identity_data,
        1;
        groups = 5,
        exact_zero = false,
        trace_preservation = false,
        threaded = true,
    )
    for pair in local_ptm_pairs(1, 1)
        scalar = estimate_overlap(identity_data, 1, pair...; groups = 5)
        @test bulk_traces.values[bulk_traces.pair_index[pair], 1] == scalar
        @test threaded_bulk.values[threaded_bulk.pair_index[pair], 1] == scalar
    end
    sparse_pairs = PauliPair[
        (PauliWord(), PauliWord()),
        (PauliWord("Y"), PauliWord("Y")),
        (PauliWord("X"), PauliWord("Z")),
    ]
    sparse_plan = ptm_query_plan(1, 1, sparse_pairs)
    sparse_traces = estimate_ptm_time_traces(
        identity_data,
        sparse_plan;
        groups = 5,
        exact_zero = false,
        trace_preservation = false,
        threaded = false,
    )
    for pair in sparse_pairs
        @test sparse_traces.values[sparse_traces.pair_index[pair], 1] ==
              estimate_overlap(identity_data, 1, pair...; groups = 5)
    end

    sparse_zero_design = ProcessShadowDesign([0.0, 0.1], [1, 3])
    sparse_zero_data = simulate_process_shadows(
        identity_model,
        sparse_zero_design;
        seed = 0x7788,
        threaded = false,
    )
    @test estimate_ptm_time_traces(
        sparse_zero_data,
        1;
        groups = 3,
        exact_zero = true,
        threaded = false,
    ).values[
        :,
        1,
    ] == [pair[1] == pair[2] ? 1.0 : 0.0 for pair in local_ptm_pairs(1, 1)]
    @test_throws ArgumentError estimate_ptm_time_traces(
        sparse_zero_data,
        1;
        groups = 3,
        exact_zero = false,
        threaded = false,
    )

    two_time_data = simulate_process_shadows(
        identity_model,
        [0.0, 0.1];
        shots_per_time = 2,
        seed = 9,
        threaded = false,
    )
    @test_throws ArgumentError estimate_overlap(
        two_time_data.records,
        PauliWord("X"),
        PauliWord("X"),
    )

    # One-qubit amplitude damping: E(Z)=eta Z and E(I)=I+(1-eta)Z.
    lowering =
        PauliLocalOperator([1], [PauliTerm(0.5, PauliWord("X")), PauliTerm(0.5im, PauliWord("Y"))])
    rate = 0.7
    time = 0.6
    damping_model = LocalLindbladian(1; jumps = [LocalJump(lowering; rate = rate)])
    damping_data = simulate_process_shadows(
        damping_model,
        [time];
        shots_per_time = 3_500,
        seed = 0x55aa,
        threaded = false,
        backend = QuantumOpticsBackend(reltol = 2e-8, abstol = 2e-10),
    )
    eta = exp(-rate * time)
    @test estimate_overlap(damping_data, 1, PauliWord("Z"), PauliWord("Z")) ≈ eta atol=0.13
    @test estimate_overlap(damping_data, 1, PauliWord("Z"), PauliWord()) ≈ 1 - eta atol=0.10
end

# ---------------------------------------------------------------------------
# Deterministic shot design and threaded reproducibility
# ---------------------------------------------------------------------------
@testset "Shot design is deterministic" begin
    @test_throws ArgumentError ProcessShadowDesign(Float64[], Int[])
    @test_throws DimensionMismatch ProcessShadowDesign([0.0], [1, 2])
    @test_throws ArgumentError ProcessShadowDesign([NaN], [1])
    @test_throws ArgumentError ProcessShadowDesign([0.0], -1)
    mutable_times = [0.0]
    mutable_counts = [1]
    copied_design = ProcessShadowDesign(mutable_times, mutable_counts)
    mutable_times[1] = 0.4
    mutable_counts[1] = 2
    @test copied_design.times == [0.0]
    @test copied_design.shots_per_time == [1]

    design = ProcessShadowDesign([0.0, 0.2], [3, 2])
    first_draw = draw_shot_specs(design, 3; seed = 123)
    second_draw = draw_shot_specs(design, 3; seed = 123)
    @test length(first_draw) == 5
    for (left, right) in zip(first_draw, second_draw)
        @test left.shot_id == right.shot_id
        @test left.time_id == right.time_id
        @test left.input_axes == right.input_axes
        @test left.input_eigenvalues == right.input_eigenvalues
        @test left.output_axes == right.output_axes
        @test left.trajectory_seed == right.trajectory_seed
        @test left.measurement_seed == right.measurement_seed
    end

    records = simulate_process_shadows(LocalLindbladian(3), first_draw; threaded = false)
    @test [record.shot_id for record in records] == UInt64[
        shot_id(ShotKey(1, 1, 1)),
        shot_id(ShotKey(1, 1, 2)),
        shot_id(ShotKey(1, 1, 3)),
        shot_id(ShotKey(1, 2, 1)),
        shot_id(ShotKey(1, 2, 2)),
    ]

    boundary_key = ShotKey(65_536, 65_536, typemax(UInt32))
    @test shot_key(shot_id(boundary_key)) == boundary_key
    @test shot_key(shot_id(ShotKey(1, 1, 1))) == ShotKey(1, 1, 1)
    @test_throws ArgumentError ShotKey(0, 1, 1)
    @test_throws ArgumentError ShotKey(1, 0, 1)
    @test_throws ArgumentError ShotKey(1, 1, 0)
    @test_throws ArgumentError shot_key(UInt64(0))

    # The time-2 settings do not move when the allocation at time 1 changes,
    # and arbitrary subset chunks reproduce a monolithic draw exactly.
    enlarged = ProcessShadowDesign([0.0, 0.2], [11, 2])
    enlarged_time_two = draw_shot_specs(enlarged, 3, 2, 1:2; seed = 123, replicate = 1)
    @test enlarged_time_two == first_draw[4:5]
    chunked = vcat(
        draw_shot_specs(design, 3, 1, 1:2; seed = 123),
        draw_shot_specs(design, 3, 1, 3:3; seed = 123),
        draw_shot_specs(design, 3, 2, 1:2; seed = 123),
    )
    @test chunked == first_draw

    duplicate = [records[1], records[1]]
    @test_throws ArgumentError estimate_overlap(duplicate, PauliWord(), PauliWord())
    different_time = ProcessShadowRecord(
        UInt64(99),
        records[1].time_id,
        0.7,
        records[1].input_axes,
        records[1].input_eigenvalues,
        records[1].output_axes,
        records[1].outcomes,
        records[1].trajectory_seed,
        records[1].measurement_seed,
        SHOT_OK,
    )
    @test_throws ArgumentError estimate_overlap(
        [records[1], different_time],
        PauliWord(),
        PauliWord(),
    )
end

# ---------------------------------------------------------------------------
# Resumable chunks, integrity failures, and streaming accumulation
# ---------------------------------------------------------------------------
@testset "Durable production chunks and streaming accumulation" begin
    x1 = PauliWord([1], "X")
    pauli_h = PauliLocalOperator([1], [PauliTerm(0.2, x1)])
    dense_h = DenseLocalOperator([1], 0.1 .* Z2)
    jump = LocalJump(
        PauliLocalOperator([1], [PauliTerm(1.0, PauliWord([1], "Z"))]);
        rate = 0.3,
        id = 7,
    )
    model = LocalLindbladian(1; hamiltonian = [pauli_h, dense_h], jumps = [jump])
    ordered_jumps = [
        LocalJump(
            PauliLocalOperator([1], [PauliTerm(1.0, PauliWord([1], "X"))]);
            rate = 0.2,
            id = 1,
        ),
        LocalJump(
            PauliLocalOperator([1], [PauliTerm(1.0, PauliWord([1], "Z"))]);
            rate = 0.3,
            id = 2,
        ),
    ]
    @test model_fingerprint(LocalLindbladian(1; jumps = ordered_jumps)) !=
          model_fingerprint(LocalLindbladian(1; jumps = reverse(ordered_jumps)))
    ordered_terms = [
        PauliTerm(0.1, PauliWord([1], "X")),
        PauliTerm(0.2, PauliWord([1], "Y")),
        PauliTerm(0.3, PauliWord([1], "Z")),
    ]
    @test model_fingerprint(
        LocalLindbladian(1; hamiltonian = [PauliLocalOperator([1], ordered_terms)]),
    ) != model_fingerprint(
        LocalLindbladian(1; hamiltonian = [PauliLocalOperator([1], reverse(ordered_terms))]),
    )
    design = ProcessShadowDesign([0.0], [7])
    backend = QuantumOpticsBackend(reltol = 3e-8, abstol = 4e-10)
    manifest = create_run_manifest(
        model,
        design;
        locality = 1,
        root_seed = 0x1234,
        replicates = 1:2,
        chunk_size = 3,
        backend = backend,
        command = ["production-test"],
    )
    @test manifest.process_schema_version == PROCESS_SHADOW_SCHEMA_VERSION
    @test manifest.rng_version == PROCESS_SHADOW_RNG_VERSION
    @test manifest.backend_options["precompute_effective_hamiltonian"] == "false"
    effective_manifest = create_run_manifest(
        model,
        design;
        locality = 1,
        root_seed = 0x1234,
        replicates = 1:2,
        chunk_size = 3,
        backend = QuantumOpticsBackend(
            reltol = 3e-8,
            abstol = 4e-10,
            precompute_effective_hamiltonian = true,
        ),
        command = ["production-test"],
    )
    @test effective_manifest.backend_options["precompute_effective_hamiltonian"] == "true"
    @test effective_manifest.config_hash != manifest.config_hash
    @test LL.model_fingerprint(
        LL.model_from_manifest(manifest);
        expansion_tolerance = backend.expansion_tolerance,
    ) == manifest.model_hash

    mktempdir() do directory
        manifest_path = joinpath(directory, "manifest.toml")
        write_run_manifest(manifest_path, manifest)
        loaded_manifest = read_run_manifest(manifest_path)
        @test loaded_manifest.config_hash == manifest.config_hash
        @test loaded_manifest.run_id == manifest.run_id
        @test LL.model_fingerprint(
            LL.model_from_manifest(loaded_manifest);
            expansion_tolerance = backend.expansion_tolerance,
        ) == manifest.model_hash

        first_run = run_shadow_shard(
            model,
            manifest,
            directory;
            backend = backend,
            replicates = [1],
            threaded = false,
        )
        @test length(first_run.completed) == 3
        @test isempty(first_run.skipped)
        @test verify_run_chunks(directory, manifest; replicates = [1]).ready
        @test !verify_run_chunks(directory, manifest).ready

        second_run = run_shadow_shard(
            model,
            manifest,
            directory;
            backend = backend,
            replicates = [1],
            threaded = false,
        )
        @test isempty(second_run.completed)
        @test length(second_run.skipped) == 3

        chunk_records = ProcessShadowRecord[]
        for indices in expected_chunk_ranges(manifest, 1)
            path = chunk_path(directory, manifest, 1, 1, indices)
            chunk = read_shadow_chunk(path; manifest = manifest)
            append!(chunk_records, chunk.records)
            @test all(isempty, chunk.errors)
        end
        monolithic = simulate_process_shadows(
            model,
            design;
            backend = backend,
            seed = manifest.root_seed,
            replicate = 1,
            threaded = false,
        )
        @test chunk_records == monolithic.records
        plan = ptm_query_plan(1, 1)

        # A checksum-valid chunk is still invalid if it is copied under a
        # different expected range. Verification and accumulation bind the
        # descriptor to the logical pathname rather than trusting file names.
        ranges = expected_chunk_ranges(manifest, 1)
        first_path = chunk_path(directory, manifest, 1, 1, ranges[1])
        second_path = chunk_path(directory, manifest, 1, 1, ranges[2])
        cp(first_path, second_path; force = true)
        cp(string(first_path, ".sha256"), string(second_path, ".sha256"); force = true)
        @test !verify_run_chunks(directory, manifest; replicates = [1]).ready
        @test_throws ArgumentError accumulate_run_chunks(
            directory,
            manifest,
            plan;
            replicates = [1],
            groups = 1,
            exact_zero = false,
            trace_preservation = false,
        )
        repaired_range = run_shadow_shard(
            model,
            manifest,
            directory;
            backend = backend,
            replicates = [1],
            time_ids = [1],
            chunk_indices = [2],
            threaded = false,
        )
        @test length(repaired_range.completed) == 1
        @test verify_run_chunks(directory, manifest; replicates = [1]).ready

        # Corrupting either the file or checksum fails closed; rerunning the
        # shard recomputes exactly the same logical range.
        damaged_path =
            chunk_path(directory, manifest, 1, 1, first(expected_chunk_ranges(manifest, 1)))
        open(string(damaged_path, ".sha256"), "w") do io
            println(io, repeat("0", 64))
        end
        @test !shadow_chunk_complete(damaged_path, manifest)
        repaired = run_shadow_shard(
            model,
            manifest,
            directory;
            backend = backend,
            replicates = [1],
            time_ids = [1],
            chunk_indices = [1],
            threaded = false,
        )
        @test length(repaired.completed) == 1
        @test shadow_chunk_complete(damaged_path, manifest)

        accumulator = accumulate_run_chunks(
            directory,
            manifest,
            plan;
            replicates = [1],
            groups = 1,
            exact_zero = false,
            trace_preservation = false,
        )
        streamed = snapshot_ptm(accumulator).traces
        batch = estimate_ptm_time_traces(
            monolithic,
            plan;
            groups = 1,
            exact_zero = false,
            trace_preservation = false,
            threaded = false,
        )
        @test streamed.values == batch.values

        prefix_accumulator = PTMAccumulator(
            manifest,
            plan;
            groups = 1,
            exact_zero = false,
            trace_preservation = false,
        )
        extend_run_prefix!(
            prefix_accumulator,
            directory,
            manifest;
            replicate = 1,
            previous = 0,
            target = 3,
        )
        @test sum(prefix_accumulator.counts) == 3
        @test_throws ArgumentError extend_run_prefix!(
            prefix_accumulator,
            directory,
            manifest;
            replicate = 1,
            previous = 0,
            target = 3,
        )
        extend_run_prefix!(
            prefix_accumulator,
            directory,
            manifest;
            replicate = 1,
            previous = 3,
            target = 7,
        )
        @test validate_prefix_coverage(prefix_accumulator, manifest; replicate = 1, target = 7)
        @test_throws ArgumentError validate_prefix_coverage(
            prefix_accumulator,
            manifest;
            replicate = 2,
            target = 7,
        )
        @test prefix_accumulator.sums == accumulator.sums
        @test prefix_accumulator.counts == accumulator.counts
        coverage_probe = PTMAccumulator(
            manifest,
            plan;
            groups = 1,
            exact_zero = false,
            trace_preservation = false,
        )
        merge!(coverage_probe, accumulator)
        @test_throws ArgumentError merge!(coverage_probe, prefix_accumulator)

        checkpoint = joinpath(directory, "analysis", "ptm.h5")
        write_ptm_accumulator(checkpoint, accumulator)
        restored =
            read_ptm_accumulator(checkpoint, plan; expected_config_hash = manifest.config_hash)
        @test restored.sums == accumulator.sums
        @test restored.counts == accumulator.counts
        @test restored.completed_chunks == accumulator.completed_chunks

        run_shadow_shard(
            model,
            manifest,
            directory;
            backend = backend,
            replicates = [2],
            threaded = false,
        )
        second = accumulate_run_chunks(
            directory,
            manifest,
            plan;
            replicates = [2],
            groups = 1,
            exact_zero = false,
            trace_preservation = false,
        )
        merged_forward = PTMAccumulator(
            manifest,
            plan;
            groups = 1,
            exact_zero = false,
            trace_preservation = false,
        )
        merge!(merged_forward, accumulator)
        merge!(merged_forward, second)
        merged_reverse = PTMAccumulator(
            manifest,
            plan;
            groups = 1,
            exact_zero = false,
            trace_preservation = false,
        )
        merge!(merged_reverse, second)
        merge!(merged_reverse, accumulator)
        @test merged_forward.sums == merged_reverse.sums
        @test merged_forward.counts == merged_reverse.counts
        @test_throws ArgumentError merge!(merged_forward, accumulator)
    end

    effective_design = ProcessShadowDesign([0.03], [5])
    effective_backend =
        QuantumOpticsBackend(reltol = 3e-8, abstol = 4e-10, precompute_effective_hamiltonian = true)
    effective_run_manifest = create_run_manifest(
        model,
        effective_design;
        locality = 1,
        root_seed = 0x9911,
        replicates = 1:1,
        chunk_size = 2,
        backend = effective_backend,
        command = ["effective-production-test"],
    )
    mktempdir() do directory
        first = run_shadow_shard(
            model,
            effective_run_manifest,
            directory;
            backend = effective_backend,
            threaded = true,
        )
        @test length(first.completed) == 3
        @test verify_run_chunks(directory, effective_run_manifest).ready
        resumed = run_shadow_shard(
            model,
            effective_run_manifest,
            directory;
            backend = effective_backend,
            threaded = true,
        )
        @test isempty(resumed.completed)
        @test length(resumed.skipped) == 3
        records = ProcessShadowRecord[]
        for indices in expected_chunk_ranges(effective_run_manifest, 1)
            append!(
                records,
                read_shadow_chunk(
                    chunk_path(directory, effective_run_manifest, 1, 1, indices);
                    manifest = effective_run_manifest,
                ).records,
            )
        end
        monolithic = simulate_process_shadows(
            model,
            effective_design;
            backend = effective_backend,
            seed = effective_run_manifest.root_seed,
            replicate = 1,
            threaded = true,
        )
        @test records == monolithic.records
    end

    failure_manifest = create_run_manifest(
        LocalLindbladian(1),
        ProcessShadowDesign([0.0], [2]);
        locality = 1,
        root_seed = 9,
        replicates = 1:1,
        chunk_size = 2,
        backend = AlwaysFailBackend(),
        command = ["failure-test"],
    )
    mktempdir() do directory
        @test_throws ErrorException run_shadow_shard(
            LocalLindbladian(1),
            failure_manifest,
            directory;
            backend = AlwaysFailBackend(),
            threaded = false,
            max_retries = 1,
        )
        path = chunk_path(directory, failure_manifest, 1, 1, 1:2)
        failed = read_shadow_chunk(path; manifest = failure_manifest)
        @test all(record -> record.status == SHOT_FAILED, failed.records)
        @test all(error -> occursin("injected trajectory failure", error), failed.errors)
        @test !shadow_chunk_complete(path, failure_manifest)
    end
end

# ---------------------------------------------------------------------------
# Dense exact PTM reference helpers
# ---------------------------------------------------------------------------
function global_pauli_matrix(number_of_qubits, word)
    result = ones(ComplexF64, 1, 1)
    for site = 1:number_of_qubits
        position = findfirst(==(site), word.sites)
        factor = if isnothing(position)
            I2
        else
            axis = word.axes[position]
            axis == X_AXIS ? X2 : axis == Y_AXIS ? Y2 : Z2
        end
        result = kron(result, factor)
    end
    return result
end

function exact_ptm_from_chi(number_of_qubits, pairs, chi)
    matrices = Dict{PauliWord,Matrix{ComplexF64}}()
    function matrix(word)
        return get!(matrices, word) do
            global_pauli_matrix(number_of_qubits, word)
        end
    end
    result = Dict{PauliPair,Float64}()
    for (output_word, input_word) in pairs
        value = 0.0 + 0.0im
        for ((left_word, right_word), coefficient) in chi
            value +=
                coefficient * tr(
                    matrix(output_word) *
                    matrix(left_word) *
                    matrix(input_word) *
                    matrix(right_word),
                ) / 2^number_of_qubits
        end
        @test abs(imag(value)) < 1e-12
        result[(output_word, input_word)] = real(value)
    end
    return result
end

# ---------------------------------------------------------------------------
# Endpoint regression, Fierz inversion, and support recovery
# ---------------------------------------------------------------------------
@testset "Paper learning algebra" begin
    @test length(local_ptm_pairs(5, 2)) == 2_326
    @test generic_inversion_amplification(5, 2) == [13.0, 1.0]
    @test paper_time_horizon(2.0, 2) == 1 / 16
    @test_throws ArgumentError paper_polynomial_degree(2.0, 0, 0.1)
    times = chebyshev_lobatto_times(0.2, 6)
    @test first(times) == 0.0
    @test last(times) == 0.2

    # Shifted-Chebyshev endpoint differentiation, including its sign at x=-1.
    one_qubit_pairs = local_ptm_pairs(1, 1)
    trace_values = Matrix{Float64}(undef, length(one_qubit_pairs), length(times))
    true_derivatives = Dict{PauliPair,Float64}()
    for (position, pair) in enumerate(one_qubit_pairs)
        intercept = pair[1] == pair[2] ? 1.0 : 0.0
        slope = 0.025 * (position - 8)
        curvature = -0.03 * (position - 4)
        true_derivatives[pair] = slope
        trace_values[position, :] .= intercept .+ slope .* times .+ curvature .* times .^ 2
    end
    traces = PTMTimeTraces(1, 1, times, one_qubit_pairs, trace_values; trace_preservation = false)
    derivatives = estimate_ptm_derivatives(traces; degree = 2)
    @test maximum(abs(derivatives.values[pair] - value) for (pair, value) in true_derivatives) <
          2e-12
    unconstrained_derivatives =
        estimate_ptm_derivatives(traces; degree = 2, exact_intercept = false)
    @test maximum(
        abs(unconstrained_derivatives.values[pair] - value) for (pair, value) in true_derivatives
    ) < 2e-12

    # H = h X_1 and gamma D[Z_1 Z_2]. The two-body diagonal chi entry
    # contaminates each one-body Z,Z marginal and must be peeled off.
    h = 0.37
    gamma = 0.23
    identity_word = PauliWord()
    x1 = PauliWord([1], "X")
    z1 = PauliWord([1], "Z")
    z2 = PauliWord([2], "Z")
    zz = PauliWord([1, 2], "ZZ")
    exact_chi = Dict{PauliPair,ComplexF64}(
        (x1, identity_word) => -im * h,
        (identity_word, x1) => im * h,
        (zz, zz) => gamma,
        (identity_word, identity_word) => -gamma,
    )
    two_qubit_pairs = local_ptm_pairs(2, 2)
    exact_ptm = exact_ptm_from_chi(2, two_qubit_pairs, exact_chi)
    recovered = recover_lindbladian_coefficients(PTMDerivativeEstimate(2, 2, exact_ptm))
    @test recovered.hamiltonian[x1] ≈ h atol=2e-14
    @test recovered.dissipative[(zz, zz)] ≈ gamma atol=2e-14
    @test recovered.chi[(z1, z1)] ≈ 0.0 atol=2e-14
    @test recovered.chi[(z2, z2)] ≈ 0.0 atol=2e-14
    @test recovered.hermiticity_residual < 2e-14

    # A non-Hermitian collapse operator L=(X+iY)/2 produces a complex
    # Kossakowski matrix. This catches conjugation/order errors that a
    # Pauli-unitary dephaser cannot expose.
    amplitude_rate = 0.41
    y1 = PauliWord([1], "Y")
    amplitude_chi = Dict{PauliPair,ComplexF64}(
        (x1, x1) => amplitude_rate / 4,
        (x1, y1) => -im * amplitude_rate / 4,
        (y1, x1) => im * amplitude_rate / 4,
        (y1, y1) => amplitude_rate / 4,
        (z1, identity_word) => amplitude_rate / 4,
        (identity_word, z1) => amplitude_rate / 4,
        (identity_word, identity_word) => -amplitude_rate / 2,
    )
    amplitude_ptm = exact_ptm_from_chi(1, one_qubit_pairs, amplitude_chi)
    amplitude_recovered =
        recover_lindbladian_coefficients(PTMDerivativeEstimate(1, 1, amplitude_ptm))
    for pair in ((x1, x1), (x1, y1), (y1, x1), (y1, y1))
        @test amplitude_recovered.dissipative[pair] ≈ amplitude_chi[pair] atol=2e-14
    end
    @test amplitude_recovered.hamiltonian[z1] ≈ 0.0 atol=2e-14
    @test amplitude_recovered.hermiticity_residual < 2e-14

    amplitude_support =
        PauliPair[pair for pair in keys(amplitude_chi) if pair != (identity_word, identity_word)]
    amplitude_plan = supplied_support_plan(
        1,
        1,
        amplitude_support;
        support_origin = :analytic,
        selection_fingerprint = "amplitude-truth",
    )
    @test length(amplitude_plan.query_plan.pairs) == 8
    @test all(length(fibre.terms) == 4 for fibre in amplitude_plan.fibres)
    @test all(abs(term.weight) == 0.25 for fibre in amplitude_plan.fibres for term in fibre.terms)
    sparse_amplitude_ptm =
        Dict(pair => amplitude_ptm[pair] for pair in amplitude_plan.query_plan.pairs)
    supplied_amplitude = recover_supplied_support_coefficients(
        PTMDerivativeEstimate(1, 1, sparse_amplitude_ptm),
        amplitude_plan;
        ptm_error_bound = 1e-3,
        tail_bound = 0.0,
    )
    @test all(
        isapprox(supplied_amplitude.target_chi[pair], amplitude_chi[pair]; atol = 2e-14) for
        pair in amplitude_support
    )
    @test supplied_amplitude.propagated_uniform_bound ≈ 1e-3
    @test supplied_amplitude.coefficients.dissipative[(x1, y1)] ≈ -im * amplitude_rate / 4 atol=2e-14

    # The induced support graph need not be downward closed.  A requested
    # one-body fibre automatically pulls in its supplied two-body ancestor.
    extension_plan = supplied_support_plan(
        2,
        2,
        PauliPair[(z1, z1), (zz, zz)];
        targets = PauliPair[(z1, z1)],
        hermitian = :require,
    )
    @test Set(extension_plan.active_vertices) == Set([(z1, z1), (zz, zz)])
    @test extension_plan.diagonal_extension_degree == 1
    @test extension_plan.amplification == 3
    extension_sparse_ptm = Dict(pair => exact_ptm[pair] for pair in extension_plan.query_plan.pairs)
    extension_recovered = recover_supplied_support_coefficients(
        PTMDerivativeEstimate(2, 2, extension_sparse_ptm),
        extension_plan,
    )
    @test extension_recovered.target_chi[(z1, z1)] ≈ 0.0 atol=2e-14
    @test haskey(extension_recovered.active_chi, (zz, zz))

    ring_edges = [[1, 2], [2, 3], [3, 4], [4, 5], [1, 5]]
    ring_support = hypergraph_chi_support(5, 2, ring_edges)
    ring_plan = supplied_support_plan(5, 2, ring_support)
    @test length(ring_support) == 1_200
    @test length(ring_plan.query_plan.pairs) == 1_201
    @test ring_plan.diagonal_extension_degree == 6
    @test ring_plan.amplification == 43
    ring_h_words = PauliWord[PauliWord([site], "X") for site = 1:5]
    append!(ring_h_words, [PauliWord(edge, "ZZ") for edge in ring_edges])
    bond_words = [PauliWord(edge, "ZZ") for edge in ring_edges]
    bond_G = PauliPair[(word, word) for word in bond_words]
    exact_ring_support = chi_candidate_support(5, 2, ring_h_words, bond_G)
    exact_ring_plan = supplied_support_plan(5, 2, exact_ring_support)
    @test length(exact_ring_support) == 25
    @test length(exact_ring_plan.query_plan.pairs) == 161
    @test exact_ring_plan.diagonal_extension_degree == 2
    @test exact_ring_plan.amplification == 7
    damping_G = copy(bond_G)
    for site = 1:5
        x = PauliWord([site], "X")
        y = PauliWord([site], "Y")
        append!(damping_G, PauliPair[(x, x), (x, y), (y, x), (y, y)])
    end
    damped_support = chi_candidate_support(5, 2, ring_h_words, damping_G)
    damped_plan = supplied_support_plan(5, 2, damped_support)
    @test length(damped_support) == 55
    @test length(damped_plan.query_plan.pairs) == 181
    @test damped_plan.diagonal_extension_degree == 2
    @test damped_plan.amplification == 7
    full_support =
        PauliPair[pair for pair in local_ptm_pairs(2, 2) if pair != (identity_word, identity_word)]
    full_plan = supplied_support_plan(2, 2, full_support)
    @test full_plan.query_plan.pairs == ptm_query_plan(2, 2).pairs
    @test_throws ArgumentError supplied_support_plan(
        1,
        1,
        PauliPair[(x1, identity_word)];
        hermitian = :require,
    )
    completed_plan =
        supplied_support_plan(1, 1, PauliPair[(x1, identity_word)]; hermitian = :complete)
    @test length(completed_plan.candidate_support) == 2
    @test length(completed_plan.targets) == 2
    field_truth = 0.37
    field_chi = Dict{PauliPair,ComplexF64}(
        (x1, identity_word) => -im * field_truth,
        (identity_word, x1) => im * field_truth,
    )
    field_ptm = exact_ptm_from_chi(1, completed_plan.query_plan.pairs, field_chi)
    completed_recovery = recover_supplied_support_coefficients(
        PTMDerivativeEstimate(1, 1, field_ptm),
        completed_plan,
    )
    @test completed_recovery.coefficients.hamiltonian[x1] ≈ field_truth atol=2e-14

    # A three-body diagonal extension must be removed through both lower
    # levels of the descending recursion.
    three_body_rate = 0.19
    zzz = PauliWord([1, 2, 3], "ZZZ")
    zz12 = PauliWord([1, 2], "ZZ")
    three_body_chi = Dict{PauliPair,ComplexF64}(
        (zzz, zzz) => three_body_rate,
        (identity_word, identity_word) => -three_body_rate,
    )
    three_body_pairs = local_ptm_pairs(3, 3)
    three_body_ptm = exact_ptm_from_chi(3, three_body_pairs, three_body_chi)
    three_body_recovered =
        recover_lindbladian_coefficients(PTMDerivativeEstimate(3, 3, three_body_ptm))
    @test three_body_recovered.dissipative[(zzz, zzz)] ≈ three_body_rate atol=3e-14
    @test three_body_recovered.chi[(zz12, zz12)] ≈ 0.0 atol=3e-14
    @test three_body_recovered.chi[(z1, z1)] ≈ 0.0 atol=3e-14

    generic_support = threshold_structure(recovered, 0.1)
    @test Set(keys(generic_support)) == Set([(x1, identity_word), (identity_word, x1), (zz, zz)])

    structure = guarded_structure_learning(
        recovered.ptm,
        0.1;
        margin = 0.04,
        amplification_bound = 3.0,
        tail_bound = 0.0,
        ptm_error_bound = 0.0,
    )
    @test structure.assumptions_checked
    @test structure.ptm_error_bound == 0.0
    @test Set(keys(structure.accepted)) == Set(keys(generic_support))
    @test_throws ArgumentError guarded_structure_learning(
        recovered.ptm,
        0.1;
        margin = 0.04,
        amplification_bound = 1.0,
        tail_bound = 0.03,
        ptm_error_bound = 0.0,
    )
end
