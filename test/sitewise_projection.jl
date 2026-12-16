# Analytic checks for the paper's sitewise projection and constrained PTM fit.

@testset "Sitewise physical projection" begin
    function sitewise_test_result(
        n,
        k,
        hamiltonian,
        dissipative;
        ptm_values = Dict{PauliPair,Float64}(),
    )
        ptm = PTMDerivativeEstimate(n, k, ptm_values)
        return CoefficientLearningResult(
            n,
            k,
            ptm,
            Dict{PauliPair,ComplexF64}(),
            Dict{PauliPair,ComplexF64}(),
            Dict{PauliWord,Float64}(hamiltonian),
            Dict{PauliPair,ComplexF64}(dissipative),
            0.0,
        )
    end

    function sitewise_test_matrix(word, n)
        matrices = (ComplexF64[0 1; 1 0], ComplexF64[0 -im; im 0], ComplexF64[1 0; 0 -1])
        identity = Matrix{ComplexF64}(I, 2, 2)
        factors = [identity for _ = 1:n]
        for (site, axis) in zip(word.sites, word.axes)
            factors[site] = matrices[Int(axis)]
        end
        return reduce(kron, factors)
    end

    function sitewise_test_ptm(n, k, hamiltonian, dissipative)
        result = Dict{PauliPair,Float64}()
        for (output, input) in local_ptm_pairs(n, k)
            P, Q = sitewise_test_matrix(output, n), sitewise_test_matrix(input, n)
            evolved = zeros(ComplexF64, 2^n, 2^n)
            for (word, coefficient) in hamiltonian
                R = sitewise_test_matrix(word, n)
                evolved .+= -im * coefficient * (R * Q - Q * R)
            end
            for ((left, right), coefficient) in dissipative
                A, B = sitewise_test_matrix(left, n), sitewise_test_matrix(right, n)
                evolved .+= coefficient * (A * Q * B - (B * A * Q + Q * B * A) / 2)
            end
            result[(output, input)] = real(tr(P * evolved)) / 2^n
        end
        return result
    end

    empty_h = Dict{PauliWord,Float64}()
    empty_G = Dict{PauliPair,ComplexF64}()
    x1, y1, z1 = PauliWord([1], "X"), PauliWord([1], "Y"), PauliWord([1], "Z")
    x2, zz = PauliWord([2], "X"), PauliWord([1, 2], "ZZ")
    metric_h = Dict(x1 => 0.2, zz => 0.3)
    metric_G = Dict((x1, y1) => 0.1 + 0.2im, (y1, x1) => 0.1 - 0.2im)
    errors = sitewise_coefficient_errors(2, metric_h, metric_G, empty_h, empty_G)
    @test errors ≈ [1.0 + 2sqrt(0.05), 0.6]
    @test sitewise_coefficient_error(2, empty_h, empty_G, metric_h, metric_G) ≈ maximum(errors)
    @test_throws ArgumentError sitewise_coefficient_errors(1, metric_h, metric_G, empty_h, empty_G)

    # Compare the sparse prediction map with independent dense matrix products,
    # including complex off-diagonal damping and two-site Hamiltonian terms.
    damping = 0.4
    amplitude_G = Dict{PauliPair,ComplexF64}(
        (x1, x1) => damping / 4,
        (y1, y1) => damping / 4,
        (x1, y1) => -im * damping / 4,
        (y1, x1) => im * damping / 4,
    )
    dense_G = merge(amplitude_G, Dict((zz, zz) => 0.07 + 0.0im))
    dense_h = Dict(x1 => 0.13, zz => -0.21)
    exact = sitewise_test_ptm(2, 2, dense_h, dense_G)
    predictions = LearningLindbladian._local_ptm_predictions(
        PTMDerivativeEstimate(2, 2, exact),
        dense_h,
        dense_G,
    )
    @test maximum(abs(predictions[pair] - value) for (pair, value) in exact) < 2e-14

    @testset "Exact sparse PTM assembly" begin
        # Every ordered two-qubit dissipative basis term is checked separately.
        # A complex coefficient tests both real and imaginary Pauli phases,
        # without relying on Hermitian pairing to cancel a sign mistake.
        basis = local_pauli_basis([1, 2])
        for left in basis, right in basis
            coefficient = Dict((left, right) => 0.23 + 0.19im)
            reference = sitewise_test_ptm(2, 2, empty_h, coefficient)
            predicted = LearningLindbladian._local_ptm_predictions(
                PTMDerivativeEstimate(2, 2, reference),
                empty_h,
                coefficient,
            )
            @test all(isapprox(predicted[pair], value; atol = 2e-14) for (pair, value) in reference)
        end
        for word in basis
            coefficient = Dict(word => -0.37)
            reference = sitewise_test_ptm(2, 2, coefficient, empty_G)
            predicted = LearningLindbladian._local_ptm_predictions(
                PTMDerivativeEstimate(2, 2, reference),
                coefficient,
                empty_G,
            )
            @test all(isapprox(predicted[pair], value; atol = 2e-14) for (pair, value) in reference)
        end

        # Cancellation of a shared third-site factor must retain a nonunital
        # contribution even when the input is disjoint from both jump words.
        xz = PauliWord([1, 3], "XZ")
        yz = PauliWord([1, 3], "YZ")
        disjoint_G = Dict((xz, yz) => -0.1im, (yz, xz) => 0.1im)
        reference = sitewise_test_ptm(3, 2, dense_h, disjoint_G)
        queried = Dict(pair => value for (pair, value) in reference if pair[2] == x2)
        nonunital_pair = (PauliWord([1, 2], "ZX"), x2)
        @test abs(queried[nonunital_pair]) > 0.1
        predicted = LearningLindbladian._local_ptm_predictions(
            PTMDerivativeEstimate(3, 2, queried),
            dense_h,
            disjoint_G,
        )
        @test Set(keys(predicted)) == Set(keys(queried))
        @test all(isapprox(predicted[pair], value; atol = 2e-14) for (pair, value) in queried)

        # The same assembly must preserve the affine expressions used by the
        # secondary fit, including complex off-diagonal Kossakowski entries.
        symbolic_model = LearningLindbladian.JuMP.Model()
        hvariable = LearningLindbladian.JuMP.@variable(symbolic_model)
        real_variable = LearningLindbladian.JuMP.@variable(symbolic_model)
        imag_variable = LearningLindbladian.JuMP.@variable(symbolic_model)
        symbolic_h = Dict(zz => hvariable)
        symbolic_G = Dict(
            (x1, y1) => real_variable + im * imag_variable,
            (y1, x1) => real_variable - im * imag_variable,
            (zz, zz) => 2real_variable,
        )
        assignments = Dict(hvariable => -0.21, real_variable => 0.07, imag_variable => 0.11)
        reference = sitewise_test_ptm(
            2,
            2,
            Dict(zz => -0.21),
            Dict((x1, y1) => 0.07 + 0.11im, (y1, x1) => 0.07 - 0.11im, (zz, zz) => 0.14),
        )
        predicted = LearningLindbladian._local_ptm_predictions(
            PTMDerivativeEstimate(2, 2, reference),
            symbolic_h,
            symbolic_G,
        )
        evaluated = Dict(
            pair =>
                expression isa Number ? expression :
                LearningLindbladian.JuMP.value(variable -> assignments[variable], expression)
            for (pair, expression) in predicted
        )
        @test all(isapprox(evaluated[pair], value; atol = 2e-14) for (pair, value) in reference)

    end

    physical = project_to_local_lindbladian(
        sitewise_test_result(1, 1, Dict(z1 => 0.2), amplitude_G);
        alpha_bar = 1.0,
        solver_tolerance = 1e-9,
    )
    @test physical.sitewise_correction < 2e-7
    @test physical.hamiltonian[z1] == 0.2
    @test physical.minimum_projected_block_eigenvalue >= -2e-12
    @test physical.trace_preservation_residual < 2e-12
    @test physical.model_dissipative_reconstruction_residual < 2e-12
    @test physical.trace_budget_violation == 0.0
    @test !physical.refinement_used
    @test isnan(physical.weighted_ptm_residual)
    @test isnan(physical.candidate_correction)
    @test isnan(physical.candidate_ptm_residual)
    @test max_locality(physical.model) <= 1

    # The per-site budget is stronger than a shared global trace constraint.
    # The first site alone must remove at least 0.7 from its positive diagonal.
    capped = project_to_local_lindbladian(
        sitewise_test_result(2, 1, empty_h, Dict((x1, x1) => 1.0, (x2, x2) => 0.1));
        alpha_bar = 0.1,
        solver_tolerance = 1e-9,
    )
    @test capped.site_trace_budget ≈ 0.3
    @test all(capped.site_block_traces .<= capped.site_trace_budget + 2e-14)
    @test capped.sitewise_correction ≈ 0.7 atol=2e-7
    @test capped.trace_budget_violation <= 2e-14

    overlapping = project_to_local_lindbladian(
        sitewise_test_result(2, 2, dense_h, dense_G);
        alpha_bar = 0.1,
        solver_tolerance = 1e-8,
    )
    @test overlapping.sitewise_correction < 3e-6
    @test Set(keys(overlapping.local_blocks)) == Set([(1,), (2,), (1, 2)])
    @test overlapping.minimum_projected_block_eigenvalue >= -2e-12
    @test overlapping.model_dissipative_reconstruction_residual < 2e-11
    @test overlapping.site_block_traces[1] ≈
          real(tr(overlapping.local_blocks[(1,)])) + real(tr(overlapping.local_blocks[(1, 2)]))

    truth_h = Dict(z1 => 0.2)
    observed_ptm = sitewise_test_ptm(1, 1, truth_h, amplitude_G)
    perturbed_G = Dict((x1, x1) => -0.1 + 0.0im, (y1, y1) => 0.3 + 0.0im)
    perturbed = sitewise_test_result(1, 1, Dict(z1 => 0.27), perturbed_G; ptm_values = observed_ptm)
    refined = project_to_local_lindbladian(
        perturbed;
        alpha_bar = 1.0,
        refinement = :ptm,
        refinement_tolerance = 0.6,
        solver_tolerance = 1e-8,
    )
    @test refined.refinement_used
    @test refined.weighted_ptm_residual <= refined.first_stage_ptm_residual
    @test refined.weighted_ptm_residual < refined.first_stage_ptm_residual
    @test refined.candidate_correction ≈ refined.sitewise_correction
    @test refined.candidate_ptm_residual ≈ refined.weighted_ptm_residual
    @test refined.candidate_correction <= refined.first_stage_correction + 0.3 + 1e-6
    # The exact target lies outside the allowed primary ball: the secondary
    # optimization must trade fit error against that constraint, not ignore it.
    @test sitewise_coefficient_error(
        1,
        truth_h,
        amplitude_G,
        perturbed.hamiltonian,
        perturbed.dissipative,
    ) > refined.refinement_objective_limit
    @test refined.sitewise_correction <= refined.refinement_objective_limit
    @test refined.trace_budget_violation == 0.0
    @test refined.minimum_projected_block_eigenvalue >= -2e-12

    @test_throws ArgumentError project_to_local_lindbladian(perturbed; alpha_bar = 0.0)
    @test_throws ArgumentError project_to_local_lindbladian(
        perturbed;
        alpha_bar = 1.0,
        refinement = :unknown,
    )
    @test_throws ArgumentError project_to_local_lindbladian(
        perturbed;
        alpha_bar = 1.0,
        refinement_tolerance = -1.0,
    )
    @test_throws ArgumentError project_to_local_lindbladian(
        sitewise_test_result(1, 1, empty_h, amplitude_G);
        alpha_bar = 1.0,
        refinement = :ptm,
    )
    invalid = deepcopy(perturbed)
    invalid.ptm.values[(x1, x1)] = NaN
    @test_throws ArgumentError project_to_local_lindbladian(invalid; alpha_bar = 1.0)
    invalid = deepcopy(perturbed)
    invalid.ptm.values[(x2, x2)] = 0.0
    @test_throws ArgumentError project_to_local_lindbladian(invalid; alpha_bar = 1.0)
    invalid = sitewise_test_result(2, 1, empty_h, empty_G)
    invalid.ptm.values[(x1, x2)] = 0.0
    @test_throws ArgumentError project_to_local_lindbladian(invalid; alpha_bar = 1.0)
end
