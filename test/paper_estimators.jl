# Exact and deterministic checks for the optional controlled-shadow recovery path.
# Run after loading LearningLindbladian, or include from test/runtests.jl.

using Test
using LearningLindbladian

function _paper_estimator_fixture(nqubits = 2; times = [0.0, 0.02], counts = [1, 35])
    design = ProcessShadowDesign(times, counts)
    records = ProcessShadowRecord[]
    for spec in draw_shot_specs(design, nqubits; seed = 19)
        outcomes = Int8[
            spec.input_axes[site] == spec.output_axes[site] ? spec.input_eigenvalues[site] :
            (isodd(spec.shot_id + UInt64(site)) ? 1 : -1) for site = 1:nqubits
        ]
        push!(
            records,
            ProcessShadowRecord(
                spec.shot_id,
                spec.time_id,
                spec.time,
                spec.input_axes,
                spec.input_eigenvalues,
                spec.output_axes,
                outcomes,
                spec.trajectory_seed,
                spec.measurement_seed,
                SHOT_OK,
            ),
        )
    end
    return ProcessShadowDataset(
        PROCESS_SHADOW_SCHEMA_VERSION,
        PROCESS_SHADOW_RNG_VERSION,
        nqubits,
        UInt64(19),
        UInt32(1),
        LocalLindbladian(nqubits),
        QuantumOpticsBackend(),
        ProcessShadowProtocol(),
        design,
        records,
        VERSION,
        (;),
    )
end

function _paper_estimator_exact_ptm(nqubits, locality, chi)
    values = Dict{PauliPair,Float64}()
    for pair in local_ptm_pairs(nqubits, locality)
        value = 0.0 + 0.0im
        for ((left, right), coefficient) in chi
            phase1, product1 = LearningLindbladian._multiply_pauli_words(pair[1], left)
            phase2, product2 = LearningLindbladian._multiply_pauli_words(product1, pair[2])
            phase3, product3 = LearningLindbladian._multiply_pauli_words(product2, right)
            isempty(product3.sites) || continue
            value += coefficient * phase1 * phase2 * phase3
        end
        @test abs(imag(value)) < 1e-13
        values[pair] = real(value)
    end
    return PTMDerivativeEstimate(nqubits, locality, values)
end

@testset "Identity control preserves the channel expectation" begin
    words = [PauliWord(), PauliWord("X"), PauliWord("Y"), PauliWord("Z")]
    for damping in (0.0, 0.2, 0.7, 1.0), p in words, q in words
        raw_mean = 0.0
        controlled_mean = 0.0
        raw_second = 0.0
        controlled_second = 0.0
        for input_axis in (X_AXIS, Y_AXIS, Z_AXIS),
            sign in Int8[-1, 1],
            output_axis in (X_AXIS, Y_AXIS, Z_AXIS),
            outcome in Int8[-1, 1]

            expectation = if output_axis == Z_AXIS
                damping + (input_axis == Z_AXIS ? (1 - damping) * sign : 0.0)
            else
                input_axis == output_axis ? sqrt(1 - damping) * sign : 0.0
            end
            probability = (1 + outcome * expectation) / 36
            record = ProcessShadowRecord(
                shot_id(ShotKey(1, 1, 1)),
                1,
                0.02,
                [input_axis],
                [sign],
                [output_axis],
                [outcome],
                UInt64(0),
                UInt64(0),
                SHOT_OK,
            )
            raw = shadow_value(record, p, q)
            controlled = identity_control_shadow_value(record, p, q)
            raw_mean += probability * raw
            controlled_mean += probability * controlled
            raw_second += probability * raw^2
            controlled_second += probability * controlled^2
        end
        @test controlled_mean ≈ raw_mean atol = 1e-13
        weight = 3.0^(length(p.sites) + length(q.sites))
        @test raw_second ≈ weight atol = 1e-13
        controlled_variance = controlled_second - controlled_mean^2
        @test controlled_variance <= 4weight + 1e-13
        if p == q
            @test controlled_variance ≈ 2weight * (1 - raw_mean) - (1 - raw_mean)^2 atol = 1e-13
            if damping == 0.0
                @test abs(controlled_variance) < 1e-13
            end
        end
    end
end

@testset "Controlled shared-shot traces and disjoint groups" begin
    dataset = _paper_estimator_fixture()
    traces = estimate_controlled_ptm_time_traces(dataset, 2; groups = 7, threaded = false)
    @test traces.groups == 7
    @test traces.exact_zero && traces.trace_preservation
    records = sort(records_at_time(dataset, 2); by = record -> record.shot_id)
    for (position, pair) in enumerate(traces.pairs)
        @test traces.values[position, 1] == (pair[1] == pair[2])
        sums = zeros(7)
        for (rank, record) in enumerate(records)
            sums[mod1(rank, 7)] += identity_control_shadow_value(record, pair[1], pair[2])
        end
        expected = LearningLindbladian._median(sums ./ 5)
        @test traces.values[position, 2] ≈ expected atol = 1e-13
    end
    mean_traces = estimate_controlled_ptm_time_traces(dataset, 2; aggregation = :mean)
    @test mean_traces.groups == 1
    for (position, pair) in enumerate(mean_traces.pairs)
        expected =
            sum(identity_control_shadow_value(record, pair[1], pair[2]) for record in records) / 35
        @test mean_traces.values[position, 2] ≈ expected atol = 1e-13
    end
    ordinary = estimate_controlled_ptm_time_traces(dataset, 2; identity_control = false, groups = 7)
    historical = estimate_ptm_time_traces(dataset, 2; groups = 7)
    @test ordinary.values == historical.values
    @test estimate_controlled_ptm_time_traces(dataset, 2; groups = 7, threaded = true).values ==
          traces.values

    # Input storage order must not change the frozen disjoint group assignment.
    reversed = deepcopy(dataset)
    reverse!(reversed.records)
    @test estimate_controlled_ptm_time_traces(reversed, 2; groups = 7).values == traces.values

    uneven = _paper_estimator_fixture(; counts = [1, 36])
    uneven_traces = estimate_controlled_ptm_time_traces(uneven, 2; groups = 7)
    uneven_records = records_at_time(uneven, 2)
    for (position, pair) in enumerate(uneven_traces.pairs)
        means = [
            sum(
                identity_control_shadow_value(record, pair...) for
                record in uneven_records[group:7:end]
            ) / length(uneven_records[group:7:end]) for group = 1:7
        ]
        @test uneven_traces.values[position, 2] ≈ LearningLindbladian._median(means) atol = 1e-13
    end

    # The fallback for words beyond the packed 32-qubit limit remains equivalent.
    wide = _paper_estimator_fixture(33)
    wide_traces = estimate_controlled_ptm_time_traces(wide, 1; aggregation = :mean)
    wide_records = records_at_time(wide, 2)
    pair = (PauliWord([33], "X"), PauliWord([33], "X"))
    expected = sum(identity_control_shadow_value(record, pair...) for record in wide_records) / 35
    @test wide_traces.values[wide_traces.pair_index[pair], 2] ≈ expected
end

@testset "Controlled trace input validation" begin
    dataset = _paper_estimator_fixture()
    @test_throws ArgumentError estimate_controlled_ptm_time_traces(dataset, 2; groups = 36)
    @test_throws ArgumentError estimate_controlled_ptm_time_traces(dataset, 2; groups = 0)
    @test_throws ArgumentError estimate_controlled_ptm_time_traces(
        dataset,
        2;
        aggregation = :median,
    )
    @test_throws ArgumentError estimate_controlled_ptm_time_traces(dataset, 3)
    @test_throws ArgumentError estimate_controlled_ptm_time_traces(dataset, 2; exact_zero = false)
    duplicate = deepcopy(dataset)
    duplicate.records[3] = duplicate.records[2]
    @test_throws ArgumentError estimate_controlled_ptm_time_traces(duplicate, 2)
    invalid = deepcopy(dataset)
    invalid.records[2].outcomes[1] = Int8(0)
    @test_throws ArgumentError estimate_controlled_ptm_time_traces(invalid, 2)
    incomplete = deepcopy(dataset)
    pop!(incomplete.records)
    @test_throws ArgumentError estimate_controlled_ptm_time_traces(incomplete, 2)
    repeated_times = _paper_estimator_fixture(; times = [0.02, 0.02], counts = [35, 35])
    @test_throws ArgumentError estimate_controlled_ptm_time_traces(repeated_times, 2)
end

@testset "Local sums are thresholded before their exact inverse" begin
    identity_word = PauliWord()
    z1 = PauliWord([1], "Z")
    z2 = PauliWord([2], "Z")
    z1z2 = PauliWord([1, 2], "ZZ")
    hamiltonian = Dict(z1 => 0.05)
    dissipative = Dict{PauliPair,ComplexF64}(
        (z2, z2) => 0.4,
        (z1z2, z1z2) => 0.4,
        (z1z2, z2) => 0.3,
        (z2, z1z2) => 0.3,
    )
    chi, _, _ = LearningLindbladian._canonical_chi(hamiltonian, dissipative)
    ptm = _paper_estimator_exact_ptm(3, 2, chi)
    original = recover_lindbladian_coefficients(ptm)
    exact = recover_thresholded_coefficients(ptm; marginal_error = 0.0)
    @test exact.hamiltonian[z1] ≈ 0.05 atol = 1e-13
    @test all(exact.chi[pair] ≈ value for (pair, value) in original.chi)
    @test exact.local_chi == original.local_chi
    @test all(
        exact.dissipative[(right, left)] ≈ conj(value) for
        ((left, right), value) in exact.dissipative
    )

    # A valid PSD block gives a large global coefficient whose local marginal
    # cancels its real part. Thresholding that marginal removes the small field;
    # thresholding the already recovered coefficient does not.
    pair = (z1, identity_word)
    @test original.local_chi[pair] ≈ -0.05im atol = 1e-13
    @test original.chi[pair] ≈ -0.3 - 0.05im atol = 1e-13
    thresholded = recover_thresholded_coefficients(ptm; marginal_error = 0.1)
    @test thresholded.chi[pair] ≈ -0.3 atol = 1e-13
    @test abs(thresholded.hamiltonian[z1]) < 1e-13
    @test thresholded.local_chi == original.local_chi
    @test threshold_structure(original, 0.2)[pair] ≈ original.chi[pair]
    @test guarded_structure_learning(ptm, 0.2).accepted[pair] ≈ original.chi[pair]

    single_g = Dict{PauliPair,ComplexF64}((z1, z1) => 0.25)
    single_chi, _, _ = LearningLindbladian._canonical_chi(Dict{PauliWord,Float64}(), single_g)
    boundary_ptm = _paper_estimator_exact_ptm(1, 1, single_chi)
    boundary = recover_thresholded_coefficients(boundary_ptm; marginal_error = 0.125)
    @test iszero(boundary.dissipative[(z1, z1)])
    @test_throws ArgumentError recover_thresholded_coefficients(ptm; marginal_error = -1)
    @test_throws ArgumentError recover_thresholded_coefficients(ptm; marginal_error = NaN)
    @test_throws ArgumentError recover_thresholded_coefficients(ptm; marginal_error = Inf)
end
