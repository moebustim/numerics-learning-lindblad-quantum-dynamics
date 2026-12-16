# Focused regressions for ownership, chunk accumulation, and manifest validation.
# Included by runtests.jl; it can also run with julia --project=. test/core_release.jl.
# Small deterministic fixtures isolate integrity behavior from statistical accuracy.

using Test
using LearningLindbladian
using UUIDs

# ---------------------------------------------------------------------------
# Model snapshot ownership
# ---------------------------------------------------------------------------
@testset "Model snapshots own mutable jump data" begin
    pauli = PauliLocalOperator([1], [PauliTerm(0.5, PauliWord("X"))])
    dense = DenseLocalOperator([2], ComplexF64[0 1; 0 0])
    model = LocalLindbladian(2; jumps = [LocalJump(pauli), LocalJump(dense)])

    pauli.region[1] = 2
    empty!(pauli.terms)
    dense.region[1] = 1
    dense.matrix[1, 2] = 7
    @test model.jumps[1].operator.region == [1]
    @test length(model.jumps[1].operator.terms) == 1
    @test model.jumps[1].operator.terms[1].coefficient == 0.5
    @test model.jumps[2].operator.region == [2]
    @test model.jumps[2].operator.matrix == ComplexF64[0 1; 0 0]

    dataset =
        simulate_process_shadows(model, [0.0]; shots_per_time = 1, seed = 17, threaded = false)
    empty!(model.jumps[1].operator.terms)
    model.jumps[2].operator.matrix[1, 2] = 9
    @test length(dataset.model.jumps[1].operator.terms) == 1
    @test dataset.model.jumps[2].operator.matrix == ComplexF64[0 1; 0 0]

    # Compilation must revalidate buffers that a caller changed after construction.
    push!(model.jumps[1].operator.terms, PauliTerm(1.0, PauliWord([2], "Z")))
    @test_throws ArgumentError compile_model(model)
    model.jumps[1].operator.terms[1] = PauliTerm(1.0, PauliWord("Z"))
    model.jumps[2].operator.matrix[1, 2] = Inf
    @test_throws ArgumentError compile_model(model)
end

# ---------------------------------------------------------------------------
# Overlap rejection and accumulator state preservation
# ---------------------------------------------------------------------------
@testset "Direct accumulation rejects overlap without changing state" begin
    dataset = simulate_process_shadows(
        LocalLindbladian(1),
        [0.0];
        shots_per_time = 5,
        seed = 23,
        threaded = false,
    )
    run_id = UUID("00000000-0000-0000-0000-000000000001")
    plan = ptm_query_plan(1, 1)
    accumulator = PTMAccumulator(
        plan,
        [0.0];
        groups = 1,
        config_hash = "regression",
        exact_zero = false,
        trace_preservation = false,
    )
    function make_chunk(indices; records = dataset.records[indices], checksum = "original")
        descriptor = ShadowChunkDescriptor(
            run_id,
            "regression",
            1,
            1,
            0.0,
            first(indices),
            last(indices),
            1,
            dataset.root_seed,
        )
        return ShadowChunk(descriptor, records, fill("", length(records)), checksum)
    end

    first_chunk = make_chunk(1:3)
    update!(accumulator, first_chunk)
    sums = copy(accumulator.sums)
    counts = copy(accumulator.counts)
    completed = copy(accumulator.completed_chunks)
    @test update!(accumulator, first_chunk) === accumulator
    @test_throws ArgumentError update!(accumulator, make_chunk(3:5))
    @test_throws ArgumentError update!(accumulator, make_chunk(1:3; checksum = "changed"))
    @test accumulator.sums == sums
    @test accumulator.counts == counts
    @test accumulator.completed_chunks == completed

    prefixed = deepcopy(accumulator)
    empty!(prefixed.completed_chunks)
    prefixed.completed_chunks["prefix/regression/1/1/1:3"] = "prefix-checksum"
    @test_throws ArgumentError update!(prefixed, first_chunk)
    @test prefixed.sums == sums
    @test prefixed.counts == counts

    update!(accumulator, make_chunk(4:5))
    @test sum(accumulator.counts) == 5
    batch = estimate_ptm_time_traces(
        dataset,
        plan;
        groups = 1,
        exact_zero = false,
        trace_preservation = false,
    )
    @test snapshot_ptm(accumulator).traces.values == batch.values
end

# ---------------------------------------------------------------------------
# Malformed input must not partially mutate state
# ---------------------------------------------------------------------------
@testset "Malformed chunks cannot partially change accumulators" begin
    dataset = simulate_process_shadows(
        LocalLindbladian(1),
        [0.0];
        shots_per_time = 3,
        seed = 29,
        threaded = false,
    )
    descriptor = ShadowChunkDescriptor(
        UUID("00000000-0000-0000-0000-000000000002"),
        "validation",
        1,
        1,
        0.0,
        1,
        3,
        1,
        dataset.root_seed,
    )
    last_record = dataset.records[end]
    failed_record = ProcessShadowRecord(
        last_record.shot_id,
        last_record.time_id,
        last_record.time,
        last_record.input_axes,
        last_record.input_eigenvalues,
        last_record.output_axes,
        Int8[0],
        last_record.trajectory_seed,
        last_record.measurement_seed,
        SHOT_FAILED,
    )
    failed_records = copy(dataset.records)
    failed_records[end] = failed_record
    failed_chunk = ShadowChunk(descriptor, failed_records, ["", "", "failed"], "failed")
    short_chunk = ShadowChunk(descriptor, dataset.records[1:2], ["", ""], "short")
    shuffled_chunk = ShadowChunk(descriptor, reverse(dataset.records), fill("", 3), "shuffled")
    accumulator = PTMAccumulator(ptm_query_plan(1, 1), [0.0]; groups = 1)
    @test_throws ArgumentError update!(accumulator, failed_chunk)
    @test_throws DimensionMismatch update!(accumulator, short_chunk)
    @test_throws ArgumentError update!(accumulator, shuffled_chunk)
    @test all(iszero, accumulator.sums)
    @test all(iszero, accumulator.counts)
    @test isempty(accumulator.completed_chunks)
end

# ---------------------------------------------------------------------------
# Model and manifest locality consistency
# ---------------------------------------------------------------------------
@testset "Manifest locality matches the model" begin
    interaction = PauliLocalOperator([1, 2], [PauliTerm(0.2, PauliWord([1, 2], "ZZ"))])
    model = LocalLindbladian(2; hamiltonian = [interaction])
    @test_throws ArgumentError create_run_manifest(
        model,
        ProcessShadowDesign([0.0], 1);
        locality = 1,
        root_seed = 31,
    )
end
