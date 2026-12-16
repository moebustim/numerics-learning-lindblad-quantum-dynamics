# Archive-only estimator regressions: no trajectory generation is needed here.
using Test
using LearningLindbladian

function _streaming_workflow_fixture(nqubits; counts = [43, 9, 37])
    design = ProcessShadowDesign([0.02, 0.0, 0.04], counts)
    records = ProcessShadowRecord[]
    for spec in draw_shot_specs(design, nqubits; seed = 19)
        outcomes = Int8[
            isodd(shot_key(spec.shot_id).within_time_index + site) ?
            spec.input_eigenvalues[site] : -spec.input_eigenvalues[site] for site = 1:nqubits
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
    dataset = ProcessShadowDataset(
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
    manifest = create_run_manifest(
        dataset.model,
        design;
        locality = min(nqubits, 2),
        root_seed = 19,
        replicates = [1, 2],
        chunk_size = 11,
    )
    return dataset, manifest
end

function _write_streaming_fixture(directory, dataset, manifest)
    for time_id in eachindex(manifest.times), indices in expected_chunk_ranges(manifest, time_id)
        records = filter(dataset.records) do record
            record.time_id == time_id && Int(shot_key(record.shot_id).within_time_index) in indices
        end
        write_shadow_chunk(chunk_path(directory, manifest, 1, time_id, indices), manifest, records)
    end
end

function _streaming_prefix_dataset(dataset, target)
    design = ProcessShadowDesign(dataset.design.times, min.(target, dataset.design.shots_per_time))
    records = filter(dataset.records) do record
        Int(shot_key(record.shot_id).within_time_index) <= design.shots_per_time[record.time_id]
    end
    return ProcessShadowDataset(
        dataset.schema_version,
        dataset.rng_version,
        dataset.nqubits,
        dataset.root_seed,
        dataset.replicate,
        dataset.model,
        dataset.backend,
        dataset.protocol,
        design,
        records,
        dataset.julia_version,
        dataset.backend_package_versions,
    )
end

function _test_streaming_trace_parity(accumulator, dataset)
    requests = Tuple(
        (; identity_control, aggregation) for identity_control in (false, true) for
        aggregation in (:mom, :mean)
    )
    batch = workflow_traces(accumulator, requests)
    @test batch isa Tuple
    @test length(batch) == length(requests)
    for (request, batched) in zip(requests, batch)
        (; identity_control, aggregation) = request
        observed = workflow_traces(accumulator; identity_control, aggregation)
        expected = estimate_controlled_ptm_time_traces(
            dataset,
            accumulator.plan.locality;
            identity_control,
            aggregation,
            groups = accumulator.groups,
            exact_zero = accumulator.exact_zero,
            trace_preservation = accumulator.trace_preservation,
            threaded = false,
        )
        @test observed.times == expected.times
        @test observed.groups == expected.groups
        positions = Dict(pair => i for (i, pair) in enumerate(expected.pairs))
        @test observed.values == expected.values[[positions[pair] for pair in observed.pairs], :]
        @test isequal(batched.values, observed.values)
        @test batched.pairs == observed.pairs
        @test batched.times == observed.times
        @test batched.nqubits == observed.nqubits
        @test batched.locality == observed.locality
        @test batched.groups == observed.groups
        @test batched.exact_zero == observed.exact_zero
        @test batched.trace_preservation == observed.trace_preservation
    end
end

@testset "Batched workflow requests and independent snapshots" begin
    dataset, manifest = _streaming_workflow_fixture(2)
    raw_mom = (aggregation = :mom, identity_control = false)
    controlled_mean = (aggregation = :mean, identity_control = true)
    requests = (controlled_mean, raw_mom, controlled_mean)
    for exact_zero in (false, true), trace_preservation in (false, true)
        accumulator = WorkflowAccumulator(manifest; groups = 7, exact_zero, trace_preservation)
        @test workflow_traces(accumulator, ()) === ()
        @test_throws ArgumentError workflow_traces(accumulator, requests)
        for time_id in eachindex(manifest.times)
            records = filter(record -> record.time_id == time_id, dataset.records)
            LearningLindbladian._update_workflow_histograms!(
                accumulator,
                view(records, 1:3),
                time_id,
            )
        end
        # Means may use partially occupied MoM groups; a mixed batch must still
        # reject a MoM request when any required group is empty.
        @test length(workflow_traces(accumulator, (controlled_mean,))) == 1
        @test_throws ArgumentError workflow_traces(accumulator, requests)
        for time_id in eachindex(manifest.times)
            records = filter(record -> record.time_id == time_id, dataset.records)
            LearningLindbladian._update_workflow_histograms!(
                accumulator,
                view(records, 4:length(records)),
                time_id,
            )
        end
        singles = copy(accumulator.singles)
        doubles = copy(accumulator.doubles)
        counts = copy(accumulator.counts)
        _test_streaming_trace_parity(accumulator, dataset)
        traces = workflow_traces(accumulator, requests)
        @test isequal(traces[1].values, traces[3].values)
        @test traces[1].values !== traces[3].values
        saved = copy(traces[3].values)
        traces[1].values .= 123.0
        @test isequal(traces[3].values, saved)
        @test isequal(only(workflow_traces(accumulator, (controlled_mean,))).values, saved)
        @test accumulator.singles == singles
        @test accumulator.doubles == doubles
        @test accumulator.counts == counts
        for invalid in (
            (aggregation = :overlapping, identity_control = true),
            (aggregation = "mom", identity_control = true),
            (aggregation = :mom, identity_control = 1),
            (aggregation = :mom,),
            (aggregation = :mom, identity_control = true, groups = 7),
            (:mom, true),
        )
            @test_throws ArgumentError workflow_traces(accumulator, (controlled_mean, invalid))
        end
    end
end

@testset "Exact streaming workflow histograms, prefixes, and restart" begin
    for nqubits in (1, 2, 3)
        dataset, manifest = _streaming_workflow_fixture(nqubits)
        mktempdir() do directory
            _write_streaming_fixture(directory, dataset, manifest)
            for analytic in (false, true)
                accumulator = WorkflowAccumulator(
                    manifest;
                    groups = 7,
                    exact_zero = analytic,
                    trace_preservation = analytic,
                )
                @test_throws ArgumentError workflow_traces(accumulator)
                checkpoint = joinpath(directory, "workflow.h5")
                # Empty, one-site-only histogram arrays are valid checkpoints too.
                write_workflow_accumulator(checkpoint, accumulator)
                accumulator = read_workflow_accumulator(checkpoint, manifest; groups = 7)
                for target in (7, 13, 37, 43)
                    extend_workflow_prefix!(accumulator, directory, manifest, 1, target)
                    _test_streaming_trace_parity(
                        accumulator,
                        _streaming_prefix_dataset(dataset, target),
                    )
                    @test vec(sum(accumulator.counts; dims = 1)) ==
                          min.(target, manifest.shots_per_time)
                    write_workflow_accumulator(checkpoint, accumulator)
                    restored = read_workflow_accumulator(checkpoint, manifest; groups = 7)
                    @test restored.singles == accumulator.singles
                    @test restored.doubles == accumulator.doubles
                    @test restored.counts == accumulator.counts
                    @test restored.completed_chunks == accumulator.completed_chunks
                    extend_workflow_prefix!(restored, directory, manifest, 1, target)
                    @test restored.counts == accumulator.counts
                    @test restored.singles == accumulator.singles
                    accumulator = restored
                end
                @test_throws ArgumentError read_workflow_accumulator(
                    checkpoint,
                    manifest;
                    groups = 5,
                )
                @test_throws ArgumentError extend_workflow_prefix!(
                    accumulator,
                    directory,
                    manifest,
                    2,
                    43,
                )
                @test_throws ArgumentError extend_workflow_prefix!(
                    accumulator,
                    directory,
                    manifest,
                    1,
                    13,
                )
                @test_throws ArgumentError workflow_traces(accumulator; aggregation = :overlapping)
                @test_throws ArgumentError learn_lindbladian_paper(
                    accumulator;
                    alpha_bar = 1.0,
                    marginal_error = 0.0,
                    groups = 5,
                )
                if nqubits == 1 && analytic
                    options = (alpha_bar = 1.0, marginal_error = 0.02, threaded = false)
                    expected = learn_lindbladian_paper(dataset, 1; options...)
                    observed = learn_lindbladian_paper(accumulator; options...)
                    @test observed.coefficients.chi == expected.coefficients.chi
                    @test observed.physical.sitewise_correction ≈
                          expected.physical.sitewise_correction atol = 1e-6
                    expected_mean =
                        learn_lindbladian_comparison(dataset, 1; options..., refinement = :none)
                    observed_mean =
                        learn_lindbladian_comparison(accumulator; options..., refinement = :none)
                    @test observed_mean.coefficients.chi == expected_mean.coefficients.chi
                    @test observed_mean.physical.sitewise_correction ≈
                          expected_mean.physical.sitewise_correction atol = 1e-6
                end
            end
        end
    end
end

@testset "Interrupted archive prefix retries without counting shots twice" begin
    dataset, manifest = _streaming_workflow_fixture(2)
    mktempdir() do directory
        _write_streaming_fixture(directory, dataset, manifest)
        accumulator = WorkflowAccumulator(manifest; groups = 7)
        path = chunk_path(directory, manifest, 1, 3, first(expected_chunk_ranges(manifest, 3)))
        saved = path * ".held"
        mv(path, saved)
        @test_throws Exception extend_workflow_prefix!(accumulator, directory, manifest, 1, 13)
        @test vec(sum(accumulator.counts; dims = 1)) == [13, 9, 0]
        checkpoint = joinpath(directory, "partial.h5")
        write_workflow_accumulator(checkpoint, accumulator)
        restored = read_workflow_accumulator(checkpoint, manifest; groups = 7)
        mv(saved, path)
        extend_workflow_prefix!(restored, directory, manifest, 1, 13)
        _test_streaming_trace_parity(restored, _streaming_prefix_dataset(dataset, 13))
        # A changed source chunk is rejected when extending its partial prefix.
        first_chunk =
            chunk_path(directory, manifest, 1, 1, first(expected_chunk_ranges(manifest, 1)))
        partial = WorkflowAccumulator(manifest; groups = 7)
        extend_workflow_prefix!(partial, directory, manifest, 1, 7)
        chunk = read_shadow_chunk(first_chunk; manifest)
        changed = copy(chunk.records)
        old = first(changed)
        changed[1] = ProcessShadowRecord(
            old.shot_id,
            old.time_id,
            old.time,
            old.input_axes,
            old.input_eigenvalues,
            old.output_axes,
            -old.outcomes,
            old.trajectory_seed,
            old.measurement_seed,
            SHOT_OK,
        )
        write_shadow_chunk(first_chunk, manifest, changed)
        previous_counts = copy(partial.counts)
        @test_throws ArgumentError extend_workflow_prefix!(partial, directory, manifest, 1, 9)
        @test partial.counts == previous_counts
    end
end
