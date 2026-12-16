# Optional paper-oriented estimators; historical shadow and recovery APIs stay unchanged.
# Uses the shared-shot helpers and local Fierz algebra from learning.jl.

"""
    identity_control_shadow_value(record, P, Q, protocol=ProcessShadowProtocol())

Return `X - E_identity[X | settings] + delta(P,Q)`, where `X` is the ordinary
single-shot process-shadow value and settings include preparation eigenvalues.
The control uses no unknown model coefficients. Its expectation is the same
channel PTM overlap as `X`, and its variance is at most `4 * 3^(weight(P)+weight(Q))`.
Single-shot unbiasedness does not imply finite-sample unbiasedness of a median.
"""
function identity_control_shadow_value(
    record::ProcessShadowRecord,
    output_word::PauliWord,
    input_word::PauliWord,
    protocol::ProcessShadowProtocol = ProcessShadowProtocol(),
)
    raw = shadow_value(record, output_word, input_word, protocol)
    control = 3.0^(length(output_word.sites) + length(input_word.sites))
    for (site, axis) in zip(output_word.sites, output_word.axes)
        if record.output_axes[site] != axis || record.input_axes[site] != axis
            return raw + (output_word == input_word)
        end
        control *= record.input_eigenvalues[site]
    end
    for (site, axis) in zip(input_word.sites, input_word.axes)
        record.input_axes[site] == axis || return raw + (output_word == input_word)
        control *= record.input_eigenvalues[site]
    end
    return raw - control + (output_word == input_word)
end

function _controlled_time_estimates!(
    destination::AbstractVector{Float64},
    records::Vector{ProcessShadowRecord},
    pairs::Vector{PauliPair},
    pair_index::Dict{Tuple{UInt64,UInt64},Int},
    patterns::Vector{Tuple{UInt64,UInt64,Float64}},
    number_of_groups::Int,
    identity_control::Bool,
)
    sums = zeros(Float64, length(destination), number_of_groups)
    counts = zeros(Int, number_of_groups)
    for (rank, record) in enumerate(records)
        group = mod1(rank, number_of_groups)
        counts[group] += 1
        for (output_mask, input_mask, amplitude) in patterns
            output_code, output_sign =
                _record_word_code(output_mask, record.output_axes, record.outcomes)
            input_code, input_sign =
                _record_word_code(input_mask, record.input_axes, record.input_eigenvalues)
            position = pair_index[(output_code, input_code)]
            value = amplitude * output_sign * input_sign
            if identity_control
                prepared_code, prepared_sign =
                    _record_word_code(output_mask, record.input_axes, record.input_eigenvalues)
                if prepared_code == output_code
                    value -= amplitude * prepared_sign * input_sign
                end
            end
            sums[position, group] += value
        end
    end
    block_means = zeros(Float64, number_of_groups)
    for position in eachindex(destination)
        for group = 1:number_of_groups
            block_means[group] = sums[position, group] / counts[group]
        end
        estimate = number_of_groups == 1 ? block_means[1] : _median(block_means)
        destination[position] =
            estimate + (identity_control && pairs[position][1] == pairs[position][2])
    end
    return destination
end

"""
    estimate_controlled_ptm_time_traces(dataset, locality; aggregation=:mom,
        groups=7, identity_control=true, exact_zero=true,
        trace_preservation=true, threaded=true)

Estimate all local PTM time traces using optional identity-channel controls.
`:mom` uses disjoint blocks assigned by sorted shot rank, with the same block
membership for every query at a time. `:mean` uses one block and records
`traces.groups == 1`; its `groups` argument is otherwise unused. No observations
are resampled, and neither estimator accesses `dataset.model`.

The input must contain all successful shots declared by the design, with unique
logical identities and valid Pauli outcomes. These integrity checks cannot
establish statistical independence or certify the unknown physical model.
At zero time and in the trace-preserving row, analytic values are used by default.
"""
function estimate_controlled_ptm_time_traces(
    dataset::ProcessShadowDataset,
    locality::Integer;
    aggregation::Symbol = :mom,
    groups::Integer = 7,
    identity_control::Bool = true,
    exact_zero::Bool = true,
    trace_preservation::Bool = true,
    threaded::Bool = true,
)
    k = Int(locality)
    1 <= k <= dataset.nqubits || throw(ArgumentError("locality must lie in 1:dataset.nqubits"))
    aggregation in (:mom, :mean) || throw(ArgumentError("aggregation must be :mom or :mean"))
    groups > 0 || throw(ArgumentError("groups must be positive"))
    number_of_groups = aggregation == :mean ? 1 : Int(groups)
    records = _validated_time_records(dataset)
    for time_records in records, record in time_records
        all(sign -> sign == -1 || sign == 1, record.input_eigenvalues) ||
            throw(ArgumentError("preparation eigenvalues must be -1 or 1"))
        all(sign -> sign == -1 || sign == 1, record.outcomes) ||
            throw(ArgumentError("measurement outcomes must be -1 or 1"))
    end
    all(
        (exact_zero && iszero(dataset.design.times[index])) ||
            length(records[index]) >= number_of_groups for index in eachindex(records)
    ) || throw(ArgumentError("groups cannot exceed the shots at any estimated time"))
    order = sortperm(dataset.design.times)
    times = dataset.design.times[order]
    allunique(times) || throw(ArgumentError("learning requires distinct evolution times"))
    time_records = records[order]
    pairs = local_ptm_pairs(dataset.nqubits, k)
    values = Matrix{Float64}(undef, length(pairs), length(times))
    pair_index = Dict(
        (_pack_word(pair[1]), _pack_word(pair[2])) => position for
        (position, pair) in enumerate(pairs)
    )
    patterns = dataset.nqubits <= 32 ? _compatible_support_patterns(dataset.nqubits, k) : nothing

    function estimate_time!(time_position::Int)
        if exact_zero && iszero(times[time_position])
            for (position, pair) in enumerate(pairs)
                values[position, time_position] = pair[1] == pair[2] ? 1.0 : 0.0
            end
        elseif !isnothing(patterns)
            _controlled_time_estimates!(
                view(values, :, time_position),
                time_records[time_position],
                pairs,
                pair_index,
                patterns,
                number_of_groups,
                identity_control,
            )
        else
            sums = zeros(Float64, number_of_groups)
            counts = zeros(Int, number_of_groups)
            for (position, pair) in enumerate(pairs)
                fill!(sums, 0.0)
                fill!(counts, 0)
                for (rank, record) in enumerate(time_records[time_position])
                    group = mod1(rank, number_of_groups)
                    sums[group] += if identity_control
                        identity_control_shadow_value(record, pair[1], pair[2], dataset.protocol)
                    else
                        shadow_value(record, pair[1], pair[2], dataset.protocol)
                    end
                    counts[group] += 1
                end
                means = sums ./ counts
                values[position, time_position] = number_of_groups == 1 ? means[1] : _median(means)
            end
        end
        if trace_preservation
            for (position, pair) in enumerate(pairs)
                isempty(pair[1].sites) || continue
                values[position, time_position] = isempty(pair[2].sites) ? 1.0 : 0.0
            end
        end
        return nothing
    end
    if threaded && Threads.nthreads() > 1
        Threads.@threads :static for time_position in eachindex(times)
            estimate_time!(time_position)
        end
    else
        for time_position in eachindex(times)
            estimate_time!(time_position)
        end
    end
    return PTMTimeTraces(
        dataset.nqubits,
        k,
        times,
        pairs,
        values;
        groups = number_of_groups,
        exact_zero = exact_zero,
        trace_preservation = trace_preservation,
    )
end

"""
    WorkflowAccumulator(manifest; groups=7, exact_zero=true, trace_preservation=true)

Exact sufficient statistics for all one- and two-site process-shadow queries.
Each site has 36 preparation/measurement setting and sign states; each pair has
1296 states. Integer histograms retain both raw and identity-controlled sums,
so ordinary means and disjoint median-of-means share one archive traversal.
Memory depends on sites, times and groups, not on the number of shots.

One accumulator holds one replicate. Shot `j` belongs to `mod1(j, groups)`;
prefixes therefore agree with the in-memory estimator on contiguous shot IDs.
Use `extend_workflow_prefix!`, `workflow_traces`, and the checkpoint helpers.
"""
mutable struct WorkflowAccumulator
    plan::PTMQueryPlan
    times::Vector{Float64}
    groups::Int
    manifest_digest::String
    replicate::Int
    site_pairs::Vector{Tuple{Int,Int}}
    singles::Array{Int64,4}
    doubles::Array{Int64,4}
    counts::Matrix{Int64}
    completed_chunks::Dict{String,String}
    exact_zero::Bool
    trace_preservation::Bool
end

function _workflow_manifest_digest(manifest::ShadowRunManifest)
    fields = (
        manifest.run_id,
        manifest.config_hash,
        manifest.model_hash,
        manifest.nqubits,
        manifest.locality,
        manifest.root_seed,
        manifest.chunk_size,
        manifest.process_schema_version,
        manifest.rng_version,
        repr(manifest.times),
        repr(manifest.shots_per_time),
        repr(manifest.replicates),
    )
    return bytes2hex(SHA.sha256(codeunits(join(string.(fields), '\n'))))
end

function WorkflowAccumulator(
    manifest::ShadowRunManifest;
    groups::Integer = 7,
    exact_zero::Bool = true,
    trace_preservation::Bool = true,
)
    1 <= manifest.locality <= min(2, manifest.nqubits) ||
        throw(ArgumentError("histogram workflows support locality 1 or 2"))
    groups > 0 || throw(ArgumentError("groups must be positive"))
    allunique(manifest.times) || throw(ArgumentError("learning requires distinct times"))
    n = manifest.nqubits
    g = Int(groups)
    nt = length(manifest.times)
    site_pairs = manifest.locality == 2 ? [(i, j) for i = 1:n for j = (i+1):n] : Tuple{Int,Int}[]
    return WorkflowAccumulator(
        ptm_query_plan(n, manifest.locality),
        copy(manifest.times),
        g,
        _workflow_manifest_digest(manifest),
        0,
        site_pairs,
        zeros(Int64, 36, n, g, nt),
        zeros(Int64, 1296, length(site_pairs), g, nt),
        zeros(Int64, g, nt),
        Dict{String,String}(),
        exact_zero,
        trace_preservation,
    )
end

function _update_workflow_histograms!(
    accumulator::WorkflowAccumulator,
    records::AbstractVector{ProcessShadowRecord},
    time_id::Int,
)
    states = Vector{Int}(undef, accumulator.plan.nqubits)
    for record in records
        group = mod1(Int(shot_key(record.shot_id).within_time_index), accumulator.groups)
        @inbounds for site in eachindex(states)
            state =
                Int(record.input_axes[site]) +
                3(Int(record.output_axes[site]) - 1) +
                9(record.input_eigenvalues[site] == -1) +
                18(record.outcomes[site] == -1)
            states[site] = state
            accumulator.singles[state, site, group, time_id] += 1
        end
        @inbounds for (region, (first_site, second_site)) in enumerate(accumulator.site_pairs)
            state = states[first_site] + 36(states[second_site] - 1)
            accumulator.doubles[state, region, group, time_id] += 1
        end
        accumulator.counts[group, time_id] += 1
    end
    return accumulator
end

"""
    extend_workflow_prefix!(accumulator, directory, manifest, replicate, target)

Read verified existing archive chunks through `min(target, shots_per_time[t])`
at every time. Only new shots enter the histograms; repeating a target is a
no-op. A chunk crossing successive prefixes may be reread, but is checked against
its previous checksum. Failed records and changed chunks are rejected before
that chunk changes the statistics. No trajectories are generated.

The completed prefix is tracked separately at each time, allowing a retry after
an interrupted traversal without counting completed shots twice. Decreasing a
prefix or changing the replicate is rejected. At most one archive chunk is held
in memory in addition to the histograms.
"""
function extend_workflow_prefix!(
    accumulator::WorkflowAccumulator,
    directory::AbstractString,
    manifest::ShadowRunManifest,
    replicate::Integer,
    target::Integer,
)
    accumulator.manifest_digest == _workflow_manifest_digest(manifest) ||
        throw(ArgumentError("workflow accumulator and manifest differ"))
    r = Int(replicate)
    r in manifest.replicates || throw(ArgumentError("replicate is outside the manifest"))
    accumulator.replicate in (0, r) ||
        throw(ArgumentError("a workflow accumulator cannot combine replicates"))
    target >= 0 || throw(ArgumentError("target must be nonnegative"))
    stops = min.(Int(target), manifest.shots_per_time)
    all(sum(view(accumulator.counts, :, t)) <= stops[t] for t in eachindex(stops)) ||
        throw(ArgumentError("a workflow prefix cannot decrease"))
    accumulator.replicate = r
    for time_id in eachindex(manifest.times)
        start = Int(sum(view(accumulator.counts, :, time_id)))
        stop = stops[time_id]
        start == stop && continue
        for indices in expected_chunk_ranges(manifest, time_id)
            first_index = max(start + 1, first(indices))
            last_index = min(stop, last(indices))
            first_index <= last_index || continue
            path = chunk_path(directory, manifest, r, time_id, indices)
            chunk = read_shadow_chunk(path; manifest)
            _assert_expected_chunk(chunk, r, time_id, indices)
            _validate_chunk_records(chunk)
            identity = _chunk_identity(chunk.descriptor)
            previous_checksum = get(accumulator.completed_chunks, identity, chunk.checksum)
            previous_checksum == chunk.checksum ||
                throw(ArgumentError("a previously read chunk has changed"))
            first_offset = first_index - first(indices) + 1
            last_offset = last_index - first(indices) + 1
            _update_workflow_histograms!(
                accumulator,
                view(chunk.records, first_offset:last_offset),
                time_id,
            )
            accumulator.completed_chunks[identity] = chunk.checksum
        end
        sum(view(accumulator.counts, :, time_id)) == stop ||
            error("workflow prefix did not cover time $time_id")
    end
    return accumulator
end

# For each local state the three patterns are output-only, input-only, and both.
# Sparse state-to-query transforms avoid revisiting every shot for every query.
function _workflow_state_weights()
    outputs = zeros(Int, 3, 36)
    inputs = zeros(Int, 3, 36)
    raw = zeros(Int, 3, 36)
    control = zeros(Int, 3, 36)
    for state = 1:36
        input_axis = mod(state - 1, 3) + 1
        output_axis = mod(div(state - 1, 3), 3) + 1
        input_sign = isodd(div(state - 1, 9)) ? -1 : 1
        outcome = state > 18 ? -1 : 1
        outputs[:, state] .= (output_axis, 0, output_axis)
        inputs[:, state] .= (0, input_axis, input_axis)
        raw[:, state] .= (3outcome, 3input_sign, 9outcome * input_sign)
        same_axis = input_axis == output_axis
        control[:, state] .= (3input_sign * same_axis, 3input_sign, 9same_axis)
    end
    return outputs, inputs, raw, control
end

function _workflow_query_lookups(accumulator::WorkflowAccumulator)
    singles = zeros(Int, 4, 4, accumulator.plan.nqubits)
    doubles = zeros(Int, 16, 16, length(accumulator.site_pairs))
    region_index = Dict(pair => i for (i, pair) in enumerate(accumulator.site_pairs))
    for (position, (output_word, input_word)) in enumerate(accumulator.plan.pairs)
        sites = sort!(collect(union(output_word.sites, input_word.sites)))
        isempty(sites) && continue
        output_code = 0
        input_code = 0
        for (local_site, site) in enumerate(sites)
            p = findfirst(==(site), output_word.sites)
            q = findfirst(==(site), input_word.sites)
            output_code += isnothing(p) ? 0 : Int(output_word.axes[p]) * 4^(local_site - 1)
            input_code += isnothing(q) ? 0 : Int(input_word.axes[q]) * 4^(local_site - 1)
        end
        if length(sites) == 1
            singles[output_code+1, input_code+1, only(sites)] = position
        else
            region = region_index[(sites[1], sites[2])]
            doubles[output_code+1, input_code+1, region] = position
        end
    end
    return singles, doubles
end

function _workflow_sums(accumulator::WorkflowAccumulator)
    raw = zeros(
        Float64,
        length(accumulator.plan.pairs),
        accumulator.groups,
        length(accumulator.times),
    )
    controlled = similar(raw)
    fill!(controlled, 0.0)
    single_lookup, double_lookup = _workflow_query_lookups(accumulator)
    outputs, inputs, raw_weights, control_weights = _workflow_state_weights()
    identity = accumulator.plan.pair_index[(PauliWord(), PauliWord())]
    raw[identity, :, :] .= accumulator.counts
    for time_id in eachindex(accumulator.times), group = 1:accumulator.groups
        @inbounds for site = 1:accumulator.plan.nqubits, state = 1:36
            count = accumulator.singles[state, site, group, time_id]
            iszero(count) && continue
            for pattern = 1:3
                position = single_lookup[outputs[pattern, state]+1, inputs[pattern, state]+1, site]
                weight = raw_weights[pattern, state]
                raw[position, group, time_id] += count * weight
                controlled[position, group, time_id] +=
                    count * (weight - control_weights[pattern, state])
            end
        end
        @inbounds for region in eachindex(accumulator.site_pairs), state = 1:1296
            count = accumulator.doubles[state, region, group, time_id]
            iszero(count) && continue
            first_state = mod(state - 1, 36) + 1
            second_state = div(state - 1, 36) + 1
            for second_pattern = 1:3, first_pattern = 1:3
                output_code =
                    outputs[first_pattern, first_state] + 4outputs[second_pattern, second_state]
                input_code =
                    inputs[first_pattern, first_state] + 4inputs[second_pattern, second_state]
                position = double_lookup[output_code+1, input_code+1, region]
                weight =
                    raw_weights[first_pattern, first_state] *
                    raw_weights[second_pattern, second_state]
                control =
                    control_weights[first_pattern, first_state] *
                    control_weights[second_pattern, second_state]
                raw[position, group, time_id] += count * weight
                controlled[position, group, time_id] += count * (weight - control)
            end
        end
    end
    return raw, controlled
end

function _validate_workflow_aggregation(accumulator::WorkflowAccumulator, aggregation::Symbol)
    aggregation in (:mom, :mean) || throw(ArgumentError("aggregation must be :mom or :mean"))
    for time_id in eachindex(accumulator.times)
        accumulator.exact_zero && iszero(accumulator.times[time_id]) && continue
        counts = view(accumulator.counts, :, time_id)
        valid = aggregation == :mom ? all(>(0), counts) : sum(counts) > 0
        valid || throw(ArgumentError("insufficient shots for the requested aggregation"))
    end
    return nothing
end

function _workflow_traces_from_sums(
    accumulator::WorkflowAccumulator,
    sums::Array{Float64,3},
    aggregation::Symbol,
    identity_control::Bool,
)
    pairs = accumulator.plan.pairs
    order = sortperm(accumulator.times)
    values = Matrix{Float64}(undef, length(pairs), length(order))
    block_means = Vector{Float64}(undef, accumulator.groups)
    for (time_position, time_id) in enumerate(order), (position, pair) in enumerate(pairs)
        if (accumulator.exact_zero && iszero(accumulator.times[time_id])) ||
           (accumulator.trace_preservation && isempty(pair[1].sites))
            values[position, time_position] = pair[1] == pair[2] ? 1.0 : 0.0
            continue
        end
        estimate = if aggregation == :mean
            sum(view(sums, position, :, time_id)) / sum(view(accumulator.counts, :, time_id))
        else
            for group = 1:accumulator.groups
                block_means[group] =
                    sums[position, group, time_id] / accumulator.counts[group, time_id]
            end
            _median(block_means)
        end
        values[position, time_position] = estimate + (identity_control && pair[1] == pair[2])
    end
    return PTMTimeTraces(
        accumulator.plan.nqubits,
        accumulator.plan.locality,
        accumulator.times[order],
        copy(pairs),
        values;
        groups = aggregation == :mean ? 1 : accumulator.groups,
        exact_zero = accumulator.exact_zero,
        trace_preservation = accumulator.trace_preservation,
    )
end

"""
    workflow_traces(accumulator; aggregation=:mom, identity_control=true)

Recover exact raw or identity-controlled time traces from the same histograms.
MoM takes the median of disjoint block means. Ordinary means pool block sums
and counts, including unequal block sizes; they do not average block means.
Analytic zero-time and trace-preserving entries follow the constructor options.
"""
function workflow_traces(
    accumulator::WorkflowAccumulator;
    aggregation::Symbol = :mom,
    identity_control::Bool = true,
)
    _validate_workflow_aggregation(accumulator, aggregation)
    raw, controlled = _workflow_sums(accumulator)
    sums = identity_control ? controlled : raw
    return _workflow_traces_from_sums(accumulator, sums, aggregation, identity_control)
end

"""
    workflow_traces(accumulator, requests::Tuple)

Return a tuple of time traces in request order, sharing one histogram transform.
Each request is a named tuple with `aggregation` (`:mom` or `:mean`) and
`identity_control` (`Bool`), for example
`((aggregation=:mom, identity_control=false), (aggregation=:mean, identity_control=true))`.
All requests are validated before transformation. Sums are local to this call,
so extending the accumulator cannot leave a cached estimate from an older prefix.
An empty request tuple returns `()` without transforming the histograms.
"""
function workflow_traces(accumulator::WorkflowAccumulator, requests::Tuple)
    for request in requests
        request isa NamedTuple &&
        length(request) == 2 &&
        hasproperty(request, :aggregation) &&
        hasproperty(request, :identity_control) ||
            throw(ArgumentError("each request must name aggregation and identity_control"))
        request.aggregation isa Symbol || throw(ArgumentError("aggregation must be a Symbol"))
        request.identity_control isa Bool || throw(ArgumentError("identity_control must be a Bool"))
        _validate_workflow_aggregation(accumulator, request.aggregation)
    end
    isempty(requests) && return ()
    raw, controlled = _workflow_sums(accumulator)
    return map(requests) do request
        sums = request.identity_control ? controlled : raw
        _workflow_traces_from_sums(accumulator, sums, request.aggregation, request.identity_control)
    end
end

"""Write exact workflow histograms and archive provenance with a SHA-256 sidecar."""
function write_workflow_accumulator(path::AbstractString, accumulator::WorkflowAccumulator)
    _atomic_write(path) do temporary
        HDF5.h5open(temporary, "w") do file
            attributes(file)["format"] = "LearningLindbladian.WorkflowAccumulator"
            attributes(file)["version"] = 1
            attributes(file)["manifest_digest"] = accumulator.manifest_digest
            attributes(file)["query_plan_digest"] = accumulator.plan.digest
            attributes(file)["groups"] = accumulator.groups
            attributes(file)["replicate"] = accumulator.replicate
            attributes(file)["exact_zero"] = accumulator.exact_zero
            attributes(file)["trace_preservation"] = accumulator.trace_preservation
            file["singles"] = accumulator.singles
            file["doubles"] = accumulator.doubles
            file["counts"] = accumulator.counts
            identities = sort!(collect(keys(accumulator.completed_chunks)))
            file["chunk_identities"] = identities
            file["chunk_checksums"] = [accumulator.completed_chunks[key] for key in identities]
        end
    end
    checksum = _file_sha256(path)
    _write_checksum(path, checksum)
    return checksum
end

function _validate_workflow_checkpoint(
    accumulator::WorkflowAccumulator,
    manifest::ShadowRunManifest,
)
    accumulator.replicate in (0, manifest.replicates...) ||
        throw(ArgumentError("checkpoint replicate is outside the manifest"))
    all(>=(0), accumulator.counts) &&
    all(>=(0), accumulator.singles) &&
    all(>=(0), accumulator.doubles) ||
        throw(ArgumentError("checkpoint has negative histogram counts"))
    expected_identities = Set{String}()
    for time_id in eachindex(manifest.times)
        total = sum(view(accumulator.counts, :, time_id))
        total <= manifest.shots_per_time[time_id] ||
            throw(ArgumentError("checkpoint exceeds the design"))
        total > 0 &&
            accumulator.replicate == 0 &&
            throw(ArgumentError("checkpoint replicate is missing"))
        for group = 1:accumulator.groups
            expected = div(total, accumulator.groups) + (group <= rem(total, accumulator.groups))
            count = accumulator.counts[group, time_id]
            count == expected ||
                throw(ArgumentError("checkpoint does not contain contiguous disjoint groups"))
            all(
                sum(view(accumulator.singles, :, site, group, time_id)) == count for
                site = 1:manifest.nqubits
            ) || throw(ArgumentError("checkpoint single-site histograms disagree with counts"))
            all(
                sum(view(accumulator.doubles, :, region, group, time_id)) == count for
                region in eachindex(accumulator.site_pairs)
            ) || throw(ArgumentError("checkpoint pair histograms disagree with counts"))
        end
        for indices in expected_chunk_ranges(manifest, time_id)
            first(indices) <= total || break
            push!(
                expected_identities,
                string(
                    manifest.config_hash,
                    '/',
                    accumulator.replicate,
                    '/',
                    time_id,
                    '/',
                    first(indices),
                    ':',
                    last(indices),
                ),
            )
        end
    end
    Set(keys(accumulator.completed_chunks)) == expected_identities ||
        throw(ArgumentError("checkpoint archive coverage disagrees with its prefix"))
    all(
        occursin(r"^[0-9a-f]{64}$", checksum) for checksum in values(accumulator.completed_chunks)
    ) || throw(ArgumentError("checkpoint has invalid source checksums"))
    return accumulator
end

"""Load and validate a checksummed workflow checkpoint for the exact archive manifest."""
function read_workflow_accumulator(
    path::AbstractString,
    manifest::ShadowRunManifest;
    groups::Integer = 7,
)
    isnothing(_verified_checksum(path)) &&
        throw(ArgumentError("workflow checksum is absent or invalid"))
    return HDF5.h5open(path, "r") do file
        String(_read_attribute(file, "format")) == "LearningLindbladian.WorkflowAccumulator" ||
            throw(ArgumentError("not a workflow accumulator file"))
        Int(_read_attribute(file, "version")) == 1 ||
            throw(ArgumentError("unsupported workflow accumulator version"))
        Int(_read_attribute(file, "groups")) == groups ||
            throw(ArgumentError("workflow group count mismatch"))
        accumulator = WorkflowAccumulator(
            manifest;
            groups,
            exact_zero = Bool(_read_attribute(file, "exact_zero")),
            trace_preservation = Bool(_read_attribute(file, "trace_preservation")),
        )
        String(_read_attribute(file, "manifest_digest")) == accumulator.manifest_digest ||
            throw(ArgumentError("workflow manifest mismatch"))
        String(_read_attribute(file, "query_plan_digest")) == accumulator.plan.digest ||
            throw(ArgumentError("workflow query plan mismatch"))
        accumulator.replicate = Int(_read_attribute(file, "replicate"))
        for name in (:singles, :doubles, :counts)
            stored = read(file[string(name)])
            destination = getfield(accumulator, name)
            size(stored) == size(destination) ||
                throw(DimensionMismatch("stored $name has the wrong size"))
            eltype(stored) == Int64 ||
                throw(ArgumentError("stored $name must contain Int64 counts"))
            destination .= stored
        end
        identities = String[read(file["chunk_identities"])...]
        checksums = String[read(file["chunk_checksums"])...]
        length(identities) == length(checksums) && allunique(identities) ||
            throw(ArgumentError("stored archive identities and checksums differ"))
        accumulator.completed_chunks = Dict(zip(identities, checksums))
        return _validate_workflow_checkpoint(accumulator, manifest)
    end
end

"""
    recover_thresholded_coefficients(ptm; marginal_error)

Apply the manuscript's threshold-before-inversion rule: discard estimated local
Fierz sums of magnitude at most `2*marginal_error`, invert the retained table,
then symmetrize the independent chi coordinates before extracting `(h,G)`.
The returned `local_chi` retains the original, unthresholded marginal estimates.

`marginal_error` is a supplied bound on local-sum error, including propagated
sampling and derivative approximation errors. This function does not calibrate
or certify that bound. Zero is accepted for exact-data checks. This rule differs
from thresholding recovered coefficients or the guarded descending recursion.
"""
function recover_thresholded_coefficients(ptm::PTMDerivativeEstimate; marginal_error::Real)
    uncertainty = Float64(marginal_error)
    isfinite(uncertainty) && uncertainty >= 0 ||
        throw(ArgumentError("marginal_error must be finite and nonnegative"))
    threshold = 2 * uncertainty
    isfinite(threshold) || throw(ArgumentError("twice marginal_error must remain finite"))
    marginals = local_chi_marginals(ptm)
    all(isfinite, values(marginals)) || throw(ArgumentError("local Fierz sums must be finite"))
    corrections = Dict{PauliPair,ComplexF64}()
    raw_chi = Dict{PauliPair,ComplexF64}()
    for size = ptm.locality:-1:1
        for region in _regions_of_size(ptm.nqubits, size)
            for pair in _exact_pairs_on_region(region)
                marginal = abs(marginals[pair]) > threshold ? marginals[pair] : 0.0 + 0.0im
                coefficient = marginal - get(corrections, pair, 0.0 + 0.0im)
                raw_chi[pair] = coefficient
                _propagate_to_restrictions!(corrections, pair, coefficient)
            end
        end
    end
    chi = Dict{PauliPair,ComplexF64}(
        pair => (value + conj(raw_chi[(pair[2], pair[1])])) / 2 for (pair, value) in raw_chi
    )
    hamiltonian, dissipative, _ =
        _extract_hamiltonian_and_dissipative(chi, ptm.nqubits, ptm.locality)
    _, _, input_residual = _extract_hamiltonian_and_dissipative(raw_chi, ptm.nqubits, ptm.locality)
    return CoefficientLearningResult(
        ptm.nqubits,
        ptm.locality,
        ptm,
        marginals,
        chi,
        hamiltonian,
        dissipative,
        input_residual,
    )
end
