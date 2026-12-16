"""Streaming, mergeable PTM accumulation for durable shadow chunks."""

# Streaming PTM estimation and supplied-support learning from durable shadow chunks.
# Uses the preceding learning and production layers for algebra, identity, and storage.

# Deterministic query indexing and accumulator state

"""
Packed, deterministically ordered PTM queries and their shared support patterns.
Build with `ptm_query_plan`; packing currently supports at most 32 qubits.
`analytic_derivative` marks output-identity rows with known zero derivative.
"""
struct PTMQueryPlan
    nqubits::Int
    locality::Int
    pairs::Vector{PauliPair}
    pair_index::Dict{PauliPair,Int}
    packed_index::Dict{Tuple{UInt64,UInt64},Int}
    support_patterns::Vector{Tuple{UInt64,UInt64,Float64}}
    analytic_derivative::BitVector
    digest::String
end

function _word_order_key(word::PauliWord)
    return (length(word.sites), word.sites, Tuple(UInt8.(word.axes)))
end

function _pair_order_key(pair::PauliPair)
    return (
        length(_union_sites(pair[1], pair[2])),
        _word_order_key(pair[1]),
        _word_order_key(pair[2]),
    )
end

function _support_mask(word::PauliWord)
    mask = UInt64(0)
    for site in word.sites
        mask |= UInt64(1) << (site - 1)
    end
    return mask
end

function _query_plan_digest(nqubits::Int, locality::Int, pairs::Vector{PauliPair})
    io = IOBuffer()
    print(io, "PTMQueryPlan/v1|n=", nqubits, "|k=", locality, '|')
    for pair in pairs
        _write_word_fingerprint!(io, pair[1])
        print(io, '>')
        _write_word_fingerprint!(io, pair[2])
        print(io, '|')
    end
    return bytes2hex(SHA.sha256(take!(io)))
end

"""
    ptm_query_plan(nqubits, locality, pairs=local_ptm_pairs(nqubits, locality))

Validate, deduplicate, and sort full or selected PTM queries into a `PTMQueryPlan`.
Every pair must have union support at most `locality` within the system.
"""
function ptm_query_plan(
    nqubits::Integer,
    locality::Integer,
    pairs::AbstractVector{PauliPair} = local_ptm_pairs(nqubits, locality),
)
    n = Int(nqubits)
    k = Int(locality)
    n > 0 || throw(ArgumentError("nqubits must be positive"))
    1 <= k <= n || throw(ArgumentError("locality must lie in 1:nqubits"))
    n <= 32 ||
        throw(ArgumentError("the packed streaming query plan currently supports at most 32 qubits"))
    pair_values = unique(PauliPair[pairs...])
    isempty(pair_values) && throw(ArgumentError("a PTM query plan cannot be empty"))
    for (left, right) in pair_values
        isempty(left.sites) ||
            maximum(left.sites) <= n ||
            throw(ArgumentError("PTM output word exceeds nqubits"))
        isempty(right.sites) ||
            maximum(right.sites) <= n ||
            throw(ArgumentError("PTM input word exceeds nqubits"))
        length(_union_sites(left, right)) <= k ||
            throw(ArgumentError("PTM pair exceeds the declared locality"))
    end
    sort!(pair_values; by = _pair_order_key)
    pair_index = Dict(pair => index for (index, pair) in enumerate(pair_values))
    packed_index = Dict(
        (_pack_word(pair[1]), _pack_word(pair[2])) => index for
        (index, pair) in enumerate(pair_values)
    )
    length(packed_index) == length(pair_values) ||
        throw(ArgumentError("packed PTM query collision"))
    pattern_map = Dict{Tuple{UInt64,UInt64},Float64}()
    analytic = falses(length(pair_values))
    for (index, pair) in enumerate(pair_values)
        analytic[index] = isempty(pair[1].sites)
        output_mask = _support_mask(pair[1])
        input_mask = _support_mask(pair[2])
        amplitude = 3.0^(length(pair[1].sites) + length(pair[2].sites))
        pattern_map[(output_mask, input_mask)] = amplitude
    end
    patterns = [(key[1], key[2], value) for (key, value) in pattern_map]
    sort!(patterns; by = pattern -> (pattern[1], pattern[2]))
    return PTMQueryPlan(
        n,
        k,
        pair_values,
        pair_index,
        packed_index,
        patterns,
        analytic,
        _query_plan_digest(n, k, pair_values),
    )
end

"""
Mutable streaming sufficient statistics with `sums[query, group, time_id]` and
`counts[group, time_id]`. Chunk identities/checksums prevent double counting.
Design time-id order is retained here; `snapshot_ptm` sorts the returned times.
"""
mutable struct PTMAccumulator
    plan::PTMQueryPlan
    times::Vector{Float64}
    groups::Int
    sums::Array{Float64,3}
    counts::Matrix{Int64}
    completed_chunks::Dict{String,String}
    config_hash::String
    exact_zero::Bool
    trace_preservation::Bool
end

"""
A detached PTM estimate with block means, counts, and completed-chunk metadata.
Array time axes follow the sorted `traces.times`; block means also include the
requested analytic identity-channel and trace-preservation substitutions.
"""
struct PTMAccumulatorSnapshot
    traces::PTMTimeTraces
    block_means::Array{Float64,3}
    block_counts::Matrix{Int64}
    completed_chunks::Dict{String,String}
    query_plan_digest::String
    config_hash::String
end

function PTMAccumulator(
    plan::PTMQueryPlan,
    times::AbstractVector{<:Real};
    groups::Integer = 5,
    config_hash::AbstractString = "",
    exact_zero::Bool = true,
    trace_preservation::Bool = true,
)
    time_values = Float64[times...]
    isempty(time_values) && throw(ArgumentError("at least one time is required"))
    all(time -> isfinite(time) && time >= 0, time_values) ||
        throw(ArgumentError("times must be finite and nonnegative"))
    allunique(time_values) || throw(ArgumentError("times must be unique"))
    number_of_groups = Int(groups)
    number_of_groups > 0 || throw(ArgumentError("groups must be positive"))
    return PTMAccumulator(
        plan,
        time_values,
        number_of_groups,
        zeros(Float64, length(plan.pairs), number_of_groups, length(time_values)),
        zeros(Int64, number_of_groups, length(time_values)),
        Dict{String,String}(),
        String(config_hash),
        exact_zero,
        trace_preservation,
    )
end

function PTMAccumulator(
    manifest::ShadowRunManifest,
    plan::PTMQueryPlan;
    groups::Integer = 5,
    exact_zero::Bool = true,
    trace_preservation::Bool = true,
)
    plan.nqubits == manifest.nqubits ||
        throw(ArgumentError("query plan and manifest qubit counts differ"))
    plan.locality <= manifest.locality ||
        throw(ArgumentError("query plan locality exceeds the manifest"))
    return PTMAccumulator(
        plan,
        manifest.times;
        groups = groups,
        config_hash = manifest.config_hash,
        exact_zero = exact_zero,
        trace_preservation = trace_preservation,
    )
end

# Coverage validation and mergeable sufficient-statistic updates

function _chunk_identity(descriptor::ShadowChunkDescriptor)
    return string(
        descriptor.config_hash,
        '/',
        descriptor.replicate,
        '/',
        descriptor.time_id,
        '/',
        descriptor.first_index,
        ':',
        descriptor.last_index,
    )
end

function _physical_coverage(identity::AbstractString)
    fields = split(identity, '/')
    offset = first(fields) == "prefix" ? 1 : 0
    length(fields) == 4 + offset || return nothing
    range_fields = split(fields[4+offset], ':')
    length(range_fields) == 2 || return nothing
    try
        return (
            config = fields[1+offset],
            replicate = parse(Int, fields[2+offset]),
            time_id = parse(Int, fields[3+offset]),
            first_index = parse(Int, range_fields[1]),
            last_index = parse(Int, range_fields[2]),
        )
    catch
        return nothing
    end
end

function _coverage_overlaps(left, right)
    same_stratum =
        left.config == right.config &&
        left.replicate == right.replicate &&
        left.time_id == right.time_id
    ranges_overlap =
        max(left.first_index, right.first_index) <= min(left.last_index, right.last_index)
    return same_stratum && ranges_overlap
end

function _validate_chunk_records(chunk::ShadowChunk)
    descriptor = chunk.descriptor
    1 <= descriptor.first_index <= descriptor.last_index ||
        throw(ArgumentError("chunk has an invalid shot range"))
    length(chunk.records) == descriptor.last_index - descriptor.first_index + 1 ||
        throw(DimensionMismatch("chunk record count does not match its shot range"))
    for (offset, record) in enumerate(chunk.records)
        record.status == SHOT_OK ||
            throw(ArgumentError("failed records cannot enter a PTM accumulator"))
        key = shot_key(record.shot_id)
        Int(key.replicate) == descriptor.replicate &&
        Int(key.time_id) == descriptor.time_id &&
        Int(key.within_time_index) == descriptor.first_index + offset - 1 ||
            throw(ArgumentError("chunk record key does not match its descriptor"))
        record.time_id == descriptor.time_id && isequal(record.time, descriptor.time) ||
            throw(ArgumentError("chunk record time does not match its descriptor"))
        all(
            length(field) == descriptor.nqubits for field in
            (record.input_axes, record.input_eigenvalues, record.output_axes, record.outcomes)
        ) || throw(DimensionMismatch("chunk record fields do not match nqubits"))
        all(axis -> axis in (X_AXIS, Y_AXIS, Z_AXIS), record.input_axes) &&
        all(axis -> axis in (X_AXIS, Y_AXIS, Z_AXIS), record.output_axes) ||
            throw(ArgumentError("chunk record contains an invalid Pauli axis"))
        all(value -> value in (-1, 1), record.input_eigenvalues) &&
        all(value -> value in (-1, 1), record.outcomes) ||
            throw(ArgumentError("chunk record contains an invalid sign"))
    end
    return nothing
end

function _update_records!(
    accumulator::PTMAccumulator,
    records::AbstractVector{ProcessShadowRecord},
    time_position::Int,
)
    for record in records
        record.status == SHOT_OK ||
            throw(ArgumentError("failed records cannot enter a PTM accumulator"))
        key = shot_key(record.shot_id)
        Int(key.time_id) == record.time_id ||
            throw(ArgumentError("record shot key and time id disagree"))
        group = mod1(Int(key.within_time_index), accumulator.groups)
        accumulator.counts[group, time_position] += 1
        for (output_mask, input_mask, amplitude) in accumulator.plan.support_patterns
            accumulator.trace_preservation && iszero(output_mask) && continue
            output_code, output_sign =
                _record_word_code(output_mask, record.output_axes, record.outcomes)
            input_code, input_sign =
                _record_word_code(input_mask, record.input_axes, record.input_eigenvalues)
            position = get(accumulator.plan.packed_index, (output_code, input_code), 0)
            iszero(position) && continue
            accumulator.sums[position, group, time_position] += amplitude * output_sign * input_sign
        end
    end
    return accumulator
end

"""
Accumulate a validated chunk in place and return `accumulator`. Repeating the
same chunk identity/checksum is a no-op; overlapping shot ranges are rejected.
Record validation precedes numerical updates. File-checksum verification belongs
to `read_shadow_chunk`, which should supply chunks read from disk.
"""
function update!(accumulator::PTMAccumulator, chunk::ShadowChunk)
    descriptor = chunk.descriptor
    isempty(accumulator.config_hash) ||
        descriptor.config_hash == accumulator.config_hash ||
        throw(ArgumentError("chunk configuration does not match accumulator"))
    descriptor.nqubits == accumulator.plan.nqubits ||
        throw(ArgumentError("chunk qubit count does not match accumulator"))
    1 <= descriptor.time_id <= length(accumulator.times) ||
        throw(ArgumentError("chunk time id is outside the accumulator"))
    isequal(descriptor.time, accumulator.times[descriptor.time_id]) ||
        throw(ArgumentError("chunk time does not match accumulator"))
    identity = _chunk_identity(descriptor)
    if haskey(accumulator.completed_chunks, identity)
        accumulator.completed_chunks[identity] == chunk.checksum ||
            throw(ArgumentError("a completed chunk was presented with different contents"))
        return accumulator
    end
    coverage = (
        config = descriptor.config_hash,
        replicate = descriptor.replicate,
        time_id = descriptor.time_id,
        first_index = descriptor.first_index,
        last_index = descriptor.last_index,
    )
    for completed_identity in keys(accumulator.completed_chunks)
        completed_coverage = _physical_coverage(completed_identity)
        isnothing(completed_coverage) && continue
        _coverage_overlaps(coverage, completed_coverage) &&
            throw(ArgumentError("cannot accumulate overlapping shot ranges"))
    end
    # Validate the whole chunk before updating sums so a malformed later record
    # cannot leave a partially accumulated chunk that would be counted on retry.
    _validate_chunk_records(chunk)
    _update_records!(accumulator, chunk.records, descriptor.time_id)
    accumulator.completed_chunks[identity] = chunk.checksum
    return accumulator
end

"""
Merge disjoint sufficient statistics into `destination` and return it. Plans,
time grids, grouping, configuration, and analytic rules must match; shared chunks
or overlapping shot ranges are rejected before the destination is changed.
"""
function Base.merge!(destination::PTMAccumulator, source::PTMAccumulator)
    destination.plan.digest == source.plan.digest ||
        throw(ArgumentError("cannot merge different PTM query plans"))
    destination.times == source.times ||
        throw(ArgumentError("cannot merge accumulators with different time grids"))
    destination.groups == source.groups ||
        throw(ArgumentError("cannot merge accumulators with different MoM groups"))
    destination.config_hash == source.config_hash ||
        throw(ArgumentError("cannot merge accumulators with different configurations"))
    destination.exact_zero == source.exact_zero &&
    destination.trace_preservation == source.trace_preservation ||
        throw(ArgumentError("cannot merge accumulators with different analytic rules"))
    overlap = intersect(keys(destination.completed_chunks), keys(source.completed_chunks))
    isempty(overlap) || throw(ArgumentError("cannot merge accumulators with overlapping chunks"))
    destination_coverages = filter(
        value -> !isnothing(value),
        _physical_coverage.(collect(keys(destination.completed_chunks))),
    )
    source_coverages = filter(
        value -> !isnothing(value),
        _physical_coverage.(collect(keys(source.completed_chunks))),
    )
    for left in destination_coverages, right in source_coverages
        _coverage_overlaps(left, right) &&
            throw(ArgumentError("cannot merge accumulators with overlapping shot ranges"))
    end
    destination.sums .+= source.sums
    destination.counts .+= source.counts
    merge!(destination.completed_chunks, source.completed_chunks)
    return destination
end

# Statistical snapshots and checkpoint persistence

"""
Return raw means indexed by `[query, group, time_id]`, with `NaN` for empty groups.
Analytic substitutions are applied by `snapshot_ptm`, not by this function.
"""
function accumulator_block_means(accumulator::PTMAccumulator)
    means = fill(NaN, size(accumulator.sums))
    for time_id in eachindex(accumulator.times), group = 1:accumulator.groups
        count = accumulator.counts[group, time_id]
        iszero(count) && continue
        means[:, group, time_id] .= view(accumulator.sums, :, group, time_id) ./ count
    end
    return means
end

"""
Return an independent `PTMAccumulatorSnapshot` with sorted times and the requested
analytic constraints. Every group must contain a shot except at an analytically
filled zero-time point. The accumulator itself is unchanged.
"""
function snapshot_ptm(accumulator::PTMAccumulator)
    block_means = accumulator_block_means(accumulator)
    values = Matrix{Float64}(undef, length(accumulator.plan.pairs), length(accumulator.times))
    scratch = zeros(Float64, accumulator.groups)
    for time_id in eachindex(accumulator.times)
        if accumulator.exact_zero && iszero(accumulator.times[time_id])
            for (position, pair) in enumerate(accumulator.plan.pairs)
                values[position, time_id] = pair[1] == pair[2] ? 1.0 : 0.0
                block_means[position, :, time_id] .= values[position, time_id]
            end
        else
            all(>(0), view(accumulator.counts, :, time_id)) ||
                throw(ArgumentError("every MoM group must contain a shot at time $time_id"))
            for position in eachindex(accumulator.plan.pairs)
                scratch .= view(block_means, position, :, time_id)
                values[position, time_id] = accumulator.groups == 1 ? scratch[1] : _median(scratch)
            end
        end
        if accumulator.trace_preservation
            for (position, pair) in enumerate(accumulator.plan.pairs)
                isempty(pair[1].sites) || continue
                values[position, time_id] = isempty(pair[2].sites) ? 1.0 : 0.0
                block_means[position, :, time_id] .= values[position, time_id]
            end
        end
    end
    order = sortperm(accumulator.times)
    traces = PTMTimeTraces(
        accumulator.plan.nqubits,
        accumulator.plan.locality,
        accumulator.times[order],
        accumulator.plan.pairs,
        values[:, order];
        groups = accumulator.groups,
        exact_zero = accumulator.exact_zero,
        trace_preservation = accumulator.trace_preservation,
    )
    return PTMAccumulatorSnapshot(
        traces,
        block_means[:, :, order],
        accumulator.counts[:, order],
        copy(accumulator.completed_chunks),
        accumulator.plan.digest,
        accumulator.config_hash,
    )
end

function _write_accumulator(path::AbstractString, accumulator::PTMAccumulator)
    return _atomic_write(path) do temporary
        HDF5.h5open(temporary, "w") do file
            attributes(file)["format"] = "LearningLindbladian.PTMAccumulator"
            attributes(file)["version"] = 1
            attributes(file)["query_plan_digest"] = accumulator.plan.digest
            attributes(file)["config_hash"] = accumulator.config_hash
            attributes(file)["groups"] = accumulator.groups
            attributes(file)["exact_zero"] = accumulator.exact_zero
            attributes(file)["trace_preservation"] = accumulator.trace_preservation
            file["times"] = accumulator.times
            file["sums"] = accumulator.sums
            file["counts"] = accumulator.counts
            identities = sort!(collect(keys(accumulator.completed_chunks)))
            file["chunk_identities"] = identities
            file["chunk_checksums"] = [accumulator.completed_chunks[key] for key in identities]
        end
    end
end

"""Write an HDF5 accumulator checkpoint and checksum sidecar; return the checksum."""
function write_ptm_accumulator(path::AbstractString, accumulator::PTMAccumulator)
    _write_accumulator(path, accumulator)
    checksum = _file_sha256(path)
    _write_checksum(path, checksum)
    return checksum
end

"""
Read a checksum-verified checkpoint for the supplied query plan. Optionally
require an expected scientific-configuration hash; return a `PTMAccumulator`.
"""
function read_ptm_accumulator(
    path::AbstractString,
    plan::PTMQueryPlan;
    expected_config_hash::Union{Nothing,AbstractString} = nothing,
)
    isnothing(_verified_checksum(path)) &&
        throw(ArgumentError("accumulator checksum is absent or invalid"))
    return HDF5.h5open(path, "r") do file
        String(_read_attribute(file, "format")) == "LearningLindbladian.PTMAccumulator" ||
            throw(ArgumentError("not a PTM accumulator file"))
        Int(_read_attribute(file, "version")) == 1 ||
            throw(ArgumentError("unsupported PTM accumulator version"))
        String(_read_attribute(file, "query_plan_digest")) == plan.digest ||
            throw(ArgumentError("accumulator query plan mismatch"))
        config_hash = String(_read_attribute(file, "config_hash"))
        isnothing(expected_config_hash) ||
            config_hash == expected_config_hash ||
            throw(ArgumentError("accumulator configuration mismatch"))
        times = Float64[read(file["times"])...]
        accumulator = PTMAccumulator(
            plan,
            times;
            groups = Int(_read_attribute(file, "groups")),
            config_hash = config_hash,
            exact_zero = Bool(_read_attribute(file, "exact_zero")),
            trace_preservation = Bool(_read_attribute(file, "trace_preservation")),
        )
        sums = read(file["sums"])
        counts = read(file["counts"])
        size(sums) == size(accumulator.sums) ||
            throw(DimensionMismatch("stored accumulator sums have the wrong size"))
        size(counts) == size(accumulator.counts) ||
            throw(DimensionMismatch("stored accumulator counts have the wrong size"))
        accumulator.sums .= sums
        accumulator.counts .= counts
        identities = String[read(file["chunk_identities"])...]
        checksums = String[read(file["chunk_checksums"])...]
        length(identities) == length(checksums) ||
            throw(DimensionMismatch("stored chunk identities/checksums differ"))
        accumulator.completed_chunks = Dict(zip(identities, checksums))
        return accumulator
    end
end

# Durable run selection, prefix extension, and in-memory plan adapters

"""
Accumulate the expected verified chunks for selected replicates and time ids.
An optional checkpoint resumes matching coverage and saves progress; return the
accumulator. This operation reads existing chunks rather than simulating shots.
"""
function accumulate_run_chunks(
    run_directory::AbstractString,
    manifest::ShadowRunManifest,
    plan::PTMQueryPlan;
    replicates = manifest.replicates,
    time_ids = eachindex(manifest.times),
    groups::Integer = 5,
    checkpoint_path::Union{Nothing,AbstractString} = nothing,
    checkpoint_every::Integer = 1,
    exact_zero::Bool = true,
    trace_preservation::Bool = true,
)
    interval = Int(checkpoint_every)
    interval > 0 || throw(ArgumentError("checkpoint_every must be positive"))
    accumulator = if !isnothing(checkpoint_path) && isfile(checkpoint_path)
        read_ptm_accumulator(checkpoint_path, plan; expected_config_hash = manifest.config_hash)
    else
        PTMAccumulator(
            manifest,
            plan;
            groups = groups,
            exact_zero = exact_zero,
            trace_preservation = trace_preservation,
        )
    end
    accumulator.groups == groups ||
        throw(ArgumentError("checkpoint groups differ from the requested groups"))
    accumulator.exact_zero == exact_zero && accumulator.trace_preservation == trace_preservation ||
        throw(ArgumentError("checkpoint analytic rules differ from the request"))
    updates = 0
    for replicate in Int[replicates...], time_id in Int[time_ids...]
        for indices in expected_chunk_ranges(manifest, time_id)
            path = chunk_path(run_directory, manifest, replicate, time_id, indices)
            shadow_chunk_complete(
                path,
                manifest;
                replicate = replicate,
                time_id = time_id,
                indices = indices,
            ) || throw(ArgumentError("missing or incomplete chunk: $path"))
            chunk = read_shadow_chunk(path; manifest = manifest)
            _assert_expected_chunk(chunk, replicate, time_id, indices)
            before = length(accumulator.completed_chunks)
            update!(accumulator, chunk)
            if length(accumulator.completed_chunks) > before
                updates += 1
                if !isnothing(checkpoint_path) && iszero(updates % interval)
                    write_ptm_accumulator(checkpoint_path, accumulator)
                end
            end
        end
    end
    expected_identities = Set{String}()
    replicate_values = Int[replicates...]
    time_values = Int[time_ids...]
    for replicate in replicate_values,
        time_id in time_values,
        indices in expected_chunk_ranges(manifest, time_id)

        descriptor = ShadowChunkDescriptor(
            manifest.run_id,
            manifest.config_hash,
            replicate,
            time_id,
            manifest.times[time_id],
            first(indices),
            last(indices),
            manifest.nqubits,
            manifest.root_seed,
        )
        push!(expected_identities, _chunk_identity(descriptor))
    end
    Set(keys(accumulator.completed_chunks)) == expected_identities ||
        throw(ArgumentError("accumulator coverage differs from the requested full chunks"))
    for time_id in eachindex(manifest.times)
        expected_count =
            time_id in time_values ? length(replicate_values) * manifest.shots_per_time[time_id] : 0
        sum(view(accumulator.counts, :, time_id)) == expected_count ||
            throw(ArgumentError("accumulator shot count differs at time $time_id"))
    end
    !isnothing(checkpoint_path) && write_ptm_accumulator(checkpoint_path, accumulator)
    return accumulator
end

"""
    extend_run_prefix!(accumulator, run_directory, manifest;
                       replicate, previous, target)

Extend a single-replicate accumulator from `previous` to `target` shots per
time stratum without rescanning earlier records.  Times with a smaller planned
allocation are saturated at their manifest count.  Raw chunks remain the
source of truth; every contributing slice is checksum-verified before it is
accumulated.  This is the production primitive used for nested sample-size
curves.
"""
function extend_run_prefix!(
    accumulator::PTMAccumulator,
    run_directory::AbstractString,
    manifest::ShadowRunManifest;
    replicate::Integer,
    previous::Integer,
    target::Integer,
)
    accumulator.config_hash == manifest.config_hash ||
        throw(ArgumentError("accumulator and manifest configurations differ"))
    accumulator.times == manifest.times ||
        throw(ArgumentError("accumulator and manifest time grids differ"))
    replicate_value = Int(replicate)
    replicate_value in manifest.replicates ||
        throw(ArgumentError("replicate is outside the manifest"))
    previous_value = Int(previous)
    target_value = Int(target)
    0 <= previous_value <= target_value ||
        throw(ArgumentError("prefixes must satisfy 0 <= previous <= target"))
    for time_id in eachindex(manifest.times)
        start_count = min(previous_value, manifest.shots_per_time[time_id])
        stop_count = min(target_value, manifest.shots_per_time[time_id])
        observed = sum(view(accumulator.counts, :, time_id))
        observed == start_count || throw(
            ArgumentError(
                "accumulator contains $observed shots at time $time_id; " *
                "expected the previous prefix $start_count",
            ),
        )
        start_count == stop_count && continue
        requested = (start_count+1):stop_count
        for chunk_indices in expected_chunk_ranges(manifest, time_id)
            first_index = max(first(requested), first(chunk_indices))
            last_index = min(last(requested), last(chunk_indices))
            first_index <= last_index || continue
            path = chunk_path(run_directory, manifest, replicate_value, time_id, chunk_indices)
            shadow_chunk_complete(
                path,
                manifest;
                replicate = replicate_value,
                time_id = time_id,
                indices = chunk_indices,
            ) || throw(ArgumentError("missing or incomplete chunk: $path"))
            chunk = read_shadow_chunk(path; manifest = manifest)
            _assert_expected_chunk(chunk, replicate_value, time_id, chunk_indices)
            first_offset = first_index - chunk.descriptor.first_index + 1
            last_offset = last_index - chunk.descriptor.first_index + 1
            identity = string(
                "prefix/",
                manifest.config_hash,
                '/',
                replicate_value,
                '/',
                time_id,
                '/',
                first_index,
                ':',
                last_index,
            )
            haskey(accumulator.completed_chunks, identity) &&
                throw(ArgumentError("prefix slice was already accumulated"))
            _update_records!(accumulator, view(chunk.records, first_offset:last_offset), time_id)
            accumulator.completed_chunks[identity] = bytes2hex(
                SHA.sha256(codeunits(string(chunk.checksum, '/', first_index, ':', last_index))),
            )
        end
        sum(view(accumulator.counts, :, time_id)) == stop_count ||
            error("prefix accumulation did not cover time $time_id")
    end
    return accumulator
end

"""Validate that an accumulator contains exactly one requested replicate prefix."""
function validate_prefix_coverage(
    accumulator::PTMAccumulator,
    manifest::ShadowRunManifest;
    replicate::Integer,
    target::Integer,
)
    accumulator.config_hash == manifest.config_hash ||
        throw(ArgumentError("accumulator configuration mismatch"))
    replicate_value = Int(replicate)
    replicate_value in manifest.replicates ||
        throw(ArgumentError("replicate is outside the manifest"))
    target_value = Int(target)
    target_value >= 0 || throw(ArgumentError("target must be nonnegative"))
    coverage_by_time = [NamedTuple[] for _ in manifest.times]
    for identity in keys(accumulator.completed_chunks)
        coverage = _physical_coverage(identity)
        isnothing(coverage) &&
            throw(ArgumentError("accumulator contains non-prefix coverage metadata"))
        startswith(identity, "prefix/") ||
            throw(ArgumentError("accumulator contains full-chunk rather than prefix coverage"))
        coverage.config == manifest.config_hash &&
        coverage.replicate == replicate_value &&
        1 <= coverage.time_id <= length(manifest.times) ||
            throw(ArgumentError("accumulator contains foreign prefix coverage"))
        push!(coverage_by_time[coverage.time_id], coverage)
    end
    for time_id in eachindex(manifest.times)
        expected = min(target_value, manifest.shots_per_time[time_id])
        intervals = sort!(coverage_by_time[time_id]; by = value -> value.first_index)
        cursor = 1
        for interval in intervals
            interval.first_index == cursor ||
                throw(ArgumentError("prefix coverage has a gap or overlap at time $time_id"))
            interval.last_index >= interval.first_index ||
                throw(ArgumentError("prefix coverage contains an invalid range"))
            cursor = interval.last_index + 1
        end
        cursor - 1 == expected ||
            throw(ArgumentError("prefix coverage has the wrong endpoint at time $time_id"))
        sum(view(accumulator.counts, :, time_id)) == expected ||
            throw(ArgumentError("prefix counts disagree with coverage at time $time_id"))
    end
    return true
end

"""
    estimate_ptm_time_traces(dataset, plan::PTMQueryPlan; groups=5, ...)

Estimate only the plan's queries from an in-memory dataset and return traces at
sorted times. Accumulation is currently serial; `threaded` is accepted for API
parity with the full-query estimator and does not change this implementation.
"""
function estimate_ptm_time_traces(
    dataset::ProcessShadowDataset,
    plan::PTMQueryPlan;
    groups::Integer = 5,
    exact_zero::Bool = true,
    trace_preservation::Bool = true,
    threaded::Bool = true,
)
    plan.nqubits == dataset.nqubits ||
        throw(ArgumentError("query plan and dataset qubit counts differ"))
    # Accumulation is deterministic and currently serial within a time stratum;
    # the keyword is retained for API parity and future thread-local reductions.
    _ = threaded
    config = bytes2hex(
        SHA.sha256(
            codeunits(
                string(
                    dataset.schema_version,
                    '/',
                    dataset.rng_version,
                    '/',
                    dataset.root_seed,
                    '/',
                    dataset.replicate,
                ),
            ),
        ),
    )
    accumulator = PTMAccumulator(
        plan,
        dataset.design.times;
        groups = groups,
        config_hash = config,
        exact_zero = exact_zero,
        trace_preservation = trace_preservation,
    )
    records = _validated_time_records(dataset)
    for time_id in eachindex(records)
        _update_records!(accumulator, records[time_id], time_id)
        accumulator.completed_chunks["dataset/$(dataset.replicate)/$time_id/1:$(length(records[time_id]))"] = "in-memory"
    end
    return snapshot_ptm(accumulator).traces
end

# Supplied-support Fierz fibres and the diagonal-extension dependency graph

"""One normalized Fierz weight and its index in the plan's PTM query table."""
struct SparseFierzTerm
    ptm_index::Int
    weight::ComplexF64
end

"""The local PTM-to-chi linear combination for one active support vertex."""
struct SparseFierzFibre
    vertex::PauliPair
    region::Tuple{Vararg{Int}}
    terms::Vector{SparseFierzTerm}
end

"""
Caller-supplied chi candidates, target coordinates, and required ancestors with
their query closure and descending elimination order. This plan records a support
assumption; it does not discover support from the same measurement data.
"""
struct SuppliedSupportPlan
    nqubits::Int
    locality::Int
    candidate_support::Vector{PauliPair}
    targets::Vector{PauliPair}
    active_vertices::Vector{PauliPair}
    vertex_index::Dict{PauliPair,Int}
    fibres::Vector{SparseFierzFibre}
    outgoing::Vector{Vector{Int}}
    descending_order::Vector{Int}
    query_plan::PTMQueryPlan
    diagonal_extension_degree::Int
    amplification::BigInt
    support_origin::Symbol
    selection_fingerprint::String
    digest::String
end

"""
Recovered active/target chi coordinates and their canonical coefficient result.
Any `propagated_uniform_bound` is conditional on caller-supplied PTM-error and
tail bounds; it is not a data-derived confidence interval.
"""
struct SuppliedSupportLearningResult
    plan::SuppliedSupportPlan
    coefficients::CoefficientLearningResult
    active_chi::Dict{PauliPair,ComplexF64}
    target_chi::Dict{PauliPair,ComplexF64}
    assumed_ptm_error::Union{Nothing,Float64}
    assumed_tail_bound::Union{Nothing,Float64}
    propagated_uniform_bound::Union{Nothing,Float64}
end

# The removable diagonal factors follow the same convention as generic peeling
# in learning.jl; this sparse path records graph edges rather than dense corrections.
function _proper_diagonal_restrictions(pair::PauliPair)
    left, right = pair
    support = _union_sites(left, right)
    support_size = length(support)
    support_size <= 1 && return PauliPair[]
    left_codes = _word_codes(left, support)
    right_codes = _word_codes(right, support)
    restrictions = PauliPair[]
    for mask = UInt(1):((UInt(1)<<support_size)-UInt(2))
        retained = Int[]
        removable = true
        for position = 1:support_size
            if !iszero(mask & (UInt(1) << (position - 1)))
                push!(retained, support[position])
            elseif left_codes[position] != right_codes[position]
                removable = false
                break
            end
        end
        removable || continue
        push!(restrictions, (_restrict_word(left, retained), _restrict_word(right, retained)))
    end
    return restrictions
end

function _validate_chi_vertex(pair::PauliPair, nqubits::Int, locality::Int)
    left, right = pair
    isempty(left.sites) ||
        maximum(left.sites) <= nqubits ||
        throw(ArgumentError("chi support contains an output site beyond nqubits"))
    isempty(right.sites) ||
        maximum(right.sites) <= nqubits ||
        throw(ArgumentError("chi support contains an input site beyond nqubits"))
    support = _union_sites(left, right)
    isempty(support) && throw(ArgumentError("the dependent (I,I) chi entry is excluded"))
    length(support) <= locality || throw(ArgumentError("chi support vertex exceeds locality"))
    return pair
end

function _normalize_chi_support(
    nqubits::Int,
    locality::Int,
    support::AbstractVector{PauliPair};
    hermitian::Symbol,
)
    hermitian in (:require, :complete, :ignore) ||
        throw(ArgumentError("hermitian must be :require, :complete, or :ignore"))
    values = unique(PauliPair[_validate_chi_vertex(pair, nqubits, locality) for pair in support])
    isempty(values) && throw(ArgumentError("supplied chi support cannot be empty"))
    value_set = Set(values)
    missing = PauliPair[(pair[2], pair[1]) for pair in values if !((pair[2], pair[1]) in value_set)]
    if hermitian == :require && !isempty(missing)
        throw(ArgumentError("supplied chi support must be transpose closed"))
    elseif hermitian == :complete
        append!(values, missing)
        unique!(values)
    end
    sort!(values; by = _pair_order_key)
    return values
end

function _global_words_on_region(region::Vector{Int})
    words = Vector{PauliWord}(undef, 4^length(region))
    for word in local_pauli_basis(region; include_identity = true)
        words[Int(_packed_local_code(word, region))+1] = word
    end
    return words
end

function _fierz_query_weights(vertex::PauliPair)
    region = _union_sites(vertex[1], vertex[2])
    words = _global_words_on_region(region)
    left_code = _packed_local_code(vertex[1], region)
    right_code = _packed_local_code(vertex[2], region)
    scale = inv(4.0^length(region))
    terms = Tuple{PauliPair,ComplexF64}[]
    for first_index = 0:(length(words)-1)
        first_code = UInt64(first_index)
        second_code = xor(first_code, right_code, left_code)
        phase = _local_trace_phase(first_code, right_code, second_code, left_code, length(region))
        push!(terms, ((words[first_index+1], words[Int(second_code)+1]), scale * phase))
    end
    return region, terms
end

function _support_plan_digest(
    nqubits::Int,
    locality::Int,
    candidate_support::Vector{PauliPair},
    targets::Vector{PauliPair},
    active_vertices::Vector{PauliPair},
    outgoing::Vector{Vector{Int}},
    query_digest::String,
    degree::Int,
    amplification::BigInt,
    support_origin::Symbol,
    selection_fingerprint::String,
)
    io = IOBuffer()
    print(
        io,
        "SuppliedSupportPlan/v1|n=",
        nqubits,
        "|k=",
        locality,
        "|q=",
        query_digest,
        "|d=",
        degree,
        "|D=",
        amplification,
        "|origin=",
        support_origin,
        "|selection=",
        selection_fingerprint,
        '|',
    )
    for collection in (candidate_support, targets, active_vertices)
        print(io, '[')
        for pair in collection
            _write_word_fingerprint!(io, pair[1])
            print(io, '>')
            _write_word_fingerprint!(io, pair[2])
            print(io, ';')
        end
        print(io, ']')
    end
    for neighbours in outgoing
        print(io, join(neighbours, ','), ';')
    end
    return bytes2hex(SHA.sha256(take!(io)))
end

"""
    supplied_support_plan(nqubits, locality, support; ...)

Compile the manuscript's supplied-support diagonal-extension DAG and the
deduplicated `4^|S|` Fierz query closure. The supplied support need not be
downward closed. Optional target subsets automatically include every supplied
ancestor needed to remove diagonal-extension contamination.
"""
function supplied_support_plan(
    nqubits::Integer,
    locality::Integer,
    support::AbstractVector{PauliPair};
    targets::Union{Nothing,AbstractVector{PauliPair}} = nothing,
    hermitian::Symbol = :require,
    support_origin::Symbol = :a_priori,
    selection_fingerprint::AbstractString = "",
)
    n = Int(nqubits)
    k = Int(locality)
    1 <= k <= n || throw(ArgumentError("locality must lie in 1:nqubits"))
    candidates = _normalize_chi_support(n, k, support; hermitian = hermitian)
    target_values = if isnothing(targets)
        copy(candidates)
    else
        # `CoefficientLearningResult` exposes canonical h/G coordinates, so
        # an explicitly selected target family must retain both orientations.
        _normalize_chi_support(n, k, targets; hermitian = :require)
    end
    target_set = Set(target_values)
    all(pair -> (pair[2], pair[1]) in target_set, target_values) || throw(
        ArgumentError(
            "default supplied-support targets must be transpose closed; " *
            "use hermitian=:complete or provide closed targets",
        ),
    )
    candidate_set = Set(candidates)
    all(pair -> pair in candidate_set, target_values) ||
        throw(ArgumentError("every target must belong to the supplied support"))
    sort!(target_values; by = _pair_order_key)

    full_index = Dict(pair => index for (index, pair) in enumerate(candidates))
    full_outgoing = [Int[] for _ in candidates]
    incoming = [Int[] for _ in candidates]
    restriction_counts = Dict{PauliPair,Int}()
    for (extension_index, vertex) in enumerate(candidates)
        for restricted in _proper_diagonal_restrictions(vertex)
            restriction_counts[restricted] = get(restriction_counts, restricted, 0) + 1
            restricted_index = get(full_index, restricted, 0)
            iszero(restricted_index) && continue
            push!(full_outgoing[extension_index], restricted_index)
            push!(incoming[restricted_index], extension_index)
        end
    end
    active_full_indices = Set(full_index[target] for target in target_values)
    frontier = collect(active_full_indices)
    while !isempty(frontier)
        vertex = pop!(frontier)
        for ancestor in incoming[vertex]
            ancestor in active_full_indices && continue
            push!(active_full_indices, ancestor)
            push!(frontier, ancestor)
        end
    end
    active_vertices = candidates[sort!(
        collect(active_full_indices);
        by = index -> _pair_order_key(candidates[index]),
    )]
    vertex_index = Dict(pair => index for (index, pair) in enumerate(active_vertices))
    outgoing = [Int[] for _ in active_vertices]
    for (index, vertex) in enumerate(active_vertices)
        for restricted in _proper_diagonal_restrictions(vertex)
            destination = get(vertex_index, restricted, 0)
            iszero(destination) || push!(outgoing[index], destination)
        end
        sort!(outgoing[index])
    end
    descending = sortperm(
        active_vertices;
        by = pair -> (-length(_union_sites(pair[1], pair[2])), _pair_order_key(pair)),
    )

    weighted_queries = Vector{Vector{Tuple{PauliPair,ComplexF64}}}(undef, length(active_vertices))
    regions = Vector{Vector{Int}}(undef, length(active_vertices))
    query_pairs = PauliPair[]
    for (index, vertex) in enumerate(active_vertices)
        region, terms = _fierz_query_weights(vertex)
        regions[index] = region
        weighted_queries[index] = terms
        append!(query_pairs, first.(terms))
    end
    query_plan = ptm_query_plan(n, k, unique(query_pairs))
    fibres = Vector{SparseFierzFibre}(undef, length(active_vertices))
    for index in eachindex(active_vertices)
        terms = SparseFierzTerm[
            SparseFierzTerm(query_plan.pair_index[pair], weight) for
            (pair, weight) in weighted_queries[index]
        ]
        fibres[index] = SparseFierzFibre(active_vertices[index], Tuple(regions[index]), terms)
    end
    degree = maximum(values(restriction_counts); init = 0)
    amplification = sum(big(degree)^level for level = 0:k)
    origin = Symbol(support_origin)
    selection = String(selection_fingerprint)
    digest = _support_plan_digest(
        n,
        k,
        candidates,
        target_values,
        active_vertices,
        outgoing,
        query_plan.digest,
        degree,
        amplification,
        origin,
        selection,
    )
    return SuppliedSupportPlan(
        n,
        k,
        candidates,
        target_values,
        active_vertices,
        vertex_index,
        fibres,
        outgoing,
        descending,
        query_plan,
        degree,
        amplification,
        origin,
        selection,
        digest,
    )
end

# Candidate support construction and restricted coefficient recovery

"""
Build all chi pairs on the supplied hyperedges, excluding dependent `(I,I)`.
Each edge must list strictly increasing sites and contain at most `locality` sites.
The returned support is deduplicated and deterministically sorted.
"""
function hypergraph_chi_support(nqubits::Integer, locality::Integer, edges)
    n = Int(nqubits)
    k = Int(locality)
    1 <= k <= n || throw(ArgumentError("locality must lie in 1:nqubits"))
    support = PauliPair[]
    identity = PauliWord()
    for supplied_edge in edges
        edge = _validate_region(supplied_edge)
        1 <= length(edge) <= k ||
            throw(ArgumentError("hyperedges must be nonempty and at most k-local"))
        maximum(edge) <= n || throw(ArgumentError("hyperedge exceeds nqubits"))
        words = local_pauli_basis(edge; include_identity = true)
        for left in words, right in words
            left == identity && right == identity && continue
            push!(support, (left, right))
        end
    end
    unique!(support)
    sort!(support; by = _pair_order_key)
    return support
end

"""
Build a chi candidate set from Hamiltonian words and dissipative pairs, including
reverse pairs and nonidentity anticommutator-product coordinates. This constructs
an algebraic candidate set from supplied information rather than estimating support.
"""
function chi_candidate_support(
    nqubits::Integer,
    locality::Integer,
    hamiltonian_words,
    dissipative_pairs,
)
    n = Int(nqubits)
    k = Int(locality)
    identity = PauliWord()
    support = PauliPair[]
    for word in hamiltonian_words
        pair1 = (word, identity)
        _validate_chi_vertex(pair1, n, k)
        push!(support, pair1, (identity, word))
    end
    for pair in dissipative_pairs
        _validate_chi_vertex(pair, n, k)
        push!(support, pair, (pair[2], pair[1]))
        _, product = _multiply_pauli_words(pair[2], pair[1])
        if !isempty(product.sites)
            push!(support, (product, identity), (identity, product))
        end
    end
    unique!(support)
    sort!(support; by = _pair_order_key)
    return support
end

"""Evaluate only the supplied plan's Fierz fibres from the required PTM derivatives."""
function local_chi_marginals(ptm::PTMDerivativeEstimate, plan::SuppliedSupportPlan)
    ptm.nqubits == plan.nqubits && ptm.locality == plan.locality ||
        throw(ArgumentError("PTM derivative table and supplied-support plan differ"))
    marginals = Dict{PauliPair,ComplexF64}()
    for fibre in plan.fibres
        total = 0.0 + 0.0im
        for term in fibre.terms
            query = plan.query_plan.pairs[term.ptm_index]
            haskey(ptm.values, query) ||
                throw(ArgumentError("PTM derivative table is missing a planned query"))
            total += term.weight * ptm.values[query]
        end
        marginals[fibre.vertex] = total
    end
    return marginals
end

function _extract_sparse_hamiltonian_and_dissipative(chi::Dict{PauliPair,ComplexF64})
    identity = PauliWord()
    hamiltonian_words = Set{PauliWord}()
    for (left, right) in keys(chi)
        isempty(right.sites) && !isempty(left.sites) && push!(hamiltonian_words, left)
        isempty(left.sites) && !isempty(right.sites) && push!(hamiltonian_words, right)
    end
    hamiltonian = Dict{PauliWord,Float64}()
    residual = 0.0
    for word in hamiltonian_words
        raw =
            (im / 2) *
            (get(chi, (word, identity), 0.0 + 0.0im) - get(chi, (identity, word), 0.0 + 0.0im))
        residual = max(residual, abs(imag(raw)))
        hamiltonian[word] = real(raw)
    end
    dissipative = Dict{PauliPair,ComplexF64}()
    for ((left, right), raw) in chi
        isempty(left.sites) && continue
        isempty(right.sites) && continue
        reverse = get(chi, (right, left), 0.0 + 0.0im)
        residual = max(residual, abs(raw - conj(reverse)) / 2)
        dissipative[(left, right)] = raw
    end
    return hamiltonian, dissipative, residual
end

"""
Recover active chi coordinates by descending graph elimination, then extract the
target coefficients into a `SuppliedSupportLearningResult`. Optional PTM-error and
tail bounds must be supplied together and produce a conditional propagated bound.
"""
function recover_supplied_support_coefficients(
    ptm::PTMDerivativeEstimate,
    plan::SuppliedSupportPlan;
    ptm_error_bound::Union{Nothing,Real} = nothing,
    tail_bound::Union{Nothing,Real} = nothing,
)
    marginals = local_chi_marginals(ptm, plan)
    corrections = zeros(ComplexF64, length(plan.active_vertices))
    active_chi = Dict{PauliPair,ComplexF64}()
    for index in plan.descending_order
        vertex = plan.active_vertices[index]
        coefficient = marginals[vertex] - corrections[index]
        active_chi[vertex] = coefficient
        for destination in plan.outgoing[index]
            corrections[destination] += coefficient
        end
    end
    target_chi = Dict(pair => active_chi[pair] for pair in plan.targets)
    hamiltonian, dissipative, residual = _extract_sparse_hamiltonian_and_dissipative(target_chi)
    coefficient_result = CoefficientLearningResult(
        plan.nqubits,
        plan.locality,
        ptm,
        marginals,
        target_chi,
        hamiltonian,
        dissipative,
        residual,
    )
    epsilon = isnothing(ptm_error_bound) ? nothing : Float64(ptm_error_bound)
    tail = isnothing(tail_bound) ? nothing : Float64(tail_bound)
    if xor(isnothing(epsilon), isnothing(tail))
        throw(ArgumentError("ptm_error_bound and tail_bound must be supplied together"))
    end
    if !isnothing(epsilon)
        isfinite(epsilon) && epsilon >= 0 ||
            throw(ArgumentError("ptm_error_bound must be finite and nonnegative"))
        isfinite(tail) && tail >= 0 ||
            throw(ArgumentError("tail_bound must be finite and nonnegative"))
    end
    # This is the manuscript's conditional inside-support bound
    # D_Ω(ε_L+ρ_Ω). It is not a data-derived confidence interval and
    # does not include an outside-support threshold τ.
    propagated = isnothing(epsilon) ? nothing : Float64(plan.amplification) * (epsilon + tail)
    return SuppliedSupportLearningResult(
        plan,
        coefficient_result,
        active_chi,
        target_chi,
        epsilon,
        tail,
        propagated,
    )
end

"""
    learn_supplied_support_coefficients(dataset, plan; degree, groups=5, ...)

Estimate the planned PTM traces, fit endpoint derivatives, and recover the supplied
support. Returns a `SuppliedSupportLearningResult`; extra keywords supply bounds.
"""
function learn_supplied_support_coefficients(
    dataset::ProcessShadowDataset,
    plan::SuppliedSupportPlan;
    degree::Integer,
    groups::Integer = 5,
    exact_zero::Bool = true,
    trace_preservation::Bool = true,
    exact_intercept::Bool = true,
    threaded::Bool = true,
    kwargs...,
)
    traces = estimate_ptm_time_traces(
        dataset,
        plan.query_plan;
        groups = groups,
        exact_zero = exact_zero,
        trace_preservation = trace_preservation,
        threaded = threaded,
    )
    ptm = estimate_ptm_derivatives(traces; degree = degree, exact_intercept = exact_intercept)
    return recover_supplied_support_coefficients(ptm, plan; kwargs...)
end

"""
Project the target coefficient result using the generic local-GKSL projection.
The supplied-support graph does not itself restrict PSD regions; pass projection
keywords such as `active_regions` explicitly when that restriction is intended.
"""
function project_to_valid_lindbladian(result::SuppliedSupportLearningResult; kwargs...)
    return project_to_valid_lindbladian(result.coefficients; kwargs...)
end
