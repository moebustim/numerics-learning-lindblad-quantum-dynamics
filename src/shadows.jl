# Process-shadow experiment design, deterministic shot streams, and overlap estimates.
# Uses the local model and trajectory interface defined by the preceding includes.

# Experiment protocols and stable shot identities

"""Interface for single-qubit input or measurement ensembles."""
abstract type AbstractLocalPauliEnsemble end

"""The uniform single-qubit ensemble over the `X`, `Y`, and `Z` axes."""
struct UniformPauli3 <: AbstractLocalPauliEnsemble end

"""Input and output ensembles for a classical process-shadow experiment."""
struct ProcessShadowProtocol{I<:AbstractLocalPauliEnsemble,M<:AbstractLocalPauliEnsemble}
    input_ensemble::I
    measurement_ensemble::M

    function ProcessShadowProtocol(
        input_ensemble::I,
        measurement_ensemble::M,
    ) where {I<:AbstractLocalPauliEnsemble,M<:AbstractLocalPauliEnsemble}
        input_ensemble isa UniformPauli3 && measurement_ensemble isa UniformPauli3 ||
            throw(ArgumentError("only UniformPauli3 input and measurement ensembles are supported"))
        return new{I,M}(input_ensemble, measurement_ensemble)
    end
end

ProcessShadowProtocol() = ProcessShadowProtocol(UniformPauli3(), UniformPauli3())

"""
    ProcessShadowDesign(times, shots_per_time)

An explicit allocation of shots to evolution times. `shots_per_time` may be a
single integer or one count per time. Records carry both the integer time id
and its floating-point value; estimators group by id.
Simulation accepts unsorted or repeated time values; derivative-learning routines
require distinct times and sort them before fitting.
"""
struct ProcessShadowDesign
    times::Vector{Float64}
    shots_per_time::Vector{Int}

    function ProcessShadowDesign(times::Vector{Float64}, shots_per_time::Vector{Int})
        isempty(times) && throw(ArgumentError("at least one evolution time is required"))
        length(times) == length(shots_per_time) ||
            throw(DimensionMismatch("shots_per_time must have one entry per time"))
        all(time -> isfinite(time) && time >= 0, times) ||
            throw(ArgumentError("evolution times must be finite and nonnegative"))
        all(>(0), shots_per_time) ||
            throw(ArgumentError("every time must receive at least one shot"))
        return new(copy(times), copy(shots_per_time))
    end
end

"""
    ShotKey(replicate, time_id, within_time_index)

A stable logical identity for one process-shadow channel use.  The key is
independent of chunk boundaries and of the number of shots allocated to other
times, which makes monolithic, resumed, and cluster-sharded runs generate the
same random experiment.  Version 2 packs the key into the public `shot_id`
field using 16 bits each for `replicate - 1` and `time_id - 1`, followed by 32
bits for the one-based within-time index.
"""
struct ShotKey
    replicate::UInt32
    time_id::UInt32
    within_time_index::UInt64

    function ShotKey(replicate::Integer, time_id::Integer, within_time_index::Integer)
        1 <= replicate <= 0x1_0000 || throw(ArgumentError("replicate must lie in 1:65536"))
        1 <= time_id <= 0x1_0000 || throw(ArgumentError("time_id must lie in 1:65536"))
        1 <= within_time_index <= typemax(UInt32) ||
            throw(ArgumentError("within_time_index must lie in 1:2^32-1"))
        return new(UInt32(replicate), UInt32(time_id), UInt64(within_time_index))
    end
end

Base.:(==)(left::ShotKey, right::ShotKey) =
    left.replicate == right.replicate &&
    left.time_id == right.time_id &&
    left.within_time_index == right.within_time_index
Base.hash(key::ShotKey, seed::UInt) =
    hash(key.within_time_index, hash(key.time_id, hash(key.replicate, seed)))

"""Encode a validated `ShotKey` as its stable `UInt64` record identifier."""
function shot_id(key::ShotKey)
    replicate_bits = UInt64(key.replicate - UInt32(1)) << 48
    time_bits = UInt64(key.time_id - UInt32(1)) << 32
    return replicate_bits | time_bits | key.within_time_index
end

"""Decode a packed record identifier, rejecting an invalid zero shot index."""
function shot_key(identifier::Integer)
    0 <= identifier <= typemax(UInt64) ||
        throw(ArgumentError("shot id is outside the UInt64 range"))
    value = UInt64(identifier)
    within_time_index = value & UInt64(0xffff_ffff)
    iszero(within_time_index) &&
        throw(ArgumentError("shot id encodes an invalid zero within-time index"))
    time_id = ((value >> 32) & UInt64(0xffff)) + UInt64(1)
    replicate = ((value >> 48) & UInt64(0xffff)) + UInt64(1)
    return ShotKey(replicate, time_id, within_time_index)
end

function ProcessShadowDesign(times::AbstractVector{<:Real}, shots_per_time::Integer)
    return ProcessShadowDesign(times, fill(Int(shots_per_time), length(times)))
end

function ProcessShadowDesign(
    times::AbstractVector{<:Real},
    shots_per_time::AbstractVector{<:Integer},
)
    time_values = Float64[times...]
    counts = Int[shots_per_time...]
    return ProcessShadowDesign(time_values, counts)
end

"""
A planned channel use: input axes/signs, output axes, and independent trajectory
and measurement seeds. Construct these reproducibly with `draw_shot_specs`.
"""
struct ProcessShadowShot
    shot_id::UInt64
    time_id::Int
    time::Float64
    input_axes::Vector{PauliAxis}
    input_eigenvalues::Vector{Int8}
    output_axes::Vector{PauliAxis}
    trajectory_seed::UInt64
    measurement_seed::UInt64
end

Base.:(==)(left::ProcessShadowShot, right::ProcessShadowShot) =
    left.shot_id == right.shot_id &&
    left.time_id == right.time_id &&
    isequal(left.time, right.time) &&
    left.input_axes == right.input_axes &&
    left.input_eigenvalues == right.input_eigenvalues &&
    left.output_axes == right.output_axes &&
    left.trajectory_seed == right.trajectory_seed &&
    left.measurement_seed == right.measurement_seed

"""Acquisition outcome stored in each record: `SHOT_OK` or `SHOT_FAILED`."""
@enum ShotStatus::UInt8 begin
    SHOT_OK = 0x00
    SHOT_FAILED = 0x01
end

"""A compact classical process-shadow record; no statevector is retained."""
struct ProcessShadowRecord
    shot_id::UInt64
    time_id::Int
    time::Float64
    input_axes::Vector{PauliAxis}
    input_eigenvalues::Vector{Int8}
    output_axes::Vector{PauliAxis}
    outcomes::Vector{Int8}
    trajectory_seed::UInt64
    measurement_seed::UInt64
    status::ShotStatus
end

Base.:(==)(left::ProcessShadowRecord, right::ProcessShadowRecord) =
    left.shot_id == right.shot_id &&
    left.time_id == right.time_id &&
    isequal(left.time, right.time) &&
    left.input_axes == right.input_axes &&
    left.input_eigenvalues == right.input_eigenvalues &&
    left.output_axes == right.output_axes &&
    left.outcomes == right.outcomes &&
    left.trajectory_seed == right.trajectory_seed &&
    left.measurement_seed == right.measurement_seed &&
    left.status == right.status

const PROCESS_SHADOW_SCHEMA_VERSION = UInt16(2)
const PROCESS_SHADOW_RNG_VERSION = UInt16(2)

"""
In-memory records with their physical model, experiment design, random-stream
identity, and runtime versions. No trajectory statevectors are retained.
"""
struct ProcessShadowDataset{P<:ProcessShadowProtocol,B<:AbstractLindbladianBackend}
    schema_version::UInt16
    rng_version::UInt16
    nqubits::Int
    root_seed::UInt64
    replicate::UInt32
    model::LocalLindbladian
    backend::B
    protocol::P
    design::ProcessShadowDesign
    records::Vector{ProcessShadowRecord}
    julia_version::VersionNumber
    backend_package_versions::NamedTuple
end

# Deterministic experiment generation and trajectory simulation

# SplitMix64 is used only as a stable, thread-independent key derivation. Each
# stochastic component receives its own MersenneTwister stream.
function _splitmix64(value::UInt64)
    z = value + 0x9e3779b97f4a7c15
    z = xor(z, z >> 30) * 0xbf58476d1ce4e5b9
    z = xor(z, z >> 27) * 0x94d049bb133111eb
    return xor(z, z >> 31)
end

function _domain_seed(root_seed::UInt64, shot_id::UInt64, domain::UInt64)
    return _splitmix64(xor(_splitmix64(xor(root_seed, shot_id)), domain))
end

function _draw_axis(rng::AbstractRNG, ::UniformPauli3)
    return PauliAxis(rand(rng, 1:3))
end

function _draw_shot_spec(
    design::ProcessShadowDesign,
    nqubits::Int,
    key::ShotKey,
    protocol::ProcessShadowProtocol,
    root_seed::UInt64,
)
    time_id = Int(key.time_id)
    1 <= time_id <= length(design.times) || throw(BoundsError(design.times, time_id))
    key.within_time_index <= design.shots_per_time[time_id] ||
        throw(BoundsError(1:design.shots_per_time[time_id], key.within_time_index))
    identifier = shot_id(key)
    protocol_seed = _domain_seed(root_seed, identifier, 0x70726f746f636f6c)
    rng = MersenneTwister(UInt(protocol_seed))
    input_axes = [_draw_axis(rng, protocol.input_ensemble) for _ = 1:nqubits]
    input_eigenvalues = [rand(rng, Bool) ? Int8(1) : Int8(-1) for _ = 1:nqubits]
    output_axes = [_draw_axis(rng, protocol.measurement_ensemble) for _ = 1:nqubits]
    trajectory_seed = _domain_seed(root_seed, identifier, 0x7472616a6563746f)
    measurement_seed = _domain_seed(root_seed, identifier, 0x6d6561737572656d)
    return ProcessShadowShot(
        identifier,
        time_id,
        design.times[time_id],
        input_axes,
        input_eigenvalues,
        output_axes,
        trajectory_seed,
        measurement_seed,
    )
end

"""
    draw_shot_specs(design, nqubits; replicate=1, ...)

Draw every randomized shot setting before backend evolution. Random streams
are functions only of the root seed and stable `ShotKey`, not of thread or
chunk scheduling.
"""
function draw_shot_specs(
    design::ProcessShadowDesign,
    nqubits::Integer;
    protocol::ProcessShadowProtocol = ProcessShadowProtocol(),
    seed::Integer = 0,
    replicate::Integer = 1,
)
    n = Int(nqubits)
    n > 0 || throw(ArgumentError("nqubits must be positive"))
    root_seed = UInt64(seed)
    total_shots = sum(design.shots_per_time)
    specs = Vector{ProcessShadowShot}(undef, total_shots)
    shot_index = 0
    for time_id in eachindex(design.times)
        for within_time_index = 1:design.shots_per_time[time_id]
            shot_index += 1
            specs[shot_index] = _draw_shot_spec(
                design,
                n,
                ShotKey(replicate, time_id, within_time_index),
                protocol,
                root_seed,
            )
        end
    end
    return specs
end

"""
    draw_shot_specs(design, nqubits, time_id, indices; replicate=1, ...)

Draw a stable contiguous or arbitrary subset of one time stratum. This is the
production chunking API; concatenating disjoint index ranges is bit-for-bit
identical to drawing the corresponding part of a monolithic design.
"""
function draw_shot_specs(
    design::ProcessShadowDesign,
    nqubits::Integer,
    time_id::Integer,
    indices;
    protocol::ProcessShadowProtocol = ProcessShadowProtocol(),
    seed::Integer = 0,
    replicate::Integer = 1,
)
    n = Int(nqubits)
    n > 0 || throw(ArgumentError("nqubits must be positive"))
    time_position = Int(time_id)
    1 <= time_position <= length(design.times) || throw(BoundsError(design.times, time_position))
    index_values = Int[indices...]
    allunique(index_values) || throw(ArgumentError("within-time indices must be unique"))
    all(index -> 1 <= index <= design.shots_per_time[time_position], index_values) ||
        throw(BoundsError(1:design.shots_per_time[time_position], index_values))
    root_seed = UInt64(seed)
    return [
        _draw_shot_spec(design, n, ShotKey(replicate, time_position, index), protocol, root_seed)
        for index in index_values
    ]
end

"""Simulate one preparation-evolution-measurement channel use."""
function simulate_process_shadow(
    compiled::AbstractCompiledLindbladian,
    shot::ProcessShadowShot;
    backend::AbstractLindbladianBackend = QuantumOpticsBackend(),
)
    initial_state = prepare_input_state(compiled, shot.input_axes, shot.input_eigenvalues)
    final_state =
        simulate_trajectory(compiled, initial_state, shot.time, shot.trajectory_seed, backend)
    outcomes = measure_pauli_product(compiled, final_state, shot.output_axes, shot.measurement_seed)
    return ProcessShadowRecord(
        shot.shot_id,
        shot.time_id,
        shot.time,
        shot.input_axes,
        shot.input_eigenvalues,
        shot.output_axes,
        outcomes,
        shot.trajectory_seed,
        shot.measurement_seed,
        SHOT_OK,
    )
end

function _simulate_specs(
    compiled::AbstractCompiledLindbladian,
    specs::AbstractVector{ProcessShadowShot},
    backend::AbstractLindbladianBackend;
    threaded::Bool,
)
    records = Vector{ProcessShadowRecord}(undef, length(specs))
    if threaded && Threads.nthreads() > 1
        Threads.@threads for index in eachindex(specs)
            records[index] = simulate_process_shadow(compiled, specs[index]; backend = backend)
        end
    else
        for index in eachindex(specs)
            records[index] = simulate_process_shadow(compiled, specs[index]; backend = backend)
        end
    end
    return records
end

"""
    simulate_process_shadows(compiled, specs; backend, threaded)

Run a pre-drawn collection of shot settings and return records in the same
order. This is the comparison hook for future backends: the preparation,
evolution time, output basis, and all random seeds remain identical.
"""
function simulate_process_shadows(
    compiled::AbstractCompiledLindbladian,
    specs::AbstractVector{ProcessShadowShot};
    backend::AbstractLindbladianBackend = QuantumOpticsBackend(),
    threaded::Bool = true,
)
    return _simulate_specs(compiled, specs, backend; threaded = threaded)
end

function simulate_process_shadows(
    model::LocalLindbladian,
    specs::AbstractVector{ProcessShadowShot};
    backend::AbstractLindbladianBackend = QuantumOpticsBackend(),
    threaded::Bool = true,
)
    compiled = compile_model(model, backend)
    return simulate_process_shadows(compiled, specs; backend = backend, threaded = threaded)
end

"""
    simulate_process_shadows(model, design; backend, protocol, seed, threaded)

Generate a schema-versioned in-memory dataset. Shot settings and RNG streams
are derived solely from `(seed, shot_id)`, so record order is independent of
thread scheduling.
"""
function simulate_process_shadows(
    model::LocalLindbladian,
    design::ProcessShadowDesign;
    backend::AbstractLindbladianBackend = QuantumOpticsBackend(),
    protocol::ProcessShadowProtocol = ProcessShadowProtocol(),
    seed::Integer = 0,
    replicate::Integer = 1,
    threaded::Bool = true,
)
    model_snapshot =
        LocalLindbladian(model.nqubits; hamiltonian = model.hamiltonian, jumps = model.jumps)
    design_snapshot = ProcessShadowDesign(design.times, design.shots_per_time)
    compiled = compile_model(model_snapshot, backend)
    specs = draw_shot_specs(
        design_snapshot,
        model_snapshot.nqubits;
        protocol = protocol,
        seed = seed,
        replicate = replicate,
    )
    records = _simulate_specs(compiled, specs, backend; threaded = threaded)
    return ProcessShadowDataset(
        PROCESS_SHADOW_SCHEMA_VERSION,
        PROCESS_SHADOW_RNG_VERSION,
        model_snapshot.nqubits,
        UInt64(seed),
        UInt32(replicate),
        model_snapshot,
        backend,
        protocol,
        design_snapshot,
        records,
        VERSION,
        backend_package_versions(backend),
    )
end

function simulate_process_shadows(
    model::LocalLindbladian,
    times::AbstractVector{<:Real};
    shots_per_time::Union{Integer,AbstractVector{<:Integer}},
    kwargs...,
)
    design = ProcessShadowDesign(times, shots_per_time)
    return simulate_process_shadows(model, design; kwargs...)
end

# Single-shot estimators and deterministic median-of-means aggregation

function _validate_word_for_record(word::PauliWord, record::ProcessShadowRecord)
    number_of_qubits = length(record.input_axes)
    isempty(word.sites) ||
        maximum(word.sites) <= number_of_qubits ||
        throw(ArgumentError("Pauli query contains a site outside the record"))
end

"""
    shadow_value(record, P, Q)

The unbiased single-shot estimator of
`2^-n * tr(P * E_t(Q))` for the uniform Pauli process-shadow protocol. A basis
mismatch contributes zero. Identity factors impose no match and contribute no
sign. In particular there is no extra factor `1/2` and no transpose sign for
`Y` in this direct prepare/evolve/measure representation.
"""
function shadow_value(
    record::ProcessShadowRecord,
    output_word::PauliWord,
    input_word::PauliWord,
    ::ProcessShadowProtocol = ProcessShadowProtocol(),
)
    record.status == SHOT_OK || throw(ArgumentError("cannot estimate from a failed shot"))
    _validate_word_for_record(output_word, record)
    _validate_word_for_record(input_word, record)
    value = 3.0^(length(output_word.sites) + length(input_word.sites))
    for (site, axis) in zip(output_word.sites, output_word.axes)
        record.output_axes[site] == axis || return 0.0
        value *= record.outcomes[site]
    end
    for (site, axis) in zip(input_word.sites, input_word.axes)
        record.input_axes[site] == axis || return 0.0
        value *= record.input_eigenvalues[site]
    end
    return value
end

function _median(values::Vector{Float64})
    sorted = sort(values)
    middle = length(sorted) ÷ 2
    return isodd(length(sorted)) ? sorted[middle+1] : (sorted[middle] + sorted[middle+1]) / 2
end

"""
    estimate_overlap(records, P, Q; groups=1)

Estimate one process Pauli-transfer-matrix overlap. `groups=1` is the sample
mean; larger values use a deterministic median of means after sorting by shot
id. Mixing records from different integer time ids is rejected.
"""
function estimate_overlap(
    records::AbstractVector{ProcessShadowRecord},
    output_word::PauliWord,
    input_word::PauliWord;
    groups::Integer = 1,
    protocol::ProcessShadowProtocol = ProcessShadowProtocol(),
)
    isempty(records) && throw(ArgumentError("at least one record is required"))
    first_record = first(records)
    time_id = first_record.time_id
    time_value = first_record.time
    number_of_qubits = length(first_record.input_axes)
    seen_shot_ids = Set{UInt64}()
    for record in records
        record.time_id == time_id ||
            throw(ArgumentError("records from different time ids cannot be mixed"))
        isequal(record.time, time_value) ||
            throw(ArgumentError("records with the same time id must have the same time value"))
        record.status == SHOT_OK ||
            throw(ArgumentError("failed shots must be handled before estimation"))
        length(record.input_axes) == number_of_qubits &&
        length(record.input_eigenvalues) == number_of_qubits &&
        length(record.output_axes) == number_of_qubits &&
        length(record.outcomes) == number_of_qubits ||
            throw(DimensionMismatch("all record fields must use the same qubit count"))
        record.shot_id in seen_shot_ids &&
            throw(ArgumentError("duplicate shot ids cannot be combined"))
        push!(seen_shot_ids, record.shot_id)
    end
    number_of_groups = Int(groups)
    1 <= number_of_groups <= length(records) ||
        throw(ArgumentError("groups must lie between 1 and the number of records"))

    order = sortperm(records; by = record -> record.shot_id)
    sums = zeros(Float64, number_of_groups)
    counts = zeros(Int, number_of_groups)
    for (rank, index) in enumerate(order)
        group = mod1(rank, number_of_groups)
        sums[group] += shadow_value(records[index], output_word, input_word, protocol)
        counts[group] += 1
    end
    means = sums ./ counts
    return number_of_groups == 1 ? means[1] : _median(means)
end

"""Return the records at one integer design time id, preserving stored order."""
function records_at_time(dataset::ProcessShadowDataset, time_id::Integer)
    1 <= time_id <= length(dataset.design.times) ||
        throw(BoundsError(dataset.design.times, time_id))
    return [record for record in dataset.records if record.time_id == time_id]
end

function estimate_overlap(
    dataset::ProcessShadowDataset,
    time_id::Integer,
    output_word::PauliWord,
    input_word::PauliWord;
    kwargs...,
)
    return estimate_overlap(
        records_at_time(dataset, time_id),
        output_word,
        input_word;
        protocol = dataset.protocol,
        kwargs...,
    )
end

"""
    estimate_overlaps(records, output_words, input_words; kwargs...)
    estimate_overlaps(dataset, time_id, output_words, input_words; kwargs...)

Estimate all requested overlaps in a dense matrix whose rows index output words
and columns index input words. Keywords are forwarded to `estimate_overlap`.
"""
function estimate_overlaps(
    records::AbstractVector{ProcessShadowRecord},
    output_words::AbstractVector{PauliWord},
    input_words::AbstractVector{PauliWord};
    kwargs...,
)
    return [
        estimate_overlap(records, output_word, input_word; kwargs...) for
        output_word in output_words, input_word in input_words
    ]
end

function estimate_overlaps(
    dataset::ProcessShadowDataset,
    time_id::Integer,
    output_words::AbstractVector{PauliWord},
    input_words::AbstractVector{PauliWord};
    kwargs...,
)
    return estimate_overlaps(
        records_at_time(dataset, time_id),
        output_words,
        input_words;
        protocol = dataset.protocol,
        kwargs...,
    )
end
