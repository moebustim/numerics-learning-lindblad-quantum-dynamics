"""
Durable, restartable process-shadow production infrastructure.

The scientific identity of a shot is `ShotKey(replicate, time_id,
within_time_index)`.  Chunk files are immutable, columnar HDF5 artifacts with
an external SHA-256 checksum.  A run manifest separates scientific
configuration (whose hash must agree across shards) from execution metadata.
No Julia object serialization is used.
"""

# Uses the model, backend, and shadow layers included above.
# Completed chunks are retained by the shard workflow; the direct writer can replace files.

# Storage schemas and run/chunk metadata

const SHADOW_RUN_MANIFEST_VERSION = UInt16(2)
const SHADOW_CHUNK_SCHEMA_VERSION = UInt16(1)

"""
Scientific configuration and execution provenance for one durable run.
Use `create_run_manifest` or `read_run_manifest` to construct validated metadata.
The stored arrays and dictionaries should be treated as frozen configuration.
"""
struct ShadowRunManifest
    manifest_version::UInt16
    process_schema_version::UInt16
    rng_version::UInt16
    run_id::UUID
    config_hash::String
    model_hash::String
    model_spec::Dict{String,Any}
    nqubits::Int
    locality::Int
    times::Vector{Float64}
    shots_per_time::Vector{Int}
    chunk_size::Int
    replicates::Vector{Int}
    root_seed::UInt64
    protocol_name::String
    backend_name::String
    backend_options::Dict{String,String}
    created_at_utc::String
    git_commit::String
    git_dirty::Bool
    source_sha256::String
    manifest_sha256::String
    julia_version::String
    package_versions::Dict{String,String}
    system::Dict{String,String}
    command::Vector{String}
end

"""Identity of one replicate/time chunk with inclusive within-time index bounds."""
struct ShadowChunkDescriptor
    run_id::UUID
    config_hash::String
    replicate::Int
    time_id::Int
    time::Float64
    first_index::Int
    last_index::Int
    nqubits::Int
    root_seed::UInt64
end

"""A chunk descriptor, its classical records and error strings, and file checksum."""
struct ShadowChunk
    descriptor::ShadowChunkDescriptor
    records::Vector{ProcessShadowRecord}
    errors::Vector{String}
    checksum::String
end

# Stable physical-model representation and reconstruction

function _float_token(value::Float64)
    return string(reinterpret(UInt64, value), base = 16, pad = 16)
end

function _write_word_fingerprint!(io::IO, word::PauliWord)
    print(io, length(word.sites), ':')
    for (site, axis) in zip(word.sites, word.axes)
        print(io, site, '/', UInt8(axis), ',')
    end
    return io
end

function _write_operator_fingerprint!(
    io::IO,
    operator::AbstractLocalOperator;
    expansion_tolerance::Float64,
)
    print(io, "region=", join(operator.region, ','), ';')
    terms = _operator_terms(operator; atol = expansion_tolerance)
    # LazySum accumulation follows term order, so retain it in the digest to
    # bind floating-point trajectory replay, not just the mathematical sum.
    for term in terms
        _write_word_fingerprint!(io, term.word)
        print(
            io,
            '@',
            _float_token(real(term.coefficient)),
            '+',
            _float_token(imag(term.coefficient)),
            "i;",
        )
    end
    return io
end

"""
A deterministic digest of the validated, ordered physical model.
Term and jump order are retained to bind trajectory replay for a fixed random
stream; mathematically equivalent reorderings need not have the same digest.
"""
function model_fingerprint(model::LocalLindbladian; expansion_tolerance::Real = 0.0)
    tolerance = Float64(expansion_tolerance)
    isfinite(tolerance) && tolerance >= 0 ||
        throw(ArgumentError("expansion_tolerance must be finite and nonnegative"))
    validated =
        LocalLindbladian(model.nqubits; hamiltonian = model.hamiltonian, jumps = model.jumps)
    io = IOBuffer()
    print(io, "n=", validated.nqubits, "|H=")
    for operator in validated.hamiltonian
        _write_operator_fingerprint!(io, operator; expansion_tolerance = tolerance)
        print(io, '|')
    end
    print(io, "J=")
    # MCWF channel selection is order-sensitive for a fixed random stream.
    # Preserve the exact unraveling order rather than treating jump ids as a
    # canonical sorting key.
    for jump in validated.jumps
        print(io, jump.id, '@', _float_token(jump.rate), ':')
        _write_operator_fingerprint!(io, jump.operator; expansion_tolerance = tolerance)
        print(io, '|')
    end
    return bytes2hex(SHA.sha256(take!(io)))
end

function _operator_dictionary(operator::PauliLocalOperator)
    return Dict{String,Any}(
        "kind" => "pauli",
        "region" => copy(operator.region),
        "terms" => [
            Dict{String,Any}(
                "coefficient_re_hex" => _float_token(real(term.coefficient)),
                "coefficient_im_hex" => _float_token(imag(term.coefficient)),
                "sites" => collect(term.word.sites),
                "axes" => Int[UInt8(axis) for axis in term.word.axes],
            ) for term in operator.terms
        ],
    )
end

function _operator_dictionary(operator::DenseLocalOperator)
    return Dict{String,Any}(
        "kind" => "dense",
        "region" => copy(operator.region),
        "rows" => size(operator.matrix, 1),
        "real_hex" => [_float_token(real(value)) for value in vec(operator.matrix)],
        "imag_hex" => [_float_token(imag(value)) for value in vec(operator.matrix)],
    )
end

function _model_dictionary(model::LocalLindbladian)
    return Dict{String,Any}(
        "nqubits" => model.nqubits,
        "hamiltonian" => [_operator_dictionary(operator) for operator in model.hamiltonian],
        "jumps" => [
            Dict{String,Any}(
                "id" => Int(jump.id),
                "rate_hex" => _float_token(jump.rate),
                "operator" => _operator_dictionary(jump.operator),
            ) for jump in model.jumps
        ],
    )
end

_float_from_token(value::AbstractString) = reinterpret(Float64, parse(UInt64, value, base = 16))

function _operator_from_dictionary(values::AbstractDict)
    region = Int[values["region"]...]
    if values["kind"] == "pauli"
        terms = PauliTerm[]
        for term in values["terms"]
            coefficient = complex(
                _float_from_token(term["coefficient_re_hex"]),
                _float_from_token(term["coefficient_im_hex"]),
            )
            axes = PauliAxis.(UInt8[term["axes"]...])
            push!(terms, PauliTerm(coefficient, PauliWord(Int[term["sites"]...], axes)))
        end
        return PauliLocalOperator(region, terms)
    elseif values["kind"] == "dense"
        rows = Int(values["rows"])
        real_values = _float_from_token.(String[values["real_hex"]...])
        imag_values = _float_from_token.(String[values["imag_hex"]...])
        matrix = reshape(complex.(real_values, imag_values), rows, rows)
        return DenseLocalOperator(region, matrix)
    end
    throw(ArgumentError("unsupported operator kind in run manifest"))
end

"""Reconstruct the exact ordered local model stored in a run manifest."""
function model_from_manifest(manifest::ShadowRunManifest)
    values = manifest.model_spec
    hamiltonian = AbstractLocalOperator[
        _operator_from_dictionary(operator) for operator in values["hamiltonian"]
    ]
    jumps = LocalJump[]
    for jump in values["jumps"]
        push!(
            jumps,
            LocalJump(
                _operator_from_dictionary(jump["operator"]);
                rate = _float_from_token(jump["rate_hex"]),
                id = Int(jump["id"]),
            ),
        )
    end
    model = LocalLindbladian(Int(values["nqubits"]); hamiltonian = hamiltonian, jumps = jumps)
    tolerance =
        haskey(manifest.backend_options, "expansion_tolerance") ?
        parse(Float64, manifest.backend_options["expansion_tolerance"]) : 0.0
    model_fingerprint(model; expansion_tolerance = tolerance) == manifest.model_hash ||
        throw(ArgumentError("manifest model payload does not match its fingerprint"))
    return model
end

function _backend_options(backend::AbstractLindbladianBackend)
    return Dict{String,String}("type" => string(nameof(typeof(backend))))
end

function _backend_options(backend::QuantumOpticsBackend)
    options = Dict{String,String}(
        "type" => "QuantumOpticsBackend",
        "expansion_tolerance" => repr(backend.expansion_tolerance),
        "precompute_effective_hamiltonian" => repr(backend.precompute_effective_hamiltonian),
    )
    for (key, value) in pairs(backend.solver_options)
        value isa Union{Bool,Integer,AbstractFloat,AbstractString,Symbol} || throw(
            ArgumentError(
                "production manifests support only scalar backend options; " *
                "unsupported option $(key)::$(typeof(value))",
            ),
        )
        value isa AbstractFloat &&
            !isfinite(value) &&
            throw(ArgumentError("backend option $key must be finite"))
        options[string(key)] = repr(value)
    end
    return options
end

# Source/dependency provenance and scientific-configuration identity

function _file_sha256(path::AbstractString)
    return open(path, "r") do io
        bytes2hex(SHA.sha256(io))
    end
end

function _repository_metadata(repository::AbstractString)
    commit = "unavailable"
    dirty = true
    source_hash = "unavailable"
    try
        commit = readchomp(`git -C $repository rev-parse HEAD`)
        dirty = !isempty(readchomp(`git -C $repository status --porcelain`))
        # Hash the version-controlled source snapshot only. Scheduler logs and
        # other untracked runtime artifacts must not invalidate a shard.
        listed = readchomp(`git -C $repository ls-files`)
        files = isempty(listed) ? String[] : sort!(unique(split(listed, '\n')))
        io = IOBuffer()
        for relative in files
            path = joinpath(repository, relative)
            isfile(path) || continue
            print(io, ncodeunits(relative), ':', relative, ':', filesize(path), ':')
            write(io, read(path))
        end
        source_hash = bytes2hex(SHA.sha256(take!(io)))
    catch
        # A source archive still needs a content identity: two unavailable
        # hashes do not establish that the executable files agree.
        source_hash = _archive_source_sha256(repository)
    end
    manifest_path = joinpath(repository, "Manifest.toml")
    manifest_hash = isfile(manifest_path) ? _file_sha256(manifest_path) : "unavailable"
    return commit, dirty, source_hash, manifest_hash
end

function _archive_source_sha256(repository::AbstractString)
    files = String[]
    for name in ("Project.toml", "Manifest.toml")
        isfile(joinpath(repository, name)) && push!(files, name)
    end
    for name in ("src", "scripts", "config", "test")
        directory = joinpath(repository, name)
        isdir(directory) || continue
        for (root, _, names) in walkdir(directory), filename in names
            push!(files, replace(relpath(joinpath(root, filename), repository), '\\' => '/'))
        end
    end
    io = IOBuffer()
    for relative in sort!(files)
        bytes = read(joinpath(repository, relative))
        print(io, ncodeunits(relative), ':', relative, ':', length(bytes), ':')
        write(io, bytes)
    end
    return bytes2hex(SHA.sha256(take!(io)))
end

function _package_versions()
    return Dict(
        "Clarabel" => string(Base.pkgversion(Clarabel)),
        "HDF5" => string(Base.pkgversion(HDF5)),
        "JuMP" => string(Base.pkgversion(JuMP)),
        "QuantumOptics" => string(Base.pkgversion(QuantumOptics)),
    )
end

"""
Return source/dependency identity for the executing tree. In a Git checkout the
source digest includes raw bytes of all tracked files, including documentation;
source archives use the documented package-source fallback. Julia and selected
dependency versions are recorded separately.
"""
function runtime_provenance(; repository::AbstractString = dirname(@__DIR__))
    commit, dirty, source_hash, manifest_hash = _repository_metadata(repository)
    return Dict{String,Any}(
        "git_commit" => commit,
        "git_dirty" => dirty,
        "repository_source_sha256" => source_hash,
        "repository_manifest_sha256" => manifest_hash,
        "julia_version" => string(VERSION),
        "package_versions" => _package_versions(),
    )
end

"""
Compare the commit, source and Manifest hashes, Julia version, and recorded
package versions with a run manifest. Return `true` on equality, otherwise throw.
This strict check also detects documentation or line-ending changes in tracked files.
"""
function assert_runtime_provenance(
    manifest::ShadowRunManifest;
    repository::AbstractString = dirname(@__DIR__),
)
    current = runtime_provenance(; repository = repository)
    checks = (
        ("git commit", current["git_commit"], manifest.git_commit),
        ("source tree", current["repository_source_sha256"], manifest.source_sha256),
        ("Manifest.toml", current["repository_manifest_sha256"], manifest.manifest_sha256),
        ("Julia version", current["julia_version"], manifest.julia_version),
        ("package versions", current["package_versions"], manifest.package_versions),
    )
    for (label, observed, expected) in checks
        observed == expected ||
            throw(ArgumentError("runtime $label differs from the frozen run manifest"))
    end
    return true
end

function _scientific_config(
    model_hash::String,
    nqubits::Int,
    locality::Int,
    times::Vector{Float64},
    shots_per_time::Vector{Int},
    chunk_size::Int,
    replicates::Vector{Int},
    root_seed::UInt64,
    protocol_name::String,
    backend_name::String,
    backend_options::Dict{String,String},
)
    return Dict{String,Any}(
        "manifest_version" => Int(SHADOW_RUN_MANIFEST_VERSION),
        "process_schema_version" => Int(PROCESS_SHADOW_SCHEMA_VERSION),
        "rng_version" => Int(PROCESS_SHADOW_RNG_VERSION),
        "model_hash" => model_hash,
        "nqubits" => nqubits,
        "locality" => locality,
        "times_hex" => [_float_token(time) for time in times],
        "shots_per_time" => shots_per_time,
        "chunk_size" => chunk_size,
        "replicates" => replicates,
        "root_seed_hex" => string(root_seed, base = 16, pad = 16),
        "protocol" => protocol_name,
        "backend" => backend_name,
        "backend_options" => backend_options,
    )
end

function _config_hash(configuration::Dict{String,Any})
    io = IOBuffer()
    TOML.print(io, configuration; sorted = true)
    return bytes2hex(SHA.sha256(take!(io)))
end

"""
    create_run_manifest(model, design; locality, root_seed, ...)

Freeze the scientific configuration and execution provenance before any
trajectory is launched. `replicates` is the complete logical run, while a
cluster worker may later execute any disjoint subset of it.
Returns a `ShadowRunManifest` without writing files. `require_clean=true`
additionally rejects a dirty Git checkout; the library default is `false`.
"""
function create_run_manifest(
    model::LocalLindbladian,
    design::ProcessShadowDesign;
    locality::Integer,
    root_seed::Integer,
    replicates = 1:1,
    chunk_size::Integer = 10_000,
    backend::AbstractLindbladianBackend = QuantumOpticsBackend(),
    protocol::ProcessShadowProtocol = ProcessShadowProtocol(),
    run_id::UUID = uuid4(),
    repository::AbstractString = dirname(@__DIR__),
    require_clean::Bool = false,
    command::AbstractVector{<:AbstractString} = copy(Base.ARGS),
)
    k = Int(locality)
    1 <= k <= model.nqubits || throw(ArgumentError("locality must lie in 1:model.nqubits"))
    max_locality(model) <= k || throw(ArgumentError("model exceeds its declared locality"))
    size_value = Int(chunk_size)
    size_value > 0 || throw(ArgumentError("chunk_size must be positive"))
    replicate_values = sort!(unique!(Int[replicates...]))
    isempty(replicate_values) && throw(ArgumentError("at least one replicate is required"))
    all(replicate -> 1 <= replicate <= 0x1_0000, replicate_values) ||
        throw(ArgumentError("replicates must lie in 1:65536"))
    seed = UInt64(root_seed)
    model_hash = model_fingerprint(
        model;
        expansion_tolerance = backend isa QuantumOpticsBackend ? backend.expansion_tolerance : 0.0,
    )
    backend_values = _backend_options(backend)
    backend_name = backend_values["type"]
    protocol_name = "UniformPauli3/UniformPauli3"
    protocol.input_ensemble isa UniformPauli3 && protocol.measurement_ensemble isa UniformPauli3 ||
        throw(ArgumentError("only the version-2 UniformPauli3 protocol is supported"))
    configuration = _scientific_config(
        model_hash,
        model.nqubits,
        k,
        copy(design.times),
        copy(design.shots_per_time),
        size_value,
        replicate_values,
        seed,
        protocol_name,
        backend_name,
        backend_values,
    )
    hash = _config_hash(configuration)
    commit, dirty, source_hash, manifest_hash = _repository_metadata(repository)
    require_clean &&
        (dirty || commit == "unavailable" || source_hash == "unavailable") &&
        throw(ArgumentError("production manifests require a clean, version-controlled source tree"))
    timestamp = Dates.format(Dates.now(Dates.UTC), dateformat"yyyy-mm-ddTHH:MM:SS.sss") * "Z"
    system = Dict(
        "kernel" => string(Sys.KERNEL),
        "architecture" => string(Sys.ARCH),
        "cpu" => Sys.CPU_NAME,
        "julia_threads" => string(Threads.nthreads()),
        "blas_threads" => string(LinearAlgebra.BLAS.get_num_threads()),
    )
    return ShadowRunManifest(
        SHADOW_RUN_MANIFEST_VERSION,
        PROCESS_SHADOW_SCHEMA_VERSION,
        PROCESS_SHADOW_RNG_VERSION,
        run_id,
        hash,
        model_hash,
        _model_dictionary(model),
        model.nqubits,
        k,
        copy(design.times),
        copy(design.shots_per_time),
        size_value,
        replicate_values,
        seed,
        protocol_name,
        backend_name,
        backend_values,
        timestamp,
        commit,
        dirty,
        source_hash,
        manifest_hash,
        string(VERSION),
        _package_versions(),
        system,
        String[command...],
    )
end

# Manifest persistence and validation

function _manifest_dictionary(manifest::ShadowRunManifest)
    return Dict{String,Any}(
        "manifest_version" => Int(manifest.manifest_version),
        "process_schema_version" => Int(manifest.process_schema_version),
        "rng_version" => Int(manifest.rng_version),
        "run_id" => string(manifest.run_id),
        "config_hash" => manifest.config_hash,
        "model_hash" => manifest.model_hash,
        "model" => manifest.model_spec,
        "nqubits" => manifest.nqubits,
        "locality" => manifest.locality,
        "times" => manifest.times,
        "shots_per_time" => manifest.shots_per_time,
        "chunk_size" => manifest.chunk_size,
        "replicates" => manifest.replicates,
        "root_seed_hex" => string(manifest.root_seed, base = 16, pad = 16),
        "protocol" => manifest.protocol_name,
        "backend" => manifest.backend_name,
        "backend_options" => manifest.backend_options,
        "created_at_utc" => manifest.created_at_utc,
        "git_commit" => manifest.git_commit,
        "git_dirty" => manifest.git_dirty,
        "repository_source_sha256" => manifest.source_sha256,
        "repository_manifest_sha256" => manifest.manifest_sha256,
        "julia_version" => manifest.julia_version,
        "package_versions" => manifest.package_versions,
        "system" => manifest.system,
        "command" => manifest.command,
    )
end

function _atomic_write(path::AbstractString, writer::Function)
    directory = dirname(abspath(path))
    mkpath(directory)
    temporary, io = mktemp(directory)
    close(io)
    try
        writer(temporary)
        mv(temporary, path; force = true)
    catch
        isfile(temporary) && rm(temporary; force = true)
        rethrow()
    end
    return path
end

_atomic_write(writer::Function, path::AbstractString) = _atomic_write(path, writer)

"""
    write_run_manifest(path, manifest; overwrite=false)

Atomically write a TOML manifest and return its path. Without `overwrite`, an
existing manifest is retained if its run id and configuration hash agree.
"""
function write_run_manifest(
    path::AbstractString,
    manifest::ShadowRunManifest;
    overwrite::Bool = false,
)
    if isfile(path) && !overwrite
        existing = read_run_manifest(path)
        existing.run_id == manifest.run_id ||
            throw(ArgumentError("existing manifest has a different run id"))
        existing.config_hash == manifest.config_hash ||
            throw(ArgumentError("existing manifest has a different configuration hash"))
        return path
    end
    return _atomic_write(path) do temporary
        open(temporary, "w") do io
            TOML.print(io, _manifest_dictionary(manifest); sorted = true)
        end
    end
end

"""
Read and validate a TOML run manifest, including its configuration/model hashes
and declared locality. Current-runtime comparison is a separate call to
`assert_runtime_provenance`.
"""
function read_run_manifest(path::AbstractString)
    values = TOML.parsefile(path)
    required = (
        "manifest_version",
        "process_schema_version",
        "rng_version",
        "run_id",
        "config_hash",
        "model_hash",
        "model",
        "nqubits",
        "locality",
        "times",
        "shots_per_time",
        "chunk_size",
        "replicates",
        "root_seed_hex",
        "protocol",
        "backend",
        "backend_options",
        "created_at_utc",
        "git_commit",
        "git_dirty",
        "repository_source_sha256",
        "repository_manifest_sha256",
        "julia_version",
        "package_versions",
        "system",
        "command",
    )
    all(haskey(values, key) for key in required) ||
        throw(ArgumentError("run manifest is missing required fields"))
    manifest = ShadowRunManifest(
        UInt16(values["manifest_version"]),
        UInt16(values["process_schema_version"]),
        UInt16(values["rng_version"]),
        UUID(values["run_id"]),
        String(values["config_hash"]),
        String(values["model_hash"]),
        Dict{String,Any}(string(key) => value for (key, value) in values["model"]),
        Int(values["nqubits"]),
        Int(values["locality"]),
        Float64[values["times"]...],
        Int[values["shots_per_time"]...],
        Int(values["chunk_size"]),
        Int[values["replicates"]...],
        parse(UInt64, values["root_seed_hex"], base = 16),
        String(values["protocol"]),
        String(values["backend"]),
        Dict{String,String}(
            string(key) => string(value) for (key, value) in values["backend_options"]
        ),
        String(values["created_at_utc"]),
        String(values["git_commit"]),
        Bool(values["git_dirty"]),
        String(values["repository_source_sha256"]),
        String(values["repository_manifest_sha256"]),
        String(values["julia_version"]),
        Dict{String,String}(
            string(key) => string(value) for (key, value) in values["package_versions"]
        ),
        Dict{String,String}(string(key) => string(value) for (key, value) in values["system"]),
        String[values["command"]...],
    )
    manifest.manifest_version == SHADOW_RUN_MANIFEST_VERSION ||
        throw(ArgumentError("unsupported run-manifest version"))
    manifest.process_schema_version == PROCESS_SHADOW_SCHEMA_VERSION ||
        throw(ArgumentError("unsupported process-shadow record schema"))
    manifest.rng_version == PROCESS_SHADOW_RNG_VERSION ||
        throw(ArgumentError("unsupported process-shadow RNG version"))
    configuration = _scientific_config(
        manifest.model_hash,
        manifest.nqubits,
        manifest.locality,
        manifest.times,
        manifest.shots_per_time,
        manifest.chunk_size,
        manifest.replicates,
        manifest.root_seed,
        manifest.protocol_name,
        manifest.backend_name,
        manifest.backend_options,
    )
    _config_hash(configuration) == manifest.config_hash ||
        throw(ArgumentError("run manifest configuration hash does not verify"))
    model = model_from_manifest(manifest)
    model.nqubits == manifest.nqubits ||
        throw(ArgumentError("manifest model and nqubits field disagree"))
    max_locality(model) <= manifest.locality ||
        throw(ArgumentError("manifest model exceeds its declared locality"))
    return manifest
end

# Chunk layout, checksums, and validated columnar records

"""Return the contiguous inclusive shot-index ranges for one design time id."""
function expected_chunk_ranges(manifest::ShadowRunManifest, time_id::Integer)
    position = Int(time_id)
    1 <= position <= length(manifest.times) || throw(BoundsError(manifest.times, position))
    total = manifest.shots_per_time[position]
    return [first:min(first+manifest.chunk_size-1, total) for first = 1:manifest.chunk_size:total]
end

"""Construct a run's chunk filename for a replicate, time id, and index range."""
function chunk_path(
    run_directory::AbstractString,
    manifest::ShadowRunManifest,
    replicate::Integer,
    time_id::Integer,
    indices::UnitRange{<:Integer},
)
    replicate in manifest.replicates || throw(ArgumentError("replicate is not part of this run"))
    1 <= time_id <= length(manifest.times) || throw(BoundsError(manifest.times, time_id))
    first(indices) >= 1 && last(indices) <= manifest.shots_per_time[time_id] ||
        throw(BoundsError(1:manifest.shots_per_time[time_id], indices))
    filename = "shots_$(lpad(first(indices), 10, '0'))_$(lpad(last(indices), 10, '0')).h5"
    return joinpath(
        run_directory,
        "chunks",
        "replicate_$(lpad(replicate, 5, '0'))",
        "time_$(lpad(time_id, 5, '0'))",
        filename,
    )
end

_checksum_path(path::AbstractString) = string(path, ".sha256")

function _write_checksum(path::AbstractString, checksum::String)
    return _atomic_write(_checksum_path(path)) do temporary
        open(temporary, "w") do io
            println(io, checksum)
        end
    end
end

function _verified_checksum(path::AbstractString)
    checksum_path = _checksum_path(path)
    isfile(path) && isfile(checksum_path) || return nothing
    expected = strip(read(checksum_path, String))
    occursin(r"^[0-9a-f]{64}$", expected) || return nothing
    actual = _file_sha256(path)
    return actual == expected ? actual : nothing
end

function _descriptor_from_records(
    manifest::ShadowRunManifest,
    records::AbstractVector{ProcessShadowRecord},
)
    isempty(records) && throw(ArgumentError("a chunk cannot be empty"))
    keys = shot_key.(getfield.(records, :shot_id))
    replicate = Int(first(keys).replicate)
    time_id = Int(first(keys).time_id)
    all(key -> Int(key.replicate) == replicate && Int(key.time_id) == time_id, keys) ||
        throw(ArgumentError("a chunk must contain one replicate and time"))
    indices = Int[key.within_time_index for key in keys]
    issorted(indices) && allunique(indices) ||
        throw(ArgumentError("chunk records must have increasing unique within-time indices"))
    indices == collect(first(indices):last(indices)) ||
        throw(ArgumentError("chunk records must cover one contiguous index range"))
    replicate in manifest.replicates ||
        throw(ArgumentError("chunk replicate is outside the manifest"))
    1 <= time_id <= length(manifest.times) ||
        throw(ArgumentError("chunk time id is outside the manifest"))
    all(
        record -> record.time_id == time_id && isequal(record.time, manifest.times[time_id]),
        records,
    ) || throw(ArgumentError("chunk record times do not match the manifest"))
    last(indices) <= manifest.shots_per_time[time_id] ||
        throw(ArgumentError("chunk index exceeds the manifest allocation"))
    return ShadowChunkDescriptor(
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
end

function _write_chunk_dataset!(
    file,
    name::AbstractString,
    values,
    chunk_dimensions,
    compression::Int,
)
    if compression == 0
        file[name, chunk=chunk_dimensions] = values
    else
        file[name, chunk=chunk_dimensions, deflate=compression] = values
    end
    return nothing
end

function _validate_record_payloads(
    manifest::ShadowRunManifest,
    records::AbstractVector{ProcessShadowRecord},
    errors::AbstractVector{<:AbstractString},
)
    length(records) == length(errors) || throw(DimensionMismatch("record/error counts differ"))
    for (record, diagnostic) in zip(records, errors)
        key = shot_key(record.shot_id)
        length(record.input_axes) == manifest.nqubits &&
        length(record.input_eigenvalues) == manifest.nqubits &&
        length(record.output_axes) == manifest.nqubits &&
        length(record.outcomes) == manifest.nqubits ||
            throw(DimensionMismatch("record fields do not match nqubits"))
        all(axis -> axis in (X_AXIS, Y_AXIS, Z_AXIS), record.input_axes) &&
        all(axis -> axis in (X_AXIS, Y_AXIS, Z_AXIS), record.output_axes) ||
            throw(ArgumentError("record contains an invalid Pauli axis"))
        all(value -> value in (-1, 1), record.input_eigenvalues) ||
            throw(ArgumentError("record contains an invalid input eigenvalue"))
        record.trajectory_seed ==
        _domain_seed(manifest.root_seed, record.shot_id, 0x7472616a6563746f) ||
            throw(ArgumentError("record trajectory seed does not match its ShotKey"))
        record.measurement_seed ==
        _domain_seed(manifest.root_seed, record.shot_id, 0x6d6561737572656d) ||
            throw(ArgumentError("record measurement seed does not match its ShotKey"))
        if record.status == SHOT_OK
            all(value -> value in (-1, 1), record.outcomes) ||
                throw(ArgumentError("successful record contains an invalid outcome"))
            isempty(diagnostic) ||
                throw(ArgumentError("successful record carries a failure diagnostic"))
        elseif record.status == SHOT_FAILED
            all(iszero, record.outcomes) ||
                throw(ArgumentError("failed record outcomes must use the zero sentinel"))
            !isempty(diagnostic) || throw(ArgumentError("failed record is missing its diagnostic"))
        else
            throw(ArgumentError("record contains an unknown shot status"))
        end
        Int(key.time_id) == record.time_id ||
            throw(ArgumentError("record ShotKey and time id disagree"))
    end
    return true
end

"""
    write_shadow_chunk(path, manifest, records; errors, compression=0)

Validate and write one contiguous chunk as HDF5 plus a checksum sidecar; return
the SHA-256 checksum. Failed records are permitted and mark the chunk incomplete.
The HDF5 file and sidecar are replaced individually, not as a single transaction.
"""
function write_shadow_chunk(
    path::AbstractString,
    manifest::ShadowRunManifest,
    records::AbstractVector{ProcessShadowRecord};
    errors::AbstractVector{<:AbstractString} = fill("", length(records)),
    compression::Integer = 0,
)
    length(errors) == length(records) ||
        throw(DimensionMismatch("one error string is required per record"))
    descriptor = _descriptor_from_records(manifest, records)
    _validate_record_payloads(manifest, records, errors)
    count = length(records)
    n = manifest.nqubits
    axes_in = Matrix{UInt8}(undef, n, count)
    signs_in = Matrix{Int8}(undef, n, count)
    axes_out = Matrix{UInt8}(undef, n, count)
    outcomes = Matrix{Int8}(undef, n, count)
    shot_ids = Vector{UInt64}(undef, count)
    trajectory_seeds = Vector{UInt64}(undef, count)
    measurement_seeds = Vector{UInt64}(undef, count)
    statuses = Vector{UInt8}(undef, count)
    for (column, record) in enumerate(records)
        all(
            length(field) == n for field in
            (record.input_axes, record.input_eigenvalues, record.output_axes, record.outcomes)
        ) || throw(DimensionMismatch("record fields do not match manifest.nqubits"))
        axes_in[:, column] .= UInt8.(record.input_axes)
        signs_in[:, column] .= record.input_eigenvalues
        axes_out[:, column] .= UInt8.(record.output_axes)
        outcomes[:, column] .= record.outcomes
        shot_ids[column] = record.shot_id
        trajectory_seeds[column] = record.trajectory_seed
        measurement_seeds[column] = record.measurement_seed
        statuses[column] = UInt8(record.status)
    end
    compression_value = Int(compression)
    0 <= compression_value <= 9 || throw(ArgumentError("compression must lie in 0:9"))
    chunk_columns = min(count, 4096)
    _atomic_write(path) do temporary
        HDF5.h5open(temporary, "w") do file
            attributes(file)["chunk_schema_version"] = Int(SHADOW_CHUNK_SCHEMA_VERSION)
            attributes(file)["process_schema_version"] = Int(manifest.process_schema_version)
            attributes(file)["rng_version"] = Int(manifest.rng_version)
            attributes(file)["run_id"] = string(descriptor.run_id)
            attributes(file)["config_hash"] = descriptor.config_hash
            attributes(file)["replicate"] = descriptor.replicate
            attributes(file)["time_id"] = descriptor.time_id
            attributes(file)["time"] = descriptor.time
            attributes(file)["first_index"] = descriptor.first_index
            attributes(file)["last_index"] = descriptor.last_index
            attributes(file)["nqubits"] = descriptor.nqubits
            attributes(file)["root_seed_hex"] = string(descriptor.root_seed, base = 16, pad = 16)
            attributes(file)["complete"] = all(==(UInt8(SHOT_OK)), statuses)
            attributes(file)["written_at_utc"] =
                Dates.format(Dates.now(Dates.UTC), dateformat"yyyy-mm-ddTHH:MM:SS.sss") * "Z"
            attributes(file)["julia_threads"] = Threads.nthreads()
            attributes(file)["blas_threads"] = LinearAlgebra.BLAS.get_num_threads()
            _write_chunk_dataset!(
                file,
                "input_axes",
                axes_in,
                (n, chunk_columns),
                compression_value,
            )
            _write_chunk_dataset!(
                file,
                "input_eigenvalues",
                signs_in,
                (n, chunk_columns),
                compression_value,
            )
            _write_chunk_dataset!(
                file,
                "output_axes",
                axes_out,
                (n, chunk_columns),
                compression_value,
            )
            _write_chunk_dataset!(file, "outcomes", outcomes, (n, chunk_columns), compression_value)
            _write_chunk_dataset!(file, "shot_id", shot_ids, (chunk_columns,), compression_value)
            _write_chunk_dataset!(
                file,
                "trajectory_seed",
                trajectory_seeds,
                (chunk_columns,),
                compression_value,
            )
            _write_chunk_dataset!(
                file,
                "measurement_seed",
                measurement_seeds,
                (chunk_columns,),
                compression_value,
            )
            _write_chunk_dataset!(file, "status", statuses, (chunk_columns,), compression_value)
            file["errors"] = String[errors...]
        end
    end
    checksum = _file_sha256(path)
    _write_checksum(path, checksum)
    return checksum
end

function _read_attribute(file, name::AbstractString)
    haskey(attributes(file), name) || throw(ArgumentError("chunk is missing attribute $name"))
    return read(attributes(file)[name])
end

"""
    read_shadow_chunk(path; manifest=nothing, verify_checksum=true)

Read and validate a `ShadowChunk`; supplying a manifest also checks run identity
and configuration. With `verify_checksum=false`, compute the file digest without
requiring it to match a sidecar.
"""
function read_shadow_chunk(
    path::AbstractString;
    manifest::Union{Nothing,ShadowRunManifest} = nothing,
    verify_checksum::Bool = true,
)
    checksum = verify_checksum ? _verified_checksum(path) : _file_sha256(path)
    isnothing(checksum) && throw(ArgumentError("chunk checksum is absent or invalid: $path"))
    return HDF5.h5open(path, "r") do file
        UInt16(_read_attribute(file, "chunk_schema_version")) == SHADOW_CHUNK_SCHEMA_VERSION ||
            throw(ArgumentError("unsupported shadow-chunk schema"))
        process_version = UInt16(_read_attribute(file, "process_schema_version"))
        rng_version = UInt16(_read_attribute(file, "rng_version"))
        process_version == PROCESS_SHADOW_SCHEMA_VERSION ||
            throw(ArgumentError("unsupported chunk process-shadow schema"))
        rng_version == PROCESS_SHADOW_RNG_VERSION ||
            throw(ArgumentError("unsupported chunk RNG version"))
        descriptor = ShadowChunkDescriptor(
            UUID(String(_read_attribute(file, "run_id"))),
            String(_read_attribute(file, "config_hash")),
            Int(_read_attribute(file, "replicate")),
            Int(_read_attribute(file, "time_id")),
            Float64(_read_attribute(file, "time")),
            Int(_read_attribute(file, "first_index")),
            Int(_read_attribute(file, "last_index")),
            Int(_read_attribute(file, "nqubits")),
            parse(UInt64, String(_read_attribute(file, "root_seed_hex")), base = 16),
        )
        if !isnothing(manifest)
            process_version == manifest.process_schema_version &&
            rng_version == manifest.rng_version ||
                throw(ArgumentError("chunk schema/RNG does not match the manifest"))
            descriptor.run_id == manifest.run_id ||
                throw(ArgumentError("chunk belongs to a different run"))
            descriptor.config_hash == manifest.config_hash ||
                throw(ArgumentError("chunk configuration hash mismatch"))
            descriptor.nqubits == manifest.nqubits ||
                throw(ArgumentError("chunk qubit count mismatch"))
            descriptor.root_seed == manifest.root_seed ||
                throw(ArgumentError("chunk root seed mismatch"))
            descriptor.replicate in manifest.replicates ||
                throw(ArgumentError("chunk replicate is outside the manifest"))
            1 <= descriptor.time_id <= length(manifest.times) &&
            isequal(descriptor.time, manifest.times[descriptor.time_id]) ||
                throw(ArgumentError("chunk time mismatch"))
            1 <=
            descriptor.first_index <=
            descriptor.last_index <=
            manifest.shots_per_time[descriptor.time_id] ||
                throw(ArgumentError("chunk range is outside the manifest"))
        end
        axes_in = read(file["input_axes"])
        signs_in = read(file["input_eigenvalues"])
        axes_out = read(file["output_axes"])
        outcomes = read(file["outcomes"])
        shot_ids = read(file["shot_id"])
        trajectory_seeds = read(file["trajectory_seed"])
        measurement_seeds = read(file["measurement_seed"])
        statuses = read(file["status"])
        errors = String[read(file["errors"])...]
        count = descriptor.last_index - descriptor.first_index + 1
        size(axes_in) == (descriptor.nqubits, count) &&
        size(signs_in) == (descriptor.nqubits, count) &&
        size(axes_out) == (descriptor.nqubits, count) &&
        size(outcomes) == (descriptor.nqubits, count) ||
            throw(DimensionMismatch("chunk column dimensions are inconsistent"))
        all(
            length(values) == count for
            values in (shot_ids, trajectory_seeds, measurement_seeds, statuses, errors)
        ) || throw(DimensionMismatch("chunk vector dimensions are inconsistent"))
        records = Vector{ProcessShadowRecord}(undef, count)
        for column = 1:count
            key = shot_key(shot_ids[column])
            Int(key.replicate) == descriptor.replicate &&
            Int(key.time_id) == descriptor.time_id &&
            Int(key.within_time_index) == descriptor.first_index + column - 1 ||
                throw(ArgumentError("chunk shot key does not match its descriptor"))
            records[column] = ProcessShadowRecord(
                shot_ids[column],
                descriptor.time_id,
                descriptor.time,
                PauliAxis.(axes_in[:, column]),
                Int8.(signs_in[:, column]),
                PauliAxis.(axes_out[:, column]),
                Int8.(outcomes[:, column]),
                trajectory_seeds[column],
                measurement_seeds[column],
                ShotStatus(statuses[column]),
            )
        end
        declared_complete = Bool(_read_attribute(file, "complete"))
        declared_complete == all(record -> record.status == SHOT_OK, records) ||
            throw(ArgumentError("chunk completion attribute disagrees with its records"))
        !isnothing(manifest) && _validate_record_payloads(manifest, records, errors)
        return ShadowChunk(descriptor, records, errors, checksum)
    end
end

function _assert_expected_chunk(
    chunk::ShadowChunk,
    replicate::Integer,
    time_id::Integer,
    indices::UnitRange{<:Integer},
)
    descriptor = chunk.descriptor
    descriptor.replicate == Int(replicate) &&
    descriptor.time_id == Int(time_id) &&
    descriptor.first_index == first(indices) &&
    descriptor.last_index == last(indices) ||
        throw(ArgumentError("chunk descriptor does not match its expected replicate/time/range"))
    return chunk
end

"""
Return whether a chunk has a valid checksum, valid records, and no failed shots.
Optional replicate/time/range selectors must be supplied together and must match.
Missing or invalid artifacts return `false`.
"""
function shadow_chunk_complete(
    path::AbstractString,
    manifest::ShadowRunManifest;
    replicate::Union{Nothing,Integer} = nothing,
    time_id::Union{Nothing,Integer} = nothing,
    indices::Union{Nothing,UnitRange} = nothing,
)
    isnothing(_verified_checksum(path)) && return false
    try
        chunk = read_shadow_chunk(path; manifest = manifest, verify_checksum = false)
        supplied = (!isnothing(replicate), !isnothing(time_id), !isnothing(indices))
        any(supplied) &&
            !all(supplied) &&
            throw(ArgumentError("replicate, time_id, and indices must be supplied together"))
        all(supplied) &&
            _assert_expected_chunk(chunk, replicate::Integer, time_id::Integer, indices::UnitRange)
        return all(record -> record.status == SHOT_OK, chunk.records)
    catch
        return false
    end
end

# Deterministic retries, shard execution, and completion inspection

function _simulate_specs_resilient(
    compiled::AbstractCompiledLindbladian,
    specs::AbstractVector{ProcessShadowShot},
    backend::AbstractLindbladianBackend;
    threaded::Bool,
    max_retries::Int,
)
    records = Vector{Union{Nothing,ProcessShadowRecord}}(nothing, length(specs))
    errors = fill("", length(specs))
    function simulate_one!(index::Int)
        spec = specs[index]
        last_error = ""
        for _ = 0:max_retries
            try
                records[index] = simulate_process_shadow(compiled, spec; backend = backend)
                errors[index] = ""
                return
            catch exception
                exception isa InterruptException && rethrow()
                exception isa OutOfMemoryError && rethrow()
                exception isa StackOverflowError && rethrow()
                last_error = sprint(showerror, exception, catch_backtrace())
            end
        end
        records[index] = ProcessShadowRecord(
            spec.shot_id,
            spec.time_id,
            spec.time,
            spec.input_axes,
            spec.input_eigenvalues,
            spec.output_axes,
            fill(Int8(0), length(spec.input_axes)),
            spec.trajectory_seed,
            spec.measurement_seed,
            SHOT_FAILED,
        )
        errors[index] = last_error
        return
    end
    if threaded && Threads.nthreads() > 1
        Threads.@threads :static for index in eachindex(specs)
            simulate_one!(index)
        end
    else
        for index in eachindex(specs)
            simulate_one!(index)
        end
    end
    return ProcessShadowRecord[record::ProcessShadowRecord for record in records], errors
end

function _runtime_matches_manifest(
    model::LocalLindbladian,
    backend::AbstractLindbladianBackend,
    manifest::ShadowRunManifest,
)
    tolerance = backend isa QuantumOpticsBackend ? backend.expansion_tolerance : 0.0
    model_fingerprint(model; expansion_tolerance = tolerance) == manifest.model_hash ||
        throw(ArgumentError("runtime model does not match the run manifest"))
    _backend_options(backend) == manifest.backend_options ||
        throw(ArgumentError("runtime backend does not match the run manifest"))
    return true
end

"""
    run_shadow_shard(model, manifest, run_directory; ...)

Execute a disjoint shard of a durable run. Existing complete chunks are
checksum-verified and skipped. Failed shots are stored with their original
keys and seeds; the chunk remains incomplete and the call fails closed after
writing the failure ledger.
Retries retain the original random streams. On success, return paths grouped
as `completed`, `skipped`, and `failures`; an incomplete newly written chunk throws.
"""
function run_shadow_shard(
    model::LocalLindbladian,
    manifest::ShadowRunManifest,
    run_directory::AbstractString;
    backend::AbstractLindbladianBackend = QuantumOpticsBackend(),
    protocol::ProcessShadowProtocol = ProcessShadowProtocol(),
    replicates = manifest.replicates,
    time_ids = eachindex(manifest.times),
    chunk_indices = nothing,
    threaded::Bool = true,
    max_retries::Integer = 1,
    compression::Integer = 0,
    repository::AbstractString = dirname(@__DIR__),
)
    assert_runtime_provenance(manifest; repository = repository)
    _runtime_matches_manifest(model, backend, manifest)
    retries = Int(max_retries)
    retries >= 0 || throw(ArgumentError("max_retries must be nonnegative"))
    manifest_path = joinpath(run_directory, "manifest.toml")
    write_run_manifest(manifest_path, manifest)
    compiled = compile_model(model, backend)
    design = ProcessShadowDesign(manifest.times, manifest.shots_per_time)
    completed = String[]
    skipped = String[]
    failures = String[]
    selected_chunks = isnothing(chunk_indices) ? nothing : Set(Int[chunk_indices...])
    for replicate in Int[replicates...]
        replicate in manifest.replicates ||
            throw(ArgumentError("requested replicate is outside the manifest"))
        for time_id in Int[time_ids...]
            ranges = expected_chunk_ranges(manifest, time_id)
            for (chunk_index, indices) in enumerate(ranges)
                !isnothing(selected_chunks) && !(chunk_index in selected_chunks) && continue
                path = chunk_path(run_directory, manifest, replicate, time_id, indices)
                if shadow_chunk_complete(
                    path,
                    manifest;
                    replicate = replicate,
                    time_id = time_id,
                    indices = indices,
                )
                    push!(skipped, path)
                    continue
                end
                mkpath(dirname(path))
                lock_path = string(path, ".lock")
                try
                    mkdir(lock_path)
                catch exception
                    throw(
                        ArgumentError(
                            "chunk is already locked by another worker or a stale lock: $lock_path",
                        ),
                    )
                end
                try
                    # A worker may have finished between the initial check and
                    # this atomic lock acquisition.
                    if shadow_chunk_complete(
                        path,
                        manifest;
                        replicate = replicate,
                        time_id = time_id,
                        indices = indices,
                    )
                        push!(skipped, path)
                        continue
                    end
                    open(joinpath(lock_path, "owner.toml"), "w") do io
                        TOML.print(
                            io,
                            Dict(
                                "pid" => getpid(),
                                "host" => gethostname(),
                                "created_at_utc" =>
                                    Dates.format(
                                        Dates.now(Dates.UTC),
                                        dateformat"yyyy-mm-ddTHH:MM:SS.sss",
                                    ) * "Z",
                            );
                            sorted = true,
                        )
                    end
                    specs = draw_shot_specs(
                        design,
                        model.nqubits,
                        time_id,
                        indices;
                        protocol = protocol,
                        seed = manifest.root_seed,
                        replicate = replicate,
                    )
                    records, errors = _simulate_specs_resilient(
                        compiled,
                        specs,
                        backend;
                        threaded = threaded,
                        max_retries = retries,
                    )
                    write_shadow_chunk(
                        path,
                        manifest,
                        records;
                        errors = errors,
                        compression = compression,
                    )
                    if all(record -> record.status == SHOT_OK, records)
                        push!(completed, path)
                    else
                        push!(failures, path)
                        error("chunk contains failed shots; acquisition stopped at $path")
                    end
                finally
                    isdir(lock_path) && rm(lock_path; recursive = true, force = true)
                end
            end
        end
    end
    !isnothing(selected_chunks) &&
        isempty(completed) &&
        isempty(skipped) &&
        isempty(failures) &&
        throw(ArgumentError("selected chunk indices do not exist in the requested times"))
    return (; completed, skipped, failures)
end

"""
Inspect expected chunks for selected replicates and time ids without simulating.
Return `complete`, `missing`, and `invalid` path lists plus the Boolean `ready`.
"""
function verify_run_chunks(
    run_directory::AbstractString,
    manifest::ShadowRunManifest;
    replicates = manifest.replicates,
    time_ids = eachindex(manifest.times),
)
    missing = String[]
    invalid = String[]
    complete = String[]
    for replicate in Int[replicates...], time_id in Int[time_ids...]
        for indices in expected_chunk_ranges(manifest, time_id)
            path = chunk_path(run_directory, manifest, replicate, time_id, indices)
            if !isfile(path) || !isfile(_checksum_path(path))
                push!(missing, path)
            elseif shadow_chunk_complete(
                path,
                manifest;
                replicate = replicate,
                time_id = time_id,
                indices = indices,
            )
                push!(complete, path)
            else
                push!(invalid, path)
            end
        end
    end
    return (; complete, missing, invalid, ready = isempty(missing) && isempty(invalid))
end
