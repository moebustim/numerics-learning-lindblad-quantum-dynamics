# QuantumOptics implementation of the trajectory backend for local qubit models.
# Operator definitions come from operators.jl; no global dense generator is built.

# Backend interface and solver configuration

"""Abstract interface for a trajectory-simulation backend."""
abstract type AbstractLindbladianBackend end

"""Backend-specific compiled representation of a `LocalLindbladian`."""
abstract type AbstractCompiledLindbladian end

"""Package-version metadata recorded with datasets produced by a backend."""
backend_package_versions(::AbstractLindbladianBackend) = NamedTuple()

"""
    QuantumOpticsBackend(; reltol=1e-8, abstol=1e-10,
                           expansion_tolerance=1e-12,
                           precompute_effective_hamiltonian=false, kwargs...)

Configuration for the QuantumOptics.jl Monte Carlo wave-function backend.
Additional keywords are forwarded to the SciML ODE solver. Randomness and
output controls are owned by the shadow driver and therefore cannot be set
here. `precompute_effective_hamiltonian=true` expands each fixed-locality
`J'J` once and evolves with `mcwf_nh`; this avoids applying every jump and its
adjoint at every ODE right-hand side while retaining the same quantum-jump
unravelling.
"""
struct QuantumOpticsBackend{K<:NamedTuple} <: AbstractLindbladianBackend
    solver_options::K
    expansion_tolerance::Float64
    precompute_effective_hamiltonian::Bool
end

backend_package_versions(::QuantumOpticsBackend) = (QuantumOptics = Base.pkgversion(QuantumOptics),)

function QuantumOpticsBackend(;
    reltol::Real = 1e-8,
    abstol::Real = 1e-10,
    expansion_tolerance::Real = 1e-12,
    precompute_effective_hamiltonian::Bool = false,
    kwargs...,
)
    isfinite(reltol) && reltol > 0 || throw(ArgumentError("reltol must be finite and positive"))
    isfinite(abstol) && abstol > 0 || throw(ArgumentError("abstol must be finite and positive"))
    isfinite(expansion_tolerance) && expansion_tolerance >= 0 ||
        throw(ArgumentError("expansion_tolerance must be finite and nonnegative"))
    extra = (; kwargs...)
    reserved = (
        :seed,
        :rates,
        :Jdagger,
        :fout,
        :display_jumps,
        :display_beforeevent,
        :display_afterevent,
        :rng_state,
        :callback,
        :saveat,
        :save_everystep,
        :save_start,
        :save_end,
    )
    for key in keys(extra)
        key in reserved && throw(ArgumentError("solver option $key is controlled by the backend"))
    end
    options = merge((reltol = Float64(reltol), abstol = Float64(abstol)), extra)
    return QuantumOpticsBackend(
        options,
        Float64(expansion_tolerance),
        precompute_effective_hamiltonian,
    )
end

"""
Compiled QuantumOptics operators and measurement rotations for one local model.
Construct with `compile_model`. The effective Hamiltonian and rate-scaled jumps
are present only when that backend mode was requested during compilation.
"""
struct CompiledLindbladian{B,H,J,D,O,R,N,S} <: AbstractCompiledLindbladian
    nqubits::Int
    basis::B
    hamiltonian::H
    jumps::J
    jump_daggers::D
    rates::Vector{Float64}
    paulis::O
    measurement_rotations::R
    nonhermitian_hamiltonian::N
    scaled_jumps::S
end

# Lazy operator construction and optional effective-Hamiltonian compilation

function _single_qubit_objects()
    basis = NLevelBasis(2)
    identity = DenseOperator(basis, _PAULI_MATRICES[1])
    x = DenseOperator(basis, _PAULI_MATRICES[2])
    y = DenseOperator(basis, _PAULI_MATRICES[3])
    z = DenseOperator(basis, _PAULI_MATRICES[4])
    scale = inv(sqrt(2.0))
    rotate_x = DenseOperator(basis, scale .* ComplexF64[1 1; 1 -1])
    rotate_y = DenseOperator(basis, scale .* ComplexF64[1 -im; 1 im])
    rotate_z = identity
    return basis, (x, y, z), (rotate_x, rotate_y, rotate_z)
end

function _lower_word(basis, paulis, word::PauliWord)
    operators = Tuple(paulis[Int(axis)] for axis in word.axes)
    # Supplying the factor explicitly also covers the empty tuple representing I.
    return LazyTensor(basis, collect(word.sites), operators, 1.0 + 0.0im)
end

function _lower_operator(basis, paulis, operator::AbstractLocalOperator; expansion_tolerance::Real)
    terms = _operator_terms(operator; atol = expansion_tolerance)
    isempty(terms) && return LazySum(ComplexF64, basis, basis)
    factors = Tuple(term.coefficient for term in terms)
    operators = Tuple(_lower_word(basis, paulis, term.word) for term in terms)
    return LazySum(ComplexF64, factors, operators)
end

function _combined_terms(terms::AbstractVector{PauliTerm})
    words = PauliWord[]
    coefficients = ComplexF64[]
    positions = Dict{PauliWord,Int}()
    for term in terms
        position = get(positions, term.word, 0)
        if iszero(position)
            push!(words, term.word)
            push!(coefficients, term.coefficient)
            positions[term.word] = length(words)
        else
            coefficients[position] += term.coefficient
        end
    end
    return PauliTerm[
        PauliTerm(coefficient, word) for
        (word, coefficient) in zip(words, coefficients) if !iszero(coefficient)
    ]
end

function _lower_terms(basis, paulis, terms::AbstractVector{PauliTerm})
    isempty(terms) && return LazySum(ComplexF64, basis, basis)
    return LazySum(
        ComplexF64,
        Tuple(term.coefficient for term in terms),
        Tuple(_lower_word(basis, paulis, term.word) for term in terms),
    )
end

function _nonhermitian_terms(
    hamiltonian_terms::Vector{PauliTerm},
    active_jumps::Vector{LocalJump};
    expansion_tolerance::Float64,
)
    terms = copy(hamiltonian_terms)
    for jump in active_jumps
        jump_terms = _operator_terms(jump.operator; atol = expansion_tolerance)
        for left in jump_terms, right in jump_terms
            phase, product = _multiply_pauli_words(left.word, right.word)
            coefficient = -0.5im * jump.rate * conj(left.coefficient) * right.coefficient * phase
            iszero(coefficient) || push!(terms, PauliTerm(coefficient, product))
        end
    end
    return _combined_terms(terms)
end

"""
    compile_model(model, backend=QuantumOpticsBackend();
                  expansion_tolerance=backend.expansion_tolerance)

Lower every local term to tuple-backed `LazyTensor`/`LazySum` operators. No
`2^n x 2^n` Hamiltonian, jump, or Liouvillian matrix is constructed.
"""
function compile_model(
    model::LocalLindbladian,
    backend::QuantumOpticsBackend = QuantumOpticsBackend();
    expansion_tolerance::Real = backend.expansion_tolerance,
)
    tolerance = Float64(expansion_tolerance)
    isfinite(tolerance) && tolerance >= 0 ||
        throw(ArgumentError("expansion_tolerance must be finite and nonnegative"))
    # Reconstructing here protects compilation from mutation of model-owned
    # arrays after their original validation.
    validated_model =
        LocalLindbladian(model.nqubits; hamiltonian = model.hamiltonian, jumps = model.jumps)
    single_basis, paulis, rotations = _single_qubit_objects()
    basis = CompositeBasis(ntuple(_ -> single_basis, validated_model.nqubits))

    hamiltonian_terms = PauliTerm[]
    for operator in validated_model.hamiltonian
        append!(hamiltonian_terms, _operator_terms(operator; atol = tolerance))
    end
    hamiltonian = _lower_terms(basis, paulis, hamiltonian_terms)

    active_jumps = [jump for jump in validated_model.jumps if jump.rate > 0]
    jumps = Tuple(
        _lower_operator(basis, paulis, jump.operator; expansion_tolerance = tolerance) for
        jump in active_jumps
    )
    jump_daggers = dagger.(jumps)
    rates = Float64[jump.rate for jump in active_jumps]
    nonhermitian_hamiltonian = nothing
    scaled_jumps = nothing
    if backend.precompute_effective_hamiltonian
        effective_terms =
            _nonhermitian_terms(hamiltonian_terms, active_jumps; expansion_tolerance = tolerance)
        nonhermitian_hamiltonian = _lower_terms(basis, paulis, effective_terms)
        scaled_jumps = Tuple(
            _lower_operator(
                basis,
                paulis,
                PauliLocalOperator(
                    jump.operator.region,
                    PauliTerm[
                        PauliTerm(sqrt(jump.rate) * term.coefficient, term.word) for
                        term in _operator_terms(jump.operator; atol = tolerance)
                    ],
                );
                expansion_tolerance = tolerance,
            ) for jump in active_jumps
        )
    end
    return CompiledLindbladian(
        validated_model.nqubits,
        basis,
        hamiltonian,
        jumps,
        jump_daggers,
        rates,
        paulis,
        rotations,
        nonhermitian_hamiltonian,
        scaled_jumps,
    )
end

# Product-state preparation and single-trajectory evolution

function _input_vector(axis::PauliAxis, eigenvalue::Int8)
    eigenvalue in (-1, 1) || throw(ArgumentError("Pauli eigenvalues must be +1 or -1"))
    sign = Float64(eigenvalue)
    scale = inv(sqrt(2.0))
    axis == X_AXIS && return scale .* ComplexF64[1, sign]
    axis == Y_AXIS && return scale .* ComplexF64[1, sign*im]
    return eigenvalue == 1 ? ComplexF64[1, 0] : ComplexF64[0, 1]
end

"""
    prepare_input_state(compiled, axes, eigenvalues)

Return a QuantumOptics `Ket` for a product of single-qubit Pauli eigenstates.
Supply one axis and one `+1` or `-1` eigenvalue per global qubit, in site order.
"""
function prepare_input_state(
    compiled::CompiledLindbladian,
    axes::AbstractVector{PauliAxis},
    eigenvalues::AbstractVector{<:Integer},
)
    length(axes) == compiled.nqubits ||
        throw(DimensionMismatch("one input axis is required per qubit"))
    length(eigenvalues) == compiled.nqubits ||
        throw(DimensionMismatch("one input eigenvalue is required per qubit"))
    local_states = Tuple(
        Ket(compiled.basis.bases[site], _input_vector(axes[site], Int8(eigenvalues[site]))) for
        site = 1:compiled.nqubits
    )
    product_state = tensor(local_states...)
    return Ket(compiled.basis, copy(product_state.data))
end

"""
    simulate_trajectory(compiled, initial_state, time, seed, backend)

Draw one event-driven MCWF trajectory. A single trajectory followed by one
Born sample is one unbiased realization of the unconditional Lindblad channel.
Evolution uses the backend's numerical solver tolerances. The initial state is
normalized into a new state; it is not modified. The backend's effective-
Hamiltonian mode must match the compiled model for positive evolution times.
"""
function simulate_trajectory(
    compiled::CompiledLindbladian,
    initial_state::Ket,
    time::Real,
    seed::Integer,
    backend::QuantumOpticsBackend = QuantumOpticsBackend(),
)
    final_time = Float64(time)
    isfinite(final_time) && final_time >= 0 ||
        throw(ArgumentError("evolution time must be finite and nonnegative"))
    initial_state.basis == compiled.basis ||
        throw(ArgumentError("initial state has an incompatible basis"))
    state_norm = norm(initial_state)
    isfinite(state_norm) && state_norm > 0 ||
        throw(ArgumentError("initial state must have a finite, nonzero norm"))
    normalized_initial_state = normalize(initial_state)
    final_time == 0 && return normalized_initial_state

    final_only = let target_time = final_time
        (time_value, state) -> time_value == target_time ? normalize(state) : nothing
    end
    options = backend.solver_options
    compiled_uses_effective = !isnothing(compiled.nonhermitian_hamiltonian)
    compiled_uses_effective == backend.precompute_effective_hamiltonian || throw(
        ArgumentError("simulation backend does not match the compiled effective-Hamiltonian mode"),
    )
    _, snapshots = if compiled_uses_effective
        QuantumOptics.timeevolution.mcwf_nh(
            [0.0, final_time],
            normalized_initial_state,
            compiled.nonhermitian_hamiltonian,
            compiled.scaled_jumps;
            seed = UInt(seed),
            fout = final_only,
            options...,
        )
    else
        QuantumOptics.timeevolution.mcwf(
            [0.0, final_time],
            normalized_initial_state,
            compiled.hamiltonian,
            compiled.jumps;
            rates = compiled.rates,
            Jdagger = compiled.jump_daggers,
            seed = UInt(seed),
            fout = final_only,
            options...,
        )
    end
    final_state = snapshots[end]
    final_state isa Ket || error("QuantumOptics.jl did not return the requested final state")
    return final_state
end

# Product-Pauli measurement and computational-basis sampling

function _sample_basis_index(rng::AbstractRNG, data)
    total_probability = sum(abs2, data)
    isfinite(total_probability) && total_probability > 0 ||
        error("cannot sample a zero-norm or nonfinite state")
    threshold = rand(rng) * total_probability
    cumulative = 0.0
    for index in eachindex(data)
        cumulative += abs2(data[index])
        threshold < cumulative && return Int(index)
    end
    return length(data)
end

"""Measure all qubits in a specified product-Pauli basis and return `+1/-1` outcomes."""
function measure_pauli_product(
    compiled::CompiledLindbladian,
    state::Ket,
    axes::AbstractVector{PauliAxis},
    seed::Integer,
)
    length(axes) == compiled.nqubits ||
        throw(DimensionMismatch("one measurement axis is required per qubit"))
    state.basis == compiled.basis || throw(ArgumentError("state has an incompatible basis"))
    rotations = Tuple(compiled.measurement_rotations[Int(axis)] for axis in axes)
    rotate_to_computational = LazyTensor(compiled.basis, collect(1:compiled.nqubits), rotations)
    rotated_state = rotate_to_computational * state
    sampled_index = _sample_basis_index(MersenneTwister(UInt(seed)), rotated_state.data)
    encoded = sampled_index - 1
    outcomes = Vector{Int8}(undef, compiled.nqubits)
    # QuantumOptics stores the first tensor subsystem as the fastest index.
    for site = 1:compiled.nqubits
        outcomes[site] = ((encoded >> (site - 1)) & 1) == 0 ? Int8(1) : Int8(-1)
    end
    return outcomes
end
