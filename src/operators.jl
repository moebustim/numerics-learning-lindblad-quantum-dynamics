# Local qubit operators and model validation, shared by simulation and learning.
# Pauli multiplication uses the support-union helper defined in learning.jl.

# Pauli labels, sparse words, and scalar terms

"""
    PauliAxis

The three nonidentity single-qubit Pauli axes. Their stable integer codes are
`1 = X`, `2 = Y`, and `3 = Z`.
"""
@enum PauliAxis::UInt8 begin
    PAULI_X = 0x01
    PAULI_Y = 0x02
    PAULI_Z = 0x03
end

const X_AXIS = PAULI_X
const Y_AXIS = PAULI_Y
const Z_AXIS = PAULI_Z

_axis_char(axis::PauliAxis) = axis == X_AXIS ? 'X' : axis == Y_AXIS ? 'Y' : 'Z'

function _parse_axis(c::Char)
    u = uppercase(c)
    u == 'X' && return X_AXIS
    u == 'Y' && return Y_AXIS
    u == 'Z' && return Z_AXIS
    throw(ArgumentError("expected a Pauli label I, X, Y, or Z; got '$c'"))
end

function _validate_region(region)
    result = Int[region...]
    all(>(0), result) || throw(ArgumentError("qubit indices must be positive and 1-based"))
    issorted(result) || throw(ArgumentError("qubit indices must be strictly increasing"))
    allunique(result) || throw(ArgumentError("qubit indices must be unique"))
    return result
end

"""
    PauliWord(sites, axes)
    PauliWord(region, labels)
    PauliWord(labels)

A coefficient-free Pauli string in sparse form. `sites` are sorted, unique,
1-based global qubit indices and `axes` contains only `X_AXIS`, `Y_AXIS`, or
`Z_AXIS`. In the string constructors, `I` labels are omitted from the sparse
representation. String position (or the corresponding entry in `region`) is
the qubit order.
"""
struct PauliWord
    sites::Tuple{Vararg{Int}}
    axes::Tuple{Vararg{PauliAxis}}

    function PauliWord(sites, axes)
        validated_sites = _validate_region(sites)
        length(validated_sites) == length(axes) ||
            throw(DimensionMismatch("sites and axes must have the same length"))
        all(axis -> axis isa PauliAxis, axes) ||
            throw(ArgumentError("axes must contain PauliAxis values"))
        return new(Tuple(validated_sites), Tuple(PauliAxis[axes...]))
    end
end

function PauliWord(region, labels::AbstractString)
    validated_region = _validate_region(region)
    chars = collect(labels)
    length(chars) == length(validated_region) ||
        throw(DimensionMismatch("one Pauli label is required for every site in region"))
    sites = Int[]
    axes = PauliAxis[]
    for (site, label) in zip(validated_region, chars)
        uppercase(label) == 'I' && continue
        push!(sites, site)
        push!(axes, _parse_axis(label))
    end
    return PauliWord(sites, axes)
end

PauliWord(labels::AbstractString) = PauliWord(collect(1:length(labels)), labels)
PauliWord() = PauliWord(Int[], PauliAxis[])

Base.:(==)(left::PauliWord, right::PauliWord) = left.sites == right.sites && left.axes == right.axes
Base.hash(word::PauliWord, seed::UInt) = hash(word.axes, hash(word.sites, seed))

function Base.show(io::IO, word::PauliWord)
    isempty(word.sites) && return print(io, "PauliWord(I)")
    labels = join((_axis_char(axis) for axis in word.axes))
    print(io, "PauliWord(", labels, " on ", collect(word.sites), ")")
end

"""A complex coefficient multiplying a `PauliWord`."""
struct PauliTerm
    coefficient::ComplexF64
    word::PauliWord

    function PauliTerm(coefficient::Number, word::PauliWord)
        value = ComplexF64(coefficient)
        isfinite(real(value)) && isfinite(imag(value)) ||
            throw(ArgumentError("Pauli coefficients must be finite"))
        return new(value, word)
    end
end

PauliTerm(coefficient::Number, sites, labels::AbstractString) =
    PauliTerm(coefficient, PauliWord(sites, labels))

# Local operator representations and collapse channels

"""Interface for an operator with a declared, ordered global-qubit `region`."""
abstract type AbstractLocalOperator end

"""
    PauliLocalOperator(region, terms)

A local operator expressed as Pauli strings. `region` is the declared
hyperedge and can be larger than the minimal algebraic support of a term.
Every Pauli word must be supported inside `region`.
"""
struct PauliLocalOperator <: AbstractLocalOperator
    region::Vector{Int}
    terms::Vector{PauliTerm}

    function PauliLocalOperator(region, terms::AbstractVector{PauliTerm})
        validated_region = _validate_region(region)
        region_set = Set(validated_region)
        copied_terms = PauliTerm[terms...]
        for term in copied_terms
            all(in(region_set), term.word.sites) ||
                throw(ArgumentError("Pauli term support must lie inside its declared region"))
        end
        return new(validated_region, copied_terms)
    end
end

PauliLocalOperator(term::PauliTerm; region = term.word.sites) = PauliLocalOperator(region, [term])
PauliLocalOperator(region, term::PauliTerm) = PauliLocalOperator(region, [term])

"""
    DenseLocalOperator(region, matrix)

An arbitrary operator on a local region. The matrix uses the conventional
computational basis in which the first site in the (strictly increasing)
`region` is the leftmost Kronecker factor. It is expanded into at most
`4^length(region)` Pauli strings when a backend is compiled; it is never
embedded as a global dense matrix.
"""
struct DenseLocalOperator <: AbstractLocalOperator
    region::Vector{Int}
    matrix::Matrix{ComplexF64}

    function DenseLocalOperator(region, matrix::AbstractMatrix)
        validated_region = _validate_region(region)
        expected_dimension = 2^length(validated_region)
        size(matrix) == (expected_dimension, expected_dimension) || throw(
            DimensionMismatch(
                "matrix on $(length(validated_region)) qubits must have size $(expected_dimension)x$(expected_dimension)",
            ),
        )
        values = Matrix{ComplexF64}(matrix)
        all(z -> isfinite(real(z)) && isfinite(imag(z)), values) ||
            throw(ArgumentError("local operator entries must be finite"))
        return new(validated_region, values)
    end
end

# Built-in copies also revalidate buffers that callers may have mutated.
# Custom local-operator subtypes retain their representation through deepcopy.
_copy_operator(operator::AbstractLocalOperator) = deepcopy(operator)
_copy_operator(operator::PauliLocalOperator) = PauliLocalOperator(operator.region, operator.terms)
_copy_operator(operator::DenseLocalOperator) = DenseLocalOperator(operator.region, operator.matrix)

"""
    LocalJump(operator; rate=1, id=0)

A collapse channel contributing `rate * D[operator]` to the generator, where
`D[L](rho) = L*rho*L' - (L'*L*rho + rho*L'*L)/2`. The backend passes the bare
operator and `rate` separately, so the rate must not also be absorbed as a
square root into the operator unless that is intentional.
"""
struct LocalJump
    id::UInt32
    operator::AbstractLocalOperator
    rate::Float64

    function LocalJump(operator::AbstractLocalOperator; rate::Real = 1.0, id::Integer = 0)
        rate_value = Float64(rate)
        isfinite(rate_value) && rate_value >= 0 ||
            throw(ArgumentError("jump rates must be finite and nonnegative"))
        0 <= id <= typemax(UInt32) || throw(ArgumentError("jump id is out of range"))
        return new(UInt32(id), operator, rate_value)
    end
end

# Pauli expansion, multiplication, and Hamiltonian canonicalization

function _operator_terms(operator::PauliLocalOperator; atol::Real = 0.0)
    # Explicit Pauli coefficients are user data, rather than numerical residue
    # from a basis transformation, so never discard a nonzero coefficient.
    return [term for term in operator.terms if !iszero(term.coefficient)]
end

const _PAULI_MATRICES =
    (ComplexF64[1 0; 0 1], ComplexF64[0 1; 1 0], ComplexF64[0 -im; im 0], ComplexF64[1 0; 0 -1])

# Multiplication phases for I, X, Y, Z in that order. Keeping this elementary
# Pauli algebra with the operator definitions lets both the trajectory compiler
# and the learning/projection layers use exactly the same convention.
const _PAULI_PRODUCT_PHASE = ComplexF64[
    1 1 1 1;
    1 1 im -im;
    1 -im 1 im;
    1 im -im 1;
]

function _multiply_pauli_words(first::PauliWord, second::PauliWord)
    support = _union_sites(first, second)
    first_positions = Dict(site => axis for (site, axis) in zip(first.sites, first.axes))
    second_positions = Dict(site => axis for (site, axis) in zip(second.sites, second.axes))
    phase = 1.0 + 0.0im
    sites = Int[]
    axes = PauliAxis[]
    for site in support
        first_code = UInt8(get(first_positions, site, 0x00))
        second_code = UInt8(get(second_positions, site, 0x00))
        phase *= _PAULI_PRODUCT_PHASE[Int(first_code)+1, Int(second_code)+1]
        output_code = xor(first_code, second_code)
        iszero(output_code) && continue
        push!(sites, site)
        push!(axes, PauliAxis(output_code))
    end
    return phase, PauliWord(sites, axes)
end

function _local_pauli_matrix(codes::AbstractVector{<:Integer})
    result = ones(ComplexF64, 1, 1)
    for code in codes
        result = kron(result, _PAULI_MATRICES[code+1])
    end
    return result
end

function _operator_terms(operator::DenseLocalOperator; atol::Real = 1e-12)
    number_of_sites = length(operator.region)
    terms = PauliTerm[]
    codes = zeros(Int, number_of_sites)
    for encoded = 0:(4^number_of_sites-1)
        remainder = encoded
        for position = number_of_sites:-1:1
            codes[position] = remainder % 4
            remainder ÷= 4
        end
        pauli_matrix = _local_pauli_matrix(codes)
        coefficient = tr(adjoint(pauli_matrix) * operator.matrix) / 2^number_of_sites
        abs(coefficient) <= atol && continue
        sites = Int[]
        axes = PauliAxis[]
        for (site, code) in zip(operator.region, codes)
            code == 0 && continue
            push!(sites, site)
            push!(axes, PauliAxis(code))
        end
        push!(terms, PauliTerm(coefficient, PauliWord(sites, axes)))
    end
    return terms
end

function _canonical_hermitian(operator::DenseLocalOperator; atol::Real)
    isapprox(operator.matrix, adjoint(operator.matrix); atol = atol, rtol = 0) ||
        throw(ArgumentError("every local Hamiltonian operator must be Hermitian"))
    matrix = (operator.matrix + adjoint(operator.matrix)) / 2
    return DenseLocalOperator(operator.region, matrix)
end

function _canonical_hermitian(operator::PauliLocalOperator; atol::Real)
    words = PauliWord[]
    positions = Dict{PauliWord,Int}()
    coefficients = ComplexF64[]
    for term in operator.terms
        position = get(positions, term.word, 0)
        if position == 0
            push!(words, term.word)
            push!(coefficients, term.coefficient)
            positions[term.word] = length(words)
        else
            coefficients[position] += term.coefficient
        end
    end
    all(abs(imag(value)) <= atol for value in coefficients) ||
        throw(ArgumentError("every local Hamiltonian operator must be Hermitian"))
    terms = PauliTerm[]
    for (word, coefficient) in zip(words, coefficients)
        real_coefficient = real(coefficient)
        iszero(real_coefficient) && continue
        push!(terms, PauliTerm(real_coefficient, word))
    end
    return PauliLocalOperator(operator.region, terms)
end

# Validated local generator and locality queries

"""
    LocalLindbladian(nqubits; hamiltonian, jumps, hermiticity_tolerance=1e-12)

A time-independent, local GKSL generator on labeled qubits `1:nqubits`.
Hamiltonian entries are local operators on arbitrary hyperedges. A jump may be
an arbitrary sum of Pauli strings within one local region, so correlated
`k >= 2` collapse operators are represented directly.
The model owns copies of its operator data, including jump regions and matrices.
"""
struct LocalLindbladian
    nqubits::Int
    hamiltonian::Vector{AbstractLocalOperator}
    jumps::Vector{LocalJump}

    function LocalLindbladian(
        nqubits::Int,
        hamiltonian::Vector{AbstractLocalOperator},
        jumps::Vector{LocalJump},
        ::Val{:validated},
    )
        return new(nqubits, hamiltonian, jumps)
    end
end

function LocalLindbladian(
    nqubits::Integer;
    hamiltonian = AbstractLocalOperator[],
    jumps = LocalJump[],
    hermiticity_tolerance::Real = 1e-12,
)
    n = Int(nqubits)
    n > 0 || throw(ArgumentError("nqubits must be positive"))
    tolerance = Float64(hermiticity_tolerance)
    isfinite(tolerance) && tolerance >= 0 ||
        throw(ArgumentError("hermiticity_tolerance must be finite and nonnegative"))
    supplied_hamiltonian =
        hamiltonian isa AbstractLocalOperator ? AbstractLocalOperator[hamiltonian] :
        AbstractLocalOperator[hamiltonian...]
    jump_terms = LocalJump[jumps...]

    hamiltonian_terms = AbstractLocalOperator[]
    for operator in supplied_hamiltonian
        isempty(operator.region) ||
            maximum(operator.region) <= n ||
            throw(ArgumentError("Hamiltonian region contains a site larger than nqubits"))
        push!(hamiltonian_terms, _canonical_hermitian(operator; atol = tolerance))
    end

    explicit_ids = UInt32[jump.id for jump in jump_terms if jump.id != 0]
    allunique(explicit_ids) || throw(ArgumentError("jump ids must be unique"))
    used_ids = Set(explicit_ids)
    next_automatic_id = UInt32(1)
    assigned_jumps = LocalJump[]
    for jump in jump_terms
        operator = _copy_operator(jump.operator)
        isempty(operator.region) ||
            maximum(operator.region) <= n ||
            throw(ArgumentError("jump region contains a site larger than nqubits"))
        if jump.id == 0
            while next_automatic_id in used_ids
                next_automatic_id += UInt32(1)
            end
            assigned_id = next_automatic_id
            push!(used_ids, assigned_id)
            next_automatic_id += UInt32(1)
        else
            assigned_id = jump.id
        end
        push!(assigned_jumps, LocalJump(operator; rate = jump.rate, id = assigned_id))
    end
    return LocalLindbladian(n, hamiltonian_terms, assigned_jumps, Val(:validated))
end

"""
    max_locality(model)

Return the largest declared Hamiltonian or jump region size, or zero for an
empty model. Declared regions may exceed a term's minimal algebraic support.
"""
function max_locality(model::LocalLindbladian)
    regions = (operator.region for operator in model.hamiltonian)
    h_locality = maximum((length(region) for region in regions); init = 0)
    j_locality = maximum((length(jump.operator.region) for jump in model.jumps); init = 0)
    return max(h_locality, j_locality)
end

# Local bases and Kossakowski-block conversion

"""
    local_pauli_basis(region; include_identity=false)

Return the Pauli words on a local region in lexicographic `I, X, Y, Z` order.
This ordering is also used by `jumps_from_kossakowski`.
"""
function local_pauli_basis(region; include_identity::Bool = false)
    validated_region = _validate_region(region)
    number_of_sites = length(validated_region)
    words = PauliWord[]
    first_code = include_identity ? 0 : 1
    codes = zeros(Int, number_of_sites)
    for encoded = first_code:(4^number_of_sites-1)
        remainder = encoded
        for position = number_of_sites:-1:1
            codes[position] = remainder % 4
            remainder ÷= 4
        end
        sites = Int[]
        axes = PauliAxis[]
        for (site, code) in zip(validated_region, codes)
            code == 0 && continue
            push!(sites, site)
            push!(axes, PauliAxis(code))
        end
        push!(words, PauliWord(sites, axes))
    end
    return words
end

"""
    jumps_from_kossakowski(region, G; atol=1e-12)

Diagonalize a positive-semidefinite local Kossakowski block in the nonidentity
Pauli basis returned by `local_pauli_basis(region)`. The result is a vector of
local jump operators whose sum of dissipators realizes `G`.
Eigenvalues and resulting Pauli coefficients no larger in magnitude than
`atol` are omitted, so the conversion includes these numerical truncations.
"""
function jumps_from_kossakowski(region, matrix::AbstractMatrix; atol::Real = 1e-12)
    tolerance = Float64(atol)
    isfinite(tolerance) && tolerance >= 0 ||
        throw(ArgumentError("atol must be finite and nonnegative"))
    words = local_pauli_basis(region)
    size(matrix) == (length(words), length(words)) || throw(
        DimensionMismatch("Kossakowski block must have size $(length(words))x$(length(words))"),
    )
    values = Matrix{ComplexF64}(matrix)
    all(z -> isfinite(real(z)) && isfinite(imag(z)), values) ||
        throw(ArgumentError("Kossakowski entries must be finite"))
    isapprox(values, adjoint(values); atol = tolerance, rtol = 0) ||
        throw(ArgumentError("Kossakowski block must be Hermitian"))

    decomposition = eigen(Hermitian((values + adjoint(values)) / 2))
    minimum(decomposition.values; init = 0.0) >= -tolerance ||
        throw(ArgumentError("Kossakowski block must be positive semidefinite"))
    jumps = LocalJump[]
    for column in eachindex(decomposition.values)
        eigenvalue = decomposition.values[column]
        eigenvalue <= tolerance && continue
        terms = PauliTerm[]
        for row in eachindex(words)
            coefficient = sqrt(eigenvalue) * decomposition.vectors[row, column]
            abs(coefficient) <= tolerance && continue
            push!(terms, PauliTerm(coefficient, words[row]))
        end
        push!(jumps, LocalJump(PauliLocalOperator(region, terms)))
    end
    return jumps
end
