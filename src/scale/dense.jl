# Dense references for small n (validation only). Site 1 is the leftmost
# Kronecker factor; superoperators act on column-stacked vec(rho).

_embed(op, i, n) = kron([q == i ? op : PAULI[1] for q = 1:n]...)

function _pauli_string_matrix(codes::AbstractVector{<:Integer})
    return kron([PAULI[c+1] for c in codes]...)
end

function _superop(n, Hs, Ls)
    d = 2^n
    Id = Matrix{ComplexF64}(I, d, d)
    S = zeros(ComplexF64, d^2, d^2)
    for H in Hs
        S .+= -im .* (kron(Id, H) .- kron(transpose(H), Id))
    end
    for (rate, Lop) in Ls
        LdL = Lop' * Lop
        S .+=
            rate .*
            (kron(conj(Lop), Lop) .- 0.5 .* kron(Id, LdL) .- 0.5 .* kron(transpose(LdL), Id))
    end
    return S
end

"""
    dense_liouvillian(model)

Dense `4^n x 4^n` Liouvillian (column-stacking vec) of a `KickLindbladian` or a
`LocalLindbladian`; intended for `n <= 6`.
"""
function dense_liouvillian(m::KickLindbladian)
    n = m.n
    n <= 7 || throw(ArgumentError("dense reference limited to n <= 7"))
    Hs = Matrix{ComplexF64}[]
    Ls = Tuple{Float64,Matrix{ComplexF64}}[]
    for i = 1:n
        push!(Hs, sum(m.field[a, i] * _embed(PAULI[a+1], i, n) for a = 1:3))
        push!(Ls, (m.kappa[i], _embed((PAULI[2] + im * PAULI[3]) / 2, i, n)))
        push!(Ls, (m.dephase[i], _embed(PAULI[4], i, n)))
    end
    for (e, (i, j)) in enumerate(m.edges)
        P = _embed(PAULI[m.epauli[e][1]+1], i, n) * _embed(PAULI[m.epauli[e][2]+1], j, n)
        push!(Hs, m.J[e] * P)
        push!(Ls, (m.gamma[e], P))
    end
    return _superop(n, Hs, Ls)
end

function _local_matrix(op::AbstractLocalOperator, n)
    d = 2^n
    M = zeros(ComplexF64, d, d)
    for term in LearningLindbladian._operator_terms(op)
        codes = zeros(Int, n)
        for (s, ax) in zip(term.word.sites, term.word.axes)
            codes[s] = Int(ax)
        end
        M .+= term.coefficient .* _pauli_string_matrix(codes)
    end
    return M
end

function dense_liouvillian(model::LocalLindbladian)
    n = model.nqubits
    n <= 7 || throw(ArgumentError("dense reference limited to n <= 7"))
    Hs = [_local_matrix(op, n) for op in model.hamiltonian]
    Ls = [(jump.rate, _local_matrix(jump.operator, n)) for jump in model.jumps]
    return _superop(n, Hs, Ls)
end

"""
    exact_pair_ptm(E, n, i, j)

For a superoperator matrix `E` (generator or channel, column-stacking vec),
the 16 x 16 array `D[4a_i+b_i+1, 4a_j+b_j+1] = Tr(P E(Q)) / 2^n` with
`P = s_{a_i} (x) s_{a_j}`, `Q = s_{b_i} (x) s_{b_j}` on sites `(i, j)`.
"""
function exact_pair_ptm(E::AbstractMatrix, n::Integer, i::Integer, j::Integer)
    d = 2^n
    D = zeros(16, 16)
    codes = zeros(Int, n)
    for bi = 0:3, bj = 0:3
        fill!(codes, 0)
        codes[i] = bi
        codes[j] = bj
        W = reshape(E * vec(_pauli_string_matrix(codes)), d, d)
        for ai = 0:3, aj = 0:3
            fill!(codes, 0)
            codes[i] = ai
            codes[j] = aj
            D[4ai+bi+1, 4aj+bj+1] = real(tr(_pauli_string_matrix(codes) * W)) / d
        end
    end
    return D
end

"Pair PTM of the generator itself (derivative at t = 0)."
generator_pair_ptm(S::AbstractMatrix, n::Integer, i::Integer, j::Integer) =
    exact_pair_ptm(S, n, i, j)
