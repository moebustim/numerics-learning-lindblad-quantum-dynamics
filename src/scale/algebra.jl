# Pauli tables, Fierz transform, kick PTMs and exact-data inversion (k = 2).

const PAULI =
    (ComplexF64[1 0; 0 1], ComplexF64[0 1; 1 0], ComplexF64[0 -im; im 0], ComplexF64[1 0; 0 -1])

"T1[a,q,b,p] = Tr(s_a s_q s_b s_p) with 1-based Pauli codes."
const T1 = [tr(PAULI[a] * PAULI[q] * PAULI[b] * PAULI[p]) for a = 1:4, q = 1:4, b = 1:4, p = 1:4]

"""
    ChiTable

Sparse container of chi coefficients of a 2-local generator,
`L = sum chi_{P,Q} P . Q`. `site[4p+q+1, i]` holds the coefficient of
`s_p (.) s_q` on site `i` ((I,I) is never stored, entry 1 is zero). `pair[(i,j)]`
(`i < j`) is a 16 x 16 array indexed `[4p_i+q_i+1, 4p_j+q_j+1]`; only
coordinates that are non-identity on both sites are meaningful.
"""
struct ChiTable
    n::Int
    site::Matrix{ComplexF64}
    pair::Dict{Tuple{Int,Int},Matrix{ComplexF64}}
end

ChiTable(n::Integer) =
    ChiTable(n, zeros(ComplexF64, 16, n), Dict{Tuple{Int,Int},Matrix{ComplexF64}}())

"""
    fierz_matrix()

16 x 16 matrix `Wf` with `chi[4p+q+1] = sum_ab Wf[4p+q+1, 4a+b+1] D[4a+b+1]`,
where `D[4a+b+1] = Tr(s_a L(s_b)) / 2` is the single-qubit PTM of `L`
(Fierz identity, `chi[pq] = (1/8) sum_ab Tr(s_a s_q s_b s_p) Lptm[ab]`).
"""
function fierz_matrix()
    Wf = zeros(ComplexF64, 16, 16)
    for p = 0:3, q = 0:3, a = 0:3, b = 0:3
        Wf[4p+q+1, 4a+b+1] = T1[a+1, q+1, b+1, p+1] / 8
    end
    return Wf
end

"""
    shadow_tables()

Process-shadow tables of the prototype. `Phi[4p+q+1, z+1]` is the single-shot
unbiased estimate of the PTM entry `Tr(s_p E(s_q))/2` from symbol `z`;
`Phiid` is the same for the identity channel (control variate).
"""
function shadow_tables()
    Phi = zeros(16, 36)
    Phiid = zeros(16, 36)
    for a = 0:2, sb = 0:1, c = 0:2, ob = 0:1
        z = a * 12 + sb * 6 + c * 2 + ob + 1
        s = 1 - 2sb
        o = 1 - 2ob
        for p = 0:3, q = 0:3
            fout = p == 0 ? 1.0 : (c == p - 1 ? 3.0 * o : 0.0)
            fin = q == 0 ? 1.0 : (a == q - 1 ? 3.0 * s : 0.0)
            fid = p == 0 ? 1.0 : ((c == p - 1 && a == p - 1) ? 3.0 * s : 0.0)
            Phi[4p+q+1, z] = fout * fin
            Phiid[4p+q+1, z] = fid * fin
        end
    end
    return Phi, Phiid
end

"16 x 16 real PTM of U = exp(-i theta s_pi (x) s_pj), index 4 a_first + a_second (0-based)."
function kick_ptm(pi::Integer, pj::Integer, theta::Real)
    P = kron(PAULI[pi+1], PAULI[pj+1])
    U = cos(theta) * Matrix{ComplexF64}(I, 4, 4) - im * sin(theta) * P
    K = zeros(16, 16)
    for a = 0:15, b = 0:15
        A = kron(PAULI[a÷4+1], PAULI[a%4+1])
        B = kron(PAULI[b÷4+1], PAULI[b%4+1])
        K[a+1, b+1] = real(tr(A * U * B * U')) / 4
    end
    return K
end

"4 x 4 unitary exp(-i theta s_pi (x) s_pj), basis index 2 b_first + b_second."
function kick_unitary(pi::Integer, pj::Integer, theta::Real)
    P = kron(PAULI[pi+1], PAULI[pj+1])
    return cos(theta) * Matrix{ComplexF64}(I, 4, 4) - im * sin(theta) * P
end

"""
    local_sums_from_ptm(pair_ptm, n)

Fierz-transform pair PTM data into local sums. `pair_ptm(i, j)` must return the
16 x 16 array `D[4a_i+b_i+1, 4a_j+b_j+1] = Tr((s_a (x) s_a') L(s_b (x) s_b'))/4`
restricted to sites `(i, j)` (identity elsewhere). Returns `(y1, y2)` with `y1`
16 x n and `y2::Dict` of 16 x 16 arrays.
"""
function local_sums_from_ptm(pair_ptm, n::Integer)
    Wf = fierz_matrix()
    y1 = zeros(ComplexF64, 16, n)
    y2 = Dict{Tuple{Int,Int},Matrix{ComplexF64}}()
    for i = 1:n, j = (i+1):n
        D = pair_ptm(i, j)
        y2[(i, j)] = Wf * D * transpose(Wf)
        y1[:, i] = Wf * D[:, 1]
        y1[:, j] = Wf * D[1, :]
    end
    return y1, y2
end

"""
    invert_local_sums(y1, y2, n)

Exact inverse `Z^{-1}` (inclusion-exclusion) for `k = 2` without thresholds.
Pair coordinates are the local sums themselves (restricted to non-identity on
both sites); single-site coordinates subtract the diagonal extensions
`(p,q) (x) (a,a)`, `a = 1..3`, over every other site.
"""
function invert_local_sums(y1::AbstractMatrix, y2::AbstractDict, n::Integer)
    chi = ChiTable(n)
    chi.site .= y1
    for ((i, j), Y) in y2
        C = copy(Y)
        C[1, :] .= 0
        C[:, 1] .= 0
        chi.pair[(i, j)] = C
        for a = 1:3
            @views chi.site[:, i] .-= Y[:, 5a+1]
            @views chi.site[:, j] .-= Y[5a+1, :]
        end
    end
    chi.site[1, :] .= 0
    return chi
end

"Largest absolute difference over all chi coordinates of two tables (missing pairs count as zero)."
function chi_error(a::ChiTable, b::ChiTable)
    a.n == b.n || throw(DimensionMismatch("tables for different n"))
    err = 0.0
    for i = 1:a.n, pq = 2:16
        err = max(err, abs(a.site[pq, i] - b.site[pq, i]))
    end
    for key in union(keys(a.pair), keys(b.pair))
        A = get(a.pair, key, nothing)
        B = get(b.pair, key, nothing)
        for r = 2:16, c = 2:16
            va = A === nothing ? 0.0im : A[r, c]
            vb = B === nothing ? 0.0im : B[r, c]
            err = max(err, abs(va - vb))
        end
    end
    return err
end
