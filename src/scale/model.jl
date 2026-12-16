# Kick-decomposable Lindbladians.

"""
    KickLindbladian

    L = sum_i [ -i [h_i . sigma, .] + kappa_i D[(X+iY)/2] + dephase_i D[Z] ]
      + sum_e [ -i J_e [P_e, .] + gamma_e (P_e . P_e - .) ]

on a simple graph with edges `(i, j)`, `i < j`. `epauli[e] = (p_i, p_j)` are the
Pauli codes (1..3) of the two-qubit Pauli `P_e` on the endpoints in edge order;
`field[:, i]` holds `(h^x, h^y, h^z)`. Every `gamma_e` must be positive (the
kick identity needs dephasing in the same Pauli as the coupling).
"""
struct KickLindbladian
    n::Int
    edges::Vector{Tuple{Int,Int}}
    epauli::Vector{Tuple{Int,Int}}
    J::Vector{Float64}
    gamma::Vector{Float64}
    field::Matrix{Float64}
    kappa::Vector{Float64}
    dephase::Vector{Float64}

    function KickLindbladian(n::Integer, edges, epauli, J, gamma, field, kappa, dephase)
        n > 0 || throw(ArgumentError("n must be positive"))
        m = length(edges)
        (length(epauli) == m && length(J) == m && length(gamma) == m) ||
            throw(DimensionMismatch("one Pauli, J and gamma per edge"))
        size(field) == (3, n) || throw(DimensionMismatch("field must be 3 x n"))
        (length(kappa) == n && length(dephase) == n) ||
            throw(DimensionMismatch("kappa, dephase need n entries"))
        E = Tuple{Int,Int}[]
        P = Tuple{Int,Int}[]
        seen = Set{Tuple{Int,Int}}()
        for (e, (i, j)) in enumerate(edges)
            (1 <= i <= n && 1 <= j <= n && i != j) || throw(ArgumentError("invalid edge ($i, $j)"))
            (pi, pj) = epauli[e]
            (1 <= pi <= 3 && 1 <= pj <= 3) ||
                throw(ArgumentError("edge Pauli codes must be in 1:3"))
            if i > j
                (i, j) = (j, i)
                (pi, pj) = (pj, pi)
            end
            (i, j) in seen &&
                throw(ArgumentError("duplicate edge ($i, $j): the graph must be simple"))
            push!(seen, (i, j))
            push!(E, (i, j))
            push!(P, (pi, pj))
        end
        all(g -> isfinite(g) && g > 0, gamma) ||
            throw(ArgumentError("every gamma_e must be positive"))
        all(isfinite, J) || throw(ArgumentError("J must be finite"))
        all(isfinite, field) || throw(ArgumentError("fields must be finite"))
        all(x -> isfinite(x) && x >= 0, kappa) || throw(ArgumentError("kappa must be nonnegative"))
        all(x -> isfinite(x) && x >= 0, dephase) ||
            throw(ArgumentError("dephase must be nonnegative"))
        return new(
            Int(n),
            E,
            P,
            Float64.(collect(J)),
            Float64.(collect(gamma)),
            Matrix{Float64}(field),
            Float64.(collect(kappa)),
            Float64.(collect(dephase)),
        )
    end
end

nedges(m::KickLindbladian) = length(m.edges)

_fill(x::Number, len) = fill(Float64(x), len)
_fill(x::AbstractVector, len) =
    (length(x) == len || throw(DimensionMismatch("expected $len entries")); Float64.(x))
_fillp(x::Tuple{<:Integer,<:Integer}, len) = fill((Int(x[1]), Int(x[2])), len)
_fillp(x::AbstractVector, len) = (
    length(x) == len || throw(DimensionMismatch("expected $len entries"));
    [(Int(a), Int(b)) for (a, b) in x]
)

"""
    KickLindbladian(n, edges; pauli=(3,3), J, gamma, field=zeros(3,n), kappa=0, dephase=0)

Model on an arbitrary edge list. Scalars are broadcast to every edge or site.
"""
function KickLindbladian(
    n::Integer,
    edges::AbstractVector;
    pauli = (3, 3),
    J,
    gamma,
    field = zeros(3, n),
    kappa = 0.0,
    dephase = 0.0,
)
    m = length(edges)
    return KickLindbladian(
        n,
        collect(edges),
        _fillp(pauli, m),
        _fill(J, m),
        _fill(gamma, m),
        field,
        _fill(kappa, n),
        _fill(dephase, n),
    )
end

# ------------------------------------------------------------------ graphs

"Open Lx x Ly grid, site (x, y) -> (y-1) Lx + x, edges in prototype order."
function grid_edges(Lx::Integer, Ly::Integer = Lx)
    idx(x, y) = (y - 1) * Lx + x
    e = Tuple{Int,Int}[]
    for y = 1:Ly, x = 1:Lx
        x < Lx && push!(e, (idx(x, y), idx(x + 1, y)))
        y < Ly && push!(e, (idx(x, y), idx(x, y + 1)))
    end
    return e
end

"Open chain 1-2-...-n."
chain_edges(n::Integer) = [(i, i + 1) for i = 1:(n-1)]

"""
    random_cubic_matchings(n, rng)

Three random perfect matchings of `1:n` (`n` even) whose union is a simple
cubic graph; all three are redrawn until no edge repeats. Returns a tuple of
three sorted edge vectors.
"""
function random_cubic_matchings(n::Integer, rng::AbstractRNG)
    (iseven(n) && n >= 4) || throw(ArgumentError("a cubic graph needs an even n >= 4"))
    while true
        ms = ntuple(3) do _
            perm = randperm(rng, n)
            sort!([minmax(perm[2k-1], perm[2k]) for k = 1:(n÷2)])
        end
        all_edges = vcat(ms...)
        allunique(all_edges) && return ms
    end
end

random_cubic_edges(n::Integer, rng::AbstractRNG) = vcat(random_cubic_matchings(n, rng)...)

# ------------------------------------------------------------------ campaign models

_u(rng, r) = r[1] + (r[2] - r[1]) * rand(rng)

"""
    coef_grid_model(L; seed)

Reference configuration on the open L x L grid: ZZ couplings,
`h^x in [0.192, 0.288]`, `J in [0.2635, 0.3565]`, `gamma in [0.144, 0.216]`,
`kappa in [0.32, 0.48]`, no onsite dephasing.
"""
function coef_grid_model(L::Integer; seed::Integer)
    rng = Xoshiro(seed)
    n = L * L
    edges = grid_edges(L, L)
    field = zeros(3, n)
    for i = 1:n
        field[1, i] = _u(rng, (0.192, 0.288))
    end
    J = [_u(rng, (0.2635, 0.3565)) for _ in edges]
    gamma = [_u(rng, (0.144, 0.216)) for _ in edges]
    kappa = [_u(rng, (0.32, 0.48)) for _ = 1:n]
    return KickLindbladian(n, edges, fill((3, 3), length(edges)), J, gamma, field, kappa, zeros(n))
end

"""
    struct_rr3_model(n; seed)

Random cubic graph from three perfect matchings carrying XX, YY and ZZ;
`J_e = +-U[0.2, 0.3]`, `gamma_e ~ U[0.2, 0.3]`; per site a field `+-U[0.2, 0.3]`
along a uniformly chosen axis and `kappa_i ~ U[0.8, 1.2]`.
"""
function struct_rr3_model(n::Integer; seed::Integer)
    rng = Xoshiro(seed)
    ms = random_cubic_matchings(n, rng)
    edges = Tuple{Int,Int}[]
    paulis = Tuple{Int,Int}[]
    for (axis, mt) in enumerate(ms), e in mt
        push!(edges, e)
        push!(paulis, (axis, axis))
    end
    J = [rand(rng, (-1, 1)) * _u(rng, (0.2, 0.3)) for _ in edges]
    gamma = [_u(rng, (0.2, 0.3)) for _ in edges]
    field = zeros(3, n)
    for i = 1:n
        field[rand(rng, 1:3), i] = rand(rng, (-1, 1)) * _u(rng, (0.2, 0.3))
    end
    kappa = [_u(rng, (0.8, 1.2)) for _ = 1:n]
    return KickLindbladian(n, edges, paulis, J, gamma, field, kappa, zeros(n))
end

"""
    tail_chain_model(n; power, range, seed)

Approximately sparse open chain: every pair `(i, j)` with
`r = j - i <= range` carries a `ZZ` coupling `J_ij = J0_ij r^-power` and `ZZ`
dephasing `gamma_ij = g0_ij r^-power`, with `J0_ij in [0.2635, 0.3565]` and
`g0_ij in [0.144, 0.216]` (the ranges of `coef_grid_model`); per site
`h^x in [0.192, 0.288]` and `kappa in [0.32, 0.48]`, no onsite dephasing.
Edges are listed by first site, then distance. Draw order as in
`coef_grid_model`: fields, prefactors `J0`, prefactors `g0`, damping.
"""
function tail_chain_model(n::Integer; power::Real, range::Integer, seed::Integer)
    n >= 2 || throw(ArgumentError("a chain needs n >= 2"))
    range >= 1 || throw(ArgumentError("range must be at least 1"))
    (isfinite(power) && power >= 0) || throw(ArgumentError("power must be finite and nonnegative"))
    rng = Xoshiro(seed)
    edges = [(i, i + r) for i = 1:n for r = 1:min(range, n-i)]
    field = zeros(3, n)
    for i = 1:n
        field[1, i] = _u(rng, (0.192, 0.288))
    end
    scale = [Float64(j - i)^(-Float64(power)) for (i, j) in edges]
    J = [_u(rng, (0.2635, 0.3565)) for _ in edges] .* scale
    gamma = [_u(rng, (0.144, 0.216)) for _ in edges] .* scale
    kappa = [_u(rng, (0.32, 0.48)) for _ = 1:n]
    return KickLindbladian(n, edges, fill((3, 3), length(edges)), J, gamma, field, kappa, zeros(n))
end

# ------------------------------------------------------------------ single-site generator

"Single-qubit superoperator action L_i(rho) on a 2x2 matrix."
function site_generator(m::KickLindbladian, i::Int, rho::AbstractMatrix)
    H = m.field[1, i] * PAULI[2] + m.field[2, i] * PAULI[3] + m.field[3, i] * PAULI[4]
    lower = (PAULI[2] + im * PAULI[3]) / 2
    out = -im * (H * rho - rho * H)
    out += m.kappa[i] * (lower * rho * lower' - (lower' * lower * rho + rho * lower' * lower) / 2)
    out += m.dephase[i] * (PAULI[4] * rho * PAULI[4] - rho)
    return out
end

"4x4 real PTM generator of site i: d/dt v = M v with v_a = Tr(rho s_a)."
function site_ptm_generator(m::KickLindbladian, i::Int)
    M = zeros(4, 4)
    for a = 1:4, b = 1:4
        M[a, b] = real(tr(PAULI[a] * site_generator(m, i, PAULI[b]))) / 2
    end
    return M
end

"4x4 chi array of site i: L_i(rho) = sum chi[p+1,q+1] s_p rho s_q."
function site_chi(m::KickLindbladian, i::Int)
    S = zeros(ComplexF64, 4, 4)
    for col = 1:4
        E = zeros(ComplexF64, 2, 2)
        E[col] = 1
        S[:, col] = vec(site_generator(m, i, E))
    end
    chi = zeros(ComplexF64, 4, 4)
    for p = 1:4, q = 1:4
        B = kron(transpose(PAULI[q]), PAULI[p])
        chi[p, q] = tr(B' * S) / 4
    end
    return chi
end

"""
    true_chi(model) -> ChiTable

Exact chi coefficients over the non-identity index set: site coordinates from
the single-site generators, and per edge `(P_e, I) = -i J`, `(I, P_e) = +i J`,
`(P_e, P_e) = gamma`. The `(I, I)` constant is not a coordinate.
"""
function true_chi(m::KickLindbladian)
    chi = ChiTable(m.n)
    for i = 1:m.n
        c = site_chi(m, i)
        for p = 0:3, q = 0:3
            (p, q) == (0, 0) && continue
            chi.site[4p+q+1, i] = c[p+1, q+1]
        end
    end
    for (e, (i, j)) in enumerate(m.edges)
        (pi, pj) = m.epauli[e]
        c = get!(() -> zeros(ComplexF64, 16, 16), chi.pair, (i, j))
        c[4pi+1, 4pj+1] += -im * m.J[e]
        c[pi+1, pj+1] += im * m.J[e]
        c[5pi+1, 5pj+1] += m.gamma[e]
    end
    return chi
end

# ------------------------------------------------------------------ interaction strength

"""
    term_norms(model) -> (site_norms, edge_norms)

Induced Hilbert-Schmidt norms `||L_e^dagger||_{2->2}` of the natural terms (one
per site, one per edge). The normalized PTM is the superoperator in an
orthonormal basis, so the norm is its largest singular value; the adjoint and
tensoring with identities do not change it.
"""
function term_norms(m::KickLindbladian)
    site = [opnorm(site_ptm_generator(m, i)) for i = 1:m.n]
    edge = map(eachindex(m.edges)) do e
        (pi, pj) = m.epauli[e]
        P = kron(PAULI[pi+1], PAULI[pj+1])
        M = zeros(16, 16)
        for a = 0:15, b = 0:15
            A = kron(PAULI[a÷4+1], PAULI[a%4+1])
            B = kron(PAULI[b÷4+1], PAULI[b%4+1])
            LB = -im * m.J[e] * (P * B - B * P) + m.gamma[e] * (P * B * P - B)
            M[a+1, b+1] = real(tr(A * LB)) / 4
        end
        opnorm(M)
    end
    return site, edge
end

"""
    alpha_bound(model)

Weighted interaction strength `alpha = max_u sum_{e ∋ u} ||L_e^dagger||_{2->2}`
of the natural decomposition (paper, eq. weightedintersectiondegree).
"""
function alpha_bound(m::KickLindbladian)
    site, edge = term_norms(m)
    acc = copy(site)
    for (e, (i, j)) in enumerate(m.edges)
        acc[i] += edge[e]
        acc[j] += edge[e]
    end
    return maximum(acc)
end

# ------------------------------------------------------------------ conversion

const _AXIS_LABEL = ('X', 'Y', 'Z')

"""
    to_local_lindbladian(model) -> LocalLindbladian

The same generator in the package's general representation (for cross-checks
at small n). Zero rates and fields are omitted.
"""
function to_local_lindbladian(m::KickLindbladian)
    ham = AbstractLocalOperator[]
    jumps = LocalJump[]
    for i = 1:m.n
        terms = PauliTerm[
            PauliTerm(m.field[a, i], [i], string(_AXIS_LABEL[a])) for a = 1:3 if m.field[a, i] != 0
        ]
        isempty(terms) || push!(ham, PauliLocalOperator([i], terms))
        if m.kappa[i] > 0
            lower = PauliLocalOperator([i], [PauliTerm(0.5, [i], "X"), PauliTerm(0.5im, [i], "Y")])
            push!(jumps, LocalJump(lower; rate = m.kappa[i]))
        end
        if m.dephase[i] > 0
            push!(
                jumps,
                LocalJump(PauliLocalOperator([i], [PauliTerm(1.0, [i], "Z")]); rate = m.dephase[i]),
            )
        end
    end
    for (e, (i, j)) in enumerate(m.edges)
        (pi, pj) = m.epauli[e]
        label = string(_AXIS_LABEL[pi], _AXIS_LABEL[pj])
        if m.J[e] != 0
            push!(ham, PauliLocalOperator([i, j], [PauliTerm(m.J[e], [i, j], label)]))
        end
        push!(
            jumps,
            LocalJump(
                PauliLocalOperator([i, j], [PauliTerm(1.0, [i, j], label)]);
                rate = m.gamma[e],
            ),
        )
    end
    return LocalLindbladian(m.n; hamiltonian = ham, jumps = jumps)
end
