# Exact streaming sampler of the process-shadow protocol for a KickLindbladian.
#
# One shot: every qubit draws (input axis, input sign, measured axis) uniformly
# (18 combinations). Kicks on edge e form a Poisson process of rate
# Gamma_e = (J^2 + gamma^2) / gamma on [0, t]; between kicks every qubit evolves
# under its own single-qubit channel. Qubits touched by no kick are read from a
# per-site outcome table. Each connected cluster of kicked qubits is simulated
# exactly on its own: in the Pauli-vector (density) representation up to
# `sv_threshold` qubits, otherwise by a pure-state trajectory with
# Kraus-sampled single-qubit channels (up to MAX_CLUSTER qubits).

const MAX_CLUSTER = 26
const MAX_DENSITY = 8

"""
    KickSampler(model; sv_threshold=4)

Precomputed per-site channel data and per-edge kick data. Clusters with more
than `sv_threshold` qubits use the pure-state path (`sv_threshold = 0` forces
it for every cluster; `sv_threshold >= MAX_DENSITY` is not allowed).
"""
struct KickSampler
    model::KickLindbladian
    M::Vector{Matrix{Float64}}
    V::Vector{Matrix{ComplexF64}}
    lam::Vector{Vector{ComplexF64}}
    Vinv::Vector{Matrix{ComplexF64}}
    fallback::Vector{Bool}
    K::Vector{Matrix{Float64}}
    Kidx::Vector{Matrix{Int}}
    Kval::Vector{Matrix{Float64}}
    U::Vector{Matrix{ComplexF64}}
    Gamma::Vector{Float64}
    ei::Vector{Int32}
    ej::Vector{Int32}
    sv_threshold::Int
end

kick_rate(J, g) = (J^2 + g^2) / g
kick_angle(J, g) = atan(g, J)

function KickSampler(m::KickLindbladian; sv_threshold::Integer = 4)
    0 <= sv_threshold <= MAX_DENSITY ||
        throw(ArgumentError("sv_threshold must be in 0:$MAX_DENSITY"))
    M = [site_ptm_generator(m, i) for i = 1:m.n]
    V = Matrix{ComplexF64}[]
    lam = Vector{ComplexF64}[]
    Vinv = Matrix{ComplexF64}[]
    fallback = Bool[]
    for Mi in M
        F = eigen(Mi)
        Vi = ComplexF64.(F.vectors)
        li = ComplexF64.(F.values)
        ok = cond(Vi) < 1e6
        Vii = ok ? inv(Vi) : zeros(ComplexF64, 4, 4)
        if ok
            for tau in (0.05, 0.5, 2.0)
                Rt = real(Vi * Diagonal(exp.(tau .* li)) * Vii)
                ok &= maximum(abs.(Rt .- exp(tau .* Mi))) < 1e-12
            end
        end
        push!(V, Vi)
        push!(lam, li)
        push!(Vinv, Vii)
        push!(fallback, !ok)
    end
    K = [kick_ptm(m.epauli[e]..., kick_angle(m.J[e], m.gamma[e])) for e in eachindex(m.edges)]
    U = [kick_unitary(m.epauli[e]..., kick_angle(m.J[e], m.gamma[e])) for e in eachindex(m.edges)]
    Gamma = [kick_rate(m.J[e], m.gamma[e]) for e in eachindex(m.edges)]
    ei = Int32[e[1] for e in m.edges]
    ej = Int32[e[2] for e in m.edges]
    sparse = map(_sparse_kick, K)
    return KickSampler(
        m,
        M,
        V,
        lam,
        Vinv,
        fallback,
        K,
        first.(sparse),
        last.(sparse),
        U,
        Gamma,
        ei,
        ej,
        Int(sv_threshold),
    )
end

"Rows of a Pauli-rotation PTM have at most two nonzeros (Q and PQ); entries below 1e-15 are rounding noise."
function _sparse_kick(K::Matrix{Float64})
    idx = zeros(Int, 2, 16)
    val = zeros(2, 16)
    for row = 1:16
        nz = findall(x -> abs(x) > 1e-15, K[row, :])
        length(nz) <= 2 || error("kick PTM row with more than two nonzeros")
        idx[:, row] .= row
        for (k, c) in enumerate(nz)
            idx[k, row] = c
            val[k, row] = K[row, c]
        end
    end
    return idx, val
end

"R <- PTM of the single-qubit channel exp(tau L_i)."
function site_channel!(R::AbstractMatrix{Float64}, s::KickSampler, i::Integer, tau::Float64)
    if @inbounds s.fallback[i]
        R .= exp(tau .* s.M[i])
        return R
    end
    V = s.V[i]
    lam = s.lam[i]
    Vinv = s.Vinv[i]
    @inbounds begin
        e1 = exp(tau * lam[1])
        e2 = exp(tau * lam[2])
        e3 = exp(tau * lam[3])
        e4 = exp(tau * lam[4])
        for b = 1:4
            w1 = e1 * Vinv[1, b]
            w2 = e2 * Vinv[2, b]
            w3 = e3 * Vinv[3, b]
            w4 = e4 * Vinv[4, b]
            for a = 1:4
                R[a, b] = real(V[a, 1] * w1 + V[a, 2] * w2 + V[a, 3] * w3 + V[a, 4] * w4)
            end
        end
    end
    return R
end

# ------------------------------------------------------------------ per-node tables

"""
    NodeTables

Per-time tables: `thr[combo+1, i]` is P(outcome +1) of an unkicked qubit `i` as
a UInt64 threshold (`combo = 6a + 3sbit + c`); per-edge kick probability,
thinning acceptance and Poisson parameters.
"""
struct NodeTables
    t::Float64
    thr::Matrix{UInt64}
    pmax::Float64
    logq::Float64
    accept::Vector{Float64}
    uniform::Bool
    lam::Vector{Float64}
    pk::Vector{Float64}
    emlam::Vector{Float64}
end

_prob_threshold(p) =
    p >= 1 ? typemax(UInt64) : p <= 0 ? UInt64(0) : unsafe_trunc(UInt64, p * 18446744073709551616.0)

function node_tables(s::KickSampler, t::Real)
    t = Float64(t)
    (isfinite(t) && t >= 0) || throw(ArgumentError("time must be finite and nonnegative"))
    n = s.model.n
    thr = zeros(UInt64, 18, n)
    R = zeros(4, 4)
    for i = 1:n
        site_channel!(R, s, i, t)
        for a = 0:2, sb = 0:1, c = 0:2
            p = (1 + R[c+2, 1] + (1 - 2sb) * R[c+2, a+2]) / 2
            thr[6a+3sb+c+1, i] = _prob_threshold(p)
        end
    end
    lam = s.Gamma .* t
    pk = -expm1.(-lam)
    pmax = isempty(pk) ? 0.0 : maximum(pk)
    accept = pmax > 0 ? pk ./ pmax : zeros(length(pk))
    uniform = all(==(pmax), pk)
    return NodeTables(t, thr, pmax, log1p(-pmax), accept, uniform, lam, pk, exp.(-lam))
end

# ------------------------------------------------------------------ workspace and statistics

"Cluster statistics: `hist[m]` counts clusters with `m` qubits."
mutable struct SamplerStats
    shots::Int
    kicks::Int
    nclusters::Int
    maxcluster::Int
    hist::Vector{Int}
end
SamplerStats() = SamplerStats(0, 0, 0, 0, zeros(Int, MAX_CLUSTER))

function merge_stats!(a::SamplerStats, b::SamplerStats)
    a.shots += b.shots
    a.kicks += b.kicks
    a.nclusters += b.nclusters
    a.maxcluster = max(a.maxcluster, b.maxcluster)
    a.hist .+= b.hist
    return a
end

mutable struct SamplerWorkspace
    kedge::Vector{Int32}
    ktime::Vector{Float64}
    kcl::Vector{Int32}
    grouped::Vector{Int32}
    cstart::Vector{Int32}
    ccount::Vector{Int32}
    parent::Vector{Int32}
    pstamp::Vector{Int}
    croot::Vector{Int32}
    cstamp::Vector{Int}
    loc::Vector{Int32}
    lstamp::Vector{Int}
    members::Vector{Int32}
    combo::Vector{Int8}
    last::Vector{Float64}
    R::Matrix{Float64}
    x16::Vector{Float64}
    v::Vector{Float64}
    ix::Vector{Int}
    w::Vector{Float64}
    psi::Vector{ComplexF64}
    kraus::Array{ComplexF64,3}
    choi::Matrix{ComplexF64}
    probs::Vector{Float64}
    tick::Int
    ltick::Int
    stats::SamplerStats
end

function SamplerWorkspace(s::KickSampler)
    n = s.model.n
    m = max(nedges(s.model), 1)
    dmax = 4^max(s.sv_threshold, 2)
    return SamplerWorkspace(
        sizehint!(Int32[], 4m),
        sizehint!(Float64[], 4m),
        sizehint!(Int32[], 4m),
        zeros(Int32, 4m),
        zeros(Int32, n + 2),
        zeros(Int32, n + 2),
        zeros(Int32, n),
        zeros(Int, n),
        zeros(Int32, n),
        zeros(Int, n),
        zeros(Int32, n),
        zeros(Int, n),
        zeros(Int32, n),
        zeros(Int8, n),
        zeros(n),
        zeros(4, 4),
        zeros(16),
        zeros(dmax),
        zeros(Int, 2^MAX_DENSITY),
        zeros(2^MAX_DENSITY),
        ComplexF64[],
        zeros(ComplexF64, 2, 2, 4),
        zeros(ComplexF64, 4, 4),
        zeros(4),
        0,
        0,
        SamplerStats(),
    )
end

# ------------------------------------------------------------------ random streams

@inline function _splitmix(x::UInt64)
    x += 0x9e3779b97f4a7c15
    x = (x ⊻ (x >> 30)) * 0xbf58476d1ce4e5b9
    x = (x ⊻ (x >> 27)) * 0x94d049bb133111eb
    return x ⊻ (x >> 31)
end

"""
    chunk_rng(seed, replicate, node, chunk)

Independent random stream for one chunk; the output of a run depends only on
these four keys and the chunk size, never on the number of worker tasks.
"""
function chunk_rng(seed::Integer, replicate::Integer, node::Integer, chunk::Integer)
    h = _splitmix(UInt64(seed) ⊻ 0x5ca1ab1e0ddba11)
    h = _splitmix(h ⊻ (replicate % UInt64))
    h = _splitmix(h ⊻ (node % UInt64))
    h = _splitmix(h ⊻ (chunk % UInt64))
    return Xoshiro(h)
end

# ------------------------------------------------------------------ chunk sampling

@inline function _find!(parent::Vector{Int32}, x::Int32)
    @inbounds while parent[x] != x
        parent[x] = parent[parent[x]]
        x = parent[x]
    end
    return x
end

"Poisson(lam) conditioned on >= 1, by inversion."
@inline function _poisson_pos(rng, lam::Float64, pk::Float64, emlam::Float64)
    u = rand(rng) * pk
    k = 1
    p = lam * emlam
    cum = p
    while cum < u && k < 100_000
        k += 1
        p *= lam / k
        cum += p
    end
    return k
end

"""
    sample_chunk!(Z, sampler, tables, rng, ws)

Fill `Z` (shots x sites, `Matrix{UInt8}` or a view with unit-stride columns)
with exact process-shadow symbols at the node time `tables.t`.
"""
function sample_chunk!(
    Z::AbstractMatrix{UInt8},
    s::KickSampler,
    nt::NodeTables,
    rng::AbstractRNG,
    ws::SamplerWorkspace,
)
    S, n = size(Z)
    n == s.model.n || throw(DimensionMismatch("chunk has $n columns for $(s.model.n) sites"))
    thr = nt.thr
    # product part: one 64-bit draw per qubit-shot gives the combination and the outcome
    @inbounds for i = 1:n
        for r = 1:S
            x = rand(rng, UInt64)
            prod = UInt128(x) * UInt128(18)
            combo = (prod >> 64) % Int
            lo = prod % UInt64
            Z[r, i] = UInt8(2combo) | (lo < thr[combo+1, i] ? 0x00 : 0x01)
        end
    end
    nt.pmax > 0 || (ws.stats.shots += S; return Z)
    E = nedges(s.model)
    t = nt.t
    for r = 1:S
        empty!(ws.kedge)
        empty!(ws.ktime)
        e = 0
        @inbounds while true
            skipf = floor(log1p(-rand(rng)) / nt.logq)   # geometric number of non-candidates
            skipf >= E - e && break
            e += Int(skipf) + 1
            nt.uniform || rand(rng) < nt.accept[e] || continue
            k = _poisson_pos(rng, nt.lam[e], nt.pk[e], nt.emlam[e])
            for _ = 1:k
                push!(ws.kedge, Int32(e))
                push!(ws.ktime, rand(rng) * t)
            end
        end
        isempty(ws.kedge) || _simulate_clusters!(Z, r, s, t, rng, ws)
    end
    ws.stats.shots += S
    return Z
end

function _simulate_clusters!(Z, r, s::KickSampler, t, rng, ws::SamplerWorkspace)
    nk = length(ws.kedge)
    ws.stats.kicks += nk
    ws.tick += 1
    tick = ws.tick
    parent = ws.parent
    @inbounds for k = 1:nk
        e = ws.kedge[k]
        i = s.ei[e]
        j = s.ej[e]
        if ws.pstamp[i] != tick
            ws.pstamp[i] = tick
            parent[i] = i
        end
        if ws.pstamp[j] != tick
            ws.pstamp[j] = tick
            parent[j] = j
        end
        ri = _find!(parent, i)
        rj = _find!(parent, j)
        ri != rj && (parent[ri] = rj)
    end
    resize!(ws.kcl, nk)
    length(ws.grouped) < nk && resize!(ws.grouped, 2nk)
    nc = 0
    @inbounds for k = 1:nk
        root = _find!(parent, s.ei[ws.kedge[k]])
        if ws.cstamp[root] != tick
            ws.cstamp[root] = tick
            nc += 1
            ws.croot[root] = nc
            ws.ccount[nc] = 0
        end
        c = ws.croot[root]
        ws.kcl[k] = c
        ws.ccount[c] += 1
    end
    @inbounds begin
        ws.cstart[1] = 0
        for c = 1:nc
            ws.cstart[c+1] = ws.cstart[c] + ws.ccount[c]
            ws.ccount[c] = ws.cstart[c]
        end
        for k = 1:nk
            c = ws.kcl[k]
            ws.ccount[c] += 1
            ws.grouped[ws.ccount[c]] = k
        end
    end
    for c = 1:nc
        lo = Int(ws.cstart[c]) + 1
        hi = Int(ws.cstart[c+1])
        # insertion sort of the cluster's kicks by time
        @inbounds for a = (lo+1):hi
            key = ws.grouped[a]
            tk = ws.ktime[key]
            b = a - 1
            while b >= lo && ws.ktime[ws.grouped[b]] > tk
                ws.grouped[b+1] = ws.grouped[b]
                b -= 1
            end
            ws.grouped[b+1] = key
        end
        ws.ltick += 1
        lt = ws.ltick
        mm = 0
        @inbounds for a = lo:hi
            e = ws.kedge[ws.grouped[a]]
            for x in (s.ei[e], s.ej[e])
                if ws.lstamp[x] != lt
                    ws.lstamp[x] = lt
                    mm += 1
                    mm <= MAX_CLUSTER || error(
                        "kicked cluster exceeds $MAX_CLUSTER qubits; the shot cannot be simulated exactly",
                    )
                    ws.members[mm] = x
                    ws.loc[x] = mm
                    ws.combo[mm] = Int8(Z[r, x] >> 1)
                end
            end
        end
        st = ws.stats
        st.nclusters += 1
        st.maxcluster = max(st.maxcluster, mm)
        st.hist[mm] += 1
        bits =
            mm <= s.sv_threshold ? _cluster_density!(s, t, rng, ws, lo, hi, mm) :
            _cluster_sv!(s, t, rng, ws, lo, hi, mm)
        @inbounds for q = 1:mm
            x = ws.members[q]
            Z[r, x] = (Z[r, x] & 0xfe) | UInt8((bits >> (q - 1)) & 1)
        end
    end
    return nothing
end

# ------------------------------------------------------------------ density (Pauli-vector) path

@inline _decode(combo) = (combo ÷ 6, (combo ÷ 3) % 2, combo % 3)   # (a, sbit, c)

function _apply1!(v, N::Int, q::Int, R)
    stride = 1 << (2(q - 1))
    block = 4stride
    @inbounds for base = 0:block:(N-1), off = 0:(stride-1)
        i0 = base + off + 1
        x0 = v[i0]
        x1 = v[i0+stride]
        x2 = v[i0+2stride]
        x3 = v[i0+3stride]
        v[i0] = R[1, 1] * x0 + R[1, 2] * x1 + R[1, 3] * x2 + R[1, 4] * x3
        v[i0+stride] = R[2, 1] * x0 + R[2, 2] * x1 + R[2, 3] * x2 + R[2, 4] * x3
        v[i0+2stride] = R[3, 1] * x0 + R[3, 2] * x1 + R[3, 3] * x2 + R[3, 4] * x3
        v[i0+3stride] = R[4, 1] * x0 + R[4, 2] * x1 + R[4, 3] * x2 + R[4, 4] * x3
    end
end

"K indexed by 4 a_first + a_second (first = lower-numbered edge endpoint, at cluster position qf)."
function _apply2!(v, x16, N::Int, qf::Int, qs::Int, Kidx, Kval)
    sf = 2(qf - 1)
    ss = 2(qs - 1)
    @inbounds for idx = 0:(N-1)
        (((idx >> sf) & 3) == 0 && ((idx >> ss) & 3) == 0) || continue
        for b1 = 0:3, b2 = 0:3
            x16[4b1+b2+1] = v[idx+(b1<<sf)+(b2<<ss)+1]
        end
        for a1 = 0:3, a2 = 0:3
            row = 4a1 + a2 + 1
            v[idx+(a1<<sf)+(a2<<ss)+1] =
                Kval[1, row] * x16[Kidx[1, row]] + Kval[2, row] * x16[Kidx[2, row]]
        end
    end
end

function _cluster_density!(s::KickSampler, t, rng, ws::SamplerWorkspace, lo, hi, mm)
    N = 1 << (2mm)
    v = ws.v
    R = ws.R
    # product input state in the Pauli-vector representation
    v[1] = 1.0
    len = 1
    @inbounds for q = 1:mm
        (a, sb, _) = _decode(ws.combo[q])
        sgn = 1.0 - 2sb
        for d = 3:-1:1
            f = d == a + 1 ? sgn : 0.0
            for k = 1:len
                v[d*len+k] = v[k] * f
            end
        end
        len *= 4
        ws.last[q] = 0.0
    end
    @inbounds for p = lo:hi
        k = ws.grouped[p]
        e = ws.kedge[k]
        u = ws.ktime[k]
        qi = Int(ws.loc[s.ei[e]])
        qj = Int(ws.loc[s.ej[e]])
        if u > ws.last[qi]
            site_channel!(R, s, s.ei[e], u - ws.last[qi])
            _apply1!(v, N, qi, R)
        end
        ws.last[qi] = u
        if u > ws.last[qj]
            site_channel!(R, s, s.ej[e], u - ws.last[qj])
            _apply1!(v, N, qj, R)
        end
        ws.last[qj] = u
        _apply2!(v, ws.x16, N, qi, qj, s.Kidx[e], s.Kval[e])
    end
    @inbounds for q = 1:mm
        if t > ws.last[q]
            site_channel!(R, s, ws.members[q], t - ws.last[q])
            _apply1!(v, N, q, R)
        end
    end
    # w[sub] = expectation of prod_{q in sub} sigma_{c_q}; then sequential Born sampling
    ix = ws.ix
    w = ws.w
    ix[1] = 0
    len = 1
    @inbounds for q = 1:mm
        c = Int(ws.combo[q]) % 3
        off = (c + 1) << (2(q - 1))
        for k = 1:len
            ix[len+k] = ix[k] + off
        end
        len *= 2
    end
    @inbounds for k = 1:len
        w[k] = v[ix[k]+1]
    end
    bits = 0
    @inbounds for q = 1:mm
        half = 1 << (q - 1)
        A = 0.0
        B = 0.0
        for sub = 0:(half-1)
            sg = isodd(count_ones(sub & bits)) ? -1.0 : 1.0
            A += sg * w[sub+1]
            B += sg * w[sub+half+1]
        end
        pplus = A > 0 ? (A + B) / (2A) : 0.5
        rand(rng) < pplus || (bits |= half)
    end
    return bits
end

# ------------------------------------------------------------------ pure-state path

function _apply_1q!(psi, N::Int, q::Int, G)
    st = 1 << (q - 1)
    g11 = G[1, 1]
    g12 = G[1, 2]
    g21 = G[2, 1]
    g22 = G[2, 2]
    @inbounds for base = 0:(2st):(N-1), off = 0:(st-1)
        i0 = base + off + 1
        i1 = i0 + st
        x0 = psi[i0]
        x1 = psi[i1]
        psi[i0] = g11 * x0 + g12 * x1
        psi[i1] = g21 * x0 + g22 * x1
    end
end

"G indexed by 2 b_first + b_second."
function _apply_2q!(psi, N::Int, qf::Int, qs::Int, G)
    sf = 1 << (qf - 1)
    ss = 1 << (qs - 1)
    @inbounds for idx = 0:(N-1)
        (idx & sf == 0 && idx & ss == 0) || continue
        i00 = idx + 1
        i01 = idx + ss + 1
        i10 = idx + sf + 1
        i11 = idx + sf + ss + 1
        x1 = psi[i00]
        x2 = psi[i01]
        x3 = psi[i10]
        x4 = psi[i11]
        psi[i00] = G[1, 1] * x1 + G[1, 2] * x2 + G[1, 3] * x3 + G[1, 4] * x4
        psi[i01] = G[2, 1] * x1 + G[2, 2] * x2 + G[2, 3] * x3 + G[2, 4] * x4
        psi[i10] = G[3, 1] * x1 + G[3, 2] * x2 + G[3, 3] * x3 + G[3, 4] * x4
        psi[i11] = G[4, 1] * x1 + G[4, 2] * x2 + G[4, 3] * x3 + G[4, 4] * x4
    end
end

"""
    kraus_cholesky!(Kr, C, R) -> number of Kraus operators

Non-allocating Kraus decomposition of the single-qubit channel with PTM `R`:
the Choi matrix `C = sum_ij |i><j| (x) E(|i><j|)` is factored by a pivoted
Cholesky decomposition `C = sum_k l_k l_k^dagger` (any such factorization
gives valid Kraus operators `K_k[r, i] = l_k[2(i-1) + r]`). Pivots below
`1e-14` (rounding noise of a rank-deficient Choi matrix) are dropped.
"""
function kraus_cholesky!(Kr::Array{ComplexF64,3}, C::Matrix{ComplexF64}, R::AbstractMatrix{Float64})
    # E(|i><j|) = sum_a [sum_b R[a,b] sigma_b[j,i]/2] sigma_a ; sigma_b[j,i] for b = I,X,Y,Z
    @inbounds for i = 1:2, j = 1:2
        cI = i == j ? 0.5 : 0.0
        cX = i != j ? 0.5 + 0.0im : 0.0im
        cY = i != j ? (j == 1 ? -0.5im : 0.5im) : 0.0im        # Y[j,i]/2: Y[1,2] = -i, Y[2,1] = i
        cZ = i == j ? (i == 1 ? 0.5 : -0.5) : 0.0
        g = ntuple(a -> R[a, 1] * cI + R[a, 2] * cX + R[a, 3] * cY + R[a, 4] * cZ, 4)  # coefficients of sigma_a
        # LE = g1 I + g2 X + g3 Y + g4 Z
        r0 = 2(i - 1)
        c0 = 2(j - 1)
        C[r0+1, c0+1] = g[1] + g[4]
        C[r0+1, c0+2] = g[2] - im * g[3]
        C[r0+2, c0+1] = g[2] + im * g[3]
        C[r0+2, c0+2] = g[1] - g[4]
    end
    nk = 0
    @inbounds for _ = 1:4
        # pivot: largest remaining diagonal
        p = 0
        dmax = 1e-14
        for d = 1:4
            rd = real(C[d, d])
            if rd > dmax
                dmax = rd
                p = d
            end
        end
        p == 0 && break
        nk += 1
        sc = 1 / sqrt(dmax)
        for r = 1:4
            l = C[r, p] * sc
            Kr[(r-1)%2+1, (r-1)÷2+1, nk] = l
        end
        # C <- C - l l^dagger
        for c = 1:4, r = 1:4
            C[r, c] -= Kr[(r-1)%2+1, (r-1)÷2+1, nk] * conj(Kr[(c-1)%2+1, (c-1)÷2+1, nk])
        end
    end
    return nk
end

function _channel_sv!(psi, N, q, s::KickSampler, site, tau, rng, R, ws)
    tau > 0 || return
    site_channel!(R, s, site, tau)
    Kr = ws.kraus
    nk = kraus_cholesky!(Kr, ws.choi, R)
    st = 1 << (q - 1)
    r00 = 0.0
    r11 = 0.0
    r01 = 0.0 + 0.0im
    @inbounds for base = 0:(2st):(N-1), off = 0:(st-1)
        x0 = psi[base+off+1]
        x1 = psi[base+off+st+1]
        r00 += abs2(x0)
        r11 += abs2(x1)
        r01 += x0 * conj(x1)
    end
    # p_k = Tr(K_k rho K_k^dagger), rho = [r00 r01; conj(r01) r11]
    probs = ws.probs
    tot = 0.0
    @inbounds for k = 1:nk
        a = Kr[1, 1, k]
        b = Kr[1, 2, k]
        c = Kr[2, 1, k]
        d = Kr[2, 2, k]
        p =
            (abs2(a) + abs2(c)) * r00 +
            (abs2(b) + abs2(d)) * r11 +
            2 * real((conj(a) * b + conj(c) * d) * conj(r01))
        probs[k] = max(p, 0.0)
        tot += probs[k]
    end
    u = rand(rng) * tot
    k = 1
    cum = probs[1]
    @inbounds while cum < u && k < nk
        k += 1
        cum += probs[k]
    end
    _apply_1q!(psi, N, q, view(Kr, :, :, k))
    nrm = 0.0
    @inbounds for x = 1:N
        nrm += abs2(psi[x])
    end
    sc = 1 / sqrt(nrm)
    @inbounds for x = 1:N
        psi[x] *= sc
    end
end

const _EIG_PLUS = (ComplexF64[1, 1] / sqrt(2), ComplexF64[1, im] / sqrt(2), ComplexF64[1, 0])
const _EIG_MINUS = (ComplexF64[1, -1] / sqrt(2), ComplexF64[1, -im] / sqrt(2), ComplexF64[0, 1])
const _MEAS =
    (ComplexF64[1 1; 1 -1] / sqrt(2), ComplexF64[1 -im; 1 im] / sqrt(2), ComplexF64[1 0; 0 1])

function _cluster_sv!(s::KickSampler, t, rng, ws::SamplerWorkspace, lo, hi, mm)
    N = 1 << mm
    length(ws.psi) < N && resize!(ws.psi, N)
    psi = ws.psi
    R = ws.R
    psi[1] = 1.0
    len = 1
    @inbounds for q = 1:mm                  # qubit q is bit q-1
        (a, sb, _) = _decode(ws.combo[q])
        amp = sb == 0 ? _EIG_PLUS[a+1] : _EIG_MINUS[a+1]
        for k = 1:len
            psi[len+k] = psi[k] * amp[2]
            psi[k] *= amp[1]
        end
        len *= 2
        ws.last[q] = 0.0
    end
    @inbounds for p = lo:hi
        k = ws.grouped[p]
        e = ws.kedge[k]
        u = ws.ktime[k]
        qi = Int(ws.loc[s.ei[e]])
        qj = Int(ws.loc[s.ej[e]])
        _channel_sv!(psi, N, qi, s, s.ei[e], u - ws.last[qi], rng, R, ws)
        ws.last[qi] = u
        _channel_sv!(psi, N, qj, s, s.ej[e], u - ws.last[qj], rng, R, ws)
        ws.last[qj] = u
        _apply_2q!(psi, N, qi, qj, s.U[e])
    end
    @inbounds for q = 1:mm
        _channel_sv!(psi, N, q, s, ws.members[q], t - ws.last[q], rng, R, ws)
        _apply_1q!(psi, N, q, _MEAS[ws.combo[q]%3+1])
    end
    u = rand(rng)
    cum = 0.0
    chosen = N - 1
    @inbounds for idx = 0:(N-1)
        cum += abs2(psi[idx+1])
        if u < cum
            chosen = idx
            break
        end
    end
    return chosen
end

# ------------------------------------------------------------------ streaming driver

"""
    stream_shots(consume!, make_acc, sampler, t, shots; seed, replicate=0, node=0,
                 chunk_size=4096, ntasks=Threads.nthreads())

Generate `shots` shots at time `t` in chunks of `chunk_size` rows. Each chunk
`c` is drawn from `chunk_rng(seed, replicate, node, c)` and passed as
`consume!(acc, Z, c)` to the accumulator `acc = make_acc()` owned by the
worker task. Returns `(accs, stats)`. Chunk contents do not depend on
`ntasks`; order-independent folds are therefore deterministic.
"""
function stream_shots(
    consume!,
    make_acc,
    s::KickSampler,
    t::Real,
    shots::Integer;
    seed::Integer,
    replicate::Integer = 0,
    node::Integer = 0,
    chunk_size::Integer = 4096,
    ntasks::Integer = Threads.nthreads(),
    tables::Union{Nothing,NodeTables} = nothing,
)
    shots >= 0 || throw(ArgumentError("shots must be nonnegative"))
    chunk_size > 0 || throw(ArgumentError("chunk_size must be positive"))
    nt = tables === nothing ? node_tables(s, t) : tables
    n = s.model.n
    nchunks = cld(shots, chunk_size)
    ntasks = max(1, min(ntasks, nchunks))
    next = Threads.Atomic{Int}(1)
    accs = [make_acc() for _ = 1:ntasks]
    wss = [SamplerWorkspace(s) for _ = 1:ntasks]
    @sync for k = 1:ntasks
        Threads.@spawn begin
            ws = wss[k]
            Zfull = Matrix{UInt8}(undef, chunk_size, n)
            Zlast = nothing
            while true
                c = Threads.atomic_add!(next, 1)
                c > nchunks && break
                rows = min(chunk_size, shots - (c - 1) * chunk_size)
                Z =
                    rows == chunk_size ? Zfull :
                    (Zlast === nothing ? (Zlast = Matrix{UInt8}(undef, rows, n)) : Zlast)
                sample_chunk!(Z, s, nt, chunk_rng(seed, replicate, node, c), ws)
                consume!(accs[k], Z, c)
            end
        end
    end
    stats = SamplerStats()
    for ws in wss
        merge_stats!(stats, ws.stats)
    end
    return accs, stats
end

"""
    sample_shots(sampler, t, shots; kwargs...) -> (Z, stats)

All shots as one `shots x n` matrix (tests and small runs only; production
code folds chunks through `stream_shots`).
"""
function sample_shots(
    s::KickSampler,
    t::Real,
    shots::Integer;
    chunk_size::Integer = 4096,
    kwargs...,
)
    Zall = Matrix{UInt8}(undef, shots, s.model.n)
    _, stats = stream_shots(
        (acc, Z, c) -> (Zall[(c-1)*chunk_size .+ (1:size(Z, 1)), :] .= Z),
        () -> nothing,
        s,
        t,
        shots;
        chunk_size = chunk_size,
        kwargs...,
    )
    return Zall, stats
end

# ------------------------------------------------------------------ cluster sizes from the kick draws alone (round two)

"""
    kick_cluster_histogram(sampler, t, shots; seed, chunk_size=4096, ntasks=nthreads()) -> (hist, maxcluster)

Sizes of the clusters of kicked qubits at time `t` without simulating any
state: per shot every edge is kicked independently with probability
`1 - exp(-Gamma_e t)` (as in `sample_chunk!`; the number of kicks on an edge
does not change connectivity), and `hist[m]` counts connected components of
the kicked edges with `m` qubits. Unlike the sampler there is no size limit,
so clusters above `MAX_CLUSTER` are counted, not raised. Chunk `c` uses
`chunk_rng(seed, 0, 0, c)`; the result does not depend on `ntasks`.
"""
function kick_cluster_histogram(
    s::KickSampler,
    t::Real,
    shots::Integer;
    seed::Integer,
    chunk_size::Integer = 4096,
    ntasks::Integer = Threads.nthreads(),
)
    nt = node_tables(s, t)
    n = s.model.n
    E = nedges(s.model)
    nchunks = cld(shots, chunk_size)
    ntasks = max(1, min(ntasks, nchunks))
    next = Threads.Atomic{Int}(1)
    hists = [zeros(Int, n) for _ = 1:ntasks]
    @sync for k = 1:ntasks
        Threads.@spawn begin
            hist = hists[k]
            parent = zeros(Int32, n)
            stamp = zeros(Int, n)
            size_ = zeros(Int32, n)
            kicked = Int32[]
            tick = 0
            while true
                c = Threads.atomic_add!(next, 1)
                c > nchunks && break
                nt.pmax > 0 || continue
                rng = chunk_rng(seed, 0, 0, c)
                rows = min(chunk_size, shots - (c - 1) * chunk_size)
                for _ = 1:rows
                    empty!(kicked)
                    tick += 1
                    e = 0
                    @inbounds while true
                        skipf = floor(log1p(-rand(rng)) / nt.logq)
                        skipf >= E - e && break
                        e += Int(skipf) + 1
                        nt.uniform || rand(rng) < nt.accept[e] || continue
                        push!(kicked, Int32(e))
                    end
                    @inbounds for e in kicked
                        i = s.ei[e]
                        j = s.ej[e]
                        stamp[i] != tick && (stamp[i] = tick; parent[i] = i; size_[i] = 1)
                        stamp[j] != tick && (stamp[j] = tick; parent[j] = j; size_[j] = 1)
                        ri = _find!(parent, i)
                        rj = _find!(parent, j)
                        if ri != rj
                            parent[ri] = rj
                            size_[rj] += size_[ri]
                        end
                    end
                    @inbounds for e in kicked
                        for x in (s.ei[e], s.ej[e])
                            if parent[x] == x && size_[x] > 0
                                hist[size_[x]] += 1
                                size_[x] = 0          # count each root once
                            end
                        end
                    end
                end
            end
        end
    end
    total = reduce(+, hists)          # (not `hist`: that name is local to the worker closures)
    mx = something(findlast(>(0), total), 0)
    return total[1:max(mx, 2)], mx
end

"""
    project_max_cluster(hist, F)

Round one's extrapolation (`scripts/numerics/design_freeze.jl`): fit
`log(count_k) = a + c k` over the tail (`k >= 3`, `count >= 5`); the expected
number of clusters of size `>= k` in `F` times the measured shots is about
`F exp(a + c k) / (1 - exp(c))`, and the projected maximum is the `k` where
this equals one. Returns `(; kproj, a, c, ks)`.
"""
function project_max_cluster(hist::AbstractVector{<:Integer}, F::Real)
    ks = [k for k = 3:length(hist) if hist[k] >= 5]
    length(ks) >= 3 || error("cluster tail too short to fit")
    X = hcat(ones(length(ks)), Float64.(ks))
    a, c = X \ log.(Float64.(hist[ks]))
    c < 0 || error("cluster tail does not decay")
    kproj = (log(F) + a - log(1 - exp(c))) / (-c)
    return (; kproj, a, c, ks)
end
