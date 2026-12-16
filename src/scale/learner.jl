# Learner for k = 2: streaming sufficient statistics (per node the
# 36-bin histogram of every site and the 36 x 36 histogram of every pair),
# process-shadow local sums with standard errors, threshold-before-inversion,
# the exact inverse Z^{-1}, the map Psi to (h, G), the support rule, the three
# comparators and the metrics. Conventions as in algebra.jl.

# ------------------------------------------------------------------ design helpers

"""
    slope_weights(times, shots, degree)

Weights `w` of the weighted least-squares polynomial fit of degree `degree`
through the known intercept (prototype `slope_weights`): the slope estimate is
`sum_k w_k (f_k - f_0)`.
"""
function slope_weights(
    times::AbstractVector{<:Real},
    shots::AbstractVector{<:Real},
    degree::Integer,
)
    V = [Float64(t)^j for t in times, j = 1:degree]
    Wd = Diagonal(Float64.(shots))
    G = (V' * Wd * V) \ (V' * Wd)
    return vec(G[1, :])
end

"Number of candidate chi coordinates for k = 2: 225 per pair plus 15 per site."
ncandidates(n::Integer) = 225 * (n * (n - 1) ÷ 2) + 15n

"`z = sqrt(2 ln(2M/delta))` of the decision rule."
zvalue(M::Integer, delta::Real) = sqrt(2 * log(2M / delta))

pair_index(n::Integer, i::Integer, j::Integer) = (i - 1) * n - i * (i + 1) ÷ 2 + j

function pair_list(n::Integer)
    np = n * (n - 1) ÷ 2
    pi = Vector{Int32}(undef, np)
    pj = Vector{Int32}(undef, np)
    p = 0
    for i = 1:n, j = (i+1):n
        p += 1
        pi[p] = i
        pj[p] = j
    end
    return pi, pj
end

# ------------------------------------------------------------------ estimator tables

"""
    EstimatorTables(; control=true)

`Th = Wf * Phi` and `Thid = Wf * Phiid` (identity control variate, zero if
`control = false`) and the stacked real matrix used for the pair moments.
"""
struct EstimatorTables
    Th::Matrix{ComplexF64}
    Thid::Matrix{ComplexF64}
    D1::Matrix{ComplexF64}
    A1d::Matrix{Float64}
    Big::Matrix{Float64}
end

function EstimatorTables(; control::Bool = true)
    Phi, Phiid = shadow_tables()
    Wf = fierz_matrix()
    Th = Wf * Phi
    Thid = control ? Wf * Phiid : zeros(ComplexF64, 16, 36)
    A1 = abs2.(Th)
    A2 = Th .* conj.(Thid)
    A3 = abs2.(Thid)
    Big = vcat(real(Th), imag(Th), real(Thid), imag(Thid), A1, real(A2), imag(A2), A3)
    return EstimatorTables(Th, Thid, Th - Thid, abs2.(Th - Thid), Big)
end

struct MomentBuffers
    Hm::Matrix{Float64}
    TH::Matrix{Float64}
    X::Matrix{Float64}
    X16::Matrix{Float64}
    mean::Matrix{ComplexF64}
    m2::Matrix{Float64}
end
MomentBuffers() = MomentBuffers(
    zeros(36, 36),
    zeros(128, 36),
    zeros(32, 32),
    zeros(16, 16),
    zeros(ComplexF64, 16, 16),
    zeros(16, 16),
)

"""
Per-shot mean `Th H Th^T - Thid H Thid^T` and second moment of the pair
estimator for a normalized (or signed, for exact derivatives) histogram `b.Hm`.
"""
function pair_moments!(b::MomentBuffers, tab::EstimatorTables)
    Big = tab.Big
    mul!(b.TH, Big, b.Hm)
    X = b.X
    mean = b.mean
    m2 = b.m2
    mul!(X, view(b.TH, 1:32, :), transpose(view(Big, 1:32, :)))
    @inbounds for c = 1:16, r = 1:16
        mean[r, c] = complex(X[r, c] - X[r+16, c+16], X[r, c+16] + X[r+16, c])
    end
    mul!(X, view(b.TH, 33:64, :), transpose(view(Big, 33:64, :)))
    @inbounds for c = 1:16, r = 1:16
        mean[r, c] -= complex(X[r, c] - X[r+16, c+16], X[r, c+16] + X[r+16, c])
    end
    mul!(m2, view(b.TH, 65:80, :), transpose(view(Big, 65:80, :)))
    mul!(X, view(b.TH, 81:112, :), transpose(view(Big, 81:112, :)))
    @inbounds for c = 1:16, r = 1:16
        m2[r, c] -= 2 * (X[r, c] - X[r+16, c+16])
    end
    mul!(b.X16, view(b.TH, 113:128, :), transpose(view(Big, 113:128, :)))
    m2 .+= b.X16
    return b
end

# ------------------------------------------------------------------ sufficient statistics

"""
    SuffStats(n, nnodes)

Streaming sufficient statistics: for each time node the 36 x n site histogram
(`UInt64`) and the 1296 x npairs pair histogram (`UInt32`, column `p` is the
36 x 36 histogram `H[z_i+1, z_j+1]` of pair `p = pair_index(n, i, j)`), and the
number of shots folded per node. `SuffStats(n, nnodes; counter = UInt64)` widens the
pair histogram (round two: units whose heaviest node exceeds `typemax(UInt32)` shots).
"""
mutable struct SuffStats{C<:Unsigned}
    n::Int
    pi::Vector{Int32}
    pj::Vector{Int32}
    site::Vector{Matrix{UInt64}}
    pair::Vector{Matrix{C}}
    shots::Vector{Int}
    tiles::Vector{NTuple{4,Int}}
end

function _tiles(n::Integer, ntasks::Integer)
    bi = n >= 256 ? 8 : n >= 64 ? 4 : 2
    jc = max(8, min(256, cld(n, 4)))
    tiles = NTuple{4,Int}[]
    for i0 = 1:bi:(n-1)
        i1 = min(i0 + bi - 1, n - 1)
        for j0 = (i0+1):jc:n
            push!(tiles, (i0, i1, j0, min(j0 + jc - 1, n)))
        end
    end
    return tiles
end

function SuffStats(n::Integer, nnodes::Integer; counter::Type{C} = UInt32) where {C<:Unsigned}
    pi, pj = pair_list(n)
    np = length(pi)
    SuffStats{C}(
        n,
        pi,
        pj,
        [zeros(UInt64, 36, n) for _ = 1:nnodes],
        [zeros(C, 1296, np) for _ = 1:nnodes],
        zeros(Int, nnodes),
        _tiles(n, Threads.nthreads()),
    )
end

npairs(st::SuffStats) = length(st.pi)

"Fold rows `r0:r1` of the symbol matrix `Z` (shots x sites) into node `k`."
function fold!(
    st::SuffStats,
    k::Integer,
    Z::AbstractMatrix{UInt8},
    r0::Integer = 1,
    r1::Integer = size(Z, 1);
    ntasks::Integer = Threads.nthreads(),
)
    n = st.n
    size(Z, 2) == n ||
        throw(DimensionMismatch("symbol matrix has $(size(Z, 2)) columns for n = $n"))
    r1 < r0 && return st
    st.shots[k] + (r1 - r0 + 1) <= typemax(eltype(st.pair[k])) ||
        error("shot count per node exceeds $(eltype(st.pair[k])) histogram range")
    Hs = st.site[k]
    Hp = st.pair[k]
    # site histograms
    Threads.@threads for i = 1:n
        @inbounds for r = r0:r1
            Hs[Int(Z[r, i])+1, i] += 1
        end
    end
    # pair histograms: tiles of (i-block, j-range), dynamic scheduling, row sub-blocks
    tiles = st.tiles
    next = Threads.Atomic{Int}(1)
    nt = max(1, min(ntasks, length(tiles)))
    @sync for _ = 1:nt
        Threads.@spawn begin
            while true
                q = Threads.atomic_add!(next, 1)
                q > length(tiles) && break
                (i0, i1, j0, j1) = tiles[q]
                _fold_tile!(Hp, Z, n, i0, i1, j0, j1, r0, r1)
            end
        end
    end
    st.shots[k] += r1 - r0 + 1
    return st
end

function _fold_tile!(Hp::Matrix{<:Unsigned}, Z::AbstractMatrix{UInt8}, n, i0, i1, j0, j1, r0, r1)
    RB = 8192
    @inbounds for rb = r0:RB:r1
        re = min(rb + RB - 1, r1)
        for j = j0:j1
            for i = i0:min(i1, j-1)
                off = 1296 * (pair_index(n, i, j) - 1) + 1
                _pair_kernel!(Hp, off, Z, i, j, rb, re)
            end
        end
    end
    return nothing
end

@inline function _pair_kernel!(
    Hp::Matrix{C},
    off::Int,
    Z::AbstractMatrix{UInt8},
    i::Int,
    j::Int,
    rb::Int,
    re::Int,
) where {C<:Unsigned}
    @inbounds for r = rb:re
        k = off + Int(Z[r, i]) + 36 * Int(Z[r, j])
        Hp[k] += one(C)
    end
    return nothing
end

"Reset all histograms and shot counts."
function reset!(st::SuffStats)
    foreach(H -> fill!(H, 0), st.site)
    foreach(H -> fill!(H, 0), st.pair)
    fill!(st.shots, 0)
    return st
end

# ------------------------------------------------------------------ estimates

"""
    Estimate

Local sums and their variances: `y1[4p+q+1, i]` (single-site supports),
`y2[r, c, p]` for pair `p` with `r = 4p_i+q_i+1`, `c = 4p_j+q_j+1`; `v1`, `v2`
are the estimated variances of the estimates (from second moments of the same
histograms).
"""
struct Estimate
    n::Int
    pi::Vector{Int32}
    pj::Vector{Int32}
    y1::Matrix{ComplexF64}
    v1::Matrix{Float64}
    y2::Array{ComplexF64,3}
    v2::Array{Float64,3}
end

function Estimate(n::Integer)
    pi, pj = pair_list(n)
    np = length(pi)
    Estimate(
        n,
        pi,
        pj,
        zeros(ComplexF64, 16, n),
        zeros(16, n),
        zeros(ComplexF64, 16, 16, np),
        zeros(16, 16, np),
    )
end

npairs(est::Estimate) = length(est.pi)

function _with_blas1(f)
    nb = BLAS.get_num_threads()
    nb > 1 && Threads.nthreads() > 1 && BLAS.set_num_threads(1)
    try
        return f()
    finally
        BLAS.get_num_threads() != nb && BLAS.set_num_threads(nb)
    end
end

"""
    estimate!(est, st, weights; tables=EstimatorTables(), ntasks)

Local sums `y = sum_k w_k mean_k` and variances `v = sum_k w_k^2 (m2_k - |mean_k|^2) / S_k`
from the histograms in `st` (node `k` has `st.shots[k]` shots).
"""
function estimate!(
    est::Estimate,
    st::SuffStats,
    w::AbstractVector{<:Real};
    tables::EstimatorTables = EstimatorTables(),
    ntasks::Integer = Threads.nthreads(),
)
    n = st.n
    est.n == n || throw(DimensionMismatch("estimate for another n"))
    K = length(st.shots)
    length(w) == K || throw(DimensionMismatch("one weight per node"))
    all(>(0), st.shots) || error("every node needs at least one shot")
    fill!(est.y1, 0)
    fill!(est.v1, 0)
    h = zeros(36)
    for k = 1:K, i = 1:n
        S = st.shots[k]
        h .= view(st.site[k], :, i) ./ S
        mean = tables.D1 * h
        m2 = tables.A1d * h
        @views est.y1[:, i] .+= w[k] .* mean
        @views est.v1[:, i] .+= w[k]^2 .* (m2 .- abs2.(mean)) ./ S
    end
    np = npairs(st)
    blk = 64
    nblk = cld(np, blk)
    next = Threads.Atomic{Int}(1)
    _with_blas1() do
        @sync for _ = 1:max(1, min(ntasks, nblk))
            Threads.@spawn begin
                b = MomentBuffers()
                while true
                    q = Threads.atomic_add!(next, 1)
                    q > nblk && break
                    for p = ((q-1)*blk+1):min(q*blk, np)
                        Y = view(est.y2, :, :, p)
                        V = view(est.v2, :, :, p)
                        fill!(Y, 0)
                        fill!(V, 0)
                        for k = 1:K
                            S = st.shots[k]
                            Hp = st.pair[k]
                            invS = 1.0 / S
                            @inbounds for x = 1:1296
                                b.Hm[x] = Hp[x, p] * invS
                            end
                            pair_moments!(b, tables)
                            wk = Float64(w[k])
                            @inbounds for c = 1:16, r = 1:16
                                mu = b.mean[r, c]
                                Y[r, c] += wk * mu
                                V[r, c] += wk^2 * (b.m2[r, c] - abs2(mu)) * invS
                            end
                        end
                    end
                end
            end
        end
    end
    return est
end

estimate(st::SuffStats, w; kwargs...) = estimate!(Estimate(st.n), st, w; kwargs...)

"""
    estimate_from_symbols(data, n; control=true)

One-shot reference path: `data` is a vector of `(Z, weight)`, one per node,
with `Z` a shots x n symbol matrix. Same output as folding all rows and calling
`estimate!`.
"""
function estimate_from_symbols(data::AbstractVector, n::Integer; control::Bool = true)
    st = SuffStats(n, length(data))
    for (k, (Z, _)) in enumerate(data)
        Hs = st.site[k]
        Hp = st.pair[k]
        for i = 1:n, r = 1:size(Z, 1)
            Hs[Z[r, i]+1, i] += 1
        end
        for p = 1:npairs(st)
            i = st.pi[p]
            j = st.pj[p]
            for r = 1:size(Z, 1)
                Hp[Z[r, i]+1+36*Z[r, j], p] += 1
            end
        end
        st.shots[k] = size(Z, 1)
    end
    return estimate(st, [Float64(x[2]) for x in data]; tables = EstimatorTables(; control))
end

# ------------------------------------------------------------------ exact symbol distributions

"""
    exact_pair_histogram(D)

Exact joint distribution (36 x 36) of the two symbols of a pair for a channel
with pair PTM `D[4a_i+b_i+1, 4a_j+b_j+1]` (output Pauli `a`, input Pauli `b`).
Affine in `D`.
"""
function exact_pair_histogram(D::AbstractMatrix{<:Real})
    H = zeros(36, 36)
    for a1 = 0:2, s1 = 0:1, c1 = 0:2, a2 = 0:2, s2 = 0:1, c2 = 0:2
        sg1 = 1 - 2s1
        sg2 = 1 - 2s2
        ex(p1, p2) = begin
            acc = 0.0
            for (b1, f1) in ((0, 1.0), (a1 + 1, sg1)), (b2, f2) in ((0, 1.0), (a2 + 1, sg2))
                acc += f1 * f2 * D[4p1+b1+1, 4p2+b2+1]
            end
            acc
        end
        e1 = ex(c1 + 1, 0)
        e2 = ex(0, c2 + 1)
        e12 = ex(c1 + 1, c2 + 1)
        for o1 = 0:1, o2 = 0:1
            x1 = 1 - 2o1
            x2 = 1 - 2o2
            pr = (1 + x1 * e1 + x2 * e2 + x1 * x2 * e12) / 4
            z1 = a1 * 12 + s1 * 6 + c1 * 2 + o1 + 1
            z2 = a2 * 12 + s2 * 6 + c2 * 2 + o2 + 1
            H[z1, z2] = pr / 324
        end
    end
    return H
end

"Identity pair PTM (16 x 16)."
function identity_pair_ptm()
    D = zeros(16, 16)
    for a = 0:3, b = 0:3
        D[5a+1, 5b+1] = 1
    end
    return D
end

"""
    exact_derivative_estimate(S, n)

Push the exact derivative at t = 0 of every symbol distribution (from the
generator superoperator `S`, dense, n <= 7) through the estimator's histogram
maps. The result equals the exact local sums of the generator.
"""
function exact_derivative_estimate(
    S::AbstractMatrix,
    n::Integer;
    tables::EstimatorTables = EstimatorTables(),
)
    est = Estimate(n)
    Did = identity_pair_ptm()
    H0 = exact_pair_histogram(Did)
    b = MomentBuffers()
    sitehist = [zeros(36) for _ = 1:n]
    for p = 1:npairs(est)
        i = est.pi[p]
        j = est.pj[p]
        D = generator_pair_ptm(S, n, i, j)
        b.Hm .= exact_pair_histogram(Did .+ D) .- H0
        pair_moments!(b, tables)
        est.y2[:, :, p] .= b.mean
        j == i + 1 && (sitehist[i] .= vec(sum(b.Hm; dims = 2)))
        (i == n - 1 && j == n) && (sitehist[n] .= vec(sum(b.Hm; dims = 1)))
    end
    for i = 1:n
        est.y1[:, i] .= tables.D1 * sitehist[i]
    end
    return est
end

# ------------------------------------------------------------------ truth helpers

"""
    true_local_sums(truth::ChiTable) -> y1

Exact single-site local sums `y1 = chi1 + sum of diagonal extensions`; pair local
sums equal the pair chi coordinates.
"""
function true_local_sums(truth::ChiTable)
    y1 = copy(truth.site)
    for ((i, j), C) in truth.pair, a = 1:3
        @views y1[:, i] .+= C[:, 5a+1]
        @views y1[:, j] .+= C[5a+1, :]
    end
    y1[1, :] .= 0
    return y1
end

const _ZERO16 = zeros(ComplexF64, 16, 16)
_truth_block(truth::ChiTable, i, j) = get(truth.pair, (Int(i), Int(j)), _ZERO16)

# ------------------------------------------------------------------ recovery

"""
    Recovery

Result of the decision rule and the inverse for one method (`:thresholded`,
`:uniform`, `:naive`, `:support`). Pair chi coordinates are `y2` where
`keep2` is set and zero elsewhere; `chi1` are the inverted single-site
coordinates; `support1` the single-site support kept by the support rule (only for
the data-driven methods).
"""
struct Recovery
    method::Symbol
    z::Float64
    b::Float64
    numax::Float64
    keep2::BitArray{3}
    keep1::BitMatrix
    chi1::Matrix{ComplexF64}
    bound1::Matrix{Float64}
    support1::BitMatrix
end

pair_chi(est::Estimate, rec::Recovery, r, c, p) =
    rec.keep2[r, c, p] ? est.y2[r, c, p] : zero(ComplexF64)

function _numax(est::Estimate, z, b)
    m = 0.0
    @inbounds for p = 1:npairs(est), c = 2:16, r = 2:16
        m = max(m, est.v2[r, c, p])
    end
    @inbounds for i = 1:est.n, r = 2:16
        m = max(m, est.v1[r, i])
    end
    return z * sqrt(max(m, 0.0)) + b
end

"""
    recover(est, method; z, b=0, truth=nothing)

`:thresholded`: keep `y_v` iff `|y_v| > 2 nu_v`, `nu_v = z se_v + b`;
`:uniform`: the same with `nu = max_v nu_v`; `:naive`: keep every candidate
(Algorithm 1 without threshold); `:support`: keep exactly the true support
(`truth` required; labelled as using the truth). Then the exact inverse.
"""
function recover(
    est::Estimate,
    method::Symbol;
    z::Real = 0.0,
    b::Real = 0.0,
    truth::Union{Nothing,ChiTable} = nothing,
)
    n = est.n
    np = npairs(est)
    z = Float64(z)
    b = Float64(b)
    keep2 = falses(16, 16, np)
    keep1 = falses(16, n)
    numax = method == :uniform ? _numax(est, z, b) : 0.0
    nu(v) = z * sqrt(max(v, 0.0)) + b
    if method == :thresholded || method == :uniform
        Threads.@threads for p = 1:np
            @inbounds for c = 2:16, r = 2:16
                thr = method == :uniform ? numax : nu(est.v2[r, c, p])
                keep2[r, c, p] = abs(est.y2[r, c, p]) > 2thr
            end
        end
        for i = 1:n, r = 2:16
            thr = method == :uniform ? numax : nu(est.v1[r, i])
            keep1[r, i] = abs(est.y1[r, i]) > 2thr
        end
    elseif method == :naive
        keep2[2:16, 2:16, :] .= true
        keep1[2:16, :] .= true
    elseif method == :support
        truth === nothing && throw(ArgumentError(":support needs the truth"))
        for p = 1:np
            C = get(truth.pair, (Int(est.pi[p]), Int(est.pj[p])), nothing)
            C === nothing && continue
            for c = 2:16, r = 2:16
                keep2[r, c, p] = abs(C[r, c]) > 1e-12
            end
        end
        keep1[2:16, :] .= true
    else
        throw(ArgumentError("unknown method $method"))
    end
    chi1 = est.y1 .* keep1
    datadriven = method == :thresholded || method == :uniform
    bound1 = zeros(16, n)
    if datadriven
        for i = 1:n, r = 2:16
            keep1[r, i] && (bound1[r, i] = method == :uniform ? numax : nu(est.v1[r, i]))
        end
    end
    @inbounds for p = 1:np
        i = est.pi[p]
        j = est.pj[p]
        for a = 1:3, pq = 2:16
            if keep2[pq, 5a+1, p]
                chi1[pq, i] -= est.y2[pq, 5a+1, p]
                datadriven &&
                    (bound1[pq, i] += method == :uniform ? numax : nu(est.v2[pq, 5a+1, p]))
            end
            if keep2[5a+1, pq, p]
                chi1[pq, j] -= est.y2[5a+1, pq, p]
                datadriven &&
                    (bound1[pq, j] += method == :uniform ? numax : nu(est.v2[5a+1, pq, p]))
            end
        end
    end
    chi1[1, :] .= 0
    if method == :support
        for i = 1:n, r = 2:16
            abs(truth.site[r, i]) > 1e-12 || (chi1[r, i] = 0)
        end
    end
    support1 = datadriven ? ((abs.(chi1) .> 2 .* bound1) .& (bound1 .> 0)) : falses(16, n)
    support1[1, :] .= false
    return Recovery(method, z, b, numax, keep2, keep1, chi1, bound1, support1)
end

"Chi table of a recovery (pairs with at least one nonzero coordinate only)."
function recovered_chi(est::Estimate, rec::Recovery; only = nothing)
    chi = ChiTable(est.n)
    chi.site .= rec.chi1
    plist = only === nothing ? (1:npairs(est)) : [pair_index(est.n, i, j) for (i, j) in only]
    for p in plist
        any(view(rec.keep2, :, :, p)) || continue
        C = zeros(ComplexF64, 16, 16)
        for c = 2:16, r = 2:16
            C[r, c] = pair_chi(est, rec, r, c, p)
        end
        chi.pair[(Int(est.pi[p]), Int(est.pj[p]))] = C
    end
    return chi
end

# ------------------------------------------------------------------ Psi: chi -> (h, G)

"Hamiltonian coefficient h_P of a single-site Pauli p from a 16-vector of site chi (symmetrized: real part)."
site_h(chi1::AbstractVector, p::Integer) = real(im / 2 * (chi1[4p+1] - chi1[p+1]))
"Symmetrized G_{p,q} on one site."
site_G(chi1::AbstractVector, p::Integer, q::Integer) = (chi1[4p+q+1] + conj(chi1[4q+p+1])) / 2
"h for the two-site Pauli (pi, pj) from a pair chi block."
pair_h(C::AbstractMatrix, pi::Integer, pj::Integer) =
    real(im / 2 * (C[4pi+1, 4pj+1] - C[pi+1, pj+1]))
"Symmetrized G_{P,Q} of a pair block at chi index (r, c)."
function pair_G(C::AbstractMatrix, r::Integer, c::Integer)
    (pi, qi) = divrem(r - 1, 4)
    (pj, qj) = divrem(c - 1, 4)
    return (C[r, c] + conj(C[4qi+pi+1, 4qj+pj+1])) / 2
end
"True when the pair-block chi index (r, c) is a G coordinate (P != I and Q != I)."
function is_pair_G(r::Integer, c::Integer)
    (pi, qi) = divrem(r - 1, 4)
    (pj, qj) = divrem(c - 1, 4)
    return (pi, pj) != (0, 0) && (qi, qj) != (0, 0)
end

"Physical errors of one site: (sum for loc,1 with Hamiltonian weight 2, max abs)."
function _site_phys_err(e::AbstractVector, t::AbstractVector)
    s = 0.0
    m = 0.0
    for p = 1:3
        d = abs(site_h(e, p) - site_h(t, p))
        s += 2d
        m = max(m, d)
        for q = 1:3
            d = abs(site_G(e, p, q) - site_G(t, p, q))
            s += d
            m = max(m, d)
        end
    end
    return s, m
end

function _pair_phys_err(E::AbstractMatrix, T::AbstractMatrix)
    s = 0.0
    m = 0.0
    for pi = 1:3, pj = 1:3
        d = abs(pair_h(E, pi, pj) - pair_h(T, pi, pj))
        s += 2d
        m = max(m, d)
    end
    for c = 2:16, r = 2:16
        is_pair_G(r, c) || continue
        d = abs(pair_G(E, r, c) - pair_G(T, r, c))
        s += d
        m = max(m, d)
    end
    return s, m
end

# ------------------------------------------------------------------ metrics

"""
    error_metrics(est, rec, truth)

`loc1_chi`, `linf_chi` (sitewise and entrywise error over chi coordinates, as
the prototype's `errors`), `loc1_phys`, `linf_phys` (on `(2h, G)` after `Psi`
and symmetrization), and counts over chi coordinates of nonzero estimates:
`found` (true nonzero estimated nonzero), `nonzero_false`, `missed`, `total`.
"""
function error_metrics(est::Estimate, rec::Recovery, truth::ChiTable)
    n = est.n
    np = npairs(est)
    nblk = cld(np, 256)
    res = Vector{NTuple{7,Float64}}(undef, nblk)
    sitechi = zeros(n, nblk)
    sitephy = zeros(n, nblk)
    Threads.@threads for q = 1:nblk
        local E = zeros(ComplexF64, 16, 16)
        local linf, linfp, tp, fp, fn = 0.0, 0.0, 0, 0, 0
        for p = ((q-1)*256+1):min(q*256, np)
            i = est.pi[p]
            j = est.pj[p]
            T = _truth_block(truth, i, j)
            s = 0.0
            @inbounds for c = 2:16, r = 2:16
                e = pair_chi(est, rec, r, c, p)
                E[r, c] = e
                d = abs(e - T[r, c])
                s += d
                linf = max(linf, d)
                tr = abs(T[r, c]) > 1e-12
                got = e != 0
                tp += tr & got
                fp += (!tr) & got
                fn += tr & (!got)
            end
            sitechi[i, q] += s
            sitechi[j, q] += s
            sp, mp = _pair_phys_err(E, T)
            sitephy[i, q] += sp
            sitephy[j, q] += sp
            linfp = max(linfp, mp)
        end
        res[q] = (linf, linfp, tp, fp, fn, 0.0, 0.0)
    end
    site_chi = vec(sum(sitechi; dims = 2))
    site_phys = vec(sum(sitephy; dims = 2))
    linf = maximum(r[1] for r in res; init = 0.0)
    linfp = maximum(r[2] for r in res; init = 0.0)
    tp = sum(Int(r[3]) for r in res; init = 0)
    fp = sum(Int(r[4]) for r in res; init = 0)
    fn = sum(Int(r[5]) for r in res; init = 0)
    for i = 1:n
        e = view(rec.chi1, :, i)
        t = view(truth.site, :, i)
        for r = 2:16
            d = abs(e[r] - t[r])
            site_chi[i] += d
            linf = max(linf, d)
            tr = abs(t[r]) > 1e-12
            got = e[r] != 0
            tp += tr & got
            fp += (!tr) & got
            fn += tr & (!got)
        end
        sp, mp = _site_phys_err(e, t)
        site_phys[i] += sp
        linfp = max(linfp, mp)
    end
    return (
        loc1_chi = maximum(site_chi),
        linf_chi = linf,
        loc1_phys = maximum(site_phys),
        linf_phys = linfp,
        found = tp,
        nonzero_false = fp,
        missed = fn,
        total = tp + fn,
    )
end

"""
    support_metrics(est, rec, truth)

Support kept by the support rule against the true chi support: coordinate counts
(pair and single-site), edges found / missed / spurious, precision, recall,
exact recovery (all coordinates and all edges right).
"""
function support_metrics(est::Estimate, rec::Recovery, truth::ChiTable)
    n = est.n
    tp2 = fp2 = fn2 = 0
    efound = 0
    espur = 0
    for p = 1:npairs(est)
        key = (Int(est.pi[p]), Int(est.pj[p]))
        T = _truth_block(truth, key...)
        any_kept = false
        for c = 2:16, r = 2:16
            tr = abs(T[r, c]) > 1e-12
            got = rec.keep2[r, c, p]
            any_kept |= got
            tp2 += tr & got
            fp2 += (!tr) & got
            fn2 += tr & (!got)
        end
        if any_kept
            haskey(truth.pair, key) ? (efound += 1) : (espur += 1)
        end
    end
    tp1 = fp1 = fn1 = 0
    for i = 1:n, r = 2:16
        tr = abs(truth.site[r, i]) > 1e-12
        got = rec.support1[r, i]
        tp1 += tr & got
        fp1 += (!tr) & got
        fn1 += tr & (!got)
    end
    ne = count(C -> any(x -> abs(x) > 1e-12, view(C, 2:16, 2:16)), values(truth.pair))
    tot = tp2 + fn2 + tp1 + fn1
    return (
        coord_tp_pair = tp2,
        coord_fp_pair = fp2,
        coord_fn_pair = fn2,
        coord_tp_site = tp1,
        coord_fp_site = fp1,
        coord_fn_site = fn1,
        recall = tot == 0 ? 1.0 : (tp2 + tp1) / tot,
        false_positives = fp2 + fp1,
        edges_true = ne,
        edges_found = efound,
        edges_missed = ne - efound,
        edges_spurious = espur,
        edge_precision = efound + espur == 0 ? 1.0 : efound / (efound + espur),
        edge_recall = ne == 0 ? 1.0 : efound / ne,
        exact = (fp2 + fp1 + fn2 + fn1 == 0) && espur == 0 && efound == ne,
    )
end

"""
    pull_metrics(est, truth; nbins=100, width=0.1)

Standardized errors `|y_v - y_v^true| / se_v` of all candidate local sums:
rms and maximum over pair local sums and over all local sums, a histogram of
all of them (bins of `width` from 0, last bin open), and on the support of the
true local sums the largest absolute error and largest standard error.
"""
function pull_metrics(est::Estimate, truth::ChiTable; nbins::Integer = 100, width::Real = 0.1)
    n = est.n
    np = npairs(est)
    ytrue1 = true_local_sums(truth)
    nblk = cld(np, 512)
    parts = Vector{Any}(undef, nblk)
    Threads.@threads for q = 1:nblk
        local hist = zeros(Int, nbins)
        local s2, mx, cnt, zero_se = 0.0, 0.0, 0, 0
        local sup_err, sup_se, sup_s2, sup_cnt = 0.0, 0.0, 0.0, 0
        for p = ((q-1)*512+1):min(q*512, np)
            T = _truth_block(truth, est.pi[p], est.pj[p])
            @inbounds for c = 2:16, r = 2:16
                v = est.v2[r, c, p]
                d = abs(est.y2[r, c, p] - T[r, c])
                if v <= 0
                    zero_se += 1
                    continue
                end
                se = sqrt(v)
                x = d / se
                s2 += x^2
                mx = max(mx, x)
                cnt += 1
                hist[min(nbins, Int(floor(x / width)) + 1)] += 1
                if abs(T[r, c]) > 1e-12
                    sup_err = max(sup_err, d)
                    sup_se = max(sup_se, se)
                    sup_s2 += x^2
                    sup_cnt += 1
                end
            end
        end
        parts[q] = (hist, s2, mx, cnt, zero_se, sup_err, sup_se, sup_s2, sup_cnt)
    end
    hist = zeros(Int, nbins)
    s2p = 0.0
    mxp = 0.0
    cntp = 0
    zse = 0
    sup_err = 0.0
    sup_se = 0.0
    sup_s2 = 0.0
    sup_cnt = 0
    for pt in parts
        hist .+= pt[1]
        s2p += pt[2]
        mxp = max(mxp, pt[3])
        cntp += pt[4]
        zse += pt[5]
        sup_err = max(sup_err, pt[6])
        sup_se = max(sup_se, pt[7])
        sup_s2 += pt[8]
        sup_cnt += pt[9]
    end
    s2 = s2p
    mx = mxp
    cnt = cntp
    for i = 1:n, r = 2:16
        v = est.v1[r, i]
        d = abs(est.y1[r, i] - ytrue1[r, i])
        if v <= 0
            zse += 1
            continue
        end
        x = d / sqrt(v)
        s2 += x^2
        mx = max(mx, x)
        cnt += 1
        hist[min(nbins, Int(floor(x / width)) + 1)] += 1
        if abs(ytrue1[r, i]) > 1e-12
            sup_err = max(sup_err, d)
            sup_se = max(sup_se, sqrt(v))
            sup_s2 += x^2
            sup_cnt += 1
        end
    end
    return (
        pull_rms_pair = sqrt(s2p / max(cntp, 1)),
        pull_max_pair = mxp,
        pull_rms = sqrt(s2 / max(cnt, 1)),
        pull_max = mx,
        pull_count = cnt,
        zero_se = zse,
        hist = hist,
        hist_width = Float64(width),
        support_max_abs_error = sup_err,
        support_se_max = sup_se,
        support_pull_rms = sqrt(sup_s2 / max(sup_cnt, 1)),
        support_count = sup_cnt,
    )
end

"Largest and median standard errors over candidate pair and site local sums."
function se_summary(est::Estimate)
    np = npairs(est)
    m2 = 0.0
    @inbounds for p = 1:np, c = 2:16, r = 2:16
        m2 = max(m2, est.v2[r, c, p])
    end
    # median over a deterministic subsample of pairs (all pairs when np <= 4096)
    step = max(1, np ÷ 4096)
    sample = Float64[]
    for p = 1:step:np, c = 2:16, r = 2:16
        push!(sample, sqrt(max(est.v2[r, c, p], 0.0)))
    end
    s1 = sqrt.(max.(est.v1[2:16, :], 0.0))
    return (
        se_pair_max = sqrt(m2),
        se_pair_median = isempty(sample) ? 0.0 : _median(sample),
        se_site_max = maximum(s1),
        se_site_median = _median(vec(s1)),
    )
end

function _median(x::Vector{Float64})
    y = sort(x)
    m = length(y)
    return isodd(m) ? y[(m+1)÷2] : (y[m÷2] + y[m÷2+1]) / 2
end

# ------------------------------------------------------------------ truth-side tail quantities (round two)

"""
Magnitudes and supports `(|chi_v|, i, j)` of the nonzero true coordinates (`j = 0` for a
single-site coordinate). As everywhere in the metrics, `|chi_v| <= 1e-12` counts as zero
(the exact single-site chi carries rounding entries of order 1e-17).
"""
function _truth_coords(truth::ChiTable)
    out = Tuple{Float64,Int,Int}[]
    for i = 1:truth.n, r = 2:16
        a = abs(truth.site[r, i])
        a > 1e-12 && push!(out, (a, i, 0))
    end
    for ((i, j), C) in truth.pair, c = 2:16, r = 2:16
        a = abs(C[r, c])
        a > 1e-12 && push!(out, (a, i, j))
    end
    return out
end

"""
    r_tau(truth, tau)

Clipped local sparsity of `lem:threshold-before-inversion`, eq.
`clipped-local-sparsity`:
`r_tau = max{1, max_u sum_{v in I_k°: u in S_v} min(1, |chi_v|^2 / tau^2)}`,
over the non-identity chi coordinates `v` of the table (single-site
coordinates have `S_v = {i}`, pair coordinates `S_v = {i, j}`).
"""
function r_tau(truth::ChiTable, tau::Real)
    tau > 0 || throw(ArgumentError("tau must be positive"))
    acc = zeros(truth.n)
    for (a, i, j) in _truth_coords(truth)
        w = min(1.0, a^2 / tau^2)
        acc[i] += w
        j > 0 && (acc[j] += w)
    end
    return max(1.0, maximum(acc; init = 0.0))
end

"""
    beta_tau(truth, tau)

Sitewise subthreshold tail of `lem:threshold-before-inversion`, eq.
`sitewise-chi-tail`: `beta_tau = max_u sum_{v in I_k° \\ Omega_tau: u in S_v} |chi_v|`
with `Omega_tau = {v : |chi_v| > tau}`.
"""
function beta_tau(truth::ChiTable, tau::Real)
    tau > 0 || throw(ArgumentError("tau must be positive"))
    acc = zeros(truth.n)
    for (a, i, j) in _truth_coords(truth)
        a > tau && continue
        acc[i] += a
        j > 0 && (acc[j] += a)
    end
    return maximum(acc; init = 0.0)
end

"""
    TailProfile

`r_tau` and `beta_tau` of a true table at the thresholds where the minimum of
`A r_tau + beta_tau` over `tau > 0` can occur. `beta_tau` is a step function
that jumps up at every distinct magnitude `a = |chi_v|` (at `tau = a` the
coordinate leaves `Omega_tau`), and `r_tau` is continuous and nonincreasing.
On `[a_j, a_{j+1})` the sum is therefore smallest as `tau -> a_{j+1}` from
below, where it tends to `A r_{a_{j+1}} + beta_{a_{j+1}^-}` with
`beta_{a^-} = max_u sum_{|chi_v| < a, u in S_v} |chi_v|`; beyond the largest
magnitude it tends to `A + beta_inf`. Entry `k` holds `tau[k]`, `r[k] = r_tau`
at `tau[k]` and `beta[k] = beta` just below `tau[k]`; the last entry is
`tau = Inf`, `r = 1`, `beta = beta_inf`. The minimum over `tau` is an infimum
over these limits, exact for any `A >= 0`.
"""
struct TailProfile
    tau::Vector{Float64}
    r::Vector{Float64}
    beta::Vector{Float64}
end

function TailProfile(truth::ChiTable)
    n = truth.n
    coords = sort!(_truth_coords(truth); by = first)
    cnt_ge = zeros(n)          # coordinates with |chi_v| >= tau
    sq_lt = zeros(n)           # sum of |chi_v|^2 below tau
    s_lt = zeros(n)            # sum of |chi_v| below tau
    for (a, i, j) in coords
        cnt_ge[i] += 1
        j > 0 && (cnt_ge[j] += 1)
    end
    taus = Float64[]
    rs = Float64[]
    betas = Float64[]
    k = 1
    m = length(coords)
    while k <= m
        a = coords[k][1]
        push!(taus, a)
        rm = 0.0
        bm = 0.0
        for u = 1:n
            rm = max(rm, cnt_ge[u] + sq_lt[u] / a^2)
            bm = max(bm, s_lt[u])
        end
        push!(rs, max(1.0, rm))
        push!(betas, bm)
        while k <= m && coords[k][1] == a
            (_, i, j) = coords[k]
            for u in (i, j)
                u == 0 && continue
                cnt_ge[u] -= 1
                sq_lt[u] += a^2
                s_lt[u] += a
            end
            k += 1
        end
    end
    push!(taus, Inf)
    push!(rs, 1.0)
    push!(betas, maximum(s_lt; init = 0.0))
    return TailProfile(taus, rs, betas)
end

"""
    tail_curves(profile, nu; k=2) -> (bound, oracle, tau_bound, tau_oracle)

`bound = min_tau (3 4^k r_tau nu + 4^k beta_tau)`, the right side of eq.
`threshold-before-inversion-error` minimized over `tau`, and the constant-free
`oracle = min_tau (r_tau nu + beta_tau)`, with the minimizing
thresholds (an infimum approached from below the returned `tau`; see
`TailProfile`).
"""
function tail_curves(p::TailProfile, nu::Real; k::Integer = 2)
    c = 4.0^k
    b = Inf
    o = Inf
    tb = NaN
    to = NaN
    for q in eachindex(p.tau)
        vb = 3c * p.r[q] * nu + c * p.beta[q]
        vo = p.r[q] * nu + p.beta[q]
        vb < b && (b = vb; tb = p.tau[q])
        vo < o && (o = vo; to = p.tau[q])
    end
    return (bound = b, oracle = o, tau_bound = tb, tau_oracle = to)
end

"""
    excess_max(est, truth, b)

Largest value over all candidate local sums (pair and single-site, `se_v > 0`)
of `(|y_hat_v - y_v| - b) / se_v`: the error left after the allowance, in
standard errors.
"""
function excess_max(est::Estimate, truth::ChiTable, b::Real)
    b = Float64(b)
    np = npairs(est)
    nblk = cld(np, 512)
    parts = fill(-Inf, max(nblk, 1))
    Threads.@threads for q = 1:nblk
        local mx = -Inf
        for p = ((q-1)*512+1):min(q*512, np)
            T = _truth_block(truth, est.pi[p], est.pj[p])
            @inbounds for c = 2:16, r = 2:16
                v = est.v2[r, c, p]
                v > 0 || continue
                mx = max(mx, (abs(est.y2[r, c, p] - T[r, c]) - b) / sqrt(v))
            end
        end
        parts[q] = mx
    end
    mx = maximum(parts)
    ytrue1 = true_local_sums(truth)
    for i = 1:est.n, r = 2:16
        v = est.v1[r, i]
        v > 0 || continue
        mx = max(mx, (abs(est.y1[r, i] - ytrue1[r, i]) - b) / sqrt(v))
    end
    return mx
end

"""
    kept_per_site_max(est, rec)

Largest number of nonzero coordinates of the recovered `chi_hat` incident on
one site: nonzero single-site coordinates of `rec.chi1` plus kept pair
coordinates touching the site (the degree `deg(chi_hat)` of
`lem:threshold-before-inversion`, counted in coordinates).
"""
function kept_per_site_max(est::Estimate, rec::Recovery)
    cnt = zeros(Int, est.n)
    for i = 1:est.n, r = 2:16
        rec.chi1[r, i] != 0 && (cnt[i] += 1)
    end
    for p = 1:npairs(est)
        k = count(view(rec.keep2, 2:16, 2:16, p))
        k == 0 && continue
        cnt[est.pi[p]] += k
        cnt[est.pj[p]] += k
    end
    return maximum(cnt; init = 0)
end

"""
    by_distance_rows(est, rec, truth, N)

Per chain distance `r = j - i` (1 to `n - 1`): `true_coeffs` (nonzero true pair
chi coordinates), `kept_true` (those kept by `rec`), `mean_abs_true`,
`mae` (mean absolute error of the recovered pair coordinate on them),
`kept_false` (kept pair coordinates whose true value is zero).
"""
function by_distance_rows(est::Estimate, rec::Recovery, truth::ChiTable, N::Integer)
    n = est.n
    nt = zeros(Int, n)
    kt = zeros(Int, n)
    kf = zeros(Int, n)
    st = zeros(n)
    se = zeros(n)
    for p = 1:npairs(est)
        i = Int(est.pi[p])
        j = Int(est.pj[p])
        d = j - i
        T = _truth_block(truth, i, j)
        @inbounds for c = 2:16, r = 2:16
            tv = T[r, c]
            kept = rec.keep2[r, c, p]
            if abs(tv) > 1e-12
                nt[d] += 1
                kt[d] += kept
                st[d] += abs(tv)
                se[d] += abs(pair_chi(est, rec, r, c, p) - tv)
            else
                kf[d] += kept
            end
        end
    end
    return [
        (
            N = N,
            distance = d,
            true_coeffs = nt[d],
            kept_true = kt[d],
            mean_abs_true = nt[d] == 0 ? 0.0 : st[d] / nt[d],
            mae = nt[d] == 0 ? 0.0 : se[d] / nt[d],
            kept_false = kf[d],
        ) for d = 1:(n-1)
    ]
end

# ------------------------------------------------------------------ physical parameters

"""
    physical_parameters(model, chi_estimates::Dict{Symbol,ChiTable})

Rows `(class, i, j, label, truth, estimates...)` of the model's physical
parameters: per site the field components `h_a` and the damping
`kappa = 2 (G_XX + G_YY)` and onsite dephasing `G_ZZ`; per edge the coupling
`J = h_{P_e}` and the bond dephasing `gamma = G_{P_e,P_e}`.
"""
function physical_parameters(m::KickLindbladian, ests::AbstractVector{<:Pair{Symbol,ChiTable}})
    rows = NamedTuple[]
    lab = ('X', 'Y', 'Z')
    for i = 1:m.n
        for a = 1:3
            push!(
                rows,
                (
                    class = "field",
                    i = i,
                    j = 0,
                    label = string(lab[a]),
                    truth = m.field[a, i],
                    est = [site_h(view(c.site, :, i), a) for (_, c) in ests],
                ),
            )
        end
        kap(c) = 2 * real(site_G(view(c.site, :, i), 1, 1) + site_G(view(c.site, :, i), 2, 2))
        push!(
            rows,
            (
                class = "damping",
                i = i,
                j = 0,
                label = "kappa",
                truth = m.kappa[i],
                est = [kap(c) for (_, c) in ests],
            ),
        )
        push!(
            rows,
            (
                class = "dephasing",
                i = i,
                j = 0,
                label = "phi",
                truth = m.dephase[i],
                est = [real(site_G(view(c.site, :, i), 3, 3)) for (_, c) in ests],
            ),
        )
    end
    for (e, (i, j)) in enumerate(m.edges)
        (p1, p2) = m.epauli[e]
        lbl = string(lab[p1], lab[p2])
        blk(c) = get(c.pair, (i, j), _ZERO16)
        push!(
            rows,
            (
                class = "coupling",
                i = i,
                j = j,
                label = lbl,
                truth = m.J[e],
                est = [pair_h(blk(c), p1, p2) for (_, c) in ests],
            ),
        )
        push!(
            rows,
            (
                class = "bond_dephasing",
                i = i,
                j = j,
                label = lbl,
                truth = m.gamma[e],
                est = [real(pair_G(blk(c), 5p1 + 1, 5p2 + 1)) for (_, c) in ests],
            ),
        )
    end
    return rows
end

# ------------------------------------------------------------------ minimal JSON

to_json(x::Bool) = x ? "true" : "false"
to_json(x::Integer) = string(x)
to_json(x::AbstractFloat) = isfinite(x) ? repr(Float64(x)) : "null"
to_json(x::AbstractString) = "\"" * escape_string(x) * "\""
to_json(x::Symbol) = to_json(string(x))
to_json(::Nothing) = "null"
to_json(x::AbstractVector) = "[" * join((to_json(v) for v in x), ", ") * "]"
to_json(x::NamedTuple) =
    "{" * join((to_json(string(k)) * ": " * to_json(v) for (k, v) in pairs(x)), ", ") * "}"
to_json(x::AbstractDict) =
    "{\n " * join((to_json(string(k)) * ": " * to_json(v) for (k, v) in x), ",\n ") * "\n}"
