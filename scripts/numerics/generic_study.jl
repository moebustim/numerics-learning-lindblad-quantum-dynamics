# A generic small instance outside the sampler's model class.
#
# Family (five qubits on a ring, every coefficient of round-one size):
#   H = sum_i h_i s^{a_i}_i + sum_{(i,j) in ring} J_ij s^{p}_i s^{q}_j     (purely coherent couplings,
#       no accompanying dephasing: outside `KickLindbladian`, whose kick identity needs gamma_e > 0)
#   jumps: single-qubit damping sqrt(kappa_i) s^-_i on every site, and on two ring edges a correlated
#       decay sqrt(g_ij) (s^-_i + s^-_j), a two-qubit jump operator that is not a Pauli word.
#   h_i = +-U[0.2, 0.3] on a uniformly drawn axis, J_ij = +-U[0.2, 0.3] with uniformly drawn Paulis
#   (p, q) in {X,Y,Z}^2, kappa_i ~ U[0.32, 0.48] (as coef_grid), g_ij ~ U[0.5, 0.7] (its coordinates
#   are g/4, i.e. 0.125 to 0.175). s^- = (X + iY)/2, the `lower` of `to_local_lindbladian`.
#
# Truth: the chi table (paper's Pauli-GKSL convention, `ChiTable`) term by term from each term's local
#   superoperator (orthogonality of {Q^T (x) P}), checked against the dense generator's transfer matrix
#   through the learner's Fierz and inversion code (`local_sums_from_ptm`, `invert_local_sums`) and
#   through the estimator's histogram maps (`exact_derivative_estimate`).
# Sampling: dense e^{tL} in the normalized Pauli basis at each node; exact outcome distributions of all
#   6^n product inputs x 3^n bases; shots drawn from these tables with the production symbol layout
#   (symbol 12a + 6sbit + 2c + obit, per-site combination 6a + 3sbit + c uniform on 0..17) and the
#   production chunk keys (`chunk_rng(seed, replicate, node, chunk)`, chunks of 4096 shots).
#   Validated (i) exactly: every pair marginal of the tables against `exact_pair_histogram` of the dense
#   pair PTM; (ii) by shots: two-sample z-scores against the package's QuantumOptics MCWF backend.
# Design: the rule of design_freeze.jl on four other draws of the family (degree 2, nodes 0.4T and T, fractions
#   0.8/0.2, b = min(0.01, z sd_max / (5 sqrt(N_max))), largest T on a 0.01 grid with exact bias <= b).
# Learning: the production estimator (`SuffStats`, `fold!`, `slope_weights`, `estimate!`, `recover`,
#   metrics) unchanged, all 10 pairs searched, nested half-decade checkpoints.
#
# Usage: julia --project=. -t auto scripts/numerics/generic_study.jl --out runs/numerics/gates/generic.json [--quick]

using LearningLindbladian
using LinearAlgebra
using Printf
using Random
using SHA
using TOML
using Dates

const S = LearningLindbladian.Scale
const LL = LearningLindbladian

const NQ = 5
const RING = [(1, 2), (2, 3), (3, 4), (4, 5), (1, 5)]
const LEARN_SEED = 7001
const DESIGN_SEEDS = [7101, 7102, 7103, 7104]
const SAMPLING_SEED = 430001
const VALIDATION_SEED = 430002
const NODE_FRACTIONS = [0.4, 1.0]
const SHOT_FRACTIONS = [0.8, 0.2]
const DEGREE = 2
const DELTA = 0.05
const T_GRID = collect(0.03:0.01:0.30)
const CHUNK = 4096
const BATCH = 64
const AX = ('X', 'Y', 'Z')

_u(rng, r) = r[1] + (r[2] - r[1]) * rand(rng)
_stamp() = Dates.format(Dates.now(), "HH:MM:SS")

# ------------------------------------------------------------------ model family

struct GenericModel
    n::Int
    seed::Int
    field::Vector{Tuple{Int,Int,Float64}}                 # (site, axis 1..3, h)
    couplings::Vector{Tuple{Int,Int,Int,Int,Float64}}     # (i, j, p_i, p_j, J)
    kappa::Vector{Float64}
    corr::Vector{Tuple{Int,Int,Float64}}                  # (i, j, g): jump sqrt(g)(s-_i + s-_j)
end

function generic_model(seed::Integer)
    rng = Xoshiro(seed)
    field = [(i, rand(rng, 1:3), rand(rng, (-1, 1)) * _u(rng, (0.2, 0.3))) for i = 1:NQ]
    couplings = [
        (i, j, rand(rng, 1:3), rand(rng, 1:3), rand(rng, (-1, 1)) * _u(rng, (0.2, 0.3))) for
        (i, j) in RING
    ]
    kappa = [_u(rng, (0.32, 0.48)) for _ = 1:NQ]
    ce = randperm(rng, length(RING))[1:2]
    corr = [(RING[e]..., _u(rng, (0.5, 0.7))) for e in sort(ce)]
    return GenericModel(NQ, seed, field, couplings, kappa, corr)
end

_lower_terms(i) = [LL.PauliTerm(0.5, [i], "X"), LL.PauliTerm(0.5im, [i], "Y")]

function to_local(m::GenericModel)
    ham = LL.AbstractLocalOperator[]
    for (i, a, h) in m.field
        push!(ham, LL.PauliLocalOperator([i], [LL.PauliTerm(h, [i], string(AX[a]))]))
    end
    for (i, j, p, q, J) in m.couplings
        push!(ham, LL.PauliLocalOperator([i, j], [LL.PauliTerm(J, [i, j], string(AX[p], AX[q]))]))
    end
    jumps = LL.LocalJump[]
    for i = 1:m.n
        push!(jumps, LL.LocalJump(LL.PauliLocalOperator([i], _lower_terms(i)); rate = m.kappa[i]))
    end
    for (i, j, g) in m.corr
        push!(
            jumps,
            LL.LocalJump(
                LL.PauliLocalOperator([i, j], vcat(_lower_terms(i), _lower_terms(j)));
                rate = g,
            ),
        )
    end
    return LL.LocalLindbladian(m.n; hamiltonian = ham, jumps = jumps)
end

# ------------------------------------------------------------------ truth, term by term

const SIGMA_LOWER = ComplexF64[0 1; 0 0]          # (X + iY)/2
_loc_paulis(k) =
    k == 1 ? [S.PAULI[p+1] for p = 0:3] : [kron(S.PAULI[p+1], S.PAULI[q+1]) for p = 0:3 for q = 0:3]

"Add the chi coordinates of one term (local Hamiltonians Hs, jumps Ls on `sites`) to `chi`."
function add_term_chi!(chi::S.ChiTable, sites, Hs, Ls)
    k = length(sites)
    d = 2^k
    Sl = S._superop(k, Hs, Ls)
    Ps = _loc_paulis(k)
    for cp = 0:(4^k-1), cq = 0:(4^k-1)
        c = tr(kron(transpose(Ps[cq+1]), Ps[cp+1])' * Sl) / d^2
        abs(c) < 1e-15 && continue
        if k == 1
            (cp, cq) == (0, 0) && continue
            chi.site[4cp+cq+1, sites[1]] += c
        else
            (i, j) = sites
            pi, pj = divrem(cp, 4)
            qi, qj = divrem(cq, 4)
            si = (pi, qi) != (0, 0)
            sj = (pj, qj) != (0, 0)
            if si && sj
                get!(() -> zeros(ComplexF64, 16, 16), chi.pair, (i, j))[4pi+qi+1, 4pj+qj+1] += c
            elseif si
                chi.site[4pi+qi+1, i] += c
            elseif sj
                chi.site[4pj+qj+1, j] += c
            end
        end
    end
    return chi
end

function truth_table(m::GenericModel)
    chi = S.ChiTable(m.n)
    for (i, a, h) in m.field
        add_term_chi!(chi, [i], [h * S.PAULI[a+1]], Tuple{Float64,Matrix{ComplexF64}}[])
    end
    for (i, j, p, q, J) in m.couplings
        add_term_chi!(
            chi,
            [i, j],
            [J * kron(S.PAULI[p+1], S.PAULI[q+1])],
            Tuple{Float64,Matrix{ComplexF64}}[],
        )
    end
    for i = 1:m.n
        add_term_chi!(chi, [i], Matrix{ComplexF64}[], [(m.kappa[i], SIGMA_LOWER)])
    end
    Id2 = Matrix{ComplexF64}(I, 2, 2)
    for (i, j, g) in m.corr
        Lop = kron(SIGMA_LOWER, Id2) + kron(Id2, SIGMA_LOWER)
        add_term_chi!(chi, [i, j], Matrix{ComplexF64}[], [(g, Lop)])
    end
    for C in values(chi.pair)
        C[1, :] .= 0
        C[:, 1] .= 0
    end
    return chi
end

# ------------------------------------------------------------------ Pauli-basis transfer matrices

"Pauli index of a code vector (site 1 most significant, matching kron order)."
pidx(codes) = foldl((acc, c) -> 4acc + c, codes; init = 0)

function pauli_basis(n)
    U = zeros(ComplexF64, 4^n, 4^n)
    for idx = 0:(4^n-1)
        codes = reverse(digits(idx; base = 4, pad = n))
        U[:, idx+1] .= vec(S._pauli_string_matrix(codes))
    end
    return U
end

"Normalized PTM `G[P, Q] = Tr(P E(Q)) / 2^n` of a column-stacking superoperator."
function ptm_of(Smat, U, n)
    G = U' * Smat * U ./ 2^n
    maximum(abs, imag(G)) < 1e-10 || error("PTM not real: $(maximum(abs, imag(G)))")
    return real(G)
end

"Pair block `D[4a_i+b_i+1, 4a_j+b_j+1]` of a full PTM."
function pair_block(G, n, i, j)
    D = zeros(16, 16)
    codes = zeros(Int, n)
    for ai = 0:3, aj = 0:3, bi = 0:3, bj = 0:3
        fill!(codes, 0)
        codes[i] = ai
        codes[j] = aj
        r = pidx(codes)
        fill!(codes, 0)
        codes[i] = bi
        codes[j] = bj
        c = pidx(codes)
        D[4ai+bi+1, 4aj+bj+1] = G[r+1, c+1]
    end
    return D
end

function truth_check(truth, Smat, Ggen, n)
    y1, y2 = S.local_sums_from_ptm((i, j) -> pair_block(Ggen, n, i, j), n)
    inv = S.invert_local_sums(y1, y2, n)
    e_fierz = S.chi_error(inv, truth)
    est = S.exact_derivative_estimate(Smat, n)
    yt = S.true_local_sums(truth)
    e_hist = maximum(abs.(est.y1[2:16, :] .- yt[2:16, :]))
    for p = 1:S.npairs(est)
        T = S._truth_block(truth, est.pi[p], est.pj[p])
        e_hist = max(e_hist, maximum(abs.(est.y2[2:16, 2:16, p] .- T[2:16, 2:16])))
    end
    return (;
        fierz_inversion = e_fierz,
        histogram_maps = e_hist,
        max_abs_error = max(e_fierz, e_hist),
    )
end

# ------------------------------------------------------------------ design (exact bias and variance)

function evaluate_design(Ggen, truth, n, T; tables = S.EstimatorTables())
    times = T .* NODE_FRACTIONS
    frac = SHOT_FRACTIONS
    w = S.slope_weights(times, frac, DEGREE)
    Es = [exp(t .* Ggen) for t in times]
    y1t = S.true_local_sums(truth)
    pi, pj = S.pair_list(n)
    b = S.MomentBuffers()
    y1 = zeros(ComplexF64, 16, n)
    v1 = zeros(16, n)
    seen = falses(n)
    bias2 = 0.0
    sd2max = 0.0
    for p in eachindex(pi)
        i = pi[p]
        j = pj[p]
        Y = zeros(ComplexF64, 16, 16)
        V = zeros(16, 16)
        newi = !seen[i]
        newj = !seen[j]
        for k in eachindex(times)
            b.Hm .= S.exact_pair_histogram(pair_block(Es[k], n, i, j))
            S.pair_moments!(b, tables)
            Y .+= w[k] .* b.mean
            V .+= w[k]^2 .* (b.m2 .- abs2.(b.mean)) ./ frac[k]
            for (site, isnew, hs) in
                ((i, newi, vec(sum(b.Hm; dims = 2))), (j, newj, vec(sum(b.Hm; dims = 1))))
                isnew || continue
                mu = tables.D1 * hs
                y1[:, site] .+= w[k] .* mu
                v1[:, site] .+= w[k]^2 .* (tables.A1d * hs .- abs2.(mu)) ./ frac[k]
            end
        end
        seen[i] = true
        seen[j] = true
        Tb = S._truth_block(truth, i, j)
        for c = 2:16, r = 2:16
            bias2 = max(bias2, abs(Y[r, c] - Tb[r, c]))
            sd2max = max(sd2max, V[r, c])
        end
    end
    bias1 = 0.0
    sd1max = 0.0
    for i = 1:n, r = 2:16
        bias1 = max(bias1, abs(y1[r, i] - y1t[r, i]))
        sd1max = max(sd1max, v1[r, i])
    end
    return (;
        T,
        bias = max(bias1, bias2),
        bias_pair = bias2,
        bias_site = bias1,
        sd_pair_max = sqrt(sd2max),
        sd_site_max = sqrt(sd1max),
    )
end

# ------------------------------------------------------------------ exact outcome tables and table sampling

struct DenseTables
    n::Int
    t::Float64
    thr::Array{UInt64,3}     # (2^n - 1, 3^n, 6^n): cumulative outcome thresholds per (basis, input)
end

_thresh(p) =
    p >= 1 ? typemax(UInt64) : p <= 0 ? UInt64(0) : unsafe_trunc(UInt64, p * 18446744073709551616.0)

"""
Exact tables at time t from the channel PTM `E`. Input index I = sum_i (2a_i + sbit_i) 6^(i-1), basis
index C = sum_i c_i 3^(i-1), outcome bitmask o (bit i-1 = outcome bit of site i). Also returns the pair
marginals (36 x 36 per pair, symbol order of the estimator) for the exact check.
"""
function dense_tables(E::Matrix{Float64}, n::Integer, t::Real)
    nI = 6^n
    nC = 3^n
    nO = 2^n
    w4 = [4^(n - i) for i = 1:n]
    Cidx = zeros(Int, nO, nC)               # Pauli index of the subset S of basis C
    for C = 0:(nC-1), Sb = 0:(nO-1)
        c = digits(C; base = 3, pad = n)
        Cidx[Sb+1, C+1] = sum(((Sb >> (i - 1)) & 1) * (c[i] + 1) * w4[i] for i = 1:n; init = 0)
    end
    thr = Array{UInt64,3}(undef, nO - 1, nC, nI)
    pi, pj = S.pair_list(n)
    nth = Threads.maxthreadid()
    marg = [zeros(36, 36, length(pi)) for _ = 1:nth]
    stats = [(-Inf, 0.0) for _ = 1:nth]     # (largest negative excursion, largest |sum - 1|)
    Threads.@threads :static for I = 0:(nI-1)
        tid = Threads.threadid()
        d6 = digits(I; base = 6, pad = n)
        a = d6 .÷ 2
        sb = d6 .% 2
        v = zeros(4^n)
        for T = 0:(nO-1)
            col = 0
            sg = 1.0
            for i = 1:n
                if (T >> (i - 1)) & 1 == 1
                    col += (a[i] + 1) * w4[i]
                    sg *= 1 - 2sb[i]
                end
            end
            @views v .+= sg .* E[:, col+1]
        end
        f = zeros(nO)
        M = marg[tid]
        negmin, sumerr = stats[tid]
        for C = 0:(nC-1)
            for Sb = 1:nO
                f[Sb] = v[Cidx[Sb, C+1]+1]
            end
            h = 1                                   # Walsh-Hadamard: p(o) = 2^-n sum_S (-1)^{o.S} f(S)
            while h < nO
                for s0 = 0:(2h):(nO-1), q = (s0+1):(s0+h)
                    x = f[q]
                    y = f[q+h]
                    f[q] = x + y
                    f[q+h] = x - y
                end
                h *= 2
            end
            f ./= nO
            negmin = max(negmin, -minimum(f))
            sumerr = max(sumerr, abs(sum(f) - 1))
            cum = 0.0
            for o = 0:(nO-2)
                cum += max(f[o+1], 0.0)
                thr[o+1, C+1, I+1] = _thresh(cum)
            end
            # exact pair marginals: weight 18^-n per setting
            c = digits(C; base = 3, pad = n)
            for o = 0:(nO-1), p in eachindex(pi)
                ii = pi[p]
                jj = pj[p]
                zi = 12a[ii] + 6sb[ii] + 2c[ii] + ((o >> (ii - 1)) & 1) + 1
                zj = 12a[jj] + 6sb[jj] + 2c[jj] + ((o >> (jj - 1)) & 1) + 1
                M[zi, zj, p] += f[o+1]
            end
        end
        stats[tid] = (negmin, sumerr)
    end
    Mt = sum(marg) ./ (6^n * 3^n)
    marg_err = 0.0
    for p in eachindex(pi)
        H = S.exact_pair_histogram(pair_block(E, n, pi[p], pj[p]))
        marg_err = max(marg_err, maximum(abs.(Mt[:, :, p] .- H)))
    end
    return DenseTables(n, Float64(t), thr),
    (;
        negative_max = maximum(first.(stats)),
        sum_error_max = maximum(last.(stats)),
        pair_marginal_error = marg_err,
    )
end

"Fill Z (shots x n) with symbols drawn from the exact tables."
function sample_chunk_dense!(Z::AbstractMatrix{UInt8}, tab::DenseTables, rng::AbstractRNG)
    n = tab.n
    nS = size(Z, 1)
    N18 = UInt128(18)^n
    K = size(tab.thr, 1)
    thr = tab.thr
    @inbounds for r = 1:nS
        q = (UInt128(rand(rng, UInt64)) * N18) >> 64
        I = 0
        C = 0
        m6 = 1
        m3 = 1
        for i = 1:n
            q, combo = divrem(q, UInt128(18))
            cb = Int(combo)
            a, rem6 = divrem(cb, 6)
            sb, c = divrem(rem6, 3)
            I += (2a + sb) * m6
            C += c * m3
            m6 *= 6
            m3 *= 3
            Z[r, i] = UInt8(2cb)
        end
        u = rand(rng, UInt64)
        o = 0
        while o < K && u >= thr[o+1, C+1, I+1]
            o += 1
        end
        for i = 1:n
            Z[r, i] |= UInt8((o >> (i - 1)) & 1)
        end
    end
    return Z
end

"Shots lo:hi of node k (production chunk layout and keys), folded into st."
function sample_fold_dense!(st, k, tab::DenseTables, lo, hi; seed, replicate, Zbuf)
    hi < lo && return st
    c = cld(lo, CHUNK)
    clast = cld(hi, CHUNK)
    while c <= clast
        cb = min(clast, c + BATCH - 1)
        nb = cb - c + 1
        Threads.@threads for q = 1:nb
            Zv = view(Zbuf, ((q-1)*CHUNK+1):(q*CHUNK), :)
            sample_chunk_dense!(Zv, tab, S.chunk_rng(seed, replicate, k, c + q - 1))
        end
        base = (c - 1) * CHUNK
        r0 = max(lo, base + 1) - base
        r1 = min(hi, base + nb * CHUNK) - base
        S.fold!(st, k, Zbuf, r0, r1)
        c = cb + 1
    end
    return st
end

"Pair histograms of `shots` table-sampled shots (validation stream, its own keys)."
function table_histograms(tab::DenseTables, shots; seed)
    n = tab.n
    nch = cld(shots, CHUNK)
    accs = [S.PairHistograms(n) for _ = 1:Threads.maxthreadid()]
    Threads.@threads :static for c = 1:nch
        Z = Matrix{UInt8}(undef, CHUNK, n)
        sample_chunk_dense!(Z, tab, S.chunk_rng(seed, 0, 0, c))
        S.accumulate!(accs[Threads.threadid()], Z)
    end
    return S.merge_histograms(accs)
end

"Shots of the same protocol from the package's QuantumOptics MCWF backend (as `backend_histograms`)."
function backend_histograms_local(
    model::LL.LocalLindbladian,
    t,
    shots;
    seed,
    backend = LL.QuantumOpticsBackend(),
)
    compiled = LL.compile_model(model, backend)
    n = model.nqubits
    axes = (LL.X_AXIS, LL.Y_AXIS, LL.Z_AXIS)
    nblocks = 64
    accs = [S.PairHistograms(n) for _ = 1:nblocks]
    Threads.@threads for b = 1:nblocks
        rng = S.chunk_rng(seed, 0xbac, 0, b)
        lo = (b - 1) * shots ÷ nblocks + 1
        hi = b * shots ÷ nblocks
        Z = Matrix{UInt8}(undef, hi - lo + 1, n)
        for r = 1:(hi-lo+1)
            a = rand(rng, 0:2, n)
            sb = rand(rng, 0:1, n)
            c = rand(rng, 0:2, n)
            state =
                LL.prepare_input_state(compiled, [axes[x+1] for x in a], [Int8(1 - 2x) for x in sb])
            final = LL.simulate_trajectory(compiled, state, t, rand(rng, UInt32), backend)
            out =
                LL.measure_pauli_product(compiled, final, [axes[x+1] for x in c], rand(rng, UInt32))
            for i = 1:n
                Z[r, i] = UInt8(12a[i] + 6sb[i] + 2c[i] + (out[i] == 1 ? 0 : 1))
            end
        end
        S.accumulate!(accs[b], Z)
    end
    return S.merge_histograms(accs)
end

zsummary(z) = (entries = length(z), mean_z2 = sum(abs2, z) / length(z), max_abs_z = maximum(abs, z))

# ------------------------------------------------------------------ learning

const METHODS = [:thresholded, :naive, :uniform, :support]
const ABBREV =
    Dict(:thresholded => "thr", :naive => "naive", :uniform => "unif", :support => "supp")

function run_replicate(tabs, truth, nodes, checkpoints, rep; b, io = stdout)
    n = truth.n
    K = length(nodes)
    wide = maximum(checkpoints) * maximum(SHOT_FRACTIONS) > 0.95 * typemax(UInt32)
    st = S.SuffStats(n, K; counter = wide ? UInt64 : UInt32)
    est = S.Estimate(n)
    tables = S.EstimatorTables()
    M = S.ncandidates(n)
    z = S.zvalue(M, DELTA)
    Zbuf = Matrix{UInt8}(undef, CHUNK * BATCH, n)
    rows = NamedTuple[]
    phys = NamedTuple[]
    t0 = time()
    for N in checkpoints
        targets = [round(Int, N * f) for f in SHOT_FRACTIONS]
        for k = 1:K
            sample_fold_dense!(
                st,
                k,
                tabs[k],
                st.shots[k] + 1,
                targets[k];
                seed = SAMPLING_SEED,
                replicate = rep,
                Zbuf,
            )
        end
        w = S.slope_weights(nodes, st.shots, DEGREE)
        S.estimate!(est, st, w; tables)
        row = Dict{String,Any}("replicate" => rep, "N" => N, "M" => M, "z" => z, "b" => b)
        for k = 1:K
            row["shots_node$k"] = st.shots[k]
        end
        recs = Dict{Symbol,Any}()
        for meth in METHODS
            rec = S.recover(est, meth; z, b, truth)
            recs[meth] = rec
            for (key, v) in pairs(S.error_metrics(est, rec, truth))
                row["$(key)_$(ABBREV[meth])"] = v
            end
            if meth in (:thresholded, :uniform)
                for (key, v) in pairs(S.support_metrics(est, rec, truth))
                    row["$(key)_$(ABBREV[meth])"] = v isa Bool ? Int(v) : v
                end
            end
        end
        pm = S.pull_metrics(est, truth)
        for key in (
            :pull_rms_pair,
            :pull_max_pair,
            :pull_rms,
            :pull_max,
            :pull_count,
            :zero_se,
            :support_max_abs_error,
            :support_se_max,
            :support_pull_rms,
            :support_count,
        )
            row[string(key)] = getfield(pm, key)
        end
        for (key, v) in pairs(S.se_summary(est))
            row[string(key)] = v
        end
        row["excess_max"] = S.excess_max(est, truth, b)
        row["seconds"] = time() - t0
        first_keys = ["replicate", "N", ["shots_node$k" for k = 1:K]..., "M", "z", "b"]
        ks = vcat(first_keys, sort!(setdiff(collect(keys(row)), first_keys)))
        push!(rows, NamedTuple{Tuple(Symbol.(ks))}(Tuple(row[k] for k in ks)))
        @printf(
            io,
            "[%s] rep %d N=%.0e: exact %d recall %.4f fp %d | E_loc thr %.4g naive %.4g | pull rms %.4f excess-z %.2f | %.0f s\n",
            _stamp(),
            rep,
            N,
            row["exact_thr"],
            row["recall_thr"],
            row["false_positives_thr"],
            row["loc1_phys_thr"],
            row["loc1_phys_naive"],
            row["pull_rms"],
            row["excess_max"] - z,
            time() - t0
        )
        flush(io)
        if N == last(checkpoints)
            phys = learned_rows(est, recs[:thresholded], truth, rep, N)
        end
    end
    return rows, phys
end

"Learned (thresholded) against true coordinates at the last checkpoint: every pair coordinate that is
true-nonzero or kept, every single-site coordinate that is true-nonzero or in the support."
function learned_rows(est, rec, truth, rep, N)
    out = NamedTuple[]
    for p = 1:S.npairs(est)
        i = Int(est.pi[p])
        j = Int(est.pj[p])
        T = S._truth_block(truth, i, j)
        for c = 2:16, r = 2:16
            tr = abs(T[r, c]) > 1e-12
            (tr || rec.keep2[r, c, p]) || continue
            y = rec.keep2[r, c, p] ? est.y2[r, c, p] : zero(ComplexF64)
            push!(
                out,
                (
                    replicate = rep,
                    N = N,
                    kind = "pair",
                    i = i,
                    j = j,
                    index_i = r - 1,
                    index_j = c - 1,
                    kept = Int(rec.keep2[r, c, p]),
                    re = real(y),
                    im = imag(y),
                    se = sqrt(max(est.v2[r, c, p], 0.0)),
                    true_re = real(T[r, c]),
                    true_im = imag(T[r, c]),
                ),
            )
        end
    end
    for i = 1:est.n, r = 2:16
        tr = abs(truth.site[r, i]) > 1e-12
        (tr || rec.support1[r, i]) || continue
        y = rec.chi1[r, i]
        push!(
            out,
            (
                replicate = rep,
                N = N,
                kind = "site",
                i = i,
                j = 0,
                index_i = r - 1,
                index_j = 0,
                kept = Int(rec.support1[r, i]),
                re = real(y),
                im = imag(y),
                se = rec.bound1[r, i],
                true_re = real(truth.site[r, i]),
                true_im = imag(truth.site[r, i]),
            ),
        )
    end
    return out
end

# ------------------------------------------------------------------ manifest

function update_manifest(dir, files)
    path = joinpath(dir, "manifest.toml")
    mf = TOML.parsefile(path)
    names = Set(basename.(files))
    kept = [f for f in mf["files"] if !(f["path"] in names)]
    for f in files
        lines = readlines(f)
        push!(
            kept,
            Dict{String,Any}(
                "path" => basename(f),
                "bytes" => filesize(f),
                "rows" => length(lines) - 1,
                "columns" => split(first(lines), '\t'),
                "sha256" => bytes2hex(open(sha256, f)),
                "source" => "written by scripts/numerics/generic_study.jl (phase r2_generic, P7)",
            ),
        )
    end
    mf["files"] = kept
    open(io -> TOML.print(io, mf), path, "w")
end

# ------------------------------------------------------------------ main

function main(args)
    quick = "--quick" in args
    k = findfirst(==("--out"), args)
    out = k === nothing ? "runs/numerics/gates/generic.json" : args[k+1]
    replicates = quick ? 2 : 6
    checkpoints =
        quick ? [100_000, 300_000, 1_000_000, 3_000_000] :
        [
            100_000,
            300_000,
            1_000_000,
            3_000_000,
            10_000_000,
            30_000_000,
            100_000_000,
            300_000_000,
            1_000_000_000,
        ]
    Nmax = last(checkpoints)
    bshots = quick ? 5_000 : 100_000
    vshots = quick ? 1_000_000 : 20_000_000
    tgrid = quick ? collect(0.05:0.05:0.30) : T_GRID
    rawdir = quick ? "runs/numerics/scratch/generic_quick" : "runs/numerics/generic"
    mkpath(rawdir)
    n = NQ
    z = S.zvalue(S.ncandidates(n), DELTA)
    U = pauli_basis(n)
    println(
        "threads: ",
        Threads.nthreads(),
        "  n = $n, M = $(S.ncandidates(n)), z = $(round(z; digits = 4))",
    )

    # --- instances and truth
    learn = generic_model(LEARN_SEED)
    designs = [generic_model(s) for s in DESIGN_SEEDS]
    insts = [learn; designs]
    info = map(insts) do m
        Smat = S.dense_liouvillian(to_local(m))
        Ggen = ptm_of(Smat, U, n)
        truth = truth_table(m)
        tc = truth_check(truth, Smat, Ggen, n)
        @printf(
            "instance seed %d: corr decay on %s, truth check fierz %.2e hist %.2e\n",
            m.seed,
            string([(i, j) for (i, j, _) in m.corr]),
            tc.fierz_inversion,
            tc.histogram_maps
        )
        (; m, Smat, Ggen, truth, tc)
    end
    L = info[1]
    pair_nonzero = count(C -> any(x -> abs(x) > 1e-12, view(C, 2:16, 2:16)), values(L.truth.pair))
    coords_true =
        count(x -> abs(x) > 1e-12, L.truth.site[2:16, :]) +
        sum(count(x -> abs(x) > 1e-12, C[2:16, 2:16]) for C in values(L.truth.pair))
    minmag = minimum(
        abs(x) for x in
        vcat(vec(L.truth.site[2:16, :]), [vec(C[2:16, 2:16]) for C in values(L.truth.pair)]...) if
        abs(x) > 1e-12
    )
    println(
        "learned instance: $pair_nonzero nonzero pairs, $coords_true nonzero coordinates, smallest |chi| = $minmag",
    )

    # --- design from the design instances
    drows = NamedTuple[]
    best = nothing
    for T in tgrid
        evs = [evaluate_design(d.Ggen, d.truth, n, T) for d in info[2:end]]
        bias = maximum(e.bias for e in evs)
        sd = maximum(e.sd_pair_max for e in evs)
        bT = min(0.01, z * sd / (5 * sqrt(Nmax)))
        el = evaluate_design(L.Ggen, L.truth, n, T)
        push!(
            drows,
            (
                T = T,
                bias_design_max = bias,
                sd_pair_max_design = sd,
                b_rule = bT,
                admissible = Int(bias <= bT),
                bias_learned = el.bias,
                sd_pair_max_learned = el.sd_pair_max,
            ),
        )
        @printf(
            "  T=%.2f bias(design) %.5f sd %.1f b %.5f %s | learned bias %.5f\n",
            T,
            bias,
            sd,
            bT,
            bias <= bT ? "ok" : "--",
            el.bias
        )
        bias <= bT &&
            (best = (; T, bias, sd, b = bT, bias_learned = el.bias, sd_learned = el.sd_pair_max))
    end
    best === nothing && error("no admissible window")
    bfloor = floor(best.b; digits = 5)
    b = bfloor >= best.bias ? bfloor : best.b
    T = best.T
    nodes = T .* NODE_FRACTIONS
    @printf(
        "design: T = %.2f, nodes %s, b = %.5f, exact bias max (design) %.5f, learned %.5f\n",
        T,
        string(nodes),
        b,
        best.bias,
        best.bias_learned
    )

    # --- exact tables of the learned instance
    tabs = DenseTables[]
    tabchecks = []
    for t in nodes
        t0 = time()
        tab, chk = dense_tables(exp(t .* L.Ggen), n, t)
        push!(tabs, tab)
        push!(tabchecks, chk)
        @printf(
            "tables t=%.4f: %.1f s, negative max %.2e, sum err %.2e, pair-marginal err %.2e\n",
            t,
            time() - t0,
            chk.negative_max,
            chk.sum_error_max,
            chk.pair_marginal_error
        )
    end

    # --- sampler validation at the last node (largest time)
    tv = nodes[end]
    t0 = time()
    hb = backend_histograms_local(to_local(L.m), tv, bshots; seed = VALIDATION_SEED)
    tback = time() - t0
    ht = table_histograms(tabs[end], vshots; seed = VALIDATION_SEED + 1)
    zb = zsummary(S.zscores_two_sample(hb, ht))
    Eexact = exp(tv .* L.Ggen)
    ze = zsummary(S.zscores_against(ht, (i, j) -> pair_block(Eexact, n, i, j)))
    zbe = zsummary(S.zscores_against(hb, (i, j) -> pair_block(Eexact, n, i, j)))
    @printf(
        "sampler vs backend (t=%.3f, %d MCWF shots in %.0f s, %d table shots): entries %d mean z2 %.3f max|z| %.2f\n",
        tv,
        hb.shots[],
        tback,
        ht.shots[],
        zb.entries,
        zb.mean_z2,
        zb.max_abs_z
    )
    @printf(
        "table shots vs exact pair PTM: entries %d mean z2 %.3f max|z| %.2f; backend vs exact: mean z2 %.3f max|z| %.2f\n",
        ze.entries,
        ze.mean_z2,
        ze.max_abs_z,
        zbe.mean_z2,
        zbe.max_abs_z
    )

    # --- learning
    allrows = NamedTuple[]
    allphys = NamedTuple[]
    logio = open(joinpath(rawdir, "learn.log"), "w")
    for rep = 1:replicates
        rows, phys = run_replicate(tabs, L.truth, nodes, checkpoints, rep; b, io = stdout)
        append!(allrows, rows)
        append!(allphys, phys)
        foreach(r -> println(logio, r), rows)
        flush(logio)
    end
    close(logio)

    # --- summaries
    byrep = [filter(r -> r.replicate == rep, allrows) for rep = 1:replicates]
    lastrows = [last(v) for v in byrep]
    firsts = map(byrep) do v
        fe = nothing
        for r in reverse(v)
            r.exact_thr == 1 || break
            fe = r.N
        end
        fe
    end
    first_exact = any(isnothing, firsts) ? nothing : maximum(firsts)
    calib = [
        begin
            kk = findlast(r -> b <= r.se_pair_median / 3, v)
            v[kk === nothing ? 1 : kk]
        end for v in byrep
    ]
    rms_pooled =
        sqrt(sum(r.pull_rms^2 * r.pull_count for r in calib) / sum(r.pull_count for r in calib))
    excess = [r.excess_max - r.z for r in lastrows]
    fp_total = sum(r.false_positives_thr for r in allrows)

    # --- tables
    dest = "reproducibility/data/numerics"
    if !quick
        S.write_tsv(joinpath(dest, "generic_metrics.tsv"), allrows)
        S.write_tsv(joinpath(dest, "generic_physical.tsv"), allphys)
        update_manifest(
            dest,
            [joinpath(dest, "generic_metrics.tsv"), joinpath(dest, "generic_physical.tsv")],
        )
    end
    S.write_tsv(joinpath(rawdir, "design.tsv"), drows)
    S.write_tsv(joinpath(rawdir, "metrics.tsv"), allrows)
    S.write_tsv(joinpath(rawdir, "physical.tsv"), allphys)
    open(joinpath(rawdir, "model.txt"), "w") do io
        for d in info
            println(io, "seed ", d.m.seed, ": ", d.m)
        end
    end

    res = Dict{String,Any}(
        "model" => (
            n = n,
            coherent_two_body_terms = length(L.m.couplings),
            non_pauli_two_qubit_jumps = length(L.m.corr),
            in_kick_class = false,
            seed = LEARN_SEED,
            graph = "ring",
            pairs_nonzero = pair_nonzero,
            coordinates_nonzero = coords_true,
            smallest_abs_coordinate = minmag,
            couplings = [
                string(i, "-", j, " ", AX[p], AX[q], " J=", round(J; digits = 4)) for
                (i, j, p, q, J) in L.m.couplings
            ],
            correlated_decay = [
                string(i, "-", j, " g=", round(g; digits = 4)) for (i, j, g) in L.m.corr
            ],
        ),
        "sampler_check" => (
            entries = zb.entries,
            mean_z2 = zb.mean_z2,
            max_abs_z = zb.max_abs_z,
            time = tv,
            backend_shots = hb.shots[],
            table_shots = ht.shots[],
            comparison = "two-sample: QuantumOptics MCWF backend vs table sampler",
            table_vs_exact = ze,
            backend_vs_exact = zbe,
            tables_exact = [merge((t = tabs[k].t,), tabchecks[k]) for k in eachindex(tabs)],
        ),
        "truth_check" => (
            max_abs_error = maximum(d.tc.max_abs_error for d in info),
            learned = L.tc,
            design_instances = [d.tc.max_abs_error for d in info[2:end]],
        ),
        "design" => (
            T = T,
            degree = DEGREE,
            bias_allowance = b,
            exact_bias_max = best.bias,
            nodes = nodes,
            fractions = SHOT_FRACTIONS,
            sd_pair_max = best.sd,
            instances = DESIGN_SEEDS,
            exact_bias_learned_instance = best.bias_learned,
            sd_pair_max_learned_instance = best.sd_learned,
            z = z,
        ),
        "N_max" => Nmax,
        "replicates" => replicates,
        "checkpoints" => checkpoints,
        "sampling_seed" => SAMPLING_SEED,
        "exact_fraction_at_N_max" => count(r -> r.exact_thr == 1, lastrows) / replicates,
        "false_positives_total" => fp_total,
        "false_positives_at_N_max" => sum(r.false_positives_thr for r in lastrows),
        "first_exact" => first_exact,
        "first_exact_per_replicate" => firsts,
        "eloc_at_N_max" => sum(r.loc1_phys_thr for r in lastrows) / replicates,
        "eloc_naive_at_N_max" => sum(r.loc1_phys_naive for r in lastrows) / replicates,
        "eloc_supplied_at_N_max" => sum(r.loc1_phys_supp for r in lastrows) / replicates,
        "pulls" => (
            rms = rms_pooled,
            excess_max_minus_z = maximum(excess),
            rms_per_replicate = [r.pull_rms for r in calib],
            calibration_N = [r.N for r in calib],
            excess_per_replicate = excess,
            pooling = "rms over all candidates of all replicates at each replicate's calibration checkpoint",
        ),
        "quick" => quick,
    )
    order = [
        "model",
        "sampler_check",
        "truth_check",
        "design",
        "N_max",
        "replicates",
        "checkpoints",
        "sampling_seed",
        "exact_fraction_at_N_max",
        "false_positives_total",
        "false_positives_at_N_max",
        "first_exact",
        "first_exact_per_replicate",
        "eloc_at_N_max",
        "eloc_naive_at_N_max",
        "eloc_supplied_at_N_max",
        "pulls",
        "quick",
    ]
    txt = "{\n " * join((S.to_json(k) * ": " * S.to_json(res[k]) for k in order), ",\n ") * "\n}"
    mkpath(dirname(out))
    open(io -> println(io, txt), out, "w")
    println(txt)
end

main(ARGS)
