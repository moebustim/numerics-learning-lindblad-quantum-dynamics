# REFERENCE PROTOTYPE (validated 2026-11-27; used to test the production learner).
# Exact Poisson-kick cluster sampler + pairwise process-shadow learner for k = 2.
# Standard library only. Pauli codes: 0=I, 1=X, 2=Y, 3=Z.
#
# Model:   L = sum_i L_i (arbitrary single-qubit Lindbladians)
#            + sum_e [ -i J_e [P_e, .] + gamma_e (P_e . P_e - .) ]      (P_e a two-qubit Pauli, gamma_e > 0)
# Identity: -i J [P, rho] + gamma (P rho P - rho) = Gamma (U rho U' - rho),
#           U = exp(-i theta P), tan(theta) = gamma / J, Gamma = (J^2 + gamma^2) / gamma.
# Hence e^{tL} is the average over independent Poisson(Gamma_e t) kick times of products of
# single-qubit channels and two-qubit unitaries; qubits not joined by a kick stay in a product state,
# so one shot is sampled exactly cluster by cluster at any system size.
using LinearAlgebra, Random, Statistics, Printf

const PAULI =
    (ComplexF64[1 0; 0 1], ComplexF64[0 1; 1 0], ComplexF64[0 -im; im 0], ComplexF64[1 0; 0 -1])
# T1[a,q,b,p] = Tr(s_a s_q s_b s_p), 1-based Pauli codes
const T1 = [tr(PAULI[a] * PAULI[q] * PAULI[b] * PAULI[p]) for a = 1:4, q = 1:4, b = 1:4, p = 1:4]

# ------------------------------------------------------------------ model
struct KickModel
    n::Int
    edges::Vector{Tuple{Int,Int}}        # i < j
    epauli::Vector{Tuple{Int,Int}}       # Pauli codes (1..3) of the two-qubit coupling
    J::Vector{Float64}                   # coherent coupling  -i J [P_e, rho]
    gamma::Vector{Float64}               # correlated dephasing gamma (P_e rho P_e - rho), > 0
    field::Matrix{Float64}               # 3 x n single-qubit Hamiltonian coefficients
    kappa::Vector{Float64}               # amplitude damping kappa D[(X+iY)/2]
    dephase::Vector{Float64}             # single-qubit dephasing g D[Z]
end

kick_rate(J, g) = (J^2 + g^2) / g
kick_angle(J, g) = atan(g, J)

"Single-qubit superoperator action L_i(rho) for 2x2 rho."
function site_generator(m::KickModel, i::Int, rho::AbstractMatrix)
    H = m.field[1, i] * PAULI[2] + m.field[2, i] * PAULI[3] + m.field[3, i] * PAULI[4]
    lower = (PAULI[2] + im * PAULI[3]) / 2
    out = -im * (H * rho - rho * H)
    out += m.kappa[i] * (lower * rho * lower' - (lower' * lower * rho + rho * lower' * lower) / 2)
    out += m.dephase[i] * (PAULI[4] * rho * PAULI[4] - rho)
    return out
end

"4x4 real PTM generator: d/dt v = M v with v_a = Tr(rho s_a)."
function site_ptm_generator(m::KickModel, i::Int)
    M = zeros(4, 4)
    for a = 1:4, b = 1:4
        M[a, b] = real(tr(PAULI[a] * site_generator(m, i, PAULI[b]))) / 2
    end
    return M
end

"chi coefficients of a single-qubit superoperator: L(rho) = sum chi[p,q] s_p rho s_q."
function site_chi(m::KickModel, i::Int)
    # vec(P rho Q) = (transpose(Q) kron P) vec(rho)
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

"16x16 real PTM of the kick U = exp(-i theta P_e): v' = K v, index 4*a_i + a_j (0-based)."
function kick_ptm(pi::Int, pj::Int, theta::Float64)
    P = kron(PAULI[pi+1], PAULI[pj+1])
    U = cos(theta) * I(4) - im * sin(theta) * P
    K = zeros(16, 16)
    for a = 0:15, b = 0:15
        A = kron(PAULI[a÷4+1], PAULI[a%4+1])
        B = kron(PAULI[b÷4+1], PAULI[b%4+1])
        K[a+1, b+1] = real(tr(A * U * B * U')) / 4
    end
    return K
end

# truth: chi2[(i,j)] is a 16x16 complex array indexed [pq_i+1, pq_j+1] with pq = 4p+q; chi1[i][pq+1]
function true_chi(m::KickModel)
    chi1 = [zeros(ComplexF64, 16) for _ = 1:m.n]
    chi2 = Dict{Tuple{Int,Int},Matrix{ComplexF64}}()
    for i = 1:m.n
        c = site_chi(m, i)
        for p = 0:3, q = 0:3
            (p, q) == (0, 0) && continue
            chi1[i][4p+q+1] = c[p+1, q+1]
        end
    end
    for (e, (i, j)) in enumerate(m.edges)
        (pi, pj) = m.epauli[e]
        c = get!(chi2, (i, j)) do
            zeros(ComplexF64, 16, 16)
        end
        c[4pi+1, 4pj+1] += -im * m.J[e]          # (P_e, I)
        c[pi+1, pj+1] += im * m.J[e]             # (I, P_e)
        c[5pi+1, 5pj+1] += m.gamma[e]            # (P_e, P_e)
    end
    return chi1, chi2
end

# ------------------------------------------------------------------ sampler
struct Sampler
    m::KickModel
    M::Vector{Matrix{Float64}}
    eig::Vector{Tuple{Matrix{ComplexF64},Vector{ComplexF64},Matrix{ComplexF64}}}
    K::Vector{Matrix{Float64}}
    Gamma::Vector{Float64}
end

function Sampler(m::KickModel)
    M = [site_ptm_generator(m, i) for i = 1:m.n]
    eig = map(M) do Mi
        F = eigen(Mi)
        (ComplexF64.(F.vectors), ComplexF64.(F.values), inv(ComplexF64.(F.vectors)))
    end
    K = [kick_ptm(m.epauli[e]..., kick_angle(m.J[e], m.gamma[e])) for e in eachindex(m.edges)]
    Gamma = [kick_rate(m.J[e], m.gamma[e]) for e in eachindex(m.edges)]
    return Sampler(m, M, eig, K, Gamma)
end

function site_channel!(R::Matrix{Float64}, s::Sampler, i::Int, tau::Float64)
    V, lam, Vinv = s.eig[i]
    @inbounds for a = 1:4, b = 1:4
        acc = 0.0 + 0.0im
        for c = 1:4
            acc += V[a, c] * exp(tau * lam[c]) * Vinv[c, b]
        end
        R[a, b] = real(acc)
    end
    return R
end

# symbol z = a*12 + sbit*6 + c*2 + obit   (a,c in 0..2 = X,Y,Z ; sign = 1 - 2 bit)
@inline symbol(a, sbit, c, obit) = UInt8(a * 12 + sbit * 6 + c * 2 + obit)

mutable struct Workspace
    v::Vector{Float64}
    tmp::Vector{Float64}
    R::Matrix{Float64}
    probs::Vector{Float64}
    parent::Vector{Int}
    kicked::Vector{Int}
    ktime::Vector{Float64}
    kedge::Vector{Int}
    a::Vector{Int8}
    sb::Vector{Int8}
    c::Vector{Int8}
    done::Vector{Bool}
    maxcluster::Int
    nclusters::Int
end
Workspace(n) = Workspace(
    zeros(4^8),
    zeros(4^8),
    zeros(4, 4),
    zeros(2^8),
    collect(1:n),
    Int[],
    Float64[],
    Int[],
    zeros(Int8, n),
    zeros(Int8, n),
    zeros(Int8, n),
    falses(n),
    0,
    0,
)

function apply1!(v, m::Int, q::Int, R)
    stride = 4^(q - 1)
    block = 4 * stride
    @inbounds for base = 0:block:(4^m-1), off = 0:(stride-1)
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

"K indexed by 4*a_first + a_second where first/second are the model edge endpoints (i<j)."
function apply2!(v, tmp, m::Int, qfirst::Int, qsecond::Int, K)
    s1 = 4^(qfirst - 1)
    s2 = 4^(qsecond - 1)
    N = 4^m
    @inbounds for idx = 0:(N-1)
        a1 = (idx ÷ s1) % 4
        a2 = (idx ÷ s2) % 4
        base = idx - a1 * s1 - a2 * s2
        acc = 0.0
        row = 4a1 + a2 + 1
        for b1 = 0:3, b2 = 0:3
            acc += K[row, 4b1+b2+1] * v[base+b1*s1+b2*s2+1]
        end
        tmp[idx+1] = acc
    end
    copyto!(v, 1, tmp, 1, N)
end


# ---- exact pure-state path for large clusters: Kraus-unravelled single-qubit channels + unitary kicks
const SV_THRESHOLD = Ref(6)      # clusters with more qubits than this use the statevector path

"Kraus operators (2x2) of the single-qubit channel with PTM R."
function kraus_from_ptm(R::Matrix{Float64})
    C = zeros(ComplexF64, 4, 4)
    for i = 1:2, j = 1:2
        LE = zeros(ComplexF64, 2, 2)
        for b = 1:4
            coef = PAULI[b][j, i] / 2
            coef == 0 && continue
            for a = 1:4
                LE .+= coef * R[a, b] .* PAULI[a]
            end
        end
        E = zeros(ComplexF64, 2, 2)
        E[i, j] = 1
        C .+= kron(E, LE)
    end
    F = eigen(Hermitian((C + C') / 2))
    ops = Matrix{ComplexF64}[]
    for k = 1:4
        F.values[k] > 1e-13 || continue
        push!(ops, sqrt(F.values[k]) .* reshape(F.vectors[:, k], 2, 2))
    end
    return ops
end

function apply_1q!(psi::Vector{ComplexF64}, q::Int, G::AbstractMatrix)
    st = 1 << (q - 1)
    @inbounds for base = 0:(2st):(length(psi)-1), off = 0:(st-1)
        i0 = base + off + 1
        i1 = i0 + st
        x0 = psi[i0]
        x1 = psi[i1]
        psi[i0] = G[1, 1] * x0 + G[1, 2] * x1
        psi[i1] = G[2, 1] * x0 + G[2, 2] * x1
    end
end

"Apply a 4x4 matrix indexed by 2*b_first + b_second."
function apply_2q!(psi::Vector{ComplexF64}, qf::Int, qs::Int, G::AbstractMatrix)
    sf = 1 << (qf - 1)
    ss = 1 << (qs - 1)
    @inbounds for idx = 0:(length(psi)-1)
        (idx & sf == 0 && idx & ss == 0) || continue
        i00 = idx + 1
        i01 = idx + ss + 1
        i10 = idx + sf + 1
        i11 = idx + sf + ss + 1
        x = (psi[i00], psi[i01], psi[i10], psi[i11])
        psi[i00] = G[1, 1] * x[1] + G[1, 2] * x[2] + G[1, 3] * x[3] + G[1, 4] * x[4]
        psi[i01] = G[2, 1] * x[1] + G[2, 2] * x[2] + G[2, 3] * x[3] + G[2, 4] * x[4]
        psi[i10] = G[3, 1] * x[1] + G[3, 2] * x[2] + G[3, 3] * x[3] + G[3, 4] * x[4]
        psi[i11] = G[4, 1] * x[1] + G[4, 2] * x[2] + G[4, 3] * x[3] + G[4, 4] * x[4]
    end
end

function channel_sv!(psi, q, s::Sampler, site, tau, rng, R)
    tau <= 0 && return
    site_channel!(R, s, site, tau)
    ops = kraus_from_ptm(R)
    # reduced density matrix of qubit q
    st = 1 << (q - 1)
    r00 = 0.0
    r11 = 0.0
    r01 = 0.0 + 0.0im
    @inbounds for base = 0:(2st):(length(psi)-1), off = 0:(st-1)
        x0 = psi[base+off+1]
        x1 = psi[base+off+st+1]
        r00 += abs2(x0)
        r11 += abs2(x1)
        r01 += x0 * conj(x1)
    end
    rho = ComplexF64[r00 r01; conj(r01) r11]
    probs = [real(tr(K' * K * rho)) for K in ops]
    u = rand(rng) * sum(probs)
    k = 1
    cum = probs[1]
    while cum < u && k < length(ops)
        k += 1
        cum += probs[k]
    end
    apply_1q!(psi, q, ops[k])
    psi ./= norm(psi)
end

const EIGSTATE = (ComplexF64[1, 1] / sqrt(2), ComplexF64[1, im] / sqrt(2), ComplexF64[1, 0])
const EIGSTATE_M = (ComplexF64[1, -1] / sqrt(2), ComplexF64[1, -im] / sqrt(2), ComplexF64[0, 1])
const MEAS =
    (ComplexF64[1 1; 1 -1] / sqrt(2), ComplexF64[1 -im; 1 im] / sqrt(2), ComplexF64[1 0; 0 1])

"Returns the outcome bits (bit q-1 = 1 means outcome -1) of an exact trajectory for one kicked cluster."
function cluster_sv(
    s::Sampler,
    members::Vector{Int},
    a,
    sb,
    c,
    kedge,
    ktime,
    order,
    parent,
    root,
    t,
    rng,
    R,
)
    m = s.m
    mm = length(members)
    psi = ones(ComplexF64, 1)
    for q = mm:-1:1                      # qubit 1 = least significant bit
        site = members[q]
        psi = kron(psi, sb[site] == 0 ? EIGSTATE[a[site]+1] : EIGSTATE_M[a[site]+1])
    end
    last = zeros(mm)
    for pos in order
        e = kedge[pos]
        (i, j) = m.edges[e]
        findroot(parent, i) == root || continue
        u = ktime[pos]
        qi = findfirst(==(i), members)
        qj = findfirst(==(j), members)
        channel_sv!(psi, qi, s, i, u - last[qi], rng, R)
        last[qi] = u
        channel_sv!(psi, qj, s, j, u - last[qj], rng, R)
        last[qj] = u
        th = kick_angle(m.J[e], m.gamma[e])
        G = cos(th) * I(4) - im * sin(th) * kron(PAULI[m.epauli[e][1]+1], PAULI[m.epauli[e][2]+1])
        apply_2q!(psi, qi, qj, G)
    end
    for q = 1:mm
        channel_sv!(psi, q, s, members[q], t - last[q], rng, R)
        apply_1q!(psi, q, MEAS[c[members[q]]+1])
    end
    u = rand(rng)
    cum = 0.0
    chosen = length(psi) - 1
    @inbounds for idx = 0:(length(psi)-1)
        cum += abs2(psi[idx+1])
        if u < cum
            chosen = idx
            break
        end
    end
    return chosen
end

findroot(p, x) = (while p[x] != x
    x = p[x]
end; x)

"Sample one shot at evolution time t; writes symbols into out[1:n]. ptab[a+1,sb+1,c+1,i] = P(o=+1) without kicks."
function sample_shot!(
    out::AbstractVector{UInt8},
    s::Sampler,
    t::Float64,
    pkick::Vector{Float64},
    ptab::Array{Float64,4},
    rng::AbstractRNG,
    w::Workspace,
)
    m = s.m
    n = m.n
    @inbounds for i = 1:n
        w.a[i] = rand(rng, 0:2)
        w.sb[i] = rand(rng, 0:1)
        w.c[i] = rand(rng, 0:2)
        w.done[i] = false
    end
    empty!(w.ktime)
    empty!(w.kedge)
    @inbounds for e in eachindex(m.edges)
        if rand(rng) < pkick[e]
            # Poisson(Gamma t) conditioned on >= 1
            lam = s.Gamma[e] * t
            u = rand(rng) * (1 - exp(-lam))
            k = 1
            p = lam * exp(-lam)
            cum = p
            while cum < u
                k += 1
                p *= lam / k
                cum += p
            end
            for _ = 1:k
                push!(w.ktime, rand(rng) * t)
                push!(w.kedge, e)
            end
        end
    end
    if !isempty(w.kedge)
        # union-find over kicked edges
        @inbounds for e in w.kedge
            (i, j) = m.edges[e]
            w.parent[i] = i
            w.parent[j] = j
        end
        @inbounds for e in w.kedge
            (i, j) = m.edges[e]
            ri = findroot(w.parent, i)
            rj = findroot(w.parent, j)
            ri != rj && (w.parent[ri] = rj)
        end
        order = sortperm(w.ktime)
        @inbounds for e0 in w.kedge
            root = findroot(w.parent, m.edges[e0][1])
            w.done[root] && continue
            # collect cluster members
            empty!(w.kicked)
            for e in w.kedge
                (i, j) = m.edges[e]
                if findroot(w.parent, i) == root
                    i in w.kicked || push!(w.kicked, i)
                    j in w.kicked || push!(w.kicked, j)
                end
            end
            mm = length(w.kicked)
            w.maxcluster = max(w.maxcluster, mm)
            w.nclusters += 1
            if mm > SV_THRESHOLD[]
                mm <= 26 || error("cluster of size $mm exceeds statevector workspace")
                chosen = cluster_sv(
                    s,
                    w.kicked,
                    w.a,
                    w.sb,
                    w.c,
                    w.kedge,
                    w.ktime,
                    order,
                    w.parent,
                    root,
                    t,
                    rng,
                    w.R,
                )
                for q = 1:mm
                    site = w.kicked[q]
                    out[site] = symbol(w.a[site], w.sb[site], w.c[site], (chosen >> (q - 1)) & 1)
                    w.done[site] = true
                end
                continue
            end
            N = 4^mm
            v = w.v
            # product initial state
            fill!(view(v, 1:N), 0.0)
            for idx = 0:(N-1)
                val = 1.0
                for q = 1:mm
                    d = (idx ÷ 4^(q - 1)) % 4
                    site = w.kicked[q]
                    if d == 0
                    elseif d == w.a[site] + 1
                        val *= (1 - 2 * w.sb[site])
                    else
                        val = 0.0
                        break
                    end
                end
                v[idx+1] = val
            end
            last = zeros(mm)
            for pos in order
                e = w.kedge[pos]
                (i, j) = m.edges[e]
                findroot(w.parent, i) == root || continue
                u = w.ktime[pos]
                qi = findfirst(==(i), w.kicked)
                qj = findfirst(==(j), w.kicked)
                site_channel!(w.R, s, i, u - last[qi])
                apply1!(v, mm, qi, w.R)
                last[qi] = u
                site_channel!(w.R, s, j, u - last[qj])
                apply1!(v, mm, qj, w.R)
                last[qj] = u
                apply2!(v, w.tmp, mm, qi, qj, s.K[e])
            end
            for q = 1:mm
                site_channel!(w.R, s, w.kicked[q], t - last[q])
                apply1!(v, mm, q, w.R)
            end
            # outcome distribution in the chosen bases
            nout = 2^mm
            r = rand(rng)
            cum = 0.0
            chosen = nout - 1
            for o = 0:(nout-1)
                pr = 0.0
                for sub = 0:(nout-1)
                    idx = 0
                    sgn = 1.0
                    for q = 1:mm
                        if (sub >> (q - 1)) & 1 == 1
                            idx += (w.c[w.kicked[q]] + 1) * 4^(q - 1)
                            ((o >> (q - 1)) & 1 == 1) && (sgn = -sgn)
                        end
                    end
                    pr += sgn * v[idx+1]
                end
                cum += pr / nout
                if r < cum
                    chosen = o
                    break
                end
            end
            for q = 1:mm
                site = w.kicked[q]
                out[site] = symbol(w.a[site], w.sb[site], w.c[site], (chosen >> (q - 1)) & 1)
                w.done[site] = true
            end
            w.done[root] = true
        end
        # roots flagged done may not be cluster members flagged individually; handled above
    end
    @inbounds for i = 1:n
        w.done[i] && continue
        obit = rand(rng) < ptab[w.a[i]+1, w.sb[i]+1, w.c[i]+1, i] ? 0 : 1
        out[i] = symbol(w.a[i], w.sb[i], w.c[i], obit)
    end
    return out
end

function node_tables(s::Sampler, t::Float64)
    n = s.m.n
    ptab = zeros(3, 2, 3, n)
    R = zeros(4, 4)
    for i = 1:n
        site_channel!(R, s, i, t)
        for a = 0:2, sb = 0:1, c = 0:2
            ptab[a+1, sb+1, c+1, i] = (1 + R[c+2, 1] + (1 - 2sb) * R[c+2, a+2]) / 2
        end
    end
    pkick = [1 - exp(-g * t) for g in s.Gamma]
    return ptab, pkick
end

"Z[shot, site] symbols for `shots` shots at time t (threaded)."
function sample_shots(s::Sampler, t::Float64, shots::Int; seed::Integer = 1)
    n = s.m.n
    Z = Matrix{UInt8}(undef, shots, n)
    ptab, pkick = node_tables(s, t)
    nt = Threads.nthreads()
    stats = zeros(Int, 2, nt)
    Threads.@threads for chunk = 1:nt
        rng = Xoshiro(hash((seed, chunk, t)))
        w = Workspace(n)
        buf = Vector{UInt8}(undef, n)
        lo = (chunk - 1) * shots ÷ nt + 1
        hi = chunk * shots ÷ nt
        for shot = lo:hi
            sample_shot!(buf, s, t, pkick, ptab, rng, w)
            @inbounds for i = 1:n
                Z[shot, i] = buf[i]
            end
        end
        stats[1, chunk] = w.maxcluster
        stats[2, chunk] = w.nclusters
    end
    return Z, maximum(stats[1, :]), sum(stats[2, :])
end

# ------------------------------------------------------------------ estimator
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
    # Fierz: chi[pq] = (1/8) sum_ab T1[a,q,b,p] L[ab]
    Wf = zeros(ComplexF64, 16, 16)
    for p = 0:3, q = 0:3, a = 0:3, b = 0:3
        Wf[4p+q+1, 4a+b+1] = T1[a+1, q+1, b+1, p+1] / 8
    end
    return Phi, Phiid, Wf
end

struct Estimate
    n::Int
    y1::Matrix{ComplexF64}        # 16 x n   local sums for single-site supports
    v1::Matrix{Float64}           # variances
    y2::Array{ComplexF64,3}       # 16 x 16 x npairs
    v2::Array{Float64,3}
    pairs::Vector{Tuple{Int,Int}}
end

pair_index(n, i, j) = (i - 1) * n - i * (i + 1) ÷ 2 + j   # i<j, 1-based

"""
Accumulate local sums y from symbol matrices. `data` is a vector of (Z, weight) with one entry per time node;
the derivative estimate is sum_node weight * (f_node - delta). `control` toggles the identity control variate.
"""
function estimate_local_sums(
    data::Vector{<:Tuple{Matrix{UInt8},Float64}},
    n::Int;
    control::Bool = true,
)
    Phi, Phiid, Wf = shadow_tables()
    Th = Wf * Phi
    Thid = Wf * Phiid
    control || (Thid .= 0)
    A1 = abs2.(Th)
    A2 = Th .* conj.(Thid)
    A3 = abs2.(Thid)
    pairs = [(i, j) for i = 1:n for j = (i+1):n]
    np = length(pairs)
    y2 = zeros(ComplexF64, 16, 16, np)
    v2 = zeros(16, 16, np)
    y1 = zeros(ComplexF64, 16, n)
    v1 = zeros(16, n)
    for (Z, wgt) in data
        S = size(Z, 1)
        # single-site
        for i = 1:n
            h = zeros(36)
            @inbounds for s = 1:S
                h[Z[s, i]+1] += 1
            end
            h ./= S
            mean = (Th - Thid) * h
            m2 = abs2.(Th - Thid) * h
            y1[:, i] .+= wgt .* mean
            v1[:, i] .+= wgt^2 .* (m2 .- abs2.(mean)) ./ S
        end
        Threads.@threads for pidx = 1:np
            (i, j) = pairs[pidx]
            H = zeros(Int32, 36, 36)
            zi = view(Z, :, i)
            zj = view(Z, :, j)
            @inbounds for s = 1:S
                H[zi[s]+1, zj[s]+1] += Int32(1)
            end
            Hf = H ./ S
            mean = Th * Hf * transpose(Th) - Thid * Hf * transpose(Thid)
            m2 =
                A1 * Hf * transpose(A1) - 2 .* real.(A2 * Hf * transpose(A2)) +
                A3 * Hf * transpose(A3)
            @views y2[:, :, pidx] .+= wgt .* mean
            @views v2[:, :, pidx] .+= wgt^2 .* (real.(m2) .- abs2.(mean)) ./ S
        end
    end
    return Estimate(n, y1, v1, y2, v2, pairs)
end

"Weights of the least-squares degree-d fit through the known intercept; returns w with slope = sum w_i (f_i - delta)."
function slope_weights(times::Vector{Float64}, shots::Vector{Int}, degree::Int)
    V = [t^j for t in times, j = 1:degree]
    Wd = Diagonal(Float64.(shots))
    G = (V' * Wd * V) \ (V' * Wd)
    return vec(G[1, :])
end

"Threshold-before-inversion (thr2/thr1 = absolute thresholds per coordinate) followed by Z^{-1}; `nothing` = no threshold."
function invert(est::Estimate; z::Union{Nothing,Float64} = nothing, uniform::Bool = false)
    n = est.n
    y2 = copy(est.y2)
    y1 = copy(est.y1)
    keep2 = trues(size(y2))
    keep1 = trues(size(y1))
    if z !== nothing
        se2 = sqrt.(max.(est.v2, 0))
        se1 = sqrt.(max.(est.v1, 0))
        if uniform
            smax = max(maximum(se2), maximum(se1))
            se2 .= smax
            se1 .= smax
        end
        keep2 .= abs.(y2) .> 2z .* se2
        keep1 .= abs.(y1) .> 2z .* se1
        y2[.!keep2] .= 0
        y1[.!keep1] .= 0
    end
    # exclude non-candidates: pair coordinates need pq_i != 0 and pq_j != 0; site coordinates pq != 0
    y2[1, :, :] .= 0
    y2[:, 1, :] .= 0
    y1[1, :] .= 0
    chi2 = y2
    chi1 = copy(y1)
    for (pidx, (i, j)) in enumerate(est.pairs)
        for a = 1:3
            @views chi1[:, i] .-= y2[:, 5a+1, pidx]
            @views chi1[:, j] .-= y2[5a+1, :, pidx]
        end
    end
    chi1[1, :] .= 0
    return chi1, chi2
end

function errors(est::Estimate, chi1, chi2, t1, t2)
    n = est.n
    site = zeros(n)
    emax = 0.0
    fp = 0
    fn = 0
    tp = 0
    for i = 1:n, pq = 2:16
        d = abs(chi1[pq, i] - t1[i][pq])
        site[i] += d
        emax = max(emax, d)
        truth = abs(t1[i][pq]) > 1e-12
        got = abs(chi1[pq, i]) > 0
        tp += truth & got
        fp += (!truth) & got
        fn += truth & (!got)
    end
    for (pidx, (i, j)) in enumerate(est.pairs)
        tr2 = get(t2, (i, j), nothing)
        for b = 2:16, a = 2:16
            tv = tr2 === nothing ? 0.0im : tr2[a, b]
            d = abs(chi2[a, b, pidx] - tv)
            site[i] += d
            site[j] += d
            emax = max(emax, d)
            truth = abs(tv) > 1e-12
            got = abs(chi2[a, b, pidx]) > 0
            tp += truth & got
            fp += (!truth) & got
            fn += truth & (!got)
        end
    end
    return (linf = emax, loc1 = maximum(site), tp = tp, fp = fp, fn = fn)
end

# ------------------------------------------------------------------ model builders
function grid_edges(Lx, Ly)
    idx(x, y) = (y - 1) * Lx + x
    e = Tuple{Int,Int}[]
    for y = 1:Ly, x = 1:Lx
        x < Lx && push!(e, (idx(x, y), idx(x + 1, y)))
        y < Ly && push!(e, (idx(x, y), idx(x, y + 1)))
    end
    return e
end

function tfim_model(
    edges,
    n;
    rng = Xoshiro(7),
    field = (0.192, 0.288),
    J = (0.2635, 0.3565),
    gamma = (0.144, 0.216),
    kappa = (0.32, 0.48),
)
    u(r) = r[1] + (r[2] - r[1]) * rand(rng)
    f = zeros(3, n)
    for i = 1:n
        f[1, i] = u(field)
    end
    KickModel(
        n,
        edges,
        fill((3, 3), length(edges)),
        [u(J) for _ in edges],
        [u(gamma) for _ in edges],
        f,
        [u(kappa) for _ = 1:n],
        zeros(n),
    )
end
