# Design study: exact bias and exact single-shot variance of every
# local sum of the estimator, for windows T and fit degrees one to three, on small
# instances of both model families.
#
# e^{tL} is propagated exactly in the normalized Pauli basis (sparse real generator,
# 4^n x 4^n, Taylor steps of length h = 0.002 truncated far below 1e-15) for every
# input Pauli of weight <= 2; the pair PTMs D[4a_i+b_i+1, 4a_j+b_j+1] are read off on
# a time grid. Checked against the dense e^{tL} (`Scale.dense_liouvillian`) on small
# instances before use. Then, for each design, the exact symbol distributions go
# through the estimator's own histogram maps (`exact_pair_histogram`,
# `pair_moments!`, `slope_weights`), which gives the exact mean and single-shot
# variance of every pair and single-site local sum.
#
# Usage: julia --project=. -t auto scripts/numerics/design_study.jl [--out TSV] [--summary JSON] [--quick]

using LearningLindbladian
using LinearAlgebra
using SparseArrays
using Printf
using Random

const S = LearningLindbladian.Scale

# ------------------------------------------------------------------ instances

_u(rng, r) = r[1] + (r[2] - r[1]) * rand(rng)

"coef_grid family on an open Lx x Ly grid, same draw order as `coef_grid_model`; `top` puts every parameter at the upper end of its range."
function grid_instance(Lx, Ly; seed, top = false)
    rng = Xoshiro(seed)
    n = Lx * Ly
    edges = S.grid_edges(Lx, Ly)
    pick(r) = top ? r[2] : _u(rng, r)
    field = zeros(3, n)
    for i = 1:n
        field[1, i] = pick((0.192, 0.288))
    end
    J = [pick((0.2635, 0.3565)) for _ in edges]
    gamma = [pick((0.144, 0.216)) for _ in edges]
    kappa = [pick((0.32, 0.48)) for _ = 1:n]
    return S.KickLindbladian(
        n,
        edges,
        fill((3, 3), length(edges)),
        J,
        gamma,
        field,
        kappa,
        zeros(n),
    )
end

"struct_rr3 instance; `top` keeps the graph, signs and axes but sets every magnitude to the upper end of its range."
function rr3_instance(n; seed, top = false)
    m = S.struct_rr3_model(n; seed)
    top || return m
    J = 0.3 .* sign.(m.J)
    field = 0.3 .* sign.(m.field)
    return S.KickLindbladian(
        n,
        m.edges,
        m.epauli,
        J,
        fill(0.3, length(m.edges)),
        field,
        fill(1.2, n),
        zeros(n),
    )
end

# ------------------------------------------------------------------ Pauli-basis propagator

"16 x 16 normalized PTM generator of edge e (as in `term_norms`)."
function edge_ptm_generator(m, e)
    (pi, pj) = m.epauli[e]
    P = kron(S.PAULI[pi+1], S.PAULI[pj+1])
    M = zeros(16, 16)
    for a = 0:15, b = 0:15
        A = kron(S.PAULI[a÷4+1], S.PAULI[a%4+1])
        B = kron(S.PAULI[b÷4+1], S.PAULI[b%4+1])
        LB = -im * m.J[e] * (P * B - B * P) + m.gamma[e] * (P * B * P - B)
        M[a+1, b+1] = real(tr(A * LB)) / 4
    end
    return M
end

digit(s, q) = (s >> (2(q - 1))) & 3                     # Pauli code of site q in string s (0-based)
setdigit(s, q, a) = (s & ~(3 << (2(q - 1)))) | (a << (2(q - 1)))

"Transpose of the Pauli-basis generator, G^T (CSC; column r holds G[r, :])."
function pauli_generator_T(m)
    n = m.n
    N = 4^n
    Is = Int[]
    Js = Int[]
    Vs = Float64[]
    for i = 1:n
        M = S.site_ptm_generator(m, i)
        for s = 0:(N-1)
            b = digit(s, i)
            for a = 0:3
                v = M[a+1, b+1]
                abs(v) > 1e-15 || continue
                push!(Is, s + 1)
                push!(Js, setdigit(s, i, a) + 1)
                push!(Vs, v)
            end
        end
    end
    for (e, (i, j)) in enumerate(m.edges)
        M = edge_ptm_generator(m, e)
        for s = 0:(N-1)
            b = 4digit(s, i) + digit(s, j)
            for a = 0:15
                v = M[a+1, b+1]
                abs(v) > 1e-15 || continue
                push!(Is, s + 1)
                push!(Js, setdigit(setdigit(s, i, a ÷ 4), j, a % 4) + 1)
                push!(Vs, v)
            end
        end
    end
    return sparse(Is, Js, Vs, N, N)
end

"Y = X * St (threaded over columns of St)."
function spmul!(Y::Matrix{Float64}, X::Matrix{Float64}, St::SparseMatrixCSC{Float64,Int})
    rv = rowvals(St)
    nz = nonzeros(St)
    nin = size(X, 1)
    Threads.@threads :static for r = 1:size(St, 2)
        @inbounds begin
            for k = 1:nin
                Y[k, r] = 0.0
            end
            for q in nzrange(St, r)
                c = rv[q]
                v = nz[q]
                @simd for k = 1:nin
                    Y[k, r] += v * X[k, c]
                end
            end
        end
    end
    return Y
end

"Low-weight input strings: identity, every single-site Pauli, every two-site Pauli."
function low_weight_strings(n)
    strs = [0]
    for i = 1:n, a = 1:3
        push!(strs, setdigit(0, i, a))
    end
    for i = 1:n, j = (i+1):n, a = 1:3, b = 1:3
        push!(strs, setdigit(setdigit(0, i, a), j, b))
    end
    return strs
end

"""
    pair_ptm_traces(m, nsteps; h) -> D

`D[k][p]` = exact pair PTM of `e^{t_k L}` at `t_k = k h` (k = 0..nsteps) for pair `p`
in `Scale.pair_list` order.
"""
function pair_ptm_traces(m, nsteps; h = 0.002)
    n = m.n
    St = pauli_generator_T(m)
    strs = low_weight_strings(n)
    row = Dict(s => k for (k, s) in enumerate(strs))
    nin = length(strs)
    N = 4^n
    theta = h * max(opnorm(St, 1), opnorm(St, Inf))
    K = 1
    while theta^(K + 1) / factorial(big(K + 1)) * exp(theta) > 1e-16
        K += 1
    end
    @printf(
        "  n=%d: %d strings, nnz %d, %d inputs, h ||G|| = %.3f, Taylor order %d\n",
        n,
        N,
        nnz(St),
        nin,
        theta,
        K
    )
    X = zeros(nin, N)
    for (k, s) in enumerate(strs)
        X[k, s+1] = 1.0
    end
    acc = similar(X)
    term = similar(X)
    tmp = similar(X)
    pi, pj = S.pair_list(n)
    function readout(X)
        map(eachindex(pi)) do p
            i = pi[p]
            j = pj[p]
            D = zeros(16, 16)
            for bi = 0:3, bj = 0:3
                kin = row[setdigit(setdigit(0, i, bi), j, bj)]
                for ai = 0:3, aj = 0:3
                    D[4ai+bi+1, 4aj+bj+1] = X[kin, setdigit(setdigit(0, i, ai), j, aj)+1]
                end
            end
            D
        end
    end
    out = [readout(X)]
    t0 = time()
    for step = 1:nsteps
        copyto!(acc, X)
        copyto!(term, X)
        for k = 1:K
            spmul!(tmp, term, St)
            tmp .*= h / k
            acc .+= tmp
            term, tmp = tmp, term
        end
        X, acc = acc, X
        push!(out, readout(X))
        if step % 50 == 0
            @printf("    step %d / %d, %.0f s\n", step, nsteps, time() - t0)
            flush(stdout)
        end
    end
    return out
end

# ------------------------------------------------------------------ exact design evaluation

const DESIGNS = Dict(
    1 => ([1.0], [1.0]),
    2 => ([0.4, 1.0], [0.8, 0.2]),
    3 => ([0.2, 0.6, 1.0], [0.6, 0.3, 0.1]),
)

"""
Exact bias and single-shot sd of every candidate local sum for one design. Returns a
NamedTuple with maxima over pair and single-site local sums (sd = sqrt(N) x s.e.).
"""
function evaluate_design(D, m, T, degree; h = 0.002, tables = S.EstimatorTables())
    fr_nodes, frac = DESIGNS[degree]
    idx = [round(Int, T * x / h) for x in fr_nodes]
    all(k -> abs(k * h - T * fr_nodes[findfirst(==(k), idx)]) < 1e-9, idx) ||
        error("node off the time grid")
    times = idx .* h
    w = S.slope_weights(times, frac, degree)
    n = m.n
    truth = S.true_chi(m)
    y1t = S.true_local_sums(truth)
    pi, pj = S.pair_list(n)
    b = S.MomentBuffers()
    y1 = zeros(ComplexF64, 16, n)
    v1 = zeros(16, n)
    seen = falses(n)
    bias2 = 0.0
    sd2max = 0.0
    sd2acc = 0.0
    cnt = 0
    for p in eachindex(pi)
        i = pi[p]
        j = pj[p]
        Y = zeros(ComplexF64, 16, 16)
        V = zeros(16, 16)
        newi = !seen[i]
        newj = !seen[j]
        for (k, ti) in enumerate(idx)
            b.Hm .= S.exact_pair_histogram(D[ti+1][p])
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
            sd2acc += V[r, c]
            cnt += 1
        end
    end
    bias1 = 0.0
    sd1max = 0.0
    for i = 1:n, r = 2:16
        bias1 = max(bias1, abs(y1[r, i] - y1t[r, i]))
        sd1max = max(sd1max, v1[r, i])
    end
    return (;
        times,
        frac,
        bias_pair = bias2,
        bias_site = bias1,
        bias = max(bias1, bias2),
        sd_pair_max = sqrt(sd2max),
        sd_pair_rms = sqrt(sd2acc / cnt),
        sd_site_max = sqrt(sd1max),
        sum_abs_w = sum(abs, w),
    )
end

# ------------------------------------------------------------------ validation against the dense e^{tL}

function validate_against_dense(m, D; h = 0.002, steps = (25, 100, 250))
    Ld = S.dense_liouvillian(m)
    pi, pj = S.pair_list(m.n)
    err = 0.0
    for k in steps
        k < length(D) || continue
        E = exp(k * h * Ld)
        for p in eachindex(pi)
            err = max(err, maximum(abs.(S.exact_pair_ptm(E, m.n, pi[p], pj[p]) .- D[k+1][p])))
        end
    end
    return err
end

# ------------------------------------------------------------------ main

function main(args)
    out = "reproducibility/data/numerics/design_bias_variance.tsv"
    quick = "--quick" in args
    k = findfirst(==("--out"), args)
    k === nothing || (out = args[k+1])
    BLAS.set_num_threads(1)
    h = 0.002
    Tmax = 0.5
    nsteps = round(Int, Tmax / h)
    instances = Any[
        ("coef_grid", "grid2x3_s7", () -> grid_instance(3, 2; seed = 7)),
        ("coef_grid", "grid3x3_s7", () -> grid_instance(3, 3; seed = 7)),
        ("coef_grid", "grid3x3_top", () -> grid_instance(3, 3; seed = 7, top = true)),
        ("struct_rr3", "rr3n6_s1", () -> rr3_instance(6; seed = 1)),
        ("struct_rr3", "rr3n8_s1", () -> rr3_instance(8; seed = 1)),
        ("struct_rr3", "rr3n8_s2", () -> rr3_instance(8; seed = 2)),
        ("struct_rr3", "rr3n8_top", () -> rr3_instance(8; seed = 1, top = true)),
    ]
    quick && (instances = instances[[1, 4]])
    # validation of the propagator against the dense e^{tL}
    for (name, mk) in (
        ("grid2x2_s3", () -> grid_instance(2, 2; seed = 3)),
        ("rr3n4_s5", () -> rr3_instance(4; seed = 5)),
        ("grid2x3_s7", () -> grid_instance(3, 2; seed = 7)),
    )
        m = mk()
        Dv = pair_ptm_traces(m, nsteps; h)
        @printf(
            "validation %s: max |D_sparse - D_dense| = %.2e\n",
            name,
            validate_against_dense(m, Dv; h)
        )
        flush(stdout)
    end
    Ts = round.(collect(0.02:0.01:Tmax); digits = 2)
    rows = String[]
    header = join(
        [
            "model",
            "instance",
            "n",
            "edges",
            "alpha_bound",
            "T_proven",
            "T",
            "degree",
            "nodes",
            "fractions",
            "max_bias",
            "max_bias_pair",
            "max_bias_site",
            "sd_pair_max",
            "sd_pair_rms",
            "sd_site_max",
            "sum_abs_w",
        ],
        '\t',
    )
    for (model, name, mk) in instances
        m = mk()
        alpha = S.alpha_bound(m)
        @printf(
            "instance %s (%s): n=%d, %d edges, alpha %.3f, proven window %.4f\n",
            name,
            model,
            m.n,
            length(m.edges),
            alpha,
            1 / (8alpha)
        )
        flush(stdout)
        t0 = time()
        D = pair_ptm_traces(m, nsteps; h)
        @printf("  traces in %.0f s\n", time() - t0)
        for T in Ts, degree = 1:3
            r = evaluate_design(D, m, T, degree; h)
            push!(
                rows,
                join(
                    [
                        model,
                        name,
                        string(m.n),
                        string(length(m.edges)),
                        @sprintf("%.6f", alpha),
                        @sprintf("%.6f", 1 / (8alpha)),
                        @sprintf("%.2f", T),
                        string(degree),
                        join(r.times, ","),
                        join(r.frac, ","),
                        repr(r.bias),
                        repr(r.bias_pair),
                        repr(r.bias_site),
                        repr(r.sd_pair_max),
                        repr(r.sd_pair_rms),
                        repr(r.sd_site_max),
                        repr(r.sum_abs_w),
                    ],
                    '\t',
                ),
            )
            if T in (0.03, 0.1, 0.15, 0.2, 0.5)
                @printf(
                    "  T=%.2f d=%d bias %.5f (pair %.5f site %.5f) sd_pair_max %.1f\n",
                    T,
                    degree,
                    r.bias,
                    r.bias_pair,
                    r.bias_site,
                    r.sd_pair_max
                )
            end
        end
        flush(stdout)
        D = nothing
        GC.gc()
    end
    mkpath(dirname(abspath(out)))
    open(out, "w") do io
        println(io, header)
        foreach(l -> println(io, l), rows)
    end
    println("wrote $out ($(length(rows)) rows)")
end

# (guard added in round two so that `design_study_r2.jl` can include the functions above)
abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
