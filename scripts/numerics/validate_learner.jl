# Learner gate: parity with the prototype estimator, exact-data
# recovery, streaming checkpoints against one-shot estimates on the same prefixes,
# the smoke numbers and the pair-statistics throughput.
#
# Usage: julia --project=. -t auto scripts/numerics/validate_learner.jl --out FILE

using LearningLindbladian
using LinearAlgebra
using Printf
using Random

const S = LearningLindbladian.Scale

module Proto
include(joinpath(@__DIR__, "..", "..", "test", "fixtures", "kick_proto.jl"))
end

function parse_args(args)
    out = nothing
    k = 1
    while k <= length(args)
        if args[k] == "--out"
            out = args[k+1]
            k += 2
        else
            error("unknown argument $(args[k])")
        end
    end
    out === nothing && error("usage: validate_learner.jl --out FILE")
    return out
end

"Six-qubit 3 x 2 grid of the reference family (prototype construction, its own seed)."
parity_model() = S.KickLindbladian(
    6,
    S.grid_edges(3, 2),
    fill((3, 3), 7),
    [0.30, 0.27, 0.33, 0.29, 0.35, 0.28, 0.31],
    [0.18, 0.15, 0.20, 0.16, 0.19, 0.21, 0.17],
    vcat([0.24 0.20 0.27 0.22 0.25 0.19], zeros(2, 6)),
    [0.40, 0.35, 0.45, 0.38, 0.42, 0.33],
    zeros(6),
)

function prototype_parity()
    m = parity_model()
    s = S.KickSampler(m)
    nodes = [0.06, 0.15]
    shots = [40_000, 10_000]
    Z1, _ = S.sample_shots(s, nodes[1], shots[1]; seed = 31)
    Z2, _ = S.sample_shots(s, nodes[2], shots[2]; seed = 32)
    w = S.slope_weights(nodes, shots, 2)
    wp = Proto.slope_weights(nodes, shots, 2)
    ep = Proto.estimate_local_sums([(Z1, wp[1]), (Z2, wp[2])], 6; control = true)
    # package production path: streaming folds in several pieces, then estimate!
    st = S.SuffStats(6, 2)
    for (k, Z) in enumerate((Z1, Z2))
        h = size(Z, 1) ÷ 3
        S.fold!(st, k, Z, 1, h)
        S.fold!(st, k, Z, h + 1, size(Z, 1))
    end
    e = S.estimate(st, w)
    dy = max(maximum(abs.(e.y2 .- ep.y2)), maximum(abs.(e.y1 .- ep.y1)), maximum(abs.(w .- wp)))
    dv = max(maximum(abs.(e.v2 .- ep.v2)), maximum(abs.(e.v1 .- ep.v1)))
    # the inverse and the error metrics against the prototype's `invert` / `errors`
    t1, t2 = Proto.true_chi(
        Proto.KickModel(m.n, m.edges, m.epauli, m.J, m.gamma, m.field, m.kappa, m.dephase),
    )
    M = S.ncandidates(6)
    z = S.zvalue(M, 0.05)
    truth = S.true_chi(m)
    dinv = 0.0
    dmet = 0.0
    for (meth, kw) in ((:naive, (z = nothing,)), (:thresholded, (z = z,)))
        c1, c2 = Proto.invert(ep; kw...)
        pe = Proto.errors(ep, c1, c2, t1, t2)
        rec = S.recover(e, meth; z = (meth == :naive ? 0.0 : z))
        dinv = max(dinv, maximum(abs.(rec.chi1 .- c1)))
        for p = 1:S.npairs(e), c = 2:16, r = 2:16
            dinv = max(dinv, abs(S.pair_chi(e, rec, r, c, p) - c2[r, c, p]))
        end
        mm = S.error_metrics(e, rec, truth)
        dmet = max(
            dmet,
            abs(mm.loc1_chi - pe.loc1),
            abs(mm.linf_chi - pe.linf),
            abs(mm.found - pe.tp),
            abs(mm.nonzero_false - pe.fp),
            abs(mm.missed - pe.fn),
        )
    end
    @printf(
        "prototype parity: |dy| %.2e  |dvar| %.2e  |dinverse| %.2e  |dmetrics| %.2e\n",
        dy,
        dv,
        dinv,
        dmet
    )
    return (
        max_abs_diff_y = dy,
        max_abs_diff_var = dv,
        max_abs_diff_inverse = dinv,
        max_abs_diff_metrics = dmet,
        n = 6,
        nodes = nodes,
        shots = shots,
    )
end

function exact_data()
    err = 0.0
    errphys = 0.0
    names = (:ring4, :mixed5, :chain3)
    for name in names
        m = S.validation_model(name)
        Sg = S.dense_liouvillian(m)
        est = S.exact_derivative_estimate(Sg, m.n)
        truth = S.true_chi(m)
        rec = S.recover(est, :naive)
        e = S.chi_error(S.recovered_chi(est, rec), truth)
        mets = S.error_metrics(est, rec, truth)
        err = max(err, e, mets.linf_chi)
        errphys = max(errphys, mets.linf_phys)
        # the true local sums must also be what the estimator sees
        y1 = S.true_local_sums(truth)
        err = max(err, maximum(abs.(est.y1[2:16, :] .- y1[2:16, :])))
        @printf("exact data %-7s: chi error %.2e, physical error %.2e\n", name, e, mets.linf_phys)
    end
    return (max_abs_error = err, max_abs_error_physical = errphys, models = collect(string.(names)))
end

function streaming()
    m = S.coef_grid_model(3; seed = 5)
    nodes = [0.06, 0.15]
    fr = [0.8, 0.2]
    cps = [3_000, 10_000, 31_000, 50_000]
    cs = 1024
    spec = S.LearnerSpec(;
        model = m,
        nodes,
        fractions = fr,
        checkpoints = cps,
        seed = 77,
        replicate = 3,
        chunk_size = cs,
        batch_chunks = 3,
    )
    captured = []
    S.run_learner(
        spec;
        progress_io = devnull,
        details = false,
        on_checkpoint = (row, ctx) -> push!(
            captured,
            (
                row = row,
                y1 = copy(ctx.est.y1),
                v1 = copy(ctx.est.v1),
                y2 = copy(ctx.est.y2),
                v2 = copy(ctx.est.v2),
            ),
        ),
    )
    # one-shot: the same chunk streams drawn whole, prefixes taken directly
    s = S.KickSampler(m)
    Nk = [round(Int, maximum(cps) * f) for f in fr]
    Zs = map(1:2) do k
        nt = S.node_tables(s, nodes[k])
        nch = cld(Nk[k], cs)
        Z = Matrix{UInt8}(undef, nch * cs, m.n)
        ws = S.SamplerWorkspace(s)
        for c = 1:nch
            S.sample_chunk!(
                view(Z, ((c-1)*cs+1):(c*cs), :),
                s,
                nt,
                S.chunk_rng(spec.seed, spec.replicate, k, c),
                ws,
            )
        end
        Z
    end
    diff = 0.0
    nested = true
    prev = zeros(Int, 2)
    for (ci, N) in enumerate(cps)
        sh = [round(Int, N * f) for f in fr]
        c = captured[ci]
        nested &= (c.row.shots_node1 == sh[1]) && (c.row.shots_node2 == sh[2]) && all(sh .>= prev)
        prev = sh
        w = S.slope_weights(nodes, sh, 2)
        e = S.estimate_from_symbols([(Zs[1][1:sh[1], :], w[1]), (Zs[2][1:sh[2], :], w[2])], m.n)
        diff = max(
            diff,
            maximum(abs.(e.y2 .- c.y2)),
            maximum(abs.(e.v2 .- c.v2)),
            maximum(abs.(e.y1 .- c.y1)),
            maximum(abs.(e.v1 .- c.v1)),
        )
    end
    @printf(
        "streaming: max |diff| %.2e over %d checkpoints, nested %s\n",
        diff,
        length(cps),
        nested
    )
    return (
        max_abs_diff = diff,
        checkpoints_nested = nested && diff <= 1e-9,
        checkpoints = cps,
        chunk_size = cs,
    )
end

function smoke_one(L, N)
    m = S.coef_grid_model(L; seed = 7)
    spec = S.LearnerSpec(;
        model = m,
        nodes = [0.06, 0.15],
        fractions = [0.8, 0.2],
        checkpoints = [N],
        seed = 1000 + L,
        replicate = 1,
    )
    t = @elapsed rows, fin = S.run_learner(spec; label = "smoke n=$(L^2)")
    r = rows[end]
    res = (
        n = L^2,
        shots = N,
        z = r.z,
        se_pair_max = r.se_pair_max,
        pull_rms = r.pull_rms_pair,
        pull_max = r.pull_max_pair,
        loc1_chi_thresholded = r.loc1_chi_thr,
        loc1_chi_naive = r.loc1_chi_naive,
        found = r.found_thr,
        total = r.total_thr,
        seconds = t,
        pull_rms_all = r.pull_rms,
        pull_max_all = r.pull_max,
        loc1_phys_thresholded = r.loc1_phys_thr,
        loc1_phys_naive = r.loc1_phys_naive,
        loc1_chi_uniform = r.loc1_chi_unif,
        loc1_chi_support = r.loc1_chi_supp,
        linf_chi_thresholded = r.linf_chi_thr,
        support_recall = r.recall_thr,
        support_false_positives = r.false_positives_thr,
        edges_spurious = r.edges_spurious_thr,
        max_cluster = r.max_cluster,
        seconds_fold = r.seconds_fold,
        seconds_sample = r.seconds_sample,
        M = r.M,
    )
    @printf(
        "smoke n=%d N=%.0e: se %.4f pull rms %.3f max %.2f (z %.2f) | loc1 thr %.3f naive %.2f | found %d/%d | %.1f s\n",
        res.n,
        N,
        res.se_pair_max,
        res.pull_rms,
        res.pull_max,
        res.z,
        res.loc1_chi_thresholded,
        res.loc1_chi_naive,
        res.found,
        res.total,
        t
    )
    return res
end

function throughput()
    L = 16
    n = L^2
    m = S.coef_grid_model(L; seed = 7)
    N = 2_000_000
    spec = S.LearnerSpec(;
        model = m,
        nodes = [0.06, 0.15],
        fractions = [0.8, 0.2],
        checkpoints = [N],
        seed = 4242,
        replicate = 1,
        methods = [:thresholded],
    )
    rows, _ = S.run_learner(spec; progress_io = devnull, details = false)
    r = rows[end]
    np = n * (n - 1) ÷ 2
    th = Threads.nthreads()
    pns = r.seconds_fold * th / (N * np) * 1e9
    sns = r.seconds_sample * th / (N * n) * 1e9
    @printf(
        "throughput n=%d, %d threads: pair statistics %.3f ns per shot-pair per thread, sampler %.1f ns per qubit-shot per thread, estimate %.2f s\n",
        n,
        th,
        pns,
        sns,
        r.seconds_estimate
    )
    return (
        threads = th,
        pair_ns_per_shot_pair_thread = pns,
        sample_ns_per_qubit_shot_thread = sns,
        estimate_us_per_pair_checkpoint_thread = r.seconds_estimate * th / np * 1e6,
        n = n,
        shots = N,
    )
end

function main()
    out = parse_args(ARGS)
    BLAS.set_num_threads(1)
    t0 = time()
    par = prototype_parity()
    ex = exact_data()
    stm = streaming()
    smoke = [smoke_one(4, 1_000_000), smoke_one(4, 10_000_000), smoke_one(8, 10_000_000)]
    thr = throughput()
    res = Dict{String,Any}(
        "prototype_parity" => par,
        "exact_data" => ex,
        "streaming" => stm,
        "smoke" => smoke,
        "throughput" => thr,
        "meta" =>
            (threads = Threads.nthreads(), julia = string(VERSION), seconds = time() - t0),
    )
    mkpath(dirname(abspath(out)))
    open(out, "w") do io
        println(io, S.to_json(res))
    end
    ok =
        par.max_abs_diff_y <= 1e-9 &&
        par.max_abs_diff_var <= 1e-9 &&
        ex.max_abs_error <= 1e-10 &&
        stm.max_abs_diff <= 1e-9 &&
        stm.checkpoints_nested &&
        all(s -> 0.97 <= s.pull_rms <= 1.03 && s.pull_max <= s.z + 0.7, smoke) &&
        0.045 <= smoke[1].se_pair_max <= 0.058 &&
        smoke[2].loc1_chi_thresholded <= 1.2 &&
        30 <= smoke[2].loc1_chi_naive <= 65 &&
        smoke[3].loc1_chi_thresholded <= 1.2 &&
        smoke[3].loc1_chi_naive >= 130 &&
        thr.pair_ns_per_shot_pair_thread <= 3
    @printf("wrote %s (%.0f s); own check: %s\n", out, time() - t0, ok ? "PASS" : "FAIL")
    exit(ok ? 0 : 1)
end

main()
