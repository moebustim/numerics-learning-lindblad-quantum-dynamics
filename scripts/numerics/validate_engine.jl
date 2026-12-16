# Engine gate: exact algebra, sampler against dense e^{tL}
# for both cluster paths, sampler against the QuantumOptics backend,
# determinism, throughput and the cluster-size tail at n = 256.
#
# Usage: julia --project=. -t auto scripts/numerics/validate_engine.jl --out FILE
#        [--quick]   (smaller shot counts, for development only)

using LearningLindbladian
using LinearAlgebra
using Printf
using Random

const S = LearningLindbladian.Scale

function parse_args(args)
    out = nothing
    quick = false
    k = 1
    while k <= length(args)
        if args[k] == "--out"
            out = args[k+1]
            k += 2
        elseif args[k] == "--quick"
            quick = true
            k += 1
        else
            error("unknown argument $(args[k])")
        end
    end
    out === nothing && error("usage: validate_engine.jl --out FILE [--quick]")
    return out, quick
end

# ------------------------------------------------------------------ minimal JSON writer
json(x::Bool) = x ? "true" : "false"
json(x::Integer) = string(x)
json(x::AbstractFloat) = isfinite(x) ? repr(Float64(x)) : "null"
json(x::AbstractString) = "\"" * escape_string(x) * "\""
json(x::Symbol) = json(string(x))
json(x::AbstractVector) = "[" * join((json(v) for v in x), ", ") * "]"
json(x::NamedTuple) = "{" * join(("\"$(k)\": " * json(v) for (k, v) in pairs(x)), ", ") * "}"
function json(x::AbstractDict)
    return "{\n " * join(("\"$(k)\": " * json(v) for (k, v) in x), ",\n ") * "\n}"
end

zsummary(z) = (mean_z2 = sum(abs2, z) / length(z), max_abs_z = maximum(abs, z), entries = length(z))

function main()
    out, quick = parse_args(ARGS)
    nthreads = Threads.nthreads()
    result = Dict{String,Any}()
    t0 = time()

    # (1) algebra
    alg = maximum(S.algebra_error(S.validation_model(name)) for name in (:ring4, :mixed5))
    @printf("algebra: max |chi_hat - chi| = %.3e\n", alg)
    result["algebra"] = (max_abs_error = alg,)

    # (2) sampler against the dense e^{tL}
    m = S.validation_model(:mixed5)
    Sd = S.dense_liouvillian(m)
    shots = quick ? 200_000 : 2_000_000
    entries = Any[]
    for t in (0.05, 0.4)
        E = exp(t .* Sd)
        exact = Dict((i, j) => S.exact_pair_ptm(E, m.n, i, j) for i = 1:m.n for j = (i+1):m.n)
        for (path, thr) in (("density", m.n), ("statevector", 0))
            sampler = S.KickSampler(m; sv_threshold = thr)
            hist, st = S.pair_histograms(sampler, t, shots; seed = 1001 + round(Int, 1000t) + thr)
            z = S.zscores_against(hist, (i, j) -> exact[(i, j)])
            zs = zsummary(z)
            @printf(
                "sampler_dense mixed5 t=%.2f %-11s shots=%d entries=%d mean z^2=%.3f max|z|=%.2f (clusters %d, max %d)\n",
                t,
                path,
                hist.shots[],
                zs.entries,
                zs.mean_z2,
                zs.max_abs_z,
                st.nclusters,
                st.maxcluster
            )
            push!(
                entries,
                (
                    model = "mixed5",
                    path = path,
                    time = t,
                    shots = hist.shots[],
                    entries = zs.entries,
                    mean_z2 = zs.mean_z2,
                    max_abs_z = zs.max_abs_z,
                ),
            )
        end
    end
    result["sampler_dense"] = entries

    # (3) two-sample comparison with the existing QuantumOptics backend
    mb = S.validation_model(:chain3)
    tb = 0.3
    bshots = quick ? 4_000 : 40_000
    tb0 = time()
    hb = S.backend_histograms(mb, tb, bshots; seed = 77)
    tback = time() - tb0
    hk, _ = S.pair_histograms(S.KickSampler(mb), tb, 4_000_000; seed = 78)
    zb = zsummary(S.zscores_two_sample(hb, hk))
    @printf(
        "sampler_backend chain3 t=%.2f backend shots=%d (%.1fs) kick shots=%d entries=%d mean z^2=%.3f max|z|=%.2f\n",
        tb,
        hb.shots[],
        tback,
        hk.shots[],
        zb.entries,
        zb.mean_z2,
        zb.max_abs_z
    )
    result["sampler_backend"] = (
        shots = hb.shots[],
        kick_shots = hk.shots[],
        time = tb,
        model = "chain3",
        entries = zb.entries,
        mean_z2 = zb.mean_z2,
        max_abs_z = zb.max_abs_z,
    )

    # (4) determinism: same keys give the same symbols for any task count
    gm = S.coef_grid_model(4; seed = 5)
    ds = S.KickSampler(gm; sv_threshold = 2)        # both cluster paths in use
    kw = (seed = 9, replicate = 2, node = 1, chunk_size = 1000)
    Za, _ = S.sample_shots(ds, 0.4, 25_000; kw..., ntasks = nthreads)
    Zb, _ = S.sample_shots(ds, 0.4, 25_000; kw..., ntasks = nthreads)
    Z1, _ = S.sample_shots(ds, 0.4, 25_000; kw..., ntasks = 1)
    Z3, _ = S.sample_shots(ds, 0.4, 25_000; kw..., ntasks = 3)
    Zo, _ = S.sample_shots(ds, 0.4, 25_000; kw..., seed = 10, ntasks = nthreads)
    same = Za == Zb
    inv = Za == Z1 && Za == Z3
    @printf(
        "determinism: same seed identical %s, task-count invariant %s, other seed differs %s\n",
        same,
        inv,
        Za != Zo
    )
    result["determinism"] =
        (same_seed_identical = same, task_count_invariant = inv, other_seed_differs = Za != Zo)

    # (5) throughput at the reference design: 16 x 16 grid, nodes (0.06, 0.15), fractions (0.8, 0.2)
    grid = S.coef_grid_model(16; seed = 1)
    gs = S.KickSampler(grid)
    noop = (acc, Z, c) -> nothing
    S.stream_shots(noop, () -> nothing, gs, 0.15, 20_000; seed = 1)        # compile / warm up
    total = quick ? 400_000 : 4_000_000
    nodes = ((0.06, 0.8), (0.15, 0.2))
    stats = S.SamplerStats()
    elapsed = 0.0
    for (k, (t, frac)) in enumerate(nodes)
        ns = round(Int, frac * total)
        tt = time()
        _, st = S.stream_shots(noop, () -> nothing, gs, t, ns; seed = 3, node = k)
        elapsed += time() - tt
        S.merge_stats!(stats, st)
    end
    nsq = elapsed * nthreads * 1e9 / (total * grid.n)
    @printf(
        "throughput: %d threads, n=%d, %d shots in %.2fs -> %.1f ns per qubit-shot per thread, max cluster %d\n",
        nthreads,
        grid.n,
        total,
        elapsed,
        nsq,
        stats.maxcluster
    )
    result["throughput"] = (
        threads = nthreads,
        n = grid.n,
        shots = total,
        seconds = elapsed,
        sampler_ns_per_qubit_shot_thread = nsq,
        max_cluster = stats.maxcluster,
        alpha_bound = S.alpha_bound(grid),
    )

    # (6) cluster-size tail at n = 256, larger node of the reference design
    tail_shots = quick ? 1_000_000 : 10_000_000
    tt = time()
    _, st = S.stream_shots(noop, () -> nothing, gs, 0.15, tail_shots; seed = 4)
    @printf(
        "cluster_tail: t=0.15, %d shots in %.1fs, max cluster %d, histogram %s\n",
        tail_shots,
        time() - tt,
        st.maxcluster,
        string(st.hist[1:max(st.maxcluster, 2)])
    )
    result["cluster_tail"] = (
        n = grid.n,
        time = 0.15,
        shots = tail_shots,
        histogram = st.hist[1:max(st.maxcluster, 2)],
        max_cluster = st.maxcluster,
    )

    result["meta"] =
        (julia = string(VERSION), threads = nthreads, quick = quick, wall_seconds = time() - t0)
    mkpath(dirname(abspath(out)))
    ordered = [
        "algebra",
        "sampler_dense",
        "sampler_backend",
        "determinism",
        "throughput",
        "cluster_tail",
        "meta",
    ]
    open(out, "w") do io
        println(io, "{")
        println(io, join(("\"$k\": " * json(result[k]) for k in ordered), ",\n"))
        println(io, "}")
    end
    println("wrote ", out)
end

main()
