# Round-two models gate: exact algebra of a
# tail_chain instance, sampler against dense e^{tL} on it for both cluster
# paths, determinism, the cluster-size tail of tail_chain at n = 256 measured
# from the kick draws alone at three windows, the truth-side tail quantities
# against hand-worked values, and a smoke run of the full learner.
#
# Usage: julia --project=. -t auto scripts/numerics/validate_round2.jl --out FILE
#        [--quick]   (smaller shot counts, for development only)

using LearningLindbladian
using LinearAlgebra
using Printf
using Random
using TOML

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
    out === nothing && error("usage: validate_round2.jl --out FILE [--quick]")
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

zsummary(z) = (mean_z2 = sum(abs2, z) / length(z), max_abs_z = maximum(abs, z), entries = length(z))

# Fixed instances of this gate (seeds chosen once, before any result).
const DENSE_N, DENSE_RANGE, DENSE_POWER, DENSE_SEED = 6, 4, 1.5, 2101
const TAIL_N, TAIL_RANGE, TAIL_POWER, TAIL_SEED = 256, 16, 1.5, 2102
const SMOKE_N, SMOKE_RANGE, SMOKE_POWER, SMOKE_SEED = 64, 12, 2.0, 2103

function main()
    out, quick = parse_args(ARGS)
    BLAS.set_num_threads(1)
    nthreads = Threads.nthreads()
    result = Dict{String,Any}()
    t0 = time()
    grid = TOML.parsefile(joinpath(@__DIR__, "..", "..", "config", "numerics", "coef_grid.toml"))
    Tgrid = Float64(grid["T"])

    # (1) algebra on a tail_chain instance (6 sites, range 4)
    md = S.tail_chain_model(DENSE_N; power = DENSE_POWER, range = DENSE_RANGE, seed = DENSE_SEED)
    alg = S.algebra_error(md)
    @printf(
        "algebra: tail_chain n=%d range=%d, %d edges, max |chi_hat - chi| = %.3e\n",
        md.n,
        DENSE_RANGE,
        S.nedges(md),
        alg
    )
    result["algebra"] = (max_abs_error = alg,)

    # (2) sampler against the dense e^{tL}, both cluster paths
    Sd = S.dense_liouvillian(md)
    shots = quick ? 200_000 : 2_000_000
    mname = @sprintf("tail_chain(n=%d,p=%.1f,R=%d)", DENSE_N, DENSE_POWER, DENSE_RANGE)
    entries = Any[]
    for t in (0.05, 0.4)
        E = exp(t .* Sd)
        exact = Dict((i, j) => S.exact_pair_ptm(E, md.n, i, j) for i = 1:md.n for j = (i+1):md.n)
        for (path, thr) in (("density", md.n), ("statevector", 0))
            sampler = S.KickSampler(md; sv_threshold = thr)
            hist, st = S.pair_histograms(sampler, t, shots; seed = 2201 + round(Int, 1000t) + thr)
            z = S.zscores_against(hist, (i, j) -> exact[(i, j)])
            zs = zsummary(z)
            @printf(
                "sampler_dense %s t=%.2f %-11s shots=%d entries=%d mean z^2=%.3f max|z|=%.2f (clusters %d, max %d)\n",
                mname,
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
                    model = mname,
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

    # (3) determinism on a 16-site tail_chain, both cluster paths in use
    dm = S.tail_chain_model(16; power = 1.5, range = 6, seed = 2104)
    ds = S.KickSampler(dm; sv_threshold = 2)
    kw = (seed = 9, replicate = 2, node = 1, chunk_size = 1000)
    Za, _ = S.sample_shots(ds, 0.3, 25_000; kw..., ntasks = nthreads)
    Zb, _ = S.sample_shots(ds, 0.3, 25_000; kw..., ntasks = nthreads)
    Z1, _ = S.sample_shots(ds, 0.3, 25_000; kw..., ntasks = 1)
    Z3, _ = S.sample_shots(ds, 0.3, 25_000; kw..., ntasks = 3)
    Zo, _ = S.sample_shots(ds, 0.3, 25_000; kw..., seed = 10, ntasks = nthreads)
    h1, _ = S.kick_cluster_histogram(
        S.KickSampler(S.tail_chain_model(64; power = 1.5, range = 16, seed = 1)),
        0.14,
        50_000;
        seed = 3,
        ntasks = 1,
    )
    h8, _ = S.kick_cluster_histogram(
        S.KickSampler(S.tail_chain_model(64; power = 1.5, range = 16, seed = 1)),
        0.14,
        50_000;
        seed = 3,
        ntasks = nthreads,
    )
    same = Za == Zb
    inv = Za == Z1 && Za == Z3 && h1 == h8
    @printf(
        "determinism: same seed identical %s, task-count invariant %s (kick histogram %s), other seed differs %s\n",
        same,
        inv,
        h1 == h8,
        Za != Zo
    )
    result["determinism"] =
        (same_seed_identical = same, task_count_invariant = inv, other_seed_differs = Za != Zo)

    # (4) cluster-size tail at n = 256, range 16, power 1.5, upper node of three windows; kick draws only
    tm = S.tail_chain_model(TAIL_N; power = TAIL_POWER, range = TAIL_RANGE, seed = TAIL_SEED)
    ts = S.KickSampler(tm)
    tail_shots = quick ? 2_000_000 : 20_000_000
    ct = Any[]
    for (k, f) in enumerate((1.0, 0.6, 0.35))
        t = Tgrid * f
        tt = time()
        hist, mx = S.kick_cluster_histogram(ts, t, tail_shots; seed = 2300 + k)
        proj = try
            S.project_max_cluster(hist, 1e9 / tail_shots).kproj
        catch err
            println("projection failed at t=$t: ", err)
            NaN
        end
        @printf(
            "cluster_tail: t=%.4f (%.2f T_grid), %d shots in %.1fs, max cluster %d, projected at 1e9 shots %.1f, above %d: %d\n",
            t,
            f,
            tail_shots,
            time() - tt,
            mx,
            proj,
            S.MAX_CLUSTER,
            sum(hist[(S.MAX_CLUSTER+1):end]; init = 0)
        )
        println("  histogram ", hist)
        push!(
            ct,
            (
                n = TAIL_N,
                power = TAIL_POWER,
                range = TAIL_RANGE,
                time = t,
                shots = tail_shots,
                max_cluster = mx,
                projected_max_cluster = proj,
                histogram = hist,
            ),
        )
    end
    result["cluster_tail"] = ct

    # (5) truth-side tail quantities against hand-worked values
    tq = S.tail_quantity_checks()
    @printf(
        "tail_quantities: %d checks, passed %s %s\n",
        tq.checks,
        tq.passed,
        isempty(tq.failures) ? "" : string(tq.failures)
    )
    result["tail_quantities"] = (checks = tq.checks, passed = tq.passed)

    # (6) smoke: full learner, 64-site tail_chain, round-one grid design at the smallest window
    Ts = Tgrid * 0.35
    sm = S.tail_chain_model(SMOKE_N; power = SMOKE_POWER, range = SMOKE_RANGE, seed = SMOKE_SEED)
    Ns = quick ? 2_000_000 : 10_000_000
    spec = S.LearnerSpec(;
        model = sm,
        nodes = Ts .* Float64.(grid["node_fractions"]),
        fractions = Float64.(grid["shot_fractions"]),
        degree = Int(grid["degree"]),
        checkpoints = [Ns ÷ 5, Ns],
        seed = 2400,
        replicate = 1,
        delta = Float64(grid["delta"]),
        b = Float64(grid["bias_allowance"]),
    )
    beyond = Ref(0)
    tsm = time()
    rows, _ = S.run_learner(
        spec;
        details = false,
        on_checkpoint = (row, ctx) -> begin
            if row.N == Ns
                bd = S.by_distance_rows(ctx.est, ctx.recs[:thresholded], ctx.truth, row.N)
                beyond[] =
                    sum(x.kept_true + x.kept_false for x in bd if x.distance > SMOKE_RANGE)
                for x in bd
                    x.distance <= SMOKE_RANGE + 2 && @printf(
                        "  r=%2d true %4d kept %4d (false %d) mean|chi| %.4g mae %.4g\n",
                        x.distance,
                        x.true_coeffs,
                        x.kept_true,
                        x.kept_false,
                        x.mean_abs_true,
                        x.mae
                    )
                end
            end
        end,
    )
    last_row = rows[end]
    @printf(
        "smoke: T=%.4f N=%d pull rms %.4f max %.3f (z %.3f) excess_max %.3f kept beyond range %d, tail bound %.4g oracle %.4g loc1 thr %.4g, kept/site %d, %.0fs\n",
        Ts,
        Ns,
        last_row.pull_rms,
        last_row.pull_max,
        last_row.z,
        last_row.excess_max,
        beyond[],
        last_row.tail_bound,
        last_row.tail_oracle,
        last_row.loc1_chi_thr,
        last_row.kept_per_site_max,
        time() - tsm
    )
    result["smoke"] = (
        n = SMOKE_N,
        power = SMOKE_POWER,
        range = SMOKE_RANGE,
        time = Ts,
        shots = Ns,
        z = last_row.z,
        pull_rms = last_row.pull_rms,
        pull_max = last_row.pull_max,
        kept_beyond_range = beyond[],
        excess_max = last_row.excess_max,
        tail_bound = last_row.tail_bound,
        tail_oracle = last_row.tail_oracle,
        loc1_chi_thr = last_row.loc1_chi_thr,
        loc1_chi_naive = last_row.loc1_chi_naive,
        kept_per_site_max = last_row.kept_per_site_max,
        b = spec.b,
    )

    result["meta"] =
        (julia = string(VERSION), threads = nthreads, quick = quick, wall_seconds = time() - t0)
    mkpath(dirname(abspath(out)))
    ordered = [
        "algebra",
        "sampler_dense",
        "determinism",
        "cluster_tail",
        "tail_quantities",
        "smoke",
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
