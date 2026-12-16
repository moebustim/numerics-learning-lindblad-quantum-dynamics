# Round two design study: exact bias and exact
# single-shot variance of the estimator on small `tail_chain` instances, with the
# machinery of `design_study.jl` (included, unchanged). Rows are APPENDED to
# reproducibility/data/numerics/design_bias_variance.tsv; existing rows are not
# touched, and an instance already present in the table is skipped.
#
# The grid family at degree three with three nodes (0.2T, 0.6T, T; fractions 0.6, 0.3,
# 0.1) for T = 0.02 ... 0.50 is already in the round-one table (design_study.jl ran
# degrees 1 to 3), so it is not recomputed here.
#
# Usage: julia --project=. -t auto scripts/numerics/design_study_r2.jl [--out TSV] [--tmax 0.14]

include(joinpath(@__DIR__, "design_study.jl"))

"tail_chain instance; `top` puts every prefactor, field and damping at the upper end of its range (same edges)."
function tail_instance(n; power, range, seed, top = false)
    m = S.tail_chain_model(n; power, range, seed)
    top || return m
    scale = [Float64(j - i)^(-Float64(power)) for (i, j) in m.edges]
    field = zeros(3, n)
    field[1, :] .= 0.288
    return S.KickLindbladian(
        n,
        m.edges,
        m.epauli,
        0.3565 .* scale,
        0.216 .* scale,
        field,
        fill(0.48, n),
        zeros(n),
    )
end

function main_r2(args)
    out = "reproducibility/data/numerics/design_bias_variance.tsv"
    tmax = 0.14
    k = findfirst(==("--out"), args)
    k === nothing || (out = args[k+1])
    k = findfirst(==("--tmax"), args)
    k === nothing || (tmax = parse(Float64, args[k+1]))
    BLAS.set_num_threads(1)
    h = 0.002
    nsteps = round(Int, tmax / h)
    # design instances (fixed before any result): chains of at most nine sites, range = n - 1
    # (every pair coupled), seeds 1 and 2, and a "top" instance per power.
    instances = Any[]
    for p in (1.5, 2.0)
        ps = p == 1.5 ? "1.5" : "2"
        push!(
            instances,
            (
                "tail_chain",
                "chain9_p$(ps)_s1",
                () -> tail_instance(9; power = p, range = 8, seed = 1),
            ),
        )
        push!(
            instances,
            (
                "tail_chain",
                "chain8_p$(ps)_s2",
                () -> tail_instance(8; power = p, range = 7, seed = 2),
            ),
        )
        push!(
            instances,
            (
                "tail_chain",
                "chain9_p$(ps)_top",
                () -> tail_instance(9; power = p, range = 8, seed = 1, top = true),
            ),
        )
    end
    header, oldrows = S.read_tsv(out)
    present = Set(r[2] for r in oldrows)
    # propagator check against the dense e^{tL} on a small chain
    mv = tail_instance(5; power = 1.5, range = 4, seed = 3)
    Dv = pair_ptm_traces(mv, nsteps; h)
    @printf(
        "validation chain5_p1.5_s3: max |D_sparse - D_dense| = %.2e\n",
        validate_against_dense(mv, Dv; h, steps = (10, 35, nsteps))
    )
    Ts = round.(collect(0.02:0.01:tmax); digits = 2)
    rows = String[]
    for (model, name, mk) in instances
        name in present && (println("instance $name already in the table, skipped"); continue)
        m = mk()
        alpha = S.alpha_bound(m)
        @printf(
            "instance %s: n=%d, %d edges, alpha %.3f, proven window %.4f\n",
            name,
            m.n,
            length(m.edges),
            alpha,
            1 / (8alpha)
        )
        flush(stdout)
        t0 = time()
        D = pair_ptm_traces(m, nsteps; h)
        @printf("  traces in %.0f s\n", time() - t0)
        for T in Ts, degree = 2:3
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
            if T in (0.06, 0.08, 0.1, 0.12, 0.14)
                @printf(
                    "  T=%.2f d=%d bias %.3e sd_pair_max %.1f\n",
                    T,
                    degree,
                    r.bias,
                    r.sd_pair_max
                )
            end
        end
        flush(stdout)
        D = nothing
        GC.gc()
    end
    open(out, "a") do io
        foreach(l -> println(io, l), rows)
    end
    println("appended $(length(rows)) rows to $out")
end

main_r2(ARGS)
