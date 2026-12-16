# Fast checks of the learner (LearningLindbladian.Scale):
# prototype parity, exact-data recovery, Psi, streaming checkpoints, decision
# rules, campaign driver with resume. Standalone:
#   julia --project=. -t auto test/scale_learner.jl

using Test
using LinearAlgebra
using Random
using LearningLindbladian

const SL = LearningLindbladian.Scale

module LearnerProto
include(joinpath(@__DIR__, "fixtures", "kick_proto.jl"))
end

@testset "Scale learner" begin
    BLAS.set_num_threads(1)

    @testset "tables and weights" begin
        @test SL.slope_weights([0.06, 0.15], [800, 200], 2) ==
              LearnerProto.slope_weights([0.06, 0.15], [800, 200], 2)
        w = SL.slope_weights([0.1, 0.2, 0.3], [1, 1, 1], 2)
        @test abs(sum(w .* [0.1, 0.2, 0.3])) - 1 < 1e-12 &&
              abs(sum(w .* [0.01, 0.04, 0.09])) < 1e-12
        @test SL.ncandidates(16) == 27_240
        @test SL.ncandidates(64) == 454_560
        @test isapprox(SL.zvalue(27_240, 0.05), sqrt(2 * log(2 * 27_240 / 0.05)))
    end

    @testset "prototype parity" begin
        m = SL.validation_model(:mixed5)
        s = SL.KickSampler(m)
        Z1, _ = SL.sample_shots(s, 0.05, 6000; seed = 1)
        Z2, _ = SL.sample_shots(s, 0.12, 1500; seed = 2)
        w = SL.slope_weights([0.05, 0.12], [6000, 1500], 2)
        ep = LearnerProto.estimate_local_sums([(Z1, w[1]), (Z2, w[2])], 5)
        st = SL.SuffStats(5, 2)
        SL.fold!(st, 1, Z1, 1, 2500)
        SL.fold!(st, 1, Z1, 2501, 6000)
        SL.fold!(st, 2, Z2)
        e = SL.estimate(st, w)
        @test maximum(abs.(e.y2 .- ep.y2)) <= 1e-9
        @test maximum(abs.(e.v2 .- ep.v2)) <= 1e-9
        @test maximum(abs.(e.y1 .- ep.y1)) <= 1e-9
        @test maximum(abs.(e.v1 .- ep.v1)) <= 1e-9
        z = SL.zvalue(SL.ncandidates(5), 0.05)
        for (meth, kw) in ((:naive, (z = nothing,)), (:thresholded, (z = z / 4,)))
            c1, c2 = LearnerProto.invert(ep; kw...)
            rec = SL.recover(e, meth; z = meth == :naive ? 0.0 : z / 4)
            @test maximum(abs.(rec.chi1 .- c1)) <= 1e-9
            @test all(
                abs(SL.pair_chi(e, rec, r, c, p) - c2[r, c, p]) <= 1e-9 for
                p = 1:SL.npairs(e), c = 2:16, r = 2:16
            )
        end
        @test SL.estimate_from_symbols([(Z1, w[1]), (Z2, w[2])], 5).y2 ≈ e.y2 atol = 1e-12
    end

    @testset "exact data and Psi" begin
        for name in (:ring4, :mixed5, :chain3)
            m = SL.validation_model(name)
            est = SL.exact_derivative_estimate(SL.dense_liouvillian(m), m.n)
            truth = SL.true_chi(m)
            @test maximum(abs.(est.y1[2:16, :] .- SL.true_local_sums(truth)[2:16, :])) <= 1e-12
            rec = SL.recover(est, :naive)
            @test SL.chi_error(SL.recovered_chi(est, rec), truth) <= 1e-10
            mets = SL.error_metrics(est, rec, truth)
            @test mets.linf_chi <= 1e-10 && mets.linf_phys <= 1e-10 && mets.loc1_phys <= 1e-9
            rs = SL.recover(est, :support; truth)
            @test SL.chi_error(SL.recovered_chi(est, rs), truth) <= 1e-10
            # zero bias, tiny noise: the data-driven rule keeps exactly the true support
            est.v1 .= 1e-12
            est.v2 .= 1e-12
            rt = SL.recover(est, :thresholded; z = 5.0)
            sm = SL.support_metrics(est, rt, truth)
            @test sm.exact && sm.recall == 1 && sm.false_positives == 0
            # Psi F = id on the physical parameters
            for row in SL.physical_parameters(m, [:truth => truth])
                @test isapprox(row.est[1], row.truth; atol = 1e-12)
            end
        end
    end

    @testset "decision rules" begin
        m = SL.coef_grid_model(3; seed = 2)
        spec = SL.LearnerSpec(;
            model = m,
            nodes = [0.06, 0.15],
            fractions = [0.8, 0.2],
            checkpoints = [20_000],
            seed = 5,
        )
        captured = Ref{Any}()
        SL.run_learner(
            spec;
            progress_io = devnull,
            details = false,
            on_checkpoint = (row, ctx) ->
                (captured[] = (row = row, est = ctx.est, truth = ctx.truth)),
        )
        est = captured[].est
        truth = captured[].truth
        r0 = SL.recover(est, :thresholded; z = 1e6)
        @test !any(r0.keep2) && !any(r0.keep1) && all(iszero, r0.chi1)
        z = SL.zvalue(SL.ncandidates(9), 0.05)
        rt = SL.recover(est, :thresholded; z)
        ru = SL.recover(est, :uniform; z)
        @test ru.numax >=
              maximum(z * sqrt(est.v2[r, c, p]) for p = 1:SL.npairs(est), c = 2:16, r = 2:16)
        @test count(ru.keep2) <= count(rt.keep2)
        rb = SL.recover(est, :thresholded; z, b = 0.05)
        @test count(rb.keep2) <= count(rt.keep2) && count(rb.keep1) <= count(rt.keep1)
        rs = SL.recover(est, :support; truth)
        @test count(rs.keep2) ==
              sum(count(x -> abs(x) > 1e-12, C[2:16, 2:16]) for C in values(truth.pair))
        rn = SL.recover(est, :naive)
        @test count(rn.keep2) == 225 * SL.npairs(est)
        row = captured[].row
        @test row.total_thr ==
              count(x -> abs(x) > 1e-12, truth.site) +
              sum(count(x -> abs(x) > 1e-12, C) for C in values(truth.pair))
        @test row.loc1_chi_naive > row.loc1_chi_thr
    end

    @testset "streaming checkpoints are nested prefixes" begin
        m = SL.coef_grid_model(2; seed = 4)
        nodes = [0.06, 0.15]
        fr = [0.8, 0.2]
        cs = 512
        cps = [1_000, 2_500, 7_000]
        spec = SL.LearnerSpec(;
            model = m,
            nodes,
            fractions = fr,
            checkpoints = cps,
            seed = 9,
            replicate = 2,
            chunk_size = cs,
            batch_chunks = 2,
        )
        got = []
        SL.run_learner(
            spec;
            progress_io = devnull,
            details = false,
            on_checkpoint = (row, ctx) ->
                push!(got, (copy(ctx.est.y2), copy(ctx.est.v2), copy(ctx.est.y1))),
        )
        s = SL.KickSampler(m)
        Zs = map(1:2) do k
            nt = SL.node_tables(s, nodes[k])
            nch = cld(round(Int, 7_000 * fr[k]), cs)
            Z = Matrix{UInt8}(undef, nch * cs, 4)
            ws = SL.SamplerWorkspace(s)
            for c = 1:nch
                SL.sample_chunk!(view(Z, ((c-1)*cs+1):(c*cs), :), s, nt, SL.chunk_rng(9, 2, k, c), ws)
            end
            Z
        end
        for (ci, N) in enumerate(cps)
            sh = [round(Int, N * f) for f in fr]
            w = SL.slope_weights(nodes, sh, 2)
            e = SL.estimate_from_symbols([(Zs[1][1:sh[1], :], w[1]), (Zs[2][1:sh[2], :], w[2])], 4)
            @test maximum(abs.(e.y2 .- got[ci][1])) <= 1e-12
            @test maximum(abs.(e.v2 .- got[ci][2])) <= 1e-12
            @test maximum(abs.(e.y1 .- got[ci][3])) <= 1e-12
        end
    end

    @testset "calibration at the reference configuration (n = 16, 1e6 shots)" begin
        m = SL.coef_grid_model(4; seed = 7)
        spec = SL.LearnerSpec(;
            model = m,
            nodes = [0.06, 0.15],
            fractions = [0.8, 0.2],
            checkpoints = [1_000_000],
            seed = 21,
            replicate = 1,
        )
        rows, fin = SL.run_learner(spec; progress_io = devnull)
        r = rows[end]
        @test 0.045 <= r.se_pair_max <= 0.058
        @test 0.95 <= r.pull_rms_pair <= 1.05 && r.pull_max_pair <= r.z + 0.7
        @test 100 <= r.loc1_chi_naive <= 200 && r.loc1_chi_thr < 10
        @test sum(fin.pull_hist) == r.pull_count
        @test length(fin.physical) == 5 * 16 + 2 * 24
    end

    @testset "campaign driver and resume" begin
        root = mktempdir()
        cfgp = joinpath(root, "tiny.toml")
        write(
            cfgp,
            """
    name = "tiny_rr3"
    model = "struct_rr3"
    model_seed = 3
    sizes = [8, 16]
    replicates = [2, 1]
    seed = 99
    T = 0.15
    node_fractions = [0.4, 1.0]
    shot_fractions = [0.8, 0.2]
    degree = 2
    checkpoints = [5000, 20000]
    delta = 0.05
    bias_allowance = 0.0
    chunk_size = 1024
    batch_chunks = 4
    [max_shots]
    "16" = 5000
    """,
        )
        cfg = SL.load_campaign(cfgp)
        @test SL.campaign_units(cfg) == [(8, 1), (8, 2), (16, 1)]
        @test cfg.nodes ≈ [0.06, 0.15]
        SL.run_campaign(cfg; root, io = devnull)
        cdir = joinpath(root, "tiny_rr3")
        @test isfile(joinpath(cdir, "COMPLETE"))
        for (n, r) in SL.campaign_units(cfg)
            d = SL.unit_dir(root, cfg, n, r)
            @test all(
                f -> isfile(joinpath(d, f)),
                (
                    "metrics.tsv",
                    "edges.tsv",
                    "kept.tsv",
                    "physical.tsv",
                    "pulls.tsv",
                    "clusters.tsv",
                    "unit.toml",
                    "DONE",
                ),
            )
            h, rows = SL.read_tsv(joinpath(d, "metrics.tsv"))
            @test length(rows) == (n == 16 ? 1 : 2)
        end
        d1 = SL.unit_dir(root, cfg, 8, 1)
        h1, rows1 = SL.read_tsv(joinpath(d1, "metrics.tsv"))
        t1 = mtime(joinpath(d1, "DONE"))
        @test_throws ErrorException SL.run_campaign(cfg; root, io = devnull)
        d2 = SL.unit_dir(root, cfg, 8, 2)
        hb, before = SL.read_tsv(joinpath(d2, "metrics.tsv"))
        rm(joinpath(d2, "DONE"))
        SL.run_campaign(cfg; root, resume = true, io = devnull)
        @test mtime(joinpath(d1, "DONE")) == t1
        # the rerun unit reproduces its metrics exactly (timings aside)
        ha, after = SL.read_tsv(joinpath(d2, "metrics.tsv"))
        keep = [k for (k, c) in enumerate(hb) if !startswith(c, "seconds")]
        @test ha == hb && [r[keep] for r in after] == [r[keep] for r in before]
        # A comment can change on resume. A new seed needs a separate directory.
        snapshot = joinpath(cdir, "config.toml")
        original = read(snapshot, String)
        write(cfgp, "# same settings\n", original)
        SL.run_campaign(SL.load_campaign(cfgp); root, resume = true, io = devnull)
        write(cfgp, replace(original, "seed = 99" => "seed = 100"))
        changed = SL.load_campaign(cfgp)
        @test_throws "separate --root" SL.run_campaign(changed; root, resume = true, io = devnull)
        @test_throws "separate --root" SL.run_unit(changed, 8, 1; root, io = devnull)
        @test read(snapshot, String) == original
        @test mtime(joinpath(d1, "DONE")) == t1
        rm(snapshot)
        @test_throws "Missing" SL.run_campaign(cfg; root, resume = true, io = devnull)
        units, hours = SL.plan_hours(cfg, Dict("threads" => 16))
        @test units == 3 && hours > 0
    end
end
