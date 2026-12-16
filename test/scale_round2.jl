# Fast checks of the round-two additions: the
# tail_chain model and its campaign keyword, the truth-side tail quantities of
# lem:threshold-before-inversion, the new metrics columns and by_distance.tsv,
# and the kick-only cluster-size counter. Standalone:
#   julia --project=. -t auto test/scale_round2.jl

using Test
using LinearAlgebra
using Random
using LearningLindbladian
using TOML

module CampaignCollector
include(joinpath(@__DIR__, "..", "scripts", "numerics", "collect_results.jl"))
end

const SR = LearningLindbladian.Scale

@testset "Scale round two" begin
    BLAS.set_num_threads(1)

    @testset "tail_chain model" begin
        m = SR.tail_chain_model(10; power = 1.5, range = 3, seed = 4)
        @test m.n == 10 && SR.nedges(m) == 9 + 8 + 7
        @test all(p -> p == (3, 3), m.epauli)
        @test all(((i, j),) -> 1 <= j - i <= 3, m.edges) && allunique(m.edges)
        d = [j - i for (i, j) in m.edges]
        @test all(k -> 0.2635 <= m.J[k] * d[k]^1.5 <= 0.3565, eachindex(d))
        @test all(k -> 0.144 <= m.gamma[k] * d[k]^1.5 <= 0.216, eachindex(d))
        @test all(x -> 0.192 <= x <= 0.288, m.field[1, :]) && all(iszero, m.field[2:3, :])
        @test all(x -> 0.32 <= x <= 0.48, m.kappa) && all(iszero, m.dephase)
        @test SR.tail_chain_model(10; power = 1.5, range = 3, seed = 4).J == m.J
        @test SR.nedges(SR.tail_chain_model(5; power = 2, range = 50, seed = 1)) == 10   # range capped at n - 1
        @test_throws ArgumentError SR.tail_chain_model(5; power = 2, range = 0, seed = 1)
        m6 = SR.tail_chain_model(6; power = 1.5, range = 4, seed = 2101)
        @test SR.algebra_error(m6) <= 1e-10
    end

    @testset "tail quantities" begin
        tq = SR.tail_quantity_checks()
        @test tq.passed && tq.checks >= 6
        isempty(tq.failures) || @info "failed tail checks" tq.failures
        # exactly sparse model: beta vanishes below the smallest magnitude, r counts coordinates per site
        g = SR.true_chi(SR.coef_grid_model(3; seed = 1))
        amin = minimum(
            abs(x) for
            x in vcat(vec(g.site), [v for C in values(g.pair) for v in C]) if abs(x) > 1e-12
        )
        @test SR.beta_tau(g, 0.99amin) == 0
        p = SR.TailProfile(g)
        @test SR.tail_curves(p, 1e-6).oracle ≈ SR.r_tau(g, 0.99amin) * 1e-6
        # the bound always dominates the constant-free curve
        tc = SR.true_chi(SR.tail_chain_model(12; power = 1.5, range = 6, seed = 3))
        pt = SR.TailProfile(tc)
        @test all(
            nu -> SR.tail_curves(pt, nu).bound >= SR.tail_curves(pt, nu).oracle,
            (1e-4, 1e-2, 1.0),
        )
        @test SR.beta_tau(tc, 0.05) > 0 && SR.beta_tau(tc, 0.005) == 0   # smallest coupling ~ 0.144 * 6^-1.5
    end

    @testset "kick-only cluster sizes" begin
        s = SR.KickSampler(SR.tail_chain_model(64; power = 1.5, range = 16, seed = 1))
        h1, m1 = SR.kick_cluster_histogram(s, 0.14, 40_000; seed = 3, ntasks = 1)
        h8, m8 = SR.kick_cluster_histogram(s, 0.14, 40_000; seed = 3, ntasks = Threads.nthreads())
        h3, _ = SR.kick_cluster_histogram(s, 0.14, 40_000; seed = 3, ntasks = 3)
        @test h1 == h8 == h3 && m1 == m8
        # same distribution as the clusters the sampler simulates (expected counts per shot)
        sh = 200_000
        hk, _ = SR.kick_cluster_histogram(s, 0.08, sh; seed = 11)
        _, st = SR.stream_shots((acc, Z, c) -> nothing, () -> nothing, s, 0.08, sh; seed = 12)
        for k = 2:4
            a = hk[k]
            b = st.hist[k]
            @test abs(a - b) <= 5 * sqrt(a + b)
        end
        proj = SR.project_max_cluster(hk, 1e9 / sh)
        @test proj.c < 0 && proj.kproj > m1 / 2
    end

    @testset "metrics and campaign" begin
        root = mktempdir()
        cfgp = joinpath(root, "tail.toml")
        write(
            cfgp,
            """
    name = "tiny_tail"
    model = "tail_chain"
    tail_power = 2.0
    tail_range = 4
    model_seed = 5
    sizes = [12]
    replicates = [1]
    seed = 77
    T = 0.1
    node_fractions = [0.4, 1.0]
    shot_fractions = [0.8, 0.2]
    degree = 2
    checkpoints = [20000, 100000]
    delta = 0.05
    bias_allowance = 0.001
    chunk_size = 1024
    batch_chunks = 4
    """,
        )
        cfg = SR.load_campaign(cfgp)
        @test SR.campaign_model(cfg, 12, 1).J ==
              SR.tail_chain_model(12; power = 2.0, range = 4, seed = 5).J
        bad = joinpath(root, "bad.toml")
        write(bad, replace(read(cfgp, String), "tail_range = 4\n" => ""))
        @test_throws ArgumentError SR.load_campaign(bad)
        SR.run_campaign(cfg; root, io = devnull)
        d = SR.unit_dir(root, cfg, 12, 1)
        h, rows = SR.read_tsv(joinpath(d, "metrics.tsv"))
        @test h[(end-3):end] == ["tail_bound", "tail_oracle", "kept_per_site_max", "excess_max"]
        col(name) = [parse(Float64, r[findfirst(==(name), h)]) for r in rows]
        @test all(col("tail_bound") .>= col("tail_oracle") .> 0)
        @test all(col("excess_max") .<= col("pull_max"))
        @test all(x -> x >= 0 && isinteger(x), col("kept_per_site_max"))
        hd, drows = SR.read_tsv(joinpath(d, "by_distance.tsv"))
        @test hd ==
              ["N", "distance", "true_coeffs", "kept_true", "mean_abs_true", "mae", "kept_false"]
        @test length(drows) == 2 * 11
        ntrue = Dict(parse(Int, r[2]) => parse(Int, r[3]) for r in drows)
        @test all(ntrue[r] == 3 * (12 - r) for r = 1:4) && all(ntrue[r] == 0 for r = 5:11)
        @test SR.read_tsv(joinpath(d, "metrics.tsv"))[1] == h
        # tail_bound is the lemma's curve at nu = max_v nu_v; check it against a direct evaluation
        spec = SR.unit_spec(cfg, 12, 1)
        spec = SR.LearnerSpec(;
            model = spec.model,
            nodes = spec.nodes,
            fractions = spec.fractions,
            degree = spec.degree,
            checkpoints = [20000],
            seed = spec.seed,
            replicate = 1,
            b = spec.b,
            chunk_size = 1024,
            batch_chunks = 4,
        )
        nu = Ref(0.0)
        knaive = Ref(0)
        kthr = Ref(-1)
        rr, _ = SR.run_learner(
            spec;
            progress_io = devnull,
            details = false,
            on_checkpoint = (row, ctx) -> begin
                nu[] = SR._numax(ctx.est, row.z, row.b)
                knaive[] = SR.kept_per_site_max(ctx.est, ctx.recs[:naive])
                rec = ctx.recs[:thresholded]
                kthr[] = maximum(
                    count(!iszero, rec.chi1[2:16, u]) + sum(
                        count(view(rec.keep2, 2:16, 2:16, SR.pair_index(12, minmax(u, w)...))) for w = 1:12 if w != u
                    ) for u = 1:12
                )
            end,
        )
        @test rr[1].tail_bound ≈ SR.tail_curves(SR.TailProfile(SR.true_chi(spec.model)), nu[]).bound
        @test knaive[] == 15 + 11 * 225                       # naive keeps every coordinate
        @test rr[1].kept_per_site_max == kthr[]
        @test rr[1].tail_bound == parse(Float64, rows[1][findfirst(==("tail_bound"), h)])

        # round-one models: the old columns keep their names and order, the new ones follow
        gp = joinpath(root, "grid.toml")
        write(
            gp,
            replace(
                read(cfgp, String),
                "model = \"tail_chain\"" => "model = \"coef_grid\"",
                "sizes = [12]" => "sizes = [9]",
                "name = \"tiny_tail\"" => "name = \"tiny_grid\"",
            ),
        )
        gcfg = SR.load_campaign(gp)
        @test SR.campaign_model(gcfg, 9, 1).J == SR.coef_grid_model(3; seed = 5).J
        SR.run_campaign(gcfg; root, io = devnull)
        gd = SR.unit_dir(root, gcfg, 9, 1)
        hg, _ = SR.read_tsv(joinpath(gd, "metrics.tsv"))
        @test !isfile(joinpath(gd, "by_distance.tsv"))
        old = joinpath(@__DIR__, "..", "runs", "numerics", "coef_grid", "n0016_r01", "metrics.tsv")
        if isfile(old)
            @test hg[1:(end-4)] == SR.read_tsv(old)[1]
        end
        @test hg[(end-3):end] == ["tail_bound", "tail_oracle", "kept_per_site_max", "excess_max"]

        # Reuse both tiny simulations as the two required campaign lists.
        list = joinpath(root, "first.toml")
        list2 = joinpath(root, "second.toml")
        write(list, "[[campaign]]\nconfig = '$gp'\nrequired = true\n")
        write(list2, "[[campaign]]\nconfig = '$cfgp'\nrequired = true\n")
        dest = joinpath(root, "tables")
        args = ["--root", root, "--dest", dest, "--out", joinpath(root, "summary.json")]
        append!(args, ["--campaigns", list, "--campaigns_r2", list2])
        manifest = joinpath(dest, "manifest.toml")
        @test CampaignCollector.main(args)["complete"]
        @test TOML.parsefile(manifest)["status"] == "complete"
        saved = read(cfgp, String)
        write(cfgp, replace(saved, "seed = 77" => "seed = 78"))
        @test_throws "separate --root" CampaignCollector.main(args)
        write(cfgp, saved)
        rm(joinpath(d, "DONE"))  # the campaign's COMPLETE marker is now stale
        result = CampaignCollector.main(args)
        @test !result["round2"]["complete"] && !result["complete"]
        @test TOML.parsefile(manifest)["status"] == "incomplete"
        write(list2, "")
        @test_throws "lists no campaign" CampaignCollector.main(args)
    end

    @testset "wide pair counters (r2_design)" begin
        # UInt64 pair histograms give the same histograms and estimates as UInt32
        m = SR.coef_grid_model(3; seed = 5)
        s = SR.KickSampler(m)
        Z1, _ = SR.sample_shots(s, 0.05, 3000; seed = 11)
        Z2, _ = SR.sample_shots(s, 0.12, 1000; seed = 12)
        w = SR.slope_weights([0.05, 0.12], [3000, 1000], 2)
        a = SR.SuffStats(9, 2)
        b = SR.SuffStats(9, 2; counter = UInt64)
        @test eltype(a.pair[1]) == UInt32 && eltype(b.pair[1]) == UInt64
        for st in (a, b)
            SR.fold!(st, 1, Z1, 1, 1700)
            SR.fold!(st, 1, Z1, 1701, 3000)
            SR.fold!(st, 2, Z2)
        end
        @test all(a.pair[k] == b.pair[k] for k = 1:2) && a.shots == b.shots
        ea = SR.estimate(a, w)
        eb = SR.estimate(b, w)
        @test ea.y2 == eb.y2 && ea.v2 == eb.v2 && ea.y1 == eb.y1
        # the per-node range check follows the counter type
        a.shots[1] = Int(typemax(UInt32)) - 10
        @test_throws ErrorException SR.fold!(a, 1, Z1, 1, 100)
        b.shots[1] = Int(typemax(UInt32)) - 10
        SR.fold!(b, 1, Z1, 1, 100)
        @test b.shots[1] == Int(typemax(UInt32)) + 90
    end
end
