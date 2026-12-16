# Fast checks of the scalable engine (LearningLindbladian.Scale): model,
# exact algebra, exact sampler against dense dynamics and the existing backend,
# determinism. Standalone:  julia --project=. -t auto test/scale_engine.jl

using Test
using LinearAlgebra
using Random
using LearningLindbladian

const SC = LearningLindbladian.Scale

_zstats(z) = (sum(abs2, z) / length(z), maximum(abs, z), length(z))

@testset "Scale engine" begin
    @testset "models" begin
        g = SC.coef_grid_model(4; seed = 3)
        @test g.n == 16 && SC.nedges(g) == 24
        @test all(p -> p == (3, 3), g.epauli)
        @test all(x -> 0.192 <= x <= 0.288, g.field[1, :]) && all(iszero, g.field[2:3, :])
        @test all(x -> 0.2635 <= x <= 0.3565, g.J) && all(x -> 0.144 <= x <= 0.216, g.gamma)
        @test all(x -> 0.32 <= x <= 0.48, g.kappa)
        @test SC.coef_grid_model(4; seed = 3).J == g.J

        r = SC.struct_rr3_model(16; seed = 11)
        deg = zeros(Int, r.n)
        for (i, j) in r.edges
            deg[i] += 1
            deg[j] += 1
        end
        @test all(==(3), deg) && allunique(r.edges)
        @test sort(unique(r.epauli)) == [(1, 1), (2, 2), (3, 3)]
        for p = 1:3
            ends = vcat([[i, j] for ((i, j), q) in zip(r.edges, r.epauli) if q == (p, p)]...)
            @test sort(ends) == 1:r.n                      # each Pauli class is a perfect matching
        end
        @test all(i -> count(!iszero, r.field[:, i]) == 1, 1:r.n)
        chi = SC.true_chi(r)
        nz = [abs(x) for x in chi.site if abs(x) > 1e-12]
        append!(nz, [abs(x) for C in values(chi.pair) for x in C if abs(x) > 1e-12])
        @test minimum(nz) >= 0.2 - 1e-12

        @test_throws ArgumentError SC.KickLindbladian(3, [(1, 2), (2, 1)]; J = 0.1, gamma = 0.1)
        @test_throws ArgumentError SC.KickLindbladian(3, [(1, 2)]; J = 0.1, gamma = 0.0)
        @test SC.chain_edges(4) == [(1, 2), (2, 3), (3, 4)]
        @test length(SC.grid_edges(3, 2)) == 7
    end

    @testset "algebra and conversion" begin
        for name in (:ring4, :mixed5, :chain3)
            m = SC.validation_model(name)
            @test SC.algebra_error(m) <= 1e-12
            @test SC.dense_liouvillian(m) ≈ SC.dense_liouvillian(SC.to_local_lindbladian(m)) atol =
                1e-13
        end
        # alpha against induced norms of the dense terms
        m = SC.validation_model(:chain3)
        site, edge = SC.term_norms(m)
        for i = 1:m.n
            mi = SC.KickLindbladian(
                m.n,
                Tuple{Int,Int}[];
                J = Float64[],
                gamma = Float64[],
                field = m.field .* [k == i for _ = 1:3, k = 1:m.n],
                kappa = m.kappa .* (1:m.n .== i),
                dephase = m.dephase .* (1:m.n .== i),
            )
            @test opnorm(SC.dense_liouvillian(mi)) ≈ site[i] rtol = 1e-10
        end
        for (e, (i, j)) in enumerate(m.edges)
            me = SC.KickLindbladian(
                m.n,
                [(i, j)];
                pauli = [m.epauli[e]],
                J = [m.J[e]],
                gamma = [m.gamma[e]],
            )
            @test opnorm(SC.dense_liouvillian(me)) ≈ edge[e] rtol = 1e-10
        end
        @test SC.alpha_bound(m) ≈
              maximum([site[1] + edge[1], site[2] + edge[1] + edge[2], site[3] + edge[2]])
        # Kraus factorization reproduces the single-qubit channel
        s = SC.KickSampler(SC.validation_model(:mixed5))
        R = zeros(4, 4)
        SC.site_channel!(R, s, 2, 0.37)
        @test R ≈ exp(0.37 .* s.M[2]) atol = 1e-12
        Kr = zeros(ComplexF64, 2, 2, 4)
        nk = SC.kraus_cholesky!(Kr, zeros(ComplexF64, 4, 4), R)
        for b = 1:4
            out = sum(Kr[:, :, k] * SC.PAULI[b] * Kr[:, :, k]' for k = 1:nk)
            @test [real(tr(SC.PAULI[a] * out)) / 2 for a = 1:4] ≈ R[:, b] atol = 1e-12
        end
    end

    @testset "sampler against dense e^{tL}" begin
        m = SC.validation_model(:mixed5)
        Sd = SC.dense_liouvillian(m)
        for t in (0.05, 0.4), thr in (m.n, 0)
            E = exp(t .* Sd)
            hist, st = SC.pair_histograms(
                SC.KickSampler(m; sv_threshold = thr),
                t,
                400_000;
                seed = 5 + thr,
            )
            z2, zmax, cnt =
                _zstats(SC.zscores_against(hist, (i, j) -> SC.exact_pair_ptm(E, m.n, i, j)))
            @test cnt >= 1000
            @test 0.85 <= z2 <= 1.15
            @test zmax <= 5.5
            @test st.shots == 400_000 && st.maxcluster <= m.n
        end
    end

    @testset "sampler against QuantumOptics backend" begin
        m = SC.validation_model(:chain3)
        hb = SC.backend_histograms(m, 0.3, 3_000; seed = 21)
        hk, _ = SC.pair_histograms(SC.KickSampler(m), 0.3, 1_000_000; seed = 22)
        z2, zmax, cnt = _zstats(SC.zscores_two_sample(hb, hk))
        @test cnt >= 200
        @test zmax <= 5.5
        @test 0.8 <= z2 <= 1.2
    end

    @testset "determinism and errors" begin
        s = SC.KickSampler(SC.coef_grid_model(3; seed = 2); sv_threshold = 2)
        kw = (seed = 4, replicate = 1, node = 2, chunk_size = 700)
        Za, sa = SC.sample_shots(s, 0.5, 5_000; kw..., ntasks = 4)
        Zb, _ = SC.sample_shots(s, 0.5, 5_000; kw..., ntasks = 1)
        Zc, _ = SC.sample_shots(s, 0.5, 5_000; kw..., ntasks = 3)
        @test Za == Zb == Zc
        @test Za != SC.sample_shots(s, 0.5, 5_000; kw..., seed = 5)[1]
        @test all(<(36), Za) && sa.hist[1] == 0 && sum(sa.hist) == sa.nclusters
        # a cluster above MAX_CLUSTER qubits is an error, never a dropped shot
        big = SC.KickLindbladian(40, SC.chain_edges(40); J = 0.5, gamma = 5.0)
        sb = SC.KickSampler(big)
        Z = Matrix{UInt8}(undef, 4, 40)
        @test_throws ErrorException SC.sample_chunk!(
            Z,
            sb,
            SC.node_tables(sb, 5.0),
            SC.chunk_rng(1, 0, 0, 1),
            SC.SamplerWorkspace(sb),
        )
    end
end
