# Round two design phase: cluster ladder of the tail_chain family,
# pilots of the six round-two campaigns, and throughput probes. Outputs go to
# runs/numerics/r2_design/ and are read by `design_round2.jl` (which runs nothing).
#
# Usage:
#   julia --project=. -t auto scripts/numerics/pilot_round2.jl --ladder
#       kick-only cluster histograms of tail_chain at n = 256 for a ladder of windows
#       and ranges (shot split of the campaigns: 80 % of the shots at 0.4 T, 20 % at T)
#   julia --project=. -t auto scripts/numerics/pilot_round2.jl --pilots name1 name2 ...
#       one pilot per campaign (config/numerics/<name>.toml): 64 sites (16 for
#       rate_deg3), 2e6 samples, checkpoints 1e6 and 2e6, replicate 1, pilot seed
#   julia --project=. -t auto scripts/numerics/pilot_round2.jl --probe1024
#       throughput of the pair statistics at n = 1024 (struct_rr3, 3e5 samples)

using LearningLindbladian
using LinearAlgebra
using Printf
using TOML

const S = LearningLindbladian.Scale
const OUT = "runs/numerics/r2_design"
const PILOT_SHOTS = 2_000_000
# pilot stream seeds: differ from every production and round-one seed
const PILOT_SEED = Dict(
    "rr3_fine" => 60001,
    "tails_a" => 60002,
    "tails_b" => 60003,
    "rate_deg3" => 60004,
    "proven_window" => 60005,
    "transfer" => 60006,
    "probe1024" => 60007,
)
const LADDER_T = [0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13]
const LADDER_R = [16, 12, 8]
const LADDER_SHOTS = 20_000_000
const LADDER_N = 256
const LADDER_MODEL_SEED = 4999           # ladder instance (not a production instance)

function ladder()
    rows = []
    for p in (1.5, 2.0), R in LADDER_R
        m = S.tail_chain_model(LADDER_N; power = p, range = R, seed = LADDER_MODEL_SEED)
        s = S.KickSampler(m)
        for T in LADDER_T
            t0 = time()
            h1, _ = S.kick_cluster_histogram(s, 0.4T, round(Int, 0.8LADDER_SHOTS); seed = 7001)
            h2, _ = S.kick_cluster_histogram(s, T, round(Int, 0.2LADDER_SHOTS); seed = 7002)
            L = max(length(h1), length(h2))
            h = zeros(Int, L)
            h[1:length(h1)] .+= h1
            h[1:length(h2)] .+= h2
            mx = findlast(>(0), h)
            pr = S.project_max_cluster(h, 1e8 / LADDER_SHOTS)     # 256 sites x 1e8 shots
            pr9 = S.project_max_cluster(h, 1e9 / LADDER_SHOTS)
            @printf(
                "p=%.1f R=%2d T=%.2f: max %d in %.0e shots, projected %.1f at 1e8 and %.1f at 1e9 shots (%.0f s)\n",
                p,
                R,
                T,
                mx,
                LADDER_SHOTS,
                pr.kproj,
                pr9.kproj,
                time() - t0
            )
            flush(stdout)
            push!(
                rows,
                (
                    power = p,
                    range = R,
                    T = T,
                    n = LADDER_N,
                    shots = LADDER_SHOTS,
                    max_cluster = mx,
                    projected_1e8 = pr.kproj,
                    projected_1e9 = pr9.kproj,
                    tail_slope = pr.c,
                    hist = join(h, ","),
                ),
            )
        end
    end
    S.write_tsv(joinpath(OUT, "cluster_ladder.tsv"), rows)
end

function pilot(name)
    cfg = S.load_campaign("config/numerics/$name.toml")
    n = name == "rate_deg3" ? 16 : 64
    m = S.campaign_model(cfg, n, 1)
    spec = S.LearnerSpec(;
        model = m,
        nodes = cfg.nodes,
        fractions = cfg.fractions,
        degree = cfg.degree,
        checkpoints = [1_000_000, PILOT_SHOTS],
        seed = PILOT_SEED[name] + 7919n,
        replicate = 1,
        delta = cfg.delta,
        b = cfg.b,
        chunk_size = cfg.chunk_size,
        batch_chunks = cfg.batch_chunks,
    )
    rows, fin = S.run_learner(spec; label = "pilot $name", progress_seconds = 30)
    S.write_tsv(joinpath(OUT, "pilot_$(name).metrics.tsv"), rows)
    S.write_tsv(
        joinpath(OUT, "pilot_$(name).clusters.tsv"),
        [(size = k, count = c) for (k, c) in enumerate(fin.cluster_hist)],
    )
    r = last(rows)
    np = n * (n - 1) / 2
    info = Dict{String,Any}(
        "campaign" => name,
        "n" => n,
        "N" => r.N,
        "seed" => spec.seed,
        "threads" => r.threads,
        "pull_rms" => r.pull_rms,
        "pull_max" => r.pull_max,
        "z" => r.z,
        "excess_max" => r.excess_max,
        "se_constant" => r.se_pair_max * sqrt(r.N),
        "max_cluster" => fin.max_cluster,
        "sample_ns_per_qubit_shot_thread" => r.seconds_sample * r.threads * 1e9 / (r.N * n),
        "pair_ns_per_shot_pair_thread" => r.seconds_fold * r.threads * 1e9 / (r.N * np),
        "estimate_us_per_pair_checkpoint_thread" =>
            (r.seconds_estimate + r.seconds_recover) * r.threads * 1e6 / np,
    )
    open(joinpath(OUT, "pilot_$(name).toml"), "w") do io
        TOML.print(io, info; sorted = true)
    end
    @printf(
        "pilot %s (n=%d, %d threads): pull rms %.4f max %.3f (z %.3f), excess %.3f, se const %.1f, max cluster %d, sample %.1f ns, pair %.3f ns\n",
        name,
        n,
        r.threads,
        r.pull_rms,
        r.pull_max,
        r.z,
        r.excess_max,
        info["se_constant"],
        fin.max_cluster,
        info["sample_ns_per_qubit_shot_thread"],
        info["pair_ns_per_shot_pair_thread"]
    )
    flush(stdout)
end

function probe1024()
    m = S.struct_rr3_model(1024; seed = 3001)
    N = 300_000
    spec = S.LearnerSpec(;
        model = m,
        nodes = 0.1 .* [0.4, 1.0],
        fractions = [0.8, 0.2],
        degree = 2,
        checkpoints = [N],
        seed = PILOT_SEED["probe1024"],
        replicate = 1,
        b = 0.00813,
        methods = [:thresholded],
    )
    rows, fin = S.run_learner(spec; label = "probe 1024", progress_seconds = 30, details = false)
    r = last(rows)
    n = 1024
    np = n * (n - 1) / 2
    info = Dict{String,Any}(
        "n" => n,
        "N" => N,
        "threads" => r.threads,
        "sample_ns_per_qubit_shot_thread" => r.seconds_sample * r.threads * 1e9 / (N * n),
        "pair_ns_per_shot_pair_thread" => r.seconds_fold * r.threads * 1e9 / (N * np),
        "estimate_us_per_pair_checkpoint_thread" =>
            (r.seconds_estimate + r.seconds_recover) * r.threads * 1e6 / np,
    )
    open(joinpath(OUT, "probe1024.toml"), "w") do io
        TOML.print(io, info; sorted = true)
    end
    println("probe 1024: ", info)
end

function main(args)
    BLAS.set_num_threads(1)
    mkpath(OUT)
    # warm-up so that compilation does not enter the throughput numbers
    S.run_learner(
        S.LearnerSpec(;
            model = S.coef_grid_model(3; seed = 1),
            nodes = [0.04, 0.1],
            fractions = [0.8, 0.2],
            checkpoints = [20_000],
            seed = 1,
            b = 0.0,
        );
        progress_io = devnull,
    )
    if "--ladder" in args
        ladder()
    elseif "--probe1024" in args
        probe1024()
    else
        k = findfirst(==("--pilots"), args)
        k === nothing && error("usage: --ladder | --pilots names... | --probe1024")
        for name in args[(k+1):end]
            pilot(name)
        end
    end
end

main(ARGS)
