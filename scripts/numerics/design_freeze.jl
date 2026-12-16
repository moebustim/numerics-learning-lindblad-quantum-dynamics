# Design phase, after `design_study.jl`:
#   1. fix T and the bias allowance b per model from the exact design table;
#   2. pilot: both models at n = 64, N = 1e7, two replicates (standardized errors,
#      throughput, cluster-size tail extrapolated to the largest planned run);
#   3. freeze config/numerics/<campaign>.toml and config/numerics/campaigns.toml;
#   4. write runs/numerics/gates/design.json (and the pilot rows under runs/numerics/pilot/).
#
# Usage: julia --project=. -t auto scripts/numerics/design_freeze.jl [--budget-hours 8] [--table TSV]
#
# Trimming of the compute plan is applied here from the measured
# throughput with `Scale.plan_hours`; every trim is printed and recorded in
# design.json under "trims".

using LearningLindbladian
using LinearAlgebra
using Printf
using TOML

const S = LearningLindbladian.Scale

# ------------------------------------------------------------------ fixed choices

const CHECKPOINTS = [100_000, 300_000, 1_000_000, 3_000_000, 10_000_000, 30_000_000, 100_000_000]
const CHECKPOINTS_1E9 = [CHECKPOINTS; 300_000_000; 1_000_000_000]
const NMAX_HEADLINE = 1e8
const DELTA = 0.05
const NODE_FRACTIONS = [0.4, 1.0]
const SHOT_FRACTIONS = [0.8, 0.2]
const T_GRID_MIN = 0.02
# instance seeds (model) and root sampling seeds; production seeds differ from every
# pilot and earlier smoke/validation seed (1000+L, 4242, 77, 31, 32, 7, 50001, 50002).
const MODEL_SEED = Dict("coef_grid" => 101, "struct_rr3" => 2000)
const PILOT_SEED = Dict("coef_grid" => 50001, "struct_rr3" => 50002)
const PROD_SEED = Dict(
    "bias_canary" => 310001,
    "coef_grid" => 320001,
    "struct_rr3" => 330001,
    "theory_window" => 340001,
    "coef_grid_1024" => 350001,
)
const PILOT_N = 64
const PILOT_SHOTS = 10_000_000
const MAX_CLUSTER_LIMIT = 24

# ------------------------------------------------------------------ table

function read_table(path)
    header, rows = S.read_tsv(path)
    col = Dict(h => k for (k, h) in enumerate(header))
    return [
        (
            model = r[col["model"]],
            instance = r[col["instance"]],
            T = parse(Float64, r[col["T"]]),
            degree = parse(Int, r[col["degree"]]),
            bias = parse(Float64, r[col["max_bias"]]),
            sd = parse(Float64, r[col["sd_pair_max"]]),
            sd_site = parse(Float64, r[col["sd_site_max"]]),
        ) for r in rows
    ]
end

"""
Design rule: T = largest value on the 0.01 grid whose exact worst-coordinate bias (max over
the model's small instances, pair and single-site local sums) is at most
b(T) = min(0.01, z_min sd(T) / (5 sqrt(N_max))), with sd(T) the largest single-shot sd of a
pair local sum over the instances and z_min the decision constant at the campaign's
smallest size (the most stringent).
"""
function choose_window(tab, model; zmin, Nmax, Tmax = Inf)
    rows = filter(r -> r.model == model && r.degree == 2, tab)
    Ts = sort!(unique(r.T for r in rows))
    best = nothing
    for T in Ts
        T >= T_GRID_MIN - 1e-12 && T <= Tmax + 1e-12 || continue
        rs = filter(r -> r.T == T, rows)
        bias = maximum(r.bias for r in rs)
        sd = maximum(r.sd for r in rs)
        b = min(0.01, zmin * sd / (5 * sqrt(Nmax)))
        bias <= b && (best = (; T, bias, sd, b))
    end
    best === nothing && error("no admissible window for $model")
    bfloor = floor(best.b; digits = 5)
    b = bfloor >= best.bias ? bfloor : best.b
    return (; best..., b, instances = sort!(unique(r.instance for r in rows)))
end

window_stats(tab, model, T) = begin
    rs = filter(r -> r.model == model && r.degree == 2 && abs(r.T - T) < 1e-9, tab)
    (bias = maximum(r.bias for r in rs), sd = maximum(r.sd for r in rs))
end

# ------------------------------------------------------------------ pilot

function production_model(model, n)
    model == "coef_grid" ? S.coef_grid_model(isqrt(n); seed = MODEL_SEED[model]) :
    S.struct_rr3_model(n; seed = MODEL_SEED[model] + 1)            # per_replicate: replicate 1's instance
end

function run_pilot(model, T, b; outdir)
    n = PILOT_N
    m = production_model(model, n)
    res = []
    for r = 1:2
        spec = S.LearnerSpec(;
            model = m,
            nodes = T .* NODE_FRACTIONS,
            fractions = SHOT_FRACTIONS,
            degree = 2,
            checkpoints = [1_000_000, PILOT_SHOTS],
            seed = PILOT_SEED[model] + 7919n,
            replicate = r,
            delta = DELTA,
            b,
        )
        rows, fin = S.run_learner(spec; label = "pilot $model r=$r", progress_seconds = 30)
        S.write_tsv(joinpath(outdir, "pilot_$(model)_r$(r).metrics.tsv"), rows)
        S.write_tsv(
            joinpath(outdir, "pilot_$(model)_r$(r).clusters.tsv"),
            [(size = k, count = c) for (k, c) in enumerate(fin.cluster_hist)],
        )
        push!(res, (rows = rows, fin = fin))
    end
    last_rows = [last(x.rows) for x in res]
    pull_rms = sqrt(sum(r.pull_rms^2 for r in last_rows) / length(last_rows))
    pull_max = maximum(r.pull_max for r in last_rows)
    z = first(last_rows).z
    hist = sum(x.fin.cluster_hist for x in res)
    np = n * (n - 1) / 2
    thr = (
        sample_ns_per_qubit_shot_thread = maximum(
            r.seconds_sample * r.threads * 1e9 / (r.N * n) for r in last_rows
        ),
        pair_ns_per_shot_pair_thread = maximum(
            r.seconds_fold * r.threads * 1e9 / (r.N * np) for r in last_rows
        ),
        estimate_us_per_pair_checkpoint_thread = maximum(
            (x.rows[end].seconds_estimate + x.rows[end].seconds_recover) *
            x.rows[end].threads *
            1e6 / np for x in res
        ),
    )
    return (;
        model,
        n,
        T,
        b,
        z,
        pull_rms,
        pull_max,
        hist,
        max_cluster = maximum(x.fin.max_cluster for x in res),
        qubit_shots = 2 * n * PILOT_SHOTS,
        thr,
        rows = last_rows,
        alpha = S.alpha_bound(m),
    )
end

"""
Fit log(count_k) = a + c k over the tail (k >= 3 and count >= 5), then the expected number
of clusters of size >= k in a run with `F` times the pilot's qubit-shots is about
F exp(a + c k) / (1 - exp(c)); the projected maximum is the k where this equals one.
"""
function project_max_cluster(hist, F)
    ks = [k for k = 3:length(hist) if hist[k] >= 5]
    length(ks) >= 3 || error("cluster tail too short to fit")
    X = hcat(ones(length(ks)), Float64.(ks))
    a, c = X \ log.(Float64.(hist[ks]))
    c < 0 || error("cluster tail does not decay")
    kproj = (log(F) + a - log(1 - exp(c))) / (-c)
    return (; kproj, a, c, ks)
end

# ------------------------------------------------------------------ configs

function campaign_dict(
    name,
    model;
    sizes,
    replicates,
    T,
    b,
    checkpoints,
    instance = "fixed",
    max_shots = nothing,
)
    d = Dict{String,Any}(
        "name" => name,
        "model" => model,
        "model_seed" => MODEL_SEED[model],
        "instance" => instance,
        "sizes" => sizes,
        "replicates" => replicates,
        "seed" => PROD_SEED[name],
        "T" => T,
        "node_fractions" => NODE_FRACTIONS,
        "shot_fractions" => SHOT_FRACTIONS,
        "degree" => 2,
        "checkpoints" => checkpoints,
        "delta" => DELTA,
        "bias_allowance" => b,
        "chunk_size" => 4096,
        "batch_chunks" => 16,
    )
    max_shots === nothing || (d["max_shots"] = Dict(string(k) => v for (k, v) in max_shots))
    return d
end

function write_toml(path, d; header = "")
    open(path, "w") do io
        isempty(header) || println(io, header)
        TOML.print(io, d; sorted = true)
    end
end

function main(args)
    budget = 8.0
    table = "reproducibility/data/numerics/design_bias_variance.tsv"
    k = findfirst(==("--budget-hours"), args)
    k === nothing || (budget = parse(Float64, args[k+1]))
    k = findfirst(==("--table"), args)
    k === nothing || (table = args[k+1])
    BLAS.set_num_threads(1)
    tab = read_table(table)
    sizes = Dict("coef_grid" => [16, 64, 256], "struct_rr3" => [16, 64, 256, 1024])
    zmin(model) = S.zvalue(S.ncandidates(minimum(sizes[model])), DELTA)
    win = Dict(
        m => choose_window(tab, m; zmin = zmin(m), Nmax = NMAX_HEADLINE) for
        m in ("coef_grid", "struct_rr3")
    )
    for (m, w) in win
        @printf("%s: T = %.2f, exact max bias %.5f, b = %.5f, sd %.2f\n", m, w.T, w.bias, w.b, w.sd)
    end
    # theory window: T = 1/(8 alpha_bar) of the n = 64 grid instance, rounded down to the 0.01 grid
    alpha64 = S.alpha_bound(production_model("coef_grid", 64))
    Tth = floor(1 / (8alpha64); digits = 2)
    wth = window_stats(tab, "coef_grid", Tth)
    bth = min(0.01, S.zvalue(S.ncandidates(64), DELTA) * wth.sd / (5 * sqrt(1e9)))
    bth = floor(bth; digits = 5)
    @printf(
        "theory window: alpha %.4f, 1/(8 alpha) = %.5f, T = %.2f, exact bias %.6f, b = %.5f\n",
        alpha64,
        1 / (8alpha64),
        Tth,
        wth.bias,
        bth
    )
    wth.bias <= bth || error("theory window bias above its allowance")

    # ---------------------------------------------------------------- pilot (lower T if the cluster tail requires it)
    outdir = "runs/numerics/pilot"
    mkpath(outdir)
    pilots = Dict{String,Any}()
    largest_qs =
        Dict("coef_grid" => max(256 * 1e8, 64 * 1e9, 1024 * 1e8), "struct_rr3" => 1024 * 1e8)
    for m in ("coef_grid", "struct_rr3")
        while true
            w = win[m]
            p = run_pilot(m, w.T, w.b; outdir)
            proj = project_max_cluster(p.hist, largest_qs[m] / p.qubit_shots)
            @printf(
                "pilot %s T=%.2f: pull rms %.4f max %.3f (z %.3f), max cluster %d, projected %.1f at %.3g qubit-shots\n",
                m,
                w.T,
                p.pull_rms,
                p.pull_max,
                p.z,
                p.max_cluster,
                proj.kproj,
                largest_qs[m]
            )
            pilots[m] = (; p, proj)
            proj.kproj <= MAX_CLUSTER_LIMIT && break
            win[m] = choose_window(tab, m; zmin = zmin(m), Nmax = NMAX_HEADLINE, Tmax = w.T - 0.01)
            println("projected cluster above $MAX_CLUSTER_LIMIT: lowering T for $m to $(win[m].T)")
        end
    end

    # ---------------------------------------------------------------- throughput used by the plan
    learner_gate = S_json_throughput("runs/numerics/gates/learner.json")
    thr = Dict{String,Any}("threads" => 16)
    for key in (
        :sample_ns_per_qubit_shot_thread,
        :pair_ns_per_shot_pair_thread,
        :estimate_us_per_pair_checkpoint_thread,
    )
        vals = [getfield(pilots[m].p.thr, key) for m in keys(pilots)]
        haskey(learner_gate, string(key)) && push!(vals, learner_gate[string(key)])
        thr[string(key)] = round(maximum(vals); sigdigits = 4)
    end
    println("throughput constants (max over pilots and the learner gate): ", thr)

    # ---------------------------------------------------------------- campaigns and trims
    wg = win["coef_grid"]
    wr = win["struct_rr3"]
    camps = [
        (
            "bias_canary",
            true,
            campaign_dict(
                "bias_canary",
                "coef_grid";
                sizes = [64],
                replicates = [1],
                T = wg.T,
                b = wg.b,
                checkpoints = CHECKPOINTS_1E9,
            ),
        ),
        (
            "coef_grid",
            true,
            campaign_dict(
                "coef_grid",
                "coef_grid";
                sizes = [16, 64, 256],
                replicates = [8, 8, 6],
                T = wg.T,
                b = wg.b,
                checkpoints = CHECKPOINTS,
            ),
        ),
        (
            "struct_rr3",
            true,
            campaign_dict(
                "struct_rr3",
                "struct_rr3";
                sizes = [16, 64, 256, 1024],
                replicates = [8, 8, 6, 2],
                T = wr.T,
                b = wr.b,
                checkpoints = CHECKPOINTS,
                instance = "per_replicate",
            ),
        ),
        (
            "theory_window",
            true,
            campaign_dict(
                "theory_window",
                "coef_grid";
                sizes = [64],
                replicates = [3],
                T = Tth,
                b = bth,
                checkpoints = CHECKPOINTS_1E9,
            ),
        ),
        (
            "coef_grid_1024",
            false,
            campaign_dict(
                "coef_grid_1024",
                "coef_grid";
                sizes = [1024],
                replicates = [2],
                T = wg.T,
                b = wg.b,
                checkpoints = CHECKPOINTS,
            ),
        ),
    ]
    mkpath("config/numerics")
    function estimate(camps)
        tot = 0.0
        for (name, _, d) in camps
            path = "config/numerics/$name.toml"
            write_toml(path, d)
            tot += S.plan_hours(S.load_campaign(path), thr)[2]
        end
        tot
    end
    trims = String[]
    limit = 0.75 * budget
    trim_steps = [
        (
            "coef_grid_1024 capped at 3e7 shots",
            c -> (c[5][3]["max_shots"] = Dict("1024" => 30_000_000)),
        ),
        ("coef_grid_1024 dropped", c -> deleteat!(c, 5)),
        (
            "theory_window capped at 3e8 shots",
            c -> (c[4][3]["checkpoints"] = CHECKPOINTS_1E9[1:(end-1)]),
        ),
        ("coef_grid replicates at n=256 reduced to 4", c -> (c[2][3]["replicates"] = [8, 8, 4])),
        (
            "struct_rr3 replicates at n=256 reduced to 4",
            c -> (c[3][3]["replicates"] = [8, 8, 4, 2]),
        ),
        (
            "struct_rr3 replicates at n=1024 reduced to 1",
            c -> (c[3][3]["replicates"] = [8, 8, 4, 1]),
        ),
    ]
    est = estimate(camps)
    @printf("untrimmed estimate %.2f h (limit %.2f h)\n", est, limit)
    for (label, f!) in trim_steps
        est <= limit && break
        f!(camps)
        isfile("config/numerics/coef_grid_1024.toml") &&
            !any(c -> c[1] == "coef_grid_1024", camps) &&
            rm("config/numerics/coef_grid_1024.toml")
        est = estimate(camps)
        push!(trims, label)
        @printf("trim: %s -> %.2f h\n", label, est)
    end
    est <= limit || error("plan does not fit the budget after every trim")
    list = Dict{String,Any}(
        "budget_hours" => budget,
        "throughput" => thr,
        "campaign" => [
            Dict("name" => name, "config" => "config/numerics/$name.toml", "required" => req) for (name, req, _) in camps
        ],
    )
    open("config/numerics/campaigns.toml", "w") do io
        println(
            io,
            "# Frozen by scripts/numerics/design_freeze.jl (design phase). Order = run order.",
        )
        TOML.print(io, list)
    end

    # ---------------------------------------------------------------- design.json
    models = Dict{String,Any}()
    for m in ("coef_grid", "struct_rr3")
        w = win[m]
        alpha = pilots[m].p.alpha
        models[m] = Dict{String,Any}(
            "alpha_bound" => alpha,
            "T_proven" => 1 / (8alpha),
            "T" => w.T,
            "degree" => 2,
            "nodes" => w.T .* NODE_FRACTIONS,
            "fractions" => SHOT_FRACTIONS,
            "bias_allowance" => w.b,
            "exact_max_bias" => w.bias,
            "sd_coefficient" => w.sd,
            "instances" => w.instances,
            "z_min" => zmin(m),
            "N_max" => NMAX_HEADLINE,
            "alpha_instance" => "n=64, model_seed $(m == "coef_grid" ?
                MODEL_SEED[m] : MODEL_SEED[m] + 1)",
        )
    end
    pil = Dict{String,Any}()
    for m in ("coef_grid", "struct_rr3")
        p = pilots[m].p
        pr = pilots[m].proj
        pil[m] = Dict{String,Any}(
            "pull_rms" => p.pull_rms,
            "pull_max" => p.pull_max,
            "z" => p.z,
            "max_cluster" => p.max_cluster,
            "projected_max_cluster" => pr.kproj,
            "T" => p.T,
            "n" => p.n,
            "shots_per_replicate" => PILOT_SHOTS,
            "replicates" => 2,
            "seed" => PILOT_SEED[m],
            "projection_qubit_shots" => largest_qs[m],
            "tail_fit_slope" => pr.c,
            "cluster_hist" => p.hist[1:findlast(>(0), p.hist)],
            "pull_rms_replicates" => [r.pull_rms for r in p.rows],
            "se_pair_max" => [r.se_pair_max for r in p.rows],
            "throughput" => Dict(String(k) => v for (k, v) in pairs(p.thr)),
        )
    end
    out = Dict{String,Any}(
        "models" => models,
        "pilot" => pil,
        "trims" => trims,
        "estimated_hours" => est,
        "theory_window" => Dict(
            "alpha_bound" => alpha64,
            "T_proven" => 1 / (8alpha64),
            "T" => Tth,
            "exact_max_bias" => wth.bias,
            "bias_allowance" => bth,
            "sd_coefficient" => wth.sd,
        ),
    )
    mkpath("runs/numerics/gates")
    open("runs/numerics/gates/design.json", "w") do io
        println(io, S.to_json(out))
    end
    println(
        "wrote runs/numerics/gates/design.json; trims: ",
        isempty(trims) ? "none" : join(trims, "; "),
    )
end

"Throughput constants recorded by the learner gate (empty if absent)."
function S_json_throughput(path)
    isfile(path) || return Dict{String,Float64}()
    txt = read(path, String)
    d = Dict{String,Float64}()
    for key in (
        "sample_ns_per_qubit_shot_thread",
        "pair_ns_per_shot_pair_thread",
        "estimate_us_per_pair_checkpoint_thread",
    )
        mt = match(Regex("\"$key\": ([0-9.eE+-]+)"), txt)
        mt === nothing || (d[key] = parse(Float64, mt.captures[1]))
    end
    return d
end

main(ARGS)
