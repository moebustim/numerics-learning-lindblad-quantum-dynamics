# Round two design phase: apply round one's design rule to the
# round-two campaigns and freeze their configurations.
#
#   julia --project=. scripts/numerics/design_freeze_r2.jl --configs
#       designs from the exact table and the cluster ladder; writes the six configs
#       with the untrimmed plan (needed by the pilots)
#   julia --project=. scripts/numerics/design_freeze_r2.jl --plan
#       after the pilots: proven_window's largest checkpoint from the predicted
#       exact-recovery sample count, throughput constants from the pilots, the
#       trimming order, and config/numerics/campaigns_r2.toml
#
# The rule (round one, `design_freeze.jl`, applied again): the allowance b is set from
# the exact worst-coordinate bias over the family's design instances (rounded UP to
# two significant digits); a window is admissible if b <= min(0.01, z_min sd / (5 sqrt(N_max))),
# sd the largest exact single-shot sd of a pair local sum over the instances, z_min
# the decision constant at the campaign's smallest size, N_max the campaign's largest
# checkpoint; the largest admissible window on the 0.01 grid is taken. For tail_chain
# the projected largest cluster at the planned shots (256 sites x 1e8) must also be
# at most 24 (ladder of windows and ranges, kick-only histograms at n = 256).

using LearningLindbladian
using Printf
using TOML

const S = LearningLindbladian.Scale
const OUT = "runs/numerics/r2_design"
const TABLE = "reproducibility/data/numerics/design_bias_variance.tsv"
const DELTA = 0.05
const BUDGET_HOURS = 12.0
const DESIGN2 = ([0.4, 1.0], [0.8, 0.2])
const DESIGN3 = ([0.2, 0.6, 1.0], [0.6, 0.3, 0.1])
const HALF = [
    100_000,
    300_000,
    1_000_000,
    3_000_000,
    10_000_000,
    30_000_000,
    100_000_000,
    300_000_000,
    1_000_000_000,
    3_000_000_000,
    10_000_000_000,
]
const FINE = [
    100_000,
    1_000_000,
    3_000_000,
    10_000_000,
    12_600_000,
    15_800_000,
    20_000_000,
    25_100_000,
    31_600_000,
    39_800_000,
    50_100_000,
    63_100_000,
    79_400_000,
    100_000_000,
]
const SEED = Dict(
    "rr3_fine" => 360001,
    "tails_a" => 370001,
    "tails_b" => 380001,
    "rate_deg3" => 390001,
    "proven_window" => 400001,
    "transfer" => 410001,
)
const MODEL_SEED = Dict(
    "rr3_fine" => 3000,
    "tails_a" => 4001,
    "tails_b" => 4002,
    "rate_deg3" => 5001,
    "proven_window" => 101,
    "transfer" => 6000,
)
const CLUSTER_LIMIT = 24
const TAIL_POWER = Dict("tails_a" => 1.5, "tails_b" => 2.0)
const TAIL_SIZES = [16, 64, 256]
const TAIL_MAXSHOTS = Dict(64 => 100_000_000, 256 => 100_000_000)
const RUN_ORDER = ["transfer", "proven_window", "rate_deg3", "tails_b", "tails_a", "rr3_fine"]

# ------------------------------------------------------------------ table and rule

function read_table(path = TABLE)
    header, rows = S.read_tsv(path)
    c = Dict(h => k for (k, h) in enumerate(header))
    [
        (
            model = r[c["model"]],
            instance = r[c["instance"]],
            T = parse(Float64, r[c["T"]]),
            degree = parse(Int, r[c["degree"]]),
            bias = parse(Float64, r[c["max_bias"]]),
            sd = parse(Float64, r[c["sd_pair_max"]]),
        ) for r in rows
    ]
end

"Rows of a design family: model name, and for tail_chain the power tag in the instance name."
family(tab, model; power = nothing) = filter(tab) do r
    r.model == model || return false
    power === nothing && return true
    occursin(power == 1.5 ? "_p1.5_" : "_p2_", r.instance)
end

function window_stats(rows, T, degree)
    rs = filter(r -> r.degree == degree && abs(r.T - T) < 1e-9, rows)
    isempty(rs) && error("no table rows at T = $T, degree $degree")
    (
        bias = maximum(r.bias for r in rs),
        sd = maximum(r.sd for r in rs),
        instances = sort!(unique(r.instance for r in rs)),
    )
end

allowance(bias) = ceil(bias; sigdigits = 2)
bcap(sd, zmin, Nmax) = min(0.01, zmin * sd / (5 * sqrt(Nmax)))

zof(n) = S.zvalue(S.ncandidates(n), DELTA)

# ------------------------------------------------------------------ designs

function designs()
    tab = read_table()
    d = Dict{String,Any}()
    log = String[]
    note(s) = (println(s); push!(log, s))
    # copied designs
    rr3 = TOML.parsefile("config/numerics/struct_rr3.toml")
    grid = TOML.parsefile("config/numerics/coef_grid.toml")
    th = TOML.parsefile("config/numerics/theory_window.toml")
    for (name, src, fam) in (("rr3_fine", rr3, "struct_rr3"), ("transfer", grid, "struct_rr3"))
        w = window_stats(family(tab, fam), src["T"], src["degree"])
        d[name] = Dict{String,Any}(
            "T" => src["T"],
            "degree" => src["degree"],
            "b" => src["bias_allowance"],
            "exact_bias_max" => w.bias,
            "sd" => w.sd,
            "instances" => w.instances,
            "family" => fam,
        )
        note(
            @sprintf(
                "%s: copied T %.2f, degree %d, b %.5f; exact bias of %s at this design %.5f",
                name,
                src["T"],
                src["degree"],
                src["bias_allowance"],
                fam,
                w.bias
            )
        )
    end
    # proven_window: window of theory_window, allowance from the rule
    w = window_stats(family(tab, "coef_grid"), th["T"], th["degree"])
    b = allowance(w.bias)
    d["proven_window"] = Dict{String,Any}(
        "T" => th["T"],
        "degree" => th["degree"],
        "b" => b,
        "exact_bias_max" => w.bias,
        "sd" => w.sd,
        "instances" => w.instances,
        "family" => "coef_grid",
    )
    note(
        @sprintf(
            "proven_window: T %.2f (theory_window), exact bias %.3e, b %.5f",
            th["T"],
            w.bias,
            b
        )
    )
    # rate_deg3: coef_grid, degree 3, T <= round one's, bias <= sd / (3 sqrt(N_max)) and the general rule
    fam = family(tab, "coef_grid")
    Nmax = HALF[end]
    best = nothing
    for T in sort!(unique(r.T for r in fam if r.degree == 3))
        T <= grid["T"] + 1e-12 || continue
        w = window_stats(fam, T, 3)
        b = allowance(w.bias)
        ok = b <= bcap(w.sd, zof(16), Nmax) && w.bias <= w.sd / sqrt(Nmax) / 3
        ok && (best = (; T, w, b))
    end
    best === nothing && error("rate_deg3: no admissible window")
    d["rate_deg3"] = Dict{String,Any}(
        "T" => best.T,
        "degree" => 3,
        "b" => best.b,
        "exact_bias_max" => best.w.bias,
        "sd" => best.w.sd,
        "instances" => best.w.instances,
        "family" => "coef_grid",
    )
    note(
        @sprintf(
            "rate_deg3: T %.2f, exact bias %.3e, b %.6f, sd %.1f (sd/(3 sqrt(1e10)) = %.3e)",
            best.T,
            best.w.bias,
            best.b,
            best.w.sd,
            best.w.sd / sqrt(Nmax) / 3
        )
    )
    # tails: ladder of (T, R, degree)
    _, lrows = S.read_tsv(joinpath(OUT, "cluster_ladder.tsv"))
    lh, _ = S.read_tsv(joinpath(OUT, "cluster_ladder.tsv"))
    lc = Dict(h => k for (k, h) in enumerate(lh))
    lad = [
        (
            p = parse(Float64, r[lc["power"]]),
            R = parse(Int, r[lc["range"]]),
            T = parse(Float64, r[lc["T"]]),
            kproj = parse(Float64, r[lc["projected_1e8"]]),
        ) for r in lrows
    ]
    for name in ("tails_a", "tails_b")
        p = TAIL_POWER[name]
        fam = family(tab, "tail_chain"; power = p)
        cands = []
        for l in lad
            l.p == p || continue
            l.kproj <= CLUSTER_LIMIT || continue
            for deg in (2, 3)
                w = window_stats(fam, l.T, deg)
                b = allowance(w.bias)
                b <= bcap(w.sd, zof(16), Nmax) || continue
                push!(cands, (; T = l.T, R = l.R, degree = deg, w, b, kproj = l.kproj))
            end
        end
        isempty(cands) && error("$name: no admissible (T, R, degree)")
        # largest window; then largest range; then degree 2 (smaller variance)
        sort!(cands; by = c -> (c.T, c.R, -c.degree), rev = true)
        c = first(cands)
        d[name] = Dict{String,Any}(
            "T" => c.T,
            "degree" => c.degree,
            "b" => c.b,
            "exact_bias_max" => c.w.bias,
            "sd" => c.w.sd,
            "instances" => c.w.instances,
            "family" => "tail_chain",
            "tail_range" => c.R,
            "ladder_projected" => c.kproj,
        )
        note(
            @sprintf(
                "%s (p = %.1f): T %.2f, R %d, degree %d, exact bias %.3e, b %.6f, sd %.1f, ladder projection %.1f at 256 x 1e8",
                name,
                p,
                c.T,
                c.R,
                c.degree,
                c.w.bias,
                c.b,
                c.w.sd,
                c.kproj
            )
        )
    end
    return d, log
end

# ------------------------------------------------------------------ configs

function config_dict(name, des; replicates, checkpoints, sizes, max_shots = Dict{Int,Int}())
    nf, sf = des["degree"] == 3 ? DESIGN3 : DESIGN2
    model = Dict(
        "rr3_fine" => "struct_rr3",
        "transfer" => "struct_rr3",
        "proven_window" => "coef_grid",
        "rate_deg3" => "coef_grid",
        "tails_a" => "tail_chain",
        "tails_b" => "tail_chain",
    )[name]
    c = Dict{String,Any}(
        "name" => name,
        "model" => model,
        "model_seed" => MODEL_SEED[name],
        "instance" => model == "struct_rr3" ? "per_replicate" : "fixed",
        "sizes" => sizes,
        "replicates" => replicates,
        "seed" => SEED[name],
        "T" => des["T"],
        "node_fractions" => nf,
        "shot_fractions" => sf,
        "degree" => des["degree"],
        "checkpoints" => checkpoints,
        "delta" => DELTA,
        "bias_allowance" => des["b"],
        "chunk_size" => 4096,
        "batch_chunks" => 16,
    )
    if model == "tail_chain"
        c["tail_power"] = TAIL_POWER[name]
        c["tail_range"] = des["tail_range"]
    end
    isempty(max_shots) || (c["max_shots"] = Dict(string(k) => v for (k, v) in max_shots))
    return c
end

function write_config(c)
    open("config/numerics/$(c["name"]).toml", "w") do io
        println(io, "# Round two, frozen by scripts/numerics/design_freeze_r2.jl. Do not edit.")
        TOML.print(io, c; sorted = true)
    end
end

"Untrimmed plan. `pw_checkpoints` is proven_window's list (set by --plan)."
function untrimmed(d; pw_checkpoints = HALF[1:findfirst(==(3_000_000_000), HALF)])
    Dict(
        "rr3_fine" => config_dict(
            "rr3_fine",
            d["rr3_fine"];
            sizes = [16, 64, 256, 1024],
            replicates = [8, 8, 6, 4],
            checkpoints = FINE,
        ),
        "tails_a" => config_dict(
            "tails_a",
            d["tails_a"];
            sizes = TAIL_SIZES,
            replicates = [3, 3, 3],
            checkpoints = HALF,
            max_shots = TAIL_MAXSHOTS,
        ),
        "tails_b" => config_dict(
            "tails_b",
            d["tails_b"];
            sizes = TAIL_SIZES,
            replicates = [3, 3, 3],
            checkpoints = HALF,
            max_shots = TAIL_MAXSHOTS,
        ),
        "rate_deg3" => config_dict(
            "rate_deg3",
            d["rate_deg3"];
            sizes = [16],
            replicates = [4],
            checkpoints = HALF,
        ),
        "proven_window" => config_dict(
            "proven_window",
            d["proven_window"];
            sizes = [64],
            replicates = [3],
            checkpoints = pw_checkpoints,
        ),
        "transfer" => config_dict(
            "transfer",
            d["transfer"];
            sizes = [64],
            replicates = [3],
            checkpoints = HALF[1:findfirst(==(1_000_000_000), HALF)],
        ),
    )
end

# ------------------------------------------------------------------ plan

pilot_info(name) = TOML.parsefile(joinpath(OUT, "pilot_$name.toml"))

"proven_window: N at which every true local sum clears 2 nu = 2 (z se + b), se = C / sqrt(N)."
function predict_exact(d)
    th = TOML.parsefile("config/numerics/theory_window.toml")
    m = S.coef_grid_model(isqrt(th["sizes"][1]); seed = th["model_seed"])
    t = S.true_chi(m)
    y1 = S.true_local_sums(t)
    ymin = minimum(
        abs(x) for x in vcat(vec(y1), [x for (_, C) in t.pair for x in vec(C[2:16, 2:16])]) if
        abs(x) > 1e-12
    )
    C = pilot_info("proven_window")["se_constant"]
    z = zof(th["sizes"][1])
    b = d["proven_window"]["b"]
    N = (2z * C / (ymin - 2b))^2
    return (; N, ymin, C, z, b)
end

function plan(d)
    pred = predict_exact(d)
    target = max(2e9, 1.5 * pred.N)
    k = findfirst(>=(target), HALF)
    k === nothing && error("proven_window: predicted N beyond 1e10")
    pw = HALF[1:k]
    @printf(
        "proven_window: ymin %.5f, C %.1f, z %.3f, b %.5f -> predicted exact N %.3g; largest checkpoint %.3g\n",
        pred.ymin,
        pred.C,
        pred.z,
        pred.b,
        pred.N,
        pw[end]
    )
    cfgs = untrimmed(d; pw_checkpoints = pw)
    # throughput: each campaign's own pilot; rr3_fine also the n = 1024 probe (max)
    keys_ = (
        "sample_ns_per_qubit_shot_thread",
        "pair_ns_per_shot_pair_thread",
        "estimate_us_per_pair_checkpoint_thread",
    )
    thr = Dict{String,Any}()
    threads = 0
    for name in RUN_ORDER
        p = pilot_info(name)
        threads = p["threads"]
        t = Dict{String,Any}(k => p[k] for k in keys_)
        if name == "rr3_fine" && isfile(joinpath(OUT, "probe1024.toml"))
            q = TOML.parsefile(joinpath(OUT, "probe1024.toml"))
            for k in keys_
                t[k] = max(t[k], q[k])
            end
        end
        t["threads"] = threads
        thr[name] =
            Dict{String,Any}(k => (v isa Float64 ? round(v; sigdigits = 4) : v) for (k, v) in t)
    end
    glob = Dict{String,Any}("threads" => threads)
    for k in keys_
        glob[k] = maximum(thr[n][k] for n in RUN_ORDER)
    end
    function estimate()
        tot = 0.0
        mkpath(joinpath(OUT, "plan_tmp"))
        for name in RUN_ORDER
            p = joinpath(OUT, "plan_tmp", "$name.toml")
            open(io -> TOML.print(io, cfgs[name]; sorted = true), p, "w")
            tot += S.plan_hours(S.load_campaign(p), thr[name])[2]
        end
        tot
    end
    limit = 0.8 * BUDGET_HOURS
    steps = [
        (
            "rr3_fine replicates at 1024: 4 -> 3",
            () -> (cfgs["rr3_fine"]["replicates"] = [8, 8, 6, 3]),
        ),
        (
            "rr3_fine replicates at 1024: 3 -> 2",
            () -> (cfgs["rr3_fine"]["replicates"] = [8, 8, 6, 2]),
        ),
        (
            "tails_a, tails_b replicates: 3 -> 2",
            () -> (
                cfgs["tails_a"]["replicates"] = [2, 2, 2];
                cfgs["tails_b"]["replicates"] = [2, 2, 2]
            ),
        ),
        ("rate_deg3 replicates: 4 -> 3", () -> (cfgs["rate_deg3"]["replicates"] = [3])),
        ("rate_deg3 replicates: 3 -> 2", () -> (cfgs["rate_deg3"]["replicates"] = [2])),
        ("proven_window replicates: 3 -> 2", () -> (cfgs["proven_window"]["replicates"] = [2])),
        ("transfer replicates: 3 -> 2", () -> (cfgs["transfer"]["replicates"] = [2])),
        (
            "deep 16-site tails runs: 1e10 -> 3e9",
            () -> for n in ("tails_a", "tails_b")
                cfgs[n]["max_shots"]["16"] = 3_000_000_000
            end,
        ),
        (
            "rate_deg3 largest N: 1e10 -> 3e9",
            () -> (cfgs["rate_deg3"]["checkpoints"] = HALF[1:(end-1)]),
        ),
    ]
    est = estimate()
    @printf("untrimmed estimate %.2f h (limit %.2f h of %.1f h)\n", est, limit, BUDGET_HOURS)
    trims = String[]
    for (label, f!) in steps
        est <= limit && break
        f!()
        est = estimate()
        push!(trims, label)
        @printf("trim: %s -> %.2f h\n", label, est)
    end
    est <= limit || error("plan does not fit the budget after every trim")
    rm(joinpath(OUT, "plan_tmp"); recursive = true)
    for name in RUN_ORDER
        write_config(cfgs[name])
    end
    list = Dict{String,Any}(
        "budget_hours" => BUDGET_HOURS,
        "throughput" => glob,
        "trimmed" => trims,
        "campaign" => [
            Dict{String,Any}(
                "name" => n,
                "config" => "config/numerics/$n.toml",
                "required" => true,
                "throughput" => thr[n],
            ) for n in RUN_ORDER
        ],
    )
    open("config/numerics/campaigns_r2.toml", "w") do io
        println(
            io,
            "# Round two, frozen by scripts/numerics/design_freeze_r2.jl. Order = run order.",
        )
        println(
            io,
            "# Per-campaign [campaign.throughput] (from that campaign's pilot) overrides [throughput] in run_all --plan.",
        )
        TOML.print(io, list)
    end
    open(joinpath(OUT, "proven_window_prediction.toml"), "w") do io
        TOML.print(
            io,
            Dict(
                "predicted_exact_N" => pred.N,
                "smallest_true_local_sum" => pred.ymin,
                "se_constant" => pred.C,
                "z" => pred.z,
                "bias_allowance" => pred.b,
                "largest_checkpoint" => pw[end],
                "formula" => "N = (2 z C / (ymin - 2 b))^2",
            ),
        )
    end
    @printf("estimated %.2f h; trims: %s\n", est, isempty(trims) ? "none" : join(trims, "; "))
end

function main(args)
    d, log = designs()
    open(joinpath(OUT, "designs.toml"), "w") do io
        TOML.print(io, Dict("design" => d, "log" => log); sorted = true)
    end
    if "--configs" in args
        cfgs = untrimmed(d)
        for name in RUN_ORDER
            write_config(cfgs[name])
        end
        println("wrote the six configurations (untrimmed)")
    elseif "--plan" in args
        plan(d)
    else
        error("usage: --configs | --plan")
    end
end

main(ARGS)
