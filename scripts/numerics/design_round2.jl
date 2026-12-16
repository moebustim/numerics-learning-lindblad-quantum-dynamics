# Round two design summary. Runs no simulation: reads the frozen
# configurations, config/numerics/campaigns_r2.toml, the exact design table and the
# pilot outputs under runs/numerics/r2_design/, and writes the design JSON.
#
# Usage: julia --project=. scripts/numerics/design_round2.jl --out FILE

using LearningLindbladian
using TOML

const S = LearningLindbladian.Scale
const OUT = "runs/numerics/r2_design"
const TABLE = "reproducibility/data/numerics/design_bias_variance.tsv"
const NAMES = ["rr3_fine", "tails_a", "tails_b", "rate_deg3", "proven_window", "transfer"]

function table_rows()
    header, rows = S.read_tsv(TABLE)
    c = Dict(h => k for (k, h) in enumerate(header))
    [
        (
            model = r[c["model"]],
            instance = r[c["instance"]],
            T = parse(Float64, r[c["T"]]),
            degree = parse(Int, r[c["degree"]]),
            bias = parse(Float64, r[c["max_bias"]]),
        ) for r in rows
    ]
end

"Largest exact bias over the design instances of the family the campaign runs, at its window and degree."
function exact_bias_max(tab, cfg)
    model = cfg.model
    tag = model == "tail_chain" ? (Float64(cfg.raw["tail_power"]) == 1.5 ? "_p1.5_" : "_p2_") : ""
    rs = filter(
        r ->
            r.model == model &&
            occursin(tag, r.instance) &&
            r.degree == cfg.degree &&
            abs(r.T - cfg.T) < 1e-9,
        tab,
    )
    isempty(rs) &&
        error("$(cfg.name): no design rows for $model at T = $(cfg.T), degree $(cfg.degree)")
    return maximum(r.bias for r in rs)
end

function main(args)
    k = findfirst(==("--out"), args)
    k === nothing && error("usage: design_round2.jl --out FILE")
    out = args[k+1]
    list = TOML.parsefile("config/numerics/campaigns_r2.toml")
    entries = Dict(e["name"] => e for e in list["campaign"])
    tab = table_rows()
    camps = Dict{String,Any}()
    threads = 0
    for name in NAMES
        cfg = S.load_campaign(entries[name]["config"])
        p = TOML.parsefile(joinpath(OUT, "pilot_$name.toml"))
        threads = p["threads"]
        _, hrows = S.read_tsv(joinpath(OUT, "pilot_$name.clusters.tsv"))
        hist = [parse(Int, r[2]) for r in hrows]
        # round one's projection: the pilot histogram scaled to the planned qubit-shots of each
        # size (n x its largest checkpoint after max_shots), capped at n (a cluster cannot hold
        # more qubits than the system has); the campaign's value is the largest over its sizes
        proj = 0.0
        qs = 0.0
        for n in cfg.sizes
            q = n * maximum(S.unit_checkpoints(cfg, n))
            k = try
                S.project_max_cluster(hist, q / (p["n"] * p["N"])).kproj
            catch err
                NaN
            end
            k = isnan(k) ? Float64(n) : min(k, Float64(n))
            k > proj && (proj = k; qs = q)
        end
        Nmax = maximum(maximum(S.unit_checkpoints(cfg, n)) for n in cfg.sizes)
        c = Dict{String,Any}(
            "T" => cfg.T,
            "degree" => cfg.degree,
            "bias_allowance" => cfg.b,
            "exact_bias_max" => exact_bias_max(tab, cfg),
            "se_constant" => p["se_constant"],
            "N_max" => Nmax,
            "model" => cfg.model,
            "sizes" => cfg.sizes,
            "replicates" => cfg.replicates,
            "pilot" => Dict{String,Any}(
                "pull_rms" => p["pull_rms"],
                "pull_max" => p["pull_max"],
                "z" => p["z"],
                "max_cluster" => p["max_cluster"],
                "projected_max_cluster" => proj,
                "n" => p["n"],
                "N" => p["N"],
                "projection_qubit_shots" => qs,
                "excess_max" => p["excess_max"],
            ),
        )
        cfg.model == "tail_chain" &&
            (c["tail_range"] = Int(cfg.raw["tail_range"]); c["tail_power"] = cfg.raw["tail_power"])
        if name == "proven_window"
            pr = TOML.parsefile(joinpath(OUT, "proven_window_prediction.toml"))
            c["predicted_exact_N"] = pr["predicted_exact_N"]
            c["prediction_inputs"] = Dict(
                k => pr[k] for k in
                ("smallest_true_local_sum", "se_constant", "z", "bias_allowance", "formula")
            )
        end
        camps[name] = c
    end
    res = Dict{String,Any}(
        "frozen" => true,
        "threads" => threads,
        "campaigns" => camps,
        "trimmed" => String.(get(list, "trimmed", String[])),
        "budget_hours" => list["budget_hours"],
    )
    mkpath(dirname(abspath(out)))
    open(out, "w") do io
        println(io, S.to_json(res))
    end
    println("wrote $out")
    return 0
end

exit(main(ARGS))
