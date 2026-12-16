# Run every campaign listed in config/numerics/campaigns.toml, in order, or
# estimate the compute they need.
#
# Usage:
#   julia --project=. -t auto scripts/numerics/run_all.jl [--resume] [--root DIR] [--campaigns FILE]
#   julia --project=. scripts/numerics/run_all.jl --plan --out FILE [--campaigns FILE]
#
# campaigns.toml:
#   budget_hours = 8.0                       # compute budget of the local campaign phase
#   [throughput]                             # measured constants used by --plan
#   threads = 16
#   sample_ns_per_qubit_shot_thread = 150.0
#   pair_ns_per_shot_pair_thread = 1.1
#   estimate_us_per_pair_checkpoint_thread = 25.0
#   [[campaign]]
#   name = "coef_grid"
#   config = "config/numerics/coef_grid.toml"
#   required = true
#   [campaign.throughput]                    # optional, overrides [throughput] for this campaign (--plan)
#
# Round two: --campaigns config/numerics/campaigns_r2.toml (same layout).
#
# A failing required campaign stops the run (it stays resumable); a failing
# optional campaign is reported and skipped.

using LearningLindbladian
using LinearAlgebra
using Printf
using TOML

const S = LearningLindbladian.Scale

function main(args)
    plan = false
    out = nothing
    resume = false
    root = "runs/numerics"
    list = "config/numerics/campaigns.toml"
    k = 1
    while k <= length(args)
        a = args[k]
        if a == "--plan"
            plan = true
            k += 1
        elseif a == "--out"
            out = args[k+1]
            k += 2
        elseif a == "--resume"
            resume = true
            k += 1
        elseif a == "--root"
            root = args[k+1]
            k += 2
        elseif a == "--campaigns"
            list = args[k+1]
            k += 2
        else
            error("unknown argument $a")
        end
    end
    d = TOML.parsefile(list)
    entries = get(d, "campaign", Any[])
    isempty(entries) && error("$list lists no campaign")
    base = dirname(dirname(dirname(abspath(list))))   # repository root for relative config paths
    cfgpath(e) =
        isabspath(e["config"]) ? e["config"] :
        (isfile(e["config"]) ? e["config"] : joinpath(base, e["config"]))
    if plan
        out === nothing && error("--plan needs --out FILE")
        thr = get(d, "throughput", Dict{String,Any}())
        budget = Float64(get(d, "budget_hours", NaN))
        camps = []
        total = 0.0
        for e in entries
            cfg = S.load_campaign(cfgpath(e))
            # optional per-campaign constants (campaigns_r2.toml: [campaign.throughput]) override [throughput]
            units, hours = S.plan_hours(
                cfg,
                merge(Dict{String,Any}(thr), get(e, "throughput", Dict{String,Any}())),
            )
            total += hours
            push!(
                camps,
                (
                    name = e["name"],
                    required = Bool(get(e, "required", false)),
                    units = units,
                    estimated_hours = hours,
                ),
            )
            @printf(
                "%-16s %-8s %4d units  %8.2f h\n",
                e["name"],
                get(e, "required", false) ? "required" : "optional",
                units,
                hours
            )
        end
        @printf("total %.2f h of a %.2f h budget\n", total, budget)
        mkpath(dirname(abspath(out)))
        open(out, "w") do io
            println(
                io,
                S.to_json((
                    budget_hours = budget,
                    estimated_hours = total,
                    campaigns = camps,
                    throughput = Dict(String(k) => v for (k, v) in thr),
                )),
            )
        end
        return 0
    end
    BLAS.set_num_threads(1)
    failed = String[]
    for e in entries
        cfg = S.load_campaign(cfgpath(e))
        println("campaign $(cfg.name): $(length(S.campaign_units(cfg))) units")
        flush(stdout)
        try
            S.run_campaign(cfg; root, resume)
        catch err
            if get(e, "required", false)
                rethrow()
            end
            println("optional campaign $(cfg.name) failed: ", sprint(showerror, err))
            push!(failed, cfg.name)
        end
    end
    isempty(failed) || println("optional campaigns not completed: ", join(failed, ", "))
    return 0
end

exit(main(ARGS))
