# Run one campaign from its frozen TOML configuration.
#
# Usage: julia --project=. -t auto scripts/numerics/run_campaign.jl CONFIG [--resume] [--root DIR]
#
# Units are (campaign, n, replicate); each writes runs/numerics/<name>/nNNNN_rRR/
# (metrics.tsv, edges.tsv, kept.tsv, physical.tsv, pulls.tsv, clusters.tsv,
# unit.toml, DONE). With --resume finished units are skipped. The campaign
# directory gets a COMPLETE marker when every unit is done.

using LearningLindbladian
using LinearAlgebra

const S = LearningLindbladian.Scale

function main(args)
    config = nothing
    resume = false
    root = "runs/numerics"
    k = 1
    while k <= length(args)
        a = args[k]
        if a == "--resume"
            resume = true
            k += 1
        elseif a == "--root"
            root = args[k+1]
            k += 2
        elseif startswith(a, "--")
            error("unknown option $a")
        else
            config = a
            k += 1
        end
    end
    config === nothing && error("usage: run_campaign.jl CONFIG [--resume] [--root DIR]")
    BLAS.set_num_threads(1)
    cfg = S.load_campaign(config)
    println(
        "campaign $(cfg.name): $(length(S.campaign_units(cfg))) units, threads $(Threads.nthreads())",
    )
    S.run_campaign(cfg; root, resume)
end

main(ARGS)
