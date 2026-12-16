# E_loc of the zero estimate, ||(2h, G)||_loc,1 of the true instance, for the
# coef_grid and struct_rr3 instances (instance = "fixed": one per n).
# Same per-site sums as Scale.error_metrics (loc1_phys) with the estimate set to 0.
# Usage: julia --project=. scripts/numerics/zero_estimate.jl OUT.tsv
using LearningLindbladian, Printf
const S = LearningLindbladian.Scale
function zero_eloc(m)
    truth = S.true_chi(m)
    n = truth.n
    site = zeros(n)
    Z16 = zeros(ComplexF64, 16, 16)
    for ((i, j), T) in truth.pair
        sp, _ = S._pair_phys_err(Z16, T)
        site[i] += sp
        site[j] += sp
    end
    z = zeros(ComplexF64, 16)
    for i = 1:n
        sp, _ = S._site_phys_err(z, view(truth.site, :, i))
        site[i] += sp
    end
    return maximum(site)
end
out = ARGS[1]
open(out, "w") do io
    println(io, "campaign\tn\tmodel_seed\teloc_zero")
    for name in ("coef_grid", "struct_rr3")
        cfg = S.load_campaign(joinpath("config/numerics", name * ".toml"))
        for n in cfg.sizes
            v = zero_eloc(S.campaign_model(cfg, n, 1))
            @printf(io, "%s\t%d\t%d\t%.10g\n", name, n, cfg.model_seed, v)
        end
    end
end
print(read(out, String))
