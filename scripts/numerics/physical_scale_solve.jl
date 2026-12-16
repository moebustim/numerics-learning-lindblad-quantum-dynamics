# Worker of physical_scale.jl: one SDP of prop:local-norm-physical-projection in its
# own process, so that the parent can stop it at the time limit without touching the
# solver's settings.
#
# Usage: julia --project=. -t 1 scripts/numerics/physical_scale_solve.jl IN.jls OUT.jls
#   IN.jls  : Dict("n", "h", "G", "alpha_bar") (Serialization)
#   OUT.jls : Dict with "ok", "status", "primal", "seconds", "hamiltonian", "dissipative",
#             "model", diagnostics. OUT.jls.started holds the time.time() at which the
#             timed solve began (after a warm-up solve on a two-qubit instance, so that
#             compilation is not counted).
#
# Solver and settings are those of round one (physical_study.jl):
# project_to_local_lindbladian(result; alpha_bar) with default tolerance (1e-7),
# default iteration limit, refinement = :none, BLAS on one thread.

using LearningLindbladian
using LinearAlgebra
using Serialization

const LL = LearningLindbladian

function to_result(n, h, G)
    ptm = PTMDerivativeEstimate(n, 2, Dict{PauliPair,Float64}())
    chi, _, _ = LL._canonical_chi(h, G)
    return CoefficientLearningResult(n, 2, ptm, Dict{PauliPair,ComplexF64}(), chi, h, G, 0.0)
end

function main()
    inp, outp = ARGS[1], ARGS[2]
    BLAS.set_num_threads(1)
    d = deserialize(inp)
    # warm-up (compilation) on a small instance; not timed
    hw = Dict(PauliWord([1], "X") => 0.1)
    Gw = Dict{PauliPair,ComplexF64}(
        (PauliWord([1], "Z"), PauliWord([1], "Z")) => 0.1 + 0im,
        (PauliWord([1, 2], "ZZ"), PauliWord([1, 2], "ZZ")) => -0.01 + 0im,
    )
    project_to_local_lindbladian(to_result(2, hw, Gw); alpha_bar = 1.0)
    res = to_result(d["n"], d["h"], d["G"])
    t0 = time()
    write(outp * ".started", string(t0))
    out = Dict{String,Any}()
    try
        p = project_to_local_lindbladian(res; alpha_bar = d["alpha_bar"])
        out["seconds"] = time() - t0
        out["ok"] = true
        out["status"] = p.projection_termination_status
        out["primal"] = p.projection_primal_status
        out["hamiltonian"] = p.hamiltonian
        out["dissipative"] = p.dissipative
        out["model"] = p.model
        out["min_block_eig_solver"] = p.minimum_solver_block_eigenvalue
        out["objective"] = p.objective_value
        out["trace_budget_violation"] = p.trace_budget_violation
        out["reconstruction_residual"] = p.model_dissipative_reconstruction_residual
    catch err
        out["seconds"] = time() - t0
        out["ok"] = false
        out["status"] = sprint(showerror, err)
        out["primal"] = ""
    end
    serialize(outp * ".tmp", out)
    mv(outp * ".tmp", outp; force = true)
end

main()
