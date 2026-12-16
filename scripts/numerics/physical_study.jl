# Sitewise SDP projection of the thresholded
# estimate and long-time prediction with the projected generator, 3 x 3 grid.
#
# Usage: julia --project=. -t auto scripts/numerics/physical_study.jl
#            [--config config/numerics/physical.toml] [--out runs/numerics/gates/physical.json]
#            [--tables reproducibility/data/numerics] [--replicates R] [--no-tables]
#
# 1. For every replicate the shared streaming learner (Scale.run_learner) runs to
#    each checkpoint; the thresholded recovery is mapped to (h, G)
#    with the paper's Psi, packed into the package's CoefficientLearningResult and
#    projected with `project_to_local_lindbladian` (alpha_bar = alpha_bound rounded
#    up to one decimal, no refinement).
# 2. Recorded per replicate and checkpoint: sitewise (2h, G) error before and after,
#    the smallest eigenvalue of G restricted to each pair of qubits (all 36 pairs,
#    the regions of the SDP) before and after, solver status and time.
# 3. Prediction: three product states evolved to t = 20 T under the true generator
#    and under each replicate's projected generator (last checkpoint). The master
#    equation is integrated by RK4 on the full 512 x 512 density matrix with the
#    generator assembled from the models' local terms (two-site superoperators).
#    The integrator is checked against QuantumOptics' master equation (the
#    package's backend) on the true model, and against itself at half the step.
#
# Raw outputs: runs/numerics/physical/. Compact tables: physical_projection.tsv,
# physical_prediction.tsv, physical_curves.tsv (added to manifest.toml).

using LearningLindbladian
using LinearAlgebra
using Printf
using SHA
using TOML
using QuantumOptics

const LL = LearningLindbladian
const S = LL.Scale
const AXC = ('X', 'Y', 'Z')

# ------------------------------------------------------------------ chi -> (h, G)

_w1(i, p) = PauliWord([i], string(AXC[p]))
function _w2(i, j, pi, pj)
    pi == 0 && return _w1(j, pj)
    pj == 0 && return _w1(i, pi)
    return PauliWord([i, j], string(AXC[pi], AXC[pj]))
end

"(h, G) of a chi table with the paper's Psi and symmetrization (as Scale's error metrics)."
function chi_to_hG(chi::S.ChiTable)
    h = Dict{PauliWord,Float64}()
    G = Dict{PauliPair,ComplexF64}()
    for i = 1:chi.n
        c = view(chi.site, :, i)
        for p = 1:3
            v = S.site_h(c, p)
            v != 0 && (h[_w1(i, p)] = v)
            for q = 1:3
                g = S.site_G(c, p, q)
                g != 0 && (G[(_w1(i, p), _w1(i, q))] = g)
            end
        end
    end
    for ((i, j), C) in chi.pair
        i < j || error("pair keys must be ordered")
        for pi = 1:3, pj = 1:3
            v = S.pair_h(C, pi, pj)
            v != 0 && (h[_w2(i, j, pi, pj)] = get(h, _w2(i, j, pi, pj), 0.0) + v)
        end
        for c = 2:16, r = 2:16
            S.is_pair_G(r, c) || continue
            g = S.pair_G(C, r, c)
            g == 0 && continue
            (pi, qi) = divrem(r - 1, 4)
            (pj, qj) = divrem(c - 1, 4)
            key = (_w2(i, j, pi, pj), _w2(i, j, qi, qj))
            G[key] = get(G, key, 0.0im) + g
        end
    end
    return h, G
end

function to_result(n, h, G)
    ptm = PTMDerivativeEstimate(n, 2, Dict{PauliPair,Float64}())
    chi, _, _ = LL._canonical_chi(h, G)
    return CoefficientLearningResult(n, 2, ptm, Dict{PauliPair,ComplexF64}(), chi, h, G, 0.0)
end

"Smallest eigenvalue of G restricted to the 15 Pauli words of each pair of qubits."
function pair_min_eig(n, G; pairs = [(i, j) for i = 1:n for j = (i+1):n])
    m = Inf
    for (i, j) in pairs
        basis = local_pauli_basis([i, j])
        M = [get(G, (a, b), 0.0im) for a in basis, b in basis]
        m = min(m, eigmin(Hermitian((M + M') / 2)))
    end
    return m
end

# ------------------------------------------------------------------ master equation

const PM =
    (ComplexF64[1 0; 0 1], ComplexF64[0 1; 1 0], ComplexF64[0 -im; im 0], ComplexF64[1 0; 0 -1])

"Matrix of a local operator on the ordered region (a, b), site a the fast index."
function region_matrix(op::AbstractLocalOperator, region)
    M = zeros(ComplexF64, 4, 4)
    for term in LL._operator_terms(op)
        f = [PM[1], PM[1]]
        for (s, ax) in zip(term.word.sites, term.word.axes)
            k = findfirst(==(s), region)
            k === nothing && error("operator outside its region")
            f[k] = PM[Int(ax)+1]
        end
        M .+= term.coefficient .* kron(f[2], f[1])
    end
    return M
end

"Two-site superoperators (column-stacked vec of the region's 4 x 4 block) of a LocalLindbladian."
function region_superops(model::LocalLindbladian)
    n = model.nqubits
    ops = vcat(
        [(op, 0.0, false) for op in model.hamiltonian],
        [(j.operator, j.rate, true) for j in model.jumps],
    )
    sites_of(op) = sort!(unique(vcat([collect(t.word.sites) for t in LL._operator_terms(op)]...)))
    pairs = Set{Tuple{Int,Int}}()
    for (op, _, _) in ops
        s = sites_of(op)
        length(s) <= 2 || error("operator beyond two sites")
        length(s) == 2 && push!(pairs, (s[1], s[2]))
    end
    partner = Dict{Int,Tuple{Int,Int}}()
    for i = 1:n
        cand = sort!([p for p in pairs if i in p])
        partner[i] = isempty(cand) ? (i < n ? (i, i + 1) : (i - 1, i)) : first(cand)
    end
    Id = Matrix{ComplexF64}(I, 4, 4)
    sup = Dict{Tuple{Int,Int},Matrix{ComplexF64}}()
    for (op, rate, isjump) in ops
        s = sites_of(op)
        isempty(s) && continue
        region = length(s) == 2 ? (s[1], s[2]) : partner[s[1]]
        A = region_matrix(op, region)
        Sm = get!(() -> zeros(ComplexF64, 16, 16), sup, region)
        if isjump
            rate == 0 && continue
            AdA = A' * A
            Sm .+=
                rate .*
                (kron(conj(A), A) .- 0.5 .* kron(Id, AdA) .- 0.5 .* kron(transpose(AdA), Id))
        else
            Sm .+= -im .* (kron(Id, A) .- kron(transpose(A), Id))
        end
    end
    return [(r, sup[r]) for r in sort!(collect(keys(sup)))]
end

struct Liouvillian
    n::Int
    regions::Vector{Tuple{Int,Int}}
    supers::Vector{Matrix{ComplexF64}}
    rest::Vector{Vector{Int}}     # base indices with the region's bits zero
    offs::Vector{Vector{Int}}     # 4 local offsets
    X::Matrix{ComplexF64}
    Y::Matrix{ComplexF64}
end

function Liouvillian(model::LocalLindbladian)
    n = model.nqubits
    rs = region_superops(model)
    rest = Vector{Int}[]
    offs = Vector{Int}[]
    for ((a, b), _) in rs
        ma, mb = 1 << (a - 1), 1 << (b - 1)
        push!(rest, [x for x = 0:(2^n-1) if x & (ma | mb) == 0])
        push!(offs, [0, ma, mb, ma | mb])
    end
    m = 2^(n - 2)
    return Liouvillian(
        n,
        first.(rs),
        last.(rs),
        rest,
        offs,
        zeros(ComplexF64, 16, m * m),
        zeros(ComplexF64, 16, m * m),
    )
end

"dρ = L(ρ) (overwrites dρ)."
function apply!(dρ::Matrix{ComplexF64}, L::Liouvillian, ρ::Matrix{ComplexF64})
    fill!(dρ, 0)
    X, Y = L.X, L.Y
    @inbounds for k in eachindex(L.regions)
        rest, off = L.rest[k], L.offs[k]
        col = 0
        for rb in rest, rk in rest
            col += 1
            for b = 1:4, a = 1:4
                X[a+4(b-1), col] = ρ[rk+off[a]+1, rb+off[b]+1]
            end
        end
        mul!(Y, L.supers[k], X)
        col = 0
        for rb in rest, rk in rest
            col += 1
            for b = 1:4, a = 1:4
                dρ[rk+off[a]+1, rb+off[b]+1] += Y[a+4(b-1), col]
            end
        end
    end
    return dρ
end

"Tr(P ρ) for a Pauli word given by (sites, codes 1..3)."
function pauli_expect(ρ::AbstractMatrix, sites, codes)
    flip = 0
    for (s, c) in zip(sites, codes)
        c in (1, 2) && (flip |= 1 << (s - 1))
    end
    acc = 0.0im
    @inbounds for a = 0:(size(ρ, 1)-1)
        ph = 1.0 + 0im
        for (s, c) in zip(sites, codes)
            bit = (a >> (s - 1)) & 1
            if c == 3
                bit == 1 && (ph = -ph)
            elseif c == 2
                ph *= bit == 0 ? -im : im
            end
        end
        acc += ph * ρ[(a⊻flip)+1, a+1]
    end
    return real(acc)
end

const STATES = (
    zero = i -> ComplexF64[1, 0],
    plus = i -> ComplexF64[1, 1] / sqrt(2),
    alt = i -> isodd(i) ? ComplexF64[0, 1] : ComplexF64[1, im] / sqrt(2),   # Z- on odd sites, Y+ on even
)

function product_state(n, f)
    ψ = f(1)
    for i = 2:n
        ψ = kron(f(i), ψ)            # site 1 is the fastest index
    end
    return ψ * ψ'
end

function observables(n, edges)
    obs = Tuple{String,Vector{Int},Vector{Int}}[]
    for i = 1:n, c = 1:3
        push!(obs, (string(AXC[c], i), [i], [c]))
    end
    for (i, j) in edges
        push!(obs, (string("Z", i, "Z", j), [i, j], [3, 3]))
    end
    return obs
end

"RK4 to t_max with step dt; expectations every `every` steps. Returns (times, values[obs, time])."
function evolve(L::Liouvillian, ρ0, obs, dt, nsteps, every)
    ρ = copy(ρ0)
    k1, k2, k3, k4, tmp = (similar(ρ) for _ = 1:5)
    times = Float64[]
    vals = Vector{Vector{Float64}}()
    record(t) = (push!(times, t); push!(vals, [pauli_expect(ρ, s, c) for (_, s, c) in obs]))
    record(0.0)
    for step = 1:nsteps
        apply!(k1, L, ρ)
        @. tmp = ρ + (dt / 2) * k1
        apply!(k2, L, tmp)
        @. tmp = ρ + (dt / 2) * k2
        apply!(k3, L, tmp)
        @. tmp = ρ + dt * k3
        apply!(k4, L, tmp)
        @. ρ += (dt / 6) * (k1 + 2k2 + 2k3 + k4)
        step % every == 0 && record(step * dt)
    end
    return times, reduce(hcat, vals)
end

"QuantumOptics master equation of the package's compiled model at `times`."
function qo_reference(model::LocalLindbladian, ρ0, obs, times)
    cm = compile_model(model)
    rho = DenseOperator(cm.basis, ρ0)
    _, rhos = timeevolution.master(
        times,
        rho,
        cm.hamiltonian,
        collect(cm.jumps);
        rates = cm.rates,
        reltol = 1e-10,
        abstol = 1e-12,
    )
    return reduce(hcat, [[pauli_expect(r.data, s, c) for (_, s, c) in obs] for r in rhos])
end

# ------------------------------------------------------------------ manifest

function update_manifest(dir, files)
    path = joinpath(dir, "manifest.toml")
    mf = TOML.parsefile(path)
    names = Set(basename.(files))
    kept = [f for f in mf["files"] if !(f["path"] in names)]
    for f in files
        lines = readlines(f)
        push!(
            kept,
            Dict{String,Any}(
                "path" => basename(f),
                "bytes" => filesize(f),
                "rows" => length(lines) - 1,
                "columns" => split(first(lines), '\t'),
                "sha256" => bytes2hex(open(sha256, f)),
            ),
        )
    end
    mf["files"] = kept
    open(io -> TOML.print(io, mf), path, "w")
end

# ------------------------------------------------------------------ main

function parse_args(args)
    o = Dict{String,Any}(
        "config" => "config/numerics/physical.toml",
        "out" => "runs/numerics/gates/physical.json",
        "tables" => "reproducibility/data/numerics",
        "replicates" => 0,
        "no-tables" => false,
    )
    k = 1
    while k <= length(args)
        a = args[k]
        if a == "--no-tables"
            o["no-tables"] = true
            k += 1
        elseif a in ("--config", "--out", "--tables", "--replicates")
            o[a[3:end]] = a == "--replicates" ? parse(Int, args[k+1]) : args[k+1]
            k += 2
        else
            error("unknown argument $a")
        end
    end
    return o
end

mean_(x) = sum(x) / length(x)
sem_(x) = length(x) > 1 ? sqrt(sum(abs2, x .- mean_(x)) / (length(x) - 1) / length(x)) : NaN

function main()
    o = parse_args(ARGS)
    BLAS.set_num_threads(1)
    cfg = S.load_campaign(o["config"])
    n = only(cfg.sizes)
    R = o["replicates"] > 0 ? o["replicates"] : only(cfg.replicates)
    raw = joinpath("runs/numerics", cfg.name)
    mkpath(raw)
    model = S.campaign_model(cfg, n, 1)
    alpha = S.alpha_bound(model)
    alpha_bar = ceil(alpha * 10) / 10
    T = cfg.T
    truth_ll = S.to_local_lindbladian(model)
    h_true, G_true = chi_to_hG(S.true_chi(model))
    # Conversion check: Psi of the true chi against the package's own model coordinates.
    Gm = LL._model_dissipative(truth_ll)
    conv_G = maximum(
        abs(get(G_true, k, 0.0im) - (get(Gm, k, 0.0im) + conj(get(Gm, reverse(k), 0.0im))) / 2)
        for k in union(keys(G_true), keys(Gm))
    )
    hm = Dict{PauliWord,Float64}()
    for op in truth_ll.hamiltonian, t in LL._operator_terms(op)
        hm[t.word] = get(hm, t.word, 0.0) + real(t.coefficient)
    end
    conv_h =
        maximum(abs(get(h_true, k, 0.0) - get(hm, k, 0.0)) for k in union(keys(h_true), keys(hm)))
    @printf(
        "n=%d alpha=%.4f alpha_bar=%.1f T=%.3f; conversion check |dG|=%.2e |dh|=%.2e\n",
        n,
        alpha,
        alpha_bar,
        T,
        conv_G,
        conv_h
    )
    (conv_G < 1e-12 && conv_h < 1e-12) || error("chi -> (h, G) conversion disagrees with the model")
    flush(stdout)

    rows = NamedTuple[]
    projected = Dict{Int,LocalLindbladian}()
    for r = 1:R
        spec = S.unit_spec(cfg, n, r)
        cb =
            (row, ctx) -> begin
                rec = ctx.recs[:thresholded]
                h, G = chi_to_hG(S.recovered_chi(ctx.est, rec))
                raw_err = sitewise_coefficient_error(n, h, G, h_true, G_true)
                abs(raw_err - row.loc1_phys_thr) < 1e-9 * max(1, raw_err) ||
                    error("loc1 mismatch: $raw_err vs $(row.loc1_phys_thr)")
                res = nothing
                ok = false
                status = "ERROR"
                primal = ""
                t0 = time()
                try
                    res = project_to_local_lindbladian(to_result(n, h, G); alpha_bar)
                    ok = true
                    status = res.projection_termination_status
                    primal = res.projection_primal_status
                catch err
                    status = sprint(showerror, err)
                end
                secs = time() - t0
                proj_err =
                    ok ?
                    sitewise_coefficient_error(
                        n,
                        res.hamiltonian,
                        res.dissipative,
                        h_true,
                        G_true,
                    ) : NaN
                row_out = (
                    replicate = r,
                    N = row.N,
                    alpha_bar = alpha_bar,
                    loc1_phys_raw = raw_err,
                    loc1_phys_projected = proj_err,
                    min_eig_raw = pair_min_eig(n, G),
                    min_eig_projected = ok ? pair_min_eig(n, res.dissipative) : NaN,
                    min_eig_raw_edges = pair_min_eig(n, G; pairs = model.edges),
                    min_block_eig_solver = ok ? res.minimum_solver_block_eigenvalue : NaN,
                    sdp_objective = ok ? res.objective_value : NaN,
                    sitewise_correction = ok ? res.sitewise_correction : NaN,
                    cleanup_displacement = ok ? res.cleanup_displacement : NaN,
                    trace_budget_violation = ok ? res.trace_budget_violation : NaN,
                    reconstruction_residual = ok ?
                                              res.model_dissipative_reconstruction_residual :
                                              NaN,
                    n_jumps = ok ? length(res.model.jumps) : 0,
                    solver_ok = Int(ok),
                    solver_status = status,
                    primal_status = primal,
                    seconds_solve = secs,
                )
                push!(rows, row_out)
                ok && row.N == last(spec.checkpoints) && (projected[r] = res.model)
                @printf(
                    "r=%d N=%.0e loc1 raw %.4f proj %.4f | min eig raw %.3e proj %.3e | %s %.1f s\n",
                    r,
                    row.N,
                    raw_err,
                    proj_err,
                    row_out.min_eig_raw,
                    row_out.min_eig_projected,
                    status,
                    secs
                )
                flush(stdout)
            end
        S.run_learner(spec; on_checkpoint = cb, progress_io = devnull, details = false)
    end
    S.write_tsv(joinpath(raw, "projection.tsv"), rows)

    # ---------------------------------------------------------------- prediction
    tmax = 20T
    dt = T / 20
    nsteps = round(Int, tmax / dt)
    every = 4                                   # record every T/5
    obs = observables(n, model.edges)
    names = first.(obs)
    states = collect(keys(STATES))
    gens = vcat([(0, truth_ll)], [(r, projected[r]) for r in sort!(collect(keys(projected)))])
    jobs = [(g, s, :rk4) for g in eachindex(gens) for s in states]
    push!(jobs, (1, :alt, :half))               # step check: true model, dt / 2
    append!(jobs, [(1, s, :qo) for s in states]) # QuantumOptics master equation, true model
    results = Vector{Any}(undef, length(jobs))
    t0 = time()
    Threads.@threads :dynamic for q in eachindex(jobs)
        g, s, kind = jobs[q]
        ρ0 = product_state(n, STATES[s])
        if kind == :qo
            results[q] = (
                Float64[],
                qo_reference(gens[g][2], ρ0, obs, collect(0:(nsteps÷every)) .* (every * dt)),
            )
        elseif kind == :half
            results[q] = evolve(Liouvillian(gens[g][2]), ρ0, obs, dt / 2, 2nsteps, 2every)
        else
            results[q] = evolve(Liouvillian(gens[g][2]), ρ0, obs, dt, nsteps, every)
        end
    end
    @printf("prediction: %d evolutions in %.0f s\n", length(jobs), time() - t0)
    times = results[1][1]
    val(g, s) = results[findfirst(==((g, s, :rk4)), jobs)][2]
    step_check = maximum(abs.(results[findfirst(==((1, :alt, :half)), jobs)][2] .- val(1, :alt)))
    qo_check = maximum(
        maximum(abs.(results[findfirst(==((1, s, :qo)), jobs)][2] .- val(1, s))) for s in states
    )
    @printf("integrator checks: half step %.2e, QuantumOptics %.2e\n", step_check, qo_check)
    (step_check < 1e-6 && qo_check < 1e-6) || error("master-equation integrator check failed")

    pred_rows = NamedTuple[]
    curve_rows = NamedTuple[]
    curve_sel = ((:plus, "X5"), (:alt, "Z5"))   # fixed before any data were seen
    dev_by_rep = Dict{Int,Float64}()
    for g = 2:length(gens), s in states
        r = gens[g][1]
        D = abs.(val(g, s) .- val(1, s))
        for (k, name) in enumerate(names)
            m, idx = findmax(view(D, k, :))
            push!(
                pred_rows,
                (
                    replicate = r,
                    state = string(s),
                    observable = name,
                    max_abs_deviation = m,
                    t_at_max = times[idx],
                    max_abs_true = maximum(abs, view(val(1, s), k, :)),
                ),
            )
        end
        dev_by_rep[r] = max(get(dev_by_rep, r, 0.0), maximum(D))
    end
    for (s, name) in curve_sel, (ti, t) in enumerate(times)
        k = findfirst(==(name), names)
        reps = [val(g, s)[k, ti] for g = 2:length(gens)]
        push!(
            curve_rows,
            (
                state = string(s),
                observable = name,
                t = t,
                t_over_T = t / T,
                truth = val(1, s)[k, ti],
                learned_mean = mean_(reps),
                learned_min = minimum(reps),
                learned_max = maximum(reps),
                (Symbol("learned_r$(gens[g][1])") => val(g, s)[k, ti] for g = 2:length(gens))...,
            ),
        )
    end
    S.write_tsv(joinpath(raw, "prediction.tsv"), pred_rows)
    S.write_tsv(joinpath(raw, "curves.tsv"), curve_rows)

    # ---------------------------------------------------------------- outputs
    if !o["no-tables"]
        dest = o["tables"]
        files = [
            joinpath(dest, "physical_projection.tsv"),
            joinpath(dest, "physical_prediction.tsv"),
            joinpath(dest, "physical_curves.tsv"),
        ]
        S.write_tsv(files[1], rows)
        S.write_tsv(files[2], pred_rows)
        S.write_tsv(files[3], curve_rows)
        update_manifest(dest, files)
    end
    cps = []
    for N in cfg.checkpoints
        sel = [x for x in rows if x.N == N]
        isempty(sel) && continue
        okrows = [x for x in sel if x.solver_ok == 1]
        push!(
            cps,
            (
                shots = N,
                replicates = length(sel),
                loc1_phys_raw = mean_([x.loc1_phys_raw for x in sel]),
                loc1_phys_raw_sem = sem_([x.loc1_phys_raw for x in sel]),
                loc1_phys_projected = isempty(okrows) ? NaN :
                                      mean_([x.loc1_phys_projected for x in okrows]),
                loc1_phys_projected_sem = isempty(okrows) ? NaN :
                                          sem_([x.loc1_phys_projected for x in okrows]),
                max_ratio_projected_over_raw = isempty(okrows) ? NaN :
                                               maximum(
                    x.loc1_phys_projected / x.loc1_phys_raw for x in okrows
                ),
                min_eig_raw = minimum(x.min_eig_raw for x in sel),
                min_eig_projected = isempty(okrows) ? NaN :
                                    minimum(x.min_eig_projected for x in okrows),
                solver_ok_fraction = length(okrows) / length(sel),
                seconds_solve_max = maximum(x.seconds_solve for x in sel),
            ),
        )
    end
    worst = isempty(pred_rows) ? NaN : maximum(x.max_abs_deviation for x in pred_rows)
    out = Dict{String,Any}(
        "n" => n,
        "alpha_bound" => alpha,
        "alpha_bar" => alpha_bar,
        "checkpoints" => cps,
        "prediction" => (
            T = T,
            t_max = times[end],
            dt = dt,
            states = string.(states),
            observables = length(names),
            replicates = length(gens) - 1,
            max_abs_deviation = worst,
            max_abs_deviation_by_replicate = [
                dev_by_rep[r] for r in sort!(collect(keys(dev_by_rep)))
            ],
            integrator_half_step_check = step_check,
            integrator_quantumoptics_check = qo_check,
        ),
    )
    mkpath(dirname(abspath(o["out"])))
    open(io -> println(io, S.to_json(out)), o["out"], "w")
    println(S.to_json(out))
end

main()
