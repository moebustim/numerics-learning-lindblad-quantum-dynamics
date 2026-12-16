# Round two: the physical projection of prop:local-norm-physical-projection
# at larger sizes (grid, n = 9, 16, 25) and long-time predictions at n = 9 of the raw and
# the projected estimate.
#
# Usage: julia --project=. -t auto scripts/numerics/physical_scale.jl --out FILE
#            [--config config/numerics/physical_scale.toml] [--tables reproducibility/data/numerics]
#            [--no-tables] [--sizes 9,16,25] [--N 100000000] [--replicates R]
#            [--time-limit 1800] [--parallel 3] [--no-prediction] [--raw DIR]
#
# 1. Per size and replicate the shared streaming learner (Scale.run_learner) draws N
#    samples with the production sampler; the thresholded recovery is mapped to (h, G)
#    with the paper's Psi (as in physical_study.jl).
# 2. Each SDP runs in its own process (physical_scale_solve.jl) with round one's
#    solver and settings; the parent stops a process whose solve has run for
#    `--time-limit` seconds (default 30 minutes) and records the unit as unsolved.
#    Up to `--parallel` solves of one size run at once (BLAS one thread each).
# 3. Per unit: solver status, solve seconds, smallest eigenvalue of G restricted to the
#    15 words of each pair of qubits (as physical_study.jl), E_loc (sitewise (2h, G)
#    error), and the coefficient sum of lem:coeff-to-diamond,
#    2 sum_P |h_P - h'_P| + 2 sum_{P,Q} |G_PQ - G'_PQ|, against the true generator,
#    before and after projection (and the weaker 2 n E_loc of the same lemma).
# 4. Prediction (n = 9): round one's three product states and 39 observables, to
#    t = 20 T with RK4 (dt = T/20) on the full density matrix, under the truth, under
#    each replicate's raw (h, G) (its linear equation as it is, not necessarily a
#    valid generator) and its projected (h, G). The generators are assembled from
#    (h, G) directly; checks: (h, G)-assembly of the truth against the truth's
#    LocalLindbladian, of the projection against the projected model, RK4 at half the
#    step and against QuantumOptics' master equation.
#
# Raw outputs: runs/numerics/physical_scale/. Tables: physical_scale.tsv and
# physical_scale_prediction.tsv (added to manifest.toml).

using LearningLindbladian
using LinearAlgebra
using Printf
using Random
using Serialization
using SHA
using TOML
using QuantumOptics

const LL = LearningLindbladian
const S = LL.Scale
const AXC = ('X', 'Y', 'Z')

# ------------------------------------------------------------------ chi -> (h, G)  (copied from physical_study.jl)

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

"The middle expression of lem:coeff-to-diamond: 2 sum_P |dh_P| + 2 sum_{P,Q} |dG_PQ|."
function diamond_sum(h, G, h0, G0)
    s = 0.0
    for w in union(keys(h), keys(h0))
        s += 2abs(get(h, w, 0.0) - get(h0, w, 0.0))
    end
    for k in union(keys(G), keys(G0))
        s += 2abs(get(G, k, 0.0im) - get(G0, k, 0.0im))
    end
    return s
end

# ------------------------------------------------------------------ master equation (copied from physical_study.jl)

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

"Matrix of a Pauli word on the ordered region (a, b), site a the fast index."
function word_matrix(w::PauliWord, region)
    f = [PM[1], PM[1]]
    for (s, ax) in zip(w.sites, w.axes)
        k = findfirst(==(s), region)
        k === nothing && error("word outside its region")
        f[k] = PM[Int(ax)+1]
    end
    return kron(f[2], f[1])
end

"""
Two-site superoperators of the linear generator
L(rho) = -i[sum_P h_P P, rho] + sum_{P,Q} G_PQ (P rho Q - {QP, rho}/2),
taken as it is (G need not be positive). Single-site terms go to the region
(i, partner) with the partner the first grid edge of i, as in region_superops.
"""
function hG_superops(n, h, G, edges)
    Id = Matrix{ComplexF64}(I, 4, 4)
    partner = Dict{Int,Tuple{Int,Int}}()
    for i = 1:n
        cand = sort!([e for e in edges if i in e])
        partner[i] = first(cand)
    end
    sup = Dict{Tuple{Int,Int},Matrix{ComplexF64}}()
    regionof(s) = length(s) == 2 ? (s[1], s[2]) : partner[s[1]]
    for (w, v) in h
        v == 0 && continue
        region = regionof(sort!(collect(w.sites)))
        A = v .* word_matrix(w, region)
        Sm = get!(() -> zeros(ComplexF64, 16, 16), sup, region)
        Sm .+= -im .* (kron(Id, A) .- kron(transpose(A), Id))
    end
    for ((P, Q), g) in G
        g == 0 && continue
        s = sort!(unique(vcat(collect(P.sites), collect(Q.sites))))
        length(s) <= 2 || error("dissipative term beyond two sites")
        region = regionof(s)
        Pm, Qm = word_matrix(P, region), word_matrix(Q, region)
        QP = Qm * Pm
        Sm = get!(() -> zeros(ComplexF64, 16, 16), sup, region)
        Sm .+=
            g .* (kron(transpose(Qm), Pm) .- 0.5 .* kron(Id, QP) .- 0.5 .* kron(transpose(QP), Id))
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

Liouvillian(model::LocalLindbladian) = Liouvillian(model.nqubits, region_superops(model))

function Liouvillian(n::Int, rs::Vector)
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

"Largest |L1(ρ) - L2(ρ)| entry over a few random density matrices, relative to max |L1(ρ)|."
function generator_diff(L1::Liouvillian, L2::Liouvillian; trials = 3)
    rng = Xoshiro(7)
    d = 2^L1.n
    worst = 0.0
    for _ = 1:trials
        A = randn(rng, ComplexF64, d, d)
        ρ = A * A'
        ρ ./= tr(ρ)
        d1, d2 = similar(ρ), similar(ρ)
        apply!(d1, L1, ρ)
        apply!(d2, L2, ρ)
        worst = max(worst, maximum(abs.(d1 .- d2)) / maximum(abs.(d1)))
    end
    return worst
end

# ------------------------------------------------------------------ manifest (copied from physical_study.jl)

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

# ------------------------------------------------------------------ SDP in worker processes

const WORKER = joinpath(@__DIR__, "physical_scale_solve.jl")

"""
Run the SDPs of `jobs` (each Dict with "in", "out", "log") in worker processes, at most
`parallel` at once; stop a worker whose timed solve has run `limit` seconds. Returns,
per job, the worker's output Dict or a Dict with ok = false, timed_out = true.
"""
function run_solves(jobs, parallel, limit)
    results = Vector{Dict{String,Any}}(undef, length(jobs))
    queue = collect(eachindex(jobs))
    running = Dict{Int,Base.Process}()
    project = dirname(Base.active_project())
    while !isempty(queue) || !isempty(running)
        while !isempty(queue) && length(running) < parallel
            q = popfirst!(queue)
            j = jobs[q]
            rm(j["out"]; force = true)
            rm(j["out"] * ".started"; force = true)
            cmd = `$(Base.julia_cmd()) --project=$project -t 1 $WORKER $(j["in"]) $(j["out"])`
            running[q] = run(pipeline(cmd; stdout = j["log"], stderr = j["log"]); wait = false)
        end
        sleep(2)
        for (q, p) in collect(running)
            j = jobs[q]
            if process_exited(p)
                if isfile(j["out"])
                    results[q] = deserialize(j["out"])
                    results[q]["timed_out"] = false
                else
                    results[q] = Dict{String,Any}(
                        "ok" => false,
                        "timed_out" => false,
                        "primal" => "",
                        "status" => "worker exited with code $(p.exitcode) (see $(j["log"]))",
                        "seconds" =>
                            isfile(j["out"] * ".started") ?
                            time() - parse(Float64, read(j["out"] * ".started", String)) : NaN,
                    )
                end
                delete!(running, q)
            elseif isfile(j["out"] * ".started")
                t0 = parse(Float64, read(j["out"] * ".started", String))
                if time() - t0 > limit
                    kill(p)
                    wait(p)
                    results[q] = Dict{String,Any}(
                        "ok" => false,
                        "timed_out" => true,
                        "primal" => "",
                        "status" => "TIME_LIMIT (stopped by physical_scale.jl)",
                        "seconds" => time() - t0,
                    )
                    delete!(running, q)
                end
            end
        end
    end
    return results
end

# ------------------------------------------------------------------ main

function parse_args(args)
    o = Dict{String,Any}(
        "config" => "config/numerics/physical_scale.toml",
        "out" => "",
        "tables" => "reproducibility/data/numerics",
        "no-tables" => false,
        "sizes" => "",
        "N" => 0,
        "replicates" => 0,
        "time-limit" => 1800.0,
        "parallel" => 3,
        "no-prediction" => false,
        "raw" => "runs/numerics/physical_scale",
    )
    k = 1
    while k <= length(args)
        a = args[k]
        if a in ("--no-tables", "--no-prediction")
            o[a[3:end]] = true
            k += 1
        elseif a in ("--config", "--out", "--tables", "--sizes", "--raw")
            o[a[3:end]] = args[k+1]
            k += 2
        elseif a in ("--N", "--replicates", "--parallel")
            o[a[3:end]] = round(Int, parse(Float64, args[k+1]))
            k += 2
        elseif a == "--time-limit"
            o["time-limit"] = parse(Float64, args[k+1])
            k += 2
        else
            error("unknown argument $a")
        end
    end
    isempty(o["out"]) && error("--out FILE is required")
    return o
end

mean_(x) = sum(x) / length(x)

function main()
    o = parse_args(ARGS)
    BLAS.set_num_threads(1)
    cfg = S.load_campaign(o["config"])
    sizes = isempty(o["sizes"]) ? cfg.sizes : parse.(Int, split(o["sizes"], ","))
    raw = o["raw"]
    mkpath(raw)
    N = o["N"] > 0 ? o["N"] : only(cfg.checkpoints)
    limit = o["time-limit"]
    T = cfg.T
    rows = NamedTuple[]
    estimates = Dict{Tuple{Int,Int},Any}()   # (n, r) -> (h, G, h_proj, G_proj, model_proj)
    truths = Dict{Int,Any}()
    tstart = time()

    for n in sizes
        R = o["replicates"] > 0 ? o["replicates"] : cfg.replicates[findfirst(==(n), cfg.sizes)]
        model = S.campaign_model(cfg, n, 1)
        alpha = S.alpha_bound(model)
        alpha_bar = ceil(alpha * 10) / 10
        h_true, G_true = chi_to_hG(S.true_chi(model))
        truth_ll = S.to_local_lindbladian(model)
        truths[n] = (model = model, ll = truth_ll, h = h_true, G = G_true)
        @printf(
            "n=%d alpha=%.4f alpha_bar=%.1f T=%.3f N=%.0e replicates=%d\n",
            n,
            alpha,
            alpha_bar,
            T,
            N,
            R
        )
        flush(stdout)
        # ---- sampling and thresholded estimates
        unit = Dict{Int,Any}()
        for r = 1:R
            spec = S.unit_spec(cfg, n, r)
            spec = S.LearnerSpec(;
                model = spec.model,
                nodes = spec.nodes,
                fractions = spec.fractions,
                degree = spec.degree,
                checkpoints = [N],
                seed = spec.seed,
                replicate = r,
                delta = spec.delta,
                b = spec.b,
                chunk_size = spec.chunk_size,
                batch_chunks = spec.batch_chunks,
            )
            t0 = time()
            cb =
                (row, ctx) -> begin
                    h, G = chi_to_hG(S.recovered_chi(ctx.est, ctx.recs[:thresholded]))
                    err = sitewise_coefficient_error(n, h, G, h_true, G_true)
                    abs(err - row.loc1_phys_thr) < 1e-9 * max(1, err) ||
                        error("loc1 mismatch: $err vs $(row.loc1_phys_thr)")
                    unit[r] = (h = h, G = G, row = row)
                end
            S.run_learner(spec; on_checkpoint = cb, progress_io = devnull, details = false)
            @printf(
                "  r=%d sampled in %.0f s, E_loc raw %.4f\n",
                r,
                time() - t0,
                unit[r].row.loc1_phys_thr
            )
            flush(stdout)
        end
        # ---- SDPs
        jobs = Dict{String,Any}[]
        for r = 1:R
            base = joinpath(raw, @sprintf("n%02d_r%02d", n, r))
            serialize(
                base * "_in.jls",
                Dict{String,Any}(
                    "n" => n,
                    "h" => unit[r].h,
                    "G" => unit[r].G,
                    "alpha_bar" => alpha_bar,
                ),
            )
            push!(
                jobs,
                Dict{String,Any}(
                    "in" => base * "_in.jls",
                    "out" => base * "_out.jls",
                    "log" => base * "_solve.log",
                ),
            )
        end
        t0 = time()
        res = run_solves(jobs, o["parallel"], limit)
        @printf("  SDPs of n=%d done in %.0f s wall\n", n, time() - t0)
        for r = 1:R
            u, s = unit[r], res[r]
            ok = s["ok"] && !s["timed_out"]
            hp = ok ? s["hamiltonian"] : nothing
            Gp = ok ? s["dissipative"] : nothing
            ok && (estimates[(n, r)] = (h = u.h, G = u.G, hp = hp, Gp = Gp, model = s["model"]))
            loc_raw = u.row.loc1_phys_thr
            loc_proj = ok ? sitewise_coefficient_error(n, hp, Gp, h_true, G_true) : NaN
            row = (
                n = n,
                replicate = r,
                N = N,
                seed = S.unit_spec(cfg, n, r).seed,
                alpha_bar = alpha_bar,
                solver_ok = Int(ok),
                timed_out = Int(s["timed_out"]),
                solver_status = string(s["status"]),
                primal_status = string(s["primal"]),
                sdp_seconds = s["seconds"],
                min_eig_raw = pair_min_eig(n, u.G),
                min_eig_projected = ok ? pair_min_eig(n, Gp) : NaN,
                loc1_phys_raw = loc_raw,
                loc1_phys_projected = loc_proj,
                diamond_bound_raw = diamond_sum(u.h, u.G, h_true, G_true),
                diamond_bound_projected = ok ? diamond_sum(hp, Gp, h_true, G_true) : NaN,
                diamond_bound_loc_raw = 2n * loc_raw,
                diamond_bound_loc_projected = 2n * loc_proj,
                min_block_eig_solver = ok ? s["min_block_eig_solver"] : NaN,
                sdp_objective = ok ? s["objective"] : NaN,
                trace_budget_violation = ok ? s["trace_budget_violation"] : NaN,
                reconstruction_residual = ok ? s["reconstruction_residual"] : NaN,
                found_thr = u.row.found_thr,
                total_thr = u.row.total_thr,
                false_positives_thr = u.row.false_positives_thr,
                max_cluster = u.row.max_cluster,
            )
            push!(rows, row)
            @printf(
                "  r=%d %s %.1f s | E_loc %.4f -> %.4f | min eig %.3e -> %.3e | diamond sum %.3f -> %.3f\n",
                r,
                row.solver_status,
                row.sdp_seconds,
                loc_raw,
                loc_proj,
                row.min_eig_raw,
                row.min_eig_projected,
                row.diamond_bound_raw,
                row.diamond_bound_projected
            )
            flush(stdout)
        end
        S.write_tsv(joinpath(raw, "projection.tsv"), rows)
    end

    # ---------------------------------------------------------------- prediction at n = 9
    pred_rows = NamedTuple[]
    pred = nothing
    if !o["no-prediction"] && 9 in sizes
        n = 9
        tr9 = truths[9]
        edges = tr9.model.edges
        reps = sort!([r for (m, r) in keys(estimates) if m == 9])
        isempty(reps) && error("no solved replicate at n = 9 for the prediction")
        Ltrue = Liouvillian(tr9.ll)
        chk_truth = generator_diff(Ltrue, Liouvillian(n, hG_superops(n, tr9.h, tr9.G, edges)))
        chk_proj = maximum(
            generator_diff(
                Liouvillian(estimates[(9, r)].model),
                Liouvillian(n, hG_superops(n, estimates[(9, r)].hp, estimates[(9, r)].Gp, edges)),
            ) for r in reps
        )
        @printf(
            "generator checks: truth (h,G) vs model %.2e, projected (h,G) vs projected model %.2e\n",
            chk_truth,
            chk_proj
        )
        chk_truth < 1e-12 || error("(h, G) assembly disagrees with the true model")
        tmax = 20T
        dt = T / 20
        nsteps = round(Int, tmax / dt)
        every = 4
        obs = observables(n, edges)
        names = first.(obs)
        states = collect(keys(STATES))
        gens = Any[(0, :truth, Ltrue)]
        for r in reps
            e = estimates[(9, r)]
            push!(gens, (r, :raw, Liouvillian(n, hG_superops(n, e.h, e.G, edges))))
            push!(gens, (r, :projected, Liouvillian(n, hG_superops(n, e.hp, e.Gp, edges))))
        end
        jobs = [(g, s, :rk4) for g in eachindex(gens) for s in states]
        push!(jobs, (1, :alt, :half))
        append!(jobs, [(1, s, :qo) for s in states])
        results = Vector{Any}(undef, length(jobs))
        t0 = time()
        Threads.@threads :dynamic for q in eachindex(jobs)
            g, s, kind = jobs[q]
            ρ0 = product_state(n, STATES[s])
            # each task gets its own copy of the generator (scratch buffers)
            L = gens[g][3]
            Lc = Liouvillian(L.n, L.regions, L.supers, L.rest, L.offs, similar(L.X), similar(L.Y))
            if kind == :qo
                results[q] = (
                    Float64[],
                    qo_reference(tr9.ll, ρ0, obs, collect(0:(nsteps÷every)) .* (every * dt)),
                )
            elseif kind == :half
                results[q] = evolve(Lc, ρ0, obs, dt / 2, 2nsteps, 2every)
            else
                results[q] = evolve(Lc, ρ0, obs, dt, nsteps, every)
            end
        end
        @printf("prediction: %d evolutions in %.0f s\n", length(jobs), time() - t0)
        times = results[1][1]
        val(g, s) = results[findfirst(==((g, s, :rk4)), jobs)][2]
        step_check =
            maximum(abs.(results[findfirst(==((1, :alt, :half)), jobs)][2] .- val(1, :alt)))
        qo_check = maximum(
            maximum(abs.(results[findfirst(==((1, s, :qo)), jobs)][2] .- val(1, s))) for
            s in states
        )
        @printf("integrator checks: half step %.2e, QuantumOptics %.2e\n", step_check, qo_check)
        (step_check < 1e-6 && qo_check < 1e-6) || error("master-equation integrator check failed")
        worst = Dict(:raw => 0.0, :projected => 0.0)
        for g = 2:length(gens), s in states
            r, kind, _ = gens[g]
            D = abs.(val(g, s) .- val(1, s))
            for (k, name) in enumerate(names)
                m, idx = findmax(view(D, k, :))
                push!(
                    pred_rows,
                    (
                        generator = string(kind),
                        replicate = r,
                        state = string(s),
                        observable = name,
                        max_abs_deviation = m,
                        t_at_max = times[idx],
                        t_over_T_at_max = times[idx] / T,
                        max_abs_true = maximum(abs, view(val(1, s), k, :)),
                    ),
                )
            end
            worst[kind] = max(worst[kind], maximum(D))
        end
        S.write_tsv(joinpath(raw, "prediction.tsv"), pred_rows)
        byrep(kind) = [
            maximum(
                x.max_abs_deviation for
                x in pred_rows if x.generator == string(kind) && x.replicate == r
            ) for r in reps
        ]
        pred = Dict{String,Any}(
            "t_max_over_T" => times[end] / T,
            "T" => T,
            "dt" => dt,
            "replicates" => length(reps),
            "states" => string.(states),
            "observables" => length(names),
            "max_abs_deviation_raw" => worst[:raw],
            "max_abs_deviation_projected" => worst[:projected],
            "max_abs_deviation_raw_by_replicate" => byrep(:raw),
            "max_abs_deviation_projected_by_replicate" => byrep(:projected),
            "generator_check_truth" => chk_truth,
            "generator_check_projected" => chk_proj,
            "integrator_half_step_check" => step_check,
            "integrator_quantumoptics_check" => qo_check,
        )
        @printf(
            "prediction: largest |deviation| raw %.4f, projected %.4f\n",
            worst[:raw],
            worst[:projected]
        )
    end

    # ---------------------------------------------------------------- outputs
    if !o["no-tables"]
        dest = o["tables"]
        files = [joinpath(dest, "physical_scale.tsv")]
        S.write_tsv(files[1], rows)
        if !isempty(pred_rows)
            push!(files, joinpath(dest, "physical_scale_prediction.tsv"))
            S.write_tsv(files[2], pred_rows)
        end
        update_manifest(dest, files)
    end
    by_n = Dict{String,Any}()
    for n in sizes
        sel = [x for x in rows if x.n == n]
        okrows = [x for x in sel if x.solver_ok == 1]
        solved = !isempty(sel) && length(okrows) == length(sel)
        d = Dict{String,Any}(
            "replicates" => length(sel),
            "attempted" => !isempty(sel),
            "solved" => solved,
            "alpha_bar" => first(sel).alpha_bar,
            "timed_out" => count(x -> x.timed_out == 1, sel),
            "solver_ok_fraction" => length(okrows) / length(sel),
            "sdp_seconds" => mean_([x.timed_out == 1 ? limit : x.sdp_seconds for x in sel]),
            "time_limit_seconds" => limit,
            "solver_status" => [x.solver_status for x in sel],
            "min_eig_raw" => mean_([x.min_eig_raw for x in sel]),
            "loc1_phys_raw" => mean_([x.loc1_phys_raw for x in sel]),
            "diamond_bound_raw" => mean_([x.diamond_bound_raw for x in sel]),
            "diamond_bound_loc_raw" => mean_([x.diamond_bound_loc_raw for x in sel]),
        )
        if solved
            d["min_eig_projected"] = mean_([x.min_eig_projected for x in sel])
            d["min_eig_projected_min"] = minimum(x.min_eig_projected for x in sel)
            d["loc1_phys_projected"] = mean_([x.loc1_phys_projected for x in sel])
            d["max_ratio_projected_over_raw"] =
                maximum(x.loc1_phys_projected / x.loc1_phys_raw for x in sel)
            d["diamond_bound_projected"] = mean_([x.diamond_bound_projected for x in sel])
            d["diamond_bound_loc_projected"] = mean_([x.diamond_bound_loc_projected for x in sel])
        end
        by_n[string(n)] = d
    end
    out = Dict{String,Any}(
        "N" => N,
        "config" => o["config"],
        "by_n" => by_n,
        "wall_seconds" => time() - tstart,
    )
    pred === nothing || (out["prediction_n9"] = pred)
    mkpath(dirname(abspath(o["out"])))
    open(io -> println(io, S.to_json(out)), o["out"], "w")
    println(S.to_json(out))
end

main()
