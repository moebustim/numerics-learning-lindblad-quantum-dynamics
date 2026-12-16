# Validation helpers shared by scripts/numerics/validate_engine.jl and
# test/scale_engine.jl: pair-PTM estimates from symbols, z-scores against
# exact references, and shots drawn through the package's QuantumOptics backend.

"""
    validation_model(name)

Fixed small models for the engine checks:
- `:ring4`: the prototype's check model (4-ring of ZZ plus an XX chord, generic
  fields, dephasing, damping);
- `:mixed5`: 5 qubits, ring plus two chords, mixed two-qubit Paulis
  (non-commuting kicks on adjacent edges), generic fields, dephasing, damping;
- `:chain3`: 3-qubit chain with XZ and YY couplings for backend comparisons.
"""
function validation_model(name::Symbol)
    if name == :ring4
        return KickLindbladian(
            4,
            [(1, 2), (2, 3), (3, 4), (1, 4), (2, 4)];
            pauli = [(3, 3), (3, 3), (3, 3), (3, 3), (1, 1)],
            J = [0.30, 0.28, 0.34, 0.27, -0.21],
            gamma = [0.15, 0.19, 0.17, 0.20, 0.09],
            field = [0.21 0.25 0.23 0.27; 0.05 0.05 0.05 0.05; -0.11 -0.11 -0.11 -0.11],
            kappa = [0.35, 0.42, 0.38, 0.45],
            dephase = 0.07,
        )
    elseif name == :mixed5
        return KickLindbladian(
            5,
            [(1, 2), (2, 3), (3, 4), (4, 5), (1, 5), (1, 3), (2, 4)];
            pauli = [(3, 3), (1, 3), (2, 2), (3, 1), (1, 1), (2, 1), (3, 2)],
            J = [0.31, -0.24, 0.27, 0.22, -0.29, 0.18, -0.20],
            gamma = [0.17, 0.21, 0.12, 0.25, 0.16, 0.11, 0.14],
            field = [
                0.22 -0.18 0.25 0.20 -0.24;
                0.07 0.12 -0.09 0.05 0.10;
                -0.13 0.08 0.06 -0.15 0.11
            ],
            kappa = [0.36, 0.44, 0.30, 0.41, 0.47],
            dephase = [0.06, 0.03, 0.08, 0.05, 0.02],
        )
    elseif name == :chain3
        return KickLindbladian(
            3,
            [(1, 2), (2, 3)];
            pauli = [(1, 3), (2, 2)],
            J = [0.33, -0.27],
            gamma = [0.21, 0.16],
            field = [0.24 -0.2 0.19; 0.06 0.1 -0.08; -0.12 0.05 0.09],
            kappa = [0.4, 0.35, 0.45],
            dephase = [0.05, 0.08, 0.03],
        )
    end
    throw(ArgumentError("unknown validation model $name"))
end

"Largest |chi_hat - chi_true| after Fierz and inclusion-exclusion on the exact generator PTM."
function algebra_error(m::KickLindbladian)
    S = dense_liouvillian(m)
    y1, y2 = local_sums_from_ptm((i, j) -> generator_pair_ptm(S, m.n, i, j), m.n)
    return chi_error(invert_local_sums(y1, y2, m.n), true_chi(m))
end

"Accumulator of 36 x 36 symbol histograms for every pair i < j (small n only)."
struct PairHistograms
    n::Int
    shots::Base.RefValue{Int}
    H::Dict{Tuple{Int,Int},Matrix{Int}}
end
PairHistograms(n::Integer) =
    PairHistograms(n, Ref(0), Dict((i, j) => zeros(Int, 36, 36) for i = 1:n for j = (i+1):n))

function accumulate!(acc::PairHistograms, Z::AbstractMatrix{UInt8})
    S = size(Z, 1)
    for ((i, j), H) in acc.H
        @inbounds for r = 1:S
            H[Z[r, i]+1, Z[r, j]+1] += 1
        end
    end
    acc.shots[] += S
    return acc
end

function merge_histograms(accs)
    out = PairHistograms(first(accs).n)
    for a in accs
        out.shots[] += a.shots[]
        for (k, H) in a.H
            out.H[k] .+= H
        end
    end
    return out
end

"Histograms of all pairs from `shots` exact samples at time `t`."
function pair_histograms(s::KickSampler, t::Real, shots::Integer; seed::Integer, kwargs...)
    accs, stats = stream_shots(
        (acc, Z, c) -> accumulate!(acc, Z),
        () -> PairHistograms(s.model.n),
        s,
        t,
        shots;
        seed = seed,
        kwargs...,
    )
    return merge_histograms(accs), stats
end

"Pair PTM estimates and their variances (of the mean) from a histogram."
function pair_ptm_estimate(H::AbstractMatrix{<:Integer})
    Phi, _ = shadow_tables()
    S = sum(H)
    Hf = H ./ S
    F = Phi * Hf * transpose(Phi)
    V = (abs2.(Phi) * Hf * transpose(abs2.(Phi)) .- F .^ 2) ./ S
    return F, V
end

"z-scores of estimated pair PTM entries against exact values `exact(i, j)`; entries with zero variance are skipped."
function zscores_against(hist::PairHistograms, exact)
    z = Float64[]
    for i = 1:hist.n, j = (i+1):hist.n
        F, V = pair_ptm_estimate(hist.H[(i, j)])
        D = exact(i, j)
        for k in eachindex(F)
            V[k] > 1e-14 || continue
            push!(z, (F[k] - D[k]) / sqrt(V[k]))
        end
    end
    return z
end

"Two-sample z-scores between two independent histogram sets."
function zscores_two_sample(a::PairHistograms, b::PairHistograms)
    z = Float64[]
    for i = 1:a.n, j = (i+1):a.n
        Fa, Va = pair_ptm_estimate(a.H[(i, j)])
        Fb, Vb = pair_ptm_estimate(b.H[(i, j)])
        for k in eachindex(Fa)
            v = Va[k] + Vb[k]
            v > 1e-14 || continue
            push!(z, (Fa[k] - Fb[k]) / sqrt(v))
        end
    end
    return z
end

"""
    backend_histograms(model, t, shots; seed, backend)

Shots of the same protocol drawn through the package's existing
`QuantumOpticsBackend` (MCWF trajectories of `to_local_lindbladian(model)`),
folded into pair histograms. Threaded over independent shot blocks.
"""
function backend_histograms(
    m::KickLindbladian,
    t::Real,
    shots::Integer;
    seed::Integer,
    backend = LearningLindbladian.QuantumOpticsBackend(),
)
    LL = LearningLindbladian
    compiled = LL.compile_model(to_local_lindbladian(m), backend)
    n = m.n
    axes = (LL.X_AXIS, LL.Y_AXIS, LL.Z_AXIS)
    nblocks = 64
    accs = [PairHistograms(n) for _ = 1:nblocks]
    Threads.@threads for b = 1:nblocks
        rng = chunk_rng(seed, 0xbac, 0, b)
        lo = (b - 1) * shots ÷ nblocks + 1
        hi = b * shots ÷ nblocks
        Z = Matrix{UInt8}(undef, hi - lo + 1, n)
        for r = 1:(hi-lo+1)
            a = rand(rng, 0:2, n)
            sb = rand(rng, 0:1, n)
            c = rand(rng, 0:2, n)
            state =
                LL.prepare_input_state(compiled, [axes[x+1] for x in a], [Int8(1 - 2x) for x in sb])
            final = LL.simulate_trajectory(compiled, state, t, rand(rng, UInt32), backend)
            out =
                LL.measure_pauli_product(compiled, final, [axes[x+1] for x in c], rand(rng, UInt32))
            for i = 1:n
                Z[r, i] = UInt8(12a[i] + 6sb[i] + 2c[i] + (out[i] == 1 ? 0 : 1))
            end
        end
        accumulate!(accs[b], Z)
    end
    return merge_histograms(accs)
end

# ------------------------------------------------------------------ hand-worked tail quantities (round two)

"""
    tail_check_tables() -> (A, B)

Two small tables whose `r_tau`, `beta_tau` and curves are worked out by hand in
`tail_quantity_checks`. `A` (3 sites) is exactly sparse: pair (1,2) carries
magnitudes 0.3, 0.3, 0.2 (a ZZ bond with J = 0.3, gamma = 0.2), pair (2,3) one
coordinate 0.4. `B` (4-site chain) has a tail: pair (i,j) one coordinate
`2^-(j-i)`, plus one single-site coordinate 0.1 on site 1.
"""
function tail_check_tables()
    A = ChiTable(3)
    CA = zeros(ComplexF64, 16, 16)
    CA[13, 13] = -0.3im
    CA[4, 4] = 0.3im
    CA[16, 16] = 0.2
    A.pair[(1, 2)] = CA
    CB = zeros(ComplexF64, 16, 16)
    CB[16, 16] = 0.4
    A.pair[(2, 3)] = CB
    B = ChiTable(4)
    for i = 1:4, j = (i+1):4
        C = zeros(ComplexF64, 16, 16)
        C[6, 6] = 2.0^(-(j - i))
        B.pair[(i, j)] = C
    end
    B.site[2, 1] = 0.1
    return A, B
end

"""
    tail_quantity_checks() -> (; checks, passed, failures)

`r_tau`, `beta_tau` and both tail curves against hand-worked values on
`tail_check_tables()`, an empty table, and a brute-force minimization over a
fine grid of thresholds (which can only lie at or above the infimum and must
come within 1e-6 of it).
"""
function tail_quantity_checks()
    A, B = tail_check_tables()
    pa = TailProfile(A)
    pb = TailProfile(B)
    ok(x, y) = isapprox(x, y; rtol = 1e-12, atol = 1e-14)
    cases = Pair{String,Bool}[
        # A, exactly sparse: below every magnitude r counts coordinates (4 at site 2) and beta = 0
        "A r(0.1) = 4, beta(0.1) = 0"=>ok(r_tau(A, 0.1), 4)&&beta_tau(A, 0.1)==0,
        # site 2 at tau = 0.3: 1 + 1 + 0.04/0.09 + 1; beta: 0.3 + 0.3 + 0.2 (0.3 is not > 0.3)
        "A r(0.3) = 31/9, beta(0.3) = 0.8"=>ok(r_tau(A, 0.3), 31/9)&&ok(beta_tau(A, 0.3), 0.8),
        # tau = 1: sum |chi|^2 = 0.38 < 1, floor 1; beta = everything at site 2
        "A r(1) = 1, beta(1) = 1.2"=>ok(r_tau(A, 1.0), 1)&&ok(beta_tau(A, 1.0), 1.2),
        # limits: 4 nu | 31/9 nu + 0.2 | 2.375 nu + 0.8 | nu + 1.2
        "A curves nu = 0.01: oracle 0.04, bound 1.92"=>ok(tail_curves(pa, 0.01).oracle, 0.04)&&ok(tail_curves(pa, 0.01).bound, 1.92),
        "A curves nu = 1: oracle 2.2, bound 67.2"=>ok(tail_curves(pa, 1.0).oracle, 2.2)&&ok(
            tail_curves(pa, 1.0).bound,
            67.2,
        ),
        # B with a tail: coordinates <= 0.2 are 0.125 (1,4) and 0.1 (site 1)
        "B r(0.2) = 3, beta(0.2) = 0.225"=>ok(r_tau(B, 0.2), 3)&&ok(beta_tau(B, 0.2), 0.225),
        "B r(0.3) = 97/36, beta(0.3) = 0.475"=>ok(r_tau(B, 0.3), 97/36)&&ok(
            beta_tau(B, 0.3),
            0.475,
        ),
        # limits: 4 nu | 3.64 nu + 0.1 | 3 nu + 0.225 | 2.25 nu + 0.475 | nu + 1.25
        "B oracle nu = 0.05 is 0.2 (tau -> 0.1)"=>ok(tail_curves(pb, 0.05).oracle, 0.2),
        "B oracle nu = 0.5 is 1.6 (tau -> 0.5), bound 44 (tau = Inf)"=>ok(
            tail_curves(pb, 0.5).oracle,
            1.6,
        )&&ok(tail_curves(pb, 0.5).bound, 44)&&tail_curves(pb, 0.5).tau_oracle==0.5&&isinf(
            tail_curves(pb, 0.5).tau_bound,
        ),
        "empty table: r = 1, beta = 0, oracle = nu"=>(
            E = ChiTable(2);
            ok(r_tau(E, 0.3), 1)&&beta_tau(E, 0.3)==0&&ok(
                tail_curves(TailProfile(E), 0.07).oracle,
                0.07,
            )
        ),
    ]
    # brute force over thresholds, including points just below every magnitude
    brute = true
    for (T, p) in ((A, pa), (B, pb)), nu in (1e-3, 0.03, 0.2, 0.5, 2.0)
        grid =
            vcat(10 .^ range(-4, 2; length = 2001), [a * (1 - 1e-9) for a in p.tau if isfinite(a)])
        ob = minimum(r_tau(T, t) * nu + beta_tau(T, t) for t in grid)
        bb = minimum(48 * r_tau(T, t) * nu + 16 * beta_tau(T, t) for t in grid)
        c = tail_curves(p, nu)
        brute &=
            (c.oracle <= ob + 1e-12) &&
            (ob - c.oracle <= 1e-6) &&
            (c.bound <= bb + 1e-12) &&
            (bb - c.bound <= 1e-5)
    end
    push!(cases, "brute-force grid minimum agrees" => brute)
    failures = [k for (k, v) in cases if !v]
    return (checks = length(cases), passed = isempty(failures), failures = failures)
end
