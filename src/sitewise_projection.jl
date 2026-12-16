# Paper-matched local coefficient projection and optional constrained PTM refinement.
# Uses the local block and model helpers from projection.jl; historical APIs are unchanged.

"""
    sitewise_coefficient_errors(nqubits, h, G, reference_h, reference_G)

Return the weighted coefficient error at each site: twice the sum of Hamiltonian
absolute errors plus the sum of complex dissipative absolute errors. All ordered
Kossakowski coordinates are counted, including coordinates absent from either
dictionary. Thus estimated false positives contribute to the error.
"""
function sitewise_coefficient_errors(
    nqubits::Integer,
    hamiltonian::AbstractDict,
    dissipative::AbstractDict,
    reference_hamiltonian::AbstractDict,
    reference_dissipative::AbstractDict,
)
    n = Int(nqubits)
    n > 0 || throw(ArgumentError("nqubits must be positive"))
    errors = zeros(n)
    for word in union(keys(hamiltonian), keys(reference_hamiltonian))
        value = 2abs(get(hamiltonian, word, 0.0) - get(reference_hamiltonian, word, 0.0))
        isfinite(value) || throw(ArgumentError("Hamiltonian differences must be finite"))
        for site in word.sites
            1 <= site <= n || throw(ArgumentError("Hamiltonian site exceeds nqubits"))
            errors[site] += value
        end
    end
    for pair in union(keys(dissipative), keys(reference_dissipative))
        value = abs(get(dissipative, pair, 0.0im) - get(reference_dissipative, pair, 0.0im))
        isfinite(value) || throw(ArgumentError("dissipative differences must be finite"))
        for site in _union_sites(pair...)
            1 <= site <= n || throw(ArgumentError("dissipative site exceeds nqubits"))
            errors[site] += value
        end
    end
    return errors
end

"""Maximum of `sitewise_coefficient_errors`, the weighted local coefficient 1-norm."""
sitewise_coefficient_error(args...) = maximum(sitewise_coefficient_errors(args...))

"""
Physical reconstruction in weighted sitewise coefficient 1-norm.

`objective_value` and `objective_bound` describe the first numerical solve;
`sitewise_correction` measures the actual returned coefficients relative to the
Hermitian target after cleanup. An unavailable solver bound is `NaN`, not a
certificate. `cleanup_displacement` uses the same weighted sitewise norm.
`refinement_objective_limit` bounds an accepted secondary fit's actual correction.
`candidate_correction` and `candidate_ptm_residual` retain the cleaned secondary
candidate's diagnostics even when it is rejected; they are `NaN` if unavailable.
The PTM residual is an analytically weighted sum of squares, not a likelihood or
a full-covariance chi-squared statistic. No supplied graph or operator family is used.
"""
struct LocalProjectionResult
    nqubits::Int
    locality::Int
    source::CoefficientLearningResult
    hamiltonian::Dict{PauliWord,Float64}
    dissipative::Dict{PauliPair,ComplexF64}
    chi::Dict{PauliPair,ComplexF64}
    local_blocks::Dict{Tuple{Vararg{Int}},Matrix{ComplexF64}}
    model::LocalLindbladian
    objective_value::Float64
    objective_bound::Float64
    first_stage_correction::Float64
    sitewise_correction::Float64
    sitewise_corrections::Vector{Float64}
    input_hermiticity_residual::Float64
    trace_preservation_residual::Float64
    model_dissipative_reconstruction_residual::Float64
    cleanup_displacement::Float64
    minimum_solver_block_eigenvalue::Float64
    minimum_projected_block_eigenvalue::Float64
    site_block_traces::Vector{Float64}
    site_trace_budget::Float64
    trace_budget_violation::Float64
    projection_termination_status::String
    projection_primal_status::String
    refinement_termination_status::String
    refinement_primal_status::String
    refinement_used::Bool
    refinement_objective_limit::Float64
    first_stage_ptm_residual::Float64
    weighted_ptm_residual::Float64
    candidate_correction::Float64
    candidate_ptm_residual::Float64
end

# Shared numerical diagnostics and sparse Pauli predictions

function _site_block_traces(nqubits, blocks)
    traces = zeros(nqubits)
    for (region, block) in blocks, site in region
        traces[site] += real(tr(block))
    end
    return traces
end

function _embed_local_blocks(blocks)
    dissipative = Dict{PauliPair,ComplexF64}()
    for region in sort!(collect(keys(blocks)); by = region -> (length(region), region))
        basis = local_pauli_basis(collect(region))
        block = blocks[region]
        for first in eachindex(basis), second in eachindex(basis)
            pair = (basis[first], basis[second])
            dissipative[pair] = get(dissipative, pair, 0.0im) + block[first, second]
        end
    end
    return dissipative
end

function _clean_sitewise_blocks(nqubits, raw_blocks, budget)
    blocks = Dict{Tuple{Vararg{Int}},Matrix{ComplexF64}}()
    minimum_raw = Inf
    for (region, raw) in raw_blocks
        blocks[region], eigenvalue = _clip_psd(raw, 0.0)
        minimum_raw = min(minimum_raw, eigenvalue)
    end
    traces = _site_block_traces(nqubits, blocks)
    largest = maximum(traces)
    if largest > budget
        # A common downward scaling preserves every PSD block and enforces all
        # site budgets simultaneously. The margin absorbs summation rounding.
        scale = (budget / largest) * (1 - 16eps(Float64))
        for block in values(blocks)
            block .*= scale
        end
    end
    return blocks, minimum_raw
end

function _local_pauli_commutation_sign(left::PauliWord, right::PauliWord)
    first, second, sign = 1, 1, 1
    while first <= length(left.sites) && second <= length(right.sites)
        if left.sites[first] < right.sites[second]
            first += 1
        elseif right.sites[second] < left.sites[first]
            second += 1
        else
            left.axes[first] != right.axes[second] && (sign = -sign)
            first += 1
            second += 1
        end
    end
    return sign
end

function _add_local_ptm_value!(predictions, pair, value)
    current = predictions[pair]
    if current isa JuMP.GenericAffExpr
        # These accumulators are owned by predictions. Mutating them avoids
        # copying a growing affine expression for every contributing block.
        JuMP.add_to_expression!(current, value)
    else
        predictions[pair] = current + value
    end
    return nothing
end

function _local_ptm_predictions(ptm::PTMDerivativeEstimate, hamiltonian, dissipative)
    predictions = Dict{PauliPair,Any}(pair => 0.0 for pair in keys(ptm.values))
    # Only queries whose phase-free product P*Q equals R can receive a term
    # proportional to R*Q. If P*Q = phase*R, then R*Q = conj(phase)*P.
    # Grouping actual queries also supports incomplete observation sets.
    queries = Dict{PauliWord,Vector{Tuple{PauliPair,ComplexF64}}}()
    for pair in keys(ptm.values)
        phase, product = _multiply_pauli_words(pair...)
        push!(get!(queries, product, Tuple{PauliPair,ComplexF64}[]), (pair, conj(phase)))
    end
    for (word, coefficient) in hamiltonian
        haskey(queries, word) || continue
        for (pair, phase) in queries[word]
            _local_pauli_commutation_sign(word, pair[2]) == 1 && continue
            _add_local_ptm_value!(predictions, pair, real(-2im * phase * coefficient))
        end
    end
    for ((left, right), coefficient) in dissipative
        phase, product = _multiply_pauli_words(right, left)
        haskey(queries, product) || continue
        pair_sign = _local_pauli_commutation_sign(left, right)
        for (pair, query_phase) in queries[product]
            left_sign = _local_pauli_commutation_sign(left, pair[2])
            right_sign = _local_pauli_commutation_sign(right, pair[2])
            # A*Q*B - (B*A*Q + Q*B*A)/2 is this scalar times B*A*Q.
            # In particular, disjoint Q must not be discarded for nonunital terms.
            factor = right_sign * pair_sign - (1 + left_sign * right_sign) / 2
            iszero(factor) && continue
            _add_local_ptm_value!(
                predictions,
                pair,
                real(factor * phase * query_phase * coefficient),
            )
        end
    end
    return predictions
end

function _weighted_local_ptm_residual(ptm, hamiltonian, dissipative)
    isempty(ptm.values) && return NaN
    predictions = _local_ptm_predictions(ptm, hamiltonian, dissipative)
    return sum(
        3.0^(-length(pair[1].sites) - length(pair[2].sites)) * (predictions[pair] - target)^2 for
        (pair, target) in ptm.values
    )
end

function _acceptable_local_projection(model)
    status = JuMP.termination_status(model)
    primal = JuMP.primal_status(model)
    return status in (JuMP.MOI.OPTIMAL, JuMP.MOI.ALMOST_OPTIMAL, JuMP.MOI.SLOW_PROGRESS) &&
           primal in (JuMP.MOI.FEASIBLE_POINT, JuMP.MOI.NEARLY_FEASIBLE_POINT)
end

# Full local cone, per-site trace budgets, and complex-magnitude residuals

"""
    project_to_local_lindbladian(result; alpha_bar, refinement=:none, ...)

Fit all local PSD Kossakowski blocks in weighted sitewise coefficient 1-norm,
with per-site trace budget `(4^k-1)*alpha_bar`. The Hamiltonian is retained
exactly in the baseline, since it is unconstrained and uncoupled from the blocks.

`refinement=:ptm` performs a second fit to `result.ptm`, weighted by
`3^(-weight(P)-weight(Q))`, allowing Hamiltonian coefficients to vary as well.
Its primary correction may increase by at most `refinement_tolerance` above
the cleaned first-stage correction. The solver uses half this allowance,
reserving the other half for numerical feasibility and PSD cleanup. The returned
secondary solution must pass
that check after PSD/trace cleanup and must not increase the weighted PTM
residual; otherwise the first-stage solution is retained. This is a numerical
comparison method, with no assertion that its true parameter error decreases.

The source estimate must have locality at most `k`; no active-region restriction
is accepted. Solver tolerances and post-cleanup diagnostics remain explicit and
do not by themselves certify the manuscript's statistical error assumptions.
"""
function project_to_local_lindbladian(
    result::CoefficientLearningResult;
    alpha_bar::Real,
    solver_tolerance::Real = 1e-7,
    maximum_iterations::Integer = 500,
    refinement::Symbol = :none,
    refinement_tolerance::Real = solver_tolerance,
    silent::Bool = true,
)
    strength = Float64(alpha_bar)
    tolerance = Float64(solver_tolerance)
    slack = Float64(refinement_tolerance)
    iterations = Int(maximum_iterations)
    isfinite(strength) && strength > 0 ||
        throw(ArgumentError("alpha_bar must be finite and positive"))
    isfinite(tolerance) && tolerance > 0 ||
        throw(ArgumentError("solver_tolerance must be finite and positive"))
    isfinite(slack) && slack >= 0 ||
        throw(ArgumentError("refinement_tolerance must be finite and nonnegative"))
    iterations > 0 || throw(ArgumentError("maximum_iterations must be positive"))
    refinement in (:none, :ptm) || throw(ArgumentError("refinement must be :none or :ptm"))
    n, k = result.nqubits, result.locality
    1 <= k <= n || throw(ArgumentError("locality must lie in 1:nqubits"))
    result.ptm.nqubits == n && result.ptm.locality == k ||
        throw(ArgumentError("PTM dimensions do not match coefficient estimate"))
    all(isfinite, values(result.ptm.values)) ||
        throw(ArgumentError("PTM derivative observations must be finite"))
    all(keys(result.ptm.values)) do pair
        support = _union_sites(pair...)
        return length(support) <= k && all(site -> 1 <= site <= n, support)
    end || throw(ArgumentError("PTM queries must lie within the n-qubit k-local query set"))
    refinement == :ptm &&
        isempty(result.ptm.values) &&
        throw(ArgumentError("PTM refinement requires derivative observations"))
    pairs = _nonidentity_k_local_pairs(n, k)
    hwords = [left for (left, right) in pairs if left == right]
    allowed_pairs, allowed_words = Set(pairs), Set(hwords)
    all(pair -> pair in allowed_pairs, keys(result.dissipative)) ||
        throw(ArgumentError("dissipative coordinates must be nonidentity and k-local"))
    all(word -> word in allowed_words, keys(result.hamiltonian)) ||
        throw(ArgumentError("Hamiltonian coordinates must be nonidentity and k-local"))
    all(isfinite, values(result.hamiltonian)) && all(isfinite, values(result.dissipative)) ||
        throw(ArgumentError("coefficient estimates must be finite"))
    target, input_residual = _hermitian_target(result, pairs)
    htarget = Dict(word => get(result.hamiltonian, word, 0.0) for word in hwords)
    budget = (4.0^k - 1) * strength
    isfinite(budget) || throw(ArgumentError("site trace budget is not finite"))
    regions =
        Tuple{Vararg{Int}}[Tuple(region) for size = 1:k for region in _regions_of_size(n, size)]
    bases = [local_pauli_basis(collect(region)) for region in regions]
    indices = [Dict(word => index for (index, word) in enumerate(basis)) for basis in bases]

    model = JuMP.Model(Clarabel.Optimizer)
    silent && JuMP.set_silent(model)
    JuMP.set_optimizer_attribute(model, "tol_gap_abs", tolerance)
    JuMP.set_optimizer_attribute(model, "tol_feas", tolerance)
    JuMP.set_optimizer_attribute(model, "tol_infeas_abs", tolerance)
    JuMP.set_optimizer_attribute(model, "max_iter", iterations)
    block_variables = Any[]
    for (index, basis) in enumerate(bases)
        dimension = length(basis)
        push!(
            block_variables,
            JuMP.@variable(
                model,
                [1:dimension, 1:dimension] in JuMP.HermitianPSDCone(),
                base_name="local_X_$index"
            )
        )
    end
    hvariables = JuMP.@variable(model, [1:length(hwords)], base_name="local_h")
    hdistances =
        JuMP.@variable(model, [1:length(hwords)], lower_bound=0.0, base_name="local_h_distance")
    distances =
        JuMP.@variable(model, [1:length(pairs)], lower_bound=0.0, base_name="local_G_distance")
    eta = JuMP.@variable(model, lower_bound=0.0, base_name="local_eta")
    hexpressions = Dict(word => hvariables[index] for (index, word) in enumerate(hwords))
    expressions = Dict{PauliPair,Any}()
    for (index, pair) in enumerate(pairs)
        left, right = pair
        expression = sum(
            block_variables[r][indices[r][left], indices[r][right]] for
            r in eachindex(regions) if haskey(indices[r], left) && haskey(indices[r], right)
        )
        expressions[pair] = expression
        JuMP.@constraint(
            model,
            [distances[index], real(expression - target[pair]), imag(expression - target[pair])] in
            JuMP.SecondOrderCone()
        )
    end
    for (index, word) in enumerate(hwords)
        JuMP.fix(hvariables[index], htarget[word]; force = true)
        JuMP.@constraint(model, hvariables[index] - htarget[word] <= hdistances[index])
        JuMP.@constraint(model, htarget[word] - hvariables[index] <= hdistances[index])
    end
    for site = 1:n
        JuMP.@constraint(
            model,
            2sum(hdistances[index] for (index, word) in enumerate(hwords) if site in word.sites) +
            sum(
                distances[index] for
                (index, pair) in enumerate(pairs) if site in _union_sites(pair...)
            ) <= eta
        )
        JuMP.@constraint(
            model,
            sum(
                real(block_variables[r][diagonal, diagonal]) for
                r in eachindex(regions) if site in regions[r] for diagonal in eachindex(bases[r])
            ) <= budget
        )
    end
    JuMP.@objective(model, Min, eta)
    JuMP.optimize!(model)
    _acceptable_local_projection(model) || error(
        "sitewise projection failed: $(JuMP.termination_status(model)), $(JuMP.primal_status(model))",
    )
    projection_status = string(JuMP.termination_status(model))
    projection_primal = string(JuMP.primal_status(model))
    objective = JuMP.value(eta)
    objective_bound = try
        Float64(JuMP.objective_bound(model))
    catch
        NaN
    end
    raw_blocks = Dict(
        regions[index] => Matrix{ComplexF64}(JuMP.value.(variable)) for
        (index, variable) in enumerate(block_variables)
    )
    blocks, minimum_raw = _clean_sitewise_blocks(n, raw_blocks, budget)
    hamiltonian = copy(htarget)
    dissipative = _embed_local_blocks(blocks)
    raw_dissipative = _embed_local_blocks(raw_blocks)
    cleanup = sitewise_coefficient_error(n, hamiltonian, dissipative, hamiltonian, raw_dissipative)
    first_correction = sitewise_coefficient_error(n, hamiltonian, dissipative, htarget, target)
    first_ptm_residual = _weighted_local_ptm_residual(result.ptm, hamiltonian, dissipative)
    selected_ptm_residual = first_ptm_residual
    objective_limit = first_correction + slack
    refinement_status, refinement_primal = "NOT_RUN", "NO_SOLUTION"
    refinement_used = false
    candidate_correction, candidate_ptm_residual = NaN, NaN

    if refinement == :ptm
        for variable in hvariables
            JuMP.unfix(variable)
        end
        # Preserve room for solver feasibility residuals and spectral cleanup.
        # Acceptance below still checks the original, declared full allowance.
        JuMP.@constraint(model, eta <= first_correction + slack / 2)
        predictions = _local_ptm_predictions(result.ptm, hexpressions, expressions)
        # Build the sum inside JuMP so quadratic terms accumulate in place.
        JuMP.@objective(
            model,
            Min,
            sum(
                3.0^(-length(pair[1].sites) - length(pair[2].sites)) *
                (predictions[pair] - value)^2 for (pair, value) in result.ptm.values
            )
        )
        JuMP.optimize!(model)
        refinement_status = string(JuMP.termination_status(model))
        refinement_primal = string(JuMP.primal_status(model))
        if _acceptable_local_projection(model)
            candidate_raw = Dict(
                regions[index] => Matrix{ComplexF64}(JuMP.value.(variable)) for
                (index, variable) in enumerate(block_variables)
            )
            candidate_blocks, candidate_minimum = _clean_sitewise_blocks(n, candidate_raw, budget)
            candidate_h =
                Dict(word => JuMP.value(hvariables[index]) for (index, word) in enumerate(hwords))
            candidate_G = _embed_local_blocks(candidate_blocks)
            correction = sitewise_coefficient_error(n, candidate_h, candidate_G, htarget, target)
            residual = _weighted_local_ptm_residual(result.ptm, candidate_h, candidate_G)
            candidate_correction, candidate_ptm_residual = correction, residual
            if correction <= objective_limit && residual <= first_ptm_residual
                blocks, minimum_raw = candidate_blocks, candidate_minimum
                hamiltonian, dissipative = candidate_h, candidate_G
                selected_ptm_residual = residual
                cleanup = sitewise_coefficient_error(
                    n,
                    candidate_h,
                    candidate_G,
                    candidate_h,
                    _embed_local_blocks(candidate_raw),
                )
                refinement_used = true
            end
        end
    end

    corrections = sitewise_coefficient_errors(n, hamiltonian, dissipative, htarget, target)
    traces = _site_block_traces(n, blocks)
    chi, _, trace_residual = _canonical_chi(hamiltonian, dissipative)
    physical_model = _projected_model(n, hamiltonian, blocks)
    reconstructed = _model_dissipative(physical_model)
    reconstruction_residual =
        maximum(abs(get(reconstructed, pair, 0.0im) - value) for (pair, value) in dissipative)
    minimum_projected = minimum(minimum(eigvals(Hermitian(block))) for block in values(blocks))
    return LocalProjectionResult(
        n,
        k,
        result,
        hamiltonian,
        dissipative,
        chi,
        blocks,
        physical_model,
        objective,
        objective_bound,
        first_correction,
        maximum(corrections),
        corrections,
        input_residual,
        trace_residual,
        reconstruction_residual,
        cleanup,
        minimum_raw,
        minimum_projected,
        traces,
        budget,
        max(0.0, maximum(traces) - budget),
        projection_status,
        projection_primal,
        refinement_status,
        refinement_primal,
        refinement_used,
        objective_limit,
        first_ptm_residual,
        selected_ptm_residual,
        candidate_correction,
        candidate_ptm_residual,
    )
end
