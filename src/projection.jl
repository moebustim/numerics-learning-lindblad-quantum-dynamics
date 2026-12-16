"""
Local semidefinite projection onto valid `k`-local Lindblad generators.

The global Kossakowski matrix is represented as an embedded sum of Hermitian
positive-semidefinite blocks, one for every nonempty region of size at most
`k`.  This is essential: clipping the spectrum of one global matrix can fill
entries whose union support exceeds `k` and therefore destroy locality.

The objective minimizes the largest real-coordinate error relative to the
Hermitian part of the learned Kossakowski coefficients.  It is the complex
counterpart of the entrywise SDP in the associated manuscript. Clarabel solves the conic
problem through JuMP; a final numerical eigenvalue clip guarantees that every
returned local block is positive semidefinite to machine precision.
"""

# Uses the preceding learning/operator layers, with JuMP and Clarabel for the SDP.

"""
A physical local-GKSL projection, its source estimate, and solver diagnostics.
`model` realizes the returned local blocks; `chi` includes the canonical
trace-preserving identity coordinates. `objective_value` is the first SDP's
real-coordinate minimax objective, while `max_entrywise_correction` measures
complex entry magnitudes after refinement and numerical cleanup.
"""
struct PSDProjectionResult
    nqubits::Int
    locality::Int
    source::CoefficientLearningResult
    hamiltonian::Dict{PauliWord,Float64}
    dissipative::Dict{PauliPair,ComplexF64}
    chi::Dict{PauliPair,ComplexF64}
    local_blocks::Dict{Tuple{Vararg{Int}},Matrix{ComplexF64}}
    model::LocalLindbladian
    chi_identity_identity::Float64
    objective_value::Float64
    max_entrywise_correction::Float64
    input_hermiticity_residual::Float64
    trace_preservation_residual::Float64
    model_dissipative_reconstruction_residual::Float64
    cleanup_displacement::Float64
    minimum_solver_block_eigenvalue::Float64
    minimum_projected_block_eigenvalue::Float64
    total_block_trace::Float64
    trace_budget::Union{Nothing,Float64}
    trace_budget_violation::Float64
    projection_termination_status::String
    projection_primal_status::String
    refinement_termination_status::String
    refinement_primal_status::String
    refinement_used::Bool
end

# Hermitian targets, local block cleanup, and physical model reconstruction

function _nonidentity_k_local_pairs(nqubits::Int, locality::Int)
    return PauliPair[
        pair for pair in local_ptm_pairs(nqubits, locality) if
        !isempty(pair[1].sites) && !isempty(pair[2].sites)
    ]
end

function _hermitian_target(result::CoefficientLearningResult, pairs::Vector{PauliPair})
    target = Dict{PauliPair,ComplexF64}()
    residual = 0.0
    for (left, right) in pairs
        forward = get(result.dissipative, (left, right), 0.0 + 0.0im)
        reverse = get(result.dissipative, (right, left), 0.0 + 0.0im)
        target[(left, right)] = (forward + conj(reverse)) / 2
        residual = max(residual, abs(forward - conj(reverse)) / 2)
    end
    return target, residual
end

function _clip_psd(matrix::AbstractMatrix{<:Number}, cutoff::Float64)
    hermitian = Hermitian((Matrix{ComplexF64}(matrix) + adjoint(Matrix{ComplexF64}(matrix))) / 2)
    decomposition = eigen(hermitian)
    clipped_values = [value > cutoff ? value : 0.0 for value in decomposition.values]
    clipped = decomposition.vectors * Diagonal(clipped_values) * adjoint(decomposition.vectors)
    return Matrix{ComplexF64}((clipped + adjoint(clipped)) / 2), minimum(decomposition.values)
end

function _canonical_chi(
    hamiltonian::Dict{PauliWord,Float64},
    dissipative::Dict{PauliPair,ComplexF64},
)
    identity_word = PauliWord()
    chi = Dict{PauliPair,ComplexF64}()
    anticommutator = Dict{PauliWord,ComplexF64}()
    for (pair, coefficient) in dissipative
        left, right = pair
        chi[pair] = coefficient
        phase, product = _multiply_pauli_words(right, left)
        anticommutator[product] = get(anticommutator, product, 0.0 + 0.0im) + coefficient * phase
    end
    words = Set{PauliWord}(keys(hamiltonian))
    union!(words, keys(anticommutator))
    delete!(words, identity_word)
    for word in words
        coefficient = real(get(anticommutator, word, 0.0 + 0.0im))
        h = get(hamiltonian, word, 0.0)
        chi[(word, identity_word)] = -coefficient / 2 - im * h
        chi[(identity_word, word)] = -coefficient / 2 + im * h
    end
    chi_ii =
        -sum(real(coefficient) for ((left, right), coefficient) in dissipative if left == right)
    chi[(identity_word, identity_word)] = chi_ii

    trace_coefficients = Dict{PauliWord,ComplexF64}()
    for ((left, right), coefficient) in chi
        phase, product = _multiply_pauli_words(right, left)
        trace_coefficients[product] =
            get(trace_coefficients, product, 0.0 + 0.0im) + coefficient * phase
    end
    trace_residual = maximum(abs, values(trace_coefficients); init = 0.0)
    return chi, chi_ii, trace_residual
end

function _projected_model(
    nqubits::Int,
    hamiltonian::Dict{PauliWord,Float64},
    blocks::Dict{Tuple{Vararg{Int}},Matrix{ComplexF64}},
)
    hamiltonian_terms = AbstractLocalOperator[]
    for (word, coefficient) in hamiltonian
        iszero(coefficient) && continue
        push!(
            hamiltonian_terms,
            PauliLocalOperator(collect(word.sites), [PauliTerm(coefficient, word)]),
        )
    end
    jumps = LocalJump[]
    for region in sort!(collect(keys(blocks)); by = region -> (length(region), region))
        # Optional rank truncation was already applied to the stored blocks.
        # Keep every remaining eigendirection and Pauli coefficient here so
        # that `model` realizes those same blocks up to machine precision.
        spectral_tolerance = 100eps(Float64)
        append!(
            jumps,
            jumps_from_kossakowski(collect(region), blocks[region]; atol = spectral_tolerance),
        )
    end
    return LocalLindbladian(nqubits; hamiltonian = hamiltonian_terms, jumps = jumps)
end

function _model_dissipative(model::LocalLindbladian)
    reconstructed = Dict{PauliPair,ComplexF64}()
    for jump in model.jumps
        operator = jump.operator
        operator isa PauliLocalOperator ||
            error("projected jumps must remain Pauli-local operators")
        for left_term in operator.terms, right_term in operator.terms
            pair = (left_term.word, right_term.word)
            reconstructed[pair] =
                get(reconstructed, pair, 0.0 + 0.0im) +
                jump.rate * left_term.coefficient * conj(right_term.coefficient)
        end
    end
    return reconstructed
end

# Local PSD constraints, minimax fit, and optional quadratic refinement

"""
    project_to_valid_lindbladian(result; alpha_bar=nothing,
                                 trace_budget=nothing, ...)

Project a learned canonical Kossakowski matrix onto the cone generated by
positive-semidefinite blocks on every nonempty region of size at most `k`.
The Hamiltonian coefficients are already real in `CoefficientLearningResult`
and are retained unchanged.

If `alpha_bar` is supplied, the manuscript's conservative trace budget
`(4^k-1) * max(alpha_bar,1) * sum(binomial(n,r), r=1:k)` is imposed. An
explicit `trace_budget` overrides it. The returned `model` is a directly
simulatable `LocalLindbladian` assembled from spectral decompositions of the
projected local blocks. `rank_tolerance=0` preserves every positive block
eigenvalue; a positive value requests a gauge-dependent, per-block rank
truncation and its displacement is included in `cleanup_displacement`.

`active_regions` restricts the allowed local blocks when supplied and therefore
can narrow the feasible cone. Optional refinement chooses among near-optimal
fits; if its solve is unsuccessful, the initial feasible fit is retained.
"""
function project_to_valid_lindbladian(
    result::CoefficientLearningResult;
    alpha_bar::Union{Nothing,Real} = nothing,
    trace_budget::Union{Nothing,Real} = nothing,
    solver_tolerance::Real = 1e-7,
    maximum_iterations::Integer = 500,
    rank_tolerance::Real = 0.0,
    refinement_regularization::Real = 1e-10,
    refine::Bool = true,
    active_regions::Union{Nothing,AbstractVector} = nothing,
    silent::Bool = true,
)
    tolerance = Float64(solver_tolerance)
    isfinite(tolerance) && tolerance > 0 ||
        throw(ArgumentError("solver_tolerance must be finite and positive"))
    iterations = Int(maximum_iterations)
    iterations > 0 || throw(ArgumentError("maximum_iterations must be positive"))
    drop_tolerance = Float64(rank_tolerance)
    isfinite(drop_tolerance) && drop_tolerance >= 0 ||
        throw(ArgumentError("rank_tolerance must be finite and nonnegative"))
    regularization = Float64(refinement_regularization)
    isfinite(regularization) && regularization >= 0 ||
        throw(ArgumentError("refinement_regularization must be finite and nonnegative"))

    budget = if !isnothing(trace_budget)
        value = Float64(trace_budget)
        isfinite(value) && value >= 0 ||
            throw(ArgumentError("trace_budget must be finite and nonnegative"))
        value
    elseif !isnothing(alpha_bar)
        strength = Float64(alpha_bar)
        isfinite(strength) && strength > 0 ||
            throw(ArgumentError("alpha_bar must be finite and positive"))
        region_count = sum(binomial(result.nqubits, size) for size = 1:result.locality)
        (4.0^result.locality - 1) * max(strength, 1.0) * region_count
    else
        nothing
    end

    regions = if isnothing(active_regions)
        region_values = Tuple{Vararg{Int}}[]
        for size = 1:result.locality, region in _regions_of_size(result.nqubits, size)
            push!(region_values, Tuple(region))
        end
        region_values
    else
        region_values = Tuple{Vararg{Int}}[]
        for supplied_region in active_regions
            region = _validate_region(supplied_region)
            1 <= length(region) <= result.locality || throw(
                ArgumentError("active regions must be nonempty and have size at most locality"),
            )
            maximum(region) <= result.nqubits ||
                throw(ArgumentError("active-region site exceeds nqubits"))
            push!(region_values, Tuple(region))
        end
        allunique(region_values) || throw(ArgumentError("active regions must be unique"))
        isempty(region_values) &&
            throw(ArgumentError("active_regions must contain at least one region"))
        sort!(region_values; by = region -> (length(region), region))
    end
    words = [local_pauli_basis(collect(region)) for region in regions]
    word_indices = [Dict(word => index for (index, word) in enumerate(basis)) for basis in words]
    target_pairs = _nonidentity_k_local_pairs(result.nqubits, result.locality)
    if !isnothing(active_regions)
        # Coordinates outside every active block are structurally fixed to
        # zero. Retain an uncovered coordinate only when the learned input is
        # nonzero, so that the L-infinity objective still charges its removal;
        # otherwise its four zero constraints are exactly redundant. This is
        # essential for sparse known-graph projections at larger n.
        filter!(target_pairs) do pair
            support = _union_sites(pair[1], pair[2])
            covered = any(region -> all(site -> site in region, support), regions)
            forward = get(result.dissipative, pair, 0.0 + 0.0im)
            reverse = get(result.dissipative, (pair[2], pair[1]), 0.0 + 0.0im)
            return covered || !iszero(forward) || !iszero(reverse)
        end
    end
    target, input_residual = _hermitian_target(result, target_pairs)

    model = JuMP.Model(Clarabel.Optimizer)
    silent && JuMP.set_silent(model)
    JuMP.set_optimizer_attribute(model, "tol_gap_abs", tolerance)
    JuMP.set_optimizer_attribute(model, "tol_feas", tolerance)
    JuMP.set_optimizer_attribute(model, "tol_infeas_abs", tolerance)
    JuMP.set_optimizer_attribute(model, "max_iter", iterations)
    block_variables = Any[]
    for (region_index, basis) in enumerate(words)
        dimension = length(basis)
        variable = JuMP.@variable(
            model,
            [1:dimension, 1:dimension] in JuMP.HermitianPSDCone(),
            base_name="X_$region_index",
        )
        push!(block_variables, variable)
    end
    eta = JuMP.@variable(model, lower_bound=0.0, base_name="eta")

    embedding_regions = Vector{Vector{Int}}(undef, length(target_pairs))
    embedding_expressions = Any[]
    for (pair_index, (left, right)) in enumerate(target_pairs)
        support = _union_sites(left, right)
        embedding_regions[pair_index] = [
            region_index for
            (region_index, region) in enumerate(regions) if all(site -> site in region, support)
        ]
        expression = if isempty(embedding_regions[pair_index])
            0.0 + 0.0im
        else
            sum(
                block_variables[region_index][
                    word_indices[region_index][left],
                    word_indices[region_index][right],
                ] for region_index in embedding_regions[pair_index]
            )
        end
        push!(embedding_expressions, expression)
        target_value = target[(left, right)]
        JuMP.@constraint(model, real(expression) - real(target_value) <= eta)
        JuMP.@constraint(model, real(target_value) - real(expression) <= eta)
        JuMP.@constraint(model, imag(expression) - imag(target_value) <= eta)
        JuMP.@constraint(model, imag(target_value) - imag(expression) <= eta)
    end
    trace_expression = sum(
        real(block_variables[region_index][diagonal, diagonal]) for
        region_index in eachindex(regions) for diagonal in eachindex(words[region_index])
    )
    if !isnothing(budget)
        JuMP.@constraint(model, trace_expression <= budget,)
    end
    JuMP.@objective(model, Min, eta)
    JuMP.optimize!(model)

    status = JuMP.termination_status(model)
    acceptable = status in (JuMP.MOI.OPTIMAL, JuMP.MOI.ALMOST_OPTIMAL, JuMP.MOI.SLOW_PROGRESS)
    acceptable || error("local PSD projection failed with termination status $status")
    primal = JuMP.primal_status(model)
    primal in (JuMP.MOI.FEASIBLE_POINT, JuMP.MOI.NEARLY_FEASIBLE_POINT) ||
        error("local PSD projection returned no feasible primal point ($primal)")
    eta_optimal = JuMP.value(eta)
    projection_status = status
    projection_primal = primal
    first_stage_blocks = [Matrix{ComplexF64}(JuMP.value.(variable)) for variable in block_variables]

    # Resolve the L-infinity optimum's degeneracy by choosing the closest
    # aggregate G in squared coordinate distance. Production runs may disable
    # this optional second solve so every checkpoint uses exactly the same
    # first-stage estimator even if a numerical refinement would fail.
    refinement_status = "NOT_RUN"
    refinement_primal = "NO_SOLUTION"
    refinement_used = false
    solution_blocks = first_stage_blocks
    if refine
        JuMP.@constraint(model, eta <= eta_optimal + tolerance)
        squared_residual = sum(
            (real(embedding_expressions[index]) - real(target[pair]))^2 +
            (imag(embedding_expressions[index]) - imag(target[pair]))^2 for
            (index, pair) in enumerate(target_pairs)
        )
        JuMP.@objective(model, Min, squared_residual + regularization * trace_expression,)
        JuMP.optimize!(model)
        status = JuMP.termination_status(model)
        acceptable = status in (JuMP.MOI.OPTIMAL, JuMP.MOI.ALMOST_OPTIMAL, JuMP.MOI.SLOW_PROGRESS)
        primal = JuMP.primal_status(model)
        refinement_status = string(status)
        refinement_primal = string(primal)
        refinement_used =
            acceptable && primal in (JuMP.MOI.FEASIBLE_POINT, JuMP.MOI.NEARLY_FEASIBLE_POINT)
        if refinement_used
            solution_blocks =
                [Matrix{ComplexF64}(JuMP.value.(variable)) for variable in block_variables]
        end
    end

    blocks = Dict{Tuple{Vararg{Int}},Matrix{ComplexF64}}()
    raw_blocks = Dict{Tuple{Vararg{Int}},Matrix{ComplexF64}}()
    minimum_solver_eigenvalue = Inf
    for region_index in eachindex(regions)
        raw_block = solution_blocks[region_index]
        clipped_block, raw_minimum = _clip_psd(raw_block, drop_tolerance)
        raw_blocks[regions[region_index]] = raw_block
        blocks[regions[region_index]] = clipped_block
        minimum_solver_eigenvalue = min(minimum_solver_eigenvalue, raw_minimum)
    end

    total_trace = sum(real(tr(block)) for block in values(blocks))
    if !isnothing(budget) && total_trace > budget
        scale = budget / total_trace
        for region in keys(blocks)
            blocks[region] .*= scale
        end
        total_trace = budget
    end
    cleanup_displacement =
        maximum(maximum(abs, blocks[region] - raw_blocks[region]) for region in keys(blocks))
    minimum_projected_eigenvalue =
        minimum(minimum(eigvals(Hermitian(block))) for block in values(blocks))

    projected = Dict{PauliPair,ComplexF64}(pair => 0.0 + 0.0im for pair in target_pairs)
    for (region_index, basis) in enumerate(words)
        block = blocks[regions[region_index]]
        for first in eachindex(basis), second in eachindex(basis)
            pair = (basis[first], basis[second])
            projected[pair] = get(projected, pair, 0.0 + 0.0im) + block[first, second]
        end
    end
    max_correction = maximum(abs(projected[pair] - target[pair]) for pair in target_pairs)
    chi, chi_ii, trace_residual = _canonical_chi(result.hamiltonian, projected)
    budget_violation = isnothing(budget) ? 0.0 : max(0.0, total_trace - budget)
    physical_model = _projected_model(result.nqubits, copy(result.hamiltonian), blocks)
    model_dissipative = _model_dissipative(physical_model)
    model_reconstruction_residual = maximum(
        abs(get(model_dissipative, pair, 0.0 + 0.0im) - coefficient) for
        (pair, coefficient) in projected
    )
    return PSDProjectionResult(
        result.nqubits,
        result.locality,
        result,
        copy(result.hamiltonian),
        projected,
        chi,
        blocks,
        physical_model,
        chi_ii,
        eta_optimal,
        max_correction,
        input_residual,
        trace_residual,
        model_reconstruction_residual,
        cleanup_displacement,
        minimum_solver_eigenvalue,
        minimum_projected_eigenvalue,
        total_trace,
        budget,
        budget_violation,
        string(projection_status),
        string(projection_primal),
        refinement_status,
        refinement_primal,
        refinement_used,
    )
end
