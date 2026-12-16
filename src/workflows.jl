# Explicit opt-in learning workflows; the historical entry points remain unchanged.

"""
Output of `learn_lindbladian_paper` or `learn_lindbladian_comparison`.

`coefficients` precedes physical projection; use it for support diagnostics.
`physical` contains the simulatable model and numerical feasibility diagnostics.
`marginal_error` is supplied by the caller, not certified from the measurements.
The time derivative fit remains `:empirical_chebyshev` in both workflows.
"""
struct LindbladianWorkflowResult
    method::Symbol
    aggregation::Symbol
    identity_control::Bool
    marginal_error::Float64
    alpha_bar::Float64
    traces::PTMTimeTraces
    coefficients::CoefficientLearningResult
    physical::LocalProjectionResult
end

function _learn_lindbladian_workflow(
    dataset::Union{ProcessShadowDataset,WorkflowAccumulator},
    locality::Integer;
    method::Symbol,
    aggregation::Symbol,
    alpha_bar::Real,
    marginal_error::Real,
    degree::Integer,
    groups::Integer,
    refinement::Symbol,
    refinement_tolerance::Real,
    solver_tolerance::Real,
    maximum_iterations::Integer,
    threaded::Bool,
)
    strength = Float64(alpha_bar)
    uncertainty = Float64(marginal_error)
    isfinite(uncertainty) && uncertainty >= 0 ||
        throw(ArgumentError("marginal_error must be finite and nonnegative"))
    horizon = paper_time_horizon(strength, locality)
    times = dataset isa WorkflowAccumulator ? dataset.times : dataset.design.times
    maximum(times) <= horizon * (1 + 8eps(Float64)) ||
        throw(ArgumentError("dataset times exceed 1 / (4 alpha_bar locality)"))
    traces = if dataset isa WorkflowAccumulator
        dataset.plan.locality == locality ||
            throw(ArgumentError("workflow locality differs from the archive plan"))
        aggregation != :mom ||
            groups == dataset.groups ||
            throw(ArgumentError("workflow groups differ from the archive accumulator"))
        dataset.exact_zero && dataset.trace_preservation || throw(
            ArgumentError("learning workflows require analytic zero and trace preservation"),
        )
        workflow_traces(dataset; aggregation, identity_control = true)
    else
        estimate_controlled_ptm_time_traces(
            dataset,
            locality;
            aggregation,
            groups,
            identity_control = true,
            exact_zero = true,
            trace_preservation = true,
            threaded,
        )
    end
    ptm = estimate_ptm_derivatives(traces; degree, exact_intercept = true)
    coefficients = recover_thresholded_coefficients(ptm; marginal_error = uncertainty)
    physical = project_to_local_lindbladian(
        coefficients;
        alpha_bar = strength,
        refinement,
        refinement_tolerance,
        solver_tolerance,
        maximum_iterations,
    )
    return LindbladianWorkflowResult(
        method,
        aggregation,
        true,
        uncertainty,
        strength,
        traces,
        coefficients,
        physical,
    )
end

"""
    learn_lindbladian_paper(dataset, locality; alpha_bar, marginal_error,
                           degree=1, groups=7, ...)

Learn unknown local interactions with identity-controlled process shadows,
standard disjoint-shot median-of-means, thresholding of local Fierz sums at
`2marginal_error` before inversion, and sitewise local-GKSL physical projection.
No graph, operator family, or true coefficients are supplied to the learner.

The caller supplies a strength bound `alpha_bar` and a local-sum error allowance
`marginal_error`, which must include statistical and derivative approximation
errors to invoke the corresponding deterministic recovery bound. Zero allows
an unthresholded diagnostic. Neither this allowance nor the empirical QR time
fit is an automatic end-to-end confidence certificate. Evolution times must
lie in the paper's interval, including zero and at least one positive time.
The dataset is read without mutation. Historical `learn_coefficients` behavior
is unchanged.
"""
function learn_lindbladian_paper(
    dataset::Union{ProcessShadowDataset,WorkflowAccumulator},
    locality::Integer;
    alpha_bar::Real,
    marginal_error::Real,
    degree::Integer = 1,
    groups::Integer = dataset isa WorkflowAccumulator ? dataset.groups : 7,
    solver_tolerance::Real = 1e-7,
    maximum_iterations::Integer = 500,
    threaded::Bool = true,
)
    return _learn_lindbladian_workflow(
        dataset,
        locality;
        method = :paper,
        aggregation = :mom,
        alpha_bar,
        marginal_error,
        degree,
        groups,
        refinement = :none,
        refinement_tolerance = solver_tolerance,
        solver_tolerance,
        maximum_iterations,
        threaded,
    )
end

"""Run the paper workflow on an already accumulated archive prefix, without loading shots."""
learn_lindbladian_paper(accumulator::WorkflowAccumulator; kwargs...) =
    learn_lindbladian_paper(accumulator, accumulator.plan.locality; kwargs...)

"""
    learn_lindbladian_comparison(dataset, locality; alpha_bar, marginal_error,
                                aggregation=:mean, refinement=:ptm, ...)

Compare variance reduction without supplying the unknown interaction structure.
The default replaces shot MoM by ordinary means of the same identity-controlled
values, then refines the physical fit using weighted PTM derivative residuals.
Refinement keeps the primary sitewise correction within `refinement_tolerance`
of the feasible first-stage fit; a failed or worsening refinement is discarded.
The weights are analytic shadow second-moment weights, not estimated covariance.

Use `refinement=:none` for the ordinary-mean ablation, or `aggregation=:mom`
to isolate refinement with the paper workflow's shot estimator. `groups` applies
only to MoM; ordinary means use one group. No improvement on every dataset is
guaranteed. The supplied-error and empirical-regression qualifications of
`learn_lindbladian_paper` also apply here.
"""
function learn_lindbladian_comparison(
    dataset::Union{ProcessShadowDataset,WorkflowAccumulator},
    locality::Integer;
    alpha_bar::Real,
    marginal_error::Real,
    degree::Integer = 1,
    aggregation::Symbol = :mean,
    groups::Integer = dataset isa WorkflowAccumulator ? dataset.groups : 7,
    refinement::Symbol = :ptm,
    refinement_tolerance::Real = 1e-6,
    solver_tolerance::Real = 1e-7,
    maximum_iterations::Integer = 500,
    threaded::Bool = true,
)
    return _learn_lindbladian_workflow(
        dataset,
        locality;
        method = :comparison,
        aggregation,
        alpha_bar,
        marginal_error,
        degree,
        groups,
        refinement,
        refinement_tolerance,
        solver_tolerance,
        maximum_iterations,
        threaded,
    )
end

"""Run the comparison workflow on the same archive histograms used by the paper workflow."""
learn_lindbladian_comparison(accumulator::WorkflowAccumulator; kwargs...) =
    learn_lindbladian_comparison(accumulator, accumulator.plan.locality; kwargs...)
