#!/usr/bin/env julia
# Reanalyze frozen n=9 shadows with full canonical-chi structure recovery.
# Run from the repository root:
#   julia --project=. scripts/analyze_structure.jl config/grid_k2_structure_n9_gapped.toml
# Pass a config explicitly; the no-argument default is the older cloud-n9 study.
# Use the config's structure section for the threshold, margin, and assumptions.
# Outputs: structure_analysis/ tables, accumulator checkpoints, and provenance.
# This is distinct from the coefficient/projected-model production analysis.


using LearningLindbladian
using Dates
using Printf
using SHA
using TOML

# Reuse the frozen heterogeneous-grid model construction without changing the
# acquisition configuration or manifest. Including this file does not execute
# its CLI because PROGRAM_FILE is this post-hoc driver.
include(joinpath(@__DIR__, "run_lindblad_experiment.jl"))

# ---------------------------------------------------------------------------
# Fallback structure settings; explicit config values take precedence
# ---------------------------------------------------------------------------
const DEFAULT_THRESHOLD = 0.040
const DEFAULT_MARGIN = 0.039
const TRUTH_TOLERANCE = 1e-12

# ---------------------------------------------------------------------------
# Exact-reference and integrity helpers
# ---------------------------------------------------------------------------
function _sha256_file(path::AbstractString)
    return bytes2hex(open(SHA.sha256, path))
end

function _multiply_words(words::PauliWord...)
    phase = 1.0 + 0.0im
    product = PauliWord()
    for word in words
        step_phase, product = LL._multiply_pauli_words(product, word)
        phase *= step_phase
    end
    return phase, product
end

"""Compute exact local generator PTM entries directly from sparse canonical chi."""
function exact_ptm_from_sparse_chi(
    pairs::AbstractVector{PauliPair},
    chi::Dict{PauliPair,ComplexF64},
)
    values = Dict{PauliPair,Float64}()
    for pair in pairs
        output_word, input_word = pair
        value = 0.0 + 0.0im
        for ((left_word, right_word), coefficient) in chi
            phase, product = _multiply_words(output_word, left_word, input_word, right_word)
            isempty(product.sites) && (value += coefficient * phase)
        end
        abs(imag(value)) <= 2e-11 ||
            error("exact PTM entry has unexpected imaginary part $(imag(value)) for $pair")
        values[pair] = real(value)
    end
    return values
end

function _pair_union(pair::PauliPair)
    return Tuple(sort!(unique!(vcat(collect(pair[1].sites), collect(pair[2].sites)))))
end

# ---------------------------------------------------------------------------
# Coefficient support and interaction-edge diagnostics
# ---------------------------------------------------------------------------
function _support_metrics(
    estimated::Dict{PauliPair,ComplexF64},
    truth_chi::Dict{PauliPair,ComplexF64},
    candidates::AbstractVector{PauliPair},
    true_edges::Set{Tuple{Int,Int}},
    threshold::Float64,
    margin::Float64,
)
    selected = Set(keys(estimated))
    truth =
        Set(pair for pair in candidates if abs(get(truth_chi, pair, 0.0 + 0.0im)) > TRUTH_TOLERANCE)
    true_positive = length(intersect(selected, truth))
    false_positive = length(setdiff(selected, truth))
    false_negative = length(setdiff(truth, selected))
    precision = isempty(selected) ? 1.0 : true_positive / length(selected)
    recall = isempty(truth) ? 1.0 : true_positive / length(truth)
    f1 = iszero(precision + recall) ? 0.0 : 2precision * recall / (precision + recall)

    omega_plus = Set(
        pair for pair in candidates if abs(get(truth_chi, pair, 0.0 + 0.0im)) > threshold + margin
    )
    omega_minus = Set(
        pair for pair in candidates if abs(get(truth_chi, pair, 0.0 + 0.0im)) > threshold - margin
    )
    lower_inclusion = issubset(omega_plus, selected)
    upper_inclusion = issubset(selected, omega_minus)

    accepted_error = maximum(
        (abs(value - get(truth_chi, pair, 0.0 + 0.0im)) for (pair, value) in estimated);
        init = 0.0,
    )

    selected_edges = Set{Tuple{Int,Int}}()
    for pair in selected
        sites = _pair_union(pair)
        length(sites) == 2 && push!(selected_edges, (sites[1], sites[2]))
    end
    edge_tp = length(intersect(selected_edges, true_edges))
    edge_precision = isempty(selected_edges) ? 1.0 : edge_tp / length(selected_edges)
    edge_recall = isempty(true_edges) ? 1.0 : edge_tp / length(true_edges)

    return (;
        selected = length(selected),
        true_positive,
        false_positive,
        false_negative,
        precision,
        recall,
        f1,
        lower_inclusion,
        upper_inclusion,
        sandwich = lower_inclusion && upper_inclusion,
        accepted_error,
        selected_edges = length(selected_edges),
        edge_precision,
        edge_recall,
    )
end

function _evaluate(
    accumulator::PTMAccumulator,
    truth_L::Dict{PauliPair,Float64},
    truth_chi::Dict{PauliPair,ComplexF64},
    candidates::Vector{PauliPair},
    true_edges::Set{Tuple{Int,Int}},
    degree::Int,
    threshold::Float64,
    margin::Float64,
    amplification::Int,
)
    snapshot = snapshot_ptm(accumulator)
    ptm = estimate_ptm_derivatives(snapshot.traces; degree = degree)
    recovered = recover_lindbladian_coefficients(ptm)
    generic = threshold_structure(recovered, threshold)
    guarded = guarded_structure_learning(ptm, threshold)
    generic_metrics =
        _support_metrics(generic, truth_chi, candidates, true_edges, threshold, margin)
    guarded_metrics =
        _support_metrics(guarded.accepted, truth_chi, candidates, true_edges, threshold, margin)
    ptm_linf = maximum(abs(ptm.values[pair] - truth_L[pair]) for pair in candidates)
    chi_linf = maximum(
        abs(get(recovered.chi, pair, 0.0 + 0.0im) - get(truth_chi, pair, 0.0 + 0.0im)) for
        pair in candidates
    )
    fit_residual = maximum(values(ptm.max_fit_residual))
    required_ptm_bound = margin / (2amplification)
    return (;
        ptm,
        recovered,
        generic,
        guarded,
        generic_metrics,
        guarded_metrics,
        ptm_linf,
        chi_linf,
        fit_residual,
        threshold,
        margin,
        amplification,
        required_ptm_bound,
        theorem_ptm_event = ptm_linf <= required_ptm_bound,
    )
end

# ---------------------------------------------------------------------------
# Summary and threshold-sweep table construction
# ---------------------------------------------------------------------------
function _row(
    scope::String,
    replicate::Int,
    checkpoint::Int,
    effective_shots::Int,
    channel_uses::Int,
    algorithm::String,
    evaluation,
)
    metrics =
        algorithm == "algorithm1_threshold" ? evaluation.generic_metrics :
        evaluation.guarded_metrics
    uniform_coefficient_event =
        algorithm == "algorithm1_threshold" ? evaluation.chi_linf <= evaluation.margin :
        metrics.accepted_error <= evaluation.margin
    joint_empirical_guard_event =
        metrics.sandwich &&
        uniform_coefficient_event &&
        (algorithm == "algorithm1_threshold" || evaluation.theorem_ptm_event)
    return (;
        scope,
        replicate,
        shots_per_positive_time = checkpoint,
        effective_shots_per_positive_time = effective_shots,
        channel_uses,
        algorithm,
        threshold = evaluation.threshold,
        margin = evaluation.margin,
        selected = metrics.selected,
        true_positive = metrics.true_positive,
        false_positive = metrics.false_positive,
        false_negative = metrics.false_negative,
        precision = metrics.precision,
        recall = metrics.recall,
        f1 = metrics.f1,
        lower_inclusion = metrics.lower_inclusion,
        upper_inclusion = metrics.upper_inclusion,
        support_sandwich = metrics.sandwich,
        accepted_coefficient_linf = metrics.accepted_error,
        selected_edges = metrics.selected_edges,
        edge_precision = metrics.edge_precision,
        edge_recall = metrics.edge_recall,
        ptm_linf = evaluation.ptm_linf,
        chi_linf = evaluation.chi_linf,
        max_fit_residual = evaluation.fit_residual,
        required_ptm_bound = evaluation.required_ptm_bound,
        guarded_ptm_premise = evaluation.theorem_ptm_event,
        uniform_coefficient_event,
        joint_empirical_guard_event,
    )
end

function _write_tsv(path::AbstractString, rows)
    isempty(rows) && error("cannot write an empty table")
    columns = propertynames(first(rows))
    atomic_text(path) do io
        println(io, join(string.(columns), '\t'))
        for row in rows
            println(io, join((string(getproperty(row, column)) for column in columns), '\t'))
        end
    end
    return _sha256_file(path)
end

function _sweep_rows(
    label::String,
    replicate::Int,
    checkpoint::Int,
    effective_shots::Int,
    ptm::PTMDerivativeEstimate,
    recovered::CoefficientLearningResult,
    truth_chi::Dict{PauliPair,ComplexF64},
    candidates::Vector{PauliPair},
    true_edges::Set{Tuple{Int,Int}},
    thresholds,
)
    rows = NamedTuple[]
    for threshold in thresholds
        generic = threshold_structure(recovered, threshold)
        guarded = guarded_structure_learning(ptm, threshold).accepted
        for (algorithm, estimated) in
            (("algorithm1_threshold", generic), ("algorithm2_guarded", guarded))
            metrics = _support_metrics(
                estimated,
                truth_chi,
                candidates,
                true_edges,
                Float64(threshold),
                0.0,
            )
            push!(
                rows,
                (;
                    scope = label,
                    replicate,
                    checkpoint,
                    effective_shots_per_positive_time = effective_shots,
                    algorithm,
                    threshold = Float64(threshold),
                    selected = metrics.selected,
                    true_positive = metrics.true_positive,
                    false_positive = metrics.false_positive,
                    false_negative = metrics.false_negative,
                    precision = metrics.precision,
                    recall = metrics.recall,
                    f1 = metrics.f1,
                    selected_edges = metrics.selected_edges,
                    edge_precision = metrics.edge_precision,
                    edge_recall = metrics.edge_recall,
                ),
            )
        end
    end
    return rows
end

# ---------------------------------------------------------------------------
# Coordinate labels and final coefficient tables
# ---------------------------------------------------------------------------
function _truth_family(pair::PauliPair, truth_chi::Dict{PauliPair,ComplexF64})
    abs(get(truth_chi, pair, 0.0 + 0.0im)) > TRUTH_TOLERANCE || return "zero"
    left, right = pair
    union_size = length(_pair_union(pair))
    if isempty(left.sites) || isempty(right.sites)
        word = isempty(left.sites) ? right : left
        union_size == 2 && return "hamiltonian_coupling"
        first(word.axes) == LL.PAULI_X && return "hamiltonian_field"
        first(word.axes) == LL.PAULI_Z && return "damping_anticommutator"
        return "one_identity_other"
    end
    union_size == 2 && return "bond_dephasing"
    return "damping_kossakowski"
end

function _coordinate_rows(
    scope::String,
    replicate::Int,
    checkpoint::Int,
    effective_shots::Int,
    evaluation,
    truth_chi::Dict{PauliPair,ComplexF64},
    candidates::Vector{PauliPair},
)
    rows = NamedTuple[]
    for pair in candidates
        truth = get(truth_chi, pair, 0.0 + 0.0im)
        algorithm1_estimate = get(evaluation.recovered.chi, pair, 0.0 + 0.0im)
        algorithm2_estimate = get(evaluation.guarded.accepted, pair, 0.0 + 0.0im)
        push!(
            rows,
            (;
                scope,
                replicate,
                checkpoint,
                effective_shots_per_positive_time = effective_shots,
                output_word = string(pair[1]),
                input_word = string(pair[2]),
                union_support_size = length(_pair_union(pair)),
                truth_family = _truth_family(pair, truth_chi),
                truth_real = real(truth),
                truth_imag = imag(truth),
                algorithm1_estimate_real = real(algorithm1_estimate),
                algorithm1_estimate_imag = imag(algorithm1_estimate),
                algorithm2_estimate_real = real(algorithm2_estimate),
                algorithm2_estimate_imag = imag(algorithm2_estimate),
                truth_magnitude = abs(truth),
                algorithm1_estimate_magnitude = abs(algorithm1_estimate),
                algorithm2_estimate_magnitude = abs(algorithm2_estimate),
                algorithm1_absolute_error = abs(algorithm1_estimate - truth),
                algorithm2_accepted_error = haskey(evaluation.guarded.accepted, pair) ?
                                            abs(algorithm2_estimate - truth) : NaN,
                algorithm1_selected = haskey(evaluation.generic, pair),
                algorithm2_selected = haskey(evaluation.guarded.accepted, pair),
            ),
        )
    end
    return rows
end

# ---------------------------------------------------------------------------
# Load frozen inputs, recover each prefix, and write structure analysis
# ---------------------------------------------------------------------------
function main()
    if ARGS in (["--help"], ["-h"])
        println("usage: julia --project=. scripts/analyze_structure.jl CONFIG")
        println("Reanalyze a complete n=9, k=2 acquisition using its frozen runtime.")
        return nothing
    end
    config_path = abspath(
        length(ARGS) >= 1 ? ARGS[1] :
        joinpath(@__DIR__, "..", "config", "grid_k2_cloud_n9_20h.toml"),
    )
    configuration = TOML.parsefile(config_path)
    run_directory = config_directory(config_path, String(configuration["run"]["directory"]))
    manifest_path = joinpath(run_directory, "manifest.toml")
    manifest = read_run_manifest(manifest_path)
    repository = normpath(joinpath(@__DIR__, ".."))
    assert_runtime_provenance(manifest; repository = repository)
    frozen_path = joinpath(run_directory, "input_config.toml")
    configuration_digest(TOML.parsefile(frozen_path)) == configuration_digest(configuration) ||
        error("current and frozen acquisition configurations differ")
    manifest.nqubits == 9 && manifest.locality == 2 ||
        error("this driver is restricted to the frozen n=9, k=2 study")

    println("Deep-verifying $(length(manifest.replicates)) raw replicates...")
    flush(stdout)
    verification = verify_run_chunks(run_directory, manifest)
    verification.ready || error(
        "raw data are incomplete: missing=$(length(verification.missing)), " *
        "invalid=$(length(verification.invalid))",
    )
    println("Verified $(length(verification.complete)) immutable chunks.")

    truth_model, truth_h, truth_G, edges = build_model(configuration)
    components = model_components(configuration)
    configured_design, configured_locality, _ = build_design(configuration)
    run_values = configuration["run"]
    backend_values = configuration["backend"]
    configured_locality == manifest.locality || error("configured and manifested localities differ")
    configured_design.times == manifest.times &&
    configured_design.shots_per_time == manifest.shots_per_time ||
        error("configured and manifested shadow designs differ")
    collect(1:Int(run_values["replicates"])) == manifest.replicates ||
        error("configured and manifested replicate sets differ")
    Int(run_values["chunk_size"]) == manifest.chunk_size ||
        error("configured and manifested chunk sizes differ")
    root_seed(run_values["root_seed"]) == manifest.root_seed ||
        error("configured and manifested root seeds differ")
    manifest.backend_name == "QuantumOpticsBackend" || error("unexpected acquisition backend")
    for key in ("reltol", "abstol", "expansion_tolerance")
        parse(Float64, manifest.backend_options[key]) == Float64(backend_values[key]) ||
            error("configured and manifested backend $key differ")
    end
    parse(Bool, manifest.backend_options["precompute_effective_hamiltonian"]) ==
    Bool(backend_values["precompute_effective_hamiltonian"]) ||
        error("configured and manifested effective-Hamiltonian modes differ")
    model_fingerprint(
        truth_model;
        expansion_tolerance = Float64(backend_values["expansion_tolerance"]),
    ) == manifest.model_hash || error("configured and manifested models differ")
    truth_chi_all, _, truth_tp_residual = LL._canonical_chi(truth_h, truth_G)
    truth_tp_residual <= 2e-12 || error("truth chi is not trace preserving")
    identity_pair = (PauliWord(), PauliWord())
    truth_chi = Dict(
        pair => value for
        (pair, value) in truth_chi_all if pair != identity_pair && abs(value) > TRUTH_TOLERANCE
    )
    plan = ptm_query_plan(manifest.nqubits, manifest.locality)
    candidates = PauliPair[pair for pair in plan.pairs if pair != identity_pair]
    true_edges = Set((min(edge...), max(edge...)) for edge in edges)
    family_support = model_family_chi_support(
        manifest.nqubits,
        manifest.locality,
        components.hamiltonian_edges,
        components.dephasing_edges,
    )
    family_plan = supplied_support_plan(manifest.nqubits, manifest.locality, family_support)
    Set(keys(truth_chi)) == Set(family_support) ||
        error("analytic truth support and declared model-family support differ")
    structure_values = get(configuration, "structure", Dict{String,Any}())
    threshold = Float64(get(structure_values, "threshold", DEFAULT_THRESHOLD))
    margin = Float64(get(structure_values, "margin", DEFAULT_MARGIN))
    amplification = Int(get(structure_values, "amplification_bound", family_plan.amplification))
    tail_bound = Float64(get(structure_values, "tail_bound", 0.0))
    BigInt(amplification) >= family_plan.amplification ||
        error("declared amplification is below the exact-support bound")
    amplification * tail_bound <= margin / 2 ||
        error("declared tail exceeds half the structure margin budget")
    minimum_signal = minimum(abs(value) for value in values(truth_chi))
    minimum_signal > threshold + margin ||
        error("primary guard band does not isolate the exact support")
    truth_L = exact_ptm_from_sparse_chi(plan.pairs, truth_chi_all)

    learning = configuration["learning"]
    checkpoints = sort!(unique!(Int[learning["shot_checkpoints"]...]))
    degree = Int(learning["degree"])
    groups = Int(learning["groups"])
    exact_zero = Bool(learning["exact_zero"])
    trace_preservation = Bool(learning["trace_preservation"])
    output_directory = joinpath(run_directory, "structure_analysis")
    accumulator_directory = joinpath(output_directory, "accumulators")
    mkpath(accumulator_directory)
    lock_path = joinpath(run_directory, "structure_analysis.lock")
    try
        mkdir(lock_path)
    catch
        error("structure analysis is already running or has a stale lock: $lock_path")
    end
    cleanup_lock() = isdir(lock_path) && rm(lock_path; recursive = true, force = true)
    atexit(cleanup_lock)

    println(
        "Full plan: $(length(plan.pairs)) PTM queries, " *
        "$(length(plan.support_patterns)) mask patterns, " *
        "$(length(truth_chi)) true chi entries.",
    )
    println(
        "Primary guard: lambda=$threshold, gamma=$margin, " *
        "B=$amplification, epsilon_L<=$(margin/(2amplification)).",
    )
    flush(stdout)

    rows = NamedTuple[]
    final_evaluations = Dict{Int,Any}()
    accumulator_paths = Dict{Tuple{Int,Int},String}()
    for replicate in manifest.replicates
        accumulator = PTMAccumulator(
            manifest,
            plan;
            groups = groups,
            exact_zero = exact_zero,
            trace_preservation = trace_preservation,
        )
        previous = 0
        for checkpoint in checkpoints
            checkpoint_path = joinpath(
                accumulator_directory,
                @sprintf("replicate_%05d.N_%010d.full.accumulator.h5", replicate, checkpoint),
            )
            accumulator_paths[(replicate, checkpoint)] = checkpoint_path
            print("replicate=$replicate N=$checkpoint: ")
            flush(stdout)
            if isfile(checkpoint_path) && isfile(checkpoint_path * ".sha256")
                accumulator = read_ptm_accumulator(
                    checkpoint_path,
                    plan;
                    expected_config_hash = manifest.config_hash,
                )
                validate_prefix_coverage(
                    accumulator,
                    manifest;
                    replicate = replicate,
                    target = checkpoint,
                )
                print("resumed; ")
            else
                extend_run_prefix!(
                    accumulator,
                    run_directory,
                    manifest;
                    replicate = replicate,
                    previous = previous,
                    target = checkpoint,
                )
                validate_prefix_coverage(
                    accumulator,
                    manifest;
                    replicate = replicate,
                    target = checkpoint,
                )
                write_ptm_accumulator(checkpoint_path, accumulator)
                print("accumulated; ")
            end
            evaluation = _evaluate(
                accumulator,
                truth_L,
                truth_chi,
                candidates,
                true_edges,
                degree,
                threshold,
                margin,
                amplification,
            )
            for algorithm in ("algorithm1_threshold", "algorithm2_guarded")
                push!(
                    rows,
                    _row(
                        "replicate",
                        replicate,
                        checkpoint,
                        checkpoint,
                        7checkpoint + 1,
                        algorithm,
                        evaluation,
                    ),
                )
            end
            checkpoint == last(checkpoints) && (final_evaluations[replicate] = evaluation)
            println(
                @sprintf(
                    "A1 P/R=%.3f/%.3f (%d selected), A2 P/R=%.3f/%.3f (%d), PTM Linf=%.4g",
                    evaluation.generic_metrics.precision,
                    evaluation.generic_metrics.recall,
                    evaluation.generic_metrics.selected,
                    evaluation.guarded_metrics.precision,
                    evaluation.guarded_metrics.recall,
                    evaluation.guarded_metrics.selected,
                    evaluation.ptm_linf,
                )
            )
            flush(stdout)
            previous = checkpoint
        end
    end

    pooled_evaluations = Dict{Int,Any}()
    for checkpoint in checkpoints
        pooled = read_ptm_accumulator(
            accumulator_paths[(first(manifest.replicates), checkpoint)],
            plan;
            expected_config_hash = manifest.config_hash,
        )
        for replicate in Iterators.drop(manifest.replicates, 1)
            source = read_ptm_accumulator(
                accumulator_paths[(replicate, checkpoint)],
                plan;
                expected_config_hash = manifest.config_hash,
            )
            merge!(pooled, source)
        end
        evaluation = _evaluate(
            pooled,
            truth_L,
            truth_chi,
            candidates,
            true_edges,
            degree,
            threshold,
            margin,
            amplification,
        )
        pooled_evaluations[checkpoint] = evaluation
        for algorithm in ("algorithm1_threshold", "algorithm2_guarded")
            push!(
                rows,
                _row(
                    "pooled_posthoc",
                    0,
                    checkpoint,
                    checkpoint * length(manifest.replicates),
                    length(manifest.replicates) * (7checkpoint + 1),
                    algorithm,
                    evaluation,
                ),
            )
        end
        println(
            @sprintf(
                "pooled N_eff=%d: A1 P/R=%.3f/%.3f (%d), A2 P/R=%.3f/%.3f (%d), PTM Linf=%.4g",
                checkpoint * length(manifest.replicates),
                evaluation.generic_metrics.precision,
                evaluation.generic_metrics.recall,
                evaluation.generic_metrics.selected,
                evaluation.guarded_metrics.precision,
                evaluation.guarded_metrics.recall,
                evaluation.guarded_metrics.selected,
                evaluation.ptm_linf,
            )
        )
        flush(stdout)
    end

    thresholds =
        unique!(sort!(vcat(collect(0.005:0.005:0.25), [0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0])))
    sweep_rows = NamedTuple[]
    final_checkpoint = last(checkpoints)
    for replicate in manifest.replicates
        evaluation = final_evaluations[replicate]
        append!(
            sweep_rows,
            _sweep_rows(
                "replicate",
                replicate,
                final_checkpoint,
                final_checkpoint,
                evaluation.ptm,
                evaluation.recovered,
                truth_chi,
                candidates,
                true_edges,
                thresholds,
            ),
        )
    end
    pooled_final = pooled_evaluations[final_checkpoint]
    append!(
        sweep_rows,
        _sweep_rows(
            "pooled_posthoc",
            0,
            final_checkpoint,
            final_checkpoint * length(manifest.replicates),
            pooled_final.ptm,
            pooled_final.recovered,
            truth_chi,
            candidates,
            true_edges,
            thresholds,
        ),
    )

    coordinate_rows = NamedTuple[]
    for replicate in manifest.replicates
        append!(
            coordinate_rows,
            _coordinate_rows(
                "replicate",
                replicate,
                final_checkpoint,
                final_checkpoint,
                final_evaluations[replicate],
                truth_chi,
                candidates,
            ),
        )
    end
    append!(
        coordinate_rows,
        _coordinate_rows(
            "pooled_posthoc",
            0,
            final_checkpoint,
            final_checkpoint * length(manifest.replicates),
            pooled_final,
            truth_chi,
            candidates,
        ),
    )

    summary_path = joinpath(output_directory, "structure_summary.tsv")
    sweep_path = joinpath(output_directory, "threshold_sweep.tsv")
    coordinates_path = joinpath(output_directory, "final_coordinates.tsv")
    summary_sha = _write_tsv(summary_path, rows)
    sweep_sha = _write_tsv(sweep_path, sweep_rows)
    coordinates_sha = _write_tsv(coordinates_path, coordinate_rows)
    metadata = Dict{String,Any}(
        "schema_version" => 1,
        "generated_at_utc" => string(now(UTC)),
        "analysis_kind" => "posthoc_support_free_structure_learning",
        "acquisition_run_id" => string(manifest.run_id),
        "acquisition_config_hash" => manifest.config_hash,
        "acquisition_git_commit" => manifest.git_commit,
        "acquisition_source_sha256" => manifest.source_sha256,
        "acquisition_dependency_manifest_sha256" => manifest.manifest_sha256,
        "acquisition_manifest_sha256" => _sha256_file(manifest_path),
        "frozen_config_sha256" => _sha256_file(frozen_path),
        "analysis_runtime" => runtime_provenance(; repository = repository),
        "analysis_driver_sha256" => _sha256_file(@__FILE__),
        "nqubits" => manifest.nqubits,
        "locality" => manifest.locality,
        "replicates" => manifest.replicates,
        "checkpoints" => checkpoints,
        "groups" => groups,
        "degree" => degree,
        "query_plan_digest" => plan.digest,
        "query_count" => length(plan.pairs),
        "analytic_query_count" => count(identity, plan.analytic_derivative),
        "support_pattern_count" => length(plan.support_patterns),
        "evaluated_support_pattern_count" =>
            count(pattern -> !iszero(pattern[1]), plan.support_patterns),
        "candidate_chi_count" => length(candidates),
        "true_chi_support_count" => length(truth_chi),
        "hamiltonian_edge_count" => length(components.hamiltonian_edges),
        "dephasing_edge_count" => length(components.dephasing_edges),
        "interaction_union_edge_count" => length(components.support_edges),
        "edge_metric_semantics" => "union of Hamiltonian and dissipative two-site truth supports",
        "minimum_nonzero_chi" => minimum_signal,
        "threshold" => threshold,
        "margin" => margin,
        "amplification_bound" => amplification,
        "amplification_bound_status" => "oracle_exact_support_D_minus",
        "ambient_support_free_amplification_bound" => 601,
        "ambient_required_ptm_linf" => margin / (2 * 601),
        "tail_bound" => tail_bound,
        "required_ptm_linf" => margin / (2amplification),
        "regression" => "empirical_chebyshev",
        "guarded_certificate_status" => "oracle_conditions_except_uniform_ptm_error; empirical_not_theorem_certified",
        "pooled_status" => "posthoc_single_estimator_not_an_independent_replicate",
        "summary_sha256" => summary_sha,
        "threshold_sweep_sha256" => sweep_sha,
        "final_coordinates_sha256" => coordinates_sha,
        "raw_chunk_count_verified" => length(verification.complete),
    )
    metadata_path = joinpath(output_directory, "analysis.toml")
    atomic_text(metadata_path) do io
        TOML.print(io, metadata; sorted = true)
    end
    println("Wrote $summary_path")
    println("Wrote $sweep_path")
    println("Wrote $coordinates_path")
    println("Wrote $metadata_path")
    cleanup_lock()
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
