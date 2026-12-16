# Package entry point: local models, trajectory simulation, and Lindbladian learning.
# Includes share this module; their order follows the type and helper dependencies.
module LearningLindbladian

# Dependencies
using LinearAlgebra
using Dates
using HDF5
using JuMP
using QuantumOptics
using Random
using SHA
using TOML
using UUIDs
import Clarabel

# Implementation layers
include("operators.jl")
include("quantumoptics_backend.jl")
include("shadows.jl")
include("learning.jl")
include("projection.jl")
include("production.jl")
include("streaming.jl")
include("paper_estimators.jl")
include("sitewise_projection.jl")
include("workflows.jl")

# Scalable kick-model engine for the large-n numerics (submodule, not exported)
include("scale/Scale.jl")

# Public model and operator API
export PauliAxis,
    X_AXIS,
    Y_AXIS,
    Z_AXIS,
    PauliWord,
    PauliTerm,
    AbstractLocalOperator,
    PauliLocalOperator,
    DenseLocalOperator,
    LocalJump,
    LocalLindbladian,
    local_pauli_basis,
    jumps_from_kossakowski,
    max_locality,
    # Trajectory backend interface
    AbstractLindbladianBackend,
    AbstractCompiledLindbladian,
    backend_package_versions,
    QuantumOpticsBackend,
    CompiledLindbladian,
    compile_model,
    prepare_input_state,
    simulate_trajectory,
    measure_pauli_product,
    # Process-shadow experiments and overlap estimators
    AbstractLocalPauliEnsemble,
    UniformPauli3,
    ProcessShadowProtocol,
    ProcessShadowDesign,
    ShotKey,
    shot_id,
    shot_key,
    ProcessShadowShot,
    ShotStatus,
    SHOT_OK,
    SHOT_FAILED,
    ProcessShadowRecord,
    ProcessShadowDataset,
    PROCESS_SHADOW_SCHEMA_VERSION,
    PROCESS_SHADOW_RNG_VERSION,
    draw_shot_specs,
    simulate_process_shadow,
    simulate_process_shadows,
    shadow_value,
    estimate_overlap,
    estimate_overlaps,
    records_at_time,
    # Generic coefficient and structure learning
    PauliPair,
    PTMTimeTraces,
    PTMDerivativeEstimate,
    CoefficientLearningResult,
    StructureLearningResult,
    local_ptm_pairs,
    paper_time_horizon,
    paper_polynomial_degree,
    chebyshev_lobatto_times,
    generic_inversion_amplification,
    estimate_ptm_time_traces,
    estimate_ptm_derivatives,
    local_chi_marginals,
    recover_lindbladian_coefficients,
    guarded_structure_learning,
    threshold_structure,
    learn_coefficients,
    learn_structure,
    # Physical local-GKSL projection
    PSDProjectionResult,
    project_to_valid_lindbladian,
    # Paper-close recovery and paired numerical comparisons
    identity_control_shadow_value,
    estimate_controlled_ptm_time_traces,
    recover_thresholded_coefficients,
    LocalProjectionResult,
    project_to_local_lindbladian,
    sitewise_coefficient_errors,
    sitewise_coefficient_error,
    LindbladianWorkflowResult,
    learn_lindbladian_paper,
    learn_lindbladian_comparison,
    WorkflowAccumulator,
    extend_workflow_prefix!,
    workflow_traces,
    write_workflow_accumulator,
    read_workflow_accumulator,
    # Durable acquisition and run provenance
    SHADOW_RUN_MANIFEST_VERSION,
    SHADOW_CHUNK_SCHEMA_VERSION,
    ShadowRunManifest,
    ShadowChunkDescriptor,
    ShadowChunk,
    model_fingerprint,
    model_from_manifest,
    runtime_provenance,
    assert_runtime_provenance,
    create_run_manifest,
    write_run_manifest,
    read_run_manifest,
    expected_chunk_ranges,
    chunk_path,
    write_shadow_chunk,
    read_shadow_chunk,
    shadow_chunk_complete,
    run_shadow_shard,
    verify_run_chunks,
    # Streaming estimators and supplied-support recovery
    PTMQueryPlan,
    ptm_query_plan,
    PTMAccumulator,
    PTMAccumulatorSnapshot,
    update!,
    accumulator_block_means,
    snapshot_ptm,
    write_ptm_accumulator,
    read_ptm_accumulator,
    accumulate_run_chunks,
    extend_run_prefix!,
    validate_prefix_coverage,
    SparseFierzTerm,
    SparseFierzFibre,
    SuppliedSupportPlan,
    SuppliedSupportLearningResult,
    supplied_support_plan,
    hypergraph_chi_support,
    chi_candidate_support,
    recover_supplied_support_coefficients,
    learn_supplied_support_coefficients

end
