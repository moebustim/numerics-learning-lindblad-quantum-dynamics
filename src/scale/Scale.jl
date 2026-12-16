# Scalable engine for the manuscript numerics: kick-decomposable Lindbladians,
# an exact streaming sampler of the process-shadow protocol, and small-n dense
# references used to validate both. Conventions follow
# test/fixtures/kick_proto.jl:
#   Pauli codes 0 = I, 1 = X, 2 = Y, 3 = Z;
#   symbol z = 12a + 6sbit + 2c + obit (input axis a, input sign bit, measured
#   axis c, outcome bit; axes 0..2 = X,Y,Z; bit 1 means eigenvalue -1);
#   single-site chi index 4p + q + 1 for the coefficient of  s_p rho s_q.
module Scale

using LinearAlgebra
using Random
using SparseArrays
using Printf
using Dates
using TOML

import ..LearningLindbladian
import ..LearningLindbladian:
    LocalLindbladian,
    LocalJump,
    PauliLocalOperator,
    DenseLocalOperator,
    PauliTerm,
    PauliWord,
    AbstractLocalOperator

include("algebra.jl")
include("model.jl")
include("dense.jl")
include("sampler.jl")
include("validation.jl")
include("learner.jl")
include("campaign.jl")

export KickLindbladian,
    ChiTable,
    grid_edges,
    chain_edges,
    random_cubic_matchings,
    random_cubic_edges,
    coef_grid_model,
    struct_rr3_model,
    true_chi,
    alpha_bound,
    term_norms,
    to_local_lindbladian,
    nedges,
    KickSampler,
    NodeTables,
    node_tables,
    SamplerWorkspace,
    sample_chunk!,
    stream_shots,
    sample_shots,
    chunk_rng,
    SamplerStats,
    merge_stats!,
    dense_liouvillian,
    exact_pair_ptm,
    generator_pair_ptm,
    fierz_matrix,
    shadow_tables,
    local_sums_from_ptm,
    invert_local_sums,
    chi_error,
    slope_weights,
    ncandidates,
    zvalue,
    EstimatorTables,
    SuffStats,
    fold!,
    Estimate,
    estimate!,
    estimate,
    estimate_from_symbols,
    exact_pair_histogram,
    exact_derivative_estimate,
    true_local_sums,
    Recovery,
    recover,
    recovered_chi,
    error_metrics,
    support_metrics,
    pull_metrics,
    se_summary,
    physical_parameters,
    LearnerSpec,
    run_learner,
    sample_fold!,
    CampaignConfig,
    load_campaign,
    campaign_units,
    run_campaign,
    run_unit,
    plan_hours,
    write_tsv,
    read_tsv,
    to_json,
    tail_chain_model,
    TailProfile,
    r_tau,
    beta_tau,
    tail_curves,
    excess_max,
    kept_per_site_max,
    by_distance_rows,
    kick_cluster_histogram,
    project_max_cluster

end
